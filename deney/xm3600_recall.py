# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "onnxruntime==1.24.4",
#   "numpy>=2.1",
#   "pillow>=12.2.0",
#   "regex>=2026.4.4",
#   "transformers==5.7.0",
#   "sentencepiece==0.2.1",
# ]
# ///
"""Crossmodal-3600 (XM3600) Türkçe metin→görsel erişim deneyi (Recall@K, MRR).

Uygulamadaki modeller kullanılır (assets/models/):
  mobileclip2_s0_visual.onnx, mobileclip2_s0_text.onnx, mt_tur-eng.fp32.quantized.onnx

Yapılandırmalar:
  A  Türkçe altyazı, çevirisiz → metin kodlayıcı (taban çizgisi)
  B  Türkçe altyazı → mt_tur-eng (greedy) → metin kodlayıcı (önerilen)
  C  aynı görselin İngilizce altyazısı → metin kodlayıcı (üst sınır)

Veri (https://google.github.io/crossmodal-3600/):
  <data>/captions.zip   (captions.jsonl)
  <data>/images.tgz     (images/<key>.jpg)

Çalıştırma (depo kökünden):
  uv run --python 3.14 deney/xm3600_recall.py --data C:/data/xm3600
"""

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import tarfile
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import regex
from PIL import Image, ImageOps
from transformers import MarianTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "assets" / "models"
TR_EN_REPO = "Helsinki-NLP/opus-mt-tr-en"
RESIZE = 256
EOS, TR_DECODER_START, MAX_POS = 0, 62388, 256  # lib/src/engine/translator.dart


# ---------- CLIP BPE tokenizer: port of lib/src/engine/clip_tokenizer.dart ----------
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ClipTokenizer:
    SOT, EOT, CTX = 49406, 49407, 77
    SPLIT = regex.compile(r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+")

    def __init__(self, vocab_path: Path, merges_path: Path, max_merges: int | None = None):
        self.vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        # max_merges=None mirrors the app (all 262144 merges; tokens missing from the
        # vocab are dropped). OpenCLIP/OpenAI CLIP use only the first 48894 merges.
        lines = merges_path.read_text(encoding="utf-8").splitlines()
        if max_merges is not None:
            lines = lines[:max_merges + 1]
        self.ranks = {}
        for i, line in enumerate(lines):
            parts = line.split(" ")
            if i == 0 or len(parts) != 2:  # header line / blanks
                continue
            self.ranks[(parts[0], parts[1])] = i - 1
        self.byte_enc = _bytes_to_unicode()
        self.bpe = lru_cache(maxsize=None)(self._bpe)

    def _bpe(self, token: str) -> list[str]:
        word = list(token[:-1]) + [token[-1] + "</w>"]
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            merged, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def tokenize(self, text: str) -> list[int]:
        ids = []
        for tok in self.SPLIT.findall(text.lower()):
            enc = "".join(self.byte_enc[b] for b in tok.encode("utf-8"))
            ids += [self.vocab[p] for p in self.bpe(enc) if p in self.vocab]
        out = [0] * self.CTX
        out[0] = self.SOT
        n = min(len(ids), self.CTX - 2)
        out[1:1 + n] = ids[:n]
        out[min(n + 1, self.CTX - 1)] = self.EOT
        return out


# ---------- image preprocessing: lib/src/engine/image_preprocess.dart ----------
def preprocess(path: Path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    scale = min(1.0, RESIZE / min(w, h))  # downscale only; small images are padded
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    if (tw, th) != (w, h):
        im = im.resize((tw, th), Image.BILINEAR)
    cw, ch = min(tw, RESIZE), min(th, RESIZE)
    cx, cy = (tw - cw) // 2, (th - ch) // 2
    canvas = Image.new("RGB", (RESIZE, RESIZE), (0, 0, 0))
    canvas.paste(im.crop((cx, cy, cx + cw, cy + ch)), ((RESIZE - cw) // 2, (RESIZE - ch) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


# ---------- translation: lib/src/engine/translator.dart ----------
def translate(sess, tok: MarianTokenizer, text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return ""
    ids = tok(text, add_special_tokens=False)["input_ids"] + [EOS]
    ids = ids[:MAX_POS]
    src = np.array([ids], dtype=np.int64)
    mask = np.ones_like(src)
    dec = [TR_DECODER_START]
    for _ in range(MAX_POS - 1):
        logits = sess.run(None, {"input_ids": src, "attention_mask": mask,
                                 "decoder_input_ids": np.array([dec], dtype=np.int64)})[0]
        nxt = int(logits[0, -1].argmax())
        if nxt == EOS:
            break
        dec.append(nxt)
    return tok.decode(dec[1:], skip_special_tokens=True)


def metrics(sim: np.ndarray) -> tuple[dict, np.ndarray]:
    target = np.diag(sim)[:, None]
    ranks = (sim > target).sum(axis=1) + 1  # 1-based rank of the correct image
    m = {f"R@{k}": float((ranks <= k).mean()) for k in (1, 5, 10)}
    m["MRR"] = float((1.0 / ranks).mean())
    m["medyan_sira"] = float(np.median(ranks))
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("C:/data/xm3600"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "deney")
    ap.add_argument("--tokenizer", choices=["app", "openclip"], default="app",
                    help="app: uygulamadaki CLIP tokenizer (tüm birleştirmeler); openclip: ilk 48894 birleştirme")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. captions + fixed-seed sample
    with zipfile.ZipFile(args.data / "captions.zip") as z:
        rows = [json.loads(l) for l in z.open("captions.jsonl")]
    caps = {r["image/key"]: (r["tr"]["caption"][0], r["en"]["caption"][0]) for r in rows
            if r.get("tr", {}).get("caption") and r.get("en", {}).get("caption")}
    keys = random.Random(args.seed).sample(sorted(caps), args.n)
    print(f"altyazılı görsel: {len(caps)}, seçilen: {len(keys)}")

    # 2. extract only the selected images
    img_dir = args.data / "images"
    img_dir.mkdir(exist_ok=True)
    need = {f"{k}.jpg" for k in keys if not (img_dir / f"{k}.jpg").exists()}
    if need:
        with tarfile.open(args.data / "images.tgz") as tf:
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and name in need:
                    (img_dir / name).write_bytes(tf.extractfile(m).read())
    missing = [k for k in keys if not (img_dir / f"{k}.jpg").exists()]
    assert not missing, f"eksik görsel: {missing[:5]}"

    opts = ort.SessionOptions()
    cpu = ["CPUExecutionProvider"]
    vis = ort.InferenceSession(str(MODELS / "mobileclip2_s0_visual.onnx"), opts, providers=cpu)
    txt = ort.InferenceSession(str(MODELS / "mobileclip2_s0_text.onnx"), opts, providers=cpu)
    mt = ort.InferenceSession(str(MODELS / "mt_tur-eng.fp32.quantized.onnx"), opts, providers=cpu)
    clip_tok = ClipTokenizer(MODELS / "clip-vocab.json", MODELS / "clip-merges.txt",
                             None if args.tokenizer == "app" else 48894)
    suffix = "" if args.tokenizer == "app" else "_openclip_tok"
    mt_tok = MarianTokenizer.from_pretrained(TR_EN_REPO)

    # 3. image embeddings (cached per selection)
    sel_hash = hashlib.sha1(("|".join(keys)).encode()).hexdigest()[:10]
    cache = args.data / f"img_emb_{sel_hash}.npy"
    if cache.exists():
        img = np.load(cache)
    else:
        vin = vis.get_inputs()[0].name
        img = np.stack([vis.run(None, {vin: preprocess(img_dir / f"{k}.jpg")[None]})[0][0] for k in keys])
        img = l2n(img.astype(np.float32))
        np.save(cache, img)

    tin = txt.get_inputs()[0].name

    def encode(texts):
        return l2n(np.stack([txt.run(None, {tin: np.array([clip_tok.tokenize(t)], dtype=np.int64)})[0][0]
                             for t in texts]).astype(np.float32))

    # 4. queries
    tr = [caps[k][0] for k in keys]
    en = [caps[k][1] for k in keys]
    translated, times = [], []
    for t in tr:
        t0 = time.perf_counter()
        translated.append(translate(mt, mt_tok, t))
        times.append(time.perf_counter() - t0)

    results, ranks = {}, {}
    for name, texts in (("A_cevirisiz_tr", tr), ("B_opus_mt_ceviri", translated), ("C_ingilizce_ust_sinir", en)):
        results[name], ranks[name] = metrics(encode(texts) @ img.T)
        print(name, {k: round(v, 4) for k, v in results[name].items()})

    tstat = {"ortalama_ms": 1000 * statistics.mean(times), "medyan_ms": 1000 * statistics.median(times),
             "min_ms": 1000 * min(times), "maks_ms": 1000 * max(times)}
    print("çeviri süresi (ms):", {k: round(v, 1) for k, v in tstat.items()})

    # 5. outputs
    with open(args.out / f"xm3600_sonuc{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["yapilandirma", "R@1", "R@5", "R@10", "MRR", "medyan_sira", "sorgu_sayisi"])
        for name, m in results.items():
            w.writerow([name, f"{m['R@1']:.4f}", f"{m['R@5']:.4f}", f"{m['R@10']:.4f}", f"{m['MRR']:.4f}",
                        f"{m['medyan_sira']:.1f}", len(keys)])
    with open(args.out / f"xm3600_sorgular{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_key", "tr", "ceviri", "en", "sira_A", "sira_B", "sira_C", "ceviri_ms"])
        for i, k in enumerate(keys):
            w.writerow([k, tr[i], translated[i], en[i], ranks["A_cevirisiz_tr"][i], ranks["B_opus_mt_ceviri"][i],
                        ranks["C_ingilizce_ust_sinir"][i], f"{1000 * times[i]:.1f}"])

    pct = lambda v: f"{100 * v:.1f}"
    lines = [
        "# XM3600 Türkçe metin→görsel erişim deneyi",
        "",
        f"- Veri: Crossmodal-3600; Türkçe ve İngilizce altyazısı olan {len(caps)} görselden `random.Random({args.seed})` ile {len(keys)} görsel.",
        "- Sorgu: her görselin ilk Türkçe altyazısı; doğru hedef o görsel; aday havuzu seçilen tüm görseller.",
        "- Modeller: `assets/models/` (MobileCLIP2-S0 görsel/metin ONNX, mt_tur-eng INT8 ONNX), ONNX Runtime CPU.",
        "- Ön işleme: uygulamadaki gibi kısa kenar 256 (yalnız küçültme), ortadan 256² kırpma, [0,1], normalizasyon yok.",
        f"- CLIP tokenizer: `{args.tokenizer}`" + (" (uygulamadaki gibi tüm birleştirmeler; sözlükte olmayan parçalar atılır)" if args.tokenizer == "app" else " (OpenCLIP gibi ilk 48894 birleştirme)") + ".",
        f"- Betik: `deney/xm3600_recall.py --tokenizer {args.tokenizer}`",
        "",
        "| Yapılandırma | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Medyan sıra |",
        "|---|---|---|---|---|---|",
    ]
    labels = {"A_cevirisiz_tr": "A) Çevirisiz Türkçe (taban çizgisi)",
              "B_opus_mt_ceviri": "B) OPUS-MT tr→en + MobileCLIP2-S0 (önerilen)",
              "C_ingilizce_ust_sinir": "C) Orijinal İngilizce altyazı (üst sınır)"}
    for name, m in results.items():
        lines.append(f"| {labels[name]} | {pct(m['R@1'])} | {pct(m['R@5'])} | {pct(m['R@10'])} | "
                     f"{m['MRR']:.3f} | {m['medyan_sira']:.0f} |")
    lines += ["", f"Çeviri süresi (CPU, sorgu başına, {len(times)} sorgu): ortalama {tstat['ortalama_ms']:.1f} ms, "
                  f"medyan {tstat['medyan_ms']:.1f} ms, en az {tstat['min_ms']:.1f} ms, en çok {tstat['maks_ms']:.1f} ms.",
              "", "## Örnek çeviriler (ilk 10 sorgu)", "", "| Türkçe altyazı | Üretilen İngilizce | Orijinal İngilizce altyazı |",
              "|---|---|---|"]
    esc = lambda s: s.replace("|", "\\|")
    for i in range(10):
        lines.append(f"| {esc(tr[i])} | {esc(translated[i])} | {esc(en[i])} |")
    lines += ["", "## Notlar", "",
              "- Görsel küçültme PIL bilineer ile yapıldı; uygulamada Flutter/Skia çözücüsü kullanılır, piksel düzeyinde küçük farklar olabilir.",
              "- CLIP tokenizer `lib/src/engine/clip_tokenizer.dart`'ın Python karşılığıdır; çeviri tokenizer'ı MarianTokenizer'dır (Dart portu bununla test edilmiştir).",
              "- Çeviri süresi bu bilgisayarın CPU'sunda ölçülmüştür; mobil cihazdaki süreyi temsil etmez.",
              f"- Ayrıntılı sorgu bazlı sonuçlar: `xm3600_sorgular{suffix}.csv`."]
    (args.out / f"xm3600_sonuc{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("yazıldı:", args.out)


if __name__ == "__main__":
    main()
