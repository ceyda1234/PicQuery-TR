# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.11.0",
#   "transformers==5.7.0",
#   "sentencepiece==0.2.1",
#   "huggingface-hub>=0.24.0",
#   "onnx>=1.21",
#   "onnxscript>=0.6.2",
#   "onnxruntime==1.24.4",
#   "numpy>=2.1",
# ]
# ///
"""Export Helsinki-NLP/opus-mt-tr-en (MarianMT, Turkish->English) for PicQuery.

Produces, in the same layout as the Chinese->English assets:
  assets/models/mt_tur-eng.fp32.quantized.onnx   single graph, no KV cache:
      inputs  input_ids, attention_mask, decoder_input_ids (int64)
      output  logits [batch, decoder_len, vocab]
      weights dynamically quantized to INT8 (fp32 I/O)
  assets/models/tr_source_tokenizer.json         HF-tokenizers style Unigram,
  assets/models/tr_target_tokenizer.json         ids = Marian vocab.json ids
  test/fixtures/tr_sp_tokenizer_fixtures.json    MarianTokenizer reference

Usage (from the repo root):
  uv run --python 3.14 ci/export_tr_translation_model.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import torch
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import MarianMTModel, MarianTokenizer

REPO = "Helsinki-NLP/opus-mt-tr-en"
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "models"
FIXTURES = ROOT / "test" / "fixtures" / "tr_sp_tokenizer_fixtures.json"
MODEL_OUT = ASSETS / "mt_tur-eng.fp32.quantized.onnx"

SENTENCES = [
    "köpek", "kedi", "deniz", "araba", "çiçek", "ağaç", "dağ", "göl",
    "kar yağışı", "gün batımı", "kumsalda koşan köpek", "kırmızı bir araba",
    "masanın üstündeki kedi", "İstanbul'da bir köprü", "ışıklı şehir manzarası",
    "Doğum günü pastası", "bisiklete binen çocuk", "yeşil çayır ve mavi gökyüzü",
    "ŞEMSİYE", "öğrenciler sınıfta", "çay bardağı", "  iki  boşluk ",
    "3 kişi ve 2 köpek", "Ünlü saat kulesi", "ğüşiöç ĞÜŞİÖÇ",
]


def build_tokenizer_json(sp: spm.SentencePieceProcessor, vocab: dict[str, int]) -> dict:
    """Unigram vocab ordered by Marian vocab.json ids, scores from `sp`.

    MarianTokenizer segments with the SentencePiece model and then maps pieces
    through vocab.json, so pieces this side's model never produces get a very
    low score (Viterbi never prefers them over real pieces).
    """
    scores = {sp.id_to_piece(i): sp.get_score(i) for i in range(sp.get_piece_size())}
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    assert [i for _, i in by_id] == list(range(len(by_id))), "vocab ids not dense"
    assert vocab["</s>"] == 0 and vocab["<unk>"] == 1, "Dart engine assumes eos=0, unk=1"
    entries = []
    for piece, _ in by_id:
        if piece in ("</s>", "<unk>", "<pad>"):
            entries.append([piece, 0.0])
        else:
            entries.append([piece, float(scores.get(piece, -1e4))])
    special = [
        {"id": vocab[t], "content": t, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for t in ("</s>", "<unk>", "<pad>")
    ]
    metaspace = {"type": "Metaspace", "replacement": "▁",
                 "prepend_scheme": "always", "split": True}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": special,
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFKC"},
            {"type": "Replace", "pattern": {"String": "  "}, "content": " "}]},
        "pre_tokenizer": metaspace, "post_processor": None, "decoder": metaspace,
        "model": {"type": "Unigram", "unk_id": 1, "vocab": entries, "byte_fallback": False},
    }


class Seq2SeqLogits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, decoder_input_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          decoder_input_ids=decoder_input_ids, use_cache=False).logits


def greedy(session, tok, text, start_id, max_steps=64):
    ids = tok(text, add_special_tokens=True)["input_ids"]  # ends with </s>
    src = np.array([ids], dtype=np.int64)
    mask = np.ones_like(src)
    dec = [start_id]
    for _ in range(max_steps):
        logits = session.run(None, {"input_ids": src, "attention_mask": mask,
                                    "decoder_input_ids": np.array([dec], dtype=np.int64)})[0]
        nxt = int(logits[0, -1].argmax())
        if nxt == 0:
            break
        dec.append(nxt)
    return dec[1:]


def main():
    local = Path(snapshot_download(REPO, allow_patterns=[
        "config.json", "generation_config.json", "pytorch_model.bin", "source.spm",
        "target.spm", "vocab.json", "tokenizer_config.json"]))
    tok = MarianTokenizer.from_pretrained(local)
    model = MarianMTModel.from_pretrained(local, attn_implementation="eager").eval()
    start_id = model.config.decoder_start_token_id
    print(f"vocab={model.config.vocab_size} decoder_start={start_id} pad={model.config.pad_token_id}")

    # Tokenizers (shared vocab.json, separate source/target SentencePiece models).
    vocab = json.loads((local / "vocab.json").read_text(encoding="utf-8"))
    for name, spm_file in (("tr_source_tokenizer.json", "source.spm"),
                           ("tr_target_tokenizer.json", "target.spm")):
        sp = spm.SentencePieceProcessor(model_file=str(local / spm_file))
        (ASSETS / name).write_text(
            json.dumps(build_tokenizer_json(sp, vocab), ensure_ascii=False), encoding="utf-8")

    # ONNX export: one graph, no cache, dynamic batch/sequence axes.
    with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
        fp32 = Path(tmp) / "fp32.onnx"
        pre = Path(tmp) / "pre.onnx"
        sample = tok(["kumsalda koşan köpek"], return_tensors="pt")
        dec = torch.tensor([[start_id, 100, 200]], dtype=torch.long)
        # transformers 5 mask utilities are not TorchScript-traceable; use the
        # torch.export-based exporter.
        auto = torch.export.Dim.AUTO
        with torch.no_grad():
            torch.onnx.export(
                Seq2SeqLogits(model), (sample["input_ids"], sample["attention_mask"], dec),
                fp32, external_data=False, opset_version=18, dynamo=True, optimize=True,
                input_names=["input_ids", "attention_mask", "decoder_input_ids"],
                output_names=["logits"],
                dynamic_shapes={"input_ids": {0: auto, 1: auto},
                                "attention_mask": {0: auto, 1: auto},
                                "decoder_input_ids": {0: auto, 1: auto}})
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        quantize_dynamic(str(pre), str(MODEL_OUT), weight_type=QuantType.QInt8)
    print(f"{MODEL_OUT.name}: {MODEL_OUT.stat().st_size / 2**20:.2f} MiB")

    # Validate quantized ONNX greedy decoding against PyTorch generate().
    session = ort.InferenceSession(str(MODEL_OUT), providers=["CPUExecutionProvider"])
    decode_cases, worst = [], 0
    for text in SENTENCES[:12]:
        out_ids = greedy(session, tok, text, start_id)
        onnx_text = tok.decode(out_ids, skip_special_tokens=True)
        with torch.inference_mode():
            ref = model.generate(**tok([text], return_tensors="pt"), num_beams=1,
                                 do_sample=False, max_new_tokens=64)
        ref_text = tok.decode(ref[0], skip_special_tokens=True)
        worst += onnx_text != ref_text
        print(f"  {text!r:28} -> onnx {onnx_text!r:32} torch {ref_text!r}")
        decode_cases.append({"ids": out_ids, "decoded": onnx_text})
    print(f"onnx/torch greedy mismatches: {worst}/12")

    # Tokenizer fixtures: MarianTokenizer (the model's own tokenizer) reference.
    encode_cases = [{"text": t, "source_ids": tok(t, add_special_tokens=False)["input_ids"]}
                    for t in SENTENCES]
    FIXTURES.write_text(json.dumps({
        "reference": f"transformers MarianTokenizer ({REPO}), add_special_tokens=False / "
                     "decode skip_special_tokens=True",
        "encode": encode_cases, "decode": decode_cases}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"wrote {FIXTURES.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
