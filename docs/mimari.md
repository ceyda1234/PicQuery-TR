# PicQuery-TR — Mimari Notları

PicQuery-TR, PicQuery'nin Türkçe sorgu desteği eklenmiş bir fork'udur. Uygulama tamamen cihaz üzerinde çalışır: fotoğraflar, indeks ve model çıkarımı cihazdan çıkmaz.

Diyagramlar (PlantUML):

- [use_case.puml](use_case.puml): kullanım durumları
- [component.puml](component.puml): bileşenler

## Katmanlar

```
Flutter UI (lib/src/pages, managers, stores)
        │  yalnızca package:picquery_app/src/engine/api.dart
        ▼
Dart motoru (lib/src/engine/)
        ├─ ort_engine.dart   → ONNX Runtime oturumları (CLIP görsel/metin + çeviri modelleri)
        ├─ indexer.dart      → albüm tarama + görsel gömme (embedding)
        ├─ db.dart           → sqlite3 + sqlite_vector (KNN)
        ├─ translator.dart   → MarianMT açgözlü (greedy) çözümleme
        ├─ sp_tokenizer.dart → SentencePiece Unigram (saf Dart)
        └─ query_language.dart → sorgu dili algılama (yeni)
```

## Akışlar

**İndeksleme:**
1. `photo_manager` albümünden görsel yolları alınır.
2. Görsel ön işlenir: kısa kenar 256'ya ölçeklenir, ortadan 256² kırpılır, [0,1] aralığında CHW tensöre çevrilir.
3. `mobileclip2_s0_visual.onnx` ile 512 boyutlu, L2-normlu gömme çıkarılır.
4. Gömme 10'lu gruplar hâlinde `images` ve `vector_images` tablolarına yazılır.

**Metin araması:**
1. Sorgu `detectQueryLanguage` ile sınıflandırılır:
   - Çince karakter varsa → `zho-eng` modeli
   - `ç ğ ı ö ş ü` harflerinden biri varsa **veya** Ayarlar'daki "Türkçe sorgular" açıksa → `tur-eng` modeli
   - Diğer durumlarda sorgu İngilizce kabul edilir ve çevrilmez
2. `translateQueryToEnglish` sorguyu İngilizceye çevirir.
3. İngilizce metin CLIP BPE ile tokenize edilir (77 token).
4. `mobileclip2_s0_text.onnx` ile metin gömmesi çıkarılır.
5. KNN araması yapılır. Benzerlik şöyle hesaplanır: cos = 1 − d²/2.
6. Sonuçlar `images` tablosuyla birleştirilir.

**Çeviri:** `Translator`, kaynak SentencePiece tokenizer'ının ürettiği id'lere `</s>` (0) ekler. Ardından tek grafikli ONNX modeli (`input_ids`, `attention_mask`, `decoder_input_ids` → `logits`) adım adım çalıştırılır. Her adımda en yüksek logit seçilir; `</s>` gelene ya da 255 adıma ulaşılana kadar devam edilir. Başlangıç token'ı her modelin pad id'sidir:

| Model | Başlangıç token'ı (pad id) |
|---|---|
| `zho-eng` | 32000 |
| `tur-eng` | 62388 |

Çeviri başarısız olursa arama orijinal sorguyla yapılır.

**Neden ayar var?** "kedi", "deniz" ve "araba" gibi kelimelerde Türkçeye özgü harf yoktur. Bu yüzden yazı sistemine bakarak İngilizceden ayrılamazlar. En basit çözüm olarak tek bir anahtar eklendi. Varsayılan değeri: cihaz dili Türkçe ise açık, değilse kapalı.

## Türkçe → İngilizce model

| | |
|---|---|
| Kaynak | [Helsinki-NLP/opus-mt-tr-en](https://huggingface.co/Helsinki-NLP/opus-mt-tr-en) (MarianMT, CC-BY-4.0) |
| Mimari | Transformer base; d_model 512, 6+6 katman; ortak kelime dağarcığı 62 389 |
| Neden bu model | `opus-mt-tc-big-tr-en` "big" boyutta ve mobil için ağır. Base model, quantize edildikten sonra ~75 MB oluyor. |
| Dosya | `assets/models/mt_tur-eng.fp32.quantized.onnx`: **74,9 MiB** (orijinal PyTorch ağırlıkları 307 MB) |
| Biçim | Tek grafik, KV önbelleği yok, opset 18; ağırlıklar dinamik INT8, giriş/çıkış fp32 |
| Tokenizer'lar | `tr_source_tokenizer.json` / `tr_target_tokenizer.json`: Unigram, id'ler Marian `vocab.json` sırasıyla aynı |
| Üretim | `uv run --python 3.14 ci/export_tr_translation_model.py` (`torch.onnx.export(dynamo=True)` + `quantize_dynamic`) |
| Doğrulama | 12 Türkçe ifadede ONNX (INT8) ve PyTorch greedy çıktıları birebir aynı |

Örnek çeviriler: köpek→Dog, kedi→cat, deniz→sea, araba→car, "kumsalda koşan köpek"→"A dog running on the beach".

Emülatör testi (10 fotoğraf, "Türkçe sorgular" açık):

| Sorgu | 1. sonuç |
|---|---|
| köpek | köpek ✅ (değişiklikten önce 3. sıradaydı) |
| kedi | kedi ✅ |
| deniz | deniz/koy ✅ |
| araba | araba ✅ |

## Değiştirilen / eklenen dosyalar

| Dosya | Değişiklik |
|---|---|
| `lib/src/engine/query_language.dart` | **Yeni.** `QueryLanguage` + `detectQueryLanguage` |
| `lib/src/engine/translator.dart` | `Translator` dil çiftine göre parametreli (`instance` = zho-eng, `turkish` = tur-eng); boşluk normalleştirme |
| `lib/src/engine/ort_engine.dart` | Çeviri oturumları dil çiftine göre bir `Map` içinde tutuluyor |
| `lib/src/engine/api.dart` | Mevcut imzalar korundu. Yeni: `loadTurkishTranslationModel`, `translateTrToEn`, `translateQueryToEnglish`, `query_language` dışa aktarımı |
| `lib/src/utils/models_config.dart`, `asset_extractor.dart` | Türkçe model ve tokenizer dosyaları paketten çıkarılıp yükleniyor |
| `lib/src/managers/search_manager.dart`, `stores/settings_store.dart` | `turkishQueries` ayarı (Hive) |
| `lib/src/pages/search_page.dart`, `search_results_page.dart` | Yalnızca Çinceye bakan kontrol yerine `translateQueryToEnglish` kullanılıyor |
| `lib/src/pages/settings_page.dart`, `lib/l10n/*.arb` | "Türkçe sorgular" anahtarı ve metinleri |
| `assets/models/mt_tur-eng.fp32.quantized.onnx` (Git LFS), `tr_*_tokenizer.json` | Model dosyaları |
| `ci/export_tr_translation_model.py` | **Yeni.** Dışa aktarma, quantize etme, tokenizer ve fixture üretimi |
| `ci/prepare_models.sh`, `.gitattributes` | Türkçe dosyalar doğrulama listesinde ve LFS'te |
| `test/tr_sp_tokenizer_test.dart`, `test/fixtures/tr_sp_tokenizer_fixtures.json` | **Yeni.** Türkçe tokenizer ↔ MarianTokenizer karşılaştırması ve dil algılama testleri |
| `test/asset_extractor_test.dart` | Beklenen çeviri dosyası sayısı 3'ten 6'ya çıktı |

## Bilinen durumlar

- APK boyutu yaklaşık 75 MB arttı. Çeviri için iki model birlikte belleğe yükleniyor.
- `test/db_test.dart` ve `test/indexing_recovery_test.dart` içindeki 6 test, bu değişiklikten önce de Windows'ta başarısız oluyordu (geçici dosya kilitlenmesi). Bu çalışmayla ilgili değiller.
