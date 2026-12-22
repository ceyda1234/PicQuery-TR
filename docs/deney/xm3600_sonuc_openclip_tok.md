# XM3600 Türkçe metin→görsel erişim deneyi

- Veri: Crossmodal-3600; Türkçe ve İngilizce altyazısı olan 3600 görselden `random.Random(42)` ile 1000 görsel.
- Sorgu: her görselin ilk Türkçe altyazısı; doğru hedef o görsel; aday havuzu seçilen tüm görseller.
- Modeller: `assets/models/` (MobileCLIP2-S0 görsel/metin ONNX, mt_tur-eng INT8 ONNX), ONNX Runtime CPU.
- Ön işleme: uygulamadaki gibi kısa kenar 256 (yalnız küçültme), ortadan 256² kırpma, [0,1], normalizasyon yok.
- CLIP tokenizer: `openclip` (OpenCLIP gibi ilk 48894 birleştirme).
- Betik: `deney/xm3600_recall.py --tokenizer openclip`

| Yapılandırma | R@1 (%) | R@5 (%) | R@10 (%) | MRR | Medyan sıra |
|---|---|---|---|---|---|
| A) Çevirisiz Türkçe (taban çizgisi) | 4.0 | 8.8 | 10.5 | 0.068 | 234 |
| B) OPUS-MT tr→en + MobileCLIP2-S0 (önerilen) | 70.6 | 91.8 | 95.9 | 0.799 | 1 |
| C) Orijinal İngilizce altyazı (üst sınır) | 67.7 | 89.2 | 93.5 | 0.771 | 1 |

Çeviri süresi (CPU, sorgu başına, 1000 sorgu): ortalama 291.6 ms, medyan 263.4 ms, en az 56.8 ms, en çok 1166.6 ms.

## Örnek çeviriler (ilk 10 sorgu)

| Türkçe altyazı | Üretilen İngilizce | Orijinal İngilizce altyazı |
|---|---|---|
| Yüksek bir yerden İstanbul boğaz manzarası | Istanbul Bosphorus view from a high place | An aerial view of two cities divided by a river. |
| Çiçekli beyaz tabağın üzerindeki beyaz kaşığın içinde duran top şeklinde bir yiyecek | A ball-shaped food in the white spoon on a white plate with flowers | The food item in the plate. |
| Çimlerin üzerinde sarı çiçek | Yellow flower on grass | A portrait view of a yellow flower in the grass. |
| Kayalık bir arazide otlayan koyunlar | Sheep graze on a rocky field | The small stones on the rocky mountains. |
| Ukrayna bayraklarıyla bir binanın önünde gösteri yapan insanlar | People showing off in front of a building with Ukrainian flags | Several people holding flags and protesting on the street. |
| Demir çerçeveli renkli bir şehir çizimi | A colorful city drawing with an iron frame | A colorful frame hanging on the wall. |
| Yeşil yaprakların önünde durmuş kameraya bakan dili dışarda kahverengi renkli bir köpek | A brown dog with a camera in front of green leaves and a tongue outside | A portrait of a Pomeranian dog in the garden. |
| Kumlu arenada boğa tarafından havaya kaldırılmış bir boğa güreşçisi | A bull-truck wrestler in the sandy arena | The bullfighting with man. |
| Arka plandaki vapurun önünde elinde gitarıyla mikrofonda şarkı söyleyen mavi gömlekli bir erkek | A man in a blue shirt singing on a microphone with a guitar in front of a backboat. | A artist singing and playing guitar with a ship in a transparent background. |
| Kırmızı perdeye karşı sahnede konuşma yapan orta yaşlı bir adam | A middle-aged man who spoke on stage against the red curtain | A portrait view of a senior man speaking in a mic. |

## Notlar

- Görsel küçültme PIL bilineer ile yapıldı; uygulamada Flutter/Skia çözücüsü kullanılır, piksel düzeyinde küçük farklar olabilir.
- CLIP tokenizer `lib/src/engine/clip_tokenizer.dart`'ın Python karşılığıdır; çeviri tokenizer'ı MarianTokenizer'dır (Dart portu bununla test edilmiştir).
- Çeviri süresi bu bilgisayarın CPU'sunda ölçülmüştür; mobil cihazdaki süreyi temsil etmez.
- Ayrıntılı sorgu bazlı sonuçlar: `xm3600_sorgular_openclip_tok.csv`.
