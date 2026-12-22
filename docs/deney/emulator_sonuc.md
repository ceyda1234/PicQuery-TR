# Emülatörde Performans Ölçümü (PicQuery-TR)

Tarih: 22 Aralık 2026. Ölçülen kod: `master` (05d8339) ve bu commit'teki ölçüm logu.

> **Önemli:** Tüm ölçümler **x86_64 Android emülatöründe** yapıldı. Emülatör, dizüstü bilgisayarın
> işlemcisini kullanır; ARM işlemcili gerçek bir telefondaki süreler ve bellek değerleri
> **farklı olabilir**. Bu sayılar fiziksel cihaz sonucu yerine geçmez. Fiziksel cihazda ölçüm
> yapılmadı (**ölçülemedi**: elimizde cihaz yok).

## Ortam

| | |
|---|---|
| Emülatör | AVD `PicQuery_API36`: Android 36 (API 36), `default` x86_64 sistem imajı (Google Play yok), 4 sanal çekirdek, 2048 MB RAM, GPU `auto` |
| Bilgisayar | Intel Core i7-11800H @ 2,30 GHz, 15,7 GB RAM, Windows 11 |
| Derleme modu | **profile** (AOT derleme, release ile aynı Dart derleyicisi), `--target-platform android-x64`, `--dart-define=PICQUERY_PERF_LOG=true` |
| Çıkarım | ONNX Runtime, yalnızca CPU (NNAPI kullanılmıyor) |
| Ayar | "Türkçe sorgular" açık |

Ölçüm yöntemi: Kapatılabilir bir ölçüm logu eklendi (`lib/src/utils/perf_log.dart`). Varsayılan
olarak **kapalıdır**; yalnızca `--dart-define=PICQUERY_PERF_LOG=true` ile derlenince logcat'e
`PQPERF` satırları yazar. Arama ve indeksleme davranışı değiştirilmedi. Süreler uygulamanın
içinde `Stopwatch` ile ölçüldü:

- `translate`: `translateQueryToEnglish` çağrısının tamamı (SentencePiece tokenizasyonu, açgözlü kod çözme, detokenizasyon).
- `text_embed`: `OrtEngine.encodeText` (CLIP BPE tokenizasyonu ve MobileCLIP2-S0 metin kodlayıcı).
- `knn`: `Db.knnSearchWithFilters` (sqlite-vector tam tarama).
- `index_image`: fotoğraf başına ön işleme ve görsel kodlayıcı süresi.
- `index_total`: bir indeksleme işinin baştan sona duvar saati süresi.

## 1. İndeksleme

Veri: XM3600'den 50 görsel (dosya adına göre sıralı ilk 50; Görev 1'deki örneklemden).
Görseller genelde 640×480 boyutlu JPEG, toplam 4,3 MB. Görseller `/sdcard/Pictures/xm3600`
klasörüne kopyalandı ve uygulamada "Albüm ekle" ile indekslendi. Albüm indeksi kaldırılıp
yeniden eklenerek ölçüm 3 kez tekrarlandı.

| Tekrar | Fotoğraf | Hata | Toplam süre (s) | Toplam / fotoğraf (ms) | Fotoğraf başına ortanca (ms) | Fotoğraf başına p95 (ms) | Ön işleme ortanca (ms) | Görsel kodlayıcı ortanca (ms) |
|---|---|---|---|---|---|---|---|---|
| 1* | 50/50 | 0 | 4,87 | 97,4 | 124,9 | 139,0 | 29,3 | 92,7 |
| 2 | 50/50 | 0 | 4,63 | 92,5 | 118,4 | 136,7 | 27,6 | 89,7 |
| 3 | 50/50 | 0 | 4,66 | 93,3 | 117,2 | 133,9 | 27,1 | 91,4 |

\* 1. tekrar sırasında ekran ağacı okuması (`uiautomator dump`) da çalışıyordu; ölçümü biraz
etkilemiş olabilir. 2. ve 3. tekrarlarda araya hiçbir komut girmedi.

Not: "Toplam / fotoğraf", "fotoğraf başına" süreden kısadır. Bunun nedeni, uygulamanın bir
sonraki görselin ön işlemesini mevcut görselin kodlanmasıyla paralel yürütmesidir.
"Fotoğraf başına" sütunu ön işleme ile kodlama sürelerinin toplamıdır. Küçük (640×480)
görseller kullanıldı; telefon kamerasının 12 MP fotoğraflarında çözme ve ön işleme süresi
daha uzun olacaktır. Bu durum burada ölçülmedi.

## 2. Sorgu gecikmesi

Uygulamada 60 fotoğraflık bir indeks vardı (10 Pexels ve 50 XM3600).
5 Türkçe sorgunun her biri 20 kez arandı (toplam 100 arama). Sorgular sonuç sayfasındaki arama
kutusuna `adb shell input text` ile yazıldı. Bu yöntem Türkçe karakter yazamadığı için yalnızca
ASCII harfli, doğru yazılmış Türkçe sorgular seçildi. Yazılan metinlerin doğruluğu, son
aramalar listesinden kontrol edildi.

Değerler ortanca / 95. yüzdelik (doğrusal enterpolasyon) olarak verilmiştir; birim ms.

| Sorgu | n | Çeviri (tr→en) | Metin gömme | KNN arama | Üçünün toplamı |
|---|---|---|---|---|---|
| deniz | 20 | 107,4 / 122,7 | 28,8 / 42,3 | 0,2 / 0,6 | 140,0 / 150,5 |
| kedi | 20 | 105,8 / 120,9 | 29,8 / 40,3 | 0,2 / 0,4 | 138,1 / 152,6 |
| orman | 20 | 106,9 / 116,9 | 31,3 / 41,0 | 0,3 / 0,7 | 140,0 / 151,3 |
| sokakta bir araba | 20 | 495,7 / 523,7 | 32,8 / 41,0 | 0,3 / 0,5 | 527,2 / 560,6 |
| kumsalda insanlar | 20 | 386,9 / 414,6 | 34,0 / 42,8 | 0,3 / 0,5 | 420,8 / 454,5 |
| **Tümü** | 100 | 115,4 / 508,8 | 31,3 / 42,8 | 0,3 / 0,6 | 148,7 / 541,0 |

Gözlemler:

- Gecikmenin büyük kısmı çeviriden geliyor. Çeviri süresi, çıktı uzunluğuyla birlikte artıyor:
  tek kelimelik sorgular yaklaşık 105–110 ms sürerken çok kelimeli sorgular 390–500 ms sürüyor.
  Bunun nedeni, açgözlü kod çözmenin her çıktı token'ı için modelin tamamını yeniden çalıştırmasıdır
  (KV önbelleği yok).
- KNN araması yalnızca 60 vektör üzerinde yapıldı ve 1 ms'nin altında kaldı. Büyük galerilerde
  (binlerce fotoğraf) bu süre artacaktır; bu durum ölçülmedi.
- Bir sorgunun ilk tekrarı diğerlerinden belirgin biçimde yavaş değil (ör. deniz: ilk 106,6 ms).
  Uygulama ölçümden önce birkaç arama yapmıştı; yani modeller zaten yüklüydü.
- **Ölçülemedi:** Uçtan uca kullanıcı gecikmesi (tuşa basıştan sonuçların ekranda görünmesine
  kadar; arayüz çizimi ve küçük resim yükleme dahil) ölçülmedi. Tablodaki toplam, yalnızca üç
  motor adımının toplamıdır. Uygulama açılışında modellerin yüklenme süresi (soğuk başlatma) de
  ölçülmedi.

Geçersiz sayılan deneme: İlk ölçüm döngüsünde arama kutusu doğru temizlenmedi ve sorgular
birbirine karıştı (ör. "keddenidendenizenizz"). Bu döngü durduruldu ve verileri tabloya
katılmadı. Tablodaki 100 ölçüm, düzeltilmiş ikinci döngüden geliyor.

## 3. Model dosyaları ve APK boyutu

### Model dosyaları (`assets/models/`)

| Dosya | Boyut (MiB) | APK içinde sıkıştırılmış (MiB) |
|---|---|---|
| mobileclip2_s0_visual.onnx (FP16) | 21,83 | 20,16 |
| mobileclip2_s0_text.onnx (INT8) | 61,61 | 51,36 |
| mt_zho-eng.fp32.quantized.onnx | 24,72 | 19,64 |
| **mt_tur-eng.fp32.quantized.onnx (yeni)** | **74,86** | **52,62** |
| source_tokenizer.json / target_tokenizer.json (zh) | 2,07 + 2,07 | 0,45 + 0,45 |
| **tr_source_tokenizer.json / tr_target_tokenizer.json (yeni)** | **1,85 + 1,85** | **0,59 + 0,59** |
| clip-merges.txt / clip-vocab.json | 3,30 + 1,19 | 1,32 + 0,32 |
| Toplam | 195,35 | 147,50 |
| Türkçe desteğin eklediği | 78,56 | 53,80 |

### Release APK

Her iki APK de aynı komutla derlendi: `flutter build apk --release`. Komut, arm64-v8a,
armeabi-v7a ve x86_64 için tek bir "fat" APK üretiyor. Depoda release imza anahtarı
(`android/key.properties`) bulunmadığı için, yalnızca bu ölçüm amacıyla geçici bir test
anahtarı kullanıldı; imza APK boyutunu anlamlı ölçüde değiştirmez. Release APK'lar emülatöre
kurulmadı; performans ölçümleri yukarıdaki profile APK ile yapıldı.

| Sürüm | Commit | Release APK (bayt) | Release APK (MiB) |
|---|---|---|---|
| Türkçe modelden önce | ba83267 | 226 104 057 | 215,63 |
| Şimdiki (Türkçe destekli) | 05d8339 ve ölçüm logu | 282 527 097 | 269,44 |
| **Fark** | | **+56 423 040** | **+53,81 (+%25,0)** |

APK farkı (53,81 MiB), Türkçe model ve tokenizer dosyalarının APK içindeki sıkıştırılmış
boyutuyla (53,80 MiB) neredeyse aynıdır. Yerel kütüphaneler (`lib/`) iki APK'da da aynı
boyuttadır (arm64-v8a 41,0 MiB, armeabi-v7a 33,1 MiB, x86_64 46,1 MiB). ABI'ye göre bölünmüş
APK veya Play App Bundle ile kullanıcıya inen boyut daha küçük olur; bu ölçülmedi.

## 4. Bellek kullanımı (`adb shell dumpsys meminfo me.grey.picquery`)

| An | TOTAL PSS (MiB) | TOTAL RSS (MiB) | Native Heap PSS (MiB) | Java Heap (MiB) | Code (MiB) |
|---|---|---|---|---|---|
| 3 indeksleme işinden hemen sonra, henüz arama yapılmamışken | 566,1 | 690,6 | 383,1 | 15,7 | 47,5 |
| Yeniden başlatılmış süreçte 103 aramadan sonra (indeksleme yapılmadı) | 734,2 | 859,0 | 544,8 | 14,7 | 49,6 |

Notlar:

- İki ölçüm farklı uygulama süreçlerinde alındı; uygulama arada yeniden başlatıldı. Bu
  nedenle aradaki fark, yalnızca aramaların etkisi olarak yorumlanmamalıdır. Bellek büyük ölçüde
  yerel bellekten (Native Heap) oluşuyor; bu kısımda ONNX Runtime oturumları ve model ağırlıkları
  bulunuyor.
- **Ölçülemedi:** İndeksleme sırasındaki tepe bellek kullanımı ölçülmedi (yalnızca sonrasında
  anlık değer alındı). Uygulamanın Türkçe modelden önceki sürümünün bellek kullanımı da
  karşılaştırma için ölçülmedi.

## Ölçülemeyenler (özet)

- Fiziksel ARM cihazda süreler ve bellek kullanımı
- Uçtan uca arama gecikmesi (arayüz dahil) ve soğuk başlatmada model yükleme süresi
- Büyük galeride (binlerce fotoğraf) KNN süresi ve yüksek çözünürlüklü fotoğraflarla indeksleme
- İndeksleme sırasında tepe bellek; Türkçe destekten önceki sürümün belleği
- Enerji/pil tüketimi

## Yeniden üretme

```sh
flutter build apk --profile --target-platform android-x64 --dart-define=PICQUERY_PERF_LOG=true
adb install -r build/app/outputs/flutter-apk/app-profile.apk
adb logcat | grep PQPERF
adb shell dumpsys meminfo me.grey.picquery
```
