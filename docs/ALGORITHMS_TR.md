# Algoritma Rehberi (savunma hazırlığı)

Bu doküman, projedeki **her** işlemin ne yaptığını, formülünü, parametrelerini,
kodda nerede olduğunu ve derste hangi hafta işlendiğini anlatır. Yönergenin
11. maddesi gereği sunumda bu soruların hepsine cevap verebilmen gerekiyor;
bu dosyayı sunuma kadar birlikte genişleteceğiz.

> **Temel ilke:** `src/bookfinder/ip/` altındaki her işlem NumPy ile **sıfırdan**
> yazıldı ve `tests/test_ip_vs_opencv.py` içinde OpenCV ile karşılaştırılarak
> doğrulandı. Sistem `--backend opencv` ile aynı işlemleri OpenCV üzerinden de
> çalıştırabilir (doğruluk ve hız karşılaştırması için). Tesseract (OCR) ise
> dışarıdan kullanılan bir bileşendir; bunu raporda açıkça belirtmelisin.

---

## 0. Boru hattı (pipeline) özeti

```
renkli foto ──► [1] ön işleme ──► [2] sırt tespiti ──► [3] geometrik düzeltme
                  gri, küçült,       eğim tahmini,        homografi + bilineer
                  Gauss              Sobel, profil        interpolasyon, rot90
                                                                │
 sonuç görüntüsü ◄── [7] konum ◄── [6] eşleştirme ◄── [5] OCR ◄── [4] metin iyileştirme
   (yeşil çerçeve)                 Levenshtein          Tesseract    medyan, CLAHE,
                                                                     unsharp, Otsu, negatif
```

| Aşama | Dosya | Ders haftası |
|---|---|---|
| Gri seviye dönüşümü | `ip/color.py` | W3 (görüntü oluşumu, gri seviye) |
| Nokta dönüşümleri (negatif, log, gamma, germe) | `ip/intensity.py` | W4–W6 |
| Histogram, eşitleme, CLAHE, Otsu | `ip/histogram.py` | W5–W7 |
| Korelasyon/konvolüsyon, Gauss, medyan, Laplace, unsharp, Sobel | `ip/filters.py` | W8–W9 |
| Afin/projektif dönüşüm, ters eşleme, interpolasyon | `ip/geometry.py` | W4 |
| Ön işleme | `pipeline/preprocess.py` | W3, W8–9 |
| Sırt tespiti | `pipeline/spine_detection.py` | W5–9 (+ ileride Hough, morfoloji) |
| Düzeltme | `pipeline/rectification.py` | W4 |
| Metin iyileştirme | `pipeline/text_enhance.py` | W4–W9 |
| OCR | `pipeline/ocr.py` | (harici: Tesseract) |
| Eşleştirme | `pipeline/matching.py` | (dinamik programlama) |
| Değerlendirme | `evaluation.py`, `scripts/evaluate.py` | — |

---

## 1. Ön işleme (`pipeline/preprocess.py`)

### 1.1 Renkli → gri  (`ip/color.py: bgr_to_gray`)
`Y = 0.299 R + 0.587 G + 0.114 B` (ITU-R BT.601).
- **Neden basit ortalama değil?** Göz yeşile en duyarlı, maviye en az duyarlıdır.
- **Dikkat:** OpenCV görüntüyü **B, G, R** sırasıyla okur.

### 1.2 Küçültme + örtüşme önleme (anti-aliasing)
Fotoğraf `work_height = 900` piksele küçültülür. Neden?
1. Tespit için 12 MP gerekmez, hız artar.
2. Piksel cinsinden parametreler (filtre boyları, minimum sırt genişliği) her
   fotoğrafta aynı anlama gelir.

Küçültmeden **önce** Gauss filtresi uygulanır (`sigma = 0.5 / s`). Örnekleme
teoremi (W3): yüksek frekanslar (ince yazı, ahşap dokusu) yeni örnekleme
aralığına sığmazsa sahte desenler (aliasing) oluşturur. Önce alçak geçiren
filtre, sonra örnekleme.

Orijinal tam çözünürlüklü gri görüntü OCR için **saklanır**.

### 1.3 Gürültü azaltma
Varsayılan `5×5` Gauss, `σ = 1.0`. Alternatif: medyan (`--denoise median`).

---

## 2. Filtreleme temelleri (`ip/filters.py`) — W8–W9

### 2.1 Korelasyon ve konvolüsyon
Derste gösterilen formül aslında **korelasyondur**:

$$g(x,y)=\sum_{s=-a}^{a}\sum_{t=-b}^{b} w(s,t)\, f(x+s,\,y+t)$$

Konvolüsyon = çekirdeği 180° döndürüp korelasyon. Simetrik çekirdeklerde
(Gauss, kutu, Laplace) ikisi aynıdır; Sobel'de işaret değişir.
`cv2.filter2D` de korelasyon yapar (test: `test_correlation_matches_filter2d`).

**Uygulama fikri:** 4 iç içe döngü (x, y, s, t) yerine yalnızca çekirdek
elemanları üzerinde döngü kurulur; her (s,t) için *tüm görüntünün kaydırılmış
kopyası* `w(s,t)` ile çarpılıp toplanır. Bu, formülün terim terim okunmasıdır
ve NumPy ile vektörleştirilir. Karmaşıklık: `O(MN·mn)`.

### 2.2 Sınır işleme (border handling)
Görüntü dışındaki `f(x+s, y+t)` değerleri nasıl tanımlanır?
`reflect101` (OpenCV varsayılanı): `…c b | a b c d | c b…`.
Sıfır doldurma kenarlarda yapay karanlık ve sahte kenar üretir.

### 2.3 Ayrılabilir (separable) filtreler
Gauss ve kutu çekirdekleri `w = k_y · k_xᵀ` şeklinde yazılabilir → iki adet
1-B geçiş. Piksel başına maliyet `m·n` yerine `m+n` (5×5 için 25 → 10).

### 2.4 Gauss filtresi
$G(x)=e^{-x^2/2\sigma^2}$, toplamı 1 olacak şekilde normalize. Çekirdek
boyu `2⌈3σ⌉+1` (±3σ, alanın %99.7'si). **Not:** OpenCV `σ ≤ 0` ve küçük
çekirdeklerde Gauss örneklemek yerine sabit binom katsayıları kullanır
(testte belgelendi).

### 2.5 Medyan filtresi (doğrusal olmayan, sıra istatistiği)
Pencere içindeki değerlerin medyanı. Tuz-biber gürültüsünü siler, kenarları
ortalama filtresi kadar bulanıklaştırmaz.

### 2.6 Laplace ve keskinleştirme
$\nabla^2 f = f(x+1,y)+f(x-1,y)+f(x,y+1)+f(x,y-1)-4f(x,y)$,
keskinleştirme $g = f + c\,\nabla^2 f$, merkez katsayı negatif olduğu için `c = -1`.

### 2.7 Unsharp masking / high-boost
$\text{mask} = f - G_\sigma * f$, $g = f + k\cdot\text{mask}$.
`k = 1`: unsharp masking, `k > 1`: high-boost. Projede harf kenarlarını
belirginleştirmek için kullanılıyor (`unsharp_sigma=1.5`, `unsharp_amount=1.0`).

### 2.8 Sobel gradyanı
$g_x$ = sütun yönünde türev, $g_y$ = satır yönünde türev,
$M=\sqrt{g_x^2+g_y^2}$ (veya yaklaşık $|g_x|+|g_y|$), yön $\alpha=\operatorname{atan2}(g_y,g_x)$.
**Kenar, gradyana diktir.**
**Dikkat (soru gelebilir):** Gonzalez kitabında `x` satır eksenidir; biz
bilgisayarlı görü kuralını (x = sütun) kullandık, böylece sonuçlar
`cv2.Sobel(dx=1)` ile birebir aynı.

---

## 3. Sırt tespiti (`pipeline/spine_detection.py`) — projenin ana katkısı

**Fikir:** Komşu kitap sırtlarını, uzun, birbirine paralel ve (neredeyse)
dikey yoğunluk kenarları ayırır. Sırt üzerindeki yazılar da kenar üretir ama
bunlar kısa ve dağınıktır.

### A. Eğim tahmini (global deskew)
1. Sobel ile $g_x, g_y$, büyüklük $M$, yön $\alpha$.
2. $\alpha$ ve $\alpha+180°$ aynı kenarı gösterir → yön `[-90°, 90°)` aralığına katlanır.
3. Güçlü pikseller (M > 85. yüzdelik) için **büyüklük ağırlıklı yön histogramı**
   (±25°, 0.5° kutular), 1-B Gauss ile yumuşatılır, tepe noktası = raf eğimi.
4. Görüntü bu açıyla döndürülür (`bound_rotation`: köşeler kesilmesin diye tuval büyütülür).
   Döndürmeden gelen boş bölgeler `valid` maskesiyle işaretlenir ve yok sayılır.

Çıktı: `04b_tilt_histogram.png`.

### B. Güçlü ve dikey kenarlar (renkli gradyan)
`|g_x| > T` **ve** `|g_x| > 2·|g_y|` (gradyan yatay ⇒ kenar dikey).

**Gradyan gri görüntüden değil renkli görüntüden hesaplanır** (`color_sobel`):
B, G, R kanallarının her biri ayrı ayrı yumuşatılıp Sobel'den geçirilir; her
pikselde gradyan büyüklüğü en fazla olan kanalın $(g_x, g_y)$ değeri alınır.
**Neden?** Gri dönüşüm üç kanalı tek sayıya indirir ve bilgi kaybeder:
kırmızı (232, 26, 40) ve yeşil (60, 120, 20) sırtların ikisi de
$Y \approx 90$ verir. Gri görüntüde aralarında kenar yoktur. Bu hata sentetik
testte bulundu (Windows'ta 12 kitaptan 8'i bulunuyordu); düzeltmeyle sırt bulma
oranı 0.87 → 0.97, top-1 0.79 → 0.87 oldu. Eğim tahmini (A) gri görüntüde
kalır, çünkü orada tüm kenarlardan oylama yapılır ve birkaç kayıp kenar sonucu
değiştirmez.

### C. Uzun dikey çizgiler
Dikey kenar haritası, boyu yüksekliğin %6'sı olan **dikey kutu filtresiyle**
(1 sütun × L satır) ortalanır: sonuç, o noktanın üstünde/altında dikey kenar
piksellerinin **yoğunluğudur**. Yoğunluk ≥ 0.55 olan yerler “uzun çizgi”dir.
*Doğrusal filtre + doğrusal olmayan eşik.* (Morfoloji dersinden sonra bunu
dikey çizgi yapı elemanıyla **açma (opening)** işlemiyle karşılaştıracağız.)

### D. Sütun izdüşüm profili
`profile(x)` = x sütununun geçerli yüksekliğinin ne kadarını uzun çizgiler kaplıyor.
1-B Gauss ile yumuşatılır; **tepe noktaları = sırt sınırları**.
Tepe bulma: yerel maksimum + `peak_rel_height` eşiği + birbirine en az
`min_spine_width` uzaklık (greedy non-maximum suppression).
Çıktı: `07b_profile.png`.

### E–F. Fazla bölmenin giderilmesi (baskın renk)
Sorun: büyük yazıların taban/tavan çizgileri de uzun dikey kenar gibi görünüp
bir kitabı ikiye bölüyor. Çözüm: komşu iki parçanın **baskın rengi** aynıysa ve
aradaki sınır zayıfsa sınır silinir.
Baskın renk = her kanalda **histogramın tepe noktası (mod)**, 32 kutu.
**Neden ortalama değil?** Yazı sırtın küçük bir kısmını kaplar; mod arka plan
rengini verir, ortalama ise yazı rengine kayar.

### G. Dikey sınırlar (kitabın üstü/altı)
Yatay kenarların satır izdüşümü; üst yarıda genişliğin ≥%60'ını kaplayan
**ilk** satır = kitabın üstü, alt yarıda **son** satır = altı.
(En güçlü satır değil, en dıştaki: büyük harflerin vuruşları da güçlüdür ama
sırtın içindedir.)

### H. Boş bölgelerin elenmesi
İçinde neredeyse hiç kenar olmayan (yazısız) bölgeler kitap sayılmaz
(raf kenarlarındaki boş alan).

### Son: orijinal koordinatlara dönüş
`T = R · S` (ölçekleme sonra döndürme), köşeler `T⁻¹` ile orijinal görüntüye taşınır.

**Literatürle ilişkisi:** Tsai vd. (2011) ve Talker & Moses (2014) de sırtları
uzun doğru parçalarından bulur (Canny + Hough). v2'de B–D adımlarını
Canny + Hough ile değiştirip iki yöntemi karşılaştıracağız (yönergenin
“en az bir alternatif yöntemi karşılaştır” maddesi).

---

## 4. Geometrik düzeltme (`pipeline/rectification.py`, `ip/geometry.py`) — W4

### 4.1 Ters eşleme (inverse mapping)
Çıktının her pikseli $(u,v)$ için kaynağı hesaplanır: $(x,y)=T^{-1}(u,v)$.
İleri eşleme deliklere ve çakışmalara yol açar.

### 4.2 Bilineer interpolasyon
$f(x,y)\approx(1-a)(1-b)f_{00}+a(1-b)f_{01}+(1-a)b\,f_{10}+ab\,f_{11}$,
$a,b$ kesirli kısımlar. En yakın komşu daha hızlı ama tırtıklı.

### 4.3 Döndürme matrisi
$$\begin{bmatrix}\alpha & \beta & (1-\alpha)c_x-\beta c_y\\ -\beta & \alpha & \beta c_x+(1-\alpha)c_y\end{bmatrix},\ \alpha=s\cos\theta,\ \beta=s\sin\theta$$
y ekseni aşağı baktığı için pozitif açı ekranda saat yönünün tersidir.

### 4.4 Homografi (projektif dönüşüm)
4 nokta çifti → her biri 2 denklem → 8×8 doğrusal sistem $A\mathbf h=\mathbf b$.
Sırt dörtgeni dik bir dikdörtgene eşlenir. v1'de dörtgenler döndürülmüş
dikdörtgen olduğu için bu bir döndürme+ölçeklemeye indirgenir; ama aynı kod
v2'de perspektifi ve eğik duran kitapları da düzeltecek.

**Neden doğrudan orijinalden?** Her warp interpolasyon yapar ve biraz
bulanıklaştırır. Orijinal → düzeltilmiş tek adımda yapılır, tam çözünürlük korunur.
Sırt genişliği (döndükten sonra satır yüksekliği) en az 96 piksel olacak
şekilde ölçeklenir (Tesseract'ın iyi çalıştığı aralık).

### 4.5 ±90° döndürme
Sırt yazısı yukarıdan aşağı (İngilizce kitaplarda yaygın) ya da aşağıdan
yukarı (birçok Türkçe/Avrupa kitabında) yazılır. İkisi de denenir.
`np.rot90` sadece indisleri yer değiştirir → **interpolasyon hatası yoktur**.

---

## 5. Metin iyileştirme (`pipeline/text_enhance.py`)

| Adım | İşlem | Neden |
|---|---|---|
| a | 3×3 medyan | JPEG/tuz-biber gürültüsü, kenarları korur |
| b | CLAHE | yerel kontrast; tek fotoğrafta hem koyu hem açık sırtlar var |
| c | unsharp masking | harf kenarlarını keskinleştirir |
| d | Otsu eşikleme | otomatik ikili görüntü |
| e | negatif (gerekirse) | Tesseract koyu yazı / açık arka plan bekler |
| f | beyaz kenar boşluğu | Tesseract'ın sayfa analizine yardım eder |

### 5.1 Histogram eşitleme (W5–7)
$s_k=(L-1)\sum_{j=0}^{k}p_r(r_j)$ — ölçeklenmiş kümülatif dağılım.
Test: ders slaytındaki 3-bit örnek (`n_k = 790, 1023, …` → `s_k = 1,3,5,6,6,7,7,7`)
birebir doğrulanıyor (`test_equalization_textbook_example`).
OpenCV formülü `cdf_min`'i çıkardığı için koyu uçta küçük fark olabilir.

### 5.2 CLAHE (yerel, kontrast sınırlı eşitleme)
1. Görüntü karolara bölünür (döndürülmüş şeritte 2×8).
2. Her karonun histogramı `clip_limit · (karo piksel sayısı / L)` değerinde
   kırpılır, fazlalık tüm kutulara eşit dağıtılır → CDF'nin eğimi sınırlanır,
   düz bölgelerdeki gürültü aşırı büyütülmez.
3. Karo sınırları görünmesin diye her piksel, en yakın 4 karo merkezinin
   dönüşümlerinden **bilineer interpolasyonla** hesaplanır.

### 5.3 Otsu
Sınıflar arası varyansı maksimize eden k:
$$\sigma_B^2(k)=\frac{[m_G P_1(k)-m(k)]^2}{P_1(k)[1-P_1(k)]}$$
Hepsi histogramdan hesaplanır: `O(MN + L)`.

### 5.4 Polarite (negatif)
Şeridin çerçevesinde arka plan baskındır. İkili görüntüde çerçevenin
çoğu koyuysa (açık yazı / koyu sırt) $s = L-1-r$ uygulanır.

---

## 6. OCR (`pipeline/ocr.py`) — harici bileşen

Tesseract 5 (LSTM tabanlı satır tanıyıcı). **OCR'ı biz yazmadık**; katkımız
öncesi (bulma, düzeltme, iyileştirme) ve sonrası (yön seçimi, eşleştirme).
Her iki yön için skor = Σ (güven/100 × kelimedeki alfanümerik karakter sayısı).
Ters yazı az ve düşük güvenli kelime üretir → bu skor yön sınıflandırıcı gibi çalışır.
`--psm 6` = tek blok metin. Dil: `eng+tur`.

---

## 7. Eşleştirme (`pipeline/matching.py`)

**Levenshtein mesafesi** (dinamik programlama):
$D[i][j]=\min(D[i-1][j]+1,\ D[i][j-1]+1,\ D[i-1][j-1]+[a_i\ne b_j])$
Benzerlik $= 1 - d/\max(|a|,|b|)$.

Üç skor, sonuç en büyüğü:
- **full:** tüm metinle benzerlik (sırtta yalnız başlık varsa)
- **partial:** metnin başlık uzunluğundaki en iyi penceresi (başlık + yazar + yayınevi)
- **token:** sorgunun her kelimesi için en iyi OCR kelimesi (kelime sırası/bölünmesi)

Normalizasyon: küçük harf, Türkçe karakterleri ASCII'ye katlama (ç→c, ı→i …),
harf/rakam dışını silme. Eşik `match_threshold = 0.55`; altındaysa “bulunamadı”.

---

## 8. Değerlendirme metrikleri (`evaluation.py`)

| Metrik | Tanım | Neden |
|---|---|---|
| Precision / Recall | Bulunan sırt, eşleşmemiş bir gerçek sırtla IoU ≥ 0.5 ise TP | Bölütleme kalitesi |
| IoU | çokgenler maske olarak çizilip AND / OR | bölge örtüşmesi |
| Başlık CER | normalize başlık ile OCR metninin en iyi penceresi arasındaki edit mesafesi / başlık uzunluğu | OCR kalitesi |
| Top-1 / Top-3 | gerçek kitap ilk k sıradaysa başarı | uygulamanın asıl amacı |
| Süre | aşama bazında saniye | yönergedeki “processing time” |

**Not:** MSE/PSNR/SSIM bu problemde birincil metrik değil (referans “temiz”
görüntümüz yok); sentetik deneylerde iyileştirme adımı için ek analiz olarak
kullanılabilir.

---

## 9. Muhtemel hoca soruları (kendini test et)

1. Korelasyon ile konvolüsyon arasındaki fark nedir? Kodda hangisini kullandın, neden fark etmiyor?
2. Neden küçültmeden önce Gauss uyguladın? σ nasıl seçildi?
3. Eğim histogramında neden yön açılarını 180°'ye göre katladın?
4. Sobel'de gx ile gy'nin farkı ne, dikey kenar neden |gx| büyük demek?
5. Kutu filtresi + eşik neden uzun çizgileri seçiyor? Kutu filtresi tek başına neden yetmez? (İpucu: doğrusal filtrenin sütun ortalaması, orijinalin sütun ortalamasıyla aynıdır.)
6. Baskın renk için neden ortalama değil de histogram modu?
7. Ters eşleme neden ileri eşlemeden iyidir?
8. Bilineer interpolasyon formülünü yaz. 4 komşunun ağırlıkları neden toplamı 1?
9. Homografi için neden 4 nokta gerekir?
10. CLAHE'de “clip limit” ne işe yarar? Global eşitlemeye göre avantajı?
11. Otsu formülünü açıkla; neden histogramdan hesaplanabiliyor?
12. Tesseract'a neden ikili görüntü veriyorsun? Gri görüntü hangi durumda daha iyi?
13. Levenshtein'in karmaşıklığı nedir? “partial” skor neden gerekli?
14. Scratch ile OpenCV arasındaki hız farkı neden var? (C++, SIMD, sabit nokta aritmetiği)
15. Kenarları neden gri değil renkli görüntüde arıyorsun? Gri dönüşümde hangi bilgi kaybolur? Örnek ver.
