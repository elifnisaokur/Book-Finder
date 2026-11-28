# Yol Haritası

## Durum (v1 — 27.11.2026)
- [x] Sıfırdan IP kütüphanesi (`ip/`) + OpenCV'ye karşı 17 birim testi
- [x] Uçtan uca çalışan sistem: tespit → düzeltme → iyileştirme → OCR → eşleştirme → işaretleme
- [x] Sentetik veri üreticisi (10 bozulma koşulu) ve değerlendirme betiği
- [x] Etiketleme aracı (`scripts/annotate.py`)
- [ ] **Gerçek fotoğraf veri seti** ← en acil iş (aşağıdaki protokol)

### Sentetik sonuçlar (3 görüntü × 12 kitap / koşul, scratch backend)

v1.1 = renkli gradyan düzeltmesi sonrası (28.11.2026). Parantez içi: v1.

| koşul | precision | recall | başlık CER | top-1 | süre (s) |
|---|---|---|---|---|---|
| clean | 1.00 (0.97) | 1.00 (0.94) | 0.02 | 1.00 (0.94) | 7.2 |
| tilt 5° / 12° | 1.00 / 0.95 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 | ~8 |
| illum 0.5 | 0.90 | 1.00 | 0.00 | 1.00 (0.94) | 8.5 |
| dark gamma | 0.95 | 0.97 | 0.00 | 0.97 (0.92) | 7.8 |
| noise σ=15 / 30 | 1.00 / 1.00 | 1.00 / 1.00 | 0.07 / 0.44 | 0.94 / 0.61 | 9 / 19 |
| blur σ=1.5 / 3 | 0.85 / 0.84 | 0.94 / 0.86 | 0.09 / 0.50 | 0.86 / 0.42 | ~7 |
| combined | 0.88 | 0.97 | 0.11 | 0.89 (0.69) | 12.2 |
| **ALL** | **0.93 (0.87)** | **0.97 (0.87)** | 0.12 | **0.87 (0.79)** | 9.4 |

Gözlemler (rapora girecek):
- **Bulanıklık en zayıf nokta:** σ=3'te OCR çöküyor (CER 0.59). → Deney: unsharp `k` artırma / Laplace keskinleştirme.
- **Gürültü OCR süresini 3 katına çıkarıyor** (Tesseract gürültüyü yazı sanıp uğraşıyor). → Deney: medyan 5×5, Otsu öncesi Gauss.
- **Farklı renkli ama aynı parlaklıktaki komşu kitaplar** gri görüntüde ayırt edilemiyordu → renkli gradyanla çözüldü (v1.1).
- **Aynı renkli komşu kitaplar** baskın renk birleştirmesinde yanlışlıkla birleşebiliyor.
- Kalan zayıflık artık tespit değil, **OCR**: gürültü σ=30 ve bulanıklık σ=3'te kitaplar bulunuyor ama okunamıyor.
- Süre: OCR ≈ %75. Scratch tespit 1.35 s, OpenCV 0.30 s.

Sentetik veri sadece kontrollü deney içindir; asıl sonuçlar gerçek fotoğraflarla raporlanmalı.

---

## Gerçek veri toplama protokolü (sen yapacaksın)
Hedef: **en az 30–40 fotoğraf**, her birinde 8–20 kitap.

| Grup | Adet | Açıklama |
|---|---|---|
| normal | 10 | karşıdan, iyi ışık, kitaplar dik |
| açı | 6 | ~15°–30° yandan / aşağıdan çekim (perspektif) |
| eğim | 4 | telefonu bilerek 5°–15° eğik tut |
| ışık | 6 | loş oda, tek yönden lamba, pencere karşısı (parlama) |
| eğik kitaplar | 4 | birbirine yaslanmış kitaplar |
| zor | 4–6 | ince kitaplar, aynı renk seri kitaplar, yatay kitap içeren raf |

Kurallar:
- Çözünürlüğü kaydet (telefon modeli + MP). Orijinal JPG'yi değiştirme, `data/real/<grup>/` altına koy.
- Her foto için `python scripts/annotate.py data/real/<grup>/<ad>.jpg` ile 4 köşe + başlık + yazar gir.
- Kendi kitapların ya da kütüphane rafları (izin alarak) olabilir; içinde insan yüzü olmasın.
- Türkçe ve İngilizce kitapları karıştır (OCR dil desteğini test eder).

Hazır veri seti seçeneği: Llabrés vd. (2024) Barselona'daki bir halk kütüphanesinden
etiketli raf görüntüleri yayınlamış (bkz. `LITERATURE.md`). Lisansı uygunsa ikinci
bir değerlendirme kümesi olarak kullanılabilir.

---

## Planlanan iyileştirmeler (derste konu işlendikçe)

| Gelecek ders konusu | Projedeki karşılığı | Karşılaştırma deneyi |
|---|---|---|
| Frekans alanı (DFT, alçak/yüksek geçiren) | yön tahmini için FFT spektrumu; bulanıklık için yüksek geçiren / homomorfik filtre (aydınlatma: f = i·r) | Sobel histogramı vs. FFT yönü |
| Morfoloji (aşındırma, genişletme, açma, kapama) | uzun çizgi için dikey yapı elemanıyla **açma**; ikili metinde gürültü temizliği | kutu+eşik vs. açma |
| Kenar tespiti (Canny) + Hough dönüşümü | **v2 sırt tespiti**: doğru parçaları, eğik kitaplar için her sınıra ayrı çizgi | v1 profil vs. v2 Hough (P/R/IoU) |
| Bölütleme (uyarlamalı eşik, bölge büyütme) | Otsu yerine uyarlamalı (adaptive) eşik | Otsu vs. adaptive (CER) |
| Renk görüntü işleme (HSV) | baskın renk için RGB yerine HSV ton (hue) | RGB vs. HSV birleştirme hatası |

Diğer: çok raflı fotoğraflarda raf tahtalarını yatay profil ile bulup her rafı ayrı işleme; yatay duran kitaplar (Yu vd. 2015).

## Rapor için deney listesi
1. Bozulma koşulları tablosu (sentetik + gerçek gruplar) — `scripts/evaluate.py`
2. İyileştirme yöntemi karşılaştırması: `--enhancement none|stretch|equalize|clahe` ve `--no-binarize`
3. Tespit: v1 (profil) vs. v2 (Hough)
4. Backend: scratch vs. OpenCV (süre + çıktı farkı)
5. Hata analizi: başarısız örneklerin ara çıktılarıyla (`outputs/<run>/spines/`)

## Takvim önerisi
| Hafta | İş |
|---|---|
| 1 (şimdi) | Gerçek fotoğraflar + etiketleme; v1'i gerçek veride çalıştır |
| 2 | Hata analizi, iyileştirme deneyleri; literatür bölümü taslağı |
| 3 | Canny/Hough & morfoloji dersleri sonrası v2 tespit |
| 4 | Tüm deneyler, tablolar, şekiller |
| 5 | Rapor (≥15 sayfa) + sunum + canlı demo provası |
