# Sentiment baseline deneyleri

Veri kümesi, ticari olmayan araştırma kapsamında kullanılan [TurkReviews `sample`](datasets.md#turkreviews) yapılandırmasıdır. Yıldız puanlarından türetilen duygu etiketleri zayıf etiketlerdir. Deney scikit-learn **1.10.0** ile çalıştırıldı.

| Bölüm | Toplam | negative | neutral | positive |
|---|---:|---:|---:|---:|
| Hazırlanmış train | 38.049 | 15.676 | 7.578 | 14.795 |
| Full validation | 5.000 | 2.000 | 1.000 | 2.000 |
| Novel-text validation | 4.684 | 1.948 | 938 | 1.798 |

`DummyClassifier(strategy="most_frequent")` yalnızca hazırlanmış train üzerinde fit edildi. Train'in çoğunluk sınıfı `negative` olduğu için model her yorumda bu sınıfı tahmin eder. Novel-text validation, temizleme öncesindeki train'de görülmeyen normalleştirilmiş metinlerden oluşur. Test bölümü nihai değerlendirme için ayrıldı.

Accuracy doğru tahminlerin oranıdır. Macro-F1, `negative`, `neutral` ve `positive` sınıflarının F1 değerlerine eşit ağırlık verir. F1'in tanımsız olduğu sınıflar için `zero_division=0` kullanıldı.

| Model | Bölüm | Kayıt | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| DummyClassifier | Full validation | 5.000 | 0.4 | 0.19047619047619047 |
| DummyClassifier | Novel-text validation | 4.684 | 0.41588385994876176 | 0.1958182549256132 |
| TF-IDF + Logistic Regression | Full validation | 5.000 | 0.7196 | 0.6368972893043722 |
| TF-IDF + Logistic Regression | Novel-text validation | 4.684 | 0.715200683176772 | 0.6324526757727194 |

Logistic Regression'ın novel-text validation Macro-F1 değeri, DummyClassifier'a göre **43,66 yüzde puan** daha yüksek. Bu fark iki Macro-F1 değerinin farkının 100 ile çarpılmasıyla hesaplandı. Sonuçlar validation bölümlerine aittir. Nihai test değerlendirmesi henüz yapılmadı.

## TF-IDF + Logistic Regression Pipeline

| Adım | Hiperparametreler |
|---|---|
| `tfidf` | `ngram_range=(1, 2)`, `min_df=2`, `max_features=50000` |
| `classifier` | `max_iter=1000`, `alpha=1.0`, `solver="lbfgs"` |

Pipeline ham `feedback_text` alır. Eğitimde TF-IDF sözlüğü ve IDF ağırlıkları train metinlerinden öğrenilir. Logistic Regression bu özelliklerle fit edilir. Tahminde validation metinleri aynı sözlük ve IDF değerleriyle dönüştürülür.

## Logistic Regression confusion matrix

Satırlar gerçek sınıfları, sütunlar tahminleri gösterir. Her iki eksende sıra `negative`, `neutral`, `positive`.

### Full validation

| Gerçek / Tahmin | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 1682 | 166 | 152 |
| neutral | 447 | 253 | 300 |
| positive | 205 | 132 | 1663 |

### Novel-text validation

| Gerçek / Tahmin | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 1648 | 158 | 142 |
| neutral | 435 | 233 | 270 |
| positive | 204 | 125 | 1469 |

Neutral recall, full validation'da 253/1.000 (**%25,30**), novel-text validation'da 233/938 (**%24,84**). Bu düşük recall deneyin bir sınırlamasıdır. Nedenleri henüz doğrulanmadı.

### Logistic Regression sınıf metrikleri

| Bölüm | Sınıf | Precision | Recall | F1-score | Support |
|---|---|---:|---:|---:|---:|
| Full validation | negative | 0.7207 | 0.8410 | 0.7762 | 2.000 |
| Full validation | neutral | 0.4592 | 0.2530 | 0.3262 | 1.000 |
| Full validation | positive | 0.7863 | 0.8315 | 0.8083 | 2.000 |
| Novel validation | negative | 0.7206 | 0.8460 | 0.7783 | 1.948 |
| Novel validation | neutral | 0.4516 | 0.2484 | 0.3205 | 938 |
| Novel validation | positive | 0.7810 | 0.8170 | 0.7986 | 1.798 |

### Novel validation hata ve confidence özeti

| Gerçek → Tahmin | Kayıt |
|---|---:|
| Negative → Neutral | 158 |
| Negative → Positive | 142 |
| Neutral → Negative | 435 |
| Neutral → Positive | 270 |
| Positive → Negative | 204 |
| Positive → Neutral | 125 |

| Grup | Kayıt | Ortalama confidence |
|---|---:|---:|
| Doğru tahminler | 3.350 | 0.744249 |
| Yanlış tahminler | 1.334 | 0.578939 |
| Neutral → Negative | 435 | 0.616104 |
| Neutral → Positive | 270 | 0.621785 |

Confidence, her kayıt için modelin verdiği en yüksek sınıf olasılığıdır. Olasılıkların kalibrasyonu henüz ölçülmedi. Yüksek confidence doğru tahmini garanti etmez.

### Manuel keşifsel hata analizi

`random_state=42` ile Neutral → Negative ve Neutral → Positive gruplarından beşer kayıt incelendi.

| Olası hata nedeni | Kayıt |
|---|---:|
| Possible label mismatch | 4 |
| Mixed sentiment | 3 |
| Context / negation | 2 |
| Ambiguous | 1 |

Kategoriler, manuel incelemede belirlenen öznel ve olası açıklamalardır. Yalnızca hatalı tahminlerden seçilen bu 10 kayıt üzerinden tüm veri kümesi için genelleme yapılamaz.

`evaluation.py` model nesnesi yerine gerçek etiketleri, tahminleri ve confidence analizi için sınıf olasılıklarını alır. Böylece sınıf metrikleri, confusion matrix ve hata özetleri farklı modellerle aynı değerlendirme akışı üzerinden hesaplanabilir. Hazırlanmış train ve validation dosyalarıyla deneyi depo kökünden `python scripts/train_logistic_regression.py` komutuyla çalıştır.

## Çalıştırma

Hazırlanmış train ve validation dosyaları yerindeyken depo kökünden çalıştır.

```powershell
python scripts/train_baseline.py
python scripts/train_logistic_regression.py
```

Model değerlendirme doğrulamasında 53 otomatik test geçti. Sonraki modellerin seçim ölçütü novel-text validation Macro-F1'dir.
