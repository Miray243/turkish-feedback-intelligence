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

## Çalıştırma

Hazırlanmış train ve validation dosyaları yerindeyken depo kökünden çalıştır.

```powershell
python scripts/train_baseline.py
python scripts/train_logistic_regression.py
```

Baseline doğrulamasında 44 otomatik test geçti. Sonraki modellerin seçim ölçütü novel-text validation Macro-F1'dir.
