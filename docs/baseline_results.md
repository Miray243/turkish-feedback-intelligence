# DummyClassifier referans deneyi

Veri kümesi, ticari olmayan araştırma kapsamında kullanılan [TurkReviews `sample`](datasets.md#turkreviews) yapılandırmasıdır. Yıldız puanlarından türetilen duygu etiketleri zayıf etiketlerdir. Deney scikit-learn **1.10.0** ile çalıştırıldı.

| Bölüm | Toplam | negative | neutral | positive |
|---|---:|---:|---:|---:|
| Hazırlanmış train | 38.049 | 15.676 | 7.578 | 14.795 |
| Full validation | 5.000 | 2.000 | 1.000 | 2.000 |
| Novel-text validation | 4.684 | 1.948 | 938 | 1.798 |

`DummyClassifier(strategy="most_frequent")` yalnızca hazırlanmış train üzerinde fit edildi. Train'in çoğunluk sınıfı `negative` olduğu için model her yorumda bu sınıfı tahmin eder. Novel-text validation, temizleme öncesindeki train'de görülmeyen normalleştirilmiş metinlerden oluşur. Test bölümü nihai değerlendirme için ayrıldı.

Accuracy doğru tahminlerin oranıdır. Macro-F1, `negative`, `neutral` ve `positive` sınıflarının F1 değerlerine eşit ağırlık verir. F1'in tanımsız olduğu sınıflar için `zero_division=0` kullanıldı.

| Bölüm | Accuracy | Macro-F1 |
|---|---:|---:|
| Full validation | 0.4 | 0.19047619047619047 |
| Novel-text validation | 0.41588385994876176 | 0.1958182549256132 |

Deneyi depo kökünden `python scripts/train_baseline.py` ile çalıştır. Sonraki modellerin seçim ölçütü novel-text validation Macro-F1'dir.
