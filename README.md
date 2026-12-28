# Turkish Customer Feedback Intelligence

Türkçe müşteri geri bildirimleri için ölçülebilir bir duygu sınıflandırma sistemi. Proje, AI / ML Systems Engineer hedefi doğrultusunda güvenilir, ölçülebilir ve ölçeklenebilir sistemler geliştirme pratiği sağlar ve junior Applied AI, ML ve AI Backend Engineer rollerine hazırlığı destekler. Çalışmanın yaklaşık %70'i proje geliştirmeye, %30'u hedefli öğrenmeye ve bağımsız kodlama pratiğine ayrılır.

## MVP yol haritası

1. Veri kalitesini incele, ön işleme kurallarını belgele ve eğitim, doğrulama ve test bölümleri arasında veri sızıntısını denetle.
2. TF-IDF + Logistic Regression baseline'ını oluştur ve aynı veri bölümleri ile değerlendirme protokolünü kullanarak bir Transformer ile karşılaştır.
3. Makro F1, sınıf bazında metrikler ve hata analizi raporla. Çıkarım gecikmesini ölç ve donanım, girdi boyutu, batch boyutu ve ölçüm koşullarını kaydet.
4. FastAPI ile çıkarım servisi ve PostgreSQL ile veri kalıcılığı ekle. Birim ve entegrasyon testleriyle bileşenleri doğrula.
5. Docker, GitHub Actions, yapılandırılmış loglar ve temel gözlemlenebilirlik ekle. Loglarda ham yorum metni ve kişisel bilgi tutma.

Retrieval, konu sınıflandırması ve kaynaklı LLM özetleme ikinci aşamaya ertelendi.

## Mevcut durum

Veri hazırlama, sızıntı denetimi, baseline karşılaştırması ve üç epoch'luk DistilBERT eğitimi tamamlandı. **Novel-text validation Macro-F1** ölçütüne göre ikinci epoch'taki `checkpoint-4758` seçildi. Aynı 4.684 kayıtta DistilBERT, Logistic Regression'dan 63 fazla doğru tahmin yaptı. [Eğitim geçmişi ve hata karşılaştırması](docs/transformer_preparation.md#novel-validation-results)

| Model | Bölüm | Kayıt | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| DummyClassifier | Full validation | 5.000 | 0.4 | 0.19047619047619047 |
| DummyClassifier | Novel-text validation | 4.684 | 0.41588385994876176 | 0.1958182549256132 |
| TF-IDF + Logistic Regression | Full validation | 5.000 | 0.7196 | 0.6368972893043722 |
| TF-IDF + Logistic Regression | Novel-text validation | 4.684 | 0.715200683176772 | 0.6324526757727194 |
| DistilBERT | Novel-text validation | 4.684 | 0.7286507258753202 | 0.6725122813171108 |

Logistic Regression, novel-text validation Macro-F1'de DummyClassifier'ın **43,66 yüzde puan** üzerinde. Neutral recall full validation'da %25,30, novel-text validation'da %24,84. Bu düşük recall'ın nedenleri henüz doğrulanmadı. Bunlar validation sonuçlarıdır. Nihai test değerlendirmesi henüz yapılmadı.

Pipeline, TF-IDF ve sınıflandırıcıyı yalnızca train üzerinde fit eder. Validation metinleri eğitilmiş TF-IDF ile dönüştürülür. Hiperparametreler ve iki confusion matrix deney belgesinde yer alır. [Baseline deney sonuçları](docs/baseline_results.md)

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

## Kurulum ve test

Depo kökünde Python 3.12 ile bir sanal ortam oluştur ve projeyi geliştirme bağımlılıklarıyla kur. PowerShell komutları aşağıda yer alıyor.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\python.exe -m pytest
```

75 otomatik test geçti. Sentetik testler GPU ve internet bağlantısı gerektirmez. Gradyan karşılaştırması için PyTorch ve `transformer` grubundaki bağımlılıklar gerekir.

### DistilBERTurk GPU kapasite denemesi

CUDA destekli PyTorch kurulu ortamda isteğe bağlı bağımlılıkları yükle ve hazırlanmış train dosyasıyla aşağıdaki komutları çalıştır. Model ve tokenizer ilk kullanımda Hugging Face önbelleğine alınır.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[transformer]"
.\.venv\Scripts\python.exe scripts/smoke_test_transformer.py
```

### DistilBERT değerlendirmesi

Yerel checkpoint dizinini aşağıdaki komuta argüman olarak ver. Betik Logistic Regression'ı hazırlanmış train üzerinde eğitir ve iki modeli aynı novel validation satırlarında karşılaştırır. Terminalde yalnızca toplu sonuçlar gösterilir.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_transformer.py --checkpoint artifacts/transformer/full/run-vs3p8nd2/checkpoint-4758
```

### DistilBERTurk pilot eğitimi

İlk pilotta Trainer dört mikro batch'in ortalama loss değerlerini toplayarak hem raporlanan loss'u hem de gradyanları dört kat ölçekledi. Normalizasyon düzeltildikten sonra aynı 64 train ve 48 novel validation kaydıyla tek epoch tekrarlandı. Eğitim loss'u ilk çalıştırmada 4,402710, yeni çalıştırmada 1,100677 olarak ölçüldü. Her iki pilotta da dört AdamW güncellemesi gerçekleşti ve checkpoint yeniden yüklenince 48 tahminin tamamı doğrulandı. [Gradyan kontrolü ve pilot karşılaştırması](docs/transformer_preparation.md#gradient-accumulation-correction)

CUDA destekli PyTorch, `transformer` grubundaki paketler ve yerel Hugging Face önbelleğindeki model ile tokenizer gereklidir. Depo kökünden pilotu çalıştırmak için aşağıdaki komutu kullan.

```powershell
.\.venv\Scripts\python.exe scripts/train_transformer.py --mode pilot
```

Her çalıştırma `artifacts/transformer/pilot/` altında ayrı bir dizin oluşturur. [Pilot ölçümleri ve doğrulama yöntemi](docs/transformer_preparation.md#one-epoch-pilot)

## Veri denetimi ve hazırlama

TurkReviews `sample` dosyalarını [yerel veri envanterindeki](docs/datasets.md#yerel-envanter-ve-keşif) yollara yerleştir. Denetim, train, validation ve test bölümleri arasında ürün kimliğini, kaynakla birlikte yorum kimliğini, normalleştirilmiş yorum metnini ve tekrar grubu kimliğini karşılaştırır. Hazırlama betiği train ve validation dosyalarını okur ve toplu veri kaybı ile sınıf dağılımlarını raporlar.

```powershell
.\.venv\Scripts\python.exe scripts/audit_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py
.\.venv\Scripts\python.exe scripts/train_baseline.py
.\.venv\Scripts\python.exe scripts/train_logistic_regression.py
```

Hazırlama betiği `data/processed/` altında şu yerel dosyaları üretir:

| Dosya | İçerik |
|---|---|
| `train.parquet` | Geçerli kayıtlar. Çelişkili metin grupları çıkarılır ve kalan aynı metin–sentiment tekrarlarının ilk kaydı korunur. |
| `validation_full.parquet` | Geçerli validation kayıtları, kaynak sırası ve tekrarları korunarak. |
| `validation_novel.parquet` | Orijinal train'de aynı normalleştirilmiş metni bulunmayan geçerli validation kayıtları. |

Alan eşlemeleri, değerlendirme kuralları ve çıktı yazımıyla ilgili bilinen teknik borç [veri hazırlama sözleşmesinde](docs/data_preparation.md) kayıtlıdır.

## Veri erişimi ve lisans

TurkReviews erişimi form üzerinden kısıtlıdır. Yayıncı derlemeyi, etiketleri ve veri bölümlerini ticari olmayan araştırma amacıyla CC BY-NC-SA 4.0 altında yayımlar ve çalışmalarda atıf ister. Yorum metinleri için üçüncü taraf hakları ve geçerli mevzuat dikkate alınmalıdır. Ham ve işlenmiş veri dosyaları yerelde tutulur ve GitHub'a yüklenmez. [Veri kümesi ve lisans ayrıntıları](docs/datasets.md#lisans-ve-erişim)

## İlk CSV sözleşmesi

- Tek zorunlu sütun `feedback_text`. Ek sütunlar kabul edilir.
- Dosya virgülle ayrılır ve UTF-8 kodlaması kullanır. UTF-8 BOM kabul edilir.
- Eğitim için yıldız puanından duygu etiketi eşlemesi [veri hazırlama sözleşmesinde](docs/data_preparation.md#alanlar-ve-doğrulama) tanımlıdır.

Gerçek veri kümelerindeki sütun adları farklı olabilir. Ayrı bir eşleme ve dönüştürme adımı, proje sözleşmesine uygun türetilmiş çıktı üretir. Ham dosyalar korunur ve GitHub'a yüklenmez.
