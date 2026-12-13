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

CSV şema doğrulaması, veri kalitesi analizi, bölümler arası sızıntı denetimi ve veri hazırlama tamamlandı. DummyClassifier çoğunluk sınıfı referansı full ve novel-text validation üzerinde doğrulandı. Sonraki aşama **TF-IDF + Logistic Regression baseline** geliştirmek. Model seçimi için **novel-text validation Macro-F1** kullanılacak. [Referans deney sonuçları](docs/baseline_results.md)

## Kurulum ve test

Depo kökünde Python 3.12 ile bir sanal ortam oluştur ve projeyi geliştirme bağımlılıklarıyla kur. PowerShell komutları aşağıda yer alıyor.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\python.exe -m pytest
```

## Veri denetimi ve hazırlama

TurkReviews `sample` dosyalarını [yerel veri envanterindeki](docs/datasets.md#yerel-envanter-ve-keşif) yollara yerleştir. Denetim, train, validation ve test bölümleri arasında ürün kimliğini, kaynakla birlikte yorum kimliğini, normalleştirilmiş yorum metnini ve tekrar grubu kimliğini karşılaştırır. Hazırlama betiği train ve validation dosyalarını okur ve toplu veri kaybı ile sınıf dağılımlarını raporlar.

```powershell
.\.venv\Scripts\python.exe scripts/audit_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py
.\.venv\Scripts\python.exe scripts/train_baseline.py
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
