# Veri kümeleri

TurkReviews `sample`, ticari olmayan araştırma kapsamında MVP için koşullu olarak seçildi. SentiTurca `e-commerce` alternatif olarak kaydedildi.

Bir aday kullanılmadan veya dağıtılmadan önce yayıncı, kaynak bağlantısı, verinin toplanma biçimi, lisans bağlantısı ve kullanım ya da yeniden dağıtım koşulları burada kaydedilir. İşverene ait tescilli veya kurum içi veri kullanılmaz.

Her aday için yorum metnini taşıyan kaynak sütun kaydedilir. Sütun adı farklıysa ileride ayrı bir dönüşümle `feedback_text` alanına eşlenir ve çıktı ayrı bir dosyaya yazılır. Kaynak dosya korunur.



## Dataset Candidates

| Dataset | Source | License | Labels | Status |
|---|---|---|---|---|
| Turkish Product Reviews | Hugging Face / GitHub | CC BY-SA 4.0 (repository claim; HF unknown) | Positive / Negative | Under review |
| Turkish User Reviews | UCI | CC BY 4.0 | No verified sentiment labels | Under review |
| TurkReviews `sample` | Hugging Face / Külliyat | CC BY-NC-SA 4.0 (declared for the compilation) | 1–5 stars, product categories | Conditionally selected for non-commercial research |
| SentiTurca `e-commerce` | [Hugging Face / Turkish NLP Suite](https://huggingface.co/datasets/turkish-nlp-suite/SentiTurca) | CC BY-SA 4.0 (dataset card metadata) | 1–5 stars | Alternative. Provenance and usage terms to be reviewed before use |
| Turkish Sentiment Analysis Dataset | Hugging Face / winvoker | CC BY-SA 4.0 (declared) | Positive / Negative / Neutral | Under review |
| Turkish ABSA | Hugging Face / STNM-NLPhoenix | Apache 2.0 (declared) | Aspect-based sentiment | Under review |
| Yildizsezar Turkish Reviews | Hugging Face / ilkayO | CC BY-NC 4.0 (declared) | 1–5 stars | Under review |


## Turkish Product Reviews — License Review

### Source
- Creator: Fatih Barmanbay
- Original repository: https://github.com/fthbrmnby/turkish-text-data
- Hugging Face: https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews

### Dataset Information
- Language: Turkish
- Total records: 235,165
- Positive: 220,284
- Negative: 14,881
- Fields: sentence, sentiment
- Labels: 0 = negative, 1 = positive
- Original train/validation/test split: Not provided

### Licensing and Provenance
- Repository license claim: CC BY-SA 4.0
- Hugging Face license metadata: unknown
- Original review sources: Not sufficiently documented
- Collection permissions: Not verified
- Personal data review: Not yet performed

### Decision
Status: UNDER REVIEW

The dataset has useful sentiment labels, but provenance
and redistribution permissions require further review.

Do not download, redistribute, or commit the raw dataset
until the usage decision is documented.



## TurkReviews

### Seçim gerekçesi ve sınırlamalar

`sample` Türkçe e-ticaret yorumları içeriyor ve 50.000 kayıtla yerel baseline ve Transformer deneyleri için yönetilebilir bir kapsam sunuyor. Yıldız başına dengeli örnekleme sınıf bazında karşılaştırmayı, ürün bazında ayrık bölümler ve tekrar alanları ise veri sızıntısı denetimini destekliyor. [Yapılandırma ve bölümler](https://huggingface.co/datasets/kulliyat/TurkReviews#configurations-and-splits)

Yıldız puanı, metnin duygusu için dolaylı bir etikettir. Yıldızlara göre dengeli örneklem, doğal yorum dağılımını temsil etmez. Yayıncının tekrar denetimine rağmen kısa, aynı metinler birden fazla bölümde bulunabilir. Erişim koşulları, yorumlar üzerindeki üçüncü taraf hakları ve kişisel bilgi maskelemesinin kapsamı kullanım kararını sınırlar. [Bölümleme](https://huggingface.co/datasets/kulliyat/TurkReviews#how-the-splits-were-made) · [Erişim ve lisans](https://huggingface.co/datasets/kulliyat/TurkReviews#access-licence-and-takedown)

### Kaynak ve yapılandırma

Külliyat'ın veri kartı, Kasım 2026'da 12 e-ticaret sitesinin herkese açık ürün sayfalarından derlenen Türkçe yorumları tanımlıyor. `sample`, `balanced` yapılandırmasının 50.000 kayıtlık bir alt kümesi. Veri kartında eğitim için 40.000, doğrulama için 5.000 ve test için 5.000 kayıt belirtiliyor. Eğitim bölümünde her yıldız puanından 8.000 kayıt var. [Hugging Face veri kartı](https://huggingface.co/datasets/kulliyat/TurkReviews#configurations-and-splits)

### Lisans ve erişim

8 Aralık 2026'da kontrol edilen veri kartı, erişimin form üzerinden kısıtlandığını (gated) ve derlemenin ticari olmayan araştırma amaçlı CC BY-NC-SA 4.0 ile yayımlandığını belirtiyor. Lisans derlemeyi, etiketleri ve veri bölümlerini kapsıyor. Kaynak sitelerdeki kullanıcı yorumları için geçerli haklara ve mevzuata uyma sorumluluğu kullanıcıya ait. Creative Commons koşulları atıf, gayriticari kullanım ve uyarlama paylaşılırsa aynı lisansla paylaşımı içeriyor. Yayıncı, veri setini kullanan çalışmaların veri kartındaki `oksuz2026turkreviews` kaydını kullanmasını istiyor. [Veri kartının erişim ve lisans bölümü](https://huggingface.co/datasets/kulliyat/TurkReviews#access-licence-and-takedown) · [Creative Commons lisans özeti](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Ham yorumlar GitHub'a yüklenmez, loglara yazılmaz ve proje kapsamında yeniden dağıtılmaz. Yayıncı kişisel bilgi maskelemesinin kural tabanlı olduğunu ve metindeki kişi adlarının maskelenmediğini belirtiyor. [Veri kartının maskeleme bölümü](https://huggingface.co/datasets/kulliyat/TurkReviews#personal-information-in-review-texts-is-masked)

### Yerel envanter ve keşif

| Bölüm | Yerel dosya | Boyut (bayt) | Parquet kayıt sayısı | SHA-256 |
|---|---|---:|---:|---|
| train | `data/raw/train/train-00000-of-00001.parquet` | 2.268.038 | 40.000 | `8f9f9b90d68199a6eb733c68fbe08ccb49580c9575ef9a9ab20aa073048123ff` |
| validation | `data/raw/validation/validation-00000-of-00001.parquet` | 318.958 | 5.000 | `e655f9eda75413523a5c1ad0eea5dcb451370c3126700aa43993e30d7e407f61` |
| test | `data/raw/test/test-00000-of-00001.parquet` | 316.974 | 5.000 | `2c9a4b838293343bb1e16d711a752b0a009cbcf5e26dbd19cd59656f3a4e32e2` |

Üç dosyanın adı, boyutu, kayıt sayısı ve SHA-256 değeri, yayıncının daha önce doğrulanan `sample` manifestiyle eşleşiyor. Git üç dosyayı da `data/raw/` kuralıyla yok sayıyor. Hugging Face dosya listesi kaynak dosyaları `82d6f85fe94bdb350c0a217c75c08cf4d295785f` değişikliğiyle ilişkilendiriyor. İlk yerel indirmelerin ref ve erişim kayıtları doğrulanmadı. [Yayıncı manifesti](https://huggingface.co/datasets/kulliyat/TurkReviews/blob/main/manifest.json) · [Kaynak dosya listesi](https://huggingface.co/datasets/kulliyat/TurkReviews/tree/main/sample)

- Depo kökündeki `sample_feedback.csv` Git tarafından yok sayılan ayrı bir yerel dosya. TurkReviews ile bağlantısı doğrulanmadı.
- `scripts/explore_dataset.py` train için yorum ve puan kalitesini, sınıf dağılımlarını, tekrarları ve etiket çelişkilerini raporlar. Ortak hazırlama işlevleriyle temizleme kaybını bellekte hesaplar. Validation ve testten yalnızca metin sütununu okuyarak novel-text satır sayılarını çıkarır. Çıktı yalnızca toplu metrikler içerir.

### Veri hazırlama öncesi

Yayıncının bölümlerini koru ve eğitimden önce [veri hazırlama sözleşmesindeki](data_preparation.md) bölümler arası sızıntı denetimini uygula. TF-IDF sözlüğünü ve diğer veriden öğrenilen dönüşümleri yalnızca eğitim bölümüyle uyarla. [Veri kartının bölümleme açıklaması](https://huggingface.co/datasets/kulliyat/TurkReviews#how-the-splits-were-made)
