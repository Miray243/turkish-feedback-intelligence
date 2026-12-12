# MVP veri hazırlama sözleşmesi

Kaynak, [TurkReviews `sample`](datasets.md#turkreviews) yapılandırmasıdır.

## Alanlar ve doğrulama

- Modelin tek girdisi `review_text` alanından türetilen `feedback_text` alanıdır. Metne Unicode NFC uygula, baştaki ve sondaki boşlukları kaldır, içteki ardışık boşluk karakterlerini tek bir boşluğa indir. Türkçe karakterleri, büyük/küçük harfleri, noktalama işaretlerini ve emojileri koru.
- Eksik, metin türünde olmayan ve normalizasyon sonrası boş kalan yorumları ayrı ayrı say ve raporla.
- Geçerli tam sayı `rating` değerlerini 1–2 → `negative`, 3 → `neutral`, 4–5 → `positive` olarak eşle. Bunlar zayıf etiketlerdir (weak labels). Yıldız puanı, metindeki duyguyu dolaylı olarak temsil eder ve metinle çelişebilir. Eksik puanları ve 1–5 aralığında geçerli bir tam sayıya karşılık gelmeyen değerleri ayrı ayrı say ve raporla. Geçersiz yorum veya puan içeren kayıtlardan eğitim örneği üretme.
- `product_id`, `source`, `review_id` ve `dup_group_id` alanlarını denetim için sakla. Model girdisine bu alanları ya da `rating` değerini ekleme.

## Bölümleme ve sızıntı denetimi

- Yayıncının train, validation ve test ayrımını koru. Bölüm çiftlerinin her birinde `product_id`, `(source, review_id)`, normalleştirilmiş `feedback_text` ve `dup_group_id` kesişimlerini denetle. Eksik tekrar grubu kimliklerini kesişim hesabından çıkar.
- Kimlik kapsamı TurkReviews `sample` yapılandırmasının aynı revizyonuyla sınırlıdır. Yayıncı, bir ürünün yorumlarını ortak bir `product_id` altında topladığını ve aynı tekrar grubundaki yorumlara ortak `dup_group_id` verdiğini belirtir. Denetim iki alanın bölüm genelinde ortak kimlik alanına ait olduğunu varsayar ve eşit kimlikleri doğrudan karşılaştırır. Bu denetim kimlik atamalarının doğruluğunu veya kimliklerin farklı revizyonlarda ve veri kümelerinde aynı anlamı koruduğunu doğrulamaz. Yorum kimliği kaynakla birlikte karşılaştırılır. [TurkReviews veri kartı](https://huggingface.co/datasets/kulliyat/TurkReviews#data-fields)
- Ham yorumları veya kimlikleri loglara yazmadan, sorunları bölüm ve tür bazında say. Train ve validation için geçerli metni veya puanı olmayan satırları çıkar.
- Train'de birden fazla sentiment taşıyan normalleştirilmiş metin gruplarının tüm geçerli satırlarını çıkar. Sonra kalan metin ve sentiment çiftlerinin kaynak sırasındaki ilk satırını koru. Kayıpları geçersiz girdi, çelişki ve tekilleştirme olarak ayrı say.
- Full validation geçerli satırların sırasını ve tekrarlarını korur. Novel-text validation, temizleme öncesindeki geçerli orijinal train metinlerinde bulunmayan metinleri seçer. Referans metinler puan uygunluğundan bağımsızdır.
- TF-IDF gibi veriden öğrenen dönüşümleri yalnızca hazırlanmış train üzerinde fit et. Model seçimi ve hiperparametre ayarı için novel-text validation **Macro-F1** kullan. Testi nihai değerlendirme için ayır. Nihai novel-text test referansı orijinal train ve validation bölümlerindeki geçerli normalleştirilmiş metinlerin birleşimidir.

## Dosyalar

Ham dosyaları `data/raw/` altında koru. İşlenmiş dosyaları bölüm bilgisiyle birlikte ayrı bir dizine (`data/processed/`) yaz. Ham ve işlenmiş verileri Git'e ekleme, GitHub'a yükleme veya CI çıktısı olarak yayımlama.

Depo kökünden `python scripts/prepare_dataset.py` komutu `train.parquet`, `validation_full.parquet` ve `validation_novel.parquet` dosyalarını üretir. Yalnızca train ve validation bölümleri okunur.

**Bilinen teknik borç.** Betik üç Parquet dosyasını hedeflerine sırayla yazar. Kesinti veya yazma hatası, kısmi bir dosya ya da farklı çalıştırmalara ait çıktıların bir arada kalmasına yol açabilir. Bir yazma hatasından sonra çıktıları kullanmadan önce komutu yeniden çalıştır ve üç dosyanın da başarıyla üretildiğini doğrula.
