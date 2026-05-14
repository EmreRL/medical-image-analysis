# Az Etiketli Tıbbi Görüntü Segmentasyonu: Popülasyon Tabanlı Eğitim Deneyi

Bu proje, kolonoskopi görüntülerinde polip segmentasyonu üzerine yapılmış küçük çaplı bir araştırma deneyidir. Temel soru şuydu: eğer tek bir model yerine birden fazla modeli aynı anda eğitip aralarında iletişim kurdurabilirsek, özellikle çok az etiketli verinin olduğu durumlarda daha iyi sonuç alabilir miyiz?

---

## Neden Bu Problemi Seçtik

Tıbbi görüntü segmentasyonu için büyük miktarda etiketli veri toplamak hem pahalı hem de zaman alıcı. Her görüntünün uzman doktor tarafından piksel piksel işaretlenmesi gerekiyor. Bu yüzden "elimizde çok az etiketli görüntü olsa bile iyi bir model eğitebilir miyiz?" sorusu, pratikte gerçekten önemli bir problem.

Bunu test etmek için Kvasir-SEG veri setini kullandık: 1000 kolonoskopi görüntüsü ve bunlara ait polip maskeleri. Görüntülerin tamamını kullanmak yerine kasıtlı olarak çok küçük alt kümeler aldık (%1, %5, %10 ve kıyaslama için %100) ve her durumda ne kadar iyi segmentasyon yapabildiğimize baktık.

---

## Fikrin Özü

Popülasyon tabanlı arama denen bir yaklaşım var: tek bir çözüm aramak yerine birden fazla adayı aynı anda değerlendirirsin, iyileri öne çıkar, kötüleri onlardan bir şeyler alır. Biz bunu sinir ağlarına uygulamaya çalıştık.

Soru şuydu: eğer birkaç model paralel eğitip en iyisinin ağırlıklarından diğerleri faydalanırsa, hiç etiketli veri olmadığında bile erken dönem doğruluğunu artırabilir miyiz?

---

## Veri Kümesi

**Kvasir-SEG** veri setini kullandık.

- 1000 kolonoskopi görüntüsü
- Her görüntüye karşılık gelen ikili polip maskesi
- Görüntü boyutu: 256x256 piksele yeniden boyutlandırıldı
- Eğitim/doğrulama ayrımı: %80 / %20
- Etiket oranları: %1 (8 görüntü), %5 (40 görüntü), %10 (80 görüntü), %100 (800 görüntü)

Ortalama polip kapsama alanı yaklaşık %15-20 civarında, bu da maskelerin görece seyrek olduğu anlamına geliyor.

---

## Mimari

Üç yöntemin de omurgasını hafif bir U-Net oluşturuyor.

```
Giriş (3x256x256)
      |
  Encoder
  16 -> 32 -> 64 -> 128 kanal
      |
  Bottleneck
      |
  Decoder (skip bağlantılarıyla)
      |
  Çıkış (1x256x256, sigmoid)
```

Model başına yaklaşık 1.94M parametre. Üç modeli aynı anda eğitirken toplam VRAM kullanımı sadece ~0.09 GB, Tesla T4 için hiçbir sorun çıkarmadı.

---

## Denenen Yöntemler

### 1. Baseline: Tek Model

Standart bir U-Net, sabit öğrenme hızıyla 150 epoch boyunca eğitildi. Karşılaştırma noktası olarak kullanıldı.

### 2. Paralel Arama (Adaptive LR + Ağırlık Harmanlama)

Üç ayrı U-Net, farklı rastgele başlangıç noktalarından (seed: 42, 123, 7) eğitildi.

Her epoch sonunda:
- Tüm modeller doğrulama setinde değerlendirildi
- Kötü giden modeller daha yüksek öğrenme hızı aldı: `lr = base_lr * (1 + beta * (1 - Dice))`
- 10 epoch ısınma süresinden sonra kötü modeller kazananın ağırlıklarını kısmen kopyaladı: `w_j = (1 - 0.1) * w_j + 0.1 * w_best`
- Dice >= 0.75 eşiğini 5 epoch boyunca geçen model "kazanan" ilan edildi

Yani modeller hem rekabet ediyor hem de en iyiden öğreniyor.

### 3. Kalite Kapılı Yeniden Başlatma (Quality-Gated Hard Restart)

İlk yöntemin bir zayıflığını fark ettik: kötü modellerin ağırlıklarını sürekli olarak "iyi" bir modelle harmanlamak, o iyi modelin kendisi zayıfsa anlamsız hatta zararlı olabilir. Özellikle %1 etiket gibi aşırı kıt veri durumlarında bu bir sorun olabilirdi.

Bu yüzden harmanlama yerine farklı bir mekanizma geliştirdik: bir model son 7 epoch içinde 0.005'ten daha az iyileşme gösteriyorsa "donmuş" sayıldı ve kazananın ağırlıklarından Gauss gürültüsü eklenerek yeniden başlatıldı.

```
sigma = sigma_base * (1.0 + dice_best - dice_j)

w_j = w_best + Normal(0, sigma^2)
```

Ne kadar geride kalınırsa o kadar fazla gürültü eklendi, yani daha agresif keşif yapıldı. Kazanan model ise hiçbir zaman dokunulmadı.

---

## Deney Kurulumu

| Parametre | Deger |
|---|---|
| Mimari | U-Net (16/32/64/128 kanal) |
| Optimizer | Adam (weight_decay=1e-5) |
| Temel LR | 0.0001 |
| Isınma süresi | 10 epoch |
| Maksimum epoch | 150 |
| Batch boyutu | 8 |
| Harmanlama katsayısı (alpha) | 0.10 |
| Duraksama penceresi (restart) | 7 epoch |
| Duraksama eşiği (restart) | 0.005 Dice |
| Yeniden başlatma bekleme süresi | 10 epoch |
| Hedef Dice | 0.75 |
| Hedef sabır süresi | 5 epoch |
| GPU | Tesla T4 (15.6 GB VRAM) |
| Platform | Google Colab |

Metrik olarak Dice skoru kullandık. Polip segmentasyonu için standart ve yorumlanması kolay bir metrik.

---

## Sonuçlar

### Ana Tablo

| Etiket Orani | Egitim Gorseli | Baseline | Paralel | Yeniden Baslatma | Delta P-B | Delta R-B |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| %1 | 8 | 0.3032 | 0.3485 | 0.3327 | +0.0453 | +0.0295 |
| %5 | 40 | 0.5281 | 0.5562 | 0.5523 | +0.0280 | +0.0242 |
| %10 | 80 | 0.6050 | 0.6717 | 0.6612 | +0.0667 | +0.0562 |
| %100 | 800 | 0.7704 | 0.7671 | 0.7824 | -0.0033 | +0.0120 |

### Görsel Karsilastirma

```
Dice Skoru (yüksek = iyi)
         %1       %5      %10     %100
         |        |        |       |
0.80  .  .  .  .  .  .  . [R] . . .
0.77  .  .  .  .  .  .  . [P] [B] .
0.75  ===================================  (hedef esik)
0.67  .  .  .  . [P] . . . . . . . .
0.66  .  .  .  . [R] . . . . . . . .
0.60  .  .  .  . [B] . . . . . . . .
0.55  . [P][R] . . . . . . . . . . .
0.52  . [B] . . . . . . . . . . . .
0.34  [P] . . . . . . . . . . . . .
0.33  [R] . . . . . . . . . . . . .
0.30  [B] . . . . . . . . . . . . .

P = Paralel  R = Yeniden Baslatma  B = Baseline
```

### Eşik Geçişi (Dice >= 0.75)

%100 etiket durumunda her iki popülasyon tabanlı yöntem de eşiği geçti:
- Paralel: 19. epoch
- Yeniden Başlatma: 15. epoch  
- Baseline: 22. epoch

Diğer fraksiyonlarda 150 epoch sonunda hiçbir yöntem eşiği geçemedi.

---

## Ne Öğrendik

**Paralel arama az etiketli veriyle işe yarıyor.** En güçlü sonuç %10 etiket durumunda geldi: baseline 0.6050 alırken paralel sistem 0.6717 aldı. Bu yaklaşık %11 göreceli bir artış, 80 görüntüyle oldukça tatmin edici.

**%5 ve %1 etiket durumlarında da fark var.** Belki %1'deki +0.0453'lük fark küçük görünebilir ama 8 görüntüyle çalıştığımızı düşününce bu varyans zaten çok yüksek. Aynı deneyi birkaç kez çalıştırsak farklı sonuçlar da görebiliriz.

**Yeniden başlatma mekanizması hiç tetiklenmedi.** Bu biraz şaşırtıcı. Tüm modeller, 7 epoch içinde en az 0.005 Dice iyileşmesi gösterdiği için "donmuş" sayılmadı. Yani sistem çalıştı ama restart olayı hiç yaşanmadı. Sonuçlar, yeniden başlatmanın olmadığı ama adaptive LR'nin olduğu, 3 bağımsız modelden en iyisini seçen bir yaklaşıma dönüştü.

**%100 etiket durumunda popülasyon yaklaşımı avantajını kaybediyor.** Yeterli veri olduğunda tek iyi model de gayet iyi sonuçlar üretiyor. Paralel sistem orada baseline'ın hafifçe gerisine düştü. Yeniden başlatma sistemi ise %100 etiket durumunda en iyi sonucu verdi (0.7824), ama bu fark da istatistiksel olarak anlamlı sayılamaz.

**Harmanlama (blending) işe yarıyor.** Blend effect grafiğine bakıldığında ısınma süresinden sonra modeller arası Dice farkının daraldığı görülüyor. Bu harmanlama mekanizmasının gerçekten çalıştığını gösteriyor: kötü modeller iyilerden birşeyler alıyor.

---

## Üretilen Görseller

Notebook 03 çalıştırıldığında `results/figures/` klasörüne toplam 24 görsel kaydedildi:

| Gorsel | Icerik |
|---|---|
| `main_comparison.png` | Üç yöntemin Dice ve yakınsama hızı karşılaştırması |
| `three_way_comparison.png` | Her fraksiyonda epoch bazlı Dice eğrileri (3 yöntem) |
| `winner_vs_baseline.png` | Kazanan model vs baseline, fraksiyona göre |
| `race_XX%.png` | Her fraksiyonun kendi içindeki yarış (4 grafik) |
| `blend_effect.png` | Modeller arası Dice farkının ısınma sonrası daralması |
| `lr_XX%.png` | Adaptive LR dinamikleri |
| `divergence_XX%.png` | Model çeşitlilik analizi |
| `restart_events.png` | Yeniden başlatma olayları (bu çalıştırmada boş) |
| `gallery_XX%.png` | Örnek görüntüler: orijinal / maske / tahmin / ısı haritası |
| `dataset_samples.png` | Veri kümesinden örnek görüntüler |

---

## Proje Yapisi

```
deep_learning/
├── notebooks/
│   ├── 01_setup_and_data.ipynb      # veri indirme, EDA
│   ├── 02_training.ipynb            # 3 yöntemin eğitimi
│   └── 03_comparison_and_analysis.ipynb  # görseller ve tablo
├── src/
│   ├── dataset.py     # Kvasir-SEG yükleme, etiket bölme
│   ├── model.py       # U-Net tanımı
│   ├── train.py       # parallel_train, single_train, restart_train
│   ├── evaluate.py    # Dice, IoU hesaplama
│   └── visualize.py   # grafik fonksiyonları
├── configs/
│   └── experiment.yaml
└── results/           # Google Drive'da tutuluyor
    ├── metrics_parallel.csv
    ├── metrics_baseline.csv
    ├── metrics_restart.csv
    ├── restart_events.csv
    ├── summary.csv
    ├── histories.pkl
    ├── checkpoints/
    └── figures/
```

---

## Nasil Calistirilir

Tüm deneyler Google Colab üzerinde Tesla T4 GPU ile çalıştırıldı. Veri ve checkpointler Google Drive'da tutuluyor.

1. Drive'a bağlan: `drive.mount('/content/drive')`
2. `notebooks/01_setup_and_data.ipynb` ile veri setini indir ve doğrula
3. `notebooks/02_training.ipynb` ile tüm eğitimleri çalıştır (her fraksiyon için 3 yöntem)
4. `notebooks/03_comparison_and_analysis.ipynb` ile görselleri üret

Bağımlılıklar:
```
pip install torch torchvision matplotlib seaborn pyyaml Pillow tqdm
```

---

## Kisaca

Bu proje, popülasyon tabanlı arama fikrinin az etiketli tıbbi segmentasyona uygulanabileceğini gösteriyor. Özellikle %10 etiket oranında, yani 80 görüntüyle, klasik tek model yaklaşımına kıyasla belirgin bir kazanım elde ettik. Yeniden başlatma mekanizması bu deneyde hiç devreye girmedi ama bunun nedeni muhtemelen eşik parametrelerinin çok toleranslı seçilmesi; biraz daha sıkılaştırılmış bir ayarla farklı sonuçlar görmek mümkün olabilir.

Az veriyle iyi segmentasyon hala açık bir problem. Bu deney, bunun üzerine çalışmaya devam etmek için makul bir başlangıç noktası sunuyor.
