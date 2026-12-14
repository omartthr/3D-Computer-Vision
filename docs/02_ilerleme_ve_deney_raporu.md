# İlerleme, Deney ve Sonuç Raporu (Makale Taslak Kaynağı)

> **Raporlama Kuralı (Sabit):** Bu dosya proje boyunca **her ilerleme aşaması sonunda** güncellenecektir. Amaç; projenin sonunda akademik makale (*Özet, Giriş, İlgili Çalışmalar, Yöntem ve Sistem Mimarisi, Deneysel Kurulum, Bulgular, Tartışma ve Sonuç*) yazılırken tüm teknik kararların, deney parametrelerinin, metrik tablolarının, karşılaşılan sorunların ve elde edilen sonuçların eksiksiz ve kanıta dayalı olarak hazır bulunmasıdır.

---

## Makale Bölüm Eşleştirme Haritası

| Proje Aşaması | Makalede Besleyeceği Bölüm(ler) | Durum |
| :--- | :--- | :--- |
| **Aşama 0:** Proje Tanımı, Kapsam, Gereksinimler ve Mimari Kararlar | 1. Giriş (Problem Tanımı & Amaç), 2. İlgili Çalışmalar Çerçevesi, 3. Mimari Tasarım | Tamamlandı |
| **Aşama 1:** Yerel Altyapı + Depth→Point Cloud & TripoSR Prototipi | 3. Yöntem (Ön İşleme & Derinlik/Feed-Forward Modeller), 4. Deneysel Kurulum | Tamamlandı |
| **Aşama 2:** Colab GPU Kurulumu ve Üçlü Model Doğrulama (Zero123++ dahil) | 3. Yöntem (Multi-View Diffusion), 4. Deneysel Kurulum (GPU Ortamı) | Sırada |
| **Aşama 3:** Veri Seti ve Nicel/Nitel Benchmark Deneyleri | 4. Deneysel Kurulum (Veri Seti & Metrikler), 5. Bulgular ve Karşılaştırma | Bekliyor |
| **Aşama 4:** Ortak Backend API (FastAPI) ve Hibrit GPU Kuyruk Mimarisi | 3. Sistem Mimarisi (Uçtan Uca Uygulama Katmanı) | Bekliyor |
| **Aşama 5:** Mobil Uygulama (Flutter — Kamera, 3B/AR Görüntüleme) | 3. Sistem Mimarisi (Mobil İstemci), 5. Uygulama Çıktıları | Bekliyor |
| **Aşama 6:** Web Uygulaması (Vue.js — 3B Karşılaştırma Arayüzü) | 3. Sistem Mimarisi (Web İstemci), 5. Uygulama Çıktıları | Bekliyor |
| **Aşama 7:** Uçtan Uca Değerlendirme ve Makale Derlemesi | 6. Tartışma & Kısıtlar, 7. Sonuç ve Gelecek Çalışmalar | Bekliyor |

---

## Aşama 0 — Proje Tanımlama ve Gereksinim Analizi

- **Tarih:** 2026-12-14
- **Aşama Hedefi:** 3B Görü kapsamındaki *"Tek Görüntüden 3B Nesne Modeli Çıkarımı"* projesinin bilimsel kapsamını, karşılaştırılacak model paradigmalarını ve web/mobil ürün gereksinimlerini netleştirmek.

### Yapılan Çalışmalar ve Alınan Kararlar
1. Proje tanımı incelenerek temel araştırma problemi belirlendi: Tek 2B görüntüden üretken/feed-forward 3B modeller (**TripoSR**, **Zero123 tabanlı**) ile **derinlik tabanlı nokta bulutu** yaklaşımının geometrik doğruluk, görsel kalite ve hesaplama maliyeti açısından karşılaştırılması.
2. Değerlendirme çerçevesi iki katmanlı olarak tasarlandı:
   - **Canlı sistem metrikleri:** Çıkarım süresi (sn), GPU VRAM tepe kullanımı (GB), vertex/face/nokta sayısı, dosya boyutu (MB).
   - **Akademik benchmark metrikleri:** Chamfer Distance (CD), F-Score, 3B IoU, PSNR, SSIM, LPIPS ve CLIP benzerliği.
3. Web ve mobil istemcilerin doğrudan GPU gerektiren 3B modelleri çalıştıramayacağı tespit edilerek **Ortak Backend API + Kuyruk + GPU Çıkarım Sunucusu** mimarisi temel alındı.
4. Gereksinim dokümanı [`docs/01_proje_analizi_ve_gereksinimler.md`](./01_proje_analizi_ve_gereksinimler.md) olarak kayıt altına alındı.

### Elde Edilen Çıktılar
- `docs/01_proje_analizi_ve_gereksinimler.md` — Kapsam, mimari, fonksiyonel/fonksiyonel olmayan gereksinimler ve 6 fazlı yol haritası.
- `docs/02_ilerleme_ve_deney_raporu.md` — Makale odaklı sürekli ilerleme ve deney günlüğü.

### Kesinleştirilen Mimari ve Teknoloji Kararları (2026-12-14 Güncellemesi)
- [x] **Donanım ve Çalıştırma Stratejisi:** Yerel bilgisayarda NVIDIA GPU bulunmamaktadır. Bu nedenle **hibrit geliştirme ve çalıştırma mimarisi** benimsendi:
  - *Yerel PC (CPU):* Proje geliştirme, ön işleme (`rembg`), **Derinlik Tabanlı Nokta Bulutu (`Depth Anything V2` + `Open3D`)**, `FastAPI` backend, `Flutter` mobil ve `Vue.js` web geliştirme; gerekirse `TripoSR` CPU uyumluluk testi.
  - *Google Colab / Bulut GPU (T4 16GB+):* Yüksek hesaplama ve CUDA gerektiren **TripoSR (hızlı mod)**, **Zero123++ (+ InstantMesh)** ve tüm nicel benchmark deneyleri. Canlı mobil/web demolarında Colab GPU servisi tünel üzerinden bağlanacaktır.
- [x] **Model Kapsamı (Üçlü Bilimsel Karşılaştırma):** Hem **TripoSR** *(Feed-Forward 3B)* hem **Zero123 tabanlı** *(Multi-View Diffusion → 3B Mesh)* modellerin ikisi birden **Derinlik Tabanlı Nokta Bulutu** yaklaşımıyla karşılaştırılacaktır. Bu üçlü kıyaslama makalenin bilimsel katkısını güçlendirecektir.
- [x] **İstemci Teknolojileri ve Öncelik Sırası:**
  - **Mobil (Yüksek Öncelik):** `Flutter` (kamera/galeri, 3B görüntüleme, AR desteği).
  - **Web (İkincil Öncelik):** `Vue.js` (Vue 3 + Vite + Three.js).
- [ ] **Kalan Açık Karar (Aşama 3 öncesi):** Benchmark test veri seti ve nesne sayısı (öneri: Google Scanned Objects / GSO alt kümesinden 10–20 farklı geometriye sahip nesne).

### Makale Notları (Aşama 0 Çıkarımları)
- *Yöntem & Kısıtlar bölümü için:* Donanım erişilebilirliği (tüketici seviyesi CPU'lu cihazlar vs. bulut GPU'lar), tek görüntüden 3B rekonstrüksiyon yöntemlerinin gerçek dünya uygulamalarında belirleyici bir faktördür. Derinlik tabanlı nokta bulutu yaklaşımının CPU'da dahi saniyeler içinde çalışabilmesi, üretken 3B modellerin (TripoSR, Zero123++) ise GPU bağımlılığı bu çalışmada yalnızca geometrik doğruluk açısından değil, **dağıtım maliyeti ve erişilebilirlik** açısından da karşılaştırılacaktır.

---

## Aşama 1 — Yerel Altyapı Kurulumu, Ön İşleme, Derinlik Tabanlı 3B Nokta Bulutu Hattı ve TripoSR Adaptörü

- **Tarih:** 2026-12-14
- **Amaç:**
  1. Tek görüntüden 3B nesne rekonstrüksiyonu deneyleri ve ileride kurulacak ortak Backend API için modüler, genişletilebilir Python yapay zeka motoru (`ai_engine/`) iskeletini kurmak.
  2. Otomatik ön işleme (`rembg / U²-Net`) ve **Derinlik Tabanlı Nokta Bulutu (`Depth Anything V2 Small` + `Open3D` / `SciPy` geri yansıtma)** hattını yalnızca CPU içeren yerel geliştirme bilgisayarında uçtan uca çalıştırıp nicel/nitel olarak doğrulamak.
  3. Monoküler derinlik tahmininde **tam sahne bağlamı (full-context RGB)** ile **arka planı silinmiş girdi (masked RGB)** arasındaki etkiyi ablasyon deneyiyle incelemek.
  4. **TripoSR** *(Feed-Forward 3B Mesh)* ve **Zero123++** *(Multi-View Diffusion)* modelleri için ortak soyut arayüze (`BasePipeline`) uyumlu adaptör katmanlarını oluşturup tüketici seviyesi yerel CPU donanımındaki çalıştırılabilirlik sınırlarını deneysel olarak belgelemek.

### Yöntem / Uygulanan Adımlar

1. **Modüler Yapay Zeka Çekirdek Mimarisi (`ai_engine/`):**
   - Tüm 3B rekonstrüksiyon yaklaşımları `BasePipeline` soyut sınıfı (`ai_engine/pipelines/base.py`) altında birleştirildi (`load()`, `run()`, `unload()`).
   - Standartlaştırılmış veri sözleşmeleri (`PreprocessConfig`, `PreprocessResult`, `SystemMetrics`, `GeometryStats`, `InferenceResult`) `ai_engine/schemas.py` içinde tanımlandı; her deney çıktısı tekrarlanabilirlik için `experiment_metrics.json` olarak diske yazılmaktadır.
   - Süre (yükleme, çıkarım, son-işleme), süreç tepe RAM tüketimi (`psutil` 50 ms örnekleme) ve CUDA VRAM takibi için `ResourceMonitor` (`ai_engine/metrics.py`) geliştirildi.

2. **Koordinat Hizalamalı Ön İşleme Hattı (`ai_engine/preprocessing.py`):**
   - Girdi RGB görüntüsü EXIF yönelimi düzeltilerek yüklenir ve `rembg` (`u2net`) ile ön plan alfa maskesi üretilir.
   - Ön plan alanı kontrol edilir (boş/nesnesiz görsel koruması: kapsama `< %0.5` ise anlamlı hata üretilir).
   - Nesnenin sıkı sınırlayıcı kutusu *(tight bounding box)* merkezlenerek hedef `512 × 512` kare tuvale `foreground_ratio = 0.85` oranıyla ölçeklenir.
   - Aynı piksel koordinat çerçevesinde dört hizalı çıktı üretilir: `rgba_centered.png`, nötr gri `(127,127,127)` arka planlı `rgb_on_bg.png` (TripoSR uyumlu), kenar dolgulu orijinal bağlam görüntüsü `context_rgb.png` (monoküler derinlik önbilgisi için) ve bağlı bileşen temizliği + `2 px` erozyon uygulanmış ikili maske `mask.png`.

3. **Monoküler Derinlikten 3B Nokta Bulutuna Geri Yansıtma (`ai_engine/pipelines/depth_pointcloud.py`):**
   - `depth-anything/Depth-Anything-V2-Small-hf` (24.8M parametre) ile göreli ters derinlik *(disparity)* haritası $D(u,v)$ kestirilir ve bikübik interpolasyonla `512 × 512` çözünürlüğe getirilir.
   - Maskelenmiş nesne pikselleri üzerindeki `[2., 98.]` yüzdelik kırpma *(percentile clipping)* ile uç gürültüler bastırılarak normalize ters derinlik $d_{\text{norm}} \in [0,1]$ hesaplanır ve projektif tutarlılığı koruyan ters-eşitsizlik dönüşümüyle kamera derinliğine ($Z$) haritalanır:
     $$Z(u,v) = \frac{z_{\text{near}} \cdot z_{\text{far}}}{z_{\text{near}} + d_{\text{norm}}(u,v)\cdot(z_{\text{far}} - z_{\text{near}})}$$
   - İğne deliği *(pinhole)* kamera modeli ($f_x = f_y = \frac{W/2}{\tan(\text{FoV}/2)}$, $c_x = W/2$, $c_y = H/2$, $\text{FoV}=50^\circ$) kullanılarak maske içindeki her $(u,v)$ pikseli sağ-el OpenGL/Three.js eksen sistemine geri yansıtılır:
     $$X = \frac{(u - c_x) Z}{f_x}, \quad Y = -\frac{(v - c_y) Z}{f_y}, \quad Z_{\text{3B}} = -Z$$
   - Çıktı nokta bulutuna `Open3D` (veya DLL kısıtı durumunda otomatik devreye giren eşdeğer `SciPy cKDTree + NumPy` yedek motoru) ile **İstatistiksel Aykırı Değer Temizliği** *(Statistical Outlier Removal — SOR, $k=20$, $\sigma_{\text{oran}}=2.0$)*, birim küp (`[-0.5, 0.5]`) normalizasyonu ve kameraya yönlendirilmiş yüzey normali kestirimi uygulanarak ikili `.ply` formatında kaydedilir.

4. **TripoSR ve Zero123++ Adaptörleri ve CPU Hazırlık Doğrulaması:**
   - `TripoSRPipeline` (`ai_engine/pipelines/triposr_pipeline.py`), `stabilityai/TripoSR` modelini `mc_resolution` (GPU: 256, CPU: 128) ve `chunk_size` (GPU: 8192, CPU: 2048) parametreleriyle çalıştırıp `.glb` ve `.obj` üretmeye hazır biçimde kodlandı; ayrıca düşük RAM'li CPU ortamlarında sistem çökmesini (OOM) engellemek için otomatik bellek ve paket hazırlık kontrolü (`check_readiness()`) eklendi.
   - `Zero123Pipeline` (`ai_engine/pipelines/zero123_pipeline.py`), GPU gereksinimini bildirerek CPU ortamında kontrollü biçimde `skipped` durumu dönecek şekilde eklendi.

### Kullanılan Donanım, Sürümler ve Hiperparametreler

| Bileşen / Parametre | Değer |
| :--- | :--- |
| **İşletim Sistemi** | Windows 10/11 (AMD64, `10.0.26300`) |
| **İşlemci (CPU)** | Intel 12. Nesil (Intel64 Family 6 Model 154, 12 mantıksal çekirdek) |
| **Bellek (RAM)** | 7.73 GB toplam (deney anında ~0.79 – 1.88 GB kullanılabilir boş RAM) |
| **GPU (CUDA)** | Yok (`cuda_available = False`) |
| **Python & Temel Kütüphaneler** | Python `3.11.9`, `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `transformers 5.27.1`, `rembg 2.0.91`, `onnxruntime 1.32.0`, `open3d 0.20.0`, `trimesh 5.2.5`, `scipy 1.17.1`, `opencv-python-headless 5.1.0`, `numpy 2.4.6` |
| **Test Örneği** | `data/samples/sample_sneaker.jpg` (`1152 × 864` RGB, 3/4 ön-yan açıdan spor ayakkabı) |
| **Ön İşleme Hiperparametreleri** | `rembg_model=u2net`, `target_size=512`, `foreground_ratio=0.85`, `alpha_threshold=10`, `mask_erosion_px=2`, bağlı bileşen eşiği `%2` |
| **Derinlik→Nokta Bulutu Hiperparametreleri** | `Depth-Anything-V2-Small-hf`, `fov_deg=50.0`, `z_near=1.0`, `z_far=1.8`, `percentile_clip=[2, 98]`, `SOR(nb_neighbors=20, std_ratio=2.0)` |

### Elde Edilen Sonuçlar ve Metrik Tablosu

Aşağıdaki tablo, yerel CPU ortamında `sample_sneaker.jpg` üzerinde yürütülen iki derinlik ablasyon deneyini (**Deney 1A: Tam Sahne Bağlamlı Derinlik** ve **Deney 1B: Maskelenmiş Gri Arka Planlı Derinlik**) ve diğer iki paradigmanın yerel CPU ortamındaki uygunluk/doğrulama durumunu özetlemektedir:

| Deney / Model Hattı | Cihaz | Ön İşleme (sn) | Model Yükleme (sn) | Çıkarım (sn) | Son-İşleme (sn) | Toplam Model Süresi (sn) | Tepe RAM (MB) | Nokta Sayısı (SOR Öncesi → Sonrası) | Temizlenen Aykırı Oranı | Çıktı Boyutu (MB) | Birim Kutu Boyutları `[X, Y, Z]` | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Deney 1A:** Depth Anything V2 Small *(Tam Bağlam — Önerilen)* | CPU | 1.71 | 2.24 | **1.54** | 1.98 | 5.78 | 1383.1 | 71,193 → **70,304** | **%1.25** (889) | 3.42 (`.ply`) | `[1.000, 0.608, 0.723]` | Başarılı |
| **Deney 1B:** Depth Anything V2 Small *(Maskelenmiş Gri BG — Ablasyon)* | CPU | 1.90 | 1.68 | **0.93** | 1.35 | 3.97 | 1416.7 | 71,193 → **69,933** | %1.77 (1,260) | 3.40 (`.ply`) | `[1.000, 0.570, 0.688]` | Başarılı |
| **TripoSR** (`stabilityai/TripoSR`) | CPU | — | — | — | — | — | — | — | — | — | — | Yerel CPU kısıtı *(Aşama 2 Colab GPU)* |
| **Zero123++ (+ InstantMesh)** | CUDA Gerekli | — | — | — | — | — | — | — | — | — | — | Atlandı *(Aşama 2 Colab GPU)* |

**Birim ve Entegrasyon Testleri (`tests/test_ai_engine.py`):**
- İkili `.ply` yazma/okuma (`trimesh` doğrulaması), `SciPy` SOR aykırı değer temizliği, voksel örnekleme, kamera yönlü yüzey normalleri, `TripoSR` donanım/paket hazırlık denetimi ve `Zero123` CPU atlama davranışı olmak üzere **6/6 birim testi başarıyla geçti**.
- `TripoSR` yerel CPU hazırlık taraması sonucunda yerel makinede CUDA bulunmadığı (`cuda_available=False`), kullanılabilir boş RAM'in `0.79–1.88 GB` aralığında olduğu ve C++ derleyicisinin (`MSVC cl.exe`) kurulu olmadığı (`torchmcubes` derleme gereksinimi) tespit edildi. Bu nedenle TripoSR'ın ~1.67 GB ağırlık dosyası ve ~4–6 GB RAM gereksinimi göz önüne alınarak üretken model çıkarımının Aşama 2'de **Google Colab T4 GPU (16 GB VRAM)** üzerinde çalıştırılması kesinleştirildi.

### Görsel / Çıktı Referansları
- **Girdi Görüntüsü:** `data/samples/sample_sneaker.jpg` (`1152 × 864`)
- **Deney 1A Çıktıları (Tam Bağlam):**
  - Ön işleme çıktısı: `outputs/stage1_exp1a_context/preprocessed/rgba_centered.png`
  - Derinlik haritası: `outputs/stage1_exp1a_context/depth_pointcloud/depth_map.png`
  - Çoklu açı 3B nokta bulutu önizlemesi: `outputs/stage1_exp1a_context/depth_pointcloud/multiview_preview.png`
  - 3B nokta bulutu (`.ply`): `outputs/stage1_exp1a_context/depth_pointcloud/pointcloud.ply`
  - Metrik kaydı: `outputs/stage1_exp1a_context/experiment_metrics.json`
- **Deney 1B Çıktıları (Maskelenmiş Girdi Ablasyonu):**
  - Derinlik haritası & önizleme: `outputs/stage1_exp1b_masked/depth_pointcloud/depth_map.png`, `outputs/stage1_exp1b_masked/depth_pointcloud/multiview_preview.png`
  - Metrik kaydı: `outputs/stage1_exp1b_masked/experiment_metrics.json`

### Karşılaşılan Sorunlar ve Çözümler
1. **Windows Uygulama Denetimi (Smart App Control) ve `open3d.pybind` DLL Engeli:**
   - *Sorun:* Paket kurulumunun hemen ardından yapılan ilk doğrulamada `open3d.pybind` modülü Windows Uygulama Denetimi ilkesi nedeniyle geçici olarak `ImportError` verdi.
   - *Çözüm:* `DepthPointCloudPipeline` çift motorlu *(dual-backend)* mimariye geçirildi; `Open3D` erişilebilir olduğunda doğrudan `Open3D` kullanılmakta, kısıtlı Windows ortamlarında ise matematiksel olarak eşdeğer `SciPy cKDTree` SOR + yapısal derinlik gradyan normalleri + ikili `.ply` yazıcısı otomatik devreye girmektedir. Sonraki çalıştırmalarda `open3d 0.20.0` de sorunsuz yüklendi ve her iki motor doğrulandı.
2. **Sınırlı Yerel Disk (11.25 GB) ve RAM (7.73 GB) Kısıtı:**
   - *Sorun:* Standart CUDA PyTorch kurulumu (~2.5 GB) ve TripoSR yerel CPU yürütümü tüketici seviyesi yerel bilgisayarda disk/RAM darboğazı oluşturma riski taşıyordu.
   - *Çözüm:* Yerel sanal ortamda yalnızca CPU için derlenmiş hafif `torch 2.15.0+cpu` (~126 MB) kuruldu; model önbellekleri proje içi `.model_cache/` klasörüne yalıtıldı ve `TripoSRPipeline` içerisine bellek koruma kalkanı (`min_cpu_free_ram_gb`) eklendi.
3. **Birim Küp Normalizasyon Sırası ve Maske Kenar Gürültüsü:**
   - *Sorun:* İlk denemede birim küp normalizasyonu SOR filtresinden önce uygulandığı için aykırı noktalar temizlendikten sonra `bbox_extents` maksimum ekseni `0.8633` değerine geriledi.
   - *Çözüm:* Ön işleme maskesine bağlı bileşen *(connected components)* filtresi eklendi ve nokta bulutu merkezleme/ölçekleme adımı SOR sonrasında yeniden uygulanarak tüm çıktıların kesin biçimde `max_extent = 1.0` birim küpüne oturması sağlandı.

### Makale Notları (Aşama 1 Çıkarımları — Yöntem ve Bulgular Bölümleri İçin)
- **Hesaplama Erişilebilirliği Bulgusu:** `Depth Anything V2 Small` + geri yansıtma hattı, harici GPU'su bulunmayan 8 GB RAM'li standart bir dizüstü bilgisayarda dahi `~1.0–1.5 sn` çıkarım süresi ve `< 1.42 GB` tepe RAM ile `~70,000` noktalı renkli ve normal vektörlü 3B nokta bulutu üretebilmektedir. Bu durum, mobil/uç cihaz destekli hızlı önizleme senaryolarında derinlik tabanlı yaklaşımın belirgin maliyet avantajını nicel olarak kanıtlamaktadır.
- **Ablasyon Bulgusu (Bağlam Korunmasının Önemi):** Deney 1A ve Deney 1B karşılaştırıldığında, arka planı önceden nötr griye silinmiş görüntünün doğrudan monoküler derinlik modeline verilmesi (1B), modelin alt bölgede yapay bir zemin düzlemi halüsinasyonu üretmesine, nesnenin orta-topuk eğriliğinde hafif büzülmeye (`Z` derinlik açıklığı `0.723 → 0.688`) ve SOR tarafından temizlenen aykırı nokta oranının artmasına (`%1.25 → %1.77`) yol açmıştır. Bu nedenle önerilen ön işleme hattında **derinlik tahmini orijinal sahne bağlamı (`context_rgb`) üzerinde yapılıp yalnızca 3B geri yansıtma aşamasında ön plan maskesi uygulanmalıdır**.
- **2.5B Açık Kabuk Kısıtının Görsel Kanıtı:** `multiview_preview.png` çıktısının **Üst Görünüm (90°)** ve **Arka Görünüm (180°)** panelleri, monoküler derinlik tabanlı rekonstrüksiyonun görünen ön/yan yüzey geometrisini ve bağcık/doku detaylarını yüksek sadakatle koruduğunu; buna karşın kameraya kapalı olan arka yüzeyin tamamen boş (ince açık kabuk) kaldığını açıkça ortaya koymaktadır. Bu bulgu, Aşama 2'de **TripoSR** ve **Zero123++** gibi 3B önbilgi *(3D prior)* kullanan tam kapalı mesh üreticileriyle yapılacak karşılaştırmanın bilimsel gerekçesini doğrudan desteklemektedir.

---

## Şablon: Sonraki Aşamalar İçin Standart Kayıt Formatı

*(Her yeni aşama tamamlandığında aşağıdaki yapı kullanılarak bu raporun altına eklenecektir.)*

### Aşama X — [Aşama Başlığı]
- **Tarih:** YYYY-AA-GG
- **Amaç:** ...
- **Yöntem / Uygulanan Adımlar:** ...
- **Kullanılan Donanım, Sürümler ve Hiperparametreler:** ...
- **Elde Edilen Sonuçlar ve Metrik Tablosu:** ...
- **Görsel / Çıktı Referansları:** ...
- **Karşılaşılan Sorunlar ve Çözümler:** ...
- **Makale Notları (Bulgular / Tartışma için çıkarımlar):** ...
