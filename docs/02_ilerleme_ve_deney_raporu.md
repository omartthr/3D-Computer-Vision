# İlerleme, Deney ve Sonuç Raporu (Makale Taslak Kaynağı)

> **Raporlama Kuralları (Sabit):**
> 1. Bu dosya proje boyunca **her ilerleme aşaması sonunda** makale formatında güncellenecektir (*Özet, Giriş, İlgili Çalışmalar, Yöntem ve Sistem Mimarisi, Deneysel Kurulum, Bulgular, Tartışma ve Sonuç* bölümlerini besleyecek şekilde).
> 2. **Zorunlu Teknik Sorun & İterasyon Kaydı:** Her aşamada yalnızca nihai başarılı sonuçlar değil; **başarısız denemeler/koşular, karşılaşılan teknik hatalar, kök neden analizleri ve uygulanan mühendislik çözümleri** kronolojik bir **İterasyon Günlüğü Tablosu** (Koşu 1, Koşu 2, ... → Final) ve maddeli kök-neden özeti olarak istisnasız eklenecektir.

---

## Makale Bölüm Eşleştirme Haritası

| Proje Aşaması | Makalede Besleyeceği Bölüm(ler) | Durum |
| :--- | :--- | :--- |
| **Aşama 0:** Proje Tanımı, Kapsam, Gereksinimler ve Mimari Kararlar | 1. Giriş (Problem Tanımı & Amaç), 2. İlgili Çalışmalar Çerçevesi, 3. Mimari Tasarım | Tamamlandı |
| **Aşama 1:** Yerel Altyapı + Depth→Point Cloud & TripoSR Prototipi | 3. Yöntem (Ön İşleme & Derinlik/Feed-Forward Modeller), 4. Deneysel Kurulum | Tamamlandı |
| **Aşama 2:** Colab GPU Kurulumu ve Üçlü Model Doğrulama (Zero123++ dahil) | 3. Yöntem (Multi-View Diffusion), 4. Deneysel Kurulum (GPU Ortamı) | Tamamlandı |
| **Aşama 3:** Veri Seti ve Nicel/Nitel Benchmark Deneyleri | 4. Deneysel Kurulum (Veri Seti & Metrikler), 5. Bulgular ve Karşılaştırma | Tamamlandı |
| **Aşama 4:** Ortak Backend API (FastAPI) ve Hibrit GPU Kuyruk Mimarisi | 3. Sistem Mimarisi (Uçtan Uca Uygulama Katmanı) | Tamamlandı |
| **Aşama 5 (Öne Alındı):** Web Uygulaması (Vue.js 3 + Three.js — 3B Karşılaştırma Arayüzü) | 3. Sistem Mimarisi (Web İstemci), 5. Uygulama Çıktıları | Tamamlandı |
| **Aşama 6:** Mobil Uygulama (Flutter — Kamera, 3B/AR Görüntüleme) | 3. Sistem Mimarisi (Mobil İstemci), 5. Uygulama Çıktıları | Sırada |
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

## Aşama 2 — Google Colab GPU Kurulumu ve Üçlü Model Doğrulama

- **Tarih:** 2026-12-14 – 2026-12-15
- **Durum:** Tamamlandı (3/3 model Google Colab Tesla T4 15 GB GPU üzerinde başarıyla doğrulandı).
- **Amaç:**
  1. `Depth Anything V2 → 3B Nokta Bulutu`, `TripoSR` *(Feed-Forward 3B Mesh)* ve `Zero123++ v1.2 + InstantMesh Large` *(Multi-View Diffusion → 3B Mesh)* hatlarının tamamını aynı **Google Colab Tesla T4 (15 GB VRAM)** ortamında ve aynı `rembg` ön işleme girdisi üzerinde çalıştırarak doğrulamak.
  2. Güncel Python 3.13 / PyTorch 2.14 / `transformers` / `diffusers` ekosisteminde açık kaynak 3B modellerin kurulum, eksen hizalama ve T4 15 GB VRAM sınırındaki bellek sorunlarını mühendislik yamalarıyla çözüp tekrarlanabilir bir Colab defterinde sabitlemek.
  3. Aynı nesne (`sample_sneaker.jpg`) üzerinde üç paradigmanın ilk gerçek **sistem performansı (süre, RAM, VRAM)**, **geometri karmaşıklığı (nokta/vertex/face, watertight)** ve **nitel görsel karşılaştırmasını** elde etmek.

### Yöntem / Uygulanan Adımlar

1. **`TripoSRPipeline` (`ai_engine/pipelines/triposr_pipeline.py`):**
   - `VAST-AI-Research/TripoSR` deposu otomatik algılanır; `torchmcubes` C++ derleme gereksinimini ortadan kaldırmak için `scikit-image` tabanlı `skimage_shim` eklendi.
   - `skimage.measure.marching_cubes` çıktısının `(axis 0, 1, 2)` sırasının `torchmcubes`'un `(axis 2, 1, 0)` sırasına uyması için `verts[:, ::-1]` ve `faces[:, ::-1]` eksen eşlemesi ile Z-up → OpenGL/Three.js Y-up dönüşümü (`-90°` X ekseni) eklendi.
   - Güncel `transformers v5` sürümleriyle uyumluluk için `OmegaConf.resolve(cfg)` + otomatik ViT `state_dict` anahtar eşleyici (`remap_vit_state_dict_for_transformers_v5`) entegre edildi.

2. **`Zero123Pipeline` (`ai_engine/pipelines/zero123_pipeline.py`):**
   - `TencentARC/InstantMesh` (`configs/instant-mesh-large.yaml`, `diffusion_steps=75`, `seed=42`, `--no_rembg`) izole bir GPU alt sürecinde çalıştırıldı; alt süreç boyunca `nvidia-smi` ile 250 ms örnekleme yapan `_SubprocessVRAMMonitor` gerçek tepe VRAM değerini kaydetti.
   - Yeni `diffusers` (`trust_remote_code=True`), PyTorch 2.14 (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`) ve `transformers` uyumluluğu için otomatik yamalar eklendi.
   - **Kritik VRAM Optimizasyonu (`patch_instantmesh_synthesizer_mesh_py`):** `InstantMesh`'in `synthesizer_mesh.py` dosyasında FlexiCubes küp ağırlıklarının tek tensorda hesaplanmasından kaynaklanan **15.00 GiB tek-seferlik OOM patlaması**, küplerin `100,000`'lik bloklar *(chunks)* hâlinde işlenmesiyle matematiksel olarak birebir eşdeğer *(sayısal eşitlik birim testiyle doğrulanmış)* biçimde **`< 0.8 GiB`** geçici belleğe indirildi.
   - Üretilen `.obj` mesh, OpenGL/Three.js Y-up hizalaması (`+90°` X ekseni) ve birim küp normalizasyonu sonrası `.glb`, `.obj`, 6-açı `zero123_multiview_grid.png` ve 4-açı `multiview_preview.png` olarak dışa aktarıldı.

3. **Üçlü Kıyaslama Motoru ve Colab Defteri:**
   - `ai_engine/compare.py`, `ai_engine/cli.py`, `requirements-colab.txt` (`transformers>=4.44.0,<5.0.0`) ve `notebooks/stage2_colab_3way_validation.ipynb` oluşturuldu; **11/11 birim testi** (`tests/test_ai_engine.py`) başarıyla geçti.

### Kullanılan Donanım, Sürümler ve Hiperparametreler (Colab T4 Ortamı)

| Bileşen / Parametre | Değer |
| :--- | :--- |
| **Bulut Ortamı & İşletim Sistemi** | Google Colab Pro — Linux `6.6.159+` (`x86_64`) |
| **GPU & VRAM** | **NVIDIA Tesla T4** (`14.56 GiB` / `15 GB` VRAM) |
| **CPU & Sistem RAM** | 2 mantıksal çekirdek, `12.67 GB` sistem RAM |
| **Python & Temel Sürümler** | Python `3.13.18`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `transformers 4.57.6`, `rembg 2.0.93`, `onnxruntime 1.32.0`, `open3d 0.20.0`, `trimesh 5.2.5`, `nvdiffrast` (kaynaktan derli) |
| **Test Örneği & Ortak Ön İşleme** | `data/samples/sample_sneaker.jpg` (`1152 × 864` → `512 × 512`, `rembg/u2net`, `5.94 sn`, ön plan kapsama `%22.3`) |
| **Model Hiperparametreleri** | **Depth:** `Depth-Anything-V2-Small-hf`, `FoV=50°`, `SOR(20, 2.0)` · **TripoSR:** `mc_resolution=256`, `chunk_size=8192`, `skimage_shim` · **Zero123++:** `instant-mesh-large.yaml`, `diffusion_steps=75`, `guidance_scale=4.0`, `seed=42`, `flexicubes_chunk=100,000` |

### Elde Edilen Sonuçlar ve Üçlü Karşılaştırma Tablosu (Tesla T4 GPU)

| Model / Hat | Paradigma | Cihaz | Saf Çıkarım Süresi (sn) | Toplam Süre — Soğuk / İndirme Dahil (sn) | Tepe Sistem RAM (MB) | Tepe GPU VRAM (MB) | Geometri (Nokta / Vertex-Face) | Kapalı Ağ *(Watertight)* | Dosya Boyutu (MB) | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`depth_pointcloud`** *(Depth Anything V2 Small)* | Monoküler Derinlik → Nokta Bulutu (2.5B) | Tesla T4 | **0.32** *(warm: 0.18)* | 14.08 | 3039.2 | **209.1** (`0.20 GB`) | 70,303 nokta | Hayır (2.5B Kabuk) | 3.42 (`.ply`) | Başarılı |
| **`triposr`** *(stabilityai/TripoSR)* | Feed-Forward 3B Üretim (Tam 3B) | Tesla T4 | **3.41** | 29.08 | 6226.5 | **2380.9** (`2.32 GB`) | 36,743 V / 73,486 F | **Evet** | 1.40 (`.glb`) | Başarılı |
| **`zero123_instantmesh`** *(Zero123++ v1.2 + InstantMesh Large)* | Multi-View Diffusion → 3B Mesh (Tam 3B) | Tesla T4 | **~60.0** *(45s difüzyon + ~15s LRM)* | 689.14 *(~4.5 GB ilk ağırlık indirmesi dahil)* | 4132.3 | **7987.0** (`7.80 GB`) | 33,108 V / 66,168 F | **Evet** | 1.26 (`.glb`) | Başarılı |

> **Süre Ayrıştırma Notu:** `zero123_instantmesh` alt sürecinde kaydedilen `687.43 sn` toplam duvar saati süresinin büyük bölümü (~10 dk), ilk çalışmada HuggingFace Hub'dan `zero123plus-v1.2` (16 dosya, `4 dk 21 sn`), özel beyaz arka plan UNet ve `instant_mesh_large.ckpt` ağırlıklarının indirilmesinden kaynaklanmıştır. `instantmesh_run.log` kayıtlarına göre saf 75 adımlı çoklu-açı difüzyon **`45.0 sn`** (`1.65 it/s`), FlexiCubes + LRM ağ çıkarımı ise **`~15 sn`** sürmüştür.

### Görsel / Çıktı Referansları
- **3'lü Karşılaştırma Özeti:** `outputs/stage2_colab_final/comparison_grid.png`, `outputs/stage2_colab_final/comparison_table.md`, `outputs/stage2_colab_final/experiment_metrics.json`
- **Depth Anything V2 Çıktıları:** `outputs/stage2_colab_final/depth_pointcloud/pointcloud.ply`, `depth_map.png`, `multiview_preview.png`
- **TripoSR Çıktıları:** `outputs/stage2_colab_final/triposr/mesh.glb`, `mesh.obj`, `multiview_preview.png`
- **Zero123++ + InstantMesh Çıktıları:** `outputs/stage2_colab_final/zero123_instantmesh/mesh.glb`, `mesh.obj`, `zero123_multiview_grid.png`, `preview_rot_plus90x.png`, `instantmesh_run.log`

### Karşılaşılan Sorunlar, İterasyon Günlüğü ve Mühendislik Çözümleri (Aşama 2 Deneyim Kaydı)

Aşama 2'de üç modelin tamamının güncel Google Colab Tesla T4 ortamında *(Python 3.13.18, PyTorch 2.14.1+cu130)* hatasız, doğru eksende ve bellek taşması olmadan çalıştırılması için **4 ardışık doğrulama koşusu** yürütülmüş; ilk 3 koşuda tespit edilen tüm teknik darboğazlar sistematik biçimde giderilerek 4. koşuda **3/3 tam başarı** elde edilmiştir:

| Koşu | Tarih (UTC) | Başarı Oranı | Karşılaşılan Teknik Sorunlar (Kök Neden) | Uygulanan Mühendislik Çözümü |
| :---: | :---: | :---: | :--- | :--- |
| **Koşu 1** | 2026-12-14 16:19 | **1 / 3** *(Depth ✅, TripoSR ❌, Zero123 ❌)* | 1) **TripoSR:** Colab'daki `transformers 5.24.1` sürümünde `ViTModel` katman anahtarları değiştiği için (`encoder.layer.*` → `layers.*`, `query/key/value` → `q_proj/k_proj/v_proj`) 192 eksik anahtar hatası.<br>2) **Zero123++:** Yeni `diffusers` sürümünde `custom_pipeline="zero123plus"` için `trust_remote_code=True` zorunluluğu (`ValueError`). | `TripoSRPipeline` içine 192 ViT anahtarını eşleyen `remap_vit_state_dict_for_transformers_v5` köprüsü; `Zero123Pipeline` içine `run.py` için otomatik `trust_remote_code=True` yaması ve PyTorch 2.14 `weights_only=True` koruması için `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` eklendi. |
| **Koşu 2** | 2026-12-14 16:37 | **1 / 3** *(Depth ✅, TripoSR ❌, Zero123 ❌)* | 1) **TripoSR:** Yedek `config.yaml` yükleyicide `${tokenizer.num_channels}` değişkeni çözümlenmedi (`InterpolationKeyError`).<br>2) **Zero123++:** Diffusion (16 dosya + özel UNet) başarıyla yüklendi ancak `InstantMesh/src/models/encoder/dino.py`, `transformers 5.x`'te kaldırılan `find_pruneable_heads_and_indices` fonksiyonunu import ederken `ImportError` verdi. | `TripoSRPipeline` yükleyicisine `OmegaConf.resolve(cfg)` eklendi; `requirements-colab.txt` içinde `transformers>=4.44.0,<5.0.0` sabitlendi ve `transformers 5.x` oturumları için de `patch_instantmesh_run_py` başına `pytorch_utils` uyumluluk shim'i yerleştirildi. |
| **Koşu 3** | 2026-12-14 16:51 | **2 / 3** *(Depth ✅, TripoSR ⚠️, Zero123 ❌)* | 1) **TripoSR:** Mesh başarıyla üretildi (`3.46 sn`, `watertight`) ancak görsel incelemede `skimage.measure.marching_cubes` `(z, y, x)` eksen sırası ile `torchmcubes` `(x, y, z)` sırasının ters olması nedeniyle renklerin kaydığı ve modelin yan yattığı tespit edildi.<br>2) **Zero123++:** 6 açılı görüntüler (75 adım, 39 sn) kusursuz üretildi, ancak `synthesizer_mesh.py:76` satırındaki FlexiCubes `torch.index_select` çağrısı tek seferde **`15.00 GiB`** talep ederek 14.56 GiB T4 GPU'da **`CUDA OutOfMemoryError`** verdi. | 1) `skimage_shim` çıktısına `verts[:, ::-1]` + `faces[:, ::-1]` eksen eşlemesi ve Z-up → Y-up (`-90°` X) hizalaması eklendi.<br>2) `patch_instantmesh_synthesizer_mesh_py` ile FlexiCubes küp ağırlık hesabı `100,000`'lik bloklara *(chunks)* bölündü (geçici VRAM: `15.00 GiB` → `< 0.8 GiB`, sayısal eşitlik birim testiyle doğrulandı). |
| **Koşu 4 (Final)** | 2026-12-15 17:41 | **3 / 3** *(Depth ✅, TripoSR ✅, Zero123 ✅)* | Tüm 3 model hatasız tamamlandı (`Depth: 0.32s / 209 MB`, `TripoSR: 3.41s / 2.38 GB`, `Zero123++ + InstantMesh Large: ~60s sıcak / 7.80 GB`). Görsel incelemede yalnızca `InstantMesh` çıktısının Z-up yönelimde olduğu görüldü. | `Zero123Pipeline` içine `+90°` X ekseni Z-up → OpenGL/Three.js Y-up dönüşümü eklenerek üç modelin tamamı ortak koordinat sisteminde hizalandı (`11/11` birim testi başarılı). |

**Öne Çıkan Detaylı Kök Neden ve Çözüm Özeti:**
1. **`transformers 5.x` Geriye Dönük Uyumsuzlukları:** `ViTModel` anahtar adlandırması ve kaldırılan `pytorch_utils` yardımcıları, hem sürüm sabitlemesi (`transformers<5.0.0`) hem de çalışma zamanı uyumluluk köprüleriyle çift katmanlı olarak çözüldü.
2. **Yeni `diffusers` ve PyTorch 2.14 Kısıtları:** `trust_remote_code=True` yaması ve `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` ile harici `InstantMesh` deposuna manuel müdahale gerekmeden otomatik uyumluluk sağlandı.
3. **`TripoSR` Marching Cubes Eksen Uyumsuzluğu:** `skimage_shim` çıktısının ters eksen dizilimi (`verts[:, ::-1]`, `faces[:, ::-1]`) düzeltildiğinde gri/bozuk doku tamamen ortadan kalktı ve keskin mavi-beyaz dokulu, bağcık ve iç yaka detaylı kapalı spor ayakkabı elde edildi.
4. **Tesla T4 15 GB GPU'da `InstantMesh Large` FlexiCubes OOM:** Bloklu *(chunked)* FlexiCubes değerlendirmesiyle kalite kaybı olmaksızın tepe VRAM **`7,987 MB` (`7.80 GB`)** düzeyine indirilerek `instant-mesh-large` modelinin ücretsiz seviye T4 GPU'da çalışması sağlandı.
5. **Koordinat Ekseni Standardizasyonu (Z-up → Y-up):** `TripoSR` (`-90°` X) ve `InstantMesh` (`+90°` X) çıktıları OpenGL/Three.js/AR uyumlu ortak Y-up koordinat sistemine ve birim küpe (`[-0.5, 0.5]`) hizalandı.

### Makale Notları (Aşama 2 Çıkarımları — Bulgular ve Tartışma Bölümleri İçin)
- **Hız – Bellek – Tamlık Üçgeni *(Trade-off)*:** Aynı Tesla T4 GPU üzerinde **Depth Anything V2** `0.32 sn` / `0.20 GB VRAM` ile en hızlı ve hafif yöntem olmakla birlikte yalnızca **2.5B açık kabuk** üretmektedir. **TripoSR**, yalnızca **~10× daha fazla süre (`3.41 sn`)** ve **`2.32 GB VRAM`** karşılığında **tam 360° kapalı (`watertight`) ve renkli** bir ağ üreterek etkileşimli mobil/web uygulamaları için en dengeli paradigma olarak öne çıkmıştır. **Zero123++ + InstantMesh Large** ise **~18× daha uzun sıcak çıkarım (`~60 sn`)** ve **`7.80 GB VRAM`** gerektirmekte; 6 açılı ara görüntülerde son derece yüksek fotogerçekçilik ve arka yüz tutarlılığı sağlasa da yalnızca vertex-color modunda (UV doku haritası olmadan) ağın ince bilek boşluğu bölgesinde lokal delinme/pütürlenme artefaktları sergileyebilmektedir.
- **CPU vs. GPU Hızlanma (Depth Anything V2):** Aynı `Depth-Anything-V2-Small-hf` modeli yerel Intel CPU'da `1.54 sn` (1A) sürerken Tesla T4 GPU'da `0.32 sn` (soğuk) / `0.18 sn` (sıcak) süreye inerek **4.8× – 8.5× hızlanma** sağlamıştır; yine de CPU süresinin 1.5 saniye civarında kalması hibrit mimarinin doğruluğunu teyit etmektedir.
- **Mühendislik Katkısı:** Açık kaynak 3B üretim modellerinin güncel CUDA/PyTorch/Transformers ortamlarında sürdürülebilir biçimde çalıştırılması ve `InstantMesh Large`'ın FlexiCubes bloklama yamasıyla 15 GB T4 VRAM bütçesine sığdırılması, makalenin *Deneysel Kurulum ve Tekrarlanabilirlik* bölümü için somut bir mühendislik katkısıdır.

---

## Aşama 3 — Referans 3B Veri Seti ve Nicel/Nitel Akademik Benchmark

- **Tarih:** 2026-12-17
- **Durum:** Tamamlandı (**12 gerçek GSO nesnesi × 3 model = 36/36 çıkarım** NVIDIA A100-40GB GPU üzerinde **%100 başarı oranıyla** tek koşuda tamamlandı).
- **Amaç:**
  1. Tek görüntüden 3B rekonstrüksiyon literatüründe standart referans kabul edilen **Google Scanned Objects (GSO)** veri setinden 6 farklı geometri kategorisini (*footwear, toy_organic, kitchen_concave, boxed_planar, cylindrical_symmetric, multipart_complex*) kapsayan **12 nesnelik** tekrarlanabilir bir benchmark alt kümesi hazırlamak.
  2. Ölçek ve poz belirsizliğini (*scale & pose ambiguity*) gideren rotasyon-değişmez ön normalizasyon + küresel $SO(3)$ kaba arama + kırpılmış Umeyama ICP hizalama hattı kurarak üç paradigmayı **Chamfer Distance ($L_2$)**, **F-Score (@0.05 / @0.10)**, **Precision/Recall**, **3B Volumetrik & Yüzey IoU**, **8-Açı PSNR / SSIM / LPIPS / CLIP**, **çıkarım süresi** ve **tepe VRAM** eksenlerinde adil biçimde değerlendirmek.
  3. Makale için doğrudan kullanılabilir CSV/JSON/Markdown tabloları ile **nicel çubuk grafikler**, **Hız–Doğruluk / Bellek–Hata Pareto grafikleri** ve **nitel karşılaştırma galerisi** üreten devam ettirilebilir *(resumable)* bir benchmark orkestratörü oluşturmak.

### Yöntem / Uygulanan Adımlar

1. **Çok Kaynaklı GSO Veri Seti Yöneticisi (`ai_engine/benchmark/dataset.py`):**
   - `GSODatasetManager`, öncelikle `hugging-3d/gso-objects` (gömülü dokulu `.glb`) kaynağını, bulunamadığında ise resmi **Gazebo Fuel API** (`fuel.gazebosim.org/1.0/GoogleResearch/models`) ZIP arşivlerini kullanarak 6 geometri kategorisinden toplam 12 GSO nesnesini indirip birim küpe (`[-0.5, 0.5]^3`) normalize edilmiş `gt_normalized.glb` ve standart `512 × 512` girdi görsellerine (`input_view.png`) dönüştürür.
   - Çevrimdışı yerel doğrulama ve CI testleri için 2 nesnelik sentetik 3B GT veri seti üreticisi (`create_synthetic_benchmark_dataset`) eklendi.

2. **Başsız *(Headless)* Yazılımsal Çoklu-Açı 3B İşleyici (`ai_engine/benchmark/renderer.py`):**
   - Linux/Colab ortamlarında sıkça EGL/OSMesa hatası veren OpenGL bağımlılığı olmadan deterministik çalışan, arka-yüz eleme *(back-face culling)*, Lambert yönlü stüdyo aydınlatması ve Z-buffer perspektif projeksiyonlu yazılımsal 3B renderer geliştirildi; hem dokulu/renkli 3B mesh'ler hem de 2.5B nokta bulutları birebir aynı 8 kanonik kamera açısında (`0°–315°`, `45°` adım, `15°` yükseklik) işlenmektedir.

3. **3B Geometrik Değerlendirme Motoru (`ai_engine/benchmark/geometry_metrics.py`):**
   - **Hizalama Protokolü:** GT mesh birim küpe (`[-0.5, 0.5]^3`) normalize edilir; tahmin edilen 3B çıktı, AABB rotasyon bozulmasını önlemek için **rotasyon-değişmez kütle merkezi + RMS yarıçap** ile ön ölçeklenir. Ardından 4 temel eğim × 24 yalpa açısı (çift çarpım sırası) üzerinden küresel $SO(3)$ kaba araması ve en yakın `%85` eşleşme üzerinde 20 iterasyonluk sınırlı ölçekli Umeyama ICP (`[0.75, 1.30]`) uygulanır.
   - **Metrikler:** $N=10{,}000$ yüzey örneği üzerinde simetrik $L_2$ Chamfer Distance, $\tau \in \{0.05, 0.10\}$ için Precision, Recall, F-Score ve $32^3$ voksel ızgarasında kapalı mesh'ler için katı 3B Volumetrik IoU (`binary_fill_holes`) ile tüm modeller için 3B Yüzey IoU hesaplanır.

4. **Çoklu-Açı Görsel Değerlendirme, Grafikler ve Colab Notebook (`visual_metrics.py`, `plots.py`, `runner.py`, `notebooks/stage3_colab_benchmark.ipynb`):**
   - Hizalanmış 3B tahmin ile GT mesh'in 8 açılı render'ları arasında **PSNR**, **SSIM**, **LPIPS (AlexNet)** ve **CLIP (`openai/clip-vit-base-patch32`)** kosinüs benzerliği hesaplanır.
   - `BenchmarkRunner`, her modeli VRAM'e yalnızca kendi sırası geldiğinde **bir kez (sıcak)** yükleyip 12 nesnenin tamamını koşturur, her nesne sonrası JSON checkpoint kaydeder ve sonunda `benchmark_per_object.csv`, `benchmark_results.json`, `benchmark_summary.md` ile 3 makale grafiğini üretir.

### Yerel Doğrulama Sonuçları (Bölüm 3A — Çevrimdışı CPU Testi)
- **Birim Testleri (`tests/test_ai_engine.py` + `tests/test_benchmark.py`):** **15/15 test başarıyla geçti** (döndürülmüş asimetrik 3B mesh geri-hizalama testi `CD < 0.035, F@0.05 > 0.90`, 2.5B yarım küre Precision > Recall doğrulaması, görsel özdeşlik testi `SSIM > 0.99`, sentetik veri seti ve notebook JSON doğrulaması).
- **Uçtan Uca Çevrimdışı Dry-Run (`outputs/stage3_local_dryrun/results`):** 2 sentetik 3B nesne (`Synthetic_Mug`, `Synthetic_BoxDome`) üzerinde `Depth Anything V2 Small` çalıştırılarak tüm değerlendirme akışı doğrulandı:
  - Ortalama `CD L2 = 0.2051 ± 0.0454`, `F@0.05 = 0.366 ± 0.113` (**`Precision = 0.680`** vs. **`Recall = 0.258`** — 2.5B açık kabuğun eksik arka yüz kaynaklı düşük duyarlılık imzası nicel olarak doğrulandı), `SSIM = 0.610`, sıcak CPU çıkarım `1.04 ± 0.00 sn`.

### Karşılaşılan Sorunlar, İterasyon Günlüğü ve Çözümler *(Bölüm 3A — Yerel Doğrulama)*

| Koşu | Tarih (UTC) | Başarı Oranı | Karşılaşılan Teknik Sorunlar (Kök Neden) | Uygulanan Mühendislik Çözümü |
| :---: | :---: | :---: | :--- | :--- |
| **Yerel Test 1** | 2026-12-17 13:10 | **11 / 15** *(Alignment testi başarısız)* | `test_geometry_alignment_recovers_rotated_mesh` testinde $R_y(135^\circ) R_x(90^\circ)$ ile döndürülen asimetrik mesh için `CD = 0.095` kaldı. İki kök neden tespit edildi: (1) Ön normalizasyonun rotasyona duyarlı AABB ile yapılması, (2) kaba $SO(3)$ aramasında yalnızca `R_y @ tilt` çarpım sırasının taranması. | Ön ölçekleme rotasyon-değişmez **RMS yarıçap** eşleştirmesine geçirildi ve kaba $SO(3)$ aramasına hem `R_y @ tilt` hem `tilt @ R_y` sıraları eklendi; **15/15 test geçti**. |
| **Yerel Dry-Run 2** | 2026-12-17 13:12 | **Başarılı** *(2 görsel ince ayar)* | Uçtan uca dry-run hatasız tamamlandı; ancak üretilen grafiklerin görsel kontrolünde (1) çubuk grafik değer etiketlerinin hata çubuğu (*error bar*) çizgisine değdiği ve (2) yazılımsal renderer'da arka yüzey noktalarının ince kenarlardan hafif sızdığı görüldü. | `plots.py` etiket konumu `bar_height + std + offset` olarak güncellendi; `renderer.py` içine kamera uzayında **arka-yüz eleme *(back-face culling)*** eklendi. |

### Bölüm 3B — Google Colab A100-40GB GPU (12 Nesnelik GSO) Nicel ve Nitel Benchmark Bulguları

#### Deneysel Kurulum ve Veri Seti Özeti
- **Donanım:** NVIDIA **A100-SXM4-40GB** GPU (`40 GB` VRAM), `83.47 GB` sistem RAM, `PyTorch 2.14.1+cu130`, `transformers 4.57.6`.
- **Referans 3B Veri Seti (12 Google Scanned Objects Nesnesi — 6 Kategori × 2 Nesne):**
  1. **`footwear`:** `ASICS_GELDirt_Dog_4_SunFlameBlack`, `ASICS_GELResolution_5_Flash_YellowBlackSilver`
  2. **`toy_organic`:** `Android_Figure_Panda`, `Android_Figure_Orange`
  3. **`kitchen_concave`:** `Threshold_Porcelain_Teapot_White`, `Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring`
  4. **`boxed_planar`:** `Animal_Crossing_New_Leaf_Nintendo_3DS_Game`, `5_HTP`
  5. **`cylindrical_symmetric`:** `Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White`, `Schleich_African_Black_Rhino`
  6. **`multipart_complex`:** `Razer_Taipan_White_Ambidextrous_Gaming_Mouse`, `Razer_Taipan_Black_Ambidextrous_Gaming_Mouse`
- **Değerlendirme Protokolü:** Her nesne için ortak `rembg (u2net)` ön işleme, sıcak *(warm)* model çalıştırma, rotasyon-değişmez RMS + $SO(3)$ kaba arama + 20 iterasyonluk kırpılmış Umeyama ICP hizalama, $N=10{,}000$ nokta üzerinde geometrik metrikler ve 8 kanonik açı (`0°–315°`, `45°` adım) üzerinden görsel metrikler.

#### 1. Genel Nicel Karşılaştırma Tablosu (N = 12 GSO Nesnesi, Ortalama ± Standart Sapma)

| Model / Paradigma | N | Chamfer $L_2$ ↓ | F-Score @0.05 ↑ | Precision @0.05 | Recall @0.05 | F-Score @0.10 ↑ | 3B Vol. IoU ↑ | 3B Yüzey IoU ↑ | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | CLIP ↑ | Çıkarım (sn) ↓ | Tepe VRAM (MB) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`depth_pointcloud`** *(Depth Anything V2 Small — 2.5B)* | 12 | 0.1288 ± 0.0369 | 0.552 ± 0.089 | 0.769 ± 0.125 | 0.432 ± 0.077 | 0.780 ± 0.092 | — *(2.5B)* | 0.156 ± 0.030 | 15.18 ± 2.39 | 0.768 ± 0.060 | 0.333 ± 0.065 | **0.838 ± 0.037** | **0.07 ± 0.13** *(sıcak: 0.031)* | **209.8 ± 0.2** |
| **`triposr`** *(Feed-Forward 3B Mesh)* | 12 | **0.0860 ± 0.0512** | **0.739 ± 0.150** | **0.812 ± 0.114** | **0.691 ± 0.182** | **0.899 ± 0.107** | **0.362 ± 0.165** | 0.290 ± 0.127 | 15.62 ± 2.18 | **0.800 ± 0.049** | **0.245 ± 0.073** | 0.834 ± 0.044 | **2.28 ± 0.10** | **2,380.9 ± 0.0** |
| **`zero123_instantmesh`** *(Zero123++ v1.2 + InstantMesh Large)* | 12 | 0.0896 ± 0.0573 | 0.704 ± 0.222 | 0.780 ± 0.207 | 0.654 ± 0.246 | 0.871 ± 0.134 | 0.350 ± 0.179 | **0.318 ± 0.212** | **16.05 ± 2.72** | 0.799 ± 0.056 | 0.262 ± 0.072 | 0.833 ± 0.040 | 41.02 ± 9.40 *(sıcak: ~38.2)* | 8,765.0 ± 0.0 |

#### 2. Kategori Bazlı Performans Kırılımı (Chamfer Distance $L_2$ ↓ / F-Score @0.05 ↑)

| Geometri Kategorisi | `depth_pointcloud` | `triposr` | `zero123_instantmesh` | Kategori Kazananı |
| :--- | :---: | :---: | :---: | :--- |
| **`boxed_planar`** *(3DS Kutusu, 5-HTP)* | 0.1198 / 0.555 | 0.0561 / 0.884 | **0.0489 / 0.912** | Zero123++ / InstantMesh |
| **`toy_organic`** *(Android Panda & Turuncu)* | 0.1382 / 0.539 | 0.0885 / 0.653 | **0.0426 / 0.896** | Zero123++ / InstantMesh *(açık farkla)* |
| **`kitchen_concave`** *(Çaydanlık, Tabak)* | 0.1816 / 0.498 | 0.0682 / **0.815** | **0.0632** / 0.783 | Dengeli *(Tabakta Zero123++ F=1.000)* |
| **`footwear`** *(ASICS Spor Ayakkabıları)* | 0.0989 / 0.597 | **0.0585 / 0.816** | 0.1058 / 0.621 | TripoSR |
| **`cylindrical_symmetric`** *(Kupa, Gergedan)* | 0.1352 / 0.539 | 0.1412 / **0.678** | **0.1055** / 0.612 | Karışık *(Kupada Zero123++, Gergedanda TripoSR)* |
| **`multipart_complex`** *(Razer Beyaz & Siyah Fare)* | **0.0988** / 0.581 | 0.1034 / **0.590** | 0.1714 / 0.398 | TripoSR *(siyah farede Zero123++ hata durumu)* |

#### 3. Görsel ve Veri Çıktı Referansları
- **Arşivlenmiş Tablo & JSON Kayıtları (Git takipli):** `docs/benchmark_stage3/benchmark_summary.md`, `docs/benchmark_stage3/benchmark_per_object.csv`, `docs/benchmark_stage3/benchmark_results.json`, `docs/benchmark_stage3/gso_manifest.json`
- **Makale Grafikleri & Nitel Galeri:** `outputs/stage3_gso_benchmark/benchmark_metrics_comparison.png`, `outputs/stage3_gso_benchmark/benchmark_pareto_speed_vs_accuracy.png`, `outputs/stage3_gso_benchmark/benchmark_qualitative_gallery.png`

#### 4. Aşama 3B İterasyon Günlüğü ve Hata Durumu Analizi *(Failure Cases)*

| Koşu | Tarih (UTC) | Başarı Oranı | Karşılaşılan Teknik Sorunlar / Gözlemlenen Hata Durumları | Çözüm / Bilimsel Yorum |
| :---: | :---: | :---: | :--- | :--- |
| **Colab A100 Koşusu 1 (Final)** | 2026-12-17 13:55 | **36 / 36 (%100)** | Hiçbir yazılım/CUDA/OOM hatası oluşmadı. Ancak nesne bazlı nitel analizde 2 önemli bilimsel kısıt gözlendi: (1) `Razer_Taipan_Black` (düşük kontrastlı siyah fare) örneğinde Zero123++ çoklu-açı tutarsızlığı nedeniyle `CD=0.2409 / F@0.05=0.209` hata durumu üretti; (2) `hugging-3d/gso-objects` kaynağındaki bazı GSO mesh'lerinin kanonik olmayan yan/yatay yönelimleri özellikle dik poz varsayımıyla eğitilmiş difüzyon modelinin varyansını artırdı (`F@0.05 SS: ±0.222`). | Bu bulgu doğrudan makalenin *Tartışma & Hata Durumu Analizi (Failure Cases)* bölümünde poz hassasiyeti ve düşük kontrastlı koyu nesne kısıtı olarak raporlanacaktır. |

### Makale Notları (Aşama 3 Çıkarımları — Bulgular ve Tartışma Bölümleri İçin)
1. **2.5B Açık Kabuk Kısıtının Kesin Nicel Kanıtı (Precision vs. Recall Ayrışması):** `Depth Anything V2`, görünen ön yüzeyde yüksek kesinliğe (`Precision@0.05 = 0.769`) ulaşmasına karşın arka yüzeyin tamamen eksik olması nedeniyle duyarlılıkta (`Recall@0.05 = 0.432`) dramatik düşüş yaşamaktadır. Üretken 3B önbilgi kullanan `TripoSR` (`Recall = 0.691`) ve `Zero123++` (`Recall = 0.654`), **Recall'u %51–60 artırırken** Chamfer Distance hatasını **%31–33** (`0.1288 → 0.0860 / 0.0896`) ve algısal LPIPS hatasını **%26** (`0.333 → 0.245`) azaltmaktadır.
2. **Pareto Üstünlüğü (`TripoSR`) vs. Kategori Uzmanlığı (`Zero123++ / InstantMesh`):**
   - **Genel ortalama ve verimlilikte lider `TripoSR`:** En düşük Chamfer Distance (`0.0860`), en yüksek F-Score (`0.739 @0.05`, `0.899 @0.10`), en yüksek 3B Volumetrik IoU (`0.362`), en yüksek SSIM (`0.800`) ve en düşük LPIPS (`0.245`) değerlerini **sadece `2.28 sn` çıkarım süresi** (Zero123++'dan **18× daha hızlı**) ve **`2.38 GB` VRAM** (Zero123++'dan **3.7× daha hafif**) ile elde etmiştir.
   - **Doku ve organik/düzlemsel sadakatte lider `Zero123++ / InstantMesh`:** `toy_organic` (`F@0.05 = 0.896` vs. `0.653`), `boxed_planar` (`0.912` vs. `0.884`) ve porselen tabak (`CD = 0.0193`, `F@0.05 = 1.000`, `Vol. IoU = 0.789`) gibi net dokulu ve belirgin formlu nesnelerde TripoSR'ı geride bırakarak en yüksek ortalama **PSNR (`16.05 dB`)** ve **3B Yüzey IoU (`0.318`)** değerlerine ulaşmıştır.
3. **Pratik Sistem Tasarımı Çıkarımı (Aşama 4–6 İçin):** Bu ampirik bulgular, kuracağımız Web/Mobil platformdaki **üç modlu kullanıcı deneyimini** doğrudan bilimsel olarak gerekçelendirmektedir:
   - *Anlık Ön İzleme / Çevrimdışı CPU Modu* → **Depth Anything V2** (`0.03 sn` GPU / `1.0 sn` CPU, `0.2 GB` VRAM)
   - *Varsayılan Hızlı Tam 3B Üretim (Mobil + AR)* → **TripoSR** (`2.28 sn`, `2.38 GB` VRAM, en kararlı ortalama doğruluk)
   - *Yüksek Doku / Çoklu-Açı Kalite Modu* → **Zero123++ + InstantMesh** (`~38 sn`, `8.77 GB` VRAM, organik/düzlemsel nesnelerde üstün doku sadakati)

---

## Aşama 4 — Ortak Backend API (FastAPI), Asenkron GPU İş Kuyruğu ve Hibrit Çalışma Mimarisi

- **Tarih:** 2026-12-18
- **Durum:** Tamamlandı (`backend/` modülü, SQLite kalıcı iş deposu, tek-sıralı asenkron GPU işçi kuyruğu, hibrit Colab GPU köprüsü, Cloudflare Tunnel defteri ve opsiyonel Docker paketlemesi tamamlandı; **20/20 birim ve uçtan uca API entegrasyon testi** başarıyla geçti).
- **Amaç:**
  1. **Flutter (Mobil)** ve **Vue 3 (Web)** istemcilerinin aynı REST API sözleşmesiyle fotoğraf yükleyip canlı ilerleme takibi yapabileceği, `.glb`/`.obj`/`.ply` 3B çıktıları indirebileceği ve Aşama 3 akademik benchmark sonuçlarını görüntüleyebileceği ortak sunucu katmanını (`backend/`) inşa etmek.
  2. Eşzamanlı gelen istemci isteklerinin GPU VRAM taşmasına (*CUDA Out of Memory*) yol açmasını önlemek için **HTTP isteğini kilitlemeyen (`202 Accepted`) tek-sıralı asenkron FIFO iş kuyruğu** ve `WAL` modlu `SQLite` kalıcılığı kurmak.
  3. Yerel CPU geliştirme ortamı ile **Google Colab GPU (T4/L4/A100)** arasında **hibrit çalıştırma** (`REMOTE_GPU_URL` delegasyonu veya doğrudan Colab + Cloudflare Quick Tunnel) sağlamak.

### Yöntem / Uygulanan Adımlar

1. **Modüler FastAPI Servis Katmanı (`backend/app.py`, `backend/models.py`, `backend/config.py`):**
   - `create_app(settings)` fabrika deseni ile test edilebilir, CORS destekli, Pydantic v2 şema doğrulamalı REST API geliştirildi:

| Yöntem & Uç Nokta | İşlev | Yanıt / Davranış |
| :--- | :--- | :--- |
| `GET /api/health` | Donanım (CPU/CUDA), kuyruk derinliği ve 3 modelin erişilebilirlik durumunu döner | `200 OK` (`HealthResponse`) |
| `POST /api/jobs` | Görüntü dosyası (`JPG/PNG/WEBP`, max 15 MB, Pillow bütünlük doğrulamalı) + model seçimi alır | `202 Accepted` — anında `job_id` döner |
| `GET /api/jobs/{job_id}` | Canlı aşama (`queued → preprocessing → running_* → comparing → completed`), `%` ilerleme, metrikler ve dosya URL'leri | `200 OK` (`JobDetailResponse`) |
| `GET /api/jobs` | Oturum (`session_id` / `X-Session-Id`), durum ve arama filtreli geçmiş listesi | `200 OK` (`JobListResponse`) |
| `DELETE /api/jobs/{job_id}` | Veritabanı kaydını ve diskteki tüm 3B/görsel çıktıları temizler | `200 OK` |
| `GET /api/files/{job_id}/{rel_path}` | `.glb` (`model/gltf-binary`), `.ply`, `.obj`, `.png` dosyalarını yol-aşımı (*path traversal*) korumasıyla sunar | `200 OK` (`FileResponse`) |
| `GET /api/benchmark` | Aşama 3'te arşivlenen 12 nesnelik GSO A100 benchmark JSON sonuçlarını Web/Mobil panellere servis eder | `200 OK` (JSON) |

2. **Kalıcı `SQLite` Deposu ve Tek-Sıralı Asenkron İş Kuyruğu (`backend/database.py`, `backend/worker.py`):**
   - `JobDatabase`, `PRAGMA journal_mode=WAL`, iş parçacığı kilidi (`threading.Lock`) ve deterministik bağlantı kapatma (`contextlib.closing`) ile eşzamanlı okuma/yazma güvenliği sağlar; sunucu yeniden başlatıldığında yarım kalan işleri kurtarır (`recover_stale_jobs`).
   - `JobQueueWorker`, tek bir arka plan işçi iş parçacığıyla işleri sırayla yürütür; yerel CPU modunda tekrarlanan istekleri hızlandırmak için `rembg` ve `Depth Anything V2` modellerini sıcak (*warm*) tutar; ağır GPU modeller (`TripoSR`, `Zero123++`) arası belleği `unload()` + `torch.cuda.empty_cache()` ile temizler.
   - **Hibrit Colab GPU Delegasyonu:** Yerel bilgisayarda CUDA bulunmadığında ve `REMOTE_GPU_URL` tanımlıysa, `triposr` veya `zero123` içeren işler otomatik olarak uzak Colab GPU sunucusuna iletilir, durumu canlı yansıtılır ve üretilen `.glb`/`.obj`/`.ply` çıktıları yerel depolamaya aynalanır.

3. **Canlı Colab GPU Sunucusu ve Docker Paketlemesi:**
   - `notebooks/stage4_colab_gpu_server.ipynb`: Google Colab GPU üzerinde `uvicorn backend.app:app` sunucusunu başlatıp token/kayıt gerektirmeyen **Cloudflare Quick Tunnel** (`https://*.trycloudflare.com`) ile Mobil ve Web istemcilerine açar.
   - `Dockerfile`, `docker-compose.yml`, `.dockerignore` ve `requirements-backend.txt`: Ekip arkadaşları ve sunucu dağıtımı için isteğe bağlı tek komutluk konteyner altyapısı eklendi.

### Kullanılan Sürümler ve Doğrulama Sonuçları
- **Backend Paketleri:** `fastapi 0.168.3`, `uvicorn 0.58.0`, `starlette 1.10.0`, `python-multipart 0.0.37`, `httpx 0.29.0`, `pydantic 2.14.4`.
- **Otomatik Test Paketi (`tests/test_ai_engine.py` + `tests/test_benchmark.py` + `tests/test_backend_api.py`):** **20/20 test başarıyla geçti (`29 sn` toplam)**.
  - Gerçek uçtan uca entegrasyon testinde (`test_end_to_end_async_depth_job_and_file_download`) `sample_sneaker.jpg` dosyası `POST /api/jobs` ile gönderilerek `< 3 sn` içinde `202 Accepted` alındığı, arka plan kuyruğunun `rembg` + `Depth Anything V2` ile `>50,000` noktalı `.ply` ürettiği, `/api/files/...` üzerinden geçerli ikili `ply` dosyasının indirildiği, `/api/jobs` geçmişinde listelendiği ve `DELETE` ile temizlendiği doğrulandı.
  - Güvenlik ve doğrulama testlerinde bozuk görsel (`400`), geçersiz uzantı (`400`), geçersiz model adı (`400`), yol aşımı (*path traversal* — `403/404`) ve `/api/benchmark` (12 GSO nesnesi, 36 kayıt — `200`) uç noktaları doğrulandı.

### Karşılaşılan Sorunlar, İterasyon Günlüğü ve Çözümler *(Aşama 4 Deneyim Kaydı)*

| Koşu | Tarih (UTC) | Başarı Oranı | Karşılaşılan Teknik Sorunlar (Kök Neden) | Uygulanan Mühendislik Çözümü |
| :---: | :---: | :---: | :--- | :--- |
| **Kurulum 1** | 2026-12-18 14:59 | **Başarısız** *(pip engeli)* | Windows Uygulama Denetimi (*Smart App Control*) `.venv\Scripts\pip.exe` yürütülebilir sarmalayıcısını engelledi (`ApplicationFailedException`). | Paket kurulumu doğrudan imzalı Python yorumlayıcısı üzerinden `.\.venv\Scripts\python.exe -m pip install -r requirements-backend.txt` ile yapılarak sorunsuz tamamlandı. |
| **Test Koşusu 1** | 2026-12-18 15:03 | **16 / 20** *(`WinError 32`)* | Uçtan uca API testindeki tüm doğrulamalar geçti ancak geçici dizin temizlenirken Windows `jobs.db` üzerinde açık dosya kilidi (`PermissionError: WinError 32`) fırlattı. Kök neden: Python `sqlite3`'te `with conn:` bağlam yöneticisinin yalnızca işlemi commit edip bağlantıyı kapatmaması (`conn.close()` çağrılmaması). | `backend/database.py` içindeki tüm sorgular `contextlib.closing(self._connect())` ile sarılarak her işlem sonrası dosya tanıtıcısının deterministik kapanması sağlandı (üretimde FD sızıntısı da önlendi). |
| **Test Koşusu 2** | 2026-12-18 15:04 | **17 / 20** *(`ValueError`)* | `TripoSR` `skimage_shim` testi çalıştıktan sonra `GET /api/health` çağrıldığında `importlib.util.find_spec("torchmcubes")` çağrısı `ValueError: torchmcubes.__spec__ is None` hatası verdi (üretimde bir TripoSR işinden sonra sağlık kontrolünün çökmesine yol açabilecek gerçek bir kenar durum). | `ai_engine/pipelines/triposr_pipeline.py` içinde sentetik `torchmcubes` modülüne geçerli `importlib.machinery.ModuleSpec` atandı ve güvenli `_has_module()` yardımcısı eklendi. |
| **Test Koşusu 3 (Final)** | 2026-12-18 15:05 | **20 / 20 (%100)** | Tüm birim testleri (`ai_engine`, `benchmark`) ve uçtan uca FastAPI kuyruk/indirme/güvenlik testleri sıfır hatayla geçti. | Aşama 4 tamamlandı; API sözleşmesi Flutter (Aşama 5) ve Vue 3 (Aşama 6) istemcileri için donduruldu. |

### Makale Notları (Aşama 4 Çıkarımları — Sistem Mimarisi Bölümü İçin)
- **İstemci Bağımsız Ortak Servis Katmanı:** Mobil ve Web istemcilerinin doğrudan ağır 3B derin öğrenme modellerini yürütmesi donanımsal olarak mümkün olmadığından, `202 Accepted` + durum sorgulama (*polling*) tabanlı asenkron REST mimarisi hem HTTP zaman aşımı riskini ortadan kaldırmakta hem de tek-sıralı GPU kuyruğu ile 15 GB VRAM'li bulut sunucularında eşzamanlı OOM çökmesini yapısal olarak engellemektedir.
- **Hibrit Dağıtım Esnekliği:** Aynı `FastAPI` kod tabanı hem yerel CPU geliştirme ortamında (anlık `Depth Anything V2` çıkarımıyla) hem de Google Colab GPU + Cloudflare Tunnel üzerinden tam 3'lü canlı demo sunucusu olarak hiçbir istemci değişikliği gerektirmeden çalışabilmektedir.

---

## Aşama 5 — Web Uygulaması (Vue 3 + Vite + Three.js Etkileşimli 3B Karşılaştırma Arayüzü)

- **Tarih:** 2026-12-18
- **Sıra Güncellemesi Notu:** Planlanan Aşama 5 (Flutter Mobil) ve Aşama 6 (Vue 3 Web) sırası, Backend API tamamlanır tamamlanmaz tarayıcı üzerinden anında canlı etkileşimli 3B test yapabilmek amacıyla kullanıcı kararıyla değiştirilmiş; önce **Web Uygulaması** geliştirilmiş, **Flutter Mobil Uygulaması** bir sonraki aşamaya alınmıştır.
- **Durum:** Tamamlandı (`web/` Vue 3 + Vite + Three.js uygulaması geliştirildi, `vite build` üretim derlemesi `1.70 sn`'de sıfır hatayla geçti ve yerel FastAPI + Vite canlı geliştirme sunucuları doğrulandı).
- **Amaç:**
  1. Ortak `FastAPI` arka ucuna bağlanarak tek nesne fotoğrafı yükleme, model seçimi (`Depth Anything V2`, `TripoSR`, `Zero123++` veya toplu karşılaştırma) ve canlı asenkron iş takibi sunan modern bir web stüdyosu oluşturmak.
  2. Üretilen `.ply` (nokta bulutu) ve `.glb` / `.obj` (kapalı 3B mesh) çıktılarını **Three.js** tabanlı etkileşimli 360° görüntüleyicide **senkronize kameralı bölünmüş ekran *(split-view)*** düzeninde yan yana kıyaslamak.
  3. Geçmiş işlerin aranabilir/filtrelenebilir **Galeri** görünümünü, tek tıkla **Yerel PC ↔ Colab Cloudflare Tunnel** sunucu geçişini ve Aşama 3'teki **12 nesnelik GSO akademik benchmark** verilerinin görsel panelini sunmak.

### Yöntem / Uygulanan Adımlar

1. **Mimari ve Tasarım Sistemi (`web/src/style.css`, `web/src/api.js`, `web/src/App.vue`):**
   - Proje dokümantasyonuyla tutarlı, yüksek okunabilirlikli açık mimari tasarım dili (`#F8FAFC` zemin, `#FFFFFF` kartlar, `#0F172A` tipografi, `#1D4ED8` / `#0F766E` vurgular, `#111827` 3B sahne) benimsendi.
   - `web/src/api.js` ile oturum kimliği (`X-Session-Id`) ve dinamik sunucu adresi yönetimi (`localStorage`) kuruldu; üst çubuktaki **Sunucu Seçici** üzerinden tek tıkla yerel `http://127.0.0.1:8000` ile canlı Colab `https://*.trycloudflare.com` arasında geçiş yapılabilmektedir.

2. **Senkronize Three.js 3B Görüntüleyici (`web/src/components/Viewer3D.vue`):**
   - `GLTFLoader` (`.glb`), `OBJLoader` (`.obj`) ve `PLYLoader` (`.ply`) desteklenir; yüklenen her varlık otomatik merkezlenip `1.28` birim çapına ölçeklenir ve 3 noktalı stüdyo aydınlatması + zemin ızgarasıyla sahnelenir.
   - `OrbitControls` üzerinden 360° döndürme/yakınlaştırma, mesh'ler için **Tel Kafes *(Wireframe)***, nokta bulutları için **Nokta Boyutu *(Point Size)*** kaydırıcısı, **Derinlik Haritası / Zero123++ 6-Açı Grid** geçiş sekmeleri, otomatik döndürme ve doğrudan `.glb`/`.obj`/`.ply` indirme düğmeleri eklendi.
   - **Senkronize Bölünmüş Ekran:** Herhangi bir 3B penceredeki kamera hareketi `camera-move` olayıyla (`isApplyingSync` döngü korumasıyla) diğer tüm açık 3B pencerelere anlık yansıtılır.

3. **Üç Ana Uygulama Görünümü:**
   - **3B Üret & Kıyasla (`StudioView.vue`):** Sürükle-bırak yükleme, `rembg` arka plan temizlenmiş önizleme, `/api/health` tabanlı canlı donanım/erişilebilirlik rozetleri, gelişmiş parametre paneli (`rembg` modeli, FoV, difüzyon adımı, ablasyon anahtarı), canlı ilerleme çubuğu, 1–3 sütunlu senkronize 3B görüntüleyici ve canlı metrik tablosu.
   - **Geçmiş & Galeri (`GalleryView.vue`):** `GET /api/jobs` entegrasyonu, dosya adı / job ID arama, durum ve oturum filtresi, 3B stüdyoda yeniden açma ve silme.
   - **Akademik Benchmark (`BenchmarkView.vue`):** `GET /api/benchmark` üzerinden Aşama 3'teki **12 GSO nesnesi × 3 model (36 değerlendirme)** sonuçlarını KPI kartları, 6 metrikli karşılaştırma çubukları, genel Ortalama ± SS tablosu ve kategori filtreli 36 satırlık nesne detay tablosuyla canlı sunar.

### Kullanılan Sürümler ve Doğrulama Sonuçları
- **Ön Yüz Yığını:** Node.js `v24.18.0`, npm `11.16.0`, `vue 3.5.13`, `vite 6.4.6`, `@vitejs/plugin-vue 5.2.1`, `three 0.172.0`.
- **Üretim Derlemesi (`npm run build`):** İterasyon 2 (Kalite İyileştirme Paketi) sonrasında `29` modül `1.78 sn` içinde sıfır hatayla derlendi (`index.css`: `18.62 kB` / `4.03 kB gzip`, `index.js`: `716.47 kB` / `195.59 kB gzip`).
- **Otomatik Doğrulama Paketi:** `tests/test_ai_engine.py`, `tests/test_benchmark.py` ve `tests/test_backend_api.py` içindeki **21/21 test (`18.33 sn`)** sıfır hatayla geçti (UV dokulu `.obj → .glb` doku koruma testi ve yeni varsayılan parametre testleri dâhil).
- **Canlı Çalıştırma Doğrulaması:** Yerel FastAPI (`http://127.0.0.1:8000`), Vite (`http://localhost:5173`) ve Colab Tesla T4 Cloudflare Quick Tunnel uçtan uca bağlanarak canlı tarayıcı testleri gerçekleştirildi.

### Karşılaşılan Sorunlar, İterasyon Günlüğü ve Çözümler *(Aşama 5 Deneyim Kaydı)*

| Koşu | Tarih (UTC) | Başarı Oranı | Karşılaşılan Teknik Sorunlar (Kök Neden) | Uygulanan Mühendislik Çözümü |
| :---: | :---: | :---: | :--- | :--- |
| **Kurulum & Derleme 1** | 2026-12-18 15:12 | **Başarılı** *(0 hata)* | `npm install` sırasında `npm 11` güvenlik politikası `esbuild` postinstall betiği için bilgi uyarısı (`allow-scripts`) verdi; ancak `vite build` mevcut platform ikilisiyle `1.70 sn` içinde sorunsuz tamamlandı. | `web/node_modules/` ve `web/dist/` `.gitignore` içine eklendi; Vite geliştirme sunucusuna `/api` proxy kuralı tanımlandı. |
| **Canlı Test 1 (Colab T4 — Parlak Siyah Araç)** | 2026-12-18 16:03 | **Çalıştı** *(Görsel kalite yetersiz)* | `Depth Anything V2` nokta bulutu net görünürken, `TripoSR` ve `Zero123++ / InstantMesh` çıktıları koyu, bulanık ve detaysız algılandı. **Dört kök neden saptandı:** (1) `InstantMesh`'te `export_texmap=False` olduğu için yüksek çözünürlüklü UV dokusu yerine düşük çözünürlüklü köşe renkleri (*vertex color*) kullanılıyordu; (2) koyu `#111827` sahne + IBL eksikliği siyah nesnelerin konturunu yutuyordu; (3) girdi görseli düşük çözünürlüklü, parlak yansımalı siyah bir araç küçük resmiydi (`images.jpeg` — Aşama 3'teki `Razer_Taipan_Black` zorluk sınıfı); (4) `u2net` koyu tekerlek/asfalt sınırlarını yumuşatıyordu ve `TripoSR` varsayılan `256` çözünürlükle kameraya ters açıyla açılıyordu. | **Seçenek A — Kalite & Görselleştirme İyileştirme Paketi** uygulandı: (1) `Zero123Pipeline`'da `export_texmap=True` varsayılan yapıldı (hata durumunda güvenli geri dönüşlü), `trimesh.load(..., process=False)` ile UV dokunun `.glb` içine gömülmesi sağlandı; (2) `TripoSRPipeline`'da GPU `mc_resolution=320` ve `+Z` ön yüz yönelimi eklendi; (3) `Viewer3D.vue`'ya `RoomEnvironment` + `PMREMGenerator` stüdyo IBL aydınlatması, varsayılan **Açık Stüdyo Zemini (`#E2E8F0`)** + **Açık/Koyu Zemin** geçişi ve mat PBR tonlaması eklendi; (4) Web varsayılan segmentasyonu `isnet-general-use` yapıldı ve yeni parametreler `backend/app.py` + `worker.py` (uzak GPU vekili dâhil) üzerinden açıldı. |
| **Doğrulama 2 (İterasyon 2 Final)** | 2026-12-18 16:18 | **21 / 21 (%100)** + **`vite build` OK** | Yeni `export_texmap` ve `triposr_mc_res` parametrelerinin çevrimdışı birim testleri ve üretim derlemesini bozup bozmadığı kontrol edildi. | `tests/test_ai_engine.py`'ye `test_option_a_quality_defaults_and_uv_glb_export` eklendi; **21/21** Python testi (`18.33 sn`) ve `vite build` (`1.78 sn`) sıfır hatayla doğrulandı. |
| **Colab Tünel Stabilizasyonu** | 2026-12-18 16:40 | **Düzeltildi** *(JSON + test OK)* | `stage4_colab_gpu_server.ipynb` 3. hücresi yeniden çalıştırıldığında eski `uvicorn`/`cloudflared` süreçleri port `8000`'i tutabiliyor, `subprocess.PIPE` üzerinden çalışan `cloudflared` kopabiliyor ve erken tıklamada `DNS_PROBE_POSSIBLE` hatası alınabiliyordu. | `notebooks/stage4_colab_gpu_server.ipynb` 3. hücresi güncellendi: önceki süreçler için güvenli `pkill`, `127.0.0.1:8000/api/health` açılış doğrulaması, `cloudflared --protocol http2` + `/content/cloudflared.log` (SIGPIPE önleyici) ve dış `trycloudflare.com/api/health` HTTP `200` hazır bekleme döngüsü eklendi. |
| **Canlı Test 2 (Seçenek A + Tünel Kesintisi)** | 2026-12-18 17:36 | **Çalıştı** *(Tavan kalitesi aşılamadı)* | (1) Aynı Colab IP'sinden kısa sürede çok tünel açılınca Cloudflare Quick Tunnel hız sınırına takıldı; yedek `localhost.run` ise `.app.lhr.life` biçimini kullanıyor ve ~10 dk'da anonim oturumu kapatıyor (`No tunnel here`). (2) `TripoSR` (`mc_res=320`: `6.99 sn`, `3,115 MB VRAM`, `75,800 V / 151,508 F`, kapalı ağ `Evet`, `2.89 MB`) silüeti iyileştirse de 2024 model tavanında kaldı; `Zero123++ / InstantMesh` (`179.08 sn`, `8,519 MB VRAM`, `44,353 V / 61,896 F`, `2.77 MB`) ise parlak siyah araçta gövdeyi dikey eksende yassılaştırdı. | (1) `stage4_colab_gpu_server.ipynb`'ye **Cloudflare → `localhost.run` (`.app.lhr.life` uyumlu)** otomatik yedek tünel geçişi ve mevcut işleri kaybetmeden 3 sn'de tünel yenileyen ayrı hücre eklendi. (2) 2024 modellerinin mimari tavanını aşmak için **Seçenek B (4. Nesil SOTA Model: Tencent `Hunyuan3D-2`)** entegrasyonuna geçildi. |
| **İterasyon 3 — Seçenek B (`Hunyuan3D-2` 4. Paradigma)** | 2026-12-18 17:49 | **22 / 22 (%100)** + **`vite build` OK** | İlk birim test koşusunda `test_hunyuan3d_readiness_and_cpu_skip` içindeki yapay `PreprocessResult` örneğinde `bbox_xyxy` alanı eksik kaldığı için `TypeError` alındı (`21/22`). | `ai_engine/pipelines/hunyuan3d_pipeline.py` (3B Yerel Flow-Matching DiT + sıralı VRAM temizlemeli PBR Boyama ve güvenli şekil-only geri dönüş), `cli.py`, `backend/{config,app,worker}.py`, `web/src/{api.js,App.vue,components/StudioView.vue}` ve `notebooks/stage4_colab_gpu_server.ipynb` (L4/A100 öncelikli `Hunyuan3D-2` + `custom_rasterizer` kurulumu) tamamlandı. Eksik test alanı düzeltilerek **22/22** Python testi (`16.13 sn`) ve `vite build` (`2.34 sn`) sıfır hatayla doğrulandı. |
| **Canlı Test 3 (Colab — `Hunyuan3D-2` İlk Koşu)** | 2026-12-18 18:05 | **Hata → Düzeltildi** | `Hunyuan3D-2` Colab'da başarıyla kuruldu ve `Yerel GPU` olarak tanındı, ancak çıkarım başlangıcında `track_resources(use_cuda=True)` çağrısı `ai_engine/metrics.py` imzasıyla uyuşmadığından `TypeError` fırlattı. | `ai_engine/pipelines/hunyuan3d_pipeline.py` içinde `track_resources()` imzası düzeltildi (CUDA bellek takibi `ResourceMonitor` içinde zaten otomatik yapılmaktadır). |
| **Kalıcı Tünel Yükseltmesi (`ngrok` + Toleranslı Polling)** | 2026-12-18 18:22 | **Doğrulandı** *(`vite build` + JSON OK)* | Ücretsiz anonim `localhost.run` oturumlarının ~10 dk'da kesilmesi ve `StudioView.vue`'nun ilk tek ağ kesintisinde polling'i durdurması, büyük ağırlık indirmeleri sırasında `Durum takibi hatası: Failed to fetch` hatasına yol açıyordu. | `notebooks/stage4_colab_gpu_server.ipynb` içine `pyngrok` + `NGROK_AUTHTOKEN` (Colab Secrets uyumlu) birincil kalıcı tünel eklendi (`Cloudflare → localhost.run` yedekli); `web/src/api.js`, `Viewer3D.vue` (`PLY`/`OBJ`/`GLTF` yükleyicileri) ve `backend/worker.py`'ye `ngrok-skip-browser-warning` başlığı, `StudioView.vue`'ya ise 6 denemelik yeniden bağlanma toleransı eklendi. |
| **Canlı Test 4 (Colab L4 — `Hunyuan3D-2` Şekil Başarılı, PBR `trust_remote_code` Hatası)** | 2026-12-19 14:19 | **Kısmi → Düzeltildi** *(Şekil %100 OK, PBR yaması eklendi)* | `NVIDIA L4 (22.5 GB)` üzerinde `Hunyuan3D-2` **19,890 vertex / 40,000 face (`5,708 MB VRAM`, `142.59 sn` ilk indirme dâhil)** ile yüksek detaylı 3B Mustang geometrisini (jant, ayna, far ve arka stoplar dâhil) kusursuz üretti; ancak PBR boyama aşamasında güncel `diffusers` kütüphanesi `hy3dgen/texgen/utils/multiview_utils.py:34` satırında `trust_remote_code=True` parametresi eksik olduğu için `ValueError` fırlattı ve sistem güvenli biçimde `fallback_shape_only` (dokusuz şekil) kaydetti. Ayrıca defterde "Tümünü çalıştır" sırasında 4. hücredeki yedek tünel hücresinin 3. hücredeki `ngrok` tünelini kapattığı saptandı. | `ai_engine/pipelines/hunyuan3d_pipeline.py` içine otomatik ve idempotent `patch_hunyuan3d_multiview_utils()` yaması eklendi (`custom_pipeline=custom_pipeline_path, trust_remote_code=True`); `notebooks/stage4_colab_gpu_server.ipynb` içindeki çakışan 4. tünel hücresi kaldırıldı ve `.gitignore`/`.env.example` eklendi. |

### Makale Notları (Aşama 5 Çıkarımları — Web İstemci ve Jenerasyon Kıyaslaması İçin)
- **Senkronize Çoklu-Model Görsel Kıyaslama:** Aynı 2B fotoğraftan üretilen nokta bulutu (`.ply`) ve kapalı 3B ağların (`.glb`) tek bir kamera etkileşimiyle eşzamanlı döndürülebilmesi, nicel metriklerin *(Chamfer Distance, Recall)* ötesinde arka yüz eksikliği ve doku kalitesi farklarının son kullanıcı ve araştırmacılar tarafından anında gözlemlenmesini sağlamaktadır.
- **Sunum Kalitesi vs. Model Kapasitesi Ayrımı:** Canlı kullanıcı testinde gözlemlendiği üzere, 3B yeniden yapılandırmanın algılanan görsel kalitesi yalnızca sinir ağı ağırlıklarına değil, aynı zamanda **UV doku pişirme (*texture baking*)**, **çevre haritalı stüdyo aydınlatması (*IBL / RoomEnvironment*)** ve **ön-işleme segmentasyon keskinliğine (`isnet-general-use`)** de doğrudan bağlıdır.
- **Kuşaklar Arası Mimari Sıçrama (2024 vs. 2025/2026):** Parlak siyah otomobil (`images.jpeg`) üzerindeki canlı deney, erken 2024 modellerinin (`TripoSR` 313M, `Zero123++ / InstantMesh` 1.3B) karmaşık speküler yüzeylerdeki yapısal tavanını doğrulamış; sistemin modüler `BasePipeline` mimarisi sayesinde tek bir sınıf eklenerek **4. paradigma olan 3B yerel akış eşleme (*3D Native Flow-Matching DiT + Multi-View PBR Paint — Hunyuan3D-2*)** hattının tüm CLI, FastAPI, Colab ve Web katmanlarına sorunsuz entegre edilebildiği gösterilmiştir.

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
- **Karşılaşılan Sorunlar, İterasyon Günlüğü ve Çözümler *(Zorunlu)*:**
  - *İterasyon Günlüğü Tablosu:* `Koşu | Tarih | Başarı Oranı | Karşılaşılan Hata & Kök Neden | Uygulanan Mühendislik Çözümü`
  - *Kök Neden & Çözüm Özeti:* Her teknik sorunun kısa teknik açıklaması ve doğrulama sonucu.
- **Makale Notları (Bulgular / Tartışma için çıkarımlar):** ...
