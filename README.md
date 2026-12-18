<div align="center">

<img src="assets/banner.png" alt="Single-Image 3D Object Reconstruction" width="100%" />

<br />
<br />

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-1E293B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-1E293B?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-1D4ED8?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20%2B%20AR-1D4ED8?style=flat-square&logo=flutter&logoColor=white)](https://flutter.dev/)
[![Vue 3](https://img.shields.io/badge/Web-Vue%203%20%2B%20Three.js-0F766E?style=flat-square&logo=vuedotjs&logoColor=white)](https://vuejs.org/)

<p>
  <a href="#projenin-amacı-ve-kapsamı">Amaç</a> •
  <a href="#yöntem-ve-karşılaştırılan-yaklaşımlar">Yaklaşımlar</a> •
  <a href="#sistem-mimarisi">Sistem Mimarisi</a> •
  <a href="#platform-bileşenleri">Bileşenler</a> •
  <a href="#kurulum-ve-kullanım">Kurulum</a> •
  <a href="#geliştirme-yol-haritası">Yol Haritası</a> •
  <a href="#dokümantasyon">Dokümantasyon</a>
</p>

</div>

---

## Projenin Amacı ve Kapsamı

Tek bir 2B fotoğraftan doğru ve eksiksiz bir 3B nesne modeli üretmek, **3B Bilgisayarlı Görü (3D Computer Vision)** alanının temel ve zorlu problemlerinden biridir. Bu proje, birbirini tamamlayan iki ana hedef üzerine kuruludur:

1. **Akademik / Bilimsel Amaç:** Tek görüntüden 3B rekonstrüksiyon yapan üç farklı paradigmayı (**Monoküler Derinlik Tabanlı Nokta Bulutu**, **Feed-Forward 3B Üretim — TripoSR** ve **Multi-View Diffusion — Zero123++ / InstantMesh**) geometrik doğruluk, görsel tutarlılık ve donanım/hesaplama maliyeti açısından kontrollü deneylerle karşılaştırıp akademik bir çalışmaya dönüştürmek.
2. **Mühendislik / Ürün Amacı:** Modelleri yalnızca komut satırında çalışan prototipler olarak bırakmak yerine; kullanıcıların telefon kamerasından veya web tarayıcısından tek bir fotoğraf yükleyerek 3B modeller üretebildiği, farklı yaklaşımları **360° etkileşimli görüntüleyicide yan yana kıyaslayabildiği**, metrikleri inceleyip `.glb` / `.obj` / `.ply` çıktıları indirebildiği ve mobilde **AR (Artırılmış Gerçeklik)** ile önizleyebildiği uçtan uca bir platform geliştirmek.

---

## Yöntem ve Karşılaştırılan Yaklaşımlar

Tüm modeller, karşılaştırmanın adil ve tekrarlanabilir olması için aynı ön işleme hattından (**`rembg / U²-Net`** arka plan segmentasyonu, bağlı bileşen temizliği ve `512 × 512` hizalı kare çerçeveleme) geçirilir ve ortak **`BasePipeline`** arayüzü üzerinden çalıştırılır:

| Yaklaşım / Paradigma | Kullanılan Model | Çıktı Türü | Temel Özellikler | Hedef Çalıştırma Ortamı |
| :--- | :--- | :---: | :--- | :--- |
| **Derinlik Tabanlı Nokta Bulutu (2.5B)** | **Depth Anything V2** + Open3D / SciPy | `.ply` + Derinlik `.png` | Tek görüntüden derinlik haritası tahmin eder ve pinhole kamera geometrisiyle 3B uzaya geri yansıtır. Çok hızlıdır ve CPU'da dahi çalışır; ancak yalnızca görünen ön yüzü çıkarır. | Yerel CPU / GPU |
| **Feed-Forward 3B Üretim (Tam 3B)** | **TripoSR** (`stabilityai/TripoSR`) | Kapalı Mesh (`.glb` / `.obj`) | Büyük 3B veri setlerinden öğrendiği önbilgi *(3D prior)* ile görünmeyen arka ve yan yüzleri tek geçişte tahmin ederek kapalı, renkli bir 3B ağ üretir. | Bulut GPU (Colab T4) |
| **Multi-View Diffusion (Tam 3B)** | **Zero123++** + **InstantMesh** | Kapalı Mesh (`.glb` / `.obj`) | Girdi nesnenin tutarlı çoklu açı görünümlerini üretir ve bunları yüksek doku kalitesine sahip kapalı bir 3B ağ modeline dönüştürür. | Bulut GPU (Colab T4/L4) |

### Değerlendirme Metrikleri

Karşılaştırmalar iki katmanlı bir değerlendirme çerçevesiyle yapılır:
- **Canlı Sistem Metrikleri (Her işlemde otomatik ölçülür):** Ön işleme süresi, model yükleme ve çıkarım süresi *(sn)*, tepe RAM / GPU VRAM tüketimi *(MB)*, nokta / vertex / face sayısı ve dosya boyutu *(MB)*.
- **Akademik Benchmark Metrikleri (Referans 3B veri seti — Google Scanned Objects üzerinde):** Geometrik doğruluk için **Chamfer Distance (CD)**, **F-Score** ve **3B IoU**; çoklu-açı görsel benzerlik için **PSNR**, **SSIM**, **LPIPS** ve **CLIP Score**.

---

## Sistem Mimarisi

Ağır 3B derin öğrenme modelleri doğrudan mobil cihazlarda veya tarayıcıda çalışamayacağından sistem, **Ortak Backend API + Asenkron İş Kuyruğu + Hibrit (Yerel CPU & Bulut GPU) Yapay Zeka Motoru** mimarisiyle tasarlanmıştır:

<div align="center">
  <img src="assets/architecture.png" alt="Sistem Mimarisi ve Veri Akışı" width="100%" />
</div>

### Temel Mimari Prensipler
- **Modüler Pipeline Soyutlaması:** Her 3B model `ai_engine/pipelines/base.py` içindeki `BasePipeline` sözleşmesini uygular; yeni bir model eklemek API veya istemci kodunu değiştirmez.
- **Hibrit Donanım Stratejisi:** Hafif ön işleme (`rembg`) ve derinlik tabanlı nokta bulutu (`Depth Anything V2`) yerel CPU'da geliştirilip test edilebilirken, yüksek VRAM gerektiren üretken 3B modeller (`TripoSR`, `Zero123++`) ve benchmark deneyleri Google Colab / Bulut GPU üzerinde çalıştırılır.
- **Asenkron İş Kuyruğu & OOM Koruması:** İstemciden gelen istekler HTTP bağlantısını kilitlemeden `job_id` döndürür ve GPU belleğinin dolmasını önlemek için işler sıralı olarak işlenir.

---

## Platform Bileşenleri

| Katman | Teknoloji Yığını | Planlanan / Geliştirilen Yetenekler |
| :--- | :--- | :--- |
| **Yapay Zeka Motoru (`ai_engine/`)** | Python, PyTorch, `rembg`, Depth Anything V2, TripoSR, Zero123++, Open3D / SciPy, Trimesh | Otomatik ön işleme, 3'lü çıkarım hatları, istatistiksel aykırı değer temizliği (SOR), `.ply`/`.glb`/`.obj` dışa aktarımı ve otomatik kaynak/geometri metrik ölçümü |
| **Backend API** | FastAPI, Asenkron İş Kuyruğu, SQLite / PostgreSQL | Web ve mobil için ortak REST uç noktaları, dosya/metrik depolama, canlı iş durumu takibi ve hibrit Colab GPU işçi bağlantısı |
| **Mobil Uygulama (Öncelikli)** | Flutter (Dart), Kamera, `model_viewer_plus` / Three.js WebView | Kılavuz çerçeveli kamera çekimi ve galeri seçimi, etkileşimli 3B `.glb`/`.ply` inceleme, metrik özeti ve **AR (Scene Viewer / AR Quick Look)** önizleme |
| **Web Uygulaması** | Vue 3, Vite, Three.js | Sürükle-bırak yükleme, senkronize kameralı bölünmüş ekran *(split-view)* 3B karşılaştırma, geçmiş galerisi ve akademik benchmark grafik sayfası |

---

## Proje Dizin Yapısı

```text
3D Computer Vision/
├── ai_engine/
│   ├── schemas.py                  # Ön işleme, çıkarım ve metrik veri şemaları (JSON)
│   ├── preprocessing.py            # rembg (U²-Net) segmentasyon, bağlı bileşen temizliği & hizalama
│   ├── metrics.py                  # Süre, tepe RAM/VRAM ölçer (ResourceMonitor) & ortam bilgisi
│   ├── download_models.py          # Yerel model önbelleği (.model_cache/) indirici
│   ├── cli.py                      # Komut satırı çalıştırıcı
│   └── pipelines/
│       ├── base.py                 # Soyut BasePipeline arayüzü
│       ├── depth_pointcloud.py     # Depth Anything V2 -> 3B Nokta Bulutu (Open3D + SciPy yedek)
│       ├── triposr_pipeline.py     # TripoSR adaptörü (CPU/CUDA + bellek koruma kontrolü)
│       └── zero123_pipeline.py     # Zero123++ / InstantMesh adaptör arayüzü
├── assets/                         # README başlık ve sistem mimarisi görselleri
├── data/samples/                   # Örnek test görselleri
├── docs/
│   ├── 01_proje_analizi_ve_gereksinimler.md
│   └── 02_ilerleme_ve_deney_raporu.md
├── tests/
│   └── test_ai_engine.py           # Birim testleri
├── requirements-local.txt          # Yerel geliştirme bağımlılıkları
└── README.md
```

---

## Kurulum ve Kullanım

> **Gereksinim:** **Python 3.10 veya 3.11** (Windows, macOS veya Linux). Yerel geliştirme için Docker gerekmez.

### 1. Ortamı Hazırla

**Windows (PowerShell):**
```powershell
git clone <repo-url>
cd "3D Computer Vision"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone <repo-url>
cd "3D Computer Vision"
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Bağımlılıkları Kur

- **NVIDIA GPU olmayan bilgisayarlar (CPU kurulumu — hafif):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements-local.txt
  ```
- **NVIDIA GPU bulunan bilgisayarlar (CUDA destekli):**
  ```bash
  pip install torch torchvision
  pip install -r requirements-local.txt
  ```

> **Not (Windows):** Windows Uygulama Denetimi *(Smart App Control)* nedeniyle `open3d` DLL'i engellenirse, sistem otomatik olarak matematiksel açıdan eşdeğer **SciPy `cKDTree` + NumPy + ikili `.ply`** yedek motorunu devreye alır.

### 3. Komut Satırından Çalıştır

```bash
python -m ai_engine.cli \
  --image data/samples/sample_sneaker.jpg \
  --pipelines depth_pointcloud \
  --output-dir outputs/run_01
```

İlk çalıştırmada gerekli model ağırlıkları otomatik indirilir. Çıktı klasöründe `pointcloud.ply`, `depth_map.png`, `multiview_preview.png` ve tüm sistem/geometri ölçümlerini içeren `experiment_metrics.json` oluşturulur.

| Parametre | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `--image` | *(zorunlu)* | Girdi nesne fotoğrafı (`.jpg`, `.png`, `.webp`) |
| `--pipelines` | `depth_pointcloud` | Çalıştırılacak hatlar (`depth_pointcloud`, `triposr`, `zero123`) |
| `--output-dir` | `outputs/latest` | Üretilen 3B dosyaların ve metrik JSON'ının kayıt klasörü |
| `--rembg-model` | `u2net` | Arka plan kaldırma modeli (`u2net`, `u2netp`, `isnet-general-use`) |
| `--depth-model` | `Depth-Anything-V2-Small-hf` | HuggingFace derinlik tahmini modeli |
| `--depth-on-masked` | `False` | Derinlik kestirimini arka planı silinmiş görsel üzerinde çalıştırır |
| `--fov` | `50.0` | Geri yansıtma için varsayılan kamera görüş açısı (derece) |

### 4. Ortak Backend API + Web Stüdyosunu Başlat

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000/docs)
pip install -r requirements-backend.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Vue 3 + Three.js Web Stüdyosu (http://localhost:5173)
cd web
npm install
npm run dev
```

### 5. Birim ve Entegrasyon Testleri

```powershell
.\.venv\Scripts\python.exe -c "import tempfile; from pathlib import Path; import tests.test_ai_engine as t1, tests.test_benchmark as t2, tests.test_backend_api as t3; [getattr(m, f)(Path(tempfile.mkdtemp())) if getattr(m, f).__code__.co_argcount==1 else getattr(m, f)() for m in (t1,t2,t3) for f in sorted(dir(m)) if f.startswith('test_')]; print('All 20 tests passed!')"
```

---

## Geliştirme Yol Haritası

| Aşama | Kapsam | Durum |
| :--- | :--- | :---: |
| **Aşama 0** | Proje Tanımı, Kapsam, Gereksinimler ve Hibrit Mimari Kararları | Tamamlandı |
| **Aşama 1** | Yerel Altyapı, `rembg` Ön İşleme, `Depth Anything V2 → 3B Nokta Bulutu` ve `TripoSR` Adaptörü | Tamamlandı |
| **Aşama 2** | Google Colab T4 GPU Kurulumu ve Üçlü Model Doğrulama (`Depth`, `TripoSR`, `Zero123++`) | Tamamlandı |
| **Aşama 3** | Referans 3B Veri Seti (GSO) Üzerinde Nicel/Nitel Akademik Benchmark | Tamamlandı |
| **Aşama 4** | Ortak Backend API (`FastAPI`), Asenkron GPU İş Kuyruğu ve İsteğe Bağlı Docker Paketlemesi | Tamamlandı |
| **Aşama 5** | Web Uygulaması (`Vue 3 + Vite + Three.js` — Senkronize Yan Yana 3B Kıyaslama & Benchmark Paneli) | Tamamlandı |
| **Aşama 6** | Mobil Uygulama (`Flutter` — Kamera, 3B `.glb`/`.ply` Görüntüleyici ve AR Önizleme) | Sırada |
| **Aşama 7** | Uçtan Uca Değerlendirme, Demo ve Akademik Makale Derlemesi | Planlandı |

---

## Dokümantasyon

Projenin detaylı teknik gereksinimleri ile **her aşamada elde edilen deneysel sonuçlar, ablasyon bulguları ve makale notları** aşağıdaki dokümanlarda tutulmaktadır:

- **[Proje Analizi ve Gereksinim Dokümanı](docs/01_proje_analizi_ve_gereksinimler.md)** — Kapsam, karşılaştırma metrikleri, fonksiyonel/fonksiyonel olmayan gereksinimler ve teknoloji kararları.
- **[İlerleme, Deney ve Sonuç Raporu](docs/02_ilerleme_ve_deney_raporu.md)** — Makale formatında sürekli güncellenen yöntem ayrıntıları, deney metrik tabloları, sorun/çözüm kayıtları ve bulgular.
