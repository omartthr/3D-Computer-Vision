<div align="center">

<img src="assets/banner.png" alt="Single-Image 3D Object Reconstruction Banner" width="100%" />

<br />
<br />

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Depth Anything V2](https://img.shields.io/badge/Depth%20Anything%20V2-Small%20%2F%20Base-0EA5E9?style=for-the-badge)](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
[![TripoSR](https://img.shields.io/badge/TripoSR-Feed--Forward%203D-6366F1?style=for-the-badge)](https://huggingface.co/stabilityai/TripoSR)
[![Zero123++](https://img.shields.io/badge/Zero123%2B%2B-Multi--View%20Diffusion-A855F7?style=for-the-badge)](https://huggingface.co/sudo-ai/zero123plus-v1.2)
[![Tests](https://img.shields.io/badge/Unit%20Tests-6%2F6%20Passing-10B981?style=for-the-badge)](#birim-testleri)

<p>
  <b>Tek bir 2B fotoğraftan 3B nesne rekonstrüksiyonu</b> yapan üretken derin öğrenme modelleri ile monoküler derinlik tabanlı nokta bulutu yaklaşımının <b>nicel/nitel bilimsel kıyaslaması</b> ve <b>uçtan uca Mobil (Flutter) + Web (Vue 3)</b> uygulama platformu.
</p>

<p>
  <a href="#canlı-aşama-1-sonucu">Aşama 1 Önizleme</a> •
  <a href="#karşılaştırılan-3b-yaklaşımlar">3B Paradigmalar</a> •
  <a href="#sistem-mimarisi">Mimari</a> •
  <a href="#hızlı-kurulum-ve-çalıştırma">Hızlı Kurulum</a> •
  <a href="#proje-yol-haritası">Yol Haritası</a> •
  <a href="#dokümantasyon-ve-akademik-raporlar">Deney Raporu</a>
</p>

</div>

---

## Proje Hakkında

Bu proje, **3B Bilgisayarlı Görü (3D Computer Vision)** kapsamında hem **akademik bir kıyaslama araştırması** hem de son kullanıcının kullanabileceği **uçtan uca bir 3B yeniden yapılandırma platformu** geliştirmeyi hedefler:

- **Bilimsel Amaç:** Tek bir 2B nesne fotoğrafından 3B geometri çıkaran üç ana paradigmayı (**Monoküler Derinlik → Nokta Bulutu**, **Feed-Forward 3B Mesh — TripoSR** ve **Multi-View Diffusion → 3B Mesh — Zero123++ / InstantMesh**) geometrik doğruluk *(Chamfer Distance, F-Score, 3B IoU)*, görsel tutarlılık *(PSNR, SSIM, LPIPS, CLIP)* ve donanım erişilebilirliği *(çıkarım süresi, RAM/VRAM)* eksenlerinde karşılaştırmak.
- **Mühendislik Amacı:** Ortak **FastAPI** backend ve hibrit **Yerel CPU + Colab/Bulut GPU** çıkarım motoru üzerinden çalışan, etkileşimli 360° ve AR önizleme destekli **Flutter (Mobil)** ve **Vue 3 + Three.js (Web)** istemcilerini sunmak.

---

## Canlı Aşama 1 Sonucu

Aşağıdaki görsel, harici GPU bulunmayan standart bir dizüstü bilgisayarda (**CPU-only, 7.73 GB RAM**) çalışan Aşama 1 hattının gerçek uçtan uca çıktısını göstermektedir:

<div align="center">
  <img src="assets/stage1_pipeline_showcase.png" alt="Stage 1 End-to-End Depth-to-Point-Cloud Showcase" width="100%" />
</div>

### Aşama 1 Yerel CPU Ablasyon Özeti (`sample_sneaker.jpg`)

| Deney Yapılandırması | Cihaz | Ön İşleme (`rembg`) | Derinlik Çıkarımı | Toplam Model | Tepe RAM | Nokta Sayısı (SOR Sonrası) | Temizlenen Aykırı | `.ply` Boyutu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deney 1A:** Tam Sahne Bağlamlı Derinlik *(Önerilen)* | CPU | 1.71 sn | **1.54 sn** | 5.78 sn | 1383.1 MB | **70,304** | **%1.25** | 3.42 MB |
| **Deney 1B:** Maskelenmiş Gri BG Derinlik *(Ablasyon)* | CPU | 1.90 sn | **0.93 sn** | 3.97 sn | 1416.7 MB | 69,933 | %1.77 | 3.40 MB |

> **Temel Aşama 1 Bulgusu:** Arka planı önceden silinmiş görüntünün (1B) doğrudan monoküler derinlik modeline verilmesi yapay zemin düzlemi halüsinasyonuna ve daha yüksek aykırı nokta oranına yol açmaktadır. Derinlik kestirimini orijinal sahne bağlamında (`context_rgb`) yapıp yalnızca 3B geri yansıtma aşamasında ön plan maskesini uygulamak (1A) daha temiz geometri üretmektedir.

---

## Karşılaştırılan 3B Yaklaşımlar

| Yaklaşım / Paradigma | Model | Çıktı Formatı | Güçlü Yönler | Kısıtlar | Çalıştırma Ortamı |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Monoküler Derinlik → Nokta Bulutu (2.5B)** | **Depth Anything V2** + Open3D / SciPy | `.ply` + Derinlik `.png` | Çok hızlı (~1 sn CPU), <1.5 GB RAM, ön yüz detayları keskin | Arka yüzü tahmin edemez (açık 2.5B kabuk) | ✅ Yerel CPU & GPU |
| **Feed-Forward 3B Üretim (Tam 3B)** | **TripoSR** (`stabilityai/TripoSR`) | Kapalı Mesh (`.glb`/`.obj`) | Tek geçişte tam 360° kapalı nesne, GPU'da 0.5–3 sn | İnce geometrilerde yumuşama, ~6–8 GB VRAM | 🔜 Colab T4 GPU (Aşama 2) |
| **Multi-View Diffusion (Tam 3B)** | **Zero123++** (+ InstantMesh) | Kapalı Mesh (`.glb`/`.obj`) | Yüksek çoklu-açı tutarlılığı ve doku kalitesi | Yavaş (15–60+ sn), 12–16+ GB VRAM | 🔜 Colab T4 GPU (Aşama 2) |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    subgraph Clients["İstemci Katmanı"]
        Mobile["Mobil Uygulama\n(Flutter · Kamera & AR)"]
        Web["Web Uygulaması\n(Vue 3 + Three.js)"]
    end

    subgraph Backend["Backend & Orkestrasyon"]
        API["FastAPI REST API"]
        Queue["Asenkron İş Kuyruğu\n(SQLite + Worker)"]
    end

    subgraph Engine["Modüler AI Çıkarım Motoru (ai_engine/)"]
        Pre["Ön İşleme\n(rembg U²-Net · 512×512)"]
        P1["Depth Anything V2\n→ .ply (Yerel CPU/GPU)"]
        P2["TripoSR\n→ .glb/.obj (Colab GPU)"]
        P3["Zero123++ / InstantMesh\n→ .glb/.obj (Colab GPU)"]
        Eval["ResourceMonitor &\nBenchmark Metrikleri"]
    end

    Mobile --> API
    Web --> API
    API --> Queue --> Pre
    Pre --> P1 & P2 & P3
    P1 & P2 & P3 --> Eval
```

---

## Proje Dizin Yapısı

```text
3D Computer Vision/
├── ai_engine/
│   ├── schemas.py                  # Standart çıktı ve metrik veri sözleşmeleri (JSON)
│   ├── preprocessing.py            # rembg (U²-Net) segmentasyon, hizalı kırpma & maske temizliği
│   ├── metrics.py                  # Süre, tepe RAM/VRAM ölçer (ResourceMonitor) & ortam bilgisi
│   ├── download_models.py          # Yerel .model_cache/ önbellek indirici
│   ├── cli.py                      # Uçtan uca komut satırı çalıştırıcı
│   └── pipelines/
│       ├── base.py                 # Soyut BasePipeline arayüzü
│       ├── depth_pointcloud.py     # Depth Anything V2 -> Open3D / SciPy 3B nokta bulutu hattı
│       ├── triposr_pipeline.py     # TripoSR adaptörü (CPU/CUDA + bellek koruma kalkanı)
│       └── zero123_pipeline.py     # Zero123++ / InstantMesh adaptör iskeleti (Aşama 2)
├── assets/                         # README başlık ve görsel önizleme çıktıları
├── data/samples/                   # Reprodüksiyon için örnek test görselleri
├── docs/
│   ├── 01_proje_analizi_ve_gereksinimler.md
│   └── 02_ilerleme_ve_deney_raporu.md
├── tests/
│   └── test_ai_engine.py           # Birim testleri (PLY, SOR, voksel, normal, adaptör kontrolleri)
├── requirements-local.txt          # Hafif yerel geliştirme bağımlılıkları
└── README.md
```

---

## Hızlı Kurulum ve Çalıştırma

> **Ön Koşul:** **Python 3.10 veya 3.11** (Windows, macOS veya Linux). Docker gerekmez.

### 1. Repoyu Klonla ve Sanal Ortam Oluştur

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

### 2. Bağımlılıkları Yükle

- **Sadece CPU (NVIDIA GPU olmayan bilgisayarlar için önerilen — hafif kurulum):**
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements-local.txt
  ```
- **NVIDIA GPU (CUDA destekli bilgisayarlar için):**
  ```bash
  pip install torch torchvision
  pip install -r requirements-local.txt
  ```

> **Windows Notu:** Windows Uygulama Denetimi *(Smart App Control)* nedeniyle `open3d` DLL'i engellenirse, `DepthPointCloudPipeline` otomatik olarak matematiksel açıdan eşdeğer **SciPy `cKDTree` + NumPy + ikili `.ply`** yedek motoruna geçer; ek yapılandırma gerekmez.

### 3. İlk 3B Nokta Bulutu Çıkarımını Çalıştır

```bash
python -m ai_engine.cli \
  --image data/samples/sample_sneaker.jpg \
  --pipelines depth_pointcloud \
  --output-dir outputs/run_01
```

*(Windows PowerShell için tek satırda:)*
```powershell
.\.venv\Scripts\python.exe -m ai_engine.cli --image data/samples/sample_sneaker.jpg --pipelines depth_pointcloud --output-dir outputs/run_01
```

İlk çalıştırmada `rembg (u2net)` (~176 MB) ve `Depth-Anything-V2-Small-hf` (~99 MB) ağırlıkları otomatik indirilir. Çıktılar `outputs/run_01/` altında oluşturulur:
- `depth_pointcloud/pointcloud.ply` — Open3D, MeshLab, Blender ve Three.js `PLYLoader` uyumlu renkli + normalli 3B nokta bulutu
- `depth_pointcloud/depth_map.png` — Tam sahne ve maskelenmiş nesne derinlik haritası
- `depth_pointcloud/multiview_preview.png` — 4 farklı açıdan (0°, 45°, 90°, 180°) 3B önizleme
- `experiment_metrics.json` — Tüm donanım, süre, RAM ve geometri metrikleri

### Temel CLI Parametreleri

| Parametre | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `--image` | *(zorunlu)* | Girdi nesne fotoğrafı (`.jpg`, `.png`, `.webp`) |
| `--pipelines` | `depth_pointcloud` | Çalıştırılacak hatlar (`depth_pointcloud`, `triposr`, `zero123`) |
| `--output-dir` | `outputs/latest` | Çıktıların ve `experiment_metrics.json` dosyasının kaydedileceği klasör |
| `--rembg-model` | `u2net` | Arka plan kaldırma modeli (`u2net`, `u2netp`, `isnet-general-use`) |
| `--depth-model` | `Depth-Anything-V2-Small-hf` | HuggingFace monoküler derinlik modeli |
| `--depth-on-masked` | `False` | Derinlik tahminini arka planı silinmiş gri görsel üzerinde çalıştırır *(ablasyon)* |
| `--fov` | `50.0` | Geri yansıtma için varsayılan kamera görüş açısı (derece) |

### Birim Testleri

```powershell
.\.venv\Scripts\python.exe -c "import tempfile; from pathlib import Path; import tests.test_ai_engine as t; [getattr(t, f)(Path(tempfile.mkdtemp())) if getattr(t, f).__code__.co_argcount==1 else getattr(t, f)() for f in dir(t) if f.startswith('test_')]; print('All 6 unit tests passed!')"
```

---

## Proje Yol Haritası

| Aşama | Kapsam | Durum |
| :--- | :--- | :---: |
| **Aşama 0** | Proje Tanımı, Kapsam, Gereksinimler ve Hibrit Mimari Kararları | ✅ Tamamlandı |
| **Aşama 1** | Yerel Altyapı, `rembg` Ön İşleme, `Depth Anything V2 → 3B Nokta Bulutu` ve `TripoSR` Adaptörü | ✅ Tamamlandı |
| **Aşama 2** | Google Colab T4 GPU Kurulumu ve Üçlü Model Doğrulama (`Depth`, `TripoSR`, `Zero123++`) | 🔜 Sırada |
| **Aşama 3** | Referans 3B Veri Seti (GSO) Üzerinde Nicel/Nitel Akademik Benchmark (CD, F-Score, IoU, LPIPS) | ⏳ Planlandı |
| **Aşama 4** | Ortak Backend API (`FastAPI`), GPU İş Kuyruğu ve İsteğe Bağlı Docker Paketlemesi | ⏳ Planlandı |
| **Aşama 5** | Mobil Uygulama (`Flutter` — Kamera, 3B `.glb`/`.ply` Görüntüleyici ve AR Önizleme) | ⏳ Planlandı |
| **Aşama 6** | Web Uygulaması (`Vue 3 + Three.js` — Senkronize Yan Yana 3B Kıyaslama Arayüzü) | ⏳ Planlandı |
| **Aşama 7** | Uçtan Uca Değerlendirme, Demo ve Akademik Makale Derlemesi | ⏳ Planlandı |

---

## Dokümantasyon ve Akademik Raporlar

- 📋 **[Proje Analizi ve Gereksinim Dokümanı](docs/01_proje_analizi_ve_gereksinimler.md)** — Bilimsel kapsam, fonksiyonel/fonksiyonel olmayan gereksinimler, sistem mimarisi ve faz planı.
- 📊 **[İlerleme, Deney ve Sonuç Raporu (Makale Taslak Kaynağı)](docs/02_ilerleme_ve_deney_raporu.md)** — Her aşama sonunda makale formatında güncellenen yöntem formülleri, donanım/sürüm kayıtları, deney metrik tabloları ve bulgular.
