# Tek Görüntüden 3B Nesne Modeli Çıkarımı (Single-Image 3D Object Reconstruction)

Bu proje, tek bir 2B görüntüden 3B nesne rekonstrüksiyonu yapan üç farklı paradigmayı bilimsel metriklerle karşılaştırmak ve uçtan uca Web/Mobil uygulama olarak sunmak amacıyla geliştirilmektedir:

1. **Derinlik Tabanlı Nokta Bulutu:** Depth Anything V2 + Open3D geri yansıtma *(Back-Projection)* → `.ply`
2. **Feed-Forward 3B Üretim:** TripoSR → kapalı 3B Mesh (`.glb` / `.obj`)
3. **Multi-View Diffusion 3B Üretim:** Zero123++ (+ InstantMesh) → kapalı 3B Mesh (`.glb` / `.obj`)

## Proje Yapısı

```text
3D Computer Vision/
├── ai_engine/
│   ├── schemas.py                # Standart çıktı ve metrik şemaları
│   ├── preprocessing.py          # rembg arka plan temizleme, kırpma ve alfa maskesi
│   ├── metrics.py                # Süre, RAM/VRAM ve 3B geometri metrik ölçümleri
│   ├── cli.py                    # Komut satırı çalıştırıcı
│   └── pipelines/
│       ├── base.py               # Soyut model arayüzü (BasePipeline)
│       ├── depth_pointcloud.py   # Depth Anything V2 -> Open3D Nokta Bulutu (+ opsiyonel mesh)
│       ├── triposr_pipeline.py   # TripoSR adaptörü (CPU/CUDA destekli)
│       └── zero123_pipeline.py   # Zero123++ / InstantMesh adaptör iskeleti (Aşama 2 - Colab GPU)
├── data/samples/                 # Test görselleri
├── docs/                         # Proje analizi ve makale formatlı deney raporu
├── outputs/                      # Üretilen 3B dosyalar, derinlik haritaları ve metrik JSON'ları
└── requirements-local.txt        # Yerel CPU geliştirme bağımlılıkları
```

## Kurulum (Yerel CPU Ortamı)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-local.txt
```

## Örnek Çalıştırma (Aşama 1)

```powershell
.\.venv\Scripts\python.exe -m ai_engine.cli --image data/samples/sample_sneaker.jpg --pipelines depth_pointcloud --output-dir outputs/run_01
```
