# Proje Analizi ve Gereksinim Dokümanı

## 1. Proje Kimliği ve Kapsamı

| Özellik | Açıklama |
| :--- | :--- |
| **Alan** | 3B Görü (3D Computer Vision) |
| **Proje Adı** | **Tek Görüntüden 3B Nesne Modeli Çıkarımı** *(Single-Image 3D Object Reconstruction)* |
| **Temel Araştırma Konusu** | Tek bir 2B görüntüden 3B üretim yapan üretken/derin öğrenme modelleri (**TripoSR**, **Zero123 tabanlı**) ile **derinlik tabanlı nokta bulutu** yaklaşımının karşılaştırılması |
| **Teslimat Formatı** | Yapay Zeka Çıkarım & Kıyaslama Motoru + **Web Uygulaması** + **Mobil Uygulama** + **Akademik Makale** |

---

## 2. Projenin Amacı Nedir?

Bu projenin birbirini tamamlayan **iki ana amacı** vardır:

### A. Akademik / Bilimsel Amaç
Tek bir 2B fotoğraftan 3B nesne elde etme probleminde iki temel paradigmayı **nicel (sayısal metrikler)** ve **nitel (görsel kalite)** olarak bilimsel yöntemlerle karşılaştırmak:

1. **Tek Görüntüden 3B Üretim Modelleri (TripoSR & Zero123 Tabanlı):**
   - Büyük 3B veri setlerinden öğrendikleri önbilgiyi *(3D prior)* kullanarak nesnenin fotoğrafta **görünmeyen arka ve yan yüzlerini tahmin ederler**.
   - Çıktı olarak kapalı, dokulu/renkli bir **3B ağ modeli (Mesh — `.glb` / `.obj`)** üretirler.
2. **Derinlik Tabanlı Nokta Bulutu Yaklaşımı *(Monocular Depth → Point Cloud)*:**
   - Önce tek görüntüden bir derinlik haritası *(Depth Map)* tahmin edilir (örn. Depth Anything V2, MiDaS, ZoeDepth).
   - Ardından kamera projeksiyon geometrisi ile her piksel 3B uzaya geri yansıtılır *(back-projection)* ve **RGB-D Nokta Bulutu (`.ply`)** oluşturulur (isteğe bağlı yüzey örme/meshing eklenebilir).
   - Çok hızlı ve düşük maliyetlidir; ancak yalnızca kameranın gördüğü ön yüzü çıkarabildiği için **arka yüzü eksiktir (2.5D kısıtı)**.

### B. Mühendislik / Ürün Amacı (Web + Mobil)
Bu modelleri yalnızca terminalde/Colab'da çalışan kodlar olarak bırakmak yerine, son kullanıcının:
- Web tarayıcısından fotoğraf yükleyerek veya mobil uygulamanın kamerasıyla nesne çekerek,
- Arka planı otomatik temizlenmiş görüntü üzerinden her iki/üç yaklaşımla 3B çıktı üretmesini,
- Üretilen 3B modelleri **etkileşimli 360° görüntüleyicide yan yana kıyaslamasını**,
- Süre, poligon/nokta sayısı ve doğruluk metriklerini inceleyip 3B dosyaları indirebilmesini sağlayan uçtan uca bir platform geliştirmek.

---

## 3. Karşılaştırılacak Yaklaşımlar ve Değerlendirme Metrikleri

### 3.1. Modellerin Özeti

| Yaklaşım | Önerilen Model | Çıktı Türü | Güçlü Yönleri | Zayıf Yönleri |
| :--- | :--- | :--- | :--- | :--- |
| **Feed-Forward 3B Üretim** | **TripoSR** | Kapalı 3B Mesh (`.glb`/`.obj`) | Çok hızlı (~0.5–3 sn GPU'da), tek geçişte tam 360° nesne, pratik demo için ideal | İnce detaylarda ve çok karmaşık geometrilerde yumuşama olabilir |
| **Multi-View Diffusion (Zero123 Tabanlı)** | **Zero123++** (+ InstantMesh / NeuS) veya Zero-1-to-3 | Çoklu açı görüntüleri → Kapalı 3B Mesh | Yüksek görsel tutarlılık ve doku kalitesi, farklı açılardan güçlü üretim | Daha yavaş (15–60+ sn), yüksek GPU VRAM ihtiyacı (12–16+ GB) |
| **Derinlik Tabanlı Nokta Bulutu** | **Depth Anything V2** (veya ZoeDepth / MiDaS) + Open3D | 3B Nokta Bulutu (`.ply`) + Derinlik Haritası | Çok hızlı, düşük VRAM/CPU ile bile çalışabilir, ön yüz detaylarında keskin derinlik | Arka yüzü tahmin edemez (sadece görünen yüzey / 2.5D), boşluklar oluşur |

### 3.2. Karşılaştırma Metrikleri (Makale & Uygulama İçin)

Hem **gerçek zamanlı kullanıcı yüklemeleri** hem de **referans 3B veri seti (Benchmark)** için iki katmanlı metrik yapısı kurulacaktır:

- **Sistem ve Performans Metrikleri (Her yüklenen fotoğrafta canlı ölçülür):**
  - Çıkarım süresi *(Inference Time — saniye)*
  - GPU Bellek (VRAM) tepe kullanımı *(GB)*
  - Çıktı karmaşıklığı *(Vertex / Face sayısı veya Nokta sayısı)*
  - Çıktı dosya boyutu *(MB)*
- **Geometrik & Görsel Doğruluk Metrikleri (Referans veri seti — örn. Google Scanned Objects / Objaverse üzerinde çevrimdışı benchmark):**
  - **Chamfer Distance (CD):** Üretilen 3B modelin gerçek 3B modele nokta bazlı ortalama uzaklığı (düşük olması daha iyi).
  - **F-Score (@ belirli eşik):** Geometrik yüzey örtüşme doğruluğu (yüksek olması daha iyi).
  - **3B IoU (Volumetrik örtüşme):** Kapalı hacim benzerliği.
  - **PSNR / SSIM / LPIPS / CLIP Score:** Üretilen 3B modelin farklı açılardan alınan render'larının gerçek açılarla görsel benzerliği.

---

## 4. Önerilen Sistem Mimarisi

> **Kritik Mimari Kural:** TripoSR ve Zero123 gibi 3B derin öğrenme modelleri mobil telefonlarda veya doğrudan web tarayıcısında çalışamaz. Bu nedenle **Web** ve **Mobil** uygulamalar aynı **Ortak Backend API + GPU Çıkarım Sunucusu** üzerinden haberleşmelidir.

```mermaid
flowchart TD
    subgraph Clients["İstemci Katmanı"]
        Web["Web Uygulaması (Vue.js 3 + Vite + Three.js)"]
        Mobile["Mobil Uygulama (Flutter + Kamera & 3B/AR Viewer)"]
    end

    subgraph Backend["Backend & Orkestrasyon Katmanı"]
        API["REST API (FastAPI)"]
        Queue["İş Kuyruğu (Arka Plan Kuyruğu / Redis)"]
        DB[("Veritabanı (SQLite / PostgreSQL)")]
        Storage[("Dosya Depolama (Lokal / Bulut)")]
    end

    subgraph AIWorker["Yapay Zeka Çıkarım Motoru (Yerel CPU + Colab/Bulut GPU Hibrit)"]
        Pre["Ön İşleme (rembg / Arka Plan Temizleme)"]
        M1["Pipeline 1: TripoSR (Mesh - GPU/CPU)"]
        M2["Pipeline 2: Zero123++ / InstantMesh (Mesh - Colab GPU)"]
        M3["Pipeline 3: Depth Anything V2 -> Nokta Bulutu (Yerel CPU/GPU)"]
        Eval["Metrik & Süre / Bellek Ölçücü"]
    end

    Web --> API
    Mobile --> API
    API --> DB
    API --> Storage
    API --> Queue
    Queue --> Pre
    Pre --> M1
    Pre --> M2
    Pre --> M3
    M1 --> Eval
    M2 --> Eval
    M3 --> Eval
    Eval --> Storage
    Eval --> DB
```

---

## 5. Proje Gereksinimleri

### 5.1. Yapay Zeka ve 3B İşleme Gereksinimleri
1. **Otomatik Ön İşleme (Preprocessing):** Yüklenen fotoğraftan nesneyi arka plandan otomatik ayırma (`rembg` / U²-Net / BiRefNet), kırpma, kareye ortalama ve alfa maskesi üretme.
2. **Çoklu Model Hattı (Multi-Pipeline Inference):** Tek bir görüntü girdisi için kullanıcının seçtiği modelleri (TripoSR, Zero123 tabanlı, Derinlik Tabanlı Nokta Bulutu) bağımsız veya sırayla çalıştırabilme.
3. **Nokta Bulutu Oluşturma Hattı:** Monoküler derinlik tahmini çıktısını (`depth map`) maskelenmiş RGB görüntü ve kamera iç parametreleri *(intrinsics)* ile 3B nokta bulutuna dönüştürme, aykırı değer temizliği *(statistical outlier removal)* yapma.
4. **Standart 3B Format Dönüşümü:**
   - Mesh çıktıları: `.glb` (web/mobil görüntüleme için optimize) ve `.obj`.
   - Nokta bulutu çıktıları: `.ply` (indirme ve Three.js `PLYLoader` ile görüntüleme için) ve derinlik haritası önizlemesi (`.png`).
5. **Otomatik Metrik Toplama:** Her işlemde model süresi, bellek kullanımı, nokta/yüzey sayısını kaydedip JSON olarak API'ye sunma.
6. **Akademik Benchmark Betiği:** Hazır bir test veri seti (örn. 10–30 nesnelik GSO/Objaverse alt kümesi) üzerinde 3 yöntemi otomatik koşturup Chamfer Distance, F-Score ve süre tabloları üreten değerlendirme modülü.

### 5.2. Web Uygulaması Gereksinimleri
1. **Görsel Yükleme ve Kırpma:** Sürükle-bırak (JPG, PNG, WEBP) ile tek nesne fotoğrafı yükleme, arka plan temizlenmiş önizlemeyi görme.
2. **Model Seçimi ve İşlem Başlatma:** "Tek Model Çalıştır" veya **"Tüm Yaklaşımları Karşılaştır"** seçeneği.
3. **Asenkron İlerleme Takibi:** Modellerin kuyruk ve çalışma durumunu (Bekliyor → Arka plan temizleniyor → 3B üretiliyor → Tamamlandı) canlı gösterme.
4. **Etkileşimli 3B Görüntüleyici (Three.js):**
   - 360° döndürme, yakınlaştırma, kaydırma *(OrbitControls)*.
   - Görünüm ayarları: Doku/Renk, Wireframe (tel kafes), Nokta boyutu *(point size)* ve derinlik haritası önizlemesi.
5. **Yan Yana Karşılaştırma Ekranı:**
   - Aynı görüntüden üretilen **TripoSR**, **Zero123** ve **Derinlik Nokta Bulutu** sonuçlarını bölünmüş ekranda *(split-view)* senkronize kamera açısıyla karşılaştırma.
   - Altında süre, VRAM, nokta/poligon sayısı ve kalite farklarını gösteren karşılaştırma tablosu/grafiği.
6. **Geçmiş & Galeri:** Daha önce üretilen 3B modellere erişim, arama/filtreleme ve `.glb`/`.obj`/`.ply` olarak indirme.
7. **Benchmark Sonuçları Sayfası:** Çevrimdışı veri seti üzerinde elde edilen akademik kıyaslama grafiklerinin ve metrik tablolarının sunulduğu sayfa.

### 5.3. Mobil Uygulama Gereksinimleri
1. **Kamera Entegrasyonu & Galeri:** Kullanıcının telefon kamerasıyla doğrudan nesne fotoğrafı çekmesi (ekranda nesneyi ortalamaya yardımcı çerçeve kılavuzu ile) veya galeriden seçmesi.
2. **Fotoğraf Optimizasyonu:** Yükleme öncesi görüntüyü makul çözünürlüğe (örn. 1024×1024) sıkıştırıp ortak Backend API'ye gönderme.
3. **İşlem Durumu Takibi:** Model işlenirken durum bilgisi gösterme ve işlem bitince sonucu açma.
4. **Mobil 3B Görüntüleyici:** Üretilen `.glb` mesh ve `.ply` nokta bulutu modellerini dokunmatik hareketlerle (döndür/yakınlaştır) inceleme ve sekmeler arası model kıyaslama.
5. **Sonuç Özeti ve Paylaşım:** Model metriklerini (süre, poligon/nokta sayısı) görüntüleme ve üretilen 3B modeli kaydetme/paylaşma.
6. **Bonus / Artı Puan Özelliği — AR (Artırılmış Gerçeklik) Önizleme:** Üretilen `.glb` modelini Android (Scene Viewer) veya iOS (AR Quick Look) üzerinden gerçek masanın/zeminin üstüne yerleştirerek gösterme.

### 5.4. Backend ve Altyapı Gereksinimleri
1. **Ortak API Katmanı:** Hem Web hem Mobil istemciye aynı uç noktalarla hizmet veren REST API (FastAPI).
2. **GPU Kuyruk Yönetimi:** Aynı anda birden fazla istek geldiğinde GPU VRAM'in çökmemesi *(CUDA Out of Memory)* için işlerin sıraya alınarak tek tek işlenmesi.
3. **Dosya ve Veri Yönetimi:** Girdi fotoğrafları, maskeli görseller, derinlik haritaları, 3B çıktılar ve işlem metriklerinin düzenli saklanması.
4. **Temel Kullanıcı / Oturum Yönetimi:** Kullanıcıların kendi geçmiş işlerini görebilmesi (basit JWT giriş veya anonim cihaz/oturum ID'si).

### 5.5. Donanım ve Yazılım Gereksinimleri (Kritik)

> **GPU Kısıtı:** Zero123 tabanlı modeller (örn. Zero123++ / InstantMesh) genellikle **12–16 GB+ NVIDIA VRAM** ister. TripoSR ise **6–8 GB VRAM** ile çalışabilir. Derinlik tabanlı nokta bulutu ise düşük VRAM (2–4 GB) hatta CPU'da dahi çalışabilir.

- **Yapay Zeka Sunucusu (Geliştirme & Demo):**
  - NVIDIA GPU (CUDA destekli, tercihen en az 12–16 GB VRAM — örn. RTX 3060 12GB / 4070 / 4090 / T4 / L4 / A10G).
  - Yerel güçlü GPU yoksa alternatifler: **Google Colab (T4/L4/A100)** + tünel (ngrok/Cloudflare Tunnel), **Kaggle GPU**, **RunPod / Vast.ai**, **Hugging Face Spaces (ZeroGPU)** veya üniversite GPU sunucusu.
- **Yazılım Geliştirme Ortamı:**
  - Python 3.10+, PyTorch + CUDA, Open3D, Trimesh, `rembg`, FastAPI.
  - Node.js 20+ (Web arayüzü için).
  - Flutter SDK veya React Native / Expo + Android Studio / Xcode (Mobil uygulama için).

### 5.6. Fonksiyonel Olmayan Gereksinimler (NFR)
- **Asenkron Çalışma & Zaman Aşımı Koruması:** 3B üretim HTTP isteğini kilitlememeli; istek anında `job_id` döndürüp arka planda işlenmelidir.
- **Modülerlik:** Her 3B modeli ayrı bir Python arayüzü/adaptörü arkasında soyutlanmalı (yeni model eklemek kolay olmalı).
- **Hata Yönetimi:** Bulanık/boş görüntü, arka plan bulunamaması veya GPU bellek dolması durumlarında kullanıcıya anlaşılır mesaj dönülmeli.
- **Tekrarlanabilirlik:** Akademik karşılaştırma için sabit seed, sabit girdi boyutu ve belgelenmiş kütüphane sürümleri kullanılmalıdır.

---

## 6. Kesinleşen Teknoloji Yığını ve Çalıştırma Stratejisi

| Katman | Kesinleşen Seçim | Çalıştırma Ortamı & Notlar |
| :--- | :--- | :--- |
| **AI & 3B Motoru (3'lü Karşılaştırma)** | Python, PyTorch, **TripoSR**, **Zero123++ (+ InstantMesh)**, **Depth Anything V2**, Open3D, Trimesh, `rembg` | **Hibrit Strateji:** `rembg` + Depth Anything V2 → Nokta Bulutu yerel PC'de (CPU) geliştirilir ve test edilir; TripoSR yerel CPU'da da denenebilir, ancak hızlı çıkarım, Zero123++ ve tüm benchmark deneyleri **Google Colab / Bulut GPU (T4 16GB+)** üzerinden çalıştırılır |
| **Backend API** | **FastAPI** + Asenkron İş Kuyruğu (`SQLite` + Worker) | Yerel PC'de geliştirilir; demo sırasında Colab GPU işçi servisine tünel (ngrok/Cloudflare Tunnel) üzerinden veya doğrudan Colab'da çalıştırılarak bağlanır |
| **Mobil Uygulama (Öncelikli İstemci)** | **Flutter** (Dart) + `model_viewer_plus` / WebView Three.js | Kamera/galeri, 3B `.glb` + `.ply` görüntüleme ve AR önizleme |
| **Web Uygulaması (İkincil Öncelik)** | **Vue.js (Vue 3 + Vite)** + **Three.js** | Mobil ve AI/Benchmark çekirdeği oturduktan sonra aynı API'ye bağlanarak hızlıca geliştirilir |

---

## 7. Güncellenmiş Çalışma Yol Haritası (Fazlar)

1. **Faz 1 — Yerel Altyapı & İlk AI Hattı (PC'de):** Proje iskeleti, ön işleme (`rembg`) ve **Derinlik Tabanlı Nokta Bulutu (Depth Anything V2 + Open3D)** hattının yerel PC'de (CPU) çalıştırılıp doğrulanması; ardından **TripoSR**'ın CPU/Colab testleri.
2. **Faz 2 — Colab GPU & Üçlü Model Doğrulama:** **TripoSR**, **Zero123++ (+ InstantMesh)** ve **Depth → Point Cloud** hatlarının Google Colab T4 GPU'da tek bir standart arayüzle çalıştırılması.
3. **Faz 3 — Akademik Kıyaslama & Benchmark:** Referans 3B nesne veri seti üzerinde 3 modelin nicel (Chamfer Distance, F-Score, süre, VRAM/RAM) ve nitel karşılaştırma verilerinin toplanması.
4. **Faz 4 — Ortak Backend API (FastAPI):** Fotoğraf yükleme, kuyruk yönetimi ve hibrit yerel/Colab GPU çıkarım bağlantısının kurulması.
5. **Faz 5 — Mobil Uygulama (Flutter):** Kamera/galeri fotoğraf çekimi, API entegrasyonu, 3B model/nokta bulutu görüntüleme ve AR önizleme.
6. **Faz 6 — Web Uygulaması (Vue.js):** Aynı FastAPI backend'ine bağlı Vue 3 + Three.js yükleme ve yan yana karşılaştırma arayüzü.
7. **Faz 7 — Test, Demo ve Akademik Makale Yazımı:** Tüm deney raporları ve çıktılarla makalenin derlenmesi.
