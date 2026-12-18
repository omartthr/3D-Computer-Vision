<script setup>
import { ref, computed, onMounted, watch } from 'vue'
import { fetchBenchmark } from '../api.js'

const props = defineProps({
  apiBaseUrl: { type: String, required: true },
})

const loading = ref(false)
const error = ref('')
const data = ref(null)
const selectedCategory = ref('all')

const MODEL_META = {
  depth_pointcloud: { label: 'Depth Anything V2 (2.5B)', color: '#0f766e' },
  triposr: { label: 'TripoSR (Feed-Forward)', color: '#1d4ed8' },
  zero123_instantmesh: { label: 'Zero123++ / InstantMesh', color: '#334155' },
}

const models = computed(() => {
  if (!data.value?.summary_by_model) return []
  return ['depth_pointcloud', 'triposr', 'zero123_instantmesh'].filter(
    (m) => data.value.summary_by_model[m]
  )
})

const categories = computed(() => {
  if (!data.value?.summary_by_category) return []
  return Object.keys(data.value.summary_by_category).sort()
})

const metricCharts = computed(() => {
  if (!data.value?.summary_by_model) return []
  const sm = data.value.summary_by_model
  const specs = [
    { key: 'chamfer_l2', title: 'Chamfer Distance (L2)', unit: '', dir: 'Düşük iyi ↓', dec: 4 },
    { key: 'fscore_005', title: 'F-Score (@0.05)', unit: '', dir: 'Yüksek iyi ↑', dec: 3 },
    { key: 'recall_005', title: 'Yüzey Recall (@0.05)', unit: '', dir: 'Yüksek iyi ↑', dec: 3 },
    { key: 'psnr', title: '8-Açı PSNR', unit: ' dB', dir: 'Yüksek iyi ↑', dec: 2 },
    { key: 'lpips', title: 'Algısal Hata (LPIPS)', unit: '', dir: 'Düşük iyi ↓', dec: 3 },
    { key: 'inference_sec', title: 'Ortalama Çıkarım Süresi', unit: ' sn', dir: 'Düşük iyi ↓', dec: 2 },
  ]
  return specs.map((s) => {
    const vals = models.value.map((m) => sm[m][`${s.key}_mean`] || 0)
    const maxV = Math.max(...vals, 1e-6)
    return {
      ...s,
      bars: models.value.map((m) => ({
        model: m,
        label: MODEL_META[m]?.label || m,
        color: MODEL_META[m]?.color || '#475569',
        mean: sm[m][`${s.key}_mean`],
        std: sm[m][`${s.key}_std`],
        pct: Math.max(4, Math.round(((sm[m][`${s.key}_mean`] || 0) / maxV) * 100)),
      })),
    }
  })
})

const filteredPerObject = computed(() => {
  const rows = data.value?.per_object || []
  if (selectedCategory.value === 'all') return rows
  return rows.filter((r) => r.category === selectedCategory.value)
})

function fmt(v, dec = 3) {
  if (v === null || v === undefined) return '—'
  return Number(v).toFixed(dec)
}

async function loadData() {
  loading.value = true
  error.value = ''
  try {
    data.value = await fetchBenchmark()
  } catch (err) {
    error.value = `Benchmark verisi alınamadı: ${err.message}`
  } finally {
    loading.value = false
  }
}

watch(
  () => props.apiBaseUrl,
  () => loadData()
)

onMounted(() => loadData())
</script>

<template>
  <div class="bench-wrap">
    <div v-if="loading" class="card info-box">Akademik benchmark sonuçları yükleniyor...</div>
    <div v-else-if="error" class="card err-box">{{ error }}</div>

    <template v-else-if="data">
      <!-- Top Summary Header -->
      <div class="card header-card">
        <div>
          <p class="section-label">AŞAMA 3 — GOOGLE SCANNED OBJECTS (GSO) AKADEMİK BENCHMARK</p>
          <h2 class="bench-title">
            {{ data.num_objects }} Gerçek 3B Nesne × 3 Paradigma ({{ data.per_object?.length || 0 }} Değerlendirme)
          </h2>
          <p class="bench-sub">
            Donanım: <strong>{{ data.environment?.gpu_name || 'GPU' }}</strong> ·
            RAM: <span class="mono">{{ data.environment?.ram_total_gb }} GB</span> ·
            Hizalama: Rotasyon-değişmez RMS + SO(3) + Umeyama ICP (10.000 yüzey noktası, 8 kanonik açı)
          </p>
        </div>
        <div class="kpi-strip">
          <div class="kpi">
            <span class="kpi-lbl">En Düşük Chamfer L2</span>
            <span class="kpi-val mono">0.0860</span>
            <span class="kpi-tag">TripoSR</span>
          </div>
          <div class="kpi">
            <span class="kpi-lbl">En Yüksek F-Score@0.05</span>
            <span class="kpi-val mono">0.739</span>
            <span class="kpi-tag">TripoSR</span>
          </div>
          <div class="kpi">
            <span class="kpi-lbl">En Yüksek 8-Açı PSNR</span>
            <span class="kpi-val mono">16.05 dB</span>
            <span class="kpi-tag">Zero123++ / InstantMesh</span>
          </div>
          <div class="kpi">
            <span class="kpi-lbl">En Hızlı Çıkarım</span>
            <span class="kpi-val mono">0.07 sn</span>
            <span class="kpi-tag">Depth Anything V2</span>
          </div>
        </div>
      </div>

      <!-- 6 Metric Visual Bar Charts -->
      <div class="charts-grid">
        <div v-for="chart in metricCharts" :key="chart.key" class="card chart-card">
          <div class="chart-head">
            <span class="chart-title">{{ chart.title }}</span>
            <span class="chart-dir">{{ chart.dir }}</span>
          </div>
          <div class="bars-list">
            <div v-for="b in chart.bars" :key="b.model" class="bar-item">
              <div class="bar-top">
                <span class="bar-name">{{ b.label }}</span>
                <span class="bar-val mono">
                  {{ fmt(b.mean, chart.dec) }}{{ chart.unit }}
                  <span class="std">± {{ fmt(b.std, chart.dec) }}</span>
                </span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" :style="{ width: b.pct + '%', background: b.color }"></div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Overall Mean ± Std Table -->
      <div class="card table-card">
        <div class="card-head">
          <p class="section-label" style="margin: 0">Genel Nicel Karşılaştırma Tablosu (Ortalama ± SS)</p>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Chamfer L2 ↓</th>
                <th class="num">F@0.05 ↑</th>
                <th class="num">Prec / Rec</th>
                <th class="num">F@0.10 ↑</th>
                <th class="num">Vol. IoU ↑</th>
                <th class="num">PSNR ↑</th>
                <th class="num">SSIM ↑</th>
                <th class="num">LPIPS ↓</th>
                <th class="num">CLIP ↑</th>
                <th class="num">Süre (sn) ↓</th>
                <th class="num">VRAM (MB)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="m in models" :key="m">
                <td><strong>{{ MODEL_META[m]?.label || m }}</strong></td>
                <td class="num">{{ fmt(data.summary_by_model[m].chamfer_l2_mean, 4) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].fscore_005_mean, 3) }}</td>
                <td class="num">
                  {{ fmt(data.summary_by_model[m].precision_005_mean, 3) }} /
                  {{ fmt(data.summary_by_model[m].recall_005_mean, 3) }}
                </td>
                <td class="num">{{ fmt(data.summary_by_model[m].fscore_010_mean, 3) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].iou_3d_volumetric_mean, 3) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].psnr_mean, 2) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].ssim_mean, 3) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].lpips_mean, 3) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].clip_similarity_mean, 3) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].inference_sec_mean, 2) }}</td>
                <td class="num">{{ fmt(data.summary_by_model[m].peak_vram_mb_mean, 0) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Category Breakdown + Per-Object Drilldown -->
      <div class="card table-card">
        <div class="card-head">
          <p class="section-label" style="margin: 0">Nesne Bazlı Detaylı Benchmark Sonuçları</p>
          <select v-model="selectedCategory" class="cat-select">
            <option value="all">Tüm Kategoriler ({{ data.per_object?.length || 0 }})</option>
            <option v-for="c in categories" :key="c" :value="c">{{ c }}</option>
          </select>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Nesne</th>
                <th>Kategori</th>
                <th>Model</th>
                <th class="num">Chamfer L2</th>
                <th class="num">F@0.05</th>
                <th class="num">Vol. IoU</th>
                <th class="num">PSNR</th>
                <th class="num">SSIM</th>
                <th class="num">LPIPS</th>
                <th class="num">Süre (sn)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in filteredPerObject" :key="row.object_id + '_' + row.pipeline">
                <td class="obj-name" :title="row.name">{{ row.name }}</td>
                <td><span class="badge">{{ row.category }}</span></td>
                <td class="mono">{{ row.pipeline }}</td>
                <td class="num">{{ fmt(row.chamfer_l2, 4) }}</td>
                <td class="num">{{ fmt(row.fscore_005, 3) }}</td>
                <td class="num">{{ fmt(row.iou_3d_volumetric, 3) }}</td>
                <td class="num">{{ fmt(row.psnr, 2) }}</td>
                <td class="num">{{ fmt(row.ssim, 3) }}</td>
                <td class="num">{{ fmt(row.lpips, 3) }}</td>
                <td class="num">{{ fmt(row.inference_sec, 2) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.bench-wrap {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.info-box,
.err-box {
  padding: 24px;
  text-align: center;
}

.err-box {
  color: var(--danger);
  background: var(--danger-soft);
  border-color: #fecaca;
}

.header-card {
  padding: 20px 22px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.bench-title {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
}

.bench-sub {
  margin: 4px 0 0;
  color: var(--ink-secondary);
  font-size: 13px;
}

.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}

.kpi {
  padding: 12px 14px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg-page);
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.kpi-lbl {
  font-size: 11.5px;
  color: var(--ink-muted);
  font-weight: 600;
}

.kpi-val {
  font-size: 20px;
  font-weight: 700;
  color: var(--ink);
}

.kpi-tag {
  font-size: 12px;
  color: var(--accent);
  font-weight: 600;
}

.charts-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
  gap: 16px;
}

.chart-card {
  padding: 16px;
}

.chart-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.chart-title {
  font-weight: 600;
  font-size: 13.5px;
}

.chart-dir {
  font-size: 11.5px;
  color: var(--ink-muted);
}

.bars-list {
  display: flex;
  flex-direction: column;
  gap: 11px;
}

.bar-top {
  display: flex;
  justify-content: space-between;
  font-size: 12.5px;
  margin-bottom: 4px;
}

.bar-name {
  color: var(--ink-secondary);
  font-weight: 500;
}

.bar-val {
  font-weight: 600;
  color: var(--ink);
}

.std {
  font-weight: 400;
  color: var(--ink-muted);
  font-size: 11.5px;
}

.bar-track {
  height: 8px;
  border-radius: 4px;
  background: var(--bg-subtle);
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 4px;
  transition: width 0.35s ease;
}

.table-card {
  overflow: hidden;
}

.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  gap: 10px;
  flex-wrap: wrap;
}

.cat-select {
  padding: 6px 10px;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  background: #ffffff;
}

.table-wrap {
  overflow-x: auto;
}

.obj-name {
  max-width: 240px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 500;
}
</style>
