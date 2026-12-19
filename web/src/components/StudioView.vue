<script setup>
import { ref, computed, watch, onBeforeUnmount } from 'vue'
import { createJob, fetchJob, resolveFileUrl } from '../api.js'
import Viewer3D from './Viewer3D.vue'

const props = defineProps({
  health: { type: Object, default: null },
  apiBaseUrl: { type: String, required: true },
  initialJobId: { type: String, default: null },
})

const emit = defineEmits(['job-finished'])

const selectedFile = ref(null)
const previewUrl = ref('')
const isDragging = ref(false)

const selectedPipelines = ref(['depth_pointcloud'])
const rembgModel = ref('isnet-general-use')
const fovDeg = ref(50)
const depthOnMasked = ref(false)
const diffusionSteps = ref(75)
const exportTexmap = ref(true)
const triposrMcRes = ref(320)
const hunyuan3dVariant = ref('v2')
const hunyuan3dSteps = ref(30)
const hunyuan3dTexture = ref(true)

const submitting = ref(false)
const submitError = ref('')
const activeJob = ref(null)
const syncCameras = ref(true)
const sharedCamera = ref(null)

let pollTimer = null

const pipelineMeta = computed(() => {
  const list = props.health?.pipelines || []
  const map = {}
  for (const p of list) map[p.name] = p
  return map
})

const availablePipelineNames = computed(() =>
  (props.health?.pipelines || []).filter((p) => p.available).map((p) => p.name)
)

const isRunning = computed(
  () => activeJob.value && ['queued', 'processing'].includes(activeJob.value.status)
)

const viewerCards = computed(() => {
  const job = activeJob.value
  if (!job || !Array.isArray(job.pipelines)) return []
  return job.pipelines.map((p) => {
    const urls = p.output_urls || {}
    const isPcd = p.pipeline_name === 'depth_pointcloud'
    const primaryUrl = isPcd
      ? resolveFileUrl(urls.pointcloud_ply, props.apiBaseUrl)
      : resolveFileUrl(urls.mesh_glb || urls.mesh_obj, props.apiBaseUrl)
    const fmt = isPcd ? 'ply' : urls.mesh_glb ? 'glb' : 'obj'

    const downloads = []
    if (urls.mesh_glb) downloads.push({ label: '.GLB', url: resolveFileUrl(urls.mesh_glb, props.apiBaseUrl) })
    if (urls.mesh_obj) downloads.push({ label: '.OBJ', url: resolveFileUrl(urls.mesh_obj, props.apiBaseUrl) })
    if (urls.pointcloud_ply)
      downloads.push({ label: '.PLY', url: resolveFileUrl(urls.pointcloud_ply, props.apiBaseUrl) })

    const sm = p.system_metrics
    const gs = p.geometry_stats
    let sub = p.status
    if (p.status === 'success' && sm && gs) {
      const geom =
        gs.output_type === 'point_cloud'
          ? `${(gs.num_points || 0).toLocaleString('tr-TR')} nokta`
          : `${(gs.num_vertices || 0).toLocaleString('tr-TR')} V / ${(gs.num_faces || 0).toLocaleString('tr-TR')} F`
      const vram = sm.peak_vram_mb != null ? ` · ${sm.peak_vram_mb.toFixed(0)} MB VRAM` : ''
      sub = `${sm.inference_sec.toFixed(2)} sn${vram} · ${geom}`
    }

    const titleMap = {
      depth_pointcloud: 'Depth Anything V2 (2.5B Nokta Bulutu)',
      triposr: 'TripoSR (Feed-Forward 3B Mesh)',
      zero123_instantmesh: 'Zero123++ / InstantMesh (Diffusion 3B)',
      hunyuan3d: 'Hunyuan3D-2 (3D Native DiT + PBR)',
    }

    return {
      key: p.pipeline_name,
      title: titleMap[p.pipeline_name] || p.pipeline_name,
      subtitle: sub,
      status: p.status,
      errorMessage: p.error_message,
      modelUrl: p.status === 'success' ? primaryUrl : null,
      fileFormat: fmt,
      depthMapUrl: resolveFileUrl(urls.depth_map_png, props.apiBaseUrl),
      multiviewGridUrl: resolveFileUrl(urls.multiview_grid_png, props.apiBaseUrl),
      downloadLinks: downloads,
      raw: p,
    }
  })
})

function setFile(file) {
  if (!file) return
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
  submitError.value = ''
}

function onFileInput(e) {
  const f = e.target.files?.[0]
  if (f) setFile(f)
}

function onDrop(e) {
  isDragging.value = false
  const f = e.dataTransfer?.files?.[0]
  if (f) setFile(f)
}

function togglePipeline(name) {
  const idx = selectedPipelines.value.indexOf(name)
  if (idx >= 0) {
    if (selectedPipelines.value.length > 1) selectedPipelines.value.splice(idx, 1)
  } else {
    selectedPipelines.value.push(name)
  }
}

function selectAllAvailable() {
  if (availablePipelineNames.value.length > 0) {
    selectedPipelines.value = [...availablePipelineNames.value]
  } else {
    selectedPipelines.value = ['depth_pointcloud', 'triposr', 'zero123', 'hunyuan3d']
  }
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

async function loadExistingJob(jobId) {
  if (!jobId) return
  stopPolling()
  submitError.value = ''
  try {
    const detail = await fetchJob(jobId)
    activeJob.value = detail
    if (['queued', 'processing'].includes(detail.status)) {
      startPolling(jobId)
    }
  } catch (err) {
    submitError.value = `İş yüklenemedi: ${err.message}`
  }
}

function startPolling(jobId) {
  stopPolling()
  let consecutiveErrors = 0
  pollTimer = setInterval(async () => {
    try {
      const detail = await fetchJob(jobId)
      consecutiveErrors = 0
      submitError.value = ''
      activeJob.value = detail
      if (detail.status === 'completed' || detail.status === 'failed') {
        stopPolling()
        emit('job-finished', detail)
      }
    } catch (err) {
      consecutiveErrors += 1
      if (consecutiveErrors >= 6) {
        submitError.value = `Durum takibi hatası (bağlantı koptu): ${err.message}`
        stopPolling()
      } else {
        submitError.value = `Bağlantı geçici olarak kesildi, yeniden deneniyor (${consecutiveErrors}/6)...`
      }
    }
  }, 1500)
}

async function handleSubmit() {
  if (!selectedFile.value) {
    submitError.value = 'Lütfen önce bir nesne fotoğrafı seçin veya sürükleyip bırakın.'
    return
  }
  if (!selectedPipelines.value.length) {
    submitError.value = 'En az bir 3B model seçmelisiniz.'
    return
  }

  submitting.value = true
  submitError.value = ''
  try {
    const created = await createJob({
      file: selectedFile.value,
      pipelines: selectedPipelines.value,
      rembgModel: rembgModel.value,
      fovDeg: fovDeg.value,
      depthOnMasked: depthOnMasked.value,
      diffusionSteps: diffusionSteps.value,
      exportTexmap: exportTexmap.value,
      triposrMcRes: triposrMcRes.value,
      hunyuan3dVariant: hunyuan3dVariant.value,
      hunyuan3dSteps: hunyuan3dSteps.value,
      hunyuan3dTexture: hunyuan3dTexture.value,
    })
    activeJob.value = {
      ...created,
      input_filename: selectedFile.value.name,
      preprocessing: null,
      pipelines: [],
      comparison: {},
    }
    startPolling(created.job_id)
  } catch (err) {
    submitError.value = err.message || 'İstek gönderilemedi.'
  } finally {
    submitting.value = false
  }
}

function onCameraMove(payload) {
  if (!syncCameras.value) return
  sharedCamera.value = payload
}

watch(
  () => props.initialJobId,
  (newId) => {
    if (newId) loadExistingJob(newId)
  },
  { immediate: true }
)

onBeforeUnmount(() => {
  stopPolling()
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
})
</script>

<template>
  <div class="studio-layout">
    <!-- Left Control Column -->
    <aside class="studio-sidebar">
      <div class="card panel">
        <p class="section-label">1. Tek Nesne Fotoğrafı Yükle</p>
        <div
          class="dropzone"
          :class="{ dragging: isDragging, hasFile: Boolean(previewUrl) }"
          @dragover.prevent="isDragging = true"
          @dragleave.prevent="isDragging = false"
          @drop.prevent="onDrop"
          @click="$refs.fileInput.click()"
        >
          <input
            ref="fileInput"
            type="file"
            accept=".jpg,.jpeg,.png,.webp"
            hidden
            @change="onFileInput"
          />
          <template v-if="previewUrl">
            <img :src="previewUrl" alt="Seçilen Görsel" class="upload-thumb" />
            <div class="upload-meta">
              <span class="fname">{{ selectedFile?.name }}</span>
              <span class="hint">Değiştirmek için tıklayın veya yeni dosya bırakın</span>
            </div>
          </template>
          <template v-else>
            <div class="drop-icon">+</div>
            <div class="drop-title">Fotoğrafı sürükle-bırak veya seç</div>
            <div class="drop-sub">JPG, PNG, WEBP · Maks. 15 MB · Tek nesne önerilir</div>
          </template>
        </div>

        <div v-if="activeJob?.preprocessing?.urls?.rgba_png" class="cutout-box">
          <p class="section-label">Arka Planı Temizlenmiş Girdi (rembg)</p>
          <div class="cutout-row">
            <img
              :src="resolveFileUrl(activeJob.preprocessing.urls.rgba_png, apiBaseUrl)"
              alt="rembg Cutout"
              class="cutout-thumb"
            />
            <div class="cutout-info mono">
              <div>Süre: {{ activeJob.preprocessing.elapsed_sec }} sn</div>
              <div>Ön plan: %{{ (activeJob.preprocessing.foreground_coverage * 100).toFixed(1) }}</div>
              <div>Boyut: 512 × 512</div>
            </div>
          </div>
        </div>
      </div>

      <div class="card panel">
        <div class="panel-head-row">
          <p class="section-label" style="margin: 0">2. 3B Model Seçimi</p>
          <button type="button" class="link-btn" @click="selectAllAvailable">
            Tüm Hazır Modelleri Seç
          </button>
        </div>

        <div class="pipeline-list">
          <label
            v-for="key in ['depth_pointcloud', 'triposr', 'zero123', 'hunyuan3d']"
            :key="key"
            class="pipe-option"
            :class="{
              selected: selectedPipelines.includes(key),
              unavailable: pipelineMeta[key] && !pipelineMeta[key].available,
            }"
          >
            <input
              type="checkbox"
              :checked="selectedPipelines.includes(key)"
              @change="togglePipeline(key)"
            />
            <div class="pipe-body">
              <div class="pipe-top">
                <span class="pipe-name">
                  {{ pipelineMeta[key]?.display_name || key }}
                </span>
                <span
                  v-if="pipelineMeta[key]"
                  class="badge"
                  :class="pipelineMeta[key].available ? 'badge-ok' : 'badge-warn'"
                >
                  {{
                    pipelineMeta[key].execution_target === 'local_gpu'
                      ? 'Yerel GPU'
                      : pipelineMeta[key].execution_target === 'local_cpu'
                        ? 'Yerel CPU'
                        : pipelineMeta[key].execution_target === 'remote_colab_gpu'
                          ? 'Colab GPU'
                          : 'GPU Gerekli'
                  }}
                </span>
              </div>
              <div class="pipe-note">{{ pipelineMeta[key]?.note || '' }}</div>
            </div>
          </label>
        </div>

        <details class="adv-options">
          <summary>Gelişmiş Parametreler</summary>
          <div class="adv-grid">
            <label>
              <span>rembg Modeli</span>
              <select v-model="rembgModel">
                <option value="isnet-general-use">isnet-general-use (Keskin — Önerilen)</option>
                <option value="u2net">u2net (Klasik)</option>
                <option value="u2netp">u2netp (Hızlı)</option>
              </select>
            </label>
            <label>
              <span>TripoSR Çözünürlük</span>
              <select v-model.number="triposrMcRes">
                <option :value="256">256 (Hızlı)</option>
                <option :value="320">320 (Yüksek Detay)</option>
              </select>
            </label>
            <label>
              <span>Kamera FoV (°)</span>
              <input type="number" v-model.number="fovDeg" min="25" max="90" step="1" />
            </label>
            <label>
              <span>Zero123++ Adım</span>
              <input type="number" v-model.number="diffusionSteps" min="25" max="100" step="5" />
            </label>
            <label>
              <span>Hunyuan3D-2 Varyant</span>
              <select v-model="hunyuan3dVariant">
                <option value="v2">Hunyuan3D-2 (Tam — L4/A100)</option>
                <option value="v2mini">Hunyuan3D-2mini (Hızlı — T4/L4)</option>
              </select>
            </label>
            <label>
              <span>Hunyuan3D Adım</span>
              <input type="number" v-model.number="hunyuan3dSteps" min="10" max="50" step="5" />
            </label>
            <label class="inline-chk">
              <input type="checkbox" v-model="hunyuan3dTexture" />
              <span>Hunyuan3D-2 PBR Doku Boyama (L4/A100 önerilir)</span>
            </label>
            <label class="inline-chk">
              <input type="checkbox" v-model="exportTexmap" />
              <span>Zero123++ / InstantMesh UV Doku Kaplaması (1024px)</span>
            </label>
            <label class="inline-chk">
              <input type="checkbox" v-model="depthOnMasked" />
              <span>Maskelenmiş görüntüden derinlik (Ablasyon)</span>
            </label>
          </div>
        </details>

        <div v-if="submitError" class="alert-err">{{ submitError }}</div>

        <button
          type="button"
          class="btn btn-primary submit-btn"
          :disabled="submitting || isRunning || !selectedFile"
          @click="handleSubmit"
        >
          {{
            submitting
              ? 'Gönderiliyor...'
              : isRunning
                ? 'İşleniyor...'
                : selectedPipelines.length > 1
                  ? `Seçili ${selectedPipelines.length} Modeli Karşılaştır`
                  : '3B Model Üret'
          }}
        </button>
      </div>
    </aside>

    <!-- Right Workspace Column -->
    <section class="studio-main">
      <!-- Live Job Progress Bar -->
      <div v-if="activeJob" class="card progress-card">
        <div class="progress-head">
          <div>
            <span class="mono job-tag">#{{ activeJob.job_id }}</span>
            <strong class="job-file">{{ activeJob.input_filename }}</strong>
          </div>
          <div class="progress-right">
            <label v-if="viewerCards.length > 1" class="sync-toggle">
              <input type="checkbox" v-model="syncCameras" />
              <span>Senkronize 360° Kamera</span>
            </label>
            <span
              class="badge"
              :class="{
                'badge-ok': activeJob.status === 'completed',
                'badge-blue': activeJob.status === 'processing' || activeJob.status === 'queued',
                'badge-err': activeJob.status === 'failed',
              }"
            >
              {{ activeJob.stage_label }} ({{ activeJob.progress_pct }}%)
            </span>
          </div>
        </div>
        <div class="progress-track">
          <div
            class="progress-fill"
            :class="{ err: activeJob.status === 'failed', done: activeJob.status === 'completed' }"
            :style="{ width: activeJob.progress_pct + '%' }"
          ></div>
        </div>
        <div v-if="activeJob.error_message" class="alert-err" style="margin-top: 10px">
          {{ activeJob.error_message }}
        </div>
      </div>

      <!-- Empty State -->
      <div v-if="!activeJob" class="card empty-stage">
        <div class="empty-title">3B Yeniden Yapılandırma Çalışma Alanı</div>
        <p class="empty-desc">
          Soldan tek bir nesne fotoğrafı yükleyip bir veya birden fazla model seçin. Üretilen
          <strong>.ply</strong> nokta bulutu ve <strong>.glb / .obj</strong> kapalı 3B mesh'ler
          burada senkronize 360° Three.js görüntüleyicide yan yana karşılaştırılır.
        </p>
        <div class="empty-tips">
          <div class="tip">
            <span class="badge badge-ok">Yerel CPU</span>
            <span>Depth Anything V2 (~1–2 sn) GPU olmadan anında çalışır.</span>
          </div>
          <div class="tip">
            <span class="badge badge-blue">Colab GPU</span>
            <span>Üst çubuktan Colab tünel URL'sini girerek TripoSR ve Zero123++'ı canlı deneyin.</span>
          </div>
        </div>
      </div>

      <!-- Synchronized Split-View 3D Viewports -->
      <div
        v-else-if="viewerCards.length > 0"
        class="viewports-grid"
        :class="'cols-' + Math.min(viewerCards.length, 3)"
      >
        <div v-for="card in viewerCards" :key="card.key" class="viewport-slot">
          <Viewer3D
            v-if="card.status === 'success'"
            :viewer-id="card.key"
            :title="card.title"
            :subtitle="card.subtitle"
            :model-url="card.modelUrl"
            :file-format="card.fileFormat"
            :depth-map-url="card.depthMapUrl"
            :multiview-grid-url="card.multiviewGridUrl"
            :download-links="card.downloadLinks"
            :sync-enabled="syncCameras"
            :sync-camera="sharedCamera"
            :height="viewerCards.length === 1 ? 470 : 380"
            @camera-move="onCameraMove"
          />
          <div v-else class="card failed-pipe-card">
            <div class="failed-title">{{ card.title }}</div>
            <span class="badge" :class="card.status === 'skipped' ? 'badge-warn' : 'badge-err'">
              {{ card.status.toUpperCase() }}
            </span>
            <p class="failed-msg">{{ card.errorMessage }}</p>
          </div>
        </div>
      </div>

      <!-- Live Quantitative Comparison Table -->
      <div v-if="viewerCards.length > 0" class="card metrics-card">
        <div class="metrics-head">
          <p class="section-label" style="margin: 0">Canlı Çıkarım ve Geometri Metrikleri</p>
          <a
            v-if="activeJob?.comparison?.comparison_grid_png"
            :href="resolveFileUrl(activeJob.comparison.comparison_grid_png, apiBaseUrl)"
            target="_blank"
            rel="noopener"
            class="btn btn-sm"
          >
            Karşılaştırma Görselini Aç (.PNG)
          </a>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Cihaz</th>
                <th class="num">Çıkarım (sn)</th>
                <th class="num">Toplam (sn)</th>
                <th class="num">Tepe RAM (MB)</th>
                <th class="num">Tepe VRAM (MB)</th>
                <th class="num">Nokta / Vertex-Face</th>
                <th>Kapalı Ağ</th>
                <th class="num">Boyut (MB)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="card in viewerCards" :key="card.key">
                <td><strong>{{ card.title }}</strong></td>
                <td class="mono">{{ card.raw.system_metrics?.device || '—' }}</td>
                <td class="num">
                  {{
                    card.raw.system_metrics?.inference_sec != null
                      ? card.raw.system_metrics.inference_sec.toFixed(2)
                      : '—'
                  }}
                </td>
                <td class="num">
                  {{
                    card.raw.system_metrics?.total_sec != null
                      ? card.raw.system_metrics.total_sec.toFixed(2)
                      : '—'
                  }}
                </td>
                <td class="num">
                  {{
                    card.raw.system_metrics?.peak_ram_mb != null
                      ? card.raw.system_metrics.peak_ram_mb.toFixed(1)
                      : '—'
                  }}
                </td>
                <td class="num">
                  {{
                    card.raw.system_metrics?.peak_vram_mb != null
                      ? card.raw.system_metrics.peak_vram_mb.toFixed(1)
                      : '—'
                  }}
                </td>
                <td class="num">
                  <template v-if="card.raw.geometry_stats?.output_type === 'point_cloud'">
                    {{ (card.raw.geometry_stats.num_points || 0).toLocaleString('tr-TR') }} nokta
                  </template>
                  <template v-else-if="card.raw.geometry_stats?.output_type === 'mesh'">
                    {{ (card.raw.geometry_stats.num_vertices || 0).toLocaleString('tr-TR') }} /
                    {{ (card.raw.geometry_stats.num_faces || 0).toLocaleString('tr-TR') }}
                  </template>
                  <template v-else>—</template>
                </td>
                <td>
                  <span
                    v-if="card.raw.geometry_stats?.output_type === 'mesh'"
                    class="badge"
                    :class="card.raw.geometry_stats.is_watertight ? 'badge-ok' : 'badge-warn'"
                  >
                    {{ card.raw.geometry_stats.is_watertight ? 'Evet' : 'Hayır' }}
                  </span>
                  <span v-else-if="card.raw.geometry_stats?.output_type === 'point_cloud'" class="badge">
                    2.5B Kabuk
                  </span>
                  <span v-else>—</span>
                </td>
                <td class="num">
                  {{
                    card.raw.geometry_stats?.primary_file_size_mb != null
                      ? card.raw.geometry_stats.primary_file_size_mb.toFixed(2)
                      : '—'
                  }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.studio-layout {
  display: grid;
  grid-template-columns: 350px minmax(0, 1fr);
  gap: 20px;
  align-items: start;
}

@media (max-width: 980px) {
  .studio-layout {
    grid-template-columns: 1fr;
  }
}

.studio-sidebar {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.panel {
  padding: 16px;
}

.panel-head-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}

.link-btn {
  border: none;
  background: none;
  color: var(--accent);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  padding: 0;
}

.link-btn:hover {
  text-decoration: underline;
}

.dropzone {
  border: 1.5px dashed var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 22px 14px;
  text-align: center;
  cursor: pointer;
  background: var(--bg-page);
  transition: border-color 0.15s, background 0.15s;
}

.dropzone.dragging,
.dropzone:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.dropzone.hasFile {
  padding: 12px;
  display: flex;
  align-items: center;
  gap: 12px;
  text-align: left;
}

.drop-icon {
  width: 36px;
  height: 36px;
  margin: 0 auto 8px;
  border-radius: 50%;
  border: 1px solid var(--border-strong);
  background: #ffffff;
  color: var(--accent);
  font-size: 22px;
  line-height: 32px;
}

.drop-title {
  font-weight: 600;
  color: var(--ink);
  font-size: 13.5px;
}

.drop-sub {
  font-size: 12px;
  color: var(--ink-muted);
  margin-top: 3px;
}

.upload-thumb {
  width: 72px;
  height: 72px;
  object-fit: cover;
  border-radius: 6px;
  border: 1px solid var(--border);
  flex-shrink: 0;
}

.upload-meta {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.fname {
  font-weight: 600;
  font-size: 13px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.hint {
  font-size: 11.5px;
  color: var(--ink-muted);
}

.cutout-box {
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}

.cutout-row {
  display: flex;
  align-items: center;
  gap: 12px;
}

.cutout-thumb {
  width: 72px;
  height: 72px;
  object-fit: contain;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: repeating-conic-gradient(#e2e8f0 0% 25%, #f8fafc 0% 50%) 50% / 12px 12px;
}

.cutout-info {
  font-size: 12px;
  color: var(--ink-secondary);
  line-height: 1.65;
}

.pipeline-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.pipe-option {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 10px 12px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  cursor: pointer;
  background: #ffffff;
  transition: border-color 0.15s, background 0.15s;
}

.pipe-option.selected {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.pipe-option.unavailable {
  opacity: 0.78;
}

.pipe-body {
  flex: 1;
  min-width: 0;
}

.pipe-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  flex-wrap: wrap;
}

.pipe-name {
  font-weight: 600;
  font-size: 13px;
}

.pipe-note {
  font-size: 11.5px;
  color: var(--ink-muted);
  margin-top: 3px;
}

.adv-options {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  font-size: 12.5px;
  color: var(--ink-secondary);
}

.adv-options summary {
  cursor: pointer;
  font-weight: 600;
}

.adv-grid {
  margin-top: 10px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.adv-grid label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12px;
}

.adv-grid input[type='number'],
.adv-grid select {
  padding: 6px 8px;
  border: 1px solid var(--border-strong);
  border-radius: 5px;
  background: #ffffff;
}

.adv-grid label.inline-chk {
  grid-column: 1 / -1;
  flex-direction: row;
  align-items: center;
  gap: 6px;
}

.alert-err {
  margin-top: 12px;
  padding: 9px 11px;
  border-radius: 6px;
  background: var(--danger-soft);
  border: 1px solid #fecaca;
  color: var(--danger);
  font-size: 12.5px;
}

.submit-btn {
  width: 100%;
  margin-top: 14px;
  padding: 10px 14px;
  font-size: 14px;
}

.studio-main {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}

.progress-card {
  padding: 14px 16px;
}

.progress-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}

.job-tag {
  color: var(--ink-muted);
  margin-right: 8px;
  font-size: 12.5px;
}

.job-file {
  font-size: 14px;
}

.progress-right {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}

.sync-toggle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12.5px;
  color: var(--ink-secondary);
  cursor: pointer;
}

.progress-track {
  height: 6px;
  background: var(--bg-subtle);
  border-radius: 999px;
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  background: var(--accent);
  transition: width 0.3s ease;
}

.progress-fill.done {
  background: var(--teal);
}

.progress-fill.err {
  background: var(--danger);
}

.empty-stage {
  padding: 48px 32px;
  text-align: center;
}

.empty-title {
  font-size: 18px;
  font-weight: 700;
  color: var(--ink);
}

.empty-desc {
  max-width: 560px;
  margin: 8px auto 22px;
  color: var(--ink-secondary);
}

.empty-tips {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-width: 540px;
  margin: 0 auto;
  text-align: left;
}

.tip {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 6px;
  background: var(--bg-subtle);
  font-size: 12.5px;
  color: var(--ink-secondary);
}

.viewports-grid {
  display: grid;
  gap: 16px;
}

.viewports-grid.cols-1 {
  grid-template-columns: 1fr;
}

.viewports-grid.cols-2 {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

.viewports-grid.cols-3 {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

@media (min-width: 1460px) {
  .viewports-grid.cols-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (max-width: 780px) {
  .viewports-grid.cols-2,
  .viewports-grid.cols-3 {
    grid-template-columns: 1fr;
  }
}

.failed-pipe-card {
  padding: 20px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 8px;
}

.failed-title {
  font-weight: 600;
}

.failed-msg {
  font-size: 12.5px;
  color: var(--ink-secondary);
  margin: 0;
  word-break: break-word;
}

.metrics-card {
  overflow: hidden;
}

.metrics-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
}

.table-wrap {
  overflow-x: auto;
}
</style>
