<script setup>
import { ref, onMounted, watch } from 'vue'
import { listJobs, deleteJob, resolveFileUrl } from '../api.js'

const props = defineProps({
  apiBaseUrl: { type: String, required: true },
  refreshKey: { type: Number, default: 0 },
})

const emit = defineEmits(['open-job'])

const loading = ref(false)
const error = ref('')
const items = ref([])
const total = ref(0)
const search = ref('')
const statusFilter = ref('')
const onlyMine = ref(false)

async function loadHistory() {
  loading.value = true
  error.value = ''
  try {
    const res = await listJobs({
      allSessions: !onlyMine.value,
      status: statusFilter.value,
      search: search.value.trim(),
      limit: 50,
    })
    items.value = res.items || []
    total.value = res.total || 0
  } catch (err) {
    error.value = `Geçmiş yüklenemedi: ${err.message}`
  } finally {
    loading.value = false
  }
}

async function handleDelete(jobId) {
  if (!confirm(`#${jobId} kaydı ve tüm 3B dosyaları silinsin mi?`)) return
  try {
    await deleteJob(jobId)
    await loadHistory()
  } catch (err) {
    error.value = `Silme hatası: ${err.message}`
  }
}

function fmtDate(iso) {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleString('tr-TR', {
      day: '2-digit',
      month: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

watch(
  () => [props.apiBaseUrl, props.refreshKey],
  () => loadHistory()
)

onMounted(() => loadHistory())
</script>

<template>
  <div class="gallery-wrap">
    <div class="card filter-bar">
      <div class="filter-left">
        <input
          v-model="search"
          type="text"
          class="text-input"
          placeholder="Dosya adı veya job ID ara..."
          @keyup.enter="loadHistory"
        />
        <select v-model="statusFilter" class="select-input" @change="loadHistory">
          <option value="">Tüm Durumlar</option>
          <option value="completed">Tamamlandı</option>
          <option value="processing">İşleniyor</option>
          <option value="queued">Kuyrukta</option>
          <option value="failed">Hatalı</option>
        </select>
        <label class="mine-chk">
          <input type="checkbox" v-model="onlyMine" @change="loadHistory" />
          <span>Sadece bu tarayıcı</span>
        </label>
      </div>
      <div class="filter-right">
        <span class="mono count-txt">Toplam: {{ total }}</span>
        <button type="button" class="btn btn-sm" @click="loadHistory">Yenile</button>
      </div>
    </div>

    <div v-if="error" class="card err-box">{{ error }}</div>

    <div v-if="loading" class="card empty-box">Geçmiş kayıtları yükleniyor...</div>

    <div v-else-if="items.length === 0" class="card empty-box">
      Henüz kayıtlı bir 3B üretim işi yok. "3B Üret & Kıyasla" sekmesinden ilk fotoğrafınızı yükleyin.
    </div>

    <div v-else class="jobs-grid">
      <article v-for="job in items" :key="job.job_id" class="card job-card">
        <div class="thumb-area" @click="emit('open-job', job.job_id)">
          <img
            v-if="job.rgba_url || job.input_url"
            :src="resolveFileUrl(job.rgba_url || job.input_url, apiBaseUrl)"
            :alt="job.input_filename"
          />
          <span
            class="badge status-pill"
            :class="{
              'badge-ok': job.status === 'completed',
              'badge-blue': job.status === 'processing' || job.status === 'queued',
              'badge-err': job.status === 'failed',
            }"
          >
            {{ job.status }}
          </span>
        </div>

        <div class="job-body">
          <div class="job-name" :title="job.input_filename">{{ job.input_filename }}</div>
          <div class="job-meta mono">
            <span>#{{ job.job_id }}</span>
            <span>{{ fmtDate(job.created_at) }}</span>
          </div>
          <div class="job-pipes">
            <span v-for="p in job.selected_pipelines" :key="p" class="badge">{{ p }}</span>
          </div>
        </div>

        <div class="job-actions">
          <button type="button" class="btn btn-primary btn-sm" @click="emit('open-job', job.job_id)">
            3B Görüntüle
          </button>
          <button type="button" class="btn btn-danger btn-sm" @click="handleDelete(job.job_id)">
            Sil
          </button>
        </div>
      </article>
    </div>
  </div>
</template>

<style scoped>
.gallery-wrap {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.filter-bar {
  padding: 12px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
}

.filter-left,
.filter-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.text-input,
.select-input {
  padding: 7px 10px;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  background: #ffffff;
  color: var(--ink);
}

.text-input {
  min-width: 220px;
}

.mine-chk {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 13px;
  color: var(--ink-secondary);
  cursor: pointer;
}

.count-txt {
  font-size: 12.5px;
  color: var(--ink-muted);
}

.err-box {
  padding: 14px 16px;
  color: var(--danger);
  border-color: #fecaca;
  background: var(--danger-soft);
}

.empty-box {
  padding: 40px 20px;
  text-align: center;
  color: var(--ink-secondary);
}

.jobs-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(255px, 1fr));
  gap: 16px;
}

.job-card {
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.thumb-area {
  position: relative;
  height: 170px;
  background: repeating-conic-gradient(#e2e8f0 0% 25%, #f8fafc 0% 50%) 50% / 14px 14px;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  border-bottom: 1px solid var(--border);
}

.thumb-area img {
  max-width: 90%;
  max-height: 90%;
  object-fit: contain;
}

.status-pill {
  position: absolute;
  top: 10px;
  right: 10px;
}

.job-body {
  padding: 12px 14px;
  flex: 1;
}

.job-name {
  font-weight: 600;
  font-size: 13.5px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.job-meta {
  display: flex;
  justify-content: space-between;
  font-size: 11.5px;
  color: var(--ink-muted);
  margin-top: 4px;
}

.job-pipes {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 10px;
}

.job-actions {
  display: flex;
  justify-content: space-between;
  padding: 10px 14px;
  border-top: 1px solid var(--border);
  background: var(--bg-subtle);
}
</style>
