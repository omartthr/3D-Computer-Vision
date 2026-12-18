<script setup>
import { ref, onMounted } from 'vue'
import { fetchHealth, getApiBaseUrl, setApiBaseUrl } from './api.js'
import StudioView from './components/StudioView.vue'
import GalleryView from './components/GalleryView.vue'
import BenchmarkView from './components/BenchmarkView.vue'

const activeTab = ref('studio') // 'studio' | 'gallery' | 'benchmark'
const apiBaseUrl = ref(getApiBaseUrl())
const urlDraft = ref(apiBaseUrl.value)
const showServerBox = ref(false)

const health = ref(null)
const healthError = ref('')
const openJobId = ref(null)
const galleryRefreshKey = ref(0)

async function checkConnection() {
  healthError.value = ''
  try {
    health.value = await fetchHealth(apiBaseUrl.value)
  } catch (err) {
    health.value = null
    healthError.value = `API bağlantısı kurulamadı (${apiBaseUrl.value}): ${err.message}`
  }
}

function saveServerUrl() {
  apiBaseUrl.value = setApiBaseUrl(urlDraft.value || 'http://127.0.0.1:8000')
  urlDraft.value = apiBaseUrl.value
  showServerBox.value = false
  checkConnection()
}

function handleOpenJob(jobId) {
  openJobId.value = jobId
  activeTab.value = 'studio'
}

function handleJobFinished() {
  galleryRefreshKey.value += 1
  checkConnection()
}

onMounted(() => checkConnection())
</script>

<template>
  <div class="app-shell">
    <header class="topbar">
      <div class="topbar-inner">
        <div class="brand">
          <div class="brand-accent"></div>
          <div>
            <div class="brand-title">Single-Image 3D Studio</div>
            <div class="brand-sub">Depth Anything V2 · TripoSR · Zero123++ / InstantMesh</div>
          </div>
        </div>

        <nav class="nav-tabs">
          <button
            type="button"
            class="nav-btn"
            :class="{ active: activeTab === 'studio' }"
            @click="activeTab = 'studio'"
          >
            3B Üret & Kıyasla
          </button>
          <button
            type="button"
            class="nav-btn"
            :class="{ active: activeTab === 'gallery' }"
            @click="activeTab = 'gallery'"
          >
            Geçmiş & Galeri
          </button>
          <button
            type="button"
            class="nav-btn"
            :class="{ active: activeTab === 'benchmark' }"
            @click="activeTab = 'benchmark'"
          >
            Akademik Benchmark
          </button>
        </nav>

        <div class="server-area">
          <button type="button" class="server-pill" @click="showServerBox = !showServerBox">
            <span class="dot" :class="health ? 'ok' : 'err'"></span>
            <span v-if="health" class="mono">
              {{ health.gpu_name ? health.gpu_name : 'Yerel CPU' }}
            </span>
            <span v-else>Bağlı Değil</span>
            <span class="chev">▾</span>
          </button>

          <div v-if="showServerBox" class="card server-popover">
            <p class="section-label">Backend API Adresi</p>
            <input
              v-model="urlDraft"
              type="text"
              class="srv-input mono"
              placeholder="http://127.0.0.1:8000 veya https://...trycloudflare.com"
              @keyup.enter="saveServerUrl"
            />
            <div class="srv-actions">
              <button
                type="button"
                class="btn btn-sm"
                @click="urlDraft = 'http://127.0.0.1:8000'; saveServerUrl()"
              >
                Yerel PC (8000)
              </button>
              <button type="button" class="btn btn-primary btn-sm" @click="saveServerUrl">
                Bağlan
              </button>
            </div>
            <p class="srv-hint">
              Colab GPU defterini çalıştırdıysanız Cloudflare tünel linkini buraya yapıştırabilirsiniz.
            </p>
          </div>
        </div>
      </div>
    </header>

    <main class="main-container">
      <div v-if="healthError" class="card conn-banner">
        <div>
          <strong>Sunucu erişilemiyor:</strong> {{ healthError }}
          <div class="conn-sub">
            Yerel sunucuyu başlatmak için:
            <code class="mono">.\.venv\Scripts\python.exe -m uvicorn backend.app:app --port 8000</code>
          </div>
        </div>
        <button type="button" class="btn btn-sm" @click="checkConnection">Tekrar Dene</button>
      </div>

      <StudioView
        v-show="activeTab === 'studio'"
        :health="health"
        :api-base-url="apiBaseUrl"
        :initial-job-id="openJobId"
        @job-finished="handleJobFinished"
      />

      <GalleryView
        v-if="activeTab === 'gallery'"
        :api-base-url="apiBaseUrl"
        :refresh-key="galleryRefreshKey"
        @open-job="handleOpenJob"
      />

      <BenchmarkView v-if="activeTab === 'benchmark'" :api-base-url="apiBaseUrl" />
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  background: #ffffff;
  border-bottom: 1px solid var(--border);
}

.topbar-inner {
  max-width: 1520px;
  margin: 0 auto;
  padding: 10px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.brand-accent {
  width: 4px;
  height: 30px;
  border-radius: 2px;
  background: var(--accent);
}

.brand-title {
  font-weight: 700;
  font-size: 15.5px;
  color: var(--ink);
  line-height: 1.2;
}

.brand-sub {
  font-size: 11.5px;
  color: var(--ink-muted);
}

.nav-tabs {
  display: inline-flex;
  gap: 4px;
  padding: 3px;
  border-radius: 8px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}

.nav-btn {
  border: none;
  background: transparent;
  color: var(--ink-secondary);
  font-weight: 600;
  font-size: 13px;
  padding: 6px 14px;
  border-radius: 6px;
  cursor: pointer;
}

.nav-btn.active {
  background: #ffffff;
  color: var(--ink);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.server-area {
  position: relative;
}

.server-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid var(--border-strong);
  background: #ffffff;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
}

.dot.ok {
  background: var(--teal);
}

.dot.err {
  background: var(--danger);
}

.chev {
  color: var(--ink-muted);
}

.server-popover {
  position: absolute;
  right: 0;
  top: calc(100% + 8px);
  width: 340px;
  padding: 14px;
  z-index: 50;
  box-shadow: var(--shadow-md);
}

.srv-input {
  width: 100%;
  padding: 7px 9px;
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  font-size: 12px;
}

.srv-actions {
  display: flex;
  justify-content: space-between;
  margin-top: 10px;
}

.srv-hint {
  font-size: 11.5px;
  color: var(--ink-muted);
  margin: 10px 0 0;
}

.main-container {
  flex: 1;
  width: 100%;
  max-width: 1520px;
  margin: 0 auto;
  padding: 20px 24px 40px;
}

.conn-banner {
  margin-bottom: 16px;
  padding: 12px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: var(--warning-soft);
  border-color: #fde68a;
  color: var(--warning);
  font-size: 13px;
}

.conn-sub {
  margin-top: 4px;
  color: var(--ink-secondary);
  font-size: 12px;
}
</style>
