/**
 * Shared API client connecting Vue 3 Web Studio to the FastAPI backend
 * (supports switching live between local PC http://localhost:8000 and Colab Cloudflare Tunnel URL).
 */

const STORAGE_API_KEY = 's3d_api_base_url'
const STORAGE_SESSION_KEY = 's3d_session_id'

export function getApiBaseUrl() {
  const saved = localStorage.getItem(STORAGE_API_KEY)
  if (saved !== null) return saved.replace(/\/+$/, '')
  return 'http://127.0.0.1:8000'
}

export function setApiBaseUrl(url) {
  const clean = (url || '').trim().replace(/\/+$/, '')
  localStorage.setItem(STORAGE_API_KEY, clean)
  return clean
}

export function getSessionId() {
  let sid = localStorage.getItem(STORAGE_SESSION_KEY)
  if (!sid) {
    sid = 'web_' + Math.random().toString(36).slice(2, 10)
    localStorage.setItem(STORAGE_SESSION_KEY, sid)
  }
  return sid
}

export function resolveFileUrl(relOrAbsUrl, baseUrl = getApiBaseUrl()) {
  if (!relOrAbsUrl) return null
  if (/^https?:\/\//i.test(relOrAbsUrl)) return relOrAbsUrl
  const prefix = baseUrl ? baseUrl.replace(/\/+$/, '') : ''
  return `${prefix}${relOrAbsUrl.startsWith('/') ? '' : '/'}${relOrAbsUrl}`
}

async function requestJson(path, options = {}, baseUrl = getApiBaseUrl()) {
  const url = `${baseUrl}${path}`
  const headers = {
    'X-Session-Id': getSessionId(),
    'ngrok-skip-browser-warning': 'true',
    ...(options.headers || {}),
  }
  const resp = await fetch(url, { ...options, headers })
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`
    try {
      const body = await resp.json()
      if (body?.detail) msg = body.detail
    } catch {
      /* ignore non-json error body */
    }
    throw new Error(msg)
  }
  return resp.json()
}

export async function fetchHealth(baseUrl = getApiBaseUrl()) {
  return requestJson('/api/health', {}, baseUrl)
}

export async function createJob({
  file,
  pipelines = ['depth_pointcloud'],
  rembgModel = 'isnet-general-use',
  fovDeg = 50.0,
  depthOnMasked = false,
  diffusionSteps = 75,
  exportTexmap = true,
  triposrMcRes = 320,
  hunyuan3dVariant = 'v2',
  hunyuan3dSteps = 30,
  hunyuan3dTexture = true,
}) {
  const form = new FormData()
  form.append('file', file)
  form.append('pipelines', pipelines.join(','))
  form.append('session_id', getSessionId())
  form.append('rembg_model', rembgModel)
  form.append('fov_deg', String(fovDeg))
  form.append('depth_on_masked', String(depthOnMasked))
  form.append('diffusion_steps', String(diffusionSteps))
  form.append('export_texmap', String(exportTexmap))
  form.append('triposr_mc_res', String(triposrMcRes))
  form.append('hunyuan3d_variant', String(hunyuan3dVariant))
  form.append('hunyuan3d_steps', String(hunyuan3dSteps))
  form.append('hunyuan3d_texture', String(hunyuan3dTexture))

  return requestJson('/api/jobs', { method: 'POST', body: form })
}

export async function fetchJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`)
}

export async function listJobs({ allSessions = true, status = '', search = '', limit = 40 } = {}) {
  const params = new URLSearchParams()
  if (!allSessions) params.set('session_id', getSessionId())
  if (status) params.set('status', status)
  if (search) params.set('search', search)
  params.set('limit', String(limit))
  return requestJson(`/api/jobs?${params.toString()}`)
}

export async function deleteJob(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' })
}

export async function fetchBenchmark() {
  return requestJson('/api/benchmark')
}
