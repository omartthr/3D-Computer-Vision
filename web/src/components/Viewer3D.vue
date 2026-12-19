<script setup>
import { ref, watch, onMounted, onBeforeUnmount, computed } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'

const props = defineProps({
  viewerId: { type: String, required: true },
  title: { type: String, default: '3B Görüntüleyici' },
  subtitle: { type: String, default: '' },
  modelUrl: { type: String, default: null },
  fileFormat: { type: String, default: 'glb' }, // 'glb' | 'obj' | 'ply'
  depthMapUrl: { type: String, default: null },
  multiviewGridUrl: { type: String, default: null },
  downloadLinks: { type: Array, default: () => [] }, // [{ label, url }]
  syncEnabled: { type: Boolean, default: true },
  syncCamera: { type: Object, default: null }, // { pos, target, senderId }
  height: { type: Number, default: 380 },
})

const emit = defineEmits(['camera-move'])

const containerRef = ref(null)
const loading = ref(false)
const loadError = ref('')
const wireframe = ref(false)
const autoRotate = ref(false)
const darkStage = ref(false)
const pointSize = ref(0.011)
const activeOverlay = ref('3d') // '3d' | 'depth' | 'multiview'

const isPointCloud = computed(() => props.fileFormat === 'ply')

let renderer = null
let scene = null
let camera = null
let controls = null
let gridHelper = null
let pmremGenerator = null
let envRT = null
let currentAsset = null
let animFrameId = null
let resizeObserver = null
let isApplyingSync = false

const DEFAULT_CAM_POS = new THREE.Vector3(0.0, 0.35, 2.05)
const DEFAULT_TARGET = new THREE.Vector3(0.0, 0.0, 0.0)

function applyStageTheme() {
  if (!scene) return
  scene.background = new THREE.Color(darkStage.value ? 0x111827 : 0xe2e8f0)
  if (gridHelper) {
    scene.remove(gridHelper)
    gridHelper.geometry.dispose()
    if (Array.isArray(gridHelper.material)) gridHelper.material.forEach((m) => m.dispose())
    else gridHelper.material.dispose()
  }
  gridHelper = darkStage.value
    ? new THREE.GridHelper(3.2, 16, 0x334155, 0x1e293b)
    : new THREE.GridHelper(3.2, 16, 0x94a3b8, 0xcbd5e1)
  gridHelper.position.y = -0.68
  scene.add(gridHelper)
}

function initThree() {
  const el = containerRef.value
  if (!el) return

  scene = new THREE.Scene()

  const w = Math.max(el.clientWidth, 240)
  const h = Math.max(el.clientHeight, 240)

  camera = new THREE.PerspectiveCamera(42, w / h, 0.01, 50)
  camera.position.copy(DEFAULT_CAM_POS)

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setSize(w, h)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.15
  el.innerHTML = ''
  el.appendChild(renderer.domElement)

  // Soft neutral studio IBL environment so dark/black objects and PBR textures look crisp
  pmremGenerator = new THREE.PMREMGenerator(renderer)
  envRT = pmremGenerator.fromScene(new RoomEnvironment(), 0.04)
  scene.environment = envRT.texture

  // Even 360-degree studio light rig (front, back, top fill)
  const ambient = new THREE.AmbientLight(0xffffff, 0.65)
  scene.add(ambient)

  const hemi = new THREE.HemisphereLight(0xffffff, 0x94a3b8, 1.1)
  hemi.position.set(0, 4, 0)
  scene.add(hemi)

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.35)
  keyLight.position.set(2.8, 3.8, 3.2)
  scene.add(keyLight)

  const fillLight = new THREE.DirectionalLight(0xf1f5f9, 0.95)
  fillLight.position.set(-2.8, 2.0, -2.8)
  scene.add(fillLight)

  applyStageTheme()

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.minDistance = 0.55
  controls.maxDistance = 8.0
  controls.target.copy(DEFAULT_TARGET)
  controls.update()

  controls.addEventListener('change', () => {
    if (isApplyingSync || !props.syncEnabled) return
    emit('camera-move', {
      senderId: props.viewerId,
      pos: camera.position.toArray(),
      target: controls.target.toArray(),
    })
  })

  resizeObserver = new ResizeObserver(() => {
    if (!containerRef.value || !renderer || !camera) return
    const nw = Math.max(containerRef.value.clientWidth, 100)
    const nh = Math.max(containerRef.value.clientHeight, 100)
    camera.aspect = nw / nh
    camera.updateProjectionMatrix()
    renderer.setSize(nw, nh)
  })
  resizeObserver.observe(el)

  const tick = () => {
    animFrameId = requestAnimationFrame(tick)
    if (controls) {
      controls.autoRotate = autoRotate.value
      controls.autoRotateSpeed = 1.6
      controls.update()
    }
    if (renderer && scene && camera) {
      renderer.render(scene, camera)
    }
  }
  tick()
}

function disposeCurrentAsset() {
  if (!currentAsset || !scene) return
  scene.remove(currentAsset)
  currentAsset.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose()
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
      mats.forEach((m) => {
        if (m.map) m.map.dispose()
        m.dispose()
      })
    }
  })
  currentAsset = null
}

function normalizeAndAdd(object3d) {
  const box = new THREE.Box3().setFromObject(object3d)
  const center = new THREE.Vector3()
  const size = new THREE.Vector3()
  box.getCenter(center)
  box.getSize(size)
  const maxDim = Math.max(size.x, size.y, size.z, 1e-4)
  const scale = 1.28 / maxDim

  const wrapper = new THREE.Group()
  object3d.position.sub(center)
  wrapper.add(object3d)
  wrapper.scale.setScalar(scale)

  scene.add(wrapper)
  currentAsset = wrapper
  applyMaterialSettings()
}

function applyMaterialSettings() {
  if (!currentAsset) return
  currentAsset.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
      mats.forEach((m) => {
        m.wireframe = wireframe.value
      })
    }
    if (obj.isPoints && obj.material) {
      obj.material.size = pointSize.value
      obj.material.needsUpdate = true
    }
  })
}

async function loadModel() {
  if (!scene) return
  disposeCurrentAsset()
  loadError.value = ''
  if (!props.modelUrl) return

  loading.value = true
  try {
    const fmt = (props.fileFormat || 'glb').toLowerCase()
    if (fmt === 'ply') {
      const loader = new PLYLoader()
      loader.setRequestHeader({ 'ngrok-skip-browser-warning': 'true' })
      const geometry = await loader.loadAsync(props.modelUrl)
      geometry.computeVertexNormals()
      const hasColor = Boolean(geometry.getAttribute('color'))
      const mat = new THREE.PointsMaterial({
        size: pointSize.value,
        vertexColors: hasColor,
        color: hasColor ? 0xffffff : 0x93c5fd,
        sizeAttenuation: true,
      })
      const points = new THREE.Points(geometry, mat)
      normalizeAndAdd(points)
    } else if (fmt === 'obj') {
      const loader = new OBJLoader()
      loader.setRequestHeader({ 'ngrok-skip-browser-warning': 'true' })
      const obj = await loader.loadAsync(props.modelUrl)
      obj.traverse((child) => {
        if (child.isMesh) {
          const hasVC = Boolean(child.geometry?.getAttribute('color'))
          child.material = new THREE.MeshStandardMaterial({
            color: hasVC ? 0xffffff : 0xdbeafe,
            vertexColors: hasVC,
            roughness: 0.55,
            metalness: 0.05,
            side: THREE.DoubleSide,
          })
        }
      })
      normalizeAndAdd(obj)
    } else {
      const loader = new GLTFLoader()
      loader.setRequestHeader({ 'ngrok-skip-browser-warning': 'true' })
      const gltf = await loader.loadAsync(props.modelUrl)
      gltf.scene.traverse((child) => {
        if (child.isMesh) {
          const hasVC = Boolean(child.geometry?.getAttribute('color'))
          const hasMap = Boolean(child.material?.map)
          if (child.material) {
            child.material.side = THREE.DoubleSide
            if (hasMap) {
              child.material.map.colorSpace = THREE.SRGBColorSpace
              child.material.roughness = 0.62
              child.material.metalness = 0.05
            } else if (hasVC) {
              // Vertex-colored meshes (TripoSR / InstantMesh fallback) look much cleaner with matte studio shading
              child.material.vertexColors = true
              child.material.roughness = 0.78
              child.material.metalness = 0.02
            }
            child.material.needsUpdate = true
          }
        }
      })
      normalizeAndAdd(gltf.scene)
    }
  } catch (err) {
    loadError.value = `3B dosya yüklenemedi: ${err?.message || err}`
  } finally {
    loading.value = false
  }
}

function resetCamera() {
  if (!camera || !controls) return
  isApplyingSync = true
  camera.position.copy(DEFAULT_CAM_POS)
  controls.target.copy(DEFAULT_TARGET)
  controls.update()
  isApplyingSync = false
  if (props.syncEnabled) {
    emit('camera-move', {
      senderId: props.viewerId,
      pos: camera.position.toArray(),
      target: controls.target.toArray(),
    })
  }
}

watch(
  () => [props.modelUrl, props.fileFormat],
  () => {
    activeOverlay.value = '3d'
    loadModel()
  }
)

watch([wireframe, pointSize], () => applyMaterialSettings())
watch(darkStage, () => applyStageTheme())

watch(
  () => props.syncCamera,
  (val) => {
    if (!val || !props.syncEnabled || val.senderId === props.viewerId || !camera || !controls) return
    isApplyingSync = true
    camera.position.fromArray(val.pos)
    controls.target.fromArray(val.target)
    controls.update()
    isApplyingSync = false
  }
)

onMounted(() => {
  initThree()
  loadModel()
})

onBeforeUnmount(() => {
  if (animFrameId) cancelAnimationFrame(animFrameId)
  if (resizeObserver) resizeObserver.disconnect()
  disposeCurrentAsset()
  if (envRT) envRT.dispose()
  if (pmremGenerator) pmremGenerator.dispose()
  if (controls) controls.dispose()
  if (renderer) renderer.dispose()
})
</script>

<template>
  <div class="viewer-card card">
    <div class="viewer-header">
      <div>
        <div class="viewer-title">{{ title }}</div>
        <div v-if="subtitle" class="viewer-sub mono">{{ subtitle }}</div>
      </div>
      <div class="viewer-tabs">
        <button
          type="button"
          class="vtab"
          :class="{ active: activeOverlay === '3d' }"
          @click="activeOverlay = '3d'"
        >
          3B Model
        </button>
        <button
          v-if="depthMapUrl"
          type="button"
          class="vtab"
          :class="{ active: activeOverlay === 'depth' }"
          @click="activeOverlay = 'depth'"
        >
          Derinlik
        </button>
        <button
          v-if="multiviewGridUrl"
          type="button"
          class="vtab"
          :class="{ active: activeOverlay === 'multiview' }"
          @click="activeOverlay = 'multiview'"
        >
          6-Açı Grid
        </button>
      </div>
    </div>

    <div class="viewer-stage" :style="{ height: height + 'px' }">
      <div ref="containerRef" class="three-canvas" v-show="activeOverlay === '3d'"></div>

      <div v-if="activeOverlay === 'depth' && depthMapUrl" class="image-overlay">
        <img :src="depthMapUrl" alt="Derinlik Haritası" />
      </div>

      <div v-if="activeOverlay === 'multiview' && multiviewGridUrl" class="image-overlay">
        <img :src="multiviewGridUrl" alt="Zero123++ Çoklu Görünüm" />
      </div>

      <div v-if="loading && activeOverlay === '3d'" class="status-mask">
        <div class="spinner"></div>
        <span>3B model yükleniyor...</span>
      </div>

      <div v-else-if="loadError && activeOverlay === '3d'" class="status-mask error">
        <span>{{ loadError }}</span>
      </div>

      <div v-else-if="!modelUrl && activeOverlay === '3d'" class="status-mask">
        <span>Görüntülenecek 3B çıktı henüz yok</span>
      </div>
    </div>

    <div class="viewer-toolbar">
      <div class="toolbar-left">
        <label v-if="!isPointCloud" class="ctrl-check">
          <input type="checkbox" v-model="wireframe" />
          <span>Tel Kafes</span>
        </label>

        <label v-if="isPointCloud" class="ctrl-slider">
          <span>Nokta</span>
          <input type="range" min="0.004" max="0.028" step="0.001" v-model.number="pointSize" />
        </label>

        <label class="ctrl-check">
          <input type="checkbox" v-model="autoRotate" />
          <span>Döndür</span>
        </label>

        <button type="button" class="btn btn-sm" @click="darkStage = !darkStage">
          {{ darkStage ? 'Açık Zemin' : 'Koyu Zemin' }}
        </button>

        <button type="button" class="btn btn-sm" @click="resetCamera">Sıfırla</button>
      </div>

      <div class="toolbar-right">
        <a
          v-for="dl in downloadLinks"
          :key="dl.url"
          :href="dl.url"
          download
          target="_blank"
          rel="noopener"
          class="btn btn-sm"
        >
          {{ dl.label }}
        </a>
      </div>
    </div>
  </div>
</template>

<style scoped>
.viewer-card {
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.viewer-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
  background: var(--bg-card);
}

.viewer-title {
  font-weight: 600;
  font-size: 13.5px;
  color: var(--ink);
}

.viewer-sub {
  font-size: 11.5px;
  color: var(--ink-muted);
}

.viewer-tabs {
  display: inline-flex;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px;
}

.vtab {
  border: none;
  background: transparent;
  color: var(--ink-secondary);
  font-size: 12px;
  font-weight: 500;
  padding: 4px 9px;
  border-radius: 4px;
  cursor: pointer;
}

.vtab.active {
  background: #ffffff;
  color: var(--ink);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}

.viewer-stage {
  position: relative;
  width: 100%;
  background: var(--bg-viewport);
  overflow: hidden;
}

.three-canvas {
  width: 100%;
  height: 100%;
}

.image-overlay {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #0f172a;
  padding: 10px;
}

.image-overlay img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
  border-radius: 4px;
}

.status-mask {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  background: rgba(17, 24, 39, 0.78);
  color: #e2e8f0;
  font-size: 13px;
  padding: 16px;
  text-align: center;
}

.status-mask.error {
  color: #fecaca;
}

.spinner {
  width: 24px;
  height: 24px;
  border: 2.5px solid #334155;
  border-top-color: #60a5fa;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.viewer-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  border-top: 1px solid var(--border);
  background: var(--bg-subtle);
}

.toolbar-left,
.toolbar-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.ctrl-check,
.ctrl-slider {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12.5px;
  color: var(--ink-secondary);
  cursor: pointer;
}

.ctrl-slider input[type='range'] {
  width: 72px;
}
</style>
