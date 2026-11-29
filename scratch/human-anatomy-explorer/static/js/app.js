import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ---------------------------------------------------------------------------
// Procedural Biological Micro-Textures for Realistic Tissue Shading
// ---------------------------------------------------------------------------
function createBioBumpTexture(kind) {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      let v = 128;
      if (kind === 'muscle') {
        // Striated myofibril bundles along V + sarcomere cross-striations
        const fiber = Math.sin(x * 0.45) * 34 + Math.sin(x * 1.1 + y * 0.05) * 14;
        const zBand = Math.sin(y * 0.95) * 10;
        v = 128 + fiber + zBand;
      } else if (kind === 'bone') {
        // Longitudinal Haversian canal osteon grain
        const grain = Math.sin(x * 0.35 + Math.sin(y * 0.1) * 2) * 18 + ((Math.sin(x * 7.3 + y * 3.1) * 43758.5) % 1) * 16;
        v = 128 + grain;
      } else if (kind === 'brain') {
        // Gyral cortical folds
        const gyri = Math.sin(x * 0.16 + Math.cos(y * 0.14) * 2.2) * 48 + Math.cos(y * 0.18 + Math.sin(x * 0.11) * 2.0) * 32;
        v = 128 + gyri;
      } else if (kind === 'lung') {
        // Secondary pulmonary lobule polygonal pattern
        const cell = Math.sin(x * 0.28) * Math.sin(y * 0.28) * 38 + Math.cos((x + y) * 0.22) * 16;
        v = 128 + cell;
      } else if (kind === 'nerve') {
        // Fascicular myelin banding
        v = 128 + Math.sin(y * 0.6) * 26 + Math.sin(x * 0.5) * 18;
      } else {
        // Smooth moist visceral tissue micro-pores
        v = 128 + Math.sin(x * 0.25) * Math.cos(y * 0.25) * 18 + Math.sin((x - y) * 0.4) * 10;
      }
      const cl = Math.max(0, Math.min(255, Math.round(v)));
      d[idx] = cl;
      d[idx + 1] = cl;
      d[idx + 2] = cl;
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(kind === 'brain' ? 2 : 4, kind === 'brain' ? 2 : 4);
  return tex;
}

const BIO_BUMPS = {
  muscle: createBioBumpTexture('muscle'),
  bone: createBioBumpTexture('bone'),
  brain: createBioBumpTexture('brain'),
  lung: createBioBumpTexture('lung'),
  nerve: createBioBumpTexture('nerve'),
  organ: createBioBumpTexture('organ'),
};

function buildPhysicalMaterial(srcMat, sysId, structId) {
  if (sysId === 'integumentary') {
    return new THREE.MeshPhysicalMaterial({
      color: srcMat.color.clone(),
      roughness: 0.25,
      metalness: 0.05,
      clearcoat: 0.4,
      clearcoatRoughness: 0.25,
      transparent: true,
      opacity: state.bodyShellOpacity,
      depthWrite: false,
    });
  }

  let bumpMap = BIO_BUMPS.organ;
  let bumpScale = 0.0025;
  let clearcoat = 0.42;
  let clearcoatRoughness = 0.28;
  let sheen = 0.15;

  if (sysId === 'skeletal') {
    bumpMap = BIO_BUMPS.bone;
    bumpScale = 0.003;
    clearcoat = 0.15;
    clearcoatRoughness = 0.55;
  } else if (sysId === 'muscular') {
    bumpMap = BIO_BUMPS.muscle;
    bumpScale = 0.0045;
    clearcoat = 0.28;
    clearcoatRoughness = 0.38;
    sheen = 0.35;
  } else if (sysId === 'nervous') {
    bumpMap = structId === 'brain' || structId === 'cerebellum' ? BIO_BUMPS.brain : BIO_BUMPS.nerve;
    bumpScale = structId === 'brain' ? 0.006 : 0.003;
    clearcoat = 0.55;
  } else if (sysId === 'respiratory' && structId === 'lungs') {
    bumpMap = BIO_BUMPS.lung;
    bumpScale = 0.004;
    clearcoat = 0.35;
  } else if (sysId === 'cardiovascular' || sysId === 'digestive' || sysId === 'urinary' || sysId === 'reproductive' || sysId === 'lymphatic_sensory') {
    clearcoat = 0.65;
    clearcoatRoughness = 0.22;
  }

  return new THREE.MeshPhysicalMaterial({
    color: srcMat.color.clone(),
    emissive: srcMat.emissive ? srcMat.emissive.clone() : new THREE.Color(0x000000),
    roughness: srcMat.roughness ?? 0.4,
    metalness: srcMat.metalness ?? 0.04,
    bumpMap,
    bumpScale,
    clearcoat,
    clearcoatRoughness,
    sheen,
    sheenColor: new THREE.Color(0x88ccff),
  });
}

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  systems: [],
  structures: {},
  systemGroups: {},
  structureMeshes: {},
  structureMeta: {},
  systemVisible: {},
  systemOpacity: {},
  structureHidden: new Set(),
  selectedId: null,
  hoveredId: null,
  isolatedId: null,
  reproMode: 'female',
  bodyShellVisible: true,
  bodyShellOpacity: 0.18,
  xrayMode: false,
  labelsEnabled: false,
  vitalPulse: true,
  peelDepth: 0,
  explodeAmount: 0,
  sliceEnabled: false,
  sliceAxis: 'y',
  sliceFlip: false,
  slicePercent: 55,
  quiz: {
    active: false,
    questions: [],
    index: 0,
    score: 0,
    streak: 0,
    answered: {}, // index -> { chosen, correct }
    totalBankSize: 500,
  },
};

// ---------------------------------------------------------------------------
// DOM References
// ---------------------------------------------------------------------------
const canvas = document.getElementById('anatomy-canvas');
const labelsOverlay = document.getElementById('labels-overlay');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const loadingBarFill = document.getElementById('loading-bar-fill');
const hoverTooltip = document.getElementById('hover-tooltip');
const tooltipSystem = document.getElementById('tooltip-system');
const tooltipName = document.getElementById('tooltip-name');
const tooltipLatin = document.getElementById('tooltip-latin');
const searchInput = document.getElementById('anatomy-search');
const searchResults = document.getElementById('search-results');

// ---------------------------------------------------------------------------
// Three.js Scene, Renderer, Camera & Studio Lighting
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.18;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.localClippingEnabled = true;

const scene = new THREE.Scene();

const pmremGenerator = new THREE.PMREMGenerator(renderer);
const roomEnv = new RoomEnvironment();
scene.environment = pmremGenerator.fromScene(roomEnv, 0.04).texture;
scene.environmentIntensity = 0.62;
roomEnv.dispose();
pmremGenerator.dispose();

const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.05, 30);
const DEFAULT_CAM_POS = new THREE.Vector3(0.0, 1.08, 2.75);
const DEFAULT_TARGET = new THREE.Vector3(0.0, 0.97, 0.0);
camera.position.copy(DEFAULT_CAM_POS);

const controls = new OrbitControls(camera, canvas);
controls.target.copy(DEFAULT_TARGET);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 0.06;
controls.maxDistance = 5.5;
controls.maxPolarAngle = Math.PI * 0.96;
controls.minPolarAngle = Math.PI * 0.04;

// Studio Medical Lighting
scene.add(new THREE.HemisphereLight(0xb2e3ff, 0x061022, 0.7));

const keyLight = new THREE.DirectionalLight(0xfff7ee, 1.9);
keyLight.position.set(2.2, 3.8, 3.0);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.camera.near = 0.5;
keyLight.shadow.camera.far = 10;
keyLight.shadow.camera.left = -1.2;
keyLight.shadow.camera.right = 1.2;
keyLight.shadow.camera.top = 2.2;
keyLight.shadow.camera.bottom = -0.2;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.95);
fillLight.position.set(-2.8, 1.8, 1.4);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0x00d4ff, 1.25);
rimLight.position.set(0.0, 2.4, -3.2);
scene.add(rimLight);

// Calibrated Laboratory Floor Pedestal
const stageGroup = new THREE.Group();
const polarGrid = new THREE.PolarGridHelper(1.25, 12, 6, 64, 0x0ea5e9, 0x0c2444);
polarGrid.position.y = 0.001;
polarGrid.material.transparent = true;
polarGrid.material.opacity = 0.28;
stageGroup.add(polarGrid);

const ringGeo = new THREE.RingGeometry(0.46, 0.475, 64);
ringGeo.rotateX(-Math.PI / 2);
const innerRing = new THREE.Mesh(
  ringGeo,
  new THREE.MeshBasicMaterial({ color: 0x00d4ff, transparent: true, opacity: 0.4, side: THREE.DoubleSide })
);
innerRing.position.y = 0.002;
stageGroup.add(innerRing);

const shadowFloor = new THREE.Mesh(
  new THREE.CircleGeometry(1.3, 48).rotateX(-Math.PI / 2),
  new THREE.ShadowMaterial({ opacity: 0.35 })
);
shadowFloor.receiveShadow = true;
stageGroup.add(shadowFloor);
scene.add(stageGroup);

const anatomyRoot = new THREE.Group();
scene.add(anatomyRoot);

// Cross-section clipping plane
const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1.0);
const sliceIndicator = new THREE.Mesh(
  new THREE.PlaneGeometry(0.95, 0.95),
  new THREE.MeshBasicMaterial({ color: 0x00d4ff, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false })
);
sliceIndicator.add(
  new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.PlaneGeometry(0.95, 0.95)),
    new THREE.LineBasicMaterial({ color: 0x00d4ff, transparent: true, opacity: 0.65 })
  )
);
sliceIndicator.visible = false;
scene.add(sliceIndicator);

// Smooth Camera Tweening
const camAnim = {
  active: false,
  startPos: new THREE.Vector3(),
  endPos: new THREE.Vector3(),
  startTarget: new THREE.Vector3(),
  endTarget: new THREE.Vector3(),
  progress: 0,
  duration: 0.65,
};

function animateCameraTo(targetPos, targetLookAt, duration = 0.65) {
  camAnim.startPos.copy(camera.position);
  camAnim.endPos.copy(targetPos);
  camAnim.startTarget.copy(controls.target);
  camAnim.endTarget.copy(targetLookAt);
  camAnim.progress = 0;
  camAnim.duration = duration;
  camAnim.active = true;
}

// ---------------------------------------------------------------------------
// Bootstrap: Fetch Anatomy DB + Load All 11 GLB Models
// ---------------------------------------------------------------------------
const gltfLoader = new GLTFLoader();

async function init() {
  try {
    loadingStatus.textContent = 'Fetching 98-structure medical knowledge base...';
    const resp = await fetch('/api/anatomy');
    const data = await resp.json();
    state.systems = data.systems;
    state.structures = data.structures;

    // Populate quiz system dropdown
    const sysFilter = document.getElementById('quiz-system-filter');
    state.systems.forEach((s) => {
      const opt = document.createElement('option');
      opt.value = s.id;
      opt.textContent = `${s.code}. ${s.name}`;
      sysFilter.appendChild(opt);
    });

    const modelJobs = [
      { id: 'integumentary', url: '/assets/models/body_shell.glb', defaultVisible: true, layerOrder: 0, explodeVector: [0, 0, 0] },
      ...state.systems,
    ];

    let loaded = 0;
    for (const sys of modelJobs) {
      loadingStatus.textContent = `Loading 3D ${sys.name || 'Body Contour'} (${loaded + 1}/${modelJobs.length})...`;
      await loadSystemGLB(sys);
      loaded += 1;
      loadingBarFill.style.width = `${Math.round((loaded / modelJobs.length) * 100)}%`;
    }

    buildSystemsUI();
    applyReproductiveMode();
    refreshAllVisuals();
    bindUIEvents();

    loadingOverlay.style.opacity = '0';
    setTimeout(() => loadingOverlay.classList.add('hidden'), 380);
  } catch (err) {
    loadingStatus.textContent = `Error initializing 3D lab: ${err.message}`;
    console.error(err);
  }
}

function loadSystemGLB(sys) {
  return new Promise((resolve, reject) => {
    const glbUrl = sys.glbUrl || sys.url;
    gltfLoader.load(
      glbUrl,
      (gltf) => {
        const group = new THREE.Group();
        group.name = `system_${sys.id}`;
        group.userData = {
          systemId: sys.id,
          layerOrder: sys.layerOrder ?? 3,
          explodeVector: new THREE.Vector3(...(sys.explodeVector || [0, 0, 0])),
        };

        state.systemVisible[sys.id] = sys.defaultVisible !== undefined ? sys.defaultVisible : true;
        state.systemOpacity[sys.id] = sys.id === 'integumentary' ? state.bodyShellOpacity : 1.0;

        gltf.scene.traverse((obj) => {
          if (!obj.isMesh) return;
          const structId = obj.name;
          obj.castShadow = sys.id !== 'integumentary';
          obj.receiveShadow = true;

          const physMat = buildPhysicalMaterial(obj.material, sys.id, structId);
          obj.material = physMat;

          obj.geometry.computeBoundingBox();
          const centerLocal = new THREE.Vector3();
          obj.geometry.boundingBox.getCenter(centerLocal);

          obj.userData = { structureId: structId, systemId: sys.id };
          state.structureMeshes[structId] = obj;
          state.structureMeta[structId] = {
            originalMat: physMat.clone(),
            centerLocal,
            systemId: sys.id,
          };
        });

        while (gltf.scene.children.length > 0) {
          group.add(gltf.scene.children[0]);
        }
        anatomyRoot.add(group);
        state.systemGroups[sys.id] = group;
        resolve();
      },
      undefined,
      (err) => reject(err)
    );
  });
}

// ---------------------------------------------------------------------------
// Visibility, Layer Peeling, X-Ray & Highlighting
// ---------------------------------------------------------------------------
function isSystemPeelVisible(sysId, layerOrder) {
  if (state.peelDepth === 0) return true;
  if (sysId === 'integumentary') return state.peelDepth < 1;
  return layerOrder >= state.peelDepth;
}

function applyReproductiveMode() {
  const maleIds = ['male_reproductive', 'prostate_gland'];
  const femaleIds = ['female_reproductive', 'ovaries_tubes'];
  if (state.reproMode === 'female') {
    maleIds.forEach((id) => state.structureHidden.add(id));
    femaleIds.forEach((id) => state.structureHidden.delete(id));
  } else if (state.reproMode === 'male') {
    femaleIds.forEach((id) => state.structureHidden.add(id));
    maleIds.forEach((id) => state.structureHidden.delete(id));
  } else {
    [...maleIds, ...femaleIds].forEach((id) => state.structureHidden.delete(id));
  }
}

function refreshAllVisuals() {
  let activeSysCount = 0;
  const selMeta = state.selectedId ? state.structureMeta[state.selectedId] : null;
  const selSysId = selMeta ? selMeta.systemId : null;
  const selLayer = selSysId ? (state.systemGroups[selSysId]?.userData.layerOrder ?? 1) : 0;
  const autoReveal = Boolean(state.selectedId && !state.xrayMode && !state.isolatedId && selSysId && selSysId !== 'integumentary');

  for (const [sysId, group] of Object.entries(state.systemGroups)) {
    const layerOrder = group.userData.layerOrder ?? 3;
    const baseVisible = sysId === 'integumentary' ? state.bodyShellVisible : !!state.systemVisible[sysId];
    const peelOk = isSystemPeelVisible(sysId, layerOrder);
    const shouldShowSystem = state.isolatedId
      ? state.structureMeta[state.isolatedId]?.systemId === sysId
      : baseVisible && peelOk;

    group.visible = shouldShowSystem;
    if (shouldShowSystem && sysId !== 'integumentary') activeSysCount += 1;

    group.traverse((obj) => {
      if (!obj.isMesh) return;
      const sid = obj.userData.structureId;
      const meta = state.structureMeta[sid];
      if (!meta) return;

      obj.visible = state.isolatedId ? sid === state.isolatedId : !state.structureHidden.has(sid);
      obj.renderOrder = 0;

      const orig = meta.originalMat;
      const mat = obj.material;
      mat.color.copy(orig.color);
      mat.emissive.copy(orig.emissive);
      mat.roughness = orig.roughness;
      mat.metalness = orig.metalness;

      if (sysId === 'integumentary') {
        mat.transparent = true;
        const baseShellOp = state.xrayMode ? Math.min(state.bodyShellOpacity, 0.08) : state.bodyShellOpacity;
        mat.opacity = autoReveal ? Math.min(baseShellOp, 0.08) : baseShellOp;
        mat.depthWrite = false;
      } else {
        const sysOp = state.systemOpacity[sysId] ?? 1.0;
        const isSelected = sid === state.selectedId;
        const isHovered = sid === state.hoveredId;

        if (state.xrayMode && !isSelected) {
          mat.color.setHex(0x1689c8);
          mat.emissive.setHex(0x004e7a);
          mat.transparent = true;
          mat.opacity = 0.16;
          mat.depthWrite = false;
        } else if (autoReveal && !isSelected) {
          // Ghost outer occluding systems (and peer/deep systems when viewing internal organs)
          let targetOp = sysOp;
          if (layerOrder < selLayer) {
            targetOp = Math.min(sysOp, 0.11);
          } else if (selLayer >= 3 && sysId !== selSysId) {
            targetOp = Math.min(sysOp, 0.24);
          } else if (selLayer >= 3 && sysId === selSysId) {
            targetOp = Math.min(sysOp, 0.48);
          }
          mat.transparent = targetOp < 0.99;
          mat.opacity = targetOp;
          mat.depthWrite = targetOp >= 0.99;
        } else {
          mat.transparent = sysOp < 0.99;
          mat.opacity = sysOp;
          mat.depthWrite = sysOp >= 0.99;
        }

        if (isSelected) {
          mat.emissive.setHex(0x0099cc);
          mat.transparent = false;
          mat.opacity = 1.0;
          mat.depthWrite = true;
          obj.renderOrder = 10;
        } else if (isHovered) {
          mat.emissive.offsetHSL(0, 0, 0.12);
          mat.emissive.add(new THREE.Color(0x004466));
        }
      }
      mat.needsUpdate = true;
    });
  }

  document.getElementById('visible-count').textContent = `${activeSysCount} / ${state.systems.length} active`;
  document.querySelectorAll('.eye-btn[data-sys]').forEach((btn) => {
    btn.classList.toggle('off', !state.systemVisible[btn.dataset.sys]);
  });
  document.querySelectorAll('.struct-item').forEach((el) => {
    const sid = el.dataset.id;
    el.classList.toggle('selected', sid === state.selectedId);
    el.classList.toggle('hidden-part', state.structureHidden.has(sid));
  });
}

// ---------------------------------------------------------------------------
// Selection, Hover & Detailed Medical Inspector
// ---------------------------------------------------------------------------
function selectStructure(structureId, focusCamera = false) {
  if (!structureId || !state.structures[structureId]) return;
  state.selectedId = structureId;
  const info = state.structures[structureId];

  if (info.systemId !== 'integumentary') {
    state.systemVisible[info.systemId] = true;
    if ((structureId === 'male_reproductive' || structureId === 'prostate_gland') && state.reproMode === 'female') {
      state.reproMode = 'male';
      applyReproductiveMode();
      updateReproButtons();
    } else if ((structureId === 'female_reproductive' || structureId === 'ovaries_tubes') && state.reproMode === 'male') {
      state.reproMode = 'female';
      applyReproductiveMode();
      updateReproButtons();
    }
    state.structureHidden.delete(structureId);

    const targetLayer = state.systemGroups[info.systemId]?.userData.layerOrder ?? 1;
    if (state.peelDepth > targetLayer) {
      state.peelDepth = targetLayer;
      const peelSlider = document.getElementById('slider-peel');
      const peelLabel = document.getElementById('peel-depth-label');
      const peelNames = ['All Depths', 'No Skin Shell', 'No Muscles', 'Viscera Exposed', 'Vessels & Renal', 'Deep Neuro Core'];
      if (peelSlider) peelSlider.value = String(targetLayer);
      if (peelLabel) peelLabel.textContent = peelNames[targetLayer] || 'All Depths';
    }
  } else {
    state.bodyShellVisible = true;
    document.getElementById('btn-body-shell').classList.add('active');
  }

  if (state.isolatedId && state.isolatedId !== structureId) {
    state.isolatedId = null;
  }

  refreshAllVisuals();
  renderInspector(info);

  if (state.quiz.active && !state.quiz.answered[state.quiz.index]) {
    handleQuizAnswer(structureId);
  }

  if (focusCamera) {
    focusOnStructure(structureId);
  }
}

function focusOnStructure(structureId) {
  const info = state.structures[structureId];
  const mesh = state.structureMeshes[structureId];
  if (!info || !mesh) return;

  const target = info.cameraTarget
    ? new THREE.Vector3(...info.cameraTarget)
    : mesh.getWorldPosition(new THREE.Vector3());

  const sysGroup = state.systemGroups[info.systemId];
  if (sysGroup) target.add(sysGroup.position);

  const offset = info.cameraOffset
    ? new THREE.Vector3(...info.cameraOffset)
    : new THREE.Vector3(0.2, 0.08, 0.48);

  animateCameraTo(target.clone().add(offset), target, 0.65);
}

function renderInspector(info) {
  const sys = state.systems.find((s) => s.id === info.systemId);
  document.getElementById('insp-empty').classList.add('hidden');
  document.getElementById('insp-body').classList.remove('hidden');

  document.getElementById('right-panel').classList.remove('collapsed');
  document.getElementById('btn-expand-right').classList.add('hidden');

  document.getElementById('insp-system-badge').textContent = sys ? sys.name : 'SURFACE ANATOMY';
  document.getElementById('insp-title').textContent = info.name;
  document.getElementById('insp-latin').textContent = info.latinName;
  document.getElementById('insp-region').textContent = info.region;
  document.getElementById('insp-depth').textContent = `Layer ${info.layerDepth}/5`;
  document.getElementById('insp-metrics').textContent = info.metrics || '—';
  document.getElementById('insp-desc').textContent = info.description;
  document.getElementById('insp-function').textContent = info.function;

  const funcList = document.getElementById('insp-detailed-functions');
  funcList.innerHTML = '';
  (info.detailedFunctions || []).forEach((fnText) => {
    const li = document.createElement('li');
    li.textContent = fnText;
    funcList.appendChild(li);
  });

  document.getElementById('insp-location').textContent = info.location;
  document.getElementById('insp-relations').textContent = info.relations ? `Relations: ${info.relations}` : '';
  document.getElementById('insp-micro').textContent = info.microAnatomy || '—';
  document.getElementById('insp-blood').textContent = info.bloodSupply;
  document.getElementById('insp-nerve').textContent = info.innervation;
  document.getElementById('insp-clinical').textContent = info.clinicalNote;

  document.getElementById('btn-isolate-part').textContent = state.isolatedId === info.id ? 'Un-isolate' : 'Isolate';

  const relContainer = document.getElementById('insp-related');
  relContainer.innerHTML = '';
  if (sys) {
    sys.structures
      .filter((id) => id !== info.id)
      .forEach((relId) => {
        const relInfo = state.structures[relId];
        if (!relInfo) return;
        const btn = document.createElement('button');
        btn.className = 'quick-chip';
        btn.textContent = relInfo.name.split(' (')[0];
        btn.onclick = () => selectStructure(relId, true);
        relContainer.appendChild(btn);
      });
  }
}

// ---------------------------------------------------------------------------
// Left Panel Builders (All 10 Systems & 97 Internal Structures)
// ---------------------------------------------------------------------------
const EYE_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>`;

function buildSystemsUI() {
  const list = document.getElementById('systems-list');
  list.innerHTML = '';

  state.systems.forEach((sys, idx) => {
    const card = document.createElement('div');
    card.className = `system-card${idx === 0 || sys.id === 'nervous' ? ' expanded' : ''}`;
    card.dataset.sys = sys.id;

    const row = document.createElement('div');
    row.className = 'system-row';
    row.innerHTML = `
      <span class="sys-dot" style="color: ${sys.color}; background: ${sys.color};"></span>
      <div class="sys-title-wrap">
        <div class="sys-name">${sys.code}. ${sys.name}</div>
        <div class="sys-meta">${sys.structures.length} structures · Layer ${sys.layerOrder}</div>
      </div>
      <button class="eye-btn" data-sys="${sys.id}" title="Toggle ${sys.name}">${EYE_SVG}</button>
    `;

    row.addEventListener('click', (e) => {
      if (e.target.closest('.eye-btn')) return;
      card.classList.toggle('expanded');
    });

    row.querySelector('.eye-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      state.isolatedId = null;
      state.systemVisible[sys.id] = !state.systemVisible[sys.id];
      refreshAllVisuals();
    });

    const drawer = document.createElement('div');
    drawer.className = 'system-drawer';

    const opRow = document.createElement('div');
    opRow.className = 'sys-opacity-row';
    opRow.innerHTML = `<span>Opacity</span><input type="range" min="10" max="100" value="100" class="lab-slider" /><span class="op-val">100%</span>`;
    const opSlider = opRow.querySelector('input');
    const opVal = opRow.querySelector('.op-val');
    opSlider.addEventListener('input', () => {
      state.systemOpacity[sys.id] = Number(opSlider.value) / 100;
      opVal.textContent = `${opSlider.value}%`;
      refreshAllVisuals();
    });
    drawer.appendChild(opRow);

    if (sys.id === 'reproductive') {
      const switcher = document.createElement('div');
      switcher.className = 'repro-switcher';
      ['female', 'male', 'both'].forEach((mode) => {
        const b = document.createElement('button');
        b.className = `repro-btn${state.reproMode === mode ? ' active' : ''}`;
        b.dataset.repro = mode;
        b.textContent = mode[0].toUpperCase() + mode.slice(1);
        b.onclick = () => {
          state.reproMode = mode;
          state.systemVisible.reproductive = true;
          applyReproductiveMode();
          updateReproButtons();
          refreshAllVisuals();
        };
        switcher.appendChild(b);
      });
      drawer.appendChild(switcher);
    }

    sys.structures.forEach((sid) => {
      const sInfo = state.structures[sid];
      if (!sInfo) return;
      const item = document.createElement('div');
      item.className = 'struct-item';
      item.dataset.id = sid;
      item.innerHTML = `
        <span>${sInfo.name.split(' (')[0]}</span>
        <button class="mini-eye" title="Hide/Show Structure" style="background:none;border:none;color:inherit;cursor:pointer;font-size:12px;">◉</button>
      `;
      item.addEventListener('click', (e) => {
        if (e.target.closest('.mini-eye')) {
          e.stopPropagation();
          if (state.structureHidden.has(sid)) state.structureHidden.delete(sid);
          else state.structureHidden.add(sid);
          refreshAllVisuals();
          return;
        }
        selectStructure(sid, true);
      });
      drawer.appendChild(item);
    });

    card.appendChild(row);
    card.appendChild(drawer);
    list.appendChild(card);
  });
}

function updateReproButtons() {
  document.querySelectorAll('.repro-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.repro === state.reproMode);
  });
}

// ---------------------------------------------------------------------------
// Raycasting (3D Picking & Hover Labels)
// ---------------------------------------------------------------------------
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let pointerDownPos = { x: 0, y: 0 };

function getHitStructure(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);

  const candidates = [];
  for (const mesh of Object.values(state.structureMeshes)) {
    const group = state.systemGroups[mesh.userData.systemId];
    if (!group || !group.visible || !mesh.visible) continue;
    candidates.push(mesh);
  }
  const hits = raycaster.intersectObjects(candidates, false);
  if (hits.length === 0) return null;

  for (const hit of hits) {
    if (hit.object.userData.structureId !== 'body_shell') {
      return hit.object.userData.structureId;
    }
  }
  return state.bodyShellOpacity > 0.35 ? hits[0].object.userData.structureId : null;
}

canvas.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

canvas.addEventListener('pointerup', (e) => {
  if (Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y) > 5) return;
  const hitId = getHitStructure(e.clientX, e.clientY);
  if (hitId) {
    selectStructure(hitId, false);
  } else if (state.selectedId && !state.isolatedId) {
    state.selectedId = null;
    refreshAllVisuals();
  }
});

canvas.addEventListener('pointermove', (e) => {
  const hitId = getHitStructure(e.clientX, e.clientY);
  if (hitId !== state.hoveredId) {
    state.hoveredId = hitId;
    refreshAllVisuals();
  }
  if (hitId && state.structures[hitId]) {
    const info = state.structures[hitId];
    const sys = state.systems.find((s) => s.id === info.systemId);
    tooltipSystem.textContent = sys ? sys.shortName : 'Surface';
    tooltipName.textContent = info.name;
    tooltipLatin.textContent = info.latinName;
    hoverTooltip.style.left = `${Math.min(window.innerWidth - 255, e.clientX + 16)}px`;
    hoverTooltip.style.top = `${Math.min(window.innerHeight - 90, e.clientY + 14)}px`;
    hoverTooltip.classList.remove('hidden');
    canvas.style.cursor = 'pointer';
  } else {
    hoverTooltip.classList.add('hidden');
    canvas.style.cursor = 'grab';
  }
});

canvas.addEventListener('pointerleave', () => hoverTooltip.classList.add('hidden'));

// ---------------------------------------------------------------------------
// 3D Floating Callout Pin Labels
// ---------------------------------------------------------------------------
const labelPool = {};

function update3DLabels() {
  if (!state.labelsEnabled) {
    labelsOverlay.innerHTML = '';
    return;
  }

  const w = window.innerWidth;
  const h = window.innerHeight;
  const camDist = camera.position.distanceTo(controls.target);
  const activeIds = new Set();

  for (const [sid, mesh] of Object.entries(state.structureMeshes)) {
    if (sid === 'body_shell') continue;
    const group = state.systemGroups[mesh.userData.systemId];
    if (!group || !group.visible || !mesh.visible) continue;

    const info = state.structures[sid];
    if (!info) continue;
    if (camDist > 1.75 && sid !== state.selectedId && !['skull', 'brain', 'heart', 'lungs', 'liver', 'stomach', 'kidneys', 'spleen', 'pelvis', 'femur', 'quadriceps', 'sciatic_nerve'].includes(sid)) {
      continue;
    }

    const worldPos = state.structureMeta[sid].centerLocal.clone().add(group.position);
    const proj = worldPos.project(camera);
    if (proj.z > 1) continue;

    const x = (proj.x * 0.5 + 0.5) * w;
    const y = (-proj.y * 0.5 + 0.5) * h;
    if (x < 40 || x > w - 40 || y < 70 || y > h - 80) continue;

    activeIds.add(sid);
    let el = labelPool[sid];
    if (!el) {
      el = document.createElement('button');
      el.className = 'pin-label';
      el.textContent = info.name.split(' (')[0];
      el.onclick = () => selectStructure(sid, true);
      labelPool[sid] = el;
    }
    if (!el.parentNode) labelsOverlay.appendChild(el);
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    el.classList.toggle('selected', sid === state.selectedId);
  }

  for (const [sid, el] of Object.entries(labelPool)) {
    if (!activeIds.has(sid) && el.parentNode) {
      el.parentNode.removeChild(el);
    }
  }
}

// ---------------------------------------------------------------------------
// Cross-Section Clipping Plane Slicer
// ---------------------------------------------------------------------------
function updateClippingPlane() {
  if (!state.sliceEnabled) {
    renderer.clippingPlanes = [];
    sliceIndicator.visible = false;
    return;
  }

  const t = state.slicePercent / 100;
  const sign = state.sliceFlip ? 1 : -1;
  sliceIndicator.visible = true;

  if (state.sliceAxis === 'y') {
    const yVal = 0.05 + t * 1.72;
    clipPlane.normal.set(0, sign, 0);
    clipPlane.constant = sign > 0 ? -yVal : yVal;
    sliceIndicator.rotation.set(-Math.PI / 2, 0, 0);
    sliceIndicator.position.set(0, yVal, 0);
  } else if (state.sliceAxis === 'x') {
    const xVal = -0.34 + t * 0.68;
    clipPlane.normal.set(sign, 0, 0);
    clipPlane.constant = sign > 0 ? -xVal : xVal;
    sliceIndicator.rotation.set(0, Math.PI / 2, 0);
    sliceIndicator.position.set(xVal, 0.92, 0);
  } else {
    const zVal = -0.22 + t * 0.44;
    clipPlane.normal.set(0, 0, sign);
    clipPlane.constant = sign > 0 ? -zVal : zVal;
    sliceIndicator.rotation.set(0, 0, 0);
    sliceIndicator.position.set(0, 0.92, zVal);
  }
  renderer.clippingPlanes = [clipPlane];
}

// ---------------------------------------------------------------------------
// 500-Question Interactive Medical Lab Quiz Engine
// ---------------------------------------------------------------------------
const OPTION_LABELS = ['A', 'B', 'C', 'D'];

async function loadQuizSet() {
  const sys = document.getElementById('quiz-system-filter').value;
  const diff = document.getElementById('quiz-diff-filter').value;
  const count = Number(document.getElementById('quiz-count-select').value);
  const mode = count === 500 && sys === 'all' && diff === 'all' ? 'sequential' : 'random';

  // Show loading state
  document.getElementById('quiz-prompt').innerHTML = '<div class="quiz-loading"><div class="quiz-spinner"></div> Loading questions…</div>';
  document.getElementById('quiz-options').innerHTML = '';
  document.getElementById('quiz-feedback').classList.add('hidden');

  try {
    const res = await fetch(`/api/quiz?count=${count}&system=${encodeURIComponent(sys)}&difficulty=${encodeURIComponent(diff)}&mode=${mode}`);
    const data = await res.json();
    state.quiz = {
      active: true,
      questions: data.questions,
      index: 0,
      score: 0,
      streak: 0,
      answered: {},
      totalBankSize: data.totalBankSize || 500,
    };
    document.getElementById('quiz-jump-input').max = String(Math.max(1, data.questions.length));
    renderQuizQuestion();
  } catch (err) {
    document.getElementById('quiz-prompt').textContent = '⚠ Failed to load questions. Check the backend server.';
  }
}

async function openQuizModal() {
  document.getElementById('quiz-modal').classList.remove('hidden');
  if (state.quiz.questions.length === 0) {
    await loadQuizSet();
  } else {
    state.quiz.active = true;
    renderQuizQuestion();
  }
}

function renderQuizQuestion() {
  const qs = state.quiz.questions;
  const q = qs[state.quiz.index];
  if (!q) {
    document.getElementById('quiz-prompt').textContent = 'No questions match the current filters. Try "All Systems" or "All Levels".';
    document.getElementById('quiz-options').innerHTML = '';
    document.getElementById('quiz-progress-bar').style.width = '0%';
    return;
  }

  if (q.systemId) {
    state.systemVisible[q.systemId] = true;
    state.isolatedId = null;
    state.structureHidden.delete(q.targetId);
    refreshAllVisuals();
  }

  // Count answered questions
  const answeredCount = Object.keys(state.quiz.answered).length;
  const pct = qs.length > 0 ? Math.round((answeredCount / qs.length) * 100) : 0;
  const correctCount = Object.values(state.quiz.answered).filter(a => a.correct).length;

  // Update header
  document.getElementById('quiz-progress').textContent = `Q ${state.quiz.index + 1} / ${qs.length}  (Bank: ${state.quiz.totalBankSize})`;
  document.getElementById('quiz-score').textContent = String(state.quiz.score);
  document.getElementById('quiz-streak').textContent = String(state.quiz.streak);
  document.getElementById('quiz-pct').textContent = `${pct}% done`;
  document.getElementById('quiz-pct').title = `Quiz completion: ${answeredCount} of ${qs.length} answered`;
  document.getElementById('quiz-progress-bar').style.width = `${pct}%`;
  document.getElementById('quiz-cat-badge').textContent = `${q.category || 'Anatomy'} · ${q.difficulty || 'Clinical'}`;
  document.getElementById('quiz-jump-input').value = String(state.quiz.index + 1);

  // Question text
  document.getElementById('quiz-prompt').textContent = q.prompt;
  document.getElementById('quiz-hint').textContent = `💡 ${q.hint}`;

  const prevAns = state.quiz.answered[state.quiz.index];
  const fb = document.getElementById('quiz-feedback');
  const optsDiv = document.getElementById('quiz-options');
  optsDiv.innerHTML = '';

  q.options.forEach((opt, i) => {
    const btn = document.createElement('button');
    btn.className = 'quiz-opt';
    btn.dataset.id = opt.id;

    // A/B/C/D label span
    const labelSpan = document.createElement('span');
    labelSpan.className = 'quiz-opt-label';
    labelSpan.textContent = OPTION_LABELS[i] || String(i + 1);

    const textSpan = document.createElement('span');
    textSpan.className = 'quiz-opt-text';
    textSpan.textContent = opt.name;

    btn.appendChild(labelSpan);
    btn.appendChild(textSpan);

    if (prevAns) {
      btn.disabled = true;
      if (opt.id === q.targetId) btn.classList.add('correct');
      else if (opt.id === prevAns.chosen) btn.classList.add('wrong');
    }
    btn.onclick = () => handleQuizAnswer(opt.id);
    optsDiv.appendChild(btn);
  });

  if (prevAns) {
    fb.classList.remove('hidden');
    const icon = prevAns.correct ? '✅' : '❌';
    const col = prevAns.correct ? 'rgba(45, 212, 191, 0.18)' : 'rgba(251, 113, 133, 0.18)';
    fb.style.background = col;
    fb.style.color = prevAns.correct ? '#5eead4' : '#fda4af';
    fb.textContent = `${icon} ${prevAns.correct ? 'Correct!' : 'Incorrect —'} ${q.explanation}`;
  } else {
    fb.classList.add('hidden');
  }

  // Check if this is the last question and all answered → show summary
  if (answeredCount === qs.length && qs.length > 0) {
    setTimeout(() => showQuizSummary(qs, correctCount), 800);
  }
}

function handleQuizAnswer(chosenId) {
  if (!state.quiz.active || state.quiz.answered[state.quiz.index]) return;
  const q = state.quiz.questions[state.quiz.index];
  if (!q) return;

  const isCorrect = chosenId === q.targetId;
  state.quiz.answered[state.quiz.index] = { chosen: chosenId, correct: isCorrect };
  if (isCorrect) {
    state.quiz.score += 1;
    state.quiz.streak += 1;
  } else {
    state.quiz.streak = 0;
  }

  state.selectedId = q.targetId;
  refreshAllVisuals();
  focusOnStructure(q.targetId);
  renderQuizQuestion();

  // Auto-advance after a short delay if enabled
  const autoNext = document.getElementById('quiz-auto-next')?.checked;
  if (autoNext) {
    setTimeout(() => {
      if (state.quiz.index + 1 < state.quiz.questions.length) {
        state.quiz.index += 1;
        renderQuizQuestion();
      }
    }, 1200);
  }
}

function showQuizSummary(questions, correct) {
  const total = questions.length;
  const pct = Math.round((correct / total) * 100);
  let grade = '🔴 F';
  if (pct >= 90) grade = '🏆 A+';
  else if (pct >= 80) grade = '🥇 A';
  else if (pct >= 70) grade = '🥈 B';
  else if (pct >= 60) grade = '🥉 C';
  else if (pct >= 50) grade = '📚 D';

  const wrongQ = questions.filter((_, i) => state.quiz.answered[i] && !state.quiz.answered[i].correct);
  let html = `
    <div class="quiz-summary-grade">${grade}</div>
    <p class="quiz-summary-stat">Score: <strong>${correct} / ${total}</strong> (${pct}%)</p>
    <p class="quiz-summary-stat">Max Streak: <strong>${state.quiz.streak} 🔥</strong></p>
  `;
  if (wrongQ.length > 0 && wrongQ.length <= 10) {
    html += `<p class="quiz-summary-stat" style="margin-top:10px;color:#fda4af;">Review these structures:</p>`;
    html += wrongQ.slice(0, 10).map(q => `<p style="font-size:12px;color:#94a3b8;">• ${q.prompt.slice(0, 70)}…</p>`).join('');
  }
  document.getElementById('quiz-summary-body').innerHTML = html;
  document.getElementById('quiz-summary-modal').classList.remove('hidden');
}

// ---------------------------------------------------------------------------
// UI Event Bindings
// ---------------------------------------------------------------------------
function bindUIEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach((c) => c.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
    });
  });

  const leftPanel = document.getElementById('left-panel');
  const rightPanel = document.getElementById('right-panel');
  const expLeft = document.getElementById('btn-expand-left');
  const expRight = document.getElementById('btn-expand-right');

  document.getElementById('btn-collapse-left').onclick = () => {
    leftPanel.classList.add('collapsed');
    expLeft.classList.remove('hidden');
  };
  expLeft.onclick = () => {
    leftPanel.classList.remove('collapsed');
    expLeft.classList.add('hidden');
  };
  document.getElementById('btn-collapse-right').onclick = () => {
    rightPanel.classList.add('collapsed');
    expRight.classList.remove('hidden');
  };
  expRight.onclick = () => {
    rightPanel.classList.remove('collapsed');
    expRight.classList.add('hidden');
  };

  document.getElementById('btn-zen').onclick = (e) => {
    const zen = !leftPanel.classList.contains('collapsed') || !rightPanel.classList.contains('collapsed');
    e.currentTarget.classList.toggle('active', zen);
    if (zen) {
      leftPanel.classList.add('collapsed');
      rightPanel.classList.add('collapsed');
      expLeft.classList.remove('hidden');
      expRight.classList.remove('hidden');
    } else {
      leftPanel.classList.remove('collapsed');
      rightPanel.classList.remove('collapsed');
      expLeft.classList.add('hidden');
      expRight.classList.add('hidden');
    }
  };

  document.getElementById('btn-fullscreen').onclick = () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  };

  document.getElementById('btn-body-shell').onclick = (e) => {
    state.bodyShellVisible = !state.bodyShellVisible;
    e.currentTarget.classList.toggle('active', state.bodyShellVisible);
    refreshAllVisuals();
  };

  document.getElementById('btn-xray').onclick = (e) => {
    state.xrayMode = !state.xrayMode;
    e.currentTarget.classList.toggle('active', state.xrayMode);
    refreshAllVisuals();
  };

  document.getElementById('btn-labels').onclick = (e) => {
    state.labelsEnabled = !state.labelsEnabled;
    e.currentTarget.classList.toggle('active', state.labelsEnabled);
  };

  document.getElementById('btn-physiology').onclick = (e) => {
    state.vitalPulse = !state.vitalPulse;
    e.currentTarget.classList.toggle('active', state.vitalPulse);
  };

  const PRESETS = {
    clinical: ['skeletal', 'nervous', 'cardiovascular', 'respiratory', 'digestive', 'urinary', 'endocrine', 'lymphatic_sensory'],
    all: state.systems.map((s) => s.id),
    musculoskeletal: ['skeletal', 'muscular'],
    neurovascular: ['nervous', 'cardiovascular', 'endocrine', 'lymphatic_sensory'],
    visceral: ['respiratory', 'digestive', 'urinary', 'reproductive', 'lymphatic_sensory'],
  };

  document.querySelectorAll('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('.preset-chip').forEach((c) => c.classList.remove('active'));
      chip.classList.add('active');
      const allow = new Set(PRESETS[chip.dataset.preset] || []);
      state.isolatedId = null;
      state.systems.forEach((s) => {
        state.systemVisible[s.id] = allow.has(s.id);
      });
      refreshAllVisuals();
    });
  });

  document.getElementById('btn-show-all').onclick = () => {
    state.isolatedId = null;
    state.structureHidden.clear();
    applyReproductiveMode();
    state.systems.forEach((s) => (state.systemVisible[s.id] = true));
    refreshAllVisuals();
  };

  document.getElementById('btn-hide-all').onclick = () => {
    state.isolatedId = null;
    state.systems.forEach((s) => (state.systemVisible[s.id] = false));
    refreshAllVisuals();
  };

  const peelNames = ['All Depths', 'No Skin Shell', 'No Muscles', 'Viscera Exposed', 'Vessels & Renal', 'Deep Neuro Core'];
  const sliderPeel = document.getElementById('slider-peel');
  sliderPeel.addEventListener('input', () => {
    state.peelDepth = Number(sliderPeel.value);
    document.getElementById('peel-depth-label').textContent = peelNames[state.peelDepth] || '';
    refreshAllVisuals();
  });

  const sliderExplode = document.getElementById('slider-explode');
  sliderExplode.addEventListener('input', () => {
    state.explodeAmount = Number(sliderExplode.value) / 100;
    document.getElementById('explode-val').textContent = `${sliderExplode.value}%`;
  });

  const sliderShellOp = document.getElementById('slider-shell-opacity');
  sliderShellOp.addEventListener('input', () => {
    state.bodyShellOpacity = Number(sliderShellOp.value) / 100;
    document.getElementById('shell-opacity-val').textContent = `${sliderShellOp.value}%`;
    refreshAllVisuals();
  });

  const toggleSlice = document.getElementById('toggle-slice');
  const sliderSlice = document.getElementById('slider-slice');
  toggleSlice.addEventListener('change', () => {
    state.sliceEnabled = toggleSlice.checked;
    sliderSlice.disabled = !state.sliceEnabled;
    updateClippingPlane();
  });

  sliderSlice.addEventListener('input', () => {
    state.slicePercent = Number(sliderSlice.value);
    updateClippingPlane();
  });

  document.querySelectorAll('.axis-btn[data-axis]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.axis-btn[data-axis]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.sliceAxis = btn.dataset.axis;
      updateClippingPlane();
    });
  });

  document.getElementById('btn-slice-flip').onclick = (e) => {
    state.sliceFlip = !state.sliceFlip;
    e.currentTarget.classList.toggle('active', state.sliceFlip);
    updateClippingPlane();
  };

  document.getElementById('btn-reset-layers').onclick = () => {
    state.peelDepth = 0;
    state.explodeAmount = 0;
    state.sliceEnabled = false;
    state.bodyShellOpacity = 0.18;
    sliderPeel.value = '0';
    sliderExplode.value = '0';
    sliderShellOp.value = '18';
    toggleSlice.checked = false;
    sliderSlice.disabled = true;
    document.getElementById('peel-depth-label').textContent = 'All Depths';
    document.getElementById('explode-val').textContent = '0%';
    document.getElementById('shell-opacity-val').textContent = '18%';
    updateClippingPlane();
    refreshAllVisuals();
  };

  document.querySelectorAll('.quick-chip[data-select]').forEach((btn) => {
    btn.addEventListener('click', () => selectStructure(btn.dataset.select, true));
  });

  document.getElementById('btn-focus-part').onclick = () => {
    if (state.selectedId) focusOnStructure(state.selectedId);
  };

  document.getElementById('btn-isolate-part').onclick = () => {
    if (!state.selectedId) return;
    state.isolatedId = state.isolatedId === state.selectedId ? null : state.selectedId;
    document.getElementById('btn-isolate-part').textContent = state.isolatedId ? 'Un-isolate' : 'Isolate';
    refreshAllVisuals();
  };

  document.getElementById('btn-hide-part').onclick = () => {
    if (!state.selectedId) return;
    state.structureHidden.add(state.selectedId);
    state.isolatedId = null;
    refreshAllVisuals();
  };

  const VIEW_PRESETS = {
    front: [new THREE.Vector3(0.0, 1.08, 2.75), new THREE.Vector3(0.0, 0.97, 0.0)],
    back: [new THREE.Vector3(0.0, 1.08, -2.75), new THREE.Vector3(0.0, 0.97, 0.0)],
    left: [new THREE.Vector3(2.75, 1.04, 0.0), new THREE.Vector3(0.0, 0.97, 0.0)],
    right: [new THREE.Vector3(-2.75, 1.04, 0.0), new THREE.Vector3(0.0, 0.97, 0.0)],
    top: [new THREE.Vector3(0.0, 3.3, 0.08), new THREE.Vector3(0.0, 0.97, 0.0)],
    bottom: [new THREE.Vector3(0.0, -1.35, 0.12), new THREE.Vector3(0.0, 0.97, 0.0)],
  };

  document.querySelectorAll('.angle-btn[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.angle-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const [pos, tgt] = VIEW_PRESETS[btn.dataset.view];
      animateCameraTo(pos, tgt, 0.65);
    });
  });

  const btnOrbit = document.getElementById('btn-mode-orbit');
  const btnPan = document.getElementById('btn-mode-pan');
  btnOrbit.onclick = () => {
    controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    controls.touches.ONE = THREE.TOUCH.ROTATE;
    btnOrbit.classList.add('active');
    btnPan.classList.remove('active');
  };
  btnPan.onclick = () => {
    controls.mouseButtons.LEFT = THREE.MOUSE.PAN;
    controls.touches.ONE = THREE.TOUCH.PAN;
    btnPan.classList.add('active');
    btnOrbit.classList.remove('active');
  };

  document.getElementById('btn-zoom-in').onclick = () => {
    const dir = camera.position.clone().sub(controls.target).multiplyScalar(0.75);
    if (dir.length() >= controls.minDistance) {
      animateCameraTo(controls.target.clone().add(dir), controls.target.clone(), 0.3);
    }
  };

  document.getElementById('btn-zoom-out').onclick = () => {
    const dir = camera.position.clone().sub(controls.target).multiplyScalar(1.3);
    if (dir.length() <= controls.maxDistance) {
      animateCameraTo(controls.target.clone().add(dir), controls.target.clone(), 0.3);
    }
  };

  document.getElementById('btn-reset-cam').onclick = () => {
    state.isolatedId = null;
    refreshAllVisuals();
    animateCameraTo(DEFAULT_CAM_POS, DEFAULT_TARGET, 0.65);
  };

  searchInput.addEventListener('input', () => {
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {
      searchResults.classList.add('hidden');
      return;
    }
    const matches = Object.values(state.structures)
      .filter((s) =>
        `${s.name} ${s.latinName} ${s.region} ${s.systemId} ${s.function} ${(s.detailedFunctions || []).join(' ')}`
          .toLowerCase()
          .includes(q)
      )
      .slice(0, 14);

    searchResults.innerHTML = '';
    if (matches.length === 0) {
      searchResults.innerHTML = '<div class="search-item"><span class="search-item-meta">No anatomical structures found</span></div>';
    } else {
      matches.forEach((m) => {
        const div = document.createElement('div');
        div.className = 'search-item';
        div.innerHTML = `
          <div>
            <div class="search-item-name">${m.name}</div>
            <div class="search-item-meta">${m.latinName} · ${m.region}</div>
          </div>
          <span class="cyan-tag">${m.systemId.replace('_', ' ')}</span>
        `;
        div.onclick = () => {
          searchResults.classList.add('hidden');
          searchInput.value = '';
          selectStructure(m.id, true);
        };
        searchResults.appendChild(div);
      });
    }
    searchResults.classList.remove('hidden');
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === '/' && document.activeElement !== searchInput) {
      e.preventDefault();
      searchInput.focus();
    } else if (e.key === 'Escape') {
      searchResults.classList.add('hidden');
    }
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-wrap')) searchResults.classList.add('hidden');
  });

  // 500 Quiz Controls
  document.getElementById('btn-quiz').onclick = openQuizModal;
  document.getElementById('btn-close-quiz').onclick = () => {
    state.quiz.active = false;
    document.getElementById('quiz-modal').classList.add('hidden');
  };
  document.getElementById('btn-quiz-reload').onclick = loadQuizSet;
  document.getElementById('btn-quiz-next').onclick = () => {
    if (state.quiz.index + 1 < state.quiz.questions.length) {
      state.quiz.index += 1;
      renderQuizQuestion();
    }
  };
  document.getElementById('btn-quiz-prev').onclick = () => {
    if (state.quiz.index > 0) {
      state.quiz.index -= 1;
      renderQuizQuestion();
    }
  };
  document.getElementById('btn-quiz-jump').onclick = () => {
    const val = Number(document.getElementById('quiz-jump-input').value);
    if (val >= 1 && val <= state.quiz.questions.length) {
      state.quiz.index = val - 1;
      renderQuizQuestion();
    }
  };

  // Quiz summary modal buttons
  document.getElementById('btn-summary-close').onclick = () => {
    document.getElementById('quiz-summary-modal').classList.add('hidden');
    document.getElementById('quiz-modal').classList.add('hidden');
    state.quiz.active = false;
  };
  document.getElementById('btn-summary-retry').onclick = () => {
    document.getElementById('quiz-summary-modal').classList.add('hidden');
    // Reset answers but keep same questions
    state.quiz.index = 0;
    state.quiz.score = 0;
    state.quiz.streak = 0;
    state.quiz.answered = {};
    renderQuizQuestion();
  };
  document.getElementById('btn-summary-new').onclick = () => {
    document.getElementById('quiz-summary-modal').classList.add('hidden');
    loadQuizSet();
  };

  // Keyboard shortcuts for quiz
  document.addEventListener('keydown', (e) => {
    const quizOpen = !document.getElementById('quiz-modal').classList.contains('hidden');
    if (!quizOpen) return;

    // Don't fire when user is typing in the jump input
    if (e.target === document.getElementById('quiz-jump-input')) return;

    if (e.key === 'Escape') {
      state.quiz.active = false;
      document.getElementById('quiz-modal').classList.add('hidden');
      document.getElementById('quiz-summary-modal').classList.add('hidden');
    } else if (e.key === 'ArrowRight' || e.key === 'Enter') {
      if (state.quiz.index + 1 < state.quiz.questions.length) {
        state.quiz.index += 1;
        renderQuizQuestion();
      }
    } else if (e.key === 'ArrowLeft') {
      if (state.quiz.index > 0) {
        state.quiz.index -= 1;
        renderQuizQuestion();
      }
    } else if (['1','2','3','4'].includes(e.key)) {
      const idx = Number(e.key) - 1;
      const q = state.quiz.questions[state.quiz.index];
      if (q && q.options[idx] && !state.quiz.answered[state.quiz.index]) {
        handleQuizAnswer(q.options[idx].id);
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Animation Loop (Camera Tween, Layer Explode & Physiological Pulses)
// ---------------------------------------------------------------------------
const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  const elapsed = clock.getElapsedTime();

  if (camAnim.active) {
    camAnim.progress += dt / camAnim.duration;
    const t = Math.min(1, camAnim.progress);
    const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (t >= 1) camAnim.active = false;
  }

  for (const group of Object.values(state.systemGroups)) {
    const targetOffset = group.userData.explodeVector.clone().multiplyScalar(state.explodeAmount);
    group.position.lerp(targetOffset, 0.14);
  }

  if (state.vitalPulse) {
    const beatPhase = (elapsed * 1.2) % 1.0;
    const lub = Math.exp(-Math.pow((beatPhase - 0.15) * 14, 2)) * 0.055;
    const dub = Math.exp(-Math.pow((beatPhase - 0.32) * 16, 2)) * 0.032;
    const hs = 1.0 + lub + dub;
    if (state.structureMeshes.heart) state.structureMeshes.heart.scale.set(hs, hs, hs);
    if (state.structureMeshes.coronary_arteries) state.structureMeshes.coronary_arteries.scale.set(hs, hs, hs);

    const breath = Math.sin(elapsed * 1.45) * 0.5 + 0.5;
    if (state.structureMeshes.lungs) state.structureMeshes.lungs.scale.set(1.0 + breath * 0.032, 1.0 + breath * 0.018, 1.0 + breath * 0.032);
    if (state.structureMeshes.diaphragm) state.structureMeshes.diaphragm.position.y = -breath * 0.012;

    // Subtle bio-electric shimmer on neural pathways
    const pulseGlow = 0.22 + 0.12 * Math.sin(elapsed * 3.2);
    ['spinal_cord', 'brachial_plexus', 'sciatic_nerve', 'major_nerve_pathways'].forEach((nid) => {
      const m = state.structureMeshes[nid];
      if (m && nid !== state.selectedId && !state.xrayMode) {
        m.material.emissiveIntensity = pulseGlow * 3.5;
      }
    });
  } else {
    if (state.structureMeshes.heart) state.structureMeshes.heart.scale.set(1, 1, 1);
    if (state.structureMeshes.coronary_arteries) state.structureMeshes.coronary_arteries.scale.set(1, 1, 1);
    if (state.structureMeshes.lungs) state.structureMeshes.lungs.scale.set(1, 1, 1);
    if (state.structureMeshes.diaphragm) state.structureMeshes.diaphragm.position.y = 0;
  }

  controls.update();
  renderer.render(scene, camera);
  update3DLabels();
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

init();
animate();
