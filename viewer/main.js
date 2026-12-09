import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const params = new URLSearchParams(location.search);
const dataUrl = (params.get('data') || '../output/synthetic_room').replace(/\/$/, '');

const IGNORE = 255;
const HIDDEN_CLASSES = ['wall', 'ceiling'];

const container = document.getElementById('app');
const statusEl = document.getElementById('status');

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(container.clientWidth, container.clientHeight);
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d1f23);
scene.add(new THREE.HemisphereLight(0xffffff, 0x555560, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(2, 3, 5);
scene.add(sun);

const camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.01, 200);
let controls = null;

const state = {
  mode: 'semantic',
  selected: null,
  hideWalls: false,
};

let mesh, geometry, meta, semantic, instance, rgbColors, fullIndex, noWallIndex, keptTriangles;
// textured copy of the mesh (same triangles in the same order), shown in RGB mode
let textured = null, texFullIndex = null, texNoWallIndex = null;
const instanceById = new Map();
let bboxHelper = null;

function instanceColor(id) {
  const c = new THREE.Color();
  c.setHSL(((id * 0.6180339) % 1 + 1) % 1, 0.65, 0.55);
  return c;
}

function classColor(c) {
  if (c === IGNORE || !meta.classes[c]) return [0.43, 0.43, 0.43];
  return meta.classes[c].color.map((v) => v / 255);
}

function updateColors() {
  const attr = geometry.getAttribute('color');
  const out = attr.array;
  const n = semantic.length;
  const sel = state.selected;
  const tmp = new THREE.Color();

  for (let i = 0; i < n; i++) {
    let r, g, b;
    if (state.mode === 'rgb') {
      r = rgbColors[3 * i]; g = rgbColors[3 * i + 1]; b = rgbColors[3 * i + 2];
    } else if (state.mode === 'semantic') {
      [r, g, b] = classColor(semantic[i]);
    } else if (instance[i] >= 0) {
      tmp.copy(instanceColor(instance[i]));
      r = tmp.r; g = tmp.g; b = tmp.b;
    } else {
      r = g = b = 0.55;
    }
    if (sel !== null && instance[i] !== sel) {
      r *= 0.3; g *= 0.3; b *= 0.3;
    }
    out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
  }
  attr.needsUpdate = true;
}

function buildIndices() {
  fullIndex = geometry.index.array;
  const hidden = new Uint8Array(256);
  meta.classes.forEach((c) => { if (HIDDEN_CLASSES.includes(c.name)) hidden[c.id] = 1; });
  const kept = [];
  keptTriangles = [];
  for (let t = 0; t < fullIndex.length; t += 3) {
    const a = fullIndex[t], b = fullIndex[t + 1], c = fullIndex[t + 2];
    if (hidden[semantic[a]] && hidden[semantic[b]] && hidden[semantic[c]]) continue;
    kept.push(a, b, c);
    keptTriangles.push(t);
  }
  noWallIndex = new Uint32Array(kept);
}

function applyWallVisibility() {
  geometry.setIndex(new THREE.BufferAttribute(state.hideWalls ? noWallIndex : fullIndex, 1));
  if (textured) {
    textured.geometry.setIndex(new THREE.BufferAttribute(state.hideWalls ? texNoWallIndex : texFullIndex, 1));
  }
}

function showMeshes() {
  // the vertex-coloured mesh stays in the scene for picking even when hidden
  const useTexture = state.mode === 'rgb' && textured !== null;
  mesh.visible = !useTexture;
  if (textured) textured.visible = useTexture;
}

async function loadTexture() {
  const gltf = await new GLTFLoader().loadAsync(`${dataUrl}/${meta.texture}`);
  gltf.scene.traverse((o) => { if (o.isMesh && !textured) textured = o; });
  if (!textured) return;
  const map = textured.material.map;
  if (map) map.anisotropy = renderer.capabilities.getMaxAnisotropy();
  texFullIndex = textured.geometry.index.array;
  texNoWallIndex = new Uint32Array(keptTriangles.length * 3);
  keptTriangles.forEach((t, i) => texNoWallIndex.set(texFullIndex.subarray(t, t + 3), 3 * i));
  scene.add(textured);
  applyWallVisibility();
  showMeshes();
}

function select(id, focus = false) {
  state.selected = id;
  if (bboxHelper) {
    scene.remove(bboxHelper);
    bboxHelper = null;
  }
  document.querySelectorAll('#objects li').forEach((li) => {
    li.classList.toggle('active', Number(li.dataset.id) === id);
  });

  const box = document.getElementById('selection');
  if (id === null) {
    box.hidden = true;
  } else {
    const inst = instanceById.get(id);
    const min = new THREE.Vector3(...inst.bbox_min);
    const max = new THREE.Vector3(...inst.bbox_max);
    const size = max.clone().sub(min);
    bboxHelper = new THREE.Box3Helper(new THREE.Box3(min, max), 0xffcc33);
    scene.add(bboxHelper);
    box.hidden = false;
    document.getElementById('selection-info').innerHTML = `
      <table border="1">
        <tr><td>Class</td><td>${inst.class}</td></tr>
        <tr><td>Number</td><td>${inst.id}</td></tr>
        <tr><td>Vertices</td><td>${inst.n_vertices}</td></tr>
        <tr><td>Size, m</td><td>${size.x.toFixed(2)} x ${size.y.toFixed(2)} x ${size.z.toFixed(2)}</td></tr>
      </table>`;
    if (focus) {
      const center = min.clone().add(max).multiplyScalar(0.5);
      const offset = camera.position.clone().sub(controls.target);
      controls.target.copy(center);
      camera.position.copy(center).add(offset.setLength(Math.max(1.5, size.length() * 2)));
    }
  }
  updateColors();
}

function buildPanels() {
  document.getElementById('title').textContent = meta.name || 'Aurora3D';

  const counts = new Map();
  for (let i = 0; i < semantic.length; i++) counts.set(semantic[i], (counts.get(semantic[i]) || 0) + 1);
  const legend = document.getElementById('legend');
  legend.innerHTML = '<tr><th></th><th>class</th><th>%</th></tr>';
  [...counts.entries()]
    .filter(([c, n]) => c !== IGNORE && n / semantic.length > 0.001)
    .sort((a, b) => b[1] - a[1])
    .forEach(([c, n]) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td><span class="color" style="background: rgb(${meta.classes[c].color.join(',')})"></span></td>
        <td>${meta.classes[c].name}</td><td>${(100 * n / semantic.length).toFixed(1)}</td>`;
      legend.appendChild(tr);
    });

  const list = document.getElementById('objects');
  const sorted = [...meta.instances].sort((a, b) => a.class.localeCompare(b.class) || a.id - b.id);
  for (const inst of sorted) {
    const li = document.createElement('li');
    li.dataset.id = inst.id;
    li.textContent = `${inst.class} (${inst.n_vertices})`;
    li.addEventListener('click', () => select(state.selected === inst.id ? null : inst.id, true));
    list.appendChild(li);
  }
  if (!sorted.length) list.outerHTML = '<p>no objects found</p>';

  const m = meta.metrics && meta.metrics.semantic;
  if (m) {
    document.getElementById('metrics-box').hidden = false;
    let html = `<table border="1">
      <tr><td>mIoU</td><td>${m.mIoU.toFixed(3)}</td></tr>
      <tr><td>Accuracy</td><td>${m.accuracy.toFixed(3)}</td></tr>`;
    const im = meta.metrics.instance;
    if (im && im['precision@50'] !== undefined) {
      html += `<tr><td>Objects P / R @50</td><td>${im['precision@50'].toFixed(2)} / ${im['recall@50'].toFixed(2)}</td></tr>`;
    }
    for (const [name, iou] of Object.entries(m.iou)) {
      html += `<tr><td>${name}</td><td>${iou.toFixed(3)}</td></tr>`;
    }
    document.getElementById('metrics').innerHTML = html + '</table>';
  }
}

function setupCamera() {
  // OrbitControls takes the up axis from the camera when it is created
  const up = new THREE.Vector3(...(meta.up || [0, 0, 1])).normalize();
  camera.up.copy(up);
  if (!controls) {
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
  }

  geometry.computeBoundingSphere();
  const { center, radius } = geometry.boundingSphere;
  const side = Math.abs(up.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
  const a = side.clone().cross(up).normalize();
  const b = up.clone().cross(a).normalize();
  controls.target.copy(center);
  camera.position.copy(center)
    .addScaledVector(up, radius * 1.6)
    .addScaledVector(a, radius * 0.9)
    .addScaledVector(b, -radius * 1.3);
  controls.update();
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downAt = null;

renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!mesh || !downAt) return;
  const moved = Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]);
  downAt = null;
  if (moved > 4) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObject(mesh, false)[0];
  if (!hit) {
    select(null);
    return;
  }
  const { a, b, c } = hit.face;
  const ids = [instance[a], instance[b], instance[c]].filter((v) => v >= 0);
  if (ids.length) {
    select(ids[0]);
  } else {
    select(null);
    const cls = semantic[a];
    statusEl.textContent = cls === IGNORE ? 'unlabelled surface' : `${meta.classes[cls].name} (no instance)`;
  }
});

document.getElementById('mode').addEventListener('change', (e) => {
  state.mode = e.target.value;
  updateColors();
  showMeshes();
});
document.getElementById('reset-camera').addEventListener('click', () => { if (mesh) setupCamera(); });
document.getElementById('hide-walls').addEventListener('change', (e) => {
  state.hideWalls = e.target.checked;
  applyWallVisibility();
});
document.getElementById('clear-selection').addEventListener('click', () => select(null));
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') select(null); });

window.addEventListener('resize', () => {
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
});

async function fetchBuffer(name) {
  const res = await fetch(`${dataUrl}/${name}`);
  if (!res.ok) throw new Error(`${name}: ${res.status}`);
  return res.arrayBuffer();
}

async function load() {
  const [metaRes, semBuf, instBuf, geo] = await Promise.all([
    fetch(`${dataUrl}/meta.json`).then((r) => {
      if (!r.ok) throw new Error(`meta.json: ${r.status}`);
      return r.json();
    }),
    fetchBuffer('semantic.bin'),
    fetchBuffer('instance.bin'),
    new PLYLoader().loadAsync(`${dataUrl}/mesh.ply`),
  ]);
  meta = metaRes;
  semantic = new Uint8Array(semBuf);
  instance = new Int32Array(instBuf);
  geometry = geo;

  const n = geometry.getAttribute('position').count;
  if (n !== semantic.length || n !== instance.length) {
    throw new Error(`label count (${semantic.length}) does not match mesh vertices (${n})`);
  }
  if (!geometry.getAttribute('color')) {
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(3 * n).fill(0.7), 3));
  }
  rgbColors = geometry.getAttribute('color').array.slice();
  geometry.computeVertexNormals();

  for (const inst of meta.instances) {
    instanceById.set(inst.id, inst);
  }

  mesh = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.FrontSide }));
  scene.add(mesh);

  if (meta.texture) {
    state.mode = 'rgb';
    document.getElementById('mode').value = 'rgb';
  }
  buildIndices();
  buildPanels();
  updateColors();
  setupCamera();
  statusEl.textContent = `${n} vertices, ${meta.instances.length} objects (click on an object to select it)`;
  if (meta.texture) {
    loadTexture().catch((err) => {
      console.error(err);
      statusEl.textContent = `texture failed to load: ${err.message}`;
    });
  }
}

load().catch((err) => {
  console.error(err);
  statusEl.textContent = `Failed to load ${dataUrl}: ${err.message}`;
});

renderer.setAnimationLoop(() => {
  if (controls) controls.update();
  renderer.render(scene, camera);
});
