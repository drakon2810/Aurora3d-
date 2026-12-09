import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';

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
let transform = null;

const state = {
  mode: 'semantic',
  selected: null,
  hideWalls: false,
};

let mesh, geometry, meta, semantic, instance, rgbColors, allIndex, fullIndex, noWallIndex;
// triangles left in the room after the objects are cut out, with and without walls
let roomTriangles, noWallTriangles;
// textured copy of the mesh (same triangles in the same order), shown in RGB mode
let textured = null, texFullIndex = null, texNoWallIndex = null;
const instanceById = new Map();
let bboxHelper = null;

// every object is its own mesh, so it can be moved. Its holder sits in floorFrame,
// whose y axis is the room's up, so moving in x/z keeps it on the floor
const floorFrame = new THREE.Group();
const objects = new Map();
const objectTriangles = new Map();
const patches = new Map();
let gizmoClicked = false;
// which object every vertex moves with, and which object each object lies on
let owner = null;
const parentOf = new Map();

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
    } else if (owner[i] >= 0) {
      tmp.copy(instanceColor(owner[i]));
      r = tmp.r; g = tmp.g; b = tmp.b;
    } else {
      r = g = b = 0.55;
    }
    if (sel !== null && owner[i] !== sel) {
      r *= 0.3; g *= 0.3; b *= 0.3;
    }
    out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
  }
  attr.needsUpdate = true;
}

const FLOOR_NAMES = ['floor', 'flooring', 'rug', 'carpet', 'carpeting'];

function hasName(c, names) {
  return c.name.split(';').some((n) => names.includes(n.trim()));
}

// The network labels parts of one thing differently: the bottom of a sofa as floor, a
// cushion as nothing at all. So an object takes every unlabelled vertex that is connected
// to it and stands above its place on the floor, whatever its class, except walls and the
// floor itself. Objects that lie on another one (pillows on a bed) move with it.
function groupParts() {
  const pos = geometry.getAttribute('position');
  const n = pos.count;
  const up = new THREE.Vector3(...(meta.up || [0, 0, 1])).normalize();
  const toLocal = new THREE.Quaternion().setFromUnitVectors(up, new THREE.Vector3(0, 1, 0));
  const fx = new Float32Array(n), fy = new Float32Array(n), fz = new Float32Array(n);
  const v = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    v.fromBufferAttribute(pos, i).applyQuaternion(toLocal);
    fx[i] = v.x; fy[i] = v.y; fz[i] = v.z;
  }
  const isFloor = new Uint8Array(256), blocked = new Uint8Array(256);
  meta.classes.forEach((c) => {
    if (hasName(c, FLOOR_NAMES)) isFloor[c.id] = 1;
    if (hasName(c, HIDDEN_CLASSES)) blocked[c.id] = 1;
  });

  const cell = 0.05;
  let minX = Infinity, minZ = Infinity;
  for (let i = 0; i < n; i++) { minX = Math.min(minX, fx[i]); minZ = Math.min(minZ, fz[i]); }
  const cellOf = (i) => Math.floor((fx[i] - minX) / cell) * 100000 + Math.floor((fz[i] - minZ) / cell);

  const ids = meta.instances.map((inst) => inst.id);
  const stats = new Map(ids.map((id) => [id, { lo: [Infinity, Infinity], hi: [-Infinity, -Infinity], bottom: Infinity, top: -Infinity, cells: new Set() }]));
  for (let i = 0; i < n; i++) {
    const st = stats.get(instance[i]);
    if (!st) continue;
    st.lo[0] = Math.min(st.lo[0], fx[i]); st.lo[1] = Math.min(st.lo[1], fz[i]);
    st.hi[0] = Math.max(st.hi[0], fx[i]); st.hi[1] = Math.max(st.hi[1], fz[i]);
    st.bottom = Math.min(st.bottom, fy[i]);
    st.top = Math.max(st.top, fy[i]);
    st.cells.add(cellOf(i));
  }

  // floor height under each object, from the floor around it
  const floorY = [];
  for (let i = 0; i < n; i++) if (isFloor[semantic[i]]) floorY.push(i);
  const median = (a) => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
  const allFloor = floorY.length ? median(floorY.map((i) => fy[i])) : null;
  for (const st of stats.values()) {
    const near = [];
    for (const i of floorY) {
      if (fx[i] > st.lo[0] - 0.4 && fx[i] < st.hi[0] + 0.4 && fz[i] > st.lo[1] - 0.4 && fz[i] < st.hi[1] + 0.4) near.push(fy[i]);
    }
    st.floor = near.length > 50 ? median(near) : (allFloor ?? st.bottom);
    // what the network calls floor stays floor within the floor's own bumps (a few cm on iPhone scans)
    st.floorTop = st.floor + Math.max(0.03, near.length > 50 ? near[Math.floor(near.length * 0.9)] - st.floor + 0.01 : 0);
  }

  // the place of an object on the floor, one cell wider
  const reach = new Map();
  for (const [id, st] of stats) {
    for (const c of st.cells) {
      for (let dx = -1; dx <= 1; dx++) {
        for (let dz = -1; dz <= 1; dz++) {
          const k = c + dx * 100000 + dz;
          if (!reach.has(k)) reach.set(k, []);
          if (!reach.get(k).includes(id)) reach.get(k).push(id);
        }
      }
    }
  }

  // vertex -> triangles
  const index = geometry.index.array;
  const start = new Uint32Array(n + 1);
  for (let k = 0; k < index.length; k++) start[index[k] + 1]++;
  for (let i = 0; i < n; i++) start[i + 1] += start[i];
  const fill = start.slice(0, n);
  const vertexTris = new Uint32Array(index.length);
  for (let k = 0; k < index.length; k++) vertexTris[fill[index[k]]++] = k - k % 3;

  // grow every object at once over the mesh, the nearest object wins. First each object
  // takes only what is labelled like itself (a sofa arm next to a basket), then anything
  owner = Int32Array.from(instance);
  const classOf = new Map(meta.instances.map((inst) => [inst.id, inst.class_id]));
  const queue = new Uint32Array(n);
  for (const sameClass of [true, false]) {
    let head = 0, tail = 0;
    for (let i = 0; i < n; i++) if (owner[i] >= 0) queue[tail++] = i;
    while (head < tail) {
      const a = queue[head++];
      const id = owner[a];
      const st = stats.get(id);
      if (!st) continue;
      for (let k = start[a]; k < start[a + 1]; k++) {
        const t = vertexTris[k];
        for (let j = 0; j < 3; j++) {
          const b = index[t + j];
          if (owner[b] >= 0 || blocked[semantic[b]]) continue;
          if (sameClass && semantic[b] !== classOf.get(id)) continue;
          if (fy[b] < st.floor + 0.03 || fy[b] > st.top + 0.05) continue;
          if (isFloor[semantic[b]] && fy[b] < st.floorTop) continue;
          const r = reach.get(cellOf(b));
          if (!r || !r.includes(id)) continue;
          owner[b] = id;
          queue[tail++] = b;
        }
      }
    }
  }

  // loose things on an object that got no object of their own, like a vase on a table:
  // a piece that touches only objects goes to the one it touches most, a piece that touches
  // nothing (the mesh has a gap under a glass vase) to the object it stands on
  const forEachEdge = (f) => {
    for (let t = 0; t < index.length; t += 3) {
      f(index[t], index[t + 1]); f(index[t + 1], index[t + 2]); f(index[t], index[t + 2]);
    }
  };
  const free = new Uint8Array(n);
  for (let i = 0; i < n; i++) free[i] = owner[i] < 0 && !blocked[semantic[i]] && !isFloor[semantic[i]] ? 1 : 0;
  const root = new Int32Array(n);
  for (let i = 0; i < n; i++) root[i] = i;
  const find = (x) => { while (root[x] !== x) { root[x] = root[root[x]]; x = root[x]; } return x; };
  forEachEdge((a, b) => { if (free[a] && free[b]) root[find(a)] = find(b); });
  const pieces = new Map();
  for (let i = 0; i < n; i++) {
    if (!free[i]) continue;
    const r = find(i);
    if (!pieces.has(r)) pieces.set(r, { room: false, touch: new Map(), bottom: Infinity, cells: new Set() });
    const p = pieces.get(r);
    p.bottom = Math.min(p.bottom, fy[i]);
    p.cells.add(cellOf(i));
  }
  forEachEdge((a, b) => {
    for (const [x, y] of [[a, b], [b, a]]) {
      if (!free[x] || free[y]) continue;
      const p = pieces.get(find(x));
      if (owner[y] < 0) p.room = true;
      else p.touch.set(owner[y], (p.touch.get(owner[y]) || 0) + 1);
    }
  });
  const under = new Set();
  for (const p of pieces.values()) if (!p.room && !p.touch.size) for (const c of p.cells) under.add(c);
  const below = new Map();
  for (let i = 0; i < n; i++) {
    if (owner[i] < 0 || !under.has(cellOf(i))) continue;
    if (!below.has(cellOf(i))) below.set(cellOf(i), []);
    below.get(cellOf(i)).push(i);
  }
  for (const p of pieces.values()) {
    p.owner = -1;
    if (p.room) continue;
    if (!p.touch.size) {
      for (const c of p.cells) {
        for (const i of below.get(c) || []) {
          if (fy[i] > p.bottom - 0.1 && fy[i] < p.bottom + 0.05) p.touch.set(owner[i], (p.touch.get(owner[i]) || 0) + 1);
        }
      }
    }
    let most = 0;
    for (const [id, k] of p.touch) if (k > most) { most = k; p.owner = id; }
  }
  for (let i = 0; i < n; i++) if (free[i]) owner[i] = Math.max(owner[i], pieces.get(find(i)).owner);

  // one piece of one class goes to one object, the one that holds most of it (a throw hanging
  // from a sofa onto a basket). A piece nobody holds joins the object of its own class that it
  // is part of (the end of a sofa arm hidden under the throw)
  const held = new Uint8Array(n);
  for (let i = 0; i < n; i++) held[i] = semantic[i] !== IGNORE && !isFloor[semantic[i]] && !blocked[semantic[i]] ? 1 : 0;
  for (let i = 0; i < n; i++) root[i] = i;
  forEachEdge((a, b) => { if (held[a] && held[b] && semantic[a] === semantic[b]) root[find(a)] = find(b); });
  const votes = new Map(), sameVotes = new Map();
  const vote = (m, r, id) => {
    if (!m.has(r)) m.set(r, new Map());
    m.get(r).set(id, (m.get(r).get(id) || 0) + 1);
  };
  for (let i = 0; i < n; i++) {
    if (!held[i] || owner[i] < 0) continue;
    vote(votes, find(i), owner[i]);
    if (classOf.get(owner[i]) === semantic[i]) vote(sameVotes, find(i), owner[i]);
  }
  const pick = (m) => {
    const out = new Map();
    for (const [r, v] of m) {
      let most = 0;
      for (const [id, k] of v) if (k > most) { most = k; out.set(r, id); }
    }
    return out;
  };
  const winner = pick(votes), sameWinner = pick(sameVotes);
  for (let i = 0; i < n; i++) {
    if (!held[i] || instance[i] >= 0) continue;
    if (owner[i] >= 0) owner[i] = winner.get(find(i));
    else if (sameWinner.has(find(i))) owner[i] = sameWinner.get(find(i));
  }

  // an object that does not reach the floor and touches one below it lies on that one
  const bottom = new Map(), cells = new Map();
  for (let i = 0; i < n; i++) {
    const id = owner[i];
    if (id < 0) continue;
    bottom.set(id, Math.min(bottom.get(id) ?? Infinity, fy[i]));
    if (!cells.has(id)) cells.set(id, new Set());
    cells.get(id).add(cellOf(i));
  }
  const nearCell = (set, c, r) => {
    for (let dx = -r; dx <= r; dx++) for (let dz = -r; dz <= r; dz++) if (set.has(c + dx * 100000 + dz)) return true;
    return false;
  };
  const touch = new Map();
  for (let t = 0; t < index.length; t += 3) {
    const a = owner[index[t]], b = owner[index[t + 1]], c = owner[index[t + 2]];
    for (const [p, q] of [[a, b], [b, c], [a, c]]) {
      if (p >= 0 && q >= 0 && p !== q) {
        const key = Math.min(p, q) * 100000 + Math.max(p, q);
        touch.set(key, (touch.get(key) || 0) + 1);
      }
    }
  }
  // only something that stands on the floor, or lies on such a thing, can carry others,
  // so a curtain does not hang on a window. Whether it lies on something is decided by the
  // part the network labelled, so a throw hanging down to the floor does not count
  const standing = new Set();
  for (const id of ids.filter((i) => bottom.has(i)).sort((a, b) => stats.get(a).bottom - stats.get(b).bottom)) {
    const st = stats.get(id);
    let best = null, bestTouch = 0;
    if (st.bottom >= st.floor + 0.1) {
      for (const other of standing) {
        if (bottom.get(other) > st.bottom - 0.05) continue;
        const contact = touch.get(Math.min(id, other) * 100000 + Math.max(id, other)) || 0;
        if (contact <= bestTouch) continue;
        // at least half of it over the other one, hanging over by up to 10 cm (a pillow on a sofa arm)
        let inside = 0;
        for (const c of st.cells) if (nearCell(cells.get(other), c, 2)) inside++;
        if (inside < 0.5 * st.cells.size) continue;
        best = other;
        bestTouch = contact;
      }
    }
    if (best !== null) parentOf.set(id, best);
    if (best !== null || bottom.get(id) < st.floor + 0.1) standing.add(id);
  }
}

// a triangle belongs to an object when at least two of its corners do
function triangleOwner(a, b, c) {
  const ia = owner[a], ib = owner[b], ic = owner[c];
  if (ia >= 0 && (ia === ib || ia === ic)) return ia;
  if (ib >= 0 && ib === ic) return ib;
  return -1;
}

function pickTriangles(index, triangles) {
  const out = new Uint32Array(triangles.length * 3);
  triangles.forEach((t, i) => out.set(index.subarray(t, t + 3), 3 * i));
  return out;
}

function buildIndices() {
  allIndex = geometry.index.array;
  const hidden = new Uint8Array(256);
  meta.classes.forEach((c) => { if (HIDDEN_CLASSES.includes(c.name)) hidden[c.id] = 1; });
  roomTriangles = [];
  noWallTriangles = [];
  for (let t = 0; t < allIndex.length; t += 3) {
    const a = allIndex[t], b = allIndex[t + 1], c = allIndex[t + 2];
    const owner = triangleOwner(a, b, c);
    if (owner >= 0) {
      if (!objectTriangles.has(owner)) objectTriangles.set(owner, []);
      objectTriangles.get(owner).push(t);
      continue;
    }
    roomTriangles.push(t);
    if (!(hidden[semantic[a]] && hidden[semantic[b]] && hidden[semantic[c]])) noWallTriangles.push(t);
  }
  fullIndex = pickTriangles(allIndex, roomTriangles);
  noWallIndex = pickTriangles(allIndex, noWallTriangles);
}

function buildObjects() {
  const up = new THREE.Vector3(...(meta.up || [0, 0, 1])).normalize();
  floorFrame.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
  scene.add(floorFrame);
  const toLocal = floorFrame.quaternion.clone().invert();
  const pos = geometry.getAttribute('position');
  const v = new THREE.Vector3();

  for (const [id, triangles] of objectTriangles) {
    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = min.clone().negate();
    const worldBox = new THREE.Box3();
    for (const t of triangles) {
      for (let k = 0; k < 3; k++) {
        v.fromBufferAttribute(pos, allIndex[t + k]);
        worldBox.expandByPoint(v);
        v.applyQuaternion(toLocal);
        min.min(v);
        max.max(v);
      }
    }
    // the object turns around its bottom centre
    const pivot = new THREE.Vector3((min.x + max.x) / 2, min.y, (min.z + max.z) / 2);
    const size = max.clone().sub(min);
    const holder = new THREE.Group();
    holder.position.copy(pivot);
    floorFrame.add(holder);

    // undoes floorFrame and holder, so the mesh keeps the room coordinates until moved
    const inner = new THREE.Group();
    inner.matrixAutoUpdate = false;
    inner.matrix.makeRotationFromQuaternion(toLocal)
      .premultiply(new THREE.Matrix4().makeTranslation(-pivot.x, -pivot.y, -pivot.z));
    holder.add(inner);

    const geo = new THREE.BufferGeometry();
    for (const name of ['position', 'color', 'normal']) geo.setAttribute(name, geometry.getAttribute(name));
    geo.setIndex(new THREE.BufferAttribute(pickTriangles(allIndex, triangles), 1));
    geo.boundingBox = worldBox;
    geo.boundingSphere = worldBox.getBoundingSphere(new THREE.Sphere());
    const objMesh = new THREE.Mesh(geo, mesh.material);
    objMesh.userData.id = id;
    inner.add(objMesh);

    const box = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)),
      new THREE.LineBasicMaterial({ color: 0xffcc33 }));
    box.position.set(0, size.y / 2, 0);
    box.visible = false;
    holder.add(box);

    objects.set(id, { holder, inner, mesh: objMesh, texMesh: null, pivot, size, box, worldBox, triangles });
  }
}

function addTexturedObjects() {
  const texAll = textured.geometry.index.array;
  for (const obj of objects.values()) {
    const geo = new THREE.BufferGeometry();
    for (const [name, attr] of Object.entries(textured.geometry.attributes)) geo.setAttribute(name, attr);
    geo.setIndex(new THREE.BufferAttribute(pickTriangles(texAll, obj.triangles), 1));
    geo.boundingBox = obj.worldBox;
    geo.boundingSphere = obj.mesh.geometry.boundingSphere;
    obj.texMesh = new THREE.Mesh(geo, textured.material);
    obj.inner.add(obj.texMesh);
  }
}

function putBack(obj) {
  obj.holder.position.copy(obj.restPosition);
  obj.holder.quaternion.copy(obj.restQuaternion);
}

function attachChildren() {
  floorFrame.updateMatrixWorld(true);
  for (const [child, parent] of parentOf) {
    if (objects.has(child) && objects.has(parent)) objects.get(parent).holder.attach(objects.get(child).holder);
  }
  for (const obj of objects.values()) {
    obj.restPosition = obj.holder.position.clone();
    obj.restQuaternion = obj.holder.quaternion.clone();
  }
}

function setMoveMode(mode) {
  transform.setMode(mode);
  transform.showX = mode === 'translate';
  transform.showY = mode === 'rotate';
  transform.showZ = mode === 'translate';
  document.getElementById('mode-move').classList.toggle('active', mode === 'translate');
  document.getElementById('mode-rotate').classList.toggle('active', mode === 'rotate');
  document.getElementById('move-help').textContent = mode === 'translate'
    ? 'Drag the arrows or the square between them to move it along the floor.'
    : 'Drag the ring to turn it.';
}

function whiteCopy(image) {
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < data.data.length; i += 4) {
    data.data[i] = data.data[i + 1] = data.data[i + 2] = 255;
  }
  ctx.putImageData(data, 0, 0);
  return new THREE.CanvasTexture(canvas);
}

async function loadPatches() {
  const loader = new THREE.TextureLoader();
  for (const p of meta.floor_patches) {
    const tex = await loader.loadAsync(`${dataUrl}/${p.image}`);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(p.corners.flat(), 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    geo.computeVertexNormals();
    // photo of the floor in RGB mode, plain floor colour in the other modes
    const photo = new THREE.MeshBasicMaterial({ map: tex, alphaTest: 0.5, side: THREE.DoubleSide });
    const plain = new THREE.MeshLambertMaterial({ map: whiteCopy(tex.image), alphaTest: 0.5, side: THREE.DoubleSide });
    const quad = new THREE.Mesh(geo, photo);
    quad.visible = document.getElementById('show-patches').checked;
    scene.add(quad);
    patches.set(p.id, { quad, photo, plain });
  }
  document.getElementById('patches-box').hidden = false;
  updatePatches();
}

function updatePatches() {
  const floor = meta.classes.find((c) => c.name === 'floor');
  for (const p of patches.values()) {
    if (state.mode === 'rgb') {
      p.quad.material = p.photo;
    } else {
      p.plain.color.setRGB(...(state.mode === 'semantic' && floor ? classColor(floor.id) : [0.55, 0.55, 0.55]));
      p.quad.material = p.plain;
    }
  }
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
  for (const obj of objects.values()) {
    obj.mesh.visible = !useTexture;
    if (obj.texMesh) obj.texMesh.visible = useTexture;
  }
}

async function loadTexture() {
  const gltf = await new GLTFLoader().loadAsync(`${dataUrl}/${meta.texture}`);
  gltf.scene.traverse((o) => { if (o.isMesh && !textured) textured = o; });
  if (!textured) return;
  const map = textured.material.map;
  if (map) map.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const texAll = textured.geometry.index.array;
  texFullIndex = pickTriangles(texAll, roomTriangles);
  texNoWallIndex = pickTriangles(texAll, noWallTriangles);
  scene.add(textured);
  addTexturedObjects();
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
  for (const obj of objects.values()) obj.box.visible = false;
  if (transform) transform.detach();

  const box = document.getElementById('selection');
  if (id === null) {
    box.hidden = true;
  } else {
    const inst = instanceById.get(id);
    const obj = objects.get(id);
    let size, center;
    if (obj) {
      // the size is measured along the floor and up, so it stays the same when the object turns
      size = obj.size.clone();
      center = obj.holder.localToWorld(new THREE.Vector3(0, size.y / 2, 0));
      obj.box.visible = true;
      transform.attach(obj.holder);
    } else {
      const min = new THREE.Vector3(...inst.bbox_min);
      const max = new THREE.Vector3(...inst.bbox_max);
      size = max.clone().sub(min);
      center = min.clone().add(max).multiplyScalar(0.5);
      bboxHelper = new THREE.Box3Helper(new THREE.Box3(min, max), 0xffcc33);
      scene.add(bboxHelper);
    }
    document.getElementById('move-box').hidden = !obj;
    box.hidden = false;
    document.getElementById('selection-info').innerHTML = `
      <table border="1">
        <tr><td>Class</td><td>${inst.class}</td></tr>
        <tr><td>Number</td><td>${inst.id}</td></tr>
        <tr><td>Vertices</td><td>${inst.n_vertices}</td></tr>
        <tr><td>Size, m</td><td>${size.x.toFixed(2)} x ${size.y.toFixed(2)} x ${size.z.toFixed(2)}</td></tr>
      </table>`;
    if (focus) {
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
    transform = new TransformControls(camera, renderer.domElement);
    transform.setSpace('local');
    transform.addEventListener('dragging-changed', (e) => { controls.enabled = !e.value; });
    transform.addEventListener('mouseDown', () => { gizmoClicked = true; });
    scene.add(transform.getHelper());
    setMoveMode('translate');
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

renderer.domElement.addEventListener('pointerdown', (e) => {
  downAt = [e.clientX, e.clientY];
  gizmoClicked = false;
});
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!mesh || !downAt) return;
  const moved = Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]);
  downAt = null;
  if (moved > 4 || gizmoClicked) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const pickable = [mesh, ...[...objects.values()].map((o) => o.mesh)];
  const hit = raycaster.intersectObjects(pickable, false)[0];
  if (!hit) {
    select(null);
    return;
  }
  if (hit.object.userData.id !== undefined) {
    select(hit.object.userData.id);
    return;
  }
  const { a, b, c } = hit.face;
  const ids = [owner[a], owner[b], owner[c]].filter((v) => v >= 0);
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
  updatePatches();
});
document.getElementById('mode-move').addEventListener('click', () => setMoveMode('translate'));
document.getElementById('mode-rotate').addEventListener('click', () => setMoveMode('rotate'));
document.getElementById('reset-object').addEventListener('click', () => {
  if (objects.has(state.selected)) putBack(objects.get(state.selected));
});
document.getElementById('reset-all').addEventListener('click', () => objects.forEach(putBack));
document.getElementById('show-patches').addEventListener('change', (e) => {
  patches.forEach((p) => { p.quad.visible = e.target.checked; });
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
  groupParts();
  buildIndices();
  applyWallVisibility();
  buildObjects();
  attachChildren();
  buildPanels();
  updateColors();
  setupCamera();
  statusEl.textContent = `${n} vertices, ${meta.instances.length} objects (click on an object to select or move it)`;
  if (meta.texture) {
    loadTexture().catch((err) => {
      console.error(err);
      statusEl.textContent = `texture failed to load: ${err.message}`;
    });
  }
  if (meta.floor_patches && meta.floor_patches.length) {
    loadPatches().catch((err) => {
      console.error(err);
      statusEl.textContent = `floor patches failed to load: ${err.message}`;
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
