import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { TransformControls } from './vendor/TransformControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

const $ = (s) => document.querySelector(s);
const canvas = $('#stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color('#dcd6e6');
const camera = new THREE.PerspectiveCamera(24, 1, 0.1, 50);
const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.minDistance = 0.6;
orbit.maxDistance = 9;

const floor = new THREE.Mesh(new THREE.CircleGeometry(0.75, 96), new THREE.MeshBasicMaterial({ color: '#c9bfd9' }));
floor.rotation.x = -Math.PI / 2;
floor.position.y = -0.002;
scene.add(floor);

// ------------------------------------------------------------------ toon look
// The key light travels with the camera, so every side of the character is lit the way it was drawn
const light = { value: new THREE.Vector3(-0.42, 0.56, 0.72).normalize() };
// Shadow tint, outline colour, where the light/shadow edge falls, outline width in millimetres (0 = none)
const CLOTH = ['#dcd3ec', '#5d5468', -0.02, 1.5];
const SKIN = ['#f6dcd8', '#85686f', -0.12, 1.3];
const HAIR = ['#eadfe6', '#64555f', -0.2, 1.2];
const LOOK = {
  Face: ['#f6dcd8', '#6b5059', -0.55, 1.3], Skin: SKIN, Legs: SKIN, Neck: ['#f6dcd8', '#6b5059', -0.4, 1.3], Ears: ['#f6dcd8', '#6b5059', -0.5, 1.2],
  Hair: ['#eadfe6', '#75646c', -0.2, 0.95], HairTop: HAIR, HairUnder: ['#e6dcf0', '#64555f', 0, 0],
  Eyes: ['#ffffff', '', -2, 0], Lashes: ['#ffffff', '', -2, 0], LowerLashes: ['#ffffff', '', -2, 0], Brows: ['#ffffff', '', -2, 0], Mouth: ['#ffffff', '', -2, 0],
};
// Lashes and brows are drawn over the fringe, as in the character sheet: how far to pull them forward, in metres
const PULL = { Lashes: 0.03, Brows: 0.034 };

function toon(src) {
  const [shade, , edge] = LOOK[src.name] ?? CLOTH;
  const m = new THREE.MeshBasicMaterial({ name: src.name, map: src.map, color: src.color });
  if (m.map) m.map.anisotropy = 8;
  m.onBeforeCompile = (s) => {
    s.uniforms.uLight = light;
    s.uniforms.uShade = { value: new THREE.Color(shade) };
    s.uniforms.uEdge = { value: edge };
    s.uniforms.uPull = { value: PULL[src.name] ?? 0 };
    s.vertexShader = s.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vN; uniform float uPull;')
      .replace('#include <project_vertex>', `#include <project_vertex>
        vN = transformedNormal;
        if (uPull > 0.0) {
          vec4 q = projectionMatrix * vec4(mvPosition.xyz * (1.0 - uPull / length(mvPosition.xyz)), 1.0);
          gl_Position.z = q.z / q.w * gl_Position.w;
        }`);
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vN; uniform vec3 uLight, uShade; uniform float uEdge;')
      .replace('#include <map_fragment>', `#include <map_fragment>
        float ndl = dot(normalize(vN), uLight);
        diffuseColor.rgb *= mix(uShade, vec3(1.0), smoothstep(uEdge - 0.05, uEdge + 0.05, ndl));`);
  };
  m.customProgramCacheKey = () => 'toon';
  return m;
}

// Outline: a slightly inflated copy of the mesh, seen from the inside
function hull(name, geometry) {
  const [, color, , mm] = LOOK[name] ?? CLOTH;
  const own = !!geometry.getAttribute('_outline');       // real surface normals where shading normals were edited
  const m = new THREE.MeshBasicMaterial({ color, side: THREE.BackSide });
  m.onBeforeCompile = (s) => {
    s.uniforms.uWidth = { value: mm / 1000 };
    s.vertexShader = s.vertexShader
      .replace('#include <common>', `#include <common>\nuniform float uWidth;${own ? '\nattribute vec3 _outline;' : ''}`)
      .replace('#include <beginnormal_vertex>', own ? 'vec3 objectNormal = _outline;' : '#include <beginnormal_vertex>')
      .replace('#include <project_vertex>', `#include <project_vertex>
        mvPosition.xyz -= normalize(transformedNormal)   // three flips normals for BackSide
          * uWidth * clamp(-mvPosition.z / 4.0, 0.35, 1.6);
        gl_Position = projectionMatrix * mvPosition;`);
  };
  m.customProgramCacheKey = () => 'hull' + own;
  return m;
}

// ------------------------------------------------------------------ spring bones for the hair
class Spring {
  constructor(bone, stiffness, drag) {
    this.bone = bone;
    this.k = stiffness;
    this.drag = drag;
    this.rest = bone.quaternion.clone();
    const child = bone.children.find((c) => c.isBone);
    this.tip = child ? child.position.clone() : new THREE.Vector3(0, 0.09, 0);
    this.len = this.tip.length();
    this.axis = this.tip.clone().normalize();
    this.pos = null;
  }
  target(out) {
    this.bone.quaternion.copy(this.rest);
    this.bone.updateWorldMatrix(true, false);
    return out.copy(this.tip).applyMatrix4(this.bone.matrixWorld);
  }
  step(dt) {
    const goal = this.target(new THREE.Vector3());
    if (!this.pos) { this.pos = goal.clone(); this.prev = goal.clone(); return; }
    const head = new THREE.Vector3().setFromMatrixPosition(this.bone.matrixWorld);
    const h = Math.min(dt, 1 / 30);
    const vel = this.pos.clone().sub(this.prev).multiplyScalar(Math.exp(-this.drag * h));
    this.prev.copy(this.pos);
    this.pos.add(vel).addScaledVector(goal.clone().sub(this.pos), Math.min(1, this.k * h * h));
    this.pos.sub(head).setLength(this.len);
    // Keep the swing inside a cone so strands never cut through the head
    const dir = goal.clone().sub(head).normalize();
    const now = this.pos.clone().normalize();
    const ang = dir.angleTo(now), max = 0.38;
    if (ang > max) this.pos.copy(dir.lerp(now, max / ang)).setLength(this.len);
    this.pos.add(head);
    const inv = this.bone.matrixWorld.clone().invert();
    const local = this.pos.clone().applyMatrix4(inv).normalize();
    this.bone.quaternion.multiply(new THREE.Quaternion().setFromUnitVectors(this.axis, local));
  }
}

// ------------------------------------------------------------------ state
const NAMES = { Idle: '待机', Wave: '挥手', Walk: '走路', Dance: '跳舞' };
const on = { bones: false, pose: false, outline: true, wire: false, spin: false };
const hulls = [], toons = [], faces = [], springs = [], actions = {};
const face = { Smile: 0.25, MouthOpen: 0, Blink: 0 };
let mixer, helper, current, handles, picked, blinkAt = 2;

const gizmo = new TransformControls(camera, canvas);
gizmo.setMode('rotate');
gizmo.setSpace('local');
gizmo.setSize(0.6);
gizmo.addEventListener('dragging-changed', (e) => { orbit.enabled = !e.value; });
scene.add(gizmo.getHelper());

function frame(height = 1.62, centre = 0.8) {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  const room = Math.min(0.72, w / h * 1.25);
  const dist = height / 2 / Math.tan(THREE.MathUtils.degToRad(12)) / room;
  orbit.target.set(0, centre - 0.1, 0);
  camera.position.set(0.28 * dist, centre + 0.08 * dist, 0.95 * dist);
}
frame();
addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
});

function play(name, fade = 0.35) {
  const next = actions[name];
  if (!next) return;
  if (current && current !== next) next.reset().crossFadeFrom(current, fade, false);
  next.play();
  current = next;
  document.querySelectorAll('#clips button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.clip === name));
}

const MAJOR = /^(Hips|Spine|Chest|UpperChest|Neck|Head|(Left|Right)(Shoulder|UpperArm|LowerArm|Hand|UpperLeg|LowerLeg|Foot|Toes|(Thumb|Index|Middle|Ring|Little)1))$/;

function addHandles(root) {
  handles = new THREE.Group();
  root.traverse((b) => {
    if (!b.isBone || !MAJOR.test(b.name)) return;
    const small = /\d$/.test(b.name);
    const dot = new THREE.Mesh(new THREE.SphereGeometry(small ? 0.007 : 0.015, 16, 12),
      new THREE.MeshBasicMaterial({ color: '#6d4fae', depthTest: false, transparent: true, opacity: 0.85 }));
    dot.renderOrder = 10;
    dot.userData.bone = b;
    handles.add(dot);
  });
  handles.visible = false;
  scene.add(handles);
}

// Blender-style octahedral bones, drawn on top of the character
function addBones(root) {
  helper = new THREE.Group();
  const geo = new THREE.OctahedronGeometry(1);
  const p = geo.attributes.position;
  for (let i = 0; i < p.count; i++) p.setXYZ(i, p.getX(i) * 0.09, p.getY(i) > 0.5 ? 1 : p.getY(i) < -0.5 ? 0 : 0.14, p.getZ(i) * 0.09);
  root.traverse((b) => {
    if (!b.isBone) return;
    for (const c of b.children) {
      if (!c.isBone || (b.name === 'Head') || (b.name === 'Hips' && c.name !== 'Spine') || (b.name === 'UpperChest' && c.name !== 'Neck')) continue;
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: /Hair/.test(b.name) ? '#ff7aa8' : '#7b52d6', depthTest: false, transparent: true, opacity: 0.55 }));
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: '#2f1a63', depthTest: false, transparent: true })));
      m.renderOrder = 8;
      m.children[0].renderOrder = 9;
      m.userData = { a: b, b: c };
      helper.add(m);
    }
  });
  helper.visible = false;
  scene.add(helper);
}
const UP = new THREE.Vector3(0, 1, 0);
function placeBones() {
  const a = new THREE.Vector3(), d = new THREE.Vector3();
  for (const m of helper.children) {
    a.setFromMatrixPosition(m.userData.a.matrixWorld);
    d.setFromMatrixPosition(m.userData.b.matrixWorld).sub(a);
    const l = d.length();
    m.position.copy(a);
    m.scale.setScalar(l);
    m.quaternion.setFromUnitVectors(UP, d.divideScalar(l));
  }
}

const ray = new THREE.Raycaster();
let down;
canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
canvas.addEventListener('pointerup', (e) => {
  if (!on.pose || !down || gizmo.dragging || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
  ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), camera);
  const hit = ray.intersectObjects(handles.children)[0];
  if (!hit) return;
  picked?.material.color.set('#6d4fae');
  picked = hit.object;
  picked.material.color.set('#ff7aa8');
  gizmo.attach(picked.userData.bone);
  $('#hint').textContent = `正在旋转 ${picked.userData.bone.name}，拖动彩色圆环`;
});

function toggle(key, value = !on[key]) {
  on[key] = value;
  $(`[data-toggle="${key}"]`).setAttribute('aria-pressed', value);
  if (key === 'outline') hulls.forEach((h) => { h.visible = value; });
  if (key === 'wire') toons.forEach((m) => { m.wireframe = value; });
  if (key === 'bones') { helper.visible = value; placeBones(); }
  if (key === 'spin') orbit.autoRotate = value;
  if (key === 'pose') {
    handles.visible = value;
    $('#hint').textContent = value ? '动作已暂停。点一个圆点选中关节，再拖动圆环旋转' : '拖动旋转，滚轮缩放';
    if (!value) { gizmo.detach(); picked?.material.color.set('#6d4fae'); picked = null; }
  }
}
document.querySelectorAll('[data-toggle]').forEach((b) => b.addEventListener('click', () => helper && toggle(b.dataset.toggle)));
for (const k of ['Smile', 'MouthOpen']) $('#' + k).addEventListener('input', (e) => { face[k] = +e.target.value; });

function tick(dt) {
  if (!on.pose) mixer.update(dt);
  blinkAt -= dt;
  face.Blink = blinkAt < 0 ? Math.sin(Math.min(1, -blinkAt / 0.16) * Math.PI) : 0;
  if (blinkAt < -0.16) blinkAt = 1.8 + Math.random() * 3;
  applyFace();
  scene.updateMatrixWorld(true);
  springs.forEach((s) => s.step(dt));
  if (on.bones) placeBones();
  if (on.pose) handles.children.forEach((d) => d.position.setFromMatrixPosition(d.userData.bone.matrixWorld));
}
function applyFace() {
  for (const m of faces) for (const k in face) {
    const i = m.morphTargetDictionary[k];
    if (i !== undefined) m.morphTargetInfluences[i] = face[k];
  }
}
function render() {
  camera.updateMatrixWorld();
  renderer.render(scene, camera);
}

new GLTFLoader().load('character.glb', (gltf) => {
  const root = gltf.scene;
  const skins = [];
  root.traverse((o) => { if (o.isSkinnedMesh) skins.push(o); });
  for (const o of skins) {
    const name = o.material.name;
    o.material = toon(o.material);
    o.frustumCulled = false;
    toons.push(o.material);
    if (o.morphTargetDictionary) faces.push(o);
    if (!(LOOK[name] ?? CLOTH)[3]) continue;
    const h = new THREE.SkinnedMesh(o.geometry, hull(name, o.geometry));
    h.bind(o.skeleton, o.bindMatrix);
    h.frustumCulled = false;
    o.parent.add(h);
    hulls.push(h);
  }
  scene.add(root);
  addBones(root);
  addHandles(root);
  mixer = new THREE.AnimationMixer(root);
  for (const clip of gltf.animations) {
    clip.tracks = clip.tracks.filter((t) => !/Hair/.test(t.name));    // hair is simulated instead
    actions[clip.name] = mixer.clipAction(clip);
  }
  for (const name of Object.keys(NAMES)) {
    const b = document.createElement('button');
    b.textContent = NAMES[name];
    b.dataset.clip = name;
    b.addEventListener('click', () => { if (on.pose) toggle('pose', false); play(name); });
    $('#clips').append(b);
  }
  root.traverse((b) => {
    if (b.isBone && /Hair/.test(b.name)) springs.push(new Spring(b, /Tail/.test(b.name) ? 150 : 260, /Tail/.test(b.name) ? 5 : 8));
  });
  springs.sort((a, b) => /Tip/.test(a.bone.name) - /Tip/.test(b.bone.name));
  play('Idle');
  $('#status').textContent = '';
  window.viewer = { THREE, scene, camera, orbit, renderer, mixer, actions, play, tick, render, toggle, face, applyFace, springs, root };
  if (new URLSearchParams(location.search).has('still')) return;     // ?still: no render loop, for scripted screenshots
  const clock = new THREE.Timer();
  renderer.setAnimationLoop((t) => {
    clock.update(t);
    const dt = Math.min(clock.getDelta(), 0.1);
    orbit.update(dt);
    tick(dt);
    render();
  });
}, undefined, (e) => { $('#status').textContent = '模型载入失败，请刷新重试'; console.error(e); });
