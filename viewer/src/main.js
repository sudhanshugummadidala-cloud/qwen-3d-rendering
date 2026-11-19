/**
 * Entry point — wires PageScene + first-person controls + real-estate UI.
 *
 * Runs against the FastAPI engine server (same origin) or any static host
 * exposing /api/scenes + /scenes/<id>/<file>.spz. A ?scene=<id> query param
 * and ?spz=<url> override are supported for embedded client previews.
 */
import * as THREE from 'three';
import { PageScene, loadSplatScene } from './PageScene.js';
import { FirstPersonControls, JoystickManager } from './controls/firstPerson.js';
import {
  Minimap, populateRoomSelect, populateSceneSelect, openLeadModal, setLoading,
} from './ui/overlays.js';

const $ = (sel) => document.querySelector(sel);
const params = new URLSearchParams(location.search);

const barEl = $('#load-bar');
const msgEl = $('#load-msg');

async function api(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json();
}

async function boot() {
  const page = new PageScene($('#app-canvas'));
  const controls = new FirstPersonControls(page.camera, $('#app-canvas'));
  new JoystickManager(controls, $('#joystick-layer'));
  const minimap = new Minimap($('#minimap-canvas'));

  // ---- scene discovery ----------------------------------------------------
  let scenes = [];
  try {
    scenes = await api('/api/scenes');
  } catch {
    scenes = [];
  }
  if (!scenes.length && params.get('spz')) {
    scenes = [{ id: 'custom', name: 'Custom Tour', spz_url: params.get('spz'), rooms: [] }];
  }
  if (!scenes.length) {
    setLoading(barEl, msgEl, 1, 'No scenes yet — run `python run.py --input <photos> --launch`');
    setTimeout(() => $('#loading').style.display = 'none', 2500);
    startLoop();
    return;
  }

  let currentId = params.get('scene') || scenes[0].id;
  populateSceneSelect($('#scene-select'), scenes, async (id) => {
    currentId = id;
    await loadScene(id);
  });

  async function loadScene(id) {
    let scene;
    try {
      scene = await api(`/api/scene/${encodeURIComponent(id)}`);
    } catch {
      scene = scenes.find((s) => s.id === id) || scenes[0];
    }
    setLoading(barEl, msgEl, 0.05, `loading “${scene.name}”…`);
    if (scene.spz_url) {
      const url = scene.spz_url.startsWith('http')
        ? scene.spz_url : new URL(scene.spz_url, location.origin).href;
      await loadSplatScene(page, url, (p) => setLoading(barEl, msgEl, 0.05 + p * 0.9,
        `streaming splats… ${(p * 100) | 0}%`), THREE);
    }
    const rooms = scene.rooms || [];
    minimap.setRooms(rooms);
    if (scene.meta?.floorplan) minimap.setFloorplan(scene.meta.floorplan.width_m, scene.meta.floorplan.depth_m);
    populateRoomSelect($('#room-select'), rooms, (r) => {
      controls.snapTo({ x: r.pos[0], y: r.pos[1], z: r.pos[2] }, r.yaw ?? controls.yaw);
    });
    if (scene.meta?.camera_start) {
      const cs = scene.meta.camera_start;
      controls.snapTo({ x: cs.pos[0], y: cs.pos[1], z: cs.pos[2] }, cs.yaw ?? 0);
    }
    setLoading(barEl, msgEl, 1, 'ready');
    setTimeout(() => { $('#loading').style.display = 'none'; }, 350);
  }

  // ---- teleport picking ---------------------------------------------------
  const ray = new THREE.Raycaster();
  let teleportArmed = true;   // floor-click glide is on by default
  $('#btn-teleport-mode').onclick = (e) => {
    teleportArmed = !teleportArmed;
    e.currentTarget.style.outline = teleportArmed ? '1px solid var(--accent)' : '';
  };
  $('#app-canvas').addEventListener('dblclick', (ev) => {
    if (!teleportArmed) return;
    const ndc = new THREE.Vector2(
      (ev.clientX / innerWidth) * 2 - 1, -(ev.clientY / innerHeight) * 2 + 1);
    ray.setFromCamera(ndc, page.camera);
    const hit = ray.intersectObject(page.floor)[0];
    if (hit) controls.teleportTo(hit.point);
  });

  // ---- contact card / lead modal -----------------------------------------
  $('#btn-lead').onclick = () => openLeadModal($('#modal-root'), currentId);
  $('#btn-contact').onclick = () => openLeadModal($('#modal-root'), currentId);

  await loadScene(currentId);

  // ---- main loop ----------------------------------------------------------
  function startLoop() {
    let last = performance.now();
    requestAnimationFrame(function tick(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      controls.update(dt);
      minimap.draw(page.camera);
      page.render();
      requestAnimationFrame(tick);
    });
  }
  startLoop();
}

boot().catch((err) => {
  console.error(err);
  setLoading(null, msgEl, 1, `viewer error: ${err.message}`);
});
