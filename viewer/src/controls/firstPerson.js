/**
 * First-person controls for the digital-twin walkthrough.
 *
 *  - WASD / Arrow keys + Pointer-Lock mouse look (eye height 1.6 m)
 *  - Click-to-Teleport: glides to a picked floor point
 *  - Smooth wheel zoom (FOV easing) for close-up material inspection
 *  - Mobile dual-thumb virtual joysticks (left = walk, right = look)
 */
import * as THREE from 'three';

const EYE_HEIGHT = 1.6;
const WALK_SPEED = 2.2;      // m/s
const GLIDE_SPEED = 3.5;     // m/s for teleport glide
const ZOOM_MIN_FOV = 25;
const ZOOM_MAX_FOV = 75;

export class FirstPersonControls {
  /** @param {THREE.PerspectiveCamera} camera @param {HTMLElement} dom */
  constructor(camera, dom) {
    this.camera = camera;
    this.dom = dom;
    this.enabled = true;
    this.teleportMode = false;

    this.yaw = 0;
    this.pitch = 0;
    this.velocity = new THREE.Vector3();
    this.keys = {};
    this.glideTarget = null;   // THREE.Vector3 | null
    this.floorY = 0;

    this._joystick = { move: { x: 0, y: 0 }, look: { x: 0, y: 0 } };
    this._locked = false;
    this._bind();
  }

  _bind() {
    window.addEventListener('keydown', (e) => { this.keys[e.code] = true; });
    window.addEventListener('keyup', (e) => { this.keys[e.code] = false; });

    this.dom.addEventListener('click', () => {
      if (!this._isTouch() && !this._locked) this.dom.requestPointerLock?.();
    });
    document.addEventListener('pointerlockchange', () => {
      this._locked = document.pointerLockElement === this.dom;
    });
    document.addEventListener('mousemove', (e) => {
      if (!this._locked || !this.enabled) return;
      this.yaw -= e.movementX * 0.0022;
      this.pitch -= e.movementY * 0.0022;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch));
    });

    // Smooth zoom: target FOV eased in update()
    this.targetFov = this.camera.fov;
    this.dom.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.targetFov = Math.max(ZOOM_MIN_FOV,
        Math.min(ZOOM_MAX_FOV, this.targetFov + e.deltaY * 0.03));
    }, { passive: false });
  }

  _isTouch() {
    return matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;
  }

  /** Called by JoystickManager with normalised stick vectors. */
  setJoystick(which, x, y) { this._joystick[which] = { x, y }; }

  /** Start a smooth glide to a world position (from floor raycast). */
  teleportTo(vec3) { this.glideTarget = vec3.clone(); this.glideTarget.y = this.floorY + EYE_HEIGHT; }

  snapTo(pos, yaw = this.yaw) {
    this.camera.position.set(pos.x, this.floorY + EYE_HEIGHT, pos.z);
    this.yaw = yaw; this.glideTarget = null;
  }

  update(dt) {
    if (!this.enabled) return;
    const k = this.keys, j = this._joystick.move;
    let fwd = 0, strafe = 0;
    if (k.KeyW || k.ArrowUp) fwd += 1;
    if (k.KeyS || k.ArrowDown) fwd -= 1;
    if (k.KeyA || k.ArrowLeft) strafe -= 1;
    if (k.KeyD || k.ArrowRight) strafe += 1;
    fwd += -j.y; strafe += j.x;
    fwd = Math.max(-1, Math.min(1, fwd));
    strafe = Math.max(-1, Math.min(1, strafe));

    // Touch look joystick
    this.yaw -= this._joystick.look.x * dt * 2.2;
    this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - this._joystick.look.y * dt * 2.2));

    const dir = new THREE.Vector3(strafe, 0, -fwd)
      .applyAxisAngle(new THREE.Vector3(0, 1, 0), this.yaw);
    if (dir.lengthSq() > 1e-6) dir.normalize().multiplyScalar(WALK_SPEED);
    this.velocity.lerp(dir, 1 - Math.exp(-12 * dt));

    if (this.glideTarget) {
      const to = this.glideTarget.clone().sub(this.camera.position); to.y = 0;
      const dist = to.length();
      if (dist < 0.05) { this.glideTarget = null; }
      else {
        const step = Math.min(dist, GLIDE_SPEED * dt * (1 + dist));
        this.camera.position.add(to.normalize().multiplyScalar(step));
      }
    } else {
      this.camera.position.addScaledVector(this.velocity, dt);
    }
    this.camera.position.y = this.floorY + EYE_HEIGHT;

    const lj = this._joystick.look;
    void lj;
    this.camera.rotation.order = 'YXZ';
    this.camera.rotation.set(this.pitch, this.yaw, 0);

    // ease FOV
    this.camera.fov += (this.targetFov - this.camera.fov) * Math.min(1, dt * 8);
    this.camera.updateProjectionMatrix();
  }
}

/** Dual-thumb virtual joysticks for mobile. */
export class JoystickManager {
  /** @param {FirstPersonControls} controls @param {HTMLElement} layer */
  constructor(controls, layer) {
    this.controls = controls;
    this.layer = layer;
    this.sticks = [];
    if (!('ontouchstart' in window)) return;
    document.body.classList.add('touch');
    layer.style.pointerEvents = 'auto';
    ['left', 'right'].forEach((side, i) => {
      const el = document.createElement('div');
      Object.assign(el.style, {
        position: 'fixed', bottom: '24px', [side]: '24px', width: '120px', height: '120px',
        borderRadius: '50%', background: 'rgba(255,255,255,.06)',
        border: '1px solid rgba(255,255,255,.15)', touchAction: 'none', zIndex: 9,
      });
      const knob = document.createElement('div');
      Object.assign(knob.style, {
        position: 'absolute', left: '38px', top: '38px', width: '44px', height: '44px',
        borderRadius: '50%', background: 'rgba(232,179,75,.85)', transition: 'transform .05s',
      });
      el.appendChild(knob); layer.appendChild(el);
      const which = i === 0 ? 'move' : 'look';
      const state = { id: null, cx: 60, cy: 60 };
      el.addEventListener('touchstart', (e) => {
        const t = e.changedTouches[0]; state.id = t.identifier;
        const r = el.getBoundingClientRect(); state.cx = r.left + 60; state.cy = r.top + 60;
        e.preventDefault();
      }, { passive: false });
      el.addEventListener('touchmove', (e) => {
        for (const t of e.changedTouches) {
          if (t.identifier !== state.id) continue;
          let dx = (t.clientX - state.cx) / 50, dy = (t.clientY - state.cy) / 50;
          const l = Math.hypot(dx, dy); if (l > 1) { dx /= l; dy /= l; }
          knob.style.transform = `translate(${dx * 30}px, ${dy * 30}px)`;
          controls.setJoystick(which, dx, dy);
        }
        e.preventDefault();
      }, { passive: false });
      const end = (e) => {
        for (const t of e.changedTouches) if (t.identifier === state.id) {
          state.id = null; knob.style.transform = '';
          controls.setJoystick(which, 0, 0);
        }
      };
      el.addEventListener('touchend', end); el.addEventListener('touchcancel', end);
      this.sticks.push(el);
    });
  }
}
