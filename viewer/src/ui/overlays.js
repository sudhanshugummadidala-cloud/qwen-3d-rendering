/**
 * Real-estate UI overlays: minimap radar, room switcher and the realtor
 * contact card / lead form modal.
 */
import * as THREE from 'three';

export class Minimap {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.scale = 10;          // px per metre
    this.rooms = [];          // [{name,pos:[x,y,z]}]
    this.bounds = { w: 12, d: 9 };
  }

  setFloorplan(w, d) { this.bounds = { w, d }; }
  setRooms(rooms) { this.rooms = rooms || []; }

  /** Draw player position + camera FOV cone every frame. */
  draw(camera) {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.save();
    ctx.translate(W / 2, H / 2);

    // floor outline
    ctx.strokeStyle = '#3a4152'; ctx.lineWidth = 1.5;
    ctx.strokeRect(-this.bounds.w * this.scale / 2, -this.bounds.d * this.scale / 2,
      this.bounds.w * this.scale, this.bounds.d * this.scale);

    // room pins
    ctx.fillStyle = '#8fa0c0'; ctx.font = '9px sans-serif';
    for (const r of this.rooms) {
      const [x, , z] = r.pos;
      ctx.beginPath(); ctx.arc(x * this.scale, z * this.scale, 2.5, 0, 7); ctx.fill();
      ctx.fillText(r.name.split(' ')[0], x * this.scale + 4, z * this.scale + 3);
    }

    // player + view cone
    const px = camera.position.x * this.scale;
    const pz = camera.position.z * this.scale;
    const yaw = Math.atan2(
      -Math.sin(camera.rotation.y), -Math.cos(camera.rotation.y));
    ctx.rotate(yaw);
    const grad = ctx.createRadialGradient(px, pz, 0, px, pz, 46);
    grad.addColorStop(0, 'rgba(232,179,75,.55)');
    grad.addColorStop(1, 'rgba(232,179,75,0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(px, pz);
    ctx.arc(px, pz, 46, -Math.PI / 2 - 0.55, -Math.PI / 2 + 0.55);
    ctx.closePath(); ctx.fill();
    ctx.rotate(-yaw);
    ctx.fillStyle = '#e8b34b';
    ctx.beginPath(); ctx.arc(px, pz, 4, 0, 7); ctx.fill();
    ctx.restore();
  }
}

export function populateRoomSelect(select, rooms, onPick) {
  select.innerHTML = '';
  const ph = document.createElement('option');
  ph.textContent = 'Jump to room…'; ph.value = '';
  select.appendChild(ph);
  for (const r of rooms) {
    const o = document.createElement('option');
    o.value = r.id; o.textContent = r.name;
    select.appendChild(o);
  }
  select.onchange = () => {
    const r = rooms.find((x) => x.id === select.value);
    if (r && onPick) onPick(r);
    select.value = '';
  };
}

export function populateSceneSelect(select, scenes, onPick) {
  select.innerHTML = '';
  for (const s of scenes) {
    const o = document.createElement('option');
    o.value = s.id; o.textContent = s.name;
    select.appendChild(o);
  }
  select.onchange = () => onPick?.(select.value);
}

/** Lead-form modal; POSTs to /api/lead (realtor CRM sink). */
export function openLeadModal(rootEl, sceneId, onClose = () => {}) {
  rootEl.classList.add('open');
  rootEl.innerHTML = `
    <form id="lead-form" style="width:min(420px,92vw)">
      <div class="hud" style="position:static;padding:20px;display:flex;flex-direction:column;gap:10px">
        <h3 style="margin:0;color:var(--accent)">Request a viewing</h3>
        <input name="name" required placeholder="Full name*" style="padding:9px;border-radius:8px;border:1px solid #3a4152;background:#12151c;color:#fff"/>
        <input name="phone" placeholder="Phone" style="padding:9px;border-radius:8px;border:1px solid #3a4152;background:#12151c;color:#fff"/>
        <input name="email" type="email" placeholder="Email" style="padding:9px;border-radius:8px;border:1px solid #3a4152;background:#12151c;color:#fff"/>
        <textarea name="message" rows="3" placeholder="I'd love to tour this property…" style="padding:9px;border-radius:8px;border:1px solid #3a4152;background:#12151c;color:#fff"></textarea>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button type="button" id="lead-cancel" style="padding:8px 14px;border-radius:8px;border:1px solid #3a4152;background:transparent;color:#ccc;cursor:pointer">Cancel</button>
          <button type="submit" style="padding:8px 16px;border-radius:8px;border:none;background:var(--accent);color:#111;font-weight:700;cursor:pointer">Send to agent</button>
        </div>
        <div id="lead-status" style="font-size:12px;color:#8fa0c0"></div>
      </div>
    </form>`;
  const close = () => { rootEl.classList.remove('open'); rootEl.innerHTML = ''; onClose(); };
  rootEl.querySelector('#lead-cancel').onclick = close;
  rootEl.onclick = (e) => { if (e.target === rootEl) close(); };
  rootEl.querySelector('#lead-form').onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const payload = Object.fromEntries(fd.entries());
    payload.scene_id = sceneId;
    const status = rootEl.querySelector('#lead-status');
    try {
      const res = await fetch('/api/lead', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(String(res.status));
      status.textContent = '✓ Sent! The agent will call you shortly.';
      setTimeout(close, 1400);
    } catch (err) {
      status.textContent = 'Could not reach server — call the agent directly.';
    }
  };
}

export function setLoading(barEl, msgEl, pct, text) {
  if (barEl) barEl.style.width = `${Math.round(pct * 100)}%`;
  if (msgEl && text) msgEl.textContent = text;
}
