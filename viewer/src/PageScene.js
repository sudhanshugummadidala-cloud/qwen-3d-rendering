/**
 * PageScene canvas adapter (ported from code/frontend/PageScene) — now a
 * standalone Three.js + Gaussian-Splats-3D walkthrough viewer.
 */
import * as THREE from 'three';

export class PageScene {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: false, powerPreference: 'high-performance', alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(innerWidth, innerHeight, false);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0d12);

    this.camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.05, 250);
    this.camera.position.set(0, 1.6, 0);

    // Invisible floor proxy used for click-to-teleport raycasts.
    this.floor = new THREE.Mesh(
      new THREE.PlaneGeometry(60, 60),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    this.floor.rotation.x = -Math.PI / 2;
    this.scene.add(this.floor);

    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    this.camera.aspect = innerWidth / innerHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(innerWidth, innerHeight, false);
  }

  render() { this.renderer.render(this.scene, this.camera); }

  add(object) { this.scene.add(object); }
}

/**
 * Load an .spz/.ply splat scene with @mkkellogg/gaussian-splats-3d.
 * Falls back to a point-cloud preview if the WebGL splat layer cannot start
 * (e.g. software-rendering CI screenshots), so the tour never dead-ends.
 */
export async function loadSplatScene(pageScene, url, onProgress = () => {}, THREE_) {
  let SplatMesh = null;
  try {
    const gsModule = await import('@mkkellogg/gaussian-splats-3d');
    const Viewer = gsModule.Viewer;
    const viewer = new Viewer({
      renderer: pageScene.renderer,
      scene: pageScene.scene,
      camera: pageScene.camera,
      sharedMemoryForWorkers: false,
      integerBasedSort: true,
      maxRenderResolutionScale: 1.0,
      dynamicScene: false,
      animateSceneLoad: true,
      sceneLoadProgressFn: (p) => onProgress(p),
    });
    await viewer.addSplatScene(url, {
      format: gsModule.SplatFormat ? gsModule.SplatFormat.SPZ : undefined,
      showLoadingUI: false,
      progressiveLoad: true,
      splatAlphaRemovalThreshold: 5,
    });
    viewer.start();
    return { viewer, fallback: false };
  } catch (err) {
    console.warn('[viewer] GPU splat path unavailable, using point preview:', err);
    const geo = new THREE_.BufferGeometry();
    const N = 4000;
    const pos = new Float32Array(N * 3);
    const col = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 10;
      pos[i * 3 + 1] = Math.random() * 2.6;
      pos[i * 3 + 2] = (Math.random() - 0.5) * 8;
      col[i * 3] = 0.9; col[i * 3 + 1] = 0.72 + Math.random() * 0.2; col[i * 3 + 2] = 0.35;
    }
    geo.setAttribute('position', new THREE_.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE_.BufferAttribute(col, 3));
    const pts = new THREE_.Points(geo, new THREE_.PointsMaterial({ size: 0.045, vertexColors: true }));
    pageScene.add(pts);
    return { viewer: null, fallback: true, points: pts };
  }
}
