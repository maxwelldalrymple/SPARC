// The axis gizmo in the corner, like Blender's: three coloured axes that turn with the camera. Click a ball to
// look straight along that axis (X, Y, Z or the opposite side); drag anywhere on it to turn the view around
// what you're looking at, the same way dragging in the scene does.

import * as THREE from "three";

const SIZE = 96; // css px
const AXES = [
  { dir: new THREE.Vector3(1, 0, 0), color: "#ff5c6c", label: "X" },
  { dir: new THREE.Vector3(0, 1, 0), color: "#7bd37b", label: "Y" },
  { dir: new THREE.Vector3(0, 0, 1), color: "#5c9dff", label: "Z" },
];
const DRAG_SPEED = 0.012; // radians per px
const EPS = 1e-4; // straight up or down would leave no "up" direction for the view; stop just short of it

export class AxisGizmo {
  // camera, controls (OrbitControls), lookAlong(direction): glide the camera to view from that direction
  constructor(camera, controls, lookAlong) {
    this.camera = camera;
    this.controls = controls;
    this.lookAlong = lookAlong;
    this.canvas = document.createElement("canvas");
    this.canvas.id = "axis-gizmo";
    this.canvas.dataset.tip = "Click X, Y or Z to look straight along that axis (the plain balls: from the other side). Drag to turn the view.";
    document.body.appendChild(this.canvas);
    this.balls = [];
    this.hover = null;
    this.dragged = false;

    this.canvas.addEventListener("pointerdown", (ev) => {
      this.canvas.setPointerCapture(ev.pointerId);
      this.drag = { x: ev.clientX, y: ev.clientY };
      this.dragged = false;
    });
    this.canvas.addEventListener("pointermove", (ev) => {
      if (this.drag) {
        const dx = ev.clientX - this.drag.x, dy = ev.clientY - this.drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 2) this.dragged = true;
        if (this.dragged) this.orbit(dx, dy);
        this.drag = { x: ev.clientX, y: ev.clientY };
      } else {
        this.hover = this.ballAt(ev);
      }
    });
    this.canvas.addEventListener("pointerup", (ev) => {
      const ball = !this.dragged && this.ballAt(ev);
      this.drag = null;
      if (ball) this.lookAlong(ball.dir.clone());
    });
    this.canvas.addEventListener("pointerleave", () => { this.hover = null; });
  }

  // turn the camera around the point it looks at: sideways drag spins around the vertical, up/down tilts
  orbit(dx, dy) {
    const target = this.controls.target;
    const offset = this.camera.position.clone().sub(target);
    const s = new THREE.Spherical().setFromVector3(offset);
    s.theta -= dx * DRAG_SPEED;
    s.phi = THREE.MathUtils.clamp(s.phi - dy * DRAG_SPEED, EPS, Math.PI - EPS);
    this.camera.position.copy(target).add(new THREE.Vector3().setFromSpherical(s));
    this.camera.lookAt(target);
    this.controls.update();
  }

  ballAt(ev) {
    const r = this.canvas.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    let best = null;
    for (const b of this.balls) { // front-most first
      if (Math.hypot(x - b.x, y - b.y) <= b.r + 2 && (!best || b.z > best.z)) best = b;
    }
    return best;
  }

  // redraw for the camera's current orientation (every frame)
  update() {
    const ratio = window.devicePixelRatio || 1;
    if (this.canvas.width !== SIZE * ratio) {
      this.canvas.width = this.canvas.height = SIZE * ratio;
      this.canvas.style.width = this.canvas.style.height = `${SIZE}px`;
    }
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, SIZE, SIZE);
    const c = SIZE / 2, len = SIZE / 2 - 14;
    ctx.fillStyle = this.drag || this.hover ? "rgba(255, 255, 255, 0.08)" : "rgba(255, 255, 255, 0.03)";
    ctx.beginPath();
    ctx.arc(c, c, SIZE / 2 - 1, 0, Math.PI * 2);
    ctx.fill();

    // each axis in camera space: x right, y up, z toward the viewer
    const toView = this.camera.quaternion.clone().invert();
    this.balls = [];
    for (const a of AXES) {
      for (const sign of [1, -1]) {
        const v = a.dir.clone().multiplyScalar(sign).applyQuaternion(toView);
        this.balls.push({ dir: a.dir.clone().multiplyScalar(sign), x: c + v.x * len, y: c - v.y * len, z: v.z,
          r: sign > 0 ? 9 : 6, color: a.color, label: sign > 0 ? a.label : "", positive: sign > 0 });
      }
    }
    this.balls.sort((p, q) => p.z - q.z); // far ones first, so near ones draw on top
    for (const b of this.balls) {
      if (b.positive) {
        ctx.strokeStyle = b.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(c, c);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
      ctx.globalAlpha = b.z < -0.2 ? 0.55 : 1; // pointing away: dimmer
      ctx.fillStyle = b.positive ? b.color : "rgba(0, 0, 0, 0)";
      ctx.strokeStyle = b.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(b.x, b.y, b.r + (this.hover === b ? 1.5 : 0), 0, Math.PI * 2);
      if (b.positive) ctx.fill();
      else {
        ctx.fillStyle = "rgba(20, 24, 32, 0.9)";
        ctx.fill();
        ctx.stroke();
      }
      if (b.label) {
        ctx.fillStyle = "#0b0d12";
        ctx.font = "bold 10px -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(b.label, b.x, b.y + 0.5);
      }
      ctx.globalAlpha = 1;
    }
  }
}
