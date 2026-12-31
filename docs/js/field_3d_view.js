// Synchronized dual 3D polyhedral PIV viewport:
// Left = Baseline (Unconstrained or Tangential only), Right = Proposed (Div-Free Tangential).
// Renders RdBu face leakage, 3D laser-sheet PIV slice quiver, comet-streak PTV tracers with
// face breach spheres, and a deforming icosphere droplet tracking exact V(t)/V0.

import {
  advectParcel3D,
  createIcosphereParcel3D,
  pointInside3D,
  segmentFaceExit3D,
  slicePolyhedronPlane3D,
} from './field_3d.js';
import { escapeColor, makeRng, pivSpeedColor, prepCanvas } from './ui.js';

function rdBuColor(val, vmax, alpha) {
  const s = Math.max(-1, Math.min(1, val / Math.max(vmax, 1e-6)));
  let r, g, b;
  if (s >= 0) {
    r = 246;
    g = Math.round(246 - 180 * s);
    b = Math.round(246 - 185 * s);
  } else {
    const u = -s;
    r = Math.round(246 - 190 * u);
    g = Math.round(246 - 135 * u);
    b = 246;
  }
  return `rgba(${r},${g},${b},${alpha})`;
}

export function createField3DView(baseCanvas, propCanvas, { getState, getData, onTelemetry }) {
  let yaw = 0.68;
  let pitch = 0.36;
  let zoom = 1.0;
  let dragging = false;
  let lastMouse = null;

  let particlesBase = [];
  let particlesProp = [];
  let parcelBase = null;
  let parcelProp = null;
  let cycleStep = 0;
  let sliceCacheKey = '';
  let sliceCache = null;

  function makeSeeds(poly, seedVal) {
    const rng = makeRng(331 + seedVal * 37 + poly.id.charCodeAt(0) * 19);
    const seeds = [];
    let guard = 0;
    // Mix of near-wall shell seeds (exposes wall departure!) and interior seeds
    while (seeds.length < 36 && guard++ < 8000) {
      const p = [
        poly.center[0] + (rng() * 1.9 - 0.95) * poly.half[0],
        poly.center[1] + (rng() * 1.9 - 0.95) * poly.half[1],
        poly.center[2] + (rng() * 1.9 - 0.95) * poly.half[2],
      ];
      if (!pointInside3D(poly, p[0], p[1], p[2], -0.02 * poly.radius)) continue;
      if (seeds.length < 22) {
        // Near-wall shell: keep closest face within 0.24 * radius
        let minD = Infinity;
        for (const f of poly.faces) {
          const d = f.c0 - (f.normal[0] * p[0] + f.normal[1] * p[1] + f.normal[2] * p[2]);
          if (d < minD) minD = d;
        }
        if (minD > 0.24 * poly.radius) continue;
      }
      seeds.push(p);
    }
    return seeds;
  }

  function resetSimulation() {
    const data = getData();
    if (!data?.poly) return;
    const { poly } = data;
    const f3 = getState().field3d;
    const seeds = makeSeeds(poly, f3.seed);
    const mk = () => seeds.map((p) => ({
      seed: p.slice(),
      pos: p.slice(),
      trail: [p.slice()],
      escaped: false,
      escapePt: null,
      outAge: 0,
      speed: 0,
    }));
    particlesBase = mk();
    particlesProp = mk();
    parcelBase = createIcosphereParcel3D(poly.parcelSeed, poly.parcelRadius, 2, poly);
    parcelProp = createIcosphereParcel3D(poly.parcelSeed, poly.parcelRadius, 2, poly);
    cycleStep = 0;
    sliceCacheKey = '';
    emitTelemetry();
  }

  function emitTelemetry() {
    if (!onTelemetry) return;
    onTelemetry({
      baseEscapes: particlesBase.filter((p) => p.escaped).length,
      propEscapes: particlesProp.filter((p) => p.escaped).length,
      totalTracers: particlesProp.length,
      baseVolRatio: parcelBase?.volumeRatio ?? 1,
      propVolRatio: parcelProp?.volumeRatio ?? 1,
      baseParcelBreached: parcelBase?.breachedCount ?? 0,
      propParcelBreached: parcelProp?.breachedCount ?? 0,
      cycleStep,
    });
  }

  function step() {
    const data = getData();
    if (!data?.poly) return;
    const { poly, baseFit, propFit } = data;
    const rms = Math.max(0.25, propFit.rmsSpeed || baseFit.rmsSpeed || 1);
    const dt = (0.016 * poly.radius) / rms;

    const advanceTracers = (plist, model) => {
      if (model.dim === 0) return;
      for (const pt of plist) {
        const last = pt.pos;
        const k1 = model.evalVelocity(last);
        const k2 = model.evalVelocity([last[0] + 0.5 * dt * k1[0], last[1] + 0.5 * dt * k1[1], last[2] + 0.5 * dt * k1[2]]);
        const k3 = model.evalVelocity([last[0] + 0.5 * dt * k2[0], last[1] + 0.5 * dt * k2[1], last[2] + 0.5 * dt * k2[2]]);
        const k4 = model.evalVelocity([last[0] + dt * k3[0], last[1] + dt * k3[1], last[2] + dt * k3[2]]);
        const nxt = [
          last[0] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
          last[1] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
          last[2] + (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
        ];
        pt.speed = Math.hypot(k1[0], k1[1], k1[2]);

        const wasIn = !pt.escaped;
        const isOut = !pointInside3D(poly, nxt[0], nxt[1], nxt[2], 6e-4 * poly.radius);
        if (wasIn && isOut) {
          pt.escaped = true;
          const exit = segmentFaceExit3D(poly, last, nxt);
          pt.escapePt = exit.point || nxt.slice();
        }
        if (pt.escaped) {
          pt.outAge++;
          const distOut = Math.hypot(nxt[0] - poly.center[0], nxt[1] - poly.center[1], nxt[2] - poly.center[2]);
          if (distOut > 1.7 * poly.radius || pt.outAge > 95) continue;
        }
        pt.pos = nxt;
        pt.trail.push(nxt);
        if (pt.trail.length > 26) pt.trail.shift();
      }
    };

    advanceTracers(particlesBase, baseFit);
    advanceTracers(particlesProp, propFit);

    if (cycleStep < 80) {
      const dtP = 0.0085 * poly.radius;
      if (baseFit.dim > 0) advectParcel3D(parcelBase, baseFit.evalVelocity, poly, dtP);
      if (propFit.dim > 0) advectParcel3D(parcelProp, propFit.evalVelocity, poly, dtP);
    }
    cycleStep++;
    if (cycleStep >= 135) {
      resetSimulation();
    } else {
      emitTelemetry();
    }
  }

  function getSlice(poly, f3) {
    if (f3.sliceAxis === 'none') return null;
    const axis = f3.sliceAxis === 'x' ? 0 : f3.sliceAxis === 'y' ? 1 : 2;
    const key = `${poly.id}|${axis}|${f3.slicePos.toFixed(2)}`;
    if (key !== sliceCacheKey) {
      sliceCache = slicePolyhedronPlane3D(poly, axis, f3.slicePos, 7);
      sliceCacheKey = key;
    }
    return sliceCache;
  }

  function renderOne(canvas, model, particles, parcel, isProp) {
    const data = getData();
    if (!data?.poly) return;
    const state = getState();
    const f3 = state.field3d;
    const { poly, obs, leakNormMax } = data;
    const { ctx, w, h } = prepCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    // Clean Classic light studio background
    ctx.fillStyle = '#fcfdfb';
    ctx.fillRect(0, 0, w, h);

    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const cpitch = Math.cos(pitch), spitch = Math.sin(pitch);
    const scale = (Math.min(w, h) * 0.36 * zoom) / poly.radius;
    const cx = w / 2, cy = h / 2 + 6;
    const persp = 4.2 * poly.radius;

    const project = (p) => {
      const dx = p[0] - poly.center[0];
      const dy = p[1] - poly.center[1];
      const dz = p[2] - poly.center[2];
      const x1 = cyaw * dx - syaw * dy;
      const y1 = syaw * dx + cyaw * dy;
      const z2 = cpitch * dz + spitch * y1;
      const depth = cpitch * y1 - spitch * dz;
      const factor = persp / Math.max(0.6 * poly.radius, persp + depth);
      return { sx: cx + x1 * scale * factor, sy: cy - z2 * scale * factor, depth };
    };

    const rotNormal = (n) => {
      const x1 = cyaw * n[0] - syaw * n[1];
      const y1 = syaw * n[0] + cyaw * n[1];
      const z2 = cpitch * n[2] + spitch * y1;
      const y2 = cpitch * y1 - spitch * n[2];
      return [x1, y2, z2];
    };

    const sortedFaces = model.subTris.map((tr) => {
      const p0 = project(tr.verts[0]);
      const p1 = project(tr.verts[1]);
      const p2 = project(tr.verts[2]);
      const [, nyCam] = rotNormal(tr.normal);
      return { tr, p0, p1, p2, depth: (p0.depth + p1.depth + p2.depth) / 3, isBack: nyCam > 0 };
    }).sort((a, b) => b.depth - a.depth);

    const drawFaceList = (backOnly) => {
      for (const item of sortedFaces) {
        if (item.isBack !== backOnly) continue;
        if (f3.showLeakTint) {
          const alpha = backOnly ? 0.68 : 0.15;
          ctx.fillStyle = rdBuColor(item.tr.leak, leakNormMax, alpha);
        } else {
          ctx.fillStyle = backOnly ? 'rgba(226, 232, 240, 0.35)' : 'rgba(241, 245, 249, 0.10)';
        }
        ctx.beginPath();
        ctx.moveTo(item.p0.sx, item.p0.sy);
        ctx.lineTo(item.p1.sx, item.p1.sy);
        ctx.lineTo(item.p2.sx, item.p2.sy);
        ctx.closePath();
        ctx.fill();
      }
    };

    // 1. Back faces
    drawFaceList(true);

    // 2. 3D Laser-Sheet PIV Cross-Section
    const slice = getSlice(poly, f3);
    if (slice && slice.polygon.length >= 3) {
      ctx.save();
      ctx.beginPath();
      slice.polygon.forEach((pt, idx) => {
        const pr = project(pt);
        if (idx === 0) ctx.moveTo(pr.sx, pr.sy);
        else ctx.lineTo(pr.sx, pr.sy);
      });
      ctx.closePath();
      ctx.fillStyle = 'rgba(0, 109, 102, 0.09)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(0, 109, 102, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Projected PIV arrows on the laser sheet
      const vRef = Math.max(0.25, model.rmsSpeed * 1.45);
      const arrowLenWorld = 0.14 * poly.radius;
      ctx.lineWidth = 1.4;
      for (const gpt of slice.gridPts) {
        const v = model.evalVelocity(gpt);
        const spd = Math.hypot(v[0], v[1], v[2]);
        if (spd < 1e-4) continue;
        const normSpd = Math.min(1, spd / vRef);
        const len = arrowLenWorld * (0.45 + 0.7 * normSpd);
        const pA = project(gpt);
        const pB = project([
          gpt[0] + (v[0] / spd) * len,
          gpt[1] + (v[1] / spd) * len,
          gpt[2] + (v[2] / spd) * len,
        ]);
        const col = pivSpeedColor(normSpd, 0.90);
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.moveTo(pA.sx, pA.sy);
        ctx.lineTo(pB.sx, pB.sy);
        ctx.stroke();
        const ang = Math.atan2(pB.sy - pA.sy, pB.sx - pA.sx);
        const hs = Math.min(5.5, 2.2 + 0.25 * Math.hypot(pB.sx - pA.sx, pB.sy - pA.sy));
        ctx.beginPath();
        ctx.moveTo(pB.sx, pB.sy);
        ctx.lineTo(pB.sx - hs * Math.cos(ang - 0.5), pB.sy - hs * Math.sin(ang - 0.5));
        ctx.lineTo(pB.sx - hs * Math.cos(ang + 0.5), pB.sy - hs * Math.sin(ang + 0.5));
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }

    // 3. Optional 3D PTV probe sites
    if (f3.showProbes && obs?.pts) {
      ctx.save();
      ctx.fillStyle = 'rgba(24, 86, 108, 0.55)';
      for (const p of obs.pts) {
        const pr = project(p);
        ctx.beginPath();
        ctx.arc(pr.sx, pr.sy, 2.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 4. Deforming 3D Icosphere Fluid Droplet (Volume V(t)/V0)
    if (f3.showParcel && parcel && parcel.verts.length) {
      const pTris = parcel.tris.map(([i, j, k]) => {
        const a = parcel.verts[i], b = parcel.verts[j], c = parcel.verts[k];
        const pa = project(a), pb = project(b), pc = project(c);
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        const nLen = Math.hypot(nx, ny, nz) || 1;
        const rn = rotNormal([nx / nLen, ny / nLen, nz / nLen]);
        const breached = !parcel.vertexInside[i] || !parcel.vertexInside[j] || !parcel.vertexInside[k];
        const light = Math.max(0.22, Math.min(1, 0.45 + 0.52 * (-rn[1] * 0.65 + rn[2] * 0.72 + rn[0] * 0.25)));
        return { pa, pb, pc, depth: (pa.depth + pb.depth + pc.depth) / 3, breached, light };
      }).sort((u, v) => v.depth - u.depth);

      const drift = Math.abs(parcel.volumeRatio - 1);
      ctx.save();
      for (const tItem of pTris) {
        if (tItem.breached) {
          ctx.fillStyle = `rgba(${Math.round(215 * tItem.light + 30)}, ${Math.round(45 * tItem.light)}, ${Math.round(50 * tItem.light)}, 0.78)`;
          ctx.strokeStyle = 'rgba(220, 38, 38, 0.35)';
        } else if (isProp || drift < 0.025) {
          ctx.fillStyle = `rgba(${Math.round(13 * tItem.light)}, ${Math.round(148 * tItem.light + 18)}, ${Math.round(136 * tItem.light + 22)}, 0.68)`;
          ctx.strokeStyle = 'rgba(0, 109, 102, 0.22)';
        } else {
          ctx.fillStyle = `rgba(${Math.round(217 * tItem.light + 24)}, ${Math.round(119 * tItem.light + 8)}, ${Math.round(6 * tItem.light)}, 0.68)`;
          ctx.strokeStyle = 'rgba(180, 83, 9, 0.28)';
        }
        ctx.lineWidth = 0.6;
        ctx.beginPath();
        ctx.moveTo(tItem.pa.sx, tItem.pa.sy);
        ctx.lineTo(tItem.pb.sx, tItem.pb.sy);
        ctx.lineTo(tItem.pc.sx, tItem.pc.sy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    // 5. 3D PTV Comet-Streak Particles + Face Breach Markers
    if (f3.showStreaks) {
      const vRef = Math.max(0.25, model.rmsSpeed * 1.45);
      for (const pt of particles) {
        const len = pt.trail.length;
        if (len >= 2) {
          for (let s = 0; s < len - 1; s++) {
            const frac = (s + 1) / len;
            const pA = project(pt.trail[s]);
            const pB = project(pt.trail[s + 1]);
            ctx.strokeStyle = pt.escaped
              ? escapeColor(false, 0.24 + 0.72 * frac)
              : pivSpeedColor(pt.speed / vRef, 0.16 + 0.72 * frac);
            ctx.lineWidth = pt.escaped ? 1.1 + 1.5 * frac : 0.8 + 1.35 * frac;
            ctx.beginPath();
            ctx.moveTo(pA.sx, pA.sy);
            ctx.lineTo(pB.sx, pB.sy);
            ctx.stroke();
          }
        }
        const head = project(pt.pos);
        ctx.fillStyle = pt.escaped ? escapeColor(false, 1) : pivSpeedColor(pt.speed / vRef, 1);
        ctx.beginPath();
        ctx.arc(head.sx, head.sy, pt.escaped ? 3.2 : 2.5, 0, Math.PI * 2);
        ctx.fill();

        if (pt.escapePt) {
          const ep = project(pt.escapePt);
          ctx.fillStyle = escapeColor(false, 1);
          ctx.beginPath();
          ctx.arc(ep.sx, ep.sy, 4.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
      }
    }

    // 6. Front faces & wireframe
    drawFaceList(false);
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.76)';
    ctx.lineWidth = 1.35;
    for (const [e0, e1] of poly.edges) {
      const p0 = project(e0), p1 = project(e1);
      ctx.beginPath();
      ctx.moveTo(p0.sx, p0.sy);
      ctx.lineTo(p1.sx, p1.sy);
      ctx.stroke();
    }

    // 7. Crisp overlaid corner HUD pills (Escapes, V/V0, Max |xi.n|)
    const escCount = particles.filter((p) => p.escaped).length;
    const vRatio = parcel?.volumeRatio ?? 1;
    const vDrift = Math.abs(vRatio - 1);
    const pillBg = 'rgba(255, 255, 255, 0.92)';
    const pillBorder = '#d5dfdc';

    const drawHudBadge = (txt, x, y, color, align = 'left') => {
      ctx.font = '700 10.5px ui-monospace, Consolas, monospace';
      const tw = ctx.measureText(txt).width + 12;
      const bx = align === 'right' ? x - tw : x;
      ctx.fillStyle = pillBg;
      ctx.strokeStyle = pillBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, y, tw, 20, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.textAlign = 'left';
      ctx.fillText(txt, bx + 6, y + 13.5);
    };

    const escCol = escCount > 0 ? escapeColor(false, 1) : '#006d66';
    const volCol = vDrift > 0.025 ? '#c2410c' : '#006d66';
    const leakStr = model.maxLeak < 1e-10 ? '<1e-10' : model.maxLeak.toExponential(1);
    const leakCol = model.maxLeak < 1e-8 ? '#006d66' : escapeColor(false, 1);

    drawHudBadge(`Escapes ${escCount}/${particles.length}`, 8, 8, escCol, 'left');
    drawHudBadge(`V/V₀ ${vRatio.toFixed(3)}`, w - 8, 8, volCol, 'right');
    drawHudBadge(`|ξ·n| ${leakStr}`, 8, h - 28, leakCol, 'left');
    if (f3.sliceAxis !== 'none') {
      drawHudBadge(`PIV ${f3.sliceAxis.toUpperCase()}-slice`, w - 8, h - 28, '#006d66', 'right');
    }
  }

  function draw() {
    const data = getData();
    if (!data?.poly) return;
    renderOne(baseCanvas, data.baseFit, particlesBase, parcelBase, false);
    renderOne(propCanvas, data.propFit, particlesProp, parcelProp, true);
  }

  // Synchronized orbit drag & wheel zoom on both 3D canvases
  const bindOrbit = (cv) => {
    cv.style.touchAction = 'none';
    cv.style.cursor = 'grab';
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      dragging = true;
      lastMouse = [e.clientX, e.clientY];
      cv.style.cursor = 'grabbing';
    });
    cv.addEventListener('pointermove', (e) => {
      if (!dragging || !lastMouse) return;
      const dx = e.clientX - lastMouse[0];
      const dy = e.clientY - lastMouse[1];
      lastMouse = [e.clientX, e.clientY];
      yaw += dx * 0.01;
      pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.01));
      draw();
    });
    const endDrag = () => { dragging = false; lastMouse = null; cv.style.cursor = 'grab'; };
    cv.addEventListener('pointerup', endDrag);
    cv.addEventListener('lostpointercapture', endDrag);
    cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      zoom = Math.max(0.55, Math.min(2.2, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      draw();
    }, { passive: false });
  };

  bindOrbit(baseCanvas);
  bindOrbit(propCanvas);

  return {
    draw,
    step,
    resetSimulation,
    resetCamera: () => {
      yaw = 0.68;
      pitch = 0.36;
      zoom = 1.0;
      draw();
    },
    getTelemetry: () => ({
      baseEscapes: particlesBase.filter((p) => p.escaped).length,
      propEscapes: particlesProp.filter((p) => p.escaped).length,
      totalTracers: particlesProp.length,
      baseVolRatio: parcelBase?.volumeRatio ?? 1,
      propVolRatio: parcelProp?.volumeRatio ?? 1,
      baseParcelBreached: parcelBase?.breachedCount ?? 0,
      propParcelBreached: parcelProp?.breachedCount ?? 0,
    }),
  };
}
