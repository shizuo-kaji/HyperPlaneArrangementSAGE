// Shared UI, canvas, KaTeX, PRNG, and Legendre helpers (DOM-safe to import in Node).

export function prepCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(240, Math.round(rect.width || canvas.clientWidth || 520));
  const h = Math.max(220, Math.round(rect.height || canvas.clientHeight || 360));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function renderMath(root = document) {
  if (!root?.querySelectorAll) return;
  const elems = root.querySelectorAll('.math[data-tex]');
  for (const el of elems) {
    try {
      if (!window.katex) {
        el.textContent = el.dataset.tex;
        continue;
      }
      const displayMode = el.classList.contains('formula-box');
      window.katex.render(el.dataset.tex, el, { displayMode, throwOnError: false });
    } catch {
      el.textContent = el.dataset.tex;
    }
  }
}

export function prefersReducedMotion() {
  return typeof window !== 'undefined' &&
    Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);
}

// Deterministic PRNG (Mulberry32) so plots & resamples are reproducible per seed.
export function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return function rand() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function normalRand(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Evaluate 1D Legendre polynomials P_0..P_deg and derivatives up to maxDeriv at tVal.
// Returns table[deriv][n].
export function legendreAll(tVal, deg, maxDeriv = 1) {
  const table = Array.from({ length: maxDeriv + 1 }, () => new Float64Array(deg + 1));
  table[0][0] = 1;
  if (deg >= 1) table[0][1] = tVal;
  for (let n = 2; n <= deg; n++) {
    table[0][n] = ((2 * n - 1) * tVal * table[0][n - 1] - (n - 1) * table[0][n - 2]) / n;
  }
  for (let d = 1; d <= maxDeriv; d++) {
    if (deg >= 1) table[d][1] = d === 1 ? 1 : 0;
    for (let n = 2; n <= deg; n++) {
      table[d][n] = (n + d - 1) * table[d - 1][n - 1] + tVal * table[d][n - 1];
    }
  }
  return table;
}

// High-contrast Classic light-background PIV speed ramp (reserves crimson for escapes):
// 0.00: slate-teal -> 0.38: primary teal -> 0.72: cobalt -> 1.00: deep navy
export function pivSpeedColor(normSpeed, alpha = 1) {
  const t = Math.max(0, Math.min(1, Number.isFinite(normSpeed) ? normSpeed : 0));
  const stops = [
    [0.0, [92, 141, 150]],
    [0.38, [0, 109, 102]],
    [0.72, [15, 76, 129]],
    [1.0, [23, 37, 84]],
  ];
  let s0 = stops[0], s1 = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (t >= stops[i][0] && t <= stops[i + 1][0]) {
      s0 = stops[i];
      s1 = stops[i + 1];
      break;
    }
  }
  const u = (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
  const r = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * u);
  const g = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * u);
  const b = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * u);
  return alpha >= 0.999 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
}

export function escapeColor(_unused = true, alpha = 1) {
  const [r, g, b] = [210, 32, 39];
  return alpha >= 0.999 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
}

// Accessible floating tooltip system for [data-tip] elements and canvas hover overlays.
let _tipEl = null;
let _tipAnchor = null;

function ensureTooltipEl() {
  if (typeof document === 'undefined') return null;
  if (_tipEl && document.body.contains(_tipEl)) return _tipEl;
  _tipEl = document.createElement('div');
  _tipEl.id = 'app-tooltip';
  _tipEl.className = 'floating-tooltip';
  _tipEl.setAttribute('role', 'tooltip');
  _tipEl.hidden = true;
  document.body.appendChild(_tipEl);
  return _tipEl;
}

function positionTooltipAtRect(el, rect) {
  el.hidden = false;
  el.style.left = '0px';
  el.style.top = '0px';
  const tw = el.offsetWidth;
  const th = el.offsetHeight;
  const pad = 8;
  let left = rect.left + rect.width / 2 - tw / 2;
  left = Math.max(pad, Math.min(window.innerWidth - tw - pad, left));
  let top = rect.top - th - 8;
  if (top < pad) top = rect.bottom + 8;
  if (top + th > window.innerHeight - pad) {
    top = Math.max(pad, window.innerHeight - th - pad);
  }
  el.style.left = `${Math.round(left)}px`;
  el.style.top = `${Math.round(top)}px`;
}

export function showCanvasTooltip(clientX, clientY, htmlOrText, { isHtml = false } = {}) {
  const el = ensureTooltipEl();
  if (!el) return;
  if (isHtml) el.innerHTML = htmlOrText;
  else el.textContent = htmlOrText;
  el.hidden = false;
  const tw = el.offsetWidth;
  const th = el.offsetHeight;
  const pad = 10;
  let left = clientX + 14;
  if (left + tw > window.innerWidth - pad) left = clientX - tw - 14;
  left = Math.max(pad, Math.min(window.innerWidth - tw - pad, left));
  let top = clientY - th - 12;
  if (top < pad) top = clientY + 18;
  if (top + th > window.innerHeight - pad) top = Math.max(pad, window.innerHeight - th - pad);
  el.style.left = `${Math.round(left)}px`;
  el.style.top = `${Math.round(top)}px`;
  _tipAnchor = null;
}

export function hideCanvasTooltip() {
  if (_tipEl && _tipAnchor === null) _tipEl.hidden = true;
}

export function initTooltips() {
  if (typeof document === 'undefined') return;
  const el = ensureTooltipEl();
  if (!el) return;

  const showFor = (target) => {
    const text = target.getAttribute('data-tip');
    if (!text) return;
    _tipAnchor = target;
    el.textContent = text;
    positionTooltipAtRect(el, target.getBoundingClientRect());
  };

  const hideFor = (target) => {
    if (_tipAnchor === target) {
      _tipAnchor = null;
      el.hidden = true;
    }
  };

  document.addEventListener('pointerover', (e) => {
    const target = e.target.closest?.('[data-tip]');
    if (target) showFor(target);
  });
  document.addEventListener('pointerout', (e) => {
    const target = e.target.closest?.('[data-tip]');
    if (target && !target.contains(e.relatedTarget)) hideFor(target);
  });
  document.addEventListener('focusin', (e) => {
    const target = e.target.closest?.('[data-tip]');
    if (target) showFor(target);
  });
  document.addEventListener('focusout', (e) => {
    const target = e.target.closest?.('[data-tip]');
    if (target) hideFor(target);
  });
  document.addEventListener('pointerdown', () => {
    _tipAnchor = null;
    el.hidden = true;
  }, { passive: true });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      _tipAnchor = null;
      el.hidden = true;
    }
  });
  window.addEventListener('scroll', () => {
    if (_tipAnchor) positionTooltipAtRect(el, _tipAnchor.getBoundingClientRect());
  }, { passive: true });
}
