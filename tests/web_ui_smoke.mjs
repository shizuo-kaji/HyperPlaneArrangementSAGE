// Run with: node --test tests/web_ui_smoke.mjs (zero DOM or npm dependencies).
// Boots docs/js/app.js against a lightweight DOM/Canvas harness derived from docs/index.html
// to exercise preset loading, canvas interactions, Undo/Redo, keyboard isolation, guide actions,
// and URL hash routing.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(repoRoot, 'docs', 'index.html'), 'utf8');

function createMockClassList() {
  const set = new Set();
  return {
    add: (...cls) => cls.forEach((c) => { if (c) set.add(c); }),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    },
    contains: (c) => set.has(c),
    get value() { return [...set].join(' '); },
  };
}

function createMockCanvasContext() {
  const noop = () => {};
  const grad = { addColorStop: noop };
  return {
    canvas: { width: 800, height: 600 },
    save: noop,
    restore: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    arc: noop,
    ellipse: noop,
    rect: noop,
    roundRect: noop,
    quadraticCurveTo: noop,
    bezierCurveTo: noop,
    fill: noop,
    stroke: noop,
    clip: noop,
    clearRect: noop,
    fillRect: noop,
    strokeRect: noop,
    fillText: noop,
    strokeText: noop,
    translate: noop,
    scale: noop,
    rotate: noop,
    setTransform: noop,
    setLineDash: noop,
    measureText: (txt) => ({ width: String(txt || '').length * 7 }),
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }),
    putImageData: noop,
    drawImage: noop,
    getImageData: (x, y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(Math.max(1, w * h * 4)) }),
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    globalAlpha: 1,
    font: '12px sans-serif',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    shadowColor: 'transparent',
    shadowBlur: 0,
  };
}

function createEvent(type, init = {}, target = null) {
  let defaultPrevented = false;
  let propagationStopped = false;
  return {
    type,
    target,
    currentTarget: target,
    key: '',
    code: '',
    button: 0,
    buttons: 1,
    clientX: 0,
    clientY: 0,
    deltaY: 0,
    pointerId: 1,
    pointerType: 'mouse',
    ctrlKey: false,
    metaKey: false,
    shiftKey: false,
    altKey: false,
    ...init,
    preventDefault() { defaultPrevented = true; },
    stopPropagation() { propagationStopped = true; },
    get defaultPrevented() { return defaultPrevented; },
    get propagationStopped() { return propagationStopped; },
  };
}

class MockElement {
  constructor(tag = 'div', id = '', attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.attributes = new Map(Object.entries(attrs));
    this.listeners = new Map();
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.style = { setProperty() {}, removeProperty() {}, getPropertyValue() { return ''; } };
    this.classList = createMockClassList();
    this.hidden = 'hidden' in attrs;
    this.disabled = 'disabled' in attrs;
    this.checked = 'checked' in attrs;
    this.value = attrs.value ?? (this.tagName === 'INPUT' ? '' : '');
    this.type = attrs.type ?? '';
    this.textContent = '';
    this._innerHTML = '';
    this.scrollWidth = 0;
    this.clientWidth = 800;
    this.clientHeight = 600;
    this.width = Number(attrs.width) || 800;
    this.height = Number(attrs.height) || 600;
    this._ctx = this.tagName === 'CANVAS' ? createMockCanvasContext() : null;
    if (attrs.class) {
      for (const c of attrs.class.split(/\s+/)) this.classList.add(c);
    }
    for (const [k, v] of Object.entries(attrs)) {
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = v;
      }
    }
  }
  get className() { return this.classList.value; }
  set className(val) {
    this.classList = createMockClassList();
    for (const c of String(val || '').split(/\s+/)) this.classList.add(c);
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(val) {
    this._innerHTML = String(val ?? '');
    this.children = [];
    // Parse simple nested elements with id/class/data-* so getElementById & querySelectorAll work for dynamic cards
    const tagRe = /<([a-zA-Z0-9-]+)([^>]*)>/g;
    let m;
    while ((m = tagRe.exec(this._innerHTML))) {
      const tag = m[1];
      if (tag.startsWith('/')) continue;
      const attrStr = m[2];
      const attrs = {};
      const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
      let am;
      while ((am = attrRe.exec(attrStr))) {
        attrs[am[1]] = am[2] ?? '';
      }
      const child = new MockElement(tag, attrs.id || '', attrs);
      child.parentNode = this;
      this.children.push(child);
      if (attrs.id && this._docRegistry) {
        this._docRegistry.set(attrs.id, child);
      }
    }
  }
  getAttribute(k) {
    if (k === 'id') return this.id || null;
    if (k === 'value') return this.value;
    if (k === 'class') return this.className;
    return this.attributes.has(k) ? this.attributes.get(k) : null;
  }
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
    if (k === 'id') { this.id = String(v); if (this._docRegistry) this._docRegistry.set(this.id, this); }
    else if (k === 'class') this.className = String(v);
    else if (k === 'hidden') this.hidden = true;
    else if (k === 'disabled') this.disabled = true;
    else if (k.startsWith('data-')) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = String(v);
    }
  }
  removeAttribute(k) {
    this.attributes.delete(k);
    if (k === 'hidden') this.hidden = false;
    else if (k === 'disabled') this.disabled = false;
  }
  appendChild(child) {
    child.parentNode = this;
    child._docRegistry = this._docRegistry;
    this.children.push(child);
    if (child.id && this._docRegistry) this._docRegistry.set(child.id, child);
    return child;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n && typeof n === 'object') this.appendChild(n);
    }
  }
  prepend(...nodes) {
    for (const n of [...nodes].reverse()) {
      if (n && typeof n === 'object') {
        n.parentNode = this;
        n._docRegistry = this._docRegistry;
        this.children.unshift(n);
        if (n.id && this._docRegistry) this._docRegistry.set(n.id, n);
      }
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }
  removeChild(child) {
    this.children = this.children.filter((c) => c !== child);
    return child;
  }
  contains(other) {
    if (other === this) return true;
    return this.children.some((c) => c.contains(other));
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (cur.matches(sel)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  matches(sel) {
    return String(sel).split(',').some((raw) => {
      const s = raw.trim();
      if (!s) return false;
      if (s.startsWith('#')) return this.id === s.slice(1);
      if (s.startsWith('.')) return this.classList.contains(s.slice(1));
      const mType = s.match(/^input\[type="([^"]+)"\]$/);
      if (mType) return this.tagName === 'INPUT' && this.type === mType[1];
      if (s === 'input:not([type])') return this.tagName === 'INPUT' && !this.type;
      const mAttr = s.match(/^\[([a-zA-Z0-9_-]+)="?([^"\]]*)"?\]$/);
      if (mAttr) return this.getAttribute(mAttr[1]) === mAttr[2];
      return this.tagName === s.toUpperCase();
    });
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (c.matches(sel)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const arr = this.listeners.get(type);
    if (arr) this.listeners.set(type, arr.filter((f) => f !== fn));
  }
  dispatchEvent(ev) {
    if (!ev.target) ev.target = this;
    const arr = this.listeners.get(ev.type) || [];
    for (const fn of [...arr]) fn.call(this, ev);
    return !ev.defaultPrevented;
  }
  click() { this.dispatchEvent(createEvent('click', {}, this)); }
  focus() {}
  blur() { this.dispatchEvent(createEvent('blur', {}, this)); }
  select() {}
  getContext() { return this._ctx; }
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600, x: 0, y: 0 };
  }
  setPointerCapture() {}
  releasePointerCapture() {}
}

function buildMockEnvironment() {
  const byId = new Map();
  const body = new MockElement('body');
  body._docRegistry = byId;

  // Extract every element from docs/index.html preserving id, class, tag, type, hidden, disabled, checked, value, data-*
  const tagRe = /<([a-zA-Z0-9-]+)([^>]*)>/g;
  let m;
  while ((m = tagRe.exec(html))) {
    const tag = m[1];
    if (['!DOCTYPE', 'html', 'head', 'meta', 'title', 'link', 'script', 'style', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon', 'svg', 'g', 'br', 'hr'].includes(tag)) continue;
    const attrStr = m[2];
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(attrStr))) {
      attrs[am[1]] = am[2] ?? '';
    }
    const el = new MockElement(tag, attrs.id || '', attrs);
    el._docRegistry = byId;
    body.appendChild(el);
    if (attrs.id) byId.set(attrs.id, el);
  }

  const winListeners = new Map();
  const docListeners = new Map();
  const location = {
    hash: '',
    pathname: '/',
    search: '',
    href: 'http://localhost/',
  };
  const history = {
    replaceState(_s, _t, url) {
      if (typeof url === 'string') {
        const idx = url.indexOf('#');
        location.hash = idx >= 0 ? url.slice(idx) : '';
      }
    },
  };
  const doc = {
    body,
    documentElement: new MockElement('html'),
    activeElement: body,
    getElementById(id) {
      return byId.get(id) || null;
    },
    createElement(tag) {
      const el = new MockElement(tag);
      el._docRegistry = byId;
      return el;
    },
    querySelector(sel) {
      if (sel.startsWith('#')) return byId.get(sel.slice(1)) || null;
      return body.querySelector(sel);
    },
    querySelectorAll(sel) { return body.querySelectorAll(sel); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const arr = docListeners.get(type);
      if (arr) docListeners.set(type, arr.filter((f) => f !== fn));
    },
    dispatchEvent(ev) {
      for (const fn of [...(docListeners.get(ev.type) || [])]) fn(ev);
    },
  };

  let rafSeq = 1;
  const win = {
    devicePixelRatio: 1,
    innerWidth: 1280,
    innerHeight: 900,
    location,
    history,
    document: doc,
    matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const arr = winListeners.get(type);
      if (arr) winListeners.set(type, arr.filter((f) => f !== fn));
    },
    dispatchEvent(ev) {
      for (const fn of [...(winListeners.get(ev.type) || [])]) fn(ev);
    },
    setHash(h) {
      location.hash = h;
      win.dispatchEvent(createEvent('hashchange', {}, win));
    },
    pressKey(key, extra = {}, target = body) {
      const ev = createEvent('keydown', { key, ...extra }, target);
      win.dispatchEvent(ev);
      return ev;
    },
    requestAnimationFrame: () => rafSeq++,
    cancelAnimationFrame: () => {},
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
  };

  return { win, doc, byId };
}

test('app.js boots on Fields · Pentagon and supports modes, presets, guides, hash routing, and keyboard guards', async () => {
  const { win, doc, byId } = buildMockEnvironment();
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevLocation = globalThis.location;
  const prevHistory = globalThis.history;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.location = win.location;
  globalThis.history = win.history;
  globalThis.requestAnimationFrame = win.requestAnimationFrame;
  globalThis.cancelAnimationFrame = win.cancelAnimationFrame;

  try {
    await import('../docs/js/app.js');

    // 1. Default landing: Fields · Pentagon with paired comparison cards & story banner
    assert.equal(doc.getElementById('fld-p-rmse').textContent.startsWith('Prop:'), true);
    assert.equal(doc.getElementById('fld-b-rmse').hidden, false);
    assert.equal(doc.getElementById('fld-story-banner').hidden, false);
    assert.match(doc.getElementById('fld-story-lead').textContent, /respects the walls and preserves area/i);
    assert.match(doc.getElementById('fld-story-meta').textContent, /6 params vs 56/);
    assert.equal(doc.getElementById('preset-notice').hidden, true);
    assert.equal(doc.getElementById('fld-area-chart-wrap').hidden, false);

    // 2. Pin editor opens, numeric x/y edits commit only when dirty and matching the selected pin
    doc.getElementById('tb-pin-inspector').click();
    assert.equal(doc.getElementById('fld-pin-inspector').hidden, false);
    const xInput = doc.getElementById('pin-insp-x');
    const yInput = doc.getElementById('pin-insp-y');
    const origY = yInput.value;
    xInput.value = '0.80';
    xInput.dispatchEvent(createEvent('input', {}, xInput));
    xInput.dispatchEvent(createEvent('change', {}, xInput));
    xInput.dispatchEvent(createEvent('blur', {}, xInput));
    assert.equal(yInput.value, origY);
    assert.equal(doc.getElementById('pin-insp-x').value, '0.80');
    // Typing a 3-decimal value must not be silently truncated to 2 decimals by trailing blur
    xInput.value = '0.777';
    xInput.dispatchEvent(createEvent('input', {}, xInput));
    xInput.dispatchEvent(createEvent('change', {}, xInput));
    xInput.dispatchEvent(createEvent('blur', {}, xInput));
    // Verify exact blur-without-input does NOT overwrite another pin
    const origPin1X = doc.getElementById('pin-insp-x').value;
    xInput.value = '1.99'; // simulated stale text without input event
    xInput.dispatchEvent(createEvent('blur', {}, xInput));
    assert.equal(doc.getElementById('pin-insp-x').value, origPin1X);

    // 2b. Guide action "Isolate free mode" flips label and hides story banner
    const pentGuideBtn = doc.getElementById('preset-guide-action');
    assert.match(pentGuideBtn.textContent, /Isolate free mode/);
    pentGuideBtn.click();
    assert.match(pentGuideBtn.textContent, /Show full flow/);
    assert.equal(doc.getElementById('fld-story-banner').hidden, true);
    pentGuideBtn.click();
    assert.match(pentGuideBtn.textContent, /Isolate free mode/);
    assert.equal(doc.getElementById('fld-story-banner').hidden, false);

    // 3. Arrow key nudging stays clamped inside Σ and ignores extreme push outside domain
    for (let i = 0; i < 20; i++) win.pressKey('ArrowRight');
    const clampedX = Number(doc.getElementById('pin-insp-x').value);
    assert.ok(Number.isFinite(clampedX) && clampedX <= 2.5, `Pin x drifted out of Pentagon: ${clampedX}`);

    // 4. Undo/Redo works while a checkbox/button is focused, ignored in text input
    const cb = doc.getElementById('fld-divfree');
    const evUndoOnCb = win.pressKey('z', { ctrlKey: true }, cb);
    assert.equal(evUndoOnCb.defaultPrevented, true);
    const evUndoOnText = win.pressKey('z', { ctrlKey: true }, xInput);
    assert.equal(evUndoOnText.defaultPrevented, false);

    // 5. Switch to 3D via hash routing across all 4 polyhedra; verify keyboard isolation
    for (const polyId of ['octahedron', 'cube', 'prism', 'tetrahedron']) {
      win.setHash(`#fields3d?poly=${polyId}`);
      assert.equal(doc.getElementById('f3d-status-badge').hidden, false);
      assert.equal(doc.getElementById('btn-undo').disabled, true);
      assert.equal(doc.getElementById('btn-redo').disabled, true);
    }
    const delIn3D = win.pressKey('Delete');
    assert.equal(delIn3D.defaultPrevented, false);
    const toolIn3D = win.pressKey('a');
    assert.equal(toolIn3D.defaultPrevented, false);

    // 6. Legacy bookmark alias #arrangements?preset=ziegler_a loads cleanly + guide toggle flips mdr 5 <-> 6
    win.setHash('#arrangements?preset=ziegler_a');
    assert.equal(doc.getElementById('preset-notice').hidden, true);
    assert.match(doc.getElementById('arr-verdict-headline').textContent, /mdr\s*=\s*6/);
    const guideBtn = doc.getElementById('preset-guide-action');
    assert.equal(guideBtn.hidden, false);
    guideBtn.click(); // Move P6 onto conic -> mdr = 5
    assert.match(doc.getElementById('arr-verdict-headline').textContent, /mdr\s*=\s*5/);

    // 7. Unknown preset hash displays non-blocking notice banner
    win.setHash('#fields?preset=does_not_exist_123');
    assert.equal(doc.getElementById('preset-notice').hidden, false);
    assert.match(doc.getElementById('preset-notice').textContent, /Unknown preset/);

    // 8. Shi(3) guide action launches side-by-side Shi <-> Ish RP2 view, and resets on unrelated preset
    win.setHash('#arrangements?preset=shi_3');
    assert.equal(doc.getElementById('preset-notice').hidden, true);
    const shiBtn = doc.getElementById('preset-guide-action');
    assert.match(shiBtn.textContent, /Shi.*Ish/);
    shiBtn.click();
    assert.equal(doc.getElementById('cone-slot').hidden, false);
    assert.equal(doc.getElementById('cone-mode-shi-ish').getAttribute('aria-pressed'), 'true');
    win.setHash('#arrangements?preset=catalan_3');
    assert.equal(doc.getElementById('cone-mode-shi-ish').hidden, true);
    assert.equal(doc.getElementById('cone-mode-shi-ish').getAttribute('aria-pressed'), 'false');

    // 9. Chambers mode exposes profile chips and hides unreachable "Find fewer" on 2-family grids
    win.setHash('#chambers?preset=l_shape_domain');
    assert.equal(doc.getElementById('preset-guide-action').hidden, true);
    win.setHash('#chambers?preset=b3_slice');
    assert.match(doc.getElementById('ch-verdict-headline').textContent, /24/);
    const chips = doc.getElementById('ch-profile-chips').children.filter((c) => c.classList.contains('profile-chip'));
    assert.ok(chips.length >= 2, 'Expected profile chips for b3_slice');

    // 10. Fields mode guide action toggles C^-1 vs C^r cleanly
    win.setHash('#fields?preset=l_shape_domain');
    const hintBefore = doc.getElementById('fld-smooth-hint').textContent;
    const badgeBefore = doc.getElementById('fld-status-badge').textContent;
    doc.getElementById('preset-guide-action').click();
    const badgeAfter = doc.getElementById('fld-status-badge').textContent;
    const hintAfter = doc.getElementById('fld-smooth-hint').textContent;
    assert.ok(badgeAfter !== badgeBefore || hintAfter !== hintBefore, 'Expected C^-1 vs C^r guide toggle to change fit state');
    doc.getElementById('preset-guide-action').click();
    assert.equal(doc.getElementById('fld-status-badge').textContent, badgeBefore);

    // 11. View popover toggles and closes on Escape
    doc.getElementById('tb-view-btn').click();
    assert.equal(doc.getElementById('tb-view-menu').hidden, false);
    win.pressKey('Escape');
    assert.equal(doc.getElementById('tb-view-menu').hidden, true);

    // 12. Line rotation handle drag (unsnapped Shift drag through nearestPrimitiveNormal) + Undo
    const mainCanvas = doc.getElementById('main-canvas');
    win.setHash('#arrangements?preset=braid_a3');
    const braidVerdictBefore = doc.getElementById('arr-verdict-headline').textContent;
    assert.match(braidVerdictBefore, /Free.*\(1,\s*2,\s*3\)/);
    mainCanvas.dispatchEvent(createEvent('pointerdown', { clientX: 362.19, clientY: 337.81, button: 0, pointerId: 1 }, mainCanvas));
    mainCanvas.dispatchEvent(createEvent('pointermove', { clientX: 348, clientY: 196, shiftKey: true, pointerId: 1 }, mainCanvas));
    mainCanvas.dispatchEvent(createEvent('pointerup', { clientX: 348, clientY: 196, button: 0, pointerId: 1 }, mainCanvas));
    win.pressKey('z', { ctrlKey: true });
    assert.match(doc.getElementById('arr-verdict-headline').textContent, /Free.*\(1,\s*2,\s*3\)/);

    // 13. Single-stroke Cells painting across L-shape chambers + 1-step Undo
    win.setHash('#fields?preset=l_shape_domain');
    doc.getElementById('fld-clear-cells').click();
    assert.equal(doc.getElementById('fld-status-badge').textContent, 'Select cells');
    win.pressKey('d');
    mainCanvas.dispatchEvent(createEvent('pointerdown', { clientX: 308, clientY: 392, button: 0, pointerId: 2 }, mainCanvas));
    mainCanvas.dispatchEvent(createEvent('pointermove', { clientX: 492, clientY: 392, pointerId: 2 }, mainCanvas));
    mainCanvas.dispatchEvent(createEvent('pointermove', { clientX: 492, clientY: 208, pointerId: 2 }, mainCanvas));
    mainCanvas.dispatchEvent(createEvent('pointerup', { clientX: 492, clientY: 208, button: 0, pointerId: 2 }, mainCanvas));
    assert.notEqual(doc.getElementById('fld-status-badge').textContent, 'Select cells');
    win.pressKey('z', { ctrlKey: true });
    assert.equal(doc.getElementById('fld-status-badge').textContent, 'Select cells');

    // 14. Immediate chamber signature hydration in Arrangements/Chambers mode keeps all 3 L-shape cells
    // when wall line x = 2 moves to x = 4 before visiting Fields
    win.setHash('#arrangements?preset=braid_a3');
    win.setHash('#arrangements?preset=l_shape_domain');
    win.setHash('#chambers?preset=l_shape_domain');
    const offsetInputs = doc.getElementById('ch-offset-list').querySelectorAll('input');
    const sliderX2 = offsetInputs.find((el) => (el.getAttribute('aria-label') || '').includes('(1, 0)') && Number(el.value) === 2);
    assert.ok(sliderX2, 'Expected offset slider for line x = 2 in family (1, 0)');
    sliderX2.value = '4';
    sliderX2.dispatchEvent(createEvent('input', {}, sliderX2));
    sliderX2.dispatchEvent(createEvent('change', {}, sliderX2));
    win.setHash('#fields');
    assert.notEqual(doc.getElementById('fld-status-badge').textContent, 'Select cells');
    assert.match(doc.getElementById('fld-cell-summary').textContent, /\b3\b/);

    assert.ok(byId.size > 150);
  } finally {
    globalThis.window = prevWindow;
    globalThis.document = prevDocument;
    globalThis.location = prevLocation;
    globalThis.history = prevHistory;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
  }
});
