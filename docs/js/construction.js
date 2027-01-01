// Exact rational dynamic geometry constructions, dependency resolution,
// point-on-line snapping, and GeoGebra-style Algebra Input parser (DOM-free).

import { Frac, gcdBig, parseRational } from './rational.js';
import { formatFracClean, homogenizeLine, intersectLinesExact, lineThroughPoints, makeLine } from './planar.js';

const SUBSCRIPT_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
const SUPERSCRIPT_DIGITS = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];

export function toSubscript(n) {
  return String(n).split('').map((ch) => SUBSCRIPT_DIGITS[Number(ch)] ?? ch).join('');
}

export function toSuperscript(n) {
  return String(n).split('').map((ch) => SUPERSCRIPT_DIGITS[Number(ch)] ?? ch).join('');
}

export function fromSubscript(str) {
  let out = '';
  for (const ch of str) {
    const idx = SUBSCRIPT_DIGITS.indexOf(ch);
    out += idx >= 0 ? String(idx) : ch;
  }
  return out;
}

export function normalizeLabel(str) {
  return fromSubscript(String(str || '').trim()).toLowerCase();
}

export function nextPointLabel(points) {
  const used = new Set(points.map((p) => normalizeLabel(p.label)));
  const alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  for (let round = 0; round < 10; round++) {
    for (const ch of alpha) {
      const lbl = round === 0 ? ch : `${ch}${toSubscript(round)}`;
      if (!used.has(normalizeLabel(lbl))) return lbl;
    }
  }
  return `P${toSubscript(points.length + 1)}`;
}

export function nextLineLabel(lines) {
  const used = new Set(lines.map((l) => normalizeLabel(l.label)));
  for (let i = 1; i <= 999; i++) {
    const lbl = `l${toSubscript(i)}`;
    if (!used.has(normalizeLabel(lbl))) return lbl;
  }
  return `l${lines.length + 1}`;
}

export function clonePoint(p) {
  return {
    ...p,
    x: new Frac(p.x.num, p.x.den),
    y: new Frac(p.y.num, p.y.den),
  };
}

export function makePoint(xIn, yIn, opts = {}) {
  const x = parseRational(xIn);
  const y = parseRational(yIn);
  if (!x || !y) return null;
  return {
    id: opts.id ?? null,
    label: opts.label ?? '',
    kind: opts.kind || 'free', // 'free' | 'on-line' | 'intersection'
    x,
    y,
    hostLineId: opts.hostLineId ?? null,
    line1Id: opts.line1Id ?? null,
    line2Id: opts.line2Id ?? null,
    locked: Boolean(opts.locked),
    active: opts.active !== false,
    defined: opts.defined !== false,
  };
}

export function isPointOnLineExact(x, y, line) {
  const a = new Frac(BigInt(line.a), 1n);
  const b = new Frac(BigInt(line.b), 1n);
  return a.mul(x).add(b.mul(y)).eq(line.c);
}

// Exact rational orthogonal projection onto a*x + b*y = c.
// t = (c - (a*x + b*y)) / (a^2 + b^2); result is exact in Q^2.
export function projectPointOntoLineExact(xIn, yIn, line) {
  const x = parseRational(xIn);
  const y = parseRational(yIn);
  if (!x || !y || !line) return null;
  const aBig = BigInt(line.a);
  const bBig = BigInt(line.b);
  const a = new Frac(aBig, 1n);
  const b = new Frac(bBig, 1n);
  const denom = new Frac(aBig * aBig + bBig * bBig, 1n);
  if (denom.isZero()) return [x, y];
  const t = line.c.sub(a.mul(x).add(b.mul(y))).div(denom);
  return [x.add(a.mul(t)), y.add(b.mul(t))];
}

// Known exact rational intersections of hostLine with Ziegler's ellipse 4x^2 + 5xy + 3y^2 - 3x - 3y = 0.
function rationalConicPointsOnLine(hostLine) {
  // Exact special case on l2: 2x + 2y = 1 => x + y = 1/2 (a=1, b=1, c=1/2)
  if (hostLine.a === 1 && hostLine.b === 1 && hostLine.c.eq(new Frac(1n, 2n))) {
    return [
      { x: new Frac(3n, 4n), y: new Frac(-1n, 4n), label: 'on conic' },
      { x: new Frac(-1n, 2n), y: new Frac(1n, 1n), label: 'on conic' },
    ];
  }
  return [];
}

// Shared validated multiplicity-suffix parser for Algebra Input and inline editor.
export function parseEquationWithMultiplicity(rawText) {
  let eqBody = String(rawText ?? '').trim();
  let parsedMult = null;
  const bracketM = /\s*\[\s*m\s*=\s*(\d+)\s*\]\s*$/i.exec(eqBody);
  if (bracketM) {
    const val = Number(bracketM[1]);
    if (!Number.isInteger(val) || val < 1 || val > 9) {
      return { ok: false, error: 'Multiplicity [m=...] must be an integer from 1 to 9.' };
    }
    parsedMult = val;
    eqBody = eqBody.slice(0, bracketM.index).trim();
  } else {
    const parenPowM = /^\((.+)\)\s*\^\s*(\d+)\s*$/.exec(eqBody);
    if (parenPowM) {
      const val = Number(parenPowM[2]);
      if (!Number.isInteger(val) || val < 1 || val > 9) {
        return { ok: false, error: 'Multiplicity ^m must be an integer from 1 to 9.' };
      }
      parsedMult = val;
      eqBody = parenPowM[1].trim();
    } else {
      // Require whitespace before ^m so expressions like y = x^2 are not misread as multiplicity 2.
      const powM = /\s+\^\s*(\d+)\s*$/.exec(eqBody);
      if (powM) {
        const val = Number(powM[1]);
        if (!Number.isInteger(val) || val < 1 || val > 9) {
          return { ok: false, error: 'Multiplicity ^m must be an integer from 1 to 9.' };
        }
        parsedMult = val;
        eqBody = eqBody.slice(0, powM.index).trim();
      }
    }
  }
  const parsedLine = parseLinearEquation(eqBody);
  if (!parsedLine) return { ok: false, error: 'Invalid linear equation.' };
  if (!homogenizeLine(parsedLine)) {
    return { ok: false, error: 'Equation coefficients exceed exact integer precision.' };
  }
  return { ok: true, line: parsedLine, multiplicity: parsedMult };
}

// Snap a dragged/placed point along hostLine to:
// 1. finite crossings lying on hostLine,
// 2. Ziegler conic points on hostLine (when enabled),
// 3. exact rational ticks on hostLine so a*x + b*y = c holds identically.
export function snapPointOnLine(wx, wy, hostLine, analysis, { showZieglerConic = false, disableSnap = false, scalePx = 80 } = {}) {
  if (!hostLine) return null;
  const pxTol = 13;

  if (!disableSnap) {
    // 1. Finite crossings on hostLine
    let best = null;
    let bestD = pxTol;
    const crossings = analysis?.crossingsByLineId?.get(hostLine.id) || [];
    for (const pt of crossings) {
      const d = Math.hypot(pt.xf - wx, pt.yf - wy) * scalePx;
      if (d < bestD) {
        bestD = d;
        best = { x: pt.x, y: pt.y, xf: pt.xf, yf: pt.yf, snapKind: 'crossing', snapLabel: 'crossing' };
      }
    }
    if (best) return best;

    // 2. Rational conic points on hostLine (Ziegler pair)
    if (showZieglerConic) {
      for (const cp of rationalConicPointsOnLine(hostLine)) {
        const xf = cp.x.toFloat();
        const yf = cp.y.toFloat();
        const d = Math.hypot(xf - wx, yf - wy) * scalePx;
        if (d < pxTol + 2) {
          return { x: cp.x, y: cp.y, xf, yf, snapKind: 'conic', snapLabel: cp.label };
        }
      }
    }
  }

  // 3. Exact rational parameterization on hostLine: choose integer/quarter-step on dominant tangent axis
  const denomStep = disableSnap ? 20n : 4n;
  if (Math.abs(hostLine.b) >= Math.abs(hostLine.a)) {
    // Parameterize by x
    const rawT = Math.round(wx * Number(denomStep));
    const xf = new Frac(BigInt(rawT), denomStep);
    const yf = hostLine.c.sub(new Frac(BigInt(hostLine.a), 1n).mul(xf)).div(new Frac(BigInt(hostLine.b), 1n));
    return { x: xf, y: yf, xf: xf.toFloat(), yf: yf.toFloat(), snapKind: 'line', snapLabel: '' };
  }
  // Parameterize by y
  const rawT = Math.round(wy * Number(denomStep));
  const yf = new Frac(BigInt(rawT), denomStep);
  const xf = hostLine.c.sub(new Frac(BigInt(hostLine.b), 1n).mul(yf)).div(new Frac(BigInt(hostLine.a), 1n));
  return { x: xf, y: yf, xf: xf.toFloat(), yf: yf.toFloat(), snapKind: 'line', snapLabel: '' };
}

// Resolve all dependent points and lines in exact rational arithmetic.
// Safe against cycles (bounds passes and marks unresolved dependencies undefined).
export function resolveConstruction(points, lines) {
  if (!Array.isArray(points)) points = [];
  if (!Array.isArray(lines)) lines = [];

  const ptById = new Map(points.map((p) => [p.id, p]));
  const lnById = new Map(lines.map((l) => [l.id, l]));

  // Reset cycle-free defaults
  for (const p of points) {
    if (p.kind === 'free') p.defined = true;
  }
  for (const l of lines) {
    if (!l.kind || l.kind === 'eq') {
      l.kind = 'eq';
      l.defined = true;
    }
  }

  const maxPasses = Math.max(4, points.length + lines.length + 1);
  for (let pass = 0; pass < maxPasses; pass++) {
    let changed = false;

    for (const p of points) {
      if (p.kind === 'on-line') {
        const host = lnById.get(p.hostLineId);
        if (!host || host.defined === false) {
          if (p.defined !== false) { p.defined = false; changed = true; }
          continue;
        }
        if (!p.defined) { p.defined = true; changed = true; }
        if (!isPointOnLineExact(p.x, p.y, host)) {
          const proj = projectPointOntoLineExact(p.x, p.y, host);
          if (proj) {
            p.x = proj[0];
            p.y = proj[1];
            changed = true;
          }
        }
      } else if (p.kind === 'intersection') {
        const l1 = lnById.get(p.line1Id);
        const l2 = lnById.get(p.line2Id);
        if (!l1 || !l2 || l1.defined === false || l2.defined === false) {
          if (p.defined !== false) { p.defined = false; changed = true; }
          continue;
        }
        const hit = intersectLinesExact(l1, l2);
        if (!hit) {
          if (p.defined !== false) { p.defined = false; changed = true; }
        } else {
          if (!p.defined || !p.x.eq(hit[0]) || !p.y.eq(hit[1])) {
            p.x = hit[0];
            p.y = hit[1];
            p.defined = true;
            changed = true;
          }
        }
      }
    }

    for (const l of lines) {
      if (l.kind === 'two-point') {
        const p1 = ptById.get(l.p1Id);
        const p2 = ptById.get(l.p2Id);
        if (!p1 || !p2 || p1.defined === false || p2.defined === false) {
          if (l.defined !== false) { l.defined = false; changed = true; }
          continue;
        }
        const nl = lineThroughPoints([p1.x, p1.y], [p2.x, p2.y]);
        if (!nl) {
          if (l.defined !== false) { l.defined = false; changed = true; }
        } else if (!l.defined || l.a !== nl.a || l.b !== nl.b || !l.c.eq(nl.c)) {
          l.a = nl.a;
          l.b = nl.b;
          l.c = nl.c;
          l.defined = true;
          changed = true;
        }
      } else if (l.kind === 'parallel') {
        const pt = ptById.get(l.pointId);
        const ref = lnById.get(l.refLineId);
        if (!pt || !ref || pt.defined === false || ref.defined === false || ref.id === l.id) {
          if (l.defined !== false) { l.defined = false; changed = true; }
          continue;
        }
        const aF = new Frac(BigInt(ref.a), 1n);
        const bF = new Frac(BigInt(ref.b), 1n);
        const c = aF.mul(pt.x).add(bF.mul(pt.y));
        if (!l.defined || l.a !== ref.a || l.b !== ref.b || !l.c.eq(c)) {
          l.a = ref.a;
          l.b = ref.b;
          l.c = c;
          l.defined = true;
          changed = true;
        }
      } else if (l.kind === 'perp') {
        const pt = ptById.get(l.pointId);
        const ref = lnById.get(l.refLineId);
        if (!pt || !ref || pt.defined === false || ref.defined === false || ref.id === l.id) {
          if (l.defined !== false) { l.defined = false; changed = true; }
          continue;
        }
        const a = -ref.b;
        const b = ref.a;
        const c = new Frac(BigInt(a), 1n).mul(pt.x).add(new Frac(BigInt(b), 1n).mul(pt.y));
        const nl = makeLine(a, b, c);
        if (!nl) {
          if (l.defined !== false) { l.defined = false; changed = true; }
        } else if (!l.defined || l.a !== nl.a || l.b !== nl.b || !l.c.eq(nl.c)) {
          l.a = nl.a;
          l.b = nl.b;
          l.c = nl.c;
          l.defined = true;
          changed = true;
        }
      }
    }

    if (!changed) break;
  }

  return { points, lines };
}

export function formatPointCoords(pt) {
  if (!pt || pt.defined === false) return 'undefined';
  return `(${formatFracClean(pt.x)}, ${formatFracClean(pt.y)})`;
}

export function formatPointDefinition(pt, lines) {
  const lnLabel = (id) => lines.find((l) => l.id === id)?.label || '?';
  if (pt.kind === 'on-line') return `Point(${lnLabel(pt.hostLineId)})`;
  if (pt.kind === 'intersection') return `Intersect(${lnLabel(pt.line1Id)}, ${lnLabel(pt.line2Id)})`;
  return '';
}

export function formatLineDefinition(line, points, lines) {
  const ptLabel = (id) => points.find((p) => p.id === id)?.label || '?';
  const lnLabel = (id) => lines.find((l) => l.id === id)?.label || '?';
  if (line.kind === 'two-point') return `Line(${ptLabel(line.p1Id)}, ${ptLabel(line.p2Id)})`;
  if (line.kind === 'parallel') return `Parallel(${ptLabel(line.pointId)}, ${lnLabel(line.refLineId)})`;
  if (line.kind === 'perp') return `Perp(${ptLabel(line.pointId)}, ${lnLabel(line.refLineId)})`;
  return '';
}

// Compute the exact intersection point where a perp line meets its reference line (for drawing ∟ marker).
export function getPerpFoot(line, lines) {
  if (line.kind !== 'perp' || line.defined === false) return null;
  const ref = lines.find((l) => l.id === line.refLineId);
  if (!ref || ref.defined === false) return null;
  const hit = intersectLinesExact(line, ref);
  if (!hit) return null;
  return { x: hit[0].toFloat(), y: hit[1].toFloat(), ref };
}

// --- Safe pure-JS GeoGebra Algebra Input parser (zero eval) ---

function parseLinearSide(expr) {
  // Returns { ax, by, c } where expr = ax*x + by*y + c
  const cleaned = expr.replace(/\s+/g, '').replace(/−/g, '-');
  if (!cleaned) return null;
  let ax = Frac.ZERO;
  let by = Frac.ZERO;
  let c = Frac.ZERO;

  // Split into signed terms (respecting unary signs and fractions like -1/2x)
  const tokens = cleaned.match(/[+-]?[^+-]+/g);
  if (!tokens || tokens.join('') !== cleaned) return null;

  for (let tok of tokens) {
    let sign = 1n;
    if (tok.startsWith('+')) tok = tok.slice(1);
    else if (tok.startsWith('-')) { sign = -1n; tok = tok.slice(1); }
    if (!tok) return null;

    // Strip '*' only when multiplying a coefficient or fraction by x or y; reject numeric products like 2*3.
    tok = tok.replace(/\*(?=[xy])/g, '');
    if (tok.includes('*')) return null;
    const mVar = /^([^xy]*)([xy])([^xy]*)$/.exec(tok);
    if (mVar) {
      const pre = mVar[1];
      const v = mVar[2];
      const post = mVar[3];
      if (pre && post) return null;
      let coeff;
      if (!pre && !post) coeff = Frac.ONE;
      else if (pre) coeff = parseRational(pre);
      else if (post.startsWith('/')) coeff = parseRational('1' + post);
      else return null;
      if (!coeff) return null;
      if (sign < 0n) coeff = coeff.neg();
      if (v === 'x') ax = ax.add(coeff);
      else by = by.add(coeff);
    } else if (tok.includes('x') || tok.includes('y')) {
      return null;
    } else {
      let val = parseRational(tok);
      if (!val) return null;
      if (sign < 0n) val = val.neg();
      c = c.add(val);
    }
  }
  return { ax, by, c };
}

export function parseLinearEquation(rawText) {
  const s = String(rawText || '').trim().replace(/−/g, '-');
  const eqIdx = s.indexOf('=');
  if (eqIdx < 0 || s.indexOf('=', eqIdx + 1) >= 0) return null;
  const lhs = parseLinearSide(s.slice(0, eqIdx));
  const rhs = parseLinearSide(s.slice(eqIdx + 1));
  if (!lhs || !rhs) return null;
  const a = lhs.ax.sub(rhs.ax);
  const b = lhs.by.sub(rhs.by);
  const c = rhs.c.sub(lhs.c);
  return makeLine(a, b, c);
}

function parsePointTuple(raw) {
  const m = /^\(\s*([^,]+)\s*,\s*([^)]+)\s*\)$/.exec(raw.trim().replace(/−/g, '-'));
  if (!m) return null;
  const x = parseRational(m[1]);
  const y = parseRational(m[2]);
  if (!x || !y) return null;
  return [x, y];
}

function splitTopArgs(argStr) {
  const out = [];
  let depth = 0;
  let cur = '';
  for (const ch of argStr) {
    if (ch === '(') depth++;
    else if (ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

export function parseAlgebraInput(rawText, state) {
  const trimmed = String(rawText || '').trim().replace(/−/g, '-');
  if (!trimmed) return { ok: false, error: 'Enter an equation, point, or command.' };

  const findPoint = (tok) => state.points.find((p) => normalizeLabel(p.label) === normalizeLabel(tok)) || null;
  const findLine = (tok) => state.lines.find((l) => normalizeLabel(l.label) === normalizeLabel(tok)) || null;

  const ensurePointArg = (tok, s) => {
    const existing = findPoint(tok);
    if (existing) return existing;
    const tup = parsePointTuple(tok);
    if (!tup) return null;
    const pt = makePoint(tup[0], tup[1], {
      id: s.nextPointId++,
      label: nextPointLabel(s.points),
      kind: 'free',
    });
    s.points.push(pt);
    return pt;
  };

  // Optional label prefix: "l3: ..." (validated against safe identifier characters)
  let labelPrefix = null;
  let body = trimmed;
  const colonIdx = trimmed.indexOf(':');
  if (colonIdx > 0) {
    const candidate = trimmed.slice(0, colonIdx).trim();
    if (!/^[A-Za-z][A-Za-z0-9_₀-₉]{0,11}$/.test(candidate)) {
      return { ok: false, error: 'Label must start with a letter and use only letters, digits, or subscripts.' };
    }
    labelPrefix = candidate;
    body = trimmed.slice(colonIdx + 1).trim();
  }

  // 1. Bare point tuple "(x, y)" or assigned "A = (x, y)"
  const eqPointMatch = /^([A-Za-z][A-Za-z0-9_₀-₉]*)\s*=\s*(\([^)]+\))$/.exec(body);
  if (eqPointMatch || (!labelPrefix && /^\([^)]+\)$/.test(body))) {
    const lbl = eqPointMatch ? eqPointMatch[1] : null;
    const tup = parsePointTuple(eqPointMatch ? eqPointMatch[2] : body);
    if (!tup) return { ok: false, error: 'Invalid point coordinates.' };
    return {
      ok: true,
      message: lbl ? `Point ${lbl}` : 'Added point',
      mutate: (s) => {
        const existing = lbl ? s.points.find((p) => normalizeLabel(p.label) === normalizeLabel(lbl)) : null;
        if (existing) {
          existing.x = tup[0];
          existing.y = tup[1];
          existing.kind = 'free';
          existing.hostLineId = null;
          existing.line1Id = null;
          existing.line2Id = null;
          existing.active = true;
          s.selectedPointId = existing.id;
          s.selectedLineId = null;
        } else {
          const pt = makePoint(tup[0], tup[1], {
            id: s.nextPointId++,
            label: lbl || nextPointLabel(s.points),
            kind: 'free',
          });
          s.points.push(pt);
          s.selectedPointId = pt.id;
          s.selectedLineId = null;
        }
        resolveConstruction(s.points, s.lines);
      },
    };
  }

  // 2. Geometric commands: Line(A, B), Parallel(A, l1), Perp(A, l1), Intersect(l1, l2), Point(l1)
  const cmdMatch = /^([A-Za-z]+)\s*\((.*)\)$/.exec(body);
  if (cmdMatch) {
    const cmd = cmdMatch[1].toLowerCase();
    const args = splitTopArgs(cmdMatch[2]);

    if (cmd === 'line' && args.length === 2) {
      const okA = Boolean(findPoint(args[0]) || parsePointTuple(args[0]));
      const okB = Boolean(findPoint(args[1]) || parsePointTuple(args[1]));
      if (!okA || !okB) return { ok: false, error: 'Line(A, B) expects two point labels or (x,y) pairs.' };
      return {
        ok: true,
        message: 'Added Line',
        mutate: (s) => {
          const p1 = ensurePointArg(args[0], s);
          const p2 = ensurePointArg(args[1], s);
          if (!p1 || !p2) return;
          const id = s.nextLineId++;
          const line = {
            id,
            label: labelPrefix || nextLineLabel(s.lines),
            kind: 'two-point',
            p1Id: p1.id,
            p2Id: p2.id,
            a: 1, b: 0, c: Frac.ZERO,
            active: true,
            defined: true,
          };
          s.lines.push(line);
          resolveConstruction(s.points, s.lines);
          s.selectedLineId = id;
          s.selectedPointId = null;
        },
      };
    }

    if ((cmd === 'parallel' || cmd === 'perp' || cmd === 'perpendicular') && args.length === 2) {
      // Allow either (Point, Line) or (Line, Point)
      let ptArg = args[0];
      let lnArg = args[1];
      let refLine = findLine(lnArg);
      if (!refLine && findLine(ptArg)) {
        refLine = findLine(ptArg);
        ptArg = args[1];
      }
      if (!refLine) return { ok: false, error: `${cmdMatch[1]} expects a point and an existing line (e.g. ${cmdMatch[1]}(A, l1)).` };
      if (!findPoint(ptArg) && !parsePointTuple(ptArg)) return { ok: false, error: `Unknown point "${ptArg}".` };
      const kind = cmd === 'parallel' ? 'parallel' : 'perp';
      const refId = refLine.id;
      return {
        ok: true,
        message: `Added ${kind === 'parallel' ? 'Parallel' : 'Perp'} line`,
        mutate: (s) => {
          const pt = ensurePointArg(ptArg, s);
          if (!pt) return;
          const id = s.nextLineId++;
          s.lines.push({
            id,
            label: labelPrefix || nextLineLabel(s.lines),
            kind,
            pointId: pt.id,
            refLineId: refId,
            a: 1, b: 0, c: Frac.ZERO,
            active: true,
            defined: true,
          });
          resolveConstruction(s.points, s.lines);
          s.selectedLineId = id;
          s.selectedPointId = null;
        },
      };
    }

    if (cmd === 'intersect' && args.length === 2) {
      const l1 = findLine(args[0]);
      const l2 = findLine(args[1]);
      if (!l1 || !l2) return { ok: false, error: 'Intersect(l1, l2) expects two existing line labels.' };
      if (!intersectLinesExact(l1, l2)) return { ok: false, error: 'Those two lines are parallel.' };
      return {
        ok: true,
        message: `Added Intersect(${l1.label}, ${l2.label})`,
        mutate: (s) => {
          const pt = makePoint(0, 0, {
            id: s.nextPointId++,
            label: labelPrefix || nextPointLabel(s.points),
            kind: 'intersection',
            line1Id: l1.id,
            line2Id: l2.id,
          });
          s.points.push(pt);
          resolveConstruction(s.points, s.lines);
          s.selectedPointId = pt.id;
          s.selectedLineId = null;
        },
      };
    }

    if (cmd === 'point' && args.length === 1) {
      const l1 = findLine(args[0]);
      if (!l1) return { ok: false, error: 'Point(l1) expects an existing line label.' };
      const proj = projectPointOntoLineExact(0, 0, l1);
      return {
        ok: true,
        message: `Added point on ${l1.label}`,
        mutate: (s) => {
          const pt = makePoint(proj[0], proj[1], {
            id: s.nextPointId++,
            label: labelPrefix || nextPointLabel(s.points),
            kind: 'on-line',
            hostLineId: l1.id,
          });
          s.points.push(pt);
          resolveConstruction(s.points, s.lines);
          s.selectedPointId = pt.id;
          s.selectedLineId = null;
        },
      };
    }

    if ((cmd === 'weight' || cmd === 'multiplicity') && args.length === 2) {
      const mVal = Number(args[1]);
      if (!Number.isInteger(mVal) || mVal < 1 || mVal > 9) {
        return { ok: false, error: 'Multiplicity must be an integer from 1 to 9.' };
      }
      const targetKey = normalizeLabel(args[0]);
      if (targetKey === 'hinf' || targetKey === 'h∞' || targetKey === 'inf' || targetKey === 'infinity') {
        return {
          ok: true,
          message: `Set H∞ multiplicity to ×${mVal}`,
          mutate: (s) => {
            s.infMultiplicity = mVal;
            s.coned = true;
          },
        };
      }
      const ln = findLine(args[0]);
      if (!ln) return { ok: false, error: `Unknown line "${args[0]}". Use a line label (e.g. l1) or Hinf.` };
      return {
        ok: true,
        message: `Set ${ln.label} multiplicity to ×${mVal}`,
        mutate: (s) => {
          const target = s.lines.find((l) => l.id === ln.id);
          if (target) {
            target.multiplicity = mVal;
            s.selectedLineId = target.id;
            s.selectedPointId = null;
          }
        },
      };
    }

    if (cmd === 'weights' && args.length === 1) {
      const mVal = Number(args[0]);
      if (!Number.isInteger(mVal) || mVal < 1 || mVal > 9) {
        return { ok: false, error: 'Weights(m) expects an integer from 1 to 9.' };
      }
      return {
        ok: true,
        message: `Set all multiplicities to ×${mVal}`,
        mutate: (s) => {
          for (const l of s.lines) {
            if (l.active) l.multiplicity = mVal;
          }
          if (s.coned) s.infMultiplicity = mVal;
        },
      };
    }

    return { ok: false, error: `Unknown command "${cmdMatch[1]}". Try Line, Parallel, Perp, Intersect, Point, Weight, or Weights.` };
  }

  // 3. Linear equation (optionally with label prefix "l2: x + y = 1" and trailing weight "^2" or "[m=2]")
  const eqRes = parseEquationWithMultiplicity(body);
  if (eqRes.ok) {
    const parsedLine = eqRes.line;
    const parsedMult = eqRes.multiplicity;
    return {
      ok: true,
      message: labelPrefix ? `Updated ${labelPrefix}` : (parsedMult && parsedMult > 1 ? `Added line (×${parsedMult})` : 'Added line'),
      mutate: (s) => {
        const existing = labelPrefix ? s.lines.find((l) => normalizeLabel(l.label) === normalizeLabel(labelPrefix)) : null;
        if (existing) {
          const sameEq = existing.a === parsedLine.a && existing.b === parsedLine.b && existing.c.eq(parsedLine.c);
          existing.a = parsedLine.a;
          existing.b = parsedLine.b;
          existing.c = parsedLine.c;
          if (parsedMult !== null) existing.multiplicity = parsedMult;
          if (!sameEq) {
            existing.kind = 'eq';
            existing.p1Id = null;
            existing.p2Id = null;
            existing.pointId = null;
            existing.refLineId = null;
          }
          existing.active = true;
          existing.defined = true;
          s.selectedLineId = existing.id;
          s.selectedPointId = null;
        } else {
          const id = s.nextLineId++;
          s.lines.push({
            ...parsedLine,
            multiplicity: parsedMult ?? 1,
            id,
            label: labelPrefix || nextLineLabel(s.lines),
            kind: 'eq',
            defined: true,
          });
          s.selectedLineId = id;
          s.selectedPointId = null;
        }
        resolveConstruction(s.points, s.lines);
      },
    };
  }
  if (/\^|\[m\s*=|exceed exact integer/i.test(body) || eqRes.error !== 'Invalid linear equation.') {
    return { ok: false, error: eqRes.error };
  }

  return { ok: false, error: 'Could not parse input. Try e.g. y = 2x - 1 ^2, A = (1, 2), Weight(l1, 3), or Parallel(A, l1).' };
}
