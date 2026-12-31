// Curated library of famous planar line arrangements & conforming piecewise domains.
// All line triples [a, b, c] denote a*x + b*y = c (exact integers or rationals).

import { analyzeArrangement2D, makeLine } from './planar.js';
import { toSubscript } from './construction.js';

export const PRESET_CATEGORIES = [
  'Reflection & Combinatorial',
  'Chamber Minima',
  'Freeness & Projective Classics',
  'Piecewise & Convex Domains',
];

export const QUICK_PRESET_IDS = [
  'braid_a3',
  'terao_a3_m2',
  'shi_3',
  'b2_2222',
  'ziegler_b',
  'l_shape_domain',
];

export const FEATURED_PRESETS_BY_MODE = {
  arrangements: ['braid_a3', 'terao_a3_m2', 'catalan_3', 'close_to_free', 'pappus', 'desargues', 'ziegler_b'],
  chambers: ['b2_2222', 'nonb2_2222', 'shi_3', 'ish_3', 'catalan_3', 'b3_slice', 'linial_3'],
  fields: ['l_shape_domain', 'pentagon_domain', 'annulus_domain', 'plus_shape_domain', 'braid_a3', 'catalan_3'],
};

export const PRESETS = [
  // --- Reflection & Combinatorial ---
  {
    id: 'braid_a3',
    category: 'Reflection & Combinatorial',
    label: 'Braid A₃',
    shortLabel: 'Braid A₃',
    badge: 'Free (1,2,3) · 12 ch',
    tip: '5 affine lines (x, y, x−y = 0 and x, y = 1) coned with H∞ give Coxeter A₃: 6 planes, 12 affine chambers, free with exponents (1, 2, 3).',
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 0, 1], [0, 1, 1]],
    selectedLineIdx: 2,
    domainCentroids: [[0.67, 0.33], [0.33, 0.67]],
    velPins: [{ x: 0.65, y: 0.28, u: 0.4, v: 0.6 }],
    vortexPins: [{ x: 0.32, y: 0.65, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'terao_a3_m2',
    category: 'Reflection & Combinatorial',
    label: 'Weighted A₃ (all m=2)',
    shortLabel: 'Weighted A₃ (m=2)',
    badge: 'Free (4,4,4) · m=2',
    tip: 'Constant multiarrangement (A₃, 2): all 5 affine lines and H∞ carry multiplicity m = 2 (Σm = 12). Free by Terao/Ziegler with balanced exponents (4, 4, 4) and no Euler field!',
    coned: true,
    lineMultiplicity: 2,
    infMultiplicity: 2,
    lines: [[1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 0, 1], [0, 1, 1]],
    selectedLineIdx: 2,
    domainCentroids: [[0.67, 0.33], [0.33, 0.67]],
    velPins: [],
    vortexPins: [{ x: 0.32, y: 0.65, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'shi_3',
    category: 'Reflection & Combinatorial',
    label: 'Shi(3)',
    shortLabel: 'Shi(3)',
    badge: 'Free (1,3,3) · 16 ch',
    tip: 'The Shi arrangement of type A₂ (6 affine lines, 16 = (3+1)² chambers). Coned with H∞ it is free with exponents (1, 3, 3).',
    coned: true,
    lines: [[1, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 1], [1, -1, 0], [1, -1, 1]],
    selectedLineIdx: 5,
    domainCentroids: [[2 / 3, 1 / 3], [1 / 3, 2 / 3], [4 / 3, 2 / 3], [1 / 3, -1 / 3]],
    velPins: [],
    vortexPins: [{ x: 0.7, y: 0.7, omega: 5.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'ish_3',
    category: 'Reflection & Combinatorial',
    label: 'Ish(3)',
    shortLabel: 'Ish(3)',
    badge: 'Free (1,3,3) · 4-pt',
    tip: 'The Ish arrangement has the same exponents (1, 3, 3) and 16 chambers as Shi(3), yet a non-isomorphic intersection lattice (has a 4-fold crossing).',
    coned: true,
    lines: [[1, -1, 0], [1, -1, 1], [1, 0, 0], [1, 0, 1], [1, 0, 2], [0, 1, 0]],
    selectedLineIdx: 4,
    domainCentroids: [[2 / 3, 1 / 3], [5 / 3, 1 / 3]],
    velPins: [],
    vortexPins: [{ x: 0.7, y: 0.35, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'catalan_3',
    category: 'Reflection & Combinatorial',
    label: 'Catalan(3)',
    shortLabel: 'Catalan(3)',
    badge: 'Free (1,4,5) · 30 ch',
    tip: 'The Catalan arrangement (9 lines, 30 affine chambers = (3,3,3) minimum). Coned with H∞ it is free with exponents (1, 4, 5).',
    coned: true,
    lines: [
      [1, 0, -1], [1, 0, 0], [1, 0, 1],
      [0, 1, -1], [0, 1, 0], [0, 1, 1],
      [1, -1, -1], [1, -1, 0], [1, -1, 1],
    ],
    selectedLineIdx: 4,
    domainCentroids: [[0.67, 0.33], [0.33, 0.67], [-0.33, 0.33], [-0.67, -0.33], [-0.33, -0.67], [0.33, -0.33]],
    velPins: [],
    vortexPins: [{ x: 0.5, y: 0.25, omega: 5.0 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'b3_slice',
    category: 'Reflection & Combinatorial',
    label: 'Coxeter B₃',
    shortLabel: 'Coxeter B₃',
    badge: 'Free (1,3,5) · 24 ch',
    tip: '8 affine lines coned with H∞ form the Coxeter B₃ mirror arrangement: 9 planes, 24 affine chambers, free with exponents (1, 3, 5).',
    coned: true,
    lines: [
      [1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 1, 0],
      [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
    ],
    selectedLineIdx: 2,
    domainCentroids: [
      [2 / 3, 1 / 3], [1 / 3, 2 / 3], [-1 / 3, 2 / 3], [-2 / 3, 1 / 3],
      [-2 / 3, -1 / 3], [-1 / 3, -2 / 3], [1 / 3, -2 / 3], [2 / 3, -1 / 3],
    ],
    velPins: [],
    vortexPins: [{ x: 0.35, y: 0.12, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'linial_3',
    category: 'Reflection & Combinatorial',
    label: 'Linial(3)',
    shortLabel: 'Linial(3)',
    badge: 'SPOG · 7 ch',
    tip: 'The Linial arrangement (3 lines in general position + H∞): 7 affine chambers, strictly plus-one generated (SPOG) with degrees (1, 2, 2, 2).',
    coned: true,
    lines: [[1, -1, 1], [1, 0, 1], [0, 1, 1]],
    selectedLineIdx: 0,
    domainCentroids: [[1.33, 0.67]],
    velPins: [],
    vortexPins: [{ x: 1.33, y: 0.67, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },

  // --- Chamber Minima ---
  {
    id: 'b2_2222',
    category: 'Chamber Minima',
    label: 'B₂ (2,2,2,2) · Min 25',
    shortLabel: 'B₂ (2,2,2,2)',
    badge: 'Min 25 · Free',
    tip: 'Four double parallel families in B₂-type cross-ratio position. Achieves the exact certified minimum of 25 affine chambers and is Free (1, 4, 4)!',
    coned: true,
    lines: [
      [1, 0, 0], [1, 0, 1],
      [0, 1, 0], [0, 1, 1],
      [1, 1, 0], [1, 1, 1],
      [1, -1, 0], [1, -1, 1],
    ],
    selectedLineIdx: 4,
    domainCentroids: [[0.5, 0.15], [0.85, 0.5], [0.5, 0.85], [0.15, 0.5]],
    velPins: [],
    vortexPins: [{ x: 0.5, y: 0.2, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'nonb2_2222',
    category: 'Chamber Minima',
    label: 'Non-B₂ (2,2,2,2) · Min 26',
    shortLabel: 'Non-B₂ (2,2,2,2)',
    badge: 'Min 26 · SPOG',
    tip: 'Four double parallel families NOT of B₂ type. Exact certified minimum is 26 chambers (25 is impossible!) and the cone is SPOG (1, 4, 5, 5).',
    coned: true,
    lines: [
      [0, 1, -1], [0, 1, 0],
      [1, 0, 0], [1, 0, 2],
      [1, 2, -2], [1, 2, 0],
      [2, 1, -1], [2, 1, 0],
    ],
    selectedLineIdx: 4,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },

  // --- Freeness & Projective Classics ---
  {
    id: 'close_to_free',
    category: 'Freeness & Projective Classics',
    label: 'Close-to-Free (SPOG)',
    shortLabel: 'Close-to-Free',
    badge: 'SPOG → Free',
    tip: 'SPOG arrangement with degrees (1, 3, 3, 3). Deleting the selected line x + 2y = −1 yields a Free arrangement (1, 2, 2)!',
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 1, -1], [1, 1, 0], [1, 2, -1]],
    selectedLineIdx: 4,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'pog_not_spog',
    category: 'Freeness & Projective Classics',
    label: 'POG, not SPOG',
    shortLabel: 'POG ≠ SPOG',
    badge: 'POG (1,4,4,4)',
    tip: '7 planes (6 affine lines + H∞) with 4 minimal generators (1, 4, 4, 4) whose unique syzygy has no linear coefficient — plus-one generated, yet NOT strictly so.',
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 1, -1], [3, 1, 2], [3, 1, 0], [4, 4, -3]],
    selectedLineIdx: 5,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'pappus',
    category: 'Freeness & Projective Classics',
    label: 'Pappus (9₃)',
    shortLabel: 'Pappus (9₃)',
    badge: '9 lines · 9 triples',
    tip: 'Classical Pappus configuration: 9 finite lines and 9 finite triple points. Generator degrees (1, 4, 6, 6, 6).',
    coned: false,
    lines: [
      [0, 1, -1], [1, -2, -2], [1, -1, -1], [1, 2, -2], [3, -4, -2],
      [1, 3, -2], [3, -2, 2], [2, 1, 1], [1, -10, 2],
    ],
    selectedLineIdx: 8,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'desargues',
    category: 'Freeness & Projective Classics',
    label: 'Desargues (10₃)',
    shortLabel: 'Desargues (10₃)',
    badge: '10 lines · 10 triples',
    tip: 'Classical Desargues configuration: 10 finite lines and 10 finite triple points (two perspective triangles + axis). Generator degrees (1, 5, 6, 7).',
    coned: false,
    lines: [
      [1, -1, -2], [1, 0, 0], [3, 2, 4], [0, 1, 1], [1, 2, -2],
      [1, 4, 3], [0, 1, 0], [1, 2, 2], [3, -4, 4], [1, 7, 3],
    ],
    selectedLineIdx: 9,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'ziegler_a',
    category: 'Freeness & Projective Classics',
    label: 'Ziegler A (mdr 6)',
    shortLabel: 'Ziegler A (mdr 6)',
    badge: 'Off conic · mdr 6',
    tip: '9 lines with 6 triple points (5 on the dashed ellipse, P₆ OFF it at (5/4, −3/4)). Drag P₆ along l₂ onto the ellipse at (3/4, −1/4) to watch mdr drop from 6 to 5!',
    coned: false,
    showZieglerConic: true,
    lines: [
      [1, 0, 0], [2, 2, 1], [0, 1, 0], [1, 1, 1], [0, 1, 1],
      [4, 5, 3], [4, 2, 3], [3, 5, 0], [5, 3, 4],
    ],
    points: [
      { label: 'O', kind: 'free', x: 0, y: 0, locked: true },
      { label: 'Q', kind: 'free', x: '1/2', y: '1/2', locked: true },
      { label: 'P₆', kind: 'on-line', x: '5/4', y: '-3/4', hostLineIdx: 1 },
    ],
    lineDefs: [
      { lineIdx: 7, kind: 'two-point', p1Label: 'O', p2Label: 'P₆' },
      { lineIdx: 8, kind: 'two-point', p1Label: 'Q', p2Label: 'P₆' },
    ],
    selectedLineIdx: 8,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'ziegler_b',
    category: 'Freeness & Projective Classics',
    label: 'Ziegler B (mdr 5)',
    shortLabel: 'Ziegler B (mdr 5)',
    badge: 'On conic · mdr 5',
    tip: 'Isomorphic lattice to Ziegler A, with P₆ on the conic 4x² + 5xy + 3y² − 3x − 3y = 0 at (3/4, −1/4), forcing a degree-5 derivation (1, 5, 6, 6, 6)! Drag P₆ along l₂ to watch mdr jump to 6.',
    coned: false,
    showZieglerConic: true,
    lines: [
      [1, 0, 0], [2, 2, 1], [0, 1, 0], [1, 1, 1], [0, 1, 1],
      [4, 5, 3], [4, 2, 3], [1, 3, 0], [3, 1, 2],
    ],
    points: [
      { label: 'O', kind: 'free', x: 0, y: 0, locked: true },
      { label: 'Q', kind: 'free', x: '1/2', y: '1/2', locked: true },
      { label: 'P₆', kind: 'on-line', x: '3/4', y: '-1/4', hostLineIdx: 1 },
    ],
    lineDefs: [
      { lineIdx: 7, kind: 'two-point', p1Label: 'O', p2Label: 'P₆' },
      { lineIdx: 8, kind: 'two-point', p1Label: 'Q', p2Label: 'P₆' },
    ],
    selectedLineIdx: 8,
    domainCentroids: [],
    velPins: [],
    vortexPins: [],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },

  // --- Piecewise & Convex Domains ---
  {
    id: 'pentagon_domain',
    category: 'Piecewise & Convex Domains',
    label: 'Pentagon',
    shortLabel: 'Pentagon',
    badge: '1 cell · convex',
    tip: 'Single convex pentagon chamber carved by 5 lines. Ideal for comparing unconstrained vs boundary-tangent polynomial fits.',
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 0, 2], [0, 1, 2], [1, 1, 3]],
    selectedLineIdx: 4,
    domainCentroids: [[0.9, 0.9]],
    velPins: [
      { x: 0.45, y: 0.45, u: 0.8, v: -0.7 },
      { x: 1.55, y: 0.55, u: 0.3, v: 0.9 },
    ],
    vortexPins: [{ x: 0.9, y: 0.95, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'l_shape_domain',
    category: 'Piecewise & Convex Domains',
    label: 'L-Shape (3 cells)',
    shortLabel: 'L-Shape (3 cells)',
    badge: '3 cells · 1D ker',
    tip: '3 unit-square chambers glued along 2 interior seams and a re-entrant corner. At degree 5, C¹, div-free, 3 velocities + 1 vortex give rank 7 / dim 8 with a 1D invisible kernel!',
    coned: true,
    lines: [[1, 0, 0], [1, 0, 1], [1, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2]],
    selectedLineIdx: 1,
    domainCentroids: [[0.5, 0.5], [1.5, 0.5], [0.5, 1.5]],
    velPins: [
      { x: 0.5, y: 0.5, u: 1.0, v: -1.0 },
      { x: 1.5, y: 0.5, u: 0.0, v: 1.0 },
      { x: 0.5, y: 1.5, u: -1.0, v: 0.0 },
    ],
    vortexPins: [{ x: 1.0, y: 0.5, omega: -3.0 }],
    fieldSettings: { degree: 5, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'annulus_domain',
    category: 'Piecewise & Convex Domains',
    label: 'Square Ring (8 cells)',
    shortLabel: 'Square Ring',
    badge: '8 cells · hole',
    tip: '8 outer chambers selected around an unselected central hole [−1, 1]². Tangency acts on both the outer and inner boundary loops.',
    coned: true,
    lines: [
      [1, 0, -2], [1, 0, -1], [1, 0, 1], [1, 0, 2],
      [0, 1, -2], [0, 1, -1], [0, 1, 1], [0, 1, 2],
    ],
    selectedLineIdx: 1,
    domainCentroids: [
      [-1.5, -1.5], [0, -1.5], [1.5, -1.5],
      [-1.5, 0], [1.5, 0],
      [-1.5, 1.5], [0, 1.5], [1.5, 1.5],
    ],
    velPins: [
      { x: 0, y: -1.5, u: 1.0, v: 0.0 },
      { x: 1.5, y: 0, u: 0.0, v: 1.0 },
      { x: 0, y: 1.5, u: -1.0, v: 0.0 },
      { x: -1.5, y: 0, u: 0.0, v: -1.0 },
    ],
    vortexPins: [{ x: 1.5, y: -1.5, omega: 3.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'plus_shape_domain',
    category: 'Piecewise & Convex Domains',
    label: 'Plus-Shape (5 cells)',
    shortLabel: 'Plus-Shape',
    badge: '5 cells · 0-wall core',
    tip: '5 unit-square chambers forming a cross whose center cell [1, 2]² has ZERO exterior walls — constrained entirely through Cʳ gluing to its 4 neighbors.',
    coned: true,
    lines: [
      [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3],
      [0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 1, 3],
    ],
    selectedLineIdx: 1,
    domainCentroids: [[1.5, 1.5], [0.5, 1.5], [2.5, 1.5], [1.5, 0.5], [1.5, 2.5]],
    velPins: [
      { x: 0.5, y: 1.5, u: 0.0, v: -0.9 },
      { x: 2.5, y: 1.5, u: 0.0, v: 0.9 },
    ],
    vortexPins: [{ x: 1.5, y: 1.5, omega: 6.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
];

export const DOMAIN_QUICK_PRESET_IDS = [
  'pentagon_domain',
  'l_shape_domain',
  'annulus_domain',
  'plus_shape_domain',
];

export function getPresetById(id) {
  return PRESETS.find((p) => p.id === id) || PRESETS[0];
}

export function instantiatePresetLines(preset) {
  const defaultMult = Math.max(1, Math.min(9, Math.trunc(preset.lineMultiplicity ?? 1)));
  return preset.lines
    .map((entry, idx) => {
      const [a, b, c, mOpt] = entry;
      const multiplicity = mOpt !== undefined ? mOpt : defaultMult;
      const l = makeLine(a, b, c, { id: idx + 1, active: true, multiplicity });
      if (!l) return null;
      return { ...l, label: `l${toSubscript(idx + 1)}`, kind: 'eq', defined: true };
    })
    .filter(Boolean);
}

// Ziegler conic in the chart 2X + Y + 2Z = 1:
// 4x^2 + 5xy + 3y^2 - 3x - 3y = 0
export function evalZieglerConic(x, y) {
  return 4 * x * x + 5 * x * y + 3 * y * y - 3 * x - 3 * y;
}

export function zieglerEllipsePoints(samples = 160) {
  // Center at (cx, cy) solving grad = 0: 8x+5y=3, 5x+6y=3 => (3/23, 9/23)
  const cx = 3 / 23;
  const cy = 9 / 23;
  // Constant term at center: 4 cx^2 + 5 cx cy + 3 cy^2 - 3 cx - 3 cy = -18/23
  const rhs = 18 / 23;
  // Quadratic form Q = [[4, 2.5], [2.5, 3]]
  const tr = 7;
  const diff = 1;
  const disc = Math.sqrt(diff * diff + 4 * 2.5 * 2.5);
  const lam1 = 0.5 * (tr + disc);
  const lam2 = 0.5 * (tr - disc);
  const theta = 0.5 * Math.atan2(5, 1);
  const ct = Math.cos(theta);
  const st = Math.sin(theta);
  const r1 = Math.sqrt(rhs / lam1);
  const r2 = Math.sqrt(rhs / lam2);
  const pts = [];
  for (let i = 0; i <= samples; i++) {
    const t = (i / samples) * Math.PI * 2;
    const u = r1 * Math.cos(t);
    const v = r2 * Math.sin(t);
    pts.push([cx + u * ct - v * st, cy + u * st + v * ct]);
  }
  return pts;
}

const thumbCache = new Map();

function clipLineToBox(a, b, c, x0, x1, y0, y1) {
  const pts = [];
  const eps = 1e-9;
  if (Math.abs(b) > eps) {
    const yl = (c - a * x0) / b;
    if (yl >= y0 - eps && yl <= y1 + eps) pts.push([x0, yl]);
    const yr = (c - a * x1) / b;
    if (yr >= y0 - eps && yr <= y1 + eps) pts.push([x1, yr]);
  }
  if (Math.abs(a) > eps) {
    const xb = (c - b * y0) / a;
    if (xb >= x0 - eps && xb <= x1 + eps) pts.push([xb, y0]);
    const xt = (c - b * y1) / a;
    if (xt >= x0 - eps && xt <= x1 + eps) pts.push([xt, y1]);
  }
  const uniq = [];
  for (const p of pts) {
    if (!uniq.some((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6)) uniq.push(p);
  }
  return uniq.length >= 2 ? [uniq[0], uniq[1]] : null;
}

export function buildPresetThumbSVG(preset) {
  if (thumbCache.has(preset.id)) return thumbCache.get(preset.id);
  const lines = instantiatePresetLines(preset);
  const analysis = analyzeArrangement2D(lines, {
    coned: preset.coned,
    infMultiplicity: preset.infMultiplicity ?? 1,
  });

  const matchedPolys = [];
  if (preset.domainCentroids?.length) {
    const used = new Set();
    for (const [dcx, dcy] of preset.domainCentroids) {
      let bestIdx = -1;
      let bestD = Infinity;
      analysis.chambers.forEach((ch, idx) => {
        if (!ch.bounded || used.has(idx)) return;
        const d = Math.hypot(ch.centroid[0] - dcx, ch.centroid[1] - dcy);
        if (d < bestD) { bestD = d; bestIdx = idx; }
      });
      if (bestIdx >= 0 && bestD < 0.75) {
        used.add(bestIdx);
        matchedPolys.push(analysis.chambers[bestIdx].poly);
      }
    }
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const expand = (x, y) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  };

  let padFrac = 0.32;
  const triples = analysis.points.filter((p) => p.multiplicity >= 3 && Math.abs(p.xf) <= 12 && Math.abs(p.yf) <= 12);

  if (preset.category === 'Piecewise & Convex Domains' && matchedPolys.length > 0) {
    padFrac = 0.36;
    for (const poly of matchedPolys) for (const [vx, vy] of poly) expand(vx, vy);
  } else if (triples.length >= 6) {
    padFrac = 0.34;
    for (const pt of triples) expand(pt.xf, pt.yf);
  } else {
    for (const pt of analysis.points) {
      if (Math.abs(pt.xf) <= 10 && Math.abs(pt.yf) <= 10) expand(pt.xf, pt.yf);
    }
    for (const ch of analysis.chambers) {
      if (!ch.bounded) continue;
      for (const [vx, vy] of ch.poly) {
        if (Math.abs(vx) <= 10 && Math.abs(vy) <= 10) expand(vx, vy);
      }
    }
  }

  if (!Number.isFinite(minX)) {
    minX = -2; maxX = 2; minY = -2; maxY = 2;
  }
  const span = Math.max(maxX - minX, maxY - minY, 1.5);
  const half = 0.5 * span * (1 + padFrac);
  const wcx = 0.5 * (minX + maxX);
  const wcy = 0.5 * (minY + maxY);
  const x0 = wcx - half, x1 = wcx + half, y0 = wcy - half, y1 = wcy + half;
  const size = 48;
  const sx = (x) => ((x - x0) / (x1 - x0)) * size;
  const sy = (y) => size - ((y - y0) / (y1 - y0)) * size;
  const fmt = (v) => v.toFixed(1);

  const parts = [
    `<svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" aria-hidden="true">`,
    `<rect width="${size}" height="${size}" rx="6" fill="#f6faf8"/>`,
  ];

  if (preset.category === 'Piecewise & Convex Domains' && matchedPolys.length > 0) {
    for (const poly of matchedPolys) {
      const pts = poly.map(([vx, vy]) => `${fmt(sx(vx))},${fmt(sy(vy))}`).join(' ');
      parts.push(`<polygon points="${pts}" fill="rgba(0,109,102,0.22)" stroke="#006d66" stroke-width="0.9"/>`);
    }
  }

  if (preset.showZieglerConic) {
    const ePts = zieglerEllipsePoints(64)
      .map(([ex, ey]) => `${fmt(sx(ex))},${fmt(sy(ey))}`)
      .join(' ');
    parts.push(`<polyline points="${ePts}" fill="none" stroke="#d97706" stroke-width="1" stroke-dasharray="2.4 1.8"/>`);
  }

  for (const ln of lines) {
    const seg = clipLineToBox(ln.a, ln.b, ln.c.toFloat(), x0, x1, y0, y1);
    if (!seg) continue;
    const [[px0, py0], [px1, py1]] = seg;
    const vx0 = sx(px0), vy0 = sy(py0), vx1 = sx(px1), vy1 = sy(py1);
    if ((ln.multiplicity ?? 1) >= 2) {
      const len = Math.hypot(vx1 - vx0, vy1 - vy0) || 1;
      const nx = (-(vy1 - vy0) / len) * 1.1;
      const ny = ((vx1 - vx0) / len) * 1.1;
      parts.push(`<line x1="${fmt(vx0 + nx)}" y1="${fmt(vy0 + ny)}" x2="${fmt(vx1 + nx)}" y2="${fmt(vy1 + ny)}" stroke="#1c4f60" stroke-width="0.95" stroke-opacity="0.88"/>`);
      parts.push(`<line x1="${fmt(vx0 - nx)}" y1="${fmt(vy0 - ny)}" x2="${fmt(vx1 - nx)}" y2="${fmt(vy1 - ny)}" stroke="#1c4f60" stroke-width="0.95" stroke-opacity="0.88"/>`);
    } else {
      parts.push(`<line x1="${fmt(vx0)}" y1="${fmt(vy0)}" x2="${fmt(vx1)}" y2="${fmt(vy1)}" stroke="#1c4f60" stroke-width="1.05" stroke-opacity="0.82"/>`);
    }
  }

  for (const pt of triples) {
    const px = sx(pt.xf), py = sy(pt.yf);
    if (px >= -2 && px <= size + 2 && py >= -2 && py <= size + 2) {
      parts.push(`<circle cx="${fmt(px)}" cy="${fmt(py)}" r="1.7" fill="#d97706"/>`);
    }
  }

  parts.push('</svg>');
  const svg = parts.join('');
  thumbCache.set(preset.id, svg);
  return svg;
}
