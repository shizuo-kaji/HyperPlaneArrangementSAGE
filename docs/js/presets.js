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

export const FEATURED_PRESETS_BY_MODE = {
  arrangements: ['braid_a3', 'terao_a3_m2', 'shi_3', 'ish_3', 'catalan_3', 'close_to_free', 'pappus', 'ziegler_pair'],
  chambers: ['b2_2222', 'nonb2_2222', 'shi_3', 'ish_3', 'catalan_3', 'b3_slice', 'linial_3'],
  fields: ['pentagon_domain', 'l_shape_domain', 'annulus_domain', 'plus_shape_domain', 'braid_a3', 'catalan_3'],
};

export const MODE_PRESET_IDS = {
  arrangements: [
    'braid_a3', 'terao_a3_m2', 'shi_3', 'ish_3', 'catalan_3', 'b3_slice',
    'linial_3', 'b2_2222', 'nonb2_2222', 'close_to_free', 'pog_not_spog',
    'pappus', 'desargues', 'ziegler_pair',
  ],
  chambers: [
    'b2_2222', 'nonb2_2222', 'catalan_3', 'shi_3', 'ish_3', 'b3_slice',
    'braid_a3', 'linial_3',
  ],
  fields: [
    'pentagon_domain', 'l_shape_domain', 'annulus_domain', 'plus_shape_domain',
    'braid_a3', 'catalan_3', 'b3_slice', 'shi_3',
  ],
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
    guide: {
      arrangements: 'Coxeter A₃ is free with exponents (1, 2, 3) summing to 6 planes.',
      chambers: 'Two triple crossings reduce the generic max of 14 affine chambers to 12.',
      fields: 'Two triangles glued along the diagonal seal exterior walls with zero leakage and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Select any line to check Addition–Deletion–Restriction, or open the 3D cone view to see all 6 planes meeting at (0,0,0).',
      chambers: 'Drag parallel lines to break the triple crossings at (0, 0) and (1, 1) and watch the count climb from 12 toward 14.',
      fields: 'Compare Proposed (ξ·n = 0, ∇·ξ = 0) on the left against the unconstrained baseline on the right.',
    },
    guideAction: {
      arrangements: { id: 'toggle-hide-line', label: 'Hide H (compare A′)' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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
    tip: 'Constant multiarrangement (A₃, 2): all 5 affine lines and H∞ carry multiplicity m = 2 (Σm = 12). Free with balanced exponents (4, 4, 4) and no Euler field.',
    guide: {
      arrangements: 'Constant weight m = 2 gives balanced exponents (4, 4, 4) summing to Σm = 12, with no Euler field.',
      chambers: 'Weights leave the affine chamber count at 12; add or remove parallel translates to change real chambers.',
      fields: 'Fields uses the underlying simple walls Σ, keeping zero wall leakage and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Click any ×2 pill to step multiplicity to ×1 or ×3 and watch weighted Addition–Deletion shift the exponents.',
      chambers: 'Multiplicities weight the algebraic divisor D(A, m) without adding distinct affine lines.',
      fields: 'Switch back to Arrangements to see how m(H) governs the module D(A, m).',
    },
    guideAction: {
      arrangements: { id: 'reset-mult', label: 'Reset m = 1' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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
    tip: 'The Shi arrangement of type A₂ (6 affine lines, m = (2,2,2), max = 19, 3 triple crossings → 16 chambers). Coned with H∞ it is free with exponents (1, 3, 3).',
    guide: {
      arrangements: 'Shi(3) is free with exponents (1, 3, 3) — compare it side-by-side with Ish(3) on ℝP².',
      chambers: 'Three double families m = (2, 2, 2) with three triple crossings reduce 19 to 16 chambers.',
      fields: 'Four triangles linked across shared edges seal all outer walls with zero escapes and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Shi(3) and Ish(3) share identical χ(t) and exponents (1, 3, 3), yet Ish(3) has a 4-fold flat on H∞.',
      chambers: 'Drag any line off a triple crossing to climb back toward the generic maximum of 19.',
      fields: 'Toggle C⁻¹ vs C¹ to see the edge-sharing triangles decouple across their seams.',
    },
    guideAction: {
      arrangements: { id: 'compare-shi-ish', label: 'Compare Shi ↔ Ish on ℝP²' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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
    badge: 'Free (1,3,3) · ∞ 4-pt',
    tip: 'The Ish arrangement (6 affine lines, m = (2,3,1), max = 18, two finite triple crossings → 16 chambers). Its 4-fold flat lies on H∞ (3 vertical lines + H∞).',
    guide: {
      arrangements: 'Same exponents (1, 3, 3) and χ(t) as Shi(3), yet a 4-fold intersection sits on H∞ at infinity.',
      chambers: 'Two finite triple crossings reduce the generic max of 18 (for m = (2, 3, 1)) to 16 chambers.',
      fields: 'Two triangles sharing an interior seam hold ξ·n = 0 and ∇·ξ = 0 across the combined diamond.',
    },
    guideMore: {
      arrangements: 'Open Shi ↔ Ish on ℝP² to see Ish(3)’s three parallel vertical lines meeting H∞ in a 4-fold point.',
      chambers: 'Even though Ish(3) and Shi(3) both count 16 chambers, their multiplicity vectors and crossing profiles differ.',
      fields: 'Toggle C⁻¹ vs C¹ to compare glued versus independent polynomial pieces along the shared diagonal.',
    },
    guideAction: {
      arrangements: { id: 'compare-shi-ish', label: 'Compare Shi ↔ Ish on ℝP²' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
    coned: true,
    lines: [[1, -1, 0], [1, -1, 1], [1, 0, 0], [1, 0, 1], [1, 0, 2], [0, 1, 0]],
    selectedLineIdx: 4,
    domainCentroids: [[1 / 3, -1 / 3], [2 / 3, 1 / 3]],
    velPins: [{ x: 0.67, y: 0.33, u: 0.5, v: 0.4 }],
    vortexPins: [{ x: 0.33, y: -0.33, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'catalan_3',
    category: 'Reflection & Combinatorial',
    label: 'Catalan(3)',
    shortLabel: 'Catalan(3)',
    badge: 'Free (1,4,5) · 30 ch',
    tip: 'The Catalan arrangement (9 lines, m = (3,3,3), 30 affine chambers = exact minimum). Coned with H∞ it is free with exponents (1, 4, 5).',
    guide: {
      arrangements: 'Three triple parallel families give a free cone with exponents (1, 4, 5).',
      chambers: 'Exact minimum of 30 chambers for m = (3, 3, 3), saving 7 from the generic max of 37.',
      fields: 'Six triangles form a closed hexagonal patch with zero wall escapes and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Hide any line or change its multiplicity to watch Addition–Deletion shift the degree sequence.',
      chambers: 'Drag any line off a triple crossing to watch the chamber count rise toward 37.',
      fields: 'Compare wall leakage and divergence across the hexagon against the unconstrained baseline.',
    },
    guideAction: {
      arrangements: { id: 'toggle-hide-line', label: 'Hide H (compare A′)' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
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
    tip: '8 affine lines (m = (3,3,1,1), generic max = 31) coned with H∞ give Coxeter B₃: 9 planes, 5 multiple crossings saving ω = 7 (31 → 24 chambers), free (1, 3, 5).',
    guide: {
      arrangements: 'Symmetric reflection cone with exponents (1, 3, 5) and a 4-fold crossing at the origin.',
      chambers: 'Two triple families and two diagonals, m = (3, 3, 1, 1): five multiple crossings save 7 chambers, 31 → 24.',
      fields: 'Eight right triangles fill the square [−1, 1]² around the origin with sealed outer walls.',
    },
    guideMore: {
      arrangements: 'Open the 3D cone view to see all 9 mirror planes meeting at (0, 0, 0).',
      chambers: 'One 4-fold crossing at (0, 0) saves 3 chambers, and four 3-fold crossings at (±1, ±1) save 1 each.',
      fields: 'Switch C⁰ to C⁻¹ to watch the eight wedge triangles decouple across their interior seams.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-3d', label: 'Show 3D cone' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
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
    tip: '3 generic lines (m = (1,1,1)) coned with H∞: 7 affine chambers, strictly plus-one generated (SPOG) with degrees (1, 2, 2, 2).',
    guide: {
      arrangements: 'The simplest non-free cone: 3 generic lines + H∞ are SPOG (1, 2, 2, 2).',
      chambers: 'Generic maximum of 7 chambers for m = (1, 1, 1); make them concurrent to reach 6.',
      fields: 'A single triangle keeps the Proposed vortex trapped inside with A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Run Find free addition to preview lines through crossings that restore freeness.',
      chambers: 'Drag any line through the intersection of the other two to drop from 7 to 6.',
      fields: 'Compare how the unconstrained baseline leaks through the triangle’s three edges.',
    },
    guideAction: {
      arrangements: { id: 'find-free-add', label: 'Find free addition' },
      chambers: { id: 'reduce-lines', label: 'Find fewer chambers' },
      fields: { id: 'sample-noisy-pins', label: 'Sample 18 noisy pins' },
    },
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
    tip: 'Four double parallel families m = (2,2,2,2) in B₂ cross-ratio position. Achieves the exact certified minimum of 25 affine chambers (33 − 8 = 25) and is Free (1, 4, 4).',
    guide: {
      arrangements: 'B₂ cross-ratio symmetry makes this minimal (2,2,2,2) configuration free with exponents (1, 4, 4).',
      chambers: 'Exact certified minimum is 25 (generic max 33, ω = 8 saved by two 4-fold and two 3-fold crossings).',
      fields: 'Four triangles fill the unit square [0, 1]² around their shared center vertex (1/2, 1/2).',
    },
    guideMore: {
      arrangements: 'Compare directly against Non-B₂ (2,2,2,2), which is SPOG (1, 4, 5, 5).',
      chambers: 'Click Separate to jump to 33 chambers, then Find fewer to try descending back to 25.',
      fields: 'Toggle C⁻¹ vs C⁰ to test continuity across the four diagonals meeting at (1/2, 1/2).',
    },
    guideAction: {
      arrangements: { id: 'toggle-hide-line', label: 'Hide H (compare A′)' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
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
    tip: 'Four double parallel families m = (2,2,2,2) NOT of B₂ type. Exact certified minimum is 26 chambers (25 is impossible!) and the cone is SPOG (1, 4, 5, 5).',
    guide: {
      arrangements: 'Breaking B₂ cross-ratio turns the minimal cone from Free (1, 4, 4) into SPOG (1, 4, 5, 5).',
      chambers: 'Count 25 is certified impossible here: exact minimum is 26 (down from generic max 33).',
      fields: 'Two adjacent cells share an interior seam, holding exact ξ·n = 0 and ∇·ξ = 0 across the patch.',
    },
    guideMore: {
      arrangements: 'Compare the characteristic polynomial and degrees against B₂ (2,2,2,2).',
      chambers: 'Slide the parallel offsets to test which counts between 26 and 33 are reachable.',
      fields: 'Use the Cells tool to expand Σ across additional bounded chambers.',
    },
    guideAction: {
      arrangements: { id: 'find-free-add', label: 'Find free addition' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
    coned: true,
    lines: [
      [0, 1, -1], [0, 1, 0],
      [1, 0, 0], [1, 0, 2],
      [1, 2, -2], [1, 2, 0],
      [2, 1, -1], [2, 1, 0],
    ],
    selectedLineIdx: 4,
    domainCentroids: [[1.156, -2.844], [1.556, -2.444]],
    velPins: [{ x: 1.16, y: -2.84, u: 0.4, v: 0.5 }],
    vortexPins: [{ x: 1.56, y: -2.44, omega: 4.0 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },

  // --- Freeness & Projective Classics ---
  {
    id: 'close_to_free',
    category: 'Freeness & Projective Classics',
    label: 'Close-to-Free (SPOG)',
    shortLabel: 'Close-to-Free',
    badge: 'SPOG → Free',
    tip: 'SPOG arrangement with degrees (1, 3, 3, 3) and 13 chambers. Hiding x + 2y = −1 yields a Free arrangement (1, 2, 2).',
    guide: {
      arrangements: 'Hide the selected line H to drop from SPOG (1, 3, 3, 3) to Free (1, 2, 2).',
      chambers: 'Slide x + 2y = −1 across existing crossings to drop below 13 chambers.',
      fields: 'Two adjacent triangles share a seam with sealed exterior walls and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Run Find free addition to preview lines that promote this SPOG arrangement back to Free.',
      chambers: 'Each newly created triple crossing reduces the affine chamber count by 1.',
      fields: 'Add pins inside either triangle to compare constrained vs unconstrained trajectories.',
    },
    guideAction: {
      arrangements: { id: 'toggle-hide-line', label: 'Hide H (→ Free!)' },
      chambers: { id: 'reduce-lines', label: 'Find fewer chambers' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 1, -1], [1, 1, 0], [1, 2, -1]],
    selectedLineIdx: 4,
    domainCentroids: [[-1 / 3, -0.5], [-1 / 3, -1 / 6]],
    velPins: [{ x: -0.35, y: -0.5, u: 0.4, v: 0.4 }],
    vortexPins: [{ x: -0.33, y: -0.17, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'pog_not_spog',
    category: 'Freeness & Projective Classics',
    label: 'POG, not SPOG',
    shortLabel: 'POG ≠ SPOG',
    badge: 'POG (1,4,4,4)',
    tip: '7 planes (6 affine lines + H∞, 19 chambers) with 4 minimal generators (1, 4, 4, 4) whose unique syzygy has no linear coefficient — plus-one generated, yet NOT strictly so.',
    guide: {
      arrangements: 'Degrees (1, 4, 4, 4) have a unique syzygy with no linear entry — POG, yet not SPOG.',
      chambers: 'Six affine lines cut 19 chambers (7 bounded polygons); drag lines to merge crossings.',
      fields: 'Two adjacent cells share a seam and preserve ξ·n = 0 and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Expand Generators & Saito certificate to inspect the signed cofactors.',
      chambers: 'Look at the crossing profile p_k chips to highlight every multiple intersection.',
      fields: 'Compare wall leakage and divergence against the unconstrained baseline.',
    },
    guideAction: {
      arrangements: { id: 'toggle-hide-line', label: 'Hide H (compare A′)' },
      chambers: { id: 'reduce-lines', label: 'Find fewer chambers' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 1, -1], [3, 1, 2], [3, 1, 0], [4, 4, -3]],
    selectedLineIdx: 5,
    domainCentroids: [[-0.44, -0.44], [-0.25, -0.25]],
    velPins: [{ x: -0.44, y: -0.44, u: 0.4, v: -0.3 }],
    vortexPins: [{ x: -0.25, y: -0.25, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'pappus',
    category: 'Freeness & Projective Classics',
    label: 'Pappus (9₃)',
    shortLabel: 'Pappus (9₃)',
    badge: '9 lines · 9 triples',
    tip: 'Classical Pappus configuration: 9 finite lines and 9 finite triple points (ω = 9). Generator degrees (1, 4, 6, 6, 6).',
    guide: {
      arrangements: 'Classical 9₃ configuration with 9 finite triple points and degrees (1, 4, 6, 6, 6).',
      chambers: 'Nine triple crossings save ω = 9 chambers; shifting a line splits each triple into three double crossings.',
      fields: 'Two adjacent triangles inside the Pappus star maintain exact ξ·n = 0 and ∇·ξ = 0.',
    },
    guideMore: {
      arrangements: 'Hover nodes in the Hasse diagram to highlight each triple incidence across the lines.',
      chambers: 'Breaking a single triple point turns it into three simple crossings and adds 1 chamber.',
      fields: 'Use the Cells tool to extend Σ across neighboring triangles.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-rp2', label: 'Open ℝP² disk' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
    coned: false,
    lines: [
      [0, 1, -1], [1, -2, -2], [1, -1, -1], [1, 2, -2], [3, -4, -2],
      [1, 3, -2], [3, -2, 2], [2, 1, 1], [1, -10, 2],
    ],
    selectedLineIdx: 8,
    domainCentroids: [[0.778, -1.222], [0.394, -0.909]],
    velPins: [{ x: 0.78, y: -1.22, u: 0.4, v: 0.3 }],
    vortexPins: [{ x: 0.40, y: -0.91, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'desargues',
    category: 'Freeness & Projective Classics',
    label: 'Desargues (10₃)',
    shortLabel: 'Desargues (10₃)',
    badge: '10 lines · 10 triples',
    tip: 'Classical Desargues configuration: 10 finite lines and 10 finite triple points (ω = 10). Generator degrees (1, 5, 6, 7).',
    guide: {
      arrangements: 'Two perspective triangles and their axis create 10 finite triple points, degrees (1, 5, 6, 7).',
      chambers: 'Ten triple crossings save ω = 10 chambers from the generic maximum.',
      fields: 'Two edge-sharing triangles carry a divergence-free wall-tangent flow with zero escapes.',
    },
    guideMore: {
      arrangements: 'Scroll the Hasse diagram horizontally to inspect all rank-2 flats.',
      chambers: 'Translating any line breaks three triple points at once and raises the chamber count sharply.',
      fields: 'Compare wall leakage and divergence against the unconstrained baseline.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-rp2', label: 'Open ℝP² disk' },
      chambers: { id: 'separate-lines', label: 'Separate lines' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
    coned: false,
    lines: [
      [1, -1, -2], [1, 0, 0], [3, 2, 4], [0, 1, 1], [1, 2, -2],
      [1, 4, 3], [0, 1, 0], [1, 2, 2], [3, -4, 4], [1, 7, 3],
    ],
    selectedLineIdx: 9,
    domainCentroids: [[-2.458, 0.542], [-2.125, 0.875]],
    velPins: [{ x: -2.45, y: 0.54, u: 0.35, v: 0.35 }],
    vortexPins: [{ x: -2.12, y: 0.87, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },
  {
    id: 'ziegler_pair',
    category: 'Freeness & Projective Classics',
    label: 'Ziegler Pair (mdr 5 ↔ 6)',
    shortLabel: 'Ziegler Pair',
    badge: 'Conic jump · mdr 5↔6',
    tip: '9 lines with 6 triple points: 5 lie on the dashed conic 4x² + 5xy + 3y² − 3x − 3y = 0, and moving P₆ along l₂ on/off the conic toggles mdr(A) between 5 and 6 with the same intersection lattice.',
    guide: {
      arrangements: 'Drag P₆ along l₂ on or off the dashed conic: the lattice stays identical, yet mdr(A) jumps 5 ↔ 6!',
      chambers: 'Same intersection lattice and chamber count on and off the conic — combinatorics governs chambers.',
      fields: 'Two edge-sharing cells maintain ξ·n = 0 and A/A₀ ≈ 1.000 against the leaking baseline.',
    },
    guideMore: {
      arrangements: 'On the conic at (3/4, −1/4), degrees are (1, 5, 6, 6, 6). Off it at (5/4, −3/4), they jump to (1, 6, 6, 6, 6, 6, 6).',
      chambers: 'Use the toggle button to move P₆ without changing the chamber count or crossing profile.',
      fields: 'Select more chambers with the Cells tool to reshape the piecewise domain.',
    },
    guideAction: {
      arrangements: { id: 'toggle-ziegler-conic-pt', label: 'Move P₆ off conic (mdr 5 → 6)' },
      chambers: { id: 'toggle-ziegler-conic-pt', label: 'Move P₆ off conic' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C⁰' },
    },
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
    domainCentroids: [[-1.076, 0.652], [-0.167, 0.7]],
    velPins: [{ x: -1.07, y: 0.65, u: 0.4, v: -0.35 }],
    vortexPins: [{ x: -0.17, y: 0.70, omega: 4.5 }],
    fieldSettings: { degree: 4, smoothness: 0, tangential: true, divFree: true },
  },

  // --- Piecewise & Convex Domains ---
  {
    id: 'pentagon_domain',
    category: 'Piecewise & Convex Domains',
    label: 'Pentagon',
    shortLabel: 'Pentagon',
    badge: '1 cell · convex',
    tip: 'Single convex pentagon chamber carved by 5 lines. Exact no-penetration (ξ·n = 0) and divergence-free (∇·ξ = 0) fitting in dim = 6 vs 56 unconstrained.',
    guide: {
      arrangements: 'Five boundary lines enclose the pentagon; D(A) holds all polynomial fields tangent to every edge.',
      chambers: 'Drag any bounding line to reshape the pentagon or turn it into a triangle or quadrilateral.',
      fields: 'Both fits match all 3 pins, but Proposed (dim 6) seals every wall and keeps A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Inspect the generators of D(A) to see the algebraic building blocks of boundary-tangent flows.',
      chambers: 'These five lines, m = (2, 2, 1), cut 14 chambers, 4 of them bounded.',
      fields: 'Open Advanced to vary the 1 unpinned flow DOF (zero at all pins) or sample 18 noisy pins for LOO-CV.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-3d', label: 'Show 3D cone' },
      chambers: { id: 'reduce-lines', label: 'Find fewer chambers' },
      fields: { id: 'isolate-free-mode', label: 'Isolate free mode' },
    },
    coned: true,
    lines: [[1, 0, 0], [0, 1, 0], [1, 0, 2], [0, 1, 2], [1, 1, 3]],
    selectedLineIdx: 4,
    domainCentroids: [[0.9, 0.9]],
    velPins: [
      { x: 0.45, y: 0.45, u: 0.8, v: -0.7 },
      { x: 1.55, y: 0.55, u: 0.3, v: 0.9 },
    ],
    vortexPins: [{ x: 0.9, y: 0.95, omega: 4.5 }],
    fieldSettings: { degree: 6, smoothness: 1, tangential: true, divFree: true },
  },
  {
    id: 'l_shape_domain',
    category: 'Piecewise & Convex Domains',
    label: 'L-Shape (3 cells)',
    shortLabel: 'L-Shape (3 cells)',
    badge: '3 cells · 1 free DOF',
    tip: '3 unit-square chambers glued along 2 interior seams and a re-entrant corner. At degree 5, C¹, div-free, 3 velocities + 1 vortex give rank 7 / dim 8 with 1 unpinned flow degree of freedom.',
    guide: {
      arrangements: 'A 3×3 grid of 6 lines (m = (3, 3)) forms 4 unit squares; 3 form the L-shape domain in Fields.',
      chambers: 'Slide any grid line to reshape the 4 bounded rectangles while preserving m = (3, 3).',
      fields: 'Exact C¹ gluing and no-penetration trap all tracers inside the L-shape with 0 escapes and A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'This product arrangement is free — its derivations decouple into x- and y-factors.',
      chambers: 'Parallel grid lines yield 16 chambers (4 bounded rectangles) with no triple crossings.',
      fields: 'Open Advanced to slide the 1 unpinned flow DOF (zero at all 4 pins) or toggle C⁻¹ to break the corner gluing.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-3d', label: 'Show 3D cone' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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
    tip: '8 grid lines (m = (4,4)) cut 25 regions (9 bounded rectangles: four 1×1 corners, four 1×2 sides, and the unselected 2×2 center hole [−1, 1]²).',
    guide: {
      arrangements: 'Eight grid lines (m = (4, 4)) cut 25 regions (9 bounded rectangles around a 2×2 center).',
      chambers: 'Translate interior grid lines to resize the central 2×2 rectangle relative to the outer loop.',
      fields: 'Tangency seals both the outer loop and the inner 2×2 hole simultaneously while keeping A/A₀ ≈ 1.000.',
    },
    guideMore: {
      arrangements: 'Switch to Fields to see the unselected 2×2 center act as a solid interior obstacle.',
      chambers: 'Every intersection is a simple crossing (p₂ = 16, ω = 0).',
      fields: 'Watch baseline tracers cut straight across the inner hole and outer walls.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-3d', label: 'Show 3D cone' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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
    guide: {
      arrangements: 'Eight grid lines (m = (4, 4)) cut 25 regions; 5 central unit squares form the cross in Fields.',
      chambers: 'Drag grid lines to vary the aspect ratio of the core square relative to the four arms.',
      fields: 'The center cell has zero exterior walls, yet C¹ gluing couples it smoothly to the four sealed arms.',
    },
    guideMore: {
      arrangements: 'In Fields, notice how boundary conditions propagate inward through interior seams alone.',
      chambers: 'All 16 finite crossings are simple (ω = 0).',
      fields: 'Toggle C⁻¹ to watch the central square immediately disconnect from its four neighbors.',
    },
    guideAction: {
      arrangements: { id: 'open-cone-3d', label: 'Show 3D cone' },
      fields: { id: 'toggle-c-minus1', label: 'Toggle C⁻¹ vs C¹' },
    },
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

// Backward-compatible URL aliases for older bookmarks (e.g. #arrangements?preset=ziegler_a / ziegler_b)
const PRESET_ALIAS_OVERRIDES = {
  ziegler_a: {
    baseId: 'ziegler_pair',
    lines: [
      [1, 0, 0], [2, 2, 1], [0, 1, 0], [1, 1, 1], [0, 1, 1],
      [4, 5, 3], [4, 2, 3], [3, 5, 0], [5, 3, 4],
    ],
    points: [
      { label: 'O', kind: 'free', x: 0, y: 0, locked: true },
      { label: 'Q', kind: 'free', x: '1/2', y: '1/2', locked: true },
      { label: 'P₆', kind: 'on-line', x: '5/4', y: '-3/4', hostLineIdx: 1 },
    ],
  },
  ziegler_b: {
    baseId: 'ziegler_pair',
  },
};

export function hasPresetId(id) {
  return Boolean(PRESETS.some((p) => p.id === id) || Object.hasOwn(PRESET_ALIAS_OVERRIDES, id));
}

export function getPresetById(id) {
  const alias = Object.hasOwn(PRESET_ALIAS_OVERRIDES, id) ? PRESET_ALIAS_OVERRIDES[id] : null;
  if (alias) {
    const base = PRESETS.find((p) => p.id === alias.baseId) || PRESETS[0];
    return {
      ...base,
      ...(alias.lines ? { lines: alias.lines } : {}),
      ...(alias.points ? { points: alias.points } : {}),
    };
  }
  return PRESETS.find((p) => p.id === id) || PRESETS[0];
}

export function getPresetGuide(preset, mode = 'fields') {
  if (!preset) return '';
  return preset.guide?.[mode] || preset.tip || '';
}

export function getPresetGuideMore(preset, mode = 'fields') {
  if (!preset) return '';
  return preset.guideMore?.[mode] || '';
}

export function getPresetGuideAction(preset, mode = 'fields') {
  if (!preset) return null;
  return preset.guideAction?.[mode] || null;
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
