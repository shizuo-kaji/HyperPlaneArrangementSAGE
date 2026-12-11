// English UI strings, KaTeX helper, and high-DPI canvas utilities.

export const STRINGS = {
  appTitle: 'Hyperplane Arrangements & Polyhedral Vector-Field Reconstruction',
  appSubtitle: 'Central Derivations D(A) · Saito Criterion · Planar Chamber Bounds · 2D/3D Tangential Fitting',
  roadmapSteps: [
    { code: 'L(A)', label: 'Intersection Lattice & Characteristic Poly' },
    { code: 'D(A)', label: 'Logarithmic Derivations & Saito Criterion' },
    { code: 'cA_P / θ_E', label: 'Cone-and-Project Bridge' },
    { code: 'V_∂(P), DivFree_∂', label: 'Boundary-Tangent & Piecewise Fitting' },
  ],
  tabArrangements: '1. Central Arrangements & Saito',
  tabChambers: '2. Planar Chambers & Lower Bounds',
  tabRecon2d: '3. 2D Tangential & Piecewise Fit',
  tabRecon3d: '4. 3D Polyhedral Reconstruction',
  theoryCardTitle: 'Theory',
  resetBtn: 'Reset',
  resetViewBtn: 'Reset View',
  addBtn: 'Add',
  searchFreeBtn: 'Search Free Addition ([-2,2]³)',
  resampleBtn: 'Resample',
  loocvBtn: 'Auto-Select k (LOO-CV)',
  pauseParticlesBtn: 'Pause Particles',
  resumeParticlesBtn: 'Resume Particles',
  resetParticlesBtn: 'Reset Particles',
  clearClicksBtn: 'Clear Custom Points',
  domainLabel: 'Domain P / Complex Σ',
  flowLabel: 'Reference Flow',
  constraintLabel: 'Model Subspace',
  smoothnessLabel: 'Interface Continuity',
  obsModeLabel: 'Observation Type',
  degreeLabel: 'Degree k',
  samplesLabel: 'Observations N',
  noiseLabel: 'Noise σ',

  arrPresetHeading: 'Central Arrangement Presets in Q[x,y,z]',
  arrAddLabel: 'Add Plane Normal (a, b, c): ax + by + cz = 0',
  arrPlanesHeading: 'Hyperplanes (toggle to delete / restore)',
  arrPlanesHint: 'Check or uncheck planes to inspect deletion effects on D(A) and freeness live.',
  arrSliceTitle: 'Affine Slice z = 1 & Tangential Streamlines',
  arrGenSelect: 'Field:',
  arrSliceCaption: 'Gray lines: slice of A at z=1. Arrows & streamlines: chosen generator tangent to every line.',
  arrSphereTitle: '3D Central Planes Cutting the Unit Sphere (Drag to Rotate)',
  arrSphereCaption: 'Planes through the origin partition R³ and S² into Zaslavsky chambers.',
  arrAlgebraTitle: 'Module D(A), Characteristic Polynomial & Saito Criterion',
  arrGensHeading: 'Minimal Generators θ₁, θ₂, … (Euler field θ_E first)',
  arrSaitoHeading: 'Saito Determinant / Scaled Minors',
  arrHasseHeading: 'Intersection Lattice L(A) Hasse Diagram (Hover to Highlight)',
  arrHasseHint: 'Each node displays rank r and Möbius weight μ(0̂, X).',
  arrTheoryHtml: `
    <p>For a central arrangement <span class="math" data-tex="\\mathcal{A} = \\{H_1,\\dots,H_m\\}"></span>, the logarithmic derivation module is</p>
    <div class="formula-box math" data-tex="D(\\mathcal{A}) = \\{\\theta \\in S^3 : \\theta(\\alpha_H) \\in \\alpha_H S \\;(\\forall H \\in \\mathcal{A})\\}"></div>
    <p>with <span class="math" data-tex="S = \\mathbb{Q}[x,y,z]"></span>. The Euler derivation <span class="math" data-tex="\\theta_E = x\\partial_x + y\\partial_y + z\\partial_z"></span> always generates a degree-1 summand.</p>
    <p><b>Saito's Criterion:</b> <span class="math" data-tex="\\mathcal{A}"></span> is free iff 3 homogeneous generators satisfy <span class="math" data-tex="\\sum d_i = |\\mathcal{A}|"></span> and <span class="math" data-tex="\\det M = c\\,Q(\\mathcal{A})"></span>.</p>
    <p><b>SPOG (4 generators):</b> When <span class="math" data-tex="\\operatorname{pd} D(\\mathcal{A}) = 1"></span> (e.g., 4 generic planes), dividing the 3×3 minors by <span class="math" data-tex="Q(\\mathcal{A})"></span> exposes the Hilbert–Burch syzygy.</p>
  `,

  chPresetHeading: 'Direction & Multiplicity Presets',
  chMinBtn: 'Minimize Chambers',
  chGenericBtn: 'Perturb to Generic',
  chSnapLabel: 'Snap line offsets to 0.5 grid',
  chLinesHeading: 'Line Offsets (or Drag Lines Directly on Canvas)',
  chLinesHint: 'Drag parallel lines directly on the canvas to form triple/quadruple crossings and watch chambers merge.',
  chCanvasTitle: 'Planar Affine Arrangement & Chamber Decomposition',
  chBoundsTitle: 'Chamber Accounting, Crossings & Certified Lower Bounds',
  chTheoryHtml: `
    <p>Counting multiplicity-<span class="math" data-tex="k"></span> intersections <span class="math" data-tex="p_k"></span> yields</p>
    <div class="formula-box math" data-tex="C = 1 + N + \\sum_{k \\ge 2} (k-1) p_k = C_{\\max} - \\omega"></div>
    <p>where <span class="math" data-tex="\\omega = \\sum_{k\\ge 3}\\binom{k-1}{2} x_S"></span>. Creating higher-order intersections lowers the chamber count.</p>
    <p><b>Four Double Directions (2,2,2,2):</b> Minimum is <b>25</b> iff directions are <span class="math" data-tex="B_2"></span>-type (vanishing symmetric determinant sum), and <b>26</b> otherwise (gap 1 above Yoshinaga = 25).</p>
  `,

  r2DomainHeading: '2D Domain / Polyhedral Complex & Flow',
  r2FitHeading: 'Fitting & Degree Selection',
  r2UncTitle: 'Unconstrained Polynomial Fit R^2_{≤k}',
  r2TgtTitle: 'Boundary-Tangent / Div-Free Model V_∂',
  r2CanvasHint: 'Click inside a canvas to add custom observation sites. Red trajectories mark wall/hole leakage.',
  r2ParticleHint: 'Exact wall tangency ξ·n ≡ 0 keeps every RK4 streamline confined with zero boundary escapes.',
  r2MetricsTitle: 'Comparison: Dimension, L² Error, Boundary Leakage, Divergence & Escapes',
  r2TheoryHtml: `
    <p>Tangency <span class="math" data-tex="\\xi\\cdot n_i = 0"></span> on <span class="math" data-tex="\\partial P"></span> lifts to the central cone <span class="math" data-tex="c\\mathcal{A}_P"></span> via</p>
    <div class="formula-box math" data-tex="V_{\\partial}(P)_{\\le k} \\cong \\big(D(c\\mathcal{A}_P)_{k+1} / \\langle \\theta_E \\rangle\\big)\\big|_{t=1}"></div>
    <p>Adding <span class="math" data-tex="\\nabla\\cdot\\xi = 0"></span> gives <span class="math" data-tex="\\mathrm{DivFree}_{\\partial}(P)_{\\le k}"></span>; on piecewise complexes <span class="math" data-tex="\\Sigma"></span>, <span class="math" data-tex="C^0/C^1"></span> trace matching couples neighboring cells and holes.</p>
    <p><b>Block LOO-CV:</b> Minimizing <span class="math" data-tex="\\|(I_d-H_{ii})^{-1} r_i\\|^2"></span> selects degree <span class="math" data-tex="k"></span> automatically without overfitting noise.</p>
  `,

  r3DomainHeading: '3D Convex Polyhedron & Model Setup',
  r3ModelLabel: 'Right-Panel Constrained Model',
  r3UncTitle: 'Unconstrained 3D Fit R^3_{≤k}',
  r3TgtTitle: 'Tangential / Div-Free 3D Fit',
  r3DragHint: 'Drag to orbit 3D view, scroll to zoom. Face tint shows normal leakage ξ·n (red/blue = leaking).',
  r3LegendHint: 'Teal trajectories stay inside P; red spheres & tails mark particles piercing faces of ∂P.',
  r3MetricsTitle: '3D Exact Dimension Formula, Error, Boundary Leakage & Escapes',
  r3TheoryHtml: `
    <p><b>Octahedron (8 faces):</b> Exact tangential dimension formula:</p>
    <div class="formula-box math" data-tex="\\dim V_{\\partial}(\\mathrm{Oct})_{\\le k} = 2\\binom{k}{3}+3\\binom{k-1}{3}-2\\binom{k-2}{3}"></div>
    <p><b>Unit Cube (6 faces):</b> <span class="math" data-tex="\\dim V_{\\partial}([0,1]^3)_{\\le k} = 3\\binom{k+1}{3}"></span>.</p>
    <p>Enforcing boundary tangency (and divergence freedom) drives wall leakage to rounding error and keeps all 3D streamlines confined.</p>
  `,
  footerText: 'HyperplaneArrangement Interactive Web Lab — Client-Side Exact Q[x,y,z] Algebra, SVD/LOO-CV Fitting & 2D/3D RK4 Visualization',
};

export function t(key) {
  return STRINGS[key] ?? key;
}

export function renderMath(root = document) {
  if (!window.katex) return;
  const elems = root.querySelectorAll('.math[data-tex]');
  for (const el of elems) {
    try {
      const displayMode = el.classList.contains('formula-box');
      window.katex.render(el.dataset.tex, el, { displayMode, throwOnError: false });
    } catch {
      el.textContent = el.dataset.tex;
    }
  }
}

export function applyI18n() {
  for (const el of document.querySelectorAll('[data-i18n]')) {
    el.textContent = t(el.dataset.i18n);
  }
  const roadmap = document.getElementById('roadmap-strip');
  if (roadmap) {
    roadmap.innerHTML = STRINGS.roadmapSteps
      .map((s) => `<span class="roadmap-step"><strong>${s.code}</strong> ${s.label}</span>`)
      .join('<span class="roadmap-arrow">&rarr;</span>');
  }
  for (const [id, htmlKey] of [
    ['arr-theory-body', 'arrTheoryHtml'],
    ['ch-theory-body', 'chTheoryHtml'],
    ['r2-theory-body', 'r2TheoryHtml'],
    ['r3-theory-body', 'r3TheoryHtml'],
  ]) {
    const el = document.getElementById(id);
    if (el) {
      el.innerHTML = t(htmlKey);
      renderMath(el);
    }
  }
}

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
