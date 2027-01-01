// Run with: node --test tests/web_examples.mjs (no DOM or npm dependencies).
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  Frac,
  computeIntersectionLattice3D,
  computeMinimalGenerators3D,
  computeRank2MultiExponents,
  formatChiPolynomial,
  parseRational,
  saitoDiagnostic3D,
} from '../docs/js/rational.js';
import {
  addParallelTranslate,
  analyzeAdditionDeletion,
  analyzeArrangement2D,
  computeZieglerRestriction,
  coneNormals,
  formatLineEq,
  homogenizeLine,
  isB2Type,
  lineThroughPoints,
  makeLine,
  nearestPrimitiveNormal,
  reduceLineOffsets,
  removeParallelTranslate,
  searchFreeAdditions2D,
  separateLineOffsets,
} from '../docs/js/planar.js';
import {
  FEATURED_PRESETS_BY_MODE,
  MODE_PRESET_IDS,
  PRESETS,
  buildPresetThumbSVG,
  evalZieglerConic,
  getPresetById,
  getPresetGuide,
  getPresetGuideAction,
  getPresetGuideMore,
  hasPresetId,
  instantiatePresetLines,
} from '../docs/js/presets.js';
import {
  advectAreaParcel2D,
  autoSelectDegreeLoo,
  buildComplexFromPolys,
  buildFieldSpace2D,
  clearFieldSpaceCache,
  createAreaParcel2D,
  defaultParcelSeed2D,
  segmentWallExit2D,
  solveFieldFit2D,
} from '../docs/js/field_fit.js';
import {
  POLYHEDRA_3D,
  advectParcel3D,
  buildFieldSpace3D,
  buildPolyhedronThumbSVG,
  createIcosphereParcel3D,
  getPolyhedron3D,
  sampleObservations3D,
  slicePolyhedronPlane3D,
  solveFieldFit3D,
} from '../docs/js/field_3d.js';
import {
  makePoint,
  parseAlgebraInput,
  parseEquationWithMultiplicity,
  parseLinearEquation,
  projectPointOntoLineExact,
  resolveConstruction,
  snapPointOnLine,
} from '../docs/js/construction.js';
import { createStore } from '../docs/js/store.js';

function selectChambersByCentroids(analysis, centroids) {
  return centroids.map(([cx, cy]) => {
    let bestIdx = -1;
    let bestD = Infinity;
    analysis.chambers.forEach((ch, idx) => {
      if (!ch.bounded) return;
      const d = Math.hypot(ch.centroid[0] - cx, ch.centroid[1] - cy);
      if (d < bestD) { bestD = d; bestIdx = idx; }
    });
    assert.ok(bestIdx >= 0 && bestD < 0.75, `Missing chamber near (${cx}, ${cy})`);
    return analysis.chambers[bestIdx].poly;
  });
}

test('exact line normalization, rational parsing, and homogenization', () => {
  assert.equal(parseRational('0.5').toString(), '1/2');
  assert.equal(parseRational('-3/6').toString(), '-1/2');
  assert.equal(parseRational('2.25').toString(), '9/4');
  assert.equal(parseRational(0).toString(), '0');

  const l1 = makeLine(-2, 4, -1);
  assert.deepEqual([l1.a, l1.b, l1.c.toString()], [1, -2, '1/2']);
  assert.equal(formatLineEq(l1), 'x − 2y = 1/2');
  assert.deepEqual(homogenizeLine(l1), [2, -4, -1]);

  const l2 = lineThroughPoints([0, 0], [1, 1]);
  assert.deepEqual([l2.a, l2.b, l2.c.toString()], [1, -1, '0']);

  assert.equal(makeLine(0, 0, 1), null);
  assert.equal(formatChiPolynomial([-6, 11, -6, 1]), 't^3 − 6t^2 + 11t − 6');
});

test('all 18 presets satisfy exact coning, chamber, and lattice invariants', () => {
  assert.equal(PRESETS.length, 18);

  const expected = {
    braid_a3: { chambers: 12, bounded: 2, cls: 'free', degs: [1, 2, 3] },
    terao_a3_m2: { chambers: 12, bounded: 2, cls: 'free', degs: [4, 4, 4] },
    shi_3: { chambers: 16, bounded: 4, cls: 'free', degs: [1, 3, 3] },
    ish_3: { chambers: 16, bounded: 4, cls: 'free', degs: [1, 3, 3] },
    catalan_3: { chambers: 30, bounded: 12, cls: 'free', degs: [1, 4, 5] },
    b3_slice: { chambers: 24, bounded: 8, cls: 'free', degs: [1, 3, 5] },
    linial_3: { chambers: 7, bounded: 1, cls: 'spog', degs: [1, 2, 2, 2] },
    b2_2222: { chambers: 25, bounded: 9, cls: 'free', degs: [1, 4, 4] },
    nonb2_2222: { chambers: 26, bounded: 10, cls: 'spog', degs: [1, 4, 5, 5] },
    close_to_free: { chambers: 13, bounded: 3, cls: 'spog', degs: [1, 3, 3, 3] },
    pog_not_spog: { chambers: 19, bounded: 7, cls: 'nonfree', degs: [1, 4, 4, 4] },
    pappus: { cls: 'nonfree', degs: [1, 4, 6, 6, 6] },
    desargues: { cls: 'nonfree', degs: [1, 5, 6, 7] },
    ziegler_pair: { cls: 'nonfree', degs: [1, 5, 6, 6, 6] },
  };

  for (const preset of PRESETS) {
    const lines = instantiatePresetLines(preset);
    const infM = preset.infMultiplicity ?? 1;
    const analysis = analyzeArrangement2D(lines, { coned: preset.coned, infMultiplicity: infM });
    const { normals, multiplicities, totalWeight } = coneNormals(lines, preset.coned, infM);
    const lat = computeIntersectionLattice3D(normals);

    // Coning formula: chi(cA, t) = (t - 1) * chi_aff(A, t) => central chambers = 2 * affine chambers
    if (preset.coned) {
      assert.equal(lat.chambers, 2 * analysis.chamberCount, `${preset.id} coned chamber count`);
      const [c0, c1, c2] = analysis.chiAffine;
      assert.deepEqual(lat.chi, [-c0, c0 - c1, c1 - c2, c2], `${preset.id} coning chi identity`);
    }

    const exp = expected[preset.id];
    if (!exp) continue;
    if (exp.chambers !== undefined) assert.equal(analysis.chamberCount, exp.chambers, `${preset.id} chambers`);
    if (exp.bounded !== undefined) assert.equal(analysis.boundedCount, exp.bounded, `${preset.id} bounded`);

    const maxDeg = Math.min(8, Math.max(preset.id === 'desargues' ? 7 : 6, Math.ceil(totalWeight * 0.55) + 1));
    const gens = computeMinimalGenerators3D(normals, maxDeg, multiplicities);
    const saito = saitoDiagnostic3D(normals, gens, multiplicities);
    assert.equal(saito.classification, exp.cls, `${preset.id} classification`);
    assert.deepEqual(saito.degrees, exp.degs, `${preset.id} degrees`);
  }
});

test('Ziegler A and B share identical labeled lattices and triple-point conic split', () => {
  const linesA = instantiatePresetLines(getPresetById('ziegler_a'));
  const linesB = instantiatePresetLines(getPresetById('ziegler_b'));
  const nA = coneNormals(linesA, false).normals;
  const nB = coneNormals(linesB, false).normals;
  const flatLabels = (n) => computeIntersectionLattice3D(n).flats.map((f) => f.planes);
  assert.deepEqual(flatLabels(nA), flatLabels(nB));

  const aB = analyzeArrangement2D(linesB, { coned: false });
  const triplesB = aB.points.filter((p) => p.multiplicity === 3);
  assert.equal(triplesB.length, 6);
  for (const pt of triplesB) {
    assert.ok(Math.abs(evalZieglerConic(pt.xf, pt.yf)) < 1e-10, `triple point off conic: ${pt.xf},${pt.yf}`);
  }

  const aA = analyzeArrangement2D(linesA, { coned: false });
  const triplesA = aA.points.filter((p) => p.multiplicity === 3);
  assert.equal(triplesA.length, 6);
  const offCount = triplesA.filter((pt) => Math.abs(evalZieglerConic(pt.xf, pt.yf)) > 0.1).length;
  assert.equal(offCount, 1);

  const pappus = analyzeArrangement2D(instantiatePresetLines(getPresetById('pappus')), { coned: false });
  assert.equal(pappus.points.filter((p) => p.multiplicity === 3).length, 9);

  const desargues = analyzeArrangement2D(instantiatePresetLines(getPresetById('desargues')), { coned: false });
  assert.equal(desargues.points.filter((p) => p.multiplicity === 3).length, 10);
});

test('Addition–Deletion–Restriction, Terao free deletion, and free addition search', () => {
  // Braid A3: free (1,2,3) -> deleting a line satisfies Deletion–Restriction identity
  const braid = instantiatePresetLines(getPresetById('braid_a3'));
  const adrBraid = analyzeAdditionDeletion(braid, braid[2].id, { coned: true });
  assert.equal(adrBraid.chiIdentityHolds, true);
  assert.equal(adrBraid.terao.freeDeletion, true);
  assert.equal(adrBraid.saitoA.isFree, true);
  assert.equal(adrBraid.saitoAprime.isFree, true);

  // Close-to-Free SPOG (1,3,3,3): deleting line 5 gives Free (1,2,2)!
  const ctf = instantiatePresetLines(getPresetById('close_to_free'));
  const adrCtf = analyzeAdditionDeletion(ctf, ctf[4].id, { coned: true });
  assert.equal(adrCtf.chiIdentityHolds, true);
  assert.equal(adrCtf.saitoA.isSpog, true);
  assert.equal(adrCtf.saitoAprime.isFree, true);
  assert.equal(adrCtf.terao.spogFromFree, true);

  // Free addition search promotes Close-to-Free into a Free arrangement
  const hits = searchFreeAdditions2D(ctf, { coned: true, limit: 4 });
  assert.ok(hits.length > 0, 'Expected at least one free addition for close_to_free');
  const augNormals = coneNormals([...ctf, hits[0].line], true).normals;
  assert.equal(saitoDiagnostic3D(augNormals, computeMinimalGenerators3D(augNormals, 6)).isFree, true);
});

test('chamber lower bounds and offset descent / separation', () => {
  assert.equal(isB2Type([[1, 0], [0, 1], [1, 1], [1, -1]]), true);
  assert.equal(isB2Type([[0, 1], [1, 0], [1, 2], [2, 1]]), false);

  const b2 = instantiatePresetLines(getPresetById('b2_2222'));
  const aB2 = analyzeArrangement2D(b2, { coned: true });
  assert.equal(aB2.certifiedLower, 25);
  assert.equal(aB2.chamberCount, 25);

  const sep = separateLineOffsets(b2);
  const aSep = analyzeArrangement2D(sep, { coned: true });
  assert.equal(aSep.chamberCount, aSep.maxChambers);

  const red = reduceLineOffsets(sep, true);
  const aRed = analyzeArrangement2D(red, { coned: true });
  assert.ok(aRed.chamberCount < aSep.chamberCount);

  const nonB2 = instantiatePresetLines(getPresetById('nonb2_2222'));
  const aNonB2 = analyzeArrangement2D(nonB2, { coned: true });
  assert.equal(aNonB2.certifiedLower, 26);
  assert.equal(aNonB2.chamberCount, 26);
});

test('conforming piecewise domains, C^r jump staircase, vortex pins, and unpinned flow mode', () => {
  // 1. L-Shape: deg 5, C^1, div-free => exact dimension 8, rank 7, 1D unpinned flow mode
  const lp = getPresetById('l_shape_domain');
  const lAna = analyzeArrangement2D(instantiatePresetLines(lp), { coned: true });
  const lComplex = buildComplexFromPolys(selectChambersByCentroids(lAna, lp.domainCentroids));
  assert.equal(lComplex.cells.length, 3);
  assert.equal(lComplex.interiorEdgeCount, 2);
  assert.equal(lComplex.interiorVertexCount, 1);

  const sp5 = buildFieldSpace2D(lComplex, 5, { tangential: true, divFree: true, smoothness: 1 });
  assert.equal(sp5.dim, 8);

  const fit0 = solveFieldFit2D(lComplex, sp5, { velPins: lp.velPins, vortexPins: lp.vortexPins, kernelAmp: 0 });
  const fitK = solveFieldFit2D(lComplex, sp5, { velPins: lp.velPins, vortexPins: lp.vortexPins, kernelAmp: 2.5 });
  assert.equal(fit0.rank, 7);
  assert.equal(fit0.nullity, 1);
  assert.ok(fit0.rmse < 1e-10);
  assert.ok(fit0.maxLeak < 1e-10);
  assert.ok(fit0.meanDiv < 1e-10);

  // Unpinned flow mode preserves EVERY velocity and vortex pin reading while changing the flow
  for (const vp of lp.velPins) {
    const v0 = fit0.evalVelocity(vp.x, vp.y);
    const vk = fitK.evalVelocity(vp.x, vp.y);
    assert.ok(Math.hypot(v0[0] - vk[0], v0[1] - vk[1]) < 1e-10);
    assert.ok(Math.hypot(v0[0] - vp.u, v0[1] - vp.v) < 1e-10);
  }
  for (const wp of lp.vortexPins) {
    assert.ok(Math.abs(fit0.evalVorticity(wp.x, wp.y) - wp.omega) < 1e-9);
    assert.ok(Math.abs(fitK.evalVorticity(wp.x, wp.y) - wp.omega) < 1e-9);
  }
  assert.ok(Math.hypot(
    fit0.evalVelocity(0.3, 0.7)[0] - fitK.evalVelocity(0.3, 0.7)[0],
    fit0.evalVelocity(0.3, 0.7)[1] - fitK.evalVelocity(0.3, 0.7)[1],
  ) > 0.05);

  // 2. Smoothness jump staircase across C^-1, C^0, C^1, C^2
  for (const r of [-1, 0, 1, 2]) {
    const sp = buildFieldSpace2D(lComplex, 5, { tangential: true, divFree: false, smoothness: r });
    const f = solveFieldFit2D(lComplex, sp, { vortexPins: [{ x: 0.5, y: 0.5, omega: 5.0 }] });
    for (let ord = 0; ord <= 2; ord++) {
      if (ord <= r) assert.ok(f.seamJumps[ord] < 1e-10, `r=${r} ord=${ord} jump=${f.seamJumps[ord]}`);
      else assert.ok(f.seamJumps[ord] > 1e-2, `r=${r} ord=${ord} expected jump, got ${f.seamJumps[ord]}`);
    }
  }

  // 3. Square Ring (8 cells around central hole) & Plus-Shape (center cell has 0 exterior edges)
  const ringP = getPresetById('annulus_domain');
  const ringComplex = buildComplexFromPolys(
    selectChambersByCentroids(analyzeArrangement2D(instantiatePresetLines(ringP)), ringP.domainCentroids),
  );
  assert.equal(ringComplex.cells.length, 8);
  assert.equal(ringComplex.interiorEdgeCount, 8);
  assert.equal(ringComplex.exteriorEdgeCount, 16); // 12 outer + 4 inner hole edges

  const plusP = getPresetById('plus_shape_domain');
  const plusComplex = buildComplexFromPolys(
    selectChambersByCentroids(analyzeArrangement2D(instantiatePresetLines(plusP)), plusP.domainCentroids),
  );
  assert.equal(plusComplex.cells.length, 5);
  assert.equal(plusComplex.cells[0].edges.filter((e) => e.isExterior).length, 0);

  // 4. Block LOO-CV auto-degree selection on a convex pentagon
  const pentP = getPresetById('pentagon_domain');
  const pentComplex = buildComplexFromPolys(
    selectChambersByCentroids(analyzeArrangement2D(instantiatePresetLines(pentP)), pentP.domainCentroids),
  );
  const velPins = [];
  for (let i = 0; i < 12; i++) {
    const x = 0.25 + (i % 4) * 0.4;
    const y = 0.25 + Math.floor(i / 4) * 0.45;
    if (x + y < 2.8) velPins.push({ x, y, u: -y + 0.8, v: x - 0.8 });
  }
  const loo = autoSelectDegreeLoo(pentComplex, { velPins, tangential: false, divFree: true, smoothness: 0, minDeg: 1, maxDeg: 4 });
  assert.ok(loo.bestDegree !== null && loo.bestDegree >= 1 && loo.bestDegree <= 4);
});

test('store transactional undo/redo history', () => {
  const store = createStore('braid_a3');
  const origCount = store.state.lines.length;
  assert.equal(store.canUndo(), false);

  store.commit((s) => {
    s.lines.push(makeLine(1, 2, 1, { id: s.nextLineId++, active: true }));
  });
  assert.equal(store.state.lines.length, origCount + 1);
  assert.equal(store.canUndo(), true);

  store.beginGesture();
  store.state.lines[0].c = new Frac(5n, 2n);
  store.endGesture();
  assert.equal(store.state.lines[0].c.toString(), '5/2');

  assert.equal(store.undo(), true);
  assert.equal(store.state.lines[0].c.toString(), '0');
  assert.equal(store.undo(), true);
  assert.equal(store.state.lines.length, origCount);
  assert.equal(store.canRedo(), true);
  assert.equal(store.redo(), true);
  assert.equal(store.state.lines.length, origCount + 1);
});

test('GeoGebra dynamic constructions: orthogonal projection, chains, and Ziegler P6 deformation', () => {
  // 1. Exact orthogonal projection onto x + y = 1
  const l = makeLine(1, 1, 1);
  const proj = projectPointOntoLineExact(0, 0, l);
  assert.deepEqual(proj.map((f) => f.toString()), ['1/2', '1/2']);

  // 2. Chained dynamic construction: free -> two-point -> parallel -> perp -> intersection
  const pts = [
    makePoint(0, 0, { id: 1, label: 'A', kind: 'free' }),
    makePoint(2, 1, { id: 2, label: 'B', kind: 'free' }),
    makePoint(0, 2, { id: 3, label: 'C', kind: 'free' }),
    makePoint(0, 0, { id: 4, label: 'D', kind: 'intersection', line1Id: 2, line2Id: 3 }),
  ];
  const lines = [
    { id: 1, label: 'l₁', kind: 'two-point', p1Id: 1, p2Id: 2, a: 1, b: 0, c: Frac.ZERO, active: true, defined: true },
    { id: 2, label: 'l₂', kind: 'parallel', pointId: 3, refLineId: 1, a: 1, b: 0, c: Frac.ZERO, active: true, defined: true },
    { id: 3, label: 'l₃', kind: 'perp', pointId: 1, refLineId: 1, a: 1, b: 0, c: Frac.ZERO, active: true, defined: true },
  ];
  resolveConstruction(pts, lines);
  assert.equal(lines[0].a * lines[1].b - lines[0].b * lines[1].a, 0); // parallel
  assert.equal(lines[0].a * lines[2].a + lines[0].b * lines[2].b, 0); // perpendicular
  assert.equal(pts[3].defined, true);
  // Move A to (0, 1) -> D updates automatically while staying exact on l2 & l3
  pts[0].y = new Frac(1n, 1n);
  resolveConstruction(pts, lines);
  assert.equal(lines[0].a * lines[2].a + lines[0].b * lines[2].b, 0);
  const D = pts[3];
  assert.equal(new Frac(BigInt(lines[1].a)).mul(D.x).add(new Frac(BigInt(lines[1].b)).mul(D.y)).eq(lines[1].c), true);

  // Degenerate parallel intersection gracefully sets defined=false
  const badPt = makePoint(0, 0, { id: 5, label: 'E', kind: 'intersection', line1Id: 1, line2Id: 2 });
  resolveConstruction([...pts, badPt], lines);
  assert.equal(badPt.defined, false);

  // 3. Dynamic Ziegler B -> A deformation by dragging P6 along l2
  const store = createStore('ziegler_b');
  const p6 = store.state.points.find((p) => p.label === 'P₆');
  assert.ok(p6 && p6.kind === 'on-line');
  assert.equal(p6.x.toString(), '3/4');
  assert.equal(p6.y.toString(), '-1/4');
  const degB = computeMinimalGenerators3D(coneNormals(store.state.lines, false).normals, 6).map((g) => g.degree);
  assert.deepEqual(degB, [1, 5, 6, 6, 6]);

  store.commit((s) => {
    const pt = s.points.find((p) => p.label === 'P₆');
    pt.x = new Frac(5n, 4n);
    pt.y = new Frac(-3n, 4n);
  });
  const degA = computeMinimalGenerators3D(coneNormals(store.state.lines, false).normals, 6).map((g) => g.degree);
  assert.deepEqual(degA, [1, 6, 6, 6, 6, 6, 6]);
  assert.equal(store.undo(), true);
  assert.equal(store.state.points.find((p) => p.label === 'P₆').x.toString(), '3/4');

  // Conic snapping on l2
  const l2 = store.state.lines[1];
  const snap = snapPointOnLine(0.76, -0.26, l2, analyzeArrangement2D(store.state.lines, { coned: false }), { showZieglerConic: true, scalePx: 80 });
  assert.equal(snap.x.toString(), '3/4');
  assert.equal(snap.y.toString(), '-1/4');
});

test('GeoGebra Algebra Input parser handles equations, points, commands, and errors', () => {
  assert.deepEqual(
    [parseLinearEquation('y = 2x - 1').a, parseLinearEquation('y = 2x - 1').b, parseLinearEquation('y = 2x - 1').c.toString()],
    [2, -1, '1'],
  );
  assert.deepEqual(
    [parseLinearEquation('3x - 2y + 4 = 0').a, parseLinearEquation('3x - 2y + 4 = 0').b, parseLinearEquation('3x - 2y + 4 = 0').c.toString()],
    [3, -2, '-4'],
  );
  assert.deepEqual(
    [parseLinearEquation('x = -3/2').a, parseLinearEquation('x = -3/2').b, parseLinearEquation('x = -3/2').c.toString()],
    [1, 0, '-3/2'],
  );

  const store = createStore('braid_a3');
  const rPt = parseAlgebraInput('A = (1/2, -3/4)', store.state);
  assert.equal(rPt.ok, true);
  store.commit(rPt.mutate);
  assert.equal(store.state.points.find((p) => p.label === 'A').x.toString(), '1/2');

  const rPar = parseAlgebraInput('Parallel(A, l1)', store.state);
  assert.equal(rPar.ok, true);
  store.commit(rPar.mutate);
  assert.equal(store.state.lines.at(-1).kind, 'parallel');

  const rPerp = parseAlgebraInput('Perp(A, l1)', store.state);
  assert.equal(rPerp.ok, true);
  store.commit(rPerp.mutate);
  assert.equal(store.state.lines.at(-1).kind, 'perp');

  const rInt = parseAlgebraInput('Intersect(l1, l2)', store.state);
  assert.equal(rInt.ok, true);
  store.commit(rInt.mutate);
  assert.equal(store.state.points.at(-1).kind, 'intersection');

  const rBad = parseAlgebraInput('nonsense(foo)', store.state);
  assert.equal(rBad.ok, false);
});

test('weighted multiarrangements: derivations, Saito, Ziegler multirestriction, and Yoshinaga defect', () => {
  // 1. Boolean [2, 3, 1]: Free with exponents (1, 2, 3), quotient 1
  const boolNormals = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const boolMults = [2, 3, 1];
  const boolGens = computeMinimalGenerators3D(boolNormals, 5, boolMults);
  const boolDiag = saitoDiagnostic3D(boolNormals, boolGens, boolMults);
  assert.equal(boolDiag.isFree, true);
  assert.deepEqual(boolDiag.degrees, [1, 2, 3]);
  assert.equal(boolDiag.detQuotient, '1');
  assert.equal(boolGens.some((g) => g.isEuler), false);

  // 2. 3-lines [2, 2, 2, 1]: Free (1, 3, 3), quotient -2
  const n3 = [[1, 0, 0], [0, 1, 0], [1, -1, 0], [0, 0, 1]];
  const m3 = [2, 2, 2, 1];
  const g3 = computeMinimalGenerators3D(n3, 6, m3);
  const d3 = saitoDiagnostic3D(n3, g3, m3);
  assert.equal(d3.isFree, true);
  assert.deepEqual(d3.degrees, [1, 3, 3]);
  assert.equal(d3.isUnit, true);
  assert.equal(d3.detQuotient, '2');

  // 3. Weighted A3 (all m=2): Free (4, 4, 4), quotient -18, totalWeight 12
  const a3m2 = getPresetById('terao_a3_m2');
  const a3Lines = instantiatePresetLines(a3m2);
  const cA3 = coneNormals(a3Lines, true, a3m2.infMultiplicity);
  assert.equal(cA3.totalWeight, 12);
  assert.equal(cA3.isWeighted, true);
  const gA3 = computeMinimalGenerators3D(cA3.normals, 7, cA3.multiplicities);
  const dA3 = saitoDiagnostic3D(cA3.normals, gA3, cA3.multiplicities);
  assert.equal(dA3.isFree, true);
  assert.deepEqual(dA3.degrees, [4, 4, 4]);
  assert.equal(dA3.detQuotient, '-18');

  // 4. Rank-2 multiarrangement exponents and Ziegler multirestriction
  assert.deepEqual(computeRank2MultiExponents([[1, 0], [0, 1]], [2, 3]), [2, 3]);
  assert.deepEqual(computeRank2MultiExponents([[1, 0], [0, 1], [1, 1]], [1, 1, 1]), [1, 2]);

  const braidLines = instantiatePresetLines(getPresetById('braid_a3'));
  const adrBraid = analyzeAdditionDeletion(braidLines, braidLines[0].id, { coned: true });
  assert.deepEqual(adrBraid.ziegler.exponents, [2, 3]);
  assert.equal(adrBraid.yoshinagaDefect, 0);

  const shiLines = instantiatePresetLines(getPresetById('shi_3'));
  const adrShi = analyzeAdditionDeletion(shiLines, shiLines[0].id, { coned: true });
  assert.deepEqual(adrShi.ziegler.exponents, [3, 3]);
  assert.equal(adrShi.yoshinagaDefect, 0);

  for (const id of ['ziegler_a', 'ziegler_b']) {
    const zLines = instantiatePresetLines(getPresetById(id));
    const adrZ = analyzeAdditionDeletion(zLines, zLines[0].id, { coned: false });
    assert.deepEqual(adrZ.ziegler.exponents, [3, 5]);
    assert.equal(adrZ.yoshinagaDefect, 7);
  }

  // 5. Multiarrangement Addition–Deletion step (m(H): 2 -> 1)
  const adrStep = analyzeAdditionDeletion(a3Lines, a3Lines[2].id, { coned: true, infMultiplicity: 2 });
  assert.equal(adrStep.isMultStep, true);
  assert.equal(adrStep.stepLabel, 'm(H): 1 → 2');
  assert.equal(adrStep.affDelta, 0);
  assert.equal(adrStep.totalWeightA, 12);
  assert.equal(adrStep.totalWeightAprime, 11);
  assert.equal(adrStep.saitoA.isFree, true);
});

test('multiplicity editing syntax, Chambers parallel family add/remove, and Undo/Redo', () => {
  const store = createStore('braid_a3');

  // ^m and [m=...] equation syntax
  const rPow = parseAlgebraInput('2x - y = 1 ^2', store.state);
  assert.equal(rPow.ok, true);
  store.commit(rPow.mutate);
  assert.equal(store.state.lines.at(-1).multiplicity, 2);

  const rBr = parseAlgebraInput('x + y = 3 [m=4]', store.state);
  assert.equal(rBr.ok, true);
  store.commit(rBr.mutate);
  assert.equal(store.state.lines.at(-1).multiplicity, 4);

  // Weight(l1, 3), Weight(Hinf, 2), Weights(2)
  const rWl1 = parseAlgebraInput('Weight(l1, 3)', store.state);
  assert.equal(rWl1.ok, true);
  store.commit(rWl1.mutate);
  assert.equal(store.state.lines[0].multiplicity, 3);

  const rWinf = parseAlgebraInput('Weight(Hinf, 2)', store.state);
  assert.equal(rWinf.ok, true);
  store.commit(rWinf.mutate);
  assert.equal(store.state.infMultiplicity, 2);

  // Undo/Redo preserves multiplicity and infMultiplicity
  assert.equal(store.undo(), true);
  assert.equal(store.state.infMultiplicity, 1);
  assert.equal(store.redo(), true);
  assert.equal(store.state.infMultiplicity, 2);

  const rAll = parseAlgebraInput('Weights(2)', store.state);
  assert.equal(rAll.ok, true);
  store.commit(rAll.mutate);
  assert.equal(store.state.lines.every((l) => l.multiplicity === 2), true);
  assert.equal(store.state.infMultiplicity, 2);

  // Chambers parallel-family translate add/remove
  const c0 = store.state.lines.length;
  const added = addParallelTranslate(store.state.lines, 1, 0, store.state.nextLineId++);
  assert.equal(added.length, c0 + 1);
  const removed = removeParallelTranslate(added, 1, 0);
  assert.equal(removed.length, c0);
});

test('3D polyhedra dimension formulas, slice geometry, wall integrity, and volume preservation', () => {
  const cube = getPolyhedron3D('cube');
  const oct = getPolyhedron3D('octahedron');
  const prism = getPolyhedron3D('prism');
  const tet = getPolyhedron3D('tetrahedron');

  // Exact closed-form dimensions for Cube and Octahedron
  for (let k = 2; k <= 5; k++) {
    const sp = buildFieldSpace3D(cube, k, { tangential: true, divFree: false });
    assert.equal(sp.dim, cube.formulaDim(k), `Cube tan dim k=${k}`);
  }
  for (let k = 3; k <= 6; k++) {
    const sp = buildFieldSpace3D(oct, k, { tangential: true, divFree: false });
    assert.equal(sp.dim, oct.formulaDim(k), `Octahedron tan dim k=${k}`);
  }

  // Tri-Prism & Tetrahedron div-free tangential fits satisfy leak ~ 0 and div ~ 0
  for (const poly of [prism, tet]) {
    const obs = sampleObservations3D(poly, { nObs: 50, noise: 0.03, seed: 2026 });
    const sp = buildFieldSpace3D(poly, 5, { tangential: true, divFree: true });
    const fit = solveFieldFit3D(poly, sp, obs, { noise: 0.03 });
    assert.ok(fit.maxLeak < 1e-10, `${poly.id} maxLeak=${fit.maxLeak}`);
    assert.ok(fit.meanDiv < 1e-10, `${poly.id} meanDiv=${fit.meanDiv}`);
  }

  // Laser-sheet cross-section slicing geometry
  const cubeSlice = slicePolyhedronPlane3D(cube, 2, 0.0, 6);
  assert.equal(cubeSlice.polygon.length, 4);
  assert.ok(cubeSlice.gridPts.length >= 20);
  const octSlice = slicePolyhedronPlane3D(oct, 2, 0.2, 6);
  assert.equal(octSlice.polygon.length, 4);

  // 3D Volume preservation vs Unconstrained baseline across all 4 polyhedra (N=36, noise=0.05)
  for (const poly of [oct, cube, prism, tet]) {
    const obsP = sampleObservations3D(poly, { nObs: 36, noise: 0.05, seed: 2026 });
    const spP = buildFieldSpace3D(poly, poly.defaultDegree, { tangential: true, divFree: true });
    const spU = buildFieldSpace3D(poly, poly.defaultDegree, { tangential: false, divFree: false });
    const fitP = solveFieldFit3D(poly, spP, obsP, { noise: 0.05 });
    const fitU = solveFieldFit3D(poly, spU, obsP, { noise: 0.05 });

    const parcelP = createIcosphereParcel3D(poly.parcelSeed, poly.parcelRadius, 2, poly);
    const parcelU = createIcosphereParcel3D(poly.parcelSeed, poly.parcelRadius, 2, poly);
    assert.equal(parcelP.breachedCount, 0, `${poly.id} initial parcel must start inside polyhedron`);
    const dt = 0.0085 * poly.radius;
    for (let i = 0; i < 80; i++) {
      advectParcel3D(parcelP, fitP.evalVelocity, poly, dt);
      advectParcel3D(parcelU, fitU.evalVelocity, poly, dt);
    }
    assert.ok(Math.abs(parcelP.volumeRatio - 1) < 0.006, `${poly.id} prop V/V0=${parcelP.volumeRatio}`);
    assert.equal(parcelP.breachedCount, 0, `${poly.id} prop breached`);
    assert.ok(
      Math.abs(parcelU.volumeRatio - 1) > 0.04 || fitU.maxLeak > 0.2,
      `${poly.id} expected unc drift or leak: V/V0=${parcelU.volumeRatio}, leak=${fitU.maxLeak}`,
    );
  }
});

test('2D area preservation and wall-departure exit detection on L-shape', () => {
  const lp = getPresetById('l_shape_domain');
  const ana = analyzeArrangement2D(instantiatePresetLines(lp), { coned: true });
  const cpx = buildComplexFromPolys(selectChambersByCentroids(ana, lp.domainCentroids));

  const spProp = buildFieldSpace2D(cpx, 5, { tangential: true, divFree: true, smoothness: 1 });
  const spUnc = buildFieldSpace2D(cpx, 5, { tangential: false, divFree: false, smoothness: 1 });
  const fitProp = solveFieldFit2D(cpx, spProp, { velPins: lp.velPins, vortexPins: lp.vortexPins });
  const fitUnc = solveFieldFit2D(cpx, spUnc, { velPins: lp.velPins, vortexPins: lp.vortexPins });

  const seed = defaultParcelSeed2D(cpx, lp.vortexPins, lp.velPins);
  const parcelProp = createAreaParcel2D(seed.center[0], seed.center[1], seed.radius, 128, cpx);
  const parcelUnc = createAreaParcel2D(seed.center[0], seed.center[1], seed.radius, 128, cpx);
  for (let i = 0; i < 80; i++) {
    advectAreaParcel2D(parcelProp, fitProp, cpx, 0.006);
    advectAreaParcel2D(parcelUnc, fitUnc, cpx, 0.006);
  }
  assert.ok(Math.abs(parcelProp.areaRatio - 1) < 0.005, `2D prop A/A0=${parcelProp.areaRatio}`);
  assert.equal(parcelProp.breached, false);
  assert.ok(fitUnc.maxLeak > 0.5, `2D unc maxLeak=${fitUnc.maxLeak}`);
  assert.ok(Math.abs(parcelUnc.areaRatio - 1) > 0.1 || parcelUnc.breached, `Expected unc area drift or breach: A/A0=${parcelUnc.areaRatio}, breached=${parcelUnc.breached}`);

  // Exact wall exit intersection on outer wall x = 0
  const exit = segmentWallExit2D(cpx, 0.2, 0.5, -0.2, 0.5);
  assert.ok(Math.abs(exit.point[0]) < 1e-9 && Math.abs(exit.point[1] - 0.5) < 1e-9);

  // Off-pin parcel seeding across L-shape, Square Ring, and Plus-shape
  for (const id of ['l_shape_domain', 'annulus_domain', 'plus_shape_domain']) {
    const p = getPresetById(id);
    const pAna = analyzeArrangement2D(instantiatePresetLines(p), { coned: p.coned });
    const pCpx = buildComplexFromPolys(selectChambersByCentroids(pAna, p.domainCentroids));
    const s = defaultParcelSeed2D(pCpx, p.vortexPins, p.velPins);
    for (const pin of [...p.velPins, ...p.vortexPins]) {
      assert.ok(Math.hypot(s.center[0] - pin.x, s.center[1] - pin.y) > 0.15, `${id} seed too close to pin (${pin.x},${pin.y})`);
    }
    if (id === 'plus_shape_domain') {
      const fs = p.fieldSettings;
      const fP = solveFieldFit2D(pCpx, buildFieldSpace2D(pCpx, fs.degree, { tangential: fs.tangential, divFree: fs.divFree, smoothness: fs.smoothness }), { velPins: p.velPins, vortexPins: p.vortexPins });
      const fU = solveFieldFit2D(pCpx, buildFieldSpace2D(pCpx, fs.degree, { tangential: false, divFree: false, smoothness: fs.smoothness }), { velPins: p.velPins, vortexPins: p.vortexPins });
      const pp = createAreaParcel2D(s.center[0], s.center[1], s.radius, 128, pCpx);
      const pu = createAreaParcel2D(s.center[0], s.center[1], s.radius, 128, pCpx);
      for (let i = 0; i < 70; i++) {
        advectAreaParcel2D(pp, fP, pCpx, 0.008);
        advectAreaParcel2D(pu, fU, pCpx, 0.008);
      }
      assert.ok(Math.abs(pp.areaRatio - 1) < 0.005, `plus_shape prop A/A0=${pp.areaRatio}`);
      assert.ok(fU.maxLeak > 0.5 && fU.meanDiv > 0.5, `plus_shape unc leak=${fU.maxLeak}, div=${fU.meanDiv}`);
    }
  }
});

test('preset metadata, mode-curated featured lists, and DOM-free SVG thumbnails', () => {
  const ids = new Set(PRESETS.map((p) => p.id));
  assert.equal(ids.size, 18);
  assert.equal(hasPresetId('ziegler_pair'), true);
  assert.equal(hasPresetId('ziegler_a'), true);
  assert.equal(hasPresetId('ziegler_b'), true);
  assert.equal(hasPresetId('unknown_preset_xyz'), false);
  assert.equal(getPresetById('ziegler_a').id, 'ziegler_pair');
  assert.equal(getPresetById('ziegler_b').id, 'ziegler_pair');
  assert.deepEqual(getPresetById('ziegler_a').points[2].x, '5/4');
  assert.deepEqual(getPresetById('ziegler_b').points[2].x, '3/4');

  for (const mode of ['arrangements', 'chambers', 'fields']) {
    assert.ok(MODE_PRESET_IDS[mode].length >= 8, `${mode} MODE_PRESET_IDS`);
    for (const id of MODE_PRESET_IDS[mode]) {
      assert.ok(ids.has(id), `${mode} MODE_PRESET_IDS unknown id ${id}`);
    }
  }

  for (const p of PRESETS) {
    assert.ok(p.shortLabel && p.shortLabel.trim().length > 0, `${p.id} shortLabel`);
    assert.ok(p.badge && p.badge.trim().length > 0, `${p.id} badge`);
    assert.ok(p.tip && p.tip.trim().length > 0, `${p.id} tip`);
    const svg = buildPresetThumbSVG(p);
    assert.ok(svg.startsWith('<svg ') && svg.endsWith('</svg>'), `${p.id} thumb wrapper`);
    assert.ok(svg.includes('<line '), `${p.id} thumb has lines`);
    if (p.category === 'Piecewise & Convex Domains') {
      assert.ok(svg.includes('<polygon '), `${p.id} domain thumb has shaded cells`);
    }
    if (p.showZieglerConic) {
      assert.ok(svg.includes('<polyline '), `${p.id} ziegler thumb has conic`);
    }
  }

  for (const mode of ['arrangements', 'chambers', 'fields']) {
    const list = FEATURED_PRESETS_BY_MODE[mode];
    assert.ok(Array.isArray(list) && list.length >= 5, `${mode} featured list`);
    for (const id of list) {
      assert.ok(ids.has(id), `${mode} references unknown preset ${id}`);
    }
  }

  assert.equal(POLYHEDRA_3D.length, 4);
  for (const poly of POLYHEDRA_3D) {
    assert.ok(poly.badge && poly.badge.trim().length > 0, `${poly.id} badge`);
    const svg = buildPolyhedronThumbSVG(poly);
    assert.ok(svg.startsWith('<svg ') && svg.endsWith('</svg>'), `${poly.id} 3D thumb wrapper`);
    assert.ok(svg.includes('<polygon ') && svg.includes('<line '), `${poly.id} 3D thumb geometry`);
  }
  assert.equal(getPolyhedron3D('octahedron').badge, '8 faces · Non-free');
});

test('algebra invariants, parser guards, preset centroid accuracy, and parcel breach persistence', () => {
  // Abe's division test must divide chi(A, t) by (t - 1) before evaluating kRestr = 1:
  // x=0, x=1, y=0, x=y with H_inf has chi = (t-1)(t-2)^2; on H: x=0, |A^H| = 2 so kRestr = 1.
  const linesAbe = [
    makeLine(1, 0, 0, { id: 1 }),
    makeLine(1, 0, 1, { id: 2 }),
    makeLine(0, 1, 0, { id: 3 }),
    makeLine(1, -1, 0, { id: 4 }),
  ];
  const adrAbe = analyzeAdditionDeletion(linesAbe, 1, { coned: true });
  assert.equal(adrAbe.kRestr, 1);
  assert.deepEqual(adrAbe.latA.chi, [-4, 8, -5, 1]);
  assert.equal(adrAbe.abeDivision.divides, false);

  // Parser guards: reject unsafe labels, ambiguous numeric products, nonlinear powers, huge exponents
  const st = createStore('braid_a3');
  assert.equal(parseAlgebraInput('<img src=x onerror=alert(1)>: x + y = 1', st.state).ok, false);
  assert.equal(parseAlgebraInput('x = 2*3', st.state).ok, false);
  assert.equal(parseAlgebraInput('2*3x = 1', st.state).ok, false);
  assert.equal(parseAlgebraInput('y = x^2', st.state).ok, false);
  assert.equal(parseRational('1e99999999'), null);

  // Every preset domain centroid must uniquely match a bounded chamber within 0.35
  for (const p of PRESETS) {
    if (!p.domainCentroids?.length) continue;
    const ana = analyzeArrangement2D(instantiatePresetLines(p), { coned: p.coned, infMultiplicity: p.infMultiplicity ?? 1 });
    const used = new Set();
    for (const [cx, cy] of p.domainCentroids) {
      let bestIdx = -1;
      let bestD = Infinity;
      ana.chambers.forEach((ch, idx) => {
        if (!ch.bounded || used.has(idx)) return;
        const d = Math.hypot(ch.centroid[0] - cx, ch.centroid[1] - cy);
        if (d < bestD) { bestD = d; bestIdx = idx; }
      });
      assert.ok(bestIdx >= 0 && bestD < 0.35, `${p.id} centroid (${cx},${cy}) dist=${bestD}`);
      used.add(bestIdx);
    }
  }

  // Deep construction chain (> 4 hops in reverse order) settles in a single resolve pass
  const pts = [makePoint(0, 0, { id: 1, label: 'P0', kind: 'free' })];
  const lns = [];
  for (let i = 1; i <= 6; i++) {
    lns.push({ id: i, label: `l${i}`, kind: 'parallel', pointId: i, refLineId: null, a: 0, b: 1, c: new Frac(BigInt(i), 1n), active: true, defined: true });
    if (i === 1) {
      lns[0].kind = 'eq';
      lns[0].a = 1;
      lns[0].b = 0;
      lns[0].c = Frac.ZERO;
    } else {
      lns[i - 1].kind = 'parallel';
      lns[i - 1].pointId = i;
      lns[i - 1].refLineId = i - 1;
    }
    if (i < 6) {
      pts.push(makePoint(i, i, { id: i + 1, label: `P${i}`, kind: 'on-line', hostLineId: i }));
    }
  }
  resolveConstruction(pts.slice().reverse(), lns.slice().reverse());
  for (const p of pts) assert.equal(p.defined, true);

  // Breach status stays true when evalVelocityExtended returns null for an outside vertex
  const pent = getPresetById('pentagon_domain');
  const pAna = analyzeArrangement2D(instantiatePresetLines(pent), { coned: true });
  const pCpx = buildComplexFromPolys(selectChambersByCentroids(pAna, pent.domainCentroids));
  const outParcel = createAreaParcel2D(-1.0, 1.0, 0.1, 16, pCpx);
  advectAreaParcel2D(outParcel, { evalVelocityExtended: () => null }, pCpx, 0.01);
  assert.equal(outParcel.breached, true);
  assert.equal(outParcel.breachedCount, 16);

  // userClearedDomain persists through undo/redo and resets on loadPreset
  st.commit((s) => { s.selectedChamberCentroids = []; s.userClearedDomain = true; });
  st.commit((s) => { s.infMultiplicity = 2; });
  assert.equal(st.undo(), true);
  assert.equal(st.state.userClearedDomain, true);
  st.loadPreset('pentagon_domain', { recordUndo: true, preserveMode: true });
  assert.equal(st.state.userClearedDomain, false);
});

test('BigInt exact geometry, zero-projection SVD, cache keys, interface averaging, and descent monotonicity', () => {
  // Unimodular B_2 image with large safe-integer coordinates (N = 2^26 + 1)
  const N = 2 ** 26 + 1;
  const u = [N, N - 1];
  const v = [N + 1, N];
  const bigLines = [
    makeLine(u[0], u[1], 0, { id: 1 }), makeLine(u[0], u[1], 1, { id: 2 }),
    makeLine(v[0], v[1], 0, { id: 3 }), makeLine(v[0], v[1], 1, { id: 4 }),
    makeLine(u[0] + v[0], u[1] + v[1], 0, { id: 5 }), makeLine(u[0] + v[0], u[1] + v[1], 1, { id: 6 }),
    makeLine(v[0] - u[0], v[1] - u[1], 0, { id: 7 }), makeLine(v[0] - u[0], v[1] - u[1], -1, { id: 8 }),
  ];
  assert.equal(isB2Type([u, v, [u[0] + v[0], u[1] + v[1]], [v[0] - u[0], v[1] - u[1]]]), true);
  const bigAna = analyzeArrangement2D(bigLines, { coned: true });
  assert.equal(bigAna.chamberCount, 25);
  assert.equal(bigAna.b2, true);
  assert.ok(bigAna.certifiedLower <= bigAna.chamberCount);

  // Large-integer Ziegler multirestriction preserves both planes without Number overflow
  const zRes = computeZieglerRestriction([[100000000, 1, 0], [1, 100000000, 0], [0, 0, 1]], [1, 1, 1], 0);
  assert.equal(zRes.totalWeight, 2);

  // All-two 5-direction family reports certified lower bound 36 (not exact minimum)
  const fiveTwo = [];
  let fid = 1;
  for (const [a, b] of [[1, 0], [0, 1], [1, 1], [1, -1], [2, 1]]) {
    fiveTwo.push(makeLine(a, b, 0, { id: fid++ }), makeLine(a, b, 1, { id: fid++ }));
  }
  const ana52 = analyzeArrangement2D(fiveTwo, { coned: true });
  assert.equal(ana52.certifiedLower, 36);
  assert.equal(ana52.isExactMinimum, false);

  // Crossing Möbius values are positive k - 1 and sum to chiAffine[0]
  const braidLines = instantiatePresetLines(getPresetById('braid_a3'));
  const braidAna = analyzeArrangement2D(braidLines, { coned: true });
  assert.equal(braidAna.points.reduce((acc, p) => acc + p.mu, 0), braidAna.chiAffine[0]);
  assert.equal(braidAna.points.find((p) => p.xf === 0 && p.yf === 0).mu, 2);

  // Coincident added line x = 0 merges support and counts as a multiplicity step
  const mergedLines = [...braidLines, makeLine(1, 0, 0, { id: 99 })];
  const adrMerged = analyzeAdditionDeletion(mergedLines, 99, { coned: true });
  assert.equal(adrMerged.isMultStep, true);
  assert.equal(adrMerged.affDelta, 0);
  assert.equal(adrMerged.stepLabel, 'm(H): 1 → 2');
  assert.equal(coneNormals(mergedLines, true).planeMap.length, 6);

  // Off-grid rational incumbent cannot worsen under reduceLineOffsets
  const offGrid = [
    makeLine(1, 0, '1/3', { id: 1 }),
    makeLine(0, 1, 0, { id: 2 }), makeLine(0, 1, '1/7', { id: 3 }), makeLine(0, 1, '2/7', { id: 4 }),
    makeLine(1, 1, 0, { id: 5 }), makeLine(1, 1, '10/21', { id: 6 }), makeLine(1, 1, '13/21', { id: 7 }),
  ];
  const beforeCount = analyzeArrangement2D(offGrid, { coned: false }).chamberCount;
  const reduced = reduceLineOffsets(offGrid, true);
  const afterCount = analyzeArrangement2D(reduced, { coned: false }).chamberCount;
  assert.ok(afterCount <= beforeCount, `Expected non-increasing count: ${beforeCount} -> ${afterCount}`);

  // Zero projected observation at a corner yields rank 0, zero field, RMSE 1
  const sqCpx = buildComplexFromPolys([[[0, 0], [1, 0], [1, 1], [0, 1]]]);
  const sqSp = buildFieldSpace2D(sqCpx, 4, { tangential: true, divFree: true, smoothness: 1 });
  const cornerFit = solveFieldFit2D(sqCpx, sqSp, { velPins: [{ x: 0, y: 0, u: 1, v: 1 }] });
  assert.equal(cornerFit.rank, 0);
  assert.ok(Math.abs(cornerFit.rmse - 1) < 1e-12);
  const cv = cornerFit.evalVelocity(0.37, 0.85);
  assert.ok(Math.hypot(cv[0], cv[1]) < 1e-12);

  // Lossless field-space cache key distinguishes tiny perturbations
  clearFieldSpaceCache();
  const c1 = buildComplexFromPolys([[[0, 0], [1, 0], [1, 1], [0, 1]]]);
  const c2 = buildComplexFromPolys([[[0, 0], [1, 0], [1.00004, 1.00004], [0, 1]]]);
  assert.equal(buildFieldSpace2D(c1, 2, { tangential: true, divFree: false }).dim, 2);
  assert.equal(buildFieldSpace2D(c2, 2, { tangential: true, divFree: false }).dim, 0);

  // Interface vorticity averaging matches residual at a C^0 seam pin
  const twoSq = buildComplexFromPolys([
    [[0, 0], [1, 0], [1, 1], [0, 1]],
    [[1, 0], [2, 0], [2, 1], [1, 1]],
  ]);
  const twoSp = buildFieldSpace2D(twoSq, 4, { tangential: true, divFree: true, smoothness: 0 });
  const seamFit = solveFieldFit2D(twoSq, twoSp, {
    velPins: [{ x: 0.4, y: 0.75, u: 0.5, v: -0.2 }],
    vortexPins: [{ x: 1, y: 0.5, omega: 4 }],
  });
  assert.ok(seamFit.rmse < 1e-9);
  assert.ok(Math.abs(seamFit.evalVorticity(1, 0.5) - 4) < 1e-9);

  // Shared equation/multiplicity validator & selection exclusivity & elongated parcel seed
  assert.equal(parseEquationWithMultiplicity('y = x^2').ok, false);
  assert.equal(parseEquationWithMultiplicity('x = 0 ^10').ok, false);
  assert.equal(parseEquationWithMultiplicity('x = 0.0000000000000001').ok, false);
  const st = createStore('braid_a3');
  const rPt = parseAlgebraInput('A = (2, 3)', st.state);
  assert.equal(rPt.ok, true);
  st.commit(rPt.mutate);
  assert.equal(st.state.selectedLineId, null);
  assert.ok(st.state.selectedPointId !== null);
  const rPar = parseAlgebraInput('Parallel(A, l1)', st.state);
  assert.equal(rPar.ok, true);
  st.commit(rPar.mutate);
  assert.equal(st.state.selectedPointId, null);
  assert.ok(st.state.selectedLineId !== null);

  // Both exact Ziegler conic snap points on x + y = 1/2 lie on the conic
  const l2Z = makeLine(1, 1, '1/2', { id: 2 });
  const snapZ = snapPointOnLine(-0.5, 1.0, l2Z, null, { showZieglerConic: true, scalePx: 80 });
  assert.equal(snapZ.snapKind, 'conic');
  assert.ok(Math.abs(evalZieglerConic(snapZ.xf, snapZ.yf)) < 1e-12);
  const badZ = snapPointOnLine(0.0, 0.5, l2Z, null, { showZieglerConic: true, scalePx: 80 });
  assert.notEqual(badZ.snapKind, 'conic');

  // Elongated cell parcel starts strictly inside with zero breached vertices
  const thin = buildComplexFromPolys([[[0, 0], [10, 0], [10, 1], [0, 1]]]);
  const thinSeed = defaultParcelSeed2D(thin);
  const thinParcel = createAreaParcel2D(thinSeed.center[0], thinSeed.center[1], thinSeed.radius, 128, thin);
  assert.equal(thinParcel.breachedCount, 0);

  // Every preset carries verified mode guides, optional extra text, and valid edge-sharing domains
  assert.equal(FEATURED_PRESETS_BY_MODE.fields[0], 'pentagon_domain');
  for (const p of PRESETS) {
    for (const mode of ['arrangements', 'chambers', 'fields']) {
      const g = getPresetGuide(p, mode);
      assert.ok(typeof g === 'string' && g.trim().length > 20, `${p.id} guide.${mode}`);
      const gm = getPresetGuideMore(p, mode);
      assert.equal(typeof gm, 'string');
      const ga = getPresetGuideAction(p, mode);
      if (ga) assert.ok(ga.id && ga.label, `${p.id} guideAction.${mode}`);
    }
    if (p.domainCentroids?.length >= 2) {
      const ana = analyzeArrangement2D(instantiatePresetLines(p), { coned: p.coned, infMultiplicity: p.infMultiplicity ?? 1 });
      const cpx = buildComplexFromPolys(selectChambersByCentroids(ana, p.domainCentroids));
      assert.ok(cpx.interiorEdgeCount >= 1, `${p.id} domain cells should share at least one interior edge`);
    }
  }
  // Exact mathematical facts checked against computed arrangement invariants
  const b3Ana = analyzeArrangement2D(instantiatePresetLines(getPresetById('b3_slice')), { coned: true });
  assert.equal(b3Ana.maxChambers, 31);
  assert.equal(b3Ana.chamberCount, 24);
  assert.match(getPresetById('b3_slice').tip, /m = \(3,3,1,1\)/);
  assert.match(getPresetById('b3_slice').tip, /max = 31/);
  const ishAna = analyzeArrangement2D(instantiatePresetLines(getPresetById('ish_3')), { coned: true });
  assert.equal(ishAna.maxChambers, 18);
  assert.equal(ishAna.chamberCount, 16);
  assert.match(getPresetById('ish_3').tip, /m = \(2,3,1\)/);
  assert.match(getPresetById('ish_3').tip, /max = 18/);
  assert.match(getPresetById('ish_3').tip, /H∞/);
  const annAna = analyzeArrangement2D(instantiatePresetLines(getPresetById('annulus_domain')), { coned: true });
  assert.equal(annAna.chamberCount, 25);
  assert.equal(annAna.boundedCount, 9);
  assert.match(getPresetById('annulus_domain').tip, /25 regions/);
  assert.match(getPresetById('annulus_domain').tip, /9 bounded rectangles/);
  const pentAnaFact = analyzeArrangement2D(instantiatePresetLines(getPresetById('pentagon_domain')), { coned: true });
  assert.equal(pentAnaFact.chamberCount, 14);
  assert.equal(pentAnaFact.boundedCount, 4);
  assert.match(getPresetGuideMore(getPresetById('pentagon_domain'), 'chambers'), /14 chambers, 4 of them bounded/);
  for (const poly of POLYHEDRA_3D) {
    assert.ok(typeof poly.guide === 'string' && poly.guide.trim().length > 20, `${poly.id} guide`);
  }
  const pentP = getPresetById('pentagon_domain');
  const pentAna = analyzeArrangement2D(instantiatePresetLines(pentP), { coned: pentP.coned });
  const pentCpx = buildComplexFromPolys(selectChambersByCentroids(pentAna, pentP.domainCentroids));
  const fs = pentP.fieldSettings;
  const pentProp = solveFieldFit2D(
    pentCpx,
    buildFieldSpace2D(pentCpx, fs.degree, { tangential: fs.tangential, divFree: fs.divFree, smoothness: fs.smoothness }),
    { velPins: pentP.velPins, vortexPins: pentP.vortexPins },
  );
  const pentUnc = solveFieldFit2D(
    pentCpx,
    buildFieldSpace2D(pentCpx, fs.degree, { tangential: false, divFree: false, smoothness: fs.smoothness }),
    { velPins: pentP.velPins, vortexPins: pentP.vortexPins },
  );
  assert.equal(pentProp.dim, 6);
  assert.equal(pentUnc.dim, 56);
  assert.ok(pentProp.rmse < 1e-12 && pentUnc.rmse < 1e-12);
  assert.ok(pentProp.maxLeak < 1e-12 && pentProp.meanDiv < 1e-12);
  assert.ok(pentUnc.maxLeak > 0.3);
  const v0 = pentProp.evalVelocity(pentCpx.cells[0].centroid[0], pentCpx.cells[0].centroid[1]);
  const dtP = (0.009 * 2.0) / Math.max(0.35, Math.hypot(v0[0], v0[1]));
  const pSeed = defaultParcelSeed2D(pentCpx, pentP.vortexPins, pentP.velPins);
  const parcelProp = createAreaParcel2D(pSeed.center[0], pSeed.center[1], pSeed.radius, 128, pentCpx);
  const parcelUnc = createAreaParcel2D(pSeed.center[0], pSeed.center[1], pSeed.radius, 128, pentCpx);
  for (let i = 0; i < 120; i++) {
    advectAreaParcel2D(parcelProp, pentProp, pentCpx, dtP);
    advectAreaParcel2D(parcelUnc, pentUnc, pentCpx, dtP);
  }
  assert.ok(Math.abs(parcelProp.areaRatio - 1) < 0.005, `pentagon prop A/A0=${parcelProp.areaRatio}`);
  assert.equal(parcelProp.breached, false);
  assert.ok(Math.abs(parcelUnc.areaRatio - 1) > 0.2, `pentagon unc A/A0=${parcelUnc.areaRatio}`);
});

test('unpinned flow modes: smooth multi-mode superposition, CCW sign, and isolate null mode', () => {
  const pentP = getPresetById('pentagon_domain');
  const pentAna = analyzeArrangement2D(instantiatePresetLines(pentP), { coned: pentP.coned });
  const pentCpx = buildComplexFromPolys(selectChambersByCentroids(pentAna, pentP.domainCentroids));
  const sp = buildFieldSpace2D(pentCpx, 6, { tangential: true, divFree: true, smoothness: 1 });
  assert.equal(sp.dim, 6);

  // Single velocity pin leaves 6 - 2 = 4 free DOFs -> top 3 smoothest modes exposed
  const singlePin = [pentP.velPins[0]];
  const base = solveFieldFit2D(pentCpx, sp, { velPins: singlePin, freeWeights: [0, 0, 0] });
  assert.equal(base.nullity, 4);
  assert.equal(base.freeModeCount, 3);
  assert.equal(base.isolatedNull, false);

  const superp = solveFieldFit2D(pentCpx, sp, { velPins: singlePin, freeWeights: [0.8, -0.5, 0.3] });
  const vb = base.evalVelocity(singlePin[0].x, singlePin[0].y);
  const vs = superp.evalVelocity(singlePin[0].x, singlePin[0].y);
  assert.ok(Math.hypot(vb[0] - vs[0], vb[1] - vs[1]) < 1e-10);
  assert.ok(superp.maxLeak < 1e-10 && superp.meanDiv < 1e-10);
  assert.ok(Math.hypot(
    base.evalVelocity(1.2, 1.1)[0] - superp.evalVelocity(1.2, 1.1)[0],
    base.evalVelocity(1.2, 1.1)[1] - superp.evalVelocity(1.2, 1.1)[1],
  ) > 0.05);

  // Isolated null mode vanishes at EVERY pin, preserves wall tangency & div-free,
  // and has positive CCW net swirl orientation
  const iso = solveFieldFit2D(pentCpx, sp, { velPins: singlePin, freeWeights: [0, 0, 0], isolateNullMode: true });
  assert.equal(iso.isolatedNull, true);
  const vIsoPin = iso.evalVelocity(singlePin[0].x, singlePin[0].y);
  assert.ok(Math.hypot(vIsoPin[0], vIsoPin[1]) < 1e-10, `isolated null mode at pin = ${vIsoPin}`);
  assert.ok(iso.maxLeak < 1e-10 && iso.meanDiv < 1e-10);
  let swirlSum = 0;
  let maxIsoSpd = 0;
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 6; j++) {
      const px = 0.25 + i * 0.28;
      const py = 0.25 + j * 0.28;
      const vel = iso.evalVelocity(px, py);
      const om = iso.evalVorticity(px, py);
      if (vel && om !== null) {
        swirlSum += om;
        maxIsoSpd = Math.max(maxIsoSpd, Math.hypot(vel[0], vel[1]));
      }
    }
  }
  assert.ok(maxIsoSpd > 0.2, `isolated null mode should be non-zero inside domain, max=${maxIsoSpd}`);
  assert.ok(swirlSum >= -1e-6, `mode 1 should be sign-stabilized to non-negative net swirl, got ${swirlSum}`);
});

test('nearestPrimitiveNormal, undo/redo UI-state isolation, and selectedChamberSigs persistence', () => {
  assert.deepEqual(nearestPrimitiveNormal(1, 0, 5), [0, 1]);
  assert.deepEqual(nearestPrimitiveNormal(1, 1, 5), [1, -1]);
  assert.deepEqual(nearestPrimitiveNormal(2, -3, 5), [3, 2]);
  assert.deepEqual(nearestPrimitiveNormal(3, 6, 5), [2, -1]);
  assert.deepEqual(nearestPrimitiveNormal(0, 0, 5), [1, 0]);
  // Verify normals stay within maxCoord and primitive
  for (let dx = -7; dx <= 7; dx += 1.7) {
    for (let dy = -7; dy <= 7; dy += 2.3) {
      const [a, b] = nearestPrimitiveNormal(dx, dy, 5);
      assert.ok(Math.abs(a) <= 5 && Math.abs(b) <= 5);
      assert.ok(a !== 0 || b !== 0);
    }
  }

  // Undo/Redo restores mathematical settings while preserving UI playback/inspector/comparison flags
  const st = createStore('pentagon_domain');
  st.state.fieldSettings.playing = false;
  st.state.fieldSettings.compareUnconstrained = false;
  st.state.fieldSettings.showPinInspector = true;
  st.commit((s) => {
    s.fieldSettings.degree = 4;
    s.selectedChamberSigs = [[[1, 1], [2, -1], [3, 1]]];
  });
  st.state.fieldSettings.playing = true;
  st.state.fieldSettings.compareUnconstrained = true;
  st.state.fieldSettings.showPinInspector = false;
  assert.equal(st.undo(), true);
  assert.equal(st.state.fieldSettings.degree, 6);
  assert.equal(st.state.fieldSettings.playing, true);
  assert.equal(st.state.fieldSettings.compareUnconstrained, true);
  assert.equal(st.state.fieldSettings.showPinInspector, false);
  assert.equal(st.redo(), true);
  assert.equal(st.state.fieldSettings.degree, 4);
  assert.deepEqual(st.state.selectedChamberSigs, [[[1, 1], [2, -1], [3, 1]]]);
});
