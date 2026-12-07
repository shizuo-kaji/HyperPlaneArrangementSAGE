"""The all-degree interface syzygies and their fixed-degree specializations."""

import pytest
from sage.all import Polyhedron, QQ

from hyperplane_arrangements import PolyhedralComplex, l_shape


def test_homogeneous_module_on_one_cell():
    X = PolyhedralComplex([[(0, 0), (1, 0), (0, 1)]])
    generators = X.homogeneous_generators()
    assert X.homogeneous_generators(0) is generators
    assert generators.degrees() == [2, 2, 2]
    for k in range(4):
        assert X.dimension(k, method='global-syzygy') == X.dimension(k)


@pytest.mark.parametrize('order', [0, 1, 2])
def test_oblique_translated_interface_all_degrees(order):
    row = (1, 2, -1)
    X = PolyhedralComplex([Polyhedron(ieqs=[row], base_ring=QQ),
                           Polyhedron(ieqs=[[-a for a in row]], base_ring=QQ)])
    x, y, t = X.cells[0].domain.S.gens()
    power = (2*x - y + t) ** (order + 1)
    model = X.homogeneous_generators(order)
    assert model.degrees() == [0, 0, order + 1, order + 1]
    for g in model:
        assert all(p.is_homogeneous() for p in g)
        assert all((g[q] - g[2+q]) % power == 0 for q in range(2))
    for k in range(4):
        assert X.dimension(k, method='global-syzygy', smoothness=order) == X.dimension(k, smoothness=order)


def test_local_walls_and_shared_vertex_survive_global_projection():
    X = l_shape()
    model = X.basis(3, method='global-syzygy', smoothness=1)
    assert len(model) == X.dimension(3, smoothness=1)
    for f in model:
        assert all(cell.domain.is_tangential(f[c]) for c, cell in enumerate(X.cells))
        assert f.interface_mismatch(samples_per_face=2, order=1) < 1e-10
    report = X.fit([((1, 1), (0, 0))], 3, method='global-syzygy', smoothness=1)
    assert report.exact and report.interpolates


def test_isolated_cells_contribute_independent_generators():
    X = PolyhedralComplex([[(0,), (1,)], [(3,), (4,)]])
    assert X.homogeneous_generators().degrees() == [2, 2]
    assert X.dimension(2, method='global-syzygy') == 2


def test_jet_at_a_contact_without_a_shared_facet():
    X = PolyhedralComplex([[(0, 0), (1, 0), (1, 1), (0, 1)],
                           [(1, 1), (2, 1), (2, 2), (1, 2)]])
    # Both fields vanish at the vertex by tangency. Their first derivatives
    # need two additional equations when r=1.
    assert X.dimension(2, method='global-syzygy') == X.dimension(2) == 4
    assert X.dimension(2, method='global-syzygy', smoothness=1) == 2
    assert X.dimension(2, smoothness=1) == 2
