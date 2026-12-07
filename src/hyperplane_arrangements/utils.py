import itertools
from operator import index
from sage.rings.integer_ring import ZZ
from sage.matrix.constructor import matrix
from sage.combinat.composition import Compositions
from sage.matrix.args import MatrixArgs
from sage.libs.singular.function_factory import singular_function
from sage.structure.sequence import Sequence


def minbase(generators):
    return singular_function('minbase')(Sequence(generators))


def coordinate_vectors(n):
    r"""Return the list of coordinate vectors in ``QQ^n``."""
    return list(matrix.identity(ZZ, n).rows())

def _normal_key(row):
    """Projective normal, independent of nonzero scaling, or None for zero."""
    pivot = next((c for c in row if c), None)
    if pivot is None:
        return None
    return tuple(c / pivot for c in row)


def is_distinct_planes(mat):
    """Whether all rows define hyperplanes with distinct kernels."""
    seen = set()
    for row in mat.rows():
        key = _normal_key(row)
        if key is None or key in seen:
            return False
        seen.add(key)
    return True


def remove_duplicate_planes(mat):
    """Keep the first row in each nonzero direction and count its occurrences."""
    representatives = {}
    indices, counts = [], []
    for i, row in enumerate(mat.rows()):
        key = _normal_key(row)
        if key is None:
            continue
        if key in representatives:
            counts[representatives[key]] += 1
        else:
            representatives[key] = len(indices)
            indices.append(i)
            counts.append(1)
    return mat.matrix_from_rows(indices), counts


def create_generic_arrangement(n, k):
    r"""Return a random generic arrangement in ``QQ^n`` with ``k`` planes."""
    from sage.all import random_vector
    n, k = index(n), index(k)
    if n < 0 or k < 0 or (n <= 1 and k > n):
        raise ValueError('no such generic central arrangement in this dimension')
    E = coordinate_vectors(n) + [[1]*n]
    while len(E) < k:
        dependent = True
        radius = k
        while dependent:
            dependent = False
            rndvec = random_vector(ZZ, n, x=-radius, y=radius + 1)
            radius += 1
            for J in itertools.combinations(E, n - 1):
                dp = (matrix(ZZ, J).stack(rndvec)).det()
                if dp == 0:
                    dependent = True
                    break
            if not dependent:
                E.append(rndvec)
    return E[:k]

def sk_expo(k, n):
    """
    Enumerate all exponents of monomials in S_k.
    """
    return [tuple(i - 1 for i in e) for e in Compositions(k + n, length=n)]

def exponent_to_polynomial(Ls, v):
    """
    Convert a list of exponents to a polynomial in indeterminants v[].
    """
    if not isinstance(Ls, list):
        Ls = [Ls]
    from sage.misc.misc_c import prod
    result = sum(prod(v[i]**L[i] for i in range(len(L))) for L in Ls)
    return result

def coef_map(k, S):
    """
    Compute matrices representing multiplication by x[i]: S_k to S_{k+1}.
    """
    v = S.gens()
    K = S.base_ring()
    n = len(v)

    Sk_list = sk_expo(k, n)
    Sk1_list = sk_expo(k + 1, n)
    Sk1_dic = {ex: i for i, ex in enumerate(Sk1_list)}

    Mi = [{} for _ in range(n)]
    for i, expo in enumerate(Sk_list):
        for j in range(n):
            e = expo[:j] + (expo[j] + 1,) + expo[j+1:]
            Mi[j][i, Sk1_dic[e]] = 1

    M = [MatrixArgs(K, len(Sk_list), len(Sk1_list),
                   entries=Mi[j]).matrix()
         for j in range(n)]

    return M, [exponent_to_polynomial(expo, v) for expo in Sk1_list]
