"""Exact checks for Odd Convex Tilings of Parallelograms and Centroid Reconstruction.

Python 3.10 or later, standard library only. Run without -O.
    python3 Parallelogram_Verifier.py
    python3 Parallelogram_Verifier.py angles
    python3 Parallelogram_Verifier.py centers
All enumerations start from their defining inequalities, with no input files.
The small tables of expected outputs are checked only after enumeration.
"""
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import gcd, isqrt

# Part I. Each vertex (a1,...,a5,D) means a/D, with D positive.
ZERO = (0,)*5
ONES = (1,)*5
UNITS = [tuple(int(i == j) for i in range(5)) for j in range(5)]


def primitive(row):
    row = tuple(row)
    g = gcd(*row)
    assert g
    return tuple(x//g for x in row)


def dot(a, b):
    # A vertex may have a sixth entry. A prefix b is padded with zeros.
    return sum(x*y for x, y in zip(a, b))


def delta(x, y):
    return primitive(x[i]*y[5] - y[i]*x[5] for i in range(5))


def interior(P):
    return primitive(sum(col) for col in zip(*P))


def root():
    return tuple(sorted({primitive([j-i]*i + [3-i]*(j-i) + [0]*(5-j) + [j-i])
                         for i in range(4) for j in range(3, 6) if i < j}))


def section(P, w):
    """Vertices of a proper slice. Empty also denotes an ignored slice."""
    f = {x: dot(x, w)-2*x[5] for x in P}
    if not any(f.values()):
        return ()
    V = {x for x in P if f[x] == 0}
    for x, y in product(P, repeat=2):
        if f[x] > 0 > f[y]:
            V.add(primitive(f[x]*b-f[y]*a for a, b in zip(x, y)))
    if not any(x[4] > 0 for x in V) or not any(x[0] < x[5] for x in V):
        return ()

    def tight(x):
        t = (x[5],) + x[:5] + (0,)
        return {j for j in range(6) if t[j] == t[j+1]}

    T = {x: tight(x) for x in V}
    R = tuple(sorted(x for x in V if not any(T[x] < t for t in T.values())))
    assert R and all(dot(x, w) == 2*x[5] for x in R)
    return R


def cuts(P):
    """Rows w with u.w >= 0 whose equations could meet the current cell."""
    def key(x):
        return tuple(Fraction(a, x[5]) for a in x[4::-1])

    u = delta(min(P, key=key), max(P, key=key))
    j = next((j for j in range(5) if any(x[j] == 0 for x in P)), 5)
    assert j >= 3 and sum(u) == 0 and all(v < 0 for v in u[j:])
    caps = [max(2*x[5]//x[i] for x in P) for i in range(j)]

    def visit(w, credit):
        i = len(w)
        if i == 5:
            if credit >= 0:
                yield w
            return
        hi = caps[i] if i < j else credit//(-u[i])
        for k in range(hi+1):
            prefix = w+(k,)
            if all(dot(x, prefix) > 2*x[5] for x in P):
                break
            yield from visit(prefix, credit+k*u[i])

    yield from visit((), 0)


def cells():
    seen, stack = set(), [root()]
    while stack:
        P = stack.pop()
        if P in seen:
            continue
        seen.add(P)
        if len(P) > 1:
            for w in cuts(P):
                R = section(P, w)
                if R and R not in seen:
                    stack.append(R)
    return seen


def constant_rows(P):
    z = interior(P)

    def visit(w, left):
        i = len(w)
        if i == 5:
            if left == 0 and all(dot(x, w) == 2*x[5] for x in P):
                yield w
            return
        for k in range(left//z[i]+1):
            yield from visit(w+(k,), left-k*z[i])

    return list(visit((), 2*z[5]))


def det(M):
    if not M:
        return 1
    return sum((-1)**i*a*det([r[:i]+r[i+1:] for r in M[1:]])
               for i, a in enumerate(M[0]) if a)


def witnesses(P):
    """Every returned vector is checked. No completeness assumption here."""
    C = constant_rows(P)
    for triple in combinations(C+UNITS, 3):
        M = [ONES, *triple]
        v = tuple((-1)**j*det([r[:j]+r[j+1:] for r in M]) for j in range(5))
        if not any(v):
            continue
        h = primitive(v)
        if all(dot(w, h) <= 0 for w in C):
            h = tuple(-a for a in h)
        if sum(h) == 0 and all(dot(w, h) >= 0 for w in C):
            yield h


def admissible(D, a, h):
    """Necessary edge, frame-side, and corner tests in cyclic order."""
    assert sum(a) == 3*D and 0 < min(a) <= max(a) < D and sum(h) == 0
    e = D & -D
    q = t = 0
    labels, signs = [], []
    for b, v in zip(a, h):
        q += D-b
        t += v
        labels.append((q % e, t))
        signs.append((q//e) % 2)
    if len(set(labels)) > 2:
        return False
    if any(len({s for l, s in zip(labels, signs) if l == b}) < 2
           for b in set(labels)):
        return False
    if sum(labels[j] != labels[j-1] for j in range(5)) > 2:
        return False

    L = [set() for _ in range(D+1)]
    L[0].add(0)
    for k in range(1, D+1):
        for b, v in zip(a, h):
            if k >= b:
                L[k].update(y+v for y in L[k-b])

    def present(k, v):
        return 0 <= k <= D and v in L[k]

    use = [present(D-b, -v) for b, v in zip(a, h)]
    edge = [use[i] and use[(i+1) % 5] for i in range(5)]
    end = [i for i in range(5) if edge[i-1] or edge[i]]

    def corner(k):
        if not present(k, 0):
            return False
        if any(edge[i-1] and edge[i] and a[i] == k and h[i] == 0 for i in end):
            return True
        return any(present(k-a[i]-a[j], -h[i]-h[j]) for i, j in product(end, repeat=2))

    return any(corner(k) and corner(D-k) for k in range(e, D//2+1, e))


def orders(P, h):
    z = interior(P)
    pairs = set(permutations(zip(z[:5], h)))
    for sequence in pairs:
        a, b = zip(*sequence)
        if admissible(z[5], a, b):
            yield a


def canonical(a):
    return min(s[j:]+s[:j] for s in (a, a[::-1]) for j in range(5))


def angles():
    # Complete the recursion before any terminal test.
    pool = cells()
    sizes = Counter(map(len, pool))
    before, final = 0, set()
    for P in sorted(pool):
        if len(P) > 2:
            continue
        h = delta(*P) if len(P) == 2 else ZERO
        if h != ZERO and sum(bool(t) for t in h) != 2:
            continue
        if not any(orders(P, h)):
            continue
        before += 1
        for v in witnesses(P):
            if sum(bool(t) for t in v) != 2:
                break
            if h != ZERO and v not in (h, tuple(-t for t in h)):
                break
            h = v
        else:
            for a in orders(P, h):
                final.add((len(P), interior(P)[5], canonical(a)))
    print('Cell sizes and counts:', sorted(sizes.items()))
    print('After first tests:', before)
    print('Terminal cases (vertices, denominator, numerators):', sorted(final))
    assert dict(sizes) == dict(enumerate((210, 408, 168, 39, 3, 5, 2), 1))
    assert before == 37
    assert final == {(1, 3, (1, 2, 2, 2, 2)), (1, 6, (2, 3, 4, 5, 4))}


# Part II. Coordinates are doubled after subtracting the frame center.
def patterns(n):
    """All mixed grids up to axis interchange, then unit grids."""
    for p in range(2, n+1):
        for q in range(1, p):
            if gcd(p, q) != 1:
                continue
            for W in range(p, isqrt(n*p*q)+1):
                H, rem = divmod(n*p*q, W)
                if rem or (W % p and H % p) or (W % q and H % q):
                    continue
                if any(w < p*q and (w % p == 0 or w % q == 0) for w in (W, H)):
                    continue
                # heights, already chosen centers, bit mask of orientations
                stack = [((0,)*W, (), 0)]
                while stack:
                    heights, C, mask = stack.pop()
                    y = min(heights)
                    if y == H:
                        if mask == 3:
                            yield (W, H, p, q), C
                        continue
                    i = heights.index(y)
                    for a, b, flag in ((p,q,1), (q,p,2)):
                        if (i+a <= W and y+b <= H and
                                all(u == y for u in heights[i:i+a])):
                            new = heights[:i] + (y+b,)*a + heights[i+a:]
                            v = (2*i+a-W, 2*y+b-H)
                            stack.append((new, C+(v,), mask | flag))
    for W in range(2, isqrt(n)+1):
        if n % W == 0:
            H = n//W
            yield (W, H, 1, 1), tuple((2*i+1-W, 2*j+1-H)
                                       for i in range(W) for j in range(H))


def cross(u, v):
    return u[0]*v[1] - u[1]*v[0]


def frames(C):
    """Use each ordered pair of maximum absolute determinant as a basis."""
    maximum = max(abs(cross(x, y)) for x, y in combinations(C, 2))
    assert maximum > 0
    for x, y in permutations(C, 2):
        d = cross(x, y)
        if abs(d) == maximum:
            sign = 1 if d > 0 else -1
            R = sorted((sign*cross(v, y), sign*cross(x, v)) for v in C)
            g = gcd(maximum, *(a for pair in R for a in pair))
            key = (maximum//g, tuple((a//g, b//g) for a, b in R))
            yield key, (x, y)


def compare(A, B):
    """A and B have equal keys. Transport B to A, clearing denominator D."""
    (W, H, p, q), (x, y) = A
    (w, h, r, s), (u, v) = B
    D = cross(u, v)
    U = tuple(v[1]*a-u[1]*b for a, b in zip(x, y))
    V = tuple(u[0]*b-v[0]*a for a, b in zip(x, y))
    assert D and cross(U, V)
    target = set(product((-D*W, D*W), (-D*H, D*H)))
    moved = {(a*U[0]+b*V[0], a*U[1]+b*V[1])
             for a, b in product((-w, w), (-h, h))}
    if moved == target:
        return None
    # The following are conclusions of the check, never pruning rules.
    assert p > q and r > s
    t = abs(sum(a*a-b*b for a, b in zip(U, V)))
    z = 2*abs(U[0]*U[1]-V[0]*V[1])
    g = gcd(t, z)
    assert g and t >= z
    return t//g, z//g


def centers(n):
    table, unequal = defaultdict(list), Counter()
    count = ties = 0
    for shape, C in patterns(n):
        assert len(set(C)) == len(C) == n and all(sum(t) == 0 for t in zip(*C))
        count += 1
        S = list(frames(C))
        key = min(k for k, _ in S)
        for k, basis in S:
            if k == key:
                ties += 1
                entry = (shape, basis)
                for old in table[key]:
                    result = compare(old, entry)
                    if result is not None:
                        unequal[result] += 1
                table[key].append(entry)
    print(n, count, len(table), ties, sorted(unequal.items()), flush=True)
    return (count, len(table), ties), dict(unequal)


def reconstruction():
    print('N, templates, keys, minimizing bases, unequal-frame pairs by ratio')
    rows = [centers(n) for n in range(3, 24, 2)]
    assert [v for v, _ in rows] == [
        (2,1,12), (14,7,40), (44,25,108), (146,72,292), (261,142,568),
        (606,322,1288), (3371,1281,5124), (3418,1755,7020), (8368,4253,17012),
        (63879,21645,86580), (52549,26429,105716)]
    assert [t for _, t in rows] == [
        {(1,1):48}, {(1,0):32, (1,1):64}, {(13,3):48}] + [{} for _ in range(8)]


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O or PYTHONOPTIMIZE.')
    if sys.argv[1:] not in ([], ['angles'], ['centers']):
        raise SystemExit('Specify angles, centers, or no argument for both.')
    if sys.argv[1:] != ['centers']:
        angles()
    if sys.argv[1:] != ['angles']:
        reconstruction()
    print('PASS')
