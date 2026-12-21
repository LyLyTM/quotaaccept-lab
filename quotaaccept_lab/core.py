"""Exact small-case laboratory for QuotaAccept (arXiv:2612.31275).

Chen, Ding, Guo, Zhan & Ye, "QuotaAccept: Exact and Optimal
Sequential Verification for Multi-Candidate Speculative Decoding"
(submitted 18 Dec 2026).

Model (one position, fixed prefix): target distribution p, draft
distribution q over a small vocabulary, b iid candidates X_1..X_b ~ q.
A sequential verifier decides on X_j seeing only X_1..X_j and private
randomness; the first accepted candidate is emitted, otherwise a
fallback token is sampled.  The verifier is exact when the emitted
token has law exactly p.  Goal: maximise the group acceptance
probability beta = P(some candidate is accepted).

Everything here is exact rational arithmetic (fractions.Fraction)
unless a function is explicitly documented as float:

* QuotaAccept thresholds D_1 > ... > D_b > D_{b+1} = 0 are computed
  exactly.  phi(D) = sum_y [D q(y) - p(y)]_+ is piecewise linear (PL)
  with rational breakpoints r(y) = p(y)/q(y); phi^{-1} is PL; the
  backward recursion D_j(x) = phi^{-1}(x + D_{j+1}(x)) is a
  composition of PL functions, hence PL in x with rational
  breakpoints, and Gamma(x) = D_1(x) - D_2(x) - 1 is PL.  We build
  these PL functions symbolically over Fraction and read off the
  exact rational root x_QA of Gamma.  No bisection error anywhere.
* An independent LP oracle over ALL history-dependent sequential
  verifiers (acceptance probability for every rejection history and
  candidate token), solved with an exact two-phase Bland simplex,
  certifies Theorem 4 (optimality) on small cases: its optimum must
  equal beta_QA exactly.
* SpecInfer's recursive rejection sampling (RRS), the joint
  (non-sequential) optimum 1 + min_H [p(H) - q(H)^b], an equal-quota
  split baseline, and exact output-distribution enumeration for
  exactness checks.
"""

from fractions import Fraction
from itertools import combinations, product

F = Fraction


# ----------------------------------------------------------------------
# distributions
# ----------------------------------------------------------------------

def check_dist(p, name="p"):
    p = tuple(F(v) for v in p)
    if any(v < 0 for v in p):
        raise ValueError(f"{name} has a negative entry")
    if sum(p) != 1:
        raise ValueError(f"{name} does not sum to 1: {sum(p)}")
    return p


def ratios(p, q):
    """r(y) = p(y)/q(y) for q(y) > 0, else None."""
    return tuple(p[y] / q[y] if q[y] > 0 else None for y in range(len(p)))


def phi(p, q, D):
    """phi(D) = sum_y [D q(y) - p(y)]_+  (exact)."""
    return sum(max(D * q[y] - p[y], F(0)) for y in range(len(p)))


def psi(p, q, D):
    """Psi(D) = sum_y min(p(y), D q(y)) = D - phi(D)  (exact)."""
    return sum(min(p[y], D * q[y]) for y in range(len(p)))


def tv(p, q):
    return sum(max(p[y] - q[y], F(0)) for y in range(len(p)))


# ----------------------------------------------------------------------
# exact piecewise-linear functions on an interval [lo, hi]
# represented as sorted breakpoints xs and values ys (Fraction),
# linear between consecutive breakpoints.
# ----------------------------------------------------------------------

class PL:
    __slots__ = ("xs", "ys")

    def __init__(self, xs, ys):
        assert len(xs) == len(ys) >= 2
        assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1))
        self.xs = list(xs)
        self.ys = list(ys)

    def __call__(self, x):
        xs, ys = self.xs, self.ys
        if x <= xs[0]:
            # linear extrapolation of first segment (used only at ends)
            t = (x - xs[0]) / (xs[1] - xs[0])
            return ys[0] + t * (ys[1] - ys[0])
        if x >= xs[-1]:
            t = (x - xs[-2]) / (xs[-1] - xs[-2])
            return ys[-2] + t * (ys[-1] - ys[-2])
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        t = (x - xs[lo]) / (xs[lo + 1] - xs[lo])
        return ys[lo] + t * (ys[lo + 1] - ys[lo])

    def compose(self, inner):
        """Return self o inner; inner must be non-decreasing PL.

        Breakpoints: inner's breakpoints plus preimages of self's
        breakpoints under inner (exact, segment by segment).
        """
        pts = set(inner.xs)
        for bp in self.xs:
            for i in range(len(inner.xs) - 1):
                x0, x1 = inner.xs[i], inner.xs[i + 1]
                y0, y1 = inner.ys[i], inner.ys[i + 1]
                if y0 == y1:
                    continue
                if min(y0, y1) < bp < max(y0, y1):
                    pts.add(x0 + (bp - y0) * (x1 - x0) / (y1 - y0))
        xs = sorted(pts)
        return PL(xs, [self(inner(x)) for x in xs])

    def add_const(self, c):
        return PL(self.xs, [y + c for y in self.ys])

    def sub(self, other):
        pts = sorted(set(self.xs) | set(other.xs))
        return PL(pts, [self(x) - other(x) for x in pts])

    def root(self):
        """Exact root of a PL function that changes sign once
        (non-decreasing, ys[0] <= 0 <= ys[-1])."""
        xs, ys = self.xs, self.ys
        if ys[0] == 0:
            return xs[0]
        for i in range(len(xs) - 1):
            if ys[i] <= 0 <= ys[i + 1]:
                if ys[i] == ys[i + 1]:
                    return xs[i]
                return xs[i] + (0 - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
        raise ValueError("no sign change")


def phi_inverse_pl(p, q, t_max):
    """PL representation of phi^{-1} on [0, t_max], exact.

    phi(D) = sum_{q(y)>0} q(y) [D - r(y)]_+.  phi is 0 on
    [0, D_circ], D_circ = min r(y), then strictly increasing PL with
    breakpoints at the distinct ratios.  phi^{-1}(0) = D_circ by the
    paper's convention; for t > 0 it is the unique D with phi(D)=t.
    """
    rs = sorted({p[y] / q[y] for y in range(len(p)) if q[y] > 0})
    d_circ = rs[0]
    # breakpoints in t: phi(r) for each distinct ratio r, plus t_max
    ts = [F(0)]
    ds = [d_circ]
    for r in rs:
        t = phi(p, q, r)
        if t > ts[-1]:
            ts.append(t)
            ds.append(r)
    if t_max > ts[-1]:
        # beyond the largest ratio phi(D) = D - 1 + sum_{q=0} p ... in
        # general phi(D) = D*sum_{q>0} q - sum_{q>0} p for large D;
        # solve exactly instead of extrapolating blindly.
        ts.append(t_max)
        ds.append(phi_inverse_value(p, q, t_max))
    elif t_max == ts[-1]:
        pass
    else:
        # truncate to t_max
        keep = [(t, d) for t, d in zip(ts, ds) if t < t_max]
        keep.append((t_max, phi_inverse_value(p, q, t_max)))
        ts = [t for t, _ in keep]
        ds = [d for _, d in keep]
    if len(ts) == 1:
        ts.append(t_max if t_max > 0 else F(1))
        ds.append(phi_inverse_value(p, q, ts[-1]))
    return PL(ts, ds)


def phi_inverse_value(p, q, t):
    """Exact phi^{-1}(t) for a single rational t >= 0."""
    if t == 0:
        return min(p[y] / q[y] for y in range(len(p)) if q[y] > 0)
    rs = sorted({p[y] / q[y] for y in range(len(p)) if q[y] > 0})
    # find segment [r_i, r_{i+1}] containing the solution
    prev_r, prev_t = rs[0], F(0)
    for r in rs[1:]:
        tr = phi(p, q, r)
        if t <= tr:
            slope = sum(q[y] for y in range(len(p))
                        if q[y] > 0 and p[y] / q[y] <= prev_r)
            return prev_r + (t - prev_t) / slope
        prev_r, prev_t = r, tr
    slope = sum(q[y] for y in range(len(p)) if q[y] > 0)
    return prev_r + (t - prev_t) / slope


# ----------------------------------------------------------------------
# QuotaAccept, exact
# ----------------------------------------------------------------------

def quotaaccept_thresholds(p, q, b):
    """Exact (x_QA, [D_1..D_b, D_{b+1}=0]) via PL root finding.

    D_{b+1}(x) = 0, D_j(x) = phi^{-1}(x + D_{j+1}(x)) for x in [0,1];
    x_QA is the unique root of Gamma(x) = D_1(x) - D_2(x) - 1
    (D_2 := 0 when b = 1).  All operations are exact PL algebra.
    """
    p, q = check_dist(p, "p"), check_dist(q, "q")
    if b < 1:
        raise ValueError("b >= 1")
    # D_{b+1}(x) = 0 ; represent functions on x in [0, 1]
    d_next = PL([F(0), F(1)], [F(0), F(0)])
    d_funcs = [None] * (b + 2)  # 1-indexed, d_funcs[b+1] = 0
    d_funcs[b + 1] = d_next
    for j in range(b, 0, -1):
        # argument t(x) = x + D_{j+1}(x), non-decreasing PL, t in [0, 1+b]
        ident = PL([F(0), F(1)], [F(0), F(1)])
        t_func = PL(sorted(set(ident.xs) | set(d_next.xs)),
                    [x + d_next(x) for x in sorted(set(ident.xs) | set(d_next.xs))])
        t_max = t_func(F(1))
        inv = phi_inverse_pl(p, q, t_max)
        d_funcs[j] = inv.compose(t_func)
        d_next = d_funcs[j]
    if b == 1:
        gamma = d_funcs[1].add_const(F(-1))
    else:
        gamma = d_funcs[1].sub(d_funcs[2]).add_const(F(-1))
    x_qa = gamma.root()
    thresholds = [d_funcs[j](x_qa) for j in range(1, b + 1)] + [F(0)]
    return x_qa, thresholds


def quotaaccept_accept_probs(p, q, thresholds):
    """a_j(y) = min(1, [r(y) - D_{j+1}]_+ / (D_j - D_{j+1})).

    Returns list over j=1..b of tuples over y.  Tokens with q(y)=0
    are never proposed; a_j(y) is set to 0 there.
    """
    b = len(thresholds) - 1
    out = []
    for j in range(b):
        dj, dj1 = thresholds[j], thresholds[j + 1]
        row = []
        for y in range(len(p)):
            if q[y] == 0:
                row.append(F(0))
            else:
                r = p[y] / q[y]
                row.append(min(F(1), max(r - dj1, F(0)) / (dj - dj1)))
        out.append(tuple(row))
    return out


def quotaaccept(p, q, b):
    """Full exact QuotaAccept solution.

    Returns dict with x (fallback probability), beta = 1 - x,
    thresholds D_1..D_{b+1}, accept probs a_j(y), reach probs
    c_j = D_j - D_{j+1}, allocation m_j(y), fallback distribution.
    """
    p, q = check_dist(p, "p"), check_dist(q, "q")
    x, thresholds = quotaaccept_thresholds(p, q, b)
    a = quotaaccept_accept_probs(p, q, thresholds)
    c = [thresholds[j] - thresholds[j + 1] for j in range(b)]
    m = []
    for j in range(b):
        m.append(tuple(
            min(p[y], thresholds[j] * q[y])
            - min(p[y], thresholds[j + 1] * q[y])
            for y in range(len(p))))
    if x > 0:
        fallback = tuple(max(p[y] - thresholds[0] * q[y], F(0)) / x
                         for y in range(len(p)))
    else:
        fallback = tuple(F(0) for _ in p)
    return {
        "x": x, "beta": 1 - x, "thresholds": thresholds,
        "accept": a, "reach": c, "alloc": m, "fallback": fallback,
        "psi_D1": psi(p, q, thresholds[0]),
    }


# ----------------------------------------------------------------------
# exact output distribution of a history-free sequential verifier
# ----------------------------------------------------------------------

def output_distribution(p, q, accept, fallback):
    """Enumerate all candidate tuples exactly.

    accept[j][y]: probability of accepting candidate j given it is
    reached and equals y (history-free).  fallback: distribution
    sampled when all b candidates are rejected.
    Returns (output law, beta, alloc) with alloc[y] = P(accept y).
    """
    b = len(accept)
    v = len(p)
    out = [F(0)] * v
    alloc = [F(0)] * v
    beta = F(0)
    for tup in product(range(v), repeat=b):
        prob = F(1)
        for y in tup:
            prob *= q[y]
        if prob == 0:
            continue
        reach = F(1)
        for j, y in enumerate(tup):
            acc = reach * accept[j][y]
            out[y] += prob * acc
            alloc[y] += prob * acc
            beta += prob * acc
            reach *= (1 - accept[j][y])
        for y in range(v):
            out[y] += prob * reach * fallback[y]
    return tuple(out), beta, tuple(alloc)


# ----------------------------------------------------------------------
# SpecInfer = recursive rejection sampling (RRS), exact
# ----------------------------------------------------------------------

def rrs(p, q, b):
    """Recursive rejection sampling (SpecInfer's rule), exact.

    p^(1) = p; accept X_j = y w.p. min(1, p^(j)(y)/q(y)); after a
    rejection p^(j+1) = [p^(j) - q]_+ / t_j.  History-free given j
    because the update does not depend on the rejected token.
    Returns dict(beta, accept, fallback, reach, alloc, residuals).
    """
    p, q = check_dist(p, "p"), check_dist(q, "q")
    v = len(p)
    accept = []
    residuals = []
    cur = list(p)
    reach = F(1)
    reaches = []
    alloc = [F(0)] * v
    beta = F(0)
    for j in range(b):
        residuals.append(tuple(cur))
        reaches.append(reach)
        row = tuple(min(F(1), cur[y] / q[y]) if q[y] > 0 else F(0)
                    for y in range(v))
        accept.append(row)
        # unconditional allocation at position j
        for y in range(v):
            alloc[y] += reach * q[y] * row[y]
        beta += reach * sum(q[y] * row[y] for y in range(v))
        # rejection probability and residual update
        rej_mass = [max(cur[y] - q[y], F(0)) for y in range(v)]
        t = sum(rej_mass)
        reach = reach * t
        if t == 0:
            cur = [F(0)] * v
        else:
            cur = [rej_mass[y] / t for y in range(v)]
    fallback = tuple(cur)
    return {"beta": beta, "accept": accept, "fallback": fallback,
            "reach": reaches, "alloc": tuple(alloc),
            "residuals": residuals, "x": reach}


# ----------------------------------------------------------------------
# equal-quota split baseline, exact
# ----------------------------------------------------------------------

def equal_split(p, q, b):
    """Each check may spend at most p(y)/b of token y's quota:
    a_j(y) = min(1, p(y)/(b q(y))) for all j.  Exact because the
    total allocation for y is at most p(y); fallback fills the rest.
    """
    p, q = check_dist(p, "p"), check_dist(q, "q")
    v = len(p)
    row = tuple(min(F(1), p[y] / (b * q[y])) if q[y] > 0 else F(0)
                for y in range(v))
    accept = [row] * b
    # allocation by enumeration-free recursion on reach probability
    reach = F(1)
    alloc = [F(0)] * v
    beta = F(0)
    for j in range(b):
        for y in range(v):
            alloc[y] += reach * q[y] * row[y]
        beta += reach * sum(q[y] * row[y] for y in range(v))
        reach *= (1 - sum(q[y] * row[y] for y in range(v)))
    x = reach
    if x > 0:
        fallback = tuple((p[y] - alloc[y]) / x for y in range(v))
    else:
        fallback = tuple(F(0) for _ in range(v))
    return {"beta": beta, "accept": accept, "fallback": fallback,
            "alloc": tuple(alloc), "x": x}


# ----------------------------------------------------------------------
# joint (non-sequential) optimum, exact closed form from the paper
# ----------------------------------------------------------------------

def joint_optimum(p, q, b):
    """beta_optimal = 1 + min_{H subseteq V} [p(H) - q(H)^b]."""
    p, q = check_dist(p, "p"), check_dist(q, "q")
    v = len(p)
    best = None
    best_h = None
    for mask in range(1 << v):
        ph = sum(p[y] for y in range(v) if mask >> y & 1)
        qh = sum(q[y] for y in range(v) if mask >> y & 1)
        val = ph - qh ** b
        if best is None or val < best:
            best, best_h = val, mask
    return 1 + best, tuple(y for y in range(v) if best_h >> y & 1)


# ----------------------------------------------------------------------
# exact LP oracle over all history-dependent sequential verifiers
# ----------------------------------------------------------------------

def _simplex_max(c, A, rhs):
    """Maximise c.x subject to A x <= rhs, x >= 0.  Exact Fraction
    two-phase tableau simplex with Bland's rule.  Assumes rhs >= 0
    is NOT required (phase I handles it).  Returns (value, x)."""
    n = len(c)
    m = len(A)
    # tableau with slack + artificial variables; Bland throughout.
    # Variables: x_0..x_{n-1}, s_0..s_{m-1}, a_0..a_{m-1}
    N = n + 2 * m
    # rows: for each constraint, coefficients + rhs; basis index
    rows = []
    basis = []
    for i in range(m):
        row = [F(0)] * (N + 1)
        for j in range(n):
            row[j] = A[i][j]
        row[n + i] = F(1)
        row[n + m + i] = F(1) if rhs[i] >= 0 else F(-1)
        if rhs[i] < 0:
            for j in range(N):
                row[j] = -row[j]
            row[N] = -rhs[i]
            row[n + m + i] = F(1)
        else:
            row[N] = rhs[i]
        rows.append(row)
        basis.append(n + m + i)

    def pivot(rows, basis, obj):
        # obj: length N+1, maximise obj . vars + obj[N]; Bland rules
        while True:
            enter = None
            for j in range(N):
                if obj[j] > 0 and j not in basis:
                    enter = j
                    break
            if enter is None:
                return obj[N]
            leave = None
            best_ratio = None
            for i in range(m):
                if rows[i][enter] > 0:
                    ratio = rows[i][N] / rows[i][enter]
                    if (best_ratio is None or ratio < best_ratio
                            or (ratio == best_ratio and basis[i] < basis[leave])):
                        best_ratio, leave = ratio, i
            if leave is None:
                raise ValueError("LP unbounded")
            piv = rows[leave][enter]
            rows[leave] = [v / piv for v in rows[leave]]
            for i in range(m):
                if i != leave and rows[i][enter] != 0:
                    factor = rows[i][enter]
                    rows[i] = [rows[i][k] - factor * rows[leave][k]
                               for k in range(N + 1)]
            if obj[enter] != 0:
                factor = obj[enter]
                for k in range(N):
                    obj[k] -= factor * rows[leave][k]
                obj[N] += factor * rows[leave][N]
            basis[leave] = enter

    # phase I: maximise -sum artificials
    obj = [F(0)] * (N + 1)
    for i in range(m):
        obj[n + m + i] = F(-1)
    # express in nonbasic variables: substitute basic artificials
    for i in range(m):
        if obj[basis[i]] != 0:
            factor = obj[basis[i]]
            for k in range(N):
                obj[k] -= factor * rows[i][k]
            obj[N] += factor * rows[i][N]
            obj[basis[i]] = F(0)
    val = pivot(rows, basis, obj)
    if val != 0:
        raise ValueError("LP infeasible")
    # drive artificials out of the basis / drop redundant rows
    for i in range(m):
        if basis[i] >= n + m:
            for j in range(n + m):
                if rows[i][j] != 0 and j not in basis:
                    piv = rows[i][j]
                    rows[i] = [v / piv for v in rows[i]]
                    for i2 in range(m):
                        if i2 != i and rows[i2][j] != 0:
                            factor = rows[i2][j]
                            rows[i2] = [rows[i2][k] - factor * rows[i][k]
                                        for k in range(N + 1)]
                    basis[i] = j
                    break
    # phase II: original objective; forbid artificials re-entering by
    # giving them a huge negative coefficient is unsafe exactly, so
    # instead zero their columns in objective and rely on Bland with
    # coefficient forced <= 0 via masking in pivot: simplest is to
    # set obj[artificial] very negative using a symbolic bound:
    # coefficients are bounded, use -(sum |c| + 1) * (something)?  Not
    # rigorous in general; instead delete artificial columns.
    keep = list(range(n + m))
    rows2 = [[row[j] for j in keep] + [row[N]] for row in rows]
    basis2 = [keep.index(bv) if bv < n + m else None for bv in basis]
    # rows whose basis was artificial are redundant (all-zero in keep)
    rows2 = [r for r, bv in zip(rows2, basis2) if bv is not None]
    basis2 = [bv for bv in basis2 if bv is not None]
    m2 = len(rows2)
    N2 = n + m
    obj2 = [F(0)] * (N2 + 1)
    for j in range(n):
        obj2[j] = c[j]
    for i in range(m2):
        if obj2[basis2[i]] != 0:
            factor = obj2[basis2[i]]
            for k in range(N2):
                obj2[k] -= factor * rows2[i][k]
            obj2[N2] += factor * rows2[i][N2]
            obj2[basis2[i]] = F(0)

    # pivot with reduced dimensions (closure over m2, N2)
    def pivot2(rows, basis, obj):
        while True:
            enter = None
            for j in range(N2):
                if obj[j] > 0 and j not in basis:
                    enter = j
                    break
            if enter is None:
                return obj[N2]
            leave = None
            best_ratio = None
            for i in range(m2):
                if rows[i][enter] > 0:
                    ratio = rows[i][N2] / rows[i][enter]
                    if (best_ratio is None or ratio < best_ratio
                            or (ratio == best_ratio and basis[i] < basis[leave])):
                        best_ratio, leave = ratio, i
            if leave is None:
                raise ValueError("LP unbounded")
            piv = rows[leave][enter]
            rows[leave] = [v / piv for v in rows[leave]]
            for i in range(m2):
                if i != leave and rows[i][enter] != 0:
                    factor = rows[i][enter]
                    rows[i] = [rows[i][k] - factor * rows[leave][k]
                               for k in range(N2 + 1)]
            if obj[enter] != 0:
                factor = obj[enter]
                for k in range(N2):
                    obj[k] -= factor * rows[leave][k]
                obj[N2] += factor * rows[leave][N2]
            basis[leave] = enter

    value = pivot2(rows2, basis2, obj2)
    x = [F(0)] * n
    for i in range(m2):
        if basis2[i] < n:
            x[basis2[i]] = rows2[i][N2]
    return value, x


def lp_oracle(p, q, b, q_per_position=None):
    """Exact optimum over ALL history-dependent sequential verifiers.

    Variables alpha[h, y]: acceptance probability when the rejection
    history is h (tuple of previously rejected candidate tokens,
    len(h) < b) and the current candidate is y.  The probability of
    reaching (h, y) and accepting is

        P(h) * prod_{i} (1 - alpha[h_{<i}, h_i]) * q_j(y) * alpha[h,y]

    which is nonlinear in alpha.  Linearise with flow variables
    f[h] = probability of reaching history h (all rejected so far):
    f[()] = 1, f[h + (y,)] = f[h] q(y) (1 - alpha[h,y]).  Introduce
    g[h,y] = f[h] alpha[h,y] (joint reach-and-accept-rate); then
    f[h+(y,)] = q(y) (f[h] - g[h,y]), 0 <= g[h,y] <= f[h], and the
    allocation for token z is sum_h q(z) g[h,z] <= p(z).  Maximise
    total acceptance sum_{h,y} q(y) g[h,y].  This is an LP in
    (f, g); every sequential verifier maps to a feasible point and
    vice versa (alpha = g/f when f > 0).

    q_per_position optionally gives a different draft distribution
    per position (extension beyond the paper); default iid q.
    Returns (beta_opt, solution dict).
    """
    p = check_dist(p, "p")
    v = len(p)
    if q_per_position is None:
        qs = [check_dist(q, "q")] * b
    else:
        qs = [check_dist(qq, "q_j") for qq in q_per_position]
        assert len(qs) == b
    histories = []
    for length in range(b):
        histories.extend(product(range(v), repeat=length))
    # variable index: f for nonempty histories (f[()] = 1 constant),
    # g for every (h, y)
    f_index = {}
    g_index = {}
    idx = 0
    for h in histories:
        if h:
            f_index[h] = idx
            idx += 1
    for h in histories:
        for y in range(v):
            g_index[(h, y)] = idx
            idx += 1
    n = idx
    c = [F(0)] * n
    for h in histories:
        j = len(h)
        for y in range(v):
            c[g_index[(h, y)]] = qs[j][y]
    A, rhs = [], []

    def f_expr(h):
        """(coeff dict, constant) for f[h]."""
        if not h:
            return {}, F(1)
        return {f_index[h]: F(1)}, F(0)

    # flow equalities as two inequalities:
    # f[h+(y,)] - q_j(y) f[h] + q_j(y) g[h,y] = 0  (j = len(h))
    for h in histories:
        j = len(h)
        if j + 1 >= b and False:
            pass
        for y in range(v):
            if j + 1 < b:
                coeffs = {f_index[h + (y,)]: F(1),
                          g_index[(h, y)]: qs[j][y]}
                fc, const = f_expr(h)
                for k, val in fc.items():
                    coeffs[k] = coeffs.get(k, F(0)) - qs[j][y] * val
                row = [coeffs.get(k, F(0)) for k in range(n)]
                A.append(row)
                rhs.append(qs[j][y] * const)
                A.append([-v_ for v_ in row])
                rhs.append(-qs[j][y] * const)
    # 0 <= g[h,y] <= f[h]
    for h in histories:
        for y in range(v):
            coeffs = {g_index[(h, y)]: F(1)}
            fc, const = f_expr(h)
            for k, val in fc.items():
                coeffs[k] = coeffs.get(k, F(0)) - val
            A.append([coeffs.get(k, F(0)) for k in range(n)])
            rhs.append(const)
    # allocation cap: sum_h q_{len(h)}(z) g[h,z] <= p(z)
    for z in range(v):
        row = [F(0)] * n
        for h in histories:
            row[g_index[(h, z)]] = qs[len(h)][z]
        A.append(row)
        rhs.append(p[z])
    value, x = _simplex_max(c, A, rhs)
    sol = {"f": {h: (F(1) if not h else x[f_index[h]]) for h in histories},
           "g": {(h, y): x[g_index[(h, y)]] for h in histories
                 for y in range(v)}}
    return value, sol


# ----------------------------------------------------------------------
# approximate-x variant from the paper (bisection), exact check
# ----------------------------------------------------------------------

def quotaaccept_approx(p, q, b, x_tilde):
    """Paper's exactness-preserving approximation: given x_tilde with
    Gamma(x_tilde) >= 0, use thresholds D_j(x_tilde) and fallback
    [eta p(y) + [p(y) - D_1 q(y)]_+] / x_tilde, eta = Gamma(x_tilde).
    Returns dict(beta, accept, fallback, eta, thresholds).  Exact
    rational arithmetic for rational x_tilde.
    """
    p, q = check_dist(p, "p"), check_dist(q, "q")
    # thresholds at x_tilde by backward recursion with phi^{-1}
    thresholds = [None] * (b + 1)
    thresholds[b] = F(0)
    for j in range(b - 1, -1, -1):
        thresholds[j] = phi_inverse_value(p, q, x_tilde + thresholds[j + 1])
    d2 = thresholds[1] if b >= 2 else F(0)
    eta = thresholds[0] - d2 - 1
    accept = quotaaccept_accept_probs(p, q, thresholds)
    if x_tilde > 0:
        fallback = tuple(
            (eta * p[y] + max(p[y] - thresholds[0] * q[y], F(0))) / x_tilde
            for y in range(len(p)))
    else:
        fallback = tuple(F(0) for _ in p)
    # beta by enumeration
    _, beta, _ = output_distribution(p, q, accept, fallback)
    return {"beta": beta, "accept": accept, "fallback": fallback,
            "eta": eta, "thresholds": thresholds}


def gamma_value(p, q, b, x):
    """Gamma(x) = D_1(x) - D_2(x) - 1 evaluated exactly at rational x."""
    thresholds = [None] * (b + 1)
    thresholds[b] = F(0)
    for j in range(b - 1, -1, -1):
        thresholds[j] = phi_inverse_value(p, q, x + thresholds[j + 1])
    d2 = thresholds[1] if b >= 2 else F(0)
    return thresholds[0] - d2 - 1, thresholds


# ----------------------------------------------------------------------
# scenario generators (deterministic, rational)
# ----------------------------------------------------------------------

def dist_from_weights(weights):
    total = sum(weights)
    return tuple(F(w, total) for w in weights)


def random_dist(rng, v, max_w=20):
    return dist_from_weights([rng.randint(1, max_w) for _ in range(v)])


def suffix_alloc(alloc_by_position, j):
    """sum_{i>=j} m_i(y) for 0-based j."""
    v = len(alloc_by_position[0])
    return tuple(sum(alloc_by_position[i][y]
                     for i in range(j, len(alloc_by_position)))
                 for y in range(v))
