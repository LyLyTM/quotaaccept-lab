"""15 exact benchmark tables for quotaaccept-lab.

All probabilities are exact Fractions; decimals printed alongside are
for reading only.  Run: python3 benchmarks/bench_quotaaccept.py
"""
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as F
from itertools import product

from quotaaccept_lab.core import (
    equal_split, gamma_value, joint_optimum, lp_oracle,
    output_distribution, quotaaccept, quotaaccept_approx, random_dist,
    ratios, rrs, suffix_alloc,
)

P = (F(1, 2), F(1, 3), F(1, 6))
Q = (F(1, 6), F(1, 3), F(1, 2))


def dec(x):
    return f"{float(x):.4f}"


def table(n, title):
    print(f"\n== Bang {n}: {title} ==")


def main():
    t0 = time.time()

    table(1, "Vi du chuan p=(1/2,1/3,1/6) q=(1/6,1/3,1/2), beta theo b")
    print("b  QA(beta)        RRS      joint    equal-split  x_QA")
    for b in range(1, 9):
        qa, rr, es = quotaaccept(P, Q, b), rrs(P, Q, b), equal_split(P, Q, b)
        jo, _ = joint_optimum(P, Q, b)
        print(b, f"{str(qa['beta']):>10} {dec(qa['beta'])}",
              dec(rr["beta"]), dec(jo), dec(es["beta"]), qa["x"])

    table(2, "Nguong D_j va xac suat chap nhan a_j(y) (vi du chuan, b=4)")
    qa = quotaaccept(P, Q, 4)
    print("r(y) =", [str(r) for r in ratios(P, Q)])
    print("D    =", [str(d) for d in qa["thresholds"]])
    for j, row in enumerate(qa["accept"]):
        print(f"a_{j+1}  =", [str(a) for a in row],
              " reach c =", qa["reach"][j])
    print("fallback =", [str(v) for v in qa["fallback"]])
    print("E[#checks] = D_1 =", qa["thresholds"][0])

    table(3, "Exactness: luat dau ra = p tuyet doi (liet ke moi bo candidate)")
    rng = random.Random(100)
    bad = 0
    trials = 0
    for _ in range(60):
        v = rng.choice([3, 4, 5])
        p, q = random_dist(rng, v), random_dist(rng, v)
        b = rng.choice([1, 2, 3, 4])
        for sol in (quotaaccept(p, q, b), rrs(p, q, b), equal_split(p, q, b)):
            out, _, _ = output_distribution(p, q, sol["accept"],
                                            sol["fallback"])
            trials += 1
            bad += out != p
    print(f"{trials} verifier (QA/RRS/equal-split), sai exactness: {bad}")

    table(4, "Oracle LP lich su (moi sequential verifier) vs QuotaAccept")
    rng = random.Random(7)
    for v, b, n in [(3, 2, 15), (3, 3, 15), (4, 2, 10), (4, 3, 5)]:
        same = 0
        for _ in range(n):
            p, q = random_dist(rng, v), random_dist(rng, v)
            val, _ = lp_oracle(p, q, b)
            same += val == quotaaccept(p, q, b)["beta"]
        print(f"V={v} b={b}: LP optimum == beta_QA trong {same}/{n} ca")

    table(5, "Dang thuc suffix (4): sum_{i>=j} m_i(y) = min(p(y), D_j q(y))")
    rng = random.Random(5)
    ok = tot = 0
    for _ in range(100):
        p, q = random_dist(rng, 4), random_dist(rng, 4)
        qa = quotaaccept(p, q, 4)
        for j in range(4):
            tot += 1
            ok += suffix_alloc(qa["alloc"], j) == tuple(
                min(p[y], qa["thresholds"][j] * q[y]) for y in range(4))
    print(f"dang thuc dung {ok}/{tot} suffix")

    table(6, "Tang tuong doi QA/RRS va khe joint-QA (ngau nhien, 200 ca/o)")
    rng = random.Random(42)
    print("V  b  gain TB  gain trung vi  gain max  khe joint-QA TB  khe max  joint>QA")
    for v, b in [(3, 2), (3, 4), (5, 4), (8, 4), (5, 8)]:
        gains, gaps, strict = [], [], 0
        for _ in range(200):
            p, q = random_dist(rng, v), random_dist(rng, v)
            qa = quotaaccept(p, q, b)["beta"]
            rr = rrs(p, q, b)["beta"]
            jo, _ = joint_optimum(p, q, b)
            gains.append(float(qa / rr - 1))
            gaps.append(float(jo - qa))
            strict += jo > qa
        print(v, b, f"{statistics.mean(gains):.3f}",
              f"{statistics.median(gains):.3f}", f"{max(gains):.3f}",
              f"{statistics.mean(gaps):.4f}", f"{max(gaps):.4f}",
              f"{strict}/200")

    table(7, "Luoi doi khang V=3 (buoc 1/10): khe lon nhat QA-RRS, joint-QA")
    vals = [F(i, 10) for i in range(11)]
    dists = [(a, bb, 1 - a - bb) for a in vals for bb in vals if a + bb <= 1]
    best = (F(0), None)
    bestj = (F(0), None)
    for p in dists:
        for q in dists:
            if any(v == 0 for v in q):
                continue
            for b in (2, 3):
                qa = quotaaccept(p, q, b)["beta"]
                rr = rrs(p, q, b)["beta"]
                jo, _ = joint_optimum(p, q, b)
                if qa - rr > best[0]:
                    best = (qa - rr, (p, q, b, qa, rr))
                if jo - qa > bestj[0]:
                    bestj = (jo - qa, (p, q, b, jo, qa))
    print("max QA-RRS  =", best[0], dec(best[0]), "tai p,q,b,QA,RRS =", best[1])
    print("max joint-QA=", bestj[0], dec(bestj[0]),
          "tai p,q,b,joint,QA =", bestj[1])

    table(8, "beta theo b: cham 1 khi nao? (x_QA = 0)")
    rng = random.Random(21)
    first_one = []
    for _ in range(100):
        p, q = random_dist(rng, 4), random_dist(rng, 4)
        for b in range(1, 21):
            if quotaaccept(p, q, b)["x"] == 0:
                first_one.append(b)
                break
    from collections import Counter
    print("phan bo b nho nhat de beta=1 (V=4, 100 ca):",
          dict(sorted(Counter(first_one).items())),
          "chua cham 1 o b=20:", 100 - len(first_one))

    table(9, "q(y)=0 ma p(y)>0: tran beta = 1 - sum_{q=0} p")
    p = (F(1, 2), F(1, 4), F(1, 4))
    q = (F(1, 2), F(1, 2), F(0))
    for b in (1, 2, 4, 8, 16):
        qa = quotaaccept(p, q, b)
        jo, _ = joint_optimum(p, q, b)
        print(f"b={b:>2} beta_QA={qa['beta']} joint={jo} tran=3/4")

    table(10, "Bien the xap xi x_tilde = x_QA + eps: van exact, mat beta <= eps")
    qa = quotaaccept(P, Q, 3)
    for eps in [F(1, 10), F(1, 100), F(1, 1000), F(1, 10 ** 6)]:
        ap = quotaaccept_approx(P, Q, 3, qa["x"] + eps)
        out, beta, _ = output_distribution(P, Q, ap["accept"],
                                           ap["fallback"])
        print(f"eps={eps} eta={ap['eta']} mat beta={qa['beta']-beta} "
              f"({dec(qa['beta']-beta)}) exact={out == P}")

    table(11, "Gamma(x): don dieu tang, nghiem duy nhat (vi du chuan b=3)")
    qa = quotaaccept(P, Q, 3)
    for x in [F(0), F(1, 20), qa["x"], F(1, 5), F(1, 2), F(1)]:
        g, _ = gamma_value(P, Q, 3, x)
        print(f"x={x} Gamma(x)={g} ({dec(g)})")

    table(12, "Mo rong ngoai bai: q khac nhau theo vi tri (oracle LP)")
    rng = random.Random(3)
    print("LP optimum (q_j rieng) vs QA thiet ke cho q_1 ap dung nguyen:")
    for trial in range(6):
        p = random_dist(rng, 3)
        qs = [random_dist(rng, 3) for _ in range(3)]
        val, _ = lp_oracle(p, None, 3, q_per_position=qs)
        qa = quotaaccept(p, qs[0], 3)
        alloc = [F(0)] * 3
        beta = F(0)
        for tup in product(range(3), repeat=3):
            prob = qs[0][tup[0]] * qs[1][tup[1]] * qs[2][tup[2]]
            reach = F(1)
            for j, y in enumerate(tup):
                alloc[y] += prob * reach * qa["accept"][j][y]
                beta += prob * reach * qa["accept"][j][y]
                reach *= 1 - qa["accept"][j][y]
        viol = max(alloc[y] - p[y] for y in range(3))
        print(f"ca {trial}: LP={dec(val)} beta_QA(q1)={dec(beta)} "
              f"vi pham tran quota max={dec(viol)}")

    table(13, "Nhiet do: p,q tu trong so w^(1/T) (float, minh hoa)")
    import math
    wp = [8.0, 4.0, 2.0, 1.0]
    wq = [1.0, 2.0, 4.0, 8.0]
    for temp in (0.5, 0.7, 1.0, 1.5, 2.0):
        def mk(w):
            z = [x ** (1.0 / temp) for x in w]
            s = sum(z)
            return tuple(F(v / s).limit_denominator(10 ** 6) for v in z)
        # renormalise exactly after rounding
        def fix(d):
            d = list(d)
            d[0] += 1 - sum(d)
            return tuple(d)
        p, q = fix(mk(wp)), fix(mk(wq))
        qa = quotaaccept(p, q, 4)["beta"]
        rr = rrs(p, q, 4)["beta"]
        print(f"T={temp} beta_QA={dec(qa)} beta_RRS={dec(rr)} "
              f"gain={float(qa/rr-1):.3f}")

    table(14, "Do nhay: nhieu p mot luong delta (TV) thi beta doi bao nhieu")
    base = quotaaccept(P, Q, 3)["beta"]
    for d in [F(1, 100), F(1, 50), F(1, 20), F(1, 10)]:
        p2 = (P[0] + d, P[1], P[2] - d)
        p3 = (P[0] - d, P[1], P[2] + d)
        print(f"delta={d} beta(p+d e0-d e2)-beta={quotaaccept(p2,Q,3)['beta']-base}"
              f" beta(p-d e0+d e2)-beta={quotaaccept(p3,Q,3)['beta']-base}")

    table(15, "Chi phi kiem tra ky vong D_1 va phan bo fallback theo b")
    for b in range(1, 9):
        qa = quotaaccept(P, Q, b)
        supp = sum(1 for v in qa["fallback"] if v > 0)
        print(f"b={b} D_1=E[checks]={qa['thresholds'][0]} "
              f"({dec(qa['thresholds'][0])}) x={qa['x']} "
              f"|supp fallback|={supp}")

    print(f"\nTong thoi gian: {time.time()-t0:.1f} giay")


if __name__ == "__main__":
    main()
