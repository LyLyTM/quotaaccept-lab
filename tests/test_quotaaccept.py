import random
import unittest
from fractions import Fraction as F

from quotaaccept_lab.core import (
    check_dist, dist_from_weights, equal_split, gamma_value,
    joint_optimum, lp_oracle, output_distribution, phi, phi_inverse_value,
    psi, quotaaccept, quotaaccept_approx, random_dist, ratios, rrs,
    suffix_alloc, tv,
)

P = (F(1, 2), F(1, 3), F(1, 6))
Q = (F(1, 6), F(1, 3), F(1, 2))


class TestPhi(unittest.TestCase):
    def test_phi_psi_identity(self):
        for d in [F(0), F(1, 3), F(1), F(7, 4), F(5)]:
            self.assertEqual(psi(P, Q, d), d - phi(P, Q, d)
                             + sum(P[y] for y in range(3) if Q[y] == 0))

    def test_phi_inverse_roundtrip(self):
        rng = random.Random(1)
        for _ in range(50):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            for t in [F(1, 100), F(1, 10), F(1, 2), F(2), F(7)]:
                d = phi_inverse_value(p, q, t)
                self.assertEqual(phi(p, q, d), t)

    def test_phi_inverse_zero_is_min_ratio(self):
        self.assertEqual(phi_inverse_value(P, Q, F(0)), min(ratios(P, Q)))


class TestQuotaAcceptExact(unittest.TestCase):
    def test_b1_is_standard_speculative_sampling(self):
        qa = quotaaccept(P, Q, 1)
        self.assertEqual(qa["thresholds"], [F(1), F(0)])
        self.assertEqual(qa["x"], tv(P, Q))
        self.assertEqual(qa["beta"], psi(P, Q, F(1)))
        for y in range(3):
            self.assertEqual(qa["accept"][0][y], min(F(1), P[y] / Q[y]))

    def test_example_exact_values(self):
        expected = {1: F(2, 3), 2: F(19, 24), 3: F(43, 48),
                    4: F(283, 288), 5: F(1), 6: F(1)}
        for b, beta in expected.items():
            self.assertEqual(quotaaccept(P, Q, b)["beta"], beta)

    def test_thresholds_strictly_decreasing_and_gamma_root(self):
        rng = random.Random(2)
        for _ in range(30):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            for b in (2, 3, 4):
                qa = quotaaccept(p, q, b)
                th = qa["thresholds"]
                self.assertTrue(all(th[j] > th[j + 1] for j in range(b)))
                self.assertEqual(th[0] - th[1], 1)  # c_1 = 1
                g, _ = gamma_value(p, q, b, qa["x"])
                self.assertEqual(g, 0)

    def test_exactness_by_enumeration(self):
        rng = random.Random(3)
        for _ in range(30):
            v = rng.choice([3, 4])
            p, q = random_dist(rng, v), random_dist(rng, v)
            b = rng.choice([1, 2, 3, 4])
            qa = quotaaccept(p, q, b)
            out, beta, alloc = output_distribution(
                p, q, qa["accept"], qa["fallback"])
            self.assertEqual(out, p)
            self.assertEqual(beta, qa["beta"])
            for y in range(v):
                self.assertLessEqual(alloc[y], p[y])

    def test_beta_equals_psi_D1(self):
        rng = random.Random(4)
        for _ in range(30):
            p, q = random_dist(rng, 5), random_dist(rng, 5)
            qa = quotaaccept(p, q, 4)
            self.assertEqual(qa["beta"], psi(p, q, qa["thresholds"][0]))

    def test_suffix_equality(self):
        # Eq. (4) of the paper holds with equality for every suffix.
        rng = random.Random(5)
        for _ in range(30):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            qa = quotaaccept(p, q, 4)
            for j in range(4):
                self.assertEqual(
                    suffix_alloc(qa["alloc"], j),
                    tuple(min(p[y], qa["thresholds"][j] * q[y])
                          for y in range(4)))

    def test_reach_probs_and_expected_checks(self):
        qa = quotaaccept(P, Q, 4)
        self.assertEqual(qa["reach"][0], 1)
        self.assertEqual(sum(qa["reach"]), qa["thresholds"][0])

    def test_p_equals_q_accepts_always(self):
        for b in range(1, 5):
            self.assertEqual(quotaaccept(P, P, b)["beta"], 1)

    def test_zero_draft_support_caps_beta(self):
        p = (F(1, 2), F(1, 4), F(1, 4))
        q = (F(1, 2), F(1, 2), F(0))
        for b in (1, 2, 4, 8):
            self.assertEqual(quotaaccept(p, q, b)["beta"], F(3, 4))

    def test_beta_monotone_in_b(self):
        rng = random.Random(6)
        for _ in range(20):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            betas = [quotaaccept(p, q, b)["beta"] for b in range(1, 8)]
            self.assertTrue(all(betas[i] <= betas[i + 1]
                                for i in range(len(betas) - 1)))


class TestOptimalityOracle(unittest.TestCase):
    def test_lp_oracle_equals_quotaaccept_v3_b3(self):
        rng = random.Random(7)
        for _ in range(12):
            p, q = random_dist(rng, 3), random_dist(rng, 3)
            val, _ = lp_oracle(p, q, 3)
            self.assertEqual(val, quotaaccept(p, q, 3)["beta"])

    def test_lp_oracle_equals_quotaaccept_v4_b2(self):
        rng = random.Random(8)
        for _ in range(8):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            val, _ = lp_oracle(p, q, 2)
            self.assertEqual(val, quotaaccept(p, q, 2)["beta"])

    def test_lp_oracle_b1(self):
        val, _ = lp_oracle(P, Q, 1)
        self.assertEqual(val, F(2, 3))


class TestBaselines(unittest.TestCase):
    def test_rrs_exact_and_below_quotaaccept(self):
        rng = random.Random(9)
        strict = 0
        for _ in range(30):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            rr = rrs(p, q, 3)
            out, beta, _ = output_distribution(p, q, rr["accept"],
                                               rr["fallback"])
            self.assertEqual(out, p)
            self.assertEqual(beta, rr["beta"])
            qa = quotaaccept(p, q, 3)["beta"]
            self.assertLessEqual(rr["beta"], qa)
            strict += rr["beta"] < qa
        self.assertGreater(strict, 20)

    def test_equal_split_exact_and_below(self):
        rng = random.Random(10)
        for _ in range(20):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            es = equal_split(p, q, 3)
            out, beta, _ = output_distribution(p, q, es["accept"],
                                               es["fallback"])
            self.assertEqual(out, p)
            self.assertLessEqual(es["beta"], quotaaccept(p, q, 3)["beta"])

    def test_joint_optimum_bounds_quotaaccept(self):
        rng = random.Random(11)
        for _ in range(50):
            p, q = random_dist(rng, 4), random_dist(rng, 4)
            jo, _ = joint_optimum(p, q, 3)
            self.assertGreaterEqual(jo, quotaaccept(p, q, 3)["beta"])

    def test_joint_b1_equals_single(self):
        jo, _ = joint_optimum(P, Q, 1)
        self.assertEqual(jo, psi(P, Q, F(1)))

    def test_example_gaps(self):
        qa = quotaaccept(P, Q, 2)["beta"]
        rr = rrs(P, Q, 2)["beta"]
        jo, _ = joint_optimum(P, Q, 2)
        self.assertEqual((qa, rr, jo), (F(19, 24), F(13, 18), F(29, 36)))
        self.assertLess(rr, qa)
        self.assertLess(qa, jo)


class TestApproxVariant(unittest.TestCase):
    def test_approx_stays_exact_and_loss_bounded(self):
        qa = quotaaccept(P, Q, 3)
        for eps in [F(1, 10), F(1, 100), F(1, 1000)]:
            ap = quotaaccept_approx(P, Q, 3, qa["x"] + eps)
            self.assertGreaterEqual(ap["eta"], 0)
            out, beta, _ = output_distribution(P, Q, ap["accept"],
                                               ap["fallback"])
            self.assertEqual(out, P)
            self.assertLessEqual(qa["beta"] - beta, eps)
            self.assertGreaterEqual(beta, 0)

    def test_gamma_signs(self):
        self.assertLessEqual(gamma_value(P, Q, 3, F(0))[0], 0)
        self.assertGreaterEqual(gamma_value(P, Q, 3, F(1))[0], 0)


class TestValidation(unittest.TestCase):
    def test_bad_dist_rejected(self):
        with self.assertRaises(ValueError):
            check_dist((F(1, 2), F(1, 3)))

    def test_weights(self):
        self.assertEqual(dist_from_weights([1, 1, 2]),
                         (F(1, 4), F(1, 4), F(1, 2)))


if __name__ == "__main__":
    unittest.main()
