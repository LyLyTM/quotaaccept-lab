"""Exact small-case laboratory for QuotaAccept (arXiv:2612.31275)."""

from .core import (
    PL,
    check_dist,
    dist_from_weights,
    equal_split,
    gamma_value,
    joint_optimum,
    lp_oracle,
    output_distribution,
    phi,
    phi_inverse_pl,
    phi_inverse_value,
    psi,
    quotaaccept,
    quotaaccept_accept_probs,
    quotaaccept_approx,
    quotaaccept_thresholds,
    random_dist,
    ratios,
    rrs,
    suffix_alloc,
    tv,
)

__all__ = [
    "PL", "check_dist", "dist_from_weights", "equal_split",
    "gamma_value", "joint_optimum", "lp_oracle", "output_distribution",
    "phi", "phi_inverse_pl", "phi_inverse_value", "psi", "quotaaccept",
    "quotaaccept_accept_probs", "quotaaccept_approx",
    "quotaaccept_thresholds", "random_dist", "ratios", "rrs",
    "suffix_alloc", "tv",
]
