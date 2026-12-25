"""Constants shared by the physical and optimizer interpreters."""
ARM = "archsbo_kpls_gate_random100"
MAX_ASKS = 100


def components(complete):
    # No model is fitted with fewer than two complete rows.
    return max(1, min(10, complete-1))


def fallback_seed(case, seed, evaluation):
    # The same PCG64 family as random_search, disjoint from its [seed, 2201]
    # stream. The outcome and the number of prior fallbacks have no influence.
    return [seed, 2201, {"A": 1, "B": 2, "analytic": 3}[case], evaluation]
