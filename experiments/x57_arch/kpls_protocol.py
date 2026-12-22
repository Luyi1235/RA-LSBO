"""Constants shared by the physical and optimizer interpreters."""
ARM = "archsbo_kpls_native_gate"
MAX_ASKS = 100


def components(complete):
    # No model is fitted with fewer than two complete rows.
    return max(1, min(10, complete-1))
