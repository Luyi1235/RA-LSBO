"""Decision views for the R9 process-risk ablation. No empirical constants."""

def zero_log_weight(features):
    # Keep a differentiable zero for all-cut, constant-prior cold searches.
    return features[..., 0] * 0.0


class ShadowEnergyMixin:
    """Preserve forecast(), joint(), record() and calibration, gate only scores."""

    def log_probability(self, features):
        return zero_log_weight(features)

    def forecast_log_probability(self, features):
        return super().log_probability(features)


class ShadowReachMixin:
    """Gate both the cold augmented input and the warm completion correction.

    Reach.raw() calls CompletionPosterior directly and remains a true forecast.
    """

    def _log_probability(self, augmented):
        return zero_log_weight(augmented)

    def log_arrival_probability(self, features):
        return zero_log_weight(features)


def check_decision_trace(trace):
    stages = [s for s in ("cold_raw", "cold", "raw", "final") if s in trace]
    if stages not in (["cold_raw", "cold"], ["raw", "final"]):
        raise ValueError("Missing or mixed R9 score stages")
    for stage in stages:
        effects = trace[stage]["effects"]
        required = ["usable_energy", "completion"]
        if stage in ("raw", "final"):
            required += ["resource_bonus"]
            if "engineering_bonus" not in effects or "objective_shift" not in effects:
                raise ValueError("R9 common terms missing")
        for k in required:
            v = effects[k]
            if (v["log_value"] != 0.0 or v["alternative_log_value"] != 0.0
                    or v["strict_flip"] or v.get("branch_set_changed", False)):
                raise ValueError(f"Process-risk leak in {stage}/{k}")
