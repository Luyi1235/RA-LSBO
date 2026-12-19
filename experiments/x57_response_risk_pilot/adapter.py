"""Formal native optimizer with a replaceable energy risk factor."""
import numpy as np
import torch

from ra_lsbo.x57_formal_native import FormalNative, TOTAL_BUDGET
from ra_lsbo.x57_native_slot import acquisition_parts
from ra_lsbo.x57_response_energy import ResponseEnergyPosterior


class ResponseNative(FormalNative):
    def __init__(self, problem, seed, initial, output, *, mode, hierarchy=True, budget=TOTAL_BUDGET):
        self.mode = mode
        self.hierarchy = hierarchy
        self.energy_fallback = None
        super().__init__(problem, "ra_lsbo_energy_interval", seed, initial, output, budget=budget)

    def _fit_energy(self, representation, bounds):
        if self.mode != "original":
            try:
                return ResponseEnergyPosterior(representation, [o.candidate for o in self.optimizer.observations],
                                               self.history, self.seed, bounds, hierarchy=self.hierarchy,
                                               mask_stop=self.mode == "response_masked")
            except (np.linalg.LinAlgError, FloatingPointError, RuntimeError, ValueError) as error:
                self.energy_fallback = f"{type(error).__name__}: {error}"
        return super()._fit_energy(representation, bounds)

    def response_ask(self, position):
        transport=getattr(self.optimizer,"transport_prior",False)
        self.optimizer.settings.use_prior = transport or position < 33
        self.energy_fallback = None
        captured = []
        self.final_audit = lambda candidates, scores, fitted, rep: captured.append((fitted, rep))
        try:
            point, phase, info = self.ask()
        finally:
            self.final_audit = None
        parts = None
        if captured:
            fitted, representation = captured[-1]
            try:
                with torch.no_grad():
                    features = representation.features([point])
                    if "engineering_log_probability" in info:
                        parts = dict(p_complete=info["p_complete"], p_usable_energy=info["p_usable_energy"],
                                     engineering_log_probability=info["engineering_log_probability"])
                    else:
                        parts = acquisition_parts(fitted, features, self.optimizer.problem.analytical_constraints)[0]
                        parts["p_usable_energy"] = parts["engineering_probabilities"].get("usable_energy")
                    if any(isinstance(v, float) and not np.isfinite(v) for v in parts.values()):
                        parts = None
            except (AttributeError, FloatingPointError, RuntimeError, ValueError) as error:
                info["prediction_audit_error"] = f"{type(error).__name__}: {error}"
        info.update(prediction=parts, response_energy_fallback=self.energy_fallback,
                    performance_gp_use_learned_mean=not transport and position < 33)
        if transport:
            info["performance_prior"]="payload_over_observed_median_kWh"
        return dict(candidate=point.to_dict(), phase=phase, proposal=info)
