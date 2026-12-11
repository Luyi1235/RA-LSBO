"""Feasibility-first one- and two-query acquisition under shared posteriors."""
import numpy as np
from scipy.special import ndtr
from ra_lsbo.risk_core.mixed_gp import _truncated_moments

from aircraft_risk_acquisition import posterior_cross_covariance
from aircraft_timing_interval_value import deficit_edges
from aircraft_timing_usable_value import FEASIBILITY, TIMING, correlation, forecast, timing_joint_cells
from experiments.aircraft_two_step_performance.run import joint_success, performance_model
from run_aircraft_risk_cold_start import select

ENERGY_SCALE_WH = 40000.
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(24)
WEIGHTS /= np.sqrt(np.pi)


def expected_improvement(baseline, mean, sd):
    """Expected positive Wh improvement for lognormal trial energy."""
    baseline = np.asarray(baseline)
    with np.errstate(divide='ignore'):
        z = (np.log(baseline / ENERGY_SCALE_WH) - mean) / np.maximum(sd, 1e-12)
    return np.maximum(0., baseline * ndtr(z) - ENERGY_SCALE_WH * np.exp(mean + sd**2/2) * ndtr(z - sd))


def after_success(incumbent, fantasy_energy):
    return fantasy_energy if incumbent is None else np.minimum(incumbent, fantasy_energy)


def lower_bound_ei(incumbent, bounds, first_mean, first_sd, second_mean, second_sd, rho):
    """Moment matched follow-up posterior given a lower-censored first energy."""
    cutoffs = (np.log(bounds / ENERGY_SCALE_WH) - first_mean) / first_sd
    shift, variance = np.asarray([_truncated_moments(cutoff, np.inf, stable_tail=True)
                                  for cutoff in cutoffs]).T
    mean = second_mean + shift[:, None] * rho * second_sd
    sd = second_sd * np.sqrt(np.maximum(0., 1. - rho**2 + variance[:, None] * rho**2))
    return expected_improvement(incumbent, mean, sd)


def rollout(incumbent, candidates, settings, timing, feasible, timing_rho, feasible_rho,
            energy_mean, energy_sd, energy_rho, abort_bounds=None):
    timing_mean, timing_sd, timing_z, p_complete = timing
    _, _, feasible_z, p_feasible = feasible
    joint_feasible = joint_success(feasible_z, p_feasible, feasible_rho)
    n = len(p_complete)
    discovery_or_ei = (p_complete * p_feasible if incumbent is None else
                       p_complete * p_feasible * expected_improvement(incumbent, energy_mean, energy_sd))
    primary, secondary = discovery_or_ei.copy(), np.zeros(n)
    for i, candidate in enumerate(candidates):
        other = np.arange(n) != i
        if not other.any():
            continue
        edges = deficit_edges(candidate, settings)
        edges = edges[np.linspace(0, len(edges)-1, min(8, len(edges)), dtype=int)]
        timing_cells = timing_joint_cells(timing_mean[i], timing_sd[i], timing_z[other], timing_rho[i, other], edges)
        abort_joint = timing_cells[1:] * p_feasible[other]
        violate_joint = timing_cells[0] * np.maximum(0., p_feasible[other] - joint_feasible[i, other])
        success_joint = timing_cells[0] * joint_feasible[i, other]
        standardized = (np.sqrt(2.) * NODES)[:, None]
        fantasy_log_energy = energy_mean[i] + energy_sd[i] * standardized
        fantasy_wh = ENERGY_SCALE_WH * np.exp(fantasy_log_energy)
        rho = energy_rho[i, other]
        conditional_mean = energy_mean[other] + standardized * rho * energy_sd[other]
        conditional_sd = energy_sd[other] * np.sqrt(np.maximum(0., 1. - rho**2))
        follow_up_baseline = after_success(incumbent, fantasy_wh)
        success_ei = expected_improvement(follow_up_baseline, conditional_mean, conditional_sd)
        follow_up_value = WEIGHTS @ (success_joint * success_ei).max(axis=1)
        if incumbent is None:
            primary[i] += abort_joint.max(axis=1).sum() + violate_joint.max()
            secondary[i] = follow_up_value
        else:
            abort_ei = expected_improvement(incumbent, energy_mean[other], energy_sd[other])
            violation_ei = expected_improvement(incumbent, conditional_mean, conditional_sd)
            if abort_bounds is not None:
                bounds = abort_bounds(candidate, edges)
                if bounds.shape != (len(abort_joint),) or not np.all(np.isfinite(bounds) & (bounds > 0.)):
                    raise ValueError('Invalid hypothetical energy bounds')
                abort_ei = lower_bound_ei(incumbent, bounds, energy_mean[i], energy_sd[i],
                                          energy_mean[other], energy_sd[other], rho)
            primary[i] += ((abort_joint * abort_ei).max(axis=1).sum()
                           + WEIGHTS @ (violate_joint * violation_ei).max(axis=1) + follow_up_value)
    if not np.isfinite(primary).all() or not np.isfinite(secondary).all():
        raise FloatingPointError('Invalid two-query score')
    if incumbent is None:
        if np.any(primary > 1.000001):
            raise FloatingPointError('Invalid two-query discovery probability')
        primary = np.minimum(primary, 1.)
    return primary, secondary


def choose(problem, history, candidates, seed, incumbent, lookahead, *, abort_bounds=None):
    heads, query, energy, energy_query = performance_model(problem, history, candidates, seed, ENERGY_SCALE_WH)
    timing = forecast(heads[TIMING], query)
    feasible = forecast(heads[FEASIBILITY], query, probit=True)
    energy_pred = energy.predict(energy_query)
    energy_mean = energy_pred['mean']
    energy_sd = np.sqrt(np.maximum(energy_pred['variance'], 1e-14))
    p_usable = timing[-1] * feasible[-1]
    immediate = p_usable if incumbent is None else p_usable * expected_improvement(incumbent, energy_mean, energy_sd)
    primary, secondary = immediate, np.zeros(len(immediate))
    if lookahead and len(candidates) > 1:
        n = len(candidates)
        repeated = np.concatenate((query, query))
        timing_rho = correlation(heads[TIMING], repeated, n, np.tile(timing[1], 2))
        feasible_rho = correlation(heads[FEASIBILITY], repeated, n, np.tile(feasible[1], 2))
        energy_rho = np.clip(posterior_cross_covariance(energy, energy_query, energy_query)
                             / energy_sd[:, None] / energy_sd, -1., 1.)
        primary, secondary = rollout(incumbent, candidates, problem.settings, timing, feasible,
                                     timing_rho, feasible_rho, energy_mean, energy_sd, energy_rho, abort_bounds)
    order = list(zip(np.round(primary, 14), secondary, immediate))
    index = select(candidates, order)
    return index, dict(incumbent_before_Wh=incumbent, p_complete=float(timing[-1][index]),
                       p_feasible_given_completion=float(feasible[-1][index]), p_usable=float(p_usable[index]),
                       selection_score=float(primary[index]), immediate_score=float(immediate[index]),
                       cold_secondary_ei_Wh=float(secondary[index]) if incumbent is None else None,
                       score_units='probability' if incumbent is None else 'Wh')
