"""Zero-call checks on Formal320 shared initialization only."""
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.x57_five_method_paper.durable import read, write, execute
from experiments.x57_response_risk_pilot.adapter import ResponseNative
from ra_lsbo.x57_cold_sampling import violations
from ra_lsbo.x57_energy_surrogate import feature_bounds
from ra_lsbo.x57_formal_native import FormalNative
from ra_lsbo.x57_response_energy import evidence, ResponseEnergyPosterior, CAP_WH


def validate(output, workspace, problem, formal):
    from experiments.x57_response_risk_pilot.check_posterior import check_moments, run_checks
    parity_cases = run_checks()
    root = workspace / formal
    plan = read(root / "run_plan.json")
    if plan["initial_count"] != 32 or plan["config_sha256"] != read(output / "validation_identity.json")["config_sha256"]:
        raise ValueError("Unexpected Formal320 training contract")
    histories = [[read(root / "tasks" / str(seed) / "shared" / f"{i:03d}" / "settled.json")
                  for i in range(1, 33)] for seed in plan["seeds"]]
    predictions = []
    counts = {"complete": 0, "stop_response": 0, "remaining_bounds": 0}
    for history in histories:
        for row in history:
            c, r = evidence(row)
            c_masked, r_masked = evidence(row, True)
            assert c.kind == "exact" and r == r_masked
            if row["feedback"]["completion"] is True:
                assert c == c_masked and r.kind == "exact"
                assert abs(CAP_WH*(c.value+r.value-1.) - CAP_WH*row["feedback"]["constraints"]["usable_energy"]) < 1e-5
                counts["complete"] += 1
            else:
                assert c_masked.kind == "missing" and row["feedback"]["objective_Wh"] is None
                counts["stop_response"] += 1
                counts["remaining_bounds"] += r.kind == "interval"
    with TemporaryDirectory(dir=output, prefix="validation-") as temporary:
        temp = Path(temporary)
        for history in histories:
            seed = history[0]["seed"]
            training, test = history[:24], history[24:]
            reference = FormalNative(problem, "ra_lsbo_energy_interval", seed, training[:8], temp / f"{seed}-fit")
            rep = reference.optimizer.representation
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                rep.fit(reference.optimizer.observations, reference.optimizer.settings.pretrain_epochs)
            train_points = [problem.candidate_class(**row["candidate"]) for row in training]
            features = rep.features([problem.candidate_class(**row["candidate"]) for row in test])
            bounds = feature_bounds(rep)
            for mode, hierarchy, mask in (("response_full", True, False), ("response_masked", True, True),
                                          ("no_hierarchy", False, False)):
                head = ResponseEnergyPosterior(rep, train_points, training, seed, bounds, hierarchy=hierarchy, mask_stop=mask)
                variable = features.clone().requires_grad_(True)
                log_pb = head.log_probability(variable)
                ((cm, cv), (rm, rv)) = head.component_moments(variable)
                xc, xr = head.component_inputs(variable)
                check_moments(head.cruise, xc, (cm, cv))
                check_moments(head.remaining, xr, (rm, rv))
                torch.testing.assert_close(log_pb, torch.special.log_ndtr((1-cm-rm)/(cv+rv).sqrt()))
                log_pb.sum().backward()
                assert torch.isfinite(log_pb).all() and torch.isfinite(variable.grad).all()
                for row, prob in zip(test, log_pb.detach().exp().tolist()):
                    actual = row["feedback"]["constraints"]["usable_energy"]
                    truth = actual <= 0. if actual is not None else False
                    predictions.append(dict(seed=seed, evaluation=row["evaluation"], mode=mode,
                                            predicted_energy_feasible=prob, actual_energy_feasible=truth))
        history = histories[0]
        seed = history[0]["seed"]
        stops = [row for row in history if row["feedback"]["completion"] is not True][:8]
        stops = [dict(row, evaluation=i) for i, row in enumerate(stops, 1)]
        assert len(stops) == 8 and all(not row["feedback"]["usable"] for row in stops)
        for mode in ("response_full", "response_masked"):
            replay = []
            for attempt in range(2):
                adapter = ResponseNative(problem, seed, stops, temp / f"{mode}-{attempt}", mode=mode)
                assert not any(obs.result.has_objective() for obs in adapter.optimizer.observations)
                first = adapter.response_ask(9)
                fit = first["proposal"]["engineering_energy_fit"]
                assert fit["mode"] == "common_stage_response" and first["proposal"]["response_energy_fallback"] is None
                assert fit["cruise"]["n_exact"] == (8 if mode == "response_full" else 0)
                assert fit["remaining"]["n_exact"] == 0 and fit["remaining"]["n_interval"] == 8
                assert not violations(problem.precheck(first["candidate"]))
                first_point = problem.candidate_class(**first["candidate"])
                adapter.tell(dict(stops[0], arm=adapter.arm, candidate=first["candidate"], candidate_id=problem.space.key(first_point),
                                  evaluation=9, online=1, phase=first["phase"], proposal=first["proposal"]))
                replay.append((first, adapter.response_ask(10)))
            assert replay[0] == replay[1]
        legacy = FormalNative(problem, "ra_lsbo_energy_interval", seed, history[:8], temp / "legacy")
        disabled = ResponseNative(problem, seed, history[:8], temp / "disabled", mode="original")
        for position in (9, 33):
            legacy.optimizer.settings.use_prior = position < 33
            plain, phase, metadata = legacy.ask()
            compared = disabled.response_ask(position)
            assert plain.to_dict() == compared["candidate"] and phase == compared["phase"]
            assert all(compared["proposal"][k] == v for k, v in metadata.items())
            legacy.pending = disabled.pending = None
        task = temp / "mock"
        task.mkdir()
        write(task / "intent.json", {"seed": seed})
        execute(task, mock=True)
        receipt = read(task / "started.json")
        execute(task, mock=True)
        assert receipt == read(task / "started.json")
    from experiments.x57_cold_nested_four.run import csv_write
    csv_write(output / "validation_predictions.csv", predictions)
    calibration = {}
    for mode in ("response_full", "response_masked", "no_hierarchy"):
        rows = [row for row in predictions if row["mode"] == mode]
        bins = []
        for lower in range(0, 10, 2):
            chosen = [r for r in rows if lower <= min(9.9999, 10*r["predicted_energy_feasible"]) < lower+2]
            if chosen:
                bins.append(dict(n=len(chosen), probability_band=[lower/10, (lower+2)/10],
                                 mean_probability=mean(r["predicted_energy_feasible"] for r in chosen),
                                 observed_rate=mean(r["actual_energy_feasible"] for r in chosen)))
        calibration[mode] = dict(n=len(rows), brier=mean((r["predicted_energy_feasible"]-r["actual_energy_feasible"])**2
                                                       for r in rows), bins=bins)
    result = dict(passed=True, posterior_parity_cases=parity_cases, new_rcaide_calls=0, evidence=counts, calibration=calibration,
                  checks=["energy decomposition", "masked evidence identity", "finite probability and gradient",
                          "zero complete and zero feasible", "legal candidates", "exact proposal replay",
                          "original-module regression", "durable start guard"])
    write(output / "validation.json", result)
    return result
