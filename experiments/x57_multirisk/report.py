"""Fixed-pool deletion diagnostics and paired outcomes. No optimizer reads these reports."""
from collections import Counter, defaultdict
import math
from statistics import mean, median

from ra_lsbo.x57_energy_stop import verified_stop
from ra_lsbo.x57_residual import LIMIT, STALL
from .adapter import ARMS

RESCREEN = (32., 32.5)


def outcome(row, factor):
    f = row["feedback"]
    if factor == "completion":
        return f["completion"]
    if factor == "usable_energy" and verified_stop(row["worker_result"]):
        return False
    v = f["constraints"].get(factor)
    return None if v is None else v <= 0.


def sensitivity(rows):
    out = {}
    for limit in RESCREEN:
        passed = [r for r in rows if r["feedback"]["completion"] and
                  all(g is not None and g <= (limit-LIMIT if name == STALL else 0.)
                      for name, g in r["feedback"]["constraints"].items())]
        out[str(limit)] = dict(count=len(passed), best_Wh=min((r["feedback"]["objective_Wh"]
                                                                for r in passed), default=None))
    return out


def describe(seed, arm, rows):
    data = []
    for r in rows[8:]:
        i, f = r["evaluation"], r["feedback"]
        audit = r["proposal"]["risk_audit"]
        if audit["prior_names"] != ([STALL] if arm == ARMS[0] else []):
            raise ValueError("Arm identity mismatch")
        for stage in ("cold_raw", "cold", "raw", "final"):
            if stage not in audit:
                continue
            record = audit[stage]
            selected = stage in ("cold", "final")
            if selected and record["winner"] != r["candidate_id"]:
                raise ValueError("Recorded proposal differs from physical call")
            for name, effect in record["effects"].items():
                y = outcome(r, name) if selected else None
                modeled = name in record["fitted"] or name == "usable_energy" or (
                    name == "completion" and not r["proposal"].get("completion_fallback"))
                p = math.exp(effect["log_value"]) if modeled else None
                data.append(dict(seed=seed, arm=arm, evaluation=i, window="9-32" if i<=32 else "33-64",
                                 stage=stage, pool_size=record["n"], winner=record["winner"],
                                 local_added=audit.get("local_added"), joint=record["joint"],
                                 factor=name, **effect, probability=p, observed_pass=y,
                                 brier=(p-y)**2 if p is not None and y is not None else None,
                                 quarantine=f.get("stall_quarantine") if selected else None))
    return data


def group_summary(data):
    groups = defaultdict(list)
    for d in data:
        groups[d["arm"], d["window"], d["stage"], d["factor"]].append(d)
    stats = []
    for (arm, window, stage, factor), rows in groups.items():
        brier = [d["brier"] for d in rows if d["brier"] is not None]
        stats.append(dict(arm=arm, window=window, stage=stage, factor=factor, decisions=len(rows),
                          branch_set_changes=sum(bool(d.get("branch_set_changed")) for d in rows)
                          if stage in ("cold_raw", "raw") else None,
                          strict_flips=sum(d["strict_flip"] for d in rows), scored=len(brier),
                          violations=sum(d["observed_pass"] is False for d in rows),
                          selected_brier=mean(brier) if brier else None))
    return stats


def compare(table, end):
    by_seed = {(r["seed"], r["arm"]): r for r in table}
    pairs = []
    for seed in sorted({r["seed"] for r in table}):
        a, b = (by_seed[seed, arm] for arm in ARMS)
        x, y = a["best_Wh"], b["best_Wh"]
        left, right = (x is None, x or 0.), (y is None, y or 0.)
        both = x is not None and y is not None
        def time(row, field):
            return row[field] if row[field] is not None else end+1
        pairs.append(dict(seed=seed, result="win" if left < right else "loss" if left > right else "tie",
                          residual_Wh=x, direct_Wh=y, gain_Wh=y-x if both else None,
                          gain_pct=100*(y-x)/y if both and y else None,
                          zero_usable_at_8=not a["shared8_feasible"],
                          earlier_first=time(b,"first_feasible")-time(a,"first_feasible"),
                          earlier_target=time(b,"first_target")-time(a,"first_target")))
    gains = [r["gain_Wh"] for r in pairs if r["gain_Wh"] is not None]
    return pairs, dict(counts=dict(Counter(r["result"] for r in pairs)), both_feasible=len(gains),
                       mean_gain_Wh=mean(gains) if gains else None, median_gain_Wh=median(gains) if gains else None,
                       time_miss_value=end+1, target_hits={arm:sum(r["first_target"] is not None for r in table
                                                                  if r["arm"]==arm) for arm in ARMS})
