"""Re-use Direct. Run only three controlled variants on the same six Case A seeds."""
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_multirisk import run as runner
from experiments.x57_direct_ablation.adapter import ARMS, initialize, step
from experiments.x57_branch_boundary.run import trajectory_metrics
from ra_lsbo.x57_residual import screened

REFERENCE = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df"
DIRECT_CODE = "c97fa131ca65937698360a0084456dc4ed88a924"
FOLDER = "results/x57-multirisk-c97fa131ca"
N_CALLS = len(runner.SEEDS)*len(ARMS)*(runner.END-8)


def controls(launcher, plan):
    launcher.ensure_commit(ROOT, REFERENCE)
    old = json.loads(launcher.git(ROOT, "show", f"{REFERENCE}:{FOLDER}/run_plan.json"))
    if old["code_sha"] != DIRECT_CODE or "direct" not in old["arms"]:
        raise ValueError("Wrong reference run")
    for key in ("shared_hashes", "config_sha256", "stall_limit_mps", "target_Wh", "energy_cap_Wh",
                "mean_switch", "worker_overlay_sha256", "confirmation_exclusions", "contract_id",
                "budget_setting", "cruise_distance_nmi", "initial_count", "seeds", "end",
                "shared_archive", "quarantine_abs_cl", "quarantine_abs_delta", "checkpoints"):
        if plan[key] != old[key]:
            raise ValueError("Historical comparison mismatch: "+key)


def compare(table, end):
    lookup = {(r["seed"],r["arm"]):r for r in table}
    pairs, aggregate = [], []
    for arm in ARMS:
        group = []
        for seed in runner.SEEDS:
            a, b = lookup[seed,"direct"], lookup[seed,arm]
            x, y = a["best_Wh"], b["best_Wh"]
            gain = y-x if x is not None and y is not None else None
            group.append(dict(seed=seed, variant=arm, checkpoint=end, direct_Wh=x, variant_Wh=y,
                              gain_Wh=gain, gain_pct=100*gain/y if gain is not None and y else None,
                              curve_gain_Wh=a["mean_below_target_Wh"]-b["mean_below_target_Wh"],
                              direct_target=a["first_target"], variant_target=b["first_target"],
                              shared_target=a["target_in_initialization"], zero_initial=not a["shared8_feasible"],
                              earlier_target=(b["first_target"] or end+1)-(a["first_target"] or end+1),
                              earlier_feasible=(b["first_feasible"] or end+1)-(a["first_feasible"] or end+1)))
        pairs.extend(group)
        g = [r["gain_Wh"] for r in group if r["gain_Wh"] is not None]
        aggregate.append(dict(variant=arm, both_feasible=len(g), mean_gain_Wh=mean(g) if g else None,
                              median_gain_Wh=median(g) if g else None,
                              mean_gain_pct=mean(r["gain_pct"] for r in group if r["gain_pct"] is not None) if g else None,
                              wins=sum(d>1.e-6 for d in g), losses=sum(d< -1.e-6 for d in g),
                              ties=sum(abs(d)<=1.e-6 for d in g), miss_time=end+1,
                              mean_earlier_target=mean(r["earlier_target"] for r in group),
                              direct_hits=sum(r["direct_target"] is not None for r in group),
                              variant_hits=sum(r["variant_target"] is not None for r in group),
                              mean_curve_gain_Wh=mean(r["curve_gain_Wh"] for r in group)))
    return pairs, aggregate


def detail(row, running):
    info = row["proposal"]
    audit = info["risk_audit"]
    last = audit.get("final") or audit["cold"]
    if last["winner"] != row["candidate_id"] or audit["prior_names"]:
        raise ValueError("Not a Direct-family selection")
    if audit.get("variant","direct") != row["arm"]:
        raise ValueError("Variant mismatch")
    fit, f = info["engineering_energy_fit"], row["feedback"]
    return dict(**running, seed=row["seed"],arm=row["arm"],evaluation=row["evaluation"],
                candidate_id=row["candidate_id"],stage=info["risk_stage"],usable=f["usable"],
                objective_Wh=f["objective_Wh"],outcome=f["outcome"],quarantine=f.get("stall_quarantine"),
                p_complete=info.get("p_complete"),p_energy=(info.get("prediction") or {}).get("p_usable_energy"),
                completion_flip=last["effects"]["completion"]["strict_flip"],
                energy_flip=last["effects"]["usable_energy"]["strict_flip"],
                stall_flip=last["effects"]["stall_speed"]["strict_flip"],
                partial_cruise=fit["partial_cruise"],remaining_bounds=fit["remaining"]["n_interval"])


class Campaign(runner.Campaign):
    arms = ARMS
    expected_total = N_CALLS
    initial_by_arm = dict.fromkeys(ARMS, 8)
    initializer = staticmethod(initialize)
    advance = staticmethod(step)

    @staticmethod
    def extend_plan(plan, launcher):
        controls(launcher, plan)
        plan.update(reference=REFERENCE, reference_code=DIRECT_CODE, reference_online=336,
                    primary=["first_target", "best_Wh"], secondary=["mean_below_target_Wh", "first_feasible"],
                    positive_gain="favors Direct", comparisons=list(ARMS),
                    intervention={"no_partial_energy":"both energy stages from completed observations only",
                                  "no_cross_branch":"block completion, cruise and remaining kernels by exact branch",
                                  "no_risk_head":"neutral completion and exact-only aggregate terminal GP"},
                    hierarchical_cruise_by_arm={"direct":True,"no_partial_energy":True,
                                               "no_cross_branch":"within_branch_only","no_risk_head":False})
        plan.pop("hierarchical_cruise")

    def __init__(self, output, plan, problem, env, initial, launcher):
        controls(launcher, plan)
        def archived(filename):
            return launcher.git(ROOT,"show",f"{REFERENCE}:{FOLDER}/{filename}")
        self.reference = {}
        final = json.loads(archived("summary_64.json"))
        if final["status"] != "complete" or final["settled_total"] != 672:
            raise ValueError("Reference run not complete")
        for s in runner.SEEDS:
            raw = gzip.decompress(archived(f"calls_{s}.jsonl.gz"))
            rows = sorted((screened(r) for r in map(json.loads,raw.splitlines())
                           if r["arm"]=="direct" and r["event"]=="settled"),key=lambda r:r["evaluation"])
            if ([r["evaluation"] for r in rows] != list(range(9,65)) or
                    not all(r["seed"]==s and r["charged"] and r["backend"]=="rcaide" for r in rows)):
                raise ValueError("Invalid historical Direct rows")
            hist = initial[s]+rows
            expected = next(r for r in final["results"] if r["seed"]==s and r["arm"]=="direct")
            observed = runner.pilot.summarize(s,"direct",hist)
            if any(observed[k]!=expected[k] for k in ("best_Wh","first_feasible","first_target","usable_designs")):
                raise ValueError("Historical summary changed")
            self.reference[s] = hist
        super().__init__(output,plan,problem,env,initial,launcher)

    def export(self,end):
        table, data = [], []
        for s in runner.SEEDS:
            for arm in ("direct",)+ARMS:
                rows = (self.reference[s][:end] if arm=="direct"
                        else list(map(screened,self.initial[s]+self.history(s,arm,9,end))))
                if len(rows)!=end:
                    return False
                if len({r["candidate_id"] for r in rows}) != end:
                    raise ValueError("Repeated evaluation within a trajectory")
                stats,details = trajectory_metrics(rows,runner.TARGET)
                summary = runner.pilot.summarize(s,arm,rows)
                table.append(dict(summary, **stats))
                data.extend(detail(r,d) for r,d in zip(rows[8:],details))
        pairs,aggregate = compare(table,end)
        runner.nested.csv_write(self.output/f"per_seed_{end}.csv",table)
        runner.nested.csv_write(self.output/f"paired_{end}.csv",pairs)
        if data:
            runner.nested.csv_write(self.output/f"predictions_{end}.csv",data)
        report=dict(status="complete",checkpoint=end,expected_calls=self.expected_total,
                    settled_total=len(self.rows),reused_shared=48,peak_compute_workers=self.peak,
                    reference=REFERENCE,reference_online=336,paired_summary=aggregate,results=table,
                    dataset_role="development",positive_gain="favors Direct")
        runner.write(self.output/f"summary_{end}.json",report)
        print("DIRECT CHECKPOINT",end,[(r["variant"],r["mean_gain_Wh"]) for r in aggregate],flush=True)
        if end==runner.END and len(self.started)==len(self.rows)==self.expected_total and not self.errors:
            runner.write(self.output/"report.json",report)
        return True


if __name__=="__main__":
    if "--physical" in sys.argv:
        sys.argv.remove("--physical")
    elif "--prepare-only" not in sys.argv:
        sys.argv.append("--prepare-only")
    raise SystemExit(runner.main(Campaign,"direct-ablation"))
