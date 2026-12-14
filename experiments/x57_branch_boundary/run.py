"""Matched Case A development trial. Explicit --physical enables evaluation."""
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.x57_multirisk import run as runner
from experiments.x57_branch_boundary.adapter import ARMS, initialize, step
from ra_lsbo.x57_branch_boundary import BETA, STEPS
from ra_lsbo.x57_residual import screened

REFERENCE = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df"
FOLDER = "results/x57-multirisk-c97fa131ca"


def trajectory_metrics(rows, target):
    """Never use an infeasible objective. Before success, reward below target is zero."""
    best, branch = None, None
    improvements, utility = [], []
    for t,r in enumerate(rows,1):
        if t != r["evaluation"]:
            raise ValueError("Out-of-order observations")
        f = r["feedback"]
        value = f["objective_Wh"] if f["usable"] else None
        change = value is not None and (best is None or value < best)
        new = r["candidate"]["discrete"]
        gain = best-value if change and best is not None else 0.
        switch = bool(gain and new != branch)
        if change:
            best, branch = value, new
        if t > 8:
            utility.append(max(0.,target-best) if best is not None else 0.)
            improvements.append(dict(incumbent_Wh=best, gain_Wh=gain, switched=switch,
                                     switch_gain_Wh=gain if switch else 0., below_target_Wh=utility[-1]))
    return dict(mean_below_target_Wh=mean(utility) if utility else 0.,
                switch_gain_Wh=sum(r["switch_gain_Wh"] for r in improvements),
                late_switch_gain_Wh=sum(r["switch_gain_Wh"] for r in improvements[24:]),
                switch_count=sum(r["switched"] for r in improvements)), improvements


def row_detail(r):
    audit = r["proposal"]["risk_audit"]
    end = audit.get("final") or audit["cold"]
    if end["winner"] != r["candidate_id"]:
        raise ValueError("Proposal audit mismatch")
    prof = audit.get("profile",{})
    f = r["feedback"]
    return dict(seed=r["seed"],arm=r["arm"],evaluation=r["evaluation"],candidate_id=r["candidate_id"],
                mode=end.get("mode","cold" if "cold" in audit else "joint"),
                different_choice=end.get("different_choice"),different_branch=end.get("different_branch"),
                joint_candidate=end.get("joint_choice",{}).get("candidate_id"),
                optimistic_candidate=end.get("optimistic_choice",{}).get("candidate_id"),
                chosen_z=end.get("selected",{}).get("z"),origin=prof.get("origin"),
                different_slots=prof.get("different_slots"),brackets=prof.get("brackets"),
                extra_points=prof.get("added"),outside_joint_slots=prof.get("selected_outside_joint_slots"),
                usable=f["usable"],objective_Wh=f["objective_Wh"],stall_margin=f["constraints"]["stall_speed"],
                quarantine=f.get("stall_quarantine"))


def compare(table, end):
    lookup = {(r["seed"],r["arm"]):r for r in table}
    pairs, aggregate = [], []
    for left,right in (ARMS, (ARMS[0],"residual"), (ARMS[0],"direct"),
                       (ARMS[1],"residual"), (ARMS[1],"direct")):
        group = []
        for seed in runner.SEEDS:
            a,b = lookup[seed,left],lookup[seed,right]
            x,y = a["best_Wh"],b["best_Wh"]
            gain = y-x if x is not None and y is not None else None
            group.append(dict(left=left,right=right,seed=seed,left_best_Wh=x,right_best_Wh=y,
                      gain_Wh=gain,gain_pct=100*gain/y if gain is not None and y else None,
                      below_target_advantage_Wh=a["mean_below_target_Wh"]-b["mean_below_target_Wh"],
                      left_target=a["first_target"],right_target=b["first_target"],
                      earlier_target=(b["first_target"] or end+1)-(a["first_target"] or end+1),
                      earlier_feasible=(b["first_feasible"] or end+1)-(a["first_feasible"] or end+1)))
        pairs.extend(group)
        g = [r["gain_Wh"] for r in group if r["gain_Wh"] is not None]
        aggregate.append(dict(left=left,right=right,both_feasible=len(g),mean_gain_Wh=mean(g) if g else None,
                      median_gain_Wh=median(g) if g else None, wins=sum(x>1.e-6 for x in g),
                      losses=sum(x< -1.e-6 for x in g),ties=sum(abs(x)<=1.e-6 for x in g),miss_time=end+1,
                      mean_earlier_target=mean(r["earlier_target"] for r in group),
                      left_target_hits=sum(r["left_target"] is not None for r in group),
                      right_target_hits=sum(r["right_target"] is not None for r in group),
                      mean_curve_advantage_Wh=mean(r["below_target_advantage_Wh"] for r in group)))
    return pairs,aggregate


class Campaign(runner.Campaign):
    arms = ARMS
    initial_by_arm = dict.fromkeys(ARMS,8)
    initializer = staticmethod(initialize)
    advance = staticmethod(step)

    @staticmethod
    def extend_plan(plan, launcher):
        plan.update(reference=REFERENCE, stall_beta=BETA, bisections=STEPS, common_slots="optimistic_then_reserve",
                    final_rule=dict(boundary="optimistic",profile="joint"),
                    primary=["first_target","best_Wh"], curve="mean_positive_target_minus_best_after_initial",
                    comparison="boundary_vs_profile", secondary_controls=["residual","direct"])

    def __init__(self, output, plan, problem, env, initial, launcher):
        launcher.ensure_commit(ROOT,REFERENCE)
        def archived(filename):
            return launcher.git(ROOT,"show",f"{REFERENCE}:{FOLDER}/{filename}")
        old = json.loads(archived("run_plan.json"))
        for key in ("shared_hashes","config_sha256","stall_limit_mps","target_Wh","energy_cap_Wh",
                    "mean_switch","hierarchical_cruise","worker_overlay_sha256","confirmation_exclusions",
                    "budget_setting","cruise_distance_nmi","initial_count","seeds","end"):
            if plan[key]!=old[key]:
                raise ValueError("Historical comparison contract mismatch "+key)
        self.reference = {}
        for s in runner.SEEDS:
            raw = gzip.decompress(archived(f"calls_{s}.jsonl.gz"))
            items = [r for r in map(json.loads,raw.splitlines()) if r["event"]=="settled"]
            for arm in ("direct","residual"):
                rows = sorted((screened(r) for r in items if r["arm"]==arm),key=lambda r:r["evaluation"])
                if ([r["evaluation"] for r in rows]!=list(range(9,65)) or
                        not all(r["seed"]==s and r["charged"] and r["backend"]=="rcaide" for r in rows)):
                    raise ValueError("Unexpected reference data")
                self.reference[s,arm] = initial[s]+rows
        super().__init__(output,plan,problem,env,initial,launcher)

    def export(self,end):
        table, data = [], []
        for s in runner.SEEDS:
            for arm in ARMS+("residual","direct"):
                rows = (list(map(screened,self.initial[s]+self.history(s,arm,9,end))) if arm in ARMS
                        else self.reference[s,arm][:end])
                if len(rows)!=end:
                    return False
                stats,details = trajectory_metrics(rows,runner.TARGET)
                table.append(dict(runner.pilot.summarize(s,arm,rows),**stats))
                if arm in ARMS:
                    data.extend(dict(row_detail(row),**d) for row,d in zip(rows[8:],details))
        pairs,aggregate = compare(table,end)
        runner.nested.csv_write(self.output/f"per_seed_{end}.csv",table)
        runner.nested.csv_write(self.output/f"paired_{end}.csv",pairs)
        if data:
            runner.nested.csv_write(self.output/f"predictions_{end}.csv",data)
        report=dict(status="complete",checkpoint=end,expected_calls=runner.TOTAL,settled_total=len(self.rows),
                    reused_shared=48,peak_compute_workers=self.peak,reference=REFERENCE,
                    paired_summary=aggregate,results=table,dataset_role="development",
                    ranking_disagreements={arm:sum(bool(r["different_choice"]) for r in data
                                                   if r["arm"]==arm) for arm in ARMS})
        runner.write(self.output/f"summary_{end}.json",report)
        print("CHECKPOINT",end,aggregate[0],flush=True)
        if end==runner.END and len(self.started)==len(self.rows)==runner.TOTAL and not self.errors:
            runner.write(self.output/"report.json",report)
        return True


if __name__=="__main__":
    if "--physical" in sys.argv:
        sys.argv.remove("--physical")
    elif "--prepare-only" not in sys.argv:
        sys.argv.append("--prepare-only")
    raise SystemExit(runner.main(Campaign,"branch-boundary"))
