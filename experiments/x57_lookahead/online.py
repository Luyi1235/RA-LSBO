"""Paired Case A. Explicit --physical starts the 12-trajectory online experiment."""
from pathlib import Path
import sys
import json
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_multirisk import run as runner
from experiments.x57_lookahead.adapter import ARMS, initialize, step
from ra_lsbo.x57_residual import screened

REFERENCE = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df"
FOLDER = "results/x57-multirisk-c97fa131ca"


def row_detail(row):
    trace = row["proposal"]["risk_audit"]
    end = trace.get("final") or trace["cold"]
    if end["winner"] != row["candidate_id"]:
        raise ValueError("Selected design differs from policy")
    entry = end.get("selected") or {}
    return dict(arm=row["arm"],seed=row["seed"],evaluation=row["evaluation"],
                candidate_id=row["candidate_id"],mode=end.get("mode","cold"),
                p_stall=entry.get("p_stall"),p_observe=entry.get("p_observe"),
                information_Wh=entry.get("information_Wh"),immediate_Wh=entry.get("immediate_Wh"),
                adaptive_next_Wh=entry.get("adaptive_next_Wh"),precommit_next_Wh=entry.get("precommit_next_Wh"),
                changed_by_information=end.get("changed_by_information"),
                changed_vs_greedy=end.get("changed_vs_greedy"),branch_changed=end.get("branch_changed"),
                usable=row["feedback"]["usable"],energy_Wh=row["feedback"]["objective_Wh"],
                stall_margin=row["feedback"]["constraints"]["stall_speed"],
                quarantined=row["feedback"].get("stall_quarantine"))


def compare(table, end):
    pairs = []
    aggregate = []
    lookup = {(r["seed"],r["arm"]):r for r in table}
    for left,right in (ARMS, (ARMS[0],"residual"), (ARMS[0],"direct"), (ARMS[1],"residual")):
        group = []
        for seed in runner.SEEDS:
            a,b = lookup[seed,left],lookup[seed,right]
            x,y = a["best_Wh"],b["best_Wh"]
            gain = y-x if x is not None and y is not None else None
            group.append(dict(left=left,right=right,seed=seed,left_best_Wh=x,right_best_Wh=y,
                              gain_Wh=gain,gain_pct=100*gain/y if gain is not None and y else None,
                              earlier_target=(b["first_target"] or end+1)-(a["first_target"] or end+1),
                              earlier_feasible=(b["first_feasible"] or end+1)-(a["first_feasible"] or end+1)))
        pairs.extend(group)
        g = [r["gain_Wh"] for r in group if r["gain_Wh"] is not None]
        aggregate.append(dict(left=left,right=right,both_feasible=len(g),mean_gain_Wh=mean(g) if g else None,
                              wins=sum(x>1.e-6 for x in g),losses=sum(x< -1.e-6 for x in g),
                              ties=sum(abs(x)<=1.e-6 for x in g),miss_time=end+1))
    return pairs, aggregate


class Campaign(runner.Campaign):
    arms = ARMS
    initial_by_arm = dict.fromkeys(ARMS,8)
    initializer = staticmethod(initialize)
    advance = staticmethod(step)
    # Keep the qualified multirisk worker entry for physical tasks.
    def __init__(self, output, plan, problem, env, initial, launcher):
        launcher.ensure_commit(ROOT,REFERENCE)
        def archived(filename):
            return json.loads(launcher.git(ROOT,"show",f"{REFERENCE}:{FOLDER}/{filename}"))
        old = archived("run_plan.json")
        for key in ("shared_hashes","config_sha256","stall_limit_mps","target_Wh","energy_cap_Wh",
                    "mean_switch","hierarchical_cruise","worker_overlay_sha256","confirmation_exclusions"):
            if plan[key]!=old[key]:
                raise ValueError("Historical comparison contract mismatch "+key)
        self.reference = {n:archived(f"summary_{n}.json")["results"] for n in runner.CHECKPOINTS}
        super().__init__(output,plan,problem,env,initial,launcher)

    def export(self,end):
        table, data = [], []
        for s in runner.SEEDS:
            for arm in ARMS:
                rows = list(map(screened,self.initial[s]+self.history(s,arm,9,end)))
                if len(rows)!=end:
                    return False
                table.append(runner.pilot.summarize(s,arm,rows))
                data.extend(row_detail(row) for row in rows[8:])
        pairs, aggregate = compare(table+self.reference[end],end)
        runner.nested.csv_write(self.output/f"per_seed_{end}.csv",table)
        runner.nested.csv_write(self.output/f"paired_{end}.csv",pairs)
        if data:
            runner.nested.csv_write(self.output/f"predictions_{end}.csv",data)
        report=dict(status="complete",checkpoint=end,expected_calls=runner.TOTAL,settled_total=len(self.rows),
                    reused_shared=48,peak_compute_workers=self.peak,reference=REFERENCE,
                    paired_summary=aggregate,results=table,dataset_role="development",
                    selection_changes={arm:sum(bool(r["changed_by_information"]) for r in data
                                               if r["arm"]==arm) for arm in ARMS})
        runner.write(self.output/f"summary_{end}.json",report)
        print("CHECKPOINT",end,aggregate,flush=True)
        if end==runner.END and len(self.started)==len(self.rows)==runner.TOTAL and not self.errors:
            runner.write(self.output/"report.json",report)
        return True


if __name__=="__main__":
    if "--physical" in sys.argv:
        sys.argv.remove("--physical")
    elif "--prepare-only" not in sys.argv:
        sys.argv.append("--prepare-only")
    raise SystemExit(runner.main(Campaign,"lookahead-online"))
