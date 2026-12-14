"""Paired 2x2 fork. Recreate every prefix before starting any new evaluation."""
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys
from threading import Barrier, Lock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_multirisk import run as base
from experiments.x57_stall_cross.adapter import initialize, step, FORK, PATHS
from ra_lsbo.x57_residual import screened

REF = "f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df"
SOURCE = "results/x57-multirisk-c97fa131ca"
CONTROL = {"rr": "residual", "dd": "direct"}
TOTAL = len(base.SEEDS)*len(PATHS)*(base.END-FORK)
CHECKS = (32, 48, 64)


def compare(rows):
    lookup = {(r["seed"], r["arm"]):r for r in rows}
    pairs, summary = [], []
    # Positive effect always favours the left arm. First two isolate late direct GP.
    for left, right in (("rd","rr"), ("dd","dr"), ("rd","dd"), ("rr","dr")):
        deltas = []
        for s in base.SEEDS:
            a, b = lookup[s,left], lookup[s,right]
            x,y = a["best_Wh"],b["best_Wh"]
            if x is None or y is None:
                raise ValueError("All archived prefixes must already be feasible")
            deltas.append(y-x)
            pairs.append(dict(seed=s,left=left,right=right,left_best_Wh=x,right_best_Wh=y,
                              gain_Wh=y-x,gain_pct=100*(y-x)/y,
                              earlier_target=b["first_target"]-a["first_target"]))
        summary.append(dict(left=left,right=right,mean_gain_Wh=mean(deltas),median_gain_Wh=median(deltas),
                            wins=sum(d>1.e-6 for d in deltas),losses=sum(d< -1.e-6 for d in deltas),
                            ties=sum(abs(d)<=1.e-6 for d in deltas)))
    return pairs, summary


def summarize(seed, name, history):
    table = base.pilot.summarize(seed,name,history)
    if not table["first_target"] or table["first_target"] > FORK:
        raise RuntimeError("Unexpected development archive")
    late = history[FORK:]
    margin = [r["feedback"]["constraints"]["stall_speed"] for r in late]
    table.update(after32_usable=sum(r["feedback"]["usable"] for r in late),
                 after32_stall_observed=sum(v is not None for v in margin),
                 after32_stall_violations=sum(v is not None and v>0 for v in margin),
                 after32_winglet=sum(r["candidate"]["discrete"]["has_winglet"]=="yes" for r in late),
                 after32_branches=len({base.digest(r["candidate"]["discrete"]) for r in late}),
                 gain_from_32_Wh=min(r["feedback"]["objective_Wh"] for r in history[:FORK]
                                     if r["feedback"]["usable"])-table["best_Wh"])
    return table


class Campaign(base.Campaign):
    arms = tuple(PATHS)
    initializer = staticmethod(initialize)
    advance = staticmethod(step)
    initial_by_arm = dict.fromkeys(PATHS,8)
    expected_total = TOTAL

    @staticmethod
    def extend_plan(plan, launcher):
        if plan["workers"] != len(base.SEEDS)*len(PATHS):
            raise ValueError("Use 12 workers for the synchronized replay gate")
        launcher.ensure_commit(ROOT, REF)
        old = json.loads(launcher.git(ROOT,"show",f"{REF}:{SOURCE}/run_plan.json"))
        for k in ("shared_hashes","seeds","end","config_sha256","confirmation_exclusions","contract_id",
                  "mean_switch","hierarchical_cruise","stall_limit_mps","energy_cap_Wh","target_Wh",
                  "quarantine_abs_cl","quarantine_abs_delta","worker_overlay_sha256","budget_setting",
                  "frozen_environment"):
            if base.digest(old[k]) != base.digest(plan[k]):
                raise ValueError("Incompatible source contract "+k)
        plan.update(fork=FORK,source_result=REF,paths=PATHS,checkpoints=list(CHECKS),
                    controls=CONTROL,reused_online=len(PATHS)*len(base.SEEDS)*(FORK-8))

    def __init__(self,output,plan,problem,env,initial,launcher):
        self.verified = {}
        self.fork_mutex = Lock()
        self.gate = Barrier(len(self.arms)*len(base.SEEDS),action=self.certify)
        self.source = {}
        for s in base.SEEDS:
            z = launcher.git(ROOT,"show",f"{REF}:{SOURCE}/calls_{s}.jsonl.gz")
            archive = [r for r in map(json.loads,gzip.decompress(z).splitlines()) if r["event"]=="settled"]
            for label in CONTROL.values():
                hist = sorted((screened(r) for r in archive if r["arm"]==label),key=lambda r:r["evaluation"])
                if [r["evaluation"] for r in hist]!=list(range(9,65)):
                    raise ValueError("Archive sequence mismatch")
                for r in hist:
                    if not (r["seed"]==s and r["charged"] and r["backend"]=="rcaide"
                            and problem.space.key(problem.candidate_class(**r["candidate"]))==r["candidate_id"]):
                        raise ValueError("Invalid archived design")
                self.source[s,label] = initial[s]+hist
        super().__init__(output,plan,problem,env,initial,launcher)
        for s in base.SEEDS:
            for a in self.arms:
                for r in self.source[s,PATHS[a][0]][8:FORK]:
                    self.update_best(dict(r,arm=a))

    def certify(self):
        if len(self.verified)!=self.plan["reused_online"]:
            raise RuntimeError("Incomplete prefix reproduction")
        base.write(self.output/"validation_prefix.json",dict(source=REF,matched=len(self.verified),
                   hash_by_step=self.verified,new_calls_before_gate=0))
        print("VERIFIED_STALL_CROSS_PREFIX",len(self.verified),flush=True)

    def trajectory(self,seed,arm):
        try:
            super().trajectory(seed,arm)
        except BaseException:
            self.gate.abort()
            raise

    def evaluate(self,seed,arm,position,proposal):
        if position<=FORK:
            r = self.source[seed,PATHS[arm][0]][position-1]
            key = self.problem.space.key(self.problem.candidate_class(**proposal["candidate"]))
            if key!=r["candidate_id"] or proposal["phase"]!=r["phase"]:
                raise RuntimeError(f"Prefix mismatch {seed}/{arm}/{position}: {key} vs {r['candidate_id']}")
            with self.fork_mutex:
                self.verified[f"{seed}/{arm}/{position}"] = key
                n = len(self.verified)
            if n%12==0:
                print("PREFIX",n,"/",self.plan["reused_online"],flush=True)
            if position==FORK:
                self.gate.wait()
            return r
        return super().evaluate(seed,arm,position,proposal)

    def checkpoints(self):
        for end in CHECKS:
            if end not in self.exported and len(self.rows)>=len(base.SEEDS)*len(PATHS)*(end-FORK) and self.export(end):
                self.exported.add(end)

    def export(self,end):
        table = []
        for s in base.SEEDS:
            for name,label in CONTROL.items():
                table.append(summarize(s,name,self.source[s,label][:end]))
            for name,(early,late) in PATHS.items():
                history = self.source[s,early][:FORK]+list(map(screened,self.history(s,name,FORK+1,end)))
                if len(history)!=end:
                    return False
                for r in history[FORK:]:
                    if r["proposal"]["stall_model"]!=late or (r["proposal"]["risk_audit"].get("final") or r["proposal"]["risk_audit"]["cold"])["winner"]!=r["candidate_id"]:
                        raise RuntimeError("Invalid late selection")
                table.append(summarize(s,name,history))
        pairs, summary = compare(table)
        base.nested.csv_write(self.output/f"per_seed_{end}.csv",table)
        base.nested.csv_write(self.output/f"paired_{end}.csv",pairs)
        report=dict(status="complete",checkpoint=end,expected_calls=TOTAL,settled_total=len(self.rows),
                    source=REF,reused_shared=48,reused_online=self.plan["reused_online"],peak_compute_workers=self.peak,
                    paired_summary=summary,results=table,dataset_role="development")
        base.write(self.output/f"summary_{end}.json",report)
        print("CHECKPOINT",end,summary,flush=True)
        if end==base.END and len(self.started)==len(self.rows)==TOTAL and not self.errors:
            base.write(self.output/"report.json",report)
        return True


if __name__=="__main__":
    if "--physical" in sys.argv:
        sys.argv.remove("--physical")
    elif "--prepare-only" not in sys.argv:
        sys.argv.append("--prepare-only")
    raise SystemExit(base.main(Campaign,"stall-cross"))
