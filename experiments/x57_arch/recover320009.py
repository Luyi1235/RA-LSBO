"""One isolated Case A repair. No writing into the running 40-core campaign."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_arch import archsbo40 as z
from experiments.x57_arch.archsbo40 import ARM, END, NODES, SEEDS, base, core, digest, require, x

ORIGINAL = "c02e4d334572993086aabdd6ad28b710a6896389"
SEED = 320009
COLUMN = "prop_fuselage_clearance"
PREFIX = "x57-r9-archsbo-kpls40-"+ORIGINAL[:10]


def verify_seed(initial):
    complete = [r for r in initial if r["feedback"]["completion"]]
    require([r["evaluation"] for r in initial] == list(range(1, 9))
            and [r["evaluation"] for r in complete] == [3, 4]
            and all(r["feedback"]["constraints"][COLUMN] == 0.0 for r in complete),
            "N8 does not match the diagnosed zero-column case")


def original_clear(original):
    folder = original/"tasks"/str(SEED)/ARM
    require(not folder.exists() or not any(folder.iterdir()),
            "Original 320009 already has task evidence. Do not start a competing trajectory.")


def isolated_cpu(root):
    original = root/"caseA"
    original_clear(original)
    key = f"{SEED}/{ARM}"
    require(key in base.read(original/"isolated.json"), "Original trajectory not isolated")
    log = (original/"seeds"/str(SEED)/"probe.log").read_text(errors="replace")
    require("cannot reshape array of size 1 into shape (1,33)" in log
            and "likelihood_eval.py" in log, "Different error. Inspect original probe.log")
    affinity = base.read(root/"affinity.json")
    cpu = affinity[f"A/{SEED}"]
    require(len(affinity) == len(set(affinity.values())) == 40 and cpu in os.sched_getaffinity(0),
            "Isolated CPU unavailable. Preserve original affinity.")
    return cpu


class Recovery(z.Campaign):
    def preflight(self, s, cpu, end):
        require(s == SEED and self.p.case == "A", "Wrong trajectory")
        verify_seed(self.initial[s])
        super().preflight(s, cpu, end)
        result = base.read(self.out/"seeds"/str(s)/"probe.json")["checks"][0]
        require(result["valid"] == 2 and result["dim"] == 1 and result["trained"]
                and result["zero_constraints"] == [COLUMN], "Unexpected N8 fit")

    def evaluate(self, s, arm, i, pick):
        require(s == SEED and self.p.case == "A" and arm == ARM and 9 <= i <= 64, "Wrong slot")
        original_clear(self.original)
        return super().evaluate(s, arm, i, pick)

    def checkpoint(self, n):
        # The original 19 trajectories are never dispatched from this coordinator.
        verify_recovery(self, n)


def verify_recovery(c, n):
    require(x.settled(c, SEED, ARM, n), f"Missing repair receipt at or before N{n}")
    seen = {r["candidate_id"] for r in c.initial[SEED]}
    guarded = []
    for i in range(9, n+1):
        row = z.run.verified(c.out, c.p, c.plan, SEED, ARM, i)
        x.audit_row(c.plan, row, SEED, ARM, i)
        q = row["proposal"]
        z.audit_proposal(q, i, "A", SEED, row["candidate_id"])
        require(row["candidate_id"] not in seen, "Duplicate point")
        seen.add(row["candidate_id"])
        if q["zero_constraints"]:
            guarded.append([i, q["zero_constraints"]])
    require(len(seen) == n and guarded and guarded[0] == [9, [COLUMN]], "Wrong repair history")
    core.pin(c.out/f"verified-n{n}.json", dict(seed=SEED, shared=8, paid=n-8, guarded=guarded,
                                             code=c.plan["code"], original=ORIGINAL))


def merge(c, source, n):
    original_clear(c.original)
    verify_recovery(c, n)
    for seed in SEEDS:
        if seed != SEED:
            for i in range(9, n+1):
                path = c.original/"tasks"/str(seed)/ARM/f"{i:03d}"/"row.json"
                require(path.is_file(), f"Original case A still incomplete: {path}")
    dest = c.out.parent/"merged-caseA"
    dest.mkdir(exist_ok=True)
    merged = SimpleNamespace(out=dest, p=c.p, initial=c.initial, old_results=c.old_results,
                             plan=dict(source, recovery=c.plan["recovery"]))
    def select(seed):
        return (c.out, c.plan) if seed == SEED else (c.original, source)
    for k in NODES:
        if k <= n:
            z.export(merged, k, source_for=select)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "run", "merge"):
        modes.add_argument("--"+name, action="store_true")
    parser.add_argument("--until", type=int, choices=NODES, default=END)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--external-python", type=Path, required=True)
    args = parser.parse_args()
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    parent = args.runs.resolve()
    original_root = parent/PREFIX
    original = original_root/"caseA"
    root = parent/(PREFIX+"-recover-A320009")
    root.mkdir(parents=True, exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        read = z.archive(args.repository)
        source = base.read(original/"plan.json")
        physical, reference = z.make_plan(base.PHYSICAL, "A", ORIGINAL, args.external_python,
                                          json.loads(read("plans/caseA-formal-plan.json")))
        require(digest(source) == digest(reference), "Original R9 plan or runtime differs")
        original_clear(original)
        cpu = isolated_cpu(original_root) if args.run else min(os.sched_getaffinity(0))
        repair = dict(original=ORIGINAL, code=code, case="A", seed=SEED,
                      rule="SMT NoOp for exact zero constraint columns only, refreshed every fit")
        plan = dict(reference, code=code, workers=1, seeds=[SEED], expected_calls=56,
                    new_arms={str(SEED): [ARM]}, recovery=repair,
                    calls_by_checkpoint={str(n): n-8 for n in NODES})
        c = Recovery(root/"caseA", physical, plan, read)
        c.original = original
        require(all(k.startswith(f"{SEED}/{ARM}/") for k in c.done), "Unexpected seed")
        print("REPAIR", repair, "path", root, "cpu", cpu, flush=True)
        if args.merge:
            merge(c, source, args.until)
        elif args.check:
            c.preflight(SEED, cpu, args.until)
            print("N8 PASSED, no solver calls", flush=True)
        else:
            if not x.settled(c, SEED, ARM, args.until):
                x.server.batch([c], [(c, SEED, ARM, c.trajectory, (SEED, cpu, args.until))], 1)
            require(not c.blocked, "Inspect the isolated recovery log")
            verify_recovery(c, args.until)
            print("VERIFIED REPAIR", SEED, args.until, flush=True)


if __name__ == "__main__":
    main()
