"""R9 Case B supplement. Run only A1 with complete observations, never the original arms."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.x57_arch import run, server_r9 as server
from experiments.x57_arch.policies import COMPLETE
from experiments.x57_arch.run import (ARMS, END, INITIAL, METHOD, NODES, SEEDS, analysis,
                                      base, core, require, sha256)
from experiments.x57_five_method_paper.durable import locked

WORKERS = 6
ARCHIVE = ROOT / "results/r9-final/case-b-ablation-old-a1" / (server.REFERENCE + "-n64")
REFERENCE_SHA = "c31d3a92a5a05eb17d9d0b867479650a9b2fae97"
HASHES = {
    "calls.jsonl.gz": "9324f122b492cd4be4d6e0853e983176db8cd3e0b0febc0dbf2a8637e76ce369",
    "plan.json": "7dfe9ebd5a84e6a66d3ba44c05ac76086fe50150bc0c7d4c79fbdc12107e499d",
    "report.json": "95803b8be5e8db76f66f7d3654966bb686674da4fc2f30e1b5d2f21c01becabd",
    "raw_checkpoints.csv": "e97d896c9525396cd808940ce55e6d61eaaae1d7725ec51c9f85c5b33a540481",
}


def calls(n):
    return len(SEEDS) * (n - INITIAL)


def make_plan(physical, code):
    p = run.Problem(physical, "unused", "B", revision=run.R3)
    run.r4.enable(p, r9=True)
    # Obtain the exact Case B installation, roster and scoring settings without a new shared stage.
    plan = run.plan_for(p, code, "external", WORKERS)
    plan.update(stage="ablation_new_a1", arms=(COMPLETE,), expected_calls=calls(END),
                method_labels={COMPLETE: "A1 (complete observations only)"},
                reference_code=server.SOURCE, reference_commit=REFERENCE_SHA,
                reference_sha256=HASHES["calls.jsonl.gz"], shared_calls_reused=len(SEEDS)*INITIAL,
                calls_by_checkpoint={str(n): calls(n) for n in NODES})
    require(run.r4.valid_study(plan) and plan["dispatch_cap_Wh"] == 47000, "Wrong R9 policy")
    return p, plan


def read_reference(plan):
    for name, expected in HASHES.items():
        require(sha256(ARCHIVE / name) == expected, "Changed N64 reference " + name)
    # Checks all settlements and study settings. Retain only shared rows and RA for pairing.
    return server.read_archive(ARCHIVE.parent, END, plan)


def check_learning(history):
    """Enforce the complete-only learning view independently of charged position."""
    exact = 0
    for i, row in enumerate(history, 1):
        require(row["evaluation"] == i and row["charged"] is True, "Unexpected ledger order")
        if i > INITIAL:
            q = row["proposal"]
            require(row["arm"] == COMPLETE and q["training_rows"] == exact
                    and q["charged_before"] == i-1, "A1 training history mismatch")
            if exact:
                require(q["risk_training_rows"] == exact and not q["engineering_energy_fit"]["n_prefix"],
                        "A1 included censored evidence")
            else:
                require(row["phase"] == "screened_cold", "Expected screened cold start")
        exact += int(row["feedback"]["completion"] is True)


def combined(stats, source, n):
    """Copy only A2/A3 summaries. The old A1 never enters the new four-arm table."""
    result = list(stats)
    for row in source:
        if row["arm"] in ARMS[2:] and int(row["n"]) <= n:
            r = dict(row, seed=int(row["seed"]), n=int(row["n"]))
            r["best_value"] = float(r["best_value"]) if r["best_value"] else None
            result.append(r)
    expected = {(s, a, k) for s in SEEDS for a in server.ABLATION for k in NODES if k <= n}
    require(len(result) == len(expected) and
            {(v["seed"], v["arm"], v["n"]) for v in result} == expected, "Unpaired supplement")
    return result


class Supplement(run.Campaign):
    def __init__(self, out, plan, p):
        require(tuple(plan["arms"]) == (COMPLETE,) and plan["workers"] == WORKERS, "Wrong schedule")
        self.reference = read_reference(plan)
        out.mkdir(parents=True, exist_ok=True)
        super().__init__(out, plan, p, None, False)
        self.comparison = ARCHIVE
        core.pin(out / "plan.json", plan)
        require(self.isolate and all(key.split("/")[1] == COMPLETE for key in self.done),
                "Unexpected prior tasks")

    def read_start(self, s):
        self.initial[s] = [self.reference[s, "shared", i] for i in range(1, INITIAL+1)]

    def evaluate(self, s, arm, i, pick):
        require(s in SEEDS and arm == COMPLETE and INITIAL < i <= END, "Attempt to repeat a reference")
        return super().evaluate(s, arm, i, pick)

    def read_paid(self, root, s, arm, n):
        if arm == METHOD:
            return [self.reference[s, METHOD, i] for i in range(INITIAL+1, n+1)]
        rows = super().read_paid(root, s, arm, n)
        check_learning(self.initial[s] + rows)
        return rows

    def save(self, n, report, rows, files):
        require(len(rows) == calls(n) and all(r["arm"] == COMPLETE for r in rows), "Wrong new-call count")
        with (ARCHIVE / "raw_checkpoints.csv").open(encoding="utf-8", newline="") as stream:
            raw = list(csv.DictReader(stream))
        for prefix, source in (("", base.read(ARCHIVE / "report.json")["summary"]), ("raw_", raw)):
            stats = combined(files[prefix + "checkpoints.csv"], source, n)
            files[prefix + "four_arm_checkpoints.csv"] = stats
            files[prefix + "four_arm_paired.csv"] = analysis.pairs(stats, "B")
        report.update(reference_commit=REFERENCE_SHA, new_arm=COMPLETE, archived_arms=[METHOD, *ARMS[2:]],
                      shared_calls_reused=len(SEEDS)*INITIAL, excluded_arm=ARMS[1])
        super().save(n, report, rows, files)
        folder = self.out / f"{self.out.name}-n{n}"
        names = sorted(["plan.json", "report.json", "calls.jsonl.gz", *files])
        (folder / "SHA256SUMS.txt").write_bytes(
            "".join(f"{sha256(folder / k)}  {k}\n" for k in names).encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate archive, environment and synthetic probes")
    mode.add_argument("--run", action="store_true", help="Start or resume the six new A1 trajectories")
    mode.add_argument("--summarize", action="store_true", help="Verify completed results without dispatch")
    parser.add_argument("--until", type=int, choices=NODES, default=END)
    parser.add_argument("--physical", type=Path, default=base.PHYSICAL)
    parser.add_argument("--runs", type=Path, default=core.HOME / "runs")
    args = parser.parse_args(argv)
    print(json.dumps(dict(case="B", arm=COMPLETE, workers=WORKERS, threads_per_job=1, seeds=SEEDS,
                          shared_reused=len(SEEDS)*INITIAL, until=args.until, new_calls=calls(args.until),
                          dispatch_cap_Wh=47000)), flush=True)
    if not (args.run or args.check or args.summarize):
        return
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    p, plan = make_plan(base.PHYSICAL, code)
    out = args.runs.resolve() / f"x57-arch-b-new-a1-{code[:10]}-r9"
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / "coordinator.lock"):
        print("OUTPUT", out, flush=True)
        campaign = Supplement(out, plan, p)
        if not args.summarize:
            campaign.check(COMPLETE)
            print("VERIFIED_NEW_A1_PREFLIGHT", REFERENCE_SHA, flush=True)
        if not args.check:
            server.execute([campaign], WORKERS, args.until, args.summarize)
            print("VERIFIED_NEW_A1", args.until, calls(args.until), flush=True)


if __name__ == "__main__":
    main()
