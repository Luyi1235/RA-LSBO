"""Case A: verify existing rows in place, replay asks and resume two isolated seeds."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.x57_arch import recover320009 as prior
from experiments.x57_arch.recover320009 import (z, x, ARM, END, NODES, ORIGINAL, PREFIX,
                                               base, core, require, digest)

LAST = {130363: 24, 380041: 16}
COMPLETE = {130363: [9, 24], 380041: [14, 16]}
PRIOR = "731dd488a1d6ef19776bfc945244d82c1ab6257d"


def count(n):
    return sum(max(0, n-last) for last in LAST.values())


def check_original(folder, s):
    last = LAST[s]
    key = f"{s}/{ARM}"
    info = base.read(folder/"isolated.json")[key]
    text = (folder/f"{s}-{ARM}.log").read_text(errors="replace")
    require(f"Optimizer exited at N{last+1}." in info["message"]
            and "likelihood_eval.py" in text
            and text.rstrip().endswith("cannot reshape array of size 1 into shape (1,33)"),
            "Unexpected original exit")
    require({d.name for d in (folder/"tasks"/str(s)/ARM).iterdir() if d.is_dir()}
            == {f"{i:03d}" for i in range(9, last+1)}, "Missing prefix or competing original slot")


def check_suffix(tasks, s):
    folder = tasks/str(s)/ARM
    if not folder.exists():
        return
    entries = sorted(d for d in folder.iterdir() if d.is_dir())
    for i, d in enumerate(entries, LAST[s]+1):
        require(i <= END and d.name == f"{i:03d}", "Unexpected or discontinuous recovery suffix")
        if (d/"row.json").is_file():
            continue
        require(d == entries[-1], "Unsettled task before a later recovery slot")
        if not (d/"started.json").exists():
            require(all(f.name in ("selection.json", "request.json") for f in d.iterdir()),
                    "Unclear worker state. Inspect before resuming.")


def verify_pick(saved, pick):
    # Only the empty, newly introduced diagnostic field may differ.
    q = dict(pick["proposal"])
    require(q.pop("zero_constraints") == [] and dict(pick, proposal=q) == saved,
            "Changed historical proposal or rejection trace")


def validate_first(pick):
    q = pick["proposal"]
    require(q["n_complete"] == 2 and q["kpls_components"] == 1
            and q["native_surrogate_trained"] and q["zero_constraints"] == [prior.COLUMN],
            "Unexpected first post-repair fit")


class Checked(Exception):
    """Stop the check process before it can create a physical task."""


class Recovery(z.Campaign):
    def prefix(self, s):
        check_original(self.original, s)
        rows = {}
        for i in range(9, LAST[s]+1):
            row = z.run.verified(self.original, self.p, self.source, s, ARM, i)
            x.audit_row(self.source, row, s, ARM, i)
            z.audit_proposal(row["proposal"], i, "A", s, row["candidate_id"])
            rows[i] = row
        complete = [r for r in self.initial[s]+list(rows.values()) if r["feedback"]["completion"]]
        require([r["evaluation"] for r in complete] == COMPLETE[s] and all(
            r["feedback"]["constraint_kinds"][prior.COLUMN] == "exact" and
            r["feedback"]["constraints"][prior.COLUMN] == 0.0 for r in complete),
            "Different training history")
        core.pin(self.out/f"prefix-{s}.json", {str(i): digest(r) for i, r in rows.items()})
        return rows

    def preflight(self, s, cpu, end):
        check_suffix(self.tasks, s)
        self.saved[s] = self.prefix(s)
        super().preflight(s, cpu, end)

    def evaluate(self, s, arm, i, pick):
        require(self.p.case == "A" and s in LAST and arm == ARM and 9 <= i <= END, "Wrong task")
        if i <= LAST[s]:
            f = self.original/"tasks"/str(s)/arm/f"{i:03d}"
            verify_pick(base.read(f/"selection.json"), pick)
            return self.saved[s][i]
        check_original(self.original, s)
        if i == LAST[s]+1:
            validate_first(pick)
            key = self.p.space.key(self.p.candidate_class(**pick["candidate"]))
            z.audit_proposal(pick["proposal"], i, "A", s, key)
            core.pin(self.out/f"first-{s}.json", pick)
            print("REPLAY PASSED", s, "through", i-1, "next", i, key, flush=True)
            if self.check_only:
                raise Checked()
        require(not self.check_only, "No physics in check mode")
        return super().evaluate(s, arm, i, pick)

    def checkpoint(self, n):
        # A partial suffix cannot be published as a full trajectory.
        pass

    def resume(self, s, cpu, end):
        try:
            self.trajectory(s, cpu, end)
        except Checked:
            require(self.check_only, "Unexpected check exit")
            self.status(s, "replay_verified", next_slot=LAST[s]+1)
            return
        require(not self.check_only, "Missing check barrier")
        self.verify(s, end)

    def verify(self, s, end):
        check_suffix(self.tasks, s)
        rows = self.prefix(s)
        for i in range(LAST[s]+1, end+1):
            row = z.run.verified(self.out, self.p, self.plan, s, ARM, i)
            x.audit_row(self.plan, row, s, ARM, i)
            z.audit_proposal(row["proposal"], i, "A", s, row["candidate_id"])
            if i == LAST[s]+1:
                first = base.read(self.out/f"first-{s}.json")
                validate_first(first)
                require(first == base.read(self.tasks/str(s)/ARM/f"{i:03d}"/"selection.json"),
                        "Changed first selection")
            rows[i] = row
        require(len({r["candidate_id"] for r in self.initial[s]+list(rows.values())}) == end,
                "Repeated design")
        print("VERIFIED", s, end, "suffix", end-LAST[s], flush=True)


def merge(c, end):
    old = c.out.parent.parent/(PREFIX+"-recover-A320009")/"caseA"
    oldplan = base.read(old/"plan.json")
    expected = dict(c.source, code=PRIOR, workers=1, seeds=[prior.SEED], expected_calls=56,
                    new_arms={str(prior.SEED): [ARM]}, recovery=oldplan["recovery"],
                    calls_by_checkpoint={str(k): k-8 for k in NODES})
    require(digest(expected) == digest(oldplan), "Unexpected 320009 repair version or plan")
    prior.original_clear(c.original)
    # z.export revalidates each prior receipt against its own code/plan.
    first = base.read(old/"tasks"/str(prior.SEED)/ARM/"009"/"selection.json")
    validate_first(first)
    for s in z.SEEDS:
        if s not in LAST:
            folder = old if s == prior.SEED else c.original
            for i in range(9, end+1):
                path = folder/"tasks"/str(s)/ARM/f"{i:03d}"/"row.json"
                require(path.is_file(), f"Case A incomplete: {path}")
    for s in LAST:
        c.verify(s, end)
    dest = c.out.parent/"merged-caseA"
    dest.mkdir(exist_ok=True)
    merged = SimpleNamespace(out=dest, p=c.p, initial=c.initial, old_results=c.old_results,
                             plan=dict(c.source, recovery=[oldplan["recovery"], c.plan["recovery"]]))

    def source_at(s, i):
        if s == prior.SEED:
            return old, oldplan
        if s in LAST and i > LAST[s]:
            return c.out, c.plan
        return c.original, c.source

    for k in NODES:
        if k <= end:
            z.export(merged, k, source_at=source_at)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check", "run", "merge"):
        modes.add_argument("--"+mode, action="store_true")
    parser.add_argument("--until", type=int, choices=(32, 48, 64), default=END)
    for name in ("runs", "repository", "physical", "external-python"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    code = base.git("rev-parse", "HEAD")
    require(not base.git("status", "--porcelain", "--untracked-files=no"), "Tracked changes")
    base.PHYSICAL = args.physical.resolve()
    os.environ["X57_R9_PHYSICAL"] = str(base.PHYSICAL)
    base.verify_base()
    parent = args.runs.resolve()
    original = parent/PREFIX/"caseA"
    root = parent/(PREFIX+"-recover-midrun-A")
    root.mkdir(parents=True, exist_ok=True)
    with x.locked(root/"coordinator.lock"):
        read = z.archive(args.repository)
        source = base.read(original/"plan.json")
        p, reference = z.make_plan(base.PHYSICAL, "A", ORIGINAL, args.external_python,
                                   json.loads(read("plans/caseA-formal-plan.json")))
        require(digest(source) == digest(reference), "Original runtime or plan differs")
        repair = dict(original=ORIGINAL, code=code, case="A", last_original={str(s): n for s,n in LAST.items()},
                      rule="731dd488a1 exact-zero constraint guard, original receipts through last_original")
        plan = dict(source, code=code, workers=2, seeds=list(LAST), expected_calls=count(END),
                    new_arms={str(s): [ARM] for s in LAST}, recovery=repair,
                    calls_by_checkpoint={str(n): count(n) for n in NODES})
        c = Recovery(root/"caseA", p, plan, read)
        c.source, c.original, c.check_only, c.saved = source, original, args.check, {}
        allowed = {f"{s}/{ARM}/{i:03d}" for s in LAST for i in range(LAST[s]+1, END+1)}
        require(c.done <= allowed, "Unexpected recovery tasks")
        if args.merge:
            merge(c, args.until)
            return
        affinity = base.read(original.parent/"affinity.json")
        require(len(affinity) == len(set(affinity.values())) == 40, "Invalid original CPU map")
        jobs = []
        for s in LAST:
            cpu = affinity[f"A/{s}"]
            require(cpu in os.sched_getaffinity(0), "CPU not available")
            if args.run and all(f"{s}/{ARM}/{i:03d}" in c.done for i in range(LAST[s]+1, args.until+1)):
                c.verify(s, args.until)
            else:
                jobs.append((c, s, ARM, c.resume, (s, cpu, args.until)))
        x.server.batch([c], jobs, 2)
        require(not c.blocked, "Inspect isolated recovery log. Other seed was independent.")
        print("CHECK PASSED, no physical calls" if args.check else "BOTH VERIFIED", flush=True)


if __name__ == "__main__":
    main()
