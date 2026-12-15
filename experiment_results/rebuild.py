"""Regenerate X-57 CSVs and check the paired comparisons. Python 3.9+, stdlib only."""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/Luyi1235/RA-LSBO"
SOURCES = {
    "direct": ("f01a6f89b3ee10d56b0c35aa99c7a89b7dca24df", "x57-multirisk-c97fa131ca"),
    "ablation": ("7df85e8212ed204d13dac7c03361ebbdeb4c3775", "x57-direct-ablation-faaf0dd0f6"),
    "boundary": ("e44453d01d2d519fbc164eaefb9317814cea132d", "x57-branch-boundary-b5d883e155"),
    "lookahead": ("8af53daf10ae791e58013e0a7a2c0875b2061f8e", "x57-lookahead-online-33eada1b72"),
    "original": ("ce3b3cfc380b7c925dc8108a36e79c59783f4b2e", "x57-cold-nested-four-fresh-20261211-210347"),
    "formal": ("fca0e5748b498bf40863374bd5318846ae784a13", "x57-formal320-fresh-20261130-140519"),
}
GROUPS = {
    "direct_ablation": {"direct": ["direct"], "ablation": ["no_partial_energy", "no_cross_branch", "no_risk_head"]},
    "direct_variants": {"direct": ["direct", "residual"], "original": ["n8_interval"],
                        "boundary": ["profile", "boundary"], "lookahead": ["precommit", "adaptive"]},
    "formal320": {"formal": ["ra_lsbo_energy_interval", "logcei_screened_online",
                              "scbo_screened_online", "mixed_variable_ga", "random_search"]},
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args])


def read(source, file):
    sha, folder = SOURCES[source]
    return json.loads(git("show", f"{sha}:results/{folder}/{file}.json"))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(base, other, limit):
    records = []
    for seed, x in base.items():
        y = other[seed]
        a, b = x["best_Wh"], y["best_Wh"]
        delta = None if a is None or b is None else b-a
        first, second = x["first_target"], y["first_target"]
        records.append(dict(seed=seed, reference=x["method"], comparator=y["method"],
                            ref_Wh=a, other_Wh=b, gain_Wh=delta,
                            gain_pct=None if delta is None else 100*delta/b,
                            ref_target=first, other_target=second,
                            earlier_capped=(second or limit+1)-(first or limit+1)))
    gains = [r["gain_Wh"] for r in records if r["gain_Wh"] is not None]
    stats = dict(reference=records[0]["reference"], comparator=records[0]["comparator"],
                 both_feasible=len(gains), wins=sum(g>1e-6 for g in gains),
                 ties=sum(abs(g)<=1e-6 for g in gains), losses=sum(g < -1e-6 for g in gains),
                 mean_gain_Wh=mean(gains), median_gain_Wh=median(gains),
                 mean_gain_pct=mean(r["gain_pct"] for r in records if r["gain_pct"] is not None),
                 mean_earlier_target=mean(r["earlier_capped"] for r in records))
    return records, stats


def export(out, group, sources, plans):
    methods = {arm: src for src in sources for arm in sources[src]}
    ref = next(iter(methods))
    seeds = plans[methods[ref]]["seeds"]
    steps = {"direct_ablation": [8,16,24,32,48,64], "direct_variants": [8,16,32,64],
             "formal320": [32,48,64,128,256,320]}[group]
    rows, averages, pairs, comparison = [], [], [], []
    last = {}
    for t in steps:
        by_method = {}
        for src in sources:
            summary = read(src, "summary_"+str(t))
            check(summary["status"] == "complete" and summary["checkpoint"] == t, (src,t))
            for arm in sources[src]:
                entries = [r for r in summary["results"] if r["arm"] == arm]
                check(len(entries)==len(seeds)==6 and {r["seed"] for r in entries}==set(seeds), (arm,t))
                by_method[arm] = {r["seed"]:r for r in entries}
        for arm, src in methods.items():
            batch = []
            for seed in seeds:
                r = by_method[arm][seed]
                check(r.get("available", r.get("evaluation")) == t, (seed, arm, t))
                e, f, h = r["best_Wh"], r["first_feasible"], r["first_target"]
                check((f is None)==(e is None) and (h is not None)==(e is not None and e<=47500), r)
                prev = last.get((seed,arm))
                if prev and prev["first_feasible"] is not None:
                    check(e is not None and e<=prev["best_Wh"] and f==prev["first_feasible"], r)
                if prev and prev["first_target"] is not None:
                    check(h==prev["first_target"], r)
                if t==steps[0]:
                    check(all(r[k]==by_method[ref][seed][k] for k in ["first_feasible","first_target","best_Wh"]), r)
                row = dict(checkpoint=t, seed=seed, method=arm, first_feasible=f, first_target=h, best_Wh=e,
                           initial_feasible=r.get("shared8_feasible",r.get("common8_feasible",r.get("initial_feasible"))),
                           archive=src)
                last[seed,arm] = row
                batch.append(row)
            rows.extend(batch)
            values = [r["best_Wh"] for r in batch if r["best_Wh"] is not None]
            averages.append(dict(checkpoint=t, method=arm, feasible_n=len(values),
                                 target_hits=sum(r["first_target"] is not None for r in batch),
                                 mean_target_capped=mean(r["first_target"] or t+1 for r in batch),
                                 median_target_capped=median(r["first_target"] or t+1 for r in batch),
                                 mean_best_Wh=mean(values), median_best_Wh=median(values)))
    ref_rows = {s:last[s,ref] for s in seeds}
    for arm in list(methods)[1:]:
        pr, stats = compare(ref_rows, {s:last[s,arm] for s in seeds}, steps[-1])
        if group=="direct_ablation":
            published = next(v for v in read("ablation","report")["paired_summary"] if v["variant"]==arm)
            for key in stats.keys()-{"reference","comparator"}:
                check(math.isclose(stats[key],published[key],abs_tol=1e-7), (arm,key))
        pairs.extend(pr)
        comparison.append(stats)
    for file, data in [("per_seed",rows),("checkpoints",averages),("paired",pairs),("comparison",comparison)]:
        write(out/group/(file+".csv"),data)
    print(group, len(rows), "checkpoint rows,", len(pairs), "paired outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--fetch",action="store_true",help="fetch missing snapshots from origin")
    args = parser.parse_args()
    check(not args.out.exists(), "Use a new output directory")
    manifest, plans = [], {}
    for name,(sha,folder) in SOURCES.items():
        if args.fetch and subprocess.call(["git","cat-file","-e",sha+"^{commit}"],stderr=subprocess.DEVNULL):
            git("fetch","--no-tags","--no-write-fetch-head","--depth=1","--filter=blob:none","origin",sha)
        p = plans[name] = read(name,"run_plan")
        report = read(name,"report")
        check(report["status"]=="complete" and p["target_Wh"]==47500, name)
        check(report["settled_total"]==report.get("expected_calls",p.get("expected_calls")), name)
        manifest.append(dict(archive=name, code_sha=p["code_sha"], result_sha=sha,
                             archive_url=f"{REPO}/tree/{sha}/results/{folder}"))
    for name in ["boundary","lookahead","ablation"]:
        for k in ("seeds","shared_hashes","initial_count","config_sha256","budget_setting",
                  "mean_switch","contract_id","end","stall_limit_mps","quarantine_abs_cl","quarantine_abs_delta"):
            check(plans[name][k]==plans["direct"][k], (name,k))
    check(plans["direct"]["shared_archive"]==SOURCES["original"][0], "shared archive")
    check(plans["direct"]["initial_count"]==8 and plans["direct"]["end"]==64, "Direct schedule")
    check(plans["formal"]["initial_count"]==32 and plans["formal"]["total_budget_per_arm"]==320, "Formal320 schedule")
    for group, sources in GROUPS.items():
        export(args.out, group, sources, plans)
    write(args.out/"sources.csv", manifest)


if __name__ == "__main__":
    main()
