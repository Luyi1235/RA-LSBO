"""Recompute Case A diagnostic contrasts from the archived step tables. No solver."""
import csv
from statistics import mean
from pathlib import Path


def table(name):
    with (Path(__file__).parent/"offline"/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def brier(rows, model):
    return mean((float(r[model+"_p"])-int(float(r["actual"]) <= 0))**2 for r in rows)


def main():
    lift = table("lift")
    delta = sorted((abs(float(x["delta"])) for x in lift), reverse=True)
    print("completed, distinct, two largest absolute increments", len(lift),len({r["key"] for r in lift}),delta[:2])
    rows = table("posterior")
    print("posterior rows, maximum reproduction error",len(rows),
          max(abs(float(r["original_p"])-float(r["logged"])) for r in rows))
    for mode in ("response_full","response_masked"):
        late = [r for r in rows if r["mode"] == mode and int(r["i"]) >= 33 and r["actual"]]
        scores = ("original","no_z","residual")
        print(mode, len(late), "Brier", {k:brier(late,k) for k in scores})
        for seed in sorted({r["seed"] for r in late}):
            part = [r for r in late if r["seed"] == seed]
            print(seed,len(part),[round(brier(part,k),5) for k in scores])
    p = table("influence")
    for a,b in ((19,23),(19,32),(33,64),(57,64)):
        sub = [r for r in p if r["g"] and a<=int(r["i"])<=b]
        print(a,b,len(sub),"mean probability and posterior SD (m/s)")
        for j in (0,17,18,19):
            print(j, [mean(float(r["omit%d_%s"%(j,k)]) for r in sub) for k in ("p","sd")])
    v = table("joint")
    print("pairs, max absolute score error", len(v),max(float(r["score_error"]) for r in v))
    for group in (v,[r for r in v if r["seed"]=="1869184315"]):
        failures = [r for r in group if r["stall_violation"]=="True"]
        safer = [r for r in failures if r["other_safer"]=="True"]
        print("pairs, violations, higher predicted P, EI pivotal among those",
              len(group),len(failures),len(safer),sum(r["EI_pivotal"]=="True" for r in safer))
    print("paired flips omitting 18",sum(float(r["omit18_gap"]) < -1e-6 for r in v if r["omit18_gap"]))


if __name__ == "__main__":
    main()
