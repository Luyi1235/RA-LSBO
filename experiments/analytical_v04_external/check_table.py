"""Export preflight evidence only. No new task or consumption of future outcomes."""
import csv
from itertools import islice
import json
from run import ARMS, ROOT, RUNS, SEEDS, ARM


def export():
    table = []
    for s in SEEDS:
        with (ROOT/f"logs/{s}-RA.jsonl").open() as f:
            data = [json.loads(line) for line in islice(f,8)]
        for a in ARMS:
            path = RUNS/"checks"/f"{s}-{a}.log"
            result = json.loads(path.read_text().splitlines()[-1])
            row = dict(seed=s,arm=a,completed=sum(r["complete"] for r in data),
                       feasible=sum(r["feasible"] for r in data),test="",result="",candidate_digest="")
            if a==ARM:
                if result["seed"]!=s or result["valid"]!=row["completed"]:
                    raise ValueError(path)
                row.update(test="N8", result="fitted" if result["trained"] else "native cold start")
            elif "precheck" in result:
                status = "duplicate" if result["duplicate"] else (
                    "rejected" if result["precheck"]["engineering"] else "admissible")
                row.update(test="first native output",result=status,candidate_digest=result["first"])
            else:
                row.update(test="screened proposal",result=result.get("fallback") or "admissible",
                           candidate_digest=result["first"])
            table.append(row)
    with (RUNS/"preflight.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
        w.writeheader()
        w.writerows(table)


if __name__=="__main__":
    export()
