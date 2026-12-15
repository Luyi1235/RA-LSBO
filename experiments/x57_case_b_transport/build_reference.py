"""Maintainers only. Extract fixed 41 kg controls from two existing Git archives."""
import gzip
import io
import json
from pathlib import Path
import subprocess

from experiments.x57_case_c_payload.prepare import inputs
from ra_lsbo.x57_residual import screened

FORMAL = ("fca0e5748b498bf40863374bd5318846ae784a13", "x57-formal320-fresh-20261130-140519")
COLD = ("ce3b3cfc380b7c925dc8108a36e79c59783f4b2e", "x57-cold-nested-four-fresh-20261211-210347")
HERE = Path(__file__).resolve().parent


def extract(batch, seed, names):
    archive = f"{batch[0]}:results/{batch[1]}/calls_{seed}.jsonl.gz"
    raw = subprocess.check_output(["git", "show", archive])
    found = {}
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in stream:
            a = json.loads(line)
            key = a["task_id"]
            if a["event"] != "settled" or key not in names:
                continue
            m = a["worker_result"]["metrics"]
            if key in found or m["mission_profile"] != inputs()[2]["mission"]:
                raise ValueError(key)
            f = screened(a)["feedback"]
            bound = m.get("engineering_energy_stop", {}).get("terminal_energy_lower_Wh")
            found[key] = dict(source=key, archive=batch[0], seed=seed, candidate=a["candidate"],
                              candidate_id=a["candidate_id"], response_sha256=a["response_sha256"],
                              feedback=f, terminal_Wh=m.get("terminal_energy_Wh"),
                              terminal_lower_Wh=bound, final_soc=m.get("final_soc"),
                              stratum=names[key])
    return [found[k] for k in names]


def main():
    rows, refs, _ = inputs()
    data = []
    for seed in sorted({r["seed"] for r in rows}):
        data += extract(FORMAL, seed, {r["task_id"]: r["stratum"] for r in rows if r["seed"] == seed})
    for r, d in zip(rows, data):
        if r["response_sha256"] != d["response_sha256"] or refs[r["task_id"]]["candidate_id"] != d["candidate_id"]:
            raise ValueError(r["task_id"])
    for seed in (501936311, 181639355, 1869184315, 797180914, 1232260920, 1724765496):
        data += extract(COLD, seed, {f"{seed}/shared/{i:03d}": "cold" for i in (1, 2)})
    (HERE/"reference.json").write_bytes((json.dumps(data, indent=1, sort_keys=True, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
