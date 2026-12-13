"""Refit stall posteriors for recorded selections, varying only the label at 18.
Needs the two archive commits in a local clone. No simulation or new proposals.
"""
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.x57_case_c_payload.prepare import FROZEN
from ra_lsbo.x57_live import X57LiveProblem
import torch

SEED = 1869184315
INIT = "ce3b3cfc380b7c925dc8108a36e79c59783f4b2e:results/x57-cold-nested-four-fresh-20261211-210347"
PILOT = "d6472083d4b6463e653b6a0b6723f3c5de7e91ab:results/x57-response-risk-fixed-20261212-210217"


def history(ref, arm):
    blob = subprocess.check_output(["git", "show", ref + f"/calls_{SEED}.jsonl.gz"], cwd=ROOT)
    rows = [r for r in map(json.loads, gzip.decompress(blob).splitlines())
            if r["arm"] == arm and r["event"] == "settled"]
    return sorted(rows, key=lambda r: r["evaluation"])


def replay(work):
    problem = X57LiveProblem(FROZEN, HERE.parent / "x57_case_c_payload/config.json", work)
    from lsbo.representation import Representation
    from lsbo.surrogate import fit_gp
    rep = Representation(problem.space, SEED)
    rows = history(INIT, "shared")[:8] + history(PILOT, "response_full")
    assert [r["evaluation"] for r in rows] == list(range(1, 65))
    report = json.loads((HERE/"probe.json").read_text())
    label = {r["span"]: r["powered_stall_constraint"] for r in report["results"][1]["grids"]}
    assert report["verified"] and report["results"][1]["i"] == 18
    assert abs(rows[17]["feedback"]["constraints"]["stall_speed"]-label[48])<1e-6
    known, ids, margins, obs, data = [], [], [], [], []
    for r in rows:
        i = r["evaluation"]
        c = problem.candidate_class(**r["candidate"])
        f = r["feedback"]
        if i >= 9 and i % 8 == 1:
            rep.fit(obs, 60 if i == 9 else 20)
            with torch.no_grad():
                z = rep.model.encode(rep.grammar)[0]
                low = z.min(0).values-.5
                scale = z.max(0).values+.5-low
        if i >= 19:
            x = rep.features(known+[c])
            x[:,28:] = (x[:,28:]-low)/scale
            rec = dict(i=i, key=r["candidate_id"], observed_g=f["constraints"]["stall_speed"],
                       archived=r["proposal"]["prediction"]["engineering_probabilities"]["stall_speed"])
            for span, g in label.items():
                y = torch.tensor(margins,dtype=torch.double)
                y[ids.index(18)] = g
                sd = y.std().clamp_min(1e-6)
                model = fit_gp(x[:-1], ((y-y.mean())/sd).unsqueeze(-1), 45, name="stall_speed")
                with torch.no_grad():
                    p = model.posterior(x[-1:])
                    mu = p.mean*sd+y.mean()
                    sigma = p.variance.sqrt()*sd
                    rec["prob_"+str(span)] = torch.special.log_ndtr(-mu/sigma).exp().item()
                    rec["sd_"+str(span)] = sigma.item()
            assert abs(rec["archived"]-rec["prob_48"])<1e-5
            data.append(rec)
        if f["completion"]:
            known.append(c)
            ids.append(i)
            margins.append(f["constraints"]["stall_speed"])
        obs.append(SimpleNamespace(candidate=c, result=SimpleNamespace(objective=f["objective_Wh"],
                             has_objective=lambda f=f: f["completion"] is True)))
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        data = replay(Path(tmp))
    with Path(sys.argv[1]).open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
