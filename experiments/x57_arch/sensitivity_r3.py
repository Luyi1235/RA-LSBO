"""Static transfer and load sensitivity. No simulated labels enter a real optimization."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.x57_case_c_payload.prepare import FROZEN
from . import domain, hardware
from .review_r2 import LEDGER, value
from ra_lsbo.x57_energy_stop import DISPATCH_WH, prefix_energy

ATLAS="5f4937b11fd03c978c2b635fe607d4fd802cb6129b9a350b5e47f2453754c3c1"


def read(folder,sha):
    path=folder/"calls.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError("Wrong development archive")
    return map(json.loads,gzip.open(path))


def bridges(folder):
    pairs=defaultdict(dict)
    for r in read(folder,ATLAS):
        if not r["feedback"]["completion"]:
            continue
        d=r["candidate"]["discrete"]
        c=r["candidate"]["continuous"].copy()
        p=c.pop("payload_kg")
        key=(d["prop_layout"],json.dumps([d,c],sort_keys=True))
        pairs[key][p]=np.array([r["worker_result"]["metrics"]["terminal_energy_Wh"],
                                r["feedback"]["constraints"]["stall_speed"]])
    for layout in domain.LAYOUTS:
        slopes=[(v[61.5]-v[41.])/20.5 for k,v in pairs.items()
                if k[0]==layout and 41. in v and 61.5 in v]
        print(layout,len(slopes),"median Wh/kg and (m/s)/kg",np.median(slopes,axis=0))


def transfer(rows):
    p=domain.Problem(FROZEN,"unused",revision=domain.R3)
    hardware.enable_motor_screen(p)
    geometry=p.config["geometry"]
    target=.97*max(map(value,rows))
    blockers=Counter()
    delta=[]
    for r in rows:
        x=r["candidate"]
        if x["discrete"]["prop_layout"]!=domain.DEP or value(r)<target:
            continue
        c=dict(x["continuous"],lift_total_N=420.,tip_prop_diameter=domain.R3_DIAMETER,
               tip_prop_rpm=2900.,lift_rpm=5900.,lift_diameter=.45,lift_spread=.70)
        c.pop("climb_command",None)
        d=dict(x["discrete"],prop_layout=domain.DUAL,lift_count=4,lift_blades=4,blade_count=2)
        pt=p.space.canonical(p.candidate_class(c,d))
        y=pt.to_dict()
        blockers.update(k for k,v in domain.layout(y,geometry,domain.R2)[2].items() if v>0.)
        if max(p.problem.precheck(pt).values())<=0:
            new=hardware.installation(domain.installed(y,geometry,domain.R3),y,hardware.envelope_model(y))
            delta.append(new["delta_kg"]-domain.installed(x,geometry,domain.R3)["delta_kg"])
    print("R2 geometry blockers",dict(blockers),"R3 static passes",len(delta),"median extra kg",median(delta))


def sensitivity(rows):
    bank=[]
    for r in rows:
        if not 9.5<=r["candidate"]["continuous"]["wing_area"]<=14. or r["payload_kg"]<41.:
            continue
        energy,_=prefix_energy(r["worker_result"]["metrics"]["mission_solver_segments"])
        floor=max(0.,40.-r["hardware"]["mass"]["main"]["motor_kg"])
        bank.append((r,energy,floor))
    for top in (61.5,82.,102.5,123.):
        for price in (19,22,25):
            usable=0
            high=Counter()
            for r,energy,floor in bank:
                fraction=(r["payload_kg"]-41.)/20.5
                extra=(top-61.5)*fraction+floor
                if (value(r) and r["feedback"]["constraints"]["stall_speed"]+.012*extra<=0
                        and energy+price*extra<=DISPATCH_WH):
                    usable+=1
                    if fraction>.999:
                        high[r["candidate"]["discrete"]["prop_layout"]]+=1
            print("upper kg, Wh/kg, total, near-upper passes",top,price,usable,[high[k] for k in domain.LAYOUTS])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("atlas",type=Path)
    args=parser.parse_args()
    bridges(args.atlas)
    rows=list(read(args.archive,LEDGER))
    transfer(rows)
    sensitivity(rows)
