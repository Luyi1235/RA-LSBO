"""Read-only audit of Formal320. Run from any checkout containing the archive.
python -B experiments/x57_mission_audit/audit.py --output NEW_DIRECTORY
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import subprocess

ARCHIVE = "fca0e5748b498bf40863374bd5318846ae784a13"
FOLDER = "results/x57-formal320-fresh-20261130-140519"
RA = "ra_lsbo_energy_interval"
NAMES = "DER ICA climb_1 climb_2 cruise decent Downleg Reserve_Climb Reserve_Cruise Reserve_Descent Baseleg".split()
ALT_FT = [0, 50, 500, 2500, 8012, 8012, 1000, 1000, 1500, 1500, 1000, 500]
MPH = 0.44704
SPEED = [(45,45), (45,50), (120*MPH,)*2, (96.426*MPH,)*2, (120.91*MPH,)*2,
         (120.91*MPH,110*MPH), (110*MPH,45), (120*MPH,)*2, (145*MPH,)*2,
         (110*MPH,)*2, (110*MPH,40)]


def blob(name):
    return subprocess.check_output(["git","show",f"{ARCHIVE}:{FOLDER}/{name}"])


def distance(i, t):
    # No wind. Integrate horizontal speed for linear-TAS, constant-rate segments.
    # This estimates path length, not net displacement. No sampled position vectors.
    a, b = SPEED[i]
    w = abs(ALT_FT[i+1]-ALT_FT[i])*.3048/t
    def integral(v):
        return .5*(v*math.sqrt(v*v-w*w)-w*w*math.log(v+math.sqrt(v*v-w*w)))
    if a == b:
        return t*math.sqrt(a*a-w*w)/1852
    return t*(integral(b)-integral(a))/(b-a)/1852


def main(output):
    plan=json.loads(blob("run_plan.json"))
    assert plan["distance_nmi"]==47.5 and plan["terminal_energy_cap_Wh"]==47000
    events=Counter()
    rows=[]
    best={}
    duration=None
    max_err=0.
    max_soc_jump=0.
    max_speed_err=0.
    for seed in plan["seeds"]:
        for line in gzip.decompress(blob(f"calls_{seed}.jsonl.gz")).splitlines():
            r=json.loads(line)
            if r["event"]!="settled":
                continue
            f=r["feedback"]
            assert r["charged"] and seed==r["seed"]
            events[f["outcome"]]+=1
            if f["completion"] is not True:
                continue
            m=r["worker_result"]["metrics"]
            assert m["cruise_distance_m"]==87970 and m["mission_end_altitude_m"]==152.4
            seg=m["mission_solver_segments"]
            aero=m["propulsion_research"]["segments"]
            assert [s["segment"] for s in seg]==[s["segment"] for s in aero]==NAMES
            assert all(s["converged"] and len(s["electrical_summary"])==1 for s in seg)
            buses=[s["electrical_summary"][0] for s in seg]
            times=[b["duration_s"] for b in buses]
            if duration is None:
                duration=times
            assert max(abs(a-b) for a,b in zip(duration,times))<1e-5
            for a,(v1,v2) in zip(aero,SPEED):
                v=a["airspeed_mps"]
                max_speed_err=max(max_speed_err,abs(v["min"]-min(v1,v2)),abs(v["max"]-max(v1,v2)))
            e=[b["terminal_energy_Wh"] for b in buses]
            soc=[1.]+[b["final_charge_soc"] for b in buses]
            max_soc_jump=max(max_soc_jump,max(abs(soc[i]-b["initial_charge_soc"]) for i,b in enumerate(buses)))
            F=f["objective_Wh"]
            E=m["terminal_energy_Wh"]
            max_err=max(max_err,abs(F-(m["initial_stored_energy_Wh"]-m["final_stored_energy_Wh"])),
                        abs(E-sum(e)),abs(F-E-m["battery_loss_energy_Wh"]))
            assert abs(f["constraints"]["usable_energy"]-(E/47000-1))<1e-8
            assert abs(f["constraints"]["soc"]-(.15-m["final_soc"]))<1e-7
            item=dict(seed=seed,arm=r["arm"],evaluation=r["evaluation"],candidate=r["candidate_id"],
                      stored_depletion_Wh=F,terminal_Wh=E,loss_Wh=m["battery_loss_energy_Wh"],
                      final_soc=m["final_soc"],mass_kg=m["propulsion_research"]["weight"]["configured_mission_mass_kg"],
                      phase_policy=m["propulsion_research"]["phase_policy"],segments=e)
            if f["usable"] and r["arm"] in ("shared",RA) and (seed not in best or F<best[seed]["stored_depletion_Wh"]):
                best[seed]=item
    assert sum(events.values())==8832 and len(best)==6
    assert max_speed_err<1e-5 and max_err<1e-3 and max_soc_jump<1e-7
    for i,s in enumerate(NAMES):
        a,b=SPEED[i]
        rows.append(dict(segment=s,alt_start_ft=ALT_FT[i],alt_end_ft=ALT_FT[i+1],
                         tas_start_mps=a,tas_end_mps=b,delta_t_s=duration[i],
                         horizontal_path_nmi=distance(i,duration[i]),
                         best6_mean_terminal_Wh=mean(r["segments"][i] for r in best.values())))
    summary=dict(archive=ARCHIVE,contract=plan["contract_id"],events=events,
                 max_energy_error_Wh=max_err,max_speed_endpoint_error_mps=max_speed_err,
                 max_charge_soc_jump=max_soc_jump,estimated_horizontal_nmi=sum(r["horizontal_path_nmi"] for r in rows),
                 path_through_downleg_nmi=sum(r["horizontal_path_nmi"] for r in rows[:7]),
                 reserve_path_nmi=sum(r["horizontal_path_nmi"] for r in rows[7:10]),
                 time_min=sum(duration)/60,mean_best={k:mean(r[k] for r in best.values()) for k in
                 ("stored_depletion_Wh","terminal_Wh","loss_Wh","final_soc","mass_kg")},best=best)
    output.mkdir(exist_ok=False,parents=True)
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    with (output/"segments.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k:v for k,v in summary.items() if k!="best"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args().output)
