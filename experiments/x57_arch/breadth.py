"""P0.12. Three separate feasibility definitions on one fixed hardware triplet per block."""
from statistics import median

from .domain import TIP, DEP, DUAL, LAYOUTS, mass


def compare(cells):
    by = {(v["block"], v["layout"]): v for v in cells}
    mass.require(len(by) == len(cells) == 216 and all(v["variant"] == "ref" for v in cells),
                 "Expected 72 nominal triplets")
    summary, details = {}, []
    for rule in ("official_usable", "common_screen", "screened"):
        panel = []
        for k in range(1, 73):
            t, l, u = rows = [by[k, f] for f in LAYOUTS]
            mass.require(len({r["payload_kg"] for r in rows}) == 1 and
                         all(not r[rule] or (r["kg_per_kWh"] or 0.) > 0 for r in rows),
                         "Mismatched payload or invalid efficiency")
            tip, dep, dual = [r["kg_per_kWh"] if r[rule] else None for r in rows]
            best = max((x for x in (tip, dep, dual) if x is not None), default=None)
            panel.append(dict(rule=rule, block=k, group=u["group"], coordinate=u["coordinate"],
                              payload_kg=u["payload_kg"], p09_i=u["i"], tip_eta=tip, dep_eta=dep,
                              dual_eta=dual, tip_pass=t[rule], dep_pass=l[rule], dual_pass=u[rule],
                              dual_gap_pct=100*(1-dual/best) if dual else None,
                              dual_vs_tip_pct=100*(dual/tip-1) if dual and tip else None,
                              dual_outcome=u["outcome"], dual_verdict=u["verdict"],
                              dual_other_violations=u["other_violations"]))
        both = [r["dual_vs_tip_pct"] for r in panel if r["dual_vs_tip_pct"] is not None]
        gaps = [r["dual_gap_pct"] for r in panel if r["dual_gap_pct"] is not None]
        summary[rule] = dict(blocks=len(panel), dual=len(gaps), tip=sum(r["tip_pass"] for r in panel),
                             dep=sum(r["dep_pass"] for r in panel),
                             dual_without_tip=[r["block"] for r in panel if r["dual_pass"] and not r["tip_pass"]],
                             tip_without_dual=[r["block"] for r in panel if r["tip_pass"] and not r["dual_pass"]],
                             both=len(both), dual_beats_tip=sum(x > 0 for x in both),
                             median_dual_vs_tip_pct=median(both) if both else None,
                             dual_within_03=sum(g <= 3.+1e-10 for g in gaps),
                             median_dual_gap_pct=median(gaps) if gaps else None)
        details.extend(panel)
    return summary, details
