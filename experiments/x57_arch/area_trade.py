"""P0.15. Fixed payload, matched wing areas and equal candidate counts per architecture."""
from copy import deepcopy
from pathlib import Path
from statistics import mean, median

from ra_lsbo.budget import digest
from . import atlas, domain, hardware, liftmap, recheck, refinement as q

TIP, DEP, DUAL = domain.LAYOUTS
require = q.require
SOURCE = "fc9cf90ba39f8f55af993c748d5ff5f83871f390"
CODE = "a8b48d93e7b6bfe905fa8d1cc2c57cb8276d1820"
FOLDER = "x57-arch-b-liftmap-a8b48d93e7-n72"
MANIFEST = "f7072b66f68e8422564d26727d6a592f9d15010504a89db61c68bc70d90da9f7"
ANCHORS = (22, 34, 40, 66)
OFFSETS = (.3, -.4, 0., .8)
PROFILES = {
    TIP: (("nominal", {}), ("two_blades", dict(blade_count=2)), ("small", atlas.SMALL)),
    DEP: (("nominal", {}), ("four", dict(propeller_count=4)), ("inboard", dict(prop_span_spacing=.64))),
    DUAL: (("nominal", {}), ("compact4", dict(lift_diameter=.45)), ("compact8", dict(lift_diameter=.45, lift_count=8)))}
TOTAL = len(ANCHORS)*len(OFFSETS)*9
COUNT = TOTAL - len(ANCHORS)*3
SPEC = dict(source=SOURCE, manifest=MANIFEST, anchors=ANCHORS, offsets=OFFSETS, profiles=PROFILES,
            primary="all_five_grids_at_both_10_and_12", baseline="all_five_grids_at_8",
            controls=liftmap.SPEC, diagnostic_only=True, payload_kg=61.5)


def replay(p, home):
    from .review_p09 import read_archive, compare_tables
    files, rows, plan, report = read_archive(72, Path(home)/"runs"/FOLDER[:-4], FOLDER, SOURCE, MANIFEST)
    require(plan["code"] == report["code"] == CODE and not report["replay_drift"], "Unexpected P0.14")
    base = liftmap.controls(plan, p, home)
    result, tables = liftmap.summarize(plan, p, base, rows)
    require(all(digest(report[k]) == digest(v) for k, v in result.items()), "P0.14 report mismatch")
    compare_tables(files, {**tables, **recheck.diagnostics(rows)})
    return plan, rows, tables


def review(rows, tables):
    cells = tables["matrix.csv"]
    groups = {(v["block"], v["layout"]): (v, r) for v, r in zip(cells, rows) if v["variant"] == "ref"}
    def segment(r):
        return {s["segment"]: s["electrical_summary"][0]["terminal_energy_Wh"]
                for s in r["worker_result"]["metrics"]["mission_solver_segments"]}
    diffs, gaps = [], []
    for k in liftmap.BLOCKS:
        (u, ur), (d, dr) = groups[k, DUAL], groups[k, DEP]
        left, right = segment(ur), segment(dr)
        require(left.keys() == right.keys(), "Segment coverage")
        diffs.append({s: left[s]-right[s] for s in left})
        gaps.append({col: u[col]-d[col] for col in ("mission_kg", "terminal_Wh", "stored_Wh")})
    paired = [v for v in tables["paired_angles.csv"] if v["alpha_deg"] == 10 and v[DUAL+"_pass"] and v[DEP+"_pass"]]
    changes = [v for v in tables["transfer.csv"] if v["variant"] == "ref" and v["primary"] and v["robust_new"]
               and v["layout"] == DUAL]
    by_angle = tables["angles.csv"]
    return dict(official={f: sum(groups[k, f][0]["official_usable"] for k in liftmap.BLOCKS) for f in domain.LAYOUTS},
                mean_gap={s: mean(r[s] for r in gaps) for s in gaps[0]},
                mean_segment_Wh={s: mean(r[s] for r in diffs) for s in diffs[0]},
                paired_10=len(paired), median_gap_pct=median(100*(1-v[DUAL+"_kg_per_kWh"]/v[DEP+"_kg_per_kWh"])
                                                         for v in paired),
                changes=[dict(block=v["block"], margin_10=v["margin_10"], margin_12=v["margin_12"],
                              old=next(g["grid_verdict"] for g in by_angle if g["i"] == v["i"]
                                       and g["primary"] and g["alpha_deg"] == 8)) for v in changes])


def build(plan, p, home):
    require(plan["stage"] == "area" and p.case == "B" and not plan["arms"], "Case B diagnostic only")
    from . import exposure
    original = dict(plan, stage="breadth")
    exposure.build(original, p, home)
    import json
    points = json.loads(exposure.read(home, "plan.json"))["rosters"]["0"]["points"]
    plan.update(seeds=[0], initial=0, total_budget=COUNT, expected_calls=COUNT, checkpoints=[COUNT],
                direction="diagnostic", blocks=[], slots=[], rosters={"0": dict(points=[])},
                area_trade=SPEC, reuse=[], refinement=q.SPEC)
    for anchor in ANCHORS:
        for offset in OFFSETS:
            block = deepcopy(original["blocks"][anchor-1])
            wing = block["wing"]
            require(wing["payload_kg"] == 61.5, "Payload mismatch")
            wing["wing_area"] = round(wing["wing_area"] + offset, 6)
            block.update(anchor=anchor, offset=offset)
            plan["blocks"].append(block)
            k = len(plan["blocks"])
            for j in range(3):
                for idx, family in enumerate(domain.LAYOUTS):
                    label, changes = PROFILES[family][j]
                    x = deepcopy(points[3*(anchor-1)+idx])
                    x["continuous"]["wing_area"] = wing["wing_area"]
                    for name, value in changes.items():
                        x["discrete" if name in x["discrete"] else "continuous"][name] = value
                    variant = "ref" if j == 0 else "envelope"
                    meta = dict(anchor=anchor, offset=offset, profile=label)
                    if not j and not offset:
                        plan["reuse"].append(dict(meta, block=k, layout=family, physical_id=atlas.identity(x, "ref")))
                        continue
                    q.add(plan, p, x, k, family, variant)
                    plan["slots"][-1].update(meta, liftmap=True, area_trade=True)
    require(len(plan["slots"]) == COUNT and len(plan["reuse"]) == TOTAL-COUNT and
            len({s["physical_id"] for s in plan["slots"]+plan["reuse"]}) == TOTAL, "Duplicate design")


def controls(plan, p, home):
    prior, rows, tables = replay(p, home)
    require(digest(plan["area_trade"]) == digest(SPEC) and plan["direction"] == "diagnostic" and
            all(digest(prior[k]) == digest(plan[k]) for k in ("config", "assumptions", "variables", "section_tc")),
            "Physical contract mismatch")
    known = {s["physical_id"]: (r, c) for s, r, c in zip(prior["slots"], rows, tables["matrix.csv"])}
    for i, s in enumerate(plan["slots"], 1):
        x = plan["rosters"]["0"]["points"][i-1]
        t = atlas.task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), plan, i)
        require(s["physical_id"] not in known and
                hardware.check_task(t, domain.installed(x, p.config["geometry"])) == t["installed"],
                "Repeated P0.14 evaluation or bad hardware")
    reused = []
    for s in plan["reuse"]:
        r, c = known[s["physical_id"]]
        require((c["block"], c["layout"], c["variant"]) == (s["anchor"], s["layout"], "ref")
                and c["wing_area"] == plan["blocks"][s["block"]-1]["wing"]["wing_area"], "Unmatched control")
        reused.append((r, c, s))
    return reused


def install(task, audit):
    slot = task["atlas_probe"]
    require(slot["area_trade"] and slot["anchor"] in ANCHORS and slot["offset"] in OFFSETS
            and task["payload_kg"] == 61.5, "Unexpected area probe")
    liftmap.install(task, audit, blocks=range(1, len(ANCHORS)*len(OFFSETS)+1))


def observation(r, cell, slot, source):
    q.installation(r)
    out = dict(source=source, i=cell["i"], block=slot["block"], anchor=slot["anchor"], offset=slot["offset"],
               profile=slot["profile"], layout=cell["layout"], wing_area=cell["wing_area"],
               physical_id=cell["physical_id"], stored_Wh=cell["stored_Wh"], kg_per_kWh=cell["kg_per_kWh"],
               mission_kg=cell["mission_kg"], official=cell["official_usable"], outcome=cell["outcome"],
               status=cell["status"], other_violations=cell["other_violations"], margin_8=None,
               margin_10=None, margin_12=None, pass_8=None, pass_10=None, pass_12=None, joint=None)
    if cell["status"] != "ok":
        if cell["status"] == "mission_incomplete":
            out.update(pass_8=False, pass_10=False, pass_12=False, joint=False)
        return out, [], []
    m = r["worker_result"]["metrics"]
    raw = m["shadow_current" if cell["layout"] == DUAL else "survey_common"]
    for mode in (("common", "current") if cell["layout"] == DUAL else ("common",)):
        q.refined(raw, mode)
    if m.get("angle_transfer", {}).get("status") != "ok":
        out["status"] = "error"
        return out, [], []
    detail, summary = liftmap.analyze(r, cell)
    primary, = [v for v in summary if v["primary"]]
    if primary["comparable"]:
        out.update({k: primary[k] for k in ("margin_8", "margin_10", "margin_12", "pass_8", "pass_10", "pass_12")})
        out["joint"] = primary["pass_10"] and primary["pass_12"]
    elif cell["other_violations"] or (cell["max_aux_load_fraction"] or 0.) > 1.:
        out.update(pass_8=False, pass_10=False, pass_12=False, joint=False)
    else:
        out["status"] = "unresolved"
    for v in detail + summary:
        v.update(source=source, block=slot["block"], anchor=slot["anchor"], profile=slot["profile"])
    return out, detail, summary


def compare(records):
    """Per geometry and layout, compare the best eligible result over the same 12 trials."""
    require(len({v["physical_id"] for v in records}) == len(records) == TOTAL, "Incomplete area experiment")
    best = []
    for anchor in ANCHORS:
        for rule in ("pass_8", "pass_10", "pass_12", "joint"):
            group = []
            for f in domain.LAYOUTS:
                panel = [v for v in records if v["anchor"] == anchor and v["layout"] == f]
                require(len(panel) == 12 and {(v["offset"], v["profile"]) for v in panel} ==
                        {(d, name) for d in OFFSETS for name, _ in PROFILES[f]}, "Unbalanced area panel")
                passed = [v for v in panel if v[rule]]
                top = max(passed, key=lambda v: v["kg_per_kWh"], default={})
                group.append(dict(anchor=anchor, rule=rule, layout=f, n=len(panel), passed=len(passed),
                                  unknown=sum(v[rule] is None for v in panel),
                                  **{k: top.get(k) for k in ("source", "i", "wing_area", "offset", "profile",
                                                            "stored_Wh", "kg_per_kWh")}))
            maximum = max((v["kg_per_kWh"] for v in group if v["passed"]), default=None)
            complete = not any(v["unknown"] for v in group)
            for v in group:
                eligible = complete and v["passed"] > 0
                v.update(complete=complete, winner=(v["kg_per_kWh"] == maximum if eligible else None),
                         gap_pct=100*(1-v["kg_per_kWh"]/maximum) if eligible else None)
            best.extend(group)
    return best


def summarize(plan, p, reused, rows):
    require(len(rows) == COUNT and len(reused) == TOTAL-COUNT and digest(plan["area_trade"]) == digest(SPEC),
            "Changed area panel")
    cells, grids, edges = atlas.observe(plan, p, rows)
    records, details, transfers = [], [], []
    def add(r, cell, slot, source):
        v, g, t = observation(r, cell, slot, source)
        records.append(v)
        details.extend(g)
        transfers.extend(t)
    for r, c, s in zip(rows, cells, plan["slots"]):
        add(r, c, s, "P0.15")
    for r, c, s in reused:
        add(r, c, s, "P0.14")
    best = compare(records)
    report = dict(diagnostic_only=True, validated_CLmax=False, reused=len(reused), total_designs=len(records),
                  errors=[v["i"] for v in records if v["status"] in ("missing", "error")],
                  unresolved=[v["i"] for v in records if v["joint"] is None],
                  energy_stops=sum(v["status"] == "mission_incomplete" for v in records),
                  joint_best=[v for v in best if v["rule"] == "joint"])
    return report, {"matrix.csv": cells, "grids.csv": grids, "boundary.csv": edges, "angles.csv": details,
                    "transfer.csv": transfers, "area.csv": records, "best.csv": best}


def launch(campaign, verified):
    def batch(first, last):
        campaign.jobs([(f"area/{i}", campaign.init_point, (0, i)) for i in range(first, last+1)])
        return [verified(campaign.out, campaign.p, campaign.plan, 0, "shared", i) for i in range(first, last+1)]
    rows = batch(1, 3)
    cells, _, _ = atlas.observe(campaign.plan, campaign.p, rows)
    for r, cell in zip(rows, cells):
        v, _, _ = observation(r, cell, r["atlas_probe"], "P0.15")
        require(v["status"] == "ok", "Inspect first area probes before continuing")
    print("VERIFIED_P015_PILOT", 3, flush=True)
    rows.extend(batch(4, COUNT))
    report, files = summarize(campaign.plan, campaign.p, campaign.source_rows, rows)
    campaign.save(COUNT, report, rows, {**files, **recheck.diagnostics(rows)})
    print("P0.15", report, flush=True)
    require(not report["errors"], "Inspect area diagnostics")


if __name__ == "__main__":
    import json
    from experiments.x57_case_c_payload.prepare import FROZEN
    from . import run
    _, archive, tables = replay(run.Problem(FROZEN, "unused"), run.core.HOME)
    print(json.dumps(review(archive, tables), indent=2, allow_nan=False))
