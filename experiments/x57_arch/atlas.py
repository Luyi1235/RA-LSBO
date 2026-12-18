"""P0.9 Case B. Matched wings, equal hardware budgets and unseen confirmation wings."""
from collections import Counter
from copy import deepcopy
from statistics import median

from ra_lsbo.budget import digest
from . import analysis, domain, hardware, recheck, survey

require = survey.require
TIP, DEP, DUAL = LAYOUTS = domain.LAYOUTS
CHECKPOINTS = [216, 504, 648]
SMALL = dict(tip_prop_diameter=1.60, tip_prop_rpm=2850.)
LARGE = dict(tip_prop_diameter=1.84, tip_prop_rpm=2500.)
# Changes relative to the P0.7 reference, in a fixed tie-breaking order.
CATALOG = {
    TIP: dict(ref={}, small=SMALL, large=LARGE, fast=dict(tip_prop_rpm=2850.),
              slow=dict(tip_prop_rpm=2500.), four_blades=dict(blade_count=4),
              two_blades=dict(blade_count=2)),
    DEP: dict(ref={}, four=dict(propeller_count=4), eight=dict(propeller_count=8),
              ten_compact=dict(propeller_count=10, prop_diameter_ratio=.88, prop_span_spacing=.78),
              small_disk=dict(prop_diameter_ratio=.9), large_disk=dict(prop_diameter_ratio=1.1),
              inboard=dict(prop_span_spacing=.64)),
    DUAL: {key: dict(SMALL if key in ("small", "light_small") else LARGE if key == "large" else {},
                     lift_count=n, lift_spread=spread)
           for key, (n, spread, total) in hardware.ATLAS_LIFT.items()}}
FOILS = ("NACA_63_412", "NACA_4412", "NACA_23012", "Clark_Y")
THICK = "NACA_65_215"
SPEC = dict(variants=CATALOG, lift=hardware.ATLAS_LIFT, hardware=hardware.SPEC, current=survey.current.SPEC,
            diagnostic_only=True, settings=survey.SETTINGS, checkpoints=CHECKPOINTS,
            selection="coverage then median relative efficiency, second by within 1% count then coverage",
            order={k: list(v) for k, v in CATALOG.items()})


def radical(n, base):
    """One coordinate of a deterministic Halton sequence."""
    x, f = 0., 1.
    while n:
        n, digit = divmod(n, base)
        f /= base
        x += digit*f
    return x


def geometry(n, foil, wide, winglet):
    def scale(base, lo, hi):
        return round(lo+(hi-lo)*radical(n, base), 6)
    a, b = (9., 17.) if wide else (10.3, 11.95)
    lo, hi = (7.5, 13.5) if wide else (10.2, 12.75) if foil == THICK else (9.5, 10.4)
    return dict(wing_airfoil=foil, has_winglet="yes" if winglet else "no",
                wing_area=scale(2, a, b), aspect_ratio=scale(3, lo, hi),
                taper_ratio=scale(5, .35 if wide else .55, .85 if wide else .8),
                quarter_chord_sweep=scale(7, 0., 4.), root_twist=scale(11, 2., 4.5),
                tip_twist=scale(13, -2.2, 1.5), dihedral=scale(17, .2, 3.5),
                kink_progress=scale(19, .32, .76),
                winglet_fraction=scale(23, .04, .12) if winglet else .06,
                winglet_cant_angle=scale(29, 45., 80.) if winglet else 70.)


def design(p, template, wing, variant):
    x = deepcopy(template)
    family = x["discrete"]["prop_layout"]
    for key, value in {**wing, **CATALOG[family][variant]}.items():
        x["discrete" if key in x["discrete"] else "continuous"][key] = value
    if family == DUAL:
        x["continuous"]["lift_diameter"] = .48
        hardware.atlas_model(x, variant)
    require(p.canonical(x) == x, "Unexpected projection in atlas")
    return x


def build(plan, p, probes):
    require(p.case == "B" and plan["stage"] == "atlas" and
            digest({k: plan[k] for k in ("config", "assumptions", "section_tc", "variables")})
            == survey.SETTINGS, "Wrong design contract")
    templates = dict(zip(LAYOUTS, probes))
    wings, blocks, rejected = set(), [], Counter()

    def add(group, j, loads, start):
        wide = group == "wide"
        # Balance winglets within payload. Thin sections use a lower aspect-ratio interval.
        if wide:
            foil = FOILS[j % 4] if j % 6 < 4 else THICK
        else:
            foil = THICK if j % 4 < 3 else FOILS[(j//4) % 4]
        winglet = (j + j//4) % 2 == 1
        for n in range(start, start+512):
            w = geometry(n, foil, wide, winglet)
            if digest(w) in wings:
                continue
            trials = [(layout, v) for layout in LAYOUTS for v in
                      (CATALOG[layout] if group in ("panel", "holdout") else ["ref"])]
            failure = None
            for layout, v in trials:
                x = design(p, templates[layout], dict(w, payload_kg=loads[0]), v)
                failed = [k for k, value in p.precheck(x).items() if value > 0]
                if failed:
                    failure = layout+"/"+v+"/"+failed[0]
                    break
            if failure:
                rejected[group+"/"+failure] += 1
                continue
            wings.add(digest(w))
            for load in loads:
                blocks.append(dict(group=group, coordinate=n, wing=dict(w, payload_kg=load)))
            return
        raise ValueError("No common support for "+group)

    # First 16 blocks are the hardware panel. Only the bridge repeats wings across loads.
    for j in range(16):
        add("panel", j, [55. if j < 8 else 61.5], 101+31*j)
    for j in range(8):
        add("bridge", j, [41., 55., 61.5], 1101+31*j)
    for j in range(8):
        add("core", j, [41.], 2101+31*j)
    for j in range(24):
        add("wide", j, [(41., 55., 61.5)[j//8]], 3101+31*j)
    for j in range(16):
        add("holdout", j, [55. if j < 8 else 61.5], 5101+31*j)

    def entry(k, family, variant):
        wing = blocks[k-1]["wing"]
        x = design(p, templates[family], wing, variant)
        require(max(p.precheck(x).values()) <= 0, "Static rejection")
        return dict(block=k, layout=family, variant=variant, candidate=x)
    fixed = [entry(k, f, "ref") for k in range(1, 73) for f in LAYOUTS]
    fixed.extend(entry(k, f, v) for k in range(1, 17) for f in LAYOUTS
                 for v in CATALOG[f] if v != "ref")
    pool = [entry(k, f, v) for k in range(73, 89) for f in LAYOUTS for v in CATALOG[f]]
    keys = [identity(r["candidate"], r["variant"]) for r in fixed+pool]
    require(len(wings) == 72 and len(blocks) == 88 and len(fixed) == 504 and len(pool) == 336
            and len(set(keys)) == len(keys), "Duplicate design or malformed atlas")
    plan.update(seeds=[0], initial=0, total_budget=648, expected_calls=648, checkpoints=CHECKPOINTS,
                direction="diagnostic", atlas=SPEC, blocks=blocks, precheck_rejections=dict(rejected),
                confirmation_pool=pool, rosters={"0": dict(points=[])}, slots=[])
    extend(plan, fixed)


def identity(x, variant):
    # Design IDs alone do not encode total auxiliary thrust.
    thrust = None
    if x["discrete"]["prop_layout"] == DUAL:
        thrust = (hardware.SPEC["matched_total_N"] if variant == "envelope"
                  else hardware.ATLAS_LIFT[variant][2])
    return digest([x, thrust])


def extend(plan, entries):
    for r in entries:
        x = r["candidate"]
        plan["rosters"]["0"]["points"].append(x)
        plan["slots"].append(dict(block=r["block"], layout=r["layout"], variant=r["variant"],
                                  physical_id=identity(x, r["variant"])))


def task_for(task, plan, i):
    slot = plan["slots"][i-1]
    x = task["point"]
    require(task["mode"] == "arch_B" and task["key"] == f"0/shared/{i:03d}" and
            slot["layout"] == x["discrete"]["prop_layout"] and
            slot["physical_id"] == identity(x, slot["variant"]), "Unexpected atlas task")
    task = dict(task, survey_probe=True, atlas_probe=slot)
    return hardware.task_for(task, i) if slot["layout"] == DUAL else task


def observe(plan, p, rows):
    """Replay the common and current screens, retaining failures in every denominator."""
    require([r["evaluation"] for r in rows] == list(range(1, len(rows)+1)), "Incomplete atlas prefix")
    slots = [(v["block"], v["layout"]) for v in plan["slots"]]
    blocks = [b["wing"] for b in plan["blocks"]]
    cells, grids, edges = [], [], []
    for i, r in enumerate(rows, 1):
        x = plan["rosters"]["0"]["points"][i-1]
        t = task_for(p.request(dict(candidate=x), plan["code"], 0, "shared", i), plan, i)
        info = t["atlas_probe"]
        require(r["atlas_probe"] == info and r["candidate"] == x and r["call_id"] == t["key"]
                and r["candidate_id"] == t["candidate_id"] and r["payload_kg"] == t["payload_kg"]
                and r.get("hardware_probe") == t.get("hardware_probe") and r["survey_probe"]
                and recheck.same_masses(t["installed"], r["hardware"]["mass"]), "Bad atlas receipt")
        v, detail = survey.measure(r, slots=slots, blocks=blocks, source="P0.9")
        block = plan["blocks"][info["block"]-1]
        main, _, _ = domain.layout(x, p.config["geometry"])
        h = r.get("hardware_probe", {})
        v.update(group=block["group"], coordinate=block["coordinate"], variant=info["variant"],
                 physical_id=info["physical_id"], main_count=main["count"], main_diameter_m=main["diameter_m"],
                 main_rpm=main["rpm"], blade_count=x["discrete"]["blade_count"],
                 aux_count=x["discrete"]["lift_count"] if h else 0, aux_total_N=h.get("total_N"),
                 aux_spread=x["continuous"]["lift_spread"] if h else None,
                 aux_installed_kg=sum(t["installed"]["lift"].values()),
                 wing_kg=r["mass"]["wing_kg"], structure_g=r["feedback"]["constraints"].get("structure"),
                 flutter_g=r["precheck"]["flutter"], span_m=main["span_m"])
        cells.append(v)
        grids.extend(dict(**g, variant=info["variant"]) for g in detail)
        edges.extend(dict(i=i, layout=v["layout"], block=v["block"], variant=info["variant"], **e)
                     for e in analysis.edges(p, x))
    require(len({v["physical_id"] for v in cells}) == len(rows), "Repeated physical call")
    return cells, grids, edges


def best(rows):
    return max((v for v in rows if v["screened"]), key=lambda v: v["kg_per_kWh"], default={})


def select(cells):
    """Choose two challengers per family from the same 16 blocks. No confirmation data."""
    require(len(cells) == 504 and all(1 <= v["block"] <= 72 for v in cells), "Training only")
    stats, chosen = [], {}
    for layout in LAYOUTS:
        rows = [v for v in cells if v["layout"] == layout and v["block"] <= 16]
        by = {(v["block"], v["variant"]): v for v in rows}
        require(len(rows) == len(by) == 112 and set(by) ==
                {(k, name) for k in range(1, 17) for name in CATALOG[layout]}, "Unbalanced panel")
        top = {k: best([v for v in rows if v["block"] == k]) for k in range(1, 17)}
        items = []
        for name in CATALOG[layout]:
            valid = [by[k, name] for k in top if by[k, name]["screened"]]
            ratios = [v["kg_per_kWh"]/top[v["block"]]["kg_per_kWh"] for v in valid]
            items.append(dict(layout=layout, variant=name, n=16, passes=len(valid),
                              near_best=sum(x >= .99 for x in ratios),
                              median_ratio=median(ratios) if ratios else None, role="unselected"))
        items[0]["role"] = "reference"
        candidates = items[1:]
        robust = max(candidates, key=lambda x: (x["passes"], x["median_ratio"] or 0.))
        robust["role"] = "coverage"
        runner = max((x for x in candidates if x != robust),
                     key=lambda x: (x["near_best"], x["passes"], x["median_ratio"] or 0.))
        runner["role"] = "efficiency"
        chosen[layout] = ["ref", robust["variant"], runner["variant"]]
        stats.extend(items)
    return chosen, stats


def freeze(plan, cells, pin, path):
    chosen, stats = select(cells)
    require(len(plan["slots"]) == 504, "Unexpected training count")
    pool = {(r["block"], r["layout"], r["variant"]): r for r in plan["confirmation_pool"]}
    entries = [pool[k, f, v] for k in range(73, 89) for f in LAYOUTS for v in chosen[f]]
    decision = dict(chosen=chosen, training_sha256=digest(cells), roster_sha256=digest(entries),
                    zero_pass=[v for v in stats if not v["passes"] and v["role"] != "unselected"])
    # Pin before the first confirmation claim. Never revise using confirmation outcomes.
    pin(path, decision)
    plan["decision"] = decision
    extend(plan, entries)
    require(len(plan["slots"]) == 648, "Unexpected confirmation count")
    return stats


def compare(cells):
    """Compare legal alternatives within a block. Missing performances stay missing."""
    table, contrasts = [], []
    for k in sorted({v["block"] for v in cells}):
        rows = [v for v in cells if v["block"] == k]
        winner = best(rows)
        for f in LAYOUTS:
            subset = [v for v in rows if v["layout"] == f]
            ref, = [v for v in subset if v["variant"] == "ref"]
            top = best(subset)
            gap = 100*(1.-top["kg_per_kWh"]/winner["kg_per_kWh"]) if top else None
            table.append(dict(block=k, group=ref["group"], payload_kg=ref["payload_kg"], layout=f,
                              n=len(subset), screened=sum(v["screened"] for v in subset),
                              ref_i=ref["i"], ref_pass=ref["screened"], best_i=top.get("i"),
                              best_variant=top.get("variant"), best_eta=top.get("kg_per_kWh"),
                              global_best_i=winner.get("i"), gap_pct=gap,
                              within_01=gap is not None and gap <= 1.+1e-10,
                              within_03=gap is not None and gap <= 3.+1e-10,
                              within_05=gap is not None and gap <= 5.+1e-10))
            for v in subset:
                if v is ref:
                    continue
                contrasts.append(dict(block=k, layout=f, variant=v["variant"], i=v["i"], ref_i=ref["i"],
                                      ref_pass=ref["screened"], screened=v["screened"],
                                      **{key: hardware.difference(v[key], ref[key]) for key in (
                                          "stored_Wh", "margin_mps", "screen_kg_per_kWh", "mission_kg")}))
        require(len({v["layout"] for v in rows}) == 3 and
                len({sum(v["layout"] == f for v in rows) for f in LAYOUTS}) == 1, "Unequal hardware budgets")
    return table, contrasts


def summary(cells):
    out = []
    # Compare individual variants on identical blocks, never pool extra trials with the reference map.
    sections = [("map", [v for v in cells if v["block"] <= 72 and v["variant"] == "ref"]),
                ("panel", [v for v in cells if v["block"] <= 16]),
                ("holdout", [v for v in cells if v["block"] > 72])]
    for section, group in sections:
        if section == "panel" and len(cells) < 504:
            continue
        for layout, name, load in sorted({(v["layout"], v["variant"], v["payload_kg"]) for v in group}):
            selected = [v for v in group if (v["layout"], v["variant"], v["payload_kg"]) == (layout, name, load)]
            w = best(selected)
            out.append(dict(section=section, layout=layout, variant=name, payload_kg=load, n=len(selected),
                            complete=sum(v["stored_Wh"] is not None for v in selected),
                            energy_stops=sum(v["outcome"] == "engineering_energy_stop" for v in selected),
                            official=sum(v["official_usable"] for v in selected),
                            common=sum(v["common_screen"] for v in selected),
                            screened=sum(v["screened"] for v in selected),
                            sensitive=sum(v["verdict"] == "grid_sensitive" for v in selected),
                            quarantined=sum(v["quarantined"] for v in selected),
                            best_i=w.get("i"), best_eta=w.get("kg_per_kWh")))
    return out


def confirm(cells, chosen):
    """Compare each frozen policy independently, without selecting the best on the test wing."""
    by = {(v["block"], v["layout"], v["variant"]): v for v in cells if v["block"] > 72}
    require(len(by) == 144, "Incomplete confirmation")
    results = []
    for k in range(73, 89):
        for j, role in enumerate(("reference", "coverage", "efficiency")):
            rows = [by[k, f, chosen[f][j]] for f in LAYOUTS]
            winner = best(rows)
            for v in rows:
                eta = v["screen_kg_per_kWh"]
                gap = 100*(1.-eta/winner["kg_per_kWh"]) if eta is not None else None
                results.append(dict(block=k, role=role, layout=v["layout"], variant=v["variant"], i=v["i"],
                                    payload_kg=v["payload_kg"], screened=v["screened"], eta=eta,
                                    margin_mps=v["margin_mps"], feasible_layouts=sum(r["screened"] for r in rows),
                                    best_eta=winner.get("kg_per_kWh"), gap_pct=gap,
                                    within_01=gap is not None and gap <= 1.+1e-10,
                                    within_03=gap is not None and gap <= 3.+1e-10,
                                    within_05=gap is not None and gap <= 5.+1e-10))
    return results


def launch(campaign, verified, pin):
    plan, p = campaign.plan, campaign.p
    require(plan["atlas"] == SPEC and len(plan["slots"]) == 504, "Invalid atlas plan")
    rows, ranking = [], []
    for n in CHECKPOINTS:
        start = len(rows)+1
        campaign.jobs([(f"atlas/{i}", campaign.init_point, (0, i)) for i in range(start, n+1)
                       if f"0/shared/{i:03d}" not in campaign.done])
        rows.extend(verified(campaign.out, p, plan, 0, "shared", i) for i in range(start, n+1))
        cells, grids, edges = observe(plan, p, rows)
        if n == 504:
            ranking = freeze(plan, cells, pin, campaign.out/"decision.json")
        table, contrasts = compare(cells)
        stats = summary(cells)
        report = dict(diagnostic_only=True, checkpoint=n, cumulative=True, reused_calls=0,
                      errors=[v["i"] for v in cells if v["status"] in ("missing", "error")],
                      counts=dict(Counter(v["layout"] for v in cells)), decision=plan.get("decision"),
                      outcomes=dict(Counter(v["outcome"] for v in cells)), summary=stats,
                      motor_thermal_rating_validated=False)
        files = {"matrix.csv": cells, "grids.csv": grids, "boundary.csv": edges, "families.csv": stats,
                 "competition.csv": table, "contrasts.csv": contrasts, "selection.csv": ranking,
                 **recheck.diagnostics(rows)}
        if n == 648:
            files["holdout.csv"] = confirm(cells, plan["decision"]["chosen"])
            for f in LAYOUTS:
                for load in (55., 61.5):
                    subset = [v for v in cells if v["block"] > 72 and v["layout"] == f
                              and v["payload_kg"] == load]
                    views = []
                    for title, group in (("Reference", [v for v in subset if v["variant"] == "ref"]),
                                         ("Best sampled", subset)):
                        w = best(group)
                        point = rows[w["i"]-1]["candidate"] if w else None
                        label = f"{title}  /  {load} kg"
                        if w:
                            label += f'  /  #{w["i"]} {w["variant"]}'
                        views.append((label, point))
                    files[f"{f}-{load:g}kg.svg"] = analysis.drawing(p, views)
        campaign.save(n, report, rows, files)
        print("P0.9 cumulative", n, report["counts"], report["outcomes"], "inspect", report["errors"], flush=True)
