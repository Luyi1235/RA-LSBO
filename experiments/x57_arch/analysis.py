"""Diagnostics only. Never used by the optimizer, feasibility tests or incumbent selection."""
from math import radians, tan
from statistics import mean
from .domain import layout
from .policies import METHOD


def edges(p,point):
    """Distance from the nearest search-box face in fractions of the active variable range."""
    c=point["continuous"]
    result=[]
    for v in p.space.continuous:
        if not p.space.active(v,point["discrete"]):
            continue
        lo,hi=v.bounds
        u=(c[v.name]-lo)/(hi-lo)
        if not -1e-10<=u<=1+1e-10:
            raise ValueError(v.name)
        d=max(0.,min(u,1-u))
        group=("payload" if v.name=="payload_kg" else "operation" if v.name.endswith(("_command","_rpm"))
               else "geometry")
        result.append(dict(variable=v.name,group=group,value=c[v.name],lower=lo,upper=hi,
                           distance=d,side="lower" if u<=.5 else "upper",exact=d<=1e-8,
                           near_01=d<=.01+1e-12,near_05=d<=.05+1e-12))
    return result


def best(rows):
    return max((r for r in rows if r["feedback"]["usable"]),key=lambda r:r["score"],default=None)


def summary(p,rows,seed,arm):
    n=len(rows)
    w=best(rows)
    d=dict(seed=seed,arm=arm,n=n,feasible=sum(r["feedback"]["usable"] for r in rows),
           initial_feasible=sum(r["feedback"]["usable"] for r in rows[:8]),
           first_feasible=next((r["evaluation"] for r in rows if r["feedback"]["usable"]),None),
           energy_stops=sum(r["feedback"]["outcome"]=="engineering_energy_stop" for r in rows),
           stalled=sum((r["feedback"]["constraints"].get("stall_speed") or 0)>0 for r in rows),
           quarantined=sum(bool(r["feedback"].get("stall_quarantine")) for r in rows),
           best_value=None,best_at=None,candidate_id=None,layout=None,payload_kg=None,
           branches=len({p.space.branch_key(r["candidate"]["discrete"]) for r in rows}),
           active_geometry=None,geometry_at_bound=None,geometry_within_05=None)
    dist=[]
    if w:
        dist=[dict(seed=seed,arm=arm,n=n,candidate_id=w["candidate_id"],**v) for v in edges(p,w["candidate"])]
        geom=[v for v in dist if v["group"]=="geometry"]
        d.update(best_value=abs(w["score"]),best_at=w["evaluation"],candidate_id=w["candidate_id"],
                 layout=w["candidate"]["discrete"]["prop_layout"],payload_kg=w["payload_kg"],
                 active_geometry=len(geom),geometry_at_bound=sum(v["exact"] for v in geom),
                 geometry_within_05=sum(v["near_05"] for v in geom))
    return d,dist


def branch_summary(p,rows):
    groups={}
    for row in rows:
        d=row["candidate"]["discrete"]
        groups.setdefault(p.space.branch_key(d),[]).append(row)
    out=[]
    for key,v in groups.items():
        w=best(v)
        out.append(dict(seed=v[0]["seed"],arm=rows[-1]["arm"],branch=str(key),visits=len(v),
                        first=v[0]["evaluation"],first_usable=v[0]["feedback"]["usable"],
                        feasible=sum(x["feedback"]["usable"] for x in v),
                        best_value=abs(w["score"]) if w else None))
    return out


def pairs(summary,case):
    # Accept archived summaries without renaming their files or changing them in place.
    by={(METHOD if r["arm"]=="direct" else r["arm"],r["n"],r["seed"]):r for r in summary}
    if len(by)!=len(summary):
        raise ValueError("Duplicate method, checkpoint and seed")
    out=[]
    for a,n in sorted({k[:2] for k in by if k[0]!=METHOD}):
        records=[(by[METHOD,n,s],v) for (arm,m,s),v in by.items() if a==arm and n==m]
        v=[(l["best_value"],r["best_value"]) for l,r in records if l["best_value"] and r["best_value"]]
        diff=[(1 if case=="B" else -1)*(x-y)/y*100 for x,y in v]
        out.append(dict(method=METHOD,control=a,n=n,pairs=len(v),unpaired=len(records)-len(v),
                        wins=sum(d>1e-9 for d in diff),losses=sum(d< -1e-9 for d in diff),
                        ties=sum(abs(d)<=1e-9 for d in diff),
                        ra_lsbo_mean_paired=mean(x for x,y in v) if v else None,
                        control_mean_paired=mean(y for x,y in v) if v else None,
                        ra_lsbo_improvement_pct=mean(diff) if v else None,
                        ra_lsbo_only=sum(bool(x["best_value"] and not y["best_value"]) for x,y in records),
                        control_only=sum(bool(y["best_value"] and not x["best_value"]) for x,y in records)))
    return out


def area_profiles(info,case):
    """Three matched area samples. A turning point on a slice cannot establish multimodality."""
    metric="kg_per_kWh" if case=="B" else "stored_Wh"
    out=[]
    for key in sorted({v["layout"] for v in info}):
        seq=sorted([v for v in info if v["layout"]==key and v["winglet"]=="no"],
                   key=lambda v:v["wing_area"])
        if [r["wing_area"] for r in seq]!=[10.25,12.,14.]:
            raise ValueError("Missing matched area observations")
        values=[r[metric] if r["usable"] else None for r in seq]
        middle=None
        if None not in values:
            middle=(values[1]>max(values[0],values[2]) if case=="B" else
                    values[1]<min(values[0],values[2]))
        out.append(dict(layout=key,metric=metric,area_10_25=values[0],area_12=values[1],
                        area_14=values[2],middle_strictly_best=middle))
    return out


def drawing(p,views):
    """Common scale on top and front. Only the recorded lifting surface and rotor disks."""
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="390" viewBox="0 0 1120 390">',
           '<rect width="1120" height="390" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#193249">',
           '<text x="28" y="33" font-size="19">X-57 derivative  /  wing geometry and rotor stations</text>']
    for i,(title,point) in enumerate(views):
        mid=280+560*i
        lines.append(f'<text x="{mid-245}" y="70" font-size="16">{title}</text>')
        if not point:
            lines.append(f'<text x="{mid-245}" y="130">No feasible design</text>')
            continue
        g,aux,_=layout(point,p.config["geometry"])
        from .domain import stations
        sec=stations(point)
        b=g["span_m"]
        side=[]
        h=q=0.
        for j,r in enumerate(sec):
            if j:
                prev=sec[j-1]
                step=(r["eta"]-prev["eta"])*b/2
                q+=step*tan(radians(prev["sweep_deg"]))
                h+=step*tan(radians(prev["dihedral_deg"]))
            side.append((r["eta"]*b/2,q-.25*r["chord_m"],q+.75*r["chord_m"],h))
        span=[(-y,f,t,z) for y,f,t,z in side[:0:-1]]+side
        top=[(mid+y*30,145+f*30) for y,f,t,z in span]+[(mid+y*30,145+t*30) for y,f,t,z in span[::-1]]
        front=[(mid+y*30,300-z*30) for y,f,t,z in span]
        coords=lambda xy:" ".join("%.2f,%.2f"%a for a in xy)
        lines.append(f'<polygon points="{coords(top)}" fill="#d6e5f4" stroke="#20476a" stroke-width="2"/>')
        lines.append(f'<polyline points="{coords(front)}" fill="none" stroke="#20476a" stroke-width="3"/>')
        for ys,dia,color in [(g["y_positions_m"],g["diameter_m"],"#087f78"),(aux,point["continuous"]["lift_diameter"],"#c76828")]:
            for y in ys:
                lines.append(f'<circle cx="{mid+y*30:.2f}" cy="300" r="{15*dia:.2f}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        text=point["discrete"]["prop_layout"]
        lines.append(f'<text x="{mid-245}" y="349" font-size="14">{text}   /   span {b:.2f} m</text>')
    return "".join(lines+['<text x="34" y="375" font-size="12">Same scale. Front disk positions show lateral stations and diameters only, not mounting height or blade shape.</text></g></svg>'])
