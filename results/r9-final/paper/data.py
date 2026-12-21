"""R9 fixed-budget analysis. No RCAIDE calls. Only reads archived files."""
from pathlib import Path
import hashlib
from math import comb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "case-a-ablation/caseA-n64"
B = ROOT / "case-b-ablation-old-a1/x57-arch-b-ablation-8900f7b4ee-r9-n64"
E = ROOT / "case-b-external/caseB-n64"
SUP = ROOT / "case-b-ablation-new-a1/archive/results/N64"
RA, NEW, OLD, LOCAL, DROP = ("RA-LSBO", "complete_observations_only", "no_partial_energy",
                             "local_risk", "no_risk_head")
EXT = ["logcei_screened_online", "mixed_variable_ga", "scbo_screened_online", "random_search"]
ABL = {"A": [NEW, LOCAL, DROP], "B": [OLD, LOCAL, DROP]}
LABEL = dict(zip([RA] + EXT + [NEW, OLD, LOCAL, DROP],
                 ["RA-LSBO", "logCEI", "Mixed GA", "SCBO*", "Random", "A1-new", "A1-old", "A2", "A3"]))
SEEDS = [104729, 130363, 155921, 196613, 230003, 262147]
NODES = [16, 32, 48, 64]
OK, BAD, STOP = "completed_usable", "completed_constraint_violation", "engineering_energy_stop"
OTHER = ["numerical_nonconvergence", "invalid_propulsion_power"]
LAYOUT = {"wingtip": "Wingtip", "tip_plus_lift": "Tip + lift", "leading_edge_distributed": "Distributed"}
VARS = ["wing_area", "aspect_ratio", "taper_ratio", "quarter_chord_sweep",
        "dihedral", "root_twist", "tip_twist", "kink_progress"]


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def read(directory, name):
    f = directory / (name + ".csv")
    manifest = {s[1]: s[0] for s in [x.split(maxsplit=1) for x in
                (directory / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines() if x.strip()]}
    check(hashlib.sha256(f.read_bytes()).hexdigest() == manifest[f.name], f"Checksum failed: {f}")
    return pd.read_csv(f, float_precision="round_trip")


def same(x, y):
    pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True),
                                  check_exact=True, check_dtype=False)


def sign_p(w, l):
    n = w + l
    return min(1., 2 * sum(comb(n, i) for i in range(min(w, l)+1)) / 2**n)


def holm(ps):
    p = np.asarray(ps)
    k = np.argsort(p)
    out = np.empty_like(p, dtype=float)
    out[k] = np.minimum(1., np.maximum.accumulate(p[k] * np.arange(len(p), 0, -1)))
    return out


def load():
    frames = {}
    refs = {}
    for folder, case, expected in [(A, "A", [RA]+EXT+ABL["A"]), (B, "B", [RA]+ABL["B"]),
                                   (E, "B", [RA]+EXT), (SUP, "B", [RA, NEW])]:
        t = read(folder, "trajectories").sort_values(["seed","arm","evaluation"])
        cp = read(folder, "checkpoints").set_index(["seed","arm","n"])
        check(set(t.arm)==set(expected) and set(t.seed)==set(SEEDS), folder)
        check(set(t.outcome) <= {OK, BAD, STOP, *OTHER}, "Unknown outcome")
        check(len(cp)==6*len(expected)*4 and cp.index.is_unique, folder)
        for arm in expected:
            g = t[t.arm==arm]
            key = case, arm
            if key in frames:
                same(frames[key], g)
            frames[key] = g
            for seed in SEEDS:
                z = g[g.seed==seed]
                check(z.evaluation.tolist()==list(range(1,65)), (key,seed))
                init = z.iloc[:8].drop(columns="arm")
                same(refs.setdefault((case,seed), init), init)
                check(z.loc[z.outcome==STOP, "value"].isna().all(), "Imputed stop")
                usable = z.value.where(z.outcome==OK)
                check(usable.notna().sum()==(z.outcome==OK).sum(), key)
                best = (usable.cummin() if case=="A" else usable.cummax()).ffill()
                np.testing.assert_allclose(best,z.best,equal_nan=True,rtol=1e-11)
                for n in NODES:
                    row = cp.loc[seed,arm,n]
                    np.testing.assert_allclose(row.best_value,best.iloc[n-1],rtol=1e-11,equal_nan=True)
                    check(row.feasible==usable.iloc[:n].count(), (seed,arm,n))
        for r in read(folder,"paired").itertuples():
            pivot = cp.xs(r.n,level="n").best_value.unstack()
            d = (pivot[RA]-pivot[r.control]) * (-1 if case=="A" else 1)
            check((d>0).sum()==r.wins and (d<0).sum()==r.losses and d.count()==r.pairs, r)
            np.testing.assert_allclose((100*d/pivot[r.control]).mean(),r.ra_lsbo_improvement_pct,atol=1e-8)
    return frames


def aggregate(frames):
    seed_rows,summary,pairs,contrasts=[],[],[],[]
    for (case,arm),g in frames.items():
        group = "reference" if arm==RA else "external" if arm in EXT else (
            "supplement" if case=="B" and arm==NEW else "ablation")
        base = dict(case=case,group=group,method=LABEL[arm],arm=arm)
        for seed,x in g.groupby("seed"):
            y=x[x.evaluation>8].outcome
            k=[int((y==v).sum()) for v in [OK,BAD,STOP]]+[int(y.isin(OTHER).sum())]
            check(sum(k)==56,k)
            seed_rows.append(dict(**base,seed=seed,first=int(x.loc[x.outcome==OK,"evaluation"].min()),
                best64=x.best.iloc[-1],usable=k[0],violation=k[1],stop=k[2],other=k[3],
                feasible_pct=k[0]*100/56,stop_pct=k[2]*100/56))
        for n in NODES:
            def at(a):
                m=frames[case,a]
                return m[m.evaluation==n].set_index("seed").best.reindex(SEEDS)
            v=at(arm)
            # No conditional mean over a changing sample.
            summary.append(dict(**base,n=n,available=v.count(),mean=v.mean() if v.count()==6 else np.nan,
                              sd=v.std(ddof=1) if v.count()==6 else np.nan,
                              median=v.median() if v.count()==6 else np.nan))
            if arm==RA:
                continue
            d=(at(RA)-v)*(-1 if case=="A" else 1)
            w,l=int((d>0).sum()),int((d<0).sum())
            for seed in SEEDS:
                pairs.append(dict(**base,n=n,seed=seed,full=at(RA)[seed],control=v[seed],
                             advantage=d[seed],improvement_pct=100*d[seed]/v[seed]))
            contrasts.append(dict(**base,n=n,paired=d.count(),wins=w,ties=int((d==0).sum()),losses=l,
                mean_advantage=d.mean(),mean_paired_pct=(100*d/v).mean(),
                sign_p=sign_p(w,l) if n==64 and group!="supplement" else np.nan))
    c=pd.DataFrame(contrasts)
    c["holm_p"]=c.groupby(["case","group","n"]).sign_p.transform(holm)
    return pd.DataFrame(seed_rows),pd.DataFrame(summary),pd.DataFrame(pairs),c


def geometry():
    geom=[];bounds={}
    for case,folder in [("A",A),("B",B)]:
        s=read(folder,"checkpoints").query("n==64 and arm==@RA").set_index("seed")
        x=read(folder,"boundary").query("n==64 and arm==@RA")
        for seed,r in s.iterrows():
            z=x[x.seed==seed].set_index("variable").loc[VARS]
            check((z.candidate_id==r.candidate_id).all(),seed)
            for name,row in z.iterrows():
                lim=(row.lower,row.upper)
                check(lim==bounds.setdefault((case,name),lim),name)
                check(lim[0]-1e-6<=row.value<=lim[1]+1e-6,name)
            geom.append(dict(case=case,seed=seed,layout=LAYOUT[r.layout],best_at=int(r.best_at),
                             best=r.best_value,payload_kg=r.payload_kg,**z.value.to_dict(),
                             candidate_id=r.candidate_id))
    return pd.DataFrame(geom),bounds


def sensitivity(frames):
    # Case B external archive excludes the shared initialization. Count it once per seed and arm.
    z=pd.concat([read(f,"reward_sensitivity") for f in (B,E)],ignore_index=True)
    z[["seed","arm","n"]]=z.call_id.str.split("/",expand=True)
    z=z.astype({"seed":int,"n":int})
    check(not z.duplicated(["call_id","weight"]).any(),"duplicate score")
    check(set(z.weight)=={0.,.5,1.},"weights")
    np.testing.assert_allclose(z.utility,z.raw_kg_per_kWh*(1+z.credit*z.weight),rtol=1e-10)
    scores=[]
    for folder,arms in [(B,[RA]+ABL["B"]),(E,EXT)]:
        raw=read(folder,"raw_checkpoints").query("n==64").set_index(["seed","arm"])
        for arm in arms:
            t=frames["B",arm]
            for seed in SEEDS:
                g=t[t.seed==seed]
                x=z[(z.seed==seed)&z.arm.isin(["shared",arm])]
                for weight,y in x.groupby("weight"):
                    check(sorted(y.n)==g[g.outcome==OK].evaluation.tolist(),(arm,seed,weight))
                    value=y.utility.max()
                    if weight==0:
                        np.testing.assert_allclose(value,raw.loc[(seed,arm),"best_value"],rtol=1e-10)
                    if weight==1:
                        np.testing.assert_allclose(value,g.best.iloc[-1],rtol=1e-10)
                    scores.append(dict(arm=arm,seed=seed,weight=weight,best=value))
    return pd.DataFrame(scores)
