"""Run python plots.py from any directory. All figures use archived data only."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from data import (RA, NEW, OLD, LOCAL, DROP, EXT, ABL, B, read, LABEL, SEEDS, NODES, STOP, BAD, OK,
                  VARS, load, aggregate, geometry, sensitivity, check)

INK="#172F42"
SLATE="#506779"
GRID="#DCE4E9"
TEAL="#00766B"
ORANGE="#C75116"
BLUE="#2464AB"
PURPLE="#86519D"
# Explicit symbols and line styles supplement colour at journal print size.
STYLE = dict(zip([RA]+EXT+[NEW,OLD,LOCAL,DROP], [
    (TEAL,"o","-"), (ORANGE,"s","--"), (BLUE,"^","-."), (PURPLE,"D",":"),
    ("#616D7A","v",(0,(6,2,1,2,1,2))), ("#CA640F","s","--"), ("#CA640F","s","--"),
    ("#4763A5","^","-."), ("#A43D78","D",":")]))
SEED_COLORS=["#165A9D","#CA570F","#007B70","#764697","#9B365B","#616D7A"]
MARK=["o","s","^","D","P","v"]
W=7.12
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
    "axes.titleweight":"bold","axes.titlesize":9,"text.color":INK,"axes.labelcolor":INK,
    "axes.edgecolor":"#94ABBA","axes.linewidth":.6,"axes.spines.top":False,
    "axes.spines.right":False,"xtick.labelsize":7.3,"ytick.labelsize":7.3,
    "xtick.color":SLATE,"ytick.color":SLATE,"xtick.major.size":2.3,"ytick.major.size":2.3,
    "legend.frameon":False,"legend.fontsize":7.5,"legend.handletextpad":.45,
    "legend.columnspacing":1.5,"pdf.fonttype":42,"ps.fonttype":42,
    "svg.fonttype":"none","svg.hashsalt":"R9","axes.axisbelow":True,
    "savefig.facecolor":"white","lines.solid_capstyle":"round"})


def finish(fig, stem):
    for fmt in formats:
        kwargs={"metadata":{"CreationDate":None,"ModDate":None}} if fmt=="pdf" else {}
        fig.savefig(out/(stem+"."+fmt),dpi=args.dpi,**kwargs)
    plt.close(fig)


def title(ax, letter, name):
    ax.set_title(f"({letter})  {name}",loc="left",pad=7)


def key(arm, label=None):
    c,m,ls=STYLE[arm]
    return Line2D([],[],color=c,marker=m,markersize=3.2,ls=ls,lw=1.55 if arm==RA else 1.15,
                  markerfacecolor="white",markeredgewidth=.85,label=label or LABEL[arm])


def seedkeys():
    return [Line2D([],[],color=c,marker=m,ls="",markersize=4,label=str(s))
            for s,c,m in zip(SEEDS,SEED_COLORS,MARK)]


def trend(ax,x,y,arm):
    c,m,ls=STYLE[arm]
    ax.step(x,y,where="post",color=c,ls=ls,lw=1.6 if arm==RA else 1.12,
            marker=m,ms=3.1,markerfacecolor="white",markeredgewidth=.85,
            markevery=[i for i,a in enumerate(x) if a in (16,32,48,64)],
            zorder=6 if arm==RA else 3,clip_on=False)


def convergence():
    fig,axes=plt.subplots(2,2,figsize=(W,5.32))
    fig.subplots_adjust(left=.088,right=.978,bottom=.10,top=.854,wspace=.31,hspace=.63)
    for col,case in enumerate("AB"):
        start=int(seed.loc[(seed.case==case)&(seed.group!="supplement"),"first"].max())
        for row,group in enumerate([[RA]+EXT,[RA]+ABL[case]]):
            ax=axes[row,col]
            title(ax,"abcd"[2*row+col],f"Case {case}   /   "+("External comparison" if row==0 else
                  ("Ablation, new A1" if case=="A" else "Ablation, old A1")))
            for arm in group:
                x=data[case,arm].pivot(index="evaluation",columns="seed",values="best").loc[start:]
                check(x.notna().all().all(),"Incomplete mean")
                trend(ax,x.index,x.mean(axis=1)/(1000 if case=="A" else 1),arm)
            ax.grid(axis="y",color=GRID,lw=.55)
            ax.set_xlim(start,64)
            ax.set_xticks(([19,24] if case=="A" else [13,16,24])+[32,40,48,56,64])
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if case=="A" else "%.2f"))
            ax.set_ylabel("Best feasible energy (kWh)  ↓" if case=="A" else "Best feasible utility  ↑")
            if row: ax.set_xlabel("Cumulative evaluations")
    for pos,handles in [(.986,[key(a) for a in [RA]+EXT]),
                        (.519,[key(RA),key(NEW,"A1 (case-specific)"),key(LOCAL),key(DROP)])]:
        fig.legend(handles=handles,ncol=len(handles),loc="upper center",bbox_to_anchor=(.53,pos),
                   handlelength=2.6,columnspacing=2.1)
    finish(fig,"F1_convergence")


def paired():
    fig,axes=plt.subplots(2,2,figsize=(W,4.45),gridspec_kw={"height_ratios":[4,3]})
    fig.subplots_adjust(left=.107,right=.968,bottom=.12,top=.84,wspace=.34,hspace=.68)
    for col,case in enumerate("AB"):
        for row,group in enumerate([EXT,ABL[case]]):
            ax=axes[row,col]
            title(ax,"abcd"[2*row+col],f"Case {case}   /   "+("External comparison" if not row else "Ablation"))
            for i,arm in enumerate(group):
                y=len(group)-1-i
                if i%2==0: ax.axhspan(y-.5,y+.5,color="#F1F5F7",zorder=0)
                z=pairs.query("case==@case and arm==@arm and n==64").set_index("seed").loc[SEEDS]
                d=z.advantage.to_numpy()/(1000 if case=="A" else 1.)
                for j,(v,c,m) in enumerate(zip(d,SEED_COLORS,MARK)):
                    ax.scatter(v,y+[.30,.18,.06,-.06,-.18,-.30][j],color=c,marker=m,
                               s=14,edgecolors="white",linewidths=.32,zorder=4)
                ax.vlines(d.mean(),y-.355,y+.355,color=INK,lw=1.3,zorder=2)
            ax.axvline(0,color=SLATE,ls="--",lw=.9)
            ax.set_ylim(-.5,len(group)-.5)
            ax.set_yticks(range(len(group)),[LABEL[a] for a in group[::-1]])
            ax.tick_params(axis="y",length=0)
            ax.spines["left"].set_visible(False)
            if case=="A":
                ax.set_xlim((-1.2,3.6) if row else (-.2,4.7))
                ax.set_xticks(range(-1,4) if row else range(5))
                ax.set_xlabel("Control − RA-LSBO (kWh)")
            else:
                ax.set_xlim((-.102,.155) if row else (-.012,.255))
                ax.set_xticks(np.arange(-2 if row else 0,4 if row else 6)*.05)
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.set_xlabel("RA-LSBO − control (utility)")
    fig.legend(handles=seedkeys()+[Line2D([],[],color=INK,ls="",marker="|",mew=1.4,ms=8,label="Mean")],
               ncol=7,loc="upper center",bbox_to_anchor=(.5,.995),columnspacing=1,handlelength=.9)
    finish(fig,"F2_paired")


def outcomes():
    fig,axes=plt.subplots(2,2,figsize=(W,5.73))
    fig.subplots_adjust(left=.115,right=.932,bottom=.09,top=.862,wspace=.43,hspace=.45)
    for i,case in enumerate("AB"):
        arms=[RA]+EXT+ABL[case]
        for j,(v,txt,col) in enumerate([("feasible_pct","Feasible evaluations",TEAL),
                                         ("stop_pct","Energy stops",ORANGE)]):
            ax=axes[i,j]
            title(ax,"abcd"[i*2+j],f"Case {case}   /   {txt}")
            for k,a in enumerate(arms):
                y=7-k
                values=seed.query("case==@case and arm==@a")[v].to_numpy()
                if not k: ax.axhspan(y-.5,y+.5,color="#E5F3F0")
                ax.hlines(y,values.min(),values.max(),lw=.8,color="#97ABBA")
                ax.scatter(values,y+np.linspace(-.24,.24,6),color=SLATE,s=7,
                           alpha=.74,edgecolors="none",zorder=3,clip_on=False)
                ax.scatter(values.mean(),y,s=21,color=col,marker="D",zorder=4,
                           edgecolors="white",linewidths=.45,clip_on=False)
                ax.text(1.03,y,f"{values.mean():.1f}",ha="left",va="center",transform=ax.get_yaxis_transform(),
                        fontsize=7.3,color=col,fontweight="bold" if k==0 else "normal")
            ax.set_xlim((-2,102) if j==0 else (-1.5,82))
            ax.set_xticks(np.arange(0,101 if not j else 81,20))
            ax.set_ylim(-.5,7.5)
            ax.set_yticks(range(8),[LABEL[a] for a in arms[::-1]])
            ax.set_xlabel("Share of 56 post-initial evaluations (%)")
            ax.grid(axis="x",color=GRID,lw=.55)
            ax.axhline(2.5,color="#AAC0CB",lw=.65)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y",length=0)
    fig.legend(handles=[Line2D([],[],color=SLATE,marker="o",ls="",ms=3,label="One seed"),
               Line2D([],[],color="#97ABBA",lw=.9,label="Observed range"),
               Line2D([],[],color=TEAL,marker="D",ls="",ms=4,label="Mean feasible (%)"),
               Line2D([],[],color=ORANGE,marker="D",ls="",ms=4,label="Mean stops (%)")],
               loc="upper center",ncol=4,bbox_to_anchor=(.51,.995))
    finish(fig,"F3_outcomes")


def aircraft():
    fig,axes=plt.subplots(2,1,figsize=(W,4.95))
    fig.subplots_adjust(left=.078,right=.93,bottom=.143,top=.815,hspace=.80)
    labels=["Wing area\n(m²)","Aspect\nratio","Taper\nratio","Sweep at\n¼ chord (°)",
            "Dihedral\n(°)","Root\ntwist (°)","Tip\ntwist (°)","Kink\nprogress"]
    x=np.arange(len(VARS))
    for i,case in enumerate("AB"):
        ax=axes[i]
        b=geom[geom.case==case].set_index("seed").loc[SEEDS]
        low,hi=np.array([bounds[case,a] for a in VARS]).T
        for j in x:
            ax.vlines(j,0,1,color="#B2C2CE",lw=.8)
            for y,v in [(1.14,hi[j]),(-.14,low[j])]:
                ax.text(j,y,f"{v:g}",fontsize=7.1,ha="center",va="center",color=SLATE)
        for j,s in enumerate(SEEDS):
            v=(b.loc[s,VARS].to_numpy(dtype=float)-low)/(hi-low)
            ax.plot(x,v,color=SEED_COLORS[j],marker=MARK[j],ls=["-","--","-.",":","-","--"][j],
                    mfc="white",ms=3.3,mew=.78,alpha=.93,lw=1.02,zorder=j+2)
        ax.set(xlim=(-.3,len(x)-.7),ylim=(-.22,1.22),xticks=x,yticks=[])
        ax.set_xticklabels(labels)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        title(ax,"ab"[i],f"Case {case}   /   "+("41 kg payload" if not i else "82 kg payload")+
              "    ·    RA-LSBO at N64")
    fig.legend(handles=seedkeys(),ncol=6,loc="upper center",bbox_to_anchor=(.5,.998),handlelength=1)
    finish(fig,"F4_geometry")


def small_multiples():
    fig,axes=plt.subplots(5,4,figsize=(W,7.38),gridspec_kw={"height_ratios":[1,1,.065,1,1]})
    fig.subplots_adjust(left=.073,right=.985,top=.91,bottom=.078,wspace=.15,hspace=.59)
    for ax in axes[2]: ax.axis("off")
    for i,case in enumerate("AB"):
        for k,a in enumerate([RA]+EXT+ABL[case]):
            ax=axes[3*i+k//4,k%4]
            g=data[case,a].pivot(index="evaluation",columns="seed",values="best")/(1000 if not i else 1)
            for s in SEEDS:
                ax.step(g.index,g[s],where="post",color="#8299AC",alpha=.69,lw=.64)
            ax.step(g.index,g.mean(axis=1,skipna=False),where="post",color=TEAL,lw=1.35)
            ax.axvline(8,ls=":",color=SLATE,lw=.7)
            ax.set_xlim(1,64)
            ax.set_xticks([8,32,64])
            ax.set_ylim((41.4,49.4) if not i else (1.,2.))
            if k%4: ax.tick_params(labelleft=False)
            ax.set_title(LABEL[a],fontsize=8,loc="left",pad=3)
            ax.grid(axis="y",lw=.4,color=GRID)
        lim=[data[case,a].best.min()/(1 if i else 1000) for a in [RA]+EXT+ABL[case]]
        top=[data[case,a].best.max()/(1 if i else 1000) for a in [RA]+EXT+ABL[case]]
        for ax in axes[3*i:3*i+2].flat:
            ax.set_ylim(min(lim)-(.08 if not i else .017),max(top)+(.08 if not i else .017))
            ax.yaxis.set_major_locator(MaxNLocator(4))
        fig.text(.07,[.966,.486][i],f"Case {case}    /    "+("Energy (kWh)" if not i else "Transport utility"),
                 fontsize=9,weight="bold")
    fig.text(.99,.966,"Grey: six runs     Teal: six-seed mean     Dotted: N8",ha="right",fontsize=7.2)
    fig.supxlabel("Cumulative evaluations",y=.014,fontsize=8)
    finish(fig,"S1_individual")


def reward():
    fig,axes=plt.subplots(1,2,figsize=(W,3.14))
    fig.subplots_adjust(left=.094,right=.953,top=.847,bottom=.335,wspace=.30)
    for j,controls in enumerate([EXT,ABL["B"]]):
        ax=axes[j]
        title(ax,"ab"[j],"Case B   /   "+("Ablation" if j else "External comparison"))
        for a in controls+[RA]:
            z=scores[scores.arm==a].groupby("weight").best.mean()
            c,m,ls=STYLE[a]
            ax.plot(z.index,z.values,color=c,lw=1.35 if a==RA else 1,ls=ls,
                    marker=m,ms=3.8,mfc="white",mew=.9)
        ax.set_xticks([0,.5,1])
        ax.set_xlim(-.07,1.07)
        ax.set_ylabel("Mean best re-scored value")
        ax.set_xlabel("Reward multiplier")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="y",color=GRID,lw=.55)
        ax.legend(handles=[key(a) for a in [RA]+controls],ncol=3 if not j else 2,
                  loc="upper center",bbox_to_anchor=(.48,-.31),fontsize=7,columnspacing=.9,handlelength=1.8)
    finish(fig,"S2_reward")


def supplement():
    fig,ax=plt.subplots(figsize=(W,4.05))
    fig.subplots_adjust(left=.215,right=.941,top=.838,bottom=.14)
    order=[OK,BAD,STOP,"other"]
    colors=["#72C5B0","#9CB4D4","#D96325","#3F3649"]
    x=[]
    for seed_id in SEEDS:
        for a in [RA,OLD,NEW]:
            t=data["B",a]
            z=t[(t.seed==seed_id)&(t.evaluation>8)]
            x.append([order.index(o) if o in order else 3 for o in z.outcome])
    ax.imshow(x,aspect="auto",interpolation="none",cmap=ListedColormap(colors),vmin=0,vmax=3,
              extent=(8.5,64.5,17.5,-.5))
    ax.set_yticks(range(18),[LABEL[a] for a in [RA,OLD,NEW]]*6)
    ax.tick_params(axis="y",length=0,labelsize=7)
    for j,row in enumerate(x):
        ax.text(65.3,j,str(row.count(2)),va="center",ha="left",fontsize=7.2)
        ax.axhline(j+.5,c="white",lw=1.95 if j%3==2 else .52)
        if j%3==1:
            ax.text(-.19,j,str(SEEDS[j//3]),ha="right",va="center",fontsize=7.2,
                    transform=ax.get_yaxis_transform(),weight="bold")
    for i in range(9,64): ax.axvline(i+.5,c="white",lw=.22)
    ax.text(65.3,-1.11,"Stops",ha="left",fontsize=7.1)
    ax.set_xticks([9,16,24,32,40,48,56,64])
    ax.set_xlabel("Evaluation number after the shared initialization")
    ax.spines[:].set_visible(False)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,
               ["Feasible","Completed, infeasible","Energy stop","Physical rejection"])],
               ncol=4,loc="upper center",bbox_to_anchor=(.51,.99),handlelength=1.2)
    finish(fig,"S3_caseB_supplement")
def tables():
    outputs={"seed_results":seed,"checkpoints":summary,"paired_by_seed":pairs,"contrasts":contrast,
             "geometry":geom,"reward_by_seed":scores}
    b=seed.groupby(["case","arm"])[["usable","violation","stop","other"]].sum().reset_index()
    b["feasible_pct"]=b.usable*100/336
    b["stop_pct"]=b.stop*100/336
    merged=summary.query("n==64").merge(b,on=["case","arm"]).merge(
        contrast.query("n==64"),how="left",on=["case","group","arm","method","n"])
    outputs["N64"]=merged
    for f,t in outputs.items():
        t.to_csv(out/(f+".csv"),index=False,float_format="%.12g",lineterminator="\n")
    hdr=["Case","Method","Mean","SD","Median","W/T/L","% change","Feasible","Stops"]
    md=["# Numerical tables · R9","",
        "Case A uses Wh (lower is better). Case B uses transport utility (higher is better). "
        "SD is the sample standard deviation across six seeds. W/T/L and mean paired change "
        "are from the perspective of RA-LSBO. Feasible counts and stops exclude N1–8 (336 calls per row). "
        "SCBO* denotes the screened adaptation. The RA-LSBO rows are reused across comparisons.",""]
    tex=["% Requires booktabs. Contains external and ablation tables."]
    for idx,what in enumerate(["External comparison","Ablation"]):
        rows=[]
        for case in "AB":
            for arm in [RA]+(EXT if not idx else ABL[case]):
                x=merged.query("case==@case and arm==@arm").iloc[0]
                fmt=".1f" if case=="A" else ".5f"
                rows.append([case,LABEL[arm],format(x["mean"],fmt),format(x.sd,fmt),format(x["median"],fmt),
                    f"{x.wins:.0f}/{x.ties:.0f}/{x.losses:.0f}" if arm!=RA else "--",
                    f"{x.mean_paired_pct:+.3f}" if arm!=RA else "--",str(x.usable),str(x.stop)])
        md.extend(["## "+what,""," | ".join(hdr)," | ".join(["---","---"]+["---:"]*7)])
        md.extend(" | ".join(r) for r in rows)
        md.append("")
        caption = ("External comparison" if not idx else "Ablation (Case A uses new A1 and Case B uses old A1)")
        tex += ["% "+what,r"\begin{table*}[t]\centering\small",r"\setlength{\tabcolsep}{4pt}",
                r"\caption{"+caption+r" at $N=64$ over six paired seeds. Case A minimizes stored energy consumption (Wh). Case B maximizes transport utility.}",
                r"\begin{tabular}{@{}llrrrrrrr@{}}",r"\toprule",
                " & ".join(hdr).replace("%",r"\%")+r" \\",r"\midrule"]
        for i,r in enumerate(rows):
            if i==len(rows)//2:
                tex.append(r"\midrule")
            tex.append(" & ".join(r)+r" \\")
        tex+=[r"\bottomrule",r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{.98\linewidth}\footnotesize SD is the sample standard deviation. W/T/L and mean paired percentage changes are relative to each control, with gains favoring RA-LSBO. The last two columns count feasible evaluations and energy stops among 336 post-initial calls per method per case. "+
              ("SCBO* is the screened adaptation." if not idx else "The full method is reused from the external comparison.")+
              r"\end{minipage}",r"\end{table*}",""]
    md+=["## First feasible evaluation","",
         "Each entry is an evaluation index. The last columns count seeds with at least one feasible design.","",
         "Case | Method | "+" | ".join(map(str,SEEDS))+" | N8 | N16 | N32",
         " | ".join(["---","---"]+["---:"]*9)]
    for case in "AB":
        for arm in [RA]+EXT+ABL[case]:
            v=seed.query("case==@case and arm==@arm").set_index("seed").loc[SEEDS,"first"]
            md.append(" | ".join([case,LABEL[arm]]+list(map(str,v))+[f"{(v<=n).sum()}/6" for n in (8,16,32)]))
    md+=["","## Case B reward sensitivity","",
         "Mean of per-seed maxima over the same feasible designs. The zero-weight column reports kg/kWh.","",
         "Method | 0 | 0.5 | 1","--- | ---: | ---: | ---:"]
    for a in [RA]+EXT+ABL["B"]:
        md.append(" | ".join([LABEL[a]]+[f"{v:.6f}" for v in scores[scores.arm==a].groupby("weight").best.mean()]))
    md+=["","## RA-LSBO designs at N64","",
         "One best feasible design per seed. The full candidate IDs and eight continuous coordinates are in [geometry.csv](geometry.csv).","",
         "Case | Seed | Layout | Payload (kg) | Area (m²) | Aspect ratio | Selected at | Best value",
         "--- | ---: | --- | ---: | ---: | ---: | ---: | ---:"]
    for r in geom.itertuples():
        md.append(f"{r.case} | {r.seed} | {r.layout} | {r.payload_kg:.1f} | {r.wing_area:.3f} | "
                  f"{r.aspect_ratio:.3f} | {r.best_at} | "+format(r.best,".1f" if r.case=="A" else ".5f"))
    (out/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")
    (out/"tables.tex").write_text("\n".join(tex)+"\n",encoding="utf8")


def matched_budgets():
    """Compare the existing mid-budget checkpoint to complete baseline runs.
    Reference values are retrospective, specific to the seed and the baseline.
    """
    items=[]
    for case in "AB":
        sense=-1 if case=="A" else 1
        for s in SEEDS:
            def series(arm):
                t=data[case,arm]
                return t.loc[t.seed==s].set_index("evaluation").best
            ref=series(RA)
            targets={a:series(a).at[64] for a in EXT}
            strongest=max(EXT,key=lambda a:sense*targets[a])
            for a in EXT+["best_external"]:
                match=strongest if a=="best_external" else a
                v=targets[match]
                passed=ref.index[sense*(ref-v)>=0]
                items.append(dict(case=case,seed=s,control=a,source_arm=match,control64=v,
                    full32=ref.at[32],full64=ref.at[64],gain32=sense*(ref.at[32]-v),
                    gain32_pct=100*sense*(ref.at[32]-v)/v,
                    first_match=int(passed[0]) if len(passed) else np.nan))
    targets=pd.DataFrame(items)
    # Second check, with the same feasible candidates and no low-speed credit.
    raw=read(B,"raw_checkpoints").query("arm==@RA and n==32").set_index("seed").best_value
    pool=scores[scores.weight==0].pivot(index="seed",columns="arm",values="best")[EXT]
    raw_table=pool.copy()
    raw_table["best_control64"]=pool.max(axis=1)
    raw_table["RA32"]=raw
    raw_table["difference"]=raw-pool.max(axis=1)
    raw_table.to_csv(out/"B_raw32_vs_64.csv",float_format="%.12g",lineterminator="\n")
    targets.to_csv(out/"targets.csv",index=False,float_format="%.12g",lineterminator="\n")
    return targets


def lead_panels(abl=False):
    fig,axes=plt.subplots(2,2,figsize=(W,5.16),gridspec_kw={"height_ratios":[1.06,.91]})
    fig.subplots_adjust(left=.115,right=.974,bottom=.098,top=.852,hspace=.65,wspace=.39)
    for j,case in enumerate("AB"):
        comp=ABL[case] if abl else EXT
        start=int(seed.loc[(seed.case==case)&(seed.group!="supplement"),"first"].max())
        ax=axes[0,j]
        title(ax,"ab"[j],"Case "+case+"   /   "+(("Ablation, new A1" if not j else "Ablation, old A1")
                                                if abl else "External comparison"))
        for a in [RA]+comp:
            g=data[case,a].pivot(index="evaluation",columns="seed",values="best").loc[start:]
            check(g.notna().all().all(),"Incomplete trajectory")
            trend(ax,g.index,g.mean(axis=1)/(1 if j else 1000),a)
        ax.grid(axis="y",lw=.52,color=GRID)
        ax.set_xlim(start,64)
        ax.set_xticks(([19,24] if not j else [13,16,24])+[32,40,48,56,64])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f" if j else "%.1f"))
        ax.set_ylabel("Best feasible utility  ↑" if j else "Best feasible energy (kWh)  ↓")
        ax.set_xlabel("Cumulative evaluations")
        ax=axes[1,j]
        title(ax,"cd"[j],"Case "+case+"   /   "+("Paired gains at N64" if abl else "Final designs at N64"))
        group=comp if abl else [RA]+comp
        for k,a in enumerate(group):
            y=len(group)-k-1
            highlight=a==(LOCAL if abl else RA)
            if highlight: ax.axhspan(y-.5,y+.5,color="#E0F3ED",zorder=0)
            elif k%2==0: ax.axhspan(y-.5,y+.5,color="#F3F6F8",zorder=0)
            if abl:
                v=pairs.query("case==@case and arm==@a and n==64").set_index("seed").loc[SEEDS].advantage
            else:
                v=seed.query("case==@case and arm==@a").set_index("seed").loc[SEEDS].best64
            v=v.to_numpy()/(1 if j else 1000)
            for idx,(val,c,m) in enumerate(zip(v,SEED_COLORS,MARK)):
                ax.scatter(val,y+(.3-idx*.12),s=15,color=c,marker=m,edgecolors="white",lw=.35,zorder=4)
            ax.vlines(v.mean(),y-.40,y+.40,color=INK,lw=1.45,zorder=2)
            if abl:
                ax.text(.99,y,f"{sum(v>0)}W  {sum(v<0)}L",va="center",ha="right",fontsize=6.8,
                        color=TEAL if highlight else SLATE,transform=ax.get_yaxis_transform(),
                        fontweight="bold" if highlight else "normal")
        ax.set_ylim(-.5,len(group)-.5)
        ax.set_yticks(range(len(group)),[LABEL[a] for a in group[::-1]])
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        if abl:
            ax.axvline(0,color=SLATE,ls="--",lw=.9)
            ax.set_xlim((-.105,.19) if j else (-1.22,4.62))
            ax.set_xticks([-.10,-.05,0,.05,.1,.15] if j else [-1,0,1,2,3,4])
            ax.set_xlabel("RA-LSBO − control (utility)" if j else "Control − RA-LSBO (kWh)")
        else:
            ax.set_xlim((1.57,1.88) if j else (41.98,47.02))
            ax.set_xticks([1.60,1.65,1.70,1.75,1.80,1.85] if j else [42,43,44,45,46,47])
            ax.set_xlabel("Transport utility  ↑" if j else "Stored energy consumption (kWh)  ↓")
            ax.grid(axis="x",lw=.5,color=GRID)
    handles=[key(RA),key(NEW,"A1 (case-specific)"),key(LOCAL),key(DROP)] if abl else [key(a) for a in [RA]+EXT]
    fig.legend(handles=handles,ncol=len(handles),loc="upper center",bbox_to_anchor=(.53,.992),handlelength=2.6)
    fig.legend(handles=seedkeys()+[Line2D([],[],color=INK,ls="",marker="|",mew=1.4,ms=8,label="Mean")],
               ncol=7,loc="upper center",bbox_to_anchor=(.52,.477),columnspacing=1,handlelength=.9)
    finish(fig,"P3_ablation" if abl else "P1_external")


def efficiency():
    fig,axes=plt.subplots(2,2,figsize=(W,4.94),gridspec_kw={"height_ratios":[.95,1]})
    fig.subplots_adjust(left=.116,right=.977,bottom=.104,top=.86,wspace=.37,hspace=.62)
    for j,case in enumerate("AB"):
        q=targets[targets.case==case]
        ax=axes[0,j]
        title(ax,"ab"[j],"Case "+case+"   /   RA-LSBO N32 vs. N64")
        for idx,arm in enumerate(EXT):
            y=3-idx
            v=q[q.control==arm].set_index("seed").loc[SEEDS].gain32_pct
            if idx%2==0: ax.axhspan(y-.5,y+.5,color="#F1F5F7",zorder=0)
            for k,(a,c,m) in enumerate(zip(v,SEED_COLORS,MARK)):
                ax.scatter(a,y+.3-k*.12,s=16,marker=m,color=c,zorder=4,edgecolors="white",lw=.3)
            ax.vlines(v.mean(),y-.38,y+.38,color=INK,lw=1.5,zorder=2)
        ax.set_ylim(-.5,3.5)
        ax.set_yticks(range(4),[LABEL[a] for a in EXT[::-1]])
        ax.set_xlim(-.42,13.2)
        ax.set_xticks(range(0,13,2))
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.axvline(0,color=SLATE,ls="--",lw=.9)
        ax.set_xlabel("Energy reduction (%)" if not j else "Utility increase (%)")
        ax=axes[1,j]
        title(ax,"cd"[j],"Case "+case+"   /   Best N64 target")
        h=q[q.control=="best_external"].first_match
        check(len(h)==6 and h.notna().all(),"Use censored targets for incomplete runs")
        n=np.arange(0,65)
        count=np.array([(h<=x).sum() for x in n])
        ax.axvspan(0,8,color="#E9EFF4",lw=0)
        ax.axvline(32,color=SLATE,ls="--",lw=.9)
        ax.step(n,count,where="post",color=TEAL,lw=1.8)
        for value in h:
            ax.scatter(value,(h<=value).sum(),s=16,color=TEAL,edgecolors="white",lw=.55,zorder=3)
        ax.text(35,4.62,f"Median: {h.median():g} calls",color=INK,fontsize=7.8,fontweight="bold")
        ax.text(35,3.81,f"6/6 by N{int(h.max())}",color=TEAL,fontsize=7.8)
        ax.set_xlim(0,64)
        ax.set_ylim(-.14,6.32)
        ax.set_xticks(range(0,65,8))
        ax.set_yticks(range(7))
        ax.set_ylabel("Seeds reaching target")
        ax.grid(axis="y",lw=.5,color=GRID)
        ax.set_xlabel("RA-LSBO evaluations (including N1–8)")
    fig.legend(handles=seedkeys()+[Line2D([],[],color=INK,ls="",marker="|",mew=1.4,ms=8,label="Mean")],
               ncol=7,loc="upper center",bbox_to_anchor=(.51,.992),columnspacing=1,handlelength=.9)
    finish(fig,"P2_efficiency")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"build")
    parser.add_argument("--formats",nargs="+",choices=["png","pdf","svg"],default=["pdf","png"])
    parser.add_argument("--dpi",type=int,default=300)
    args=parser.parse_args()
    formats,out=args.formats,args.out
    data=load()
    seed,summary,pairs,contrast=aggregate(data)
    geom,bounds=geometry()
    scores=sensitivity(data)
    out.mkdir(exist_ok=True,parents=True)
    tables()
    targets=matched_budgets()
    lead_panels()
    efficiency()
    lead_panels(abl=True)
    for func in [convergence,paired,outcomes,aircraft,small_multiples,reward,supplement]:
        func()
    print("Checked all input CSVs, shared rows, trajectories, checkpoints and paired results.")
    print("Wrote ten figures and numerical tables to",out)
