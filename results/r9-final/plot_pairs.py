"""Regenerate the two descriptive paired comparison figures with Matplotlib."""
from pathlib import Path
import csv, statistics
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
root=Path(__file__).resolve().parent
mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'r9-20','font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#9baebc','text.color':'#18374c','xtick.color':'#254452','ytick.color':'#254452'})
for folder,name in [('ablation20','A3'),('external20','CBOB')]:
    dest=root/folder
    data=list(csv.DictReader((dest/'paired.csv').open()))
    fig,axs=plt.subplots(1,2,figsize=(11,7.8),sharey=True)
    fig.subplots_adjust(left=.115,right=.97,top=.816,bottom=.15,wspace=.13)
    fig.text(.045,.945,f'RA-LSBO compared with {name} at N64',weight='bold',fontsize=17)
    fig.text(.045,.903,'Each row is one paired seed. Positive differences favor RA-LSBO.',fontsize=11)
    for ax,c in zip(axs,'AB'):
        rows=[r for r in data if r['budget']=='64' and r['case']==c and r['method']==name]
        assert len(rows)==20
        d=[float(r["ra_advantage"])/(1000 if c=='A' else 1) for r in rows]
        y=list(range(20))
        colors=['#6a72a0' if j<6 else '#087b78' for j in y]
        ax.axvline(0,color='#415665',lw=1.15)
        ax.axhline(5.5,color='#acbac5',linestyle=(0,(3,3)),lw=.9)
        ax.hlines(y,0,d,colors=colors,alpha=.68,lw=1.6)
        ax.scatter(d,y,c=colors,s=38,zorder=5,edgecolor='white',linewidth=.7)
        ax.set_ylim(19.65,-.65)
        ax.set_yticks(y,[r["seed"] for r in rows]);ax.tick_params(axis='y',length=0,pad=9)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e4ebef',lw=.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
        ax.set_xlabel(f'{name} − RA-LSBO  (kWh)' if c=='A' else f'RA-LSBO − {name}  (transport utility)',labelpad=10)
        ax.set_title(f'Case {c}    |    {sum(v>0 for v in d)} wins, {sum(v<0 for v in d)} losses',loc='left',weight='bold',fontsize=12,pad=12)
    fig.text(.115,.032,'Original 6 seeds',color='#6a72a0',weight='bold')
    fig.text(.32,.032,'Additional 14 seeds',color='#087b78',weight='bold')
    fig.text(.64,.032,'Best feasible design within 64 evaluations',fontsize=9)
    fig.savefig(dest/'paired_n64.svg',metadata={'Date':None})
    plt.close(fig)
