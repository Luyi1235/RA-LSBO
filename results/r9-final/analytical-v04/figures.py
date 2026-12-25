import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
import sys
plt.rcParams.update({'font.size':9.6,'axes.labelcolor':'#143349','axes.edgecolor':'#98a5ac','xtick.color':'#21435a','ytick.color':'#21435a','text.color':'#102e41','pdf.fonttype':42,'svg.fonttype':'none'})
ra='#006e72';a2='#be5722';ink='#29455a'
pal=[ra,'#6d7693',a2,'#638b31','#8998a1']
families=['Twin','Tip','DEP4','DEP6','DEP8']
colors=['#347f8a','#284661','#cf7628','#9a4961','#7350a1']
def setup():
    fig,axs=plt.subplots(2,2,figsize=(11,7.15))
    fig.subplots_adjust(left=.08,right=.96,top=.933,bottom=.095,hspace=.49,wspace=.285)
    for ax in axs.flat:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',lw=.63,color='#dfebef')
        ax.set_axisbelow(True)
    return fig,axs.flat
def title(ax,text):ax.set_title(text,loc='left',pad=10,fontsize=11.6,fontweight='bold')
def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig('RA-LSBO-v04-'+name+'.'+ext,dpi=230)
    plt.close(fig)
def phys():
    fig,(a,b,c,d)=setup()
    title(a,'(a)  Ground roll under powered lift')
    v=pd.read_csv('sample.csv.gz')
    for i,(f,col) in enumerate(zip(families,colors)):
        sub=v[v.layout==f].roll.dropna()
        q=sub.quantile([.10,.25,.50,.75,.90]).values
        a.vlines(i,q[0],q[4],color=col,lw=1.3)
        a.vlines(i,q[1],q[3],color=col,lw=11)
        a.scatter(i,q[2],s=25,color='white',edgecolor=col,zorder=3)
        a.text(i,q[4]+7,str(round(q[2])),ha='center',fontsize=9.5)
    a.axhline(241,color='#884023',lw=1.1,ls='--');a.text(3.47,248,'241 m',color='#884023',ha='right',fontsize=8.5)
    a.set(xlim=(-.5,4.5),xticks=range(5),xticklabels=families,ylabel='Ground roll (m)',ylim=(70,365))
    title(b,'(b)  Fastest feasible propulsion layout')
    g=pd.read_csv('competition.csv').set_index('mode').loc[['v03','v03_241','open','both']]
    lo=np.zeros(4)
    for f,col in zip(families,colors):
        t=g[f].values
        b.barh(np.arange(4),t,left=lo,color=col,label=f,height=.53)
        for j,(l,w) in enumerate(zip(lo,t)):
            if w>24:b.text(l+w/2,j,str(w),color='white',ha='center',va='center',fontsize=9)
        lo+=t
    for i,h in enumerate(lo):b.text(h+6,i,str(int(h)),va='center',fontsize=9)
    b.set(yticks=range(4),yticklabels=['v0.3  500 m','v0.3  241 m','v0.4  500 m','v0.4  dual'],xlim=(0,375),ylim=(3.52,-1.04),xlabel='Designs with a feasible speed (out of 512)')
    b.legend(loc='upper center',frameon=False,ncol=5,fontsize=8.5,columnspacing=.9,handlelength=1.15)
    b.grid(False,axis='y')
    title(c,'(c)  Risk of early termination by speed')
    for f,col in zip(families,colors):
        t=v[(v.layout==f)&(v.code>0)]
        z=t.code.eq(1).groupby(((t.v-46)//3)*3+47.5).agg(['mean','size'])
        z=z[z['size']>=10]
        c.plot(z.index,z['mean'],lw=1.65,color=col,label=f,marker='o',markersize=3)
    c.yaxis.set_major_formatter(PercentFormatter(1))
    c.set(xlabel='Reference cruise speed (m/s)',ylabel='Early stops after screening',ylim=(0,1.09))
    c.legend(frameon=False,loc='lower right',ncol=2,fontsize=8.5)
    title(d,'(d)  Cross-layout early-stop correlation')
    h=pd.read_csv('correlation.csv')
    for i,r in h.iterrows():
        d.plot([r.r_speed,r.r],[i,i],lw=1.1,color='#9faeb3')
    d.scatter(h.r,range(10),s=25,c=ink,label='Raw',zorder=3)
    d.scatter(h.r_speed,range(10),s=27,c='#d17e2a',marker='s',label='Speed centered',zorder=3)
    d.set(yticks=range(10),yticklabels=[f'{r.first} / {r.second}' for r in h.itertuples()],xlabel='Pearson correlation',xlim=(.4,1),ylim=(9.7,-1.92))
    d.tick_params(axis='y',labelsize=8.5)
    d.legend(loc='upper right',ncol=2,fontsize=8.4,frameon=False)
    save(fig,'space')
def results():
    fig,(a,b,c,d)=setup()
    t=pd.read_csv('summary.csv')
    s=t[t.version=='v04'];p=pd.read_csv('paired.csv').query('n==64')
    title(a,'(a)  Best feasible mission time')
    arms=['RA','A1','A2','A3','Sobol']
    labels=['RA-LSBO','A1','A2','A3','Sobol']
    for i,(arm,col,label) in enumerate(zip(arms,pal,labels)):
        z=s[(s.arm==arm)&(s.n>=16)]
        a.plot(z.n,z['median'],marker='os^Dv'[i],markersize=4,color=col,lw=2 if i in (0,2) else 1.3,ls='-' if i in (0,2) else '--',label=label)
    a.set(xlabel='Evaluations',ylabel='Median time (min)',xticks=[16,32,48,64])
    a.legend(ncol=2,fontsize=8.2,frameon=False,loc='upper right')
    title(b,'(b)  Outcomes of active evaluations')
    data=s[s.n==64].set_index('arm').loc[arms]
    base=np.zeros(len(arms))
    for label,v,col in [('Feasible',data.pass_rate,ra),('Over at end',1-data.pass_rate-data.stop_rate,'#e3b879'),('Stopped',data.stop_rate,'#b6c4cf')]:
        b.bar(range(len(arms)),v.values,width=.68,bottom=base,color=col,label=label)
        base+=v.values
    for j,v in enumerate(data.pass_rate):
        b.text(j,1.038,f'{v:.1%}',ha='center',color=ra,fontsize=9)
    b.set(xticks=range(len(arms)),xticklabels=labels,ylim=(0,1.32),yticks=[0,.25,.5,.75,1],ylabel='Share of N9–64 calls')
    b.yaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,fontsize=8.5,ncol=3,loc='upper center',columnspacing=1.1,handlelength=1.2)
    title(c,'(c)  N64 paired advantage over A2')
    for j,ver in enumerate(['v03','v04']):
        u=p[ver+'_gap_s'].to_numpy()
        c.scatter(j+np.linspace(-.16,.16,len(u)),u,c=np.where(u>0,ra,a2),s=22,edgecolor='white',lw=.5,zorder=3)
        c.plot([j-.24,j+.24],[np.nanmedian(u)]*2,color=ink,lw=2.3,zorder=4)
    c.axhline(0,color=ink,lw=.8,ls='--')
    c.set(xticks=[0,1],xticklabels=['v0.3','v0.4'],xlim=(-.4,1.4),ylabel='A2 − RA-LSBO (s)',xlabel='Positive favors RA-LSBO')
    title(d,'(d)  v0.4 paired outcomes against A2')
    data=s[(s.arm=='A2')&(s.n>8)]
    base=np.zeros(4)
    for label,val,col in [('Wins',data.wins,ra),('Ties',data.ties,'#91a9ba'),('Losses',data.losses,a2),('Unranked',20-data.pairs,'#d6dddf')]:
        d.bar(np.arange(4),val,bottom=base,color=col,label=label,width=.62)
        for j,h in enumerate(val):
            if h:d.text(j,base[j]+h/2,str(h),ha='center',va='center',color='white' if label in ['Wins','Losses'] else ink,fontsize=9)
        base+=val.values
    d.set(xticks=range(4),xticklabels=['N16','N32','N48','N64'],ylim=(0,24),ylabel='Paired seeds',xlabel='Evaluation budget')
    d.legend(loc='upper center',frameon=False,ncol=4,columnspacing=1.,fontsize=8,handlelength=1.)
    save(fig,'ablation')
if __name__=='__main__':
    phys()
    if 'space' not in sys.argv:results()
