from compute import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle,ConnectionPatch
from matplotlib.colors import to_rgb
from scipy.stats import gaussian_kde
fonts=sorted((root/'fonts').glob('texgyreheros-*.ttf'))
for path in fonts:fm.fontManager.addfont(str(path))
plt.rcParams.update({'font.family':fm.FontProperties(fname=str(fonts[0])).get_name() if fonts else 'DejaVu Sans','font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'axes.linewidth':.75,'axes.edgecolor':'#263243','text.color':'#202A38','axes.labelcolor':'#202A38','xtick.labelsize':8.5,'ytick.labelsize':8.5,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':8.2,'legend.frameon':False,'pdf.fonttype':42})
colors=dict(zip(methods,['#536FE0','#C16B38','#16877C','#905D9E','#CE5878','#617F98','#C29B28','#595B64','#E67F66','#BE577C','#7567A7']))
labels={'A1':'w/o Censored Observations','A2':'w/o Cross-Layout Risk Sharing','A3':'w/o Process-Risk Weighting','SCBO adapted':'SCBO (adapted)'}
name=lambda m:labels.get(m,m)
ink='#293444'
def save(fig,group,title):
 folder=root/group;paper=folder/'Paper';paper.mkdir(exist_ok=True,parents=True)
 opts=dict(bbox_inches='tight',pad_inches=.10,facecolor='white')
 fig.savefig(folder/(title+'.png'),dpi=180,**opts)
 for extn in ['pdf','png','svg']:fig.savefig(paper/(title+'.'+extn),dpi=600,**opts)
 plt.close(fig)
def style(m,ms):
 i=ms.index(m)
 return dict(color=colors[m],ls=['-','--','-.',':',(0,(5,1,1,1)),(0,(3,1,1,1,1,1)),(0,(6,2)),(0,(2,1))][i],marker='os^DPvXh'[i],mec=ink,mew=.3,ms=3.8,lw=1.55 if not i else 1.2)
def convergence(group,ms):
 external=ms==ext
 fig,(ax,z)=plt.subplots(1,2,figsize=(7.65,3.88),gridspec_kw={'width_ratios':[1.65,1]})
 fig.subplots_adjust(left=.09,right=.93,top=.85,bottom=.28,wspace=.14)
 handles=[]
 for i,m in enumerate(ms):
  avg=np.nanmean(best[m],axis=0);q=np.nanpercentile(best[m],[25,75],axis=0)
  ax.fill_between(x,*q,color=colors[m],alpha=.065 if external else .105,lw=0,step='post')
  kw=style(m,ms);handles.append(Line2D([],[],label=name(m),**kw))
  for a in [ax,z]:a.step(x,avg,where='post',markevery=list(range(7,64,8)) if a==ax else [42+i%4,50+i%4,58+i%4],**kw,zorder=10 if i==0 else 4)
 ax.set(xlim=(0,64),xticks=range(0,65,8),ylabel='Mean best feasible mission time (min)')
 for a in [ax,z]:a.set_xlabel('Function evaluations')
 ax.axvline(8,ls=':',color='#6d7581',lw=.8);ax.annotate('Initial end',(8,1),xycoords=ax.get_xaxis_transform(),xytext=(0,2),textcoords='offset points',ha='center',fontsize=7.4)
 ax.set_title('Full history',loc='left',pad=15);z.set_title('Evaluations 40–64',loc='left',pad=15)
 z.set(xlim=(40,64),xticks=range(40,65,4));z.yaxis.tick_right();z.tick_params(axis='y',left=True)
 z.relim();z.autoscale_view();vals=np.array([np.nanmean(best[m][:,39:],axis=0) for m in ms]);z.set_ylim(vals.min()-.17,vals.max()+.17)
 bot,top=z.get_ylim();ax.add_patch(Rectangle((40,bot),24,top-bot,fill=False,ec='#7a8596',lw=.6,ls='--'))
 for j,v in enumerate([bot,top]):fig.add_artist(ConnectionPatch((64,v),(0,j),coordsA=ax.transData,coordsB=z.transAxes,color='#a6abb5',lw=.6,zorder=-1))
 handles.append(Patch(facecolor='#aaaeb6',alpha=.35,label='Seed IQR'))
 fig.legend(handles=handles,ncol=5 if external else 3,loc='lower center',bbox_to_anchor=(.51,.01),columnspacing=1.25,handlelength=2,handletextpad=.55)
 save(fig,group,'01_Convergence')
def clean(ax):
 for side in ['top','left','right']:ax.spines[side].set_visible(False)
 ax.tick_params(axis='y',length=0,pad=7);ax.tick_params(top=False,direction='out');ax.set_axisbelow(True);ax.grid(axis='x',lw=.45,color='#e0e4ec')
def rain(group):
 fig,ax=plt.subplots(figsize=(7.7,5.25));fig.subplots_adjust(left=.18,right=.82,top=.89,bottom=.115);clean(ax)
 ax.set(ylim=(7.52,-.54),yticks=range(8),yticklabels=list(map(name,ext)),xlabel='Best feasible mission time at N64 (min)')
 low=min(np.nanmin(best[m][:,-1]) for m in ext);hi=max(np.nanmax(best[m][:,-1]) for m in ext);ax.set_xlim(low-.42,hi+.42)
 for j,title in enumerate(['Mean ± SD','Solved']):ax.text(1.12+j*.16,1.02,title,transform=ax.transAxes,ha='center',fontsize=8.2,weight='bold')
 for i,m in enumerate(ext):
  v=best[m][:,-1];v=v[np.isfinite(v)];col=colors[m];xx=np.linspace(min(v),max(v),250);den=gaussian_kde(v)(xx);q1,med,q3=np.percentile(v,[25,50,75]);t=results[m]
  ax.fill_between(xx,i-.07,i-.07-.34*den/den.max(),color=col,alpha=.32,lw=0);ax.plot(xx,i-.07-.34*den/den.max(),color=col,lw=.9)
  ax.plot([v.min(),v.max()],[i,i],color=col,lw=.85);ax.add_patch(Rectangle((q1,i-.056),q3-q1,.112,fc=col,ec=col,lw=.6,zorder=3));ax.plot([med,med],[i-.065,i+.065],c='white',lw=1.25,zorder=4)
  ax.scatter(v,i+np.random.default_rng(97+i).uniform(.135,.365,len(v)),s=13,c=col,edgecolors='white',linewidths=.3,zorder=4)
  for j,text in enumerate([f"{t['mean']:.2f} ± {t['sd']:.2f}",f'{len(v)}/20']):ax.text(1.12+j*.16,i,text,transform=ax.get_yaxis_transform(),ha='center',va='center',fontsize=8.2,weight='bold' if not i else 'normal')
 ax.get_yticklabels()[0].set_weight('bold');save(fig,group,'03_Raincloud_N64')
def bars(group):
 fig,axes=plt.subplots(2,2,figsize=(7.35,3.85))
 fig.subplots_adjust(left=.063,right=.985,top=.923,bottom=.115,wspace=.143,hspace=.28)
 metrics=[('AUC','(a)  Attainment AUC (%)','.2f',80),
          ('sd','(b)  Final SD (min)','.3f',4),
          ('feasible_pct','(c)  Feasible evaluations (%)','.2f',80),
          ('Brier','(d)  Holdout Brier score at N64','.4f',.8)]
 for ax,(k,title,fmt,limit) in zip(axes.flat,metrics):
  ax.set_title(title,loc='left',pad=5,fontsize=9.6)
  ax.set(ylim=(0,limit),yticks=np.linspace(0,limit,5),xticks=[],xlim=(-.55,3.55))
  ax.set_axisbelow(True);ax.grid(axis='y',lw=.42,color='#e1e6ee')
  for i,m in enumerate(abl):
   v=results[m][k]
   ax.bar(i,v,width=.62,color=colors[m],edgecolor=ink,lw=.35,alpha=.9)
   ax.annotate(format(v,fmt),(i,v),xytext=(0,2),textcoords='offset points',ha='center',fontsize=8.2)
 fig.legend(handles=[Patch(fc=colors[m],label=name(m)) for m in abl],ncol=4,
            loc='lower center',bbox_to_anchor=(.512,.005),borderaxespad=0,
            handlelength=1.28,handletextpad=.5,columnspacing=1.25,fontsize=8.05)
 save(fig,group,'02_AUC_SD_Feasible_Brier')
attrows=[]
def attainment(group,ms):
 ends=np.concatenate([best[m][:,-1] for m in ms]);grid=np.linspace(np.nanmin(ends),np.nanmax(ends),101)
 fig,ax=plt.subplots(figsize=(6.85,3.94));fig.subplots_adjust(left=.13,right=.975,top=.865,bottom=.285)
 for i,m in enumerate(ms):
  rate=100*(best[m][:,:,None]<=grid).mean((0,2));assert np.all(np.diff(rate)>=0)
  ax.step(np.arange(65),np.r_[0,rate],where='post',**style(m,ms),markevery=range(8,65,8),zorder=10 if i==0 else 3,label=name(m))
  attrows.extend(dict(group=group,method=m,n=n,attained_pct=r,low_min=grid[0],high_min=grid[-1]) for n,r in enumerate(np.r_[0,rate]))
 ax.set(xlim=(0,64),xticks=range(0,65,8),ylim=(-1,100),yticks=range(0,101,20),xlabel='Function evaluations',ylabel='Targets reached (%)');ax.set_title('Target attainment',loc='left',pad=16)
 ax.axvline(8,color='#777777',ls=':',lw=.7);ax.annotate('Initial end',(8,1),xycoords=ax.get_xaxis_transform(),xytext=(0,2),textcoords='offset points',ha='center',fontsize=7.3)
 fig.legend(loc='lower center',ncol=4 if ms==ext else 2,bbox_to_anchor=(.52,.013),columnspacing=1.55,handlelength=2)
 save(fig,group,'02_Target_Attainment')
convergence('外部算法对比',ext)
attainment('外部算法对比',ext)
write('attainment',attrows)
rain('外部算法对比')
convergence('消融实验对比',abl)
bars('消融实验对比')
