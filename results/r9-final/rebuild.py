"""Rebuild the paper tables without calling an optimizer or physical solver. Python 3.11+, scipy."""
import csv, json, hashlib, math, statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from scipy.stats import wilcoxon, binomtest
from sys import argv
from report_scope import split, six_view
root=Path(__file__).resolve().parent
src=root/'sources'
out=root/'tables'
if not __debug__:
    raise RuntimeError("Run without -O to retain validation")
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rs):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rs[0],lineterminator='\n')
        w.writeheader(); w.writerows(rs)
def js(p):return json.loads(p.read_text())
def opt(x):return float(x) if x else None
def check(p,h):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(p)
for line in (root/'inputs.sha256').read_text().splitlines():
    h,p=line.split(maxsplit=1);check(root/p,h)
if '--full' in argv:
    for d in ('reference','ArchSBO','CBOB','A3','A12','analytical-external'):
        for line in (src/d/'SHA256SUMS.txt').read_text().splitlines():
            h,p=line.split(maxsplit=1);check(src/d/p,h)
    for line in (root/'analytical-v04/SHA256SUMS').read_text().splitlines():
        h,p=line.split(maxsplit=1);check(root/'analytical-v04'/p,h)
RA='RA-LSBO'
arch=src/'ArchSBO'
arch_meta=js(arch/'report.json')
ARCH=arch_meta['policy']
assert ARCH=='archsbo_kpls_gate_random100'
assert arch_meta['five_method_reference']==js(src/'versions.json')['reference']['commit']
assert arch_meta['online_evaluations']==2240 and arch_meta['trajectories']==40
A3='no_process_risk_decision'
names={RA:RA,ARCH:'ArchSBO','logcei_screened_online':'logCEI','scbo_screened_online':'SCBO adapted',
       'mixed_variable_ga':'GA','random_search':'Random Search','cbob':'CBOB',
       'local_risk':'A2','complete_observations_only':'A1','no_partial_energy':'A1',A3:'A3'}
seeds=js(src/'CBOB/report.json')['seeds']
assert len(set(seeds))==20 and seeds[:6]==[104729,130363,155921,196613,230003,262147]
ns=(8,16,32,48,64)
assert js(src/'reference/report.json')['seeds']==seeds
assert js(src/'A3/report.json')['algorithm']==A3
rows={}
def put(c,s,k,n,v,feas):
    s,n=int(s),int(n)
    assert c in 'AB' and s in seeds and n in ns and 0<=feas<=n
    assert (feas==0)==(v is None) and (v is None or math.isfinite(v) and v>0)
    key=(c,s,n,names[k])
    assert key not in rows
    rows[key]=(k,v,feas)
def direction(c):return -1 if c=='A' else 1
def pick(r):return (r['outcome'],r['value'],r['best'],r['layout'])
a3stats=[]
for c in 'AB':
    folder=src/'A3'/('case'+c)
    ref=src/'reference'/('case'+c)
    data=folder/'all20-n64'
    cp=read(data/'checkpoints.csv')
    for n in ns[1:-1]:
        sub=read(folder/f'all20-n{n}/checkpoints.csv')
        assert sub==[r for r in cp if int(r['n'])<=n]
    reference=read(ref/'external_checkpoints.csv')
    assert [r for r in cp if r['arm']==RA]==[r for r in reference if r['arm']==RA]
    combined=reference+[r for r in cp if r['arm']==A3]
    for r in combined:put(c,r['seed'],r['arm'],r['n'],opt(r['best_value']),int(r['feasible']))
    history=defaultdict(list)
    for r in read(ref/'external_trajectories.csv'):
        history[int(r['seed']),r['arm']].append(r)
    for r in read(data/'trajectories.csv'):
        s,i=int(r['seed']),int(r['evaluation'])
        if r['arm']==RA:assert pick(r)==pick(history[s,RA][i-1])
        else:
            assert r['arm']==A3
            history[s,A3].append(r)
    # KPLS40 stores one checkpoint per snapshot. Its N64 history includes
    # the same RA comparator and shared initial designs as the five-method archive.
    adir=arch/f'case{c}'
    assert js(adir/'plan.json')['seeds']==seeds
    for n in ns[1:]:
        snap=read(adir/f'all20-n{n}/checkpoints.csv')
        assert len(snap)==40 and {(int(r['seed']),r['arm']) for r in snap}=={
            (s,k) for s in seeds for k in (RA,ARCH)}
        for r in snap:
            s=int(r['seed'])
            assert int(r['n'])==n and int(r['initial_feasible'])==sum(
                t['outcome']=='completed_usable' for t in history[s,RA][:8])
            value=opt(r['best_value'])
            count=int(r['feasible'])
            if r['arm']==RA:
                assert rows[c,s,n,RA]==(RA,value,count)
            else:
                put(c,s,ARCH,n,value,count)
    seq=read(adir/'all20-n64/trajectories.csv')
    assert len(seq)==2560 and len({(r['seed'],r['arm'],r['evaluation']) for r in seq})==2560
    for r in seq:
        s,i=int(r['seed']),int(r['evaluation'])
        assert 1<=i<=64 and s in seeds
        if r['arm']==RA:
            assert pick(r)==pick(history[s,RA][i-1])
        else:
            assert r['arm']==ARCH
            history[s,ARCH].append(r)
    assert len(history)==140
    outcomes=Counter(r['outcome'] for s in seeds for r in history[s,ARCH][8:])
    assert outcomes==arch_meta['cases'][c]['outcomes']
    for (s,k),g in history.items():
        assert list(map(lambda r:int(r['evaluation']),g))==list(range(1,65))
        assert list(map(pick,g[:8]))==list(map(pick,history[s,RA][:8]))
        for n in ns:
            valid=[opt(r['value']) for r in g[:n] if r['outcome']=='completed_usable']
            v=(min if c=='A' else max)(valid,default=None)
            if n==8:put(c,s,k,n,v,len(valid))
            assert rows[c,s,n,names[k]]==(k,v,len(valid))
            if n>8 and k in (RA,A3):
                outcomes=Counter(r['outcome'] for r in g[8:n])
                a3stats.append(dict(case=c,seed=s,method=names[k],budget=n,online=n-8,
                    usable=outcomes['completed_usable'],energy_stop=outcomes['engineering_energy_stop'],
                    violation=outcomes['completed_constraint_violation'],
                    other=n-8-sum(outcomes[i] for i in ['completed_usable','engineering_energy_stop','completed_constraint_violation']),
                    first_feasible=next((i for i,r in enumerate(g[:n],1) if r['outcome']=='completed_usable'),None)))
    hist=Counter(r['outcome'] for (s,k),g in history.items() if k==A3 for r in g[8:])
    assert hist==js(src/'A3/report.json')['outcomes'][c]
save(root/'ablation20/process.csv',a3stats)
for a in read(src/'A12/checkpoints.csv'):
    k=a['algorithm'];c=a['case']
    assert k in ('local_risk','complete_observations_only' if c=='A' else 'no_partial_energy') and names[k]==a['ablation']
    assert int(a['shared'])==8 and int(a['online'])==int(a['checkpoint'])-8
    value=opt(a['best_objective_Wh' if c=='A' else 'best_score'])
    put(c,a['seed'],k,a['checkpoint'],value,int(a['usable_observations']))
audit=read(src/'CBOB/cbo_audit.csv')
by_slot={(x['case'],int(x['seed']),int(x['evaluation'])):x for x in audit}
assert len(audit)==len(by_slot)==2240
assert set(js(src/'CBOB/evidence/index.json'))=={f'case{c}/{s}/cbob/{i:03d}' for c,s,i in by_slot}
for x in audit:
    assert int(x['native_asks'])-int(x['rejected_native_asks'])==int(not x['fallback_reason'])
    assert (x['fallback_reason']=='native_limit')==(int(x['rejected_native_asks'])==100)
for x in read(src/'CBOB/checkpoints.csv'):
    c=x['case'];s=int(x['seed']);n=int(x['checkpoint'])
    assert int(x['shared_slots'])==8 and int(x['online_slots'])==n-8
    count=rows[c,s,8,RA][2]+sum(by_slot[c,s,i]['outcome']=='completed_usable' for i in range(9,n+1))
    assert count==int(x['feasible_observations'])
    if x['best_evaluation'] and int(x['best_evaluation'])>8:
        assert by_slot[c,s,int(x['best_evaluation'])]['outcome']=='completed_usable'
    put(c,s,'cbob',n,opt(x['best_objective_Wh' if c=='A' else 'best_score']),count)
methods=list(dict.fromkeys(names.values()))
assert len(rows)==2000 and len(methods)==10
groups={'all20':seeds,'original6':seeds[:6],'added14':seeds[6:]}
def study(k):
    return 'common' if k==RA else 'ablation' if k in ('A1','A2','A3') else 'external'
def arm(c,s,n,k):
    key,v,num=rows[c,s,n,k]
    return dict(case=c,study=study(k),seed=s,cohort='original6' if s in seeds[:6] else 'added14',
                method=k,algorithm=key,budget=n,metric='stored_Wh_min' if c=='A' else 'R9_utility_max',
                best=v,feasible=num,initial_feasible=rows[c,s,8,k][2],online_usable=num-rows[c,s,8,k][2])
long=[];desc=[];pairs=[];summary=[]
for c in 'AB':
    for k in methods:
        for s in seeds:
            assert rows[c,s,8,k][1:]==rows[c,s,8,RA][1:]
            last=None;count=0
            for n in ns:
                r=arm(c,s,n,k)
                assert count<=r['feasible']<=n
                assert last is None or (r['best']-last)*direction(c)>=-1e-12
                last=r['best']; count=r['feasible'];long.append(r)
                if k!=RA and n>8:
                    t=arm(c,s,n,RA)
                    x,y=t['best'],r['best']
                    gap=None if x is None or y is None else direction(c)*(x-y)
                    pairs.append(dict(case=c,study=study(k),method=k,algorithm=r['algorithm'],seed=s,cohort=r['cohort'],
                        budget=n,ra_best=x,control_best=y,ra_advantage=gap,relative_pct=None if gap is None else 100*gap/y,
                        ra_online_usable=t['online_usable'],control_online_usable=r['online_usable']))
        for n in ns[1:]:
            for group,ss in groups.items():
                g=[arm(c,s,n,k) for s in ss]
                vals=[r['best'] for r in g if r['best'] is not None]
                q=st.quantiles(vals,n=4,method='inclusive')
                slots=len(g)*(n-8)
                ok=sum(r['online_usable'] for r in g)
                desc.append(dict(case=c,study=study(k),method=k,algorithm=g[0]['algorithm'],budget=n,cohort=group,
                            seeds=len(ss),solved=len(vals),mean=st.mean(vals),sd=st.stdev(vals),median=q[1],
                            q25=q[0],q75=q[2],online_usable=ok,online_slots=slots,online_usable_pct=100*ok/slots))
                if k==RA:continue
                z=[p for p in pairs if p['case']==c and p['method']==k and p['budget']==n and p['seed'] in ss]
                paired=[p for p in z if p['ra_advantage'] is not None]
                d=[p['ra_advantage'] for p in paired]
                wins=sum(v>0 for v in d);losses=sum(v<0 for v in d)
                mean=st.mean(d); ctrl=st.mean(p['control_best'] for p in paired)
                primary=(group=='all20' and n==64)
                sign=binomtest(wins,wins+losses).pvalue if primary and wins+losses else None
                w=wilcoxon(d,alternative='two-sided',method='exact').pvalue if primary and 0 not in d and len(set(map(abs,d)))==len(d) else None
                row=dict(case=c,method=k,algorithm=g[0]['algorithm'],budget=n,cohort=group,
                      seeds=len(ss),paired=len(d),ra_only=sum(p['ra_best'] is not None and p['control_best'] is None for p in z),
                      control_only=sum(p['ra_best'] is None and p['control_best'] is not None for p in z),
                      wins=wins,ties=d.count(0),losses=losses,mean_advantage=mean,median_advantage=st.median(d),
                      mean_seed_gain_pct=st.mean(p['relative_pct'] for p in paired),gain_on_paired_means_pct=100*mean/ctrl,
                      sign_p_raw=sign,wilcoxon_p_raw=w)
                if k=='ArchSBO' and group=='all20':
                    ref,=read(arch/f'case{c}/all20-n{n}/paired.csv')
                    assert (ref['method'],ref['control'],int(ref['n']))==(RA,ARCH,n)
                    assert int(ref['pairs'])==len(d)
                    assert all(row[f]==int(ref[f]) for f in ('wins','ties','losses'))
                    assert math.isclose(float(ref['ra_lsbo_improvement_pct']),row['mean_seed_gain_pct'])
                if k=='A3' and group=='all20':
                    report=js(src/'A3'/f'case{c}/all20-n64/report.json')
                    ref=next(p for p in report['paired'] if p['n']==n)
                    assert all(row[f]==ref[f] for f in ('wins','ties','losses'))
                    assert math.isclose(ref['ra_lsbo_improvement_pct'],row['mean_seed_gain_pct'])
                summary.append(row)
assert len(pairs)==1440 and len(desc)==240
split(out/'x57_checkpoints.csv',long)
split(out/'x57_summary.csv',desc)
split(out/'x57_n64.csv',[r for r in desc if r['budget']==64 and r['cohort']=='all20'])
for d in ('ablation','external'):
    target=root/(d+'20')
    split(target/'paired.csv',[r for r in pairs if r['study']==d], 'x57_paired.csv')
    split(target/'summary.csv',[r for r in summary if study(r['method'])==d], 'x57_pair_summary.csv')
v04=[r for r in read(root/'analytical-v04/nodes.csv') if r['version']=='v04']
assert len(v04)==len(set((r['seed'],r['arm'],r['n']) for r in v04))==500
assert {r['arm'] for r in v04}=={'RA','A1','A2','A3','Sobol'}
save(out/'analytical_v04_checkpoints.csv',v04)
# The published v0.4 source remains immutable. Compute a second, harmonized reporting view.
def distribution(values):
    x=[v for v in values if v is not None]
    assert len(x)>1
    q=st.quantiles(x,n=4,method='inclusive')
    return dict(solved=len(x),mean=st.mean(x),sd=st.stdev(x),median=q[1],q25=q[0],q75=q[2])
def match(v,x):
    return (v is None and x=='') or (x!='' and v is not None and math.isclose(v,float(x),rel_tol=1e-11,abs_tol=1e-10))
orig=[r for r in read(root/'analytical-v04/summary.csv') if r['version']=='v04']
for r in orig:
    stats=distribution([opt(x['best']) for x in v04 if (x['arm'],x['n'])==(r['arm'],r['n'])])
    assert match(stats['median'],r['median']) and stats['solved']==int(r['solved'])
    r.update(mean=stats['mean'],sd=stats['sd'])
save(out/'analytical_v04_summary.csv',orig)
ext=src/'analytical-external'
meta=js(ext/'report.json')
S=list(range(530001,530021))
assert meta['seeds']==S and meta['online_evaluations']==7840 and not meta['pending'] and not meta['isolated']
assert meta['frozen_manifest_sha256']==hashlib.sha256((root/'analytical-v04/SHA256SUMS').read_bytes()).hexdigest()
labels={'RA':RA,'archsbo_kpls_gate_random100':'ArchSBO','cbob':'CBOB','becbo':'BE-CBO',
        'scbo_local_v3':'SCBO adapted',
        **{k:names[k] for k in ('logcei_screened_online','mixed_variable_ga','random_search')}}
assert set(meta['outcomes'])==set(meta['fingerprint_by_arm'])==set(labels)-{'RA'}
assert meta['code_by_arm']['scbo_local_v3']=='6d3c8bd79bfb05921b018bb388384ae101d6230a'
assert meta['code_by_arm']['mixed_variable_ga']=='1617d34f1171bd636ba2cb807d95a801a7f482e9'
progress=read(ext/'tables/progress.csv')
assert len(progress)==140 and {(r['arm'],int(r['seed'])) for r in progress}=={(k,s) for s in S for k in labels if k!='RA'}
assert all((r['last_checkpoint'],r['added'],r['pending'])==('64','56','False') for r in progress)
archive=read(ext/'tables/per_seed.csv')
base={(int(r['seed']),r['arm'],int(r['n'])):r for r in v04}
assert len(archive)==640
extcp=read(ext/'tables/checkpoint.csv')
assert len(extcp)==32
per=[]
for r in long:
    if r['budget']==8:continue
    per.append({k:r[k] for k in ('case','study','method','algorithm','seed','budget','metric','best','online_usable')})
for r in archive:
    s,n,k=int(r['seed']),int(r['n']),r['arm']
    assert k in labels and s in S and n in ns[1:]
    if k=='RA':
        srcrow=base[s,k,n]
        assert match(opt(r['best_min']),srcrow['best'])
        assert (r['feasible'],r['stopped'])==(srcrow['active_ok'],srcrow['stops'])
    per.append(dict(case='v0.4',study='common' if k=='RA' else 'external',method=labels[k],algorithm=k,
                    seed=s,budget=n,metric='minutes_min',best=opt(r['best_min']),online_usable=int(r['feasible'])))
for (s,k,n),r in base.items():
    if k=='RA' or n==8:continue
    per.append(dict(case='v0.4',study='passive' if k=='Sobol' else 'ablation',method=k,algorithm=k,seed=s,budget=n,
                    metric='minutes_min',best=opt(r['best']),online_usable=int(r['active_ok'])))
assert len(per)==2560
data={(r['case'],r['method'],r['budget'],r['seed']):r for r in per}
assert len(data)==len(per)
for row in per:
    n=row['budget']
    assert 0<=row['online_usable']<=n-8
    if n>16:
        last=data[row['case'],row['method'],n-16,row['seed']]
        assert 0<=row['online_usable']-last['online_usable']<=16
        if last['best'] is not None:
            assert row['best'] is not None and (row['best']-last['best'])*(1 if row['case']=='B' else -1)>=-1e-10
per.sort(key=lambda r:(r['case'],r['budget'],r['method'],r['seed']))
primary_per=split(out/'paper_per_seed.csv',per,'per_seed.csv')
paper=[]
for c in ('v0.4','A','B'):
    ss=S if c=='v0.4' else seeds
    for n in ns[1:]:
        methods=[RA,'ArchSBO','CBOB','BE-CBO','logCEI','SCBO adapted','GA','Random Search','A1','A2','A3','Sobol']
        for m in methods:
            if c!='v0.4' and m in ('BE-CBO','Sobol'):continue
            g=[data[c,m,n,s] for s in ss]
            stats=distribution([r['best'] for r in g])
            direction_best=1 if c=='B' else -1
            diff=[direction_best*(data[c,RA,n,r['seed']]['best']-r['best']) for r in g
                  if data[c,RA,n,r['seed']]['best'] is not None and r['best'] is not None]
            eps=1e-8/60 if c=='v0.4' else 0.
            wins=sum(d>eps for d in diff); losses=sum(d< -eps for d in diff)
            ok=sum(r['online_usable'] for r in g)
            item=dict(case=c,study=g[0]['study'],method=m,algorithm=g[0]['algorithm'],budget=n,metric=g[0]['metric'],
                      seeds=len(ss),**stats,online_usable=ok,online_slots=len(ss)*(n-8),online_usable_pct=100*ok/(len(ss)*(n-8)),
                      pairs=len(diff),ra_wins=wins,ties=len(diff)-wins-losses,ra_losses=losses,
                      sign_p_raw=binomtest(wins,wins+losses).pvalue if wins+losses else None)
            if c=='v0.4' and m in labels.values():
                raw=next(t for t in extcp if labels[t['arm']]==m and int(t['n'])==n)
                for field in ('solved','q25','q75','pairs','ra_wins','ties','ra_losses','sign_p_raw'):
                    assert match(item[field],raw[field])
                assert match(stats['median'],raw['median_min']) and match(ok/item['online_slots'],raw['feasible_rate'])
                assert match(60*st.median(diff),raw['median_paired_seconds'])
            if m==RA:
                for f in ['pairs','ra_wins','ties','ra_losses']:item[f]=None
            paper.append(item)
assert len(paper)==128
primary=split(out/'paper_summary.csv',paper,'summary.csv')
n64=split(out/'paper_n64.csv',[r for r in paper if r['budget']==64],'n64.csv')
assert (len(primary_per),len(primary),len(n64))==(2240,112,28)
six_view(primary,primary_per)
print('External comparison: 6 methods, 3 cases, 360 trajectories, 1440 checkpoint rows.')
print('Combined: 560 trajectories including ablations and passive reference. Separately retained: 80.')
