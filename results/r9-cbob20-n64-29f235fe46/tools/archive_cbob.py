"""Extract and audit the completed CBOB arm; never call a physical worker."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import archive_r9_ablation as a

CODE='29f235fe46130ec77e4300a7f9165bc3a605ecf1'
NAME='r9-cbob20-n64-29f235fe46'
HOME=Path('/mnt/sda/work/ra-lsbo-cbo20')
COHORT='x57-r9-cbo20-29f235fe46'
EXPECTED={f'case{c}/{s}/cbob/{i:03}' for c in 'AB' for s in a.SEEDS for i in range(9,65)}
SPECIAL='caseB/370003/cbob/019'
read, check, save = a.read, a.check, a.save

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024**2),b''):
            h.update(block)
    return h.hexdigest()

def collect(output):
    a.ARMS={c:('cbob',) for c in 'AB'}
    a.CODES={CODE[:10]}
    a.RECEIPTS+=('energy_stop_audit.json',)
    checkout=HOME/'checkout'
    os.chdir(checkout)
    sys.path.insert(0,str(checkout))
    from experiments.x57_arch import cbo20 as cb
    from experiments.x57_arch import failures
    from settle_verified_failure import strictly_missing
    from functools import wraps
    x,run=cb.x,cb.run
    check(cb.base.git('rev-parse','HEAD')==CODE and not cb.base.git('status','--porcelain','--untracked-files=no'),'Wrong checkout')
    cb.base.verify_base()
    archive=cb.z.archive(checkout)
    output.mkdir(exist_ok=True)
    main=HOME/'resume02'/COHORT
    recovery=HOME/'verified-failure-continuation/caseB/370003/cbob/019'
    prov=read(recovery/'provenance.json')
    original=Path(prov['source'])
    completion=read(recovery/'complete.json')
    check(completion['through']==64 and prov['source']==str(main/'caseB/tasks/370003/cbob/019'), 'Wrong recovery')
    evidence=run.base.read(original/'request.json')
    verify_power=failures.power_receipt
    @wraps(verify_power)
    def power(task,raw,mass,required,checks):
        if task==evidence:
            return strictly_missing(task,raw,mass,required,checks,original)
        return verify_power(task,raw,mass,required,checks)
    failures.power_receipt=power
    proof=read(HOME/'resume02-provenance.json')
    scoped={k:[v for v in proof.get(k,[]) if '/cbob/' in v['source']] for k in ('retries','relocated_worker_dir_only')}
    prior={}
    for entry in scoped['retries']:
        path=Path(entry['source'])
        case=next(c for c in ('caseA','caseB') if c in path.parts)
        key=case+'/'+ '/'.join(path.parts[-3:])
        check(key in EXPECTED and key not in prior,key)
        receipts=a.raw_files(path,a.RECEIPTS+('solver.log',))
        check(all(a.sha(receipts[n].encode())==h for n,h in entry['sha256'].items()),key)
        prior[key]=dict(provenance=entry,receipts=receipts)
    reloc={str(Path(v['derived'])):v for v in scoped['relocated_worker_dir_only']}
    save(output/'recovery.json',dict(special=prov,suffix=completion,resumption=scoped))
    shutil.copyfile(HOME/'settle_verified_failure.py',output/'settle_verified_failure.py')
    index=set()
    for case in 'AB':
        root=main/f'case{case}'
        p,plan=cb.make_plan(cb.base.PHYSICAL,case,CODE,json.loads(archive(f'plans/case{case}-formal-plan.json')),80)
        check(run.digest(plan)==run.digest(read(root/'plan.json')),f'Plan drift {case}')
        if case=='B':
            check(run.digest(plan)==run.digest(read(recovery/'plan.json')),'Recovery plan drift')
        shutil.copyfile(root/'plan.json',output/f'case{case}-plan.json')
        histories,_=cb.z.history(plan,archive)
        for s in a.SEEDS:
            existing=output/f'case{case}-cbob-{s}.jsonl.gz'
            if existing.is_file():
                packets=list(a.lines(existing))
                keys=[f'case{case}/{s}/cbob/{i:03}' for i in range(9,65)]
                check([v['key'] for v in packets]==keys and
                      all(v['code']==CODE and v['row']['event']=='settled' for v in packets),str(existing))
                index.update(keys)
                continue
            history=list(histories[s]); shard=[]
            for i in range(9,65):
                key=f'case{case}/{s}/cbob/{i:03}'
                continued=case=='B' and s==370003 and i>=19
                src=recovery if continued else root
                task=src/f'tasks/{s}/cbob/{i:03}'
                rowpath=(recovery/'admitted/row.json') if key==SPECIAL else task/'row.json'
                pack=a.archive_one(case,rowpath)
                row=pack['row']; rx=json.loads(pack['receipts']['request.json'])
                pick=json.loads(pack['receipts']['selection.json'])
                check(rx['code']==CODE and rx['config']['runtime']['timeout_seconds']==3600 and pick['proposal']==row['proposal'],key)
                if key==SPECIAL:
                    raw,mass,started=(json.loads(pack['receipts'][n+'.json']) for n in ('response','mass','started'))
                    result=run.validate(rx,raw,mass,p.required_constraints,run.expected(p.base,rx)[rx['design']],isolate=True)
                    result.update(start=started['start'],finish=mass['finish'],pid=started['pid'])
                    rebuilt=run.checked_record(plan,rx,pick,result,raw,original)
                    rebuilt['response_sha256']=mass['response_sha256']
                    check(rx==run.request_for(p,plan,s,'cbob',i,pick) and result==read(rowpath.parent/'settled.json')
                          and rebuilt==row and not row['feedback']['usable'],key)
                else:
                    check(row==run.verified(src,p,plan,s,'cbob',i),key)
                    if continued:
                        check(digest(rowpath)==completion['suffix_row_sha256'][str(i)],key)
                x.audit_row(plan,row,s,'cbob',i)
                cb.audit(p,s,'cbob',history,pick)
                history.append(row)
                opt=src/f'optimizers/{s}/cbob'
                pack['timing']=read(opt/f'timing-{i:03}.json')
                if i==9:
                    env=read(opt/'environment.json')
                    check(env['ref']==cb.SOURCES['cbob']['ref'],key)
                    pack['optimizer_environment']=env
                if key in prior:
                    prev=prior[key]
                    check(all(pack['receipts'][n]==prev['receipts'][n] for n in ('request.json','selection.json')),key)
                    pack['recovery']['prior_attempt']=prev
                if str(rowpath) in reloc:
                    item=reloc[str(rowpath)]
                    check(digest(rowpath)==item['derived_sha256'] and digest(Path(item['source']))==item['source_sha256'],key)
                    pack['recovery']['relocated_from']=dict(provenance=item,original_row=Path(item['source']).read_bytes().decode())
                index.add(key);shard.append(pack)
            a.compressed(output,f'case{case}-cbob-{s}.jsonl.gz',shard)
            print('AUDITED',case,s,len(index),flush=True)
    check(index==EXPECTED,'Wrong online coverage')
    save(output/'index.json',sorted(index))
    print('COLLECTED',len(index),flush=True)


def assemble(output, source, historical):
    history_manifest={n:h for h,n in (l.split('  ',1) for l in (historical/'SHA256SUMS.txt').read_text().splitlines())}
    rows={}; shared={}; timing={}
    for f in sorted(source.glob('*.jsonl.gz')):
        for p in a.lines(f):
            k=p['key']; check(k in EXPECTED and k not in rows and p['code']==CODE,k)
            rows[k]=p['row'];timing[k]=p['timing']
    check(rows.keys()==EXPECTED and set(read(source/'index.json'))==EXPECTED,'Wrong coverage')
    for c in 'AB':
        for f in sorted((historical/f'case{c}').glob('*.jsonl.gz')):
            check(digest(f)==history_manifest[f.relative_to(historical).as_posix()],f.name)
            for p in a.lines(f):
                if p['row']['arm']=='shared':
                    check(p['key'] not in shared,p['key']);shared[p['key']]=p
    check(shared.keys()=={f'case{c}/{s}/shared/{i:03}' for c in 'AB' for s in a.SEEDS for i in range(1,9)},'Wrong N8 cohort')
    output.mkdir()
    raw=output/'evidence'; shutil.copytree(source,raw)
    checkpoints=(8,16,32,48,64)
    for c in 'AB':
        a.compressed(raw,f'case{c}-shared-n8.jsonl.gz',(shared[k] for k in sorted(shared) if k.startswith('case'+c)))
    with (output/'checkpoints.csv').open('x',newline='',encoding='utf-8') as f, (output/'cbo_audit.csv').open('x',newline='',encoding='utf-8') as g:
        w=csv.writer(f);v=csv.writer(g)
        w.writerow(('case','seed','checkpoint','shared_slots','online_slots','feasible_observations','best_evaluation','best_score','best_objective_Wh','best_kg_per_kWh'))
        v.writerow(('case','seed','evaluation','outcome','physical_seconds','cpu','selection_seconds','fit_seconds','first_search_seconds','retry_seconds','native_asks','rejected_native_asks','fallback_reason','rejection_rule'))
        for c in 'AB':
            for s in a.SEEDS:
                prefix=f'case{c}/{s}'
                initial=[shared[f'{prefix}/shared/{i:03}']['row'] for i in range(1,9)]
                online=[rows[f'{prefix}/cbob/{i:03}'] for i in range(9,65)]
                for n in checkpoints:
                    eligible=[r for r in initial+online[:n-8] if r['feedback']['usable']]
                    best=max(eligible,key=lambda r:r['score']) if eligible else None
                    w.writerow((c,s,n,8,n-8,len(eligible),*( (best['evaluation'],best['score'],best['feedback']['objective_Wh'],best.get('kg_per_kWh')) if best else (None,)*4)))
                for i,r in enumerate(online,9):
                    t=timing[f'{prefix}/cbob/{i:03}']; q=r['proposal']
                    d=(datetime.fromisoformat(r['finished_at_utc'])-datetime.fromisoformat(r['started_at_utc'])).total_seconds()
                    v.writerow((c,s,i,r['feedback']['outcome'],d,*(t.get(k) for k in ('cpu','selection_seconds','fit_seconds','first_search_seconds','retry_seconds')),q['native_asks'],len(q['refused']),q['fallback_reason'],r['feedback'].get('rejection_rule')))
    events=sorted((datetime.fromisoformat(r[field]),d) for r in rows.values() for field,d in [('started_at_utc',1),('finished_at_utc',-1)])
    active=peak=0
    for _,d in events:
        active+=d;peak=max(peak,active)
    missing=[k for k,r in sorted(rows.items()) if r['feedback'].get('rejection_rule')]
    check(missing==[SPECIAL],f'Unexpected missing-feedback slots: {missing}')
    report=dict(code=CODE,algorithm='cbob',variant='authors’ GPy EICB-CDF, beta=2',trajectories=40,
                online_evaluations=2240,shared_evaluations=320,seeds=a.SEEDS,trajectory_budget=64,
                by_checkpoint={str(n):40*(n-8) for n in checkpoints},reference_sha=a.HISTORY,
                peak_concurrent_settled_physical_intervals=peak,missing_feedback_acceptances=missing,
                superseded_timeout_attempts=len(read(source/'recovery.json')['resumption']['retries']),
                by_case={c:dict(outcomes=dict(Counter(v['feedback']['outcome'] for k,v in rows.items() if k.startswith(f'case{c}/'))),
                                fallback_reasons=dict(Counter(v['proposal']['fallback_reason'] for k,v in rows.items() if k.startswith(f'case{c}/') and v['proposal']['fallback_reason']))) for c in 'AB'})
    save(output/'report.json',report)
    (output/'README.md').write_text(f'''# R9 CBOB results — Cases A and B

40 N64 trajectories: 20 seeds per case; 2,240 online slots and 320 distinct shared N8 observations. Only CBOB is included. The frozen code is `{CODE}` and the five-method paired reference is `{a.HISTORY}`. See `experiments/x57_arch/CBO20.md` in the pinned code for the authors’ GPy variant and adaptation protocol.

- `checkpoints.csv`: best usable observation and feasible count per seed, case and checkpoint. Do not pool the two score scales.
- `cbo_audit.csv`: physical and selection durations, native asks, rejections and paid random fallback reasons.
- `evidence/`: gzip JSON-lines with frozen requests, proposals, worker receipts, settlement, recovery provenance and shared N8. Includes the case plans and engine version metadata. Server verification reconstructed the planned requests, validated the physical receipts and audited each proposal against its prior history without launching workers.
- Case B seed 370003 N19 is a verified postprocess rejection, charged once without a synthesized training target. Its original receipts and the validated N20–N64 continuation are retained. Superseded timeout attempts are recorded separately and excluded from the 2,240 slots.
''',encoding='utf-8')
    scripts=output/'tools';scripts.mkdir()
    for p in (Path(__file__),Path(a.__file__)):
        shutil.copyfile(p,scripts/p.name)
    with (output/'SHA256SUMS.txt').open('x',encoding='utf-8',newline='\n') as f:
        for p in sorted(p for p in output.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'):
            f.write(f'{digest(p)}  {p.relative_to(output).as_posix()}\n')
    print('VERIFIED CBOB',40,len(rows),len(shared),flush=True)

if __name__=='__main__':
    (collect if sys.argv[1]=='collect' else assemble)(*map(Path,sys.argv[2:]))

