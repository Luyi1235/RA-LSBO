import argparse, fcntl, json, os, re, shutil, subprocess, sys, time
from contextlib import ExitStack
from pathlib import Path
from inventory import W, K, ROOTS, CODES, PH, P, read, sha, scan, idle

HOME=Path(__file__).resolve().parent
EXT=W/'ra-lsbo-external20-9b79a77e51/external/bin/python'
FILES=('selection.json','request.json','started.json','response.json','mass.json','settled.json','solver.log')
ENV=dict(PYTHONHASHSEED='0', PYTHONNOUSERSITE='1', X57_R9_PHYSICAL=str(PH), MPLBACKEND='Agg')
ENV.update({k+'_NUM_THREADS':'1' for k in ('OMP','OPENBLAS','MKL','NUMEXPR','NUMBA','BLIS','VECLIB_MAXIMUM')})
ENV['VECLIB_MAXIMUM_THREADS']='1'

def check(ok, what):
    if not ok: raise RuntimeError(what)

def dump(path, value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def verify(f, p, plan, run, task, pick):
    started, mass, raw = (read(f/s) for s in ('started.json','mass.json','response.json'))
    digest=run.digest(task)
    check(digest==started['request_hash']==mass['request_hash'], 'receipt request hash mismatch')
    response_sha=sha(f/'response.json')
    check(response_sha==mass['response_sha256'], 'response checksum mismatch')
    receipt=run.validate(task,raw,mass,p.required_constraints,run.expected(p.base,task)[task['design']],isolate=True)
    receipt.update(start=started['start'],finish=mass['finish'],pid=started['pid'])
    check(not (f/'settled.json').exists() or receipt==read(f/'settled.json'), 'existing settlement mismatch')
    row=run.checked_record(plan,task,pick,receipt,raw,f)
    row['response_sha256']=response_sha
    return receipt,row

def context(name, case):
    checkout, root=ROOTS[name]
    os.chdir(checkout)
    sys.path.insert(0,str(checkout))
    from experiments.x57_arch import run, archsbo40 as z
    check(run.base.git('rev-parse','HEAD')==CODES[name], 'unexpected checkout')
    check(not run.base.git('status','--porcelain','--untracked-files=no'), 'tracked source changes')
    run.base.PHYSICAL=PH
    run.base.verify_base()
    history=z.archive() if name=='kpls' else z.archive(K/'checkout')
    source=json.loads(history(f'plans/case{case}-formal-plan.json'))
    if name=='kpls':
        p, expected=z.make_plan(PH,case,CODES[name],EXT,source)
    else:
        from experiments.x57_arch import ablation14 as a
        original=CODES['r9']
        p, expected=a.make_plan(PH,case,original,source)
        if name=='r9r':
            expected.update(code=CODES[name],recovery=dict(original=original,kind='null completion count'))
    root=root/f'case{case}'
    plan=read(root/'plan.json')
    check(run.digest(plan)==run.digest(expected), 'source plan drift')
    return checkout, root, p, plan, run

def safe_cpu(cpu, max_load=.20, reserve_gib=32, *, shared_smt=False):
    sibling_file=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
    siblings=set()
    for part in sibling_file.read_text().strip().split(','):
        limits=list(map(int,part.split('-'))); siblings.update(range(limits[0],limits[-1]+1))
    def ticks():
        return {int(x[0][3:]):sum(map(int,x[1:4]))+sum(map(int,x[6:9])) for l in Path('/proc/stat').read_text().splitlines() if (x:=l.split()) and x[0].startswith('cpu') and x[0][3:].isdigit()}
    old=ticks(); time.sleep(2); new=ticks()
    load={k:(new[k]-old[k])/(2*os.sysconf('SC_CLK_TCK')) for k in siblings}
    mem=dict(re.findall(r'^(\w+):\s*(\d+) kB',Path('/proc/meminfo').read_text(),re.M))
    pressure=Path('/proc/pressure/memory').read_text()
    stalled=float(re.search(r'full avg10=([0-9.]+)',pressure)[1])
    sampled_load=load[cpu] if shared_smt else max(load.values())
    check(sampled_load<max_load and int(mem['MemAvailable'])>reserve_gib*1024**2 and stalled<.5, f'CPU/RAM capacity unavailable {load}, available KiB={mem["MemAvailable"]}, memory full avg10={stalled}')
    # Reject any active pinned solver/optimizer using either hardware sibling.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            cmd=(proc/'cmdline').read_bytes().split(b'\0')
            if b'--worker' not in cmd and b'--service' not in cmd and not any(b'archsbo_kpls.py' in val for val in cmd): continue
            cpus=os.sched_getaffinity(int(proc.name))
        except (ProcessLookupError,PermissionError,FileNotFoundError): continue
        check(not (siblings & cpus),f'Physical core already used by {proc.name}, {siblings & cpus}')
    check(cpu in os.sched_getaffinity(0),'CPU outside allocation')
    return load

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=ROOTS); parser.add_argument('case',choices='AB')
    parser.add_argument('seed',type=int); parser.add_argument('arm'); parser.add_argument('slot',type=int)
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--expand',action='store_true')
    args=parser.parse_args()
    for key in ('PYTHONPATH','PYTHONHOME'): os.environ.pop(key,None)
    os.environ.update(ENV)
    checkout,root,p,plan,run=context(args.name,args.case)
    key=f'{args.seed}/{args.arm}'
    slot=f'{args.slot:03d}'
    matches=[i for i in scan() if (i['name'],i['case'],i['key'],i.get('slot'))==(args.name,args.case,key,slot)]
    check(len(matches)==1 and matches[0]['done'],'ambiguous, settled, or live original claim')
    inv=matches[0]; original=Path(inv['path']); pick=read(original/'selection.json'); task=read(original/'request.json')
    check(task==run.request_for(p,plan,args.seed,args.arm,args.slot,pick),'original candidate/request mismatch')
    check(task['key']==f'{key}/{slot}' and task['candidate_id']==inv['candidate_id'] and task['code']==plan['code'] and read(original/'started.json')['request_hash']==run.digest(task),'identity mismatch')
    dir=HOME/'cases'/args.name/f'case{args.case}'/key/slot
    dir.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as guard:
        lock=guard.enter_context((dir.parent/(slot+'.lock')).open('a+b'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not dir.exists(),'prior independent attempt exists; inspect before retry')
        has=[(original/f).exists() for f in ('response.json','mass.json')]
        check(not (original/'row.json').exists() and idle(original),'original state changed')
        check(all(has) or (not any(has) and not (original/'settled.json').exists()),'partial receipts; inspect before retry')
        if not all(has):
            check(args.cpu is not None and any('Solving ' in line or re.search(r'residual_inf=\d',line) for line in inv['log']), 'no approved CPU or no solver progress')
            topology=Path(f'/sys/devices/system/cpu/cpu{args.cpu}/topology')
            sibling_group=(topology/'thread_siblings_list').read_text().strip()
            claims=HOME/'core-claims'
            claims.mkdir(exist_ok=True)
            core_lock=guard.enter_context((claims/(sibling_group+'.lock')).open('a+b'))
            fcntl.flock(core_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cpu_load=safe_cpu(args.cpu, max_load=.35 if args.expand else .20, reserve_gib=30 if args.expand else 32)
        else: cpu_load=None
        src=dir/'original'; src.mkdir(parents=True)
        for name in FILES:
            if (original/name).is_file(): shutil.copyfile(original/name,src/name)
        hashes={f.name:sha(f) for f in src.iterdir()}
        check(all(hashes[k]==v for k,v in inv['files'].items()),'source files changed during copy')
        dump(dir/'provenance.json',dict(input=inv,original_sha256=hashes,plan_sha256=sha(root/'plan.json'),checkout=str(checkout),physical=str(PH),python=str(P),cpu=args.cpu,cpu_load=cpu_load,outer_timeout_s=5400 if not all(has) else None))
        f=src
        if not all(has):
            f=dir/'attempt1'; f.mkdir()
            for file in ('selection.json','request.json'): shutil.copyfile(src/file,f/file)
            check(not any((original/k).exists() for k in ('row.json','response.json','mass.json','settled.json')) and idle(original),'source claim changed before dispatch')
            with (f/'solver.log').open('xb') as log:
                cmd=['taskset','-c',str(args.cpu),str(P),'-B','-u','-X','faulthandler',str(run.ENTRY),'--worker',str(f)]
                start=time.monotonic()
                print('DISPATCH',args.name,args.case,key,slot,'CPU',args.cpu,flush=True)
                try: subprocess.run(cmd,cwd=PH,stdout=log,stderr=subprocess.STDOUT,timeout=5400,check=True)
                finally: dump(f/'supervisor.json',dict(elapsed_s=time.monotonic()-start,command=cmd))
        receipt,row=verify(f,p,plan,run,task,pick)
        admitted=dir/'verified'; admitted.mkdir()
        dump(admitted/'settled.json',receipt); dump(admitted/'row.json',row)
        dump(admitted/'evidence.json',dict(source=str(f),request_hash=run.digest(task),receipt_sha256={k:sha(f/k) for k in ('request.json','selection.json','started.json','mass.json','response.json')},physical_attempts=int(f!=src)))
        print('VERIFIED',args.name,args.case,key,slot,row['feedback']['outcome'],row['feedback']['objective_Wh'],flush=True)

if __name__=='__main__': main()
