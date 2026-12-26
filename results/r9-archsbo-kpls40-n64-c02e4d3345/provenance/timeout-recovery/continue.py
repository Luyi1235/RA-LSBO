"""Resume one isolated trajectory using a validated external receipt and a read-only prefix."""
import argparse, fcntl, os, re, sys, time, traceback
from contextlib import ExitStack
from pathlib import Path
from recover import context, HOME, ENV, check, verify, dump, safe_cpu
from inventory import ROOTS, read, sha
from batch import cores


def competing(out):
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name)==os.getpid(): continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    target=fd.readlink()
                    if target.is_absolute() and out in target.parents:
                        return True
                except OSError: continue
        except OSError: continue
    return False


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('name',choices=ROOTS); ap.add_argument('case',choices='AB'); ap.add_argument('seed',type=int)
    ap.add_argument('arm'); ap.add_argument('slot',type=int); ap.add_argument('--cpu',type=int,default=-1)
    args=ap.parse_args(); os.environ.update(ENV)
    key=f'{args.seed}/{args.arm}'; sub=Path('tasks')/key
    rel=Path(args.name)/f'case{args.case}'/key/f'{args.slot:03d}'
    attempt=HOME/'cases'/rel; evidence=read(attempt/'verified/evidence.json')
    replay=HOME/'replays'/rel
    out=HOME/'continuations'/rel
    out.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lk=stack.enter_context((out.parent/(out.name+'.lock')).open('a+b'))
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not (out/'complete.json').exists(),'Continuation already ended at N64')
        check(not (out/'failure.json').exists(),'Previously isolated continuation; inspect before retry')
        check(not competing(replay),'Read-only replay already running for this trajectory')
        _,root,p,plan,run=context(args.name,args.case)
        check(key in read(root/'isolated.json'),'No source isolation to continue')
        from experiments.x57_arch import archsbo40 as z
        from experiments.x57_arch import external20 as x
        roots=[ROOTS[n][1]/f'case{args.case}' for n in (('r9','r9r') if args.name.startswith('r9') else ('kpls',))]
        if args.name=='kpls':
            roots+=list(ROOTS['kpls'][1].parent.glob(ROOTS['kpls'][1].name+'-recover-*/case'+args.case))
            check(all(not (r/sub).exists() for r in roots if r!=root),'Another independent continuation owns this seed')
        rows={}; proof={}
        for i in range(9,args.slot):
            slot=f'{i:03d}'
            sources=[r for r in roots if (r/sub/slot/'row.json').is_file()]
            check(len(sources)==1,f'Expected one verified prefix source at N{i}')
            source=sources[0]; f=source/sub/slot; source_plan=read(source/'plan.json')
            row=run.verified(source,p,source_plan,args.seed,args.arm,i)
            x.audit_row(source_plan,row,args.seed,args.arm,i)
            rows[i]=read(f/'selection.json'),row
            proof[str(i)]=dict(folder=str(f),row_sha256=sha(f/'row.json'),response_sha256=sha(f/'response.json'))
        slot=f'{args.slot:03d}'; f=Path(evidence['source']); pick=read(f/'selection.json'); task=read(f/'request.json')
        check(task==run.request_for(p,plan,args.seed,args.arm,args.slot,pick),'Admitted request no longer matches frozen plan')
        check(all(sha(f/name)==h for name,h in evidence['receipt_sha256'].items()),'Admitted receipt checksum changed')
        check(not any((r/sub/slot/'row.json').exists() for r in roots),'Original slot was settled separately')
        _,row=verify(f,p,plan,run,task,pick)
        check(row==read(attempt/'verified/row.json'),'Admitted receipt changed')
        x.audit_row(plan,row,args.seed,args.arm,args.slot)
        rows[args.slot]=pick,row
        proof[str(args.slot)]=dict(folder=str(f),row_sha256=sha(attempt/'verified/row.json'),response_sha256=sha(f/'response.json'),receipt_index=str(attempt/'verified/evidence.json'))
        saved_next=read(replay/'next.json') if (replay/'next.json').exists() else None
        if args.slot==64:
            # All physical receipts already exist; there is no future optimizer proposal to reconstruct.
            out.mkdir(exist_ok=True)
            dump(out/'complete.json',dict(through=64,new_physical_calls=0,method='all 56 online receipts verified',prefix=proof))
            print('PHYSICAL_TRAJECTORY_VERIFIED',args.name,args.case,key,'N64 without additional evaluation',flush=True)
            return
        core_dir=HOME/'core-claims'; core_dir.mkdir(exist_ok=True)
        deadline=time.monotonic()+180
        while True:
            candidates=[args.cpu] if args.cpu>=0 else [cpu for _,cpu,_ in cores(threshold=.30,sample_seconds=8)]
            opened=False
            for cpu in candidates:
                siblings=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
                lease=(core_dir/(siblings+'.lock')).open('a+b')
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    load=safe_cpu(cpu,max_load=.35,reserve_gib=30)
                except (OSError,RuntimeError):
                    lease.close(); continue
                stack.enter_context(lease); opened=True; break
            if opened: break
            if time.monotonic()>=deadline:
                print('NO_IDLE_CORE',args.name,args.case,key,flush=True); return 75
            time.sleep(6)
        out.mkdir(exist_ok=True)
        provenance=out/'continuation.json'
        identity=dict(plan_sha256=sha(root/'plan.json'),prefix=proof,first_new=args.slot+1,code=plan['code'])
        if provenance.exists(): check(read(provenance)==identity,'Existing continuation identity changed')
        else: dump(provenance,identity)
        print('CONTINUATION',args.name,args.case,key,'CPU',cpu,'verified through',args.slot,flush=True)
        class Resume:
            def checkpoint(self,n): pass
            def preflight(self,*a): pass
            def evaluate(self,s,arm,i,proposal):
                check((s,arm)==(args.seed,args.arm),'Wrong trajectory')
                if i in rows:
                    saved,old=rows[i]
                    same=(proposal==saved if args.name=='kpls' else (proposal['candidate'],proposal['phase'])==(saved['candidate'],saved['phase']))
                    check(same,f'Historical proposal mismatch N{i}')
                    if i==args.slot: print('REPLAY_PASSED',args.name,args.case,key,i,flush=True)
                    return old
                current=run.request_for(p,plan,s,arm,i,proposal)
                if i==args.slot+1 and saved_next:
                    check(current['candidate_id']==saved_next['candidate_id'] and proposal['candidate']==saved_next['pick']['candidate'], 'Next proposal disagrees with verified dry replay')
                source_slot=f'{i:03d}'
                check(not any((r/sub/source_slot).exists() for r in roots),'Formal source has evidence for suffix slot')
                own=out/sub/source_slot
                if (own/'started.json').exists() and not (own/'row.json').exists():
                    check(all((own/n).exists() for n in ('response.json','mass.json')),'Unresolved continuation claim; refuse repeat dispatch')
                if not (own/'row.json').exists():
                    print('RESUME_EVALUATION',args.name,args.case,key,i,current['candidate_id'],flush=True)
                result=super().evaluate(s,arm,i,proposal)
                print('CONTINUATION_SETTLED',args.name,args.case,key,i,result['feedback']['outcome'],flush=True)
                return result
        if args.name=='kpls':
            class Campaign(Resume,z.Campaign): pass
            c=Campaign(out,p,plan,z.archive()); work=lambda:c.trajectory(args.seed,cpu,64)
        else:
            from experiments.x57_arch import ablation14 as a
            class Campaign(Resume,a.Campaign): pass
            c=Campaign(out,p,plan,z.archive(ROOTS['kpls'][0])); work=lambda:c.trajectory(args.seed,args.arm,cpu,64)
        try:
            work()
            suffix={str(i):sha(out/sub/f'{i:03d}'/'row.json') for i in range(args.slot+1,65)}
            dump(out/'complete.json',dict(through=64,new_physical_calls=len(suffix),suffix_row_sha256=suffix,prefix=proof))
            print('CONTINUATION_N64',args.name,args.case,key,len(suffix),flush=True)
        except BaseException as exc:
            dump(out/'failure.json',dict(kind=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
            raise

if __name__=='__main__': sys.exit(main())
