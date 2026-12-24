"""Replay two stopped trajectories with a fully evidenced, charged missing observation."""
import argparse
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from queue import Queue
import subprocess as sp
import sys
import time
import traceback

W = Path('/mnt/sda/work')
REPAIR = W/'ra-lsbo-r9-timeout-repair-v1'
CBO = W/'ra-lsbo-cbo20'
PH = W/'ra-lsbo-r9-server/assets-8adc68bb/physical-base'
RULE = 'verified_postprocess_rejection_missing_v1'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def put(p, data):
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(p)


def strictly_missing(task, raw, audit, required, checks, path):
    from experiments.x57_arch import failures
    from ra_lsbo.x57_cold_feedback import normalize
    from ra_lsbo.x57_energy_stop import MISSION_SEGMENTS, prefix_energy, first_crossing, dispatch_cap

    m = raw['metrics']
    origin = m['failure_origin']
    solver_error = read(path/'solver_error.json')
    check(raw['status']=='evaluation_error:ValueError' and raw['solver_success'] is False and
          raw['objective'] is None and raw['constraints']=={'solver':1.} and
          m['mda_evaluated'] is True and m['exception']=='ValueError' and
          m['failure_stage']=='procedure.post_process' and
          m['last_completed_stage']=='procedure.missions.design_mission' and
          m['mission_profile']==task['config']['mission'] and
          solver_error['origin']==origin and solver_error['stage']==m['failure_stage'] and
          solver_error['exception']=='ValueError' and
          'ValueError: '+solver_error['message']==m['failure_message'],
          'Postprocess failure evidence does not match')
    seg = m['mission_solver_segments']
    energy,prefix = prefix_energy(seg)
    check(len(prefix)==len(seg)==len(MISSION_SEGMENTS) and
          dispatch_cap(task)==47000 and not first_crossing(seg,dispatch_cap(task)),
          'Mission, energy prefix or early stop evidence does not match')
    mass = audit['mass']
    check(all(math.isclose(mass[k],v,rel_tol=0,abs_tol=1e-6)
              for k,v in checks[task['mode']].items()) and
          [r['tag'] for r in audit['segments']]==list(MISSION_SEGMENTS) and
          all(math.isclose(r[k],mass['mission_kg'],rel_tol=0,abs_tol=1e-6)
              for r in audit['segments'] for k in ('minimum_kg','maximum_kg')),
          'Mass or segment evidence does not match')
    source = Path(origin['file']).name,origin['function'],m['failure_message']
    if (task['mode']=='arch_A' and source==
            ('dep_diagnostics.py','energy_chain','ValueError: '+failures.MESSAGE)):
        reason = 'invalid_propulsion_power'
    elif (task['mode']=='arch_B' and task['study_revision']=='case_b_r3' and
          task['point']['discrete']['prop_layout']=='tip_plus_lift' and source==
          ('powered_lift_probe.py','drive_power',
           'ValueError: Probe reached windmilling/nonfinite motor state; not a powered-lift point')):
        lift = read(path/'simplified_powered_lift.json')
        ea = read(path/'energy_audit.json')
        check(lift['status']=='failed' and lift['validated_CLmax'] is False and
              lift['failure']==m['failure_message'] and ea['status']=='passed' and
              math.isclose(energy,ea['summary']['terminal_energy_Wh'],rel_tol=1e-9,abs_tol=1e-6) and
              math.isclose(m['terminal_energy_Wh'],ea['summary']['terminal_energy_Wh'],abs_tol=1e-6) and
              abs(ea['summary']['energy_balance_residual_Wh'])<1e-3,
              'Independent powered-lift or battery evidence does not match')
        reason = 'powered_lift_diagnostic_rejection'
    else:
        raise ValueError('Failure family is outside the protocol')
    f = normalize(raw,required,task['precheck'],'rcaide')
    check(f['completion'] is None and f['objective_Wh'] is None and not f['usable'] and
          all(f['constraint_kinds'][k]=='missing' and f['constraints'][k] is None
              for k in required if k not in task['precheck']), 'Unexpected training label')
    f.update(outcome=reason, rejection_rule=RULE)
    return dict(task=task['task'],design=task['design'],mode=task['mode'],source=task['source'],
                candidate_id=task['candidate_id'],outcome=reason,usable=False,stored_Wh=None,
                terminal_Wh=None,final_soc=None,stall_g=None,structure_g=None,terminal_lower_Wh=None,
                prefix_segments=len(prefix),mass=mass,feedback=f)


def main(which, launch, a1_next=False):
    case_a = which=='A'
    if case_a:
        sys.path.insert(0,str(REPAIR))
        from recover import context, ENV, safe_cpu, verify
        from inventory import ROOTS
        from batch import cores
        from expand import reserved
        os.environ.update(ENV)
        checkout, root, p, plan, run = context('r9','A')
        from experiments.x57_arch import ablation14 as ab, archsbo40 as z, external20 as x
        seed, arm, n = 390001,'complete_observations_only',55 if a1_next else 54
        key = f'{seed}/{arm}'
        parent = REPAIR/'continuations/r9/caseA'/key
        base_attempt = parent/'030'
        previous = parent/'054' if a1_next else base_attempt
        claim = previous/'tasks'/key/f'{n:03}'
        out = parent/f'{n:03}'
        prefix_source = read(base_attempt/'continuation.json')['prefix']
        if a1_next:
            earlier = read(previous/'provenance.json')
            check(earlier['rule']==RULE and earlier['code']==plan['code'] and
                  read(previous/'failure.json')['message']=='Unverified propulsion rejection',
                  'N54 continuation provenance or failure does not match')
            old_claim = Path(earlier['source'])
            check(old_claim==base_attempt/'tasks'/key/'054' and
                  all(sha(old_claim/f)==h for f,h in earlier['original_sha256'].items()),
                  'Original N54 evidence changed')
        archive = z.archive(ROOTS['kpls'][0])
    else:
        checkout = CBO/'checkout'
        os.chdir(checkout)
        sys.path.insert(0,str(checkout))
        from experiments.x57_arch import cbo20 as cb, archsbo40 as z, external20 as x, run
        code = '29f235fe46130ec77e4300a7f9165bc3a605ecf1'
        check(run.base.git('rev-parse','HEAD')==code and
              not run.base.git('status','--porcelain','--untracked-files=no'),'Unexpected CBOB checkout')
        archive = z.archive(checkout)
        run.base.verify_base()
        root = CBO/'resume02/x57-r9-cbo20-29f235fe46/caseB'
        p,plan = cb.make_plan(PH,'B',code,json.loads(archive('plans/caseB-formal-plan.json')),80)
        check(run.digest(plan)==run.digest(read(root/'plan.json')),'Unexpected CBOB plan')
        seed,arm,n = 370003,'cbob',19
        key = f'{seed}/{arm}'
        previous = root
        claim = root/'tasks'/key/f'{n:03}'
        out = CBO/'verified-failure-continuation/caseB'/key/f'{n:03}'
        prefix_source = {}
        check(read(root/'isolated.json')[key]['message']=='Unverified propulsion rejection',
              'CBOB target is not the stopped trajectory')

    def validate_folder(path, i, row_path=None):
        selected, task, started, raw, mass = (
            read(path/(k+'.json')) for k in ('selection','request','started','response','mass'))
        check(task==run.request_for(p,plan,seed,arm,i,selected) and
              run.digest(task)==mass['request_hash']==started['request_hash'] and
              sha(path/'response.json')==mass['response_sha256'],
              f'Invalid original candidate or receipt N{i}')
        r = run.validate(task,raw,mass,p.required_constraints,run.expected(p.base,task)[task['design']],isolate=True)
        r.update(start=started['start'],finish=mass['finish'],pid=started['pid'])
        row = run.checked_record(plan,task,selected,r,raw,path)
        row['response_sha256'] = mass['response_sha256']
        if row_path:
            check(read(row_path)==row,f'Changed original row N{i}')
        x.audit_row(plan,row,seed,arm,i)
        return selected,row,r

    from experiments.x57_arch import failures
    original = failures.power_receipt
    special = read(claim/'request.json')
    initial_files = ('selection.json','request.json','started.json','response.json','mass.json',
                     'solver_error.json','solver.log') + (() if case_a else
                     ('energy_audit.json','simplified_powered_lift.json'))
    hashes = {f:sha(claim/f) for f in initial_files}
    original_evidence = [(special,claim,hashes)]
    if a1_next:
        original_evidence.append((read(old_claim/'request.json'),old_claim,earlier['original_sha256']))

    def rejection(task,raw,audit,required,checks):
        for saved,folder,sums in original_evidence:
            if task == saved:
                check(all(sha(folder/f)==h for f,h in sums.items()),'Failure source evidence changed')
                return strictly_missing(task,raw,audit,required,checks,folder)
        if (a1_next and launch and task.get('key')==f'{key}/{task["task"]}' and
                55<int(task['task'])<=64 and
                (raw.get('metrics') or {}).get('failure_message')=='ValueError: '+failures.MESSAGE):
            folder=out/'tasks'/key/task['task']
            candidate=read(folder/'request.json')
            selected=read(folder/'selection.json')
            identity=run.digest(task)
            check(candidate==task==run.request_for(p,plan,seed,arm,int(task['task']),selected)
                  and read(folder/'started.json')['request_hash']==identity==audit['request_hash']
                  and read(folder/'response.json')==raw
                  and sha(folder/'response.json')==audit['response_sha256']
                  and read(folder/'mass.json')==audit,
                  'Live failure evidence does not match the frozen request')
            receipt=strictly_missing(task,raw,audit,required,checks,folder)
            target=folder/'rejection_evidence.json'
            evidence=dict(rule=RULE,outcome=receipt['outcome'],candidate_id=task['candidate_id'],
                          request_hash=identity,original_sha256={f:sha(folder/f) for f in initial_files})
            if target.exists():
                check(read(target)==evidence,'Changed failure provenance')
            else:
                put(target,evidence)
                print('CHARGED_MISSING',task['task'],receipt['outcome'],flush=True)
            return receipt
        return original(task,raw,audit,required,checks)

    failures.power_receipt = rejection
    prefix, provenance = {}, {}
    for i in range(9,n):
        if str(i) in prefix_source:
            entry=prefix_source[str(i)]
            folder=Path(entry['folder'])
            row_path=Path(entry['receipt_index']).parent/'row.json' if 'receipt_index' in entry else folder/'row.json'
            check(sha(row_path)==entry['row_sha256'] and sha(folder/'response.json')==entry['response_sha256'],
                  f'Historical source changed N{i}')
        elif a1_next and i==54:
            folder=old_claim
            row_path=previous/'admitted/row.json'
        else:
            folder=(base_attempt if case_a else previous)/'tasks'/key/f'{i:03}'
            row_path=folder/'row.json'
        selected,row,_=validate_folder(folder,i,row_path)
        prefix[i]=selected,row
        provenance[i]=dict(folder=str(folder),row_sha256=sha(row_path),response_sha256=sha(folder/'response.json'))
    check(not (claim/'row.json').exists() and not (claim/'settled.json').exists(),'Point already settled')
    with (claim/'worker.lock').open('rb') as source_lock:
        fcntl.flock(source_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        picked,row,r = validate_folder(claim,n)
    check(not row['feedback']['usable'] and row['feedback']['optimization_loss'] is None,
          'Rejected slot must not become a training sample')
    if not case_a:
        projected = cb.bridge.observation(p,row)
        check(projected['loss'] is None and all(v is None for v in projected['g']) and
              not any(projected['violation_only']),'CBO bridge supplied a training label')
    print('OFFLINE_RULE_PASSED',which,key,n,row['feedback']['outcome'],flush=True)
    if not launch:
        return

    prefix[n] = picked,row
    out.parent.mkdir(parents=True,exist_ok=True)
    with (out.parent/(out.name+'.lock')).open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not out.exists(),'Prior continuation exists')
        if case_a:
            for _,cpu,siblings in cores(threshold=.30,sample_seconds=5):
                if siblings & reserved():
                    continue
                name=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
                lease=(REPAIR/'core-claims'/(name+'.lock')).open('a+b')
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    safe_cpu(cpu,max_load=.35,reserve_gib=30)
                except (OSError,RuntimeError):
                    lease.close()
                    continue
                break
            else:
                raise RuntimeError('No safe core for A1')
        else:
            cpu = int(read(root/'optimizers'/key/'status.json')['cpu'])
            fixed = set(read(CBO/'resume02-status.json')['cpus'])
            check(cpu in fixed,'Original CBOB CPU outside frozen allocation')
            siblings={cpu,(cpu+384)%768}
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    cmd=(proc/'cmdline').read_bytes().split(b'\0')
                    if (b'fluent_mpi' in cmd[0] or b'--worker' in cmd or b'--service' in cmd):
                        check(not siblings & os.sched_getaffinity(int(proc.name)),
                              f'Original CBOB physical core now overlaps process {proc.name}')
                    if (b'--worker' in cmd and
                            any(b'/caseB/' in a and os.fsencode('/'+key+'/') in a for a in cmd)):
                        raise ValueError('A worker for this trajectory is still active')
                except (ProcessLookupError,FileNotFoundError,PermissionError):
                    pass
            lease=(out.parent/'cpu.lock').open('a+b')
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with lease:
            os.sched_setaffinity(0,{cpu})
            out.mkdir()
            put(out/'provenance.json',dict(rule=RULE,code=plan['code'],prefix=provenance,
                                          candidate_id=special['candidate_id'],source=str(claim),
                                          original_sha256=hashes,physical_attempts_at_failed_slot=0,cpu=cpu))

            class Resume:
                def checkpoint(self,n):
                    pass

                def evaluate(self,s,a,i,proposal):
                    check((s,a)==(seed,arm),'Foreign trajectory')
                    if i <= n:
                        old, row = prefix[i]
                        same = ((proposal['candidate'],proposal['phase']) ==
                                (old['candidate'],old['phase'])) if case_a else proposal==old
                        check(same,f'Optimizer replay mismatch N{i}')
                        if i==n:
                            admitted=out/'admitted'
                            admitted.mkdir()
                            put(admitted/'settled.json',r)
                            put(admitted/'row.json',row)
                            print(f'REPLAY_PASSED N{i} CHARGED_MISSING {row["feedback"]["outcome"]}',flush=True)
                        return row
                    check(not (previous/'tasks'/key/f'{i:03}').exists(),f'Original has a later claim at N{i}')
                    print(f'DISPATCH N{i}',flush=True)
                    return super().evaluate(s,a,i,proposal)

            try:
                if case_a:
                    # Same counting-only correction as the existing null-completion recovery.
                    import textwrap
                    src=textwrap.dedent(inspect.getsource(ab.Campaign.trajectory))
                    needle='trained += int(row["feedback"]["completion"])'
                    check(src.count(needle)==1,'Unexpected A1 training-count implementation')
                    ns={}
                    exec(compile(src.replace(needle,'trained += int(bool(row["feedback"]["completion"]))'),
                                 '<null completion count only>','exec'), vars(ab),ns)

                    class Campaign(Resume,ab.Campaign):
                        trajectory=ns['trajectory']

                    Campaign(out,p,plan,archive).trajectory(seed,arm,cpu,64)
                else:
                    class Campaign(Resume,cb.Campaign):
                        pass

                    engines={a:(Path(os.environ[a.upper()+'_PYTHON']),Path(os.environ[a.upper()+'_SOURCE']))
                             for a in cb.ARMS}
                    q=Queue()
                    q.put(cpu)
                    Campaign(out,p,plan,archive,engines).trajectory(seed,arm,q,False,64)
                proof={i:sha(out/'tasks'/key/f'{i:03}'/'row.json') for i in range(n+1,65)}
                put(out/'complete.json',dict(through=64,rules=[RULE],suffix_row_sha256=proof))
                print('N64 VERIFIED',which,key,flush=True)
            except BaseException as exc:
                put(out/'failure.json',dict(kind=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
                raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('which',choices='AB')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--a1-next',action='store_true')
    options=parser.parse_args()
    check(not options.a1_next or options.which=='A','--a1-next is for Case A only')
    main(options.which,options.run,options.a1_next)
