"""Collect and audit the formal A1/A2/A3 results, then assemble an immutable bundle."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ARMS = {'A':('complete_observations_only','local_risk','no_risk_head'),
        'B':('no_partial_energy','local_risk','no_risk_head')}
SEEDS = (104729,130363,155921,196613,230003,262147,300007,310019,320009,330017,
         340007,350003,360007,370003,380041,390001,400009,410009,420001,430007)
CODES = {'60d3d4ef8a','4dbe9953a6','a9fd6f71e0','8900f7b4ee'}
HISTORY = 'f6f582362ca0001181a720e7e46dc86a7a7c3f71'
RECEIPTS = ('selection.json','request.json','started.json','response.json','mass.json',
            'settled.json','row.json','solver_error.json','rejection_evidence.json',
            'energy_audit.json','battery_domain_trials.jsonl','simplified_powered_lift.json')


def read(p):
    return json.loads(p.read_bytes())


def j(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))


def sha(v):
    return hashlib.sha256(v).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def lines(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def compressed(folder,name,rows):
    path = folder/name
    with path.open('xb') as stream, gzip.GzipFile(fileobj=stream,mode='wb',compresslevel=4,mtime=0) as f:
        for row in rows:
            f.write((j(row)+'\n').encode())


def save(path,data):
    path.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n',encoding='utf-8')


def raw_files(folder, names):
    return {n:(folder/n).read_bytes().decode('utf-8') for n in names if (folder/n).is_file()}


def archive_one(case, path):
    row = read(path)
    arm,seed,i = row['arm'],row['seed'],row['evaluation']
    key = f'case{case}/{seed}/{arm}/{i:03}'
    check(case in ARMS and arm in ARMS[case] and seed in SEEDS and 9<=i<=64,
          f'Outside formal A1/A2/A3: {case}/{path}')
    check(row['event']=='settled' and row['charged'] is True and row['dispatch_cap_Wh']==47000
          and row['call_id']==key.split('/',1)[1] and row['feedback']['outcome']!='infrastructure_error', key)
    source = path.parent
    extra = {}
    if source.name=='verified':
        data = read(source/'evidence.json')
        source = Path(data['source'])
        extra = raw_files(path.parent,('evidence.json','settled.json'))
        check(all(sha((source/n).read_bytes())==h for n,h in data['receipt_sha256'].items()), key)
        base = source.parent/'original'
        if (base/'started.json').is_file():
            extra['prior_attempt'] = raw_files(base,('selection.json','request.json','started.json','solver.log'))
    elif source.name=='admitted':
        data = read(source.parent/'provenance.json')
        source = Path(data['source'])
        check(data.get('rule')=='verified_postprocess_rejection_missing_v1' and
              all(sha((source/n).read_bytes())==h for n,h in data['original_sha256'].items()), key)
        extra = raw_files(path.parent,('settled.json',))
    result = raw_files(source,RECEIPTS)
    if row['feedback'].get('rejection_rule') == 'verified_postprocess_rejection_missing_v1':
        result.update(raw_files(source,('solver.log',)))
    required = ('selection.json','request.json','started.json','response.json','mass.json')
    check(all(n in result for n in required) and ('settled.json' in result or 'settled.json' in extra),
          f'Missing original evidence: {key}')
    pick, request, started, raw, mass = (json.loads(result[n]) for n in required)
    receipt = json.loads(result.get('settled.json') or extra['settled.json'])
    identity = sha(json.dumps(request,sort_keys=True,allow_nan=False).encode())
    response = sha(result['response.json'].encode())
    check(request['code'][:10] in CODES and request['mode']==f'arch_{case}' and
          request['key']==row['call_id'] and request['candidate_id']==row['candidate_id'] and
          request['point']==pick['candidate']==row['candidate'] and pick['phase']==row['phase'] and
          identity==started['request_hash']==mass['request_hash'] and
          response==mass['response_sha256']==row['response_sha256'] and
          receipt['candidate_id']==row['candidate_id'] and
          receipt['start']==started['start']==row['started_at_utc'] and
          receipt['finish']==mass['finish']==row['finished_at_utc'] and
          receipt['feedback']['objective_Wh']==row['feedback']['objective_Wh'],f'Invalid evidence: {key}')
    pathlinks={}
    for p in [source,*list(source.parents)[:7],path.parent,*list(path.parents)[:7]]:
        for n in ('plan.json','continuation.json','provenance.json'):
            if (p/n).is_file():
                pathlinks[str(p/n)]=sha((p/n).read_bytes())
    return dict(key=key,source_row=str(path),source=str(source),code=request['code'],
                request_sha256=identity,response_sha256=response,row=row,
                receipts=result,recovery=extra,plans_and_provenance=pathlinks)


def remote_sources(base):
    fixed = ('ra-lsbo-r9-server/runs/x57-r9-comparison-60d3d4ef8a',
             'ra-lsbo-ablation14/runs/x57-r9-ablation14-w84',
             'ra-lsbo-ablation14-recovery-a9fd6f71e0/runs')
    for case, arms in ARMS.items():
        for root in fixed:
            for arm in arms:
                for p in (base/root/f'case{case}/tasks').glob(f'*/{arm}/*/row.json'):
                    yield case,p
    repair=base/'ra-lsbo-r9-timeout-repair-v1'
    for kind in ('cases','continuations','optimizer-fixes-v1/run','optimizer-caseA-262147-410009',
                 'null-caseB-300007'):
        for p in (repair/kind).rglob('row.json'):
            parts=p.relative_to(repair/kind).parts
            for case, arms in ARMS.items():
                if f'case{case}' in parts and any(a in parts for a in arms):
                    row=read(p)
                    if row.get('arm') in arms:
                        yield case,p


def collect(output, sources):
    output.mkdir(parents=True)
    index, inputs = {}, {}
    chunks = defaultdict(list)
    for case,path in sources:
        packet = archive_one(case,path)
        key=packet['key']
        if key in index:
            check(index[key]==(packet['request_sha256'],packet['response_sha256'],sha(j(packet['row']).encode())),
                  f'Conflicting source rows: {key}')
            continue
        index[key]=(packet['request_sha256'],packet['response_sha256'],sha(j(packet['row']).encode()))
        for path,h in packet['plans_and_provenance'].items():
            if h not in inputs:
                inputs[h]=dict(path=path,bytes=Path(path).read_bytes().decode('utf-8'))
        tag,_,arm,_=key.split('/')
        bucket=chunks[tag,arm]
        bucket.append(packet)
        if len(bucket)==150:
            count=len(list(output.glob(f'{tag}-{arm}-*.jsonl.gz')))
            compressed(output,f'{tag}-{arm}-{count+1:03}.jsonl.gz',bucket)
            bucket.clear()
    for (tag,arm),bucket in chunks.items():
        if bucket:
            count=len(list(output.glob(f'{tag}-{arm}-*.jsonl.gz')))
            compressed(output,f'{tag}-{arm}-{count+1:03}.jsonl.gz',bucket)
    save(output/'sources.json',inputs)
    save(output/'index.json',sorted(index))
    print('COLLECTED',len(index),flush=True)


def assemble(output, server, windows, history):
    archives=(server,windows)
    expected={f'case{c}/{s}/{a}/{i:03}' for c,arms in ARMS.items()
              for s in SEEDS for a in arms for i in range(9,65)}
    all_rows={}
    source_codes=Counter()
    for directory in archives:
        for file in directory.glob('*.jsonl.gz'):
            for packet in lines(file):
                key=packet['key']
                check(key in expected and key not in all_rows,f'Wrong or duplicate archive slot {key}')
                check(packet['code'][:10] in CODES,f'Unexpected source code: {key}')
                all_rows[key]=packet['row']
                source_codes[packet['code']]+=1
    missing=expected-all_rows.keys()
    check(not missing,f'{len(missing)} missing slots: {sorted(missing)[:80]}')
    shared={}
    history_sums=dict(line.split('  ',1)[::-1] for line in
                      (history/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())
    for c in 'AB':
        for file in (history/f'case{c}').glob('*.jsonl.gz'):
            with file.open('rb') as f:
                check(hashlib.file_digest(f,'sha256').hexdigest()==history_sums[file.relative_to(history).as_posix()],
                      f'History shard checksum mismatch: {file.name}')
            for packet in lines(file):
                r=packet['row']
                if r['arm']!='shared':
                    continue
                key=f'case{c}/{r["seed"]}/shared/{r["evaluation"]:03}'
                check(key not in shared and packet['key']==key,'Duplicate or wrong shared receipt '+key)
                shared[key]=packet
    check(set(shared)=={f'case{c}/{s}/shared/{i:03}' for c in 'AB' for s in SEEDS
                       for i in range(1,9)},'Incomplete fixed shared N8')
    output.mkdir(parents=True)
    evidence=output/'evidence'
    evidence.mkdir()
    for label,directory in zip(('pro5000','workstation'),archives):
        dest=evidence/label
        dest.mkdir()
        for f in directory.iterdir():
            shutil.copyfile(f,dest/f.name)
    for c in 'AB':
        compressed(evidence,f'case{c}-shared-n8.jsonl.gz',
                   (shared[k] for k in sorted(shared) if k.startswith(f'case{c}/')))
    output_names={arm:f'A{i}' for c,arms in ARMS.items() for i,arm in enumerate(arms,1)}
    with (output/'checkpoints.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('case','seed','ablation','algorithm','checkpoint','shared','online',
                         'usable_observations','best_score','best_objective_Wh','best_kg_per_kWh'))
        for c,arms in ARMS.items():
            for seed in SEEDS:
                initial=[shared[f'case{c}/{seed}/shared/{i:03}']['row'] for i in range(1,9)]
                for arm in arms:
                    for n in (8,16,32,48,64):
                        rows=initial+[all_rows[f'case{c}/{seed}/{arm}/{i:03}'] for i in range(9,n+1)]
                        good=[r for r in rows if r['feedback']['usable']]
                        best=max(good,key=lambda r:r['score']) if good else None
                        writer.writerow((c,seed,output_names[arm],arm,n,8,n-8,len(good),
                                         best.get('score') if best else None,
                                         best['feedback'].get('objective_Wh') if best else None,
                                         best.get('kg_per_kWh') if best else None))
    report=dict(trajectories=120,online_evaluations=len(all_rows),shared_evaluations=len(shared),
                trajectory_budget=64,seeds=SEEDS,case_arms=ARMS,shared_archive_sha=HISTORY,
                source_code_online_counts=dict(source_codes),
                outcome_counts={c:dict(Counter(r['feedback']['outcome'] for k,r in all_rows.items()
                                               if k.startswith(f'case{c}/'))) for c in 'AB'},
                missing_feedback_acceptances=[k for k,r in sorted(all_rows.items()) if r['feedback'].get('rejection_rule')],
                excluded='Case B complete_observations_only supplement f9e1f21e73, and all its derivatives')
    save(output/'report.json',report)
    (output/'README.md').write_text(
        '# R9 Case A and Case B ablation results — 20 paired seeds through N64\n\n'
        '120 trajectories, 6,720 online evaluations and 320 distinct shared N8 observations. '
        'Case A A1 is `complete_observations_only`; Case B A1 is `no_partial_energy`. '
        'A2 is `local_risk`; A3 is `no_risk_head`. The deprecated Case B new-A1 supplement '
        'and its derivatives are absent. No seed is dropped globally.\n\n'
        '`checkpoints.csv` is computed from the included ledgers at N8/N16/N32/N48/N64. '
        '`evidence` contains gzip JSON-lines shards with source paths, raw receipts, '
        'validated result rows and references to the source plans and recovery provenance. '
        'The source plan bytes and SHA256 indexes are supplied in `sources.json`. '
        f'The shared N8 cohort and paired RA-LSBO reference are pinned to `{HISTORY}`. '
        'Case A and Case B score scales differ; do not pool them. '
        'Verified postprocess rejections are charged calls without target labels.\n',encoding='utf-8')
    print('VERIFIED',report['trajectories'],len(all_rows),len(shared),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('server','windows','assemble'))
    cli.add_argument('paths',type=Path,nargs='+')
    args=cli.parse_args()
    if args.mode=='server':
        collect(args.paths[0],remote_sources(Path('/mnt/sda/work')))
    elif args.mode=='windows':
        collect(args.paths[0],(('B',p) for a in ARMS['B']
                              for p in (args.paths[1]/'tasks').glob(f'*/{a}/*/row.json')))
    else:
        assemble(*args.paths)
