"""One reporting policy for the final comparison, controls and retained studies."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
SIX = ('RA-LSBO', 'ArchSBO', 'CBOB', 'logCEI', 'GA', 'Random Search')
ADDITIONAL = {'SCBO adapted': 'SCBO', 'BE-CBO': 'BE-CBO'}
STUDY_METHODS = set(SIX) | {'A1','A2','A3','Sobol'}
AUX_ARMS = {'scbo_local_v3':'SCBO adapted','becbo':'BE-CBO'}
CASES = ('v0.4','A','B')
BUDGETS = (16,32,48,64)

def export(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        raise ValueError(f'No data for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def split(path, rows, archive_name=None):
    """Partition already validated results without altering any cell."""
    if path.name == 'analytical_v04_fallbacks.csv':
        def method(r):
            return AUX_ARMS.get(r['algorithm'], '')
    else:
        def method(r):
            return r['method']
        unknown={method(r) for r in rows} - STUDY_METHODS - set(ADDITIONAL)
        if unknown:
            raise ValueError(f'Unclassified methods {unknown}')
    primary=[r for r in rows if method(r) not in ADDITIONAL]
    export(path, primary)
    count=len(primary)
    for m,folder in ADDITIONAL.items():
        kept=[r for r in rows if method(r)==m]
        if kept:
            export(ROOT/'additional'/folder/(archive_name or path.name), kept)
            count+=len(kept)
    assert count==len(rows)
    return primary

def six_view(summary, per_seed):
    """Build a ready-to-use view for all three cases in manuscript order."""
    def selected(rows):
        keep=[r for r in rows if r['study'] in ('common','external')]
        assert all(r['method'] in SIX for r in keep)
        return sorted(keep,key=lambda r:(CASES.index(r['case']),r['budget'],
                      SIX.index(r['method']),r.get('seed',0)))
    a=selected(summary)
    b=selected(per_seed)
    expected={(c,n,m) for c in CASES for n in BUDGETS for m in SIX}
    assert len(a)==len(expected)==72
    assert {(r['case'],r['budget'],r['method']) for r in a}==expected
    seeds={c:{r['seed'] for r in b if r['case']==c} for c in CASES}
    assert all(len(s)==20 for s in seeds.values())
    actual={(r['case'],r['budget'],r['method'],r['seed']) for r in b}
    assert len(actual)==len(b)==1440
    assert actual=={(c,n,m,s) for c,n,m in expected for s in seeds[c]}
    for c in CASES:
        for m in SIX:
            assert {r['study'] for r in b if r['case']==c and r['method']==m}=={
                'common' if m==SIX[0] else 'external'}
    dest=ROOT/'external6'
    export(dest/'n64.csv',[r for r in a if r['budget']==64])
    export(dest/'summary.csv',a)
    export(dest/'per_seed.csv',b)
