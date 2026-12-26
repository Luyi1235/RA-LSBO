"""Narrow optimizer-only recovery hooks. Frozen worker checkouts are not edited."""
import functools
import json
import os
import sys
from pathlib import Path

ROOT=Path('/mnt/sda/work')
R9ROOT=ROOT/'ra-lsbo-ablation14-recovery-a9fd6f71e0/checkout'
KROOT=ROOT/'ra-lsbo-archsbo-kpls40/checkout'
PH=ROOT/'ra-lsbo-r9-server/assets-8adc68bb/physical-base'
TARGETS={('A',330017):32,('A',350003):42,('A',370003):33,('B',104729):50,('B',262147):58,('B',330017):64,('B',360007):52,('B',430007):55}
R9_TARGET={'prop_layout':'leading_edge_distributed','propeller_count':12}


def r9_hook():
    from lsbo.optimizer import Optimizer
    original=Optimizer.coverage_candidate
    @functools.wraps(original)
    def coverage(self,stratum):
        if self.settings.seed!=360007 or len(self.observations)!=28 or stratum!=R9_TARGET:
            return original(self,stratum)
        try:
            return original(self,stratum)
        except RuntimeError as e:
            if str(e)!='No novel candidate passed cheap constraints; inspect bounds/constraints':raise
        # Keep the requested stratum. Search its other discrete configurations, in seeded order.
        configurations=[d for d in self.space.configurations() if all(d[k]==v for k,v in stratum.items())]
        assert configurations
        steps=0
        for _ in range((self.settings.max_proposal_attempts+len(configurations)-1)//len(configurations)):
            for index in self.rng.permutation(len(configurations)):
                candidate=self.space.sample(self.rng,configurations[int(index)]); steps+=1
                if self.accepted(candidate):
                    print('R9_COVERAGE_RECOVERED',json.dumps(dict(slot=29,target=stratum,attempts=steps,anchor_id=self.space.key(candidate))),file=sys.stderr,flush=True)
                    return candidate
                if steps>=self.settings.max_proposal_attempts:break
        raise RuntimeError('Same-stratum coverage search exhausted; no candidate dispatched')
    Optimizer.coverage_candidate=coverage


def archive_fallback(policy,pkg):
    n=len(policy.seen)
    assert policy.pending is None and n==policy.opt.evaluator.n_eval and n<64
    policy.p.verify_frozen()
    k=pkg.configure(policy.opt.infill_obj,policy.valid)
    point,pop,fallback=policy.random_point()
    policy.pending=(point,pop)
    return dict(candidate=point,phase=pkg.ARM,proposal=dict(charged_before=n,n_complete=policy.valid,
        kpls_components=k,native_surrogate_trained=False,native_asks=0,precheck_rejections=[],
        from_native_population=False,random_fallback=True,fallback=fallback))


def arch_hook():
    from experiments.x57_arch import archsbo_kpls as pkg
    original=pkg.Policy.ask
    @functools.wraps(original)
    def ask(self,on_gate=None):
        slot=len(self.seen)+1
        if TARGETS.get((self.p.case,self.seed))!=slot:
            return original(self,on_gate)
        selected=archive_fallback(self,pkg)
        print('RANDOM_FALLBACK',slot,selected['proposal']['fallback'],file=sys.stderr,flush=True)
        return selected
    pkg.Policy.ask=ask
    return pkg


def check_arch_audit(original,q,i,case,seed,key):
    if TARGETS.get((case,seed))!=i:
        return original(q,i,case,seed,key)
    from experiments.x57_arch.kpls_protocol import components,fallback_seed
    f=q['fallback']; valid=q['n_complete']
    if not (q['charged_before']==i-1 and 0<=valid<=i-1 and q['kpls_components']==components(valid)
            and q['random_fallback'] is True and q['native_asks']==0 and q['precheck_rejections']==[]
            and q['from_native_population'] is False and q['native_surrogate_trained'] is False
            and f['stream']==fallback_seed(case,seed,i) and f['candidate_id']==key
            and 0<=f['screened_out'] and 0<=f['duplicates'] and f['screened_out']+f['duplicates']<10000):
        raise RuntimeError('Invalid recovered ArchSBO random proposal provenance')


def main():
    mode=os.environ['RA_OPTIMIZER_REPAIR']
    checkout=R9ROOT if mode=='r9r' else KROOT
    # Source module loading and physical assets stay pinned to the original checkouts.
    sys.path.insert(0,str(checkout)); sys.path.insert(1,str(PH))
    if mode=='r9r':
        r9_hook()
        from experiments.x57_arch.run import serve
        serve()
    elif mode=='kpls':
        arch_hook().serve()
    else:raise ValueError(mode)

if __name__=='__main__':main()
