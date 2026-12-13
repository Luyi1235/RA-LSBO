"""Two paid steps on a held-out finite roster. Original worker is never invoked."""
from collections import Counter
from statistics import mean
import numpy as np
from scipy.special import ndtr, ndtri

from ra_lsbo.x57_lookahead import ei, moments, nodes, values, inputs, choose, ORDER_G, STALL


def reward(row, incumbent):
    f = row["feedback"]
    return max(0., incumbent-f["objective_Wh"]) if f["usable"] else 0.


def second(args, i, f, margin, other_ok):
    """Condition on f; compare observing the actual margin with marginalizing it.

    Units are normalized utility and scaled physical margin. A failed first call
    has no f or stall observation, so its remaining one-step scores stay fixed.
    """
    mu, cov, best, gm, gcov, observe, other = args
    sf, rf = moments(cov)
    sg, rg = moments(gcov)
    p = ndtr(-gm/sg)
    remaining = observe*other
    if f is None or margin is None:
        blind = informed = ei(mu-best, sf)*remaining*p
    else:
        z = (f-mu[i])/sf[i]
        pred = mu + sf*rf[i]*z
        sd = sf*np.sqrt(np.maximum(1-rf[i]**2, 1.e-14))
        gsd = np.sqrt(np.maximum(1-rg[i]**2, 1.e-14))
        def pass_prob(zg):
            return ndtr((-gm/sg-rg[i]*zg)/gsd)
        no = ei(pred-best, sd)*remaining
        yes = ei(pred-(max(best, f) if other_ok else best), sd)*remaining
        informed = pass_prob((margin-gm[i])/sg[i])*(yes if margin <= 0 else no)
        # Does not read the observed stall sign or the first point's usability.
        _, _, u, v = nodes(1, ORDER_G)
        b = p[i]
        blind = np.zeros_like(no)
        for start, width, gain in [(0., b, yes), (b, 1-b, no)]:
            zg = ndtri(np.clip(start+width*u, 1.e-15, 1-1.e-15))
            blind += width*gain*(v @ pass_prob(zg[:, None]))
    def pick(score):
        return int(np.argmax(np.where(np.arange(len(score)) == i, -np.inf, score)))
    return pick(informed), pick(blind)


def evaluate(model, rep, problem, roster, seed, arm, k, donor, incumbent):
    # Candidate identities are fixed before either first-step decision. No
    # outcome, score, timestamp or ordering by performance enters the shortlist.
    ids = sorted(roster)
    points = [problem.candidate_class(**roster[key]["candidate"]) for key in ids]
    features = rep.features(points)
    scores = model.score(features)
    args = inputs(model, features)
    now, future = values(*args)
    np.testing.assert_allclose(now, np.exp(scores), atol=1.e-9, rtol=1.e-5)
    choices = dict(greedy=int(scores.argmax()), adaptive=choose(now, future, scores, 0),
                   precommit=choose(now, future, scores, 1))
    raw = model.native.native
    scale = raw.constraints[STALL][0].spread
    decisions = {}
    for name, i in choices.items():
        obs = roster[ids[i]]
        fb = obs["feedback"]
        g = fb["constraints"][STALL]
        f = None if not fb["completion"] else (-fb["objective_Wh"]-raw.mean)/raw.std
        other_ok = all(v is not None and v<=0 for key, v in fb["constraints"].items() if key!=STALL)
        j, b = second(args, i, f, None if g is None else g/scale, other_ok)
        first = reward(obs, incumbent)
        def gain(index):
            return max(first, reward(roster[ids[index]], incumbent))
        decisions[name] = dict(first=ids[i], second=ids[j], second_blind=ids[b],
                               information_Wh=float((future[0,i]-future[1,i])*raw.std),
                               gained_Wh=gain(j), blind_gained_Wh=gain(b), first_gained_Wh=first,
                               first_stall_observed=g is not None, first_usable=fb["usable"])
    # Roster oracle is calculated only for retrospective interpretation.
    return dict(seed=seed, history=arm, prefix=k, donor=donor, size=len(ids), best_before_Wh=incumbent,
                oracle_gain_Wh=max(reward(row, incumbent) for row in roster.values()), decisions=decisions)


def summary(rows):
    def compare(a, b):
        delta = [a(r)-b(r) for r in rows]
        return dict(mean_gain_Wh=mean(delta), wins=sum(x>1.e-7 for x in delta),
                    losses=sum(x< -1.e-7 for x in delta), ties=sum(abs(x)<=1.e-7 for x in delta))
    def gain(r):
        return r["adaptive"]["gained_Wh"]
    opportunities = sum(r["oracle_gain_Wh"]>0 for r in rows)
    rows = [r["decisions"] for r in rows]
    return dict(count=len(rows), opportunity_count=opportunities,
                adaptive_vs_greedy=compare(gain,lambda r:r["greedy"]["gained_Wh"]),
                adaptive_vs_precommit_first=compare(gain,lambda r:r["precommit"]["gained_Wh"]),
                observed_vs_hidden_same_first=compare(gain,lambda r:r["adaptive"]["blind_gained_Wh"]),
                changed_first_vs_greedy=sum(r["adaptive"]["first"]!=r["greedy"]["first"] for r in rows),
                changed_first_vs_precommit=sum(r["adaptive"]["first"]!=r["precommit"]["first"] for r in rows),
                changed_second_by_observation=sum(r["adaptive"]["second"]!=r["adaptive"]["second_blind"] for r in rows))
