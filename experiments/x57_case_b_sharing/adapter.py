"""Isolate engineering-margin data by canonical branch. Leave performance search intact."""
from types import SimpleNamespace
import math

import torch

from experiments.x57_case_b_ablation.adapter import Arm as BaseArm
from experiments.x57_case_b_formal.cold_margin import BoundaryGP
from experiments.x57_case_b_formal.model import END
from experiments.x57_multirisk.adapter import MultiRisk
from ra_lsbo.x57_residual import RiskPolicy
from ra_lsbo.x57_response_energy import ResponseEnergyPosterior

ENGINEERING = "local_margins"
STRICT = "local_risk"
ARMS = (ENGINEERING, STRICT)
MARGINS = ("stall_speed", "soc", "structure", "battery_current", "battery_voltage")


class BranchMap:
    """Use the existing nearest-grammar convention for relaxed latent proposals."""
    def __init__(self, rep, bounds):
        self.space = space = rep.space
        self.n = len(space.continuous)
        configurations = space.configurations()
        self.ids = {space.branch_key(d): i for i,d in enumerate(configurations)}
        self.offset, self.scale = bounds
        self.grammar = torch.stack([
            torch.cat([torch.as_tensor(space.mask(d), dtype=torch.double), rep.latent(d)])
            for d in configurations]).detach()
        if len(self.ids) != len(configurations) or len(torch.unique(self.grammar, dim=0)) != len(self.ids):
            raise ValueError("Ambiguous canonical grammar")

    @torch.no_grad()
    def index(self, flat):
        g = (flat*self.scale+self.offset)[:, self.n:]
        return (g[:, None, :] - self.grammar).square().sum(-1).argmin(-1)


class LocalMargin:
    """Each branch owns its observations, scaling, hyperparameters and GP."""
    def __init__(self, routing, x, y, ids, cold, steps, name):
        self.routing = routing
        self.models = {}
        self.counts = {}
        self.diagnostics = {}
        for branch in ids.unique().tolist():
            sel = ids == branch
            # For fixed branches the latent and mask coordinates are constant.
            xx, yy = x[sel, :routing.n], y[sel]
            self.counts[branch] = len(yy)
            if cold or len(yy) < 3:
                # Do not discard one or two available local labels.
                model, threshold = BoundaryGP(xx, yy), 0.
                self.diagnostics[branch] = dict(training_points=len(yy), attempts=1,
                                                noise_variance=1e-4, model="boundary")
            else:
                from lsbo.surrogate import fit_gp
                center, spread = yy.mean(), yy.std().clamp_min(1e-6)
                model = fit_gp(xx, ((yy-center)/spread)[:,None], steps, name=name)
                threshold = float(-center/spread)
                self.diagnostics[branch] = model.fit_diagnostics
            self.models[branch] = model, threshold

    def posterior(self, x):
        flat = x.reshape(-1, x.shape[-1])
        ids = self.routing.index(flat)
        # A branch without observations gets the neutral prior at the boundary.
        # Keep a differentiable zero for local optimization, including all-unseen batches.
        mean = flat[:, :1]*0.
        var = torch.ones_like(mean)
        for branch in ids.unique().tolist():
            if branch not in self.models:
                continue
            rows = torch.nonzero(ids == branch, as_tuple=True)[0]
            model, threshold = self.models[branch]
            p = model.posterior(flat[rows, :self.routing.n])
            mean = mean.index_copy(0, rows, p.mean-threshold)
            var = var.index_copy(0, rows, p.variance)
        shape = (*x.shape[:-1], 1)
        return SimpleNamespace(mean=mean.reshape(shape), variance=var.reshape(shape))


class MarginPolicy(RiskPolicy):
    local_margins = MARGINS

    def apply(self, native, rep, bounds, models, diagnostics=None):
        names = set(native.problem.required_constraints)-set(native.problem.analytical_constraints)
        if names != set(MARGINS) | {"usable_energy"} or set(models).intersection(MARGINS):
            raise ValueError("Unexpected constraint set or pooled margin model")
        routing = self.routing = BranchMap(rep,bounds)
        obs = [o for o in native.observations if o.result.solver_success]
        self.counts = {name:{} for name in MARGINS}
        if not obs:
            return
        x = (rep.features([o.candidate for o in obs])-bounds[0])/bounds[1]
        ids = routing.index(x)
        if ids.tolist() != [routing.ids[self.space.branch_key(o.candidate.discrete)] for o in obs]:
            raise ValueError("Training rows did not route to their own branch")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(native.settings.seed+len(native.observations))
            for name in MARGINS:
                known = [i for i,o in enumerate(obs) if o.result.constraints.get(name) is not None
                         and math.isfinite(o.result.constraints[name])]
                if not known:
                    continue
                y = x.new_tensor([obs[i].result.constraints[name] for i in known])
                gp = LocalMargin(routing,x[known],y,ids[known],diagnostics is None,native.settings.gp_steps,name)
                models[name] = gp, 0.
                self.counts[name] = gp.counts
                if diagnostics is not None:
                    diagnostics.update({f"{name}@{b}":v for b,v in gp.diagnostics.items()})


class Sharing(MultiRisk):
    def __init__(self, problem, seed, initial, folder, arm, excluded):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(problem,seed,initial,folder,"direct",excluded,budget=END)
        self.variant = arm
        policy = MarginPolicy(problem.space, False, self.optimizer.settings.local_branches)
        policy.branch_only = arm == STRICT
        self.optimizer.risk_policy = policy
        self.optimizer.cold_margin_factory = BoundaryGP

    def _fit_energy(self, rep, bounds):
        return ResponseEnergyPosterior(rep,[o.candidate for o in self.optimizer.observations],
                                       self.history,self.seed,bounds,hierarchy=True,
                                       branch_only=self.optimizer.risk_policy.branch_only)

    def suggest(self, pos):
        picked = super().suggest(pos)
        policy = self.optimizer.risk_policy
        trace = picked["proposal"]["risk_audit"]
        end = trace.get("cold") or trace["final"]
        key = policy.routing.ids[policy.space.branch_key(picked["candidate"]["discrete"])]
        counts = {name:policy.counts[name].get(key,0) for name in MARGINS}
        for name,n in counts.items():
            if not n and abs(end["effects"][name]["log_value"]-math.log(.5))>1e-8:
                raise ValueError("Cross-branch margin at an unobserved branch")
        trace.update(variant=self.variant, branch_only=policy.branch_only,
                     local_margin_counts=counts, selected_branch=key)
        return picked


class Arm(BaseArm):
    implementation = Sharing
