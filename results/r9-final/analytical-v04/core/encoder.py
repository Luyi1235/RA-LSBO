"""Paper-aligned structured encoding, isolated from the original LSBO baseline."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F





VIEWS = ("latent", "paper_gp", "hierarchical_onehot", "plain_onehot", "continuous_mask")


@dataclass(frozen=True)
class EncoderSettings:
    latent_dim: int = 4
    width: int = 48
    embedding_dim: int = 4
    batch_size: int = 128
    initial_epochs: int = 60
    update_epochs: int = 20
    learning_rate: float = .001
    update_learning_rate: float = .0004
    mmd_weight: float = .05
    performance_weight: float = 1.
    entropy_weight: float = .01
    warmup_fraction: float = .25
    ramp_fraction: float = .5
    performance_schedule: str = "staged"
    joint_view: str = "paper_gp"

    def __post_init__(self):
        for name in ("latent_dim", "width", "embedding_dim", "batch_size",
                     "initial_epochs", "update_epochs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Positive integer encoder settings required")
        for name in ("learning_rate", "update_learning_rate"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError("Positive finite learning rates required")
        for name in ("mmd_weight", "performance_weight", "entropy_weight"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError("Finite nonnegative loss weights required")
        if (not 0 <= self.warmup_fraction < 1 or not 0 < self.ramp_fraction <= 1
                or self.warmup_fraction+self.ramp_fraction > 1
                or self.performance_schedule not in ("staged", "constant")
                or self.joint_view not in ("latent", "paper_gp")):
            raise ValueError("Invalid encoder schedule or joint feature layout")

    def weights(self, epoch, epochs, incremental=False):
        if type(epoch) is not int or not 0 <= epoch < epochs:
            raise ValueError("Epoch outside training schedule")
        fraction = epoch/max(1, epochs-1)
        ramp = np.clip((fraction-self.warmup_fraction)/self.ramp_fraction, 0., 1.)
        gamma = self.performance_weight * (
            1. if incremental or self.performance_schedule == "constant" else float(ramp))
        entropy = 0. if incremental else self.entropy_weight*(1.-fraction)
        return {"mmd": self.mmd_weight, "performance": gamma, "entropy": entropy}


def hierarchy_active(space, variable, discrete):
    by_name = {v.name: v for v in space.discrete}
    for parent, allowed in variable.active_when.items():
        if (not hierarchy_active(space, by_name[parent], discrete)
                or discrete[parent] not in allowed):
            return False
    return True


def hierarchy_space(modules, variables):
    # The inherited schema validator already requires parents before children.
    cls = type("HierarchicalDesignSpace", (modules["space"].DesignSpace,),
               {"active": hierarchy_active})
    space = cls.from_dict({"variables": variables})
    if not space.discrete:
        raise ValueError("Structured encoder requires at least one discrete variable")
    return space


class LatentSlice(nn.Module):
    """Expose a full joint-input prior whose learned head sees only z."""

    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.in_features = input_dim
        self.latent_dim = latent_dim

    def forward(self, value):
        if value.shape[-1] != self.in_features:
            raise ValueError("Performance prior received the wrong feature layout")
        return value[..., -self.latent_dim:]


class PaperStructuredVAE(nn.Module):
    def __init__(self, space, settings):
        super().__init__()
        self.space, self.settings, self.latent_dim = space, settings, settings.latent_dim
        self.embeddings = nn.ModuleDict({
            v.name: nn.Embedding(len(v.values), settings.embedding_dim)
            for v in space.discrete if v.kind == "nominal"})
        dimensions = sum(3 if v.kind == "ordinal" else settings.embedding_dim+1
                         for v in space.discrete)
        self.encoder = nn.Sequential(nn.Linear(dimensions, settings.width), nn.SiLU(),
                                     nn.Linear(settings.width, settings.width), nn.SiLU())
        self.mu, self.logvar = (nn.Linear(settings.width, settings.latent_dim) for _ in range(2))
        self.decoder = nn.ModuleList([nn.Linear(settings.latent_dim, len(v.values))
                                      for v in space.discrete])
        n = len(space.continuous)*(2 if settings.joint_view == "latent" else 1)
        self.performance = nn.Sequential(
            LatentSlice(n+settings.latent_dim, settings.latent_dim),
            nn.Linear(settings.latent_dim, settings.width), nn.SiLU(),
            nn.Linear(settings.width, 1))

    def discrete_mask(self, indices):
        if indices.ndim != 2 or indices.shape[1] != len(self.space.discrete):
            raise ValueError("Discrete indices must match the schema")
        masks, positions = [], {v.name: i for i, v in enumerate(self.space.discrete)}
        for i, variable in enumerate(self.space.discrete):
            if ((indices[:, i] < 0) | (indices[:, i] >= len(variable.values))).any():
                raise ValueError("Discrete index outside its declared categories")
            mask = torch.ones(indices.shape[0], dtype=torch.double, device=indices.device)
            for parent, allowed in variable.active_when.items():
                j = positions[parent]
                valid = torch.zeros_like(mask)
                for value in allowed:
                    valid += (indices[:, j] == self.space.discrete[j].values.index(value)).double()
                mask *= masks[j]*valid
            masks.append(mask)
        return torch.stack(masks, -1)

    def encode(self, indices):
        masks, parts = self.discrete_mask(indices), []
        for i, variable in enumerate(self.space.discrete):
            mask = masks[:, i:i+1]
            if variable.kind == "ordinal":
                unit = indices[:, i:i+1].double()/(len(variable.values)-1)
                embedding = torch.cat([unit, torch.sin(torch.pi*unit)], -1)
            else:
                embedding = self.embeddings[variable.name](indices[:, i])
            parts.extend([embedding*mask, mask])
        hidden = self.encoder(torch.cat(parts, -1))
        return self.mu(hidden), self.logvar(hidden).clamp(-8., 4.)

    def performance_from_latent(self, latent):
        return self.performance[1:](latent).squeeze(-1)

    def loss_terms(self, indices, generator):
        mu, logvar = self.encode(indices)
        z = mu+(logvar*.5).exp()*torch.randn(mu.shape, generator=generator, dtype=torch.double)
        masks = self.discrete_mask(indices)
        reconstruction, entropy = [], []
        for i, layer in enumerate(self.decoder):
            logits = layer(z)
            log_probability = F.log_softmax(logits, -1)
            reconstruction.append(F.cross_entropy(logits, indices[:, i], reduction="none")*masks[:, i])
            entropy.append(-(log_probability.exp()*log_probability).sum(-1)*masks[:, i])
        reference = torch.randn(z.shape, generator=generator, dtype=torch.double)

        def kernel(a, b):
            distance = torch.cdist(a, b).square()/self.latent_dim
            return sum(torch.exp(-distance/scale) for scale in (.5, 1., 2.))/3

        return {
            "reconstruction": torch.stack(reconstruction, -1).sum(-1).mean(),
            "mmd": kernel(z, z).mean()+kernel(reference, reference).mean()-2*kernel(z, reference).mean(),
            "entropy": torch.stack(entropy, -1).sum(-1).mean()}


class StructuredRepresentation:
    def __init__(self, space, settings, seed=0):
        self.space, self.settings = space, settings
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.model = PaperStructuredVAE(space, settings).double()
        self.generator = torch.Generator().manual_seed(seed+1)
        self.grammar = torch.tensor([space.indices(d) for d in space.configurations()], dtype=torch.long)
        self.version, self.y_mean, self.y_std = 0, 0., 1.
        self.performance_fitted = False
        self.training_trace = []

    def _indices(self, candidates):
        return torch.tensor([self.space.indices(c.discrete) for c in candidates], dtype=torch.long)

    def base_features(self, candidates):
        masks = np.asarray([self.space.mask(c.discrete) for c in candidates])
        units = np.asarray([self.space.unit(c) for c in candidates])
        columns = [units*masks]
        if self.settings.joint_view == "latent":
            columns.append(masks)
        return torch.tensor(np.hstack(columns), dtype=torch.double)

    def features(self, candidates):
        with torch.no_grad():
            mu, _ = self.model.encode(self._indices(candidates))
        return torch.cat([self.base_features(candidates), mu], -1)

    def latent(self, discrete):
        with torch.no_grad():
            mu, _ = self.model.encode(torch.tensor([self.space.indices(discrete)], dtype=torch.long))
        return mu[0]

    def fit(self, observations, epochs=None, incremental=False):
        settings = self.settings
        epochs = epochs if epochs is not None else (
            settings.update_epochs if incremental else settings.initial_epochs)
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Positive training epochs required")
        usable = [o for o in observations if o.result.has_objective()]
        target, perf_indices = None, None
        if len(usable) >= 3:
            energy = np.asarray([o.result.objective for o in usable])
            self.y_mean, self.y_std = float(energy.mean()), float(max(energy.std(), 1e-8))
            target = torch.tensor((energy-self.y_mean)/self.y_std, dtype=torch.double)
            perf_indices = self._indices([o.candidate for o in usable])
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=settings.update_learning_rate if incremental else settings.learning_rate)
        self.training_trace = []
        for epoch in range(epochs):
            weights, totals = settings.weights(epoch, epochs, incremental), Counter()
            batches = 0
            for batch in torch.randperm(len(self.grammar), generator=self.generator).split(settings.batch_size):
                optimizer.zero_grad()
                terms = self.model.loss_terms(self.grammar[batch], self.generator)
                performance = torch.zeros((), dtype=torch.double)
                if target is not None and weights["performance"] > 0:
                    chosen = torch.randperm(len(usable), generator=self.generator)[:settings.batch_size]
                    latent, _ = self.model.encode(perf_indices[chosen])
                    performance = F.mse_loss(self.model.performance_from_latent(latent), target[chosen])
                loss = (terms["reconstruction"]+weights["mmd"]*terms["mmd"]
                        +weights["performance"]*performance-weights["entropy"]*terms["entropy"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite structured encoder loss")
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all()
                       for p in self.model.parameters()):
                    raise FloatingPointError("Nonfinite encoder gradient")
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.)
                optimizer.step()
                for name, value in dict(terms, performance=performance, total=loss).items():
                    totals[name] += float(value.detach())
                batches += 1
            self.training_trace.append({
                "epoch": epoch+1, "weights": weights,
                "losses": {name: value/batches for name, value in totals.items()},
                "incremental": incremental})
        self.model.eval()
        self.performance_fitted = (target is not None and
                                   any(r["weights"]["performance"] > 0 for r in self.training_trace))
        self.version += 1

