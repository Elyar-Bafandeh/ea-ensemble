"""
ea_core.py — Configurable Evolutionary Algorithms for ensemble optimization.

Chromosome:
    individual = (mask, weights)
        mask    : bool vector of length M selecting base models
        weights : raw non-negative weight vector of length M

Effective ensemble weight:
    w_eff_i = mask_i * weights_i, then normalized so sum(w_eff)=1.

Fitness:
    fitness = score(y_true, ensemble_pred) - lambda * (k / M)
    where score is usually ROC-AUC, k is selected model count, M is total models.

This version keeps the original GA as the default, but lets experiments compare
parent selection, survivor selection, crossover, and mutation operators fairly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

ParentSelection = Literal["tournament", "roulette", "rank", "random"]
SurvivorSelection = Literal[
    "generational_elitism", "generational", "mu_plus_lambda", "steady_state"
]
CrossoverType = Literal["uniform_arithmetic", "one_point", "blend", "none"]
MutationType = Literal[
    "bitflip_gaussian", "bitflip_only", "gaussian_only", "reset_weight", "none"
]


# ------------------------------------------------------------------
# Individual representation
# ------------------------------------------------------------------
@dataclass
class Individual:
    """A single ensemble candidate."""
    mask: np.ndarray
    weights: np.ndarray
    fitness: float = -np.inf

    def copy(self) -> "Individual":
        return Individual(self.mask.copy(), self.weights.copy(), float(self.fitness))

    def effective_weights(self) -> np.ndarray:
        """Return normalized weights for selected models; zeros elsewhere."""
        w = self.mask.astype(float) * np.clip(self.weights, 0.0, None)
        s = w.sum()
        if s <= 0:
            w = self.mask.astype(float)
            s = w.sum()
            if s <= 0:
                return np.ones_like(w, dtype=float) / len(w)
        return w / s

    def k(self) -> int:
        return int(self.mask.sum())


# ------------------------------------------------------------------
# Validity repair
# ------------------------------------------------------------------
def repair(ind: Individual, rng: np.random.Generator) -> Individual:
    """Keep candidates valid: at least one model, non-negative usable weights."""
    ind.mask = np.asarray(ind.mask, dtype=bool)
    ind.weights = np.asarray(ind.weights, dtype=float)
    np.clip(ind.weights, 0.0, None, out=ind.weights)

    if not ind.mask.any():
        ind.mask[int(rng.integers(0, len(ind.mask)))] = True

    if ind.weights[ind.mask].sum() <= 0:
        ind.weights[ind.mask] = 1.0

    return ind


# ------------------------------------------------------------------
# Initialization
# ------------------------------------------------------------------
def init_population(
    pop_size: int,
    M: int,
    rng: np.random.Generator,
    seed_fraction: float = 0.30,
) -> list[Individual]:
    """
    Create an initial population with useful seeds plus random candidates.
    The seeded candidates make comparisons smoother and reduce bad-start noise.
    """
    if pop_size < 2:
        raise ValueError("pop_size must be at least 2")
    if M < 1:
        raise ValueError("The prediction matrix must contain at least one model")

    pop: list[Individual] = []
    n_seed = max(1, min(pop_size, int(pop_size * seed_fraction)))

    pop.append(Individual(mask=np.ones(M, dtype=bool), weights=np.ones(M)))

    idx = int(rng.integers(0, M))
    m = np.zeros(M, dtype=bool); m[idx] = True
    pop.append(Individual(mask=m, weights=np.ones(M)))

    if M >= 2 and len(pop) < pop_size:
        idxs = rng.choice(M, size=min(3, M), replace=False)
        m = np.zeros(M, dtype=bool); m[idxs] = True
        pop.append(Individual(mask=m, weights=np.ones(M)))

    while len(pop) < n_seed:
        max_k = max(2, min(M, M // 2 if M > 3 else M))
        k = int(rng.integers(1, max_k + 1))
        idxs = rng.choice(M, size=k, replace=False)
        m = np.zeros(M, dtype=bool); m[idxs] = True
        pop.append(Individual(mask=m, weights=rng.uniform(0.1, 1.0, size=M)))

    while len(pop) < pop_size:
        m = rng.random(M) < 0.5
        if not m.any():
            m[int(rng.integers(0, M))] = True
        pop.append(Individual(mask=m, weights=rng.uniform(0.0, 1.0, size=M)))

    for ind in pop:
        repair(ind, rng)
    return pop[:pop_size]


# ------------------------------------------------------------------
# Fitness evaluation
# ------------------------------------------------------------------
def evaluate(
    ind: Individual,
    val_preds: np.ndarray,
    y_val: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    lam: float,
) -> float:
    w = ind.effective_weights()
    score = float(score_fn(y_val, val_preds @ w))
    ind.fitness = score - float(lam) * (ind.k() / len(ind.mask))
    return ind.fitness


# ------------------------------------------------------------------
# Parent selection operators
# ------------------------------------------------------------------
def tournament_select(pop: list[Individual], rng: np.random.Generator, k: int = 3) -> Individual:
    k = max(1, min(int(k), len(pop)))
    contenders = rng.choice(len(pop), size=k, replace=False)
    return max((pop[int(i)] for i in contenders), key=lambda x: x.fitness)


def roulette_select(pop: list[Individual], rng: np.random.Generator) -> Individual:
    fits = np.array([ind.fitness for ind in pop], dtype=float)
    shifted = fits - fits.min() + 1e-12
    if not np.isfinite(shifted).all() or shifted.sum() <= 0:
        return random_select(pop, rng)
    return pop[int(rng.choice(len(pop), p=shifted / shifted.sum()))]


def rank_select(pop: list[Individual], rng: np.random.Generator) -> Individual:
    order = np.argsort([ind.fitness for ind in pop])
    ranks = np.empty(len(pop), dtype=float)
    ranks[order] = np.arange(1, len(pop) + 1)
    return pop[int(rng.choice(len(pop), p=ranks / ranks.sum()))]


def random_select(pop: list[Individual], rng: np.random.Generator) -> Individual:
    return pop[int(rng.integers(0, len(pop)))]


def select_parent(pop: list[Individual], rng: np.random.Generator, cfg: "GAConfig") -> Individual:
    if cfg.parent_selection == "tournament":
        return tournament_select(pop, rng, cfg.tournament_k)
    if cfg.parent_selection == "roulette":
        return roulette_select(pop, rng)
    if cfg.parent_selection == "rank":
        return rank_select(pop, rng)
    if cfg.parent_selection == "random":
        return random_select(pop, rng)
    raise ValueError(f"Unknown parent_selection: {cfg.parent_selection}")


# ------------------------------------------------------------------
# Crossover operators
# ------------------------------------------------------------------
def crossover(
    p1: Individual,
    p2: Individual,
    rng: np.random.Generator,
    crossover_type: CrossoverType = "uniform_arithmetic",
) -> tuple[Individual, Individual]:
    M = len(p1.mask)

    if crossover_type == "none":
        return p1.copy(), p2.copy()

    if crossover_type == "uniform_arithmetic":
        swap = rng.random(M) < 0.5
        c1_mask = np.where(swap, p2.mask, p1.mask)
        c2_mask = np.where(swap, p1.mask, p2.mask)
        alpha = float(rng.random())
        c1_w = alpha * p1.weights + (1.0 - alpha) * p2.weights
        c2_w = alpha * p2.weights + (1.0 - alpha) * p1.weights
        return Individual(c1_mask, c1_w), Individual(c2_mask, c2_w)

    if crossover_type == "one_point":
        if M == 1:
            return p1.copy(), p2.copy()
        point = int(rng.integers(1, M))
        c1_mask = np.r_[p1.mask[:point], p2.mask[point:]]
        c2_mask = np.r_[p2.mask[:point], p1.mask[point:]]
        c1_w = np.r_[p1.weights[:point], p2.weights[point:]]
        c2_w = np.r_[p2.weights[:point], p1.weights[point:]]
        return Individual(c1_mask, c1_w), Individual(c2_mask, c2_w)

    if crossover_type == "blend":
        # BLX-style arithmetic: one alpha per gene, useful for real-valued weights.
        alpha = rng.random(M)
        c1_mask = np.where(rng.random(M) < 0.5, p1.mask, p2.mask)
        c2_mask = np.where(rng.random(M) < 0.5, p2.mask, p1.mask)
        c1_w = alpha * p1.weights + (1.0 - alpha) * p2.weights
        c2_w = alpha * p2.weights + (1.0 - alpha) * p1.weights
        return Individual(c1_mask, c1_w), Individual(c2_mask, c2_w)

    raise ValueError(f"Unknown crossover_type: {crossover_type}")


# ------------------------------------------------------------------
# Mutation operators
# ------------------------------------------------------------------
def mutate(
    ind: Individual,
    rng: np.random.Generator,
    sigma: float = 0.10,
    mask_flip_prob: float | None = None,
    mutation_type: MutationType = "bitflip_gaussian",
) -> Individual:
    M = len(ind.mask)
    p_flip = (1.0 / M) if mask_flip_prob is None else float(mask_flip_prob)

    if mutation_type in {"bitflip_gaussian", "bitflip_only"}:
        flip = rng.random(M) < p_flip
        ind.mask = np.where(flip, ~ind.mask, ind.mask)

    if mutation_type in {"bitflip_gaussian", "gaussian_only"}:
        ind.weights = ind.weights + rng.normal(0.0, float(sigma), size=M)
    elif mutation_type == "reset_weight":
        reset = rng.random(M) < p_flip
        ind.weights = np.where(reset, rng.uniform(0.0, 1.0, size=M), ind.weights)
    elif mutation_type in {"bitflip_only", "none"}:
        pass
    else:
        raise ValueError(f"Unknown mutation_type: {mutation_type}")

    return ind


# ------------------------------------------------------------------
# GA driver
# ------------------------------------------------------------------
@dataclass
class GAConfig:
    pop_size: int = 50
    n_generations: int = 60
    cx_prob: float = 0.9
    mut_prob: float = 0.2
    tournament_k: int = 3
    elitism: int = 2
    sigma: float = 0.10
    mask_flip_prob: float | None = None
    lam: float = 0.01
    early_stop_patience: int | None = 15
    seed: int = 42
    verbose: bool = True

    # Operator choices. Defaults reproduce the original project algorithm.
    parent_selection: ParentSelection = "tournament"
    survivor_selection: SurvivorSelection = "generational_elitism"
    crossover_type: CrossoverType = "uniform_arithmetic"
    mutation_type: MutationType = "bitflip_gaussian"

    def label(self) -> str:
        return (
            f"parent={self.parent_selection}, survivor={self.survivor_selection}, "
            f"cx={self.crossover_type}, mut={self.mutation_type}"
        )


@dataclass
class GAHistory:
    best_fitness: list[float] = field(default_factory=list)
    mean_fitness: list[float] = field(default_factory=list)
    best_individual_per_gen: list[Individual] = field(default_factory=list)
    n_evaluations: int = 0
    generations_run: int = 0


def _make_offspring(
    pop: list[Individual],
    rng: np.random.Generator,
    cfg: GAConfig,
    n_needed: int,
) -> list[Individual]:
    offspring: list[Individual] = []
    while len(offspring) < n_needed:
        p1 = select_parent(pop, rng, cfg)
        p2 = select_parent(pop, rng, cfg)

        if rng.random() < cfg.cx_prob:
            c1, c2 = crossover(p1, p2, rng, cfg.crossover_type)
        else:
            c1, c2 = p1.copy(), p2.copy()

        if rng.random() < cfg.mut_prob:
            mutate(c1, rng, cfg.sigma, cfg.mask_flip_prob, cfg.mutation_type)
        if rng.random() < cfg.mut_prob:
            mutate(c2, rng, cfg.sigma, cfg.mask_flip_prob, cfg.mutation_type)

        repair(c1, rng); repair(c2, rng)
        offspring.append(c1)
        if len(offspring) < n_needed:
            offspring.append(c2)
    return offspring


def _survive(
    pop: list[Individual],
    offspring: list[Individual],
    cfg: GAConfig,
) -> list[Individual]:
    if cfg.survivor_selection == "generational_elitism":
        e = max(0, min(int(cfg.elitism), cfg.pop_size))
        elites = [x.copy() for x in sorted(pop, key=lambda z: z.fitness, reverse=True)[:e]]
        return (elites + offspring)[: cfg.pop_size]

    if cfg.survivor_selection == "generational":
        return offspring[: cfg.pop_size]

    if cfg.survivor_selection == "mu_plus_lambda":
        return [x.copy() for x in sorted(pop + offspring, key=lambda z: z.fitness, reverse=True)[: cfg.pop_size]]

    if cfg.survivor_selection == "steady_state":
        new_pop = [x.copy() for x in pop]
        for child in sorted(offspring, key=lambda z: z.fitness, reverse=True):
            worst_idx = int(np.argmin([x.fitness for x in new_pop]))
            if child.fitness > new_pop[worst_idx].fitness:
                new_pop[worst_idx] = child.copy()
        return new_pop

    raise ValueError(f"Unknown survivor_selection: {cfg.survivor_selection}")


def run_ga(
    val_preds: np.ndarray,
    y_val: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    cfg: GAConfig,
) -> tuple[Individual, GAHistory]:
    """Run a configurable GA and return (best_individual, history)."""
    rng = np.random.default_rng(cfg.seed)
    random.seed(cfg.seed)

    val_preds = np.asarray(val_preds, dtype=float)
    y_val = np.asarray(y_val)
    M = val_preds.shape[1]
    if val_preds.ndim != 2:
        raise ValueError("val_preds must be a 2D array of shape (n_samples, M)")
    if len(y_val) != val_preds.shape[0]:
        raise ValueError("y_val length must match val_preds rows")

    pop = init_population(cfg.pop_size, M, rng)
    for ind in pop:
        evaluate(ind, val_preds, y_val, score_fn, cfg.lam)

    history = GAHistory(n_evaluations=len(pop))
    best_ever = max(pop, key=lambda x: x.fitness).copy()
    no_improve = 0

    for gen in range(cfg.n_generations):
        if cfg.survivor_selection == "generational_elitism":
            n_offspring = cfg.pop_size - max(0, min(int(cfg.elitism), cfg.pop_size))
        else:
            n_offspring = cfg.pop_size

        offspring = _make_offspring(pop, rng, cfg, n_offspring)
        for ind in offspring:
            evaluate(ind, val_preds, y_val, score_fn, cfg.lam)
        history.n_evaluations += len(offspring)

        pop = _survive(pop, offspring, cfg)

        fits = np.array([ind.fitness for ind in pop], dtype=float)
        gen_best = max(pop, key=lambda x: x.fitness)
        history.best_fitness.append(float(fits.max()))
        history.mean_fitness.append(float(fits.mean()))
        history.best_individual_per_gen.append(gen_best.copy())
        history.generations_run = gen + 1

        if gen_best.fitness > best_ever.fitness + 1e-12:
            best_ever = gen_best.copy()
            no_improve = 0
        else:
            no_improve += 1

        if cfg.verbose:
            print(
                f"Gen {gen+1:3d}/{cfg.n_generations} | "
                f"best={fits.max():.5f} | mean={fits.mean():.5f} | "
                f"k={gen_best.k()}/{M} | no_improve={no_improve}"
            )

        if cfg.early_stop_patience is not None and no_improve >= cfg.early_stop_patience:
            if cfg.verbose:
                print(
                    f"Early stopping at generation {gen+1} "
                    f"(no improvement for {cfg.early_stop_patience} generations)."
                )
            break

    return best_ever, history


# ------------------------------------------------------------------
# Ready-made experiment configurations
# ------------------------------------------------------------------
def ea_algorithm_suite(base_cfg: GAConfig | None = None) -> dict[str, GAConfig]:
    """
    Return a compact suite that isolates EA operator differences.
    Each config keeps budget comparable unless an operator itself changes behavior.
    """
    base = base_cfg or GAConfig(verbose=False)

    def make(**kwargs) -> GAConfig:
        data = base.__dict__.copy()
        data.update(kwargs)
        return GAConfig(**data)

    return {
        "original_tournament_elitist_uniform_gaussian": make(
            parent_selection="tournament",
            survivor_selection="generational_elitism",
            crossover_type="uniform_arithmetic",
            mutation_type="bitflip_gaussian",
        ),
        "rank_parent_selection": make(parent_selection="rank"),
        "roulette_parent_selection": make(parent_selection="roulette"),
        "random_parent_selection": make(parent_selection="random"),
        "mu_plus_lambda_survivor": make(survivor_selection="mu_plus_lambda"),
        "no_elitism_generational": make(survivor_selection="generational", elitism=0),
        "steady_state_survivor": make(survivor_selection="steady_state"),
        "one_point_crossover": make(crossover_type="one_point"),
        "blend_crossover": make(crossover_type="blend"),
        "no_crossover": make(crossover_type="none", cx_prob=0.0),
        "bitflip_only_mutation": make(mutation_type="bitflip_only"),
        "gaussian_only_mutation": make(mutation_type="gaussian_only"),
        "reset_weight_mutation": make(mutation_type="reset_weight"),
    }
