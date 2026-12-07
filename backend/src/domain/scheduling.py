"""Two-shift adaptive probe scheduling before the walk-through reverb report.

Timeline
--------
Stage 0 (now, report pending): the rear zone has to be occupied before the
walk-through decay time ``d`` is known.  A point claimed now can only be chosen
from information already available.

Report: the walk-through returns one of ``possible_decays``.

Stage 1 (after report): the retained tester claims the remaining seats, allowed
to pick a different zone per reported decay.

When is a contrast "measured clear" (测清)?
------------------------------------------
The fitted design (see :mod:`src.domain.algorithm`) is
``[1 | helmert(H) | decay | H * decay]``: eight coefficients.  A Helmert
contrast is uniquely determined by real measurements only when its coefficient
vector lies in the row space of the measured design, i.e. the design has enough
rank *and* enough decay variation to separate the zone main effect from the
zone-by-decay interaction.  Points measured at a single decay time make the
interaction columns collinear with the main-effect columns, so nothing is
identified.

Two structural facts drive the plan:

* Re-centering decay at the batch median only replaces column ``h*d`` by
  ``h*(d-c) = h*d - c*h``, a combination of columns already present.  Design
  rank (and therefore identifiability) is invariant to the reported value.
  The report cannot rescue a rank-deficient allocation; point diversity can.
* The report decides *where the measured contrasts are evaluated*.  A contrast
  at the reported decay is interpolated only when measured seat decays bracket
  that value; otherwise it is extrapolated.  Stage 1 therefore prefers, per
  scenario, points whose local decay brackets the report inside the zones that
  still need support.

Concurrent crews share the same candidate pool.  Already-claimed points are
excluded so a retry never double-books a seat, and locked points are never
reassigned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import helmert

from src.domain.algorithm import CONTRASTS, ZONES

INDEX = {zone: i for i, zone in enumerate(ZONES)}
CODING = -helmert(len(ZONES)).T
# Column layout: intercept, three Helmert mains, decay main, three interactions.
N_COEFS = 1 + len(CONTRASTS) + 1 + len(CONTRASTS)
INTERACTION_START = 1 + len(CONTRASTS) + 1
FULL_RANK = N_COEFS


@dataclass(frozen=True)
class Candidate:
    """A claimable probe point; its local decay is fixed by the physical seat."""

    point_id: str
    zone: str
    local_decay: float

    def design_row(self) -> np.ndarray:
        h = CODING[INDEX[self.zone]]
        d = self.local_decay
        return np.concatenate(([1.0], h, [d], h * d))


@dataclass
class Stage1Dispatch:
    reported_decay: float
    points: list[str]
    clear_contrasts: list[str]
    extrapolated: list[str]
    zone_counts: dict[str, int]
    supported_zone_share: float
    interpolates_report: bool


@dataclass
class SchedulePlan:
    stage0: list[str]
    stage0_rank: int
    coefficients_pinned_at_stage0: list[str]
    rear_covered: bool
    stage1: dict[float, Stage1Dispatch]
    notes: list[str] = field(default_factory=list)


def _design(points: list[Candidate]) -> np.ndarray:
    return np.vstack([p.design_row() for p in points]) if points else np.empty((0, N_COEFS))


def design_rank(points: list[Candidate]) -> int:
    if not points:
        return 0
    return int(np.linalg.matrix_rank(_design(points), tol=1e-9))


def estimable_contrasts(points: list[Candidate]) -> list[str]:
    """Contrasts whose interaction coefficient is in the design row space.

    The interaction is the harder column; when it is estimable the matching
    Helmert main effect is estimable on the same full-rank design as well.
    """
    if design_rank(points) < FULL_RANK:
        return []
    x = _design(points)
    # Coefficient-space projector onto the design's row space: pinv(X) @ X is
    # (p x p); a basis vector survives unchanged iff its coefficient is unique.
    projection = np.linalg.pinv(x) @ x
    clear = []
    for k, name in enumerate(CONTRASTS):
        basis = np.zeros(N_COEFS)
        basis[INTERACTION_START + k] = 1.0
        if np.allclose(projection @ basis, basis, atol=1e-8):
            clear.append(name)
    return clear


def _brackets(points: list[Candidate], reported: float) -> bool:
    if not points:
        return False
    decays = [p.local_decay for p in points]
    return min(decays) <= reported <= max(decays)


def _zone_counts(points: list[Candidate]) -> dict[str, int]:
    return {zone: sum(1 for p in points if p.zone == zone) for zone in ZONES}


def _support(points: list[Candidate], minimum_zone_size: int) -> float:
    counts = _zone_counts(points)
    return round(sum(n >= minimum_zone_size for n in counts.values()) / len(ZONES), 6)


def _stage1_score(
    point: Candidate,
    chosen: list[Candidate],
    reported: float,
    minimum_zone_size: int,
) -> tuple:
    """Rank first (nothing is identifiable without it), then coverage and fit."""
    bumped = chosen + [point]
    rank_gain = design_rank(bumped) - design_rank(chosen)
    clear_gain = len(estimable_contrasts(bumped)) - len(estimable_contrasts(chosen))
    counts = _zone_counts(chosen)
    underfilled = counts[point.zone] < minimum_zone_size
    # Prefer seats close to the reported hall decay: interpolation, not extrapolation.
    proximity = -abs(point.local_decay - reported)
    return (rank_gain, clear_gain, int(underfilled), proximity, point.point_id)


def plan(
    candidates: list[Candidate],
    possible_decays: list[float],
    stage0_budget: int,
    stage1_budget: int,
    minimum_zone_size: int = 8,
    claimed: set[str] | None = None,
) -> SchedulePlan:
    """Return the locked stage-0 dispatch and a contingent dispatch per report."""
    claimed = set(claimed or ())
    if not possible_decays:
        raise ValueError("At least one possible walk-through decay time is required.")
    if stage0_budget < 1 or stage1_budget < 0:
        raise ValueError("Stage budgets must be positive for stage 0 and non-negative for stage 1.")
    if not 3 <= minimum_zone_size <= 30:
        raise ValueError("minimum_zone_size must stay inside the contract range 3-30.")
    free = [p for p in candidates if p.point_id not in claimed]
    if len({p.zone for p in free}) < 2:
        raise ValueError("At least two distinct seat zones must remain claimable.")
    notes: list[str] = []

    # ---- Stage 0: rear pre-occupation, then rank/zone/diversity greedy. ----
    stage0: list[Candidate] = []
    rear_pool = [p for p in free if p.zone == "rear"]
    if rear_pool:
        first = sorted(rear_pool, key=lambda p: (p.local_decay, p.point_id))[0]
        stage0.append(first)
        notes.append(f"rear zone pre-occupied before the report: {first.point_id}")
    else:
        notes.append("no free rear candidate: rear handoff rests with the concurrent crew")

    def stage0_score(point: Candidate, chosen: list[Candidate], minimum_zone_size: int) -> tuple:
        bumped = chosen + [point]
        rank_gain = design_rank(bumped) - design_rank(chosen)
        counts = _zone_counts(chosen)
        unseen_zone = counts[point.zone] == 0
        underfilled = counts[point.zone] < minimum_zone_size
        # Decay spread keeps interaction columns separable from main effects.
        spread = float(np.std([p.local_decay for p in bumped]))
        return (rank_gain, int(unseen_zone), int(underfilled), spread, point.point_id)

    pool = [p for p in free if p not in stage0]
    while len(stage0) < stage0_budget and pool:
        best = max(pool, key=lambda p: stage0_score(p, stage0, minimum_zone_size))
        stage0.append(best)
        pool.remove(best)

    pinned = estimable_contrasts(stage0)
    if pinned:
        notes.append(
            "these contrasts are already unique from stage-0 measurements; "
            "their value at the hall decay still awaits the report: " + ", ".join(pinned)
        )
    else:
        notes.append(
            f"stage 0 reaches rank {design_rank(stage0)}/{FULL_RANK}: interactions are "
            "not separable yet, so no contrast is measured clear before the report"
        )

    locked_ids = {p.point_id for p in stage0}

    # ---- Stage 1: a contingent allocation for every reportable decay. ----
    dispatches: dict[float, Stage1Dispatch] = {}
    for reported in possible_decays:
        chosen = list(stage0)
        remaining = [p for p in free if p.point_id not in locked_ids]
        while len(chosen) < len(stage0) + stage1_budget and remaining:
            best = max(remaining, key=lambda p: _stage1_score(p, chosen, reported, minimum_zone_size))
            chosen.append(best)
            remaining.remove(best)
        clear = estimable_contrasts(chosen)
        counts = _zone_counts(chosen)
        interpolates = _brackets(chosen, reported)
        # A clear contrast is extrapolated at the report when the hall decay
        # lies outside every measured seat decay in the zones feeding it.
        extrapolated = [] if interpolates else list(clear)
        dispatches[reported] = Stage1Dispatch(
            reported_decay=reported,
            points=[p.point_id for p in chosen if p.point_id not in locked_ids],
            clear_contrasts=clear,
            extrapolated=extrapolated,
            zone_counts=counts,
            supported_zone_share=_support(chosen, minimum_zone_size),
            interpolates_report=interpolates,
        )

    return SchedulePlan(
        stage0=[p.point_id for p in stage0],
        stage0_rank=design_rank(stage0),
        coefficients_pinned_at_stage0=pinned,
        rear_covered=any(p.zone == "rear" for p in stage0),
        stage1=dispatches,
        notes=notes,
    )
