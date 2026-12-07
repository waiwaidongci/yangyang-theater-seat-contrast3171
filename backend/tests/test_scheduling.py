"""Tests for two-shift probe scheduling against the algorithm's own design."""
import numpy as np
import pytest

from src.domain.algorithm import CONTRASTS, ZONES
from src.domain.scheduling import (
    FULL_RANK,
    Candidate,
    design_rank,
    estimable_contrasts,
    plan,
    _design,
)


def make_candidates(per_zone=2, low=0.75, high=2.2):
    candidates = []
    pid = 0
    for zi, zone in enumerate(ZONES):
        spread = np.linspace(low + 0.1 * zi, high - 0.05 * zi, per_zone)
        for decay in spread:
            candidates.append(Candidate(f"P{pid:03d}", zone, round(float(decay), 3)))
            pid += 1
    return candidates


POSSIBLE = [1.0, 1.6, 2.2]


def test_stage_zero_pre_occupies_rear_zone():
    out = plan(make_candidates(), POSSIBLE, stage0_budget=3, stage1_budget=5, minimum_zone_size=3)
    assert out.rear_covered
    assert any(_id.startswith("P") for _id in out.stage0)
    rear_ids = {c.point_id for c in make_candidates() if c.zone == "rear"}
    assert set(out.stage0) & rear_ids


def test_single_decay_allocation_never_identifies_interactions():
    flat = [Candidate(f"F{i}", ZONES[i % 4], 1.5) for i in range(8)]
    assert design_rank(flat) < FULL_RANK
    assert estimable_contrasts(flat) == []


def test_varied_decay_allocation_identifies_every_contrast():
    varied = [
        Candidate(f"V{i}", ZONES[i % 4], float(d))
        for i, d in enumerate(np.linspace(0.7, 2.25, 8))
    ]
    assert design_rank(varied) == FULL_RANK
    assert estimable_contrasts(varied) == list(CONTRASTS)


def test_full_budget_clears_contrasts_for_every_report_and_flags_extrapolation():
    reports = [1.0, 1.6, 2.4]  # 2.4 exceeds every candidate seat decay
    out = plan(
        make_candidates(per_zone=3), reports,
        stage0_budget=6, stage1_budget=6, minimum_zone_size=3,
    )
    for reported, dispatch in out.stage1.items():
        assert dispatch.clear_contrasts == list(CONTRASTS)
        assert dispatch.supported_zone_share == 1.0
        if reported <= 2.2:
            assert dispatch.interpolates_report
            assert dispatch.extrapolated == []
        else:
            assert not dispatch.interpolates_report
            assert dispatch.extrapolated == list(CONTRASTS)


def test_stage_one_dispatch_depends_on_report():
    out = plan(make_candidates(per_zone=3), POSSIBLE, 3, 3, minimum_zone_size=3)
    orders = {d: dispatch.points for d, dispatch in out.stage1.items()}
    # Contingent plans must be allowed to differ across possible decay times.
    assert any(orders[a] != orders[b] for a, b in zip(POSSIBLE, POSSIBLE[1:]))


def test_concurrent_crews_never_double_book_and_locked_points_hold():
    candidates = make_candidates()
    first = plan(candidates, POSSIBLE, 4, 4, minimum_zone_size=3)
    second = plan(candidates, POSSIBLE, 4, 4, minimum_zone_size=3, claimed=set(first.stage0))
    assert not set(first.stage0) & set(second.stage0)
    for dispatch in second.stage1.values():
        assert not set(first.stage0) & set(dispatch.points)


def test_rear_without_free_candidate_does_not_raise():
    candidates = make_candidates()
    rear_claimed = {c.point_id for c in candidates if c.zone == "rear"}
    out = plan(candidates, POSSIBLE, 3, 5, minimum_zone_size=3, claimed=rear_claimed)
    assert not out.rear_covered
    assert "concurrent crew" in out.notes[0]


def test_unique_coefficients_match_direct_least_squares_recovery():
    rng = np.random.default_rng(0)
    points = make_candidates(per_zone=2)
    x = _design(points)
    beta = rng.normal(size=FULL_RANK)
    fitted, *_ = np.linalg.lstsq(x, x @ beta, rcond=None)
    assert np.linalg.matrix_rank(x) == FULL_RANK
    assert np.allclose(fitted, beta)
    assert estimable_contrasts(points) == list(CONTRASTS)


def test_rank_is_invariant_to_decay_recentering():
    points = make_candidates(per_zone=2)
    centered = [
        Candidate(p.point_id, p.zone, p.local_decay - 1.37) for p in points
    ]
    assert design_rank(centered) == design_rank(points) == FULL_RANK


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"possible_decays": []}, "possible walk-through"),
        ({"stage0_budget": 0}, "Stage budgets"),
        ({"minimum_zone_size": 2}, "contract range"),
    ],
)
def test_invalid_arguments(kwargs, fragment):
    defaults = dict(
        candidates=make_candidates(),
        possible_decays=POSSIBLE,
        stage0_budget=3,
        stage1_budget=5,
        minimum_zone_size=4,
    )
    defaults.update(kwargs)
    with pytest.raises(ValueError, match=fragment):
        plan(**defaults)


def test_needs_two_zones_after_claims():
    candidates = make_candidates()
    non_front = {c.point_id for c in candidates if c.zone != "front"}
    with pytest.raises(ValueError, match="two distinct seat zones"):
        plan(candidates, POSSIBLE, 3, 3, claimed=non_front)
