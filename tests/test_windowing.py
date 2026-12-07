"""Spec section 5.5 tests plus the causality property."""
import random

import pytest

from compression.merging import Group, segment
from windowing.boundary_handler import ORIGINAL, SUPER, build_compressed_history as bch
from windowing.rolling_windows import effective_stats, window_for


def sig(history):
    return [(h.kind, h.start, h.end) for h in history]


def G(*ranges):
    return [Group(a, b) for a, b in ranges]


def test_1_example_c_fully_contained_is_supersnapshot():
    groups = G((0, 0), (1, 3), (4, 6), (7, 7), (8, 8), (9, 9), (10, 10))
    assert ("super", 4, 6) in sig(bch(groups, 1, 10))


def test_2_example_a_right_boundary_uses_individual_originals():
    h = bch(G((0, 2), (3, 5), (6, 7), (8, 10)), 0, 9)
    assert sig(h)[-2:] == [(ORIGINAL, 8, 8), (ORIGINAL, 9, 9)]
    assert all(x.reason == "right_boundary" for x in h[-2:])


def test_3_example_b_left_boundary_uses_individual_originals():
    h = bch(G((0, 2), (3, 5), (6, 8), (9, 9), (10, 10)), 1, 10)
    assert sig(h)[:2] == [(ORIGINAL, 1, 1), (ORIGINAL, 2, 2)]
    assert all(x.reason == "left_boundary" for x in h[:2])


def test_example_d_singleton_is_original():
    assert (ORIGINAL, 7, 7) in sig(bch(G((6, 6), (7, 7), (8, 8)), 6, 8))


def test_4_no_fragment_is_recompressed():
    # a size-3 group cut by either edge must yield only single-index originals
    for ws, we in [(1, 7), (0, 6), (2, 8), (3, 7)]:
        for h in bch(G((0, 2), (3, 5), (6, 8)), ws, we):
            if h.kind == ORIGINAL:
                assert h.start == h.end
            else:
                assert h.end - h.start + 1 == 3 and h.start >= ws and h.end <= we


def random_groups(T, rng, p=0.6):
    return segment([rng.random() < p for _ in range(T - 1)], T)


@pytest.mark.parametrize("W", [3, 6, 11])
def test_5_6_7_8_coverage_target_excluded_chronological(W):
    rng = random.Random(0)
    for _ in range(300):
        T = rng.randint(W + 2, 60)
        groups = random_groups(T, rng)
        nhs = W - 1
        for idx in range(nhs, T - 1):
            ws, we = window_for(idx, nhs)
            h = bch(groups, ws, we)
            covered = [t for x in h for t in range(x.start, x.end + 1)]
            assert covered == list(range(ws, we + 1))        # 5, 7 and 8: same interval as uncompressed
            assert idx + 1 not in covered                     # 6: target never included
            assert len(h) <= W


def test_10_dataset_specific_window_lengths():
    # W = num_hist_steps + 1: hist 5 gives 6 inputs, hist 10 gives 11
    assert window_for(10, 5) == (5, 10)
    assert window_for(10, 10) == (0, 10)
    singles = [Group(t, t) for t in range(20)]
    assert len(bch(singles, *window_for(12, 5))) == 6
    assert len(bch(singles, *window_for(12, 10))) == 11


def dependency_invariant(strict):
    """Representation of history ending at e must not change when pair decisions >= e change.
    Pair e is (S_e, S_e+1), which involves the target S_e+1."""
    rng = random.Random(1)
    T, nhs = 30, 5
    for _ in range(2000):
        bits = [rng.random() < 0.6 for _ in range(T - 1)]
        e = rng.randint(nhs, T - 2)
        alt = bits[:e] + [rng.random() < 0.6 for _ in range(T - 1 - e)]
        a = bch(segment(bits, T), e - nhs, e, strict_causal=strict)
        b = bch(segment(alt, T), e - nhs, e, strict_causal=strict)
        if sig(a) != sig(b):
            return False
    return True


def test_causal_history_is_independent_of_target_decisions():
    assert dependency_invariant(strict=True)


def test_literal_pseudocode_leaks_target_information():
    # documents why the closure rule exists; if this ever passes, the rule is unnecessary
    assert not dependency_invariant(strict=False)


def test_closure_rule_concrete_case():
    # (7,8) ended at e=8 only because (8,9) failed; that pair uses target S9, so originals are used
    h = bch(G((7, 8), (9, 9)), 7, 8)
    assert sig(h) == [(ORIGINAL, 7, 7), (ORIGINAL, 8, 8)] and h[0].reason == "unresolved_closure"
    # once S9 is in history the group's closure is known and the supersnapshot is usable
    assert sig(bch(G((7, 8), (9, 9)), 7, 9)) == [(SUPER, 7, 8), (ORIGINAL, 9, 9)]
    # a size-3 group is closed by the cap, so it survives at the window end
    assert sig(bch(G((6, 8), (9, 9)), 6, 8)) == [(SUPER, 6, 8)]


def test_effective_stats_counts_inputs():
    groups = G((0, 2), (3, 5), (6, 8), (9, 9), (10, 10))
    s = effective_stats(groups, [8], 8)
    assert s["mean_inputs_per_window"] == 3 and s["effective_compression_pct"] == pytest.approx(100 * (1 - 3 / 9))
