"""Rolling windows following link_pred_tasker.get_sample indexing.

For sample idx the inputs are range(idx - num_hist_steps, idx + 1), W = num_hist_steps + 1 graphs,
and the target is the original snapshot idx + 1.
"""
from typing import Dict, Iterable, Sequence

from compression.merging import Group, K_MAX
from windowing.boundary_handler import ORIGINAL, SUPER, HistoryItem, build_compressed_history, validate_history

EVAL_UNCOMPRESSED = "eval_uncompressed"


def window_for(idx: int, num_hist_steps: int):
    return idx - num_hist_steps, idx


def uncompressed_history(window_start: int, window_end: int):
    """Every original snapshot of the window, in order. Used for all validation and test windows."""
    history = [HistoryItem(ORIGINAL, t, t, EVAL_UNCOMPRESSED) for t in range(window_start, window_end + 1)]
    validate_history(history, window_start, window_end)
    return history


def build_split_histories(groups: Sequence[Group], splits, num_hist_steps: int, k_max: int = K_MAX):
    """{idx: history}. ONLY training windows are compressed; validation and test windows always get
    the original snapshots (as in the old Version 2 protocol), so evaluation is on real data."""
    histories = {idx: build_compressed_history(groups, *window_for(idx, num_hist_steps), k_max=k_max)
                 for idx in splits.train}
    for sp in (splits.dev, splits.test):
        for idx in sp:
            histories[idx] = uncompressed_history(*window_for(idx, num_hist_steps))
    assert_eval_uncompressed(histories, splits)
    return histories


def assert_eval_uncompressed(histories, splits) -> None:
    for idx in list(splits.dev) + list(splits.test):
        bad = [h for h in histories[idx] if h.kind != ORIGINAL]
        if bad:
            raise AssertionError(f"val/test window {idx} must never be compressed: {bad}")


def effective_stats(groups: Sequence[Group], indices: Iterable[int], num_hist_steps: int,
                    k_max: int = K_MAX) -> Dict[str, float]:
    """What the model actually receives across rolling windows, as opposed to the offline ratio."""
    inputs = fallback = supers = n = 0
    reasons: Dict[str, int] = {}
    for idx in indices:
        history = build_compressed_history(groups, *window_for(idx, num_hist_steps), k_max=k_max)
        n += 1
        inputs += len(history)
        supers += sum(h.kind == SUPER for h in history)
        for h in history:
            if h.kind == ORIGINAL and h.reason != "singleton":
                fallback += 1
                reasons[h.reason] = reasons.get(h.reason, 0) + 1
    W = num_hist_steps + 1
    return {
        "windows": n,
        "window_length_W": W,
        "mean_inputs_per_window": inputs / n if n else float("nan"),
        "effective_compression_pct": 100.0 * (1 - inputs / (n * W)) if n else 0.0,
        "mean_fallback_snapshots_per_window": fallback / n if n else 0.0,
        "mean_supersnapshots_per_window": supers / n if n else 0.0,
        "fallback_by_reason": reasons,
    }
