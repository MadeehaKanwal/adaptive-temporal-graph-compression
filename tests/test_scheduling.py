"""Runner job grid (Q75 pipeline), resumability and GPU placement."""
import inspect
import json

import pytest

import run_experiments as rx
from compression.q75_inputs import B_DATASETS, SIMS, Q75Inputs, datasets_for, width_for
from data.dataset_registry import LINKPRED_DATASETS, VARIANTS


def names(jobs):
    return {j["name"] for j in jobs if j}


def argv_of(j):
    a = j["argv"]
    return {a[i][2:]: a[i + 1] for i in range(0, len(a), 2)}


@pytest.mark.parametrize("recon", ["C", "D"])
def test_c_and_d_cover_all_five_datasets_six_configs_both_models(recon, tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    jobs = rx.compressed_jobs(recon, datasets_for(recon))
    assert len(jobs) == len(LINKPRED_DATASETS) * len(SIMS) * len(VARIANTS) * len(rx.SEEDS) == 60
    got = {(a["dataset"], a["recon"], a["sim"], a["variant"]) for a in map(argv_of, jobs)}
    assert got == {(d, recon, s, v) for d in LINKPRED_DATASETS for s in SIMS for v in VARIANTS}


def test_method_b_only_on_sbm50_and_as733(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    assert datasets_for("B") == ["sbm50", "autonomous_syst"] == list(B_DATASETS)
    assert {argv_of(j)["dataset"] for j in rx.compressed_jobs("B", datasets_for("B"))} == set(B_DATASETS)
    for d in ("bitcoinotc", "bitcoinalpha", "uc_irv_mess"):
        with pytest.raises(ValueError, match="not run on"):
            rx.compressed_jobs("B", [d])
        with pytest.raises(ValueError, match="not run on"):
            Q75Inputs.groups(object.__new__(Q75Inputs), d, "mult_mean", "B", None, [])
    with pytest.raises(ValueError):
        datasets_for("A")            # no unfiltered-majority arm


def test_one_seed_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    assert rx.SEEDS == [1234]
    jobs = rx.baseline_jobs(LINKPRED_DATASETS) + rx.compressed_jobs("C", LINKPRED_DATASETS)
    assert {argv_of(j)["seed"] for j in jobs} == {"1234"}


def test_baseline_jobs_are_uncompressed(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    jobs = rx.baseline_jobs(LINKPRED_DATASETS)
    assert len(jobs) == 10 and {argv_of(j)["recon"] for j in jobs} == {rx.UNCOMPRESSED}


def test_result_paths_are_distinct_and_in_a_fresh_subtree(tmp_path):
    paths = {rx.job_path("val", d, r, s, v, 1234, tmp_path) for d in LINKPRED_DATASETS for r in ("C", "D")
             for s in SIMS for v in VARIANTS}
    paths |= {rx.job_path("val", d, rx.UNCOMPRESSED, "-", v, 1234, tmp_path) for d in LINKPRED_DATASETS for v in VARIANTS}
    assert len(paths) == 130
    assert all(p.is_relative_to(tmp_path / rx.RUNS / "results" / "val") for p in paths)
    assert rx.job_path("val", "sbm50", "C", "mult_mean", "egcn_o", 1234, tmp_path) != \
        rx.job_path("val", "sbm50", "D", "mult_mean", "egcn_o", 1234, tmp_path)


def test_finished_job_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    p = rx.job_path("val", "sbm50", "C", "add_b32", "egcn_h", 1234)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"val_map": 0.5}))
    assert rx.job("sbm50", "C", "add_b32", "egcn_h", 1234) is None
    assert rx.job("sbm50", "D", "add_b32", "egcn_h", 1234) is not None
    assert len([j for j in rx.compressed_jobs("C", ["sbm50"]) if j]) == len(SIMS) * len(VARIANTS) - 1


def test_unresolved_width_blocks_the_stage():
    w = {"x": {"CD_width": 10, "CD_heldout_fits": False, "B_width": 5, "B_fits": True}}
    with pytest.raises(ValueError, match="decision needed"):
        width_for(w, "x", "C")
    with pytest.raises(ValueError):
        width_for({"bitcoinotc": {"CD_width": 145, "CD_heldout_fits": True}}, "bitcoinotc", "B")


def test_validation_stage_never_computes_test():
    src = inspect.getsource(rx.cmd_one)
    assert "evaluate_test=False" in src and "evaluate_test=True" not in src
    for fn in (rx.cmd_baseline, rx.cmd_compressed, rx.job, rx.baseline_jobs, rx.compressed_jobs):
        s = inspect.getsource(fn)
        for word in ("test_map", "test_mrr", "evaluate_checkpoint"):
            assert word not in s, f"{fn.__name__} mentions {word}"


def test_no_threshold_tuning_left():
    for name in ("cmd_tune", "select_thresholds", "cmd_matched", "cmd_final", "cmd_posthoc", "TUNE_SEEDS"):
        assert not hasattr(rx, name), name


def test_pick_gpu_respects_other_users_and_reservations():
    state = {0: (46.0, 8.0), 1: (46.0, 0.0)}
    assert rx.pick_gpu(16, state, {}, {}) == 1
    assert rx.pick_gpu(16, state, {1: 32}, {}) == 0
    assert rx.pick_gpu(16, state, {0: 30, 1: 32}, {}) is None


def test_pick_gpu_caps_process_count():
    assert rx.pick_gpu(1, {0: (46.0, 0.0)}, {}, {0: rx.MAX_PER_GPU}) is None


def test_every_dataset_has_a_memory_budget():
    assert {(d, v) for d in rx.DATASETS for v in rx.VARIANTS} <= set(rx.NEED_GB)


def test_oom_detection(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("torch.OutOfMemoryError: CUDA out of memory")
    assert rx.is_oom(p)
    p.write_text("ValueError: nope")
    assert not rx.is_oom(p)


def test_seed_and_config_subsets_for_extra_seed_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    jobs = rx.compressed_jobs("D", list(LINKPRED_DATASETS), sims=["soft_mean", "mult_b32"], seeds=[1235, 1236])
    got = {(a["dataset"], a["sim"], a["variant"], a["seed"]) for a in map(argv_of, jobs)}
    assert got == {(d, s, v, str(k)) for d in LINKPRED_DATASETS for s in ("soft_mean", "mult_b32")
                   for v in VARIANTS for k in (1235, 1236)}
    assert len(rx.baseline_jobs(LINKPRED_DATASETS, seeds=[1235, 1236])) == 20
    with pytest.raises(ValueError, match="unknown similarity"):
        rx.compressed_jobs("C", ["sbm50"], sims=["mult_max"])
    # defaults unchanged: one seed, all six configurations
    assert {argv_of(j)["seed"] for j in rx.compressed_jobs("C", ["sbm50"])} == {"1234"}
    assert len(rx.compressed_jobs("C", ["sbm50"])) == len(SIMS) * len(VARIANTS)


def test_new_seed_never_targets_a_seed_1234_file(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "OUT", tmp_path)
    p = rx.job_path("val", "sbm50", "C", "mult_b32", "egcn_o", 1234)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"val_map": 0.5}))
    assert rx.job("sbm50", "C", "mult_b32", "egcn_o", 1234) is None
    j = rx.job("sbm50", "C", "mult_b32", "egcn_o", 1235)
    assert j is not None and argv_of(j)["seed"] == "1235"
    assert rx.job_path("val", "sbm50", "C", "mult_b32", "egcn_o", 1235) != p
    assert rx.checkpoint_path("sbm50", "C", "mult_b32", "egcn_o", 1235) != \
        rx.checkpoint_path("sbm50", "C", "mult_b32", "egcn_o", 1234)
