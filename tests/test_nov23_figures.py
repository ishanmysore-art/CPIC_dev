"""
experiments/nov23/figures.py on FABRICATED records (no real Nov 23 results exist yet).

Each builder below mirrors one script's ``make_record`` call (config / sessions / metrics nesting)
with only the fields its summarizer and figure read, written with ``cpic.results.write_record``
so the records pass the shared schema. Checks: every figure renders to PNG, its caption lands in
captions.md, an empty results tree skips every figure without failing, non-record JSON next to
records is ignored, and the figures use the summarizers' own decisions.
"""

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cpic.results import make_record, write_record

REPO = Path(__file__).resolve().parents[1]
NOV23 = REPO / "experiments" / "nov23"


def load_module(path, name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


figures = load_module(NOV23 / "figures.py", "nov23_figures")
ws1 = figures.load_script("ws1_baselines")
ws2 = figures.load_script("ws2_scaling")
ws3 = figures.load_script("ws3_alignment")
ws4 = figures.load_script("ws4_masking")
ws5 = figures.load_script("ws5_replication")
HAS_LOCKBOX = (NOV23 / "lockbox_eval.py").exists()
ROLES = json.loads((NOV23 / "session_roles.json").read_text())
RNG = np.random.default_rng(0)


def r2(v):
    return {"r2_mean": float(v)}


# --------------------------------------------------------------------------- WS1 (ws1_baselines.run_target)

def write_ws1(out, n_targets=12):
    targets = [t for t in ROLES["indy"]["dev"] if t != ws1.DEFAULT_SOURCE][:n_targets]
    base = {"cpic": 0.30, "cpc": 0.28, "dca": 0.25, "cebra": 0.20, "pca": 0.22, "fa": 0.24, "raw": 0.26}
    for i, t in enumerate(targets):
        for arm in ws1.ARMS:
            for seed in ws1.SEEDS:
                zs = base[arm] + 0.02 * np.sin(i) + 0.01 * RNG.normal()
                variants = {"zero_shot": {"frozen_source_decoder": {"velocity": r2(zs),
                                                                    "position_restandardized": r2(zs - 0.1)},
                                          "refit_probe": {"velocity": r2(0.5)}}}
                if arm != "raw":
                    variants["refined"] = {"frozen_source_decoder": {"velocity": r2(zs + 0.05),
                                                                     "position_restandardized": r2(zs - 0.05)},
                                           "refit_probe": {"velocity": r2(0.5)}}
                rec = make_record(ws1.EXPERIMENT, ws1.run_id(ws1.DEFAULT_SOURCE, t, arm, seed),
                                  {"arm": arm, "seed": seed}, {"variants": variants, "primary_readout": "velocity"},
                                  sessions={"source": [ws1.DEFAULT_SOURCE], "target": [t]})
                write_record(rec, out)


# --------------------------------------------------------------------------- WS2 (ws2_scaling.run_one)

def ws2_target(zs, gain, k_index):
    fd = lambda x: {"frozen_pooled_decoder": {"velocity": r2(x), "position_restandardized": r2(x - 0.1)},  # noqa: E731
                    "bound_pooled_critic_test": 1.0 + x}
    few = {}
    for m in ws2.FEWSHOT_MINUTES:
        key = "full" if m == "full" else f"{float(m):g}min"
        scale = 1.0 if m == "full" else min(1.0, float(m) / 5)
        few[key] = {"n_labeled_bins": 24000 if m == "full" else int(float(m) * 1200), "available": True,
                    "cpic_frozen": {"velocity": r2(zs + 0.2 * scale)},
                    "raw_electrodes": {"velocity": r2(-0.3 + 0.8 * scale)},
                    "pca": {"velocity": r2(-0.1 + 0.6 * scale)}}
    t = {"zero_shot": fd(zs), "few_shot": few, "n_silent_electrodes_train": 3}
    for arm in ws2.REFINE_ARMS:
        t[arm] = fd(zs + (gain if arm == "refine_pretrained" else 0.01))
    return t


def write_ws2(out, split, experiment=ws2.EXPERIMENT):
    ks = [ws2.k_label(k) for k in split["k_values"]]
    sessions = split["evaluation"]

    def record(k, subset, seed, variant, match=None):
        ki = ks.index(k)
        targets = {s: ws2_target(0.15 + 0.03 * ki + 0.02 * si + 0.01 * RNG.normal(), 0.1 / (1 + ki), ki)
                   for si, s in enumerate(sessions)}
        if variant == "step_matched":
            targets = {s: ws2_target(t["zero_shot"]["frozen_pooled_decoder"]["velocity"]["r2_mean"] - 0.05, 0.02, ki)
                       for s, t in targets.items()}
        config = {"k": k, "k_numeric": ws2.k_numeric(k, split), "subset": subset, "seed": seed,
                  "variant": variant, "match_subset": match}
        metrics = {"training": {"final_train_I_predictive": 2.0 + (0.3 if variant == "mixed" else 0.0),
                                "total_steps": 100},
                   "session_identity_bounds": {"mixed_minus_single": 0.4 if variant == "mixed" else 0.1},
                   "targets": targets, "primary_readout": "velocity", "excluded_sessions": {}}
        sources = ws2.source_names(split, k, subset)
        return make_record(experiment, ws2.run_id(k, subset, seed, variant, match), config, metrics,
                           sessions={"source": sources, "target": list(targets)})

    for k in ks:
        for subset in range(len(split["subsets"][k])):
            for seed in ws2.SEEDS:
                write_record(record(k, subset, seed, "standard"), out)
    for seed in ws2.SEEDS:
        write_record(record("all", 0, seed, "mixed"), out)
        for match in range(len(split["subsets"]["1"])):
            write_record(record("all", 0, seed, "step_matched", match), out)


def write_lockbox(out, split):
    box = ROLES["indy"]["lockbox"]
    for seed in ws2.SEEDS:
        targets = {s: ws2_target(0.25 + 0.02 * i + 0.01 * RNG.normal(), 0.03, 5) for i, s in enumerate(box)}
        rec = make_record("ws2_lockbox", f"lockbox_{ws2.run_id('all', 0, seed)}",
                          {"k": "all", "subset": 0, "seed": seed, "variant": "standard"},
                          {"targets": targets, "excluded_sessions": {}, "primary_readout": "velocity"},
                          sessions={"source": split["source_pool"], "target": list(targets)})
        write_record(rec, out)
    # lockbox_eval.summarize writes its summary next to the records: it must be ignored.
    (Path(out) / "ws2_lockbox" / "lockbox_summary.json").write_text(json.dumps({"lockbox": {}}))


# --------------------------------------------------------------------------- WS3 (ws3_alignment.run_alignment, basin_radius.run_side180)

def ws3_stage(direct):
    return {"frozen_decoder": {"velocity": r2(0.2), "position": r2(0.3)},
            "bound_pretrained_critic_test": 1.5, "bound_random_critic_test": 0.2,
            "agreement": {"direct_r2": float(direct), "procrustes_r2": 0.9, "cka": 0.9},
            "direct_r2_point_reflected": -1.0,
            "vs_oracle": {"within": False, "det_match": True, "mean_angle_deg": 40.0, "max_angle_deg": 80.0}}


def write_ws3(out):
    for overlap, partitions in ((0.0, (0, 1, 2)), (0.5, (0, 1, 2)), (1.0, (0,))):
        for p in partitions:
            for seed in (0, 1, 2):
                arms = {}
                for critic in ws3.CRITICS:
                    for M in ws3.MS:
                        good = critic == "pretrained"
                        v = (0.3 + 0.6 * np.log2(M) / 7 if good else -0.2) + 0.02 * RNG.normal() - 0.2 * (1 - overlap)
                        stages = {"start": ws3_stage(v - 0.4), "rotation": ws3_stage(v), "gain": ws3_stage(v + 0.01)}
                        arms[f"{critic}_M{M}"] = {"stages": stages, "critic": critic, "M": M}
                        if M >= 8:
                            stages = {"start": ws3_stage(v), "rotation": ws3_stage(v + 0.1), "gain": ws3_stage(v + 0.1)}
                            arms[f"{critic}_M{M}_top4"] = {"stages": stages, "critic": critic, "M": M}
                rec = make_record(ws3.EXPERIMENT, f"pseudo_ov{overlap:g}_p{p}_s{seed}",
                                  {"setting": "pseudo", "overlap": overlap, "partition_seed": p, "seed": seed},
                                  {"arms": arms, "candidates": {}})
                write_record(rec, out)
    from basin_radius import SIDE_STARTS
    for seed in (0, 1, 2):
        rows = []
        for label, kind, angle in SIDE_STARTS:
            for init in range(10):
                for critic in ("pretrained", "random"):
                    ok = critic == "pretrained" and (angle is None and init % 3 or angle is not None and angle < 160)
                    rows.append({"start": label, "kind": kind, "angle_deg": angle, "init": init, "critic": critic,
                                 "direct_r2_vs_identity": 0.97 if ok else 0.2, "negated_r2": -1.0,
                                 "final_max_angle_deg": 5.0 if ok else 170.0,
                                 "initial_det": -1.0 if (label == "haar" and init % 3 == 0) or label == "reflection" else 1.0})
        write_record(make_record(ws3.BASIN_EXPERIMENT, f"basin180_s{seed}", {"seed": seed},
                                 {"latent_level": rows}), out)


# --------------------------------------------------------------------------- WS4 (ws4_masking.run)

def ws4_entry(kind, level, rep, value):
    return {"kind": kind, "level": float(level), "rep": rep,
            "frozen": {"velocity": r2(value), "position_restandardized": r2(value - 0.1)},
            "frozen_lag0": {"velocity": r2(value + 0.2), "position_restandardized": r2(value)},
            "refit": {"velocity": r2(value + 0.05), "position_restandardized": r2(value)},
            "bound": 2.0 - level, "latent": {"rms_displacement": level}}


def write_ws4(out):
    sessions = {"perich": [f"sub-C_ses-CO-201310{d:02d}" for d in range(1, 13)],
                "indy": ROLES["indy"]["dev"][:4], "loco": ROLES["loco"]["replication"][:3]}
    slope = {"none": 0.5, "iid": 0.25, "grouped": 0.3, "iid_p25": 0.3}
    for dataset, names in sessions.items():
        for name in names:
            for seed in ws4.SEEDS:
                for arm in ws4.ARMS:
                    if arm == "subset":
                        metrics = {"subset": [{"kind": "subset", "level": lv, "rep": 0,
                                               "frozen": {"velocity": r2(0.3 - 0.1 * lv)},
                                               "frozen_lag0": {"velocity": r2(0.5)},
                                               "refit": {"velocity": r2(0.3)}, "bound": 2.0}
                                              for lv in ws4.SUBSET_LEVELS]}
                    else:
                        evals = [ws4_entry("clean", 0.0, 0, 0.3)]
                        for kind in ws4.MASK_KINDS:
                            for lv in ws4.LEVELS:
                                evals += [ws4_entry(kind, lv, r, 0.3 - slope[arm] * lv + 0.01 * RNG.normal())
                                          for r in range(ws4.N_MASKS)]
                        for lv in ws4.CURVE_LEVELS:
                            evals += [ws4_entry("iid", lv, r, 0.3 - slope[arm] * lv) for r in range(ws4.N_MASKS)]
                        metrics = {"evaluations": evals, "train": {}}
                    metrics["primary"] = ws4.PRIMARY
                    write_record(make_record(ws4.EXPERIMENT, ws4.run_id(name, arm, seed),
                                             {"arm": arm, "seed": seed, "dataset": dataset}, metrics,
                                             sessions={"session": [name]}), out)
    # ws4_masking.select writes selection.json into the records folder: it must be ignored.
    (Path(out) / ws4.EXPERIMENT / "selection.json").write_text(json.dumps({"included": {}}))


# --------------------------------------------------------------------------- WS5 (ws5_replication.run_transfer -> run_pair)

GATE3_ARMS = ("zero_shot_target_norm", "refine_pretrained", "refine_random", "refine_fresh",
              "refine_pretrained_shuffled", "target_specific_cpic")


def ws5_run(source, target, seed, k, gate_ok=True):
    arms = {}
    for arm in GATE3_ARMS:
        zs = 0.35 - 0.008 * k + 0.005 * seed
        value = {"refine_pretrained": zs + (0.05 if gate_ok or k else -0.06),   # below every control
                 "zero_shot_target_norm": zs}.get(arm, zs - 0.03)
        arms[arm] = {"frozen_source_decoder": {"velocity": r2(value), "position_restandardized": r2(value - 0.05)},
                     "refit_probe": {"velocity": r2(0.55), "position_restandardized": r2(0.6)},
                     "bound_source_critic_test_mean_latent": 2.0 - 0.03 * k + 0.01 * seed}
    return {"seed": seed, "arms": arms, "source_dropout": 0.0, "source_session": source, "target_session": target,
            "n_electrodes": {"source_kept": 90, "silent_in_target_train": k % 4},
            "behavior_conventions": {"target": {"duration_s": 1800.0}, "source": {"duration_s": 3300.0}},
            "splits": {}, "timings": {}}


def write_ws5(out):
    d = ws5.design()
    rates = Path(out) / ws5.RATES_SUBDIR
    rates.mkdir(parents=True, exist_ok=True)
    chans = [f"M1 {i + 1:03d}" for i in range(6)]
    for key, experiment in (("predictor", "ws5_predictor"), ("loco", "ws5_loco")):
        source = d[key]["source"]
        names = [source, *d[key]["targets"]]
        for k, name in enumerate(names):
            (rates / f"electrode_rates_{name}.json").write_text(json.dumps(
                {"chan_names": chans, "train_rate_hz": [1.0, 2.0, 3.0, 4.0, 5.0 + (k % 5), 0.6 + 0.1 * k]}))
        for k, target in enumerate(d[key]["targets"]):
            for seed in ws5.SEEDS:
                run = ws5_run(source, target, seed, k, gate_ok=key == "predictor")
                write_record(make_record(experiment, ws5.run_id(source, target, seed), {"source": source}, run,
                                         sessions={"source": [source], "target": [target]}), out)


# --------------------------------------------------------------------------- WS6 (ws6_benchmark.main)

def write_ws6(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for impl, train, tf32 in (("legacy", 60.0, False), ("ws6", 30.0, False), ("ws6-gpu-noise", 24.0, False),
                              ("ws6", 20.0, True)):
        phases = {"data": {"seconds": 5.0}, "dca": {"seconds": 25.0},
                  "train": {"seconds": train, "per_epoch_seconds": [train / 10] * 10, "peak_gpu_mb": 900.0},
                  "eval": {"seconds": 8.0}}
        row = {"impl": impl, "tf32": tf32, "device": "cuda", "seed": 0, "skip_dca": False,
               "exact_vs_legacy": impl in ("legacy", "ws6") and not tf32, "gpu": "A100", "phases": phases,
               "I_pred": 2.18142, "I_compress": 0.1, "r2": [0.31, 0.32, 0.27]}
        (folder / f"pipeline_{impl}{'_tf32' if tf32 else ''}_cuda_seed0.json").write_text(json.dumps(row))
    (folder / "critic_cuda.json").write_text(json.dumps({
        "kind": "critic_microbench", "device": "cuda", "tf32": False, "gpu": "A100",
        "results": {"concat": {"ms_per_fwd_bwd": 12.0}, "factorized": {"ms_per_fwd_bwd": 3.0},
                    "max_abs_score_diff": 2e-6, "speedup": 4.0}}))


# --------------------------------------------------------------------------- tests

class Nov23FiguresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="nov23_figures_"))
        cls.results, cls.ws6 = cls.tmp / "nov23", cls.tmp / "ws6"
        cls.split = ws2.load_split()
        write_ws1(cls.results)
        write_ws2(cls.results, cls.split)
        write_lockbox(cls.results, cls.split)
        write_ws3(cls.results)
        write_ws4(cls.results)
        write_ws5(cls.results)
        write_ws6(cls.ws6)
        cls.figs = figures.Figures(cls.results, ws6=cls.ws6, out=cls.tmp / "figures", formats=("png",), n_perm=500)
        cls.figs.build([n for _, n, _, _ in figures.FIGURES])
        cls.captions = cls.figs.write_captions().read_text()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def expected(self):
        return [n for _, n, _, _ in figures.FIGURES if n != "figH_lockbox" or HAS_LOCKBOX]

    def test_every_figure_renders_to_png(self):
        failed = {n: why for n, why in self.figs.skipped.items() if n in self.expected()}
        self.assertEqual(failed, {}, "figures skipped or failed on fabricated records")
        for name in self.expected():
            png = self.figs.out / f"{name}.png"
            self.assertTrue(png.exists(), name)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", name)
            self.assertGreater(png.stat().st_size, 20_000, f"{name} looks empty")

    def test_every_caption_is_written(self):
        for name in self.expected():
            self.assertIn(f"## {name}:", self.captions)
        for section in self.captions.split("\n## ")[1:]:
            body = section.split("\n", 1)[1]
            self.assertGreater(len(body), 300, section[:40])
            self.assertRegex(body, r"(?i)(SEM|SD|no error bars|proportion|median)", section[:40])

    def test_figures_use_the_scripts_own_decisions(self):
        records = figures.load_experiment(self.results, ws2.EXPERIMENT)
        own = ws2.summarize_records(records, self.split, n_perm=500)
        drawn = self.figs.decisions["figB_ws2_scaling"]
        self.assertEqual(drawn["primary"]["verdict"], own["primary"]["verdict"])
        self.assertEqual(drawn["primary"]["n_positive"], own["primary"]["n_positive"])
        ws1_summary = ws1.summarize_records(figures.load_experiment(self.results, ws1.EXPERIMENT))
        self.assertEqual(self.figs.decisions["figA_ws1_baselines"]["comparisons"], ws1_summary["comparisons"])
        self.assertEqual(self.figs.decisions["figD_ws3_alignment"]["gate_b_primary"],
                         ws3.gate_b(figures.load_experiment(self.results, ws3.EXPERIMENT)))
        self.assertTrue(self.figs.decisions["figF2_ws5_loco_gate3"]["gate3"]["velocity"]["core_pass"] is False)

    def test_non_record_json_is_skipped(self):
        names = {r["run_id"] for r in figures.load_experiment(self.results, ws4.EXPERIMENT)}
        self.assertNotIn("selection", names)
        self.assertTrue((self.results / ws4.EXPERIMENT / "selection.json").exists())

    def test_empty_results_skip_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            figs = figures.Figures(Path(tmp) / "nov23", ws6=Path(tmp) / "ws6", out=Path(tmp) / "out",
                                   formats=("png",), n_perm=100)
            figs.build([n for _, n, _, _ in figures.FIGURES])
            figs.write_captions()
            self.assertEqual(figs.rendered, [])
            self.assertFalse(any(why.startswith("FAILED") for why in figs.skipped.values()), figs.skipped)
            self.assertEqual(list(Path(tmp, "out").glob("*.png")), [])

    def test_cli_single_figure_merges_captions(self):
        out = self.tmp / "cli_out"
        shutil.copytree(self.figs.out, out)
        figs = figures.main(["G", "--results", str(self.results), "--ws6", str(self.ws6), "--out", str(out),
                             "--png-only"])
        self.assertEqual(figs.rendered, ["figG_ws6_speedup"])
        text = (out / "captions.md").read_text()
        for name in self.expected():   # the other sections survive a single-figure run
            self.assertIn(f"## {name}:", text)
        self.assertEqual(text.count("## figG_ws6_speedup:"), 1)

    def test_select_by_letter_and_name(self):
        self.assertEqual(figures.select(["D"]), ["figD_ws3_alignment", "figD2_ws3_side180"])
        self.assertEqual(figures.select(["figE_ws4_masking", "e"]), ["figE_ws4_masking"])
        with self.assertRaises(SystemExit):
            figures.select(["Z"])


if __name__ == "__main__":
    unittest.main()
