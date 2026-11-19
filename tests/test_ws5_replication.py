"""WS5 driver: session design, exact run_pair reuse, mechanism readouts, summaries, NERSC commands."""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from cpic import results
from cpic.exp_utils import registry
from cpic.exp_utils.registry import LockboxError
from cpic.multisession import BENCHMARK

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments" / "cross_session"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ws5 = load_module(REPO / "experiments" / "nov23" / "ws5_replication.py", "ws5_replication")
pack_runs = load_module(REPO / "scripts" / "nersc" / "pack_runs.py", "pack_runs")
infra = load_module(REPO / "tests" / "test_nov23_infra.py", "test_nov23_infra")

TINY = dict(BENCHMARK, ydim=2, T=2, hidden_dim=8, batch_size=64, epochs=1)
ROLES = json.loads(registry.ROLES_PATH.read_text())


def fake_electrode_session(seed, n_bins=1600, n_channels=6):
    """Same generator as tests/test_transfer_sessions.py (one electrode silent when seed == 1)."""
    rng = np.random.default_rng(seed)
    latent = np.cumsum(rng.normal(size=(n_bins, 2)), axis=0) * 0.05
    rates = rng.uniform(0.05, 0.5, size=n_channels) * np.exp(0.3 * np.tanh(latent @ rng.normal(size=(2, n_channels))))
    counts = rng.poisson(rates)
    counts[:, -1] = 0 if seed == 1 else counts[:, -1]
    return {"counts": counts, "channel": np.arange(n_channels), "unit": -np.ones(n_channels, dtype=int),
            "chan_names": [f"M1 {i + 1:03d}" for i in range(n_channels)],
            "cursor_pos": 10 * latent + 5 * seed, "duration_s": n_bins * 0.05}


def fake_loader(name):
    registry.lockbox_guard(name)
    return fake_electrode_session(int(name.split("_")[2]) % 7)


_BASE = {}


def base_run():
    """One real tiny run_pair output, computed once and cloned into synthetic records."""
    if "run" not in _BASE:
        _BASE["run"] = json.loads(json.dumps(results.to_jsonable(
            ws5.ts.run_pair(fake_electrode_session(0), fake_electrode_session(1), "cpu", 0, TINY, use_dca=False))))
    return _BASE["run"]


def set_frozen(run, arm, metric, value):
    run["arms"][arm]["frozen_source_decoder"][metric]["r2_mean"] = value


def synthetic_runs(source, targets, seeds=(0, 1, 2), gate_ok=True):
    runs = []
    for k, target in enumerate(targets):
        for s in seeds:
            run = copy.deepcopy(base_run())
            run.update({"source_session": source, "target_session": target, "seed": s})
            run["arms"]["zero_shot_target_norm"]["bound_source_critic_test_mean_latent"] = 2.0 - 0.1 * k
            run["behavior_conventions"]["target"]["cursor_train_mean"] = [-37.0 if k == 1 else 0.0, 0.0]
            run["behavior_conventions"]["source"]["cursor_train_mean"] = [0.0, 0.0]
            for metric in ("velocity", "position_restandardized"):
                zs = 0.3 - 0.01 * k + 0.001 * s
                set_frozen(run, "zero_shot_target_norm", metric, zs)
                set_frozen(run, "refine_pretrained", metric, zs + (0.05 if gate_ok or k else -0.03))
                for control in ("refine_random", "refine_fresh", "refine_pretrained_shuffled"):
                    set_frozen(run, control, metric, zs - 0.02)
            runs.append(run)
    return runs


def write_runs(out, experiment, runs):
    for run in runs:
        rec = results.make_record(experiment, ws5.run_id(run["source_session"], run["target_session"], run["seed"]),
                                  {}, run)
        results.write_record(rec, out)


def write_rates(rates_dir, names, n=6):
    Path(rates_dir).mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(names):
        Path(rates_dir, f"electrode_rates_{name}.json").write_text(json.dumps(
            {"chan_names": [f"M1 {i + 1:03d}" for i in range(n)],
             "train_rate_hz": [1.0, 2.0, 3.0, 4.0, 5.0 + k % 5, 0.1]}))


class DesignTests(unittest.TestCase):
    def test_sessions_follow_roles_and_skip_lockbox(self):
        d = ws5.design()
        lockbox = set(ROLES["indy"]["lockbox"])
        self.assertEqual(d["predictor"]["source"], "indy_20160627_01")
        self.assertEqual(len(d["predictor"]["targets"]), 27)
        self.assertNotIn("indy_20160627_01", d["predictor"]["targets"])
        self.assertFalse(lockbox & set(ws5.all_sessions(d)))
        self.assertTrue(set(ROLES["indy"]["nov9_targets"]) <= set(d["predictor"]["targets"]))
        self.assertEqual(d["loco"]["source"], "loco_20170210_03", "earliest Loco session by date")
        self.assertEqual(len(d["loco"]["targets"]), 9)
        self.assertEqual(len(ws5.all_sessions(d)), 38)

    def test_lockbox_refused_before_file_access(self):
        with self.assertRaises(LockboxError):
            ws5.load_electrode_session(ROLES["indy"]["lockbox"][0])

    def test_pairs_must_share_an_array(self):
        with self.assertRaises(ValueError):
            ws5.check_pair("indy_20160627_01", "loco_20170213_02")
        with self.assertRaises(ValueError):
            ws5.check_pair("loco_20170213_02", "loco_20170213_02")
        self.assertEqual(ws5.experiment_for("loco_20170210_03"), "ws5_loco")
        self.assertEqual(ws5.experiment_for("indy_20160627_01"), "ws5_predictor")

    def test_loader_is_the_nov9_loader(self):
        """Registry path + lockbox guard, but load_sabes_session(electrode, M1, 50 ms) as on Nov 9."""
        with tempfile.TemporaryDirectory() as tmp:
            infra.write_fake_sabes(Path(tmp, "loco_20990101_01.mat"), rates=[5.0, 2.0, 0.0, 8.0])
            with mock.patch.dict(os.environ, {"CPIC_SABES_DIR": tmp}):
                s = ws5.load_electrode_session("loco_20990101_01")
                direct = registry.load_sabes_session(str(Path(tmp, "loco_20990101_01.mat")), bin_width_s=0.05,
                                                     representation="electrode")
        np.testing.assert_array_equal(s["counts"], direct["counts"])
        self.assertEqual([s["chan_names"][c] for c in s["channel"]], ["M1 001", "M1 002", "M1 003", "M1 004"])


class TransferTableTests(unittest.TestCase):
    def test_table_filters_and_metric(self):
        runs = (synthetic_runs("indy_20160627_01", ["indy_20160624_03", "indy_20160630_01"])
                + synthetic_runs("loco_20170210_03", ["loco_20170213_02"]))
        with self.assertRaises(ValueError):  # a target reached from two sources must be disambiguated
            ws5.ts.cross_session_table(runs + synthetic_runs("indy_20160622_01", ["indy_20160624_03"]))
        rows = ws5.ts.cross_session_table(runs, source="indy_20160627_01")
        self.assertEqual([r["target"] for r in rows], ["indy_20160624_03", "indy_20160630_01"])
        rows = ws5.ts.cross_session_table(runs, source="indy_20160627_01", targets=["indy_20160630_01"])
        self.assertEqual(len(rows), 1)
        runs[0]["arms"]["zero_shot_target_norm"]["frozen_source_decoder"]["velocity"]["r2_mean"] = 9.0
        vel = ws5.ts.cross_session_table(runs, metric="velocity", source="indy_20160627_01")
        pos = ws5.ts.cross_session_table(runs, source="indy_20160627_01")
        self.assertGreater(vel[0]["zero_shot_r2"], 2.0)
        self.assertLess(pos[0]["zero_shot_r2"], 1.0)
        loco = ws5.ts.cross_session_table(runs, source="loco_20170210_03")
        self.assertEqual(loco[0]["days_apart"], 3)

    def test_gate3_reading(self):
        targets = ["loco_20170213_02", "loco_20170214_02", "loco_20170215_02"]
        good = ws5.gate3_reading(synthetic_runs("loco_20170210_03", targets), targets, "velocity")
        self.assertTrue(good["core_pass"] and good["ws5_pass"])
        self.assertEqual(good["controls"]["refine_random"]["n_positive"], 3)
        bad = ws5.gate3_reading(synthetic_runs("loco_20170210_03", targets, gate_ok=False), targets, "velocity")
        self.assertFalse(bad["core_pass"] or bad["ws5_pass"])
        self.assertEqual(bad["controls"]["refine_fresh"]["n_positive"], 2)
        runs = synthetic_runs("loco_20170210_03", targets)
        for r in runs:  # only the zero-shot control fails -> core passes, WS5 rule fails
            set_frozen(r, "zero_shot_target_norm", "velocity", 1.0)
        mixed = ws5.gate3_reading(runs, targets, "velocity")
        self.assertTrue(mixed["core_pass"])
        self.assertFalse(mixed["ws5_pass"])
        self.assertFalse(ws5.gate3_reading([], [], "velocity")["core_pass"])

    def test_complete_targets(self):
        runs = synthetic_runs("indy_20160627_01", ["indy_20160624_03"]) + \
            synthetic_runs("indy_20160627_01", ["indy_20160630_01"], seeds=(0, 1))
        done, missing = ws5.complete_targets(runs, "indy_20160627_01",
                                             ["indy_20160624_03", "indy_20160630_01", "indy_20160915_01"])
        self.assertEqual(done, ["indy_20160624_03"])
        self.assertEqual(missing, ["indy_20160630_01", "indy_20160915_01"])


class RunRecordTests(unittest.TestCase):
    def test_transfer_record_is_a_nov9_run(self):
        with tempfile.TemporaryDirectory() as out:
            path = ws5.run_transfer("loco_20170210_03", "loco_20170213_02", 0, out, "cpu", cfg=TINY,
                                    use_dca=False, loader=fake_loader)
            self.assertEqual(path.parent.name, "ws5_loco")
            self.assertIsNone(ws5.run_transfer("loco_20170210_03", "loco_20170213_02", 0, out, "cpu",
                                               cfg=TINY, use_dca=False, loader=fake_loader), "skips existing")
            run = ws5.transfer_runs(out, "ws5_loco")[0]
        self.assertEqual(set(run["arms"]), set(base_run()["arms"]))
        self.assertEqual((run["source_session"], run["target_session"]), ("loco_20170210_03", "loco_20170213_02"))
        self.assertIn("load_s", run["timings"])

    def test_mechanism_run(self):
        res = ws5.run_mechanism(fake_electrode_session(0), fake_electrode_session(1), "cpu", 0, TINY, use_dca=False)
        n = res["electrodes"]["n_source_kept"]
        self.assertEqual(sum(res["electrodes"]["group_sizes"]), n)
        self.assertEqual(set(res["ablation"]), {"zero_shot", "refined"})
        conds = set(res["ablation"]["zero_shot"])
        self.assertEqual(conds, {"none"} | {f"{k}_q{i}" for k in ("stability", "random") for i in (1, 2, 3, 4)})
        self.assertEqual(set(res["ablation"]["refined"]["none"]), {"velocity", "position_raw", "position_restandardized"})
        self.assertEqual(len(res["dynamics"]["source"]["eigenvalues"]), TINY["ydim"])
        self.assertGreaterEqual(res["dynamics"]["zero_shot"]["eigenvalue_distance_to_source"], 0)
        means = res["electrodes"]["group_mean_stability"]
        self.assertEqual(means, sorted(means), "Q1 is the most stable group")


class MechanismMathTests(unittest.TestCase):
    def test_stability_groups(self):
        s, groups = ws5.stability_groups([1, 1, 1, 1, 1, 1, 1, 0], [1, 2, 4, 8, 1, 1.1, 0, 0])
        self.assertEqual(sorted(np.concatenate(groups).tolist()), list(range(8)))
        self.assertEqual([len(g) for g in groups], [2, 2, 2, 2])
        self.assertEqual(set(groups[0].tolist()), {0, 4})   # unchanged rates
        self.assertIn(3, groups[3].tolist())                  # 8x rate change is least stable
        self.assertAlmostEqual(s[7], 0.0)                     # silent in both: perfectly stable

    def test_var1_and_eigen_invariance(self):
        rng = np.random.default_rng(0)
        theta = 0.2
        A = 0.95 * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        Z = np.zeros((20000, 2))
        for t in range(1, len(Z)):
            Z[t] = A @ Z[t - 1] + 0.1 * rng.normal(size=2)
        A_hat = ws5.fit_var1(Z)
        np.testing.assert_allclose(A_hat, A, atol=0.03)
        summary = ws5.dynamics_summary(A_hat)
        self.assertGreater(summary["rotation_index"], 0.5)
        S = np.array([[2.0, 0.5], [0.0, 1.0]])                # any invertible change of basis
        self.assertLess(ws5.eigenvalue_distance(A_hat, ws5.fit_var1(Z @ S.T)), 1e-4)
        mean = Z.mean(axis=0)
        self.assertGreater(ws5.one_step_r2(A_hat, Z, mean), ws5.one_step_r2(np.zeros((2, 2)), Z, mean))

    def test_zero_columns_copies(self):
        X = np.ones((3, 4))
        Y = ws5.zero_columns(X, np.array([1, 3]))
        self.assertTrue(np.all(X == 1))
        np.testing.assert_array_equal(Y[0], [1, 0, 1, 0])


class SummaryTests(unittest.TestCase):
    def test_summaries_end_to_end(self):
        d = ws5.design()
        indy_targets = d["predictor"]["targets"][:6] + ["indy_20160630_01"]
        loco_targets = d["loco"]["targets"]
        with tempfile.TemporaryDirectory() as out:
            write_runs(out, "ws5_predictor", synthetic_runs(d["predictor"]["source"], indy_targets))
            # loco_targets[0] has M1 names that differ from the source (below): excluded, never run
            write_runs(out, "ws5_loco", synthetic_runs(d["loco"]["source"], loco_targets[1:]))
            mech = []
            for source, targets in ((d["predictor"]["source"], indy_targets), (d["loco"]["source"], loco_targets[1:6])):
                res = ws5.run_mechanism(fake_electrode_session(0), fake_electrode_session(1), "cpu", 0, TINY,
                                        use_dca=False)
                res = json.loads(json.dumps(results.to_jsonable(res)))
                for k, t in enumerate(targets):
                    r = copy.deepcopy(res)
                    r.update({"source_session": source, "target_session": t})
                    r["dynamics"]["zero_shot"]["eigenvalue_distance_to_source"] += 0.01 * k
                    none = r["ablation"]["zero_shot"]["none"]["velocity"]
                    r["ablation"]["zero_shot"]["stability_q4"]["velocity"] = none
                    r["ablation"]["zero_shot"]["stability_q1"]["velocity"] = none - 0.01 * (k + 1)
                    mech.append(r)
            write_runs(out, "ws5_mechanism", mech)
            rates_dir = Path(out, "ws5", "electrode_rates")
            write_rates(rates_dir, ws5.all_sessions(d))
            Path(rates_dir, f"electrode_rates_{loco_targets[0]}.json").write_text(json.dumps(
                {"chan_names": ["S1 001"] * 6, "train_rate_hz": [1.0] * 6}))

            pred = ws5.summarize_predictor(out, str(rates_dir), nov9_dir=None)
            self.assertEqual(len(pred["missing"]), 27 - 7)
            self.assertEqual(pred["tests"]["position_restandardized"]["role"], "PRIMARY")
            self.assertEqual(pred["tests"]["velocity"]["role"], "SECONDARY")
            self.assertIn(pred["tests"]["position_restandardized"]["verdict"], (True, False))
            self.assertAlmostEqual(
                pred["tests"]["position_restandardized"]["tests"]["zero_shot_r2 ~ critic_bound_zero_shot"]["rho"], 1.0)

            loco = ws5.summarize_loco(out, str(rates_dir))
            self.assertTrue(loco["gate3"]["velocity"]["ws5_pass"])
            self.assertEqual(loco["missing"], [loco_targets[0]])
            self.assertEqual(loco["gate3"]["velocity"]["role"], "PRIMARY")

            mech_summary = ws5.summarize_mechanism(out, str(rates_dir), inventory_dir=None)
            indy = mech_summary["Indy"]
            self.assertEqual(indy["workspace"]["shifted"], [indy_targets[1]])
            self.assertEqual(indy["ablation"]["zero_shot:velocity"]["q1_minus_q4"]["n_negative"], 7)
            self.assertIn("rate_correlation", indy["jun30"])
            self.assertIn("Loco", mech_summary)
            self.assertTrue(Path(out, "ws5", "mechanism_summary.json").exists())

            report = ws5.check_channels(str(rates_dir), d)
            self.assertEqual(report["loco"]["mismatch"], [loco_targets[0]])
            self.assertEqual(len(report["predictor"]["ok"]), 27)

    def test_nov9_reproduction(self):
        source, targets = "indy_20160627_01", ["indy_20160624_03", "indy_20160630_01"]
        with tempfile.TemporaryDirectory() as nov9:
            for r in synthetic_runs(source, targets):
                Path(nov9, f"transfer_{source}_to_{r['target_session']}_seed{r['seed']}.json").write_text(json.dumps(r))
            new = synthetic_runs(source, targets)
            for r in new:
                set_frozen(r, "refine_pretrained", "position_restandardized", 0.5)
            rep = ws5.nov9_reproduction(new, nov9, source)
        self.assertEqual(set(rep), set(targets))
        self.assertAlmostEqual(rep[targets[0]]["refined_r2"][1], 0.5)


class CommandTests(unittest.TestCase):
    def test_commands_and_packing(self):
        lockbox = set(ROLES["indy"]["lockbox"])
        cmds = ws5.nersc_commands()
        self.assertEqual({k: len(v) for k, v in cmds.items()},
                         {"ws5_rates": 38, "ws5_predictor": 81, "ws5_loco": 27,
                          "ws5_mechanism_indy": 81, "ws5_mechanism_loco": 27})
        flat = " ".join(c for v in cmds.values() for c in v)
        self.assertFalse(any(name in flat for name in lockbox))
        self.assertTrue(all("--source indy_20160627_01" in c for c in cmds["ws5_predictor"]))
        self.assertTrue(all("--source loco_20170210_03" in c for c in cmds["ws5_loco"]))
        self.assertEqual(set(cmds), set(ws5.PACKING))
        with tempfile.TemporaryDirectory() as tmp:
            paths = ws5.write_commands(tmp)
            script = pack_runs.render(pack_runs.read_commands(paths["ws5_predictor"]), "ws5-predictor", 4,
                                      "03:00:00", "acct", "/repo", "x.txt")
        self.assertIn("#SBATCH --array=0-20", script)

    def test_committed_command_files_match(self):
        """scripts/nersc/ws5_*_commands.txt must be what make-commands generates now."""
        for name, commands in ws5.nersc_commands().items():
            path = REPO / "scripts" / "nersc" / f"{name}_commands.txt"
            self.assertTrue(path.exists(), f"{path} missing: run make-commands")
            self.assertEqual(pack_runs.read_commands(path), commands)


if __name__ == "__main__":
    unittest.main()
