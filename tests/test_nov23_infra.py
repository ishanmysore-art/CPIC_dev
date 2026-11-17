"""WS0 infrastructure: session registry + cache, lockbox guard, results schema, run packer."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

from cpic.exp_utils import registry
from cpic.exp_utils.registry import LockboxError, PrepConfig, get_session, parse_session_name
from cpic import results

REPO = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lockbox = load_module(REPO / "experiments" / "nov23" / "lockbox.py", "lockbox")
pack_runs = load_module(REPO / "scripts" / "nersc" / "pack_runs.py", "pack_runs")

BIN, T0, N_BINS = 0.05, 5.0, 600


def write_fake_sabes(path, rates, seed=0):
    """Sabes-layout HDF5: hash row only, one column per channel; rates in spikes/s (0 = silent)."""
    rng = np.random.default_rng(seed)
    names = [f"M1 {i + 1:03d}" for i in range(len(rates))] + ["S1 001"]
    t = T0 + np.arange(0, N_BINS * BIN + 0.02, 0.004)
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        name_refs = np.empty((1, len(names)), dtype=h5py.ref_dtype)
        for i, name in enumerate(names):
            chars = np.array([ord(c) for c in name], dtype=np.uint16)[:, None]
            name_refs[0, i] = refs.create_dataset(f"name{i}", data=chars).ref
        spikes = np.empty((2, len(names)), dtype=h5py.ref_dtype)
        for row in range(2):
            for chan in range(len(names)):
                rate = rates[chan] if (row == 0 and chan < len(rates)) else 0
                n = rng.poisson(rate * N_BINS * BIN)
                times = np.sort(T0 + rng.uniform(0, N_BINS * BIN, size=n))
                data = np.zeros(2, dtype=np.uint64) if n == 0 else times[None, :]
                spikes[row, chan] = refs.create_dataset(f"s{row}_{chan}", data=data).ref
        f.create_dataset("chan_names", data=name_refs)
        f.create_dataset("spikes", data=spikes)
        f.create_dataset("t", data=t[None, :])
        f.create_dataset("cursor_pos", data=np.stack([t - T0, 2 * (t - T0)]))
        f.create_dataset("target_pos", data=np.zeros((2, len(t))))
        f.create_dataset("finger_pos", data=np.zeros((3, len(t))))


SMALL = PrepConfig(gap=5, drift_window_s=2.0)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "sabes").mkdir()
        write_fake_sabes(root / "sabes" / "indy_20990101_01.mat", rates=[5.0, 2.0, 0.0, 8.0])
        self.env = mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(root / "sabes"),
                                                "CPIC_CACHE_DIR": str(root / "cache")})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_parse_names(self):
        info = parse_session_name("indy_20160627_01")
        self.assertEqual((info.dataset, info.subject, info.date.isoformat()), ("sabes", "indy", "2016-06-27"))
        info = parse_session_name("sub-C_ses-CO-20160406")
        self.assertEqual((info.dataset, info.subject, info.task), ("perich", "C", "CO"))
        with self.assertRaises(ValueError):
            parse_session_name("indy_2016_01")

    def test_fixed_electrode_coordinates_and_cache_roundtrip(self):
        s = get_session("indy_20990101_01", SMALL)
        self.assertEqual(s["X"]["train"].shape[1], 4, "every M1 channel kept, S1 excluded")
        self.assertTrue(np.all(s["X"]["train"][:, 2] == 0), "silent electrode is exactly zero")
        np.testing.assert_allclose(s["X"]["train"].mean(axis=0), 0, atol=1e-5)
        self.assertEqual(registry.column_names(s), ["M1 001", "M1 002", "M1 003", "M1 004"])
        cached = list(registry.cache_dir().glob("*.npz"))
        self.assertEqual(len(cached), 1)
        again = get_session("indy_20990101_01", SMALL)
        for split in ("train", "val", "test"):
            np.testing.assert_array_equal(again["X"][split], s["X"][split])
            np.testing.assert_array_equal(again["Y"][split]["cursor_pos"], s["Y"][split]["cursor_pos"])
        self.assertEqual(again["splits"], s["splits"])
        get_session("indy_20990101_01", PrepConfig(gap=5, drift_window_s=4.0))
        self.assertEqual(len(list(registry.cache_dir().glob("*.npz"))), 2, "new config -> new cache key")

    def test_rate_filter_without_fixed_coordinates(self):
        s = get_session("indy_20990101_01", PrepConfig(gap=5, drift_window_s=2.0, fixed_coordinates=False))
        self.assertEqual(s["X"]["train"].shape[1], 3, "silent electrode dropped by the 0.5 Hz train filter")

    def test_lockbox_guard(self):
        name = json.loads(registry.ROLES_PATH.read_text())["indy"]["lockbox"][0]
        with self.assertRaises(LockboxError):
            get_session(name, SMALL)
        with mock.patch.dict(os.environ, {"CPIC_LOCKBOX_UNLOCKED": "1"}):
            with self.assertRaises(FileNotFoundError):
                get_session(name, SMALL)

    def test_inventory_and_summary(self):
        inv = load_module(REPO / "experiments" / "nov23" / "inventory.py", "inventory")
        with mock.patch.object(inv, "get_session",
                               lambda name, cfg: get_session(name, PrepConfig(**{**cfg.key_dict(), "gap": 5,
                                                                                "drift_window_s": 2.0,
                                                                                "fractions": (0.7, 0.1, 0.2)}))):
            row = inv.inventory("indy_20990101_01")
        self.assertEqual(row["electrodes"]["n_region"], 4)
        self.assertEqual(row["electrodes"]["silent_train"], 1)
        self.assertEqual(row["channel_prefixes"], {"M1": 4, "S1": 1})
        self.assertEqual(row["behavior_audit"]["finger_pos_dims"], 3)
        with tempfile.TemporaryDirectory() as out:
            Path(out, "indy_20990101_01.json").write_text(json.dumps(results.to_jsonable(row)))
            inv.summarize(out)
            self.assertTrue(Path(out, "inventory_summary.json").exists())

    def test_available_sessions_hides_lockbox(self):
        sabes = Path(os.environ["CPIC_SABES_DIR"])
        name = json.loads(registry.ROLES_PATH.read_text())["indy"]["lockbox"][0]
        (sabes / f"{name}.mat").write_bytes(b"")
        self.assertNotIn(name, registry.available_sessions("sabes"))
        self.assertIn(name, registry.available_sessions("sabes", include_lockbox=True))
        self.assertIn("indy_20990101_01", registry.available_sessions("sabes"))


class LockboxDrawTests(unittest.TestCase):
    def test_committed_roles_reproduce(self):
        self.assertEqual(lockbox.draw(), json.loads(lockbox.OUT.read_text()))

    def test_partition(self):
        roles = lockbox.draw()["indy"]
        dev, box = set(roles["dev"]), set(roles["lockbox"])
        self.assertFalse(dev & box)
        self.assertEqual(dev | box, set(lockbox.INDY_SESSIONS))
        self.assertTrue({lockbox.NOV9_SOURCE, *lockbox.NOV9_TARGETS} <= dev)
        box_days = {lockbox.day(n) for n in box}
        self.assertFalse(box_days & {lockbox.day(n) for n in dev}, "same-day sessions stay together")


class ResultsTests(unittest.TestCase):
    def test_write_load_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = results.make_record("ws_test", "run_seed0", {"seed": np.int64(0)},
                                      {"r2": np.float32(0.25), "arr": np.arange(3)})
            path = results.write_record(rec, tmp)
            self.assertEqual(path.name, "run_seed0.json")
            loaded = results.load_records(tmp, "ws_test")
            self.assertEqual(loaded[0]["metrics"]["arr"], [0, 1, 2])
            self.assertAlmostEqual(loaded[0]["metrics"]["r2"], 0.25)
            self.assertTrue(results.result_exists(tmp, "ws_test", "run_seed0"))
            with self.assertRaises(FileExistsError):
                results.write_record(rec, tmp)
            with self.assertRaises(ValueError):
                results.make_record("ws_test", "bad/id", {}, {})


class PackRunsTests(unittest.TestCase):
    def test_render(self):
        commands = [f"python run.py --seed {i}" for i in range(5)]
        script = pack_runs.render(commands, "t", per_gpu=2, time="00:10:00", account="acct",
                                  repo="/repo", source="c.txt")
        self.assertIn("#SBATCH --array=0-2", script)
        for c in commands:
            self.assertEqual(script.count(c), 2, "each command echoed once and run once")
        self.assertIn("2)", script)
        self.assertNotIn("3)", script)


if __name__ == "__main__":
    unittest.main()
