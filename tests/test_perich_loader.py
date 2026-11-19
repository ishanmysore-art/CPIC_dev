"""
WS4: the Perich-Miller NWB loader (cpic.exp_utils.perich) on a tiny synthetic NWB file written
with pynwb, plus its registry and inventory wiring. Skipped when pynwb is not installed
(``uv sync --extra nwb``); the loader itself only needs h5py.
"""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import pynwb
except ImportError:  # pragma: no cover - exercised only without the nwb extra
    pynwb = None

from cpic.exp_utils import registry
from cpic.exp_utils.perich import load_perich_session
from cpic.exp_utils.registry import PrepConfig, get_session

REPO = Path(__file__).resolve().parents[1]
BIN = 0.05
T_START, T_STOP, DT = 0.02, 30.02, 0.01   # 100 Hz behavior clock, 30 s
# (electrode row, unit id) per unit, deliberately not in (row, id) order. Rows 0-3: M1, 4-7: PMd.
UNITS = [(2, 5), (0, 7), (2, 1), (5, 3), (1, 9)]
NAME = "sub-Z_ses-CO-20990101"


def spike_trains(seed=0):
    """Spike times per unit, including a few outside the behavior clock and many between trials."""
    rng = np.random.default_rng(seed)
    trains = []
    for k in range(len(UNITS)):
        times = np.sort(rng.uniform(0.0, 30.5, size=200 + 40 * k))
        trains.append(times)
    return trains


def write_nwb(path, timestamps, trains=None, trials=((1.0, 9.0), (9.3, 20.0), (20.25, 28.0))):
    from pynwb import NWBHDF5IO, NWBFile
    from pynwb.behavior import Position

    trains = spike_trains() if trains is None else trains
    nwb = NWBFile(session_description="synthetic center-out", identifier="ws4-test",
                  session_start_time=datetime(2099, 1, 1, tzinfo=timezone.utc))
    nwb.add_electrode_column(name="label", description="label of the electrode")
    for region, rows in (("M1", range(0, 4)), ("PMd", range(4, 8))):
        device = nwb.create_device(name=f"electrode_array_{region}")
        group = nwb.create_electrode_group(name=f"electrode_group_{region}", description="Utah array",
                                           location=region, device=device)
        for pin, _ in enumerate(rows, start=1):
            nwb.add_electrode(group=group, location=region, label=f"elec{region}bankApin{pin}")
    for (row, uid), times in zip(UNITS, trains):
        nwb.add_unit(id=uid, spike_times=times, electrodes=[row])
    module = nwb.create_processing_module(name="behavior", description="Processed Behavioral data")
    position = Position(name="Position")
    xy = np.stack([np.sin(timestamps), np.cos(timestamps)], axis=1)
    position.create_spatial_series(name="cursor_pos", data=xy, timestamps=timestamps,
                                   reference_frame="screen center", unit="cm")
    module.add(position)
    for start, stop in trials:
        nwb.add_trial(start_time=start, stop_time=stop)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return trains


def expected_counts(times, t0, n_bins):
    edges = t0 + np.arange(n_bins + 1) * BIN
    return np.histogram(times, bins=edges)[0]


@unittest.skipIf(pynwb is None, "pynwb not installed (uv sync --extra nwb)")
class PerichLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "sub-Z").mkdir()
        cls.ts = np.round(np.arange(T_START, T_STOP + DT / 2, DT), 6)
        cls.path = root / "sub-Z" / f"{NAME}_behavior+ecephys.nwb"
        cls.trains = write_nwb(cls.path, cls.ts)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_unit_representation_matches_hand_binning(self):
        raw = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="unit")
        n_bins = int(np.floor((self.ts[-1] - self.ts[0]) / BIN))
        self.assertEqual(raw["counts"].shape, (n_bins, 4))          # 4 M1 units, the PMd unit dropped
        order = sorted((row, uid, k) for k, (row, uid) in enumerate(UNITS) if row < 4)
        np.testing.assert_array_equal(raw["channel"], [r for r, _, _ in order])
        np.testing.assert_array_equal(raw["unit"], [u for _, u, _ in order])
        for col, (_, _, k) in enumerate(order):
            np.testing.assert_array_equal(raw["counts"][:, col], expected_counts(self.trains[k], self.ts[0], n_bins))
        outside = sum(int(((t < self.ts[0]) | (t >= self.ts[0] + n_bins * BIN)).sum())
                      for k, t in enumerate(self.trains) if UNITS[k][0] < 4)
        self.assertEqual(raw["n_spikes_outside"], outside)
        self.assertEqual(raw["chan_names"][0], "M1 elecM1bankApin1")
        self.assertEqual(raw["chan_names"][4], "PMd elecPMdbankApin1")
        self.assertEqual(raw["n_spike_rows"], len(UNITS))
        self.assertEqual(raw["n_units_region"], 4)
        self.assertEqual(raw["clock_gaps_s"], [])
        np.testing.assert_allclose(raw["t_mid"][:2], [BIN / 2, 1.5 * BIN])

    def test_binning_is_continuous_and_ignores_trials(self):
        """Spikes between trials (e.g. 9.0-9.3 s) are counted; bins tile the whole clock."""
        raw = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="unit")
        self.assertEqual(len(raw["counts"]), int(np.floor((self.ts[-1] - self.ts[0]) / BIN)))
        iti = (raw["t_mid"] + self.ts[0] > 9.0) & (raw["t_mid"] + self.ts[0] < 9.3)
        self.assertGreater(raw["counts"][iti].sum(), 0)
        self.assertEqual(raw["n_trials"], 3)
        self.assertLess(raw["trial_cover_fraction"], 1.0)

    def test_electrode_representation_sums_units(self):
        unit = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="unit")
        elec = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="electrode")
        self.assertEqual(elec["counts"].shape[1], 4)                  # every M1 electrode, even empty ones
        np.testing.assert_array_equal(elec["channel"], [0, 1, 2, 3])
        np.testing.assert_array_equal(elec["unit"], [-1] * 4)
        for row in range(4):
            np.testing.assert_array_equal(elec["counts"][:, row], unit["counts"][:, unit["channel"] == row].sum(axis=1))
        self.assertEqual(int(elec["counts"][:, 3].sum()), 0)          # electrode 3 has no sorted unit

    def test_kinematics_interpolated_at_bin_centers(self):
        raw = load_perich_session(self.path, bin_width_s=BIN, region="M1")
        t_abs = raw["t_mid"] + self.ts[0]
        np.testing.assert_allclose(raw["cursor_pos"][:, 0], np.sin(t_abs), atol=1e-4)
        np.testing.assert_allclose(raw["cursor_pos"][:, 1], np.cos(t_abs), atol=1e-4)

    def test_other_region_and_missing_region(self):
        raw = load_perich_session(self.path, bin_width_s=BIN, region="PMd", representation="unit")
        np.testing.assert_array_equal(raw["channel"], [5])
        with self.assertRaises(ValueError):
            load_perich_session(self.path, region="S1")

    def test_matches_pynwb_view(self):
        """The h5py paths the loader reads are the ones pynwb itself resolves."""
        from pynwb import NWBHDF5IO
        raw = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="unit")
        with NWBHDF5IO(str(self.path), "r") as io:
            nwb = io.read()
            ids = list(nwb.units.id.data[:])
            n_bins = len(raw["counts"])
            for col, (row, uid) in enumerate(zip(raw["channel"], raw["unit"])):
                i = ids.index(uid)
                self.assertEqual(int(nwb.units["electrodes"][i].index[0]), row)
                np.testing.assert_array_equal(raw["counts"][:, col],
                                              expected_counts(nwb.units["spike_times"][i], self.ts[0], n_bins))
            np.testing.assert_array_equal(nwb.processing["behavior"]["Position"]["cursor_pos"].timestamps[:],
                                          self.ts)

    def test_clock_gap_is_reported(self):
        ts = np.concatenate([np.arange(0.0, 10.0, DT), np.arange(12.0, 20.0, DT)])
        path = self.root / "gap.nwb"
        write_nwb(path, ts, trials=((1.0, 9.0),))
        raw = load_perich_session(path, bin_width_s=BIN, region="M1")
        self.assertEqual(len(raw["clock_gaps_s"]), 1)
        np.testing.assert_allclose(raw["clock_gaps_s"][0], [ts[999], 12.0])
        self.assertEqual(len(raw["counts"]), int(np.floor((ts[-1] - ts[0]) / BIN)))   # bins tile the gap too

    def test_registry_and_cache_roundtrip(self):
        env = {"CPIC_PERICH_DIR": str(self.root), "CPIC_CACHE_DIR": str(self.root / "cache")}
        cfg = PrepConfig(representation="unit", fixed_coordinates=False, gap=5, drift_window_s=2.0,
                         min_rate_hz=5.0)
        with mock.patch.dict(os.environ, env):
            self.assertIn(NAME, registry.available_sessions("perich"))
            fresh = get_session(NAME, cfg)
            cached = get_session(NAME, cfg)
        raw = load_perich_session(self.path, bin_width_s=BIN, region="M1", representation="unit")
        rates = raw["counts"][fresh["splits"].segment("train")].sum(0) / (fresh["splits"].train[1] * BIN)
        np.testing.assert_array_equal(fresh["columns"]["channel"], raw["channel"][rates >= 5.0])
        np.testing.assert_array_equal(fresh["X"]["train"], cached["X"]["train"])
        self.assertEqual(cached["raw_info"]["n_units_region"], 4)
        self.assertEqual(cached["raw_info"]["clock_gaps_s"], [])
        self.assertEqual((fresh["dataset"], fresh["subject"], fresh["task"]), ("perich", "Z", "CO"))
        self.assertEqual(set(fresh["Y"]["train"]), {"cursor_pos"})

    def test_sabes_cache_key_unchanged(self):
        """Adding the Perich loader version must not invalidate existing Sabes caches."""
        cfg = PrepConfig()
        with mock.patch.dict(os.environ, {"CPIC_SABES_DIR": str(self.root)}):
            payload = {"version": registry.CACHE_VERSION, "name": "indy_20990101_01", "size": None,
                       "cfg": cfg.key_dict()}
            expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
            self.assertEqual(registry.cache_key("indy_20990101_01", cfg), expected)

    def test_inventory_runs_on_perich(self):
        spec = importlib.util.spec_from_file_location("inventory", REPO / "experiments" / "nov23" / "inventory.py")
        inventory = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inventory)
        env = {"CPIC_PERICH_DIR": str(self.root), "CPIC_CACHE_DIR": str(self.root / "cache_inv")}
        with mock.patch.dict(os.environ, env):
            row = inventory.inventory(NAME)
        self.assertEqual(row["electrodes"]["n_region"], 4)
        self.assertEqual(row["units"]["n_nonempty_columns"], 4)
        self.assertEqual(row["channel_prefixes"], {"M1": 4, "PMd": 4})
        self.assertEqual(row["recording"]["n_trials"], 3)


if __name__ == "__main__":
    unittest.main()
