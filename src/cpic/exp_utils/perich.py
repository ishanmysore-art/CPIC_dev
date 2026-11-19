"""
Perich, Miller et al. reaching data (DANDI 000688) as raw binned counts, in the same layout as
``load_sabes_session`` so ``prepare_session`` and the session registry work unchanged.

What the files contain (inspected on sub-C_ses-CO-20131022, sub-M_ses-CO-20150612 and
sub-T_ses-CO-20130819, DANDI version 0.250122.1735):

    general/extracellular_ephys/electrodes   one row per electrode: group_name
                                             ("electrode_group_M1" / "electrode_group_PMd"),
                                             label ("elecM1bankApin1"), location, bank, pin.
                                             Two 96-electrode Utah arrays (M1, PMd), or M1 only.
    units                                    sorted units only: spike_times (+ index),
                                             electrodes (+ index: a DynamicTableRegion row into
                                             the electrodes table, exactly one per unit),
                                             waveforms. No quality labels and no unsorted
                                             threshold crossings are stored.
    processing/behavior                      cursor_pos / cursor_vel / cursor_acc (cm, cm/s,
                                             cm/s^2) on one 100 Hz clock with no gaps.
    intervals/trials                         trial annotations (start/stop, go cue, target).
                                             Trials tile the recording with ~0.25 s
                                             inter-trial intervals; spikes and cursor samples
                                             continue through them.

Binning is continuous over the whole recording, exactly like the Sabes loader: bins start at the
first sample of the behavior clock (the recording's time base, as Sabes' ``t``) and run to its
last sample. Trial intervals are NEVER used to select or segment bins: inter-trial intervals
are recorded neural activity and are kept. Behavior VALUES are only interpolated at bin centers
for readouts; they never choose bins.

Gaps. If the behavior clock has a jump longer than ``gap_threshold_s`` the recording is not
continuous there. The bins inside such a jump are still produced (time is binned uniformly), the
spikes that fall in it are counted normally, kinematics are linearly interpolated across it,
and the jump is reported in ``clock_gaps_s`` so callers can exclude the session (WS4 excludes
any session with a jump > 1 s; none of the inspected files has one). The causal 30 s drift
filter in ``SessionPreprocessor`` runs straight through every bin, so a long jump would put a
step into the drift estimate; that is why such sessions are excluded rather than patched.

The reader uses h5py on the standard NWB paths rather than pynwb: it reads only the arrays it
needs (not the per-spike waveforms), adds no runtime dependency on NERSC, and accepts any
h5py-openable object (a path or a file-like object). ``tests/test_perich_loader.py`` writes a
small NWB file with pynwb and checks this reader against pynwb's own view of it.
"""

import h5py
import numpy as np
from scipy.interpolate import interp1d

# Bump when anything below changes the returned arrays (part of the registry cache key).
PERICH_LOADER_VERSION = 1
GROUP_PREFIX = "electrode_group_"
CURSOR_PATH = "processing/behavior/Position/cursor_pos"
ELECTRODES_PATH = "general/extracellular_ephys/electrodes"


def _strings(dataset):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in dataset[()]]


def _ragged(f, name):
    """(flat data, per-row end offsets) of an NWB VectorData + VectorIndex pair."""
    return f[f"units/{name}"][()], f[f"units/{name}_index"][()].astype(np.int64)


def _series_timestamps(group):
    if "timestamps" in group:
        return np.asarray(group["timestamps"][()], dtype=np.float64)
    data = group["data"]
    start = float(data.attrs.get("starting_time", group["starting_time"][()] if "starting_time" in group else 0.0))
    rate = float(group["starting_time"].attrs["rate"])
    return start + np.arange(data.shape[0]) / rate


def electrode_table(f):
    """Region (from the electrode group name), label and location of every electrode row."""
    e = f[ELECTRODES_PATH]
    groups = _strings(e["group_name"])
    regions = [g[len(GROUP_PREFIX):] if g.startswith(GROUP_PREFIX) else g for g in groups]
    labels = _strings(e["label"]) if "label" in e else [str(i) for i in e["id"][()]]
    locations = _strings(e["location"]) if "location" in e else [""] * len(regions)
    return {"region": regions, "label": labels, "location": locations,
            "id": np.asarray(e["id"][()], dtype=np.int64)}


def unit_table(f):
    """Spike times, electrode row and id of every sorted unit, in file order."""
    times, time_ends = _ragged(f, "spike_times")
    rows, row_ends = _ragged(f, "electrodes")
    n_per_unit = np.diff(np.r_[0, row_ends])
    if np.any(n_per_unit != 1):
        raise ValueError("Every unit must reference exactly one electrode; found "
                         f"{sorted(set(n_per_unit.tolist()))}")
    starts = np.r_[0, time_ends[:-1]]
    return {"spike_times": [times[a:z] for a, z in zip(starts, time_ends)],
            "electrode_row": np.asarray(rows, dtype=np.int64),
            "id": np.asarray(f["units/id"][()], dtype=np.int64)}


def clock_gaps(timestamps, threshold_s):
    """[start, stop] (seconds, absolute) of every jump in a sample clock longer than ``threshold_s``."""
    d = np.diff(timestamps)
    idx = np.flatnonzero(d > threshold_s)
    return [[float(timestamps[i]), float(timestamps[i + 1])] for i in idx]


def longest_silent_run_s(counts, bin_width_s):
    """Longest stretch of consecutive bins in which no column has a spike."""
    silent = counts.sum(axis=1) == 0 if counts.size else np.ones(len(counts), bool)
    best = run = 0
    for s in silent:
        run = run + 1 if s else 0
        best = max(best, run)
    return best * bin_width_s


def load_perich_session(path, bin_width_s=.05, region="M1", representation="unit",
                        gap_threshold_s=1.0):
    """
    Bin one Perich-Miller NWB session into raw spike counts while keeping column identities.

    Same contract as ``load_sabes_session``: no filtering, square root, drift removal or
    behavioral standardization here; every data-dependent statistic is fit on a training split
    later (``cpic.exp_utils.sessions``).

    Parameters
    ----------
    path : str, Path or file-like
        A DANDI 000688 ``*_behavior+ecephys.nwb`` file (anything ``h5py.File`` can open).
    region : str
        Array to keep: "M1" or "PMd" (the suffix of the electrode group name).
    representation : str
        "unit": one column per sorted unit on a ``region`` electrode, ordered by (electrode row,
        unit id). Columns have no cross-session correspondence.
        "electrode": one column per ``region`` electrode (all of them, in electrode-table
        order), summing that electrode's sorted units. Unlike Sabes, this dataset has no
        unsorted threshold crossings, so an electrode with no sorted unit is all zeros.
    gap_threshold_s : float
        Behavior-clock jumps longer than this are reported in ``clock_gaps_s``.

    Returns
    -------
    dict with the ``load_sabes_session`` keys
        counts (n_bins, n_cols) int64, channel (electrode-table row of each column), unit (unit
        id, -1 for electrode columns), chan_names ("<region> <label>" for every electrode row),
        t_mid, cursor_pos (cm, interpolated at bin centers), bin_width_s, duration_s,
        n_spikes_outside, n_spike_rows (number of units in the file), representation,
        legacy_indexing (always False)
    plus Perich bookkeeping
        clock_gaps_s, longest_silent_run_s, n_units_region, electrode_location, n_trials,
        trial_cover_fraction (audit only; trials never select bins), loader_version
    """
    if representation not in ("unit", "electrode"):
        raise ValueError(f"Unknown representation: {representation!r}")
    with h5py.File(path, "r") as f:
        elec = electrode_table(f)
        units = unit_table(f)
        cursor = f[CURSOR_PATH]
        ts = _series_timestamps(cursor)
        cursor_pos = np.asarray(cursor["data"][()], dtype=np.float64)
        n_trials, trial_cover = 0, float("nan")
        if "intervals/trials" in f:
            start = f["intervals/trials/start_time"][()]
            stop = f["intervals/trials/stop_time"][()]
            n_trials = int(len(start))
            if n_trials and ts[-1] > ts[0]:
                trial_cover = float(np.sum(stop - start) / (ts[-1] - ts[0]))

    region_rows = [i for i, r in enumerate(elec["region"]) if r == region]
    if not region_rows:
        raise ValueError(f"No {region} electrodes in {path}; regions: {sorted(set(elec['region']))}")
    t0 = float(ts[0])
    n_bins = int(np.floor((ts[-1] - t0) / bin_width_s))
    if n_bins <= 0:
        raise ValueError(f"{path}: behavior clock spans no full bin")

    def bin_counts(spike_times):
        rel = np.asarray(spike_times, dtype=np.float64) - t0
        inside = (rel >= 0) & (rel < n_bins * bin_width_s)
        idx = np.floor(rel[inside] / bin_width_s).astype(np.int64)
        return np.bincount(idx, minlength=n_bins), int((~inside).sum())

    in_region = np.isin(units["electrode_row"], region_rows)
    order = np.lexsort((units["id"], units["electrode_row"]))
    order = order[in_region[order]]
    columns, channel, unit = [], [], []
    n_spikes_outside = 0
    if representation == "unit":
        for u in order:
            c, out = bin_counts(units["spike_times"][u])
            columns.append(c)
            channel.append(int(units["electrode_row"][u]))
            unit.append(int(units["id"][u]))
            n_spikes_outside += out
    else:
        for row in region_rows:
            total = np.zeros(n_bins, dtype=np.int64)
            for u in order[units["electrode_row"][order] == row]:
                c, out = bin_counts(units["spike_times"][u])
                total += c
                n_spikes_outside += out
            columns.append(total)
            channel.append(row)
            unit.append(-1)

    counts = np.stack(columns, axis=1).astype(np.int64) if columns else np.zeros((n_bins, 0), np.int64)
    t_mid = np.arange(n_bins) * bin_width_s + bin_width_s / 2
    cursor_at_bins = interp1d(ts - t0, cursor_pos, axis=0)(t_mid)
    return {
        "counts": counts,
        "channel": np.asarray(channel, dtype=np.int64),
        "unit": np.asarray(unit, dtype=np.int64),
        "chan_names": [f"{r} {lab}" for r, lab in zip(elec["region"], elec["label"])],
        "t_mid": t_mid,
        "cursor_pos": cursor_at_bins,
        "bin_width_s": float(bin_width_s),
        "duration_s": float(ts[-1] - t0),
        "n_spikes_outside": n_spikes_outside,
        "n_spike_rows": int(len(units["id"])),
        "representation": representation,
        "legacy_indexing": False,
        "clock_gaps_s": clock_gaps(ts, gap_threshold_s),
        "longest_silent_run_s": float(longest_silent_run_s(counts, bin_width_s)),
        "n_units_region": int(in_region.sum()),
        "electrode_location": sorted({elec["location"][i] for i in region_rows}),
        "n_trials": n_trials,
        "trial_cover_fraction": trial_cover,
        "loader_version": PERICH_LOADER_VERSION,
    }
