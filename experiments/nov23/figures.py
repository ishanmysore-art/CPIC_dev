"""
Figures for the Nov 23 milestone, built only from saved result records.

Every figure gets its numbers from the workstream script's OWN summarizer (``summarize_records``,
``gate_b``, ``gate3_reading``, ``predictor_block``, ``summarize_lockbox``, ...), called on the same
records, so a figure and the pre-registered decision it illustrates cannot disagree. Nothing here
re-implements a decision rule.

Style and caption discipline follow the Nov 9 pipeline (experiments/cross_session/figures.py),
whose validated palette and helpers are imported, not copied. Each figure is written as PNG (and
PDF) to --out, and its caption (dataset, setup, split, metric, uncertainty, n) goes to
captions.md. A figure whose records do not exist yet is skipped with a message.

Readout conventions, kept apart in every caption:
    frozen decoder   fit on the source / pooled-source latents, never refit: the TRANSFER claim
    refit probe      refit on the target's own latents: representation CONTENT
    few-shot         decoder fit on k labeled target minutes: DATA EFFICIENCY
Primary readout: frozen-decoder cursor-velocity R² (PREREG §0.5). Sessions are the unit of every
cross-session claim; seeds are averaged first (§0.6).

    PYTHONPATH=src python experiments/nov23/figures.py --all
    PYTHONPATH=src python experiments/nov23/figures.py B            # one workstream letter
    PYTHONPATH=src python experiments/nov23/figures.py figE_ws4_masking
    PYTHONPATH=src python experiments/nov23/figures.py --all --results results/nov23 \\
        --ws6 results/ws6 --out results/nov23/figures
"""

import argparse
import contextlib
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CROSS_SESSION = REPO_ROOT / "experiments" / "cross_session"
if str(CROSS_SESSION) not in sys.path:
    sys.path.insert(0, str(CROSS_SESSION))

from cpic import results as cpic_results  # noqa: E402


def load_script(name, path=None):
    """Import an experiment script by path under its own module name (shared, so
    ``lockbox_eval``'s ``import ws2_scaling`` reuses the same module)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path or HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


# The Nov 9 pipeline: validated palette, rcParams (applied on import) and label helpers.
nov9 = load_script("nov9_figures", CROSS_SESSION / "figures.py")
import matplotlib.pyplot as plt  # noqa: E402  (nov9 already selected the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

SERIES, NEUTRAL, SURFACE, INK, INK_2 = nov9.SERIES, nov9.NEUTRAL, nov9.SURFACE, nov9.INK, nov9.INK_2
GRID_COLOR = nov9.GRID
bar_labels = nov9.bar_labels

SESSION_NOTE = "sessions are the unit (seeds averaged first)"
LOCO_FLOOR = -1.0   # figF2 axis floor: below it, values are drawn at the floor with the true value printed
# Sessions diagnosed after their result, marked † in figF2. Descriptive only: no Loco exclusion rule exists.
LOCO_DIAGNOSED = {"loco_20170216_02": "the cursor barely moves in the test segment (test/train velocity SD "
                                      "ratio 0.08; diagnosed Nov 26), so R² there is not meaningful; it is not "
                                      "excluded from the rule"}
VERDICT = {True: "SUPPORTED", False: "not supported", None: "n/a"}

# (letter, name, method, title). The order is the presentation order and the captions.md order.
FIGURES = [
    ("A", "figA_ws1_baselines", "ws1_figure", "WS1: does the CPIC objective beat simple baselines zero-shot?"),
    ("B", "figB_ws2_scaling", "ws2_scaling_figure", "WS2: transfer to unseen sessions vs number of pretraining sessions"),
    ("C", "figC_ws2_fewshot", "ws2_fewshot_figure", "WS2: few-shot decoding on frozen pooled latents"),
    ("D", "figD_ws3_alignment", "ws3_alignment_figure", "WS3: critic-selected alignment without correspondence"),
    ("D", "figD2_ws3_side180", "ws3_side180_figure", "WS3 side test: do starts near 180° fail?"),
    ("E", "figE_ws4_masking", "ws4_figure", "WS4: dropout training vs within-session missing units"),
    ("F", "figF_ws5_predictor", "ws5_predictor_figure", "WS5a: powered neural-only predictor test"),
    ("F", "figF2_ws5_loco_gate3", "ws5_loco_figure", "WS5b: Gate 3 replication on Loco"),
    ("G", "figG_ws6_speedup", "ws6_figure", "WS6: exact CPIC speedups"),
    ("H", "figH_lockbox", "lockbox_figure", "Lockbox: K=all on sessions no decision ever saw"),
]


# ------------------------------------------------------------------------------------- helpers

def load_experiment(results_dir, experiment):
    """
    Every schema record in <results_dir>/<experiment>/, validated. JSON files that are not
    records (e.g. ws4_masking/selection.json, ws2_lockbox/lockbox_summary.json, which their
    scripts write next to the records) are skipped AND named, so a figure never silently drops
    a file (cpic.results.load_records also skips them since 26a9402, without naming them).
    """
    folder = Path(results_dir) / experiment
    records, skipped = [], []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and all(k in data for k in cpic_results.REQUIRED):
            records.append(cpic_results.validate(data))
        else:
            skipped.append(path.name)
    if skipped:
        print(f"note: {experiment}: ignored non-record JSON {skipped}")
    return records


def quiet(fn, *args, **kwargs):
    """Call a summarizer that also prints its tables; keep only its return value."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def mean_sem(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), 0.0
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_text(p):
    """'p = 0.012', 'p < 0.001' or 'p n/a'."""
    s = fmt_p(p)
    return f"p {s}" if s.startswith("<") or s == "n/a" else f"p = {s}"


def fmt_r(x, spec="+.2f"):
    return "n/a" if x is None or not np.isfinite(x) else format(x, spec)


def side_label(label):
    """one_plane_150 -> 'one plane\\n150°', haar, det +1 -> 'Haar\\ndet +1'."""
    if label.startswith("haar"):
        return "Haar\n" + label.split(", ")[1] if ", " in label else "Haar\n(all)"
    m = re.match(r"(one_plane|all_planes)_(\d+)", label)
    return f"{m.group(1).replace('_', ' ')}\n{m.group(2)}°" if m else label


def jitter(n, width=0.18, seed=0):
    return (np.random.default_rng(seed).random(n) - 0.5) * 2 * width if n > 1 else np.zeros(n)


def short(name):
    """indy_20160627_01 -> Jun 27 '16 (+suffix); Perich names -> date."""
    m = re.search(r"(\d{4})(\d{2})(\d{2})", name)
    if not m:
        return name
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    return f"{months[int(m.group(2)) - 1]} {int(m.group(3))} '{m.group(1)[2:]}"


# ------------------------------------------------------------------------------------- figures

class Figures:
    def __init__(self, results="results/nov23", ws6=None, out=None, formats=("png", "pdf"), n_perm=None):
        self.results = Path(results)
        self.ws6_dir = Path(ws6) if ws6 is not None else REPO_ROOT / "results" / "ws6"
        self.out = Path(out) if out is not None else self.results / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.formats = tuple(formats)
        self.n_perm = n_perm            # None = each script's pre-registered permutation count
        self.captions = {}              # name -> caption section
        self.decisions = {}             # name -> the summarizer output the figure was drawn from
        self.rendered, self.skipped = [], {}

    def records(self, experiment):
        return load_experiment(self.results, experiment)

    def save(self, fig, name, title, caption):
        for ext in self.formats:
            fig.savefig(self.out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        self.captions[name] = f"## {name}: {title}\n\n{caption}\n"
        self.rendered.append(name)
        print(f"wrote {self.out / name}.png")

    def skip(self, name, why):
        self.skipped[name] = why
        print(f"skip {name}: {why}")

    # -- A. WS1 baselines --------------------------------------------------------------------
    def ws1_figure(self):
        name = "figA_ws1_baselines"
        ws1 = load_script("ws1_baselines")
        recs = self.records(ws1.EXPERIMENT)
        if not recs:
            return self.skip(name, f"no {ws1.EXPERIMENT} records")
        summary = ws1.summarize_records(recs, ws1.PRIMARY)
        self.decisions[name] = summary
        means, primary = summary["session_means"], summary["comparisons"]["primary"]
        baselines = [b for b in ws1.BASELINES if b in primary]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.1, 1.15]})

        # Left: paired per-session gaps, CPIC zero-shot minus each baseline zero-shot.
        top = 0.0
        for i, b in enumerate(baselines):
            c = primary[b]
            gaps = np.array(list(c["gaps"].values()))
            ax1.plot(i + jitter(len(gaps), seed=i), gaps, "o", markersize=6, color=SERIES[0], alpha=0.75,
                     markeredgecolor=SURFACE, markeredgewidth=0.8)
            ax1.plot([i - 0.28, i + 0.28], [c["median_gap"]] * 2, color=INK, linewidth=2.5)
            top = max(top, gaps.max())
        ax1.axhline(0, color=INK_2, linewidth=0.9)
        span = np.ptp(ax1.get_ylim())
        for i, b in enumerate(baselines):
            c = primary[b]
            w = "Wilcoxon\n" + (p_text(c["wilcoxon_p"]) if c["wilcoxon_p"] is not None else "n/a (n<10)")
            ax1.annotate(f"{c['n_positive']}/{c['n_sessions']} > 0\n{w}\n{VERDICT[c['verdict']]}",
                         (i, top + 0.04 * span), ha="center", va="bottom", fontsize=8, color=INK_2)
        ax1.set_ylim(top=top + 0.4 * span)
        ax1.set_xticks(range(len(baselines)),
                       [b.upper() + ("\n(reference)" if b in ws1.REFERENCE_BASELINES else "") for b in baselines])
        ax1.set_ylabel("Δ zero-shot velocity R²\n(CPIC − baseline, per target session)")
        ax1.set_title("Paired gaps: CPIC zero-shot minus each baseline zero-shot (primary)")
        ax1.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=SERIES[0], label="one target session"),
                            Line2D([], [], color=INK, linewidth=2.5, label="median over sessions")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)

        # Right: absolute frozen-decoder R² per arm, zero-shot vs refined.
        arms = [a for a in ws1.ARMS if a in means]
        floor = -1.0
        lowest, highest, n_clipped = 0.0, 0.0, 0
        for k, (variant, label, marker) in enumerate((("zero_shot", "zero-shot", "o"),
                                                       ("refined", "refined (neural-only)", "s"))):
            for arm in arms:
                i = arms.index(arm)
                vals = np.array(list(means[arm].get(variant, {}).values()))
                if len(vals) == 0:
                    continue
                x = i + (k - 0.5) * 0.36
                xs = x + jitter(len(vals), 0.08, seed=10 * i + k)
                low = vals < floor
                ax2.plot(xs[~low], vals[~low], marker, markersize=4, color=SERIES[k], alpha=0.55, linestyle="none")
                ax2.plot(xs[low], [floor] * int(low.sum()), "v", markersize=5, color=SERIES[k], alpha=0.8,
                         linestyle="none")
                n_clipped += int(low.sum())
                m, s = mean_sem(vals)
                if m >= floor:
                    ax2.errorbar(x, m, yerr=s, fmt=marker, markersize=9, color=SERIES[k], capsize=3,
                                 markeredgecolor=INK, markeredgewidth=0.8, label=label)
                else:   # mean off the axis: marker at the floor, true value printed
                    ax2.plot(x, floor, marker, markersize=9, color=SERIES[k], markeredgecolor=INK,
                             markeredgewidth=0.8, label=label)
                    ax2.annotate(f"mean {m:+.2f} ▼", (x, floor), xytext=(0, -13), textcoords="offset points",
                                 ha="center", fontsize=7, color=INK_2)
                label = None  # one legend entry per variant
                lowest, highest = min(lowest, vals.min()), max(highest, vals.max())
        ax2.axhline(0, color=INK_2, linewidth=0.9)
        ax2.set_xticks(range(len(arms)), [a.upper() for a in arms])
        ax2.set_ylabel("frozen source decoder R² on target\n(cursor velocity, test split)")
        ax2.set_title("Absolute transfer per arm (small dots: sessions; large: mean ± SEM)")
        ax2.set_ylim(max(lowest, floor) - (0.12 if lowest < floor else 0.05), highest + 0.15)
        ax2.legend(loc="upper right", fontsize=9, ncol=2)
        clip_note = (f" {n_clipped} session value(s) below {floor:g} are drawn at {floor:g} (▼); means are "
                     f"computed from the true values." if n_clipped else "")
        n_sessions = len({t for a in means.values() for v in a.values() for t in v})
        n_seeds = max(len({r["config"]["seed"] for r in recs if r["config"]["arm"] == a}) for a in arms)
        self.save(fig, name, "CPIC vs baselines for electrode-space zero-shot transfer",
                  f"Indy (Sabes/O'Doherty), source indy_20160627_01 -> {n_sessions} dev-pool target sessions, Nov 9 "
                  f"electrode protocol: the source's train-split ≥ 0.5 Hz electrodes define the coordinates; each "
                  f"target is centered with its own train means (unlabeled normalization adaptation); silent "
                  f"electrodes are 0. Every arm is a neural-only map fit on the source train split (CPIC benchmark; "
                  f"CPC = CPIC with β = 0; DCA d=32 T=4; CEBRA-Time; PCA d=32; FA d=32; raw = the electrodes). "
                  f"Metric: the SOURCE's linear decoder (window 3, offsets 5/10/15 bins, fit on source train latents "
                  f"and behavior, never refit) applied to target TEST latents, cursor velocity R² (primary readout, "
                  f"PREREG §0.5): this is the transfer claim, not representation content. Left: per-session paired "
                  f"gap Δ = CPIC − baseline (zero-shot), with the pre-registered rule from ws1_baselines."
                  f"summarize_records: Δ > 0 in ≥ 75% of sessions AND two-sided Wilcoxon p < 0.05 (Wilcoxon only "
                  f"with ≥ 10 sessions). Raw, PCA and FA are the reference baselines of the electrode-correspondence "
                  f"test; reading: \"{summary['reference_conclusion']}\". Right: zero-shot and neural-only refined "
                  f"R² per arm (refined = CPIC/CPC read-in refined against its frozen source critic; DCA/CEBRA/PCA "
                  f"refit on target then Procrustes onto zero-shot; FA = Degenhart stabilizer; raw has none). "
                  f"Refined comparisons are a secondary endpoint (in the summary JSON). {SESSION_NOTE}; up to "
                  f"{n_seeds} seeds per session; error bars ±1 SEM across sessions.{clip_note}")

    # -- B. WS2 scaling ----------------------------------------------------------------------
    def _ws2(self):
        ws2 = load_script("ws2_scaling")
        recs = self.records(ws2.EXPERIMENT)
        if not recs:
            return ws2, None, None, None
        split = ws2.load_split()
        kwargs = {} if self.n_perm is None else {"n_perm": self.n_perm}
        summary = ws2.summarize_records(recs, split, **kwargs)
        return ws2, recs, split, summary

    def ws2_scaling_figure(self):
        name = "figB_ws2_scaling"
        ws2, recs, split, s = self._ws2()
        if recs is None:
            return self.skip(name, "no ws2_scaling records")
        self.decisions[name] = s
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
        fig.subplots_adjust(wspace=0.28)
        k_all = ws2.k_numeric("all", split)
        panels = (("zero_shot_velocity", "Zero-shot (PRIMARY)", SERIES[0]),
                  ("refined_velocity", "Refined vs frozen pooled critic", SERIES[1]),
                  ("refinement_gain_velocity", "Refinement gain (refined − zero-shot)", SERIES[1]))
        for ax, (key, title, color) in zip(axes, panels):
            curve = s["curves"][key]
            order = list(curve["by_k"])
            xs = [ws2.k_numeric(k, split) for k in order]
            sessions = sorted({sess for k in order for sess in curve["by_k"][k]})
            for sess in sessions:
                pts = [(x, curve["by_k"][k][sess]) for x, k in zip(xs, order) if sess in curve["by_k"][k]]
                ax.plot(*zip(*pts), color=NEUTRAL, linewidth=0.9, marker="o", markersize=3, alpha=0.9)
            ax.plot(xs, [curve["mean_over_sessions"][k] for k in order], color=color, linewidth=3, marker="o",
                    markersize=8, label="mean over evaluation sessions")
            if key == "refined_velocity":
                zs = s["curves"]["zero_shot_velocity"]
                ax.plot([ws2.k_numeric(k, split) for k in zs["mean_over_sessions"]],
                        list(zs["mean_over_sessions"].values()), color=SERIES[0], linewidth=1.5,
                        linestyle="--", label="zero-shot mean (left panel)")
            sp = curve["spearman"]
            extra = ""
            if key == "zero_shot_velocity":
                p = s["primary"]
                extra = (f"\nK=all − K=1 > 0 in {p['n_positive']}/{p['n_sessions_gap']} "
                         f"(need ≥ {p['min_positive_required']}/7)\npre-registered verdict: "
                         f"{'INCOMPLETE' if p['verdict'] is None else VERDICT[p['verdict']]}")
            ax.set_title(f"{title}\nblocked Spearman ρ = {fmt_r(sp['rho'])}, {p_text(sp['p'])},\n"
                         f"n = {sp['n_sessions']} sessions{extra}", fontsize=10)
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"all\n({k_all})" if k == "all" else k for k in order])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("K = number of pooled pretraining sessions")
        axes[2].axhline(0, color=INK_2, linewidth=0.9)
        axes[0].set_ylabel("frozen pooled decoder R² on unseen session\n(cursor velocity, test split)")
        axes[2].set_ylabel("Δ velocity R²")

        # Step-matched and mixed-batch controls at K = all, beside the curve.
        ax = axes[0]
        abl = s["ablations"]
        for (variant, label, marker, color, dx) in (
                ("step_matched", "K=all, step-matched to K=1", "D", SERIES[2], 1.3),
                ("mixed", "K=all, mixed-session batches", "^", SERIES[3], 1.65)):
            if variant in abl:
                vals = list(abl[variant]["zero_shot_velocity"].values())
                ax.plot([k_all * dx] * len(vals), vals, marker, markersize=4, color=color, alpha=0.6,
                        linestyle="none")
                m, e = mean_sem(vals)
                ax.errorbar(k_all * dx, m, yerr=e, fmt=marker, markersize=10, color=color, capsize=3,
                            markeredgecolor=INK, markeredgewidth=0.8, label=label)
        ax.set_xlim(right=k_all * 2.0)
        ax.legend(loc="best", fontsize=8)
        axes[1].legend(loc="best", fontsize=8)
        lo = min(a.get_ylim()[0] for a in axes[:2])
        hi = max(a.get_ylim()[1] for a in axes[:2])
        for a in axes[:2]:
            a.set_ylim(lo, hi)  # zero-shot and refined share one scale
        n_eval = len(split["evaluation"])
        sm = abl.get("step_matched", {}).get("K_all_minus_step_matched", {})
        sm_text = (f" K=all − step-matched > 0 in {sum(v > 0 for v in sm.values())}/{len(sm)} sessions."
                   if sm else "")
        self.save(fig, name, "pooled pretraining: transfer vs K (headline)",
                  f"Indy dev pool. CPIC benchmark recipe (factorized critic) pretrained on K pooled sessions in the "
                  f"fixed 96-electrode coordinates, each session centered with its own train means, single-session "
                  f"minibatches; sources from ws2_split.json (3 date-stratified subsets × 3 seeds per K; K=all = the "
                  f"whole {k_all}-session source pool, 1 subset × 3 seeds). Evaluated on the {n_eval} fixed evaluation "
                  f"sessions, never sources. Metric: the frozen POOLED decoder (fit once on pooled source train "
                  f"latents, never refit) applied to each evaluation session's test latents, cursor velocity R² "
                  f"(primary). Zero-shot = frozen model; refined = read-in initialized from the pooled encoder and "
                  f"trained on the session's unlabeled train split against the frozen pooled critic. Thin grey "
                  f"lines: individual evaluation sessions; bold: mean over sessions. Cells average seeds first, then "
                  f"subsets ({SESSION_NOTE}). ρ = mean within-session Spearman between K (all = {k_all}) and R², "
                  f"two-sided permutation p with K permuted within session (ws2_scaling.blocked_spearman). Decision "
                  f"(ws2_scaling.decision): ρ > 0, p < 0.05 and K=all − K=1 > 0 in ≥ 6 of 7 sessions. Controls at "
                  f"K=all (left panel, right of the curve): step-matched = trained for the K=1 run's optimizer step "
                  f"count (diversity without extra training); mixed = minibatches mixed across sessions (ablation); "
                  f"small markers = sessions, large = mean ± 1 SEM across sessions.{sm_text}")

    # -- C. WS2 few-shot ---------------------------------------------------------------------
    def ws2_fewshot_figure(self):
        name = "figC_ws2_fewshot"
        ws2, recs, split, s = self._ws2()
        if recs is None:
            return self.skip(name, "no ws2_scaling records")
        table = s["few_shot_velocity"]
        ks = [k for k in ("1", "all") if k in table]
        if not ks:
            return self.skip(name, "no few-shot results at K=1 or K=all")
        self.decisions[name] = table
        keys = ["full" if m == "full" else f"{float(m):g}min" for m in ws2.FEWSHOT_MINUTES]
        reps = (("cpic_frozen", "CPIC frozen latents", "o"), ("raw_electrodes", "raw electrodes (96)", "s"),
                ("pca", "target-fit PCA (d=32)", "D"))
        full_min = [t["few_shot"]["full"]["n_labeled_bins"] * ws2.PREP.bin_width_s / 60
                    for r in recs for t in r["metrics"]["targets"].values() if "full" in t.get("few_shot", {})]
        fig, axes = plt.subplots(1, len(ks), figsize=(6.6 * len(ks), 4.8), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], ks):
            for j, (rep, label, marker) in enumerate(reps):
                xs, ms, es = [], [], []
                for i, key in enumerate(keys):
                    if rep not in table[k].get(key, {}):
                        continue

                    def get(t, key=key, rep=rep):
                        entry = t["few_shot"][key]
                        return entry[rep][ws2.PRIMARY]["r2_mean"] if entry.get("available") else None
                    per_session = ws2.cell_means(recs, get).get(k, {})
                    xs.append(i + (j - 1) * 0.08)
                    ms.append(table[k][key][rep])            # the summarizer's mean
                    es.append(mean_sem(list(per_session.values()))[1])
                ax.errorbar(xs, ms, yerr=es, marker=marker, markersize=8, color=SERIES[j], capsize=3, label=label)
            ax.axhline(0, color=INK_2, linewidth=0.9)
            ax.set_xticks(range(len(keys)), [k_.replace("min", "") for k_ in keys[:-1]] +
                          [f"full train\n(median {np.median(full_min):.0f} min)" if full_min else "full"])
            ax.set_xlabel("labeled target minutes (from the start of the train split)")
            ax.set_title(f"pretrained on K = {k} session{'s' if k != '1' else ''}")
        axes[0, 0].set_ylabel("few-shot decoder R² on target test\n(cursor velocity)")
        axes[0, -1].legend(loc="lower right", fontsize=9)
        self.save(fig, name, "few-shot decoding: data efficiency of frozen pooled latents",
                  f"Indy, WS2 evaluation sessions ({len(split['evaluation'])}), same runs as figB. A linear decoder "
                  f"(window 3, offsets 5/10/15, OLS, nothing tuned) is fit on the first k minutes of the target's "
                  f"labeled train split and scored on its whole test split, on three representations of the SAME "
                  f"target data: the frozen pooled CPIC latents (no target-specific training), all 96 electrodes, "
                  f"and PCA (d = 32) fit on the target's whole unlabeled train split. This is DATA EFFICIENCY (labels "
                  f"enter only this decoder), not transfer (figB) and not representation content. Raw and PCA do not "
                  f"depend on K (no pretraining), so they repeat across panels as references. Means over evaluation "
                  f"sessions from ws2_scaling.fewshot_table ({SESSION_NOTE}; seeds, then subsets); error bars ±1 SEM "
                  f"across sessions. 'full' = the whole train split, whose length differs between sessions (median "
                  f"shown); x is categorical.")

    # -- D. WS3 alignment ----------------------------------------------------------------------
    def ws3_alignment_figure(self):
        name = "figD_ws3_alignment"
        ws3 = load_script("ws3_alignment")
        recs = self.records(ws3.EXPERIMENT) if (self.results / ws3.EXPERIMENT).exists() else []
        pseudo = [r for r in recs if r["config"].get("setting") == "pseudo"]
        if not pseudo:
            return self.skip(name, "no ws3_alignment pseudo-population records")
        overlaps = sorted({r["config"]["overlap"] for r in pseudo})
        gate = ws3.gate_b(recs)
        top_arms = sorted({a for r in pseudo for a in r["metrics"]["arms"] if a.startswith("pretrained_M128_top")})
        secondary = {a: ws3.gate_b(recs, arm=a, control=a.replace("pretrained", "random")) for a in top_arms}
        self.decisions[name] = {"gate_b_primary": gate, **{f"gate_b_{a}": v for a, v in secondary.items()}}
        fig, axes = plt.subplots(1, len(overlaps), figsize=(5.4 * len(overlaps), 4.9), sharey=True, squeeze=False)
        floor = -1.0

        def direct(r, arm):
            return ws3._get(r["metrics"]["arms"], arm, "stages", "rotation", "agreement", "direct_r2")

        for ax, ov in zip(axes[0], overlaps):
            rows = [r for r in pseudo if r["config"]["overlap"] == ov]
            partitions = sorted({r["config"]["partition_seed"] for r in rows})
            for c, critic in enumerate(ws3.CRITICS):
                for rule, ls, marker in (("select", "-", "o"), ("top", "--", "s")):
                    arms = []
                    for M in ws3.MS:
                        if rule == "select":
                            arm = f"{critic}_M{M}"
                        else:
                            arm = next((a for a in rows[0]["metrics"]["arms"] if a.startswith(f"{critic}_M{M}_top")), None)
                        if arm and arm in rows[0]["metrics"]["arms"]:
                            arms.append((M, arm))
                    if not arms:
                        continue
                    per_part = np.array([[np.median([direct(r, arm) for r in rows if r["config"]["partition_seed"] == p])
                                          for M, arm in arms] for p in partitions])
                    Ms = np.array([M for M, _ in arms], float)
                    for row in per_part:
                        ax.plot(Ms, np.maximum(row, floor), marker, markersize=3.5, color=SERIES[c], alpha=0.45,
                                linestyle="none")
                    label = f"{critic} critic, " + ("select-then-refine" if rule == "select" else "top-4 refine-then-select")
                    ax.plot(Ms, np.maximum(np.median(per_part, axis=0), floor), color=SERIES[c], linestyle=ls,
                            marker=marker, markersize=8, linewidth=2 if rule == "select" else 1.5, label=label)
            ax.axhline(ws3.GATE_R2, color=INK_2, linestyle="--", linewidth=1)
            ax.axhline(ws3.CONTROL_R2, color=INK_2, linestyle=":", linewidth=1)
            ax.axhline(0, color=INK_2, linewidth=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(ws3.MS), [str(m) for m in ws3.MS])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel("M = Haar-random candidate rotations scored")
            title = f"overlap {ov:g} ({len(partitions)} partition{'s' if len(partitions) > 1 else ''})"
            if ov == 0:
                title += (f"\nGate B (M=128, select-then-refine): {gate['verdict']} "
                          f"({gate['n_partitions_pass']}/3 ≥ {ws3.GATE_R2})")
                for a, v in secondary.items():
                    title += f"\nsecondary {a.split('_')[-1]}: {v['verdict']} ({v['n_partitions_pass']}/3)"
            ax.set_title(title, fontsize=10)
        ax0 = axes[0, 0]
        ax0.set_ylabel("direct latent R² vs simultaneous source latents\n(rotation stage, test split)")
        ax0.set_ylim(floor - 0.08, 1.08)
        ax0.annotate(f"gate {ws3.GATE_R2}", (1, ws3.GATE_R2), xytext=(2, 3), textcoords="offset points",
                     fontsize=8, color=INK_2)
        ax0.annotate(f"random-critic ceiling {ws3.CONTROL_R2}", (1, ws3.CONTROL_R2), xytext=(2, 3),
                     textcoords="offset points", fontsize=8, color=INK_2)
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
        n_seeds = len({r["config"]["seed"] for r in pseudo})
        self.save(fig, name, "can the frozen source critic select the orientation?",
                  f"Pseudo-populations from indy_20160627_01 (sorted units, corrected pipeline): units split into "
                  f"source P1 and target P2 sharing the given fraction of units; recorded simultaneously, so the "
                  f"source latents at the same time bins are ground truth. Read-in z = C·Q·S⁻¹P(x − m) + μ from the "
                  f"target's own whitened top-32 PCs, colored to the source latent moments (every Q matches the "
                  f"source mean and covariance on train); M Haar-random Q are scored by the frozen critic's bound "
                  f"on the target's UNLABELED train windows, the best is rotation-refined against the same critic "
                  f"(600 steps). Pretrained = the source model's critic; random = a matched untrained critic "
                  f"(selects and refines). Dashed = secondary arm (refine the 4 best starts, keep the best refined "
                  f"bound). Metric: direct latent R² (variance-weighted, no alignment fitted) of target vs source "
                  f"test latents, a latent-agreement readout, not behavior. Small markers: seed-median per partition; "
                  f"lines: median over partitions. Decision (ws3_alignment.gate_b, overlap 0, M=128): seed-median ≥ "
                  f"{ws3.GATE_R2} in ≥ 2 of 3 partitions AND random-critic selector < {ws3.CONTROL_R2} in every "
                  f"partition. {n_seeds} seeds per partition; values below {floor:g} drawn at {floor:g}.")

    def ws3_side180_figure(self):
        name = "figD2_ws3_side180"
        ws3 = load_script("ws3_alignment")
        if not (self.results / ws3.BASIN_EXPERIMENT).exists():
            return self.skip(name, f"no {ws3.BASIN_EXPERIMENT} records")
        recs = self.records(ws3.BASIN_EXPERIMENT)
        if not recs:
            return self.skip(name, f"no {ws3.BASIN_EXPERIMENT} records")
        summary = quiet(ws3.summarize_basin180, recs)
        self.decisions[name] = summary
        from basin_radius import RECOVERED_R2, SIDE_STARTS
        rows = [x for r in recs for x in r["metrics"]["latent_level"]]
        cats = [(label, label, None) for label, _, _ in SIDE_STARTS]
        cats += [(f"haar, det {d:+.0f}", "haar", d) for d in (1.0, -1.0)]
        fig, ax = plt.subplots(figsize=(13, 4.8))
        x = np.arange(len(cats))
        w = 0.38
        for k, critic in enumerate(("pretrained", "random")):
            vals, ns = [], []
            for label, start, det in cats:
                if det is None:
                    v = summary["recovery"].get(f"{start}|{critic}")   # the summarizer's own fraction
                    n = sum(1 for r in rows if r["start"] == start and r["critic"] == critic)
                else:   # Haar split by determinant: the same fraction summarize_basin180 prints
                    sel = [r for r in rows if r["start"] == "haar" and r["critic"] == critic
                           and r["initial_det"] == det]
                    v = float(np.mean([r["direct_r2_vs_identity"] >= RECOVERED_R2 for r in sel])) if sel else None
                    n = len(sel)
                vals.append(np.nan if v is None else v)
                ns.append(n)
            bars = ax.bar(x + (k - 0.5) * (w + 0.02), np.nan_to_num(vals), w, color=SERIES[k],
                          label=f"{critic} critic")
            bar_labels(ax, bars, [0.0 if np.isnan(v) else v for v in vals], fmt="{:.0%}")
        ax.axhline(0.9, color=INK_2, linestyle="--", linewidth=1)
        ax.axhline(0.5, color=INK_2, linestyle=":", linewidth=1)
        right = len(cats) - 0.5
        ax.annotate("≥ 90% required at 150°", (right, 0.9), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=INK_2, ha="right")
        ax.annotate("< 50% required at 165–180°", (right, 0.5), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=INK_2, ha="right")
        ax.set_xlim(-0.6, right + 0.1)
        ax.axvspan(-0.5, 2.5, color=SERIES[0], alpha=0.06, linewidth=0)
        ax.set_xticks(x, [side_label(label) for label, _, _ in cats], fontsize=8)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel(f"fraction recovered\n(direct R² vs identity ≥ {RECOVERED_R2})")
        ax.set_title(f"Side hypothesis (shaded = primary cells): {summary['verdict']}")
        ax.legend(loc="upper right", fontsize=9, ncol=2)
        per_cell = sum(1 for r in rows if r["start"] == SIDE_STARTS[0][0] and r["critic"] == "pretrained")
        self.save(fig, name, "basin side test: one rotation plane near 180°",
                  f"Source CPIC on all units of indy_20160627_01 (corrected pipeline), one model per seed "
                  f"({len(recs)} seeds). An orthogonal map on the source's own training latents is optimized to "
                  f"maximize the frozen critic's InfoNCE, starting from a controlled rotation: one plane at 150/165/"
                  f"180° (others 0, the pre-registered primary cells), all planes at 120/150/180°, a single "
                  f"reflection, or a Haar-random start (split by its determinant: det −1 cannot be reached by "
                  f"rotation). Recovered = direct R² of mapped vs original test latents ≥ {RECOVERED_R2}. Latent-level "
                  f"identifiability only; no behavior. Rule (ws3_alignment.summarize_basin180): recovery < 50% at 165° "
                  f"and 180° and ≥ 90% at 150°, one plane, pretrained critic. Bars: fraction of starts × seeds "
                  f"pooled; n = {per_cell} runs per bar; no error bars.")

    # -- E. WS4 masking ------------------------------------------------------------------------
    def ws4_figure(self):
        name = "figE_ws4_masking"
        ws4 = load_script("ws4_masking")
        recs = self.records(ws4.EXPERIMENT) if (self.results / ws4.EXPERIMENT).exists() else []
        if not recs:
            return self.skip(name, f"no {ws4.EXPERIMENT} records")
        s = ws4.summarize_records(recs)
        self.decisions[name] = s
        curves = s["curves"]["frozen_velocity"]
        datasets = [d for d in ws4.DATASETS if d in curves]
        arms = [a for a in ("none", "iid", "grouped", "iid_p25") if any(a in curves[d] for d in datasets)]
        color = {a: SERIES[i] for i, a in enumerate(("none", "iid", "grouped", "iid_p25"))}
        arm_label = {"none": "no dropout", "iid": "iid unit dropout, p~U(0,.5)",
                     "grouped": "electrode dropout, p~U(0,.5)", "iid_p25": "iid unit dropout, p=0.25"}
        title = {"perich": "Perich–Miller, monkey C (PRIMARY)", "indy": "Indy", "loco": "Loco"}
        fig, axes = plt.subplots(2, len(datasets), figsize=(5.6 * len(datasets), 9.0), squeeze=False)
        fig.subplots_adjust(hspace=0.45)
        primary = s["comparisons"]["primary"]["iid_vs_none_frozen_vel_iid25"]

        def iqr(pts):
            """Asymmetric error bars: median to the 25th and 75th percentiles across sessions."""
            return [[e["median"] - e["q25"] for e in pts], [e["q75"] - e["median"] for e in pts]]
        for j, d in enumerate(datasets):
            ax_top, ax_bot = axes[0, j], axes[1, j]
            n_sess = 0
            for arm in arms:
                entries = curves[d].get(arm, [])
                clean = [e for e in entries if e["kind"] == "clean"]
                n_sess = max([n_sess] + [e["n_sessions"] for e in entries])
                for kind, ls in (("iid", "-"), ("grouped", "--")):
                    pts = clean + sorted([e for e in entries if e["kind"] == kind and
                                          any(np.isclose(e["level"], lv) for lv in ws4.LEVELS)], key=lambda e: e["level"])
                    if len(pts) > 1:
                        ax_top.errorbar([e["level"] for e in pts], [e["median"] for e in pts],
                                        yerr=iqr(pts), color=color[arm], linestyle=ls,
                                        marker="o", markersize=6, capsize=2, linewidth=1.8)
                pts = clean + sorted([e for e in entries if e["kind"] == "iid"], key=lambda e: e["level"])
                if len(pts) > 1:
                    ax_bot.errorbar([e["level"] for e in pts], [e["median"] for e in pts],
                                    yerr=iqr(pts), color=color[arm], marker="o",
                                    markersize=6, capsize=2, linewidth=1.8)
            sub = sorted([e for e in curves[d].get("subset", [])], key=lambda e: e["level"])
            if sub:
                ax_bot.errorbar([e["level"] for e in sub], [e["median"] for e in sub], yerr=iqr(sub),
                                color=INK_2, marker="s", markersize=8, markerfacecolor=SURFACE, markeredgewidth=2,
                                linestyle=":", capsize=2)
            c = primary.get(d)
            verdict = ("no paired sessions" if c is None else
                       f"iid − none at 25% iid: Δ>0 in {c['n_positive']}/{c['n_sessions']}, "
                       f"Wilcoxon {p_text(c['wilcoxon_p']) if c['wilcoxon_p'] is not None else 'n/a (n<10)'}"
                       f"\nverdict: {VERDICT[c['verdict']]}")
            ax_top.axvline(0.25, color=GRID_COLOR, linewidth=6, zorder=0)
            ax_top.set_title(f"{title.get(d, d)}, n = {n_sess} sessions\n{verdict}", fontsize=10)
            ax_top.set_xticks([0, *ws4.LEVELS], ["0", "10%", "25%", "50%"])
            ax_top.set_xlabel("fraction of units missing (zero-filled, train+test)")
            ax_bot.set_xticks([0, *ws4.LEVELS, *ws4.CURVE_LEVELS], ["0", "10", "25", "50", "75", "90"])
            ax_bot.set_xlabel("% of units missing (iid masks)")
            ax_bot.set_title(f"{title.get(d, d).split(' (')[0]}: redundancy curve", fontsize=10)
            for ax in (ax_top, ax_bot):
                ax.axhline(0, color=INK_2, linewidth=0.8)
        axes[0, 0].set_ylabel("frozen decoder R² (cursor velocity)\nmasked test latents")
        axes[1, 0].set_ylabel("frozen decoder R² (cursor velocity)")
        handles = [Line2D([], [], color=color[a], marker="o", label=arm_label[a]) for a in arms]
        handles += [Line2D([], [], color=INK_2, linestyle="-", label="iid unit masks"),
                    Line2D([], [], color=INK_2, linestyle="--", label="whole-electrode masks")]
        axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
                           title="training arm / evaluation mask", title_fontsize=8)
        axes[1, -1].legend(handles=[Line2D([], [], color=INK_2, marker="s", markerfacecolor=SURFACE, linestyle=":",
                                           label="retrained on kept units only\n(no-dropout 'subset' ceiling)")],
                           loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
        self.save(fig, name, "within-session masking: does dropout training make the latents robust?",
                  f"One session at a time, sorted M1 units passing the train-split 0.5 Hz filter (Perich–Miller "
                  f"monkey C center-out = pre-registered primary dataset; Indy dev and Loco = replications, never "
                  f"pooled). CPIC benchmark recipe (DCA init on the clean train split), training arms differ only in "
                  f"zero-fill dropout masks (one per minibatch, CPIC's own mechanism). Evaluation masks zero-fill the "
                  f"same units in train and test (iid units, or whole electrodes until ≥ the target count), 5 masks "
                  f"per level shared by every arm and seed. Metric: decoder fit on the model's CLEAN train latents, "
                  f"applied unchanged to MASKED test latents, cursor velocity R² at offsets 5/10/15 (primary; a "
                  f"within-session frozen-decoder readout of coordinate stability, not cross-session transfer). Top: "
                  f"the pre-registered grid (shaded: 25% iid, the primary cell). Decision (ws4_masking."
                  f"summarize_records): iid − none at 25% iid missing, Δ > 0 in ≥ 75% of sessions AND Wilcoxon p < "
                  f"0.05 (≥ 10 sessions), per dataset. Bottom: iid masks extended to 90% (descriptive), with the "
                  f"no-dropout model retrained on only the kept units (information remaining). Points: MEDIAN over "
                  f"sessions of seed means (masks averaged first); error bars span the 25th–75th percentiles across "
                  f"sessions. Medians, not means: Loco's loco_20170216_02 has almost no cursor movement in its test "
                  f"segment (clean R² about −47), which alone sets Loco's mean (−2.96). The verdicts are paired "
                  f"Wilcoxon tests on per-session Δ and do not depend on this display choice.")

    # -- F. WS5 --------------------------------------------------------------------------------
    def ws5_predictor_figure(self):
        name = "figF_ws5_predictor"
        ws5 = load_script("ws5_replication")
        exp = ws5.EXPERIMENTS["indy"]
        recs = self.records(exp) if (self.results / exp).exists() else []
        if not recs:
            return self.skip(name, f"no {exp} records")
        d = ws5.design()["predictor"]
        runs = [r["metrics"] for r in recs]
        complete, missing = ws5.complete_targets(runs, d["source"], d["targets"])
        if len(complete) < 4:
            return self.skip(name, f"{len(complete)} complete targets (< 4)")
        rates_dir = self.results / ws5.RATES_SUBDIR
        block = quiet(ws5.predictor_block, [r for r in runs if r["target_session"] in complete], rates_dir,
                      d["source"], complete, "5a")
        self.decisions[name] = {"complete": complete, "missing": missing, "tests": block}
        predictors = (("critic_bound_zero_shot", "zero-shot bound under A's frozen critic (nats)", lambda r: r["critic_bound_zero_shot"]),
                      ("rate_correlation", "train-split electrode-rate correlation, A vs B", lambda r: r["rate_correlation"]),
                      ("neg_abs_days", "−|days apart| (closer sessions right)", lambda r: -abs(r["days_apart"])))
        metrics = (ws5.PREDICTOR_PRIMARY, "velocity")
        fig, axes = plt.subplots(len(metrics), 3, figsize=(16, 4.4 * len(metrics)), squeeze=False)
        fig.subplots_adjust(wspace=0.25, hspace=0.55)
        for i, metric in enumerate(metrics):
            b = block[metric]
            rows = b["rows"]
            for j, (key, xlabel, fn) in enumerate(predictors):
                ax = axes[i, j]
                usable = [r for r in rows if fn(r) is not None]
                if not usable:
                    ax.set_title("no data", fontsize=10)
                    continue
                xs, ys = [fn(r) for r in usable], [r["zero_shot_r2"] for r in usable]
                ax.plot(xs, ys, "o", markersize=8, color=SERIES[0], markeredgecolor=SURFACE, markeredgewidth=0.8)
                for r in usable:  # Jun 30, the Nov 9 outlier, with a leader line
                    if r["target"] == ws5.JUN30:
                        ax.plot(fn(r), r["zero_shot_r2"], "o", markersize=11, markerfacecolor="none",
                                markeredgecolor=INK, markeredgewidth=1.5)
                        ax.annotate("Jun 30", (fn(r), r["zero_shot_r2"]), xytext=(18, -16), textcoords="offset points",
                                    fontsize=8, color=INK_2, arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.7))
                t = b["tests"].get(f"zero_shot_r2 ~ {key}")
                ax.set_title(f"Spearman ρ = {fmt_r(t['rho'])}, {p_text(t['p'])}, n = {t['n_sessions']}"
                             if t else "n < 4", fontsize=10)
                ax.set_xlabel(xlabel)
                ax.axhline(0, color=INK_2, linewidth=0.8)
            role = "PRIMARY (Nov 9 replication)" if metric == ws5.PREDICTOR_PRIMARY else "secondary"
            readout = "re-std. position" if metric == "position_restandardized" else "velocity"
            axes[i, 0].set_ylabel(f"zero-shot frozen decoder R²\n({readout})")
            axes[i, 1].annotate(f"{readout}, {role}: verdict {VERDICT[b['verdict']]}", (0.5, 1.2),
                                xycoords="axes fraction", ha="center", fontsize=11, fontweight="bold")
        miss = f" Missing or incomplete targets (listed, never dropped): {', '.join(missing)}." if missing else ""
        self.save(fig, name, "does a neural-only quantity predict zero-shot transfer? (n = 27)",
                  f"Indy, source {d['source']} -> {len(complete)} dev-pool targets with all 3 seeds (lockbox excluded), "
                  f"Nov 9 run_pair unchanged (electrode representation, plain source, benchmark CPIC with the "
                  f"original critic). One point per target session, seeds averaged first (transfer_sessions."
                  f"cross_session_table). y: the source's frozen decoder on the target's test latents, zero-shot (A's "
                  f"model, target's own centering). Predictors use no behavior: the zero-shot InfoNCE bound of target "
                  f"test latents under A's frozen critic (mean latents), the Pearson correlation of train-split "
                  f"electrode rates on A's kept electrodes, and −|days apart|. Spearman ρ with two-sided p from 20,000 "
                  f"permutations. Pre-registered rule, Nov 9 unchanged (transfer_sessions.predictor_tests via "
                  f"ws5_replication.predictor_block): critic-bound ρ > 0, p < 0.05, and |ρ| above both controls. Top "
                  f"row: re-standardized position, the 5a primary because it replicates a test declared in position; "
                  f"bottom row: velocity (§0.5 primary elsewhere), secondary here. Ringed: indy_20160630_01. No error "
                  f"bars: each point is a session mean over 3 seeds, and the uncertainty of the claim is the "
                  f"permutation p, with sessions as the unit.{miss}")

    def ws5_loco_figure(self):
        name = "figF2_ws5_loco_gate3"
        ws5 = load_script("ws5_replication")
        from transfer_sessions import session_date
        exp = ws5.EXPERIMENTS["loco"]
        recs = self.records(exp) if (self.results / exp).exists() else []
        d = ws5.design()["loco"]
        runs = [r["metrics"] for r in recs if r["metrics"]["source_session"] == d["source"]]
        if not runs:
            return self.skip(name, f"no {exp} records from {d['source']}")
        complete, missing = ws5.complete_targets(runs, d["source"], d["targets"])
        runs = [r for r in runs if r["target_session"] in complete]
        if not complete:
            return self.skip(name, "no Loco target has all 3 seeds")
        metrics = (ws5.LOCO_PRIMARY, ws5.PREDICTOR_PRIMARY)
        readings = {m: ws5.gate3_reading(runs, complete, m) for m in metrics}
        self.decisions[name] = {"complete": complete, "missing": missing, "gate3": readings}
        targets = sorted(complete, key=session_date)
        source = session_date(d["source"])
        arms = [("zero_shot_target_norm", "zero-shot", "o", SERIES[0]),
                ("refine_pretrained", "refined: pretrained critic", "s", SERIES[1]),
                ("refine_fresh", "refined: fresh critic", "D", SERIES[2]),
                ("refine_pretrained_shuffled", "refined: pretrained critic, time-shuffled B", "^", SERIES[3]),
                ("refine_random", "refined: random critic", "v", NEUTRAL)]
        fig, axes = plt.subplots(len(metrics), 1, figsize=(13, 5.0 * len(metrics)), squeeze=False)
        fig.subplots_adjust(hspace=0.62)
        x = np.arange(len(targets))
        dodge = np.linspace(-0.3, 0.3, len(arms))
        n_clipped = 0
        for ax, metric in zip(axes[:, 0], metrics):
            stats = {arm: [nov9.mean_sd([r["arms"][arm]["frozen_source_decoder"][metric]["r2_mean"]
                                         for r in runs if r["target_session"] == t]) for t in targets]
                     for arm, *_ in arms}
            refit = [np.mean([r["arms"]["target_specific_cpic"]["refit_probe"][metric]["r2_mean"]
                              for r in runs if r["target_session"] == t]) for t in targets]
            means = [m for v in stats.values() for m, _ in v]
            # One broken session reaches R² of -10^3; an axis floor keeps every other session readable.
            floor = LOCO_FLOOR if min(means) < LOCO_FLOOR else min(means) - 0.05
            highest = max(max(m + e for v in stats.values() for m, e in v if m >= floor), max(refit))
            for k, (arm, label, marker, color) in enumerate(arms):
                ms = np.array([m for m, _ in stats[arm]])
                es = np.array([e for _, e in stats[arm]])
                ok = ms >= floor
                ax.errorbar((x + dodge[k])[ok], ms[ok], yerr=es[ok], fmt=marker, markersize=8, color=color,
                            capsize=2, label=label)
                for xi, m in zip((x + dodge[k])[~ok], ms[~ok]):
                    ax.plot(xi, floor, marker, markersize=8, color=color, markeredgecolor=INK,
                            markeredgewidth=0.8)
                    ax.annotate(f"{m:+.0f}" if abs(m) >= 100 else f"{m:+.3g}", (xi, floor), xytext=(0, -8),
                                textcoords="offset points", ha="center", va="top", fontsize=6.5, color=INK_2,
                                rotation=90)
                n_clipped += int((~ok).sum())
            ax.plot(x, refit, "_", markersize=28, markeredgewidth=2.5, color=INK_2,
                    label="decoder refit on B alone (reference)")
            ax.axhline(0, color=INK_2, linewidth=0.8)
            ax.axhline(floor, color=INK_2, linewidth=0.6, linestyle=":")
            ax.set_ylim(floor - 0.3 * (highest - floor), highest + 0.08 * (highest - floor))
            dates = [session_date(t) for t in targets]
            ax.set_xticks(x, [f"{dt:%b} {dt.day}, {dt.year}{' †' if t in LOCO_DIAGNOSED else ''}\n"
                              f"{(dt - source).days:+d} days" for t, dt in zip(targets, dates)], fontsize=9)
            rd = readings[metric]
            short_name = {"refine_random": "random", "refine_fresh": "fresh", "zero_shot_target_norm": "zero-shot",
                          "refine_pretrained_shuffled": "shuffled"}
            counts = " · ".join(f"vs {short_name.get(c, c)} {rd['controls'][c]['n_positive']}/{rd['controls'][c]['n']}"
                                for c in ws5.GATE3_WS5)
            role = "PRIMARY" if metric == ws5.LOCO_PRIMARY else "secondary (Nov 9 Indy readout)"
            readout = "cursor velocity" if metric == "velocity" else "re-standardized cursor position"
            ax.set_ylabel(f"A's frozen decoder R² on B\n({readout})")
            ax.set_title(f"{readout}, {role}\nrefined (pretrained critic) > control in: {counts}\n"
                         f"Nov 9 core rule (random, fresh): {'PASS' if rd['core_pass'] else 'FAIL'} · "
                         f"WS5 rule (+ zero-shot, shuffled): {'PASS' if rd['ws5_pass'] else 'FAIL'}"
                         + ("" if not missing else f" · PROVISIONAL ({len(missing)} missing)"), fontsize=10)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5)
        miss = f" Missing or excluded targets: {', '.join(missing)}." if missing else ""
        diag = "".join(f" † {t}: {why}." for t, why in LOCO_DIAGNOSED.items() if t in targets)
        clip = (f" {n_clipped} seed-mean value(s) below R² = {LOCO_FLOOR:g} are drawn at the dotted floor with "
                f"the true value printed and no error bar." if n_clipped else "")
        self.save(fig, name, "Gate 3 replication on a second monkey (Loco)",
                  f"Loco (Sabes/O'Doherty), M1 array only, source {d['source']} (the earliest session, chosen by name) "
                  f"-> {len(targets)} Loco targets with all 3 seeds, Nov 9 run_pair unchanged (electrode "
                  f"representation; physical, not cellular, correspondence). Points: A's linear decoder (fit on A "
                  f"latents and A behavior, never refit) on each target's test latents, the transfer readout. "
                  f"Zero-shot = A's frozen model, target's own centering; refined = read-in initialized from A's "
                  f"encoder, trained on unlabeled B against A's frozen critic, a matched random critic, a fresh "
                  f"jointly trained critic, or A's critic with every electrode of B circularly time-shifted. Grey "
                  f"bars: refit probe of a CPIC trained on B alone (representation content of B, a reference, not a "
                  f"ceiling). Rule (ws5_replication.gate3_reading): seed-mean refined-pretrained minus control > 0 in "
                  f"EVERY target, against random and fresh (Nov 9 core) and additionally zero-shot and shuffled (WS5 "
                  f"rule, required for 'replicates'); sign counts shown per control. Mean ± 1 SD over 3 seeds per "
                  f"session (within-session variability only; sessions are the unit of the rule).{clip}{diag}{miss}")

    # -- G. WS6 ----------------------------------------------------------------------------------
    def ws6_figure(self):
        name = "figG_ws6_speedup"
        if not self.ws6_dir.exists():
            return self.skip(name, f"no {self.ws6_dir}")
        ws6 = load_script("ws6_benchmark")
        rows = ws6.load_rows(self.ws6_dir)
        table = ws6.pipeline_table(rows)
        micro = [r for r in rows if r.get("kind") == "critic_microbench"]
        if not table and not micro:
            return self.skip(name, f"no WS6 benchmark JSON in {self.ws6_dir}")
        self.decisions[name] = {"pipeline": table, "critic_microbench": micro}
        ncols = int(bool(table)) + int(bool(micro))
        fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 4.8), squeeze=False,
                                 gridspec_kw={"width_ratios": [1.6, 1][:ncols]})
        col = 0
        if table:
            ax = axes[0, col]
            col += 1
            phases = [("data", "data loading"), ("dca", "DCA init"), ("train", "CPIC training"), ("eval", "evaluation")]
            y = np.arange(len(table))[::-1]
            left = np.zeros(len(table))
            for k, (key, label) in enumerate(phases):
                vals = np.array([t["seconds"].get(key, 0.0) for t in table])
                ax.barh(y, vals, 0.6, left=left, color=SERIES[k], label=label, edgecolor=SURFACE, linewidth=2)
                left += vals
            for yy, t, total in zip(y, table, left):
                sp = t["train_speedup"]
                ax.annotate(f"{total:.0f} s · training ×{sp:.2f}" if np.isfinite(sp) else f"{total:.0f} s",
                            (total, yy), xytext=(4, -3), textcoords="offset points", fontsize=8, color=INK_2)
            ax.set_yticks(y, [f"{t['arm']} ({t['device']})\n" + ("exact" if t["exact_vs_legacy"] else "NOT exact")
                              for t in table], fontsize=8)
            ax.set_xlim(right=left.max() * 1.35)
            ax.set_xlabel("wall time (s), legacy m1_scaling_benchmark pipeline, one seed")
            ax.set_title("Per-phase wall time; speedup = legacy train s / arm train s, same device")
            ax.legend(loc="lower right", fontsize=8)
        if micro:
            ax = axes[0, col]
            x = np.arange(len(micro))
            w = 0.38
            for k, impl in enumerate(("concat", "factorized")):
                vals = [m["results"][impl]["ms_per_fwd_bwd"] for m in micro]
                bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=SERIES[k], label=f"{impl} critic")
                bar_labels(ax, bars, vals, fmt="{:.1f}")
            ax.set_xticks(x, [f"{m['device']}{' +tf32' if m['tf32'] else ''}\n×{m['results']['speedup']:.2f}, "
                              f"max |Δscore| {m['results']['max_abs_score_diff']:.0e}" for m in micro], fontsize=8)
            ax.set_ylabel("ms per forward + backward")
            ax.set_title("Critic microbenchmark (B=512, 128→256)")
            nov9.legend_in_headroom(ax, ncol=2, top=max(m["results"]["concat"]["ms_per_fwd_bwd"] for m in micro) * 1.35)
        self.save(fig, name, "exact, parity-tested CPIC speedups",
                  f"indy_20160627_01, the legacy m1_scaling_benchmark pipeline (run_analysis_cpic, ydim 32, T 4, 10 "
                  f"epochs, DCA init with 5 restarts) timed by phase with device synchronization "
                  f"(ws6_benchmark.pipeline_table, the same numbers its --summarize prints). legacy = original code "
                  f"paths; ws6 = factorized critic + vectorized batches, exact up to float32 summation order (parity "
                  f"tests in tests/test_ws6_parity.py); ws6-gpu-noise samples latent noise on the GPU (same "
                  f"distribution, different draws: NOT bit-reproducible); +tf32 allows TF32 matmuls (NOT exact). "
                  f"Right: the critic forward + backward alone at the benchmark shape, mean over timed iterations "
                  f"after warm-up, with the max absolute difference between the two critics' scores. Single runs, no "
                  f"error bars; timings vary with node load.")

    # -- H. Lockbox ------------------------------------------------------------------------------
    def lockbox_figure(self):
        name = "figH_lockbox"
        if not (HERE / "lockbox_eval.py").exists():
            return self.skip(name, "experiments/nov23/lockbox_eval.py is not in this checkout")
        lockbox_eval = load_script("lockbox_eval")
        box_dir = self.results / lockbox_eval.EXPERIMENT
        box = self.records(lockbox_eval.EXPERIMENT) if box_dir.exists() else []
        if not box:
            return self.skip(name, f"no {lockbox_eval.EXPERIMENT} records (the lockbox is evaluated once)")
        ws2 = load_script("ws2_scaling")
        dev = self.records(ws2.EXPERIMENT) if (self.results / ws2.EXPERIMENT).exists() else []
        s = lockbox_eval.summarize_lockbox(box, dev)
        self.decisions[name] = s
        rules = s["rules"]["velocity"]
        flagged = {n for n, f in s["rules"]["degenerate"].items() if f}
        ratio = s["rules"]["velocity_sd_ratio"]
        n_seeds = len({r["config"]["seed"] for r in box})
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.15, 1.3, 0.8]})
        fig.subplots_adjust(wspace=0.32)

        def rule_text(key):
            v = rules[key]["valid_sessions"]
            return (f"{v['n_positive']}/{v['n_sessions']} > 0 (need {v['min_positive_required']})\n"
                    f"sign {p_text(v['sign_test_p'])}\n{VERDICT[rules[key]['verdict']]}")

        def column(ax, x, values, color, floor, ceil):
            """Valid sessions filled; the flagged session hollow; values outside [floor, ceil] drawn at the
            edge (▼ / ▲) with the true value printed."""
            names = list(values)
            xs = x + jitter(len(names), 0.12, seed=int(x * 10))
            clipped = []
            for xi, n in zip(xs, names):
                y = values[n]
                hollow = n in flagged
                style = dict(markersize=7, markeredgewidth=1.2 if hollow else 0.8,
                             markerfacecolor="none" if hollow else color,
                             markeredgecolor=color if hollow else SURFACE, color=color)
                if y < floor or y > ceil:
                    edge = floor if y < floor else ceil
                    ax.plot(xi, edge, "v" if y < floor else "^", **style)
                    clipped.append((xi, edge, y))
                else:
                    ax.plot(xi, y, "o", alpha=0.85, **style)
            valid = np.array([values[n] for n in names if n not in flagged])
            if len(valid):
                m, e = mean_sem(valid)
                ax.errorbar(x + 0.3, m, yerr=e, fmt="_", markersize=20, markeredgewidth=3, color=INK, capsize=3)
            for xi, edge, y in clipped:
                ax.annotate(f"{y:+.2f}", (xi, edge), xytext=(0, 7 if edge == floor else -12),
                            textcoords="offset points", ha="center", fontsize=7, color=INK_2)
            return len(clipped)

        def deltas_floor(keys):
            vals = [d for k in keys for n, d in rules[k]["delta"].items() if n not in flagged]
            lo, hi = min(vals + [0.0]), max(vals + [0.0])
            return lo - 0.35 * (hi - lo), hi + 0.12 * (hi - lo)

        # Left: absolute R², dev evaluation sessions next to the lockbox (L1 is the lockbox zero-shot column).
        ax = axes[0]
        cols = [("dev_k_all", "zero_shot", "dev\nzero-shot", SERIES[0]),
                ("lockbox", "zero_shot", "LOCKBOX\nzero-shot", SERIES[1]),
                ("dev_k_all", "refined", "dev\nrefined", SERIES[0]),
                ("lockbox", "refined", "LOCKBOX\nrefined", SERIES[1])]
        valid_abs = [v for part, key, _, _ in cols for n, v in s[part][key].items() if n not in flagged]
        floor_abs = min(-0.15, min(valid_abs) - 0.05)
        n_clip = 0
        for i, (part, key, _, color) in enumerate(cols):
            n_clip += column(ax, i, s[part][key], color, floor_abs, max(valid_abs) + 0.03)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_ylim(floor_abs - 0.03, max(valid_abs) + 0.12)
        ax.set_xticks(range(len(cols)), [f"{lbl}\n(n = {len(s[p][k])})" for p, k, lbl, _ in cols], fontsize=8)
        ax.set_xlim(-0.5, len(cols) - 0.2)
        ax.annotate("L1: " + rule_text("L1_zero_shot_positive").replace("\n", " · ", 1), (1, max(valid_abs) + 0.1),
                    ha="center", va="top", fontsize=7.5, color=INK_2)
        ax.set_ylabel("frozen pooled decoder R²\n(cursor velocity, test split)")
        ax.set_title("Absolute R²: dev evaluation sessions vs lockbox", fontsize=10)

        # Middle: L2, refined minus zero-shot and minus each control, lockbox sessions.
        l2 = [("L2_refined_vs_zero_shot", "− zero-shot"), ("L2_refined_vs_refine_random", "− random\ncritic"),
              ("L2_refined_vs_refine_fresh", "− fresh\ncritic"),
              ("L2_refined_vs_refine_pretrained_shuffled", "− shuffled\ndynamics")]
        ax = axes[1]
        floor, hi = deltas_floor([k for k, _ in l2])
        for i, (key, _) in enumerate(l2):
            n_clip += column(ax, i, rules[key]["delta"], SERIES[1], floor, hi)
            ax.annotate(rule_text(key), (i, hi + 0.04 * (hi - floor)), ha="center", va="bottom", fontsize=7.5,
                        color=INK_2)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_ylim(floor - 0.05 * (hi - floor), hi + 0.42 * (hi - floor))
        ax.set_xticks(range(len(l2)), ["refined\n" + lbl for _, lbl in l2], fontsize=8)
        ax.set_xlim(-0.5, len(l2) - 0.2)
        ax.set_ylabel("Δ velocity R² (per lockbox session)")
        ax.set_title("L2: critic refinement vs zero-shot and each control", fontsize=10)

        # Right: L3, CPIC zero-shot minus pooled PCA and pooled raw electrodes (same frozen pooled decoder).
        l3 = [(f"L3_cpic_vs_{b}", lbl) for b, lbl in (("pca_pooled", "pooled\nPCA"), ("raw_pooled", "pooled\nraw"))
              if f"L3_cpic_vs_{b}" in rules]
        ax = axes[2]
        if l3:
            floor, hi = deltas_floor([k for k, _ in l3])
            for i, (key, _) in enumerate(l3):
                n_clip += column(ax, i, rules[key]["delta"], SERIES[2], floor, hi)
                ax.annotate(rule_text(key), (i, hi + 0.04 * (hi - floor)), ha="center", va="bottom", fontsize=7.5,
                            color=INK_2)
            ax.set_ylim(floor - 0.05 * (hi - floor), hi + 0.42 * (hi - floor))
            ax.set_xticks(range(len(l3)), ["CPIC −\n" + lbl for _, lbl in l3], fontsize=8)
            ax.set_xlim(-0.5, len(l3) - 0.2)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_ylabel("Δ zero-shot velocity R²")
        ax.set_title("L3: CPIC vs pooled linear readouts", fontsize=10)

        handles = [Line2D([], [], marker="o", linestyle="none", color=SERIES[1], markeredgecolor=SURFACE,
                          label="lockbox session (valid)"),
                   Line2D([], [], marker="o", linestyle="none", color=SERIES[0], markeredgecolor=SURFACE,
                          label="dev evaluation session"),
                   Line2D([], [], color=INK, linewidth=3, label="mean ± SEM, valid sessions")]
        if flagged:
            handles.insert(1, Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                                     markeredgecolor=SERIES[1], color=SERIES[1],
                                     label="flagged: degenerate test segment"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=len(handles), fontsize=8)

        flag_text = ("; ".join(f"{n} (r = {ratio[n]:.2f})" for n in sorted(flagged)) or "none")
        incl = ", ".join(f"{k.split('_', 1)[1] if k.startswith('L1') else k[3:]} "
                         f"{rules[k]['all_sessions']['n_positive']}/{rules[k]['all_sessions']['n_sessions']}"
                         for k in rules)
        clip_note = (f" {n_clip} value(s) outside the axis range are drawn at its edge (▼ / ▲) with the true value "
                     f"printed; "
                     f"means use the true values." if n_clip else "")
        self.save(fig, name, "lockbox: the frozen K=all recipe on never-seen sessions",
                  f"Indy. The three frozen WS2 K=all models (all {len(box[0]['sessions'].get('source', []))} pooled "
                  f"source sessions, seeds 0–2, factorized critic) evaluated ONCE on the {s['lockbox']['n_sessions']} "
                  f"lockbox sessions (drawn from names and dates on Nov 16, never loaded before the evaluation), "
                  f"next to the same models on the {s['dev_k_all']['n_sessions']} WS2 dev evaluation sessions (left "
                  f"only). Same evaluation code (ws2_scaling.evaluate_target) and the same frozen pooled decoder (fit "
                  f"on pooled source train latents, never refit) applied to each session's test latents; cursor "
                  f"velocity R² (primary). Refined = read-in initialized from the pooled encoder and trained on the "
                  f"session's unlabeled train split against the frozen pooled critic; the controls refine against a "
                  f"random critic, a freshly trained critic, or the pretrained critic on time-shuffled data. Pooled "
                  f"PCA (d 32) and pooled raw electrodes are fit once on the same sources and read out by the same "
                  f"frozen pooled-decoder procedure. One dot per session, {n_seeds} seed(s) averaged first. Validity "
                  f"(freeze amendment §3): a session whose test/train velocity SD ratio r < "
                  f"{lockbox_eval.DEGENERATE_SD_RATIO:g} is flagged (hollow) and left out of the counts and means: "
                  f"{flag_text}. Rules L1–L3 (freeze amendment §4) need Δ > 0 in ≥ ⌈{lockbox_eval.FRACTION:g} n⌉ "
                  f"valid sessions; the exact two-sided sign test is reported, not used for the verdict. Counts with "
                  f"the flagged session included: {incl}.{clip_note} Verdicts come from "
                  f"lockbox_eval.summarize_lockbox. Confirmatory of the dev result, reported whatever it shows (PREREG "
                  f"§0.3); the lockbox is now spent.")

    # -- driver ----------------------------------------------------------------------------------
    def build(self, names):
        for _, name, method, _ in FIGURES:
            if name not in names:
                continue
            try:
                getattr(self, method)()
            except Exception as error:  # one malformed result set should not block the others
                plt.close("all")
                self.skipped[name] = f"FAILED: {type(error).__name__}: {error}"
                print(f"FAILED {name}: {type(error).__name__}: {error}")

    def write_captions(self):
        """Merge into captions.md: rendered figures replace their section, others are kept."""
        path = self.out / "captions.md"
        sections = {}
        if path.exists():
            for block in re.split(r"(?m)^(?=## )", path.read_text()):
                m = re.match(r"## (\S+?):", block)
                if m:
                    sections[m.group(1)] = block.rstrip() + "\n"
        sections.update(self.captions)
        order = [n for _, n, _, _ in FIGURES]
        names = sorted(sections, key=lambda n: order.index(n) if n in order else len(order))
        path.write_text("# Nov 23 figure captions\n\n" + "\n".join(sections[n] for n in names))
        print(f"wrote {path}")
        return path


def select(figures):
    """Figure names for CLI arguments: letters (A-H) or full names."""
    names = []
    for arg in figures:
        hits = [n for letter, n, _, _ in FIGURES if arg.upper() == letter or arg == n]
        if not hits:
            raise SystemExit(f"unknown figure {arg!r}; choose from "
                             + ", ".join(f"{letter}/{n}" for letter, n, _, _ in FIGURES))
        names += [h for h in hits if h not in names]
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", help="letters A-H or figure names (default with --all: every one)")
    parser.add_argument("--all", action="store_true", help="render every figure")
    parser.add_argument("--results", default=str(REPO_ROOT / "results" / "nov23"))
    parser.add_argument("--ws6", default=str(REPO_ROOT / "results" / "ws6"))
    parser.add_argument("--out", default=None, help="default: <results>/figures")
    parser.add_argument("--png-only", action="store_true", help="skip the PDF copies")
    args = parser.parse_args(argv)
    if not args.all and not args.figures:
        parser.error("pass --all or at least one figure (letter A-H or name)")
    names = [n for _, n, _, _ in FIGURES] if args.all else select(args.figures)
    figs = Figures(args.results, ws6=args.ws6, out=args.out,
                   formats=("png",) if args.png_only else ("png", "pdf"))
    figs.build(names)
    figs.write_captions()
    if figs.skipped:
        print("skipped: " + "; ".join(f"{n} ({why})" for n, why in figs.skipped.items()))
    return figs


if __name__ == "__main__":
    main()
