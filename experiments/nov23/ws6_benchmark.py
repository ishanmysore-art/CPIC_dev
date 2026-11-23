"""
WS6 benchmark: per-phase wall time and peak memory, before vs after the exact speedups.

It runs the *legacy* m1_scaling_benchmark pipeline itself (``run_analysis_cpic`` from
``experiments/real_data_experiments/real_data_experiment_standard.py``, called with
the same arguments and seeding as that script's ``__main__``) and wraps timers
around its phases:

    data      load_sabes_data(indy_20160627_01.mat) (binning + preprocessing)
    dca       DCA_init (n_init=5)
    train     CPIC.fit, with one entry per epoch
    eval      everything run_analysis_cpic does after fit (encode, linear R^2 at
              offsets 5/10/15, masked-neuron evaluation)

so on ``--device cpu`` it also reproduces the legacy numbers (I_pred 2.18142,
R^2 0.31076 / 0.32278 / 0.27369 for seed 0 on NERSC CPUs).

Arms (``--impl``):
    legacy          the original code paths (concat critic, per-item batches,
                    CPU-sampled noise). Identical to the pre-WS6 code.
    ws6             factorized critic + vectorized batches. Exact (same numbers
                    up to float32 summation order); the default from WS6 on.
    ws6-gpu-noise   ws6 + noise_on_device=True. NOT bit-reproducible against the
                    legacy RNG: same distribution, different samples per seed.
``--tf32`` additionally allows TF32 matmuls on Ampere+ GPUs (NOT exact; report only).

``--critic-microbench`` times only the critic forward+backward at the benchmark shape
(B=512, x_dim=y_dim=128, hidden=256) for both critic implementations.

Usage (from the repo root):
    PYTHONPATH=src python experiments/nov23/ws6_benchmark.py --impl ws6 --device cuda --out results/ws6
    PYTHONPATH=src python experiments/nov23/ws6_benchmark.py --critic-microbench --device cuda --out results/ws6
    PYTHONPATH=src python experiments/nov23/ws6_benchmark.py --summarize results/ws6
"""

import argparse
import contextlib
import importlib.util
import io
import json
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cpic.CPIC import CPIC as BaseCPIC
from cpic.exp_utils import data_util
from cpic.models import ConcatCritic
from cpic.utils import data as data_mod
from cpic.utils.data import PastFutureDataset
from cpic.utils.helpers import DCA_init, resolve_device

REPO = Path(__file__).resolve().parents[2]
LEGACY_SCRIPT = REPO / "experiments" / "real_data_experiments" / "real_data_experiment_standard.py"
DEFAULT_DATA = REPO / "data" / "real_data" / "M1" / "indy_20160627_01.mat"
LEGACY_REFERENCE = {"I_pred": 2.18142, "r2": [0.31076, 0.32278, 0.27369]}  # seed 0, NERSC CPU

# config_m1_scaling_benchmark.ini, as the legacy __main__ resolves it.
CFG = dict(T=4, ydim=32, hidden_dim=256, n_layers=1, beta=1e-3, beta1=1.0, beta2=0.0,
           batch_size=512, epochs=10, lr=1e-3, xdim=109, n_init=5, offsets=[5, 10, 15], win=3,
           mi_params={"estimator_compress": "infonce_upper", "estimator_predictive": "infonce_lower",
                      "critic": "concat", "baseline": "constant"},
           eval_missing_ps=(0.0, 0.1, 0.25, 0.5), eval_mask_reps=3, eval_mask_seed=4242,
           train_mask_seed=10000)


def load_legacy_module():
    spec = importlib.util.spec_from_file_location("real_data_experiment_standard", LEGACY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # its __main__ block does not run on import
    return module


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


class PhaseClock:
    """Wall time and peak memory (GPU allocator peak; process max RSS) per phase."""

    def __init__(self, device):
        self.device = device
        self.phases = {}

    @contextlib.contextmanager
    def phase(self, name):
        cuda = str(self.device).startswith("cuda")
        sync(self.device)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            yield
        finally:
            sync(self.device)
            entry = self.phases.setdefault(name, {"seconds": 0.0})
            entry["seconds"] += time.perf_counter() - start
            if cuda:
                entry["peak_gpu_mb"] = max(entry.get("peak_gpu_mb", 0.0),
                                           torch.cuda.max_memory_allocated() / 2 ** 20)
            entry["max_rss_mb_so_far"] = max_rss_mb()


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2 ** 20 if sys.platform == "darwin" else rss / 2 ** 10  # bytes on macOS, KiB on Linux


def configure(impl, tf32):
    ConcatCritic.factorized = impl != "legacy"
    data_mod.VECTORIZED_BATCHES = impl != "legacy"
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)


def seed_like_legacy_main(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_pipeline(args):
    device = resolve_device(args.device)
    configure(args.impl, args.tf32)
    clock = PhaseClock(device)
    epoch_times, epoch_peaks = [], []
    legacy = load_legacy_module()
    noise_on_device = args.impl == "ws6-gpu-noise"

    seed_like_legacy_main(args.seed)
    with clock.phase("data"):
        M1 = data_util.load_sabes_data(str(args.data))
        X, Y = M1["M1"], M1["cursor"]

    def timed_dca(*a, **kw):
        with clock.phase("dca"):
            if args.skip_dca:  # debug only: random init instead of DCA (not the legacy config)
                return None
            return DCA_init(*a, **kw)

    class TimedCPIC(BaseCPIC):
        """The legacy CPIC, plus per-epoch timing; noise_on_device only for that arm."""

        def __init__(self, **kw):
            super().__init__(noise_on_device=noise_on_device, **kw)

        def fit(self, *a, **kw):
            last = [None]

            def on_epoch(epoch, _model):
                sync(device)
                now = time.perf_counter()
                epoch_times.append(now - last[0])
                if str(device).startswith("cuda"):
                    epoch_peaks.append(torch.cuda.max_memory_allocated() / 2 ** 20)
                last[0] = now

            with clock.phase("train"):
                sync(device)
                last[0] = time.perf_counter()
                return super().fit(*a, epoch_callback=on_epoch, **kw)

    # run_analysis_cpic reads these as module globals, which the legacy __main__ sets
    # (imports, and settings parsed from config_m1_scaling_benchmark.ini with
    # --fixed-epochs). Set the same values; only CPIC/DCA_init gain timers.
    legacy.CPIC, legacy.PastFutureDataset, legacy.DCA_init = TimedCPIC, PastFutureDataset, timed_dca
    legacy.__dict__.update(
        device=device, batch_size=CFG["batch_size"], num_epochs=CFG["epochs"], lr=CFG["lr"],
        num_early_stop=CFG["epochs"] + 1, do_dca_init=True, kernel="Linear", deterministic=False,
        mi_params=dict(CFG["mi_params"]), baseline_params={"hidden_dim": CFG["hidden_dim"]},
        beta_warmup_epochs=0, beta_ramp_epochs=0)

    total_start = time.perf_counter()
    out = io.StringIO()
    with contextlib.redirect_stdout(out if args.quiet else sys.stdout):
        r2, mi, runtime, peak, masked_r2, frozen_r2 = legacy.run_analysis_cpic(
            X, Y, np.array([CFG["T"]]), dim_vals=[CFG["ydim"]], offset_vals=np.array(CFG["offsets"]),
            decoding_window=CFG["win"], n_init=CFG["n_init"], verbose=True, Kernel=None, xdim=CFG["xdim"],
            beta=CFG["beta"], beta1=CFG["beta1"], beta2=CFG["beta2"], good_ts=None, standardize_Y=False,
            regularization_weight=0, predictive_loss="mi", reconstruction_targets=("past",),
            predictive_space="latent", hidden_dim=CFG["hidden_dim"], n_layers=CFG["n_layers"],
            neuron_dropout_p=0.0, neuron_dropout_seed=CFG["train_mask_seed"],
            eval_missing_ps=CFG["eval_missing_ps"], eval_mask_reps=CFG["eval_mask_reps"],
            eval_mask_seed=CFG["eval_mask_seed"], availability_mask=False)
    sync(device)
    pipeline_seconds = time.perf_counter() - total_start
    other = pipeline_seconds - sum(clock.phases[k]["seconds"] for k in ("dca", "train"))
    clock.phases["eval"] = {"seconds": other, "note": "run_analysis_cpic time outside DCA and fit "
                            "(preprocessing ~0; encode, linear R^2, masked-neuron eval)",
                            "max_rss_mb_so_far": max_rss_mb()}
    clock.phases["train"]["per_epoch_seconds"] = epoch_times
    if epoch_peaks:
        clock.phases["train"]["per_epoch_peak_gpu_mb"] = epoch_peaks

    return {
        "impl": args.impl, "tf32": bool(args.tf32), "device": str(device), "seed": args.seed,
        "exact_vs_legacy": args.impl in ("legacy", "ws6") and not args.tf32,
        "skip_dca": bool(args.skip_dca),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        "phases": clock.phases,
        "I_compress": float(mi[0, 0, 0]), "I_pred": float(mi[0, 0, 1]),
        "r2": [float(v) for v in r2[0, :, 0]],
        "legacy_reference_cpu": LEGACY_REFERENCE,
        "legacy_train_runtime_seconds": float(runtime[0, 0]),
    }


def critic_microbench(args):
    device = resolve_device(args.device)
    configure("ws6", args.tf32)
    torch.manual_seed(0)
    B, D, H = 512, CFG["T"] * CFG["ydim"], CFG["hidden_dim"]
    critic = ConcatCritic(D, D, H).to(device)
    x = torch.randn(B, D, device=device, requires_grad=True)
    y = torch.randn(B, D, device=device, requires_grad=True)
    results = {}
    for name, fn in (("concat", critic._forward_concat), ("factorized", critic._forward_factorized)):
        for _ in range(args.warmup):
            fn(x, y).logsumexp(1).mean().backward()
        sync(device)
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(args.iters):
            critic.zero_grad(set_to_none=True)
            fn(x, y).logsumexp(1).mean().backward()
        sync(device)
        entry = {"ms_per_fwd_bwd": 1e3 * (time.perf_counter() - start) / args.iters}
        if str(device).startswith("cuda"):
            entry["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        results[name] = entry
    with torch.no_grad():
        diff = (critic._forward_factorized(x, y) - critic._forward_concat(x, y)).abs().max().item()
    results["max_abs_score_diff"] = diff
    results["speedup"] = results["concat"]["ms_per_fwd_bwd"] / results["factorized"]["ms_per_fwd_bwd"]
    return {"kind": "critic_microbench", "device": str(device), "tf32": bool(args.tf32),
            "shape": {"B": B, "x_dim": D, "y_dim": D, "hidden": H}, "results": results,
            "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None}


def load_rows(folder):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]


def arm_label(r):
    return r["impl"] + ("+tf32" if r["tf32"] else "") + ("+nodca" if r.get("skip_dca") else "")


def pipeline_table(rows):
    """
    One row per pipeline run with the numbers ``summarize`` prints: phase seconds, median
    epoch time, training peak GPU memory and the training speedup over the legacy, non-TF32
    run on the same device (nan if there is none). experiments/nov23/figures.py plots this.
    """
    pipes = [r for r in rows if "phases" in r]
    base = {r["device"]: r for r in pipes if r["impl"] == "legacy" and not r["tf32"]}
    table = []
    for r in pipes:
        ph = r["phases"]
        ref = base.get(r["device"])
        table.append({
            "arm": arm_label(r), "impl": r["impl"], "tf32": bool(r["tf32"]), "device": r["device"],
            "gpu": r.get("gpu"), "exact_vs_legacy": bool(r.get("exact_vs_legacy")),
            "seconds": {k: ph[k]["seconds"] for k in ("data", "dca", "train", "eval") if k in ph},
            "median_epoch_s": float(np.median(ph["train"]["per_epoch_seconds"])),
            "train_peak_gpu_mb": ph["train"].get("peak_gpu_mb", float("nan")),
            "train_speedup": (ref["phases"]["train"]["seconds"] / ph["train"]["seconds"]
                              if ref else float("nan")),
            "I_pred": r["I_pred"], "r2": r["r2"]})
    return table


def summarize(folder):
    rows = load_rows(folder)
    micro = [r for r in rows if r.get("kind") == "critic_microbench"]
    for r in micro:
        res = r["results"]
        print(f"[critic {r['device']} tf32={r['tf32']}] concat {res['concat']['ms_per_fwd_bwd']:.1f} ms, "
              f"factorized {res['factorized']['ms_per_fwd_bwd']:.1f} ms -> {res['speedup']:.2f}x; "
              f"max |score diff| {res['max_abs_score_diff']:.2e}; peak MB "
              f"{res['concat'].get('peak_gpu_mb', float('nan')):.0f} -> "
              f"{res['factorized'].get('peak_gpu_mb', float('nan')):.0f}")
    table = pipeline_table(rows)
    if not table:
        return
    head = (f"{'arm':<22}{'device':<8}{'data s':>8}{'dca s':>8}{'train s':>9}{'s/epoch':>9}{'eval s':>8}"
            f"{'train GPU MB':>13}{'speedup':>9}{'I_pred':>10}  R2 (5/10/15)")
    print(head)
    for t in table:
        s = t["seconds"]
        print(f"{t['arm']:<22}{t['device']:<8}{s['data']:>8.1f}{s['dca']:>8.1f}"
              f"{s['train']:>9.1f}{t['median_epoch_s']:>9.2f}{s['eval']:>8.1f}"
              f"{t['train_peak_gpu_mb']:>13.0f}{t['train_speedup']:>9.2f}{t['I_pred']:>10.5f}  "
              + " ".join(f"{v:.5f}" for v in t["r2"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", choices=("legacy", "ws6", "ws6-gpu-noise"), default="ws6")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tf32", action="store_true", help="allow TF32 matmuls (NOT exact; report only)")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=Path("results/ws6"))
    p.add_argument("--critic-microbench", action="store_true")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--skip-dca", action="store_true",
                   help="debug only (e.g. no DCA package): no DCA init, so NOT the legacy config")
    p.add_argument("--quiet", action="store_true", help="hide the legacy pipeline's own prints")
    p.add_argument("--summarize", type=Path, default=None)
    args = p.parse_args()

    if args.summarize is not None:
        summarize(args.summarize)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.critic_microbench:
        result = critic_microbench(args)
        name = f"critic_{Path(str(result['device'])).name.replace(':', '')}{'_tf32' if args.tf32 else ''}.json"
    else:
        result = run_pipeline(args)
        name = (f"pipeline_{args.impl}{'_tf32' if args.tf32 else ''}{'_nodca' if args.skip_dca else ''}_{str(result['device']).replace(':', '')}"
                f"_seed{args.seed}.json")
    (args.out / name).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "phases"}, indent=2))
    print(f"wrote {args.out / name}")


if __name__ == "__main__":
    main()
