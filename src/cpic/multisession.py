"""
Population-specific read-ins trained against a shared CPIC critic.

The linear CPIC encoder is a per-bin read-in z_t = W x_t; all temporal structure is
scored by the critic. A new neural population (another session, or a disjoint subset of
units) therefore needs its own read-in, and the only object that can carry anything
over from a source population is the critic. ``fit_readin`` trains a new read-in under
one of three matched conditions:

    critic="pretrained"  the source model's critic, frozen        (arm i)
    critic="random"      a freshly initialized critic, frozen     (arm ii: matched control)
    critic="fresh"       a fresh critic trained jointly           (arm iii: no pretraining)

All three use the same read-in initialization, data, optimizer, number of steps and
objective (beta * I_compress - I_predictive), and no behavior.
"""

import copy
import random

import numpy as np
import torch

from .CPIC import CPIC
from .utils.data import PastFutureDataset
from .utils.helpers import DCA_init

# Frozen, pre-registered benchmark settings (config_m1_scaling_benchmark.ini).
BENCHMARK = {"ydim": 32, "T": 4, "beta": 1e-3, "hidden_dim": 256, "batch_size": 512,
             "lr": 1e-3, "epochs": 10, "n_init_dca": 5}
CRITIC_ARMS = ("pretrained", "random", "fresh")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_cpic(xdim, device, cfg=BENCHMARK):
    """Linear stochastic CPIC with the benchmark objective (same kwargs as the legacy script)."""
    T, ydim, hidden = cfg["T"], cfg["ydim"], cfg["hidden_dim"]
    return CPIC(
        ydim=ydim, xdim=xdim, T=T,
        mi_params={"estimator_compress": "infonce_upper", "estimator_predictive": "infonce_lower",
                   "critic": "concat", "baseline": "constant"},
        baseline_params={"hidden_dim": hidden},
        encoder_params={"deterministic": False, "n_layers": 1, "encoder_type": "linear"},
        hidden_dim=hidden, beta=cfg["beta"], beta1=1.0, beta2=0.0, device=device,
        predictive_space="latent", predictive_loss="mi",
        critic_params={"x_dim": T * ydim, "y_dim": T * ydim, "hidden_dim": hidden},
    ).to(device)


def fit_standard(X_train, device, seed, cfg=BENCHMARK, use_dca=True, verbose=False,
                 neuron_dropout_p=0.0):
    """
    The standard single-population CPIC recipe (DCA init, CPIC.fit, fixed epochs).

    ``neuron_dropout_p`` > 0 zero-fills a random subset of input columns per minibatch
    (whole neurons/electrodes, shared by past and future windows), seeded by ``seed``.
    """
    seed_everything(seed)
    init_weights = (DCA_init(X_train, T=cfg["T"], d=cfg["ydim"], n_init=cfg["n_init_dca"])
                    if use_dca else None)
    model = make_cpic(X_train.shape[1], device, cfg)
    model.fit(PastFutureDataset([X_train], window_size=cfg["T"]), init_weights=init_weights,
              epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
              early_stop=cfg["epochs"] + 1, verbose=verbose,
              neuron_dropout_p=neuron_dropout_p, neuron_dropout_seed=seed)
    return model


def freeze(module):
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def random_critic_like(critic, seed):
    """A copy of ``critic`` with every layer re-initialized from ``seed`` (global RNG untouched)."""
    # Re-initialize on the CPU so only the (forked) CPU generator is used; the caller moves it.
    fresh = copy.deepcopy(critic).cpu()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for module in fresh.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
    return fresh


def transformed_encoder_state(encoder, rotation=None, permutation=None):
    """
    State dict of a linear ``StructuredEncoder`` with its input columns reassigned and/or
    its latent axes rotated, for initializing a read-in near (or deliberately away from)
    the source coordinates.

    permutation : column j of the new read-in gets the source weights of column
        permutation[j] (e.g. a wrong electrode correspondence). Applied to both heads.
    rotation : d x d matrix G; the mean head becomes G W (bias G b). The log-variance head
        is left in its original axes.
    """
    state = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
    if permutation is not None:
        index = torch.as_tensor(np.asarray(permutation), dtype=torch.long)
        for key in ("_mean.weight", "_logvars.weight"):
            state[key] = state[key][:, index.to(state[key].device)]
    if rotation is not None:
        G = torch.as_tensor(np.asarray(rotation), dtype=state["_mean.weight"].dtype,
                            device=state["_mean.weight"].device)
        state["_mean.weight"] = G @ state["_mean.weight"]
        state["_mean.bias"] = G @ state["_mean.bias"]
    return state


def latent_moments(Z):
    """Per-bin latent mean and covariance, e.g. of the source population's training latents."""
    Z = np.asarray(Z, dtype=np.float64)
    return {"mean": Z.mean(axis=0), "cov": np.cov(Z, rowvar=False)}


def fit_readin(X_train, device, seed, critic_arm, source_critic=None, cfg=BENCHMARK,
               epochs=None, moment_match=0.0, source_moments=None, init_encoder_state=None):
    """
    Train a new linear read-in for one population against a pretrained, random or fresh critic.

    Parameters
    ----------
    X_train : array (n_bins, n_units)
        Preprocessed training segment of the new population (neural data only).
    critic_arm : {"pretrained", "random", "fresh"}
        See the module docstring. "pretrained" and "random" need ``source_critic``.
    moment_match : float
        Optional weight on matching batch latent mean/covariance to ``source_moments``
        (neural-only; 0 disables it).
    init_encoder_state : dict, optional
        Read-in initialization (e.g. from ``transformed_encoder_state``) used in place of
        the random one; the same state should be passed to every arm being compared.

    Returns
    -------
    model : CPIC whose encoder is the new read-in and whose critic is the arm's critic
    history : per-epoch mean I_predictive / I_compress over full batches
    """
    if critic_arm not in CRITIC_ARMS:
        raise ValueError(f"critic_arm must be one of {CRITIC_ARMS}; got {critic_arm!r}")
    if critic_arm != "fresh" and source_critic is None:
        raise ValueError(f"critic_arm={critic_arm!r} needs source_critic")
    if moment_match > 0 and source_moments is None:
        raise ValueError("moment_match > 0 needs source_moments")
    epochs = cfg["epochs"] if epochs is None else epochs
    T, batch_size = cfg["T"], cfg["batch_size"]

    # Same seed -> identical read-in initialization in every arm.
    seed_everything(seed)
    model = make_cpic(X_train.shape[1], device, cfg)
    if init_encoder_state is not None:
        model.encoder.load_state_dict(init_encoder_state)
    if critic_arm == "pretrained":
        model.critic = freeze(copy.deepcopy(source_critic)).to(device)
    elif critic_arm == "random":
        model.critic = freeze(random_critic_like(source_critic, seed + 10_000)).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=cfg["lr"])

    X = torch.as_tensor(np.asarray(X_train), dtype=torch.float32, device=device)
    n_windows = len(X) - 2 * T
    n_batches = n_windows // batch_size
    if n_batches == 0:
        raise ValueError(f"Need at least {batch_size} training windows; got {n_windows}")
    offsets = torch.arange(2 * T, device=device)
    generator = torch.Generator().manual_seed(seed)
    if moment_match > 0:
        target_mean = torch.as_tensor(source_moments["mean"], dtype=torch.float32, device=device)
        target_cov = torch.as_tensor(source_moments["cov"], dtype=torch.float32, device=device)

    history = []
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(n_windows, generator=generator)[:n_batches * batch_size]
        sums = torch.zeros(3, device=device)
        for idx in order.view(n_batches, batch_size):
            windows = X[idx.to(device)[:, None] + offsets]
            loss, i_compress, i_predictive = model(windows[:, :T], windows[:, T:])
            if moment_match > 0:
                z = model.encoder.get_mean(windows[:, :T]).reshape(-1, cfg["ydim"])
                zc = z - z.mean(dim=0)
                cov = zc.T @ zc / (len(z) - 1)
                loss = loss + moment_match * (((z.mean(dim=0) - target_mean) ** 2).sum()
                                              + ((cov - target_cov) ** 2).sum())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums += torch.stack([loss.detach(), i_compress.detach().reshape(()),
                                 i_predictive.detach()])
        mean_loss, mean_compress, mean_predictive = (sums / n_batches).tolist()
        history.append({"epoch": epoch, "loss": mean_loss, "I_compress": mean_compress,
                        "I_predictive": mean_predictive})
    return model, history


def population_partitions(n_units, overlap, rng):
    """
    Split ``n_units`` simultaneously recorded units into two equal-size populations.

    ``overlap`` is the fraction of each population shared with the other: 0 gives
    disjoint halves, 1 gives two copies of the full population.
    """
    if not 0.0 <= overlap <= 1.0:
        raise ValueError(f"overlap must be in [0, 1]; got {overlap}")
    size = int(np.floor(n_units / (2.0 - overlap)))
    n_shared = int(round(overlap * size))
    order = rng.permutation(n_units)
    shared = order[:n_shared]
    only_1 = order[n_shared:size]
    only_2 = order[size:2 * size - n_shared]
    return np.sort(np.concatenate([shared, only_1])), np.sort(np.concatenate([shared, only_2]))


# --------------------------------------------------------------------------------------------
# WS2: one CPIC trained on K sessions pooled in fixed electrode coordinates
# --------------------------------------------------------------------------------------------

def session_window_counts(X_list, T):
    """
    Number of (past, future) windows in each session, as ``PastFutureDataset`` counts them:
    a session of n bins has n - 2T windows, starting at bins 0 .. n - 2T - 1.
    """
    return [int(len(X) - 2 * T) for X in X_list]


def steps_per_epoch(n_windows, batch_size, mixed_batches=False):
    """
    Optimizer steps in one pass over the pooled windows.

    Single-session batches: each session contributes floor(n_s / batch_size) full batches;
    its remainder (< batch_size windows) is left out of that epoch. Mixed batches: the pool
    is cut into floor(sum_s n_s / batch_size) full batches.
    """
    if mixed_batches:
        return int(sum(n_windows) // batch_size)
    return int(sum(n // batch_size for n in n_windows))


def pooled_epoch_batches(n_windows, batch_size, rng, mixed_batches=False):
    """
    One epoch of minibatches over K sessions, as a list of int arrays of shape (batch_size, 2)
    whose rows are (session index, window start within that session).

    Single-session mode (the WS2 design, ``mixed_batches=False``):
        1. shuffle each session's windows and cut them into full batches (the < batch_size
           remainder is dropped for this epoch; a new shuffle next epoch drops different ones);
        2. shuffle the ORDER of all batches, so sessions are interleaved in a seeded random
           order and each session is visited in proportion to its length.
        Every batch therefore holds windows of exactly one session.

    Mixed mode (the ablation, ``mixed_batches=True``): shuffle all pooled windows together and
    cut them into full batches, so a batch holds windows from many sessions.

    Why it matters: the InfoNCE bound scores each positive (past, future) pair against the
    other futures IN THE SAME BATCH. If a batch mixes sessions, many negatives come from other
    sessions, and they differ from the positive in easy, non-dynamical ways (which electrodes
    are silent, rate offsets the per-session centering does not fully remove, noise level).
    The critic can then pick the positive by recognizing "same session" instead of "this future
    follows this past", which raises the bound without learning dynamics. With single-session
    batches every negative is from the same session as the positive, so session identity
    carries no information and the critic has to use the dynamics.

    A window's start w is < n_s, so its 2T bins [w, w + 2T) lie inside session s: windows
    never cross session boundaries in either mode.
    """
    if mixed_batches:
        pairs = np.concatenate([np.stack([np.full(n, s), np.arange(n)], axis=1)
                                for s, n in enumerate(n_windows)])
        order = rng.permutation(len(pairs))
        n_batches = len(pairs) // batch_size
        return [pairs[idx] for idx in order[:n_batches * batch_size].reshape(n_batches, batch_size)]
    batches = []
    for s, n in enumerate(n_windows):
        n_batches = n // batch_size
        starts = rng.permutation(n)[:n_batches * batch_size].reshape(n_batches, batch_size)
        batches += [np.stack([np.full(batch_size, s), w], axis=1) for w in starts]
    return [batches[i] for i in rng.permutation(len(batches))]


def fit_pooled(X_list, device, seed, cfg=BENCHMARK, use_dca=True, max_steps=None,
               mixed_batches=False, verbose=False):
    """
    The CPIC benchmark recipe on K sessions pooled in shared (fixed electrode) coordinates.

    CPIC.py is unchanged: the model is ``make_cpic`` and every step calls ``model(past, future)``
    exactly as ``CPIC.fit`` does. Only the data handling differs, so this function has its own
    loop (like ``fit_readin``). It reproduces ``CPIC.fit``'s schedule:
        * DCA initialization of the encoder mean weights, here fit on the LIST of session train
          arrays (DCA computes its covariances per array, so no window spans two sessions);
        * with that initialization, a critic-only phase (its own Adam) for the first
          ceil(epochs / 4) of epochs epochs, then all parameters with a fresh Adam;
        * ``model.beta`` set from ``model._beta_at_epoch`` each epoch (constant in the benchmark).

    Parameters
    ----------
    X_list : list of arrays (n_bins_s, n_electrodes)
        Each session's preprocessed TRAIN split, already in the same fixed electrode columns
        and centered with its own train means. Neural data only: no behavior goes in.
    max_steps : int, optional
        Train for exactly this many optimizer steps instead of ``cfg["epochs"]`` epochs
        (passes continue past the epoch count if needed). Used by the step-matched control.
        The critic-only phase keeps the same FRACTION of steps as in the epoch schedule.
    mixed_batches : bool
        False (default): every minibatch comes from one session (see ``pooled_epoch_batches``
        for why). True: minibatches mix sessions (the ablation).

    Returns
    -------
    model : CPIC
    info : dict with the step counts, per-session window counts, the critic implementation
        and a per-epoch history of mean loss / I_compress / I_predictive over training batches.
    """
    from .models import ConcatCritic

    T, batch_size, epochs = cfg["T"], cfg["batch_size"], cfg["epochs"]
    xdims = {X.shape[1] for X in X_list}
    if len(xdims) != 1:
        raise ValueError(f"All sessions must share the same columns; got widths {sorted(xdims)}")
    n_windows = session_window_counts(X_list, T)
    if not mixed_batches and min(n_windows) < batch_size:
        raise ValueError(f"Every session needs >= {batch_size} windows for single-session "
                         f"batches; got {n_windows}")
    per_epoch = steps_per_epoch(n_windows, batch_size, mixed_batches)
    if per_epoch == 0:
        raise ValueError(f"Need at least {batch_size} pooled windows; got {sum(n_windows)}")
    total_steps = epochs * per_epoch if max_steps is None else int(max_steps)
    if total_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}")

    seed_everything(seed)
    init_weights = (DCA_init([np.asarray(X) for X in X_list], T=T, d=cfg["ydim"],
                             n_init=cfg["n_init_dca"]) if use_dca else None)
    model = make_cpic(X_list[0].shape[1], device, cfg)
    if init_weights is not None:
        model.encoder._mean.weight = torch.nn.Parameter(
            torch.from_numpy(np.asarray(init_weights).T).to(model.encoder._mean.weight.dtype).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    # CPIC.fit: with an initialized encoder, train only the critic for epochs e < epochs / 4.
    warm_epochs = sum(e < epochs / 4 for e in range(epochs)) if init_weights is not None else 0
    warmup_steps = int(round(total_steps * warm_epochs / epochs))
    critic_optimizer = (torch.optim.Adam(list(model.critic.parameters()), lr=cfg["lr"])
                        if warmup_steps > 0 else None)

    X_all = torch.as_tensor(np.concatenate([np.asarray(X, dtype=np.float32) for X in X_list]),
                            dtype=torch.float32, device=device)
    row_offset = np.concatenate([[0], np.cumsum([len(X) for X in X_list])[:-1]]).astype(np.int64)
    offsets = torch.arange(2 * T, device=device)
    rng = np.random.default_rng(seed)

    history, step, epoch = [], 0, 0
    model.train()
    while step < total_steps:
        model.beta = model._beta_at_epoch(epoch)
        sums, n = torch.zeros(3, device=device), 0
        for batch in pooled_epoch_batches(n_windows, batch_size, rng, mixed_batches):
            if step >= total_steps:
                break
            starts = torch.as_tensor(row_offset[batch[:, 0]] + batch[:, 1], device=device)
            windows = X_all[starts[:, None] + offsets]
            loss, i_compress, i_predictive = model(windows[:, :T], windows[:, T:])
            optimizer.zero_grad()
            if critic_optimizer is not None:
                critic_optimizer.zero_grad()
            loss.backward()
            (critic_optimizer if step < warmup_steps else optimizer).step()
            sums += torch.stack([loss.detach(), i_compress.detach().reshape(()),
                                 i_predictive.detach()])
            n += 1
            step += 1
        mean_loss, mean_compress, mean_predictive = (sums / n).tolist()
        history.append({"epoch": epoch, "steps": n, "loss": mean_loss,
                        "I_compress": mean_compress, "I_predictive": mean_predictive})
        if verbose:
            print(f"pooled epoch {epoch}: {n} steps, loss {mean_loss:.4f}, "
                  f"I_predictive {mean_predictive:.4f}", flush=True)
        epoch += 1
    if not np.isfinite(history[-1]["loss"]):
        raise RuntimeError("Pooled training produced a non-finite loss")

    info = {
        "n_sessions": len(X_list), "n_windows": n_windows, "n_bins": [int(len(X)) for X in X_list],
        "batch_size": int(batch_size), "steps_per_epoch": per_epoch, "total_steps": step,
        "max_steps": None if max_steps is None else int(max_steps), "epochs_run": epoch,
        "critic_warmup_steps": warmup_steps, "mixed_batches": bool(mixed_batches),
        "dca_init": init_weights is not None, "factorized_critic": bool(ConcatCritic.factorized),
        "final_train_I_predictive": history[-1]["I_predictive"], "history": history,
    }
    return model, info


# --------------------------------------------------------------------------------------------
# WS2b: one read-in PER SESSION, one shared critic (the LFADS "stitching" pattern)
# --------------------------------------------------------------------------------------------

def mean_encoder_state(encoders):
    """
    Elementwise mean of several linear read-ins' state dicts (mean and log-variance heads,
    weights and biases), unweighted. Well defined only because every read-in acts on the same
    fixed input columns. This is the WS2b read-in for a session that has none of its own.
    """
    states = [e.state_dict() for e in encoders]
    keys = list(states[0])
    if any(list(s) != keys for s in states):
        raise ValueError("read-ins have different parameters")
    return {k: torch.stack([s[k].detach() for s in states]).mean(dim=0).clone() for k in keys}


def with_encoder(model, encoder_state):
    """A copy of ``model`` (critic included, deep-copied) whose read-in is ``encoder_state``."""
    out = copy.deepcopy(model)
    out.encoder.load_state_dict(encoder_state)
    return out


def _relative_distance(W, W_ref):
    return float(torch.linalg.norm(W - W_ref) / torch.linalg.norm(W_ref))


def fit_pooled_per_session(X_list, device, seed, cfg=BENCHMARK, use_dca=True, max_steps=None,
                           verbose=False):
    """
    ``fit_pooled`` with one read-in per source session and a single shared critic.

    Identical to ``fit_pooled`` (single-session batches, same seed, same DCA initialization, same
    batch schedule, same step count and critic-only warm-up) except for one thing: session s has
    its own linear stochastic read-in, used for every batch of session s in both the predictive
    term (past and future windows) and the compression term. The critic (and the constant
    baseline, which has no parameters) is shared by all sessions.

    * Initialization: ONE DCA fit on the list of source arrays (as ``fit_pooled``), copied into
      every read-in, so all read-ins start in the same latent basis and the run starts exactly
      where the shared-read-in run starts.
    * Batches are always single-session: a batch passes through exactly one read-in.
    * A step updates the shared critic and that batch's read-in only. The other read-ins get no
      gradient (``zero_grad(set_to_none=True)``), so Adam skips them and their moments do not
      advance.
    * With one session this is ``fit_pooled`` exactly (same parameters, tested).

    CPIC.py is unchanged: each step sets ``model.encoder`` to the batch's read-in and calls
    ``model(past, future)``.

    Returns
    -------
    model : CPIC whose critic is the shared critic and whose encoder is the MEAN of the session
        read-ins (``mean_encoder_state``), i.e. the zero-shot model for an unseen session
    encoders : torch.nn.ModuleList, the read-in of each session, in ``X_list`` order
    info : as ``fit_pooled``, plus per-session read-in distances (to the shared init, to the mean)
    """
    from .models import ConcatCritic

    T, batch_size, epochs = cfg["T"], cfg["batch_size"], cfg["epochs"]
    xdims = {X.shape[1] for X in X_list}
    if len(xdims) != 1:
        raise ValueError(f"All sessions must share the same columns; got widths {sorted(xdims)}")
    n_windows = session_window_counts(X_list, T)
    if min(n_windows) < batch_size:
        raise ValueError(f"Every session needs >= {batch_size} windows for single-session "
                         f"batches; got {n_windows}")
    per_epoch = steps_per_epoch(n_windows, batch_size)
    total_steps = epochs * per_epoch if max_steps is None else int(max_steps)
    if total_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}")

    # Same RNG consumption as fit_pooled up to here: seed, DCA, model construction.
    seed_everything(seed)
    init_weights = (DCA_init([np.asarray(X) for X in X_list], T=T, d=cfg["ydim"],
                             n_init=cfg["n_init_dca"]) if use_dca else None)
    model = make_cpic(X_list[0].shape[1], device, cfg)
    if init_weights is not None:
        model.encoder._mean.weight = torch.nn.Parameter(
            torch.from_numpy(np.asarray(init_weights).T).to(model.encoder._mean.weight.dtype).to(device))
    init_W = model.encoder._mean.weight.detach().clone()
    encoders = torch.nn.ModuleList([copy.deepcopy(model.encoder) for _ in X_list])
    shared = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.Adam(shared + list(encoders.parameters()), lr=cfg["lr"])
    warm_epochs = sum(e < epochs / 4 for e in range(epochs)) if init_weights is not None else 0
    warmup_steps = int(round(total_steps * warm_epochs / epochs))
    critic_optimizer = (torch.optim.Adam(list(model.critic.parameters()), lr=cfg["lr"])
                        if warmup_steps > 0 else None)

    X_all = torch.as_tensor(np.concatenate([np.asarray(X, dtype=np.float32) for X in X_list]),
                            dtype=torch.float32, device=device)
    row_offset = np.concatenate([[0], np.cumsum([len(X) for X in X_list])[:-1]]).astype(np.int64)
    offsets = torch.arange(2 * T, device=device)
    rng = np.random.default_rng(seed)
    steps_by_session = [0] * len(X_list)

    history, step, epoch = [], 0, 0
    model.train()
    encoders.train()
    while step < total_steps:
        model.beta = model._beta_at_epoch(epoch)
        sums, n = torch.zeros(3, device=device), 0
        for batch in pooled_epoch_batches(n_windows, batch_size, rng):
            if step >= total_steps:
                break
            s = int(batch[0, 0])
            model.encoder = encoders[s]          # this session's read-in for this batch
            starts = torch.as_tensor(row_offset[batch[:, 0]] + batch[:, 1], device=device)
            windows = X_all[starts[:, None] + offsets]
            loss, i_compress, i_predictive = model(windows[:, :T], windows[:, T:])
            optimizer.zero_grad(set_to_none=True)
            if critic_optimizer is not None:
                critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            (critic_optimizer if step < warmup_steps else optimizer).step()
            sums += torch.stack([loss.detach(), i_compress.detach().reshape(()),
                                 i_predictive.detach()])
            steps_by_session[s] += 1
            n += 1
            step += 1
        mean_loss, mean_compress, mean_predictive = (sums / n).tolist()
        history.append({"epoch": epoch, "steps": n, "loss": mean_loss,
                        "I_compress": mean_compress, "I_predictive": mean_predictive})
        if verbose:
            print(f"per-session epoch {epoch}: {n} steps, loss {mean_loss:.4f}, "
                  f"I_predictive {mean_predictive:.4f}", flush=True)
        epoch += 1
    if not np.isfinite(history[-1]["loss"]):
        raise RuntimeError("Per-session training produced a non-finite loss")

    # The returned model carries the mean read-in (its own copy, not one of the session read-ins).
    model.encoder = copy.deepcopy(encoders[0])
    model.encoder.load_state_dict(mean_encoder_state(encoders))
    mean_W = model.encoder._mean.weight.detach()
    info = {
        "n_sessions": len(X_list), "n_windows": n_windows, "n_bins": [int(len(X)) for X in X_list],
        "batch_size": int(batch_size), "steps_per_epoch": per_epoch, "total_steps": step,
        "max_steps": None if max_steps is None else int(max_steps), "epochs_run": epoch,
        "critic_warmup_steps": warmup_steps, "mixed_batches": False, "per_session_readins": True,
        "steps_by_session": steps_by_session, "model_encoder": "mean_of_session_readins",
        "dca_init": init_weights is not None, "factorized_critic": bool(ConcatCritic.factorized),
        "final_train_I_predictive": history[-1]["I_predictive"], "history": history,
        "readin_relative_change_from_init": [_relative_distance(e._mean.weight.detach(), init_W)
                                             for e in encoders],
        "readin_relative_distance_to_mean": [_relative_distance(e._mean.weight.detach(), mean_W)
                                             for e in encoders],
    }
    return model, encoders, info
