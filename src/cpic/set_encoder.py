"""
WS8: read-ins that do not depend on neuron order, for populations without correspondence.

SEPARATE FROM THE CPIC ARCHITECTURE ON PURPOSE. ``CPIC.py`` and its linear read-in are unchanged.
The read-in z_t = W x_t needs column j to mean the same thing in every session (the same
electrode). Sorted units, other animals and other labs break that, so this module offers two
encoders that treat a session's neurons as an unordered SET:

    SetEncoder               learned: per-neuron tokens -> shared MLP -> mean + attention pooling
    PopulationStatsEncoder   fixed:   9 symmetric statistics of the population -> MLP (baseline)

In both, the symmetric summary is standardized per session (``SessionNorm``: minibatch statistics
in training, the session's TRAIN-split statistics in evaluation via ``session_normalization``),
PREREG WS8 amendment (2). Without it the set encoder never starts training (DESIGN.md section 6).

Both plug into an unmodified ``CPIC`` (``make_set_cpic``): CPIC calls ``self.encoder(X)`` with a
(batch, T, ...) window and expects per-bin (mean, variance) of shape (batch, T, ydim). Here the
window is a TOKEN tensor (batch, T, N, F): N neurons (any N, varying by session), and per neuron
F = A activity features + C context features. Everything else in CPIC (critic, InfoNCE bounds,
loss) is untouched. Like the linear read-in, both encoders map each bin independently; all
temporal structure is scored by the critic.

Tokens (PREREG WS8 amendment, section 3):
    activity  x_{i,t-k..t}: preprocessed activity of neuron i at bin t (k = ``history``; 0 in
              the pre-registered runs, i.e. A = 1)
    context   c_i in R^7 from the session's TRAIN split only, unlabeled (``context_features``):
              log10 firing rate, autocorrelation at lags 1-5 bins, log10 Fano factor
No identity embedding, no availability bit, no behavior.

The multi-session loop (``fit_pooled_set_model``) reuses WS2's single-session batching
(``cpic.multisession.pooled_epoch_batches``): every minibatch holds windows of one session, so
every token in a batch has the same N.
"""

import time
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from .CPIC import CPIC
from .multisession import (BENCHMARK, pooled_epoch_batches, seed_everything,
                           session_window_counts, steps_per_epoch)

ARMS = ("set", "stats")
CONTEXT_NAMES = ("log10_rate_hz", "autocorr_1", "autocorr_2", "autocorr_3", "autocorr_4",
                 "autocorr_5", "log10_fano")
N_CONTEXT = len(CONTEXT_NAMES)
AUTOCORR_LAGS = 5
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
STAT_NAMES = ("mean", "sd", "q10", "q25", "q50", "q75", "q90", "frac_above_mean", "synchrony")
N_STATS = len(STAT_NAMES)
SET_SIZES = {"hidden": 64, "n_queries": 4, "n_heads": 4}   # pre-registered, never searched


# --------------------------------------------------------------------------------------------
# Context features (train split only, unlabeled)
# --------------------------------------------------------------------------------------------

def context_features(train_counts, X_train, bin_width_s, max_lag=AUTOCORR_LAGS):
    """
    Per-neuron context c_i, shape (N, 7), from ONE session's training split.

    train_counts : (n_train, N) raw spike counts of the kept units in the train split
    X_train      : (n_train, N) the same bins after preprocessing (sqrt, causal drift removal,
                   centering), i.e. exactly what the encoder sees

    log10_rate_hz  log10 of mean count / bin width (the rate filter guarantees >= 0.5 Hz)
    autocorr_l     sum_t x_t x_{t+l} / sum_t x_t^2 of the (re-centered) preprocessed signal: fast
                   temporal structure, with slow drift already removed by preprocessing
    log10_fano     log10(variance / mean) of the raw counts in the session's bins
    """
    counts = np.asarray(train_counts, dtype=np.float64)
    X = np.asarray(X_train, dtype=np.float64)
    if counts.shape != X.shape:
        raise ValueError(f"train_counts {counts.shape} and X_train {X.shape} must match")
    if len(X) <= max_lag + 1:
        raise ValueError(f"need more than {max_lag + 1} train bins; got {len(X)}")
    mean_count = counts.mean(axis=0)
    floor = 1e-12
    log_rate = np.log10(np.maximum(mean_count / bin_width_s, floor))
    fano = counts.var(axis=0, ddof=1) / np.maximum(mean_count, floor)
    log_fano = np.log10(np.maximum(fano, floor))
    Xc = X - X.mean(axis=0)
    energy = (Xc ** 2).sum(axis=0)
    safe = np.where(energy > 0, energy, 1.0)
    autocorr = [np.where(energy > 0, (Xc[:-lag] * Xc[lag:]).sum(axis=0) / safe, 0.0)
                for lag in range(1, max_lag + 1)]
    return np.column_stack([log_rate, *autocorr, log_fano]).astype(np.float32)


def session_context(session, raw_counts, check_preprocessing=True):
    """
    ``context_features`` for a registry session, given the session's raw (n_bins, n_columns)
    counts. Only the TRAIN segment of ``raw_counts`` and only the kept columns are read; the
    validation and test bins never enter.

    With ``check_preprocessing``, the train counts are re-preprocessed with the session's own
    fitted preprocessor and compared with the cached ``X["train"]``, so a mismatched raw file or
    column order fails loudly instead of producing wrong context.
    """
    from .exp_utils.sessions import SessionPreprocessor
    keep = np.asarray(session["preprocessor"]["keep"], dtype=bool)
    train = np.asarray(raw_counts)[session["splits"].segment("train")][:, keep]
    X_train = np.asarray(session["X"]["train"])
    if train.shape != X_train.shape:
        raise ValueError(f"{session.get('name')}: raw train counts {train.shape} do not match "
                         f"X_train {X_train.shape}")
    if check_preprocessing:
        state = session["preprocessor"]
        pre = SessionPreprocessor(bin_width_s=state["bin_width_s"], min_rate_hz=state["min_rate_hz"],
                                  sqrt=state["sqrt"], drift_window_s=state["drift_window_s"],
                                  center=state["center"])
        pre.keep = np.ones(train.shape[1], dtype=bool)
        pre.mean = np.asarray(state["mean"])
        if not np.allclose(pre.transform(train), X_train, atol=1e-4):
            raise ValueError(f"{session.get('name')}: raw counts do not reproduce X_train")
    return context_features(train, X_train, session["cfg"]["bin_width_s"])


# --------------------------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------------------------

def activity_lags(X, history=0):
    """
    (n, N) -> (n, N, history + 1): x_{i,t-history..t}, current bin last. The first ``history``
    bins of a segment have no past inside it and see zeros there (the train mean after
    centering), so latents stay aligned with the segment's bins.
    """
    X = np.asarray(X, dtype=np.float32)
    if history == 0:
        return X[:, :, None]
    padded = np.concatenate([np.zeros((history, X.shape[1]), np.float32), X])
    return np.stack([padded[j:j + len(X)] for j in range(history + 1)], axis=-1)


def with_context(activity, context):
    """Concatenate per-neuron context to activity tokens: (..., N, A) + (N, C) -> (..., N, A+C)."""
    if not torch.is_tensor(activity):
        activity = torch.as_tensor(np.asarray(activity, dtype=np.float32))
    if not torch.is_tensor(context):
        context = torch.as_tensor(np.asarray(context, dtype=np.float32))
    context = context.to(dtype=activity.dtype, device=activity.device)
    if context.shape[0] != activity.shape[-2]:
        raise ValueError(f"context has {context.shape[0]} neurons, activity {activity.shape[-2]}")
    return torch.cat([activity, context.expand(*activity.shape[:-1], context.shape[-1])], dim=-1)


def session_tokens(X, context, history=0):
    """Token array (n, N, A + C) for a whole segment (for ``heldout_bounds`` and encoding)."""
    return with_context(torch.as_tensor(activity_lags(X, history)), context)


def window_tokens(activity, context, starts, T):
    """Tokens of 2T-bin windows: activity (n, N, A) tensor, starts (B,) -> (B, 2T, N, A + C)."""
    offsets = torch.arange(2 * T, device=activity.device)
    return with_context(activity[starts[:, None] + offsets], context)


# --------------------------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------------------------

class SessionNorm(nn.Module):
    """
    Per-session standardization of a population summary p (no learned parameters).

    training mode   mean and variance over the rows of the current call. Every training batch
                    holds windows of ONE session (``pooled_epoch_batches``), so these are that
                    session's statistics over 512 x T bins.
    eval mode       the session's statistics over its whole TRAIN split, set by the
                    ``session_normalization`` context manager (unlabeled, train-only: the latent
                    analog of PREREG section 0.8's per-session centering). Without them it raises,
                    so a frozen model can never silently normalize with test data.

    Why (PREREG WS8 amendment (2)): a mean over N neurons shrinks each neuron's fluctuation by
    ~1/sqrt(N), and the session-constant part of the summary (which neurons were recorded) is
    ~100x larger than its bin-to-bin variation at initialization. Without this the latent noise
    (variance ~1) swamps the signal and training never starts (smoke test, DESIGN.md section 6).
    """

    # eps is far below the summaries' real bin-to-bin variances (~1e-6 to 1e-4 at initialization
    # on Indy, DESIGN.md section 6), so it never caps the standardization.
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.dim, self.eps = int(dim), float(eps)
        self.stats = None  # (mean, var) for eval mode; deliberately not part of the state_dict

    def forward(self, p):
        if self.training:
            mean, var = p.mean(dim=0), p.var(dim=0, unbiased=False)
        else:
            if self.stats is None:
                raise RuntimeError("eval-mode set encoders need the session's train-split statistics: "
                                   "wrap the call in cpic.set_encoder.session_normalization(...)")
            mean, var = self.stats
        return (p - mean) / torch.sqrt(var + self.eps)


class _SetReadIn(nn.Module):
    """
    Shared plumbing: tokens (..., N, F) -> symmetric summary ``pooled`` -> SessionNorm -> ``trunk``
    -> linear heads -> per-bin (mean, variance).
    """

    n_activity: int

    def pooled(self, x):  # pragma: no cover - abstract
        raise NotImplementedError

    def trunk(self, s):
        return s

    def _flat(self, x):
        if x.dim() < 3:
            raise ValueError(f"expected tokens (..., N, F); got shape {tuple(x.shape)}")
        return x.reshape(-1, *x.shape[-2:]), x.shape[:-2]

    def representation(self, flat):
        return self.trunk(self.norm(self.pooled(flat)))

    def forward(self, x, bypass_mask=False):
        # bypass_mask exists only for signature compatibility with StructuredEncoder.
        flat, lead = self._flat(x)
        r = self.representation(flat)
        return (self._mean(r).reshape(*lead, -1),
                torch.exp(self._logvars(r)).reshape(*lead, -1))

    def get_mean(self, x):
        flat, lead = self._flat(x)
        return self._mean(self.representation(flat)).reshape(*lead, -1)

    def get_logvars(self, x):
        flat, lead = self._flat(x)
        return self._logvars(self.representation(flat)).reshape(*lead, -1)


class SetEncoder(_SetReadIn):
    """
    Population-invariant read-in (WS8 ``set`` arm).

        h_i   = phi([x_i, (c_i - mu_c) / sd_c])            shared 2-layer MLP, R^64
        p     = [mean_i h_i ; PMA_4(h)]                    R^64 + R^(4 x 64)
        p~    = SessionNorm(p)                             per-session standardization
        mean  = W_mu p~ + b_mu,  log var = W_v p~ + b_v    linear heads to R^ydim

    PMA (Set Transformer pooling by multihead attention): K learned query vectors S attend over
    the neurons, H = LN(S + MHA(S, h, h)), out = LN(H + rFF(H)). Both pooling operations are sums
    over neurons, so the output does not depend on neuron order, and N can differ per session.
    mu_c, sd_c: context standardization fixed from the training pool (buffers, saved with the model).
    """

    def __init__(self, ydim, n_activity=1, n_context=N_CONTEXT, hidden=SET_SIZES["hidden"],
                 n_queries=SET_SIZES["n_queries"], n_heads=SET_SIZES["n_heads"],
                 context_mean=None, context_sd=None):
        super().__init__()
        self.ydim, self.n_activity, self.n_context = int(ydim), int(n_activity), int(n_context)
        self.hidden, self.n_queries = int(hidden), int(n_queries)
        pooled_dim = hidden * (1 + n_queries)
        self.register_buffer("context_mean", _vector(context_mean, n_context, 0.0))
        self.register_buffer("context_sd", _vector(context_sd, n_context, 1.0))
        self.phi = nn.Sequential(nn.Linear(n_activity + n_context, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden))
        self.queries = nn.Parameter(torch.randn(n_queries, hidden) / np.sqrt(hidden))
        self.attention = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.rff = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.norm = SessionNorm(pooled_dim)
        self._mean = nn.Linear(pooled_dim, ydim)
        self._logvars = nn.Linear(pooled_dim, ydim)

    def pooled(self, tokens):
        A, C = self.n_activity, self.n_context
        if tokens.shape[-1] != A + C:
            raise ValueError(f"tokens have {tokens.shape[-1]} features; expected {A}+{C}")
        # Canonical neuron order (sorted by context vector). Pooling is order-invariant
        # mathematically; this makes the float32 SUMS order-invariant too, so rounding cannot
        # depend on how a session's units happen to be listed (SessionNorm would amplify it).
        tokens = tokens[:, canonical_order(tokens[0, :, A:])]
        context = (tokens[..., A:] - self.context_mean) / self.context_sd
        h = self.phi(torch.cat([tokens[..., :A], context], dim=-1))          # (M, N, H)
        S = self.queries.unsqueeze(0).expand(h.shape[0], -1, -1)             # (M, K, H)
        attended, _ = self.attention(S, h, h, need_weights=False)
        H = self.norm1(S + attended)
        pma = self.norm2(H + self.rff(H))                                    # (M, K, H)
        return torch.cat([h.mean(dim=1), pma.reshape(h.shape[0], -1)], dim=-1)


def canonical_order(context):
    """Lexicographic order of the (N, C) context rows (last column breaks ties last)."""
    order = torch.arange(context.shape[0], device=context.device)
    for j in reversed(range(context.shape[1])):
        order = order[torch.sort(context[order, j], stable=True).indices]
    return order


def population_statistics(activity):
    """
    The fixed symmetric feature map of the baseline: (M, N, A) -> (M, 9 * A).

    Per activity feature (statistic-major order, ``STAT_NAMES``): across-neuron mean, SD,
    quantiles 10/25/50/75/90, fraction of neurons above their own train mean (x > 0 after
    centering), and synchrony = mean over pairs i != j of x_i x_j = ((sum x)^2 - sum x^2)/(N(N-1)).
    """
    M, N, A = activity.shape
    q = torch.as_tensor(QUANTILES, dtype=activity.dtype, device=activity.device)
    quantiles = torch.quantile(activity, q, dim=1).permute(1, 0, 2)          # (M, 5, A)
    total, energy = activity.sum(dim=1), (activity ** 2).sum(dim=1)
    pairs = max(N * (N - 1), 1)
    stats = torch.cat([activity.mean(dim=1, keepdim=True),
                       activity.std(dim=1, unbiased=False, keepdim=True),
                       quantiles,
                       (activity > 0).to(activity.dtype).mean(dim=1, keepdim=True),
                       ((total ** 2 - energy) / pairs).unsqueeze(1)], dim=1)  # (M, 9, A)
    return stats.reshape(M, N_STATS * A)


class PopulationStatsEncoder(_SetReadIn):
    """
    Population-statistics baseline (WS8 ``stats`` arm): CPIC on a FIXED symmetric feature map.

        f    = SessionNorm(population_statistics(x))     9 numbers per bin (A = 1)
        g    = ReLU(W2 ReLU(W1 f))                       MLP 9 -> 64 -> 64
        mean = W_mu g + b_mu,  log var = W_v g + b_v

    It sees only the activity part of the tokens (context is ignored). The same SessionNorm as the
    set encoder sits right after the symmetric summary, so the two arms differ only in how the
    summary is made: learned per-neuron features + pooling vs 9 fixed statistics.
    """

    def __init__(self, ydim, n_activity=1, hidden=SET_SIZES["hidden"]):
        super().__init__()
        self.ydim, self.n_activity, self.hidden = int(ydim), int(n_activity), int(hidden)
        n_features = N_STATS * n_activity
        self.norm = SessionNorm(n_features)
        self.head = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self._mean = nn.Linear(hidden, ydim)
        self._logvars = nn.Linear(hidden, ydim)

    def pooled(self, tokens):
        return population_statistics(tokens[..., :self.n_activity])

    def trunk(self, s):
        return self.head(s)


def _vector(values, n, fill):
    if values is None:
        return torch.full((n,), float(fill))
    v = torch.as_tensor(np.asarray(values, dtype=np.float32))
    if v.shape != (n,):
        raise ValueError(f"expected {n} values; got shape {tuple(v.shape)}")
    return v


# --------------------------------------------------------------------------------------------
# Normalization: training-pool constants (context) and per-session train statistics (summary)
# --------------------------------------------------------------------------------------------

def context_standardization(contexts):
    """Mean and SD of each context feature over ALL units of the training pool."""
    allc = np.concatenate([np.asarray(c, dtype=np.float64) for c in contexts])
    sd = allc.std(axis=0)
    return allc.mean(axis=0), np.where(sd > 1e-6, sd, 1.0)


def session_statistics(encoder, X_train, context, history=0, chunk=2048):
    """Mean and variance of the encoder's symmetric summary over every bin of a TRAIN split."""
    device = next(encoder.parameters()).device
    activity = activity_lags(X_train, history)
    ctx = torch.as_tensor(np.asarray(context, dtype=np.float32), device=device)
    total, total_sq, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(activity), chunk):
            a = torch.as_tensor(activity[i:i + chunk], device=device)
            p = encoder.pooled(with_context(a, ctx)).double()
            total, total_sq, n = total + p.sum(dim=0), total_sq + (p ** 2).sum(dim=0), n + len(p)
    mean = total / n
    var = torch.clamp(total_sq / n - mean ** 2, min=0.0)
    return mean.float(), var.float()


@contextmanager
def session_normalization(model, X_train, context, history=0):
    """
    Evaluate a frozen set-read-in CPIC on one session: inside the block its SessionNorm uses that
    session's TRAIN-split statistics (whatever segment is then encoded).
    """
    norm = model.encoder.norm
    previous = norm.stats
    norm.stats = session_statistics(model.encoder, X_train, context, history)
    try:
        yield model
    finally:
        norm.stats = previous


def build_encoder(arm, X_list, contexts, ydim, history=0):
    """A fresh ``set`` or ``stats`` encoder (context standardization from the training pool)."""
    if arm == "set":
        mean, sd = context_standardization(contexts)
        return SetEncoder(ydim, n_activity=history + 1, context_mean=mean, context_sd=sd)
    if arm == "stats":
        return PopulationStatsEncoder(ydim, n_activity=history + 1)
    raise ValueError(f"arm must be one of {ARMS}; got {arm!r}")


def empty_encoder(arm, ydim, history=0):
    """Encoder with placeholder buffers, to load a saved state_dict into."""
    if arm == "set":
        return SetEncoder(ydim, n_activity=history + 1)
    if arm == "stats":
        return PopulationStatsEncoder(ydim, n_activity=history + 1)
    raise ValueError(f"arm must be one of {ARMS}; got {arm!r}")


# --------------------------------------------------------------------------------------------
# CPIC with a set read-in
# --------------------------------------------------------------------------------------------

def make_set_cpic(encoder, device, cfg=BENCHMARK):
    """
    ``make_cpic``'s model (same objective, critic and bounds) with ``encoder`` as its read-in.

    CPIC is constructed with xdim=None, which makes it build no encoder of its own; the set
    encoder is then assigned as its ``encoder`` submodule. No line of CPIC.py changes.
    """
    T, ydim, hidden = cfg["T"], cfg["ydim"], cfg["hidden_dim"]
    if getattr(encoder, "ydim", ydim) != ydim:
        raise ValueError(f"encoder ydim {encoder.ydim} != cfg ydim {ydim}")
    model = CPIC(
        ydim=ydim, xdim=None, T=T,
        mi_params={"estimator_compress": "infonce_upper", "estimator_predictive": "infonce_lower",
                   "critic": "concat", "baseline": "constant"},
        baseline_params={"hidden_dim": hidden},
        encoder_params={"deterministic": False, "n_layers": 1, "encoder_type": "linear"},
        hidden_dim=hidden, beta=cfg["beta"], beta1=1.0, beta2=0.0, device=device,
        predictive_space="latent", predictive_loss="mi",
        critic_params={"x_dim": T * ydim, "y_dim": T * ydim, "hidden_dim": hidden},
    )
    model.encoder = encoder
    return model.to(device)


def _session_tensors(X_list, contexts, history, device):
    activity = [torch.as_tensor(activity_lags(X, history), device=device) for X in X_list]
    context = [torch.as_tensor(np.asarray(c, dtype=np.float32), device=device) for c in contexts]
    for a, c in zip(activity, context):
        if a.shape[1] != c.shape[0]:
            raise ValueError(f"a session has {a.shape[1]} units but {c.shape[0]} context rows")
    return activity, context


def fit_pooled_set_model(arm, X_list, contexts, device, seed, cfg=BENCHMARK, history=0,
                         max_steps=None, verbose=False):
    """
    Train a ``set`` or ``stats`` CPIC on K sessions with different units (WS8 amendment, section 4).

    Data: ``X_list`` = each session's preprocessed TRAIN split (n_bins_s, N_s) and ``contexts`` =
    each session's (N_s, 7) train-split context. Neural data only; no behavior goes in.

    Batching: ``pooled_epoch_batches`` (WS2): each epoch, each session's windows are shuffled and
    cut into full single-session batches; the batch order is shuffled. Windows never cross
    sessions, and every batch has one N.

    Schedule: ``CPIC.fit``'s schedule for nonlinear encoders (no DCA init): the critic alone
    trains for epochs e < epochs / 4 (its own Adam), then all parameters (a separate Adam that
    has not stepped before). Under ``max_steps`` the critic-only phase keeps the same fraction.
    """
    from .models import ConcatCritic

    T, batch_size, epochs = cfg["T"], cfg["batch_size"], cfg["epochs"]
    if len(X_list) != len(contexts):
        raise ValueError("one context per session")
    n_windows = session_window_counts(X_list, T)
    if min(n_windows) < batch_size:
        raise ValueError(f"every session needs >= {batch_size} windows; got {n_windows}")
    per_epoch = steps_per_epoch(n_windows, batch_size)
    total_steps = epochs * per_epoch if max_steps is None else int(max_steps)
    if total_steps <= 0:
        raise ValueError(f"max_steps must be positive; got {max_steps}")

    seed_everything(seed)
    model = make_set_cpic(build_encoder(arm, X_list, contexts, cfg["ydim"], history), device, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    warm_epochs = sum(e < epochs / 4 for e in range(epochs))
    warmup_steps = int(round(total_steps * warm_epochs / epochs))
    critic_optimizer = torch.optim.Adam(list(model.critic.parameters()), lr=cfg["lr"])

    activity, context = _session_tensors(X_list, contexts, history, device)
    rng = np.random.default_rng(seed)
    history_rows, step, epoch = [], 0, 0
    t0 = time.perf_counter()
    model.train()
    while step < total_steps:
        model.beta = model._beta_at_epoch(epoch)
        sums, n = torch.zeros(3, device=device), 0
        for batch in pooled_epoch_batches(n_windows, batch_size, rng):
            if step >= total_steps:
                break
            s = int(batch[0, 0])
            if not (batch[:, 0] == s).all():
                raise AssertionError("pooled_epoch_batches returned a mixed-session batch")
            starts = torch.as_tensor(batch[:, 1], device=device)
            tokens = window_tokens(activity[s], context[s], starts, T)
            loss, i_compress, i_predictive = model(tokens[:, :T], tokens[:, T:])
            optimizer.zero_grad()
            critic_optimizer.zero_grad()
            loss.backward()
            (critic_optimizer if step < warmup_steps else optimizer).step()
            sums += torch.stack([loss.detach(), i_compress.detach().reshape(()),
                                 i_predictive.detach()])
            n += 1
            step += 1
        mean_loss, mean_compress, mean_predictive = (sums / n).tolist()
        history_rows.append({"epoch": epoch, "steps": n, "loss": mean_loss,
                             "I_compress": mean_compress, "I_predictive": mean_predictive})
        if verbose:
            print(f"[{arm}] epoch {epoch}: {n} steps, loss {mean_loss:.4f}, "
                  f"I_predictive {mean_predictive:.4f}", flush=True)
        epoch += 1
    if not np.isfinite(history_rows[-1]["loss"]):
        raise RuntimeError(f"{arm}: pooled training produced a non-finite loss")
    train_s = time.perf_counter() - t0

    info = {
        "arm": arm, "history_lags": int(history), "n_sessions": len(X_list),
        "n_units": [int(X.shape[1]) for X in X_list], "n_windows": n_windows,
        "n_bins": [int(len(X)) for X in X_list], "batch_size": int(batch_size),
        "steps_per_epoch": per_epoch, "total_steps": step, "epochs_run": epoch,
        "max_steps": None if max_steps is None else int(max_steps),
        "critic_warmup_steps": warmup_steps, "dca_init": False,
        "n_parameters_encoder": int(sum(p.numel() for p in model.encoder.parameters())),
        "factorized_critic": bool(ConcatCritic.factorized), "train_s": train_s,
        "final_train_I_predictive": history_rows[-1]["I_predictive"], "history": history_rows,
    }
    return model, info


def encode_tokens(model, X, context, history=0, chunk=2048):
    """
    Deterministic latent means (n, ydim) of a whole segment for a set-read-in CPIC. Must run
    inside ``session_normalization`` for the session (its SessionNorm is in eval mode).
    """
    activity = activity_lags(X, history)
    ctx = torch.as_tensor(np.asarray(context, dtype=np.float32), device=model.device)
    out = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(activity), chunk):
                a = torch.as_tensor(activity[i:i + chunk], device=model.device)
                out.append(model.encoder.get_mean(with_context(a, ctx)).cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------
# Cost (gate c)
# --------------------------------------------------------------------------------------------

def time_training_steps(model, make_batch, n_steps, lr=1e-3):
    """
    Wall time of each joint-phase optimizer step (all parameters), INCLUDING building the batch,
    synchronized on CUDA so asynchronous kernels are counted in the step that launched them.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cuda = str(model.device).startswith("cuda")
    times = []
    model.train()
    for i in range(n_steps):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        past, future = make_batch(i)
        loss, _, _ = model(past, future)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.asarray(times)
