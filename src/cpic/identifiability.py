"""
What can a frozen CPIC critic align?

A trained critic is a scoring function on (past, future) latent windows, not an
identifiable dynamics model. Before using it to place a new population's latents into
a source coordinate system, these tools measure:

    critic_bound_under_transform   frozen-critic InfoNCE after a controlled latent map
                                   z -> z G^T + b (same map at every time bin)
    invariance_profile             that bound over families of maps (I1): any map the
                                   critic scores like the identity cannot be resolved
    objective_sensitivity          gradient energy of the InfoNCE bound per latent
                                   direction: directions the critic ignores are
                                   unconstrained by critic-anchored alignment
    recover_linear_map             self-recovery (I2): starting from a random map, can
                                   maximizing frozen-critic InfoNCE find the identity?

WS3 (alignment without correspondence; experiments/nov23/ws3_alignment.py):

    whitened_pca, latent_color     canonical read-in z = C Q S^-1 P (x - m) + mu: target's own
                                   whitened PCs, colored to the source latent moments
    score_rotations, select_rotation
                                   the frozen critic as a SELECTOR over M Haar-random Q
    refine_readin                  rotation-only refinement (then optional per-feature gain)
    oracle_rotation, rotation_distance
                                   simultaneous-recording reference and selection accuracy

Everything here is neural-only.
"""

import numpy as np
import torch

from .evaluation import _window_batches, encode
from .mi import infonce_lower_bound


def _latent_windows(Z, idx, T, offsets):
    windows = Z[idx[:, None] + offsets]
    return windows[:, :T].reshape(len(idx), -1), windows[:, T:].reshape(len(idx), -1)


def critic_bound_under_transform(model, X, G=None, b=None, critic=None, batch_size=512,
                                 seed=0, max_batches=None, Z=None):
    """
    Frozen-critic InfoNCE lower bound on mean latents of ``X`` after z -> z G^T + b.

    ``critic`` defaults to ``model.critic``; pass another model's critic to score this
    model's latents under it. ``Z`` may be passed to skip re-encoding.
    """
    critic = model.critic if critic is None else critic
    T, device = model.T, model.device
    Z = torch.as_tensor(encode(model, X) if Z is None else Z, dtype=torch.float32, device=device)
    if G is not None:
        Z = Z @ torch.as_tensor(np.asarray(G), dtype=torch.float32, device=device).T
    if b is not None:
        Z = Z + torch.as_tensor(np.asarray(b), dtype=torch.float32, device=device)
    batches = _window_batches(len(Z) - 2 * T, batch_size, seed, max_batches)
    offsets = torch.arange(2 * T, device=device)
    bounds = []
    was_training = critic.training
    critic.eval()
    try:
        with torch.no_grad():
            for idx in batches:
                z_past, z_future = _latent_windows(Z, torch.as_tensor(idx, device=device), T, offsets)
                bounds.append(float(infonce_lower_bound(critic(z_past, z_future))))
    finally:
        critic.train(was_training)
    return float(np.mean(bounds))


def haar_orthogonal(d, rng):
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    return Q * np.sign(np.diag(R))


def plane_rotation(U, theta):
    """Rotation by ``theta`` inside the plane spanned by the orthonormal columns of U (d x 2)."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return np.eye(U.shape[0]) - U @ U.T + U @ R @ U.T


def rotation_by_angle(d, angle_deg, rng):
    """
    Rotate every plane of a random orthonormal basis by ``angle_deg``, so that
    ||G - I||_F / sqrt(d) = sqrt(2 (1 - cos angle)) (for even d). A Haar-random rotation
    sits near the 90 degree value of sqrt(2).
    """
    return rotation_with_plane_angles(d, [angle_deg] * (d // 2), rng)


def rotation_with_plane_angles(d, angles_deg, rng):
    """
    Rotation by ``angles_deg[k]`` in plane k of a random orthonormal basis (planes beyond
    the list are left at 0). Draws the basis exactly as ``rotation_by_angle`` does, so
    ``rotation_by_angle(d, a, rng)`` equals ``rotation_with_plane_angles(d, [a] * (d // 2), rng)``.
    """
    if len(angles_deg) > d // 2:
        raise ValueError(f"{len(angles_deg)} plane angles for d={d} (at most {d // 2} planes)")
    basis = haar_orthogonal(d, rng)
    G = np.eye(d)
    for k, angle in enumerate(angles_deg):
        G = plane_rotation(basis[:, 2 * k:2 * k + 2], np.deg2rad(angle)) @ G
    return G


def reflection(d, rng):
    """A random reflection I - 2 u u^T: one axis at 180 degrees, det -1. No rotation reaches I from it."""
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    return np.eye(d) - 2.0 * np.outer(u, u)


def eigen_angles(Q):
    """
    |arg| of the eigenvalues of an orthogonal matrix, in degrees, sorted descending (length d).
    A rotation by theta in a plane contributes two entries theta; an axis reversed by a
    reflection contributes a single 180.
    """
    return np.sort(np.degrees(np.abs(np.angle(np.linalg.eigvals(np.asarray(Q, dtype=np.float64))))))[::-1]


def rotation_distance(Q, Q_ref, within_deg=60.0):
    """
    How far orthogonal ``Q`` is from ``Q_ref``: the eigen-angles of Q Q_ref^T.

    ``within`` is the WS3 selection-accuracy criterion (every plane within ``within_deg``).
    It is False whenever the determinants differ, because Q Q_ref^T then has an eigenvalue -1.
    """
    angles = eigen_angles(np.asarray(Q) @ np.asarray(Q_ref).T)
    det_match = bool(np.linalg.det(Q) * np.linalg.det(Q_ref) > 0)
    return {"max_angle_deg": float(angles[0]), "mean_angle_deg": float(angles.mean()),
            "det_match": det_match, "within": bool(angles[0] <= within_deg)}


def oscillatory_planes(Z_train, n_planes):
    """
    Orthonormal bases of the oscillatory planes of a least-squares linear model
    z_{t+1} = A z_t fit on (centered) training latents, slowest-decaying first.
    """
    Z_train = np.asarray(Z_train, dtype=np.float64)  # float32 latents give only ~1e-7-orthogonal planes
    Zc = Z_train - Z_train.mean(axis=0)
    A = np.linalg.lstsq(Zc[:-1], Zc[1:], rcond=None)[0].T
    eigvals, eigvecs = np.linalg.eig(A)
    planes, seen = [], set()
    for i in np.argsort(-np.abs(eigvals)):
        if abs(eigvals[i].imag) < 1e-8:
            continue
        key = (round(abs(eigvals[i]), 10), round(abs(eigvals[i].imag), 10))
        if key in seen:  # skip the conjugate partner
            continue
        seen.add(key)
        U, _ = np.linalg.qr(np.stack([eigvecs[:, i].real, eigvecs[:, i].imag], axis=1))
        planes.append({"U": U, "eigenvalue": complex(eigvals[i])})
        if len(planes) == n_planes:
            break
    return planes


def transformation_suite(Z_train, rng, n_draws=3, angles_deg=(5, 10, 20, 45, 90)):
    """Controlled latent maps (G, b) with labels; G acts identically on every time bin."""
    Z_train = np.asarray(Z_train, dtype=np.float64)
    d = Z_train.shape[1]
    std = Z_train.std(axis=0)
    out = [{"family": "identity", "param": 0.0, "draw": 0, "G": np.eye(d), "b": None}]

    def add(family, param, draw, G, b=None):
        out.append({"family": family, "param": float(param), "draw": draw, "G": G, "b": b})

    for draw in range(n_draws):
        signs = rng.choice([-1.0, 1.0], size=d)
        signs[rng.integers(d)] = -1.0  # at least one flip
        add("sign_flip", 0, draw, np.diag(signs))
        add("permutation", 0, draw, np.eye(d)[rng.permutation(d)])
        add("orthogonal_haar", 0, draw, haar_orthogonal(d, rng))
        add("random_linear", 0, draw, rng.normal(size=(d, d)) / np.sqrt(d))
        for sigma in (0.1, 0.3):
            add("scale_anisotropic", sigma, draw, np.diag(np.exp(rng.normal(0, sigma, size=d))))
        for c in (0.5, 1.0, 2.0):
            u = rng.normal(size=d)
            add("translation", c, draw, np.eye(d), c * std * u / np.linalg.norm(u))
        for angle in angles_deg:
            add("rotation_global", angle, draw, rotation_by_angle(d, angle, rng))
    for scale in (0.5, 0.8, 1.25, 2.0):
        add("scale_isotropic", scale, 0, scale * np.eye(d))
    for n_planes in (1, 3):
        planes = oscillatory_planes(Z_train, n_planes)
        if len(planes) < n_planes:
            continue
        for angle in angles_deg:
            G = np.eye(d)
            for plane in planes:
                G = plane_rotation(plane["U"], np.deg2rad(angle)) @ G
            add(f"rotation_dynamics_top{n_planes}", angle, 0, G)
    return out


def invariance_profile(model, X_eval, Z_train, critic=None, seed=0, batch_size=512,
                       max_batches=None, n_draws=3):
    """
    Frozen-critic bound for each map in ``transformation_suite`` (I1).

    Returns rows with ``bound`` and ``delta`` = bound(identity) - bound(map); delta near 0
    means the critic cannot distinguish that map from the identity.
    """
    rng = np.random.default_rng(seed)
    Z_eval = encode(model, X_eval)
    rows = []
    for t in transformation_suite(Z_train, rng, n_draws=n_draws):
        bound = critic_bound_under_transform(model, None, t["G"], t["b"], critic=critic,
                                             batch_size=batch_size, seed=seed,
                                             max_batches=max_batches, Z=Z_eval)
        rows.append({"family": t["family"], "param": t["param"], "draw": t["draw"],
                     "bound": bound})
    identity = rows[0]["bound"]
    for row in rows:
        row["delta"] = identity - row["bound"]
    return rows


def objective_sensitivity(model, X, Z_train, critic=None, batch_size=512, seed=0, max_batches=4):
    """
    Mean squared gradient of the frozen-critic InfoNCE bound w.r.t. the latents, summed over
    time bins and past/future, per latent coordinate and per principal axis of ``Z_train``.
    """
    critic = model.critic if critic is None else critic
    T, d, device = model.T, model.ydim, model.device
    Z = torch.as_tensor(encode(model, X), dtype=torch.float32, device=device)
    _, sv, Vt = np.linalg.svd(Z_train - Z_train.mean(axis=0), full_matrices=False)
    V = torch.as_tensor(Vt.T, dtype=torch.float32, device=device)
    offsets = torch.arange(2 * T, device=device)
    coord, principal = torch.zeros(d, device=device), torch.zeros(d, device=device)
    batches = _window_batches(len(Z) - 2 * T, batch_size, seed, max_batches)
    for idx in batches:
        z_past, z_future = _latent_windows(Z, torch.as_tensor(idx, device=device), T, offsets)
        z_past.requires_grad_(True)
        z_future.requires_grad_(True)
        bound = infonce_lower_bound(critic(z_past, z_future))
        g_past, g_future = torch.autograd.grad(bound, (z_past, z_future))
        grads = torch.cat([g_past.reshape(-1, T, d), g_future.reshape(-1, T, d)], dim=1)
        coord += (grads ** 2).sum(dim=(0, 1))
        principal += ((grads @ V) ** 2).sum(dim=(0, 1))
    coord, principal = coord / len(batches), principal / len(batches)
    return {"energy_by_coordinate": coord.cpu().numpy(),
            "energy_by_principal_axis": principal.cpu().numpy(),
            "principal_axis_variance": sv ** 2 / (len(Z_train) - 1)}


def recover_linear_map(model, Z_train, Z_eval, critic=None, parametrization="orthogonal",
                       seed=0, steps=500, lr=1e-2, batch_size=512, init_angle_deg=None,
                       init_G=None):
    """
    Self-recovery (I2): learn z -> z G^T + b on the model's own latents by maximizing the
    frozen-critic bound, starting from a rotation away from the correct answer G = I.

    The start is Haar-random by default, or ``init_angle_deg`` away from the identity in
    every plane of a random basis (the basin-radius test), or the matrix ``init_G`` (e.g. one
    plane at 180 degrees, or a reflection). parametrization="orthogonal"
    keeps G a rotation (G = expm(S - S^T) G0), which asks only whether the critic pins down
    orientation; "linear" lets G (and b) be any matrix.
    """
    critic = model.critic if critic is None else critic
    T, d, device = model.T, model.ydim, model.device
    rng = np.random.default_rng(seed)
    if init_G is not None:
        if init_angle_deg is not None:
            raise ValueError("pass init_angle_deg or init_G, not both")
        start = np.asarray(init_G, dtype=np.float64)
    else:
        start = haar_orthogonal(d, rng) if init_angle_deg is None else rotation_by_angle(d, init_angle_deg, rng)
    G0 = torch.as_tensor(start, dtype=torch.float32, device=device)
    Z = torch.as_tensor(Z_train, dtype=torch.float32, device=device)
    S = torch.zeros(d, d, device=device, requires_grad=True)
    W = G0.clone().requires_grad_(True)
    b = torch.zeros(d, device=device, requires_grad=True)
    params = [S] if parametrization == "orthogonal" else [W, b]
    if parametrization not in ("orthogonal", "linear"):
        raise ValueError(f"Unknown parametrization {parametrization!r}")
    optimizer = torch.optim.Adam(params, lr=lr)
    critic_params = list(critic.parameters())
    requires = [p.requires_grad for p in critic_params]
    for p in critic_params:
        p.requires_grad_(False)

    def current_map():
        if parametrization == "orthogonal":
            return torch.matrix_exp(S - S.T) @ G0, torch.zeros(d, device=device)
        return W, b

    offsets = torch.arange(2 * T, device=device)
    generator = torch.Generator().manual_seed(seed)
    n_windows = len(Z) - 2 * T
    history = []
    try:
        for step in range(steps):
            idx = torch.randperm(n_windows, generator=generator)[:batch_size].to(device)
            G, bias = current_map()
            z_past, z_future = _latent_windows(Z @ G.T + bias, idx, T, offsets)
            bound = infonce_lower_bound(critic(z_past, z_future))
            optimizer.zero_grad()
            (-bound).backward()
            optimizer.step()
            if step % 50 == 0 or step == steps - 1:
                history.append({"step": step, "bound": float(bound.detach())})
    finally:
        for p, r in zip(critic_params, requires):
            p.requires_grad_(r)

    with torch.no_grad():
        G, bias = current_map()
        G, bias = G.cpu().numpy(), bias.cpu().numpy()
    Z_eval = np.asarray(Z_eval, dtype=np.float64)
    Z_mapped = Z_eval @ G.T + bias
    residual = ((Z_mapped - Z_eval) ** 2).sum() / ((Z_eval - Z_eval.mean(axis=0)) ** 2).sum()
    singular = np.linalg.svd(G, compute_uv=False)
    return {"G": G, "b": bias, "parametrization": parametrization, "seed": int(seed),
            "init_angle_deg": None if init_angle_deg is None else float(init_angle_deg),
            "distance_from_identity": float(np.linalg.norm(G - np.eye(d)) / np.sqrt(d)),
            "initial_distance_from_identity": float(
                np.linalg.norm(G0.cpu().numpy() - np.eye(d)) / np.sqrt(d)),
            "direct_r2_vs_identity": float(1.0 - residual),
            "singular_values_min_max": [float(singular.min()), float(singular.max())],
            "initial_det": float(np.sign(np.linalg.det(start))),
            "initial_max_angle_deg": float(eigen_angles(start)[0]),
            "final_max_angle_deg": (float(eigen_angles(G)[0]) if parametrization == "orthogonal"
                                    else None),
            "history": history}


# ---------------------------------------------------------------------------
# WS3: critic-selected, rotation-refined read-ins for a population without correspondence
# ---------------------------------------------------------------------------
#
# Read-in family: z = C Q S^-1 P (g * (x - m)) + mu
#   P, S, m   the target's own top-d principal axes, their standard deviations and the
#             feature means (unlabeled target training data): S^-1 P (x - m) is whitened
#   C, mu     a square root of the source latent covariance (C C^T = Cov z_src) and the
#             source latent mean (neural-only source statistics)
#   Q         an orthogonal d x d matrix: the only thing selection and refinement search over
#   g         optional per-feature gain (1 unless the gain stage runs)
# With g = 1 every Q gives latents whose training mean and covariance equal the source's,
# so the critic can only prefer one Q over another through temporal structure.

def whitened_pca(X_train, d):
    """Top-``d`` principal axes of (unlabeled) training data, with the scales that whiten them."""
    X = np.asarray(X_train, dtype=np.float64)
    if d > min(X.shape):
        raise ValueError(f"d={d} exceeds the data rank bound {min(X.shape)}")
    mean = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    variance = s ** 2 / (len(X) - 1)
    return {"mean": mean, "components": Vt[:d], "scale": np.sqrt(variance[:d]),
            "explained_variance_ratio": float(variance[:d].sum() / variance.sum())}


def pca_whiten(pca, X):
    """S^-1 P (x - m): whitened principal-component scores (identity covariance on train)."""
    return ((np.asarray(X, dtype=np.float64) - pca["mean"]) @ pca["components"].T) / pca["scale"]


def latent_color(Z_train):
    """Mean and symmetric square root C of the latent covariance, so z = C w + mu with w white."""
    Z = np.asarray(Z_train, dtype=np.float64)
    evals, evecs = np.linalg.eigh(np.cov(Z, rowvar=False))
    evals = np.clip(evals, 1e-12, None)
    return {"mean": Z.mean(axis=0), "C": (evecs * np.sqrt(evals)) @ evecs.T,
            "C_inv": (evecs / np.sqrt(evals)) @ evecs.T}


def canonical_readin(pca, color, Q, gain=None):
    """
    Linear read-in (W, b), z = W x + b, of the WS3 family for rotation ``Q`` and optional
    per-feature ``gain``.
    """
    K = color["C"] @ np.asarray(Q, dtype=np.float64) @ (pca["components"] / pca["scale"][:, None])
    if gain is not None:
        K = K * np.asarray(gain, dtype=np.float64)[None, :]
    return {"W": K, "b": color["mean"] - K @ pca["mean"]}


def apply_readin(readin, X):
    return np.asarray(X, dtype=np.float64) @ readin["W"].T + readin["b"]


def oracle_rotation(Y_train, Z_src_train, color):
    """
    The Q that best maps whitened target scores onto whitened simultaneous source latents
    (orthogonal Procrustes over O(d)). Uses source latents at the same time points, so it is
    a reference for simultaneous recordings only, never a method.
    """
    Y = np.asarray(Y_train, dtype=np.float64)
    W = (np.asarray(Z_src_train, dtype=np.float64) - color["mean"]) @ color["C_inv"].T
    U, _, Vt = np.linalg.svd(W.T @ Y)
    return U @ Vt


def _window_tensor(Y, idx, offsets):
    return Y[idx[:, None] + offsets]  # (batch, 2T, d)


def _bound_from_windows(critic, Zw, T):
    n = Zw.shape[0]
    return infonce_lower_bound(critic(Zw[:, :T].reshape(n, -1), Zw[:, T:].reshape(n, -1)))


def _frozen(critic):
    params = list(critic.parameters())
    requires = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(False)
    return params, requires


def score_rotations(critic, Y_train, color, rotations, T, device, batch_size=512, seed=0,
                    max_batches=8):
    """
    Frozen-critic InfoNCE bound of z = C Q y + mu for every Q in ``rotations``, on the same
    seeded windows of the whitened target scores ``Y_train`` (so the scores are paired).
    """
    Y = torch.as_tensor(np.asarray(Y_train), dtype=torch.float32, device=device)
    C = torch.as_tensor(color["C"], dtype=torch.float32, device=device)
    mu = torch.as_tensor(color["mean"], dtype=torch.float32, device=device)
    batches = [torch.as_tensor(b, device=device)
               for b in _window_batches(len(Y) - 2 * T, batch_size, seed, max_batches)]
    offsets = torch.arange(2 * T, device=device)
    windows = [_window_tensor(Y, idx, offsets) for idx in batches]
    was_training = critic.training
    critic.eval()
    scores = []
    try:
        with torch.no_grad():
            for Q in rotations:
                M = C @ torch.as_tensor(np.asarray(Q), dtype=torch.float32, device=device)
                scores.append(float(np.mean([float(_bound_from_windows(critic, w @ M.T + mu, T))
                                             for w in windows])))
    finally:
        critic.train(was_training)
    return np.asarray(scores)


def select_rotation(scores, M):
    """Index of the best-scoring start among the first ``M`` (M=1 is random selection)."""
    if not 1 <= M <= len(scores):
        raise ValueError(f"M={M} must be in [1, {len(scores)}]")
    return int(np.argmax(np.asarray(scores)[:M]))


def refine_readin(critic, X_train, pca, color, Q0, T, device, steps=600, lr=1e-2,
                  gain_steps=0, gain_lr=1e-2, batch_size=512, seed=0):
    """
    Maximize the frozen-critic bound over the WS3 read-in family, starting from ``Q0``.

    Stage 1 (``steps``): rotation only, Q = expm(A - A^T) Q0 with A initialized at 0 (the
    parametrization of the Nov 9 basin test, so its basin radius applies; it stays in
    Q0's connected component of O(d), i.e. keeps det Q0). Moments stay matched exactly.
    Stage 2 (``gain_steps`` > 0): Q fixed, per-input-feature gain g = exp(gamma), gamma at 0.

    Returns Q (after stage 1), gain (ones if stage 2 is skipped) and the bound history.
    """
    params, requires = _frozen(critic)
    Xc = torch.as_tensor(np.asarray(X_train, dtype=np.float64) - pca["mean"], dtype=torch.float32,
                         device=device)
    K = torch.as_tensor(pca["components"] / pca["scale"][:, None], dtype=torch.float32, device=device)
    Y = Xc @ K.T
    C = torch.as_tensor(color["C"], dtype=torch.float32, device=device)
    mu = torch.as_tensor(color["mean"], dtype=torch.float32, device=device)
    Q0_t = torch.as_tensor(np.asarray(Q0), dtype=torch.float32, device=device)
    d = Q0_t.shape[0]
    offsets = torch.arange(2 * T, device=device)
    generator = torch.Generator().manual_seed(seed)
    n_windows = len(Y) - 2 * T
    history = []
    was_training = critic.training
    critic.eval()  # the critic is a fixed function; no dropout/batch-norm updates
    try:
        A = torch.zeros(d, d, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([A], lr=lr)
        for step in range(steps):
            idx = torch.randperm(n_windows, generator=generator)[:batch_size].to(device)
            Q = torch.matrix_exp(A - A.T) @ Q0_t
            bound = _bound_from_windows(critic, _window_tensor(Y, idx, offsets) @ (C @ Q).T + mu, T)
            optimizer.zero_grad()
            (-bound).backward()
            optimizer.step()
            if step % 50 == 0 or step == steps - 1:
                history.append({"stage": "rotation", "step": step, "bound": float(bound.detach())})
        with torch.no_grad():
            Q = torch.matrix_exp(A - A.T) @ Q0_t
        gamma = torch.zeros(Xc.shape[1], device=device, requires_grad=True)
        if gain_steps > 0:
            M = (C @ Q @ K).detach()
            optimizer = torch.optim.Adam([gamma], lr=gain_lr)
            for step in range(gain_steps):
                idx = torch.randperm(n_windows, generator=generator)[:batch_size].to(device)
                Xw = _window_tensor(Xc, idx, offsets) * torch.exp(gamma)
                bound = _bound_from_windows(critic, Xw @ M.T + mu, T)
                optimizer.zero_grad()
                (-bound).backward()
                optimizer.step()
                if step % 50 == 0 or step == gain_steps - 1:
                    history.append({"stage": "gain", "step": step, "bound": float(bound.detach())})
    finally:
        critic.train(was_training)
        for p, r in zip(params, requires):
            p.requires_grad_(r)
    Q = Q.cpu().numpy().astype(np.float64)
    U, _, Vt = np.linalg.svd(Q)  # remove float32 drift so Q is orthogonal to machine precision
    return {"Q": U @ Vt, "gain": torch.exp(gamma).detach().cpu().numpy().astype(np.float64),
            "history": history}
