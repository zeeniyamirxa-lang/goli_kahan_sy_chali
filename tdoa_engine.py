"""
tdoa_engine.py — the pure linear-algebra core of "Goli Kahan Se Chali?"

Everything here is plain NumPy so it can be explained line by line in the viva.

Pipeline
--------
1. Clock sync      : use a calibration ("sync") clap at a KNOWN spot to remove each
                     phone's unknown clock offset.
2. Linearize       : subtract phone-1's squared range equation from every other
                     phone's -> x^2 + y^2 cancels -> linear system  A u = b,
                     u = [x, y, d1]^T.
3. Least squares   : solve A u = b (lstsq / normal equations / QR / SVD-pseudoinverse).
4. Diagnostics     : singular values, rank, null space, cond(A), cond(A^T A),
                     projection check (A^T r = 0).
5. Refinement      : Gauss-Newton on the true (non-linear) arrival-time model,
                     i.e. repeated linear least squares with a Jacobian.
6. Uncertainty     : covariance  sigma^2 (J^T J)^-1  -> eigen-decomposition ->
                     95% error ellipse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SPEED_OF_SOUND = 343.0  # m/s at ~20 degC

# Thresholds for the geometry-quality label (tuned on 5-phone room layouts, see README)
KAPPA_GOOD = 20.0
KAPPA_OK = 60.0


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #
def speed_of_sound(temp_c: float) -> float:
    """Speed of sound in dry air (m/s) as a function of temperature in degC."""
    return float(331.3 * np.sqrt(1.0 + temp_c / 273.15))


def distances(points: np.ndarray, src) -> np.ndarray:
    """Euclidean distance from every row of `points` (N,2) to `src` (2,)."""
    points = np.asarray(points, dtype=float)
    src = np.asarray(src, dtype=float)
    return np.sqrt(np.sum((points - src) ** 2, axis=1))


# --------------------------------------------------------------------------- #
# Step A — clock synchronisation with the sync clap
# --------------------------------------------------------------------------- #
def clock_offsets(phones, sync_pos, t_sync_raw, c: float = SPEED_OF_SOUND) -> np.ndarray:
    """
    offset_i = t_sync_raw_i - tau_i,   tau_i = |phone_i - sync| / c

    offset_i is the reading of phone i's clock at the instant the sync clap was
    emitted. Subtracting it puts every phone on one shared clock whose zero is
    the sync-clap emission.
    """
    tau = distances(phones, sync_pos) / c
    return np.asarray(t_sync_raw, dtype=float) - tau


def align_times(t_raw, offsets) -> np.ndarray:
    """t_aligned_i = t_raw_i - offset_i."""
    return np.asarray(t_raw, dtype=float) - np.asarray(offsets, dtype=float)


# --------------------------------------------------------------------------- #
# Step B — build the linear system A u = b
# --------------------------------------------------------------------------- #
def build_system(phones, t_aligned, c: float = SPEED_OF_SOUND, ref: int = 0):
    """
    For i != ref (call ref "phone 1"):

        Delta d_i = c (t_i - t_1) = d_i - d_1

        2(x1-xi) x + 2(y1-yi) y - 2 Delta d_i d1 = Delta d_i^2 - (xi^2+yi^2) + (x1^2+y1^2)

    Returns A (N-1, 3), b (N-1,), delta_d (N-1,), and the phone indices of the rows.
    """
    phones = np.asarray(phones, dtype=float)
    t = np.asarray(t_aligned, dtype=float)
    n = len(phones)
    rows = [i for i in range(n) if i != ref]
    x1, y1 = phones[ref]
    xi, yi = phones[rows, 0], phones[rows, 1]
    dd = c * (t[rows] - t[ref])

    A = np.column_stack([2.0 * (x1 - xi), 2.0 * (y1 - yi), -2.0 * dd])
    b = dd ** 2 - (xi ** 2 + yi ** 2) + (x1 ** 2 + y1 ** 2)
    return A, b, dd, rows


# --------------------------------------------------------------------------- #
# Step C — four ways to solve the least-squares problem
# --------------------------------------------------------------------------- #
def solve_lstsq(A, b) -> np.ndarray:
    """NumPy's LAPACK least squares (SVD based, the 'official' answer)."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def solve_normal_equations(A, b) -> np.ndarray:
    """u = (A^T A)^-1 A^T b.  Squares the condition number -> least stable."""
    try:
        return np.linalg.solve(A.T @ A, A.T @ b)
    except np.linalg.LinAlgError:
        return np.full(A.shape[1], np.nan)


def solve_qr(A, b) -> np.ndarray:
    """A = QR  ->  R u = Q^T b  (back substitution). Stable, cond stays cond(A)."""
    Q, R = np.linalg.qr(A)  # reduced QR
    try:
        return np.linalg.solve(R, Q.T @ b)
    except np.linalg.LinAlgError:
        return np.full(A.shape[1], np.nan)


def solve_pinv(A, b, rtol: float = 1e-10) -> np.ndarray:
    """A = U S V^T  ->  u = V S^+ U^T b. Drops tiny singular values (rank-deficient safe)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s > rtol * s.max() if s.max() > 0 else np.zeros_like(s, dtype=bool)
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    return Vt.T @ (s_inv * (U.T @ b))


SOLVERS = {
    "lstsq (NumPy/LAPACK)": solve_lstsq,
    "Normal equations (AᵀA)⁻¹Aᵀb": solve_normal_equations,
    "QR (Rû = Qᵀb)": solve_qr,
    "SVD pseudoinverse (VΣ⁺Uᵀb)": solve_pinv,
}


# --------------------------------------------------------------------------- #
# Step D — diagnostics
# --------------------------------------------------------------------------- #
@dataclass
class Diagnostics:
    singular_values: np.ndarray
    cond: float
    cond_normal: float
    rank: int
    null_vector: Optional[np.ndarray]
    quality: str  # "good" | "ok" | "ill"


def diagnose(A, rtol: float = 1e-9) -> Diagnostics:
    U, s, Vt = np.linalg.svd(A)
    smax = s.max() if s.size else 0.0
    rank = int(np.sum(s > rtol * smax)) if smax > 0 else 0
    with np.errstate(divide="ignore"):
        cond = float(s[0] / s[-1]) if s[-1] > rtol * smax else float("inf")
    cond_normal = cond ** 2 if np.isfinite(cond) else float("inf")
    null_vec = Vt[-1] if rank < A.shape[1] else None
    return Diagnostics(s, cond, cond_normal, rank, null_vec, quality_label(cond))


def quality_label(kappa: float) -> str:
    if not np.isfinite(kappa) or kappa >= KAPPA_OK:
        return "ill"
    if kappa >= KAPPA_GOOD:
        return "ok"
    return "good"


# --------------------------------------------------------------------------- #
# Step E — Gauss-Newton refinement on the true model  t_i = t0 + d_i / c
# --------------------------------------------------------------------------- #
def toa_jacobian(phones, xy, c: float) -> np.ndarray:
    """Jacobian of model t_i = t0 + |p - p_i|/c with respect to (x, y, t0)."""
    phones = np.asarray(phones, dtype=float)
    diff = np.asarray(xy, dtype=float) - phones
    d = np.maximum(np.sqrt(np.sum(diff ** 2, axis=1)), 1e-9)
    return np.column_stack([diff[:, 0] / (c * d), diff[:, 1] / (c * d), np.ones(len(phones))])


def best_t0(phones, t_aligned, xy, c: float) -> float:
    return float(np.mean(np.asarray(t_aligned) - distances(phones, xy) / c))


def time_residuals(phones, t_aligned, xy, t0, c: float) -> np.ndarray:
    """Measured minus predicted arrival time for every phone (seconds)."""
    return np.asarray(t_aligned) - (t0 + distances(phones, xy) / c)


def default_search_box(phones, margin_factor: float = 2.0, min_margin: float = 5.0):
    """Box around the phones; the answer is never allowed to run off to infinity."""
    phones = np.asarray(phones, dtype=float)
    lo, hi = phones.min(axis=0), phones.max(axis=0)
    m = max(min_margin, margin_factor * float(np.max(hi - lo)))
    return (lo[0] - m, hi[0] + m, lo[1] - m, hi[1] + m)


def _clip_xy(xy, box):
    return np.array([np.clip(xy[0], box[0], box[1]), np.clip(xy[1], box[2], box[3])])


def gauss_newton(phones, t_aligned, c: float, init_xy, max_iter: int = 50, tol: float = 1e-10,
                 box=None):
    """
    Minimise sum_i (t_i - t0 - d_i/c)^2 over (x, y, t0).
    Each iteration solves the LINEAR least-squares problem  J delta = r.
    `box` = (xmin, xmax, ymin, ymax) keeps the iterate in a sensible region
    (clustered phones only sense a direction, so the cost can keep falling
    all the way to infinity).
    Returns (x, y, t0, history) — history holds (x, y, cost) per iteration.
    """
    phones = np.asarray(phones, dtype=float)
    t = np.asarray(t_aligned, dtype=float)
    box = box if box is not None else default_search_box(phones)
    init_xy = _clip_xy(np.nan_to_num(np.asarray(init_xy, dtype=float)), box)
    p = np.array([init_xy[0], init_xy[1], best_t0(phones, t, init_xy, c)], dtype=float)

    def cost(q):
        r = time_residuals(phones, t, q[:2], q[2], c)
        return float(r @ r)

    history = [(p[0], p[1], cost(p))]
    for _ in range(max_iter):
        r = time_residuals(phones, t, p[:2], p[2], c)
        J = toa_jacobian(phones, p[:2], c)
        delta = np.linalg.lstsq(J, r, rcond=None)[0]
        # backtracking: never accept a step that makes things worse
        step, c0 = 1.0, cost(p)
        while step > 1e-4 and cost(p + step * delta) > c0:
            step *= 0.5
        new = p + step * delta
        new[:2] = _clip_xy(new[:2], box)
        delta = (new - p) / step
        p = new
        history.append((p[0], p[1], cost(p)))
        if np.linalg.norm(step * delta[:2]) < tol:
            break
    return p[0], p[1], p[2], history


# --------------------------------------------------------------------------- #
# Step F — uncertainty ellipse from eigenvalues of the covariance
# --------------------------------------------------------------------------- #
def position_covariance(phones, xy, c: float, sigma_t: float) -> np.ndarray:
    """2x2 covariance of (x, y) for i.i.d. timing noise with std sigma_t (seconds)."""
    J = toa_jacobian(phones, xy, c)
    JtJ = J.T @ J
    try:
        cov = sigma_t ** 2 * np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        return np.full((2, 2), np.inf)
    return cov[:2, :2]


def error_ellipse(cov_xy: np.ndarray, conf_chi2: float = 5.991):
    """
    Eigen-decompose the covariance: the eigenvectors are the ellipse axes,
    sqrt(chi2 * eigenvalue) are the semi-axis lengths (95% for chi2 = 5.991).
    Returns (semi_major, semi_minor, angle_deg, eigvals, eigvecs).
    """
    if not np.all(np.isfinite(cov_xy)):
        return np.inf, np.inf, 0.0, np.array([np.inf, np.inf]), np.eye(2)
    vals, vecs = np.linalg.eigh(cov_xy)  # ascending
    vals = np.maximum(vals, 0.0)
    major = np.sqrt(conf_chi2 * vals[1])
    minor = np.sqrt(conf_chi2 * vals[0])
    angle = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    return float(major), float(minor), angle, vals, vecs


# --------------------------------------------------------------------------- #
# Full localisation
# --------------------------------------------------------------------------- #
@dataclass
class LocalizationResult:
    phones: np.ndarray
    t_aligned: np.ndarray
    c: float
    ref: int
    A: np.ndarray
    b: np.ndarray
    delta_d: np.ndarray
    rows: list
    u_hat: np.ndarray                 # [x, y, d1] from lstsq
    solver_results: dict              # name -> u
    residual_vec: np.ndarray          # r = b - A u
    residual_norm: float
    projection: np.ndarray            # A u  (projection of b onto col(A))
    At_r: np.ndarray                  # should be ~0 (orthogonality)
    diag: Diagnostics
    d1_geometric: float               # |(x̂,ŷ) - phone_ref|, compare with û[2]
    linear_xy: np.ndarray
    linear_time_resid_ms: np.ndarray
    refined_xy: Optional[np.ndarray] = None
    refined_t0: Optional[float] = None
    refined_time_resid_ms: Optional[np.ndarray] = None
    gn_history: list = field(default_factory=list)

    @property
    def best_xy(self) -> np.ndarray:
        if self.refined_xy is not None and np.all(np.isfinite(self.refined_xy)):
            return self.refined_xy
        return self.linear_xy


def localize(phones, t_aligned, c: float = SPEED_OF_SOUND, ref: int = 0, refine: bool = True,
             box=None) -> LocalizationResult:
    phones = np.asarray(phones, dtype=float)
    t = np.asarray(t_aligned, dtype=float)
    if len(phones) < 4:
        raise ValueError("Need at least 4 phones for 2-D TDOA with the linear method.")

    A, b, dd, rows = build_system(phones, t, c, ref)
    diag = diagnose(A)

    u_hat = solve_pinv(A, b) if diag.rank < 3 else solve_lstsq(A, b)
    solver_results = {name: f(A, b) for name, f in SOLVERS.items()}

    proj = A @ u_hat
    r = b - proj
    lin_xy = u_hat[:2].copy()
    d1_geo = float(np.linalg.norm(lin_xy - phones[ref]))
    t0_lin = best_t0(phones, t, lin_xy, c)
    lin_res = time_residuals(phones, t, lin_xy, t0_lin, c) * 1e3

    res = LocalizationResult(
        phones=phones, t_aligned=t, c=c, ref=ref, A=A, b=b, delta_d=dd, rows=rows,
        u_hat=u_hat, solver_results=solver_results, residual_vec=r,
        residual_norm=float(np.linalg.norm(r)), projection=proj, At_r=A.T @ r,
        diag=diag, d1_geometric=d1_geo, linear_xy=lin_xy, linear_time_resid_ms=lin_res,
    )

    if refine and diag.rank == 3:
        x, y, t0, hist = gauss_newton(phones, t, c, lin_xy, box=box)
        res.refined_xy = np.array([x, y])
        res.refined_t0 = t0
        res.refined_time_resid_ms = time_residuals(phones, t, res.refined_xy, t0, c) * 1e3
        res.gn_history = hist
    return res


def localize_from_raw(phones, sync_pos, t_sync_raw, t_event_raw, c: float = SPEED_OF_SOUND,
                      ref: int = 0, refine: bool = True, box=None):
    """Clock-sync then localize. Returns (result, offsets, t_aligned)."""
    offsets = clock_offsets(phones, sync_pos, t_sync_raw, c)
    t_al = align_times(t_event_raw, offsets)
    return localize(phones, t_al, c, ref, refine, box), offsets, t_al


def error_per_ms(phones, xy, c: float = SPEED_OF_SOUND) -> float:
    """Expected RMS position error (m) caused by 1 ms of timing noise at spot xy."""
    cov = position_covariance(phones, xy, c, 1e-3)
    tr = float(np.trace(cov))
    return float(np.sqrt(tr)) if np.isfinite(tr) and tr >= 0 else float("inf")


def room_box(w: float, h: float, margin: float = 0.5):
    """Search box = the room plus a margin (as a fraction of its size)."""
    mx, my = margin * w, margin * h
    return (-mx, w + mx, -my, h + my)


# --------------------------------------------------------------------------- #
# Default sensor layout
# --------------------------------------------------------------------------- #
def preset_layout(name: str, w: float, h: float, n: int = 5) -> np.ndarray:
    m = 0.5  # margin from boundary
    if name == "Spread Around Room":
        pts = [(m, m), (w - m, m), (w - m, h - m), (m, h - m), (w / 2, h - m), (w / 2, m)]
        return np.array(pts[:n])
    raise ValueError(f"Unknown layout {name!r}")
