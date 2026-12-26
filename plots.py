"""
plots.py — Matplotlib figures for the Streamlit app (big fonts for a projector).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

PHONE_COLORS = ["#2563eb", "#9333ea", "#0891b2", "#ea580c", "#16a34a", "#db2777", "#4b5563", "#ca8a04"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def room_map(room_w, room_h, phones, *, sync=None, true_src=None, est=None, lin_est=None,
             closest_idx=None, hyperbolas=None, ellipse=None, cloud=None, cloud_lin=None,
             heat=None, heat_label="", title="Room map", figsize=(8, 6.0)):
    """
    hyperbolas : (delta_d, rows, ref, c) -> draws |p-pi| - |p-pref| = delta_d_i
    ellipse    : (center_xy, major, minor, angle_deg[, label])
    heat       : (xs, ys, Z) background heatmap
    """
    phones = np.asarray(phones, dtype=float)
    fig, ax = plt.subplots(figsize=figsize)
    pad = 0.6
    ax.set_xlim(-pad, room_w + pad)
    ax.set_ylim(-pad, room_h + pad)

    if heat is not None:
        xs, ys, Z = heat
        Zp = np.where(np.isfinite(Z), Z, np.nan)
        vmax = np.nanpercentile(Zp, 95) if np.any(np.isfinite(Zp)) else 1
        im = ax.pcolormesh(xs, ys, Zp, shading="auto", cmap="magma_r", vmin=np.nanmin(Zp), vmax=vmax, alpha=0.85)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(heat_label)

    ax.add_patch(Rectangle((0, 0), room_w, room_h, fill=False, lw=2.2, ec="#111827"))

    if hyperbolas is not None:
        dd, rows, ref, c = hyperbolas
        gx = np.linspace(-pad, room_w + pad, 400)
        gy = np.linspace(-pad, room_h + pad, 400)
        X, Y = np.meshgrid(gx, gy)
        d_ref = np.hypot(X - phones[ref, 0], Y - phones[ref, 1])
        for k, i in enumerate(rows):
            F = np.hypot(X - phones[i, 0], Y - phones[i, 1]) - d_ref - dd[k]
            ax.contour(X, Y, F, levels=[0], colors=[PHONE_COLORS[i % len(PHONE_COLORS)]],
                       linewidths=1.3, linestyles="--", alpha=0.75)

    if cloud_lin is not None and len(cloud_lin):
        ax.scatter(cloud_lin[:, 0], cloud_lin[:, 1], s=7, c="#f59e0b", alpha=0.35, label="Linear LS (noisy trials)")
    if cloud is not None and len(cloud):
        ax.scatter(cloud[:, 0], cloud[:, 1], s=7, c="#ef4444", alpha=0.35, label="Refined (noisy trials)")

    if ellipse is not None:
        (cx, cy), major, minor, ang = ellipse[:4]
        lab = ellipse[4] if len(ellipse) > 4 else "95% error ellipse"
        if np.isfinite(major) and 0 < major < 50 * max(room_w, room_h):
            ax.add_patch(Ellipse((cx, cy), 2 * major, 2 * minor, angle=ang, fill=False,
                                 ec="#dc2626", lw=2, ls="-", label=lab))

    for i, (x, y) in enumerate(phones):
        col = PHONE_COLORS[i % len(PHONE_COLORS)]
        if closest_idx is not None and i == closest_idx:
            ax.scatter([x], [y], marker="o", s=520, facecolors="none", edgecolors="#16a34a",
                       linewidths=2.4, zorder=4, label="Closest phone (heard first)")
        ax.scatter([x], [y], marker="s", s=170, c=col, edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(f"P{i + 1}", (x, y), xytext=(7, 7), textcoords="offset points",
                    fontsize=12, fontweight="bold", color=col, zorder=6)

    if sync is not None:
        ax.scatter([sync[0]], [sync[1]], marker="*", s=320, c="#facc15", edgecolors="#111827",
                   linewidths=1, zorder=6, label="Sync point")
    if true_src is not None:
        ax.scatter([true_src[0]], [true_src[1]], marker="X", s=230, c="#16a34a", edgecolors="white",
                   linewidths=1.2, zorder=7, label="Actual gunshot")
    if lin_est is not None and np.all(np.isfinite(lin_est)):
        ax.scatter([lin_est[0]], [lin_est[1]], marker="o", s=150, facecolors="none", edgecolors="#f59e0b",
                   linewidths=2.2, zorder=7, label="Linear LS estimate")
    if est is not None and np.all(np.isfinite(est)):
        ax.scatter([est[0]], [est[1]], marker="o", s=170, c="#dc2626", edgecolors="white",
                   linewidths=1.5, zorder=8, label="Estimated gunshot")
        if true_src is not None:
            ax.plot([true_src[0], est[0]], [true_src[1], est[1]], c="#dc2626", lw=1, ls=":", zorder=6)

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.11),
                  ncol=3, fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


def singular_values_bar(s, title="Singular values of A"):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    labels = [f"σ{i + 1}" for i in range(len(s))]
    vals = np.maximum(np.asarray(s, dtype=float), 1e-16)
    bars = ax.bar(labels, vals, color=["#2563eb", "#7c3aed", "#dc2626"][: len(s)])
    ax.set_yscale("log")
    ax.set_title(title, fontsize=11)
    for b, v in zip(bars, s):
        ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, max(v, 1e-16)), ha="center",
                    va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def waveforms(signals, sr, names, sync_t, evt_t, title="Phone waveforms & detected gunshot"):
    n = len(signals)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.35 * n + 0.6), sharex=True)
    axes = np.atleast_1d(axes)
    for i, (ax, x) in enumerate(zip(axes, signals)):
        t = np.arange(len(x)) / sr
        step = max(1, len(x) // 20000)  # decimate for drawing speed only
        ax.plot(t[::step], x[::step], lw=0.6, c=PHONE_COLORS[i % len(PHONE_COLORS)])
        if sync_t[i] is not None and np.isfinite(sync_t[i]):
            ax.axvline(sync_t[i], c="#ca8a04", lw=1.6, label="sync")
        if evt_t[i] is not None and np.isfinite(evt_t[i]):
            ax.axvline(evt_t[i], c="#dc2626", lw=1.6, label="gunshot")
        ax.set_ylabel(f"P{i + 1}", rotation=0, labelpad=18, fontweight="bold")
        ax.set_yticks([])
        ax.text(0.995, 0.85, names[i], transform=ax.transAxes, ha="right", fontsize=8, color="#6b7280")
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[-1].set_xlabel("time on each phone's own clock (s)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def zoom_events(signals, sr, sync_t, evt_t, pre_ms=10, post_ms=40):
    """Zoomed view (ms) around each detected onset so echoes/early triggers are visible."""
    n = len(signals)
    fig, axes = plt.subplots(n, 2, figsize=(10, 1.2 * n + 0.8), sharex="col")
    axes = np.atleast_2d(axes)
    for i, x in enumerate(signals):
        for j, (tt, name, col) in enumerate(((sync_t[i], "Sync signal", "#ca8a04"), (evt_t[i], "Gunshot", "#dc2626"))):
            ax = axes[i, j]
            ax.set_yticks([])
            if tt is None or not np.isfinite(tt):
                continue
            k0 = int((tt - pre_ms / 1000) * sr)
            k1 = int((tt + post_ms / 1000) * sr)
            k0c, k1c = max(0, k0), min(len(x), k1)
            seg_t = (np.arange(k0c, k1c) / sr - tt) * 1000
            ax.plot(seg_t, x[k0c:k1c], lw=0.8, c=PHONE_COLORS[i % len(PHONE_COLORS)])
            ax.axvline(0, c=col, lw=1.5)
            if i == 0:
                ax.set_title(name, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"P{i + 1}", rotation=0, labelpad=18, fontweight="bold")
    axes[-1, 0].set_xlabel("ms from detected onset")
    axes[-1, 1].set_xlabel("ms from detected onset")
    fig.tight_layout()
    return fig


def residual_bar(resid_ms, title="Arrival-time residuals per phone"):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    r = np.asarray(resid_ms, dtype=float)
    ax.bar([f"P{i + 1}" for i in range(len(r))], r, color=[PHONE_COLORS[i % len(PHONE_COLORS)] for i in range(len(r))])
    ax.axhline(0, c="k", lw=0.8)
    ax.set_ylabel("ms")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig
