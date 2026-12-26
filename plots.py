"""
plots.py — Dark tactical radar floorplan & forensic waveform figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

BG_CARD = "#0E1422"
BG_AXES = "#0B101C"
GRID_COL = "#1C273D"
BORDER_COL = "#334155"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_RED = "#F43F5E"
ACCENT_GREEN = "#10B981"
ACCENT_GOLD = "#FBBF24"

PHONE_COLORS = ["#38BDF8", "#A78BFA", "#34D399", "#FB923C", "#60A5FA", "#F472B6", "#2DD4BF", "#FACC15"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "text.color": TEXT_MAIN,
    "axes.labelcolor": TEXT_MUTED,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "figure.facecolor": BG_CARD,
    "axes.facecolor": BG_AXES,
    "axes.edgecolor": BORDER_COL,
})


def room_map(
    room_w,
    room_h,
    phones,
    *,
    sync=None,
    true_src=None,
    est=None,
    lin_est=None,
    closest_idx=None,
    hyperbolas=None,
    ellipse=None,
    title="Tactical Sensor Floorplan",
    standby=False,
    figsize=(8.2, 6.0),
):
    phones = np.asarray(phones, dtype=float)
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_AXES)

    pad_x = max(0.7, room_w * 0.10)
    pad_y = max(0.7, room_h * 0.10)
    ax.set_xlim(-pad_x, room_w + pad_x)
    ax.set_ylim(-pad_y, room_h + pad_y)

    # Subtle tactical meter grid
    ax.grid(True, color=GRID_COL, lw=0.7, ls="-", alpha=0.65, zorder=1)
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
        spine.set_linewidth(1.0)

    # Perimeter fill & crisp glowing boundary
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            room_w,
            room_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor="#11192B",
            edgecolor="#475569",
            lw=1.8,
            alpha=0.85,
            zorder=2,
        )
    )

    # Corner L-brackets for tactical radar aesthetic
    bl = min(room_w, room_h) * 0.06
    for cx, cy, dx, dy in ((0, 0, 1, 1), (room_w, 0, -1, 1), (room_w, room_h, -1, -1), (0, room_h, 1, -1)):
        ax.plot([cx, cx + dx * bl], [cy, cy], color="#64748B", lw=2.2, zorder=3)
        ax.plot([cx, cx], [cy, cy + dy * bl], color="#64748B", lw=2.2, zorder=3)

    # TDOA hyperbolas
    if hyperbolas is not None:
        dd, rows, ref, _ = hyperbolas
        gx = np.linspace(-pad_x, room_w + pad_x, 360)
        gy = np.linspace(-pad_y, room_h + pad_y, 360)
        X, Y = np.meshgrid(gx, gy)
        d_ref = np.hypot(X - phones[ref, 0], Y - phones[ref, 1])
        for k, i in enumerate(rows):
            F = np.hypot(X - phones[i, 0], Y - phones[i, 1]) - d_ref - dd[k]
            ax.contour(
                X, Y, F,
                levels=[0],
                colors=[PHONE_COLORS[i % len(PHONE_COLORS)]],
                linewidths=1.25,
                linestyles="--",
                alpha=0.45,
                zorder=3,
            )

    # 95% confidence ellipse
    if ellipse is not None:
        (cx, cy), major, minor, ang = ellipse[:4]
        lab = ellipse[4] if len(ellipse) > 4 else "95% confidence region"
        if np.isfinite(major) and 0 < major < 20 * max(room_w, room_h):
            ax.add_patch(
                Ellipse(
                    (cx, cy),
                    2 * major,
                    2 * minor,
                    angle=ang,
                    facecolor=ACCENT_RED,
                    alpha=0.10,
                    edgecolor=ACCENT_RED,
                    lw=1.3,
                    ls=":",
                    zorder=4,
                    label=lab,
                )
            )

    # Dashed range line from closest phone to gunshot
    if est is not None and closest_idx is not None and np.all(np.isfinite(est)):
        px, py = phones[closest_idx]
        dist_m = float(np.hypot(est[0] - px, est[1] - py))
        ax.plot([px, est[0]], [py, est[1]], color=ACCENT_GREEN, lw=1.6, ls="--", alpha=0.85, zorder=5)
        mx, my = (px + est[0]) / 2, (py + est[1]) / 2
        ax.annotate(
            f"{dist_m:.2f} m",
            (mx, my),
            fontsize=8.5,
            fontweight="bold",
            color="#D1FAE5",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#064E3B", edgecolor=ACCENT_GREEN, lw=0.9, alpha=0.92),
            zorder=8,
        )

    # Phone sensor nodes
    for i, (x, y) in enumerate(phones):
        col = PHONE_COLORS[i % len(PHONE_COLORS)]
        is_closest = closest_idx is not None and i == closest_idx
        if is_closest:
            ax.scatter([x], [y], s=580, facecolors="none", edgecolors=ACCENT_GREEN, linewidths=2.2, alpha=0.95, zorder=5)
            ax.scatter([x], [y], s=950, facecolors="none", edgecolors=ACCENT_GREEN, linewidths=1.0, alpha=0.35, zorder=4)

        ax.scatter(
            [x], [y],
            marker="o",
            s=190,
            c=col,
            edgecolors="#0B101C",
            linewidths=2.0,
            zorder=6,
            label="Phone sensors" if i == 0 else None,
        )
        lbl = ax.annotate(
            f"P{i + 1}",
            (x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10.5,
            fontweight="bold",
            color="#F8FAFC" if not is_closest else "#6EE7B7",
            zorder=7,
        )
        lbl.set_path_effects([pe.withStroke(linewidth=2.5, foreground=BG_AXES)])

    # Sync point
    if sync is not None:
        ax.scatter(
            [sync[0]], [sync[1]],
            marker="*",
            s=310,
            c=ACCENT_GOLD,
            edgecolors="#0B101C",
            linewidths=1.2,
            zorder=7,
            label="Sync point",
        )

    if true_src is not None:
        ax.scatter(
            [true_src[0]], [true_src[1]],
            marker="X",
            s=210,
            c=ACCENT_GREEN,
            edgecolors="#0B101C",
            linewidths=1.2,
            zorder=7,
            label="Actual gunshot",
        )

    # Pinpointed gunshot with pulsing radar target rings & crosshair
    if est is not None and np.all(np.isfinite(est)):
        ex, ey = float(est[0]), float(est[1])
        r_base = min(room_w, room_h)
        for rad, alp, lw in ((0.035 * r_base, 0.45, 1.5), (0.07 * r_base, 0.22, 1.1)):
            ax.add_patch(Circle((ex, ey), rad, fill=False, edgecolor=ACCENT_RED, lw=lw, alpha=alp, zorder=6))
        ch = 0.045 * r_base
        ax.plot([ex - ch, ex + ch], [ey, ey], color=ACCENT_RED, lw=1.1, alpha=0.7, zorder=6)
        ax.plot([ex, ex], [ey - ch, ey + ch], color=ACCENT_RED, lw=1.1, alpha=0.7, zorder=6)
        ax.scatter(
            [ex], [ey],
            marker="o",
            s=180,
            c=ACCENT_RED,
            edgecolors="#FFFFFF",
            linewidths=2.0,
            zorder=9,
            label="Pinpointed gunshot",
        )
        offset_y = -24 if ey > room_h * 0.78 else 16
        ax.annotate(
            f"({ex:.2f} m, {ey:.2f} m)",
            (ex, ey),
            xytext=(0, offset_y),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color="#FFE4E6",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#881337", edgecolor=ACCENT_RED, lw=1.1, alpha=0.94),
            zorder=10,
        )

    if standby:
        ax.text(
            room_w / 2,
            room_h * 0.14,
            "RADAR STANDBY  •  UPLOAD RECORDINGS TO TRIANGULATE",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#94A3B8",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0F172A", edgecolor="#334155", lw=1.0, alpha=0.9),
            zorder=8,
        )

    ax.set_aspect("equal")
    ax.set_xlabel("X coordinate (meters)", fontsize=10, labelpad=6)
    ax.set_ylabel("Y coordinate (meters)", fontsize=10, labelpad=6)
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_MAIN, pad=12)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        uniq = dict(zip(labels, handles))
        leg = ax.legend(
            uniq.values(),
            uniq.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=min(4, len(uniq)),
            fontsize=9,
            frameon=False,
        )
        for txt in leg.get_texts():
            txt.set_color(TEXT_MUTED)

    fig.tight_layout()
    return fig


def waveforms(signals, sr, names, sync_t, evt_t, title="Multi-Channel Acoustic Waveforms"):
    n = len(signals)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.25 * n + 0.7), sharex=True, dpi=130)
    fig.patch.set_facecolor(BG_CARD)
    axes = np.atleast_1d(axes)

    for i, (ax, x) in enumerate(zip(axes, signals)):
        ax.set_facecolor(BG_AXES)
        for sp in ax.spines.values():
            sp.set_color("#1E293B")
        t = np.arange(len(x)) / sr
        step = max(1, len(x) // 18000)
        col = PHONE_COLORS[i % len(PHONE_COLORS)]
        ax.plot(t[::step], x[::step], lw=0.65, c=col, alpha=0.9)
        ax.axhline(0, color="#1E293B", lw=0.6)

        if sync_t[i] is not None and np.isfinite(sync_t[i]):
            ax.axvline(sync_t[i], c=ACCENT_GOLD, lw=1.6, ls="--", label="Sync signal")
        if evt_t[i] is not None and np.isfinite(evt_t[i]):
            ax.axvline(evt_t[i], c=ACCENT_RED, lw=1.8, label="Gunshot")

        ax.set_ylabel(f"P{i + 1}", rotation=0, labelpad=18, fontweight="bold", color=col)
        ax.set_yticks([])
        ax.text(0.992, 0.80, names[i], transform=ax.transAxes, ha="right", fontsize=8.5, color=TEXT_MUTED)

    axes[0].legend(loc="upper left", fontsize=8.5, ncol=2, facecolor="#111827", edgecolor="#334155")
    axes[-1].set_xlabel("Recording time on each phone's clock (seconds)", color=TEXT_MUTED)
    fig.suptitle(title, fontweight="bold", fontsize=12, color=TEXT_MAIN)
    fig.tight_layout()
    return fig
