"""
app.py — Tactical Acoustic Gunshot Localization UI ("Goli Kahan Se Chali?")

Run:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

import audio_utils as au
import plots
import tdoa_engine as te

AUDIO_TYPES = ["wav", "flac", "ogg", "m4a", "mp3", "aac", "3gp", "opus", "amr", "mp4", "webm"]
APP_DIR = os.path.dirname(os.path.abspath(__file__))
HERO_IMG_PATH = os.path.join(APP_DIR, "assets", "aerial_firing.jpg")


@st.cache_data(show_spinner=False)
def _hero_bg_uri() -> str:
    if not os.path.isfile(HERO_IMG_PATH):
        return ""
    with open(HERO_IMG_PATH, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"

st.set_page_config(
    page_title="Goli Kahan Se Chali?",
    page_icon=":material/my_location:",
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("room_w", 8.0)
ss.setdefault("room_h", 6.0)
ss.setdefault("n_phones", 5)
ss.setdefault("refine", True)
ss.setdefault("setup_ver", 0)

for k in ("room_w", "room_h"):
    pk = f"pending_{k}"
    if pk in ss:
        ss[k] = ss.pop(pk)


def default_setup(w: float, h: float) -> dict:
    return {
        "room_w": w,
        "room_h": h,
        "phones": te.preset_layout("Spread Around Room", w, h, 5).tolist(),
        "sync": [round(w / 2, 2), round(h / 2, 2)],
    }


ss.setdefault("audio_setup", default_setup(ss.room_w, ss.room_h))
ss.setdefault("audio_files", {})


# --------------------------------------------------------------------------- #
# Styling & custom visual cards
# --------------------------------------------------------------------------- #
st.html(
    """
    <style>
      .goli-hero {
        position: relative;
        overflow: hidden;
        background-color: #183832;
        border: 1px solid #314e42;
        border-radius: 18px;
        padding: 2rem 2.1rem;
        margin-bottom: 1.15rem;
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1.2rem;
        min-height: 215px;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
      }
      .goli-hero-bg {
        position: absolute;
        inset: 0;
        background-size: cover;
        background-position: center 8%;
        opacity: 0.48;
        filter: grayscale(100%) contrast(1.15);
        pointer-events: none;
      }
      .goli-hero-overlay {
        position: absolute;
        inset: 0;
        background: linear-gradient(
          95deg,
          rgba(15, 8, 6, 0.94) 0%,
          rgba(24, 56, 50, 0.78) 42%,
          rgba(49, 78, 66, 0.22) 100%
        );
        pointer-events: none;
      }
      .goli-hero-content, .goli-chips {
        position: relative;
        z-index: 2;
      }
      .goli-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        color: #cccacd;
        background: rgba(74, 109, 92, 0.32);
        border: 1px solid #6b8973;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
      }
      .goli-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #958c7f;
        box-shadow: 0 0 8px #cccacd;
      }
      .goli-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #cccacd;
        margin: 0;
        line-height: 1.12;
      }
      .goli-sub {
        font-size: 0.98rem;
        color: #abb4b3;
        margin: 0.35rem 0 0 0;
      }
      .goli-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
      }
      .goli-chip {
        background: rgba(15, 8, 6, 0.72);
        border: 1px solid #485957;
        border-radius: 10px;
        padding: 0.48rem 0.85rem;
        font-size: 0.8rem;
        color: #a5a8af;
        backdrop-filter: blur(6px);
      }
      .goli-chip strong {
        color: #cccacd;
        font-weight: 700;
      }
      .goli-lock {
        background: linear-gradient(135deg, #183832 0%, #314e42 58%, #1e2d29 100%);
        border: 1px solid #6b8973;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin: 0.5rem 0 0.9rem 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
      }
      .goli-lock-label {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: #abb4b3;
        margin-bottom: 0.25rem;
      }
      .goli-lock-main {
        font-size: 1.5rem;
        font-weight: 800;
        color: #cccacd;
        margin: 0;
      }
      .goli-lock-desc {
        font-size: 0.9rem;
        color: #abb4b3;
        margin-top: 0.25rem;
      }
      .goli-nearest-pill {
        background: rgba(15, 8, 6, 0.55);
        border: 1px solid #6b8973;
        border-radius: 12px;
        padding: 0.65rem 1rem;
        text-align: right;
      }
      .goli-nearest-pill .lbl {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #958c7f;
        font-weight: 700;
      }
      .goli-nearest-pill .val {
        font-size: 1.2rem;
        font-weight: 800;
        color: #cccacd;
      }
      .goli-sensor-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.45rem;
      }
      .goli-sensor-pill {
        font-size: 0.76rem;
        color: #cccacd;
        background: #0f1c19;
        border: 1px solid #314e42;
        border-radius: 8px;
        padding: 0.28rem 0.6rem;
      }
      .goli-sensor-pill b {
        color: #6b8973;
      }
      .goli-timeline-row {
        background: #0f1c19;
        border: 1px solid #314e42;
        border-radius: 12px;
        padding: 0.68rem 0.85rem;
        margin-bottom: 0.55rem;
      }
      .goli-timeline-row.first {
        background: linear-gradient(90deg, rgba(74, 109, 92, 0.34), rgba(24, 56, 50, 0.9));
        border-color: #6b8973;
      }
      .goli-tl-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.88rem;
        margin-bottom: 0.38rem;
      }
      .goli-tl-phone {
        font-weight: 700;
        color: #cccacd;
      }
      .goli-tl-badge-first {
        font-size: 0.7rem;
        font-weight: 700;
        color: #cccacd;
        background: #4a6d5c;
        border: 1px solid #6b8973;
        padding: 0.12rem 0.48rem;
        border-radius: 999px;
        margin-left: 0.4rem;
      }
      .goli-tl-meta {
        font-size: 0.82rem;
        color: #a5a8af;
      }
      .goli-tl-meta strong {
        color: #cccacd;
      }
      .goli-bar-bg {
        width: 100%;
        height: 6px;
        background: #183832;
        border-radius: 999px;
        overflow: hidden;
      }
      .goli-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #485957, #958c7f);
      }
      .goli-bar-fill.first {
        background: linear-gradient(90deg, #4a6d5c, #6b8973);
      }
    </style>
    """
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def verdict(diag: te.Diagnostics, amp_m_per_ms: float) -> str:
    order = {"good": 0, "ok": 1, "ill": 2}
    amp_q = "good" if amp_m_per_ms < 0.5 else ("ok" if amp_m_per_ms < 1.5 else "ill")
    return max(diag.quality, amp_q, key=order.get)


def verdict_label(q: str) -> str:
    return {"good": "Optimal", "ok": "Moderate", "ill": "Poor"}[q]


def phones_frame(arr) -> pd.DataFrame:
    arr = np.asarray(arr, dtype=float)
    return pd.DataFrame(
        {"x (m)": arr[:, 0], "y (m)": arr[:, 1]},
        index=[f"P{i + 1}" for i in range(len(arr))],
    )


def frame_to_phones(df: pd.DataFrame) -> np.ndarray:
    return df[["x (m)", "y (m)"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)


def guess_assignment(names: list[str], n: int) -> list[str | None]:
    out: list[str | None] = [None] * n
    used = set()
    for k in range(n):
        for nm in names:
            nums = re.findall(r"\d+", os.path.splitext(nm)[0])
            if nm not in used and nums and int(nums[-1]) == k + 1:
                out[k] = nm
                used.add(nm)
                break
    rest = [nm for nm in sorted(names) if nm not in used]
    for k in range(n):
        if out[k] is None and rest:
            out[k] = rest.pop(0)
    return out


@st.cache_data(show_spinner=False)
def cached_decode(data: bytes, name: str, hp: float):
    x, sr = au.load_audio(data, name)
    return au.highpass(x, sr, hp), sr


# =========================================================================== #
# Area & Phone Coordinates state
# =========================================================================== #
setup = ss.audio_setup
ver = ss.setup_ver
c = te.SPEED_OF_SOUND

# Hero Banner with blended aerial firing backdrop
n_cur_phones = int(np.clip(ss.n_phones, 4, 6))
hero_uri = _hero_bg_uri()
bg_div = f'<div class="goli-hero-bg" style="background-image:url(\'{hero_uri}\');"></div>' if hero_uri else ""
st.html(
    f"""
    <div class="goli-hero">
      {bg_div}
      <div class="goli-hero-overlay"></div>
      <div class="goli-hero-content">
        <div class="goli-tag"><span class="goli-dot"></span> Acoustic TDOA Radar</div>
        <h1 class="goli-title">Goli Kahan Se Chali?</h1>
        <p class="goli-sub">Pinpoint where the gunshot came from.</p>
      </div>
      <div class="goli-chips">
        <div class="goli-chip">Area <strong>{ss.room_w:g} m × {ss.room_h:g} m</strong></div>
        <div class="goli-chip">Sensors <strong>{n_cur_phones} Phones</strong></div>
        <div class="goli-chip">Sound Speed <strong>{c:.1f} m/s</strong></div>
      </div>
    </div>
    """
)

# =========================================================================== #
# Coordinates Expander (always accessible, clean & compact)
# =========================================================================== #
with st.expander(
    "Area & phone coordinates",
    icon=":material/tune:",
    expanded=False,
    key="coords_expander",
):
    rc1, rc2 = st.columns([1.3, 1], gap="large")
    with rc1:
        n_phones = st.segmented_control(
            "Number of phones (4–6)",
            options=[4, 5, 6],
            default=n_cur_phones,
            selection_mode="single",
            key=f"n_ph_sel_{ver}",
        )
        if n_phones is None:
            n_phones = n_cur_phones
        if n_phones != ss.n_phones:
            ss.n_phones = n_phones
            st.rerun()

        defaults = te.preset_layout("Spread Around Room", ss.room_w, ss.room_h, n_phones)
        saved_pts = np.asarray(setup["phones"], dtype=float)
        if len(saved_pts) >= n_phones:
            init_pts = saved_pts[:n_phones]
        else:
            init_pts = np.vstack([saved_pts, defaults[len(saved_pts):n_phones]])

        st.markdown("**Phone coordinates in meters** — bottom-left corner is `(0, 0)`")
        pdf = st.data_editor(
            phones_frame(init_pts),
            num_rows="fixed",
            key=f"aud_ph_{ver}_{n_phones}",
            width="stretch",
        )
        a_phones = frame_to_phones(pdf)
    with rc2:
        rw1, rw2 = st.columns(2)
        room_w = rw1.number_input("Area width (m)", min_value=1.0, max_value=500.0, step=0.5, key="room_w")
        room_h = rw2.number_input("Area length (m)", min_value=1.0, max_value=500.0, step=0.5, key="room_h")

        st.markdown("**Sync point** (first calibration sound)")
        s1, s2 = st.columns(2)
        sync_x = s1.number_input("Sync x (m)", value=float(setup["sync"][0]), step=0.05, key=f"syx_{ver}")
        sync_y = s2.number_input("Sync y (m)", value=float(setup["sync"][1]), step=0.05, key=f"syy_{ver}")

        cur_setup = {
            "room_w": room_w,
            "room_h": room_h,
            "phones": a_phones.tolist(),
            "sync": [sync_x, sync_y],
            "c": c,
        }
        st.download_button(
            "Export coordinates (.json)",
            json.dumps(cur_setup, indent=2),
            "setup.json",
            "application/json",
            icon=":material/download:",
        )
        up_setup = st.file_uploader("Import coordinates (.json)", type=["json"], key=f"setup_up_{ver}")
        if up_setup is not None:
            try:
                loaded = json.loads(up_setup.getvalue())
                pts = loaded.get("phones", [])[:6]
                if len(pts) < 4:
                    raise ValueError("Setup file must have between 4 and 6 phones.")
                loaded["phones"] = pts
                ss.audio_setup = loaded
                ss.n_phones = len(pts)
                ss.pending_room_w = float(loaded.get("room_w", room_w))
                ss.pending_room_h = float(loaded.get("room_h", room_h))
                ss.setup_ver += 1
                st.rerun()
            except Exception as e:
                st.error(f"Could not read setup file: {e}", icon=":material/error:")


# =========================================================================== #
# STANDBY VIEW (when no files uploaded yet) vs ACTIVE RADAR VIEW
# =========================================================================== #
if not ss.audio_files:
    left_col, right_col = st.columns([1.05, 1.35], gap="large")
    with left_col:
        with st.container(border=True):
            st.markdown("#### Upload sensor recordings")
            st.caption("Drop all 4–6 smartphone audio files (`.wav`, `.m4a`, `.mp3`) recorded simultaneously around the area.")
            ups = st.file_uploader(
                "Select phone audio files",
                type=AUDIO_TYPES,
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            if ups:
                ss.audio_files = {u.name: u.getvalue() for u in ups}
                st.rerun()

        with st.container(border=True):
            st.markdown("#### Active sensor positions")
            pills_html = "".join(
                f'<span class="goli-sensor-pill"><b>P{i + 1}</b> ({p[0]:g}m, {p[1]:g}m)</span>'
                for i, p in enumerate(a_phones)
            )
            pills_html += f'<span class="goli-sensor-pill"><b style="color:#958c7f">★ Sync</b> ({sync_x:g}m, {sync_y:g}m)</span>'
            st.html(f'<div class="goli-sensor-strip">{pills_html}</div>')
            st.caption("Open **Area & phone coordinates** above whenever you want to update dimensions or sensor spots.")

    with right_col:
        with st.container(border=True):
            if len(a_phones) >= 1:
                st.pyplot(
                    plots.room_map(
                        room_w,
                        room_h,
                        a_phones,
                        sync=(sync_x, sync_y),
                        title="Perimeter Sensor Network (Standby)",
                        standby=True,
                    ),
                    width="stretch",
                )
    st.stop()

# =========================================================================== #
# ACTIVE VIEW (Audio files loaded)
# =========================================================================== #
with st.container(border=True):
    u_col1, u_col2 = st.columns([3.5, 1], vertical_alignment="center")
    with u_col1:
        ups2 = st.file_uploader(
            "Replace or upload new phone recordings (.wav, .m4a, .mp3)",
            type=AUDIO_TYPES,
            accept_multiple_files=True,
        )
        if ups2:
            ss.audio_files = {u.name: u.getvalue() for u in ups2}
    with u_col2:
        st.caption(f"Active batch: **{len(ss.audio_files)} recordings**")
        if st.button("Clear recordings", icon=":material/delete:", width="stretch"):
            ss.audio_files = {}
            st.rerun()

files = ss.audio_files
if len(a_phones) < 4:
    st.error("Please configure at least 4 phone coordinates above.", icon=":material/error:")
    st.stop()

# --------------------------------------------------------------------------- #
# Signal Processing & TDOA Localization
# --------------------------------------------------------------------------- #
names = list(files.keys())
guess = guess_assignment(names, len(a_phones))
for i in range(len(a_phones)):
    k = f"as_{i}_{ver}"
    if k not in ss or ss[k] not in names:
        ss[k] = guess[i] if guess[i] in names else names[0]
assigned = [ss[f"as_{i}_{ver}"] for i in range(len(a_phones))]

min_sep = float(ss.get("det_min_sep", 1.0))
rel_h = float(ss.get("det_rel_h", 0.08))
onset_frac = float(ss.get("det_onset_frac", 0.25))
hp = float(ss.get("det_hp", 150.0))
use_gcc = bool(ss.get("det_gcc", True))

signals, auto_sync, auto_evt, problems = [], [], [], []
for i, nm in enumerate(assigned):
    try:
        x, sr = cached_decode(files[nm], nm, hp)
    except au.AudioError as e:
        st.error(f"Phone {i + 1} ({nm}): {e}", icon=":material/error:")
        st.stop()
    signals.append(x)
    evs = au.detect_events(x, sr, min_sep, rel_h, onset_frac)
    if len(evs) >= 2:
        auto_sync.append(evs[0].onset_s)
        auto_evt.append(evs[1].onset_s)
    else:
        problems.append(i)
        auto_sync.append(evs[0].onset_s if evs else 0.0)
        auto_evt.append(np.nan)

sr = au.TARGET_SR
t_sync_raw = np.array(auto_sync, dtype=float)
t_evt_raw = np.array(auto_evt, dtype=float)
if use_gcc and not problems:
    t_sync_raw = au.refine_with_gcc(signals, sr, t_sync_raw)
    t_evt_raw = au.refine_with_gcc(signals, sr, t_evt_raw)

if problems or not (np.all(np.isfinite(t_sync_raw)) and np.all(np.isfinite(t_evt_raw))):
    st.warning(
        "Could not detect both acoustic peaks on: "
        + ", ".join(f"Phone {i + 1}" for i in problems)
        + ". Open 'Audio waveforms & file matching' below to inspect or adjust sensitivity.",
        title="Check audio waveforms",
        icon=":material/warning:",
    )
else:
    res, offsets, t_al = te.localize_from_raw(
        a_phones,
        (sync_x, sync_y),
        t_sync_raw,
        t_evt_raw,
        c,
        refine=ss.refine,
        box=te.room_box(room_w, room_h),
    )
    est = res.best_xy if ss.refine else res.linear_xy
    resid = (
        res.refined_time_resid_ms
        if (ss.refine and res.refined_time_resid_ms is not None)
        else res.linear_time_resid_ms
    )

    dists_to_shot = te.distances(a_phones, est)
    closest_idx = int(np.argmin(dists_to_shot))
    first_heard_idx = int(np.argmin(t_al))
    delays_ms = (t_al - t_al.min()) * 1e3

    amp = te.error_per_ms(a_phones, est, c)
    q = verdict(res.diag, amp)

    other_delays = delays_ms[delays_ms > 1e-6]
    delay_span = (
        f"Phone {first_heard_idx + 1} detected the shockwave first; remaining sensors registered it "
        f"{other_delays.min():.2f}–{other_delays.max():.2f} ms later."
        if other_delays.size
        else f"Phone {first_heard_idx + 1} detected the shockwave first."
    )

    # Glowing Target Lock Banner
    st.html(
        f"""
        <div class="goli-lock">
          <div>
            <div class="goli-lock-label">● Target Locked · Gunshot Pinpointed</div>
            <div class="goli-lock-main">Coordinates: ({est[0]:.2f} m, {est[1]:.2f} m)</div>
            <div class="goli-lock-desc">{html.escape(delay_span)}</div>
          </div>
          <div class="goli-nearest-pill">
            <div class="lbl">Closest Sensor</div>
            <div class="val">Phone {closest_idx + 1} · {dists_to_shot[closest_idx]:.2f} m</div>
          </div>
        </div>
        """
    )

    if len(set(assigned)) < len(assigned):
        st.warning(
            "Two sensors are mapped to the same audio file — open 'Audio waveforms & file matching' below to fix.",
            icon=":material/warning:",
        )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Gunshot coordinates",
        f"({est[0]:.2f} m, {est[1]:.2f} m)",
        icon=":material/my_location:",
        border=True,
        height="stretch",
    )
    k2.metric(
        "Closest phone (heard 1st)",
        f"Phone {closest_idx + 1} ({dists_to_shot[closest_idx]:.2f} m)",
        icon=":material/smartphone:",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Sensor network geometry",
        verdict_label(q),
        icon=":material/radar:",
        border=True,
        height="stretch",
    )

    dof = len(a_phones) - 3
    sigma_hat = float(np.sqrt(np.sum((resid / 1e3) ** 2) / dof)) if dof > 0 else 0.0
    ellipse = None
    if sigma_hat > 0 and res.diag.rank == 3:
        maj, mino, ang, _, _ = te.error_ellipse(te.position_covariance(a_phones, est, c, sigma_hat))
        ellipse = (tuple(est), maj, mino, ang, "95% confidence region")

    map_col, order_col = st.columns([1.55, 1], gap="large")
    with map_col:
        with st.container(border=True):
            fig = plots.room_map(
                room_w,
                room_h,
                a_phones,
                sync=(sync_x, sync_y),
                est=est,
                lin_est=res.linear_xy if ss.refine else None,
                closest_idx=closest_idx,
                hyperbolas=(res.delta_d, res.rows, res.ref, c),
                ellipse=ellipse,
                title="Triangulated Gunshot Floorplan",
            )
            st.pyplot(fig, width="stretch")

    with order_col:
        with st.container(border=True):
            st.markdown("#### Acoustic arrival order")
            st.caption("Ranked from the sensor closest to the gunshot to the farthest.")
            order = np.argsort(t_al)
            max_d = max(float(delays_ms.max()), 0.01)
            rows_html = []
            for rank_idx, idx in enumerate(order):
                is_first = rank_idx == 0
                pct = 12.0 if is_first else min(100.0, 14.0 + 86.0 * (delays_ms[idx] / max_d))
                badge = '<span class="goli-tl-badge-first">HEARD 1ST</span>' if is_first else ""
                delay_lbl = "0.00 ms" if is_first else f"+{delays_ms[idx]:.2f} ms"
                cls = "first" if is_first else ""
                rows_html.append(
                    f"""
                    <div class="goli-timeline-row {cls}">
                      <div class="goli-tl-top">
                        <span class="goli-tl-phone">#{rank_idx + 1} · Phone {idx + 1}{badge}</span>
                        <span class="goli-tl-meta"><strong>{delay_lbl}</strong> &nbsp;·&nbsp; {dists_to_shot[idx]:.2f} m</span>
                      </div>
                      <div class="goli-bar-bg">
                        <div class="goli-bar-fill {cls}" style="width:{pct:.1f}%"></div>
                      </div>
                    </div>
                    """
                )
            st.html("".join(rows_html))

# =========================================================================== #
# Waveforms & File Matching
# =========================================================================== #
with st.expander(
    "Audio waveforms & file matching",
    icon=":material/graphic_eq:",
    expanded=bool(problems),
):
    st.markdown("**1. Match each uploaded file to its phone (`P1`–`P5`)**")
    acols = st.columns(min(len(a_phones), 5))
    changed_assign = False
    for i in range(len(a_phones)):
        cur_val = ss[f"as_{i}_{ver}"]
        pick = acols[i % len(acols)].selectbox(
            f"Phone {i + 1}",
            names,
            index=names.index(cur_val) if cur_val in names else 0,
            key=f"as_widget_{i}_{ver}",
        )
        if pick != cur_val:
            ss[f"as_{i}_{ver}"] = pick
            changed_assign = True
    if changed_assign:
        st.rerun()

    st.markdown("**2. Multi-channel waveforms** (gold dashed = sync signal, red solid = gunshot)")
    st.pyplot(plots.waveforms(signals, sr, assigned, t_sync_raw, t_evt_raw), width="stretch")
