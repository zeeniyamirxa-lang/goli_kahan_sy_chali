"""
app.py — Tactical Acoustic Gunshot Localization UI ("Goli Kahan Se Chali?")

Run:  streamlit run app.py
"""

from __future__ import annotations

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
ss.setdefault("temp_c", 20)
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
        background: radial-gradient(circle at 12% 20%, rgba(244, 63, 94, 0.18), transparent 45%),
                    radial-gradient(circle at 88% 80%, rgba(56, 189, 248, 0.12), transparent 45%),
                    linear-gradient(135deg, #0F172A 0%, #111827 60%, #0D1322 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.1rem;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
      }
      .goli-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #FDA4AF;
        background: rgba(244, 63, 94, 0.14);
        border: 1px solid rgba(244, 63, 94, 0.32);
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
      }
      .goli-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #F43F5E;
        box-shadow: 0 0 8px #F43F5E;
      }
      .goli-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.15;
      }
      .goli-sub {
        font-size: 0.98rem;
        color: #94A3B8;
        margin: 0.3rem 0 0 0;
      }
      .goli-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
      }
      .goli-chip {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 0.45rem 0.8rem;
        font-size: 0.8rem;
        color: #CBD5E1;
      }
      .goli-chip strong {
        color: #F8FAFC;
        font-weight: 700;
      }
      .goli-lock {
        background: linear-gradient(135deg, rgba(136, 19, 55, 0.38) 0%, rgba(15, 23, 42, 0.92) 62%, rgba(6, 78, 59, 0.28) 100%);
        border: 1px solid rgba(244, 63, 94, 0.42);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin: 0.5rem 0 0.9rem 0;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 10px 28px rgba(244, 63, 94, 0.12);
      }
      .goli-lock-label {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: #FDA4AF;
        margin-bottom: 0.25rem;
      }
      .goli-lock-main {
        font-size: 1.5rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
      }
      .goli-lock-desc {
        font-size: 0.9rem;
        color: #CBD5E1;
        margin-top: 0.25rem;
      }
      .goli-nearest-pill {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.45);
        border-radius: 12px;
        padding: 0.65rem 1rem;
        text-align: right;
      }
      .goli-nearest-pill .lbl {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6EE7B7;
        font-weight: 700;
      }
      .goli-nearest-pill .val {
        font-size: 1.2rem;
        font-weight: 800;
        color: #ECFDF5;
      }
      .goli-sensor-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.45rem;
      }
      .goli-sensor-pill {
        font-size: 0.76rem;
        color: #CBD5E1;
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.25rem 0.55rem;
      }
      .goli-sensor-pill b {
        color: #38BDF8;
      }
      .goli-timeline-row {
        background: #0E1525;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.68rem 0.85rem;
        margin-bottom: 0.55rem;
      }
      .goli-timeline-row.first {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(14, 21, 37, 0.95));
        border-color: rgba(16, 185, 129, 0.5);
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
        color: #F1F5F9;
      }
      .goli-tl-badge-first {
        font-size: 0.7rem;
        font-weight: 700;
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 0.12rem 0.48rem;
        border-radius: 999px;
        margin-left: 0.4rem;
      }
      .goli-tl-meta {
        font-size: 0.82rem;
        color: #94A3B8;
      }
      .goli-tl-meta strong {
        color: #E2E8F0;
      }
      .goli-bar-bg {
        width: 100%;
        height: 6px;
        background: #1A2438;
        border-radius: 999px;
        overflow: hidden;
      }
      .goli-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #38BDF8, #F43F5E);
      }
      .goli-bar-fill.first {
        background: linear-gradient(90deg, #10B981, #34D399);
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
c = te.speed_of_sound(ss.temp_c)

# Hero Banner
n_cur_phones = len(setup.get("phones", []))
st.html(
    f"""
    <div class="goli-hero">
      <div>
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
    f"Area & phone coordinates ({ss.room_w:g} m × {ss.room_h:g} m · Sync at ({setup['sync'][0]:g}, {setup['sync'][1]:g}))",
    icon=":material/tune:",
    expanded=False,
):
    rc1, rc2 = st.columns([1.3, 1], gap="large")
    with rc1:
        st.markdown("**Phone coordinates in meters** — bottom-left corner is `(0, 0)`")
        pdf = st.data_editor(
            phones_frame(setup["phones"]),
            num_rows="dynamic",
            key=f"aud_ph_{ver}",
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

        ss.temp_c = st.slider("Air temperature (°C)", -5, 45, int(ss.temp_c))
        c = te.speed_of_sound(ss.temp_c)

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
                ss.audio_setup = json.loads(up_setup.getvalue())
                ss.pending_room_w = float(ss.audio_setup.get("room_w", room_w))
                ss.pending_room_h = float(ss.audio_setup.get("room_h", room_h))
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
            pills_html += f'<span class="goli-sensor-pill"><b style="color:#FBBF24">★ Sync</b> ({sync_x:g}m, {sync_y:g}m)</span>'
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
auto_sync_arr = np.array(auto_sync, dtype=float)
auto_evt_arr = np.array(auto_evt, dtype=float)
if use_gcc and not problems:
    auto_sync_arr = au.refine_with_gcc(signals, sr, auto_sync_arr)
    auto_evt_arr = au.refine_with_gcc(signals, sr, auto_evt_arr)

nudge_key = f"nudge_store_{ver}_{'|'.join(assigned)}"
if nudge_key not in ss or len(ss[nudge_key]) != len(a_phones):
    ss[nudge_key] = np.zeros((len(a_phones), 2), dtype=float)
nudges = ss[nudge_key]

t_sync_raw = auto_sync_arr + nudges[:, 0] / 1e3
t_evt_raw = auto_evt_arr + nudges[:, 1] / 1e3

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

    st.markdown("**3. Fine-tune timestamps** (optional millisecond offset)")
    ndf = pd.DataFrame(
        {
            "Sync auto (s)": auto_sync_arr,
            "Gunshot auto (s)": auto_evt_arr,
            "Sync offset (ms)": nudges[:, 0],
            "Gunshot offset (ms)": nudges[:, 1],
        },
        index=[f"P{i + 1}" for i in range(len(a_phones))],
    )
    edited_ndf = st.data_editor(
        ndf,
        key=f"nudge_ed_{ver}_{'|'.join(assigned)}",
        disabled=["Sync auto (s)", "Gunshot auto (s)"],
        width="stretch",
        column_config={
            "Sync auto (s)": st.column_config.NumberColumn(format="%.5f"),
            "Gunshot auto (s)": st.column_config.NumberColumn(format="%.5f"),
        },
    )
    new_nudges = np.column_stack([
        edited_ndf["Sync offset (ms)"].to_numpy(float),
        edited_ndf["Gunshot offset (ms)"].to_numpy(float),
    ])
    if not np.allclose(new_nudges, nudges, equal_nan=True):
        ss[nudge_key] = new_nudges
        st.rerun()

    d1, d2, d3, d4 = st.columns(4)
    ss["det_min_sep"] = d1.number_input("Min gap between sounds (s)", 0.2, 10.0, min_sep, 0.1)
    ss["det_rel_h"] = d2.slider("Peak sensitivity", 0.02, 0.9, rel_h, 0.01)
    ss["det_onset_frac"] = d3.slider("Onset fraction", 0.05, 0.8, onset_frac, 0.05)
    ss["det_gcc"] = d4.checkbox("Cross-correlation alignment", value=use_gcc)
