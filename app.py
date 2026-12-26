"""
app.py — Clean Streamlit UI for "Goli Kahan Se Chali?"

Run:  streamlit run app.py   (or double-click run_app.bat)
"""

from __future__ import annotations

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
        "actual": None,
    }


ss.setdefault("audio_setup", default_setup(ss.room_w, ss.room_h))
ss.setdefault("audio_files", {})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def fmt_kappa(k: float) -> str:
    return "∞" if not np.isfinite(k) else (f"{k:,.1f}" if k < 1e5 else f"{k:.2e}")


def verdict(diag: te.Diagnostics, amp_m_per_ms: float) -> str:
    order = {"good": 0, "ok": 1, "ill": 2}
    amp_q = "good" if amp_m_per_ms < 0.5 else ("ok" if amp_m_per_ms < 1.5 else "ill")
    return max(diag.quality, amp_q, key=order.get)


def verdict_label(q: str) -> str:
    return {"good": "Good", "ok": "Moderate", "ill": "Poor"}[q]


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
# Header
# =========================================================================== #
st.title("Goli Kahan Se Chali?", icon=":material/my_location:")
st.caption("Pinpoint where the gunshot came from.")

setup = ss.audio_setup
ver = ss.setup_ver
c = te.speed_of_sound(ss.temp_c)

# =========================================================================== #
# Area & Phone Coordinates (tucked cleanly in one dropdown)
# =========================================================================== #
n_cur_phones = len(setup.get("phones", []))
with st.expander(
    f"Area & phone coordinates ({ss.room_w:g} m × {ss.room_h:g} m, {n_cur_phones} phones)",
    icon=":material/tune:",
    expanded=False,
):
    rc1, rc2 = st.columns([1.3, 1], gap="large")
    with rc1:
        st.markdown("**Phone positions in meters** — pick one corner of the area as `(0, 0)`")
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

        st.markdown("**Sync point** (known spot of the first calibration sound)")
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
            "Save coordinates (.json)",
            json.dumps(cur_setup, indent=2),
            "setup.json",
            "application/json",
            icon=":material/download:",
        )
        up_setup = st.file_uploader("Load coordinates (.json)", type=["json"], key=f"setup_up_{ver}")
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
# Upload Audio Files
# =========================================================================== #
with st.container(border=True):
    ups = st.file_uploader(
        "Upload 4–6 phone audio recordings (.wav, .m4a, .mp3)",
        type=AUDIO_TYPES,
        accept_multiple_files=True,
    )
    if ups:
        ss.audio_files = {u.name: u.getvalue() for u in ups}
    elif ss.audio_files:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Loaded: **{len(ss.audio_files)} audio files**")
            if st.button("Clear recordings", icon=":material/close:"):
                ss.audio_files = {}
                st.rerun()

files = ss.audio_files
if not files:
    st.stop()

if len(a_phones) < 4:
    st.error("Please add at least 4 phone coordinates above.", icon=":material/error:")
    st.stop()

# =========================================================================== #
# Audio Processing & Localization
# =========================================================================== #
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

# =========================================================================== #
# Result Display
# =========================================================================== #
if problems or not (np.all(np.isfinite(t_sync_raw)) and np.all(np.isfinite(t_evt_raw))):
    st.warning(
        "Could not detect both sounds on: "
        + ", ".join(f"Phone {i + 1}" for i in problems)
        + ". Open 'Audio waveforms & file matching' below to inspect or adjust sensitivity.",
        title="Check audio waveforms",
        icon=":material/warning:",
    )
else:
    res, offsets, t_al = te.localize_from_raw(
        a_phones, (sync_x, sync_y), t_sync_raw, t_evt_raw, c,
        refine=ss.refine, box=te.room_box(room_w, room_h),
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
        f"The other phones heard it {other_delays.min():.1f}–{other_delays.max():.1f} ms later."
        if other_delays.size else ""
    )

    st.success(
        f"**Phone {first_heard_idx + 1}** heard the gunshot first ({dists_to_shot[closest_idx]:.2f} m away). "
        f"{delay_span}",
        title=f"Gunshot pinpointed at ({est[0]:.2f} m, {est[1]:.2f} m) — closest to Phone {closest_idx + 1}",
        icon=":material/my_location:",
    )

    if len(set(assigned)) < len(assigned):
        st.warning(
            "Two phones are assigned the same audio file — open 'Audio waveforms & file matching' below to fix.",
            icon=":material/warning:",
        )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Gunshot location",
        f"({est[0]:.2f} m, {est[1]:.2f} m)",
        icon=":material/pin_drop:",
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
        "Sensor placement quality",
        verdict_label(q),
        icon=":material/verified:",
        border=True,
        height="stretch",
    )

    dof = len(a_phones) - 3
    sigma_hat = float(np.sqrt(np.sum((resid / 1e3) ** 2) / dof)) if dof > 0 else 0.0
    ellipse = None
    if sigma_hat > 0 and res.diag.rank == 3:
        maj, mino, ang, _, _ = te.error_ellipse(te.position_covariance(a_phones, est, c, sigma_hat))
        ellipse = (tuple(est), maj, mino, ang, "95% confidence region")

    map_col, order_col = st.columns([1.6, 1], gap="large")
    with map_col:
        fig = plots.room_map(
            room_w, room_h, a_phones,
            sync=(sync_x, sync_y),
            est=est,
            lin_est=res.linear_xy if ss.refine else None,
            closest_idx=closest_idx,
            hyperbolas=(res.delta_d, res.rows, res.ref, c),
            ellipse=ellipse,
            title="Pinpointed gunshot location",
        )
        st.pyplot(fig, width="stretch")

    with order_col:
        with st.container(border=True):
            st.markdown("#### Which phone heard the gunshot first?")
            order = np.argsort(t_al)
            order_rows = []
            for rank_idx, idx in enumerate(order):
                tag = "1st (closest)" if rank_idx == 0 else f"+{delays_ms[idx]:.2f} ms"
                order_rows.append({
                    "Phone": f"Phone {idx + 1}",
                    "Arrival delay": tag,
                    "Distance to gunshot": f"{dists_to_shot[idx]:.2f} m",
                })
            st.dataframe(pd.DataFrame(order_rows).set_index("Phone"), width="stretch")

# =========================================================================== #
# Optional Waveforms & File Matching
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

    st.markdown("**2. Waveforms** (yellow line = sync signal, red line = gunshot)")
    st.pyplot(plots.waveforms(signals, sr, assigned, t_sync_raw, t_evt_raw), width="stretch")

    st.markdown("**3. Fine-tune timestamps** (optional millisecond offset if an echo interfered)")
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
