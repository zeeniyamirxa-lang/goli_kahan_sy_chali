"""
audio_utils.py — loading phone recordings and detecting the sync signal & gunshot.

Pipeline per file
-----------------
load (wav / flac / ogg natively, m4a / mp3 / aac / 3gp / opus via ffmpeg)
  -> mono -> resample to 48 kHz -> remove DC -> zero-phase high-pass
  -> short amplitude envelope -> two loudest events >= `min_sep` apart
  -> onset = where the envelope first rises above `onset_frac` x peak
  -> (optional) GCC-PHAT refinement of every phone against the reference phone.

Zero-phase filtering (sosfiltfilt) matters: an ordinary filter would delay the
signal and shift every timestamp.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from math import gcd
from typing import List, Optional

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d

TARGET_SR = 48_000
NATIVE_EXT = {".wav", ".flac", ".ogg"}
FFMPEG_EXT = {".m4a", ".mp3", ".aac", ".3gp", ".opus", ".amr", ".mp4", ".webm", ".wma"}


class AudioError(Exception):
    """Raised with a human-readable message when a file cannot be used."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg  # bundled static ffmpeg binary, installed via pip

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _decode_with_ffmpeg(data: bytes, ext: str, sr: int) -> np.ndarray:
    exe = _ffmpeg_exe()
    if exe is None:
        raise AudioError(
            f"Cannot read '{ext}' files because ffmpeg was not found. "
            "Run `pip install imageio-ffmpeg`, or record/convert to WAV."
        )
    # m4a needs a seekable input, so go through a temp file instead of a pipe
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cmd = [exe, "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            raise AudioError(f"ffmpeg could not decode the file: {proc.stderr.decode(errors='ignore')[:300]}")
        return np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _read_native(data: bytes):
    try:
        import soundfile as sf

        x, sr = sf.read(io.BytesIO(data), always_2d=True, dtype="float64")
        return x, sr
    except Exception:
        sr, x = wavfile.read(io.BytesIO(data))
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float64) / np.iinfo(x.dtype).max
        else:
            x = x.astype(np.float64)
        if x.ndim == 1:
            x = x[:, None]
        return x, sr


def load_audio(data: bytes, filename: str, target_sr: int = TARGET_SR):
    """Return (mono float64 signal normalised to peak 1, sample rate)."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in NATIVE_EXT:
        try:
            x, sr = _read_native(data)
        except Exception as e:
            raise AudioError(f"Could not read '{filename}': {e}") from e
        x = x.mean(axis=1)  # stereo -> mono
        if sr != target_sr:
            g = gcd(int(sr), int(target_sr))
            x = signal.resample_poly(x, target_sr // g, int(sr) // g)
    elif ext in FFMPEG_EXT:
        x = _decode_with_ffmpeg(data, ext, target_sr)
    else:
        raise AudioError(f"Unsupported file type '{ext}' for '{filename}'.")

    if x.size < target_sr // 2:
        raise AudioError(f"'{filename}' is shorter than 0.5 s.")
    x = x - np.mean(x)
    peak = np.max(np.abs(x))
    if peak == 0:
        raise AudioError(f"'{filename}' is completely silent.")
    return x / peak, target_sr


def highpass(x: np.ndarray, sr: int, cutoff_hz: float = 150.0) -> np.ndarray:
    """Zero-phase Butterworth high-pass: removes hum/rumble without shifting time."""
    if cutoff_hz <= 0:
        return x
    sos = signal.butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return y / (np.max(np.abs(y)) or 1.0)


def envelope(x: np.ndarray, sr: int, win_ms: float = 0.5) -> np.ndarray:
    """Short centred moving average of |x|."""
    w = max(1, int(round(sr * win_ms / 1000)))
    return uniform_filter1d(np.abs(x), size=w, mode="nearest")


# --------------------------------------------------------------------------- #
# Event detection
# --------------------------------------------------------------------------- #
@dataclass
class Event:
    onset_s: float   # time of the sharp rise (used for TDOA)
    peak_s: float    # time of the envelope maximum
    height: float


def _onset_before(env: np.ndarray, peak_idx: int, frac: float, sr: int, search_ms: float = 30.0) -> float:
    """Walk back from the peak to where the envelope drops below frac*peak; sub-sample interpolate."""
    thr = frac * env[peak_idx]
    lo = max(0, peak_idx - int(sr * search_ms / 1000))
    seg = env[lo:peak_idx + 1]
    below = np.nonzero(seg < thr)[0]
    if below.size == 0:
        return lo / sr
    k = lo + below[-1]  # last sample below threshold
    a, b = env[k], env[k + 1]
    frac_pos = (thr - a) / (b - a) if b != a else 0.0
    return (k + frac_pos) / sr


def detect_events(x: np.ndarray, sr: int, min_sep_s: float = 1.0, rel_height: float = 0.08,
                  onset_frac: float = 0.25, n_events: int = 2, win_ms: float = 0.5) -> List[Event]:
    """
    Find the `n_events` loudest impulsive events at least `min_sep_s` apart
    (min separation also swallows the echoes right after each clap), returned
    in time order: [sync clap, mystery clap].
    """
    env = envelope(x, sr, win_ms)
    floor = float(np.median(env))
    height = max(rel_height * env.max(), 6.0 * floor)
    peaks, props = signal.find_peaks(env, height=height, distance=max(1, int(min_sep_s * sr)))
    if peaks.size == 0:
        return []
    order = np.argsort(props["peak_heights"])[::-1][:n_events]
    chosen = np.sort(peaks[order])
    return [Event(_onset_before(env, p, onset_frac, sr), p / sr, float(env[p])) for p in chosen]


# --------------------------------------------------------------------------- #
# GCC-PHAT refinement
# --------------------------------------------------------------------------- #
def gcc_phat(sig: np.ndarray, ref: np.ndarray, sr: int, max_tau: float, interp: int = 8) -> float:
    """Delay (s) of `sig` relative to `ref` using the phase transform (whitened cross-correlation)."""
    n = len(sig) + len(ref)
    S = np.fft.rfft(sig, n)
    R = np.fft.rfft(ref, n)
    X = S * np.conj(R)
    X /= np.abs(X) + 1e-12
    cc = np.fft.irfft(X, n * interp)
    max_shift = min(int(interp * sr * max_tau), n * interp // 2)
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    shift = int(np.argmax(np.abs(cc))) - max_shift
    return shift / float(interp * sr)


def refine_with_gcc(signals: List[np.ndarray], sr: int, rough_times, ref: int = 0,
                    pre_ms: float = 5.0, post_ms: float = 25.0, max_lag_ms: float = 3.0) -> np.ndarray:
    """
    Cut a short window around each phone's rough onset, cross-correlate with the
    reference phone's window and correct each onset so all phones point at the
    SAME part of the waveform.
    """
    rough = np.asarray(rough_times, dtype=float)
    L = int(sr * (pre_ms + post_ms) / 1000)

    def cut(x, t):
        s = int(round((t - pre_ms / 1000) * sr))
        s = max(0, min(s, len(x) - L))
        return x[s:s + L] * signal.windows.tukey(L, 0.2), s

    ref_seg, s_ref = cut(signals[ref], rough[ref])
    out = rough.copy()
    for i, x in enumerate(signals):
        if i == ref:
            continue
        seg, s_i = cut(x, rough[i])
        lag = gcc_phat(seg, ref_seg, sr, max_lag_ms / 1000)
        out[i] = s_i / sr + (rough[ref] - s_ref / sr) + lag
    return out

