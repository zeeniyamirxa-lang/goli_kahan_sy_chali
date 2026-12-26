# Goli Kahan Se Chali? — Acoustic Gunshot Localization (TDOA)

An offline **Python + NumPy + SciPy + Matplotlib + Streamlit** web application that pinpoints the 2D $(x, y)$ location of a gunshot using audio recordings from **4–6 smartphones** placed around an area at known coordinates.

## Project Structure

```text
goli_kahan_se_chali/
├── app.py               # Streamlit frontend (upload recordings -> pinpointed location & 2D map)
├── tdoa_engine.py       # Pure NumPy linear algebra backend (clock sync, Au = b, least squares, SVD, Gauss-Newton)
├── audio_utils.py       # Audio decoding, zero-phase filtering, onset detection & GCC-PHAT alignment
├── plots.py             # Matplotlib 2D area map, TDOA hyperbolas, confidence ellipse & waveforms
├── requirements.txt     # Python dependencies
└── README.md            # Setup & usage instructions
```

## Setup & Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## How It Works

1. **Area & Phone Coordinates:** Enter the 2D dimensions (in meters), the $(x_i, y_i)$ positions of the 4–6 smartphones, and the known **Sync point** $(x_s, y_s)$.
2. **Clock Synchronization:** Because smartphones start recording at slightly different instants, the first sharp sound at the known Sync point removes each phone's clock offset:
   $$\tau_{i,s} = \frac{\sqrt{(x_i - x_s)^2 + (y_i - y_s)^2}}{c}, \qquad t_i^{\text{aligned}} = t_i^{\text{raw}} - \left(t_{i,\text{sync}}^{\text{raw}} - \tau_{i,s}\right)$$
3. **Linearized TDOA System ($A\mathbf{u} = \mathbf{b}$):** Using Phone 1 as the reference sensor, subtracting Phone 1's squared distance equation from Phone $i$'s cancels $x^2 + y^2$, yielding an overdetermined linear system in $\mathbf{u} = [x,\ y,\ d_1]^T$:
   $$2(x_1 - x_i)x + 2(y_1 - y_i)y - 2\Delta d_i\, d_1 = \Delta d_i^2 - (x_i^2 + y_i^2) + (x_1^2 + y_1^2)$$
4. **Least Squares & Refinement:** Solved via least squares (`np.linalg.lstsq`, QR, and SVD diagnostics $\kappa(A)$) and refined with Gauss–Newton iterations, displaying the exact gunshot coordinates, closest sensor, arrival delays, and 2D floorplan map.
