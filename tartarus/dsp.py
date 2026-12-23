import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


def process_bscan(arr, tw_ns, freq_mhz=500.0):
    """Apply reproducible GPR signal processing to isolate local buried anomalies."""
    # 1. Dewow / DC median removal per trace
    x = arr - np.median(arr, axis=1, keepdims=True)

    # 2. Zero-phase Butterworth bandpass scaled to antenna center frequency
    dt_ns = tw_ns / arr.shape[1]
    fs = 1.0 / (dt_ns * 1e-9)
    nyq = fs / 2.0
    f_lo = max((freq_mhz * 0.28) * 1e6 / nyq, 0.01)
    f_hi = min((freq_mhz * 1.95) * 1e6 / nyq, 0.94)
    if f_lo < f_hi:
        sos = butter(3, [f_lo, f_hi], btype="band", output="sos")
        x = sosfiltfilt(sos, x, axis=1)

    # 3. Time-zero alignment on mean direct wave peak
    mean_abs = np.mean(np.abs(x), axis=0)
    t0 = int(np.argmax(mean_abs[: min(90, x.shape[1])]))
    x = x[:, t0:]

    # 4. Mean-trace background subtraction (strips flat soil horizons, isolates objects)
    x = x - np.mean(x, axis=0, keepdims=True)

    # 5. Depth spreading/attenuation gain
    nz = x.shape[1]
    gain = 1.0 + 3.0 * (np.linspace(0.0, 1.0, nz) ** 1.3)
    x = x * gain[None, :]

    # 6. Analytic Hilbert envelope energy
    env = np.abs(hilbert(x, axis=1)).astype(np.float32)
    return env, t0, dt_ns


def normalize_cube_log_z(cube):
    """Stabilized per-depth-slice log-z normalization (immune to deep tiny-MAD blowups)."""
    lc = np.log1p(np.maximum(0.0, cube))
    zc = np.zeros_like(lc, dtype=np.float32)
    for zi in range(lc.shape[2]):
        sl = lc[:, :, zi]
        pos = sl[sl > 0]
        if pos.size < 16:
            continue
        mu = float(np.median(pos))
        sd = float(np.std(pos))
        zc[:, :, zi] = np.clip((sl - mu) / (sd + 1e-3), 0.0, 6.0)
    return zc
