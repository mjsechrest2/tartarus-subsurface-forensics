"""Minimal zero-dependency SEG-Y reader for GPR profiles (Prism2 / Zond / GSSI exports)."""

import struct
import numpy as np


def read_sgy(path):
    """Read a SEG-Y file into (data[n_traces, n_samples], meta_dict).

    Supports little-endian and big-endian Rev 1 files with data format codes:
      1 (IBM float32, approximated only if needed), 2 (int32), 3 (int16), 5 (IEEE float32).
    """
    with open(path, "rb") as f:
        _txt = f.read(3200)
        bhd = f.read(400)
        si_be, _, ns_be, _, fmt_be = struct.unpack(">HHHHH", bhd[16:26])
        si_le, _, ns_le, _, fmt_le = struct.unpack("<HHHHH", bhd[16:26])

        if 64 <= ns_le <= 16384 and fmt_le in (1, 2, 3, 5, 8):
            en, si, ns, fmt = "<", si_le, ns_le, fmt_le
        else:
            en, si, ns, fmt = ">", si_be, ns_be, fmt_be

        dtype_map = {
            2: np.dtype(en + "i4"),
            3: np.dtype(en + "i2"),
            5: np.dtype(en + "f4"),
            8: np.dtype("i1"),
        }
        if fmt not in dtype_map:
            raise ValueError(f"Unsupported SEG-Y sample format code {fmt} in {path}")
        dt_samp = dtype_map[fmt]
        raw = f.read()

    tr_bytes = 240 + ns * dt_samp.itemsize
    n_tr = len(raw) // tr_bytes
    if n_tr == 0:
        raise ValueError(f"No traces decoded from {path}")

    # Trim any trailing partial bytes if present
    buf = np.frombuffer(raw[: n_tr * tr_bytes], dtype=np.uint8).reshape(n_tr, tr_bytes)
    hdrs = buf[:, :240].copy()
    data = np.frombuffer(buf[:, 240:].tobytes(), dtype=dt_samp).reshape(n_tr, ns).astype(np.float32)

    # Extract source X, Y coordinates and scalar
    scal = np.frombuffer(hdrs[:, 70:72].tobytes(), dtype=np.dtype(en + "i2"))
    sx = np.frombuffer(hdrs[:, 72:76].tobytes(), dtype=np.dtype(en + "i4")).astype(np.float64)
    sy = np.frombuffer(hdrs[:, 76:80].tobytes(), dtype=np.dtype(en + "i4")).astype(np.float64)

    # Apply SEG-Y scalar convention: negative => divisor, positive => multiplier
    s0 = int(scal[0]) if len(scal) else 1
    if s0 < 0:
        sx = sx / abs(s0)
        sy = sy / abs(s0)
    elif s0 > 0:
        sx = sx * s0
        sy = sy * s0

    # GPR SEG-Y convention stores picoseconds in the microseconds field (e.g. 500 -> 0.500 ns)
    dt_ns = float(si) / 1000.0
    tw_ns = dt_ns * ns

    return data, {
        "n_traces": n_tr,
        "n_samples": ns,
        "dt_ns": dt_ns,
        "tw_ns": tw_ns,
        "fmt": fmt,
        "endian": en,
        "src_x": sx,
        "src_y": sy,
        "coord_scalar": s0,
    }
