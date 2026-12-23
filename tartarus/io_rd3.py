import os
import re
import zipfile
import numpy as np


def parse_rad_bytes(raw_bytes):
    meta = {}
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_antenna_mhz(meta, default=500.0):
    s = meta.get("ANTENNAS", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*MHz", s, re.IGNORECASE)
    return float(m.group(1)) if m else default


def load_lines_from_zip(zip_path, prefix, line_start, line_spacing=0.4, max_len_m=None):
    """Stream MALÅ .rd3/.rad profiles straight out of a zip archive without disk extraction."""
    lines = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        rd3_files = sorted(n for n in names if n.startswith(prefix) and n.endswith(".rd3"))
        for n in rd3_files:
            rad_n = n[:-4] + ".rad"
            if rad_n not in names:
                continue
            m_num = re.search(r"DAT_(\d+)_", os.path.basename(n))
            if not m_num:
                continue
            num = int(m_num.group(1))
            idx = num - line_start
            if idx < 0:
                continue
            pos_m = 0.2 + idx * line_spacing
            if max_len_m is not None and pos_m > max_len_m + 0.6:
                continue
            meta = parse_rad_bytes(zf.read(rad_n))
            n_samp = int(float(meta["SAMPLES"]))
            tw_ns = float(meta["TIMEWINDOW"])
            freq_mhz = parse_antenna_mhz(meta)
            raw = np.frombuffer(zf.read(n), dtype="<i2")
            n_tr = raw.size // n_samp
            if n_tr < 4:
                continue
            arr = raw[: n_tr * n_samp].reshape(n_tr, n_samp).astype(np.float32)
            lines.append({
                "file": os.path.basename(n),
                "line_num": num,
                "idx": idx,
                "pos_m": pos_m,
                "flip": (idx % 2 == 1),
                "tw_ns": tw_ns,
                "freq_mhz": freq_mhz,
                "data": arr,
            })
    return lines
