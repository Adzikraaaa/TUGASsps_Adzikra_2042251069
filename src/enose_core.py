# -*- coding: utf-8 -*-
"""
enose_core  --  fitur baru (Python) yang punya padanan identik di Rust (rust_core/src/main.rs).
Sengaja ditulis sebagai loop skalar murni (tanpa numpy/scipy) agar algoritmanya sama persis dengan Rust
sehingga uji kesetaraan Python-Rust dapat memakai toleransi ketat (1e-9).

Fungsi:
  hampel(x, w, k, floor)          filter Hampel (pembuang spike), tepi = replikasi nilai terdekat; w ganjil
  first_order_comp(y, tau, dt)    kompensasi dinamik orde satu  x^[i] = y[i] + (tau/dt)(y[i]-y[i-1])
  dft_mag_hann(x, nbins)          |DFT| bin 1..nbins setelah detrend linear + jendela Hann (simetris)
  trapz(x, dx)                    integral trapesium
"""
import math, os, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def _median(v):
    s = sorted(v); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _win(x, i, h):
    n = len(x)
    return [x[min(max(j, 0), n - 1)] for j in range(i - h, i + h + 1)]


def hampel(x, w=11, k=4.0, floor=1e-12):
    if w % 2 == 0 or w < 3: raise ValueError("w harus ganjil >= 3")
    h = w // 2; n = len(x)
    med = [_median(_win(x, i, h)) for i in range(n)]
    dev = [abs(x[i] - med[i]) for i in range(n)]
    mad = [1.4826 * _median(_win(dev, i, h)) for i in range(n)]
    out = [med[i] if dev[i] > k * max(mad[i], floor) else x[i] for i in range(n)]
    mask = [1.0 if dev[i] > k * max(mad[i], floor) else 0.0 for i in range(n)]
    return out, mask


def first_order_comp(y, tau, dt=1.0):
    if dt <= 0: raise ValueError("dt harus > 0")
    out = [y[0]] if len(y) else []
    for i in range(1, len(y)): out.append(y[i] + (tau / dt) * (y[i] - y[i - 1]))
    return out


def dft_mag_hann(x, nbins=8):
    n = len(x)
    if n < 4: raise ValueError("deret terlalu pendek")
    tm = (n - 1) / 2.0; xm = sum(x) / n
    sxx = sum((i - tm) ** 2 for i in range(n)); sxy = sum((i - tm) * (x[i] - xm) for i in range(n))
    slope = sxy / sxx
    z = [(x[i] - (xm + slope * (i - tm))) * (0.5 - 0.5 * math.cos(2 * math.pi * i / (n - 1))) for i in range(n)]
    out = []
    for k in range(1, nbins + 1):
        re = sum(z[i] * math.cos(2 * math.pi * k * i / n) for i in range(n))
        im = -sum(z[i] * math.sin(2 * math.pi * k * i / n) for i in range(n))
        out.append(math.hypot(re, im))
    return out


def trapz(x, dx=1.0):
    return sum(0.5 * (x[i] + x[i + 1]) * dx for i in range(len(x) - 1))


# ------------------------------------------------------------------ jembatan Rust ------------
def rust_binary():
    """Cari biner Rust: env ENOSE_RUST_BIN, lalu rust_core/target/release/enose_core(.exe)."""
    cands = [os.environ.get("ENOSE_RUST_BIN", ""), os.path.join(HERE, "..", "rust_core", "target", "release", "enose_core"),
             os.path.join(HERE, "..", "rust_core", "target", "release", "enose_core.exe")]
    for c in cands:
        if c and os.path.isfile(c): return c
    return None


def build_rust():
    """cargo build --release; mengembalikan jalur biner atau None bila cargo tak ada / gagal."""
    if shutil.which("cargo") is None: return None
    r = subprocess.run(["cargo", "build", "--release", "--offline"], cwd=os.path.join(HERE, "..", "rust_core"), capture_output=True, text=True)
    return rust_binary() if r.returncode == 0 else None


def call_rust(func, x, *params, binary=None):
    b = binary or rust_binary()
    if b is None: raise RuntimeError("biner Rust tidak ditemukan (jalankan: cd rust_core && cargo build --release)")
    r = subprocess.run([b, func] + [repr(float(p)) for p in params], input="\n".join(repr(float(v)) for v in x), capture_output=True, text=True, timeout=120)
    if r.returncode != 0: raise RuntimeError(r.stderr.strip())
    return [float(s) for s in r.stdout.split()]


def run(func, x, *params, backend="python", binary=None):
    """Antarmuka tunggal dipakai GUI/tes. func: hampel|first_order_comp|dft_mag_hann|trapz."""
    if backend == "rust": return call_rust(func, x, *params, binary=binary)
    if func == "hampel": return hampel(x, int(params[0]), params[1], params[2])[0]
    if func == "first_order_comp": return first_order_comp(x, params[0], params[1])
    if func == "dft_mag_hann": return dft_mag_hann(x, int(params[0]))
    if func == "trapz": return [trapz(x, params[0])]
    raise ValueError(func)
