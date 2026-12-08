# -*- coding: utf-8 -*-
"""pytest: uji unit Python + uji kesetaraan Python-Rust.
Jalankan:   cd rust_core && cargo build --release && cd .. && pytest -q
Uji kesetaraan otomatis DILEWATI (skip) bila biner Rust belum dibangun."""
import math, os, random, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import enose_core as ec

RUST = ec.rust_binary()
TOL = 1e-9


def _series(n=120, seed=1):
    r = random.Random(seed)
    return [10 + 0.05 * i + math.sin(i / 7.0) + r.gauss(0, 0.2) for i in range(n)]


# ---------- uji unit Python ----------
def test_trapz_known():
    assert abs(ec.trapz([0, 1, 2, 3], 1.0) - 4.5) < 1e-12

def test_comp_identity_when_tau_zero():
    y = _series(30); assert ec.first_order_comp(y, 0.0, 1.0) == y

def test_comp_recovers_first_order_step():
    # y' = (x - y)/tau, x = langkah 1 -> x^ = y + tau*dy/dt harus ~1 (galat diskretisasi kecil)
    tau, dt = 5.0, 0.1; y, ys = 0.0, []
    for _ in range(400): y += dt * (1.0 - y) / tau; ys.append(y)
    xh = ec.first_order_comp(ys, tau, dt)
    assert abs(xh[200] - 1.0) < 0.02

def test_hampel_removes_spike_only():
    x = [1.0] * 31; x[15] = 99.0
    out, mask = ec.hampel(x, 7, 4.0, 1e-3)
    assert out[15] == 1.0 and sum(mask) == 1.0

def test_hampel_even_window_rejected():
    with pytest.raises(ValueError): ec.hampel([1, 2, 3, 4, 5], 4)

def test_dft_matches_numpy():
    np = pytest.importorskip("numpy")
    x = _series(60); n = len(x); t = np.arange(n)
    r = np.array(x) - np.polyval(np.polyfit(t, x, 1), t)
    ref = np.abs(np.fft.rfft(r * np.hanning(n)))[1:9]
    assert np.allclose(ec.dft_mag_hann(x, 8), ref, atol=1e-9)

def test_dft_sine_peak_bin():
    n = 60; x = [math.sin(2 * math.pi * 4 * i / n) for i in range(n)]
    m = ec.dft_mag_hann(x, 8); assert m.index(max(m)) + 1 == 4

def test_hampel_matches_scipy_median_filter():
    np = pytest.importorskip("numpy"); nd = pytest.importorskip("scipy.ndimage")
    x = _series(80); x[40] += 30
    out, _ = ec.hampel(x, 9, 4.0, 1e-6)
    a = np.array(x); med = nd.median_filter(a, size=9, mode="nearest"); mad = nd.median_filter(np.abs(a - med), size=9, mode="nearest") * 1.4826
    ref = np.where(np.abs(a - med) > 4.0 * np.maximum(mad, 1e-6), med, a)
    assert np.allclose(out, ref, atol=1e-12)


# ---------- uji kesetaraan Python-Rust ----------
need_rust = pytest.mark.skipif(RUST is None, reason="biner Rust belum dibangun (cargo build --release di rust_core/)")

@need_rust
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_parity_hampel(seed):
    x = _series(150, seed); x[50] += 25; x[100] -= 18
    py = ec.run("hampel", x, 9, 4.0, 1e-6); rs = ec.run("hampel", x, 9, 4.0, 1e-6, backend="rust")
    n = len(x); assert len(rs) == 2 * n
    assert max(abs(a - b) for a, b in zip(py, rs[:n])) < TOL

@need_rust
@pytest.mark.parametrize("tau,dt", [(0.0, 1.0), (5.0, 1.0), (12.5, 0.5)])
def test_parity_comp(tau, dt):
    x = _series(100); py = ec.run("first_order_comp", x, tau, dt); rs = ec.run("first_order_comp", x, tau, dt, backend="rust")
    assert max(abs(a - b) for a, b in zip(py, rs)) < TOL

@need_rust
@pytest.mark.parametrize("n", [15, 60, 301])
def test_parity_dft(n):
    x = _series(n); py = ec.run("dft_mag_hann", x, 8); rs = ec.run("dft_mag_hann", x, 8, backend="rust")
    assert max(abs(a - b) for a, b in zip(py, rs)) < 1e-8

@need_rust
def test_parity_trapz():
    x = _series(77); assert abs(ec.run("trapz", x, 0.2)[0] - ec.run("trapz", x, 0.2, backend="rust")[0]) < TOL
