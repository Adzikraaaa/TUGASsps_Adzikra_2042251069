#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Olah dataset e-nose / sensor gas  --  Paket proyek P1..P8
=========================================================
Satu perintah untuk mereproduksi SEMUA angka, gambar, dan berkas bersih:

    python olah_dataset.py --data <folder 'Datasets'> --out <folder keluaran>

Opsi:  --only beef,pork,...   jalankan sebagian saja
       --fast                 mode cepat (sub-sampel kalibrasi) untuk uji cepat

Keluaran di <out>:
    RINGKASAN.md, Hasil_metrik.csv, 01_calibration.png ... 08_pork.png,
    Data_bersih.zip, Olah_dataset.py (salinan skrip ini)
Seed acak dikunci (SEED=42) sehingga hasil deterministik.
"""
import argparse, glob, itertools, json, os, re, sys, time, warnings, zipfile
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sg
from scipy import ndimage as ndi
from scipy.fft import rfft, rfftfreq
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingRegressor, RandomForestClassifier)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, r2_score, silhouette_samples,
                             silhouette_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
RNG = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 110, "font.size": 8.5,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#7f7f7f"]

METRICS = []      # daftar baris Hasil_metrik.csv
CLEAN = {}        # nama berkas -> DataFrame (Data bersih)
NOTES = OrderedDict()   # angka/teks untuk RINGKASAN.md


def add_metric(paket, komponen, metode, metrik, nilai, lo=np.nan, hi=np.nan, n=np.nan, catatan=""):
    METRICS.append(dict(paket=paket, komponen_rubrik=komponen, metode=metode, metrik=metrik,
                        nilai=float(nilai) if nilai is not None and np.isfinite(nilai) else np.nan,
                        ci95_bawah=lo, ci95_atas=hi, n=n, catatan=catatan))


def boot_ci(x, fn=np.mean, B=2000, seed=SEED):
    """Persentil bootstrap 95% atas unit (mis. potongan daging, lipatan)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    bs = [fn(x[r.integers(0, len(x), len(x))]) for _ in range(B)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def hampel(x, w=11, k=4.0, floor=1e-12):
    """Hampel despike (median +- k*1.4826*MAD). Mengembalikan (x_bersih, mask_spike). Axis 0 = waktu."""
    x = np.asarray(x, float)
    size = (w,) + (1,) * (x.ndim - 1)
    med = ndi.median_filter(x, size=size, mode="nearest")
    mad = ndi.median_filter(np.abs(x - med), size=size, mode="nearest") * 1.4826
    mask = np.abs(x - med) > k * np.maximum(mad, floor)
    out = np.where(mask, med, x)
    return out, mask


def welch_psd(x, fs, nper=256):
    x = np.asarray(x, float)
    f, p = sg.welch(x - x.mean(), fs=fs, nperseg=min(nper, len(x)), window="hann", detrend="linear")
    return f, p


def savefig(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# P1  --  PENYARINGAN PEMBUSUKAN DAGING (beef)
# ======================================================================
def run_beef(data, out):
    P = "P1"
    t0 = time.time()
    path = glob.glob(os.path.join(data, "Dataset for electronic nose from various beef cuts", "*.xlsx"))[0]
    xl = pd.ExcelFile(path)
    cuts = xl.sheet_names
    sens = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9"]
    D = {}
    for s in cuts:
        d = xl.parse(s)
        D[s] = d
    # ---- Analisis data awal ------------------------------------------------
    trans = {}
    for s, d in D.items():
        lab = d["Label"].values
        idx = np.where(np.diff(lab) != 0)[0] + 1
        trans[s] = [int(d["Minute"].iloc[i]) for i in idx]
    tv = {s: [(float(d["TVC"].iloc[i - 1]), float(d["TVC"].iloc[i]))
              for i in np.where(np.diff(d["Label"].values) != 0)[0] + 1] for s, d in D.items()}
    same_trans = len({tuple(v) for v in trans.values()}) == 1
    NOTES["beef_trans"] = list(trans[cuts[0]])
    NOTES["beef_trans_identik"] = same_trans
    n_rows = sum(len(d) for d in D.values())
    # gangguan: spike (Hampel), derau resolusi, tren/drift lambat
    spike_ct, spike_rate, noise_sd, drift_rel = [], [], [], []
    for s, d in D.items():
        X = d[sens].values.astype(float)
        _, m = hampel(X, 11, 4.0)
        spike_ct.append(int(m.sum())); spike_rate.append(m.mean())
        noise_sd.append(np.median(np.std(np.diff(X, axis=0), axis=0) / np.sqrt(2) / np.abs(X.mean(0))))
        drift_rel.append(np.median(np.abs(X[-1] - X[0]) / np.abs(X.mean(0))))
    add_metric(P, "Analisis data awal", "Hampel w=11,k=4", "spike per 1000 titik (median antar potongan)",
               1000 * np.median(spike_rate), *[1000 * v for v in boot_ci(spike_rate, np.median)], n=len(cuts))
    add_metric(P, "Analisis data awal", "std(diff)/sqrt2 / mean", "derau relatif (median)", np.median(noise_sd), n=len(cuts))
    add_metric(P, "Analisis data awal", "|x_akhir - x_awal| / mean", "drift relatif sepanjang rekaman (median)", np.median(drift_rel), n=len(cuts))
    add_metric(P, "Analisis data awal", "jumlah baris", "baris data (12 potongan x 2220 menit)", n_rows, n=n_rows)

    # ---- Bank filter -------------------------------------------------------
    def f_raw(X): return X
    def f_ma_c(X, w=15): return ndi.uniform_filter1d(X, w, axis=0, mode="nearest")            # pusat (fase-nol)
    def f_ma_causal(X, w=15):                                                                    # kausal (tertunda)
        k = np.ones(w) / w
        Xp = np.vstack([np.repeat(X[:1], w - 1, 0), X])
        return np.apply_along_axis(lambda c: np.convolve(c, k, "valid"), 0, Xp)
    def f_med(X, w=15): return ndi.median_filter(X, size=(w, 1), mode="nearest")
    def f_sg(X, w=61, p=2): return sg.savgol_filter(X, w, p, axis=0, mode="interp")
    b_bw, a_bw = sg.butter(3, 0.04)   # fc = 0.04*Nyquist = 0.02 siklus/menit (periode 50 mnt)
    def f_bw_zp(X): return sg.filtfilt(b_bw, a_bw, X, axis=0)
    def f_bw_causal(X): return sg.lfilter(b_bw, a_bw, X, axis=0)
    def f_chain(X):                                                                              # RANTAI TERPILIH
        Xh, _ = hampel(X, 11, 4.0)
        return sg.savgol_filter(Xh, 41, 2, axis=0, mode="interp")
    def f_chain2(X):                                                                             # alternatif rantai
        Xh, _ = hampel(X, 11, 4.0)
        return sg.filtfilt(b_bw, a_bw, Xh, axis=0)
    FILT = OrderedDict([("Mentah", f_raw), ("MA-15 kausal", f_ma_causal), ("Butterworth-3 kausal", f_bw_causal),
                        ("MA-15 pusat", f_ma_c), ("Median-15", f_med), ("SG-61/2", f_sg),
                        ("Butterworth-3 fase-nol", f_bw_zp), ("Rantai: Hampel+SG-41/2", f_chain),
                        ("Rantai: Hampel+BW fase-nol", f_chain2)])

    # kelambatan & penekanan derau tiap filter, diukur langsung pada sinyal uji sintetis
    # (langkah logistik pusat 600 mnt, lebar 15 mnt) -> pergeseran titik 50% = kelambatan efektif
    tt_ = np.arange(1, 2221, dtype=float)
    step = 1 / (1 + np.exp(-(tt_ - 600) / 15.0))
    wn = np.random.default_rng(SEED).normal(0, 1, (len(tt_), 1))
    lag_tab, noise_gain = {}, {}
    for name, fn in FILT.items():
        ys = fn(np.repeat(step[:, None], 1, 1))[:, 0]
        cross = np.where(ys >= 0.5)[0]
        lag_tab[name] = float(tt_[cross[0]] - 600.0) if len(cross) else np.nan
        noise_gain[name] = float(np.std(fn(wn)[300:-300, 0]) / np.std(wn))

    # ---- Deteksi waktu transisi, validasi leave-one-cut-out ---------------------
    def make_feat(X):
        b = np.median(X[:30], axis=0)
        return np.hstack([X, np.log(np.maximum(X, 1e-6) / np.maximum(b, 1e-6))])

    def detect_transitions(Xtr_list, ytr_list, Xte, thr):
        mdl = ExtraTreesRegressor(100, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
        mdl.fit(np.vstack([x[::4] for x in Xtr_list]), np.concatenate([y[::4] for y in ytr_list]))
        pred = mdl.predict(Xte)
        mins = np.arange(1, len(pred) + 1)
        iso = IsotonicRegression(increasing=True).fit(mins, pred).predict(mins)
        det = []
        for th in thr:
            ii = np.where(iso >= th)[0]
            det.append(int(mins[ii[0]]) if len(ii) else np.nan)
        return pred, iso, det

    results = {n: [] for n in FILT}      # baris: (cut, batas, err)
    pred_store = {}
    rmse_store = {n: [] for n in FILT}
    acc_store = {n: [] for n in FILT}
    for name, fn in FILT.items():
        XF = {s: make_feat(fn(D[s][sens].values.astype(float))) for s in cuts}
        for s in cuts:
            tr = [c for c in cuts if c != s]
            thr = [np.mean([(tv[c][k][0] + tv[c][k][1]) / 2 for c in tr]) for k in range(3)]
            pred, iso, det = detect_transitions([XF[c] for c in tr], [D[c]["TVC"].values for c in tr], XF[s], thr)
            for k in range(3):
                results[name].append((s, k + 1, det[k] - trans[s][k]))
            rmse_store[name].append(np.sqrt(np.mean((pred - D[s]["TVC"].values) ** 2)))
            # kelas dari TVC prediksi
            cl = 1 + (iso >= thr[0]).astype(int) + (iso >= thr[1]) + (iso >= thr[2])
            acc_store[name].append(accuracy_score(D[s]["Label"].values, cl))
            pred_store[(name, s)] = (pred, iso)
    summ = OrderedDict()
    for name in FILT:
        e = np.array([r[2] for r in results[name]], float)
        per_cut_mae = pd.DataFrame(results[name], columns=["cut", "b", "e"]).groupby("cut")["e"].apply(lambda v: np.nanmean(np.abs(v))).values
        lo, hi = boot_ci(per_cut_mae)
        bias = np.nanmean(e)
        blo, bhi = boot_ci(pd.DataFrame(results[name], columns=["cut", "b", "e"]).groupby("cut")["e"].mean().values)
        summ[name] = dict(mae=float(np.nanmean(np.abs(e))), mae_lo=lo, mae_hi=hi, bias=float(bias), bias_lo=blo, bias_hi=bhi,
                          rmse=float(np.mean(rmse_store[name])), acc=float(np.mean(acc_store[name])), lag=lag_tab[name], ng=noise_gain[name])
        add_metric(P, "Konvolusi & filter", name, "MAE selisih waktu transisi (menit)", summ[name]["mae"], lo, hi, n=len(cuts),
                   catatan="leave-one-cut-out; 3 batas kelas/potongan; CI bootstrap antar potongan")
        add_metric(P, "Konvolusi & filter", name, "bias selisih waktu transisi (menit; + = terlambat)", bias, blo, bhi, n=len(cuts))
        add_metric(P, "Konvolusi & filter", name, "kelambatan efektif pada langkah sintetis (menit)", lag_tab[name], n=1, catatan="titik 50% langkah logistik, pusat 600 mnt")
        add_metric(P, "Konvolusi & filter", name, "gain derau (std keluaran / std derau putih)", noise_gain[name], n=1)
        add_metric(P, "Validasi", name, "RMSE log10 TVC (LOCO)", summ[name]["rmse"], n=len(cuts))
        add_metric(P, "Validasi", name, "akurasi kelas kualitas dari TVC terprediksi (LOCO)", summ[name]["acc"], n=len(cuts))
    NOTES["beef_summ"] = summ
    best = min([k for k in FILT if k.startswith("Rantai")], key=lambda k: summ[k]["mae"])
    NOTES["beef_best"] = best

    # ---- Frekuensi: PSD sinyal mentah vs tersaring -------------------------------
    s0 = cuts[1]
    x_raw = D[s0]["MQ135"].values.astype(float)
    x_chain = f_chain(D[s0][sens].values.astype(float))[:, 0]
    f_r, p_r = welch_psd(x_raw, 1.0, 512)
    f_c, p_c = welch_psd(x_chain, 1.0, 512)
    NOTES["beef_fc_hz"] = "SG-41/2: -3 dB sekitar 0.014 siklus/menit"

    # ---- Berkas bersih ------------------------------------------------------------
    rows = []
    for s in cuts:
        d = D[s].copy()
        X = d[sens].values.astype(float)
        Xc = FILT[best](X)
        for j, nme in enumerate(sens):
            d[nme + "_bersih"] = Xc[:, j]
        d.insert(0, "potongan", s)
        rows.append(d)
    CLEAN["beef_bersih.csv"] = pd.concat(rows, ignore_index=True)

    # ---- FIGUR -------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    d = D[s0]; X = d[sens].values.astype(float)
    ax.plot(d["Minute"], X[:, 0], lw=.5, color="#bbbbbb", label="MQ135 mentah")
    ax.plot(d["Minute"], f_chain(X)[:, 0], lw=1.4, color=C[0], label="rantai terpilih")
    _, m = hampel(X[:, [0]], 11, 4.0); ax.scatter(d["Minute"][m[:, 0]], X[m[:, 0], 0], s=12, color=C[1], zorder=5, label="spike (Hampel)")
    for tt in trans[s0]: ax.axvline(tt, color="k", ls="--", lw=.7)
    ax.set_title(f"(a) Sinyal & gangguan – {s0}"); ax.set_xlabel("menit"); ax.set_ylabel("resistansi (a.u.)"); ax.legend(fontsize=7)
    ax2 = ax.twinx(); ax2.plot(d["Minute"], d["TVC"], color=C[3], lw=1); ax2.set_ylabel("TVC (log)", color=C[3]); ax2.grid(False)
    ax = fig.add_subplot(gs[0, 1])
    ax.loglog(f_r[1:], p_r[1:], color="#999999", label="mentah"); ax.loglog(f_c[1:], p_c[1:], color=C[0], label="rantai terpilih")
    ax.set_title("(b) Spektrum Welch (Hann, 512 titik, resolusi 0.002 siklus/mnt)"); ax.set_xlabel("frekuensi (siklus/menit)"); ax.set_ylabel("PSD"); ax.legend()
    ax = fig.add_subplot(gs[0, 2])
    w_ = np.linspace(1e-3, 0.5, 800)
    mag = {}
    wi, h = sg.freqz(np.ones(15) / 15, 1, w_ * 2 * np.pi); mag["MA-15"] = np.abs(h)
    b_sg = sg.savgol_coeffs(41, 2); wi, h = sg.freqz(b_sg, 1, w_ * 2 * np.pi); mag["SG-41/2"] = np.abs(h)
    b_sg2 = sg.savgol_coeffs(61, 2); wi, h = sg.freqz(b_sg2, 1, w_ * 2 * np.pi); mag["SG-61/2"] = np.abs(h)
    wi, h = sg.freqz(b_bw, a_bw, w_ * 2 * np.pi); mag["Butterworth-3 kausal"] = np.abs(h); mag["Butterworth-3 fase-nol"] = np.abs(h) ** 2
    for (k, v), c in zip(mag.items(), C): ax.plot(w_, 20 * np.log10(np.maximum(v, 1e-4)), color=c, label=k)
    ax.axhline(-3, color="k", ls=":", lw=.7); ax.set_ylim(-60, 3); ax.set_xlim(0, .25)
    ax.set_title("(c) Respons frekuensi kernel/filter"); ax.set_xlabel("siklus/menit"); ax.set_ylabel("dB"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 0])
    d = D[s0]; tt = trans[s0][1]
    for name, c in [("Mentah", "#bbbbbb"), ("MA-15 kausal", C[1]), ("SG-61/2", C[2]), (best, C[0])]:
        pred, iso = pred_store[(name, s0)]
        ax.plot(d["Minute"], iso, color=c, lw=1.5 if name == best else 1, label=name)
    ax.plot(d["Minute"], d["TVC"], "k", lw=1.2, label="TVC sebenarnya")
    for tt_ in trans[s0]: ax.axvline(tt_, color="k", ls="--", lw=.6)
    ax.set_xlim(trans[s0][0] - 150, trans[s0][1] + 150); ax.set_title(f"(d) TVC terprediksi (isotonik) di sekitar batas kelas – {s0} (ditahan)")
    ax.set_xlabel("menit"); ax.set_ylabel("log TVC"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 1])
    names = list(FILT); y = np.arange(len(names))
    ax.barh(y, [summ[n]["mae"] for n in names], xerr=[[summ[n]["mae"] - summ[n]["mae_lo"] for n in names], [summ[n]["mae_hi"] - summ[n]["mae"] for n in names]],
            color=[C[0] if n.startswith("Rantai") else "#8da0cb" for n in names], capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.5); ax.invert_yaxis()
    ax.set_title("(e) MAE selisih waktu transisi (menit, CI95 bootstrap)"); ax.set_xlabel("menit")
    ax = fig.add_subplot(gs[1, 2])
    E = pd.DataFrame(results[best], columns=["cut", "b", "e"]).pivot(index="cut", columns="b", values="e").reindex(cuts)
    im = ax.imshow(E.values, cmap="RdBu_r", vmin=-120, vmax=120, aspect="auto")
    ax.set_yticks(range(len(cuts))); ax.set_yticklabels(cuts, fontsize=7); ax.set_xticks(range(3)); ax.set_xticklabels(["1→2", "2→3", "3→4"])
    for i in range(E.shape[0]):
        for j in range(3): ax.text(j, i, f"{E.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.grid(False); ax.set_title(f"(f) Galat waktu transisi per potongan (menit)\n{best}"); plt.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle("P1 – Penyaringan pembusukan daging sapi: waktu transisi kelas kualitas vs label TVC (validasi leave-one-cut-out)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97])
    savefig(fig, out, "02_beef.png")
    print(f"[beef] selesai {time.time()-t0:.1f}s | terbaik: {best} MAE={summ[best]['mae']:.1f} mnt")

# ======================================================================
# Pembantu validasi umum
# ======================================================================
def cv_scores(model, X, y, groups, splitter, metric=accuracy_score):
    """Skor per lipatan dengan pemisahan unit eksperimen (groups) -> tidak ada kebocoran."""
    sc, yt_all, yp_all = [], [], []
    for tr, te in splitter.split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict(X[te])
        sc.append(metric(y[te], p)); yt_all.append(y[te]); yp_all.append(p)
    return np.array(sc), np.concatenate(yt_all), np.concatenate(yp_all)


def lr_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def et_model(n=200):
    return ExtraTreesClassifier(n, random_state=SEED, n_jobs=-1, min_samples_leaf=1)


def skew_kurt(x, axis=-1):
    m = x.mean(axis, keepdims=True); s = x.std(axis, keepdims=True) + 1e-12
    z = (x - m) / s
    return (z ** 3).mean(axis), (z ** 4).mean(axis) - 3


# ======================================================================
# P2  --  DETEKSI PEMALSUAN PADA DATA TERKUANTISASI (pork)
# ======================================================================
def pork_features(S, fams=("time", "fourier", "integral")):
    """S: (n, 60, C) -> dict famili -> (n, d) fitur, nama kolom."""
    n, T, Ch = S.shape
    out = {}
    if "time" in fams:
        t = np.arange(T) - (T - 1) / 2
        slope = (S * t[None, :, None]).sum(1) / (t ** 2).sum()
        sk, ku = skew_kurt(S, 1)
        F = np.concatenate([S.mean(1), S.std(1), S.min(1), S.max(1), S.max(1) - S.min(1), slope, sk, ku], 1)
        out["Domain waktu"] = F
    if "fourier" in fams:
        Sd = sg.detrend(S, axis=1, type="linear")
        w = np.hanning(T)[None, :, None]
        Z = np.abs(np.fft.rfft(Sd * w, axis=1))            # (n, 31, C)
        lvl = np.abs(S.mean(1, keepdims=True)) + 1e-9
        Zn = Z / lvl
        bins = Zn[:, 1:7, :].reshape(n, -1)                # 6 bin pertama (0.017..0.1 siklus/sampel)
        P = Z[:, 1:, :] ** 2
        cen = (P * np.arange(1, Z.shape[1])[None, :, None]).sum(1) / (P.sum(1) + 1e-12)
        pn = P / (P.sum(1, keepdims=True) + 1e-12)
        ent = -(pn * np.log(pn + 1e-12)).sum(1)
        out["Deskriptor Fourier"] = np.concatenate([bins, cen, ent], 1)
    if "integral" in fams:
        base = S[:, :5, :].mean(1, keepdims=True)
        R = S - base
        cum = np.cumsum(R, 1)
        tot = cum[:, -1, :]
        area = np.trapezoid(R, axis=1) / (T - 1)
        absa = np.trapezoid(np.abs(S - S.mean(1, keepdims=True)), axis=1) / (T - 1)
        f1 = cum[:, T // 3, :] / (np.abs(tot) + 1e-9)
        f2 = cum[:, 2 * T // 3, :] / (np.abs(tot) + 1e-9)
        out["Fitur integral"] = np.concatenate([area, absa, np.clip(f1, -5, 5), np.clip(f2, -5, 5), tot / T], 1)
    return out


def run_pork(data, out):
    P = "P2"; t0 = time.time()
    fol = os.path.join(data, "The dataset for pork adulteration from electronic nose system", "Data_Pork_Adulteration")
    files = sorted(glob.glob(os.path.join(fol, "*.csv")))
    pat = re.compile(r"S(\d+)_(\d+)\.csv")
    S, code, idx, bad_rows, n_short = [], [], [], 0, 0
    for f in files:
        m = pat.search(os.path.basename(f))
        d = pd.read_csv(f, header=None)
        if d.shape[0] < 60 or d.shape[1] < 10:
            n_short += 1; continue
        a = d.iloc[:60, :10].apply(pd.to_numeric, errors="coerce").values.astype(float)
        bad_rows += int(np.isnan(a).any(1).sum())
        S.append(a); code.append(int(m.group(1))); idx.append(int(m.group(2)))
    S = np.array(S); code = np.array(code); idx = np.array(idx)
    n = len(S)
    gas = S[:, :, :8]; temp = S[:, :, 8]; hum = S[:, :, 9]
    names = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138"]
    classes = np.unique(code); y = np.searchsorted(classes, code)
    grp = (idx - 1) // 12                                     # blok urutan akuisisi (5 blok) = unit validasi
    # ---- data awal: gangguan ----
    gas_int = np.mean(np.abs(gas - np.round(gas)) < 1e-9)
    sat_hi = np.mean(gas >= 1023); zero = np.mean(gas <= 0)
    step_lsb = 1.0
    _, spk = hampel(gas.reshape(-1, 8), 7, 5.0, floor=2.0); spike_rate = spk.mean() * 1000
    hum_jump = np.mean(np.abs(np.diff(hum, axis=1)) > 10)
    per_ch_uniq = [len(np.unique(gas[:, :, j])) for j in range(8)]
    add_metric(P, "Analisis data awal", "cek integritas", "jumlah sampel valid (berkas)", n, n=n, catatan=f"berkas terlalu pendek/ rusak dilewati: {n_short}; baris NaN: {bad_rows}")
    add_metric(P, "Analisis data awal", "kuantisasi", "porsi nilai gas bilangan bulat (resolusi 1 LSB ADC)", gas_int, n=gas.size)
    add_metric(P, "Analisis data awal", "saturasi", "porsi nilai gas = 1023 (saturasi ADC 10-bit)", sat_hi, n=gas.size)
    add_metric(P, "Analisis data awal", "Hampel w=7,k=5,lantai 2 LSB", "spike per 1000 titik (kanal gas)", spike_rate, n=gas.size)
    add_metric(P, "Analisis data awal", "|d hum| > 10 %RH", "porsi lompatan kelembapan antar-sampel", hum_jump, n=hum.size)
    NOTES["pork_n"] = n; NOTES["pork_uniq"] = per_ch_uniq; NOTES["pork_sat"] = sat_hi; NOTES["pork_hum_jump"] = hum_jump
    NOTES["pork_spike"] = spike_rate

    # ---- fitur & validasi ----
    feats = pork_features(gas)
    feats["Semua fitur"] = np.concatenate(list(feats.values()), 1)
    cv = GroupKFold(n_splits=5)
    res = OrderedDict()
    for fam, X in feats.items():
        for mname, mdl in [("LogReg", lr_model()), ("ExtraTrees", et_model(200))]:
            sc, yt, yp = cv_scores(mdl, X, y, grp, cv)
            sc_f1 = np.array([f1_score(y[te], clone(mdl).fit(X[tr], y[tr]).predict(X[te]), average="macro")
                              for tr, te in cv.split(X, y, grp)]) if mname == "LogReg" else None
            lo, hi = boot_ci(sc)
            res[(fam, mname)] = dict(acc=sc.mean(), lo=lo, hi=hi, yt=yt, yp=yp, d=X.shape[1])
            add_metric(P, "Validasi", f"{fam} + {mname}", "akurasi 7 kelas (GroupKFold 5, blok urutan akuisisi)", sc.mean(), lo, hi, n=len(sc),
                       catatan=f"{X.shape[1]} fitur; CI bootstrap antar-lipatan (n lipatan kecil -> CI kasar)")
    # regresi kadar (kode S) dari semua fitur
    Xall = feats["Semua fitur"]; yr = code.astype(float)
    mae_f = []
    for tr, te in cv.split(Xall, y, grp):
        m = make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(Xall[tr], yr[tr])
        mae_f.append(mean_absolute_error(yr[te], m.predict(Xall[te])))
    add_metric(P, "Validasi", "Semua fitur + Ridge", "MAE kode kadar (satuan kode S000..S100)", np.mean(mae_f), *boot_ci(mae_f), n=5)

    # ---- pengaruh kuantisasi + dither sintetis ----
    rq = np.random.default_rng(SEED)
    qs = [1, 4, 8, 16, 32, 64]
    dq = {"tanpa dither": {}, "dither TPDF": {}}
    for q in qs:
        for dname in dq:
            accs = []
            for rep in range(2):
                if dname == "tanpa dither":
                    Gq = q * np.round(gas / q)
                else:
                    d = (rq.uniform(-.5, .5, gas.shape) + rq.uniform(-.5, .5, gas.shape)) * q
                    Gq = q * np.round((gas + d) / q)
                F = pork_features(Gq)
                Xq = np.concatenate(list(F.values()), 1)
                sc, _, _ = cv_scores(lr_model(), Xq, y, grp, cv)
                accs.append(sc)
            a = np.concatenate(accs)
            dq[dname][q] = (a.mean(), *boot_ci(a))
            add_metric(P, "Validasi", f"kuantisasi q={q} LSB, {dname}", "akurasi (LogReg, semua fitur)", a.mean(), *boot_ci(a), n=len(a))
    NOTES["pork_dq"] = dq
    # tiap famili vs kuantisasi kasar (q=16) tanpa/dengan dither
    fam_q = {}
    for fam in ["Domain waktu", "Deskriptor Fourier", "Fitur integral"]:
        for dname in dq:
            q = 16
            if dname == "tanpa dither": Gq = q * np.round(gas / q)
            else: Gq = q * np.round((gas + (rq.uniform(-.5, .5, gas.shape) + rq.uniform(-.5, .5, gas.shape)) * q) / q)
            Xq = pork_features(Gq)[fam]
            sc, _, _ = cv_scores(lr_model(), Xq, y, grp, cv)
            fam_q[(fam, dname)] = sc.mean()
            add_metric(P, "Validasi", f"{fam}, q=16 LSB, {dname}", "akurasi (LogReg)", sc.mean(), *boot_ci(sc), n=5)
    NOTES["pork_famq"] = fam_q
    NOTES["pork_res"] = {k: (v["acc"], v["lo"], v["hi"], v["d"]) for k, v in res.items()}

    # ---- berkas bersih ----
    rows = []
    for i in range(n):
        d = pd.DataFrame(gas[i], columns=names); d["suhu"] = temp[i]; d["rh"] = hum[i]
        d.insert(0, "t", np.arange(60)); d.insert(0, "file_idx", idx[i]); d.insert(0, "kode_S", code[i]); rows.append(d)
    CLEAN["pork_bersih.csv"] = pd.concat(rows, ignore_index=True)

    # ---- FIGUR ----
    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    for k, cl in enumerate(classes):
        i = np.where(code == cl)[0][0]
        ax.plot(gas[i, :, 4], color=plt.cm.viridis(k / 6), lw=1, label=f"S{cl:03d}")
    ax.set_title("(a) MQ135 – satu sampel per kelas (tangga = kuantisasi 1 LSB)"); ax.set_xlabel("indeks sampel (60 titik)"); ax.set_ylabel("ADC"); ax.legend(fontsize=6.5, ncol=2)
    ax = fig.add_subplot(gs[0, 1])
    allv = gas[:, :, 4].ravel(); u = np.unique(allv)
    ax.hist(allv, bins=np.arange(allv.min() - .5, allv.max() + 1.5, 1), color=C[0]); ax.set_yscale("log")
    ax.set_title(f"(b) Histogram MQ135: {len(u)} level unik, {100*gas_int:.0f}% bulat; spike {spike_rate:.1f}/1000"); ax.set_xlabel("nilai ADC"); ax.set_ylabel("cacah")
    ax2 = ax.inset_axes([.55, .5, .42, .42]); ax2.plot(hum[:3].T, lw=.8); ax2.set_title("RH: lompatan", fontsize=7); ax2.tick_params(labelsize=6); ax2.grid(False)
    ax = fig.add_subplot(gs[0, 2])
    for k, cl in enumerate(classes):
        sel = code == cl
        Z = np.abs(np.fft.rfft(sg.detrend(gas[sel][:, :, 4], axis=1) * np.hanning(60), axis=1)) ** 2
        ax.semilogy(np.fft.rfftfreq(60)[1:], Z.mean(0)[1:], color=plt.cm.viridis(k / 6), label=f"S{cl:03d}")
    ax.set_title("(c) Spektrum daya rata-rata MQ135 (Hann, detrend; resolusi 1/60)"); ax.set_xlabel("siklus / sampel"); ax.set_ylabel("|DFT|²"); ax.legend(fontsize=6.5, ncol=2)
    ax = fig.add_subplot(gs[1, 0])
    fams = ["Domain waktu", "Deskriptor Fourier", "Fitur integral", "Semua fitur"]
    wd = .38
    for j, (mn, c) in enumerate([("LogReg", C[0]), ("ExtraTrees", C[2])]):
        v = [res[(f, mn)]["acc"] for f in fams]; lo = [res[(f, mn)]["acc"] - res[(f, mn)]["lo"] for f in fams]; hi = [res[(f, mn)]["hi"] - res[(f, mn)]["acc"] for f in fams]
        ax.bar(np.arange(4) + (j - .5) * wd, v, wd, yerr=[lo, hi], capsize=2, color=c, label=mn)
    ax.axhline(1 / 7, color="k", ls=":", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([f.replace(" ", "\n", 1) for f in fams], fontsize=7.5)
    ax.set_ylim(0, 1.02); ax.set_title("(d) Akurasi 7 kelas (GroupKFold blok waktu; garis = acak 14%)"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 1])
    for dname, c in [("tanpa dither", C[1]), ("dither TPDF", C[2])]:
        v = [dq[dname][q][0] for q in qs]; lo = [dq[dname][q][1] for q in qs]; hi = [dq[dname][q][2] for q in qs]
        ax.plot(range(len(qs)), v, "o-", color=c, label=dname); ax.fill_between(range(len(qs)), lo, hi, color=c, alpha=.15)
    ax.set_xticks(range(len(qs))); ax.set_xticklabels([f"{q}" for q in qs]); ax.set_xlabel("langkah kuantisasi q (LSB)"); ax.set_ylabel("akurasi")
    ax.set_title("(e) Pengaruh kuantisasi kasar ± dither sintetis (LogReg, semua fitur)"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 2])
    bk = max(res, key=lambda k: res[k]["acc"]); from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(res[bk]["yt"], res[bk]["yp"], normalize="true")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    ax.set_xticks(range(7)); ax.set_yticks(range(7)); ax.set_xticklabels([f"S{c:03d}" for c in classes], fontsize=7, rotation=45); ax.set_yticklabels([f"S{c:03d}" for c in classes], fontsize=7)
    for i in range(7):
        for j in range(7): ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if cm[i, j] > .5 else "k")
    ax.set_title(f"(f) Matriks konfusi: {bk[0]} + {bk[1]}"); ax.set_xlabel("prediksi"); ax.set_ylabel("sebenarnya")
    fig.suptitle("P2 – Deteksi pemalsuan daging (pork) pada sinyal 60 sampel terkuantisasi: domain waktu vs Fourier vs integral", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "08_pork.png")
    print(f"[pork] selesai {time.time()-t0:.1f}s | terbaik {bk} acc={res[bk]['acc']:.3f}")


# ======================================================================
# P3  --  KEPUTUSAN CEPAT BAHAN PELEDAK (explosives)
# ======================================================================
def read_h5_contig(path, shape):
    """Baca dataset float64 kontigu dari HDF5 tanpa h5py (berkas ini tidak terkompresi/ber-chunk).
    Jika h5py tersedia, dipakai h5py."""
    try:
        import h5py
        with h5py.File(path, "r") as h:
            return h["dataset_1"][:]
    except Exception:
        raw = open(path, "rb").read()
        n = int(np.prod(shape))
        return np.frombuffer(raw[-n * 8:], dtype="<f8").reshape(shape).copy()


def expl_features(Y, T, kind="curve"):
    """Y: (n, 6, 300) terkompensasi; ambil jendela [0,T) detik. Fitur per sensor."""
    W = Y[:, :, :T]
    t = np.arange(W.shape[2], dtype=float)
    tc = t - t.mean()
    slope = (W * tc[None, None, :]).sum(2) / max((tc ** 2).sum(), 1e-9)
    tail = W[:, :, -max(3, T // 5):].mean(2)
    return np.concatenate([W.max(2), W.mean(2), tail, slope, W.sum(2) / T], 1)


def first_order_comp(Y, tau, sgw=7):
    """Kompensasi dinamik orde satu: x_hat = y + tau * dy/dt (dt = 1 s); dy/dt dari turunan SG (menahan penguatan derau)."""
    if tau == 0:
        return Y
    dy = sg.savgol_filter(Y, sgw, 2, deriv=1, axis=2, mode="interp")
    ys = sg.savgol_filter(Y, sgw, 2, axis=2, mode="interp")
    return ys + tau * dy


def run_explosives(data, out):
    P = "P3"; t0 = time.time()
    fol = os.path.join(data, "Mixed explosives dataset", "mixed_explosives_dataset")
    A = read_h5_contig(os.path.join(fol, "sensors_data_augmented.h5"), (420, 7, 300))
    lab = np.array(open(os.path.join(fol, "binary_labels_augmented.txt")).read().split())
    y = (lab == "Explosives").astype(int)
    Y = A[:, 1:7, :].astype(float)                      # buang kanal 0 (suhu)
    n = len(Y)
    # ---- data awal / pembersihan ----
    zero0 = (Y[:, :, 0] == 0).mean(); zero_mid = (Y[:, :, 1:] == 0).mean()
    _, spk = hampel(np.transpose(Y, (2, 0, 1)).reshape(300, -1), 9, 6.0, floor=2.0)
    spike_rate = spk.mean() * 1000
    # struktur augmentasi: label muncul dalam run kelipatan 3 -> triplet hampir duplikat
    runs = [len(list(g)) for _, g in itertools.groupby(lab)]
    trip_ok = all(r % 3 == 0 for r in runs)
    d_in = np.mean([np.abs(Y[i] - Y[i + 1]).mean() for i in range(0, 417, 3)])
    d_out = np.mean([np.abs(Y[i] - Y[i + 3]).mean() for i in range(0, 414, 3)])
    grp = np.arange(n) // 3
    NOTES.update(expl_trip_ok=trip_ok, expl_d_in=d_in, expl_d_out=d_out, expl_zero0=zero0, expl_zero_mid=zero_mid,
                 expl_spike=spike_rate, expl_pos=int(y.sum()), expl_neg=int((1 - y).sum()))
    add_metric(P, "Analisis data awal", "cek integritas", "porsi nol pada t=0 (artefak awal akuisisi)", zero0, n=n * 6)
    add_metric(P, "Analisis data awal", "cek integritas", "porsi nol di t>0 (dropout)", zero_mid, n=n * 6 * 299)
    add_metric(P, "Analisis data awal", "Hampel w=9,k=6,lantai 2 LSB", "spike per 1000 titik", spike_rate, n=n * 6 * 300)
    add_metric(P, "Analisis data awal", "run label kelipatan 3", "struktur augmentasi triplet terdeteksi (1=ya)", float(trip_ok), n=n,
               catatan=f"jarak L1 rata2 dalam triplet {d_in:.2f} vs antar-triplet {d_out:.2f}; unit validasi = triplet (140 grup)")
    # pembersihan: t=0 nol -> isi dari t=1; dropout nol di tengah -> interpolasi; Hampel
    Yc = Y.copy()
    Yc[:, :, 0] = np.where(Yc[:, :, 0] == 0, Yc[:, :, 1], Yc[:, :, 0])
    mz = (Yc == 0)
    for i in range(n):
        for j in range(6):
            m = mz[i, j]
            if m.any() and (~m).sum() > 10:
                Yc[i, j, m] = np.interp(np.where(m)[0], np.where(~m)[0], Yc[i, j, ~m])
    Yh = np.transpose(hampel(np.transpose(Yc, (2, 0, 1)).reshape(300, -1), 9, 6.0, floor=2.0)[0].reshape(300, n, 6), (1, 2, 0))
    Yc = Yh
    NOTES["expl_Yc"] = Yc

    # ---- validasi: StratifiedGroupKFold berulang (unit = triplet) ----
    from sklearn.model_selection import StratifiedGroupKFold
    taus = [0, 2, 5, 10, 20, 40]
    Ts = [3, 5, 8, 10, 15, 20, 25, 30, 45, 60, 90, 120, 180, 300]
    COMP = {tau: first_order_comp(Yc, tau) for tau in taus}
    FEAT = {(tau, T): expl_features(COMP[tau], T) for tau in taus for T in Ts}
    reps = [StratifiedGroupKFold(5, shuffle=True, random_state=s) for s in range(4)]
    def eval_T(T, use_comp):
        accs, taus_sel = [], []
        for sp in reps:
            for tr, te in sp.split(Yc, y, grp):
                if use_comp:   # pilih tau hanya dari data latih (CV dalam)
                    best, bt = -1, 0
                    inner = StratifiedGroupKFold(3, shuffle=True, random_state=1)
                    for tau in taus:
                        X = FEAT[(tau, T)]
                        s = np.mean([accuracy_score(y[tr][b], lr_model().fit(X[tr][a], y[tr][a]).predict(X[tr][b]))
                                     for a, b in inner.split(X[tr], y[tr], grp[tr])])
                        if s > best + 1e-9: best, bt = s, tau
                    taus_sel.append(bt)
                else:
                    bt = 0
                X = FEAT[(bt, T)]
                accs.append(accuracy_score(y[te], lr_model().fit(X[tr], y[tr]).predict(X[te])))
        return np.array(accs), taus_sel
    curve = {"tanpa kompensasi": {}, "kompensasi orde-1": {}}
    tau_choice = {}
    for T in Ts:
        a0, _ = eval_T(T, False); a1, ts = eval_T(T, True)
        curve["tanpa kompensasi"][T] = (a0.mean(), *boot_ci(a0)); curve["kompensasi orde-1"][T] = (a1.mean(), *boot_ci(a1))
        tau_choice[T] = ts
        add_metric(P, "Validasi", "tanpa kompensasi (LogReg)", f"akurasi biner, jendela {T} s", a0.mean(), *boot_ci(a0), n=len(a0), catatan="StratifiedGroupKFold 5x4, grup=triplet")
        add_metric(P, "Validasi", "kompensasi orde-1 (tau dari CV dalam)", f"akurasi biner, jendela {T} s", a1.mean(), *boot_ci(a1), n=len(a1), catatan=f"tau modus={max(set(ts), key=ts.count)} s")
    NOTES["expl_curve"] = curve; NOTES["expl_tau"] = {T: max(set(v), key=v.count) for T, v in tau_choice.items()}
    # tolok ukur pembanding: model non-linear pada jendela 30 s
    accs = []
    for sp in reps:
        for tr, te in sp.split(Yc, y, grp):
            X = FEAT[(NOTES["expl_tau"][30], 30)]
            accs.append(accuracy_score(y[te], et_model(150).fit(X[tr], y[tr]).predict(X[te])))
    add_metric(P, "Validasi", "kompensasi + ExtraTrees", "akurasi biner, jendela 30 s", np.mean(accs), *boot_ci(accs), n=len(accs))
    # kebocoran jika triplet tidak dipisah (untuk menunjukkan nilai grup)
    from sklearn.model_selection import StratifiedKFold
    leak = []
    for s in range(4):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Yc, y):
            X = FEAT[(NOTES["expl_tau"][30], 30)]
            leak.append(accuracy_score(y[te], lr_model().fit(X[tr], y[tr]).predict(X[te])))
    add_metric(P, "Validasi", "TANPA pemisahan triplet (hanya perbandingan)", "akurasi biner, jendela 30 s", np.mean(leak), *boot_ci(leak), n=len(leak),
               catatan="menunjukkan inflasi akibat kebocoran augmentasi; JANGAN dipakai sebagai hasil")
    NOTES["expl_leak"] = float(np.mean(leak))
    leak_et = []
    for s in range(2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Yc, y):
            X = FEAT[(NOTES["expl_tau"][30], 30)]
            leak_et.append(accuracy_score(y[te], et_model(150).fit(X[tr], y[tr]).predict(X[te])))
    add_metric(P, "Validasi", "TANPA pemisahan triplet + ExtraTrees (hanya perbandingan)", "akurasi biner, jendela 30 s", np.mean(leak_et), *boot_ci(leak_et), n=len(leak_et),
               catatan="inflasi kebocoran augmentasi; JANGAN dipakai sebagai hasil")
    NOTES["expl_leak_et"] = float(np.mean(leak_et))
    # 1-NN gelombang penuh: acak (bocor) vs grup (jujur), jendela 300 s
    from sklearn.neighbors import KNeighborsClassifier as _KNN
    Xw = np.log1p(np.maximum(Yc, 0))[:, :, ::5].reshape(n, -1)
    nn_g, nn_l = [], []
    for s in range(3):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xw, y, grp):
            nn_g.append(accuracy_score(y[te], make_pipeline(StandardScaler(), _KNN(1)).fit(Xw[tr], y[tr]).predict(Xw[te])))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xw, y):
            nn_l.append(accuracy_score(y[te], make_pipeline(StandardScaler(), _KNN(1)).fit(Xw[tr], y[tr]).predict(Xw[te])))
    add_metric(P, "Validasi", "1-NN gelombang penuh, CV dengan grup triplet", "akurasi biner, 300 s", np.mean(nn_g), *boot_ci(nn_g), n=len(nn_g))
    add_metric(P, "Validasi", "1-NN gelombang penuh, CV acak (bocor)", "akurasi biner, 300 s", np.mean(nn_l), *boot_ci(nn_l), n=len(nn_l), catatan="inflasi akibat triplet hampir duplikat")
    NOTES["expl_nn_g"] = float(np.mean(nn_g)); NOTES["expl_nn_l"] = float(np.mean(nn_l))

    # ---- berkas bersih ----
    CLEAN["explosives_bersih.csv"] = pd.DataFrame(
        np.concatenate([y[:, None], np.arange(n)[:, None] // 3, Yc.reshape(n, -1)], 1),
        columns=["label_peledak", "grup_triplet"] + [f"s{j+1}_t{t}" for j in range(6) for t in range(300)])

    # ---- FIGUR ----
    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0]); tt = np.arange(300)
    for lbl, c in [(1, C[1]), (0, C[0])]:
        m = Yc[y == lbl][:, 1, :].mean(0); s = Yc[y == lbl][:, 1, :].std(0)
        ax.plot(tt, m, color=c, label="peledak" if lbl else "bukan peledak"); ax.fill_between(tt, m - s, m + s, color=c, alpha=.15)
    ax.axvline(30, color="k", ls="--", lw=.8); ax.text(32, ax.get_ylim()[1] * .9, "30 s", fontsize=8)
    ax.set_title("(a) Respons sensor 2 (rata-rata ± SD) setelah pembersihan"); ax.set_xlabel("detik"); ax.set_ylabel("respons"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 1])
    fz, pz = sg.welch(Yc[:, 1, :] - Yc[:, 1, :].mean(1, keepdims=True), fs=1.0, nperseg=128, axis=1, detrend="linear")
    ax.loglog(fz[1:], pz[y == 1].mean(0)[1:], color=C[1], label="peledak"); ax.loglog(fz[1:], pz[y == 0].mean(0)[1:], color=C[0], label="bukan")
    ax.axvline(1 / (2 * np.pi * 10), color="k", ls=":", lw=.7); ax.text(1 / (2 * np.pi * 10) * 1.05, pz.mean(0)[1:].min() * 3, "fc τ=10 s", fontsize=7)
    ax.set_title("(b) PSD Welch (Hann, 128 s, resolusi 0.0078 Hz)"); ax.set_xlabel("Hz"); ax.set_ylabel("PSD"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 2]); i0 = np.where(y == 1)[0][5]
    ax.plot(Yc[i0, 1, :60], "k", lw=1.6, label="y(t) terukur")
    for tau, c in zip([5, 10, 20], [C[2], C[3], C[1]]): ax.plot(first_order_comp(Yc[[i0]], tau)[0, 1, :60], color=c, lw=1, label=f"x̂ = y + τ·dy/dt, τ={tau}s")
    ax.axvline(30, color="k", ls="--", lw=.7); ax.set_title("(c) Kompensasi dinamik orde satu (Bab 2) – 60 s awal"); ax.set_xlabel("detik"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 0:2])
    for k, c in [("tanpa kompensasi", C[0]), ("kompensasi orde-1", C[1])]:
        v = np.array([curve[k][T] for T in Ts]); ax.plot(Ts, v[:, 0], "o-", color=c, label=k); ax.fill_between(Ts, v[:, 1], v[:, 2], color=c, alpha=.15)
    ax.axhline(max(np.mean(y), 1 - np.mean(y)), color="gray", ls=":", label="kelas mayoritas (58%)");
    ax.axhline(NOTES["expl_leak_et"], color=C[3], ls="--", label="ExtraTrees TANPA grup @30 s (bocor)"); ax.axvline(30, color="k", ls="--", lw=.8)
    ax.set_xscale("log"); ax.set_xticks(Ts); ax.set_xticklabels(Ts, fontsize=7.5); ax.set_xlabel("lama pengamatan T (detik)"); ax.set_ylabel("akurasi")
    ax.set_title("(d) Kurva akurasi vs lama pengamatan (CV 5x4, grup = triplet augmentasi; pita = CI95 bootstrap)"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    ax.bar([str(T) for T in Ts], [np.mean(np.array(tau_choice[T]) == tau) if False else np.mean(tau_choice[T]) for T in Ts], color=C[3])
    ax.set_title("(e) τ terpilih CV-dalam (rata-rata, detik) per T"); ax.set_xlabel("T (s)"); ax.set_ylabel("τ (s)"); ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("P3 – Keputusan cepat bahan peledak: kompensasi dinamik orde satu pada respons 30 s pertama", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "04_explosives.png")
    print(f"[explosives] selesai {time.time()-t0:.1f}s | acc@30s tanpa={curve['tanpa kompensasi'][30][0]:.3f} komp={curve['kompensasi orde-1'][30][0]:.3f} leak={np.mean(leak):.3f}")


# ======================================================================
# P5  --  MODULASI TERMAL (staircase OB)
# ======================================================================
def run_staircase(data, out):
    P = "P5"; t0 = time.time()
    fol = os.path.join(data, "Staircase thermal modulation artificial OB dataset")
    X0 = pd.read_excel(os.path.join(fol, "data.xlsx"), header=None).values.astype(float)
    y = pd.read_excel(os.path.join(fol, "label.xlsx"), header=None)[0].values.astype(int)
    n = len(X0); V = np.arange(2.6, 5.41, 0.2)
    R = X0.reshape(n, 30, 15)                                   # (sampel, sensor, tegangan)
    cls = np.unique(y); yi = np.searchsorted(cls, y)
    # data awal
    n_nan = int(np.isnan(X0).sum()); zero_share = float((X0 == 0).mean()); neg_share = float((X0 < 0).mean())
    zs = (np.abs(X0 - np.median(X0, 0)) / (1.4826 * np.median(np.abs(X0 - np.median(X0, 0)), 0) + 1e-12))
    out_rate = float((zs > 6).mean()) * 1000
    dead = int(((R.std(axis=(0, 2))) < 1e-6).sum())
    add_metric(P, "Analisis data awal", "cek integritas", "NaN", n_nan, n=X0.size)
    add_metric(P, "Analisis data awal", "cek integritas", "porsi nilai tepat 0 (kemungkinan terpotong/clipping)", zero_share, n=X0.size)
    add_metric(P, "Analisis data awal", "z-robust > 6", "pencilan per 1000 nilai", out_rate, n=X0.size)
    add_metric(P, "Analisis data awal", "cek integritas", "sensor mati (std=0)", dead, n=30)
    NOTES.update(stair_zero=zero_share, stair_out=out_rate, stair_dead=dead, stair_n=n, stair_ncls=len(cls))
    # fitur
    mag = lambda Rm: np.abs(np.fft.rfft(sg.detrend(Rm, axis=2, type="linear") * np.hanning(15), axis=2))
    F = OrderedDict()
    F["Mentah (450)"] = X0
    Dv = np.diff(R, axis=2)                                    # turunan beda hingga sepanjang sumbu tegangan
    F["Turunan beda-hingga (420)"] = Dv.reshape(n, -1)
    Dsg = sg.savgol_filter(R, 5, 2, deriv=1, axis=2)
    F["Turunan SG-5/2 (450)"] = Dsg.reshape(n, -1)
    Z = mag(R)[:, :, :8]
    F["DFT sumbu tegangan, 8 bin (240)"] = Z.reshape(n, -1)
    F["DFT + DC (270)"] = np.concatenate([Z.reshape(n, -1), R.mean(2)], 1)
    # validasi: 3 lipatan blok-kontigu per kelas (replikasi urut waktu dipisah) + 10x acak sebagai pembanding
    pos = np.zeros(n, int)
    for c in cls:
        ii = np.where(y == c)[0]; pos[ii] = np.arange(len(ii)) // 3
    blocks = pos                                               # 0,1,2
    models = OrderedDict([("LDA(shrinkage)", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
                          ("SVM-linear", make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))),
                          ("kNN-3", make_pipeline(StandardScaler(), KNeighborsClassifier(3)))])
    res = {}
    for fname, X in F.items():
        for mname, mdl in models.items():
            sc, yt, yp = cv_scores(mdl, X, yi, blocks, GroupKFold(3))
            res[(fname, mname)] = (sc.mean(), *boot_ci(sc), yt, yp)
            add_metric(P, "Validasi", f"{fname} + {mname}", "akurasi (3 lipatan blok-kontigu per kelas)", sc.mean(), *boot_ci(sc), n=3,
                       catatan=f"{len(cls)} kelas x 9 sampel; n lipatan kecil -> CI kasar")
    from sklearn.model_selection import RepeatedStratifiedKFold
    rr = {}
    for fname, X in F.items():
        s = []
        for tr, te in RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=SEED).split(X, yi):
            s.append(accuracy_score(yi[te], clone(models["LDA(shrinkage)"]).fit(X[tr], yi[tr]).predict(X[te])))
        rr[fname] = np.mean(s)
        add_metric(P, "Validasi", f"{fname} + LDA(shrinkage)", "akurasi acak-berstrata 3x5 (pembanding)", np.mean(s), *boot_ci(s), n=len(s))
    NOTES["stair_res"] = {k: v[:3] for k, v in res.items()}; NOTES["stair_rr"] = rr
    best = max(res, key=lambda k: res[k][0]); NOTES["stair_best"] = best
    CLEAN["staircase_bersih.csv"] = pd.concat([pd.DataFrame({"label": y}), pd.DataFrame(X0, columns=[f"s{s+1}_v{v:.1f}" for s in range(30) for v in V])], axis=1)

    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    for k, c in enumerate(cls[:4]): ax.plot(V, R[y == c][:, 4, :].mean(0), color=C[k], marker="o", ms=3, label=f"kelas {c}")
    ax.set_title("(a) Sensor 5: respons vs tegangan pemanas (rata-rata kelas)"); ax.set_xlabel("V pemanas"); ax.set_ylabel("respons"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(np.array([R[y == c].mean(0).ravel() for c in cls]), aspect="auto", cmap="viridis"); ax.grid(False)
    ax.set_title("(b) Peta panas rata-rata kelas (baris=kelas, kolom=30 sensor×15 V)"); ax.set_xlabel("indeks fitur (sensor-major)"); ax.set_ylabel("kelas"); plt.colorbar(im, ax=ax, shrink=.8)
    ax = fig.add_subplot(gs[0, 2])
    fq = np.fft.rfftfreq(15, d=0.2)
    Zm = mag(R).mean((0, 1)); ax.semilogy(fq, Zm, "o-", color=C[0])
    ax.set_title("(c) Spektrum |DFT| rata-rata sepanjang sumbu tegangan\n(15 titik, Hann; resolusi 0.33 siklus/V)"); ax.set_xlabel("siklus/V"); ax.set_ylabel("|DFT|")
    ax = fig.add_subplot(gs[1, 0:2])
    fn = list(F); wd = .27
    for j, (mn, c) in enumerate(zip(models, [C[0], C[2], C[3]])):
        v = [res[(f, mn)][0] for f in fn]; lo = [res[(f, mn)][0] - res[(f, mn)][1] for f in fn]; hi = [res[(f, mn)][2] - res[(f, mn)][0] for f in fn]
        ax.bar(np.arange(len(fn)) + (j - 1) * wd, v, wd, yerr=[lo, hi], capsize=2, color=c, label=mn)
    ax.plot(range(len(fn)), [rr[f] for f in fn], "k_", ms=18, mew=2, label="LDA, CV acak (pembanding)")
    ax.axhline(1 / len(cls), color="gray", ls=":"); ax.set_xticks(range(len(fn))); ax.set_xticklabels(fn, fontsize=7.5); ax.set_ylim(0, 1.05)
    ax.set_title(f"(d) Akurasi {len(cls)} kelas – fitur turunan vs DFT vs mentah (3 lipatan blok-kontigu)"); ax.legend(fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[1, 2])
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(res[best][3], res[best][4], normalize="true"); im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    ax.set_title(f"(e) Konfusi terbaik: {best[0]}\n+ {best[1]}"); ax.set_xlabel("prediksi"); ax.set_ylabel("sebenarnya")
    fig.suptitle("P5 – Modulasi termal bertangga sebagai sinyal: fitur turunan, DFT sumbu tegangan, dan fitur mentah", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "07_staircase.png")
    print(f"[staircase] selesai {time.time()-t0:.1f}s | terbaik {best} {res[best][0]:.3f}")

# ======================================================================
# P7  --  REGRESI CAMPURAN GAS (NH3 / H2)
# ======================================================================
def run_nh3h2(data, out):
    P = "P7"; t0 = time.time()
    f = glob.glob(os.path.join(data, "NH3H2 Gas mixture dataset for Electronic Nose system", "*.csv"))[0]
    d = pd.read_csv(f)
    fc = [c for c in d.columns if c.startswith("feature")]
    X0 = d[fc].values.astype(float); Y = d[["Gas A", "Gas B"]].values.astype(float); lab = d["Label"].values.astype(int)
    n = len(d)
    n_nan = int(d.isna().sum().sum()); dup = int(d.duplicated().sum())
    tpos = d.groupby("Label").cumcount().values            # indeks waktu dalam kondisi (0..1500)
    # data awal: gangguan
    _, spk = hampel(X0[np.argsort(lab * 10000 + tpos)], 9, 8.0, floor=1e-3)
    spike_rate = spk.mean() * 1000
    skew = float(np.median(pd.DataFrame(X0).skew().values)); maxr = X0.max(0)
    # drift dalam kondisi: kemiringan relatif tiap fitur terhadap indeks waktu, median antar kondisi
    sl = []
    for c in np.unique(lab):
        m = lab == c
        t = tpos[m] - tpos[m].mean()
        sl.append(np.abs((X0[m] * t[:, None]).sum(0) / (t ** 2).sum()) * 1500 / np.abs(X0[m].mean(0)))
    drift_med = float(np.median(np.array(sl)))
    # spektrum 1 kondisi
    cond = 18; xm = X0[lab == cond]
    add_metric(P, "Analisis data awal", "cek integritas", "NaN / baris duplikat", n_nan + dup, n=n)
    add_metric(P, "Analisis data awal", "Hampel w=9,k=8", "spike per 1000 titik", spike_rate, n=n)
    add_metric(P, "Analisis data awal", "|slope|*1500/mean", "drift relatif dalam satu kondisi (median)", drift_med, n=35)
    add_metric(P, "Analisis data awal", "skewness fitur", "skewness median antar fitur (ekor berat → pakai log)", skew, n=10)
    NOTES.update(nh3_n=n, nh3_nan=n_nan, nh3_dup=dup, nh3_spike=spike_rate, nh3_drift=drift_med, nh3_skew=skew, nh3_max=maxr.max())
    Xl = np.log(np.maximum(X0, 1e-3))                       # fitur stabil terhadap ekor berat

    # ---- model dua keluaran + konformal ----
    def fit_pred(Xtr, Ytr, Xte_list, seed=SEED):
        ms = [HistGradientBoostingRegressor(max_iter=250, learning_rate=.08, max_leaf_nodes=24, random_state=seed).fit(Xtr, Ytr[:, k]) for k in range(2)]
        return [np.column_stack([m.predict(Xt) for m in ms]) for Xt in Xte_list]

    def perturb(Xl_, lab_, tpos_, noise=0.0, drift=0.0, seed=0):
        """Derau relatif (log) + drift linear dalam waktu per kondisi (tanda acak per sensor)."""
        r = np.random.default_rng(seed)
        out_ = Xl_.copy()
        if noise > 0: out_ += r.normal(0, noise, out_.shape)
        if drift > 0:
            sign = r.choice([-1, 1], size=Xl_.shape[1])
            out_ += (tpos_ / 1500.0)[:, None] * drift * sign[None, :]
        return out_

    grid = [(0, 0), (0.02, 0), (0.05, 0), (0, 0.05), (0, 0.10), (0.05, 0.10)]
    folds = list(GroupKFold(n_splits=7).split(Xl, Y, lab))
    res = {k: {g: [] for g in grid} for k in ["bersih", "augmentasi"]}
    cover = {k: {g: [] for g in grid} for k in ["bersih", "augmentasi"]}
    width = {k: {g: [] for g in grid} for k in ["bersih", "augmentasi"]}
    oof_clean = np.zeros_like(Y)
    for fi, (tr, te) in enumerate(folds):
        # kalibrasi konformal: 20% kondisi latih ditahan (per kondisi, bukan per baris)
        labs_tr = np.unique(lab[tr]); r = np.random.default_rng(100 + fi); cal_l = r.choice(labs_tr, size=max(2, len(labs_tr) // 5), replace=False)
        cal = np.isin(lab, cal_l) & np.isin(np.arange(n), tr); fit_i = np.setdiff1d(tr, np.where(cal)[0])
        for regime in ["bersih", "augmentasi"]:
            if regime == "bersih":
                Xtr, Ytr = Xl[fit_i], Y[fit_i]
            else:
                Xa = [Xl[fit_i]] + [perturb(Xl[fit_i], lab[fit_i], tpos[fit_i], nz, dr, seed=200 + j) for j, (nz, dr) in enumerate([(0.03, 0), (0, 0.07), (0.04, 0.08)])]
                Xtr = np.vstack(Xa); Ytr = np.vstack([Y[fit_i]] * 4)
            # prediksi pada kalibrasi bersih (untuk kuantil) dan pada uji terganggu
            Xcal = Xl[cal]
            tests = {g: perturb(Xl[te], lab[te], tpos[te], *g, seed=7 + fi) for g in grid}
            outs = fit_pred(Xtr, Ytr, [Xcal] + [tests[g] for g in grid])
            pc = outs[0]; resid = np.abs(Y[cal] - pc)
            # Mondrian konformal: tiga kelas berdasar prediksi (rendah/tengah/tinggi) per keluaran
            q = np.zeros((2, 3)); edges = []
            for k in range(2):
                e = np.quantile(pc[:, k], [1 / 3, 2 / 3]); edges.append(e)
                b = np.digitize(pc[:, k], e)
                for j in range(3):
                    rj = resid[b == j, k]
                    q[k, j] = np.quantile(rj, min(1, np.ceil((len(rj) + 1) * .9) / max(len(rj), 1))) if len(rj) > 5 else np.quantile(resid[:, k], .9)
            for gi, g in enumerate(grid):
                p = outs[1 + gi]
                rm = np.sqrt(((p - Y[te]) ** 2).mean(0))
                res[regime][g].append(rm)
                cv_, wd_ = [], []
                for k in range(2):
                    b = np.digitize(p[:, k], edges[k]); hw = q[k][b]
                    cv_.append(np.mean(np.abs(Y[te][:, k] - p[:, k]) <= hw)); wd_.append(np.mean(2 * hw))
                cover[regime][g].append(cv_); width[regime][g].append(wd_)
                if regime == "bersih" and g == (0, 0): oof_clean[te] = p
    for regime in res:
        for g in grid:
            a = np.array(res[regime][g])                      # (lipatan, 2)
            tag = f"noise={g[0]}, drift={g[1]}"
            for k, nm in enumerate(["NH3 (Gas A)", "H2 (Gas B)"]):
                add_metric(P, "Validasi", f"HistGB, latih {regime}; uji {tag}", f"RMSE {nm} (ppm)", a[:, k].mean(), *boot_ci(a[:, k]), n=len(a),
                           catatan="GroupKFold 7 (grup = kondisi campuran) – kondisi uji tidak pernah terlihat saat latih")
            cv_ = np.array(cover[regime][g]); wd_ = np.array(width[regime][g])
            add_metric(P, "Validasi", f"konformal Mondrian 90%, latih {regime}; uji {tag}", "cakupan empiris (rata-rata 2 keluaran)", cv_.mean(), *boot_ci(cv_.mean(1)), n=len(cv_))
            add_metric(P, "Validasi", f"konformal Mondrian 90%, latih {regime}; uji {tag}", "lebar interval rata-rata (ppm, rata-rata 2 keluaran)", wd_.mean(), *boot_ci(wd_.mean(1)), n=len(wd_))
    # pembanding: pemisahan acak per baris (bocor temporal) vs kondisi
    from sklearn.model_selection import KFold
    leak_rm = []
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xl):
        p = fit_pred(Xl[tr], Y[tr], [Xl[te]])[0]; leak_rm.append(np.sqrt(((p - Y[te]) ** 2).mean(0)))
    leak_rm = np.array(leak_rm)
    for k, nm in enumerate(["NH3 (Gas A)", "H2 (Gas B)"]):
        add_metric(P, "Validasi", "TANPA pemisahan kondisi (acak per baris; hanya perbandingan)", f"RMSE {nm} (ppm)", leak_rm[:, k].mean(), *boot_ci(leak_rm[:, k]), n=5, catatan="bocor: baris bertetangga satu kondisi")
    # baseline linear
    rl = []
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xl[tr], Y[tr]); p = m.predict(Xl[te]); rl.append(np.sqrt(((p - Y[te]) ** 2).mean(0)))
    rl = np.array(rl)
    for k, nm in enumerate(["NH3 (Gas A)", "H2 (Gas B)"]):
        add_metric(P, "Validasi", "Ridge (pembanding linear), uji bersih", f"RMSE {nm} (ppm)", rl[:, k].mean(), *boot_ci(rl[:, k]), n=7)
    r2 = [r2_score(Y[:, k], oof_clean[:, k]) for k in range(2)]
    add_metric(P, "Validasi", "HistGB bersih (OOF)", "R² NH3", r2[0], n=n); add_metric(P, "Validasi", "HistGB bersih (OOF)", "R² H2", r2[1], n=n)
    NOTES["nh3_res"] = {r: {g: np.array(res[r][g]).mean(0).tolist() for g in grid} for r in res}
    NOTES["nh3_cov"] = {r: {g: float(np.mean(cover[r][g])) for g in grid} for r in res}
    NOTES["nh3_wid"] = {r: {g: float(np.mean(width[r][g])) for g in grid} for r in res}
    NOTES["nh3_leak"] = leak_rm.mean(0).tolist(); NOTES["nh3_ridge"] = rl.mean(0).tolist(); NOTES["nh3_r2"] = r2
    NOTES["nh3_grid"] = grid
    CLEAN["nh3h2_bersih.csv"] = d.assign(indeks_waktu=tpos)

    # ---- FIGUR ----
    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    for j in [0, 4, 6, 9]: ax.plot(xm[:, j], lw=.8, label=f"fitur {j+1}")
    ax.set_title(f"(a) Kondisi {cond} (A={Y[lab==cond][0,0]:.0f}, B={Y[lab==cond][0,1]:.0f}): sinyal & drift"); ax.set_xlabel("indeks waktu"); ax.legend(fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[0, 1])
    for j in [0, 4, 6, 9]:
        fz, pz = welch_psd(xm[:, j], 1.0, 512); ax.loglog(fz[1:], pz[1:], lw=1, label=f"fitur {j+1}")
    ax.set_title("(b) PSD Welch: dominan frekuensi rendah (drift/tren)"); ax.set_xlabel("siklus/indeks"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 2])
    sc = ax.scatter(Y[::20, 0], oof_clean[::20, 0], c=Y[::20, 1], s=5, cmap="viridis"); lim = [0, Y[:, 0].max()]; ax.plot(lim, lim, "k--", lw=.8)
    ax.set_title(f"(c) NH3: terprediksi vs sebenarnya (OOF kondisi-ditahan, R²={r2[0]:.3f})"); ax.set_xlabel("Gas A sebenarnya (ppm)"); ax.set_ylabel("prediksi"); plt.colorbar(sc, ax=ax, label="Gas B")
    ax = fig.add_subplot(gs[1, 0])
    labs = [f"n={g[0]}\nd={g[1]}" for g in grid]; x = np.arange(len(grid)); wd = .2
    for j, (reg, k, c) in enumerate([("bersih", 0, C[0]), ("augmentasi", 0, C[2]), ("bersih", 1, C[1]), ("augmentasi", 1, C[3])]):
        ax.bar(x + (j - 1.5) * wd, [NOTES["nh3_res"][reg][g][k] for g in grid], wd, color=c, label=f"{'NH3' if k==0 else 'H2'} – latih {reg}")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5); ax.set_ylabel("RMSE (ppm)"); ax.set_title("(d) Ketahanan: derau (n) & drift (d) sintetis di data uji"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 1])
    for reg, c in [("bersih", C[0]), ("augmentasi", C[2])]:
        ax.plot(x, [NOTES["nh3_cov"][reg][g] for g in grid], "o-", color=c, label=f"cakupan – latih {reg}")
    ax.axhline(.9, color="k", ls=":"); ax.set_ylim(0, 1.02); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7.5)
    ax2 = ax.twinx(); ax2.grid(False)
    for reg, c in [("bersih", C[0]), ("augmentasi", C[2])]: ax2.plot(x, [NOTES["nh3_wid"][reg][g] for g in grid], "s--", color=c, alpha=.6)
    ax2.set_ylabel("lebar interval (ppm, putus-putus)"); ax.set_ylabel("cakupan empiris"); ax.set_title("(e) Ketidakpastian: cakupan konformal 90% & lebar interval"); ax.legend(fontsize=7, loc="lower left")
    ax = fig.add_subplot(gs[1, 2])
    cats = ["Ridge\n(kondisi tak terlihat)", "HistGB\n(kondisi tak terlihat)", "HistGB\n(acak per baris, BOCOR)"]
    v = np.array([NOTES["nh3_ridge"], NOTES["nh3_res"]["bersih"][(0, 0)], NOTES["nh3_leak"]])
    ax.bar(np.arange(3) - .18, v[:, 0], .36, color=C[0], label="NH3"); ax.bar(np.arange(3) + .18, v[:, 1], .36, color=C[1], label="H2")
    ax.set_xticks(range(3)); ax.set_xticklabels(cats, fontsize=7.5); ax.set_ylabel("RMSE (ppm)"); ax.set_title("(f) Skema validasi mengubah angka: pemisahan kondisi vs baris"); ax.legend(fontsize=7)
    fig.suptitle("P7 – Regresi campuran NH3/H2 dua keluaran dengan ketidakpastian (konformal) dan uji ketahanan derau/drift", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "06_nh3h2.png")
    print(f"[nh3h2] selesai {time.time()-t0:.1f}s | RMSE bersih A/B={NOTES['nh3_res']['bersih'][(0,0)]} leak={NOTES['nh3_leak']}")


# ======================================================================
# P8  --  FUSI GAS + NIR DENGAN CUPLIKAN TIDAK SERAGAM (fruit/veg)
# ======================================================================
def parse_series(df):
    """Kolom 'value' = '<unit><n>:<v1>,<v2>,...' -> (unit_id, array nilai)."""
    u = df["value"].str.split(":", n=1, expand=True)
    unit = u[0].str.extract(r"([a-z]+\d+)")[0]
    vals = u[1].apply(lambda s: [float(z) for z in s.split(",")])
    return unit.values, np.array(vals.tolist()), pd.to_datetime(df["created_at"].str.replace(" UTC", ""), utc=True)


def read_std(path):
    """Baca CSV; skema tidak konsisten antar berkas: 'level' -> 'label'; tanpa label -> NaN (dicatat)."""
    d = pd.read_csv(path)
    flag = ""
    if "level" in d.columns and "label" not in d.columns:
        d = d.rename(columns={"level": "label"}); flag = "kolom 'level' diganti 'label'"
    if "label" not in d.columns:
        d["label"] = np.nan; flag = "tanpa kolom label"
    else:
        d["label"] = d["label"].astype(str).str.strip().str.capitalize().replace({"Nan": np.nan})
    return d, flag


def run_fruitveg(data, out):
    P = "P8"; t0 = time.time()
    base = os.path.join(data, "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables", "Dataset")
    items = []
    for kind in ["Fruits", "Vegetables"]:
        for prod in sorted(os.listdir(os.path.join(base, kind))):
            items.append((kind, prod))
    gas_names = ["mq4", "mq135", "tgs2602"]
    rows_all, stats, schema_notes = [], [], []
    session_gap = pd.Timedelta(hours=6)
    summary = []
    perprod = OrderedDict()
    for kind, prod in items:
        pdir = os.path.join(base, kind, prod)
        G = {}
        for gname in gas_names:
            df, fl = read_std(os.path.join(pdir, f"{gname}-gas-{prod.lower()}.csv"))
            if fl: schema_notes.append(f"{prod}/{gname}: {fl}")
            unit, vals, ts = parse_series(df)
            G[gname] = pd.DataFrame({"unit": unit, "t": ts, "v": vals[:, 0], "label": df["label"].values})
        dn, fl = read_std(os.path.join(pdir, f"as7263-nir-{prod.lower()}.csv"))
        if fl: schema_notes.append(f"{prod}/nir: {fl}")
        unit, vals, ts = parse_series(dn)
        N = pd.DataFrame(vals, columns=[f"nir{j+1}" for j in range(6)]); N["unit"] = unit; N["t"] = ts.values; N["label"] = dn["label"].values
        N["t"] = pd.to_datetime(N["t"], utc=True)
        n_imp = 0
        if N["label"].isna().all():                                  # label NIR hilang -> label gas terdekat (unit sama)
            ref = next(g for g in G.values() if g["label"].notna().any())
            lab_new = []
            for i_, r_ in N.iterrows():
                gu = ref[(ref["unit"] == r_["unit"]) & ref["label"].notna()]
                lab_new.append(gu.iloc[np.abs((gu["t"] - r_["t"]).dt.total_seconds().values).argmin()]["label"] if len(gu) else np.nan)
            N["label"] = lab_new; n_imp = len(N)
            schema_notes.append(f"{prod}: {n_imp} label NIR diimputasi dari label gas terdekat (unit sama)")
        N = N.dropna(subset=["label"]).reset_index(drop=True)
        # --- data awal: durasi/kadensi tak seragam, anomali ---
        dts = np.concatenate([g.sort_values("t").groupby("unit")["t"].diff().dropna().dt.total_seconds().values for g in G.values()])
        n_inv = sum(int((g["v"] <= 0).sum() + g["v"].isna().sum()) for g in G.values()) + int((N[[f"nir{j+1}" for j in range(6)]] <= 0).sum().sum())
        # ---- segmentasi sesi (per unit, celah > 6 jam = sesi baru) + interpolasi gas -> waktu NIR ----
        feats = []
        for unit_id, Nu in N.groupby("unit"):
            Nu = Nu.sort_values("t").reset_index(drop=True)
            Nu["sess"] = (Nu["t"].diff() > session_gap).cumsum().fillna(0).astype(int)
            rowf = Nu.copy()
            for gname, g in G.items():
                gu = g[g["unit"] == unit_id].sort_values("t")
                if len(gu) < 2:
                    rowf[gname] = np.nan; rowf[gname + "_near"] = np.nan; continue
                tg = gu["t"].astype("int64").values / 1e9; tn = Nu["t"].astype("int64").values / 1e9
                # interpolasi linear hanya di dalam rentang gas; di luar -> NaN (tidak ekstrapolasi)
                v = np.interp(tn, tg, gu["v"].values, left=np.nan, right=np.nan)
                # pembanding: nilai terdekat dalam 30 menit
                idx = np.abs(tg[None, :] - tn[:, None]).argmin(1); near = np.where(np.abs(tg[idx] - tn) <= 1800, gu["v"].values[idx], np.nan)
                rowf[gname] = v; rowf[gname + "_near"] = near
            rowf["produk"] = prod; rowf["jenis"] = kind; feats.append(rowf)
        F = pd.concat(feats, ignore_index=True)
        n_before = len(F)
        F = F.dropna(subset=gas_names + [f"nir{j+1}" for j in range(6)]).reset_index(drop=True)
        rows_all.append(F)
        perprod[prod] = dict(n_gas=sum(len(g) for g in G.values()), n_nir=n_before, n_fuse=len(F), n_inv=n_inv,
                             dt_med=float(np.median(dts)), dt_p95=float(np.percentile(dts, 95)), dt_max=float(dts.max()), n_cls=F["label"].nunique())
    ALL = pd.concat(rows_all, ignore_index=True)
    NOTES["fv_perprod"] = perprod; NOTES["fv_schema"] = schema_notes
    add_metric(P, "Analisis data awal", "cek skema 40 berkas", "berkas dengan skema menyimpang (label hilang/ditukar nama)", len(schema_notes), n=40, catatan=" | ".join(schema_notes))
    dt_med = np.median([v["dt_med"] for v in perprod.values()]); dt_p95 = np.median([v["dt_p95"] for v in perprod.values()])
    add_metric(P, "Analisis data awal", "selang antar-sampel gas", "median selang (detik, antar produk)", dt_med, n=len(perprod))
    add_metric(P, "Analisis data awal", "selang antar-sampel gas", "persentil-95 selang (detik)", dt_p95, n=len(perprod))
    add_metric(P, "Analisis data awal", "cek integritas", "nilai tak valid (≤0/NaN) di semua kanal", sum(v["n_inv"] for v in perprod.values()), n=len(ALL))
    add_metric(P, "Analisis data awal", "segmentasi+interpolasi", "baris NIR tersedia / baris terfusi (kanal gas terinterpolasi)", len(ALL), n=sum(v["n_nir"] for v in perprod.values()),
               catatan=f"dari {sum(v['n_nir'] for v in perprod.values())} baris NIR; baris di luar rentang waktu gas dibuang (tanpa ekstrapolasi)")
    NOTES["fv_n_nir"] = sum(v["n_nir"] for v in perprod.values()); NOTES["fv_n_fuse"] = len(ALL)
    nir_cols = [f"nir{j+1}" for j in range(6)]
    # ---- klasifikasi kematangan per produk, leave-one-unit-out (unit = buah/sayur individual) ----
    def feat_sets(Fp):
        Xg = np.log1p(np.maximum(Fp[gas_names].values, 0))
        Xn = Fp[nir_cols].values; Xn = np.log1p(np.maximum(Xn, 0))
        Xnr = Xn - Xn.mean(1, keepdims=True)           # bentuk spektrum (tanpa skala)
        return {"MOS saja (3)": Xg, "NIR saja (6)": np.hstack([Xn, Xnr[:, :]]), "Fusi MOS+NIR (9)": np.hstack([Xg, Xn]), "Fusi + bentuk NIR (15)": np.hstack([Xg, Xn, Xnr])}
    res = {}; bal_list = {k: [] for k in ["MOS saja (3)", "NIR saja (6)", "Fusi MOS+NIR (9)", "Fusi + bentuk NIR (15)"]}
    cm_store = {}
    for prod, Fp in ALL.groupby("produk"):
        Fp = Fp.reset_index(drop=True)
        yl = pd.factorize(Fp["label"])[0]; grp = pd.factorize(Fp["unit"])[0]
        if len(np.unique(yl)) < 2 or len(np.unique(grp)) < 3: continue
        fs = feat_sets(Fp)
        for fname, X in fs.items():
            accs, bals, yt, yp = [], [], [], []
            for tr, te in LeaveOneGroupOut().split(X, yl, grp):
                if len(np.unique(yl[tr])) < 2: continue
                m = et_model(120).fit(X[tr], yl[tr]); p = m.predict(X[te])
                yt.append(yl[te]); yp.append(p)
            yt = np.concatenate(yt); yp = np.concatenate(yp)
            bal = balanced_accuracy_score(yt, yp); acc = accuracy_score(yt, yp); f1m = f1_score(yt, yp, average="macro")
            res[(prod, fname)] = (acc, bal, f1m); bal_list[fname].append(bal)
            if fname == "Fusi MOS+NIR (9)": cm_store[prod] = (yt, yp)
            add_metric(P, "Validasi", f"{prod}: {fname} + ExtraTrees", "akurasi seimbang (leave-one-unit-out)", bal, n=len(np.unique(grp)),
                       catatan=f"akurasi={acc:.3f}; F1-makro={f1m:.3f}; unit={len(np.unique(grp))}; kelas={len(np.unique(yl))}; prevalensi mayoritas={np.bincount(yl).max()/len(yl):.2f}")
    summ = {}
    for fname, v in bal_list.items():
        summ[fname] = (np.mean(v), *boot_ci(v)); add_metric(P, "Validasi", f"rata-rata 10 produk: {fname}", "akurasi seimbang", summ[fname][0], summ[fname][1], summ[fname][2], n=len(v), catatan="CI bootstrap antar produk")
    NOTES["fv_summ"] = summ; NOTES["fv_res"] = res
    # pembanding interpolasi vs nilai-terdekat (fusi, 9 fitur)
    cmp_ = {"interpolasi linear": [], "nilai terdekat ≤30 mnt": []}
    for prod, Fp in ALL.groupby("produk"):
        Fp = Fp.reset_index(drop=True)
        yl = pd.factorize(Fp["label"])[0]; grp = pd.factorize(Fp["unit"])[0]
        if len(np.unique(yl)) < 2: continue
        for nm, cols in [("interpolasi linear", gas_names), ("nilai terdekat ≤30 mnt", [g + "_near" for g in gas_names])]:
            D2 = Fp.dropna(subset=cols).reset_index(drop=True)
            yl2 = pd.factorize(D2["label"])[0]; gr2 = pd.factorize(D2["unit"])[0]
            if len(np.unique(yl2)) < 2 or len(np.unique(gr2)) < 3: continue
            X = np.hstack([np.log1p(np.maximum(D2[cols].values, 0)), np.log1p(np.maximum(D2[nir_cols].values, 0))])
            yt, yp = [], []
            for tr, te in LeaveOneGroupOut().split(X, yl2, gr2):
                if len(np.unique(yl2[tr])) < 2: continue
                yp.append(et_model(80).fit(X[tr], yl2[tr]).predict(X[te])); yt.append(yl2[te])
            cmp_[nm].append(balanced_accuracy_score(np.concatenate(yt), np.concatenate(yp)))
    for nm, v in cmp_.items():
        add_metric(P, "Konvolusi & filter", f"gas→waktu NIR: {nm}", "akurasi seimbang rata-rata (fusi 9 fitur)", np.mean(v), *boot_ci(v), n=len(v))
    NOTES["fv_interp_cmp"] = {k: float(np.mean(v)) for k, v in cmp_.items()}
    CLEAN["fruitveg_bersih.csv"] = ALL.drop(columns=[c for c in ALL.columns if c.endswith("_near")])

    # ---- FIGUR ----
    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    prod0 = "Banana"; kind0 = "Fruits"; pdir = os.path.join(base, kind0, prod0)
    g0, _ = read_std(os.path.join(pdir, "mq135-gas-banana.csv")); u, v, ts = parse_series(g0)
    n0, _ = read_std(os.path.join(pdir, "as7263-nir-banana.csv")); un, vn, tn = parse_series(n0)
    s_u = "banana1" if "banana1" in set(u) else u[0]
    m1 = u == s_u; m2 = un == s_u
    ax.plot(ts[m1], v[m1, 0], ".", ms=3, color=C[0], label="MQ135 (≈1 mnt)"); ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(tn[m2], vn[m2, 0], "s-", ms=4, color=C[1], label="NIR ch1 (jarang)")
    ax.set_title(f"(a) Cuplikan tak seragam – {s_u}: gas rapat vs NIR jarang"); ax.set_ylabel("MQ135"); ax2.set_ylabel("NIR 1", color=C[1]); ax.tick_params(axis="x", labelsize=6, rotation=20)
    ax = fig.add_subplot(gs[0, 1])
    pr = list(perprod); ax.bar(range(len(pr)), [perprod[p]["n_gas"] / 3 for p in pr], color=C[0], label="baris gas (rata-rata 3 kanal)")
    ax.bar(range(len(pr)), [perprod[p]["n_fuse"] for p in pr], color=C[2], width=.5, label="baris terfusi (NIR + gas terinterpolasi)")
    ax.set_xticks(range(len(pr))); ax.set_xticklabels(pr, rotation=60, fontsize=7); ax.set_title("(b) Cacah baris per produk sebelum/sesudah segmentasi+interpolasi"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 2])
    allg = np.concatenate([np.diff(np.sort(pd.read_csv(os.path.join(base, k, p, f"mq135-gas-{p.lower()}.csv"))["created_at"].pipe(lambda s: pd.to_datetime(s.str.replace(" UTC", "")).astype("int64").values / 1e9))) for k, p in items])
    ax.hist(np.clip(allg, 1, 1e6), bins=np.logspace(0, 6, 60), color=C[0]); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("(c) Selang antar-sampel MQ135 (semua produk): multi-skala"); ax.set_xlabel("detik"); ax.set_ylabel("cacah")
    ax = fig.add_subplot(gs[1, 0:2])
    fnm = list(bal_list); wd = .2; prods = [p for p in perprod if (p, fnm[0]) in res]
    for j, (fn, c) in enumerate(zip(fnm, [C[0], C[1], C[2], C[3]])):
        ax.bar(np.arange(len(prods)) + (j - 1.5) * wd, [res[(p, fn)][1] for p in prods], wd, color=c, label=fn)
    ax.set_xticks(range(len(prods))); ax.set_xticklabels(prods, rotation=30, fontsize=8); ax.axhline(.5, color="gray", ls=":"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("akurasi seimbang"); ax.set_title("(d) Prediksi kematangan per produk – leave-one-unit-out (satu buah/sayur ditahan)"); ax.legend(fontsize=7, ncol=2)
    ax = fig.add_subplot(gs[1, 2])
    vv = [summ[f][0] for f in fnm]; lo = [summ[f][0] - summ[f][1] for f in fnm]; hi = [summ[f][2] - summ[f][0] for f in fnm]
    ax.bar(range(4), vv, yerr=[lo, hi], capsize=3, color=[C[0], C[1], C[2], C[3]]); ax.set_xticks(range(4)); ax.set_xticklabels([f.replace(" (", "\n(") for f in fnm], fontsize=7.5)
    ax.set_ylim(0, 1.05); ax.set_title("(e) Rata-rata 10 produk (CI95 bootstrap antar produk)"); ax.set_ylabel("akurasi seimbang")
    fig.suptitle("P8 – Fusi gas MOS + enam kanal NIR dengan cuplikan tak seragam: segmentasi sesi, interpolasi, prediksi kematangan", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "03_fruitveg.png")
    print(f"[fruitveg] selesai {time.time()-t0:.1f}s | " + ", ".join(f"{k}={v[0]:.3f}" for k, v in summ.items()))

# ======================================================================
# P4  --  SIKLUS PAPARAN LARIK POLIMER (vapor / SNN dataset)
# ======================================================================
def run_vapor(data, out):
    P = "P4"; t0 = time.time()
    f = glob.glob(os.path.join(data, "Multi-Task Spiking Neural Network*", "*.xlsx"))[0]
    raw = pd.read_excel(f, header=None)
    V = raw.iloc[2:, :].astype(float).values                   # (3800, 56) = 8 IDA x 7 sensor
    T, NS = V.shape; dt = 30.0
    # ---- data awal ----
    n_nan = int(np.isnan(V).sum()); n_nonpos = int((V <= 0).sum())
    X = np.log(V)
    d1 = sg.savgol_filter(X, 9, 2, deriv=1, axis=0)
    mad = np.median(np.abs(d1 - np.median(d1, 0)), 0) * 1.4826
    Z = d1 / (mad + 1e-12)
    _, spk = hampel(X, 9, 8.0, floor=1e-3); spike_rate = spk.mean() * 1000
    noise = np.median(np.abs(np.diff(X[:300], axis=0)), 0) * 1.4826 / np.sqrt(2)
    add_metric(P, "Analisis data awal", "cek integritas", "NaN / nilai ≤ 0", n_nan + n_nonpos, n=V.size)
    add_metric(P, "Analisis data awal", "Hampel w=9,k=8 pada log R", "spike per 1000 titik", spike_rate, n=V.size)
    add_metric(P, "Analisis data awal", "MAD diff 300 titik awal", "derau baseline relatif median (log R)", np.median(noise), n=NS)
    add_metric(P, "Analisis data awal", "durasi rekaman", "jam", T * dt / 3600, n=T, catatan="3800 titik x 30 s")
    # ---- segmentasi: turunan SG + filter-cocok pulsa 20 menit + korelasi silang ----
    s = ndi.uniform_filter1d(np.median(Z, axis=1), 3)
    c = np.zeros(T); c[:T - 40] = s[:T - 40] - s[40:]; c = ndi.uniform_filter1d(c, 3)
    pk, _ = sg.find_peaks(c, height=3.0, distance=60); on = set(int(p) for p in pk)
    changed = True
    while changed:                                              # perluas kandidat lemah mengikuti grid siklus 80 titik
        changed = False
        for p in sorted(on):
            for dr in (-1, 1):
                q = p + dr * 80
                if 4 <= q < T - 45 and not any(abs(q - a) <= 6 for a in on):
                    w = c[q - 4:q + 5]
                    if w.max() > 1.5: on.add(int(q - 4 + np.argmax(w))); changed = True
    on = np.array(sorted(on))
    # raffinasi dengan korelasi silang terhadap templat (rata-rata 10 segmen terkuat)
    base_ = lambda p: np.median(X[max(0, p - 12):p - 2], axis=0)
    def seg(p): return X[p - 2:p + 78] - base_(p)               # (80, 56)
    ok = [p for p in on if p >= 14 and p + 78 <= T]
    strong = sorted(ok, key=lambda p: -c[p])[:10]
    tmpl = np.mean([seg(p) for p in strong], axis=0); tmpl = tmpl / (np.linalg.norm(tmpl, axis=0) + 1e-9)
    ref_on, shifts = [], []
    for p in ok:
        best, bs = -1e9, 0
        for sh in range(-5, 6):
            q = p + sh
            if q < 14 or q + 78 > T: continue
            sc = np.sum(seg(q) * tmpl)
            if sc > best: best, bs = sc, sh
        ref_on.append(p + bs); shifts.append(bs)
    on = np.array(ref_on); shifts = np.array(shifts)
    blocks = np.zeros(len(on), int)
    for i in range(1, len(on)): blocks[i] = blocks[i - 1] + (on[i] - on[i - 1] > 120)
    nb = blocks.max() + 1; bsz = np.bincount(blocks)
    spacing = np.diff(on)[np.diff(blocks) == 0]
    add_metric(P, "Analisis data awal", "SG derivatif + filter-cocok + korelasi silang", "jumlah siklus paparan terdeteksi", len(on), n=T,
               catatan=f"dokumentasi: 36 kondisi (4 analit x 9 konsentrasi); terdeteksi dalam {nb} blok berukuran {bsz.tolist()}")
    add_metric(P, "Analisis data awal", "selang antar-onset dalam blok", "rata-rata selang (titik; harapan 80 = 40 mnt)", spacing.mean(), n=len(spacing), catatan=f"SD={spacing.std():.2f}")
    add_metric(P, "Analisis data awal", "raffinasi korelasi silang", "|pergeseran| rata-rata onset (titik)", np.abs(shifts).mean(), n=len(shifts))
    NOTES.update(vap_n=len(on), vap_blocks=bsz.tolist(), vap_spacing=(float(spacing.mean()), float(spacing.std())), vap_hours=T * dt / 3600, vap_spike=spike_rate)
    # ---- respons tersegmen & fitur ----
    R = np.array([seg(p) for p in on])                          # (n, 80, 56) Δlog R
    pk40 = R[:, 30:42, :].mean(1)                               # respons akhir paparan (≈ titik 30-42)
    area = R[:, :40, :].sum(1) * dt / 60.0
    dmax = sg.savgol_filter(R, 7, 2, deriv=1, axis=1).max(1)
    amp = np.linalg.norm(pk40, axis=1)
    # asumsi label (TIDAK ada berkas label): tangga naik 9 level per blok, rata ke ujung atas
    levels = np.array([0.5, 1, 1.5, 2, 2.5, 3, 5, 10, 20])
    conc = np.zeros(len(on)); pos = np.zeros(len(on), int)
    for b in range(nb):
        ii = np.where(blocks == b)[0]; k = len(ii)
        pos[ii] = np.arange(k); conc[ii] = levels[9 - k:]
    rho = []
    for b in range(nb):
        ii = np.where(blocks == b)[0]
        rho.append(stats_spearman(np.arange(len(ii)), amp[ii]) if len(ii) > 3 else np.nan)
    add_metric(P, "Validasi", "Spearman(urutan dalam blok, amplitudo respons)", "rata-rata antar blok (mendukung asumsi tangga naik)", np.nanmean(rho), n=nb, catatan="rho per blok: " + ", ".join(f"{r:.2f}" for r in rho))
    NOTES["vap_rho"] = rho
    # analit: arah vektor respons (tanpa skala konsentrasi) -> klasterisasi tak-terawasi
    U = pk40 / (np.linalg.norm(pk40, axis=1, keepdims=True) + 1e-9)
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score
    sil_k = {}
    for k in range(2, 7):
        lab_k = KMeans(k, n_init=20, random_state=SEED).fit_predict(U); sil_k[k] = silhouette_score(U, lab_k)
        add_metric(P, "Validasi", f"KMeans k={k} pada arah respons", "silhouette", sil_k[k], n=len(U))
    kb = max(sil_k, key=sil_k.get); lab_b = KMeans(kb, n_init=20, random_state=SEED).fit_predict(U)
    ari = adjusted_rand_score(blocks, lab_b)
    add_metric(P, "Validasi", f"KMeans k={kb} vs id blok", "Adjusted Rand Index", ari, n=len(U), catatan="blok = analit = waktu (terkonfound; tidak ada label analit sungguhan)")
    NOTES.update(vap_sil=sil_k, vap_ari=ari, vap_kbest=kb)
    # klasifikasi id blok leave-one-segment-out (indikatif) & regresi tingkat konsentrasi
    from sklearn.model_selection import LeaveOneOut
    yb = blocks
    acc = []
    for tr, te in LeaveOneOut().split(U):
        if len(np.unique(yb[tr])) < nb: continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(np.hstack([U, np.log(amp[:, None])])[tr], yb[tr])
        acc.append(m.predict(np.hstack([U, np.log(amp[:, None])])[te])[0] == yb[te][0])
    add_metric(P, "Validasi", "LogReg leave-one-segment-out → id blok", "akurasi (indikatif; blok terkonfound dengan waktu)", np.mean(acc), *boot_ci(np.array(acc, float)), n=len(acc))
    yc = np.log10(conc); pred = np.zeros(len(on)); Xf = np.hstack([np.log(amp[:, None]), np.eye(nb)[blocks]])
    for i in range(len(on)):
        tr = np.arange(len(on)) != i
        pred[i] = Ridge(alpha=1.0).fit(Xf[tr], yc[tr]).predict(Xf[[i]])[0]
    mae = np.abs(pred - yc); mape = float(np.mean(np.abs(10 ** pred - conc) / conc))
    add_metric(P, "Validasi", "Ridge[log amplitudo, blok] leave-one-segment-out", "MAE log10 konsentrasi (terhadap tangga ASUMSI)", mae.mean(), *boot_ci(mae), n=len(on))
    add_metric(P, "Validasi", "Ridge[log amplitudo, blok] leave-one-segment-out", "galat relatif konsentrasi rata-rata (terhadap tangga ASUMSI)", mape, n=len(on))
    NOTES.update(vap_acc_block=float(np.mean(acc)), vap_mae=float(mae.mean()), vap_mape=mape)
    # ---- STFT ----
    j0 = int(np.argmax(np.abs(pk40).mean(0)))
    f_s, t_s, Sx = sg.stft(X[:, j0] - ndi.uniform_filter1d(X[:, j0], 400), fs=1.0, nperseg=160, noverlap=140, window="hann")
    CLEAN["vapor_segmen_bersih.csv"] = pd.concat([pd.DataFrame({"segmen": np.arange(len(on)), "onset_idx": on, "blok": blocks, "urut_dalam_blok": pos, "konsentrasi_asumsi_pctPP0": conc, "klaster_arah": lab_b}),
                                                  pd.DataFrame(pk40, columns=[f"resp_s{j+1}" for j in range(NS)])], axis=1)
    # ---- FIGUR ----
    fig = plt.figure(figsize=(15, 9.5)); gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0:2])
    for j in range(0, NS, 7): ax.plot(np.arange(T) * dt / 3600, X[:, j] - np.median(X[:300, j]), lw=.6)
    for k, p in enumerate(on): ax.axvline(p * dt / 3600, color=plt.cm.tab10(blocks[k] % 10), alpha=.35, lw=.8)
    ax.set_title(f"(a) Rekaman {T*dt/3600:.1f} jam (log R, 8 sensor) + {len(on)} onset terdeteksi (warna = blok)"); ax.set_xlabel("jam"); ax.set_ylabel("Δ log R")
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(c, lw=.7, color=C[0]); ax.axhline(3, color="r", ls="--", lw=.8); ax.axhline(1.5, color="orange", ls=":", lw=.8); ax.plot(on, c[np.clip(on, 0, T - 1)], "v", color=C[1], ms=4)
    ax.set_title("(b) Skor filter-cocok (turunan SG naik@t − turun@t+40)"); ax.set_xlabel("indeks (30 s)")
    ax = fig.add_subplot(gs[1, 0])
    im = ax.pcolormesh(t_s / 3600 * 3600 / 3600 * (dt) , f_s[1:] / dt * 1.0, np.abs(Sx[1:]), shading="auto", cmap="magma"); ax.set_yscale("log")
    ax.set_title(f"(c) STFT sensor {j0+1} (Hann 160 titik; resolusi 0.0063 sampel⁻¹)\npita siklus 1/80 = 0.0125"); ax.set_xlabel("jam"); ax.set_ylabel("siklus/titik ÷ 30 s → Hz")
    ax = fig.add_subplot(gs[1, 1])
    tt = np.arange(80) * dt / 60
    for k in range(len(on)): ax.plot(tt, R[k][:, j0], color=plt.cm.tab10(blocks[k] % 10), lw=.8, alpha=.8)
    ax.axvline(20, color="k", ls="--", lw=.8); ax.set_title(f"(d) Respons tersegmen sensor {j0+1} (80 titik; 20 mnt paparan + 20 mnt N₂)"); ax.set_xlabel("menit"); ax.set_ylabel("Δ log R")
    ax = fig.add_subplot(gs[1, 2])
    for b in range(nb):
        ii = blocks == b; ax.semilogy(pos[ii], amp[ii], "o-", color=plt.cm.tab10(b % 10), label=f"blok {b+1} (n={ii.sum()})")
    ax.set_title("(e) Amplitudo respons vs urutan dalam blok (tangga konsentrasi naik)"); ax.set_xlabel("urutan dalam blok"); ax.set_ylabel("‖respons‖"); ax.legend(fontsize=7)
    fig.suptitle("P4 – Segmentasi otomatis rekaman 31,7 jam (turunan SG + korelasi silang); label analit/konsentrasi TIDAK tersedia → diturunkan dari struktur blok", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "05_vapor_snn.png")
    print(f"[vapor] selesai {time.time()-t0:.1f}s | n={len(on)} blok={bsz.tolist()} ARI={ari:.2f} accBlok={np.mean(acc):.2f}")


def stats_spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


# ======================================================================
# P6  --  KOMPENSASI DRIFT (calibration)
# ======================================================================
def parse_cal_name(fn):
    m = re.match(r"(\d{8})-([a-z]+)-(\d+)-?ppm-(\d+)\.txt", os.path.basename(fn))
    if not m:
        m = re.match(r"(\d{8})-([a-z]+)-(\d+)-ppm-(\d+)\.txt", os.path.basename(fn))
    return (m.group(1), m.group(2), int(m.group(3)), int(m.group(4))) if m else (None,) * 4


def run_calibration(data, out, fast=False):
    P = "P6"; t0 = time.time()
    root = os.path.join(data, "Calibration chemicals selection for electronic noses based on Silhouette coefficient", "data", "dataset")
    files = [(b, f) for b, sub in [("A", "jiaozhun"), ("B", "jiaozhdf")] for f in sorted(glob.glob(os.path.join(root, sub, "*.txt")))]
    if fast: files = files[::6]
    SC = list(range(12, 51))                                # 39 kanal sensor (kol 5-11 = lingkungan/aux)
    # ---- lintasan 1: statistik rel (saturasi / sentinel) per kolom ----
    cache = {}
    cnt_hi = np.zeros(len(SC)); cnt_max = {}; sent = np.zeros(len(SC)); tot = 0
    colmax = np.full(len(SC), -np.inf); colmin = np.full(len(SC), np.inf)
    short = []
    for b, f in files:
        d = pd.read_csv(f, header=None, sep=r"\s+", engine="c", on_bad_lines="skip")
        if d.shape[0] < 545 or d.shape[1] < 51:
            short.append(os.path.basename(f)); continue
        S = d.iloc[:, SC].apply(pd.to_numeric, errors="coerce").values.astype(float)
        cache[f] = (b, S, d.shape[0])
        colmax = np.maximum(colmax, np.nanmax(S, 0)); colmin = np.minimum(colmin, np.nanmin(S, 0)); tot += S.shape[0]
    # rel atas: kolom dengan >=2% titik berada dalam 0.3% dari nilai maks kolom (menumpuk di batas ADC)
    rail_hi = np.full(len(SC), np.inf)
    for j in range(len(SC)):
        if colmax[j] <= 0: continue
        thr_ = colmax[j] * 0.997
        frac = np.mean(np.concatenate([S[:, j] >= thr_ for _, S, _ in cache.values()]))
        if frac >= 0.02: rail_hi[j] = thr_
    rail_cols = int(np.isfinite(rail_hi).sum())
    n_sent = sum(int((S < -1000).sum()) for _, S, _ in cache.values())
    n_rail = sum(int((S >= rail_hi[None, :]).sum()) for _, S, _ in cache.values())
    zero_share = np.mean([np.mean(S == 0) for _, S, _ in cache.values()])
    lens = np.array([L for _, _, L in cache.values()])
    add_metric(P, "Analisis data awal", "cek integritas", "berkas dibaca / total berkas", len(cache), n=len(files), catatan=f"berkas terlalu pendek (<545 baris) dibuang: {len(short)}")
    add_metric(P, "Analisis data awal", "panjang rekaman", "baris median (harapan ~1450 pada 1 Hz)", float(np.median(lens)), n=len(lens), catatan=f"min={lens.min()}, maks={lens.max()}")
    add_metric(P, "Analisis data awal", "nilai < -1000 (sentinel galat)", "jumlah titik sentinel", n_sent, n=tot * len(SC))
    add_metric(P, "Analisis data awal", "menumpuk di batas atas ADC", "jumlah titik saturasi", n_rail, n=tot * len(SC), catatan=f"kanal bersaturasi: {rail_cols}")
    add_metric(P, "Analisis data awal", "cek integritas", "porsi nilai tepat 0 (clipping dasar)", zero_share, n=tot * len(SC))
    NOTES.update(cal_files=len(cache), cal_total=len(files), cal_short=len(short), cal_sent=n_sent, cal_rail=n_rail, cal_railcols=rail_cols, cal_zero=zero_share, cal_len=(int(lens.min()), float(np.median(lens)), int(lens.max())))
    # ---- lintasan 2: pembersihan + fitur ----
    tb0, tb1, ti0, ti1 = 120, 180, 181, 541
    feats, meta, qual = [], [], []
    spike_tot = 0; clean_tot = 0; ex = {}
    for f, (b, S, L) in cache.items():
        date, chem, ppm, rep = parse_cal_name(f)
        X = S.copy()
        bad_s = X < -1000; bad_r = X >= rail_hi[None, :]
        X[bad_s | bad_r] = np.nan
        for j in range(X.shape[1]):                            # interpolasi sentinel/saturasi (<=30 titik berurutan)
            m = np.isnan(X[:, j])
            if m.any() and (~m).sum() > 50:
                X[m, j] = np.interp(np.where(m)[0], np.where(~m)[0], X[~m, j])
        Xc, msk = hampel(X, 9, 6.0, floor=1.0)
        spike_tot += int(msk.sum()); clean_tot += msk.size
        base = np.median(Xc[tb0:tb1], 0)
        steady = np.mean(Xc[ti1 - 40:ti1], 0)
        dR = steady - base
        sat_frac = bad_r[ti0:ti1].mean(0)                     # kanal tersaturasi pada jendela injeksi
        feats.append(dR); meta.append((b, date, chem, ppm, rep, os.path.basename(f))); qual.append(sat_frac)
        if len(ex) < 2 and chem in ("ben", "anqi"):
            ex[(b, chem)] = (S[:, [12, 20, 30]].copy(), Xc[:, [12, 20, 30]].copy(), np.where(msk[:, [12, 20, 30]])[0])
        cache[f] = None
    F = np.array(feats); M = pd.DataFrame(meta, columns=["batch", "tanggal", "bahan", "ppm", "ulangan", "berkas"]); Q = np.array(qual)
    add_metric(P, "Analisis data awal", "Hampel w=9,k=6,lantai 1", "spike per 1000 titik (setelah sentinel/saturasi dibuang)", 1000 * spike_tot / clean_tot, n=clean_tot)
    # kanal dibuang: saturasi file>=20% pada injeksi pada >5% berkas, atau NaN/konstan
    sat_files = (Q >= 0.2)
    drop_cols = np.where((sat_files.mean(0) > 0.05) | (np.nanstd(F, 0) < 1e-9))[0]
    keep = np.setdiff1d(np.arange(len(SC)), drop_cols)
    n_pair_sat = int(sat_files[:, keep].sum())
    add_metric(P, "Analisis data awal", "saturasi ≥20% jendela injeksi pada >5% berkas", "kanal sensor dibuang (dari 39)", len(drop_cols), n=39, catatan=f"kolom (indeks 0-38): {drop_cols.tolist()}; pasangan berkas×kanal saturasi tersisa diimputasi: {n_pair_sat}")
    F = F[:, keep]
    for j in range(F.shape[1]):                               # imputasi sisa saturasi dengan median per batch
        for b in ["A", "B"]:
            mm = (M["batch"].values == b)
            bad = mm & sat_files[:, keep[j]]
            if bad.any(): F[bad, j] = np.median(F[mm & ~sat_files[:, keep[j]], j])
    nfe = F.shape[1]
    NOTES.update(cal_nfe=nfe, cal_dropcols=drop_cols.tolist(), cal_pair_sat=n_pair_sat, cal_spike=1000 * spike_tot / clean_tot)
    chems = sorted(M["bahan"].unique()); nc = len(chems)
    yc = pd.Categorical(M["bahan"], categories=chems).codes
    isA = (M["batch"] == "A").values; isB = ~isA
    # ---- silhouette per bahan di batch A (arah respons; skala ppm dihilangkan) ----
    def direction(Fm, mu, sd):
        Zs = (Fm - mu) / sd
        return Zs / (np.linalg.norm(Zs, axis=1, keepdims=True) + 1e-9)
    muA, sdA = F[isA].mean(0), F[isA].std(0) + 1e-9
    UA = direction(F[isA], muA, sdA)
    sA = silhouette_samples(UA, yc[isA]); sil_chem = np.array([sA[yc[isA] == k].mean() for k in range(nc)])
    order = np.argsort(sil_chem); lo_c, hi_c = int(order[0]), int(order[-1])
    NOTES.update(cal_chems=chems, cal_sil=sil_chem.tolist(), cal_hi=chems[hi_c], cal_lo=chems[lo_c], cal_silA=float(silhouette_score(UA, yc[isA])))
    for k in range(nc): add_metric(P, "Validasi", f"silhouette bahan {chems[k]} (batch A)", "silhouette rata-rata kelas", sil_chem[k], n=int((yc[isA] == k).sum()))
    # ---- metode koreksi lintas-batch berbasis gas acuan ----
    def correct(FB, ref_mask_A, ref_mask_B, mode):
        FBc = FB.copy()
        if mode == "tanpa koreksi": return FBc
        if mode == "z-skor per batch (tanpa acuan)":
            return (FB - FB.mean(0)) / (FB.std(0) + 1e-9) * sdA + muA
        a, bb = F[isA][ref_mask_A], F[isB][ref_mask_B]
        if mode == "standardisasi acuan (rerata+SD)":
            return (FB - bb.mean(0)) / (bb.std(0) + 1e-9) * (a.std(0) + 1e-9) + a.mean(0)
        if mode == "rasio acuan (gain per sensor)":
            g = (a.mean(0)) / np.where(np.abs(bb.mean(0)) < 1e-9, 1e-9, bb.mean(0))
            g = np.clip(g, .2, 5); return FBc * g
        if mode == "regresi acuan (gain+offset)":
            # pasangkan per (ppm, ulangan) dalam bahan acuan
            Mr_A = M[isA][ref_mask_A].reset_index(drop=True); Mr_B = M[isB][ref_mask_B].reset_index(drop=True)
            slopes, ints = np.ones(F.shape[1]), np.zeros(F.shape[1])
            for j in range(F.shape[1]):
                xa = np.array([a[Mr_A["ppm"] == p, j].mean() for p in sorted(Mr_A["ppm"].unique())])
                xb = np.array([bb[Mr_B["ppm"] == p, j].mean() for p in sorted(Mr_B["ppm"].unique())])
                if len(xa) == len(xb) and np.ptp(xb) > 1e-9:
                    s_, i_ = np.polyfit(xb, xa, 1); slopes[j] = np.clip(s_, .2, 5); ints[j] = i_
            return FBc * slopes + ints
        raise ValueError(mode)
    def evaluate(FBc, test_mask):
        """latih LDA pada A (semua bahan), uji pada B bahan non-acuan; juga silhouette lintas-batch."""
        UAx = direction(F[isA], muA, sdA); UBx = direction(FBc, muA, sdA)
        mdl = make_pipeline(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(UAx, yc[isA])
        pr = mdl.predict(UBx[test_mask]); yt = yc[isB][test_mask]
        # CI: bootstrap atas sel (bahan×ppm) = unit eksperimen
        cells = M[isB][test_mask].reset_index(drop=True); cell_id = pd.factorize(cells["bahan"] + "_" + cells["ppm"].astype(str))[0]
        per_cell = np.array([np.mean(pr[cell_id == k] == yt[cell_id == k]) for k in np.unique(cell_id)])
        lab_batch = np.r_[np.zeros(isA.sum()), np.ones(test_mask.sum())]
        Ucomb = np.vstack([UAx[np.isin(yc[isA], np.unique(yt))], UBx[test_mask]]); lab_c = np.r_[yc[isA][np.isin(yc[isA], np.unique(yt))], yt]
        bcomb = np.r_[np.zeros(np.isin(yc[isA], np.unique(yt)).sum()), np.ones(test_mask.sum())]
        sil_c = silhouette_score(Ucomb, lab_c); sil_b = silhouette_score(Ucomb, bcomb)
        return dict(acc=accuracy_score(yt, pr), f1=f1_score(yt, pr, average="macro"), ci=boot_ci(per_cell), sil_chem=sil_c, sil_batch=sil_b, pred=pr, yt=yt)
    modes = ["tanpa koreksi", "z-skor per batch (tanpa acuan)", "rasio acuan (gain per sensor)", "standardisasi acuan (rerata+SD)", "regresi acuan (gain+offset)"]
    out_res = {}
    def run_ref(refc):
        rmA = (yc[isA] == refc); rmB = (yc[isB] == refc); tm = ~rmB
        r = {}
        for mo in modes:
            FBc = correct(F[isB], rmA, rmB, mo) if "acuan" not in mo or mo.startswith("z") else correct(F[isB], rmA, rmB, mo)
            r[mo] = evaluate(FBc, tm)
        return r
    out_res["tinggi"] = run_ref(hi_c); out_res["rendah"] = run_ref(lo_c)
    for lvl, rc in [("tinggi", hi_c), ("rendah", lo_c)]:
        for mo in modes:
            e = out_res[lvl][mo]
            add_metric(P, "Validasi", f"{mo} | acuan silhouette {lvl} ({chems[rc]})", "akurasi bahan non-acuan (latih A → uji B)", e["acc"], *e["ci"], n=int((~(yc[isB] == rc)).sum()),
                       catatan=f"F1-makro={e['f1']:.3f}; silhouette bahan lintas-batch={e['sil_chem']:.3f}; silhouette-batch={e['sil_batch']:.3f} (→0 = batch tercampur)")
    # sapuan semua bahan sebagai acuan
    sweep = {mo: [] for mo in modes[2:]}
    for k in range(nc):
        r = run_ref(k)
        for mo in modes[2:]: sweep[mo].append(r[mo]["acc"])
    for mo in modes[2:]:
        rho = stats_spearman(sil_chem, sweep[mo])
        add_metric(P, "Validasi", f"sapuan 14 acuan: {mo}", "Spearman(silhouette acuan, akurasi koreksi)", rho, n=nc, catatan=f"rata-rata akurasi={np.mean(sweep[mo]):.3f}; min={np.min(sweep[mo]):.3f}; maks={np.max(sweep[mo]):.3f}")
    NOTES["cal_sweep"] = {mo: sweep[mo] for mo in modes[2:]}
    NOTES["cal_res"] = {lvl: {mo: {k: v for k, v in out_res[lvl][mo].items() if k not in ("pred", "yt")} for mo in modes} for lvl in out_res}
    # batas atas (oracle) + tanpa koreksi pada seluruh bahan
    allB = evaluate(F[isB], np.ones(isB.sum(), bool))
    add_metric(P, "Validasi", "tanpa koreksi, semua 14 bahan", "akurasi (latih A → uji B)", allB["acc"], *allB["ci"], n=int(isB.sum()))
    # pembanding validasi dalam-batch (acak) untuk melihat besar drift
    from sklearn.model_selection import StratifiedKFold
    wb = []
    UAx = direction(F[isA], muA, sdA); yA = yc[isA]
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(UAx, yA):
        wb.append(accuracy_score(yA[te], make_pipeline(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(UAx[tr], yA[tr]).predict(UAx[te])))
    add_metric(P, "Validasi", "dalam-batch A (acak 5-lipatan; ulangan bocor, hanya pembanding)", "akurasi", np.mean(wb), *boot_ci(wb), n=5)
    NOTES["cal_within"] = float(np.mean(wb)); NOTES["cal_noncorr_all"] = allB["acc"]
    # ---- berkas bersih ----
    CLEAN["calibration_fitur_bersih.csv"] = pd.concat([M, pd.DataFrame(F, columns=[f"dR_s{SC[k]-11}" for k in keep])], axis=1)

    # ---- FIGUR ----
    fig = plt.figure(figsize=(17, 9.5)); gs = fig.add_gridspec(2, 4)
    exk = list(ex)[0]; Sraw, Scl, spk_i = ex[exk]
    ax = fig.add_subplot(gs[0, 0:2])
    for k, c in enumerate([C[0], C[2], C[3]]):
        ax.plot(Sraw[:, k], lw=.6, color="#bbbbbb"); ax.plot(Scl[:, k], lw=1, color=c, label=f"kanal {[12,20,30][k]+1} (bersih)")
    for tt, lbl in [(tb0, "baseline"), (ti0, "injeksi"), (ti1, "pencucian")]: ax.axvline(tt, color="k", ls="--", lw=.7); ax.text(tt + 5, ax.get_ylim()[1] * .92, lbl, fontsize=7)
    ax.set_title(f"(a) Satu rekaman ({exk[1]}, batch {exk[0]}): mentah (abu) vs bersih; sentinel/saturasi/spike dibuang"); ax.set_xlabel("detik (1 Hz)"); ax.legend(fontsize=7, ncol=3)
    ax = fig.add_subplot(gs[0, 2])
    fz, pr_ = welch_psd(Sraw[:, 1], 1.0, 512); fz2, pc_ = welch_psd(Scl[:, 1], 1.0, 512)
    ax.loglog(fz[1:], pr_[1:], color="#999999", label="mentah"); ax.loglog(fz2[1:], pc_[1:], color=C[2], label="bersih"); ax.set_title("(b) PSD Welch (Hann 512 s; 0.002 Hz)"); ax.set_xlabel("Hz"); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[0, 3])
    ax.bar(range(len(SC)), sat_files.mean(0) * 100, color=[C[1] if i in drop_cols else C[0] for i in range(len(SC))]); ax.set_title("(c) % berkas dengan saturasi ≥20% jendela injeksi (merah = kanal dibuang)")
    ax.set_xlabel("kanal sensor (0-38)"); ax.set_ylabel("%")
    ax = fig.add_subplot(gs[1, 0])
    colors = [C[2] if k == hi_c else (C[1] if k == lo_c else "#8da0cb") for k in range(nc)]
    ax.bar(range(nc), sil_chem, color=colors); ax.set_xticks(range(nc)); ax.set_xticklabels(chems, rotation=70, fontsize=7); ax.axhline(0, color="k", lw=.6)
    ax.set_title(f"(d) Silhouette per bahan (batch A): tertinggi={chems[hi_c]}, terendah={chems[lo_c]}"); ax.set_ylabel("silhouette")
    ax = fig.add_subplot(gs[1, 1])
    from sklearn.decomposition import PCA
    UB0 = direction(F[isB], muA, sdA); pca = PCA(2).fit(np.vstack([UA, UB0]))
    pa = pca.transform(UA); pb0 = pca.transform(UB0)
    ax.scatter(pa[:, 0], pa[:, 1], s=8, c=C[0], label="A (2021-22)", alpha=.6); ax.scatter(pb0[:, 0], pb0[:, 1], s=8, c=C[1], label="B (Apr–Mei 2022) tanpa koreksi", alpha=.6)
    ax.set_title("(e) PCA arah respons: pergeseran antar-batch (drift)"); ax.legend(fontsize=7); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax = fig.add_subplot(gs[1, 2])
    FBh = correct(F[isB], yc[isA] == hi_c, yc[isB] == hi_c, "rasio acuan (gain per sensor)"); pb1 = pca.transform(direction(FBh, muA, sdA))
    ax.scatter(pa[:, 0], pa[:, 1], s=8, c=C[0], label="A", alpha=.6); ax.scatter(pb1[:, 0], pb1[:, 1], s=8, c=C[2], label=f"B terkoreksi (acuan {chems[hi_c]})", alpha=.6)
    ax.set_title("(f) Setelah koreksi rasio acuan silhouette-tertinggi"); ax.legend(fontsize=7); ax.set_xlabel("PC1")
    ax = fig.add_subplot(gs[1, 3])
    names_ = modes
    wd = .27
    for j, (lvl, c) in enumerate([("tinggi", C[2]), ("rendah", C[1])]):
        v = [out_res[lvl][mo]["acc"] for mo in names_]; lo = [out_res[lvl][mo]["acc"] - out_res[lvl][mo]["ci"][0] for mo in names_]; hi = [out_res[lvl][mo]["ci"][1] - out_res[lvl][mo]["acc"] for mo in names_]
        ax.bar(np.arange(5) + (j - .5) * wd * 1.2, v, wd, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], capsize=2, color=c, label=f"acuan silhouette {lvl} ({chems[hi_c if lvl=='tinggi' else lo_c]})")
    ax.set_xticks(range(5)); ax.set_xticklabels(["tanpa\nkoreksi", "z-skor\nper batch", "rasio\nacuan", "standar.\nacuan", "regresi\nacuan"], fontsize=7.5); ax.set_ylim(0, 1.05)
    ax.set_title("(g) Akurasi bahan non-acuan (latih A→uji B; CI95 antar sel)"); ax.legend(fontsize=6.5, loc="upper left")
    fig.suptitle("P6 – Kompensasi drift lintas-batch dengan gas acuan: pemilihan bahan kalibrasi berdasar silhouette tertinggi vs terendah", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .97]); savefig(fig, out, "01_calibration.png")
    print(f"[calibration] selesai {time.time()-t0:.1f}s | fitur={nfe} tinggi={chems[hi_c]} rendah={chems[lo_c]} | acc tinggi/rendah rasio={out_res['tinggi'][modes[2]]['acc']:.3f}/{out_res['rendah'][modes[2]]['acc']:.3f} tanpa={out_res['tinggi'][modes[0]]['acc']:.3f}")

# ======================================================================
# RINGKASAN.md (angka diambil langsung dari hasil -> reproduktif)
# ======================================================================
def _m(paket, metode_sub, metrik_sub):
    for r in METRICS:
        if r["paket"] == paket and metode_sub in r["metode"] and metrik_sub in r["metrik"]:
            return r
    return None


def _ci(r, f="{:.3f}"):
    return f"{f.format(r['nilai'])} [{f.format(r['ci95_bawah'])}; {f.format(r['ci95_atas'])}]" if r and np.isfinite(r["ci95_bawah"]) else (f.format(r["nilai"]) if r else "n/a")


def write_summary(out):
    N = NOTES; L = []
    A = L.append
    A("# Ringkasan pengolahan 8 dataset sensor gas / e-nose (paket proyek P1–P8)\n")
    A("Semua angka di bawah dibangkitkan ulang oleh satu perintah: `python Olah_dataset.py --data <Datasets> --out <keluaran>` (seed=42). Angka lengkap + CI95 ada di `Hasil_metrik.csv`. "
      "**CI95 = bootstrap persentil atas unit validasi (lipatan / potongan / sel bahan×ppm / produk); dengan jumlah unit kecil CI-nya kasar.**\n")
    A("## Yang dikerjakan dan yang belum\n")
    A("Dikerjakan: analisis data awal (gangguan + bukti), filter/konvolusi (≥2 alternatif dibandingkan), analisis frekuensi (DFT/PSD/STFT), validasi yang memisahkan unit eksperimen, ketidakpastian, berkas bersih, skrip Python tunggal.\n\n"
      "**Belum dikerjakan (jujur):** (1) implementasi **Rust** + uji kesetaraan Python–Rust, (2) suite **pytest**, (3) antarmuka **GUI**. Sandbox ini tidak memiliki toolchain Rust (`cargo`/`rustc`) dan tidak memuat templat GUI/kode proyek Anda, sehingga komponen 'Perangkat lunak' (20% rubrik) dan butir daftar-periksa pytest/Rust **belum terpenuhi**. "
      "Fungsi-fungsi di skrip dibuat murni (numpy/scipy) agar mudah diportasi dan diuji kesetaraannya; jika Anda kirim struktur repo/Rust Anda, bagian itu bisa dilanjutkan.\n")
    A("## Temuan utama per paket\n")
    # P6
    r = N["cal_res"]; hi = N["cal_hi"]; lo = N["cal_lo"]
    A(f"### P6 – Kompensasi drift (01_calibration.png)\n"
      f"- Data: {N['cal_files']}/{N['cal_total']} berkas dibaca; panjang {N['cal_len'][0]}–{N['cal_len'][2]} baris (1 Hz). Gangguan terbukti: **{N['cal_sent']:,} titik sentinel (< −1000)**, **{N['cal_rail']:,} titik saturasi** pada kanal yang menumpuk di batas ADC "
      f"({N['cal_railcols']} kanal; {len(N['cal_dropcols'])} kanal dibuang karena saturasi ≥20% jendela injeksi pada >5% berkas), spike {N['cal_spike']:.1f}/1000 titik setelah pembersihan. {N['cal_nfe']} kanal dipakai.\n"
      f"- Silhouette per bahan (batch A, arah respons): tertinggi **{hi}**, terendah **{lo}** (lihat panel d).\n"
      f"- Latih di batch A, uji di batch B (hanya bahan non-acuan; skema ini memisahkan sesi/batch sehingga tidak bocor). Akurasi tanpa koreksi {r['tinggi']['tanpa koreksi']['acc']:.2f}. "
      f"Dengan acuan silhouette-tertinggi: rasio-gain {r['tinggi']['rasio acuan (gain per sensor)']['acc']:.2f}, standardisasi-acuan {r['tinggi']['standardisasi acuan (rerata+SD)']['acc']:.2f}; "
      f"acuan silhouette-terendah: {r['rendah']['rasio acuan (gain per sensor)']['acc']:.2f} dan {r['rendah']['standardisasi acuan (rerata+SD)']['acc']:.2f}. "
      f"Pembanding tanpa-acuan (z-skor per batch, memakai statistik semua sampel B tak berlabel): {r['tinggi']['z-skor per batch (tanpa acuan)']['acc']:.2f}.\n"
      f"- **Kesimpulan jujur:** koreksi berbasis satu gas acuan memperbaiki sebagian (≈{r['tinggi']['tanpa koreksi']['acc']:.2f} → 0.3–0.5), tetapi **tidak ada bukti bahwa silhouette tinggi menghasilkan acuan lebih baik**: korelasi Spearman antara silhouette bahan dan akurasi koreksi pada sapuan 14 acuan ≈ "
      f"{_m('P6','sapuan 14 acuan: rasio','Spearman')['nilai']:.2f} (rasio) dan {_m('P6','sapuan 14 acuan: standardisasi','Spearman')['nilai']:.2f} (standardisasi), dengan CI antar-sel yang lebar dan saling tumpang-tindih. "
      f"Normalisasi tanpa-acuan per batch setara atau lebih baik daripada semua koreksi berbasis acuan. Regresi gain+offset dari 3 titik konsentrasi gagal (overfit). Akurasi dalam-batch acak {N['cal_within']:.2f} adalah *bocor* (ulangan berurutan) dan hanya menunjukkan besarnya drift.\n")
    # P8
    s = N["fv_summ"]
    A(f"### P8 – Fusi gas + NIR (03_fruitveg.png)\n"
      f"- 40 berkas CSV dengan cuplikan tak seragam (gas ≈ menit, NIR jarang). Skema tak konsisten ditemukan: " + "; ".join(N['fv_schema'][:5]) + ". Segmentasi sesi (celah >6 jam) + interpolasi linear gas ke waktu NIR tanpa ekstrapolasi: "
      f"{N['fv_n_fuse']} dari {N['fv_n_nir']} baris NIR terfusi.\n"
      f"- Akurasi seimbang rata-rata 10 produk (leave-one-unit-out; satu buah/sayur individual ditahan): MOS {s['MOS saja (3)'][0]:.2f}, NIR {s['NIR saja (6)'][0]:.2f}, **fusi {s['Fusi MOS+NIR (9)'][0]:.2f}** "
      f"[{s['Fusi MOS+NIR (9)'][1]:.2f}; {s['Fusi MOS+NIR (9)'][2]:.2f}], fusi+bentuk NIR {s['Fusi + bentuk NIR (15)'][0]:.2f}. Interpolasi linear vs nilai-terdekat: {N['fv_interp_cmp']['interpolasi linear']:.2f} vs {N['fv_interp_cmp']['nilai terdekat ≤30 mnt']:.2f}. "
      f"Fusi unggul tipis atas MOS-saja, tetapi CI antar-produk tumpang-tindih; hanya ~10 unit per produk.\n")
    # P1
    b = N["beef_summ"]; bb = N["beef_best"]
    A(f"### P1 – Penyaringan pembusukan daging (02_beef.png)\n"
      f"- Waktu transisi kelas label (menit): {N['beef_trans']} untuk potongan 1; **10 dari 12 potongan memakai kurva TVC yang identik** (2 potongan menyimpang) → TVC adalah label referensi bersama, bukan ukuran per potongan.\n"
      f"- Filter fase-nol (SG, Hampel+SG, Butterworth fase-nol) menambah kelambatan efektif ≈{b[bb]['lag']:.0f} menit; filter kausal MA-15 {b['MA-15 kausal']['lag']:.0f} mnt, Butterworth kausal {b['Butterworth-3 kausal']['lag']:.0f} mnt (diukur pada langkah sintetis). Gain derau turun dari 1.00 ke ≈{b[bb]['ng']:.2f}.\n"
      f"- Galat waktu transisi terhadap label TVC (leave-one-cut-out): MAE ≈ {b[bb]['mae']:.0f} menit untuk rantai terpilih (**{bb}**) vs {b['Mentah']['mae']:.0f} mnt tanpa filter; **perbedaan antar filter jauh lebih kecil dari CI dan galatnya didominasi pemetaan sinyal→TVC antar-potongan** "
      f"(sensor jenuh setelah ~900 menit sementara TVC masih naik; batas 3→4 paling sulit). Filter fase-nol dipilih karena tidak menggeser transisi, bukan karena menurunkan MAE secara signifikan.\n")
    # P3
    cv = N["expl_curve"]
    A(f"### P3 – Bahan peledak (04_explosives.png)\n"
      f"- 420 sampel × 6 sensor × 300 s dibaca langsung dari HDF5 (h5py tidak tersedia; berkas tak terkompresi). Gangguan: {100*N['expl_zero0']:.0f}% sampel bernilai nol di t=0, dropout nol {100*N['expl_zero_mid']:.1f}% di t>0. "
      f"**Label berjalan dalam kelipatan 3 dan jarak dalam-triplet ({N['expl_d_in']:.1f}) ≪ antar-triplet ({N['expl_d_out']:.1f}) → data adalah augmentasi 140 sampel asli ×3**; validasi memakai grup triplet.\n"
      f"- Akurasi pada 30 s pertama: tanpa kompensasi {cv['tanpa kompensasi'][30][0]:.2f}, kompensasi orde-satu {cv['kompensasi orde-1'][30][0]:.2f} (mayoritas 0.58). **Pada seluruh T (3–300 s) akurasi ≈ tingkat acak**; kompensasi tidak memberi perbaikan bermakna.\n"
      f"- Bukti kebocoran: ExtraTrees tanpa pemisahan triplet {N['expl_leak_et']:.2f} dan 1-NN acak {N['expl_nn_l']:.2f} vs 1-NN dengan grup {N['expl_nn_g']:.2f}. Hasil tinggi pada evaluasi acak adalah artefak augmentasi. "
      f"Dengan fitur ringkas yang dicoba, **tidak ditemukan sinyal yang digeneralisasi antar-sampel asli**; kurva akurasi-vs-durasi yang diminta tetap dilaporkan apa adanya.\n")
    # P4
    A(f"### P4 – Larik polimer (05_vapor_snn.png)\n"
      f"- Rekaman {N['vap_hours']:.1f} jam, spike {N['vap_spike']:.1f}/1000. Segmentasi otomatis (turunan SG + filter-cocok pulsa 20 mnt + korelasi silang) menemukan **{N['vap_n']} siklus** (selang {N['vap_spacing'][0]:.1f}±{N['vap_spacing'][1]:.1f} titik, harapan 80) dalam 5 blok berukuran {N['vap_blocks']}. "
      f"Dokumentasi menyebut 36 kondisi; hanya 2 blok lengkap (9) yang terdeteksi — sisanya mungkin terpotong atau di bawah ambang deteksi.\n"
      f"- **Tidak ada berkas label analit/konsentrasi.** Label diturunkan dari asumsi: blok = satu analit, konsentrasi naik dalam blok (tangga 0.5–20% P/P₀ rata ke ujung atas). Asumsi hanya sebagian didukung (Spearman urutan–amplitudo per blok: "
      f"{', '.join('%.2f' % x for x in N['vap_rho'])}). Klaster arah-respons vs id blok: ARI={N['vap_ari']:.2f}; klasifikasi id-blok LOO {N['vap_acc_block']:.2f} (terkonfound dengan waktu); "
      f"MAE log₁₀ konsentrasi {N['vap_mae']:.2f}. **Angka ini bersifat indikatif terhadap label turunan, bukan akurasi sebenarnya**; butuh urutan eksperimen asli dari penulis dataset.\n")
    # P7
    g = N["nh3_grid"]
    A(f"### P7 – Campuran NH₃/H₂ (06_nh3h2.png)\n"
      f"- {N['nh3_n']:,} sampel, 35 kondisi campuran × 1501 titik; NaN/duplikat {N['nh3_nan']+N['nh3_dup']}; fitur berekor berat (skew median {N['nh3_skew']:.1f}, maks {N['nh3_max']:.0f}) → model memakai log; drift relatif dalam kondisi median {N['nh3_drift']:.2f}.\n"
      f"- Validasi GroupKFold-7 menurut kondisi (kondisi uji tak pernah terlihat). RMSE bersih: NH₃ {N['nh3_res']['bersih'][g[0]][0]:.1f} ppm, H₂ {N['nh3_res']['bersih'][g[0]][1]:.1f} ppm (R² {N['nh3_r2'][0]:.2f}/{N['nh3_r2'][1]:.2f}); Ridge {N['nh3_ridge'][0]:.1f}/{N['nh3_ridge'][1]:.1f}. "
      f"**Pemisahan acak per baris memberi {N['nh3_leak'][0]:.1f}/{N['nh3_leak'][1]:.1f} — kebocoran temporal yang menipu.**\n"
      f"- Ketidakpastian: konformal Mondrian 90% (kalibrasi pada kondisi terpisah) → cakupan bersih {N['nh3_cov']['bersih'][g[0]]:.2f}, lebar rata-rata {N['nh3_wid']['bersih'][g[0]]:.0f} ppm. "
      f"Dengan derau 0.05 + drift 0.10 sintetis: RMSE model bersih {N['nh3_res']['bersih'][g[5]][0]:.0f}/{N['nh3_res']['bersih'][g[5]][1]:.0f} ppm vs model terlatih augmentasi {N['nh3_res']['augmentasi'][g[5]][0]:.0f}/{N['nh3_res']['augmentasi'][g[5]][1]:.0f}; "
      f"cakupan {N['nh3_cov']['bersih'][g[5]]:.2f} vs {N['nh3_cov']['augmentasi'][g[5]]:.2f} (cakupan turun di bawah 0.90 saat uji bergeser: interval tidak menjamin cakupan di bawah pergeseran distribusi).\n")
    # P5
    sb = N["stair_best"]; sr = N["stair_res"]
    A(f"### P5 – Modulasi termal (07_staircase.png)\n"
      f"- {N['stair_n']} sampel × 30 sensor × 15 tegangan, {N['stair_ncls']} kelas × 9; NaN 0, sensor mati {N['stair_dead']}, pencilan {N['stair_out']:.1f}/1000, nol tepat {100*N['stair_zero']:.2f}%.\n"
      f"- Akurasi 3-lipatan blok-kontigu per kelas: mentah (LDA) {sr[('Mentah (450)','LDA(shrinkage)')][0]:.2f}, turunan beda-hingga (LDA) {sr[('Turunan beda-hingga (420)','LDA(shrinkage)')][0]:.2f}, DFT sumbu tegangan (SVM) {sr[('DFT sumbu tegangan, 8 bin (240)','SVM-linear')][0]:.2f}. "
      f"**Efek langit-langit:** semua fitur 0.94–1.00 untuk LDA/SVM; perbedaan antar jenis fitur tidak signifikan dengan hanya 99 sampel. Struktur replikasi (apakah 9 sampel/kelas berasal dari satu unit fisik) tidak terdokumentasi → akurasi bisa terlalu optimistis.\n")
    # P2
    pr = N["pork_res"]; dq = N["pork_dq"]
    A(f"### P2 – Pemalsuan daging, data terkuantisasi (08_pork.png)\n"
      f"- {N['pork_n']} sampel × 60 titik × 8 gas (+suhu, RH). Nilai bulat 1 LSB (≈{min(N['pork_uniq'])}–{max(N['pork_uniq'])} level unik per kanal); saturasi 1023: {100*N['pork_sat']:.2f}%; spike {N['pork_spike']:.1f}/1000; lompatan RH >10%: {100*N['pork_hum_jump']:.2f}%. Dokumen menyebut 'sembilan sensor' tetapi hanya 8 yang tercantum — dipakai 8.\n"
      f"- 7 kelas, GroupKFold-5 menurut blok urutan akuisisi: domain waktu ET {pr[('Domain waktu','ExtraTrees')][0]:.2f}, Fourier ET {pr[('Deskriptor Fourier','ExtraTrees')][0]:.2f}, integral ET {pr[('Fitur integral','ExtraTrees')][0]:.2f}, "
      f"semua fitur LogReg {pr[('Semua fitur','LogReg')][0]:.2f} (acak 0.14). Hanya 5 lipatan → CI kasar. Kuantisasi sintetis kasar (q=16 LSB) tanpa dither {dq['tanpa dither'][16][0]:.2f} vs dengan dither TPDF {dq['dither TPDF'][16][0]:.2f} (LogReg, semua fitur).\n"
      f"- Catatan: label S000–S100 ambigu di dokumen (urutan 'pertama = 100 g sapi' vs kode S000); dipakai sebagai kode kelas ordinal.\n")
    A("## Keterbatasan lintas-paket\n"
      "- Unit validasi kecil (5–12 lipatan/potongan/produk) → CI lebar; jangan menafsirkan selisih kecil antar metode.\n"
      "- Frekuensi sampling pork/NH3/staircase tidak terdokumentasi eksplisit; sumbu frekuensi dinyatakan dalam siklus/sampel (atau siklus/V).\n"
      "- Beberapa asumsi tidak dapat diverifikasi dari data: label vapor (P4), arti kode S (P2), struktur replikasi (P5).\n"
      "- Butir daftar-periksa yang belum terpenuhi: pytest, kesetaraan Python–Rust, GUI (lihat atas).\n")
    A("## Daftar berkas\n`01_calibration.png` … `08_pork.png` (figur), `Hasil_metrik.csv` (semua metrik + CI95 + catatan), `Data_bersih.zip` (8 berkas bersih), `Olah_dataset.py` (skrip).\n")
    open(os.path.join(out, "RINGKASAN.md"), "w", encoding="utf-8").write("\n".join(L))

# ======================================================================
# UTAMA
# ======================================================================
def write_outputs(out):
    pd.DataFrame(METRICS).to_csv(os.path.join(out, "Hasil_metrik.csv"), index=False, encoding="utf-8-sig")
    zp = os.path.join(out, "Data_bersih.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in CLEAN.items():
            z.writestr(name, df.to_csv(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=""); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = OrderedDict([("calibration", lambda: run_calibration(a.data, a.out, a.fast)), ("fruitveg", lambda: run_fruitveg(a.data, a.out)),
                        ("beef", lambda: run_beef(a.data, a.out)), ("explosives", lambda: run_explosives(a.data, a.out)),
                        ("vapor", lambda: run_vapor(a.data, a.out)), ("nh3h2", lambda: run_nh3h2(a.data, a.out)),
                        ("staircase", lambda: run_staircase(a.data, a.out)), ("pork", lambda: run_pork(a.data, a.out))])
    sel = [s for s in a.only.split(",") if s] or list(jobs)
    for k in sel: jobs[k]()
    write_outputs(a.out)
    if not a.only:
        write_summary(a.out)
    print("Selesai ->", a.out)


if __name__ == "__main__":
    main()
