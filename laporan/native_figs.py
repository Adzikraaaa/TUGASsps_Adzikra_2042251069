# Gambar laporan digambar langsung sebagai pgfplots (tanpa berkas gambar eksternal).
import os, glob, itertools, zipfile
import numpy as np, pandas as pd
from scipy import signal as sg, ndimage as ndi

DATA = os.environ.get("DATA_DIR", "/home/claude/raw/Datasets")
M = pd.read_csv("Hasil_metrik.csv")
COL = ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]


def row(paket, metode, metrik):
    x = M[(M.paket == paket) & M.metode.str.contains(metode, regex=False) & M.metrik.str.contains(metrik, regex=False)]
    return x.iloc[0]


def esc(s): return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
def co(x, y): return "".join(f"({a:.5g},{b:.5g})" for a, b in zip(x, y))


def hampel(x, w=11, k=4.0):
    med = ndi.median_filter(x, size=w, mode="nearest"); mad = ndi.median_filter(np.abs(x - med), size=w, mode="nearest") * 1.4826
    return np.where(np.abs(x - med) > k * np.maximum(mad, 1e-12), med, x)


def axis(body, title, xl="", yl="", extra="", w=r"\linewidth", h="5.2cm"):
    return (r"\begin{tikzpicture}\begin{axis}[width=" + w + ",height=" + h + ",title={" + title + "},xlabel={" + xl + "},ylabel={" + yl + "}," + extra + "]\n" + body + "\n\\end{axis}\\end{tikzpicture}")


def line(x, y, color="c0", leg=None, style="thick", mark="none"):
    s = f"\\addplot[{color},{style},mark={mark}] coordinates {{{co(x, y)}}};\n"
    if leg: s += f"\\addlegendentry{{{esc(leg)}}}\n"
    return s


def bars(cats, series, title, yl, ylim=None, w=r"\linewidth", h="5.6cm", rot=35, legpos="north east"):
    """series: list of (label, color, values, lo, hi)"""
    sym = ",".join(c.replace(",", ";") for c in cats)
    n = len(series); bw = min(7.0, 24.0 / max(n, 1) / max(len(cats) / 6, 1) + 2)
    ex = f"ybar,bar width={bw:.1f}pt,symbolic x coords={{{sym}}},xtick=data,x tick label style={{rotate={rot},anchor=east,font=\\tiny}},enlarge x limits=0.12,legend style={{at={{(0.5,-0.32)}},anchor=north,legend columns=-1}}"
    if ylim: ex += f",ymin={ylim[0]},ymax={ylim[1]}"
    body = ""
    for lab, c, v, lo, hi in series:
        pts = ""
        for cat, a, l, h_ in zip(cats, v, lo, hi):
            pts += f"({cat.replace(',', ';')},{a:.4g}) +- (0,{max(h_ - a, 0):.4g}) " if (l is not None and np.isfinite(l)) else f"({cat.replace(',', ';')},{a:.4g}) "
        # asimetris: pakai y explicit dengan += -=
        pts = ""
        for cat, a, l, h_ in zip(cats, v, lo, hi):
            ct = cat.replace(",", ";")
            pts += (f"({ct},{a:.4g}) += (0,{max(h_ - a, 0):.4g}) -= (0,{max(a - l, 0):.4g}) " if (l is not None and np.isfinite(l)) else f"({ct},{a:.4g}) ")
        body += f"\\addplot+[fill={c},draw={c}!60!black,error bars/.cd,y dir=both,y explicit,error bar style={{black,thin}}] coordinates {{{pts}}};\n"
        if len(series) > 1 or lab: body += f"\\addlegendentry{{{esc(lab)}}}\n"
    return axis(body, title, "", yl, ex, w, h)


# ---------------- panel pembangun per paket ----------------
def p1():
    xl = pd.ExcelFile(glob.glob(os.path.join(DATA, "Dataset for electronic nose from various beef cuts", "*.xlsx"))[0])
    sh = xl.sheet_names[1]; d = xl.parse(sh); t = d["Minute"].values.astype(float)
    x = d["MQ135"].values.astype(float); xc = sg.savgol_filter(hampel(x), 41, 2)
    tr = [int(t[i]) for i in np.where(np.diff(d["Label"].values) != 0)[0] + 1]
    lo, hi = float(np.min(x)), float(np.max(x))
    a = line(t[::12], x[::12], "gray!70", "mentah", "thin") + line(t[::12], xc[::12], "c0", "Hampel + SG-41/2", "thick")
    for q in tr: a += f"\\addplot[black,dashed,thin,forget plot] coordinates {{({q},{lo:.4g})({q},{hi:.4g})}};\n"
    pa = axis(a, f"(a) MQ135, potongan 2: batas kelas (putus-putus)", "menit", "resistansi (a.u.)", "legend pos=north east")
    f1, p1_ = sg.welch(x - x.mean(), fs=1.0, nperseg=512, window="hann", detrend="linear"); f2, p2_ = sg.welch(xc - xc.mean(), fs=1.0, nperseg=512, window="hann", detrend="linear")
    pb = axis(line(f1[1:], p1_[1:], "gray!70", "mentah", "thin") + line(f2[1:], p2_[1:], "c0", "tersaring"), "(b) PSD Welch (Hann 512)", "siklus/menit", "PSD", "xmode=log,ymode=log,legend pos=south west")
    w = np.linspace(1e-3, .25, 160); c = ""
    for nm, (b_, a_), sq, colr in [("MA-15", (np.ones(15) / 15, 1), 1, "c0"), ("SG-41/2", (sg.savgol_coeffs(41, 2), 1), 1, "c2"), ("SG-61/2", (sg.savgol_coeffs(61, 2), 1), 1, "c3"),
                                   ("Butterworth-3 fase-nol", sg.butter(3, 0.04), 2, "c1")]:
        _, h = sg.freqz(b_, a_, w * 2 * np.pi); mag = 20 * np.log10(np.maximum(np.abs(h) ** sq, 1e-3)); c += line(w, mag, colr, nm, "thick")
    pc = axis(c, "(c) Respons frekuensi filter", "siklus/menit", "dB", "ymin=-60,ymax=3,legend pos=south west")
    names = ["Mentah", "MA-15 kausal", "Butterworth-3 kausal", "Median-15", "SG-61/2", "Butterworth-3 fase-nol", "Rantai: Hampel+SG-41/2"]
    short = ["Mentah", "MA15-k", "BW3-k", "Med15", "SG61", "BW3-zp", "Rantai"]
    r = [row("P1", n, "MAE selisih") for n in names]
    pd_ = bars(short, [("MAE (mnt)", "c0", [x_.nilai for x_ in r], [x_.ci95_bawah for x_ in r], [x_.ci95_atas for x_ in r])], "(d) MAE waktu transisi (CI95, 12 potongan)", "menit", (0, 330))
    return [pa, pb, pc, pd_], "P1. (a) sinyal MQ135 mentah dan tersaring dengan batas kelas; (b) spektrum Welch; (c) respons frekuensi kernel/filter; (d) galat waktu transisi terhadap label TVC per filter, dengan CI95 bootstrap antar potongan."


def p2():
    fol = os.path.join(DATA, "The dataset for pork adulteration from electronic nose system", "Data_Pork_Adulteration")
    fl = sorted(glob.glob(os.path.join(fol, "S*_1.csv"))); a = ""
    for k, f in enumerate(fl[:7]):
        d = pd.read_csv(f, header=None); a += line(np.arange(60), d.iloc[:60, 4].values, COL[k], os.path.basename(f).split("_")[0], "thin")
    pa = axis(a, "(a) MQ135, satu sampel per kelas (tangga = 1 LSB)", "indeks sampel", "ADC", "legend columns=2,legend pos=north west")
    fams = ["Domain waktu", "Deskriptor Fourier", "Fitur integral", "Semua fitur"]
    ser = []
    for mdl, c in [("LogReg", "c0"), ("ExtraTrees", "c2")]:
        r = [row("P2", f"{f} + {mdl}", "akurasi 7 kelas") for f in fams]
        ser.append((mdl, c, [x.nilai for x in r], [x.ci95_bawah for x in r], [x.ci95_atas for x in r]))
    pb = bars(["Waktu", "Fourier", "Integral", "Semua"], ser, "(b) Akurasi 7 kelas (acak = 0,14)", "akurasi", (0, 1.05), legpos="south east", rot=0)
    qs = [1, 4, 8, 16, 32, 64]; c = ""
    for dn, colr in [("tanpa dither", "c1"), ("dither TPDF", "c2")]:
        r = [row("P2", f"kuantisasi q={q} LSB, {dn}", "akurasi") for q in qs]
        c += (f"\\addplot[{colr},thick,mark=*,error bars/.cd,y dir=both,y explicit] coordinates {{" + "".join(f"({i},{x.nilai:.4g}) += (0,{x.ci95_atas-x.nilai:.4g}) -= (0,{x.nilai-x.ci95_bawah:.4g})" for i, x in enumerate(r)) + f"}};\\addlegendentry{{{dn}}}\n")
    pc = axis(c, "(c) Kuantisasi kasar $\\pm$ dither TPDF", "langkah kuantisasi $q$ (LSB)", "akurasi", "xtick={0,1,2,3,4,5},xticklabels={1,4,8,16,32,64},ymin=0,ymax=1.05,legend pos=south west")
    return [pa, pb, pc], "P2. (a) satu sampel MQ135 per kelas; (b) akurasi tujuh kelas per famili fitur (GroupKFold blok waktu, CI95); (c) pengaruh kuantisasi kasar dengan dan tanpa dither sintetis (regresi logistik, semua fitur)."


def p3():
    fol = os.path.join(DATA, "Mixed explosives dataset", "mixed_explosives_dataset")
    raw = open(os.path.join(fol, "sensors_data_augmented.h5"), "rb").read()
    A = np.frombuffer(raw[-420 * 7 * 300 * 8:], dtype="<f8").reshape(420, 7, 300)[:, 1:7, :]
    y = (np.array(open(os.path.join(fol, "binary_labels_augmented.txt")).read().split()) == "Explosives")
    tt = np.arange(0, 300, 5); a = ""
    for lab, colr, nm in [(True, "c1", "peledak"), (False, "c0", "bukan peledak")]:
        a += line(tt, A[y == lab][:, 1, :].mean(0)[::5], colr, nm)
    a += "\\addplot[black,dashed,thin,forget plot] coordinates {(30,0)(30,12)};\n"
    pa = axis(a, "(a) Respons sensor 2, rata-rata kelas (30 s putus-putus)", "detik", "respons", "legend pos=north east")
    Ts = [3, 5, 8, 10, 15, 20, 25, 30, 45, 60, 90, 120, 180, 300]; c = ""
    for k, colr, nm in [("tanpa kompensasi", "c0", "tanpa kompensasi"), ("kompensasi orde-1", "c1", "kompensasi orde-1")]:
        r = [row("P3", k, f"jendela {T} s") for T in Ts]
        c += (f"\\addplot[{colr},thick,mark=*,mark size=1.3pt,error bars/.cd,y dir=both,y explicit] coordinates {{" + "".join(f"({T},{x.nilai:.4g}) += (0,{x.ci95_atas-x.nilai:.4g}) -= (0,{x.nilai-x.ci95_bawah:.4g})" for T, x in zip(Ts, r)) + f"}};\\addlegendentry{{{nm}}}\n")
    c += "\\addplot[gray,dotted,thick] coordinates {(3,0.58)(300,0.58)};\\addlegendentry{mayoritas 0,58}\n"
    lk = row("P3", "TANPA pemisahan triplet + ExtraTrees", "30 s").nilai
    c += f"\\addplot[c3,dashed,thick] coordinates {{(3,{lk:.4g})(300,{lk:.4g})}};\\addlegendentry{{ExtraTrees tanpa grup (bocor)}}\n"
    pb = axis(c, "(b) Akurasi vs lama pengamatan (grup = triplet)", "$T$ (detik)", "akurasi", "xmode=log,ymin=0.4,ymax=0.82,legend pos=north east")
    return [pa, pb], "P3. (a) respons rata-rata sensor 2 per kelas; (b) akurasi biner menurut lama pengamatan dengan dan tanpa kompensasi dinamik orde satu (CV $5\\times4$ dengan grup triplet, CI95) dibandingkan dengan evaluasi bocor tanpa pemisahan triplet."


def p4():
    V = np.load("vapor_raw.npy"); X = np.log(V); X = X - np.median(X[:300], axis=0)
    S = pd.read_csv("vapor_segmen_bersih.csv"); h = np.arange(len(V)) * 30 / 3600
    a = ""
    for j, colr in zip([0, 27, 41], ["c0", "c1", "c2"]): a += line(h[::8], X[::8, j], colr, f"sensor {j+1}", "thin")
    ymax = float(np.percentile(X[:, [0, 27, 41]], 99.5)) + .05
    a += "\\addplot[black!60,ycomb,thin,forget plot] coordinates {" + co(S.onset_idx.values * 30 / 3600, np.full(len(S), ymax)) + "};\n"
    pa = axis(a, "(a) Rekaman 31,7 jam dan 33 onset (garis hitam)", "jam", "$\\Delta\\log R$", "legend pos=south west,ymax=" + f"{ymax:.3g}")
    R = S[[c for c in S.columns if c.startswith("resp_s")]].values; amp = np.linalg.norm(R, axis=1); c = ""
    for b in sorted(S.blok.unique()):
        m = S.blok.values == b; c += line(S.urut_dalam_blok.values[m], amp[m], COL[int(b)], f"blok {int(b)+1} (n={m.sum()})", "thick", "*")
    pb = axis(c, "(b) Amplitudo respons vs urutan dalam blok", "urutan dalam blok", "$\\Vert$respons$\\Vert$", "ymode=log,legend pos=south east")
    return [pa, pb], "P4. (a) tiga sensor selama 31,7 jam dengan onset siklus paparan hasil segmentasi otomatis; (b) amplitudo respons terhadap urutan dalam blok (asumsi tangga konsentrasi naik; blok 1 melanggar asumsi)."


def p5():
    fol = os.path.join(DATA, "Staircase thermal modulation artificial OB dataset")
    X = pd.read_excel(os.path.join(fol, "data.xlsx"), header=None).values.astype(float).reshape(-1, 30, 15)
    y = pd.read_excel(os.path.join(fol, "label.xlsx"), header=None)[0].values; V = np.arange(2.6, 5.41, 0.2); a = ""
    for k, c in enumerate(np.unique(y)[:4]): a += line(V, X[y == c][:, 4, :].mean(0), COL[k], f"kelas {c}", "thick", "*")
    pa = axis(a, "(a) Sensor 5: respons vs tegangan pemanas", "tegangan (V)", "respons", "legend pos=north west")
    fams = ["Mentah (450)", "Turunan beda-hingga (420)", "Turunan SG-5/2 (450)", "DFT sumbu tegangan, 8 bin (240)"]; ser = []
    for mdl, c in [("LDA(shrinkage)", "c0"), ("SVM-linear", "c2"), ("kNN-3", "c3")]:
        r = [row("P5", f"{f} + {mdl}", "3 lipatan") for f in fams]
        ser.append((mdl, c, [x.nilai for x in r], [x.ci95_bawah for x in r], [x.ci95_atas for x in r]))
    pb = bars(["Mentah", "Turunan BH", "Turunan SG", "DFT"], ser, "(b) Akurasi 11 kelas (3 lipatan blok)", "akurasi", (0.5, 1.08), legpos="south east", rot=0)
    return [pa, pb], "P5. (a) rata-rata respons sensor 5 untuk empat kelas pertama sepanjang sumbu tegangan; (b) akurasi per jenis fitur dan model (tiga lipatan blok kontigu; CI95 kasar karena hanya tiga lipatan)."


def p6():
    ch = sorted({m.split("bahan ")[1].split(" (")[0] for m in M[M.paket == "P6"].metode if m.startswith("silhouette bahan")})
    v = [row("P6", f"silhouette bahan {c} (batch A)", "silhouette").nilai for c in ch]
    pa = bars(ch, [("silhouette", "c0", v, [None] * len(v), [None] * len(v))], "(a) Silhouette per bahan (batch A)", "silhouette", None, rot=60, h="5.4cm")
    modes = ["tanpa koreksi", "z-skor per batch (tanpa acuan)", "rasio acuan (gain per sensor)", "standardisasi acuan (rerata+SD)", "regresi acuan (gain+offset)"]; ser = []
    for lv, c in [("tinggi", "c2"), ("rendah", "c1")]:
        r = [row("P6", f"{mo} | acuan silhouette {lv}", "akurasi") for mo in modes]
        ser.append((f"acuan silhouette {lv}", c, [x.nilai for x in r], [x.ci95_bawah for x in r], [x.ci95_atas for x in r]))
    pb = bars(["tanpa", "z-skor", "rasio", "standar.", "regresi"], ser, "(b) Akurasi bahan non-acuan (latih A, uji B)", "akurasi", (0, 1), legpos="north east", rot=0)
    return [pa, pb], "P6. (a) silhouette per bahan di batch A (arah respons); (b) akurasi klasifikasi bahan non-acuan di batch B untuk tiap metode koreksi, dengan acuan silhouette tertinggi (zhengdingan) dan terendah (jiaquan); CI95 bootstrap antar sel bahan$\\times$ppm."


def p7():
    grid = [(0, 0), (0.02, 0), (0.05, 0), (0, 0.05), (0, 0.1), (0.05, 0.1)]
    lab = ["bersih", "n.02", "n.05", "d.05", "d.10", "n.05 d.10"]; ser = []
    for reg, c in [("bersih", "c0"), ("augmentasi", "c2")]:
        r = [row("P7", f"latih {reg}; uji noise={g_[0]}, drift={g_[1]}", "RMSE NH3") for g_ in grid]
        ser.append((f"latih {reg}", c, [x.nilai for x in r], [x.ci95_bawah for x in r], [x.ci95_atas for x in r]))
    pa = bars(lab, ser, "(a) RMSE NH$_3$ (ppm) di bawah derau (n) dan drift (d)", "ppm", (0, 170), legpos="north west", rot=30)
    c = ""
    for reg, colr in [("bersih", "c0"), ("augmentasi", "c2")]:
        r = [row("P7", f"konformal Mondrian 90%, latih {reg}; uji noise={g_[0]}, drift={g_[1]}", "cakupan") for g_ in grid]
        c += f"\\addplot[{colr},thick,mark=*] coordinates {{{co(range(6), [x.nilai for x in r])}}};\\addlegendentry{{latih {reg}}}\n"
    c += "\\addplot[black,dashed] coordinates {(0,0.9)(5,0.9)};\\addlegendentry{nominal 0,90}\n"
    pb = axis(c, "(b) Cakupan empiris interval konformal 90\\%", "skenario uji", "cakupan", "xtick={0,1,2,3,4,5},xticklabels={bersih,n.02,n.05,d.05,d.10,n.05 d.10},x tick label style={rotate=30,anchor=east},ymin=0,ymax=1,legend pos=south west")
    return [pa, pb], "P7. (a) RMSE NH$_3$ pada kondisi campuran yang tidak terlihat untuk data uji bersih dan terganggu (derau relatif n, drift d), dengan model dilatih bersih atau dengan augmentasi (CI95 antar lipatan); (b) cakupan empiris interval konformal Mondrian terhadap nominal 90\\%."


def p8():
    prods = sorted({m.split(":")[0] for m in M[M.paket == "P8"].metode if ": " in m and "+ ExtraTrees" in m and not m.startswith("rata")})
    fam = [("MOS saja (3)", "c0"), ("NIR saja (6)", "c1"), ("Fusi MOS+NIR (9)", "c2"), ("Fusi + bentuk NIR (15)", "c3")]; ser = []
    for f_, c in fam:
        ser.append((f_, c, [row("P8", f"{p}: {f_} + ExtraTrees", "akurasi seimbang").nilai for p in prods], [None] * len(prods), [None] * len(prods)))
    pa = bars(prods, ser, "(a) Akurasi seimbang per produk (leave-one-unit-out)", "akurasi seimbang", (0, 1.15), legpos="north east", rot=45, h="6cm")
    r = [row("P8", f"rata-rata 10 produk: {f_}", "akurasi seimbang") for f_, _ in fam]
    pb = bars(["MOS", "NIR", "Fusi", "Fusi+bentuk"], [("rata-rata", "c0", [x.nilai for x in r], [x.ci95_bawah for x in r], [x.ci95_atas for x in r])], "(b) Rata-rata 10 produk (CI95 antar produk)", "akurasi seimbang", (0, 1), rot=0)
    return [pa, pb], "P8. (a) akurasi seimbang kematangan per produk untuk gas MOS, NIR, dan fusinya; (b) rata-rata sepuluh produk dengan CI95 bootstrap antar produk (tumpang-tindih)."


BUILD = {"fig:beef": p1, "fig:pork": p2, "fig:expl": p3, "fig:vapor": p4, "fig:stair": p5, "fig:cal": p6, "fig:nh3": p7, "fig:fv": p8}


def fig(name, cap, label):
    panels, caption = BUILD[label]()
    s = "\\begin{figure}[H]\\centering\n"
    for i in range(0, len(panels), 2):
        grp = panels[i:i + 2]
        wd = "0.49" if len(grp) == 2 else "0.7"
        for k, p in enumerate(grp):
            s += f"\\begin{{minipage}}[t]{{{wd}\\textwidth}}\\centering {p.replace('width=\\linewidth', 'width=0.97\\linewidth')}\\end{{minipage}}" + ("\\hfill\n" if k == 0 and len(grp) == 2 else "\n")
        s += "\\par\\vspace{4pt}\n"
    s += "\\caption{" + caption + "}\\label{" + label + "}\\end{figure}\n"
    return s
