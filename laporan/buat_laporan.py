#!/usr/bin/env python3
# Membangun laporan.tex dari Hasil_metrik.csv (angka tabel diambil otomatis -> tidak ada salin-tempel manual)
import pandas as pd, numpy as np, sys
M = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "Hasil_metrik.csv")


def g(paket, metode, metrik):
    x = M[(M.paket == paket) & M.metode.str.contains(metode, regex=False) & M.metrik.str.contains(metrik, regex=False)]
    if len(x) == 0: raise KeyError((paket, metode, metrik))
    return x.iloc[0]


def f(x, d=2): return f"{x:.{d}f}".replace(".", ",")
def ci(r, d=2): return f"{f(r.nilai, d)} [{f(r.ci95_bawah, d)}; {f(r.ci95_atas, d)}]"
def tex(s): return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


from native_figs import fig


T = []
A = T.append
A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx,booktabs,array,tabularx,amsmath,amssymb,float,enumitem,caption,xcolor,pgfplots}
\pgfplotsset{compat=1.16}
\usepgfplotslibrary{groupplots}
\usepackage[colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\renewcommand{\figurename}{Gambar}\renewcommand{\tablename}{Tabel}\renewcommand{\contentsname}{Daftar Isi}\renewcommand{\abstractname}{Abstrak}
\captionsetup{font=small,labelfont=bf}
\pgfplotsset{every axis/.append style={font=\scriptsize,tick label style={font=\tiny},label style={font=\scriptsize},title style={font=\scriptsize\bfseries},grid=major,grid style={gray!25},legend style={font=\tiny,draw=none,fill=white,fill opacity=0.8,text opacity=1}}}
\definecolor{c0}{HTML}{1f77b4}\definecolor{c1}{HTML}{d62728}\definecolor{c2}{HTML}{2ca02c}\definecolor{c3}{HTML}{ff7f0e}\definecolor{c4}{HTML}{9467bd}\definecolor{c5}{HTML}{8c564b}\definecolor{c6}{HTML}{17becf}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\newcommand{\ci}[3]{#1\,[#2;\,#3]}
\title{\textbf{Pengolahan Data Sensor Gas dan Hidung Elektronik:\\Delapan Paket Proyek (P1--P8)}\\[4pt]\large Analisis data awal, penyaringan, analisis frekuensi, validasi, dan ketidakpastian}
\author{Laporan teknis}
\date{30 November 2026}
\begin{document}\maketitle
""")

# ---------------- Abstrak ----------------
A(r"""\begin{abstract}
Laporan ini merangkum pengolahan delapan dataset sensor gas (e-nose, larik polimer, sensor MOS, dan NIR) menurut paket proyek P1--P8. Setiap paket diolah dengan alur yang sama: identifikasi gangguan data, perbandingan filter atau fitur alternatif, analisis frekuensi, validasi yang memisahkan unit eksperimen, dan pelaporan ketidakpastian (CI95 bootstrap). Hasilnya tidak seragam dan sebagian bersifat negatif. Pada bahan peledak (P3), akurasi 30 detik pertama berada di tingkat acak ($\approx 0{,}5$) setelah triplet augmentasi dipisahkan, padahal evaluasi acak yang bocor memberi 0,98. Pada campuran NH$_3$/H$_2$ (P7), RMSE turun dari sekitar 9 ppm (pemisahan acak per baris) menjadi 34--40 ppm saat kondisi campuran ditahan. Pada kalibrasi (P6), tidak ada bukti bahwa gas acuan ber-silhouette tertinggi memberi koreksi drift yang lebih baik. Hasil yang kuat hanya muncul pada deteksi pemalsuan daging (P2, akurasi 0,92 dengan fitur domain waktu) dan modulasi termal (P5, 0,94--1,00 dengan efek langit-langit). Fitur baru tersedia di Python dan Rust beserta uji \texttt{pytest} dan GUI, tetapi kode Rust belum dikompilasi dan uji kesetaraan Python--Rust belum dijalankan di lingkungan penulis; status lengkap ada di Bagian~\ref{sec:status}.
\end{abstract}
\tableofcontents\newpage
""")

# ---------------- 1 Pendahuluan ----------------
A(r"""\section{Pendahuluan dan data}
Delapan dataset dikerjakan sebagai paket proyek terpisah (Tabel~\ref{tab:data}). Tujuan umumnya adalah menunjukkan bahwa kesimpulan tentang sinyal sensor gas bertumpu pada (i) pembersihan gangguan yang terbukti, (ii) pilihan filter/fitur yang dibandingkan secara adil, dan (iii) skema validasi yang sesuai dengan struktur eksperimen.

\begin{table}[H]\centering\small\caption{Dataset, paket proyek, dan unit validasi yang dipakai.}\label{tab:data}
\begin{tabularx}{\textwidth}{@{}llXX@{}}\toprule
Paket & Dataset (berkas keluaran) & Isi & Unit validasi\\\midrule
P6 & Kalibrasi (01) & 419 rekaman 1\,Hz, 14 bahan, 2 batch (2021--22 vs Apr--Mei 2022) & batch (latih A $\to$ uji B)\\
P8 & Buah/sayur (03) & 10 produk, 3 sensor MOS + NIR 6 kanal, cuplikan tak seragam & satu buah/sayur individual\\
P1 & Daging sapi (02) & 12 potongan $\times$ 2220 menit, 11 sensor MQ, TVC & potongan (leave-one-cut-out)\\
P3 & Bahan peledak (04) & 420 sampel $\times$ 6 sensor $\times$ 300\,s, biner & triplet augmentasi\\
P4 & Larik polimer (05) & 3800 titik (31,7 jam) $\times$ 56 sensor & segmen (leave-one-out), label turunan\\
P7 & NH$_3$/H$_2$ (06) & 52\,535 sampel, 10 fitur, 35 kondisi & kondisi campuran\\
P5 & Modulasi termal (07) & 99 sampel $\times$ 30 sensor $\times$ 15 tegangan, 11 kelas & blok kontigu per kelas\\
P2 & Pemalsuan daging (08) & 420 sampel $\times$ 60 titik $\times$ 8 gas (ADC 10-bit) & blok urutan akuisisi\\\bottomrule
\end{tabularx}\end{table}

\section{Metodologi umum}
\textbf{Pembersihan.} Gangguan diidentifikasi per dataset dengan statistik dan plot: nilai sentinel dan saturasi, dropout nol, lonjakan (filter Hampel: median $\pm\,k\cdot1{,}4826\cdot$MAD dalam jendela geser; untuk data bilangan bulat diberi lantai MAD agar kuantisasi tidak terdeteksi sebagai lonjakan), dan drift lambat.

\textbf{Filter dan fitur.} Filter yang dibandingkan: rerata bergerak, median, Savitzky--Golay (SG), dan Butterworth, masing-masing dalam bentuk kausal dan fase-nol. Kelambatan efektif diukur pada langkah logistik sintetis (selisih titik 50\%), bukan hanya dari rumus.

\textbf{Analisis frekuensi.} DFT dengan jendela Hann dan detrend linear untuk deret pendek, PSD Welch untuk deret panjang, dan STFT untuk rekaman berperiode (P4). Resolusi frekuensi dicantumkan pada judul panel.

\textbf{Validasi.} Pemisahan selalu menurut unit eksperimen (potongan, batch, triplet augmentasi, kondisi campuran, individu produk). Untuk beberapa paket skema acak/bocor ikut dihitung \emph{hanya sebagai pembanding} untuk memperlihatkan besar inflasi. CI95 adalah bootstrap persentil atas unit validasi; pada jumlah unit 3--12 interval ini kasar dan tidak boleh dibaca terlalu tepat. Semua angka dibangkitkan ulang oleh \texttt{Olah\_dataset.py} (seed 42).
""")

# ---------------- P1 ----------------
b = lambda name, m: g("P1", name, m)
A(r"""\section{P1 --- Penyaringan pembusukan daging sapi}
\textbf{Data awal.} Dua belas potongan, masing-masing 2220 menit pada 1 sampel/menit dengan 11 sensor MQ, TVC kontinu, dan label empat kelas. Batas kelas jatuh pada menit 301, 541, 901 untuk potongan pertama; potongan 2--11 memakai batas 301/661/901 dan potongan 12 memakai 241/541/901. Sepuluh dari dua belas potongan memiliki kurva TVC yang identik, sehingga TVC adalah label referensi bersama dan bukan pengukuran per potongan. Drift relatif sepanjang rekaman bernilai median """ + f(g("P1", "Rumus", "") .nilai if False else M[(M.paket=="P1")&M.metrik.str.contains("drift relatif sepanjang")].nilai.iloc[0], 2) + r""" dan derau relatif median """ + f(M[(M.paket=="P1")&M.metrik.str.contains("derau relatif")].nilai.iloc[0], 3) + r""" (Gambar~\ref{fig:beef}a,b). Filter Hampel menandai """ + f(M[(M.paket=="P1")&M.metrik.str.contains("spike per 1000")].nilai.iloc[0]/10, 0) + r"""\% titik; angka tinggi ini mencerminkan MAD yang sangat kecil akibat resolusi 0,01 dan bukan lonjakan besar, sehingga kuantitas ini perlu dibaca hati-hati.

\textbf{Metode.} Sembilan konfigurasi filter dibandingkan (Tabel~\ref{tab:beef}). Fitur 11 sensor ditambah log rasio terhadap baseline 30 menit awal masuk ke ExtraTrees untuk memprediksi TVC, lalu hasilnya dibuat monoton (regresi isotonik). Waktu transisi terdeteksi saat TVC prediksi melewati ambang tengah antar-kelas (dari potongan latih). Validasi leave-one-cut-out.
""")
rows = [("Mentah", "Mentah"), ("MA-15 kausal", "MA-15 kausal"), ("Butterworth-3 kausal", "Butterworth-3 kausal"), ("Median-15", "Median-15"),
        ("SG-61/2", "SG-61/2"), ("Butterworth-3 fase-nol", "Butterworth-3 fase-nol"), ("Rantai: Hampel+SG-41/2", "Rantai: Hampel+SG-41/2")]
A(r"\begin{table}[H]\centering\small\caption{P1: filter, kelambatan, penekanan derau, dan galat waktu transisi (leave-one-cut-out, 12 potongan).}\label{tab:beef}"
  r"\begin{tabular}{@{}lrrrr@{}}\toprule Filter & Kelambatan (mnt) & Gain derau & MAE transisi (mnt) [CI95] & Bias (mnt)\\\midrule "
  "\n")
for nm, key in rows:
    mae = b(key, "MAE selisih"); lag = b(key, "kelambatan"); ng = b(key, "gain derau"); bi = b(key, "bias")
    A(f"{tex(nm)} & {f(lag.nilai,0)} & {f(ng.nilai,2)} & {f(mae.nilai,0)} [{f(mae.ci95_bawah,0)}; {f(mae.ci95_atas,0)}] & {f(bi.nilai,0)}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Filter kausal menggeser transisi (rerata bergerak 7 menit, Butterworth kausal 17 menit), sedangkan filter fase-nol praktis tidak menggeser (0--1 menit) sambil menekan gain derau dari 1,02 menjadi 0,18--0,31. Rantai Hampel + SG-41/2 dipilih karena tidak menggeser transisi dan menekan derau. Galat waktu transisi terhadap label TVC tetap sekitar 180 menit untuk semua filter dan CI saling tumpang-tindih sepenuhnya, jadi \emph{tidak ada filter yang terbukti menurunkan galat}. Galat itu didominasi pemetaan sinyal$\to$TVC antar-potongan: sensor menjenuh setelah sekitar menit 900 sementara TVC masih naik, sehingga batas kelas 3$\to$4 paling sulit (Gambar~\ref{fig:beef}a, sinyal mendatar setelah menit 900). Pilihan filter di sini dibenarkan oleh respons frekuensi dan kelambatan (Gambar~\ref{fig:beef}c), bukan oleh akurasi.
""")
A(fig("02_beef.png", "P1. (a) sinyal MQ135 dan spike; (b) spektrum Welch mentah vs tersaring; (c) respons frekuensi kernel; (d) TVC terprediksi di sekitar batas kelas (potongan ditahan); (e) MAE transisi dengan CI95; (f) galat per potongan dan batas.", "fig:beef"))

# ---------------- P2 ----------------
p = lambda fam, mdl: g("P2", f"{fam} + {mdl}", "akurasi 7 kelas")
A(r"""\section{P2 --- Deteksi pemalsuan daging pada data terkuantisasi}
\textbf{Data awal.} 420 berkas (7 kelas $\times$ 60), tiap berkas 60 sampel dari 8 sensor gas, suhu, dan kelembapan. Seluruh nilai gas bilangan bulat dengan resolusi 1\,LSB (136--356 level unik per kanal), tidak ada saturasi pada 1023, lonjakan """ + f(g("P2","Hampel","spike").nilai,1) + r""" per 1000 titik, dan lompatan kelembapan $>$10\,\%RH hanya 0,04\%. Dokumen menyebut sembilan sensor tetapi hanya delapan yang tercantum; delapan dipakai. Interval sampling tidak terdokumentasi, sehingga frekuensi dinyatakan dalam siklus/sampel. Arti kode S000--S100 ambigu di dokumen dan dipakai sebagai kode kelas ordinal.

\textbf{Metode.} Tiga famili fitur: domain waktu (rerata, SD, min, maks, rentang, kemiringan, skewness, kurtosis), deskriptor Fourier (6 bin pertama ternormalisasi, centroid, entropi spektral; Hann + detrend), dan fitur integral (luas terhadap baseline, luas simpangan, fraksi integral kumulatif). Klasifikasi tujuh kelas dengan regresi logistik dan ExtraTrees; validasi GroupKFold-5 menurut blok urutan akuisisi (berkas 1--12, 13--24, \dots) agar sampel yang berdekatan dalam waktu tidak terbagi antara latih dan uji. Kuantisasi diuji dengan mengkuantisasi ulang sinyal ke langkah $q$ LSB tanpa/dengan dither sintetis TPDF.
""")
A(r"\begin{table}[H]\centering\small\caption{P2: akurasi tujuh kelas (GroupKFold-5, blok waktu; acak = 0,14).}\label{tab:pork}\begin{tabular}{@{}lcc@{}}\toprule Famili fitur & Regresi logistik [CI95] & ExtraTrees [CI95]\\\midrule "
  "\n")
for fam in ["Domain waktu", "Deskriptor Fourier", "Fitur integral", "Semua fitur"]:
    A(f"{fam} & {ci(p(fam,'LogReg'))} & {ci(p(fam,'ExtraTrees'))}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
d = lambda q, dn: g("P2", f"kuantisasi q={q} LSB, {dn}", "akurasi").nilai
fq = lambda fam, dn: g("P2", f"{fam}, q=16 LSB, {dn}", "akurasi").nilai
A(r"""\textbf{Hasil dan pembahasan.} Fitur domain waktu jauh paling informatif (ExtraTrees """ + f(p("Domain waktu","ExtraTrees").nilai) + r"""); deskriptor Fourier ($0{,}58$) dan fitur integral ($0{,}68$) lebih lemah, dan menggabungkan semuanya tidak menambah apa pun. Hal ini masuk akal: pada deret hanya 60 titik, resolusi frekuensi 1/60 siklus/sampel kasar dan informasi pembeda tampaknya berada pada tingkat dan sebaran sinyal, bukan pada struktur spektralnya. Kuantisasi kasar menurunkan akurasi secara bertahap, dari """ + f(d(1,"tanpa dither")) + r""" ($q=1$) menjadi """ + f(d(64,"tanpa dither")) + r""" ($q=64$). Dither TPDF \emph{tidak} memberi perbaikan konsisten: perbedaan terhadap tanpa-dither pada tiap $q$ berada di dalam CI. Pada $q=16$ dither bahkan menurunkan akurasi deskriptor Fourier (""" + f(fq("Deskriptor Fourier","tanpa dither")) + r""" $\to$ """ + f(fq("Deskriptor Fourier","dither TPDF")) + r"""), karena derau tambahan merusak magnitudo bin berenergi kecil, sedangkan fitur domain waktu tidak terganggu (""" + f(fq("Domain waktu","tanpa dither")) + r""" vs """ + f(fq("Domain waktu","dither TPDF")) + r"""). Dengan lima lipatan, CI-nya kasar.
""")
A(fig("08_pork.png", "P2. (a) satu sampel per kelas; (b) histogram nilai dan lompatan RH; (c) spektrum daya rata-rata per kelas; (d) akurasi per famili fitur; (e) kuantisasi kasar $\\pm$ dither; (f) matriks konfusi model terbaik.", "fig:pork"))

# ---------------- P3 ----------------
c3 = lambda T, k: g("P3", k, f"jendela {T} s")
A(r"""\section{P3 --- Keputusan cepat bahan peledak}
\textbf{Data awal.} Tensor $420\times7\times300$ dibaca langsung dari berkas HDF5 (\texttt{h5py} tidak tersedia; dataset float64 kontigu tak terkompresi), kanal 0 (suhu) dibuang. Sebanyak 74\% sampel bernilai nol pada $t=0$ (artefak awal akuisisi) dan 1,7\% titik berikutnya nol (dropout); keduanya diinterpolasi, lalu Hampel dengan lantai 2\,LSB. \textbf{Temuan kunci:} label berjalan dalam kelipatan tiga dan jarak L1 rata-rata dalam triplet (1,0) jauh lebih kecil dari antar-triplet (8,0). Data ``\emph{augmented}'' ini dengan demikian adalah 140 sampel asli yang digandakan tiga kali, sehingga triplet harus berada seluruhnya di latih atau seluruhnya di uji.

\textbf{Metode.} Kompensasi dinamik orde satu $\hat{x}(t)=y(t)+\tau\,\dot{y}(t)$ dengan turunan dari SG (jendela 7, orde 2) untuk menahan penguatan derau; $\tau\in\{0,2,5,10,20,40\}$\,s dipilih \emph{hanya} dari data latih lewat CV dalam. Fitur per sensor dari jendela $[0,T)$: maksimum, rerata, rerata ekor, kemiringan, luas. Validasi: StratifiedGroupKFold $5\times4$ dengan grup = triplet.
""")
A(r"\begin{table}[H]\centering\small\caption{P3: akurasi biner menurut lama pengamatan (regresi logistik; kelas mayoritas = 0,58).}\label{tab:expl}\begin{tabular}{@{}rcc@{}}\toprule $T$ (s) & Tanpa kompensasi [CI95] & Kompensasi orde-1 [CI95]\\\midrule "
  "\n")
for T_ in [3, 10, 30, 60, 120, 300]:
    A(f"{T_} & {ci(c3(T_,'tanpa kompensasi'))} & {ci(c3(T_,'kompensasi orde-1'))}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Pada semua durasi, akurasi (0,48--0,55) berada di bawah kelas mayoritas, dan kompensasi tidak memberi perbaikan di luar CI; kurva akurasi terhadap lama pengamatan (Gambar~\ref{fig:expl}b) praktis datar. Bukti kebocoran sangat jelas: ExtraTrees tanpa pemisahan triplet mencapai """ + f(g("P3","TANPA pemisahan triplet + ExtraTrees","30 s").nilai) + r""" pada 30\,s, dan 1-NN pada gelombang penuh memberi """ + f(g("P3","CV acak","300 s").nilai) + r""" dengan CV acak tetapi """ + f(g("P3","CV dengan grup","300 s").nilai) + r""" saat triplet dipisah. Dengan fitur ringkas yang dicoba, tidak ditemukan sinyal yang digeneralisasi antar-sampel asli. Ini tidak membuktikan bahwa sinyal itu tidak ada: label biner mencampur bahan mentah dan campuran (sabun, pasta gigi) pada massa 0,1--2\,g, dan 140 sampel asli terlalu sedikit untuk model fleksibel. Kurva yang diminta dilaporkan apa adanya.
""")
A(fig("04_explosives.png", "P3. (a) respons sensor 2 per kelas; (b) PSD Welch; (c) kompensasi orde satu pada 60 detik awal; (d) akurasi vs lama pengamatan dengan CI95 dan garis ExtraTrees tanpa grup (bocor); (e) $\\tau$ terpilih CV-dalam.", "fig:expl"))

# ---------------- P4 ----------------
A(r"""\section{P4 --- Siklus paparan larik polimer}
\textbf{Data awal.} Matriks $3800\times56$ (8 larik $\times$ 7 sensor, 1 titik/30\,s = 31,7 jam), tanpa NaN dan tanpa nilai nonpositif; lonjakan 1,9 per 1000 titik pada log $R$. Beberapa sensor menunjukkan drift baseline besar dan derau tinggi (Gambar~\ref{fig:vapor}a).

\textbf{Segmentasi otomatis.} Turunan SG (jendela 9, orde 2) pada $\log R$ dinormalisasi per sensor dengan MAD, lalu median antar sensor menghasilkan skor $s(t)$. Filter-cocok pulsa 20 menit, $c(t)=s(t)-s(t+40)$, mendeteksi onset ($c>3$); kandidat lemah ($c>1{,}5$) diterima hanya bila jatuh pada grid siklus 80 titik dari onset kuat. Onset diraffinasi dengan korelasi silang terhadap templat dari 10 segmen terkuat (pergeseran $\pm5$ titik; rata-rata $|$pergeseran$|$ 1,4 titik). Terdeteksi \textbf{33 siklus} dengan selang 80,1 $\pm$ 2,2 titik (harapan 80) dalam lima blok berukuran 5, 9, 7, 9, 3.

\textbf{Keterbatasan label.} Dokumentasi menyebut 36 kondisi (4 analit $\times$ 9 konsentrasi), sedangkan hanya dua blok lengkap (9) yang terdeteksi, dan \textbf{tidak ada berkas label}. Label karena itu \emph{diturunkan dari asumsi}: satu blok = satu analit, konsentrasi naik dalam blok (tangga 0,5--20\% P/P$_0$ rata ke ujung atas). Asumsi hanya sebagian didukung: Spearman antara urutan dan amplitudo per blok adalah $-0{,}20$, $0{,}90$, $0{,}89$, $0{,}98$ (blok 5 terlalu pendek); blok 1 jelas melanggar. Klaster arah respons memberi silhouette tertinggi pada $k=3$ (""" + f(g("P4","KMeans k=3 pada","silhouette").nilai) + r"""), bukan 4, dengan ARI terhadap id blok """ + f(g("P4","KMeans k=3 vs","Rand").nilai) + r""". Klasifikasi id blok dengan leave-one-segment-out memberi """ + ci(g("P4","LogReg leave-one-segment-out","akurasi")) + r""", tetapi blok bercampur dengan waktu (analit, drift, dan sesi tidak terpisahkan), dan MAE log$_{10}$ konsentrasi """ + f(g("P4","Ridge[log","MAE").nilai) + r""" dihitung terhadap tangga asumsi. \textbf{Angka-angka ini indikatif, bukan akurasi sebenarnya}; model klasifikasi uap dan regresi konsentrasi yang sahih memerlukan urutan eksperimen asli dari penulis dataset.
""")
A(fig("05_vapor_snn.png", "P4. (a) rekaman 31,7 jam dan onset terdeteksi (warna = blok); (b) skor filter-cocok; (c) STFT; (d) respons tersegmen; (e) amplitudo vs urutan dalam blok.", "fig:vapor"))

# ---------------- P5 ----------------
s5 = lambda fam, mdl: g("P5", f"{fam} + {mdl}", "3 lipatan")
A(r"""\section{P5 --- Modulasi termal sebagai sinyal}
\textbf{Data awal.} 99 sampel $\times$ 30 sensor $\times$ 15 tegangan pemanas (2,6--5,4\,V, langkah 0,2\,V), 11 kelas $\times$ 9 sampel; tidak ada NaN atau sensor mati, pencilan robust 6,8 per 1000 nilai, dan 0,23\% nilai tepat nol (kemungkinan terpotong).

\textbf{Metode.} Tiga representasi dibandingkan: fitur mentah (450), turunan sepanjang sumbu tegangan (beda hingga dan SG-5/2), dan magnitudo DFT sepanjang sumbu tegangan (8 bin; 15 titik, Hann, detrend; resolusi 0,33 siklus/V). Validasi memakai tiga lipatan blok kontigu per kelas (sampel 1--3, 4--6, 7--9 dalam tiap kelas) agar replikasi berurutan tidak terbagi; CV acak berstrata hanya pembanding.
""")
A(r"\begin{table}[H]\centering\small\caption{P5: akurasi 11 kelas, 3 lipatan blok kontigu.}\label{tab:stair}\begin{tabular}{@{}lccc@{}}\toprule Fitur & LDA (shrinkage) & SVM linear & kNN-3\\\midrule "
  "\n")
for fam in ["Mentah (450)", "Turunan beda-hingga (420)", "Turunan SG-5/2 (450)", "DFT sumbu tegangan, 8 bin (240)"]:
    A(f"{tex(fam)} & {f(s5(fam,'LDA(shrinkage)').nilai)} & {f(s5(fam,'SVM-linear').nilai)} & {f(s5(fam,'kNN-3').nilai)}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Semua representasi mencapai 0,94--1,00 dengan LDA atau SVM (kNN-3 pada fitur mentah 0,83). Karena hasilnya menempel di langit-langit dan hanya ada tiga lipatan (CI ke 1,00 pada banyak sel), \emph{perbedaan antar jenis fitur tidak dapat disimpulkan}. Satu pengamatan yang tegas: fitur turunan dan DFT lebih stabil bagi kNN (0,96--0,98 vs 0,83) karena menghilangkan offset per sampel. Struktur replikasi (apakah sembilan sampel per kelas berasal dari satu unit fisik) tidak terdokumentasi; jika berasal dari satu unit, akurasi ini terlalu optimistis untuk generalisasi ke unit baru.
""")
A(fig("07_staircase.png", "P5. (a) respons vs tegangan; (b) peta panas rata-rata kelas; (c) spektrum DFT sepanjang sumbu tegangan; (d) akurasi per fitur dan model; (e) matriks konfusi terbaik.", "fig:stair"))

# ---------------- P6 ----------------
c6 = lambda mo, lv, name: g("P6", f"{mo} | acuan silhouette {lv}", "akurasi")
A(r"""\section{P6 --- Kompensasi drift (kalibrasi)}
\textbf{Data awal.} Dari 419 rekaman dibaca seluruhnya (1451--1468 baris, 1\,Hz); 39 kanal sensor dianalisis (kolom 5--11 adalah lingkungan/aux). Gangguan yang terbukti: \textbf{107\,418 titik sentinel} (nilai $<-1000$, mis.\ $-2371{,}063$), \textbf{391\,342 titik saturasi} pada satu kanal yang menumpuk di batas ADC (73\% berkas memiliki saturasi $\ge$20\% jendela injeksi; kanal dibuang), dan lonjakan 5,5 per 1000 titik setelah pembersihan. Sentinel dan saturasi dibuang lalu diinterpolasi, kemudian Hampel; hasil: 38 kanal dipakai.

\textbf{Metode.} Fitur per rekaman adalah respons tunak (rerata 40 detik terakhir fase injeksi dikurangi median baseline 120--180\,s). Arah vektor respons (z-skor dari batch A, dinormalkan L2) menghilangkan skala konsentrasi. Silhouette per bahan dihitung di batch A saja. Bahan dengan silhouette tertinggi (zhengdingan, """ + f(g("P6","silhouette bahan zhengdingan","silhouette").nilai) + r""") dan terendah (jiaquan, """ + f(g("P6","silhouette bahan jiaquan","silhouette").nilai) + r""") dipakai sebagai acuan; koreksi dipelajari hanya dari rekaman acuan di batch B. LDA dilatih di batch A dan diuji di batch B pada 13 bahan non-acuan, sehingga acuan tidak bocor ke evaluasi dan batch terpisah penuh. Empat metode koreksi dibandingkan dengan tanpa-koreksi dan normalisasi per batch tanpa acuan.
""")
A(r"\begin{table}[H]\centering\small\caption{P6: akurasi bahan non-acuan (latih A $\to$ uji B), CI95 bootstrap antar sel bahan$\times$ppm.}\label{tab:cal}\begin{tabular}{@{}lcc@{}}\toprule Metode & Acuan silhouette tertinggi & Acuan silhouette terendah\\\midrule "
  "\n")
for mo in ["tanpa koreksi", "z-skor per batch (tanpa acuan)", "rasio acuan (gain per sensor)", "standardisasi acuan (rerata+SD)", "regresi acuan (gain+offset)"]:
    A(f"{tex(mo)} & {ci(c6(mo,'tinggi',''))} & {ci(c6(mo,'rendah',''))}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Tanpa koreksi akurasi hanya """ + f(c6("tanpa koreksi","tinggi","").nilai) + r""", padahal CV acak dalam-batch memberi """ + f(g("P6","dalam-batch A","akurasi").nilai) + r""" --- selisih ini adalah besarnya drift, dan angka dalam-batch bocor karena ulangan berurutan. Koreksi berbasis satu gas acuan memperbaiki sebagian (standardisasi acuan 0,39--0,51; rasio gain 0,31--0,34), tetapi \emph{tidak ada bukti bahwa silhouette tinggi menghasilkan acuan lebih baik}: pada metode standardisasi, acuan tertinggi memberi 0,51 dan terendah 0,39 (CI tumpang-tindih), sedangkan pada rasio gain urutannya terbalik (0,31 vs 0,34). Sapuan seluruh 14 bahan sebagai acuan memberi korelasi Spearman antara silhouette dan akurasi koreksi """ + f(g("P6","sapuan 14 acuan: rasio","Spearman").nilai) + r""" (rasio) dan """ + f(g("P6","sapuan 14 acuan: standardisasi","Spearman").nilai) + r""" (standardisasi), yakni tidak berbeda dari nol dengan hanya 14 titik. Normalisasi per batch tanpa acuan (0,54--0,58) setara atau lebih baik daripada semua koreksi berbasis acuan, dan regresi gain+offset dari tiga titik konsentrasi gagal (overfit). Keterbatasan: satu pasang batch, satu tipe model, dan fitur arah-respons tunggal; kesimpulan tentang silhouette berlaku untuk konfigurasi ini.
""")
A(fig("01_calibration.png", "P6. (a) satu rekaman mentah vs bersih; (b) PSD Welch; (c) saturasi per kanal; (d) silhouette per bahan (hijau tertinggi, merah terendah); (e) PCA sebelum koreksi; (f) PCA setelah koreksi rasio; (g) akurasi per metode dan acuan.", "fig:cal"))

# ---------------- P7 ----------------
r7 = lambda reg, nz, dr, gas: g("P7", f"latih {reg}; uji noise={nz}, drift={dr}", f"RMSE {gas}")
cv7 = lambda reg, nz, dr: g("P7", f"latih {reg}; uji noise={nz}, drift={dr}", "cakupan")
A(r"""\section{P7 --- Regresi campuran gas NH$_3$/H$_2$}
\textbf{Data awal.} 52\,535 sampel dari 35 kondisi campuran $\times$ 1501 titik berurutan (lima set total 75, 150, 200, 300, 350\,ppm, tujuh perbandingan tiap set), 10 fitur respons ternormalisasi. Tidak ada NaN; 34 baris duplikat; fitur berekor berat (skewness median 1,9; maksimum 225) sehingga dipakai $\log$. Drift relatif dalam satu kondisi bernilai median 1,3 (lereng $\times$ 1500 / rerata).

\textbf{Metode.} Dua keluaran (NH$_3$, H$_2$) dengan HistGradientBoosting (satu model per keluaran) dan pembanding Ridge. Validasi GroupKFold-7 menurut kondisi sehingga kondisi uji tidak pernah terlihat saat pelatihan. Ketidakpastian: konformal Mondrian 90\% (kuantil galat absolut per tersil nilai prediksi) dengan kalibrasi pada kondisi terpisah dari data latih. Ketahanan: derau relatif pada $\log$ fitur ($\sigma\in\{0{,}02;0{,}05\}$) dan drift linear dalam waktu per kondisi (amplitudo 0,05/0,10, tanda acak per sensor) diterapkan \emph{hanya pada data uji}; model dilatih bersih atau dengan augmentasi derau/drift.
""")
A(r"\begin{table}[H]\centering\small\caption{P7: RMSE (ppm) dan cakupan konformal nominal 90\% (GroupKFold-7 menurut kondisi).}\label{tab:nh3}\begin{tabular}{@{}llccc@{}}\toprule Uji & Latih & RMSE NH$_3$ [CI95] & RMSE H$_2$ [CI95] & Cakupan\\\midrule "
  "\n")
for nz, dr, lbl in [(0, 0, "bersih"), (0.05, 0, "derau 0,05"), (0, 0.1, "drift 0,10"), (0.05, 0.1, "derau 0,05 + drift 0,10")]:
    for reg in ["bersih", "augmentasi"]:
        A(f"{lbl if reg=='bersih' else ''} & {reg} & {ci(r7(reg,nz,dr,'NH3'),1)} & {ci(r7(reg,nz,dr,'H2'),1)} & {f(cv7(reg,nz,dr).nilai,2)}\\\\\n")
    A(r"\midrule" "\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Pada kondisi tak terlihat, RMSE bersih adalah """ + f(r7("bersih",0,0,"NH3").nilai,1) + r""" ppm (NH$_3$, $R^2=0{,}80$) dan """ + f(r7("bersih",0,0,"H2").nilai,1) + r""" ppm (H$_2$, $R^2=0{,}87$), lebih baik dari Ridge (""" + f(g("P7","Ridge","NH3").nilai,1) + r"""/""" + f(g("P7","Ridge","H2").nilai,1) + r""" ppm). Pemisahan acak per baris memberi """ + f(g("P7","TANPA pemisahan kondisi","NH3").nilai,1) + r"""/""" + f(g("P7","TANPA pemisahan kondisi","H2").nilai,1) + r""" ppm --- selisih empat kali lipat yang sepenuhnya adalah kebocoran temporal. Ketahanan buruk: derau 0,05 menaikkan RMSE NH$_3$ dari 40 ke 96 ppm dan drift 0,10 ke 113 ppm. Pelatihan dengan augmentasi mengurangi degradasi pada gangguan berat (derau+drift: 80/69 vs 98/109 ppm) dengan harga sedikit lebih buruk pada data bersih (50/41 vs 40/34 ppm). Interval konformal \emph{tidak} mencapai cakupan nominal 90\% bahkan pada data bersih (0,79; CI [0,67; 0,89]) karena kondisi uji berbeda distribusi dari kalibrasi, dan cakupan jatuh ke 0,39 pada derau+drift dengan lebar interval hampir tidak berubah (sekitar 100 ppm); dengan latih augmentasi cakupan 0,64, tetap di bawah nominal. Interval ini karenanya tidak boleh dipakai sebagai jaminan ketika sensor bergeser; ia hanya baik sebagai indikator kasar.
""")
A(fig("06_nh3h2.png", "P7. (a) sinyal satu kondisi; (b) PSD Welch; (c) NH$_3$ terprediksi vs sebenarnya (kondisi ditahan); (d) ketahanan terhadap derau dan drift; (e) cakupan dan lebar interval konformal; (f) pengaruh skema validasi.", "fig:nh3"))

# ---------------- P8 ----------------
f8 = lambda fam: g("P8", f"rata-rata 10 produk: {fam}", "akurasi seimbang")
A(r"""\section{P8 --- Fusi gas dan NIR dengan cuplikan tidak seragam}
\textbf{Data awal.} Empat puluh berkas CSV (10 produk $\times$ tiga gas MQ-4, MQ-135, TGS-2602 dan NIR AS7263 enam kanal). Sampling gas kira-kira per menit (median selang 69\,s) sedangkan NIR jauh lebih jarang (persentil-95 selang antar-sampel gas 95\,358\,s karena jeda antar-sesi), sehingga cuplikan multi-skala dan tidak seragam. Skema berkas tidak konsisten: berkas NIR mangga memakai kolom \texttt{level} bukan \texttt{label}, berkas NIR stroberi dan MQ-4 wortel tidak memiliki label (label stroberi diimputasi dari label gas terdekat pada unit yang sama), dan 19 nilai tidak valid ($\le0$) ditemukan.

\textbf{Metode.} Segmentasi sesi per unit (celah $>$6 jam memulai sesi baru), lalu tiap kanal gas diinterpolasi linear ke waktu baris NIR di dalam rentang gas (tanpa ekstrapolasi): 967 baris NIR tersedia, seluruhnya terfusi. Fitur: $\log(1+\cdot)$ dari tiga gas, enam kanal NIR, dan bentuk spektrum NIR (dikurangi rerata). Klasifikasi kematangan per produk dengan ExtraTrees; validasi leave-one-unit-out (satu buah/sayur individual ditahan), metrik akurasi seimbang. Interpolasi dibandingkan dengan nilai terdekat dalam 30 menit.
""")
A(r"\begin{table}[H]\centering\small\caption{P8: akurasi seimbang rata-rata 10 produk (CI95 bootstrap antar produk) dan interpolasi vs nilai terdekat.}\label{tab:fv}\begin{tabular}{@{}lc@{}}\toprule Konfigurasi & Akurasi seimbang\\\midrule "
  "\n")
for fam in ["MOS saja (3)", "NIR saja (6)", "Fusi MOS+NIR (9)", "Fusi + bentuk NIR (15)"]:
    A(f"{tex(fam)} & {ci(f8(fam))}\\\\\n")
A(f"Fusi 9 fitur, interpolasi linear & {ci(g('P8','interpolasi linear','akurasi seimbang'))}\\\\\n")
A(f"Fusi 9 fitur, nilai terdekat $\\le$30 mnt & {ci(g('P8','nilai terdekat','akurasi seimbang'))}\\\\\n")
A(r"\bottomrule\end{tabular}\end{table}" "\n")
A(r"""\textbf{Hasil dan pembahasan.} Fusi (0,74) unggul tipis atas MOS saja (0,69) dan NIR saja (0,60), tetapi CI antar-produk tumpang-tindih sehingga keunggulan itu belum meyakinkan. Variasi antar-produk besar dan menunjukkan bahwa modalitas terbaik bergantung pada produk: pisang dan mangga terbaik dengan MOS saja (0,91; 0,82), sedangkan jeruk jauh lebih baik dengan NIR saja (0,83 vs 0,50); fusi justru lebih rendah daripada modalitas terbaik pada pisang dan mangga. Menambahkan bentuk spektrum NIR (15 fitur) tidak membantu. Interpolasi linear dan nilai terdekat setara (0,74 vs 0,74), jadi pada skala ini pilihan interpolasi bukan faktor penentu. Dengan hanya 10 individu per produk dan kelas yang tidak seimbang, angka per produk sangat berisik.
""")
A(fig("03_fruitveg.png", "P8. (a) cuplikan tak seragam satu unit; (b) cacah baris sebelum/sesudah fusi; (c) selang antar-sampel MQ-135; (d) akurasi seimbang per produk dan konfigurasi; (e) rata-rata 10 produk dengan CI95.", "fig:fv"))

# ---------------- Pembahasan ----------------
A(r"""\section{Analisis frekuensi lintas-paket}\label{sec:freq}
Tabel~\ref{tab:freq} merangkum alat spektral, jendela, dan resolusi yang dipakai. Resolusi frekuensi ditentukan oleh panjang jendela ($\Delta f = 1/(N\,\Delta t)$), dan jendela Hann dipilih karena menekan kebocoran spektral dari tren lambat dengan harga pelebaran lobus utama; pada semua analisis deret dikurangi tren linear lebih dulu agar komponen frekuensi nol tidak mendominasi.

\begin{table}[H]\centering\small\caption{Alat spektral, jendela, dan resolusi per paket.}\label{tab:freq}
\begin{tabularx}{\textwidth}{@{}lXlX@{}}\toprule Paket & Alat dan jendela & Resolusi $\Delta f$ & Interpretasi\\\midrule
P1 & Welch, Hann 512 titik, 1 sampel/menit & 0,0020 siklus/menit & PSD mentah mendatar (derau) di atas sekitar 0,03 siklus/menit, sedangkan sinyal bermakna lambat; SG-41/2 ($-3$\,dB di 0,026) dan Butterworth fase-nol ($-3$\,dB di 0,017) meredam derau tanpa menggeser transisi\\
P2 & DFT 60 titik, Hann, bin 1--6 & 0,0167 siklus/sampel & informasi pembeda ada pada tingkat/sebaran, bukan pada bentuk spektrum (Fourier 0,58 vs waktu 0,92)\\
P3 & Welch, Hann 128 s, 1\,Hz & 0,0078\,Hz & kompensasi $y+\tau\dot y$ menguatkan frekuensi tinggi dengan gain $\sqrt{1+(2\pi f\tau)^2}$ (6,4$\times$ di 0,1\,Hz untuk $\tau=10$\,s), sehingga turunan dihitung dengan SG agar derau tidak meledak\\
P4 & STFT, Hann 160 titik, 1 titik/30\,s & 2,1$\times10^{-4}$\,Hz & periode siklus protokol 80 titik (40 menit) $=4{,}2\times10^{-4}$\,Hz, hanya dua bin di atas resolusi, sehingga periodisitas terlihat tetapi pemisahan harmonik tidak\\
P5 & DFT 15 titik sepanjang sumbu tegangan, Hann & 0,33 siklus/V (Nyquist 2,5) & bin rendah mewakili bentuk lengkung respons--tegangan; resolusi kasar karena hanya 15 titik\\
P6 & Welch, Hann 512 s, 1\,Hz & 0,0020\,Hz & dipakai untuk memeriksa bahwa pembersihan sentinel/saturasi/spike tidak mengubah pita frekuensi sinyal\\
P7 & Welch, Hann 512 titik (satuan indeks) & 0,0020 siklus/indeks & interval sampling tidak terdokumentasi, sehingga frekuensi tidak diberi satuan fisik\\
P8 & tidak dipakai & --- & cuplikan tak seragam; DFT/Welch tidak sahih tanpa interpolasi, dan interpolasi diperlakukan sebagai langkah prapemrosesan\\\bottomrule
\end{tabularx}\end{table}
Keterbatasan: untuk P5 dan P2 jumlah titik kecil sehingga resolusi dan variansi estimasi spektral buruk, dan interpretasi fisik di atas bersifat penjelasan yang konsisten dengan data, bukan pembuktian mekanisme sensor.
""")
A(r"""\section{Pembahasan lintas-paket}
\textbf{Struktur eksperimen menentukan angka.} Di tiga paket skema validasi yang bocor memberi angka yang jauh lebih bagus daripada yang jujur: P3 (0,98 vs 0,52), P7 (9,9 vs 40,5 ppm), dan P6 (0,99 vs 0,26). Dalam ketiganya unit sebenarnya (triplet augmentasi, kondisi campuran, batch) harus ditahan. Bagi pembaca yang hanya mengambil satu pelajaran, inilah pelajarannya.

\textbf{Filter dan fitur sering tidak membedakan hasil.} Pada P1, P3, P5, dan P8, perbedaan antar filter atau antar famili fitur lebih kecil daripada CI. Filter paling bermanfaat bila dinilai dengan kriteria yang memang ia ubah (kelambatan, gain derau, respons frekuensi), seperti pada P1, bukan dengan akurasi hilir.

\textbf{Spektrum bernilai terbatas pada deret pendek.} Deskriptor Fourier pada deret 60 titik (P2) lebih lemah daripada fitur waktu, dan DFT sumbu tegangan (P5) setara dengan turunan. Resolusi frekuensi kasar dan jendela Hann menekan kebocoran tetapi tidak menambah informasi.

\textbf{Keterbatasan.}
\begin{itemize}[leftmargin=1.2em,itemsep=1pt]
\item Jumlah unit validasi kecil (3--12 lipatan/potongan/produk), sehingga CI lebar dan selisih kecil antar-metode tidak boleh ditafsirkan.
\item Interval sampling pork, NH$_3$/H$_2$, dan staircase tidak terdokumentasi; sumbu frekuensi dalam siklus/sampel atau siklus/V.
\item Asumsi yang tidak dapat diverifikasi: label vapor (P4), arti kode S (P2), struktur replikasi (P5), dan apakah TVC (P1) merupakan pengukuran per potongan.
\item P3 dan P6 menguji satu keluarga model dan fitur; hasil negatifnya berlaku untuk konfigurasi tersebut, bukan untuk semua metode.
\item Gangguan simulasi (derau, drift, dither) di P2 dan P7 bersifat sintetis dan bukan pengganti uji pada perangkat nyata.
\end{itemize}
""")

# ---------------- Kesimpulan ----------------
A(r"""\section{Kesimpulan}
Pengolahan delapan dataset menghasilkan satu hasil positif yang kuat dan beberapa hasil yang sengaja dilaporkan apa adanya. Deteksi pemalsuan daging (P2) dan klasifikasi modulasi termal (P5) berjalan baik; fusi gas+NIR (P8) memberi manfaat kecil yang bergantung pada produk; penyaringan daging (P1) dibenarkan oleh kelambatan dan derau, bukan oleh akurasi; regresi NH$_3$/H$_2$ (P7) memerlukan pemisahan kondisi dan rapuh terhadap drift; pada kalibrasi (P6), silhouette tinggi tidak terbukti memilih gas acuan yang lebih baik; dan pada bahan peledak (P3) tidak ada sinyal yang digeneralisasi setelah augmentasi dipisahkan. Untuk P4, tanpa berkas label segmentasi berhasil tetapi klasifikasi dan regresi tidak dapat divalidasi.

\section{Status komponen perangkat lunak dan daftar periksa}\label{sec:status}
Fitur baru pada komponen ``Perangkat lunak'' adalah empat fungsi yang diimplementasikan dua kali dengan algoritma skalar yang sama: filter Hampel, kompensasi dinamik orde satu, magnitudo DFT dengan detrend dan jendela Hann, dan integral trapesium. Python: \texttt{enose\_core.py}; Rust: \texttt{rust\_core/src/main.rs} (tanpa dependensi eksternal); uji: \texttt{tests/test\_enose\_core.py}; GUI: tab ``Fitur baru (Python/Rust)'' pada \texttt{GUI\_Olah\_dataset.py}, yang dapat memilih backend dan membandingkan keduanya.

\textbf{Apa yang sudah diverifikasi dan apa yang belum.} Delapan uji unit Python lulus (identitas, pemulihan langkah orde satu, DFT terhadap numpy, Hampel terhadap median filter scipy, dan sebagainya); dijalankan dengan pelari mini karena \texttt{pytest} tidak terpasang di lingkungan penulis, sehingga \texttt{pytest -q} sendiri belum pernah dijalankan. \textbf{Kode Rust belum pernah dikompilasi} (tidak ada \texttt{cargo} di lingkungan penulis), sehingga belum diketahui bebas galat kompilasi, dan \textbf{uji kesetaraan Python--Rust belum pernah dijalankan} (otomatis dilewati bila biner belum dibangun). GUI hanya lolos kompilasi sintaks dan uji fungsi pembantunya; jendelanya belum pernah dibuka. Komponen ``Perangkat lunak'' karenanya baru terpenuhi sebagian sampai langkah \texttt{cd rust\_core \&\& cargo build --release \&\& cd .. \&\& pytest -q} berhasil di mesin yang memiliki Rust.
\begin{table}[H]\centering\small\caption{Status daftar periksa sebelum penyerahan.}\label{tab:cek}\begin{tabularx}{\textwidth}{@{}Xl@{}}\toprule Butir & Status\\\midrule
\texttt{pytest} lulus termasuk uji kesetaraan Python--Rust & uji unit Python lulus (pelari mini); pytest dan kesetaraan belum dijalankan\\
Semua angka dapat dihasilkan ulang dengan satu perintah & ya (\texttt{Olah\_dataset.py}, seed 42)\\
Frekuensi cuplik, satuan, dan arti label dicek silang dengan dokumentasi & sebagian (lihat keterbatasan; ketidaksesuaian dicatat per paket)\\
Data tidak valid (saturasi, rekaman pendek) ditangani eksplisit dan dilaporkan jumlahnya & ya (tiap bagian; rekaman pendek: 0 berkas)\\
Skema validasi silang dijelaskan dan sesuai struktur data & ya\\
Fitur baru tersedia di Python \emph{dan} Rust, dapat dipakai lewat GUI & kode ada; Rust belum dikompilasi, GUI belum dijalankan\\\bottomrule\end{tabularx}\end{table}

\subsection*{Pemetaan ke rubrik}
\begin{table}[H]\centering\small\caption{Komponen rubrik dan letak buktinya dalam laporan.}\label{tab:rubrik}\begin{tabularx}{\textwidth}{@{}lrXl@{}}\toprule Komponen & Bobot & Bukti & Status\\\midrule
Analisis data awal & 15\% & subbagian ``Data awal'' tiap paket (jenis gangguan, statistik; PSD pada P1 di laporan, P3/P6/P7 pada gambar PNG pendamping) & kuat\\
Konvolusi \& filter & 20\% & P1 (sembilan filter, respons frekuensi, kelambatan, gain derau), P3 (kompensasi $\tau$), P8 (interpolasi vs terdekat) & kuat di P1; dampak ke fitur hilir tidak signifikan\\
Analisis frekuensi & 15\% & Bagian~\ref{sec:freq} (resolusi, jendela, interpretasi) & cukup; interpretasi fisik terbatas\\
Validasi & 20\% & lipatan menurut unit, CI95, pembanding bocor di P3, P6, P7 & kuat; CI kasar pada unit sedikit\\
Perangkat lunak & 20\% & Python, Rust, \texttt{pytest}, GUI (Bagian ini) & sebagian: Rust/pytest/GUI belum dijalankan\\
Laporan & 10\% & ringkas, angka dari \texttt{Hasil\_metrik.csv}, keterbatasan dibahas & baik\\\bottomrule\end{tabularx}\end{table}

\section*{Lampiran: reproduksi}
\texttt{python Olah\_dataset.py --data <folder Datasets> --out <keluaran>} membangkitkan semua gambar, \texttt{Hasil\_metrik.csv} (seluruh metrik, CI95, dan catatan), \texttt{Data\_bersih.zip}, dan \texttt{RINGKASAN.md}. Angka tabel pada laporan ini dibaca langsung dari \texttt{Hasil\_metrik.csv} oleh \texttt{buat\_laporan.py}. Uji perangkat lunak: \texttt{cd rust\_core \&\& cargo build --release \&\& cd .. \&\& pytest -q}. GUI: \texttt{python GUI\_Olah\_dataset.py}.
\end{document}
""")
open("laporan.tex", "w", encoding="utf-8").write("".join(T))
print("laporan.tex ditulis")
