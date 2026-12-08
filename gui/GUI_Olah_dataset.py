#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI (Tkinter) untuk Olah_dataset.py  --  paket proyek P1..P8

Cara pakai (Olah_dataset.py harus berada di folder yang sama):
    python GUI_Olah_dataset.py

Fitur:
  * pilih folder 'Datasets' dan folder keluaran
  * centang paket P1..P8 yang ingin dijalankan (+ mode cepat untuk kalibrasi)
  * log progres langsung, tombol Batal-aman (menunggu paket yang sedang berjalan selesai)
  * tab Gambar (pratinjau PNG), tab Metrik (tabel Hasil_metrik.csv + filter paket + cari),
    tab Ringkasan (RINGKASAN.md)
  * tombol buka folder keluaran
Hanya memakai pustaka standar + paket yang sudah dipakai Olah_dataset.py (Pillow opsional untuk pratinjau lebih tajam).
"""
import contextlib, importlib.util, io, os, queue, subprocess, sys, threading, time, traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
PAKET = [("calibration", "P6 – Kompensasi drift (kalibrasi)", "01_calibration.png"),
         ("fruitveg", "P8 – Fusi gas + NIR (buah/sayur)", "03_fruitveg.png"),
         ("beef", "P1 – Pembusukan daging sapi", "02_beef.png"),
         ("explosives", "P3 – Bahan peledak", "04_explosives.png"),
         ("vapor", "P4 – Larik polimer (vapor)", "05_vapor_snn.png"),
         ("nh3h2", "P7 – Campuran NH3/H2", "06_nh3h2.png"),
         ("staircase", "P5 – Modulasi termal (staircase)", "07_staircase.png"),
         ("pork", "P2 – Pemalsuan daging (pork)", "08_pork.png")]


# ---------------------------------------------------------------- backend (tanpa Tk, bisa diuji) --------
def load_module(path=None):
    path = path or os.path.join(HERE, "..", "src", "Olah_dataset.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Olah_dataset.py tidak ditemukan di {HERE}")
    spec = importlib.util.spec_from_file_location("olah_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Writer(io.TextIOBase):
    def __init__(self, q): self.q = q
    def write(self, s):
        if s: self.q.put(("log", s))
        return len(s)


def run_pipeline(mod, data, out, selected, fast, q, stop_flag):
    """Menjalankan paket terpilih berurutan; mengirim ('log'|'done'|'error', ...) ke antrean q."""
    os.makedirs(out, exist_ok=True)
    mod.METRICS.clear(); mod.CLEAN.clear(); mod.NOTES.clear()
    jobs = {"calibration": lambda: mod.run_calibration(data, out, fast), "fruitveg": lambda: mod.run_fruitveg(data, out),
            "beef": lambda: mod.run_beef(data, out), "explosives": lambda: mod.run_explosives(data, out),
            "vapor": lambda: mod.run_vapor(data, out), "nh3h2": lambda: mod.run_nh3h2(data, out),
            "staircase": lambda: mod.run_staircase(data, out), "pork": lambda: mod.run_pork(data, out)}
    order = [k for k, _, _ in PAKET if k in selected]
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(_Writer(q)):
            for i, k in enumerate(order, 1):
                if stop_flag.is_set():
                    print("Dibatalkan oleh pengguna."); break
                q.put(("progress", (i - 1, len(order), k)))
                print(f">>> [{i}/{len(order)}] menjalankan {k} ...")
                jobs[k]()
            mod.write_outputs(out)
            if len(order) == len(PAKET) and not stop_flag.is_set():
                mod.write_summary(out)
            else:
                print("(RINGKASAN.md hanya dibuat bila ke-8 paket dijalankan.)")
        q.put(("progress", (len(order), len(order), "")))
        q.put(("done", f"Selesai dalam {time.time() - t0:.0f} detik. Keluaran: {out}"))
    except Exception:
        q.put(("error", traceback.format_exc()))


FITUR = {  # nama: (daftar parameter [(label, default)], keterangan)
    "hampel": ([("jendela w (ganjil)", "11"), ("ambang k", "4.0"), ("lantai MAD", "1e-6")], "Pembuang spike (Hampel)"),
    "first_order_comp": ([("tau (s)", "10"), ("dt (s)", "1")], "Kompensasi dinamik orde satu"),
    "dft_mag_hann": ([("jumlah bin", "8")], "|DFT| bin 1..N (detrend + Hann)"),
    "trapz": ([("dx", "1")], "Integral trapesium"),
}


def parse_series_text(text):
    """Ambil deret angka dari teks tempel / isi CSV (kolom numerik pertama tiap baris)."""
    vals = []
    for line in text.replace(";", ",").splitlines():
        for tok in line.replace("\t", ",").replace(" ", ",").split(","):
            tok = tok.strip()
            if not tok: continue
            try: vals.append(float(tok)); break
            except ValueError: continue
    return vals


def jalankan_fitur(func, series, params, backend):
    import enose_core as ec
    p = [float(v) for v in params]
    out = ec.run(func, series, *p, backend=backend)
    if func == "hampel" and backend == "rust": out = out[:len(series)]
    return out


# ---------------------------------------------------------------- GUI ------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Olah Dataset Sensor Gas – P1…P8")
        self.geometry("1180x760"); self.minsize(980, 640)
        self.q = queue.Queue(); self.stop_flag = threading.Event(); self.worker = None; self.mod = None
        self.data_var = tk.StringVar(); self.out_var = tk.StringVar(value=os.path.join(HERE, "keluaran"))
        self.fast_var = tk.BooleanVar(value=False)
        self.sel = {k: tk.BooleanVar(value=True) for k, _, _ in PAKET}
        self._img = None; self._rows_all = []
        self._build(); self.after(150, self._poll)
        try: self.mod = load_module()
        except Exception as e: self._log(f"PERINGATAN: {e}\n")

    # ---------- tata letak ----------
    def _build(self):
        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        for r, (lab, var, cmd) in enumerate([("Folder 'Datasets':", self.data_var, self._pick_data), ("Folder keluaran:", self.out_var, self._pick_out)]):
            ttk.Label(top, text=lab, width=17).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(top, textvariable=var).grid(row=r, column=1, sticky="we", padx=4)
            ttk.Button(top, text="Pilih…", command=cmd).grid(row=r, column=2)
        top.columnconfigure(1, weight=1)
        mid = ttk.Frame(self, padding=(8, 0)); mid.pack(fill="x")
        box = ttk.LabelFrame(mid, text="Paket yang dijalankan", padding=6); box.pack(side="left", fill="x", expand=True)
        for i, (k, lab, _) in enumerate(PAKET):
            ttk.Checkbutton(box, text=lab, variable=self.sel[k]).grid(row=i % 4, column=i // 4, sticky="w", padx=8, pady=1)
        side = ttk.Frame(mid); side.pack(side="left", padx=10)
        ttk.Button(side, text="Pilih semua", command=lambda: [v.set(True) for v in self.sel.values()]).pack(fill="x", pady=1)
        ttk.Button(side, text="Kosongkan", command=lambda: [v.set(False) for v in self.sel.values()]).pack(fill="x", pady=1)
        ttk.Checkbutton(side, text="Mode cepat kalibrasi\n(sub-sampel, untuk uji)", variable=self.fast_var).pack(anchor="w", pady=4)
        act = ttk.Frame(self, padding=8); act.pack(fill="x")
        self.btn_run = ttk.Button(act, text="▶ Jalankan", command=self._run); self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(act, text="■ Batal", command=self._stop, state="disabled"); self.btn_stop.pack(side="left", padx=6)
        ttk.Button(act, text="Buka folder keluaran", command=self._open_out).pack(side="left", padx=6)
        ttk.Button(act, text="Muat hasil yang ada", command=self._load_results).pack(side="left")
        self.pb = ttk.Progressbar(act, mode="determinate", length=260); self.pb.pack(side="right")
        self.status = tk.StringVar(value="Siap."); ttk.Label(act, textvariable=self.status).pack(side="right", padx=8)
        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        # log
        f = ttk.Frame(self.nb); self.nb.add(f, text="Log")
        self.txt = tk.Text(f, wrap="word", state="disabled", font=("Consolas", 9)); sb = ttk.Scrollbar(f, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set); self.txt.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        # gambar
        f = ttk.Frame(self.nb); self.nb.add(f, text="Gambar")
        bar = ttk.Frame(f); bar.pack(fill="x", pady=3)
        ttk.Label(bar, text="Gambar:").pack(side="left")
        self.img_var = tk.StringVar(); self.img_cb = ttk.Combobox(bar, textvariable=self.img_var, state="readonly", width=34, values=[])
        self.img_cb.pack(side="left", padx=4); self.img_cb.bind("<<ComboboxSelected>>", lambda e: self._show_img())
        ttk.Label(bar, text="Skala:").pack(side="left", padx=(12, 2))
        self.scale_var = tk.StringVar(value="1/2"); sc = ttk.Combobox(bar, textvariable=self.scale_var, state="readonly", width=5, values=["1/1", "1/2", "1/3", "1/4"])
        sc.pack(side="left"); sc.bind("<<ComboboxSelected>>", lambda e: self._show_img())
        self.cv = tk.Canvas(f, background="#f4f4f4"); hs = ttk.Scrollbar(f, orient="horizontal", command=self.cv.xview); vs = ttk.Scrollbar(f, orient="vertical", command=self.cv.yview)
        self.cv.configure(xscrollcommand=hs.set, yscrollcommand=vs.set); hs.pack(side="bottom", fill="x"); vs.pack(side="right", fill="y"); self.cv.pack(fill="both", expand=True)
        # metrik
        f = ttk.Frame(self.nb); self.nb.add(f, text="Metrik")
        bar = ttk.Frame(f); bar.pack(fill="x", pady=3)
        ttk.Label(bar, text="Paket:").pack(side="left")
        self.pk_var = tk.StringVar(value="Semua"); pk = ttk.Combobox(bar, textvariable=self.pk_var, state="readonly", width=8, values=["Semua"] + [f"P{i}" for i in range(1, 9)])
        pk.pack(side="left", padx=4); pk.bind("<<ComboboxSelected>>", lambda e: self._fill_table())
        ttk.Label(bar, text="Cari:").pack(side="left", padx=(12, 2))
        self.q_var = tk.StringVar(); self.q_var.trace_add("write", lambda *a: self._fill_table()); ttk.Entry(bar, textvariable=self.q_var, width=30).pack(side="left")
        self.cnt = tk.StringVar(); ttk.Label(bar, textvariable=self.cnt).pack(side="right")
        cols = ("paket", "komponen_rubrik", "metode", "metrik", "nilai", "ci95_bawah", "ci95_atas", "n")
        self.tree = ttk.Treeview(f, columns=cols, show="headings")
        for c, w in zip(cols, (50, 130, 260, 300, 70, 70, 70, 50)):
            self.tree.heading(c, text=c); self.tree.column(c, width=w, anchor="w")
        ys = ttk.Scrollbar(f, command=self.tree.yview); self.tree.configure(yscrollcommand=ys.set); self.tree.pack(side="left", fill="both", expand=True); ys.pack(side="right", fill="y")
        # fitur baru (Python/Rust)
        f = ttk.Frame(self.nb, padding=6); self.nb.add(f, text="Fitur baru (Python/Rust)")
        top2 = ttk.Frame(f); top2.pack(fill="x")
        ttk.Label(top2, text="Fungsi:").grid(row=0, column=0, sticky="w")
        self.fn_var = tk.StringVar(value="hampel"); fc = ttk.Combobox(top2, textvariable=self.fn_var, state="readonly", values=list(FITUR), width=18)
        fc.grid(row=0, column=1, padx=4); fc.bind("<<ComboboxSelected>>", lambda e: self._fn_changed())
        self.fn_desc = tk.StringVar(); ttk.Label(top2, textvariable=self.fn_desc).grid(row=0, column=2, padx=8, sticky="w")
        self.par_vars = [tk.StringVar() for _ in range(3)]; self.par_lbl = [tk.StringVar() for _ in range(3)]; self.par_ent = []
        for i in range(3):
            ttk.Label(top2, textvariable=self.par_lbl[i]).grid(row=1, column=2 * i, sticky="e", pady=3)
            e = ttk.Entry(top2, textvariable=self.par_vars[i], width=10); e.grid(row=1, column=2 * i + 1, sticky="w", padx=4); self.par_ent.append(e)
        self.be_var = tk.StringVar(value="python")
        bb = ttk.Frame(top2); bb.grid(row=2, column=0, columnspan=6, sticky="w", pady=2)
        ttk.Label(bb, text="Backend:").pack(side="left")
        ttk.Radiobutton(bb, text="Python", variable=self.be_var, value="python").pack(side="left", padx=4)
        ttk.Radiobutton(bb, text="Rust", variable=self.be_var, value="rust").pack(side="left", padx=4)
        ttk.Button(bb, text="Bangun Rust (cargo)", command=self._build_rust).pack(side="left", padx=12)
        ttk.Button(bb, text="Muat CSV/TXT…", command=self._load_series).pack(side="left", padx=4)
        ttk.Button(bb, text="Contoh sinyal", command=self._demo_series).pack(side="left", padx=4)
        ttk.Button(bb, text="▶ Jalankan fitur", command=self._run_feat).pack(side="left", padx=12)
        ttk.Button(bb, text="⇄ Bandingkan Python–Rust", command=self._cmp_feat).pack(side="left")
        pan = ttk.PanedWindow(f, orient="horizontal"); pan.pack(fill="both", expand=True, pady=4)
        l = ttk.LabelFrame(pan, text="Deret masukan (tempel angka / satu per baris)"); r = ttk.LabelFrame(pan, text="Hasil")
        pan.add(l, weight=1); pan.add(r, weight=1)
        self.in_txt = tk.Text(l, height=8, width=36); self.in_txt.pack(fill="both", expand=True)
        self.out_txt = tk.Text(r, height=8, width=36, state="disabled"); self.out_txt.pack(fill="x")
        self.plot = tk.Canvas(r, background="white", height=240); self.plot.pack(fill="both", expand=True, pady=3)
        self.feat_status = tk.StringVar(); ttk.Label(f, textvariable=self.feat_status).pack(anchor="w")
        self._fn_changed()
        # ringkasan
        f = ttk.Frame(self.nb); self.nb.add(f, text="Ringkasan")
        self.sum_txt = tk.Text(f, wrap="word", font=("Segoe UI", 10)); s2 = ttk.Scrollbar(f, command=self.sum_txt.yview)
        self.sum_txt.configure(yscrollcommand=s2.set); self.sum_txt.pack(side="left", fill="both", expand=True); s2.pack(side="right", fill="y")


    # ---------- fitur baru ----------
    def _fn_changed(self):
        pars, desc = FITUR[self.fn_var.get()]; self.fn_desc.set(desc)
        for i in range(3):
            if i < len(pars):
                self.par_lbl[i].set(pars[i][0] + ":"); self.par_vars[i].set(pars[i][1]); self.par_ent[i].configure(state="normal")
            else:
                self.par_lbl[i].set(""); self.par_vars[i].set(""); self.par_ent[i].configure(state="disabled")

    def _series(self):
        v = parse_series_text(self.in_txt.get("1.0", "end"))
        if len(v) < 5: raise ValueError("Deret terlalu pendek (minimal 5 angka).")
        return v

    def _params(self):
        n = len(FITUR[self.fn_var.get()][0]); return [self.par_vars[i].get() for i in range(n)]

    def _load_series(self):
        p = filedialog.askopenfilename(title="Pilih CSV/TXT", filetypes=[("Teks/CSV", "*.csv *.txt *.dat"), ("Semua", "*.*")])
        if p:
            self.in_txt.delete("1.0", "end"); self.in_txt.insert("end", open(p, encoding="utf-8", errors="ignore").read())

    def _demo_series(self):
        import math, random
        r = random.Random(1); x = [10 + 0.02 * i + math.sin(i / 6.0) + r.gauss(0, .15) for i in range(120)]; x[40] += 8; x[85] -= 6
        self.in_txt.delete("1.0", "end"); self.in_txt.insert("end", "\n".join(f"{v:.6f}" for v in x))

    def _build_rust(self):
        import enose_core as ec
        b = ec.build_rust()
        self.feat_status.set(f"Rust siap: {b}" if b else "Gagal: cargo tidak ditemukan atau build gagal (cek: cd rust_core && cargo build --release).")

    def _draw(self, xin, yout):
        c = self.plot; c.delete("all"); c.update_idletasks(); W, H = max(c.winfo_width(), 200), max(c.winfo_height(), 120)
        allv = xin + yout; lo, hi = min(allv), max(allv); rng = (hi - lo) or 1.0
        def pts(v):
            n = len(v); return [coord for i, y in enumerate(v) for coord in (10 + (W - 20) * i / max(n - 1, 1), H - 10 - (H - 20) * (y - lo) / rng)]
        if len(xin) > 1: c.create_line(*pts(xin), fill="#aaaaaa")
        if len(yout) > 1: c.create_line(*pts(yout), fill="#1f77b4", width=2)
        c.create_text(12, 10, anchor="w", text="abu-abu: masukan   biru: hasil", fill="#555555", font=("Segoe UI", 8))

    def _show_out(self, vals):
        self.out_txt.configure(state="normal"); self.out_txt.delete("1.0", "end")
        self.out_txt.insert("end", "\n".join(f"{v:.10g}" for v in vals[:500]) + ("\n…" if len(vals) > 500 else "")); self.out_txt.configure(state="disabled")

    def _run_feat(self):
        try:
            x = self._series(); y = jalankan_fitur(self.fn_var.get(), x, self._params(), self.be_var.get())
        except Exception as e:
            return messagebox.showerror("Fitur baru", str(e))
        self._show_out(y); self.feat_status.set(f"{self.fn_var.get()} [{self.be_var.get()}] selesai: {len(y)} nilai.")
        if self.fn_var.get() in ("hampel", "first_order_comp"): self._draw(x, y)
        else: self.plot.delete("all")

    def _cmp_feat(self):
        try:
            x = self._series(); p = self._params(); fn = self.fn_var.get()
            a = jalankan_fitur(fn, x, p, "python"); b = jalankan_fitur(fn, x, p, "rust")
        except Exception as e:
            return messagebox.showerror("Bandingkan Python–Rust", str(e))
        d = max(abs(u - v) for u, v in zip(a, b)); ok = d < (1e-8 if fn == "dft_mag_hann" else 1e-9)
        self._show_out(b); self.feat_status.set(f"Selisih maks Python–Rust = {d:.3e}  →  {'KESETARAAN LULUS' if ok else 'TIDAK SETARA'}")

    # ---------- aksi ----------
    def _pick_data(self):
        d = filedialog.askdirectory(title="Pilih folder 'Datasets'")
        if d: self.data_var.set(d)

    def _pick_out(self):
        d = filedialog.askdirectory(title="Pilih folder keluaran")
        if d: self.out_var.set(d)

    def _open_out(self):
        p = self.out_var.get()
        if not os.path.isdir(p): return messagebox.showinfo("Info", "Folder keluaran belum ada.")
        if sys.platform.startswith("win"): os.startfile(p)
        elif sys.platform == "darwin": subprocess.Popen(["open", p])
        else: subprocess.Popen(["xdg-open", p])

    def _log(self, s):
        self.txt.configure(state="normal"); self.txt.insert("end", s); self.txt.see("end"); self.txt.configure(state="disabled")

    def _run(self):
        if self.worker and self.worker.is_alive(): return
        data, out = self.data_var.get().strip(), self.out_var.get().strip()
        selected = [k for k, v in self.sel.items() if v.get()]
        if not os.path.isdir(data): return messagebox.showerror("Folder data", "Pilih folder 'Datasets' yang valid.")
        if not out: return messagebox.showerror("Folder keluaran", "Tentukan folder keluaran.")
        if not selected: return messagebox.showwarning("Paket", "Centang minimal satu paket.")
        try:
            if self.mod is None: self.mod = load_module()
        except Exception as e:
            return messagebox.showerror("Olah_dataset.py", str(e))
        self.stop_flag.clear(); self.btn_run.configure(state="disabled"); self.btn_stop.configure(state="normal")
        self.pb.configure(maximum=len(selected), value=0); self.status.set("Berjalan…")
        self._log(f"\n===== Mulai {time.strftime('%H:%M:%S')} | paket: {', '.join(selected)} | cepat={self.fast_var.get()} =====\n")
        self.worker = threading.Thread(target=run_pipeline, args=(self.mod, data, out, selected, self.fast_var.get(), self.q, self.stop_flag), daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop_flag.set(); self.status.set("Menunggu paket yang berjalan selesai…")

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log": self._log(val)
                elif kind == "progress":
                    i, n, k = val; self.pb.configure(maximum=max(n, 1), value=i); self.status.set(f"Paket {k} ({i}/{n})" if k else "Menulis keluaran…")
                elif kind == "done":
                    self._log(val + "\n"); self.status.set(val); self._finish(); self._load_results()
                elif kind == "error":
                    self._log("\nGALAT:\n" + val); self.status.set("Galat – lihat Log"); self._finish()
                    messagebox.showerror("Galat", val.strip().splitlines()[-1])
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _finish(self):
        self.btn_run.configure(state="normal"); self.btn_stop.configure(state="disabled")

    # ---------- hasil ----------
    def _load_results(self):
        out = self.out_var.get()
        if not os.path.isdir(out): return
        pngs = sorted(f for f in os.listdir(out) if f.lower().endswith(".png"))
        self.img_cb.configure(values=pngs)
        if pngs and not self.img_var.get() in pngs: self.img_var.set(pngs[0])
        if pngs: self._show_img()
        csvp = os.path.join(out, "Hasil_metrik.csv")
        self._rows_all = []
        if os.path.exists(csvp):
            import csv
            with open(csvp, encoding="utf-8-sig", newline="") as fh:
                self._rows_all = list(csv.DictReader(fh))
        self._fill_table()
        sp = os.path.join(out, "RINGKASAN.md")
        self.sum_txt.delete("1.0", "end")
        self.sum_txt.insert("end", open(sp, encoding="utf-8").read() if os.path.exists(sp) else "RINGKASAN.md belum ada (dibuat bila ke-8 paket dijalankan).")

    def _fill_table(self):
        self.tree.delete(*self.tree.get_children())
        pk, qs = self.pk_var.get(), self.q_var.get().lower().strip()
        n = 0
        for r in self._rows_all:
            if pk != "Semua" and r["paket"] != pk: continue
            if qs and qs not in (r["metode"] + " " + r["metrik"] + " " + r["komponen_rubrik"]).lower(): continue
            def fm(v):
                try: return f"{float(v):.4g}"
                except Exception: return v
            self.tree.insert("", "end", values=(r["paket"], r["komponen_rubrik"], r["metode"], r["metrik"], fm(r["nilai"]), fm(r["ci95_bawah"]), fm(r["ci95_atas"]), fm(r["n"])))
            n += 1
        self.cnt.set(f"{n} baris")

    def _show_img(self):
        name = self.img_var.get()
        if not name: return
        path = os.path.join(self.out_var.get(), name)
        if not os.path.exists(path): return
        den = int(self.scale_var.get().split("/")[1])
        try:
            try:
                from PIL import Image, ImageTk
                im = Image.open(path); im = im.resize((max(1, im.width // den), max(1, im.height // den)), Image.LANCZOS); self._img = ImageTk.PhotoImage(im)
            except ImportError:
                self._img = tk.PhotoImage(file=path).subsample(den, den)
            self.cv.delete("all"); self.cv.create_image(0, 0, anchor="nw", image=self._img)
            self.cv.configure(scrollregion=(0, 0, self._img.width(), self._img.height()))
        except Exception as e:
            self._log(f"Gagal menampilkan {name}: {e}\n")


if __name__ == "__main__":
    App().mainloop()
