# Pengolahan Data Sensor Gas / E-nose (Paket P1–P8)

Pengolahan delapan dataset sensor gas (kalibrasi, daging sapi, buah/sayur, bahan peledak, larik polimer,
NH3/H2, modulasi termal, pemalsuan daging) berikut laporan LaTeX, GUI, dan fitur baru Python + Rust.

## Struktur
| Folder | Isi |
|---|---|
| `src/Olah_dataset.py` | skrip pengolahan P1–P8 |
| `src/enose_core.py` | fitur baru (Hampel, kompensasi orde satu, DFT-Hann, trapesium) di Python |
| `rust_core/` | padanan Rust (tanpa dependensi eksternal) |
| `tests/` | pytest: uji unit + uji kesetaraan Python–Rust |
| `gui/GUI_Olah_dataset.py` | GUI Tkinter |
| `laporan/` | `laporan.tex`, `laporan.pdf`, dan pembangkitnya |
| `hasil/` | keluaran: `Hasil_metrik.csv`, `RINGKASAN.md`, `Data_bersih.zip`, `gambar/` |

## Pemakaian
```bash
pip install numpy scipy pandas scikit-learn matplotlib openpyxl
# semua angka, gambar, dan berkas bersih dengan satu perintah (seed 42):
python src/Olah_dataset.py --data <folder Datasets> --out keluaran
# GUI:
python gui/GUI_Olah_dataset.py
# uji (Rust diperlukan untuk uji kesetaraan; tanpa biner Rust uji itu dilewati):
cd rust_core && cargo build --release && cd .. && pytest -q
```
Dataset mentah **tidak** disertakan (ukuran besar); letakkan sendiri di folder `Datasets`.

## Status yang jujur
- Uji unit Python lulus (dijalankan dengan pelari mini saat penulisan; `pytest -q` belum pernah dijalankan).
- **Kode Rust belum pernah dikompilasi dan uji kesetaraan Python–Rust belum dijalankan.**
- GUI hanya lolos pengecekan sintaks dan uji fungsi pembantu; jendelanya belum pernah dibuka.
- Temuan negatif dilaporkan apa adanya (mis. P3 bahan peledak: akurasi ≈ acak setelah triplet augmentasi dipisah).
Rincian ada di `laporan/laporan.pdf` dan `hasil/RINGKASAN.md`.
