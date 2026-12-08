# Ringkasan pengolahan 8 dataset sensor gas / e-nose (paket proyek P1–P8)

Semua angka di bawah dibangkitkan ulang oleh satu perintah: `python Olah_dataset.py --data <Datasets> --out <keluaran>` (seed=42). Angka lengkap + CI95 ada di `Hasil_metrik.csv`. **CI95 = bootstrap persentil atas unit validasi (lipatan / potongan / sel bahan×ppm / produk); dengan jumlah unit kecil CI-nya kasar.**

## Yang dikerjakan dan yang belum

Dikerjakan: analisis data awal (gangguan + bukti), filter/konvolusi (≥2 alternatif dibandingkan), analisis frekuensi (DFT/PSD/STFT), validasi yang memisahkan unit eksperimen, ketidakpastian, berkas bersih, skrip Python tunggal.

**Belum dikerjakan (jujur):** (1) implementasi **Rust** + uji kesetaraan Python–Rust, (2) suite **pytest**, (3) antarmuka **GUI**. Sandbox ini tidak memiliki toolchain Rust (`cargo`/`rustc`) dan tidak memuat templat GUI/kode proyek Anda, sehingga komponen 'Perangkat lunak' (20% rubrik) dan butir daftar-periksa pytest/Rust **belum terpenuhi**. Fungsi-fungsi di skrip dibuat murni (numpy/scipy) agar mudah diportasi dan diuji kesetaraannya; jika Anda kirim struktur repo/Rust Anda, bagian itu bisa dilanjutkan.

## Temuan utama per paket

### P6 – Kompensasi drift (01_calibration.png)
- Data: 419/419 berkas dibaca; panjang 1451–1468 baris (1 Hz). Gangguan terbukti: **107,418 titik sentinel (< −1000)**, **391,342 titik saturasi** pada kanal yang menumpuk di batas ADC (1 kanal; 1 kanal dibuang karena saturasi ≥20% jendela injeksi pada >5% berkas), spike 5.5/1000 titik setelah pembersihan. 38 kanal dipakai.
- Silhouette per bahan (batch A, arah respons): tertinggi **zhengdingan**, terendah **jiaquan** (lihat panel d).
- Latih di batch A, uji di batch B (hanya bahan non-acuan; skema ini memisahkan sesi/batch sehingga tidak bocor). Akurasi tanpa koreksi 0.26. Dengan acuan silhouette-tertinggi: rasio-gain 0.31, standardisasi-acuan 0.51; acuan silhouette-terendah: 0.34 dan 0.39. Pembanding tanpa-acuan (z-skor per batch, memakai statistik semua sampel B tak berlabel): 0.54.
- **Kesimpulan jujur:** koreksi berbasis satu gas acuan memperbaiki sebagian (≈0.26 → 0.3–0.5), tetapi **tidak ada bukti bahwa silhouette tinggi menghasilkan acuan lebih baik**: korelasi Spearman antara silhouette bahan dan akurasi koreksi pada sapuan 14 acuan ≈ -0.13 (rasio) dan 0.09 (standardisasi), dengan CI antar-sel yang lebar dan saling tumpang-tindih. Normalisasi tanpa-acuan per batch setara atau lebih baik daripada semua koreksi berbasis acuan. Regresi gain+offset dari 3 titik konsentrasi gagal (overfit). Akurasi dalam-batch acak 0.99 adalah *bocor* (ulangan berurutan) dan hanya menunjukkan besarnya drift.

### P8 – Fusi gas + NIR (03_fruitveg.png)
- 40 berkas CSV dengan cuplikan tak seragam (gas ≈ menit, NIR jarang). Skema tak konsisten ditemukan: Mango/nir: kolom 'level' diganti 'label'; Strawberry/nir: tanpa kolom label; Strawberry: 20 label NIR diimputasi dari label gas terdekat (unit sama); Carrot/mq4: tanpa kolom label. Segmentasi sesi (celah >6 jam) + interpolasi linear gas ke waktu NIR tanpa ekstrapolasi: 967 dari 1033 baris NIR terfusi.
- Akurasi seimbang rata-rata 10 produk (leave-one-unit-out; satu buah/sayur individual ditahan): MOS 0.69, NIR 0.60, **fusi 0.74** [0.66; 0.81], fusi+bentuk NIR 0.69. Interpolasi linear vs nilai-terdekat: 0.74 vs 0.74. Fusi unggul tipis atas MOS-saja, tetapi CI antar-produk tumpang-tindih; hanya ~10 unit per produk.

### P1 – Penyaringan pembusukan daging (02_beef.png)
- Waktu transisi kelas label (menit): [301, 541, 901] untuk potongan 1; **10 dari 12 potongan memakai kurva TVC yang identik** (2 potongan menyimpang) → TVC adalah label referensi bersama, bukan ukuran per potongan.
- Filter fase-nol (SG, Hampel+SG, Butterworth fase-nol) menambah kelambatan efektif ≈0 menit; filter kausal MA-15 7 mnt, Butterworth kausal 17 mnt (diukur pada langkah sintetis). Gain derau turun dari 1.00 ke ≈0.24.
- Galat waktu transisi terhadap label TVC (leave-one-cut-out): MAE ≈ 182 menit untuk rantai terpilih (**Rantai: Hampel+SG-41/2**) vs 181 mnt tanpa filter; **perbedaan antar filter jauh lebih kecil dari CI dan galatnya didominasi pemetaan sinyal→TVC antar-potongan** (sensor jenuh setelah ~900 menit sementara TVC masih naik; batas 3→4 paling sulit). Filter fase-nol dipilih karena tidak menggeser transisi, bukan karena menurunkan MAE secara signifikan.

### P3 – Bahan peledak (04_explosives.png)
- 420 sampel × 6 sensor × 300 s dibaca langsung dari HDF5 (h5py tidak tersedia; berkas tak terkompresi). Gangguan: 74% sampel bernilai nol di t=0, dropout nol 1.7% di t>0. **Label berjalan dalam kelipatan 3 dan jarak dalam-triplet (1.0) ≪ antar-triplet (8.0) → data adalah augmentasi 140 sampel asli ×3**; validasi memakai grup triplet.
- Akurasi pada 30 s pertama: tanpa kompensasi 0.50, kompensasi orde-satu 0.52 (mayoritas 0.58). **Pada seluruh T (3–300 s) akurasi ≈ tingkat acak**; kompensasi tidak memberi perbaikan bermakna.
- Bukti kebocoran: ExtraTrees tanpa pemisahan triplet 0.76 dan 1-NN acak 0.98 vs 1-NN dengan grup 0.52. Hasil tinggi pada evaluasi acak adalah artefak augmentasi. Dengan fitur ringkas yang dicoba, **tidak ditemukan sinyal yang digeneralisasi antar-sampel asli**; kurva akurasi-vs-durasi yang diminta tetap dilaporkan apa adanya.

### P4 – Larik polimer (05_vapor_snn.png)
- Rekaman 31.7 jam, spike 1.9/1000. Segmentasi otomatis (turunan SG + filter-cocok pulsa 20 mnt + korelasi silang) menemukan **33 siklus** (selang 80.1±2.2 titik, harapan 80) dalam 5 blok berukuran [5, 9, 7, 9, 3]. Dokumentasi menyebut 36 kondisi; hanya 2 blok lengkap (9) yang terdeteksi — sisanya mungkin terpotong atau di bawah ambang deteksi.
- **Tidak ada berkas label analit/konsentrasi.** Label diturunkan dari asumsi: blok = satu analit, konsentrasi naik dalam blok (tangga 0.5–20% P/P₀ rata ke ujung atas). Asumsi hanya sebagian didukung (Spearman urutan–amplitudo per blok: -0.20, 0.90, 0.89, 0.98, nan). Klaster arah-respons vs id blok: ARI=0.38; klasifikasi id-blok LOO 0.73 (terkonfound dengan waktu); MAE log₁₀ konsentrasi 0.20. **Angka ini bersifat indikatif terhadap label turunan, bukan akurasi sebenarnya**; butuh urutan eksperimen asli dari penulis dataset.

### P7 – Campuran NH₃/H₂ (06_nh3h2.png)
- 52,535 sampel, 35 kondisi campuran × 1501 titik; NaN/duplikat 34; fitur berekor berat (skew median 1.9, maks 225) → model memakai log; drift relatif dalam kondisi median 1.32.
- Validasi GroupKFold-7 menurut kondisi (kondisi uji tak pernah terlihat). RMSE bersih: NH₃ 40.5 ppm, H₂ 34.3 ppm (R² 0.80/0.87); Ridge 58.7/52.4. **Pemisahan acak per baris memberi 9.9/8.8 — kebocoran temporal yang menipu.**
- Ketidakpastian: konformal Mondrian 90% (kalibrasi pada kondisi terpisah) → cakupan bersih 0.79, lebar rata-rata 99 ppm. Dengan derau 0.05 + drift 0.10 sintetis: RMSE model bersih 98/109 ppm vs model terlatih augmentasi 80/69; cakupan 0.39 vs 0.64 (cakupan turun di bawah 0.90 saat uji bergeser: interval tidak menjamin cakupan di bawah pergeseran distribusi).

### P5 – Modulasi termal (07_staircase.png)
- 99 sampel × 30 sensor × 15 tegangan, 11 kelas × 9; NaN 0, sensor mati 0, pencilan 6.8/1000, nol tepat 0.23%.
- Akurasi 3-lipatan blok-kontigu per kelas: mentah (LDA) 0.99, turunan beda-hingga (LDA) 0.99, DFT sumbu tegangan (SVM) 1.00. **Efek langit-langit:** semua fitur 0.94–1.00 untuk LDA/SVM; perbedaan antar jenis fitur tidak signifikan dengan hanya 99 sampel. Struktur replikasi (apakah 9 sampel/kelas berasal dari satu unit fisik) tidak terdokumentasi → akurasi bisa terlalu optimistis.

### P2 – Pemalsuan daging, data terkuantisasi (08_pork.png)
- 420 sampel × 60 titik × 8 gas (+suhu, RH). Nilai bulat 1 LSB (≈136–356 level unik per kanal); saturasi 1023: 0.00%; spike 4.0/1000; lompatan RH >10%: 0.04%. Dokumen menyebut 'sembilan sensor' tetapi hanya 8 yang tercantum — dipakai 8.
- 7 kelas, GroupKFold-5 menurut blok urutan akuisisi: domain waktu ET 0.92, Fourier ET 0.58, integral ET 0.68, semua fitur LogReg 0.81 (acak 0.14). Hanya 5 lipatan → CI kasar. Kuantisasi sintetis kasar (q=16 LSB) tanpa dither 0.74 vs dengan dither TPDF 0.75 (LogReg, semua fitur).
- Catatan: label S000–S100 ambigu di dokumen (urutan 'pertama = 100 g sapi' vs kode S000); dipakai sebagai kode kelas ordinal.

## Keterbatasan lintas-paket
- Unit validasi kecil (5–12 lipatan/potongan/produk) → CI lebar; jangan menafsirkan selisih kecil antar metode.
- Frekuensi sampling pork/NH3/staircase tidak terdokumentasi eksplisit; sumbu frekuensi dinyatakan dalam siklus/sampel (atau siklus/V).
- Beberapa asumsi tidak dapat diverifikasi dari data: label vapor (P4), arti kode S (P2), struktur replikasi (P5).
- Butir daftar-periksa yang belum terpenuhi: pytest, kesetaraan Python–Rust, GUI (lihat atas).

## Daftar berkas
`01_calibration.png` … `08_pork.png` (figur), `Hasil_metrik.csv` (semua metrik + CI95 + catatan), `Data_bersih.zip` (8 berkas bersih), `Olah_dataset.py` (skrip).
