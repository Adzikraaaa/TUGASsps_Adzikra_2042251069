//! enose_core: padanan Rust dari enose_core.py (algoritma skalar identik).
//! CLI:  enose_core <fungsi> [param...]   (nilai deret dibaca dari stdin, satu per baris / dipisah spasi)
//!   hampel <w> <k> <floor>      -> keluaran: n nilai bersih, lalu n nilai mask (0/1)
//!   first_order_comp <tau> <dt> -> n nilai
//!   dft_mag_hann <nbins>        -> nbins nilai
//!   trapz <dx>                  -> 1 nilai
use std::f64::consts::PI;
use std::io::{self, Read};

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn win(x: &[f64], i: usize, h: usize) -> Vec<f64> {
    let n = x.len() as isize;
    (-(h as isize)..=(h as isize))
        .map(|d| x[(i as isize + d).clamp(0, n - 1) as usize])
        .collect()
}

pub fn hampel(x: &[f64], w: usize, k: f64, floor: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(w % 2 == 1 && w >= 3, "w harus ganjil >= 3");
    let h = w / 2;
    let n = x.len();
    let med: Vec<f64> = (0..n).map(|i| median(&mut win(x, i, h))).collect();
    let dev: Vec<f64> = (0..n).map(|i| (x[i] - med[i]).abs()).collect();
    let mad: Vec<f64> = (0..n).map(|i| 1.4826 * median(&mut win(&dev, i, h))).collect();
    let mut out = Vec::with_capacity(n);
    let mut mask = Vec::with_capacity(n);
    for i in 0..n {
        let bad = dev[i] > k * mad[i].max(floor);
        out.push(if bad { med[i] } else { x[i] });
        mask.push(if bad { 1.0 } else { 0.0 });
    }
    (out, mask)
}

pub fn first_order_comp(y: &[f64], tau: f64, dt: f64) -> Vec<f64> {
    assert!(dt > 0.0, "dt harus > 0");
    let mut out = Vec::with_capacity(y.len());
    for i in 0..y.len() {
        if i == 0 { out.push(y[0]); } else { out.push(y[i] + (tau / dt) * (y[i] - y[i - 1])); }
    }
    out
}

pub fn dft_mag_hann(x: &[f64], nbins: usize) -> Vec<f64> {
    let n = x.len();
    assert!(n >= 4, "deret terlalu pendek");
    let nf = n as f64;
    let tm = (nf - 1.0) / 2.0;
    let xm: f64 = x.iter().sum::<f64>() / nf;
    let sxx: f64 = (0..n).map(|i| (i as f64 - tm).powi(2)).sum();
    let sxy: f64 = (0..n).map(|i| (i as f64 - tm) * (x[i] - xm)).sum();
    let slope = sxy / sxx;
    let z: Vec<f64> = (0..n)
        .map(|i| (x[i] - (xm + slope * (i as f64 - tm))) * (0.5 - 0.5 * (2.0 * PI * i as f64 / (nf - 1.0)).cos()))
        .collect();
    (1..=nbins)
        .map(|k| {
            let re: f64 = (0..n).map(|i| z[i] * (2.0 * PI * k as f64 * i as f64 / nf).cos()).sum();
            let im: f64 = -(0..n).map(|i| z[i] * (2.0 * PI * k as f64 * i as f64 / nf).sin()).sum::<f64>();
            re.hypot(im)
        })
        .collect()
}

pub fn trapz(x: &[f64], dx: f64) -> f64 {
    (0..x.len().saturating_sub(1)).map(|i| 0.5 * (x[i] + x[i + 1]) * dx).sum()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("pemakaian: enose_core <hampel|first_order_comp|dft_mag_hann|trapz> [param...]");
        std::process::exit(2);
    }
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let x: Vec<f64> = s.split_whitespace().map(|t| t.parse().expect("angka tak valid")).collect();
    let p = |i: usize| -> f64 { args.get(i).unwrap_or_else(|| { eprintln!("parameter kurang"); std::process::exit(2) }).parse().expect("parameter tak valid") };
    let out: Vec<f64> = match args[1].as_str() {
        "hampel" => { let (o, m) = hampel(&x, p(2) as usize, p(3), p(4)); o.into_iter().chain(m).collect() }
        "first_order_comp" => first_order_comp(&x, p(2), p(3)),
        "dft_mag_hann" => dft_mag_hann(&x, p(2) as usize),
        "trapz" => vec![trapz(&x, p(2))],
        f => { eprintln!("fungsi tak dikenal: {f}"); std::process::exit(2) }
    };
    for v in out { println!("{:.17e}", v); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn trapz_linear() { assert!((trapz(&[0.0, 1.0, 2.0, 3.0], 1.0) - 4.5).abs() < 1e-12); }
    #[test] fn comp_tau0_identity() { let y = [1.0, 2.0, 4.0]; assert_eq!(first_order_comp(&y, 0.0, 1.0), y.to_vec()); }
    #[test] fn hampel_removes_spike() {
        let mut x = vec![1.0; 21]; x[10] = 50.0;
        let (o, m) = hampel(&x, 7, 4.0, 1e-3);
        assert!((o[10] - 1.0).abs() < 1e-12 && m[10] == 1.0);
    }
    #[test] fn dft_pure_sine_peaks_at_bin3() {
        let n = 60; let x: Vec<f64> = (0..n).map(|i| (2.0 * PI * 3.0 * i as f64 / n as f64).sin()).collect();
        let m = dft_mag_hann(&x, 8);
        let (arg, _) = m.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        assert_eq!(arg + 1, 3);
    }
}
