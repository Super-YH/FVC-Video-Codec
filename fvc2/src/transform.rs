//! 変換: 方向に沿った走査 + DCT-II + 線の間の DCT-II。方向 0 は通常の 2 次元 DCT。
//! 順変換 (符号器) は f32、逆変換 (復号) は整数。
use std::sync::OnceLock;

/// 係数を残す上限 (縦横それぞれ)。これより高い周波数は 0 とする。
pub const KEEP: usize = 32;
/// 逆量子化した係数の小数ビット。
pub const CQ: u32 = 4;
/// 走査の向き: 0 = なし (2D DCT)、1..=6 = 行 (列) を 1 行ごとにずらす量。
pub const NDIR: usize = 7;
/// (縦にずらすか, 1 行あたりのずれ Q2)
const SHEAR: [(bool, i32); NDIR] = [(false, 0), (false, 4), (false, -4), (false, 2), (false, -2), (true, 2), (true, -2)];

struct Mat {
    f: Vec<f32>, // k * n + x
    i: Vec<i32>, // Q14
}

fn mat(n: usize) -> &'static Mat {
    static T: OnceLock<Vec<Mat>> = OnceLock::new();
    let v = T.get_or_init(|| {
        (2..=8)
            .map(|l| {
                let n = 1usize << l;
                let mut f = vec![0f32; n * n];
                let mut i = vec![0i32; n * n];
                for k in 0..n {
                    let s = if k == 0 { (1.0 / n as f64).sqrt() } else { (2.0 / n as f64).sqrt() };
                    for x in 0..n {
                        let c = s * (std::f64::consts::PI * (2 * x + 1) as f64 * k as f64 / (2 * n) as f64).cos();
                        f[k * n + x] = c as f32;
                        i[k * n + x] = (c * 16384.0).round() as i32;
                    }
                }
                Mat { f, i }
            })
            .collect()
    });
    &v[n.trailing_zeros() as usize - 2]
}

/// 走査: (x, y) の画素を、方向に沿った線の番号と線上の位置へ移す (巡回ずらしなので置換)。
#[inline]
fn shear(dir: usize, w: usize, h: usize, x: usize, y: usize) -> usize {
    let (vert, s) = SHEAR[dir];
    if vert {
        let o = (x as i32 * s) >> 2;
        ((y as i32 + o).rem_euclid(h as i32)) as usize * w + x
    } else {
        let o = (y as i32 * s) >> 2;
        y * w + (x as i32 + o).rem_euclid(w as i32) as usize
    }
}

/// 順変換。`out` は kw*kh (行 = 縦周波数)。
pub fn forward(dir: usize, w: usize, h: usize, res: &[i32], out: &mut Vec<f32>) {
    let src: Vec<f32> = if dir == 0 {
        res.iter().map(|&v| v as f32).collect()
    } else {
        let mut t = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                t[shear(dir, w, h, x, y)] = res[y * w + x] as f32;
            }
        }
        t
    };
    forward2(w, h, &src, &mat(w).f, &mat(h).f, out);
}

crate::predict::simd! {
/// 偶数次と奇数次の対称性で、行列積の長さを半分にする。
pub fn forward2(w: usize, h: usize, src: &[f32], mw: &[f32], mh: &[f32], out: &mut Vec<f32>) {
    let (kw, kh) = (w.min(KEEP), h.min(KEEP));
    let (hw, hh) = (w / 2, h / 2);
    // 縦: 上下を折り返した和と差
    let mut f = [0f32; 256];
    let mut big;
    let f: &mut [f32] = if w * h <= 256 { &mut f[..w * h] } else { big = vec![0f32; w * h]; &mut big };
    let (s, d) = f.split_at_mut(w * hh);
    for y in 0..hh {
        let (a, b) = (&src[y * w..(y + 1) * w], &src[(h - 1 - y) * w..(h - y) * w]);
        for (((s, d), a), b) in s[y * w..(y + 1) * w].iter_mut().zip(&mut d[y * w..(y + 1) * w]).zip(a).zip(b) {
            *s = a + b;
            *d = a - b;
        }
    }
    out.clear();
    out.resize(kw * kh, 0.0);
    let mut r = [0f32; 256];
    let r = &mut r[..w];
    let mut e = [[0f32; 128]; 2];
    for (v, o) in out.chunks_exact_mut(kw).enumerate() {
        r.fill(0.0);
        let f = if v % 2 == 0 { &*s } else { &*d };
        for (row, c) in f.chunks_exact(w).zip(&mh[v * h..]) {
            for (a, b) in r.iter_mut().zip(row) {
                *a += c * b;
            }
        }
        
        for x in 0..hw {
            e[0][x] = r[x] + r[w - 1 - x];
            e[1][x] = r[x] - r[w - 1 - x];
        }
        for (u, o) in o.iter_mut().enumerate() {
            let (a, m) = (&e[u % 2][..hw], &mw[u * w..u * w + hw]);
            let mut acc = [0f32; 8];
            let (ca, cm) = (a.chunks_exact(8), m.chunks_exact(8));
            let mut t: f32 = ca.remainder().iter().zip(cm.remainder()).map(|(a, b)| a * b).sum();
            for (a, b) in ca.zip(cm) {
                for i in 0..8 {
                    acc[i] += a[i] * b[i];
                }
            }
            t += acc.iter().sum::<f32>();
            *o = t;
        }
    }
}
}

/// 逆変換 (整数)。`c` は kw*kh の係数 (小数 `CQ` ビット)、結果は残差 w*h。
pub fn inverse(dir: usize, w: usize, h: usize, c: &[i32], out: &mut Vec<i32>) {
    let sum: u64 = c.iter().map(|v| v.unsigned_abs() as u64).sum();
    // 小さい値だけなら 32 ビットで桁あふれしない。どちらの経路でも結果は同じ
    if sum < 1 << 15 {
        inverse32(w, h, c, &mat(w).i, &mat(h).i, out);
    } else {
        inverse64(w, h, c, &mat(w).i, &mat(h).i, out);
    }
    if dir != 0 {
        let t = out.clone();
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = t[shear(dir, w, h, x, y)];
            }
        }
    }
}

crate::predict::simd! {
pub fn inverse32(w: usize, h: usize, c: &[i32], mw: &[i32], mh: &[i32], out: &mut Vec<i32>) {
    type T = i32;
    let (kw, kh) = (w.min(KEEP), h.min(KEEP));
    let mut row = [0 as T; 256];
    let mut acc = [0 as T; 256];
    let (row, acc) = (&mut row[..w], &mut acc[..w]);
    // 行ごとの逆変換 (0 の行は飛ばす)
    let mut tmp: Vec<T> = Vec::with_capacity(w * kh);
    let mut vs = [0usize; KEEP];
    let mut nv = 0;
    for v in 0..kh {
        let cr = &c[v * kw..(v + 1) * kw];
        if cr.iter().all(|&x| x == 0) {
            continue;
        }
        row.fill(0);
        for (u, &q) in cr.iter().enumerate() {
            if q != 0 {
                for (a, b) in row.iter_mut().zip(&mw[u * w..(u + 1) * w]) {
                    *a += q as T * *b as T;
                }
            }
        }
        tmp.extend(row.iter().map(|a| (*a + (1 << 12)) >> 13)); // 小数 CQ + 1 ビット
        vs[nv] = v;
        nv += 1;
    }
    let sh = 14 + CQ + 1;
    out.clear();
    for y in 0..h {
        acc.fill(1 << (sh - 1));
        for (t, &v) in tmp.chunks_exact(w).zip(&vs[..nv]) {
            let m = mh[v * h + y] as T;
            for (a, b) in acc.iter_mut().zip(t) {
                *a += m * b;
            }
        }
        out.extend(acc.iter().map(|&a| (a >> sh) as i32));
    }
}
}

crate::predict::simd! {
pub fn inverse64(w: usize, h: usize, c: &[i32], mw: &[i32], mh: &[i32], out: &mut Vec<i32>) {
    type T = i64;
    let (kw, kh) = (w.min(KEEP), h.min(KEEP));
    let mut row = [0 as T; 256];
    let mut acc = [0 as T; 256];
    let (row, acc) = (&mut row[..w], &mut acc[..w]);
    // 行ごとの逆変換 (0 の行は飛ばす)
    let mut tmp: Vec<T> = Vec::with_capacity(w * kh);
    let mut vs = [0usize; KEEP];
    let mut nv = 0;
    for v in 0..kh {
        let cr = &c[v * kw..(v + 1) * kw];
        if cr.iter().all(|&x| x == 0) {
            continue;
        }
        row.fill(0);
        for (u, &q) in cr.iter().enumerate() {
            if q != 0 {
                for (a, b) in row.iter_mut().zip(&mw[u * w..(u + 1) * w]) {
                    *a += q as T * *b as T;
                }
            }
        }
        tmp.extend(row.iter().map(|a| (*a + (1 << 12)) >> 13)); // 小数 CQ + 1 ビット
        vs[nv] = v;
        nv += 1;
    }
    let sh = 14 + CQ + 1;
    out.clear();
    for y in 0..h {
        acc.fill(1 << (sh - 1));
        for (t, &v) in tmp.chunks_exact(w).zip(&vs[..nv]) {
            let m = mh[v * h + y] as T;
            for (a, b) in acc.iter_mut().zip(t) {
                *a += m * b;
            }
        }
        out.extend(acc.iter().map(|&a| (a >> sh) as i32));
    }
}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        for (w, h) in [(4, 4), (8, 8), (16, 8), (8, 32), (32, 32)] {
            for d in 0..NDIR {
                let r: Vec<i32> = (0..w * h).map(|i| ((i * 7919 + i * i * 31) % 401) as i32 - 200).collect();
                let (mut c, mut o) = (vec![], vec![]);
                forward(d, w, h, &r, &mut c);
                let e: f32 = c.iter().map(|x| x * x).sum::<f32>() / r.iter().map(|x| (x * x) as f32).sum::<f32>();
                assert!((e - 1.0).abs() < 1e-3);
                let q: Vec<i32> = c.iter().map(|x| (x * 16.0).round() as i32).collect();
                inverse(d, w, h, &q, &mut o);
                if w * h <= 256 {
                    let (mut a, mut b) = (vec![], vec![]);
                    let s: Vec<i32> = q.iter().map(|v| v / 8).collect();
                    inverse32(w, h, &s, &mat(w).i, &mat(h).i, &mut a);
                    inverse64(w, h, &s, &mat(w).i, &mat(h).i, &mut b);
                    assert_eq!(a, b);
                }
                assert!(r.iter().zip(&o).all(|(a, b)| (a - b).abs() <= 1), "{w}x{h} dir {d}");
            }
        }
    }
}
