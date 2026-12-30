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
    let (kw, kh) = (w.min(KEEP), h.min(KEEP));
    let (mw, mh) = (mat(w), mat(h));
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
    let mut tmp = vec![0f32; w * kh];
    for v in 0..kh {
        let r = &mut tmp[v * w..(v + 1) * w];
        for y in 0..h {
            let c = mh.f[v * h + y];
            for (a, b) in r.iter_mut().zip(&src[y * w..(y + 1) * w]) {
                *a += c * b;
            }
        }
    }
    out.clear();
    for v in 0..kh {
        let r = &tmp[v * w..(v + 1) * w];
        for u in 0..kw {
            let m = &mw.f[u * w..(u + 1) * w];
            let mut acc = [0f32; 8];
            for (a, b) in r.chunks_exact(8).zip(m.chunks_exact(8)) {
                for i in 0..8 {
                    acc[i] += a[i] * b[i];
                }
            }
            let mut s: f32 = acc.iter().sum();
            for i in r.len() / 8 * 8..r.len() {
                s += r[i] * m[i];
            }
            out.push(s);
        }
    }
}

/// 逆変換 (整数)。`c` は kw*kh の係数 (小数 `CQ` ビット)、結果は残差 w*h。
pub fn inverse(dir: usize, w: usize, h: usize, c: &[i32], out: &mut Vec<i32>) {
    let (kw, kh) = (w.min(KEEP), h.min(KEEP));
    let (mw, mh) = (mat(w), mat(h));
    let mut acc = vec![0i64; w * h];
    let mut row = vec![0i64; w];
    for v in 0..kh {
        let cr = &c[v * kw..(v + 1) * kw];
        if cr.iter().all(|&x| x == 0) {
            continue;
        }
        row.fill(0);
        for (u, &q) in cr.iter().enumerate() {
            if q != 0 {
                for (a, b) in row.iter_mut().zip(&mw.i[u * w..(u + 1) * w]) {
                    *a += q as i64 * *b as i64;
                }
            }
        }
        for a in &mut row {
            *a = (*a + (1 << 9)) >> 10; // 小数 CQ + 4 ビット
        }
        for y in 0..h {
            let m = mh.i[v * h + y] as i64;
            for (a, b) in acc[y * w..(y + 1) * w].iter_mut().zip(&row) {
                *a += m * b;
            }
        }
    }
    let sh = 14 + CQ + 4;
    let r = 1i64 << (sh - 1);
    out.clear();
    if dir == 0 {
        out.extend(acc.iter().map(|&a| ((a + r) >> sh) as i32));
    } else {
        for y in 0..h {
            for x in 0..w {
                out.push(((acc[shear(dir, w, h, x, y)] + r) >> sh) as i32);
            }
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
                assert!(r.iter().zip(&o).all(|(a, b)| (a - b).abs() <= 1), "{w}x{h} dir {d}");
            }
        }
    }
}
