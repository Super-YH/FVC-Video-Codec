//! PQMF による帯域画像の補正 (輝度、ループ内)。復元した画像を縦横 4 x 4 の帯域画像に分け、帯域ごとに
//!  - 帯域画像そのもの (輪郭の強調か抑制)
//!  - メディアンフィルターを掛けた帯域画像との差
//!  - 前のフレームの帯域画像との差 (差の大きい所ほど弱める)
//! の重み付き和を足す。送るのは重みだけで、差の分だけを合成するので、重みが 0 なら画像は変わらない。
use crate::fast::par_chunks;
use crate::frame::{Plane, MAXV};
use crate::predict::simd;

const M: usize = 4;
const L: usize = 32;
/// 余弦変調フィルターバンクの解析フィルター (1/8192)。合成は転置。ほぼ完全再構成 (誤差の 2 乗和 2.4e-7)
const F: [[i32; L]; M] = [[-1, 1, -5, 2, 65, 189, 329, 340, 183, 1, 119, 836, 2129, 3545, 4382, 4112, 2747, 872, -705, -1423, -1250, -600, 7, 273, 227, 65, -38, -43, -2, 25, 5, -2], [-2, 3, -14, 3, 15, -160, -279, 80, 322, 4, 340, 1475, 500, -3006, -3715, 965, 4850, 2482, -2008, -2511, -293, 509, -6, 64, 401, 186, -107, -76, -1, -21, -5, 0], [0, -5, 21, -1, 76, -107, -186, 401, -64, -6, -509, -293, 2511, -2008, -2482, 4850, -965, -3715, 3006, 500, -1475, 340, -4, 322, -80, -279, 160, 15, -3, -14, -3, -2], [-2, -5, 25, 2, -43, 38, 65, -227, 273, -7, -600, 1250, -1423, 705, 872, -2747, 4112, -4382, 3545, -2129, 836, -119, 1, -183, 340, -329, 189, -65, 2, 5, 1, 1]];
/// 最初のタップの位置
const ORG: i32 = -14;
const NB: usize = M * M;
/// 重みの小数 (1/16)
const GQ: i32 = 4;

/// 帯域ごとの重み (自分, メディアン, 前のフレーム)。
pub type Gains = [[i8; 3]; NB];

simd! {
/// 1 行の解析。`x`: 端を延ばした行 (左 14、右 18 画素の余白)、`o`: 帯域ごとに w / 4 個ずつ
pub fn split_row(x: &[i32], o: &mut [i32]) {
    let n = o.len() / M;
    for (f, o) in F.iter().zip(o.chunks_exact_mut(n)) {
        for (m, o) in o.iter_mut().enumerate() {
            let x: &[i32; L] = x[M * m..M * m + L].try_into().unwrap();
            let mut s = 0;
            for i in 0..L {
                s += f[i] * x[i];
            }
            *o = (s + 256) >> 9;
        }
    }
}
}

simd! {
pub fn add_row(o: &mut [i32], x: &[i32], c: i32) {
    for (o, x) in o.iter_mut().zip(x) {
        *o += c * x;
    }
}
}

/// 帯域画像。1/16 画素値。行 = 縦の帯域 x (h / 4)、列 = 横の帯域 x (w / 4)
fn split(p: &Plane) -> Vec<i32> {
    let (w, h) = (p.w, p.h);
    let mut a = vec![0i32; w * h];
    par_chunks(&mut a, w * 16, |k, r| {
        let mut x = vec![0i32; w + L];
        for (j, o) in r.chunks_exact_mut(w).enumerate() {
            let s = &p.v[(k * 16 + j) * w..][..w];
            for (i, x) in x.iter_mut().enumerate() {
                *x = s[(i as i32 + ORG).clamp(0, w as i32 - 1) as usize] as i32 - 512;
            }
            split_row(&x, o);
        }
    });
    let mut b = vec![0i32; w * h];
    par_chunks(&mut b, w * 8, |k, r| {
        for (j, o) in r.chunks_exact_mut(w).enumerate() {
            let y = k * 8 + j;
            let (f, m) = (&F[y / (h / M)], y % (h / M));
            for (i, &c) in f.iter().enumerate() {
                let s = ((M * m + i) as i32 + ORG).clamp(0, h as i32 - 1) as usize;
                add_row(o, &a[s * w..][..w], c);
            }
            o.iter_mut().for_each(|v| *v = (*v + 4096) >> 13);
        }
    });
    b
}

/// 帯域画像の差分 `d` を合成して画像に足す。
fn merge(d: &[i32], p: &mut Plane) {
    let (w, h) = (p.w, p.h);
    let live: Vec<bool> = d.chunks_exact(w).map(|r| r.iter().any(|&v| v != 0)).collect();
    par_chunks(&mut p.v, w * 8, |k, r| {
        let (mut t, mut x) = (vec![0i32; w], vec![0i32; w + L]);
        for (j, o) in r.chunks_exact_mut(w).enumerate() {
            let y = (k * 8 + j) as i32;
            t.fill(0);
            // y = 4 m + i + ORG となる (m, i)
            for m in (y - ORG - L as i32 + 1 + 3).div_euclid(4).max(0)..=((y - ORG).div_euclid(4)).min((h / M) as i32 - 1) {
                let i = (y - ORG - 4 * m) as usize;
                for (b, f) in F.iter().enumerate() {
                    let r = b * (h / M) + m as usize;
                    if live[r] {
                        add_row(&mut t, &d[r * w..][..w], f[i]);
                    }
                }
            }
            x.fill(0);
            for (b, f) in F.iter().enumerate() {
                for m in 0..w / M {
                    let v = (t[b * (w / M) + m] + 4096) >> 13;
                    if v != 0 {
                        let x: &mut [i32; L] = (&mut x[M * m..M * m + L]).try_into().unwrap();
                        for i in 0..L {
                            x[i] += f[i] * v;
                        }
                    }
                }
            }
            for (o, v) in o.iter_mut().zip(&x[(-ORG) as usize..]) {
                *o = (*o as i32 + ((v + (1 << 16)) >> 17)).clamp(0, MAXV) as i16;
            }
        }
    });
}

/// 5 点 (中央と上下左右) の中央値。
#[inline(always)]
fn median(a: i32, b: i32, c: i32, d: i32, e: i32) -> i32 {
    let (l, h) = (a.min(b), a.max(b));
    let (m, n) = (c.min(d), c.max(d));
    // 4 個の最小と最大を除いた 2 個と e の中央値
    let (x, y) = (l.max(m), h.min(n));
    x.min(y).max(e.min(x.max(y)))
}

/// 帯域 k の 3 つの入力を行ごとに作る。
fn inputs(b: &[i32], prev: Option<&[i32]>, w: usize, h: usize, k: usize, y: usize, lim: i32, o: &mut [Vec<i32>; 3]) {
    let (bw, bh) = (w / M, h / M);
    let (kx, ky) = (k % M, k / M);
    let row = |y: usize| &b[(ky * bh + y) * w + kx * bw..][..bw];
    let (c, u, d) = (row(y), row(y.saturating_sub(1)), row((y + 1).min(bh - 1)));
    o[0].copy_from_slice(c);
    for x in 0..bw {
        o[1][x] = median(c[x.saturating_sub(1)], c[(x + 1).min(bw - 1)], u[x], d[x], c[x]) - c[x];
    }
    match prev {
        Some(p) => {
            let p = &p[(ky * bh + y) * w + kx * bw..][..bw];
            for x in 0..bw {
                let e = p[x] - c[x];
                // |e| = lim で 0 になる
                o[2][x] = if e.abs() < lim { e * (lim - e.abs()) / lim } else { 0 };
            }
        }
        None => o[2].fill(0),
    }
}

fn limit(st: i32) -> i32 {
    (st / 2).clamp(16, 1 << 14)
}

/// 重みを決めて補正する。`lam`: 1 ビットあたりの歪み (画素値の 2 乗)。得にならなければ None。
pub fn fit(p: &mut Plane, org: &Plane, prev: Option<&Plane>, st: i32, lam: f32) -> Option<Gains> {
    let (w, h) = (p.w, p.h);
    if w < 32 || h < 32 {
        return None;
    }
    let (b, (o, r)) = std::thread::scope(|s| {
        let o = s.spawn(|| split(org));
        let r = s.spawn(|| prev.map(split));
        (split(p), (o.join().unwrap(), r.join().unwrap()))
    });
    let lim = limit(st);
    let mut g: Vec<([i8; 3], f64)> = vec![([0; 3], 0.0); NB];
    par_chunks(&mut g, 1, |k, g| {
        let (bw, bh) = (w / M, h / M);
        let mut t: [Vec<i32>; 3] = std::array::from_fn(|_| vec![0; bw]);
        let (mut a, mut c) = ([[0f64; 3]; 3], [0f64; 3]);
        for y in 0..bh {
            inputs(&b, r.as_deref(), w, h, k, y, lim, &mut t);
            let i = (k / M * bh + y) * w + k % M * bw;
            for x in 0..bw {
                let e = (o[i + x] - b[i + x]) as f32 as f64;
                for m in 0..3 {
                    let v = t[m][x] as f64;
                    c[m] += e * v;
                    for n in 0..=m {
                        a[m][n] += v * t[n][x] as f64;
                    }
                }
            }
        }
        for m in 0..3 {
            for n in m + 1..3 {
                a[m][n] = a[n][m];
            }
        }
        // 座標ごとの降下で、送るビットに見合う重みだけを残す
        let l = lam as f64 * 256.0;
        let cost = |v: i8| if v == 0 { 0.5 } else { 4.0 + 2.0 * (v.unsigned_abs() as f64).log2() };
        let gain = |v: &[i8; 3]| -> f64 {
            let f = v.map(|v| v as f64 / (1 << GQ) as f64);
            let mut s = 0.0;
            for m in 0..3 {
                s += 2.0 * f[m] * c[m] - (0..3).map(|n| f[m] * f[n] * a[m][n]).sum::<f64>();
            }
            s - l * v.iter().map(|&v| cost(v)).sum::<f64>()
        };
        let mut v = [0i8; 3];
        let mut best = gain(&v);
        for _ in 0..4 {
            for m in 0..3 {
                if a[m][m] <= 0.0 {
                    continue;
                }
                let rest: f64 = (0..3).filter(|&n| n != m).map(|n| a[m][n] * v[n] as f64 / (1 << GQ) as f64).sum();
                let q = ((c[m] - rest) / a[m][m] * (1 << GQ) as f64).round().clamp(-15.0, 15.0) as i8;
                for q in [0, q] {
                    let mut u = v;
                    u[m] = q;
                    let e = gain(&u);
                    if e > best {
                        (best, v) = (e, u);
                    }
                }
            }
        }
        g[0] = (v, best + l * 1.5);
    });
    if g.iter().map(|g| g.1).sum::<f64>() < lam as f64 * 256.0 * 40.0 {
        return None;
    }
    let g: Gains = std::array::from_fn(|k| g[k].0);
    correct(p, &b, r.as_deref(), st, &g);
    Some(g)
}

fn correct(p: &mut Plane, b: &[i32], r: Option<&[i32]>, st: i32, g: &Gains) {
    let (w, h) = (p.w, p.h);
    let (bw, bh) = (w / M, h / M);
    let lim = limit(st);
    let mut d = vec![0i32; w * h];
    par_chunks(&mut d, w, |y, o| {
        let mut t: [Vec<i32>; 3] = std::array::from_fn(|_| vec![0; bw]);
        for kx in 0..M {
            let k = y / bh * M + kx;
            if g[k] == [0; 3] {
                continue;
            }
            inputs(b, r, w, h, k, y % bh, lim, &mut t);
            let f = g[k].map(|v| v as i32);
            for (x, o) in o[kx * bw..][..bw].iter_mut().enumerate() {
                *o = (f[0] * t[0][x] + f[1] * t[1][x] + f[2] * t[2][x] + (1 << (GQ - 1))) >> GQ;
            }
        }
    });
    merge(&d, p);
}

/// 復号側の補正。
pub fn apply(p: &mut Plane, prev: Option<&Plane>, st: i32, g: &Gains) {
    if p.w < 32 || p.h < 32 {
        return;
    }
    let prev = prev.filter(|_| g.iter().any(|g| g[2] != 0));
    let (b, r) = std::thread::scope(|s| {
        let r = s.spawn(|| prev.map(split));
        (split(p), r.join().unwrap())
    });
    correct(p, &b, r.as_deref(), st, g);
}

/// 帯域ごとに、0 でない重みの印 1 バイトと重み。
pub fn write(g: &Gains, o: &mut Vec<u8>) {
    for g in g {
        o.push((0..3).map(|i| ((g[i] != 0) as u8) << i).sum());
        o.extend(g.iter().filter(|v| **v != 0).map(|&v| (v + 16) as u8));
    }
}

pub fn read(b: &[u8], p: &mut usize) -> Option<Gains> {
    let mut g = [[0; 3]; NB];
    for g in &mut g {
        let m = *b.get(*p)?;
        *p += 1;
        for (i, g) in g.iter_mut().enumerate() {
            if m >> i & 1 != 0 {
                *g = ((*b.get(*p)? & 31) as i8 - 16).max(-15);
                *p += 1;
            }
        }
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tex(w: usize, h: usize) -> Plane {
        let mut p = Plane::new(w, h, 0);
        for (i, v) in p.v.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            *v = (400 + 3 * x + 150 * (((x / 7 + y / 5) % 2) as usize) + (i * 7919 + i * i * 31) % 37) as i16;
        }
        p
    }
    #[test]
    fn reconstructs() {
        // 帯域画像をそのまま合成すると、端を除いて元に戻る
        let p = tex(96, 64);
        let b = split(&p);
        let mut o = Plane::new(96, 64, 512);
        merge(&b, &mut o);
        for y in 24..40 {
            for x in 24..72 {
                assert!((o.at(x, y) - p.at(x, y)).abs() <= 1, "{x} {y}: {} {}", o.at(x, y), p.at(x, y));
            }
        }
    }
    #[test]
    fn sharpens_blur_and_matches_decoder() {
        let o = tex(96, 64);
        let mut f = o.clone();
        for y in 0..64 {
            for x in 1..95 {
                f.v[y * 96 + x] = ((o.at(x - 1, y) + 2 * o.at(x, y) + o.at(x + 1, y)) / 4) as i16;
            }
        }
        let sse = |a: &Plane| a.v.iter().zip(&o.v).map(|(a, b)| (*a as i64 - *b as i64).pow(2)).sum::<i64>();
        let (mut a, e) = (f.clone(), sse(&f));
        let g = fit(&mut a, &o, Some(&f), 256, 1.0).unwrap();
        assert!(sse(&a) * 10 < e * 8, "{} {e}", sse(&a));
        let mut b = vec![];
        write(&g, &mut b);
        let r = read(&b, &mut 0).unwrap();
        assert_eq!(r, g);
        let mut d = f.clone();
        apply(&mut d, Some(&f), 256, &r);
        assert!(d.v == a.v);
    }
}
