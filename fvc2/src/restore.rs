//! フレームごとに係数を送る点対称の線形フィルター (最小二乗)。デブロックの後に掛け、ぼけた輪郭や雑音を戻す。
use crate::fast::par_chunks;
use crate::frame::{Frame, Plane, MAXV};

/// 半径 3 の菱形の片側。反対側は同じ係数を使う。(dy, dx)
pub const TAPS: [(i32, i32); 12] = [(0, 1), (0, 2), (0, 3), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, -1), (2, 0), (2, 1), (3, 0)];
pub const N: usize = TAPS.len();
/// 係数の小数ビット数と、値の範囲
const Q: i32 = 7;
const LIM: i32 = 63;
pub const R: usize = 3;

/// 面ごとの係数 (1/128 単位)。None なら掛けない。
pub type Taps = [Option<[i8; N]>; 3];

/// 端を延長した平面。
pub struct Padded {
    pub s: usize,
    pub v: Vec<i16>,
}

pub fn pad(p: &Plane) -> Padded {
    let s = p.w + 2 * R;
    let mut v = Vec::with_capacity(s * (p.h + 2 * R));
    for y in 0..p.h + 2 * R {
        let y = y.saturating_sub(R).min(p.h - 1);
        let r = &p.v[y * p.w..][..p.w];
        v.extend([r[0]; R]);
        v.extend_from_slice(r);
        v.extend([r[p.w - 1]; R]);
    }
    Padded { s, v }
}

crate::predict::simd! {
/// 1 行分の、係数 k 番目の入力 (向かい合う 2 画素の和 - 中央の 2 倍)。
pub fn pairs(c: &[i16], a: &[i16], b: &[i16], o: &mut [i16]) {
    for (((o, c), a), b) in o.iter_mut().zip(c).zip(a).zip(b) {
        *o = a + b - 2 * c;
    }
}
}

crate::predict::simd! {
pub fn accumulate(acc: &mut [i32], t: &[i16], k: i32) {
    for (a, t) in acc.iter_mut().zip(t) {
        *a += *t as i32 * k;
    }
}
}

crate::predict::simd! {
pub fn dot(a: &[i16], b: &[i16]) -> i64 {
    let mut s = 0i64;
    for (a, b) in a.chunks(256).zip(b.chunks(256)) {
        // |値| < 4096 なので 256 個の和は 32 ビットに収まらないことがある。i32 の範囲に落として足す
        s += a.iter().zip(b).map(|(a, b)| (*a as i32 * *b as i32) >> 4).sum::<i32>() as i64;
    }
    s
}
}

/// 行 y の全タップの入力を `t` に並べる。
fn row(p: &Padded, w: usize, y: usize, t: &mut [i16]) {
    let at = |dy: i32, dx: i32| &p.v[((y + R) as i32 + dy) as usize * p.s + (R as i32 + dx) as usize..][..w];
    for (o, &(dy, dx)) in t.chunks_exact_mut(w).zip(&TAPS) {
        pairs(at(0, 0), at(dy, dx), at(-dy, -dx), o);
    }
}

pub fn apply(f: &mut Frame, taps: &Taps) {
    for (p, k) in f.p.iter_mut().zip(taps) {
        let Some(k) = k else { continue };
        let src = pad(p);
        let w = p.w;
        par_chunks(&mut p.v, w * 16, |i, rows| {
            let mut t = vec![0i16; w * N];
            let mut acc = vec![0i32; w];
            for (j, r) in rows.chunks_mut(w).enumerate() {
                row(&src, w, i * 16 + j, &mut t);
                acc.fill(1 << (Q - 1));
                for (t, &k) in t.chunks_exact(w).zip(k) {
                    if k != 0 {
                        accumulate(&mut acc, t, k as i32);
                    }
                }
                for (r, a) in r.iter_mut().zip(&acc) {
                    *r = (*r as i32 + (a >> Q)).clamp(0, MAXV) as i16;
                }
            }
        });
    }
}

/// 原画に近づく係数を求める。得になる面だけ Some。`lam`: 面ごとの、1 ビットあたりの歪み (10 ビット画素の二乗)。
pub fn fit(f: &Frame, org: &Frame, lam: [f32; 3]) -> Taps {
    let mut out = [None; 3];
    for pl in 0..3 {
        let (p, o) = (&f.p[pl], &org.p[pl]);
        let (w, h) = (p.w, p.h);
        let src = pad(p);
        // 輝度は 1 行おきに調べる
        let sk = if pl == 0 { 2 } else { 1 };
        const M: usize = N * N + N;
        let mut st = vec![[0i64; M]; h.div_ceil(16)];
        par_chunks(&mut st, 1, |i, s| {
            let mut t = vec![0i16; w * N];
            let mut e = vec![0i16; w];
            for y in (i * 16..(i * 16 + 16).min(h)).step_by(sk) {
                row(&src, w, y, &mut t);
                for ((e, a), b) in e.iter_mut().zip(&o.v[y * w..]).zip(&p.v[y * w..]) {
                    *e = a - b;
                }
                for a in 0..N {
                    let ta = &t[a * w..][..w];
                    for b in a..N {
                        s[0][a * N + b] += dot(ta, &t[b * w..][..w]);
                    }
                    s[0][N * N + a] += dot(ta, &e);
                }
            }
        });
        let mut a = [0f64; N * N];
        let mut b = [0f64; N];
        let scale = 16.0 * sk as f64;
        for i in 0..N {
            for j in i..N {
                let v = st.iter().map(|s| s[i * N + j]).sum::<i64>() as f64 * scale;
                a[i * N + j] = v;
                a[j * N + i] = v;
            }
            b[i] = st.iter().map(|s| s[N * N + i]).sum::<i64>() as f64 * scale;
        }
        let one = (1 << Q) as f64;
        // 誤差の減少量 - 符号量
        let gain = |k: &[i8; N]| -> f64 {
            let v = k.map(|v| v as f64 / one);
            let mut g = 0.0;
            for i in 0..N {
                g += 2.0 * v[i] * b[i] - (0..N).map(|j| v[i] * v[j] * a[i * N + j]).sum::<f64>();
            }
            g - lam[pl] as f64 * k.iter().map(|&v| tap_bits(v)).sum::<u32>() as f64
        };
        let Some(x) = solve(a, b, (w * h) as f64 * 0.1) else { continue };
        let mut k = x.map(|v| (v * one).round().clamp(-LIM as f64, LIM as f64) as i8);
        let mut best = gain(&k);
        // 量子化した値で座標ごとに改良
        for _ in 0..4 {
            let b0 = best;
            for i in 0..N {
                let v = k[i] as i32;
                for c in [0, v - 1, v + 1, v - 2, v + 2] {
                    if c.abs() <= LIM && c != k[i] as i32 {
                        let mut t = k;
                        t[i] = c as i8;
                        let g = gain(&t);
                        if g > best {
                            (best, k) = (g, t);
                        }
                    }
                }
            }
            if best <= b0 {
                break;
            }
        }
        if best > 0.0 && k != [0; N] {
            out[pl] = Some(k);
        }
    }
    out
}

/// 正定値の連立方程式 (コレスキー分解)。
pub fn solve(mut a: [f64; N * N], mut b: [f64; N], reg: f64) -> Option<[f64; N]> {
    for i in 0..N {
        a[i * N + i] += reg;
    }
    for i in 0..N {
        for j in 0..=i {
            let s = a[i * N + j] - (0..j).map(|k| a[i * N + k] * a[j * N + k]).sum::<f64>();
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                a[i * N + i] = s.sqrt();
            } else {
                a[i * N + j] = s / a[j * N + j];
            }
        }
    }
    for i in 0..N {
        b[i] = (b[i] - (0..i).map(|k| a[i * N + k] * b[k]).sum::<f64>()) / a[i * N + i];
    }
    for i in (0..N).rev() {
        b[i] = (b[i] - (i + 1..N).map(|k| a[k * N + i] * b[k]).sum::<f64>()) / a[i * N + i];
    }
    Some(b)
}

/// 係数 1 個: 2 進の指数 (0..=6) を 1 の並びで、続けて下位ビットと符号。
fn tap_bits(v: i8) -> u32 {
    let l = 32 - (v.unsigned_abs() as u32).leading_zeros();
    if l == 0 { 1 } else { 2 * l + 1 }
}

/// 係数をビット列にする: 面ごとの有無 3 ビットと係数。
pub fn write(t: &Taps) -> Vec<u8> {
    let mut bits: Vec<u8> = t.iter().map(|k| k.is_some() as u8).collect();
    for k in t.iter().flatten() {
        for &v in k {
            let m = v.unsigned_abs() as u32;
            let l = 32 - m.leading_zeros();
            bits.extend((0..l).map(|_| 1));
            bits.push(0);
            if l > 0 {
                bits.extend((0..l - 1).rev().map(|i| (m >> i & 1) as u8));
                bits.push((v < 0) as u8);
            }
        }
    }
    bits.chunks(8).map(|c| c.iter().enumerate().fold(0, |a, (i, b)| a | b << i)).collect()
}

/// 戻り値は (係数, 使ったバイト数)。
pub fn read(b: &[u8]) -> Result<(Taps, usize), String> {
    let mut i = 0;
    let mut bit = || -> Result<u32, String> {
        let v = b.get(i / 8).ok_or("truncated filter")? >> (i % 8) & 1;
        i += 1;
        Ok(v as u32)
    };
    let mut t: Taps = [None; 3];
    for k in t.iter_mut() {
        if bit()? != 0 {
            *k = Some([0; N]);
        }
    }
    for v in t.iter_mut().flatten().flatten() {
        let mut l = 0;
        while bit()? != 0 {
            l += 1;
            if l > 6 {
                return Err("corrupt filter".into());
            }
        }
        if l > 0 {
            let mut m = 1;
            for _ in 1..l {
                m = m << 1 | bit()? as i32;
            }
            *v = if bit()? != 0 { -m } else { m } as i8;
        }
    }
    Ok((t, i.div_ceil(8)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn taps_roundtrip() {
        let mut a = [0i8; N];
        for (i, v) in a.iter_mut().enumerate() {
            *v = [0, 1, -1, 63, -63, 7, -8, 2, 0, 31, -32, 5][i];
        }
        for t in [[None; 3], [Some(a), None, Some([0; N])], [Some(a); 3]] {
            let b = write(&t);
            assert_eq!(read(&b).unwrap(), (t, b.len()));
        }
    }

    #[test]
    fn restores_blur() {
        // ぼかした画像に掛けると原画に近づく
        let (w, h) = (64, 64);
        let mut o = Frame::new(w, h);
        for (i, v) in o.p[0].v.iter_mut().enumerate() {
            *v = 300 + ((i * 7919 + i * i * 31) % 211) as i16;
        }
        let mut f = o.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                f.p[0].v[y * w + x] = ((o.p[0].at(x - 1, y) + o.p[0].at(x + 1, y) + 6 * o.p[0].at(x, y)) / 8) as i16;
            }
        }
        let sse = |f: &Frame| f.p[0].v.iter().zip(&o.p[0].v).map(|(a, b)| (*a as i64 - *b as i64).pow(2)).sum::<i64>();
        let t = fit(&f, &o, [1.0; 3]);
        let e = sse(&f);
        apply(&mut f, &t);
        assert!(sse(&f) * 3 < e);
    }
}
