//! 場所の形で係数を選ぶ固定フィルター (動画の輝度)。4x4 ごとに輪郭の向きと強さを復元画像から測り、
//! 残差の有無、フレームの種類と合わせて、学習済みの点対称フィルターの 1 つを選ぶ。係数は送らない。
use crate::fast::par_chunks;
use crate::frame::{Plane, MAXV};
use crate::model::Units;
use crate::predict::MODE_INTER;
use crate::restore::{pad, solve, Padded, N, R, TAPS};
use std::sync::{Mutex, OnceLock};

/// 強さの段数と向きの種類。向き: 0 = はっきりしない, 1 = 横に変化, 2 = 縦に変化, 3 / 4 = 斜め
const LEVELS: usize = 8;
const DIRS: usize = 5;
/// (I / P, B) x (残差なし, あり) x 強さ x 向き
pub const NCLASS: usize = 4 * LEVELS * DIRS;
const Q: i32 = 8;

type Table = Vec<[i8; N]>;

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let b = std::env::var_os("FVC2_SHAPE").and_then(|p| std::fs::read(p).ok()).unwrap_or_else(|| include_bytes!("shape.bin").to_vec());
        let mut t: Table = b.chunks_exact(N).map(|c| std::array::from_fn(|i| c[i] as i8)).collect();
        t.resize(NCLASS, [0; N]);
        t
    })
}

crate::predict::simd! {
/// 1 行の 4x4 の並びについて、4 方向の傾きの和。`r`: 上の行から順に 6 行 (左右に 1 画素以上の余白を含む)
pub fn grads(v: &[i16], s: usize, o: usize, g: &mut [[i32; 4]]) {
    for y in 0..4 {
        let a = &v[o + y * s - s - 1..];
        let b = &v[o + y * s - 1..];
        let c = &v[o + y * s + s - 1..];
        for (i, g) in g.iter_mut().enumerate() {
            let k = i * 4;
            let (a, b, c) = (&a[k..k + 6], &b[k..k + 6], &c[k..k + 6]);
            for x in 0..4 {
                g[0] += (b[x + 2] as i32 - b[x] as i32).abs();
                g[1] += (c[x + 1] as i32 - a[x + 1] as i32).abs();
                g[2] += (c[x + 2] as i32 - a[x] as i32).abs();
                g[3] += (c[x] as i32 - a[x + 2] as i32).abs();
            }
        }
    }
}
}

/// 4x4 ごとの種類。
fn classes(src: &Padded, w: usize, h: usize, un: &Units, st: i32, b: bool) -> Vec<u8> {
    let (cw, ch) = (w / 4, h / 4);
    let mut g = vec![[0i32; 4]; cw * ch];
    par_chunks(&mut g, cw * 4, |k, rows| {
        for (j, r) in rows.chunks_mut(cw).enumerate() {
            grads(&src.v, src.s, ((k * 4 + j) * 4 + R) * src.s + R, r);
        }
    });
    let mut out = vec![0u8; cw * ch];
    par_chunks(&mut out, cw * 4, |k, rows| {
        for (j, r) in rows.chunks_mut(cw).enumerate() {
            let y = k * 4 + j;
            let row = |y: usize| &g[y * cw..][..cw];
            let (ga, gb, gc) = (row(y.saturating_sub(1)), row(y), row((y + 1).min(ch - 1)));
            for (x, o) in r.iter_mut().enumerate() {
                let (l, m) = (x.saturating_sub(1), (x + 1).min(cw - 1));
                // 1-2-1 の重み。合計 16 x 16 画素分
                let s: [i64; 4] = std::array::from_fn(|i| (ga[l][i] + ga[m][i] + gc[l][i] + gc[m][i] + 2 * (ga[x][i] + gc[x][i] + gb[l][i] + gb[m][i]) + 4 * gb[x][i]) as i64);
                // 1 画素あたりの傾きと量子化幅の比 (st は 1/16 単位) を 1/100 単位に
                let act = (s[0] + s[1]) * 1600 / (256 * st as i64);
                let lv = [12, 30, 60, 100, 160, 280, 500].iter().filter(|&&t| act >= t).count();
                let (a, b0) = (s[0].max(s[1]), s[0].min(s[1]) + 1);
                let (c, d) = (s[2].max(s[3]), s[2].min(s[3]) + 1);
                let dir = if a * d > c * b0 {
                    if 2 * a < 3 * b0 { 0 } else if s[0] > s[1] { 1 } else { 2 }
                } else if 2 * c < 3 * d {
                    0
                } else if s[2] > s[3] {
                    3
                } else {
                    4
                };
                let u = &un.v[(y / 2).min(un.h - 1) * un.w + (x / 2).min(un.w - 1)];
                let coef = (u.mode != MODE_INTER || u.nb[0] > 0) as usize;
                *o = (((b as usize * 2 + coef) * LEVELS + lv) * DIRS + dir) as u8;
            }
        }
    });
    out
}

/// 隣との差を抑える幅。量子化幅の 5/8 (輪郭をまたぐ画素を混ぜない)
fn limit(st: i32) -> i16 {
    (st * 5 / 128).clamp(2, 2000) as i16
}

crate::predict::simd! {
/// 向かい合う 2 画素の、中央との差を抑えた和。
pub fn clipped(c: &[i16], a: &[i16], b: &[i16], l: i16, o: &mut [i16]) {
    for (((o, c), a), b) in o.iter_mut().zip(c).zip(a).zip(b) {
        *o = (a - c).clamp(-l, l) + (b - c).clamp(-l, l);
    }
}
}

fn row(p: &Padded, w: usize, y: usize, l: i16, t: &mut [i16]) {
    let at = |dy: i32, dx: i32| &p.v[((y + R) as i32 + dy) as usize * p.s + (R as i32 + dx) as usize..][..w];
    for (o, &(dy, dx)) in t.chunks_exact_mut(w).zip(&TAPS) {
        clipped(at(0, 0), at(dy, dx), at(-dy, -dx), l, o);
    }
}

crate::predict::simd! {
/// 1 行の適用。`t`: 全タップの入力、`cls`: 4 画素ごとの種類
pub fn mix_row(t: &[i16], cls: &[u8], tb: &[[i8; N]], w: usize, r: &mut [i16]) {
    for (x, (r, &c)) in r.chunks_exact_mut(4).zip(cls).enumerate() {
        let k = &tb[c as usize];
        let mut a = [1i32 << (Q - 1); 4];
        for (j, &k) in k.iter().enumerate() {
            let t = &t[j * w + x * 4..][..4];
            for i in 0..4 {
                a[i] += t[i] as i32 * k as i32;
            }
        }
        for i in 0..4 {
            r[i] = (r[i] as i32 + (a[i] >> Q)).clamp(0, MAXV as i32) as i16;
        }
    }
}
}

/// 残差のない所とある所それぞれで、掛けるか
pub type Pick = [bool; 2];

/// 種類から、残差の有無
fn group(c: usize) -> usize {
    c / (LEVELS * DIRS) % 2
}

/// `st`: 量子化幅 (`residual::step`)、`b`: B フレームか
pub fn apply(p: &mut Plane, un: &Units, st: i32, b: bool, pick: Pick) {
    let src = pad(p);
    let cls = classes(&src, p.w, p.h, un, st, b);
    run(p, &src, &cls, st, pick);
}

fn run(p: &mut Plane, src: &Padded, cls: &[u8], st: i32, pick: Pick) {
    let w = p.w;
    let tb: Vec<[i8; N]> = (0..NCLASS).map(|c| if pick[group(c)] { table()[c] } else { [0; N] }).collect();
    let l = limit(st);
    par_chunks(&mut p.v, w * 16, |i, rows| {
        let mut t = vec![0i16; w * N];
        for (j, r) in rows.chunks_mut(w).enumerate() {
            let y = i * 16 + j;
            row(src, w, y, l, &mut t);
            mix_row(&t, &cls[y / 4 * (w / 4)..], &tb, w, r);
        }
    });
}

const M: usize = N * (N + 1) / 2 + N;

/// 種類ごとの正規方程式。上三角の積和と、原画との差との積和
#[derive(Clone)]
pub struct Stats(Vec<[f64; M]>);

/// Some の間、符号化したフレームの統計をためる (`train-shape`)。
pub static STATS: Mutex<Option<Vec<Stats>>> = Mutex::new(None);

crate::predict::simd! {
/// 1 行分の積和を種類ごとに足す。
fn gather(t: &[i16], e: &[i16], cls: &[u8], w: usize, s: &mut [[i64; M]]) {
    for (x, &c) in cls.iter().enumerate() {
        let s = &mut s[c as usize];
        let at = |i: usize| -> [i32; 4] { let t = &t[i * w + x * 4..][..4]; [t[0] as i32, t[1] as i32, t[2] as i32, t[3] as i32] };
        let v: [[i32; 4]; N] = std::array::from_fn(at);
        let e = &e[x * 4..][..4];
        let mut k = 0;
        for i in 0..N {
            for j in i..N {
                s[k] += (v[i][0] * v[j][0] + v[i][1] * v[j][1] + v[i][2] * v[j][2] + v[i][3] * v[j][3]) as i64;
                k += 1;
            }
        }
        for i in 0..N {
            s[k + i] += (v[i][0] * e[0] as i32 + v[i][1] * e[1] as i32 + v[i][2] * e[2] as i32 + v[i][3] * e[3] as i32) as i64;
        }
    }
}
}

/// 4 行に 1 行ずつ調べた統計。量子化幅の二乗で割り、qp によらず同じ重みにする。
fn stats(p: &Plane, org: &Plane, src: &Padded, cls: &[u8], st: i32) -> Stats {
    let (w, h) = (p.w, p.h);
    let l = limit(st);
    let mut part = vec![vec![]; h.div_ceil(64)];
    par_chunks(&mut part, 1, |i, o| {
        let mut s = vec![[0i64; M]; NCLASS];
        let (mut t, mut e) = (vec![0i16; w * N], vec![0i16; w]);
        for y in (i * 64..(i * 64 + 64).min(h)).step_by(4) {
            let y = y + (y / 4) % 4; // 4x4 の中の行を順に変える
            row(src, w, y, l, &mut t);
            e.iter_mut().zip(&org.v[y * w..]).zip(&p.v[y * w..]).for_each(|((e, a), b)| *e = a - b);
            gather(&t, &e, &cls[y / 4 * (w / 4)..][..w / 4], w, &mut s);
        }
        o[0] = s;
    });
    let sf = 256.0 / (st as f64 * st as f64);
    Stats((0..NCLASS).map(|c| std::array::from_fn(|i| part.iter().map(|p| p[c][i]).sum::<i64>() as f64 * sf)).collect())
}

/// 係数 k を掛けたときの、二乗誤差の減少量。
fn gain(s: &[f64; M], k: &[i8; N]) -> f64 {
    let v = k.map(|v| v as f64 / (1 << Q) as f64);
    let (mut g, mut n) = (0.0, 0);
    for i in 0..N {
        g += 2.0 * v[i] * s[M - N + i];
        for j in i..N {
            g -= v[i] * v[j] * s[n] * if i == j { 1.0 } else { 2.0 };
            n += 1;
        }
    }
    g
}

/// 原画に近づく所にだけ掛ける。
pub fn fit(p: &mut Plane, org: &Plane, un: &Units, st: i32, b: bool) -> Pick {
    let src = pad(p);
    let cls = classes(&src, p.w, p.h, un, st, b);
    let s = stats(p, org, &src, &cls, st);
    let pick = [0, 1].map(|g| (0..NCLASS).filter(|&c| group(c) == g).map(|c| gain(&s.0[c], &table()[c])).sum::<f64>() > 0.0);
    if pick != [false; 2] {
        run(p, &src, &cls, st, pick);
    }
    if let Some(g) = STATS.lock().unwrap().as_mut() {
        g.push(s);
    }
    pick
}

/// 種類ごとの最小二乗で係数表を求める。
pub fn learn(all: &[Stats]) -> Vec<u8> {
    (0..NCLASS)
        .flat_map(|c| {
            let mut s = [0f64; M];
            all.iter().for_each(|f| s.iter_mut().zip(&f.0[c]).for_each(|(a, b)| *a += b));
            let (mut a, mut k) = ([0.0; N * N], 0);
            for i in 0..N {
                for j in i..N {
                    (a[i * N + j], a[j * N + i]) = (s[k], s[k]);
                    k += 1;
                }
            }
            let b: [f64; N] = std::array::from_fn(|i| s[M - N + i]);
            solve(a, b, 100.0).unwrap_or([0.0; N]).map(|v| (v * (1 << Q) as f64).round().clamp(-127.0, 127.0) as i8 as u8)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flat_stays_flat() {
        // 平らな面は変わらず、値の範囲も越えない
        for v in [0, 500, MAXV as i16] {
            let mut p = crate::frame::Frame::new(64, 32).p[0].clone();
            p.v.fill(v);
            apply(&mut p, &Units::new(64, 32), 400, true, [true; 2]);
            assert!(p.v.iter().all(|&a| a == v));
        }
    }
}
