//! 予測: 「参照元 → 変換器 → 重み付き和」。
//!  イントラ: 参照元 = 周囲の復号済み画素。変換器 = 平均 / 距離の重み / 方向延長 (線の両端の重み付き和)
//!  インター: 参照元 = 前のフレーム。変換器 = 平行移動 (1/4 画素)
use crate::frame::{Plane, MAXV};
use std::sync::OnceLock;

/// 0 = 平均, 1 = 上と左の距離重み, 2 = 全周の距離重み (Shepard 補間), 3.. = 33 方向
pub const NMODE: usize = 3 + 33;
pub const MODE_INTER: u8 = NMODE as u8;

const TAN: [i32; 9] = [0, 101, 204, 311, 424, 547, 684, 840, 1024];
const COT: [i32; 9] = [0, 10397, 5148, 3376, 2472, 1916, 1533, 1248, 1024];

/// ブロックの周囲の画素。`corner` を中心に、前半が左 (下から上)、後半が上 (左から右)。
pub struct Border {
    pub v: Vec<i32>,
    pub s: Vec<i32>, // [1 2 1] で平滑化したもの
    pub corner: usize,
    pub any: bool,
}

/// `ok(x, y)`: その画素が復号済みか (画面の外は false)。
pub fn border(p: &Plane, x: usize, y: usize, w: usize, h: usize, unit: usize, ok: impl Fn(i32, i32) -> bool) -> Border {
    let e = w + h;
    let mut v = vec![-1i32; 2 * e + 1];
    let (x, y) = (x as i32, y as i32);
    let mut i = 0;
    while i < e {
        if ok(x - 1, y + i as i32) {
            for k in i..(i + unit).min(e) {
                v[e - 1 - k] = p.at((x - 1) as usize, y as usize + k);
            }
        }
        if ok(x + i as i32, y - 1) {
            for k in i..(i + unit).min(e) {
                v[e + 1 + k] = p.at(x as usize + k, (y - 1) as usize);
            }
        }
        i += unit;
    }
    if ok(x - 1, y - 1) {
        v[e] = p.at((x - 1) as usize, (y - 1) as usize);
    }
    let any = match v.iter().position(|&a| a >= 0) {
        Some(f) => {
            let mut l = v[f];
            for a in &mut v {
                if *a < 0 { *a = l } else { l = *a }
            }
            true
        }
        None => {
            v.fill((MAXV + 1) / 2);
            false
        }
    };
    let n = v.len();
    let s = (0..n).map(|i| (v[i.saturating_sub(1)] + 2 * v[i] + v[(i + 1).min(n - 1)] + 2) >> 2).collect();
    Border { v, s, corner: e, any }
}

/// Shepard 補間の重み: 周囲を 16 点に平均し、1/d^2 で重み付けする。大きさごとに一度だけ作る。
fn shepard(w: usize, h: usize) -> &'static Vec<u16> {
    static T: OnceLock<Vec<OnceLock<Vec<u16>>>> = OnceLock::new();
    let t = T.get_or_init(|| (0..49).map(|_| OnceLock::new()).collect());
    let (lw, lh) = (w.trailing_zeros() as usize - 2, h.trailing_zeros() as usize - 2);
    t[lh * 7 + lw].get_or_init(|| {
        let mut o = Vec::with_capacity(w * h * 16);
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let mut a = [0i64; 16];
                for (i, a) in a.iter_mut().enumerate() {
                    // 点の座標 (8 倍)。0..8: 左 (下から上)、8..16: 上 (左から右)
                    let (px, py) = if i < 8 {
                        (-8, (15 - 2 * i as i64) * h as i64 / 2)
                    } else {
                        ((2 * (i as i64 - 8) + 1) * w as i64 / 2, -8)
                    };
                    let (dx, dy) = (8 * x + 4 - px, 8 * y + 4 - py);
                    *a = (1i64 << 40) / (dx * dx + dy * dy);
                }
                let s: i64 = a.iter().sum();
                let mut left = 4096i64;
                for (i, v) in a.iter().enumerate() {
                    let k = if i == 15 { left } else { (v * 4096 / s).min(left) };
                    left -= k;
                    o.push(k as u16);
                }
            }
        }
        o
    })
}

pub fn intra(mode: usize, b: &Border, w: usize, h: usize, out: &mut Vec<i32>) {
    out.clear();
    out.resize(w * h, 0);
    let c = b.corner;
    match mode {
        0 => {
            let s: i32 = b.v[c - h..c].iter().sum::<i32>() * w as i32 + b.v[c + 1..=c + w].iter().sum::<i32>() * h as i32;
            let n = 2 * (w * h) as i32;
            out.fill((s + n / 2) / n);
        }
        1 => {
            for y in 0..h {
                let l = b.s[c - 1 - y];
                for x in 0..w {
                    let t = b.s[c + 1 + x];
                    let n = (x + y + 2) as i32;
                    out[y * w + x] = (t * (x as i32 + 1) + l * (y as i32 + 1) + n / 2) / n;
                }
            }
        }
        2 => {
            let mut a = [0i32; 16];
            for i in 0..8 {
                let (l, t) = (h / 8, w / 8);
                let avg = |s: usize, n: usize| if n == 0 { b.s[s] } else { (b.v[s..s + n].iter().sum::<i32>() + n as i32 / 2) / n as i32 };
                a[i] = avg(c - h + i * h / 8, l);
                a[8 + i] = avg(c + 1 + i * w / 8, t);
            }
            for (o, k) in out.iter_mut().zip(shepard(w, h).chunks_exact(16)) {
                let mut s = 2048;
                for i in 0..16 {
                    s += k[i] as i32 * a[i];
                }
                *o = s >> 12;
            }
        }
        _ => angular(mode - 3, b, w, h, out),
    }
}

/// 方向 k (0..=32): 参照元へ向かう向きが、左下 45 度 (0) → 左 (8) → 左上 (16) → 上 (24) → 右上 (32)。
fn angular(k: usize, b: &Border, w: usize, h: usize, out: &mut [i32]) {
    let c = b.corner as i32;
    let r = if w * h >= 256 && k % 8 != 0 { &b.s } else { &b.v };
    let get = |pos: i32| -> i32 {
        // pos: Q10 の並びの位置
        let i = (pos >> 10) as usize;
        let f = pos & 1023;
        let n = r.len() - 1;
        (r[i.min(n)] * (1024 - f) + r[(i + 1).min(n)] * f + 512) >> 10
    };
    let hor = k <= 16;
    let d = if hor { 8 - k as i32 } else { k as i32 - 24 }; // 正: 線の反対側の端も使える
    let (tan, cot) = (TAN[d.unsigned_abs() as usize], COT[d.unsigned_abs() as usize]);
    // 主となる辺からの距離 p (1..)、辺に沿った位置 q。横方向と縦方向は対称なので 1 つの式で扱う
    let (np, nq) = if hor { (w, h) } else { (h, w) };
    let sgn = if hor { -1 } else { 1 };
    for p in 0..np {
        let off = tan * (p as i32 + 1);
        for q in 0..nq {
            let v = if d == 0 {
                r[(c + sgn * (1 + q as i32)) as usize]
            } else if d > 0 {
                let a = get((c << 10) + sgn * (((1 + q as i32) << 10) + off));
                // 反対側の端: もう一方の辺と交わる所
                let o = get((c << 10) - sgn * (((1 + p as i32) << 10) + ((q as i32 + 1) * cot)).min(c << 10));
                // 線に沿った距離の比で重み付け
                let da = (p as i32 + 1) * tan;
                let db = (q as i32 + 1) << 10;
                let t = da + db;
                ((a as i64 * db as i64 + o as i64 * da as i64 + (t / 2) as i64) / t as i64) as i32
            } else {
                let pos = ((1 + q as i32) << 10) - off;
                if pos >= 0 {
                    get((c << 10) + sgn * pos)
                } else {
                    let o = ((1 + p as i32) << 10) - (q as i32 + 1) * cot;
                    get((c << 10) - sgn * o.max(0))
                }
            };
            if hor {
                out[q * w + p] = v;
            } else {
                out[p * w + q] = v;
            }
        }
    }
}

/// モードの向きの分類 (残差の文脈)。
pub fn dir_class(mode: u8) -> u8 {
    match mode {
        0..=2 => 0,
        MODE_INTER => 4,
        m => match m - 3 {
            5..=11 => 1,
            21..=27 => 2,
            _ => 3,
        },
    }
}

/// 色差: 周囲の (輝度, 色差) の組から、輝度の近さで重み付けした平均で予測する。
/// `yb`, `cb`: 周囲の輝度と色差 (同じ並び)、`yl`: ブロック内の輝度 (色差の解像度)。
pub fn luma_guided(yb: &[i32], cb: &[i32], yl: &[i32], out: &mut Vec<i32>) {
    // 周囲を高々 32 点に間引く
    let n = yb.len();
    let st = n.div_ceil(32);
    let pts: Vec<(i32, i32)> = (0..n / st).map(|i| (yb[i * st..(i + 1) * st].iter().sum::<i32>() / st as i32, cb[i * st..(i + 1) * st].iter().sum::<i32>() / st as i32)).collect();
    // 輝度の差 -> 重み (1 / (1 + (d/24)^2) に近い整数表)
    out.clear();
    let mut memo = vec![-1i32; MAXV as usize + 1];
    for &y in yl {
        let y = y.clamp(0, MAXV) as usize;
        if memo[y] < 0 {
            let (mut s, mut t) = (0i64, 0i64);
            for &(a, c) in &pts {
                let d = (a - y as i32) as i64;
                let k = 4096 * 576 / (576 + d * d) + 1;
                s += k * c as i64;
                t += k;
            }
            memo[y] = ((s + t / 2) / t.max(1)) as i32;
        }
        out.push(memo[y]);
    }
}

const LZ: [[i32; 6]; 4] = [[0, 0, 64, 0, 0, 0], [2, -9, 57, 18, -5, 1], [2, -10, 40, 40, -10, 2], [1, -5, 18, 57, -9, 2]];

/// 平行移動 (輝度 1/4 画素、色差は 1/8 画素を双線形)。画面の外は端の値。
pub fn motion(r: &Plane, x: usize, y: usize, w: usize, h: usize, mv: (i32, i32), chroma: bool, out: &mut Vec<i32>) {
    out.clear();
    if chroma {
        let (fx, fy) = (mv.0 & 7, mv.1 & 7);
        let (bx, by) = (x as i32 + (mv.0 >> 3), y as i32 + (mv.1 >> 3));
        for j in 0..h as i32 {
            for i in 0..w as i32 {
                let g = |a, b| r.clamped(bx + i + a, by + j + b);
                out.push(((8 - fy) * ((8 - fx) * g(0, 0) + fx * g(1, 0)) + fy * ((8 - fx) * g(0, 1) + fx * g(1, 1)) + 32) >> 6);
            }
        }
        return;
    }
    let (kx, ky) = (&LZ[(mv.0 & 3) as usize], &LZ[(mv.1 & 3) as usize]);
    let (bx, by) = (x as i32 + (mv.0 >> 2), y as i32 + (mv.1 >> 2));
    let mut t = vec![0i32; w * (h + 5)];
    for j in 0..h as i32 + 5 {
        let yy = (by + j - 2).clamp(0, r.h as i32 - 1) as usize;
        let row = &r.v[yy * r.w..(yy + 1) * r.w];
        let o = &mut t[j as usize * w..(j as usize + 1) * w];
        for (i, o) in o.iter_mut().enumerate() {
            let xx = bx + i as i32;
            *o = if mv.0 & 3 == 0 {
                row[xx.clamp(0, r.w as i32 - 1) as usize] as i32 * 64
            } else {
                (0..6).map(|k| kx[k as usize] * row[(xx + k - 2).clamp(0, r.w as i32 - 1) as usize] as i32).sum()
            };
        }
    }
    for j in 0..h {
        for i in 0..w {
            let s: i32 = (0..6).map(|k| ky[k] * t[(j + k) * w + i]).sum();
            out.push(((s + 2048) >> 12).clamp(0, MAXV));
        }
    }
}
