//! 予測: 「参照元 → 変換器 → 重み付き和」。
//!  イントラ: 参照元 = 周囲の復号済み画素。変換器 = 平均 / 距離の重み / 方向延長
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
    let r = if w * h >= 256 && k % 8 != 0 { &b.s } else { &b.v };
    let hor = k <= 16;
    let d = if hor { 8 - k as i32 } else { k as i32 - 24 };
    // 主となる辺からの距離 p (1..)、辺に沿った位置 q。横方向は並びを反転して縦方向と同じ式で扱う
    let n = r.len();
    let mut small = [0i32; 136];
    let mut big;
    let line = if n < 136 { &mut small[..n + 1] } else { big = vec![0; n + 1]; &mut big[..] };
    if hor {
        for (a, b) in line.iter_mut().zip(r.iter().rev()) {
            *a = *b;
        }
    } else {
        line[..n].copy_from_slice(r);
    }
    line[n] = line[n - 1];
    let c = if hor { n - 1 - b.corner } else { b.corner };
    if hor {
        thread_local!(static T: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(vec![]) });
        T.with_borrow_mut(|t| {
            if t.len() < w * h {
                t.resize(w * h, 0);
            }
            angular_lines(line, c, d, w, h, &mut t[..w * h]);
            for (y, o) in out.chunks_exact_mut(w).enumerate() {
                for (o, t) in o.iter_mut().zip(t[y..].iter().step_by(h)) {
                    *o = *t;
                }
            }
        });
    } else {
        angular_lines(line, c, d, h, w, out);
    }
}

simd! {
/// 1 行の中では参照位置の小数部が一定なので、2 点の補間を連続した並びにまとめて掛けられる。
pub fn angular_lines(r: &[i32], c: usize, d: i32, np: usize, nq: usize, out: &mut [i32]) {
    let (tan, cot) = (TAN[d.unsigned_abs() as usize], COT[d.unsigned_abs() as usize]);
    for (p, o) in out.chunks_exact_mut(nq).enumerate().take(np) {
        let off = if d >= 0 { tan } else { -tan } * (p as i32 + 1);
        // 反対側の辺を参照する個数
        let m = if d < 0 { (((-off + 1023) >> 10) - 1).clamp(0, nq as i32) as usize } else { 0 };
        for (q, o) in o[..m].iter_mut().enumerate() {
            let pos = ((c as i32) << 10) - (((1 + p as i32) << 10) - (q as i32 + 1) * cot).max(0);
            let (i, f) = ((pos >> 10) as usize, pos & 1023);
            *o = (r[i] * (1024 - f) + r[i + 1] * f + 512) >> 10;
        }
        let (i, f) = ((c as i32 + 1 + m as i32 + (off >> 10)) as usize, off & 1023);
        let l = nq - m;
        if l > 0 {
            for ((o, a), b) in o[m..].iter_mut().zip(&r[i..i + l]).zip(&r[i + 1..i + 1 + l]) {
                *o = (a * (1024 - f) + b * f + 512) >> 10;
            }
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

/// 輝度の 1/4 画素の補間 (Lanczos 4、和 64)
const LZ: [[i32; 8]; 4] = [[0, 0, 0, 64, 0, 0, 0, 0], [-1, 4, -10, 57, 18, -6, 2, 0], [-1, 4, -11, 40, 40, -11, 4, -1], [0, 2, -6, 18, 57, -10, 4, -1]];
/// Keys の 3 次畳み込み (a = -1/2)、1/8 画素、係数の和 128
const KEYS: [[i32; 4]; 8] = [
    [0, 128, 0, 0],
    [-6, 123, 12, -1],
    [-9, 111, 29, -3],
    [-9, 93, 50, -6],
    [-8, 72, 72, -8],
    [-6, 50, 93, -9],
    [-3, 29, 111, -9],
    [-1, 12, 123, -6],
];

/// 参照画像の外側に持つ余白 (輝度の画素数)。
pub const PAD: usize = 80;

/// 端の値で余白を付けた参照画像。
#[derive(Clone)]
pub struct RefPlane {
    pub s: usize,
    pub m: usize,
    pub w: usize,
    pub h: usize,
    pub v: Vec<i16>,
}

impl RefPlane {
    pub fn new(p: &Plane, m: usize) -> Self {
        let s = p.w + 2 * m;
        let mut v = Vec::with_capacity(s * (p.h + 2 * m));
        for y in 0..p.h + 2 * m {
            let yy = y.saturating_sub(m).min(p.h - 1);
            let r = &p.v[yy * p.w..(yy + 1) * p.w];
            v.extend(std::iter::repeat_n(r[0], m));
            v.extend_from_slice(r);
            v.extend(std::iter::repeat_n(r[p.w - 1], m));
        }
        RefPlane { s, m, w: p.w, h: p.h, v }
    }
    /// 余白の中に収まるように位置を制限した、(x, y) から始まる並びの先頭。
    #[inline]
    pub fn off(&self, x: i32, y: i32, w: usize, h: usize) -> usize {
        // 補間の分として 3 画素を残す
        let lim = |v: i32, n: usize, b: usize| (v + self.m as i32).clamp(3, (n + 2 * self.m - b) as i32 - 4) as usize;
        lim(y, self.h, h) * self.s + lim(x, self.w, w)
    }
}

#[derive(Clone)]
pub struct RefPic {
    pub p: [RefPlane; 3],
}

impl RefPic {
    /// 参照されないフレーム用。
    pub fn empty() -> Self {
        RefPic { p: std::array::from_fn(|_| RefPlane { s: 0, m: 0, w: 0, h: 0, v: vec![] }) }
    }
    pub fn new(f: &crate::frame::Frame) -> Self {
        let m = PAD;
        std::thread::scope(|s| {
            let c = [1, 2].map(|i| s.spawn(move || RefPlane::new(&f.p[i], m / 2)));
            let y = RefPlane::new(&f.p[0], m);
            let [u, v] = c.map(|t| t.join().unwrap());
            RefPic { p: [y, u, v] }
        })
    }
}

/// 同じ関数を AVX2 用にも作り、実行時に選ぶ (整数演算なので結果は同じ)。
macro_rules! simd {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $b:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        #[inline]
        $v fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            fn body($($a: $t),*) $(-> $r)? $b
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                fn wide($($a: $t),*) $(-> $r)? { body($($a),*) }
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
                    // SAFETY: 直前に命令の有無を確かめている
                    return unsafe { wide($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}
pub(crate) use simd;

simd! {
/// N タップの分離補間。`o` は最初のタップの位置。
pub fn interp(src: &[i16], s: usize, w: usize, h: usize, kx: &[i32], ky: &[i32], sh: u32, tmp: &mut Vec<i32>, out: &mut Vec<i32>) {
    let n = kx.len();
    out.clear();
    out.resize(w * h, 0);
    tmp.clear();
    tmp.resize(w * (h + n - 1), 0);
    for (j, t) in tmp.chunks_exact_mut(w).enumerate() {
        let r = &src[j * s..j * s + w + n - 1];
        for (k, &c) in kx.iter().enumerate() {
            if c != 0 {
                for (t, r) in t.iter_mut().zip(&r[k..k + w]) {
                    *t += c * *r as i32;
                }
            }
        }
    }
    let rnd = 1 << (sh - 1);
    for (j, o) in out.chunks_exact_mut(w).enumerate() {
        for (k, &c) in ky.iter().enumerate() {
            if c != 0 {
                for (o, t) in o.iter_mut().zip(&tmp[(j + k) * w..(j + k + 1) * w]) {
                    *o += c * *t;
                }
            }
        }
        for o in o {
            *o = ((*o + rnd) >> sh).clamp(0, MAXV);
        }
    }
}
}

simd! {
/// 原画 (幅 os) と予測の絶対差の和。
pub fn sad_pred(o: &[i16], os: usize, p: &[i32], w: usize) -> u32 {
    let mut s = 0u32;
    for (j, r) in p.chunks_exact(w).enumerate() {
        for (a, b) in o[j * os..j * os + w].iter().zip(r) {
            s += (*a as i32 - b).unsigned_abs();
        }
    }
    s
}
}

simd! {
/// 2 x 原画 - 予測
pub fn twice_minus(o: &[i16], os: usize, p: &[i32], w: usize, out: &mut [i16]) {
    for (j, (t, p)) in out.chunks_exact_mut(w).zip(p.chunks_exact(w)).enumerate() {
        for ((t, a), b) in t.iter_mut().zip(&o[j * os..j * os + w]).zip(p) {
            *t = (2 * *a as i32 - b) as i16;
        }
    }
}
}

simd! {
/// 差 = 原画 - 予測。戻り値は 2 乗和。
pub fn diff(o: &[i16], os: usize, p: &[i32], w: usize, out: &mut Vec<i32>) -> u64 {
    out.clear();
    let mut e = 0u64;
    for (j, r) in p.chunks_exact(w).enumerate() {
        let mut s = 0u32;
        out.extend(o[j * os..j * os + w].iter().zip(r).map(|(a, b)| *a as i32 - b));
        for d in &out[j * w..] {
            s += (d * d) as u32;
        }
        e += s as u64;
    }
    e
}
}

simd! {
/// 原画と予測の差の、8x8 アダマール変換の絶対値和 (直交変換の尺度)。
pub fn satd_pred(o: &[i16], os: usize, p: &[i32], w: usize) -> u32 {
    let h = p.len() / w;
    let mut s = 0u32;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            let mut b = [[0i32; 8]; 8];
            for j in 0..8 {
                let (a, q) = (&o[(y + j) * os + x..][..8], &p[(y + j) * w + x..][..8]);
                for i in 0..8 {
                    b[j][i] = a[i] as i32 - q[i];
                }
            }
            for _ in 0..2 {
                for st in [1usize, 2, 4] {
                    for k in 0..8 {
                        if k & st == 0 {
                            for i in 0..8 {
                                let (a, c) = (b[k][i], b[k + st][i]);
                                b[k][i] = a + c;
                                b[k + st][i] = a - c;
                            }
                        }
                    }
                }
                let t = b;
                for j in 0..8 {
                    for i in 0..8 {
                        b[j][i] = t[i][j];
                    }
                }
            }
            s += b.iter().flatten().map(|v| v.unsigned_abs()).sum::<u32>() >> 3;
        }
    }
    s
}
}

simd! {
/// 差分の、8x8 アダマール変換の絶対値和 (直交変換の尺度)。
pub fn satd(p: &[i32], w: usize) -> u32 {
    let h = p.len() / w;
    let mut s = 0u32;
    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            let mut b = [[0i32; 8]; 8];
            for j in 0..8 {
                b[j].copy_from_slice(&p[(y + j) * w + x..][..8]);
            }
            for _ in 0..2 {
                for st in [1usize, 2, 4] {
                    for k in 0..8 {
                        if k & st == 0 {
                            for i in 0..8 {
                                let (a, c) = (b[k][i], b[k + st][i]);
                                b[k][i] = a + c;
                                b[k + st][i] = a - c;
                            }
                        }
                    }
                }
                let t = b;
                for j in 0..8 {
                    for i in 0..8 {
                        b[j][i] = t[i][j];
                    }
                }
            }
            s += b.iter().flatten().map(|v| v.unsigned_abs()).sum::<u32>() >> 3;
        }
    }
    s
}
}

simd! {
/// 2 つの平面の間の絶対差の和。
pub fn sad(o: &[i16], os: usize, r: &[i16], rs: usize, w: usize, h: usize) -> u32 {
    let mut s = 0u32;
    for j in 0..h {
        for (a, b) in o[j * os..j * os + w].iter().zip(&r[j * rs..j * rs + w]) {
            s += (a.wrapping_sub(*b)).unsigned_abs() as u32;
        }
    }
    s
}
}

simd! {
/// 原画と、2 つの参照の平均との絶対差の和。
pub fn sad_avg(o: &[i16], os: usize, a: &[i16], b: &[i16], rs: usize, w: usize, h: usize) -> u32 {
    let mut s = 0u32;
    for j in 0..h {
        let (a, b) = (&a[j * rs..j * rs + w], &b[j * rs..j * rs + w]);
        for ((o, a), b) in o[j * os..j * os + w].iter().zip(a).zip(b) {
            s += (o - ((a + b + 1) >> 1)).unsigned_abs() as u32;
        }
    }
    s
}
}

simd! {
/// 半画素の 1 行: 横・縦・両方。`v` の (先頭 + o) がその行の先頭。
pub fn half_row(v: &[i16], s: usize, o: usize, t: &mut [i32], hh: &mut [i16], vv: &mut [i16], hv: &mut [i16]) {
    // 係数 [2, -10, 40, 40, -10, 2] / 64
    let f = |a: i32, b: i32, c: i32, d: i32, e: i32, g: i32| 2 * (a + g) - 10 * (b + e) + 40 * (c + d);
    let n = hh.len();
    let r: [&[i16]; 6] = std::array::from_fn(|k| &v[o + k * s - 2 * s..][..n]);
    let t = &mut t[..n];
    for i in 0..n {
        t[i] = f(r[0][i] as i32, r[1][i] as i32, r[2][i] as i32, r[3][i] as i32, r[4][i] as i32, r[5][i] as i32);
        vv[i] = ((t[i] + 32) >> 6).clamp(0, MAXV) as i16;
    }
    let c = r[2];
    for i in 2..n - 3 {
        hh[i] = ((f(c[i - 2] as i32, c[i - 1] as i32, c[i] as i32, c[i + 1] as i32, c[i + 2] as i32, c[i + 3] as i32) + 32) >> 6).clamp(0, MAXV) as i16;
        hv[i] = ((f(t[i - 2], t[i - 1], t[i], t[i + 1], t[i + 2], t[i + 3]) + 2048) >> 12).clamp(0, MAXV) as i16;
    }
}
}

/// 探索用の半画素画像 (横・縦・両方)。`RefPlane` と同じ並び。
pub fn half_planes(r: &RefPlane) -> [Vec<i16>; 3] {
    let mut o = [r.v.clone(), r.v.clone(), r.v.clone()];
    let rows = r.h + 2 * r.m;
    let [a, b, c] = &mut o;
    let k = 32 * r.s;
    let mut v: Vec<_> = a.chunks_mut(k).zip(b.chunks_mut(k)).zip(c.chunks_mut(k)).collect();
    crate::fast::par_chunks(&mut v, 1, |i, x| {
        let ((a, b), c) = &mut x[0];
        let mut t = vec![0; r.s];
        for (j, ((a, b), c)) in a.chunks_mut(r.s).zip(b.chunks_mut(r.s)).zip(c.chunks_mut(r.s)).enumerate() {
            let y = i * 32 + j;
            if y >= 2 && y + 3 < rows {
                half_row(&r.v, r.s, y * r.s, &mut t, a, b, c);
            }
        }
    });
    o
}

/// 16 タップ (Lanczos 8)、和 128。最初のタップは整数位置の 7 画素前。
const LZ_LONG: [[i32; 16]; 4] = [[0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, -2, 4, -7, 11, -22, 114, 38, -15, 9, -5, 3, -2, 1, 0], [0, 1, -3, 5, -8, 14, -26, 81, 81, -26, 14, -8, 5, -3, 1, 0], [0, 1, -2, 3, -5, 9, -15, 38, 114, -22, 11, -7, 4, -2, 1, 0]];

/// 4 タップ (Keys、輪郭の行き過ぎが小さい) か 16 タップ (細かい模様を保つ) による輝度の平行移動。
pub fn motion_taps(r: &RefPlane, x: usize, y: usize, w: usize, h: usize, mv: (i32, i32), long: bool, out: &mut Vec<i32>) {
    let (fx, fy) = ((mv.0 & 3) as usize, (mv.1 & 3) as usize);
    if fx == 0 && fy == 0 {
        return motion(r, x, y, w, h, mv, false, out);
    }
    let (px, py) = (x as i32 + (mv.0 >> 2), y as i32 + (mv.1 >> 2));
    thread_local!(static T: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(vec![]) });
    T.with_borrow_mut(|t| {
        if long {
            // 左上に 7 画素、右下に 8 画素が要る
            let o = r.off(px - 4, py - 4, w + 8, h + 8);
            interp(&r.v[o - 3 * r.s - 3..], r.s, w, h, &LZ_LONG[fx], &LZ_LONG[fy], 14, t, out)
        } else {
            let o = r.off(px, py, w, h);
            interp(&r.v[o - r.s - 1..], r.s, w, h, &KEYS[2 * fx], &KEYS[2 * fy], 14, t, out)
        }
    })
}

/// 辞書のフィルターによる輝度の平行移動。整数の位置でもフィルターを掛ける。
pub fn motion_dict(r: &RefPlane, x: usize, y: usize, w: usize, h: usize, mv: (i32, i32), f: &crate::dict::Set, out: &mut Vec<i32>) {
    let o = r.off(x as i32 + (mv.0 >> 2), y as i32 + (mv.1 >> 2), w, h);
    thread_local!(static T: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(vec![]) });
    T.with_borrow_mut(|t| interp(&r.v[o - 3 * r.s - 3..], r.s, w, h, &f[0][(mv.0 & 3) as usize], &f[1][(mv.1 & 3) as usize], 14, t, out));
}

/// 平行移動。`mv` は輝度の 1/4 画素 (色差では 1/8 画素) 単位。画面の外は端の値。
pub fn motion(r: &RefPlane, x: usize, y: usize, w: usize, h: usize, mv: (i32, i32), chroma: bool, out: &mut Vec<i32>) {
    let q = if chroma { 3 } else { 2 };
    let f = (1 << q) - 1;
    let o = r.off(x as i32 + (mv.0 >> q), y as i32 + (mv.1 >> q), w, h);
    let (fx, fy) = ((mv.0 & f) as usize, (mv.1 & f) as usize);
    if fx == 0 && fy == 0 {
        out.clear();
        for j in 0..h {
            out.extend(r.v[o + j * r.s..o + j * r.s + w].iter().map(|&v| v as i32));
        }
        return;
    }
    thread_local!(static T: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(vec![]) });
    T.with_borrow_mut(|t| {
        if chroma {
            interp(&r.v[o - r.s - 1..], r.s, w, h, &KEYS[fx], &KEYS[fy], 14, t, out)
        } else {
            interp(&r.v[o - 3 * r.s - 3..], r.s, w, h, &LZ[fx], &LZ[fy], 12, t, out)
        }
    })
}

/// 6 タップ、1/16 画素の補間係数 (和 64)。
pub const LZ16: [[i32; 6]; 16] = [
    [0, 0, 64, 0, 0, 0],
    [1, -3, 63, 4, -1, 0],
    [1, -5, 62, 8, -2, 0],
    [2, -7, 60, 12, -3, 0],
    [2, -9, 57, 18, -5, 1],
    [2, -9, 53, 23, -6, 1],
    [2, -9, 49, 28, -7, 1],
    [2, -9, 44, 34, -8, 1],
    [2, -10, 40, 40, -10, 2],
    [1, -8, 34, 44, -9, 2],
    [1, -7, 28, 49, -9, 2],
    [1, -6, 23, 53, -9, 2],
    [1, -5, 18, 57, -9, 2],
    [0, -3, 12, 60, -7, 2],
    [0, -2, 8, 62, -5, 1],
    [0, -1, 4, 63, -3, 1],
];

simd! {
/// 空間の平面が動いたときの画面上の変形 (1 次と 2 次の項) に従う予測。画素ごとに参照位置を求めて補間する。
/// (x, y): 面の画素座標、(cx, cy): 変形の中心 (輝度の画素座標)。
pub fn warp(r: &RefPlane, x: usize, y: usize, w: usize, h: usize, cx: i32, cy: i32, mv: (i32, i32), p: &[i16; 6], chroma: bool, out: &mut Vec<i32>) {
    out.clear();
    out.resize(w * h, 0);
    let c = chroma as u32;
    let (sx, sy) = (r.w as i32 + 2 * r.m as i32 - 5, r.h as i32 + 2 * r.m as i32 - 5);
    for (j, o) in out.chunks_exact_mut(w).enumerate() {
        let py = (y + j) as i32;
        // 中心からの距離の 2 倍 (輝度の画素単位)
        let dy = (((2 * py + 1) << c) - 2 * cy).clamp(-512, 512);
        for (i, o) in o.iter_mut().enumerate() {
            let px = (x + i) as i32;
            let dx = (((2 * px + 1) << c) - 2 * cx).clamp(-512, 512);
            let (u, v) = flow(mv, p, dx, dy);
            let u = (u + (2048 << c)) >> (12 + c);
            let v = (v + (2048 << c)) >> (12 + c);
            let ax = (px + (u >> 4) + r.m as i32).clamp(3, sx) as usize;
            let ay = (py + (v >> 4) + r.m as i32).clamp(3, sy) as usize;
            let (kx, ky) = (&LZ16[(u & 15) as usize], &LZ16[(v & 15) as usize]);
            let mut a = [0i32; 8];
            let q = &r.v[(ay - 2) * r.s + ax - 2..][..5 * r.s + 8];
            for t in 0..6 {
                let l: &[i16; 8] = q[t * r.s..t * r.s + 8].try_into().unwrap();
                for b in 0..8 {
                    a[b] += ky[t] * l[b] as i32;
                }
            }
            let mut s = 2048;
            for b in 0..6 {
                s += a[b] * kx[b];
            }
            *o = (s >> 12).clamp(0, MAXV);
        }
    }
}
}

/// 中心から (dx, dy) / 2 画素の位置の動き (1/65536 画素)。
/// p: [∂u/∂x, ∂u/∂y, ∂v/∂x, ∂v/∂y (1/512), 奥行きの傾きによる遠近の項 (1/16384 画素^-1) 2 つ]
#[inline(always)]
pub fn flow(mv: (i32, i32), p: &[i16; 6], dx: i32, dy: i32) -> (i32, i32) {
    let k = p[4] as i32 * dx + p[5] as i32 * dy;
    (
        (mv.0 << 14) + ((p[0] as i32 * dx + p[1] as i32 * dy) << 6) + k * dx,
        (mv.1 << 14) + ((p[2] as i32 * dx + p[3] as i32 * dy) << 6) + k * dy,
    )
}

simd! {
/// 横の行 `r` と上下の行 `a`、`b` から、傾きの 2 倍を求める (端は延長)。
fn slope(r: &[i32], a: &[i32], b: &[i32], gx: &mut [i32], gy: &mut [i32]) {
    let w = r.len();
    for (g, v) in gx[1..w - 1].iter_mut().zip(r.windows(3)) {
        *g = v[2] - v[0];
    }
    gx[0] = r[1] - r[0];
    gx[w - 1] = r[w - 1] - r[w - 2];
    for ((g, a), b) in gy.iter_mut().zip(a).zip(b) {
        *g = b - a;
    }
}
}

simd! {
/// 4 行分の、4x4 ごとの積和 [xx, xy, yy, xd, yd]。
fn cells(x: &[i32], y: &[i32], d: &[i32], w: usize, o: &mut [[i32; 5]]) {
    for ((x, y), d) in x.chunks_exact(w).zip(y.chunks_exact(w)).zip(d.chunks_exact(w)) {
        for (k, o) in o.iter_mut().enumerate() {
            let (x, y, d) = (&x[k * 4..][..4], &y[k * 4..][..4], &d[k * 4..][..4]);
            for i in 0..4 {
                // 10 ビットの傾きの和は 13 ビット。i32 に収まるように抑える
                let (x, y, d) = (x[i].clamp(-1023, 1023), y[i].clamp(-1023, 1023), d[i].clamp(-1023, 1023));
                o[0] += x * x;
                o[1] += x * y;
                o[2] += y * y;
                o[3] += x * d;
                o[4] += y * d;
            }
        }
    }
}
}

/// 時間で反対側にある 2 枚の予測の平均。送った動きに残る小さなずれを、4x4 ごとに両者の差と傾きから求めて直す。
/// `a` に結果を入れる。
pub fn meet(a: &mut [i32], b: &[i32], w: usize) {
    let h = a.len() / w;
    let n = w * h;
    let mut g = vec![0i32; n * 7];
    let (g0, r) = g.split_at_mut(2 * n);
    let (g1, r) = r.split_at_mut(2 * n);
    let (gs, d) = r.split_at_mut(2 * n);
    for (p, g) in [(&*a, &mut *g0), (b, &mut *g1)] {
        let (gx, gy) = g.split_at_mut(n);
        for y in 0..h {
            let row = |y: usize| &p[y * w..][..w];
            slope(row(y), row(y.saturating_sub(1)), row((y + 1).min(h - 1)), &mut gx[y * w..][..w], &mut gy[y * w..][..w]);
        }
    }
    gs.iter_mut().zip(&*g0).zip(&*g1).for_each(|((s, a), b)| *s = (a + b) >> 1);
    d.iter_mut().zip(b).zip(&*a).for_each(|((d, b), a)| *d = b - a);
    let (cw, ch) = (w / 4, h / 4);
    let mut c = vec![[0i32; 5]; cw * ch];
    for (y, c) in c.chunks_exact_mut(cw).enumerate() {
        let o = y * 4 * w;
        cells(&gs[o..][..4 * w], &gs[n + o..][..4 * w], &d[o..][..4 * w], w, c);
    }
    for cy in 0..ch {
        for cx in 0..cw {
            let mut s = [0i64; 5];
            for y in cy.saturating_sub(1)..(cy + 2).min(ch) {
                for x in cx.saturating_sub(1)..(cx + 2).min(cw) {
                    for (s, c) in s.iter_mut().zip(&c[y * cw + x]) {
                        *s += *c as i64;
                    }
                }
            }
            // gs は 1 画素あたりの傾きの 2 倍 (両側の平均の 2 倍 = 和)。v: 1/64 画素
            let reg = 9 * 16 * REG;
            let (xx, yy) = (s[0] + reg, s[2] + reg);
            let det = xx * yy - s[1] * s[1];
            let v = |p: i64| (p * 64 / det).clamp(-LIM_V, LIM_V) as i32;
            let (vx, vy) = (v(s[3] * yy - s[4] * s[1]), v(s[4] * xx - s[3] * s[1]));
            for y in cy * 4..cy * 4 + 4 {
                for i in y * w + cx * 4..y * w + cx * 4 + 4 {
                    // a + v g0 と b - v g1 の平均。g は傾きの 2 倍。
                    // 一次の補正は、単純な平均の誤差 (二階微分の項) と同じ量だけ行き過ぎるので、半分にして打ち消す
                    let k = vx * (g0[i] - g1[i]) + vy * (g0[n + i] - g1[n + i]);
                    a[i] = (a[i] + b[i] + 1 + ((k + 128) >> 8)) >> 1;
                }
            }
        }
    }
}
/// 揺れを抑える、傾きの二乗への加算
const REG: i64 = 24;
/// ずれの上限 (1/64 画素)
const LIM_V: i64 = 32;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn meet_aligns_opposite_shifts() {
        // 同じ模様が左右へ 1/4 画素ずつずれた 2 枚から、ずれのない模様に近づく
        let (w, h) = (32, 16);
        let f = |s: f32| -> Vec<i32> { (0..w * h).map(|i| (512.0 + 300.0 * ((((i % w) as f32 + s) * 0.7).sin())) as i32).collect() };
        let (o, a, b) = (f(0.0), f(0.25), f(-0.25));
        let err = |p: &[i32]| p.iter().zip(&o).map(|(a, b)| (a - b).pow(2)).sum::<i32>();
        let mut m = a.clone();
        crate::block::mix(&mut m, &b, 1);
        let mut r = a;
        meet(&mut r, &b, w);
        assert!(err(&r) * 2 < err(&m), "{} {}", err(&r), err(&m));
    }
}
