//! 残差の道具。ブロックごとに 1 つ選ぶ (輝度、有効な係数があるとき)。
//!  E8  : 係数を走査順に 8 個ずつ、E8 格子 (D8 と、1/2 ずらした D8 の和) の点にする。高いレート向け
//!  TNS : 周波数方向の 2 次の予測で、量子化の誤差を残差の集まった場所へ寄せる
//!  バンド間予測: 0 になった高いバンドを、低いバンドの引き伸ばしか折り返しに重みを付けて補う
use crate::entropy::{Bits, Cls, Cost, Frozen};
use crate::residual::{bands, code, dequant, scan, Quantized, ResCtx, ENDS};
use crate::transform::CQ;

/// `Effort::tools` のビット
pub const USE_E8: u8 = 1;
pub const USE_TNS: u8 = 2;
pub const USE_BAND: u8 = 4;
pub const USE_LINE: u8 = 8;

/// 道具の番号: 0 なし、1 E8、2..18 TNS (向き 2 x 位置 8)、18..26 バンド間予測 (作り方 2 x 符号 2 x 重み 2)
pub const E8: u8 = 1;
pub const TNS: u8 = 2;
pub const BAND: u8 = 18;

/// 道具の番号の構文。`c`: 予測の種類、`sz`: 大きさ。
pub fn code_tool<S: Bits>(s: &mut S, sz: u32, c: u32, nb: u32, plain: bool, v: u8) -> u8 {
    if s.bit(Cls::Tool, &[64 + c + 8 * nb.min(15), 192 + nb.min(15) + 16 * sz], 2 + plain as u32, (v != 0) as u32) == 0 {
        return 0;
    }
    if !plain || s.bit(Cls::Tool, &[320 + nb.min(15), 320 + sz], 4, (v == E8) as u32) != 0 {
        // 学習した基底と方向走査では E8 だけ
        return E8;
    }
    let mut tree = |bits: u32, base: u32, v: u32| {
        let mut n = 1;
        for i in (0..bits).rev() {
            n = n << 1 | s.bit(Cls::Tool, &[base + n, base + 32 + n + 32 * (sz / 2)], 6, v >> i & 1);
        }
        (n - (1 << bits)) as u8
    };
    let b = tree(1, 352, (v >= BAND) as u32);
    if b == 0 { TNS + tree(4, 384, v.wrapping_sub(TNS) as u32 & 15) } else { BAND + tree(3, 640, v.wrapping_sub(BAND) as u32 & 7) }
}

// ---- E8 ----

/// 8 個の組の 1 つ。`q` は 2 倍した値で、すべて偶数 (和が 4 の倍数) か、すべて奇数。
/// 和の偶奇が決まっているので、最後の 1 個は大きさの最下位か符号を送らずに済む。
fn code_group<S: Bits>(s: &mut S, pos: &[u16], kw: usize, g: usize, q: &mut [i32], sh: usize) {
    let dec = s.is_dec();
    let near = |p: usize, q: &[i32]| -> u32 {
        let (u, v) = (p % kw, p / kw);
        let a = |du: usize, dv: usize| if u >= du && v >= dv { q[p - du - dv * kw].unsigned_abs() } else { 0 };
        let m = 2 * (a(1, 0) + a(0, 1)) + a(1, 1) + a(2, 0) + a(0, 2);
        // 対数的な区分
        match m { 0..=5 => m, 6..=7 => 6, 8..=10 => 7, 11..=14 => 8, 15..=20 => 9, 21..=28 => 10, 29..=40 => 11, 41..=60 => 12, 61..=100 => 13, 101..=200 => 14, _ => 15 }
    };
    let k = (g as u32).min(15);
    let n0 = near(pos[0] as usize, q);
    let zero = !dec && pos.iter().all(|&p| q[p as usize] == 0);
    if s.bit(Cls::Lattice, &[n0 | k << 4, 256 + k, 256 + n0], 0, zero as u32) != 0 {
        if dec {
            pos.iter().for_each(|&p| q[p as usize] = 0);
        }
        return;
    }
    let odd = s.bit(Cls::Lattice, &[300, 300 + k, 330 + n0], 1, (!dec && q[pos[0] as usize] & 1 != 0) as u32);
    let mut par = 0u32;
    for (i, &p) in pos.iter().enumerate() {
        let p = p as usize;
        let v = if dec { 0 } else { q[p] };
        // 大きさ: 偶数なら |q| / 2、奇数なら (|q| - 1) / 2
        let m = v.unsigned_abs() >> 1;
        let last = i == 7;
        let half = last && odd == 0; // 最下位が決まっている
        let want = if half { m >> 1 } else { m };
        let c = near(p, q) | odd << 4 | (half as u32) << 5;
        let mut n = 0u32;
        loop {
            if n >= 14 {
                let r = want.wrapping_sub(14) + 1;
                let mut l = 0;
                while l < 20 && s.bit(Cls::Lattice, &[3900 + l, 3900 + l, 3900 + l], 3, (!dec && r >> (l + 1) != 0) as u32) != 0 {
                    l += 1;
                }
                let mut x = 1u32;
                for j in (0..l).rev() {
                    x = x << 1 | s.raw(32768, r >> j & 1);
                }
                n = 14 + x - 1;
                break;
            }
            if s.bit(Cls::Lattice, &[1024 + (c << 4 | n), 512 + (k << 4 | n) + 256 * odd, 1024 + (n | (sh as u32) << 4 | odd << 8 | (half as u32) << 9)], 4 + n.min(7) + 8 * odd, (!dec && want > n) as u32) == 0 {
                break;
            }
            n += 1;
        }
        let m = if half { 2 * n + (par & 1) } else { n };
        let neg = if odd != 0 && last {
            // i = m (正) か -(m + 1) (負)。和が偶数になる方
            (m ^ par) & 1
        } else if odd != 0 || m != 0 {
            s.raw(32768, (v < 0) as u32)
        } else {
            0
        };
        par ^= if odd != 0 && neg != 0 { m + 1 } else { m } & 1;
        if dec {
            let a = (2 * m + odd).min(1 << 20) as i32;
            q[p] = if neg != 0 { -a } else { a };
        }
    }
}

/// 有効バンド `nb` までの係数を E8 の点として送る。
pub fn code_e8<S: Bits>(s: &mut S, w: usize, h: usize, nb: usize, q: &mut [i32]) {
    let sc = scan(w, h);
    let n = ENDS[nb - 1].next_multiple_of(8).min(sc.pos.len());
    let sh = ((w.trailing_zeros() + h.trailing_zeros()) / 2).min(7) as usize;
    for (g, pos) in sc.pos[..n].chunks_exact(8).enumerate() {
        code_group(s, pos, sc.kw, g, q, sh);
    }
}

/// x (量子化幅の単位) に最も近い E8 の点 (2 倍した値)。
fn nearest_e8(x: &[f32; 8]) -> [i32; 8] {
    let mut best = (f32::MAX, [0; 8]);
    for odd in [0, 1] {
        let o = odd as f32 * 0.5;
        let mut r = [0i32; 8];
        let mut worst = (-1.0f32, 0, 0);
        let mut d = 0.0;
        for i in 0..8 {
            let v = x[i] - o;
            let k = v.round();
            let e = v - k;
            r[i] = k as i32;
            d += e * e;
            if e.abs() > worst.0 {
                worst = (e.abs(), i, if e < 0.0 { -1 } else { 1 });
            }
        }
        if r.iter().sum::<i32>() & 1 != 0 {
            // 誤差の最も大きい 1 個を隣へ動かして、和を偶数にする
            r[worst.1] += worst.2;
            d += 1.0 - 2.0 * worst.0;
        }
        if d < best.0 {
            best = (d, r.map(|v| 2 * v + odd));
        }
    }
    best.1
}

/// E8 での量子化。組ごとに、0 と、少し縮めた最寄りの点のうち J の良いものを選ぶ。
pub fn quantize_e8(m: &Frozen, w: usize, h: usize, rc: &ResCtx, c: &[f32], st: i32, lam: f32) -> Quantized {
    let sf = st as f32 / (1 << CQ) as f32;
    let sc = scan(w, h);
    let sh = ((w.trailing_zeros() + h.trailing_zeros()) / 2).min(7) as usize;
    let mut q = vec![0i32; c.len()];
    let mut last = None;
    for (g, pos) in sc.pos.chunks_exact(8).enumerate() {
        let x: [f32; 8] = std::array::from_fn(|i| c[pos[i] as usize] / sf);
        if x.iter().all(|x| x.abs() < 0.45) {
            continue;
        }
        let mut best = (f32::MAX, [0; 8]);
        for t in [None, Some(1.0f32), Some(0.93), Some(0.8)] {
            let r = t.map_or([0; 8], |t| nearest_e8(&x.map(|v| v * t)));
            for i in 0..8 {
                q[pos[i] as usize] = r[i];
            }
            let d: f32 = (0..8).map(|i| (x[i] - r[i] as f32 * 0.5).powi(2)).sum::<f32>() * sf * sf;
            let mut s = Cost { m, c: 0.0 };
            code_group(&mut s, pos, sc.kw, g, &mut q, sh);
            let j = d + lam * s.c;
            if j < best.0 {
                best = (j, r);
            }
        }
        for i in 0..8 {
            q[pos[i] as usize] = best.1[i];
            if best.1[i] != 0 {
                last = Some(g * 8 + i);
            }
        }
    }
    let Some(last) = last else { return Quantized { q, bits: 0.0, dist: f32::MAX, nb: 0 } };
    let mut s = Cost { m, c: 0.0 };
    let nb = code(&mut s, w, h, &ResCtx { tool: E8, ..*rc }, &mut q).0;
    debug_assert!(nb == bands(last));
    let d = q.iter().zip(c).map(|(&q, &x)| (x - q as f32 * 0.5 * sf).powi(2)).sum();
    Quantized { q, bits: s.c, dist: d, nb }
}

// ---- TNS ----

/// 残差の集まった位置 (8 等分) ごとの予測係数 (1/256)。c[k] = 2 r cosθ c[k-1] - r^2 c[k-2]、θ = π (位置 + 1/2) / 8、r = 0.9。
/// 位置 θ の衝撃の DCT は cos(θ k) なので、この漸化式に従う。
const TNS_A: [i32; 8] = [452, 383, 256, 90, -90, -256, -383, -452];
const TNS_B: i32 = -207;

/// 復号した差 `e` に、周波数方向の予測を足す。`f(位置, 予測) -> 復元値` は順に呼ばれる。
fn tns_run(kw: usize, kh: usize, t: usize, mut f: impl FnMut(usize, i32) -> i32) {
    let (vert, a) = (t >= 8, TNS_A[t & 7]);
    let (n, m, d, e) = if vert { (kh, kw, kw, 1) } else { (kw, kh, 1, kw) };
    for l in 0..m {
        let (mut p1, mut p2) = (0i32, 0i32);
        for k in 0..n {
            // 0 次の基底は 1/√2 倍なので、そろえてから使う
            let p = if k == 1 { (a / 2 * p1 + 128) >> 8 } else { (a * p1 + TNS_B * p2 + 128) >> 8 };
            let v = f(l * e + k * d, if k == 0 { 0 } else { p });
            (p2, p1) = (p1, if k == 0 { ((v as i64 * 362) >> 8) as i32 } else { v }.clamp(-(1 << 20), 1 << 20));
        }
    }
}

/// 予測しながらの量子化 (復元値を使うので、誤差は積もらない)。
pub fn quantize_tns(m: &Frozen, w: usize, h: usize, rc: &ResCtx, c: &[f32], st: i32, t: usize) -> Quantized {
    let sf = st as f32 / (1 << CQ) as f32;
    let kw = scan(w, h).kw;
    let mut q = vec![0i32; c.len()];
    let mut d = 0.0;
    tns_run(kw, c.len() / kw, t, |i, p| {
        let e = c[i] - p as f32 / (1 << CQ) as f32;
        let k = (e.abs() / sf + 0.33) as i32;
        q[i] = if e < 0.0 { -k } else { k };
        let v = p + dequant(q[i], st);
        d += (c[i] - v as f32 / (1 << CQ) as f32).powi(2);
        v
    });
    let mut s = Cost { m, c: 0.0 };
    let nb = code(&mut s, w, h, &ResCtx { tool: TNS + t as u8, ..*rc }, &mut q).0;
    Quantized { q, bits: s.c, dist: d, nb }
}

/// 残差の強さが集まっている所: (横の位置, 縦の位置, 集まり具合 横, 縦)
pub fn focus(w: usize, h: usize, res: &[i32]) -> [(usize, f32); 2] {
    let (mut a, mut b) = ([0f32; 8], [0f32; 8]);
    for (y, r) in res.chunks_exact(w).enumerate() {
        for (x, r) in r.chunks_exact(w / 8).enumerate() {
            let e: i32 = r.iter().map(|v| v * v).sum();
            a[x] += e as f32;
            b[y * 8 / h] += e as f32;
        }
    }
    [a, b].map(|a| {
        let s: f32 = a.iter().sum::<f32>().max(1.0);
        let k = (0..8).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
        (k, a[k] / s)
    })
}

// ---- バンド間予測 ----

/// 0 でない係数を含む最小の低域 (2 の累乗)。その 2 倍までの、0 の係数が予測の対象。
fn low_area(q: &[i32], kw: usize) -> usize {
    let m = q.iter().enumerate().filter(|(_, q)| **q != 0).map(|(i, _)| (i % kw).max(i / kw)).max().unwrap_or(0);
    (m + 1).next_power_of_two().max(4)
}

/// 対象の位置と、低域から作った値の組を順に渡す。`c`: 逆量子化した係数
fn band_pairs(c: &[i32], q: &[i32], kw: usize, mirror: bool, mut f: impl FnMut(usize, i32)) {
    let l = low_area(q, kw);
    let kh = c.len() / kw;
    let src = |k: usize| if k < l { k } else if mirror { 2 * l - 1 - k } else { k / 2 };
    for v in 0..kh.min(2 * l) {
        for u in 0..kw.min(2 * l) {
            if u < l && v < l {
                continue;
            }
            let i = v * kw + u;
            let s = c[src(v) * kw + src(u)];
            if s != 0 && q[i] == 0 {
                f(i, s);
            }
        }
    }
}

/// 最も良い補い方。`d0`: 歪みの変化がこれを下回るものだけ (道具の番号, 歪みの変化) を返す。
pub fn find_band(c: &[f32], q: &[i32], st: i32, kw: usize, d0: f32) -> Option<(u8, f32)> {
    let dq: Vec<i32> = q.iter().map(|&q| dequant(q, st)).collect();
    let k = 1.0 / (1 << CQ) as f32;
    let mut best = None;
    let mut lim = d0;
    for mirror in [false, true] {
        let (mut xy, mut yy) = (0.0, 0.0);
        band_pairs(&dq, q, kw, mirror, |i, s| {
            let s = s as f32 * k;
            xy += c[i] * s;
            yy += s * s;
        });
        for (g, b) in [(0.25, 0), (0.125, 1)] {
            let d = g * g * yy - 2.0 * g * xy.abs();
            if d < lim {
                lim = d;
                best = Some((BAND + mirror as u8 * 4 + (xy < 0.0) as u8 * 2 + b, d));
            }
        }
    }
    best
}

// ---- 復元 ----

/// 量子化した値から、変換に渡す係数を作る。
pub fn rebuild(q: &[i32], st: i32, tool: u8, w: usize, h: usize) -> Vec<i32> {
    if tool == E8 {
        return q.iter().map(|&q| ((q as i64 * st as i64) >> 1).clamp(-(1 << 26), 1 << 26) as i32).collect();
    }
    let mut c: Vec<i32> = q.iter().map(|&q| dequant(q, st)).collect();
    if tool == 0 {
        return c;
    }
    let kw = scan(w, h).kw;
    if tool < BAND {
        tns_run(kw, c.len() / kw, (tool - TNS) as usize, |i, p| {
            c[i] = (c[i] as i64 + p as i64).clamp(-(1 << 26), 1 << 26) as i32;
            c[i]
        });
    } else {
        let t = tool - BAND;
        let mut o = vec![];
        band_pairs(&c, q, kw, t & 4 != 0, |i, s| {
            let v = s >> (2 + (t & 1));
            o.push((i, if t & 2 != 0 { -v } else { v }));
        });
        o.into_iter().for_each(|(i, v)| c[i] = v);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy::{Dec, Enc, Model};
    fn noise(n: usize, a: f32) -> Vec<f32> {
        let mut s = 7u64;
        (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(99); ((s >> 40) as f32 / (1 << 23) as f32 - 1.0) * a }).collect()
    }
    #[test]
    fn e8_roundtrip_and_gain() {
        let fz = Frozen::new(&Model::blank());
        let (mut a, mut b) = (0.0, 0.0);
        for (w, h, amp) in [(8, 8, 90.0), (16, 8, 300.0), (32, 32, 40.0)] {
            let c = noise(w * h, amp);
            let rc = ResCtx { tools: true, tool: E8, ..ResCtx::default() };
            let mut r = quantize_e8(&fz, w, h, &rc, &c, 256, 0.0);
            let mut e = Enc::new(Model::blank());
            code(&mut e, w, h, &rc, &mut r.q);
            let v = e.finish();
            let mut d = Dec::new(Model::blank(), &v);
            let mut q = vec![0; w * h];
            let (nb, _, t) = code(&mut d, w, h, &ResCtx { tool: 0, ..rc }, &mut q);
            assert!(q == r.q && t == E8 && nb == r.nb);
            a += c.iter().zip(rebuild(&q, 256, E8, w, h)).map(|(x, y)| (x - y as f32 / 16.0).powi(2)).sum::<f32>();
            b += c.iter().map(|x| (x / 16.0 - (x / 16.0).round()).powi(2) * 256.0).sum::<f32>();
        }
        // 同じ密度の整数格子より歪みが小さい (理論値は 0.86 倍)
        assert!(a < b * 0.9, "{a} {b}");
    }
}
