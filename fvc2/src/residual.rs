//! 残差: 係数をバンドに分け、各バンドをピラミッド格子 (PVQ: L1 ノルム K の整数ベクトル) として符号化する。
//! バンドごとに K を先に送り、K 個のパルスの置き場所を文脈混合で送る。利得は K × 量子化幅で決まる。
use crate::entropy::{Bits, Cls, Cost, Frozen};
use crate::tools;
use crate::transform::{CQ, KEEP, LEARNED};
use std::sync::OnceLock;

/// バンドの終わり (走査順の係数の個数)。
pub const ENDS: [usize; 14] = [1, 3, 6, 10, 15, 21, 28, 45, 66, 100, 160, 256, 512, 1024];

#[inline]
fn lg(n: usize) -> usize {
    n.trailing_zeros() as usize
}

pub struct Scan {
    /// 走査順 -> 係数の位置 (v * kw + u)
    pub pos: Vec<u16>,
    pub kw: usize,
    pub nbands: usize,
}

/// 低い周波数から順に並べた走査 (縦横比に合わせる)。
pub fn scan(w: usize, h: usize) -> &'static Scan {
    static T: OnceLock<Vec<Scan>> = OnceLock::new();
    let t = T.get_or_init(|| {
        let mut v = vec![];
        for lh in 2..=8 {
            for lw in 2..=8 {
                let (w, h) = (1usize << lw, 1usize << lh);
                let (kw, kh) = (w.min(KEEP), h.min(KEEP));
                let mut p: Vec<(usize, usize, u16)> = vec![];
                for y in 0..kh {
                    for x in 0..kw {
                        // 周波数の和 (x/w + y/h) を整数で比べる
                        let k = (2 * x + 1) * (512 / w) + (2 * y + 1) * (512 / h);
                        let tie = if (k / 16) % 2 == 0 { x } else { y };
                        p.push((k, tie, (y * kw + x) as u16));
                    }
                }
                p.sort();
                let n = p.len();
                v.push(Scan { pos: p.iter().map(|a| a.2).collect(), kw, nbands: ENDS.iter().position(|&e| e >= n).unwrap() + 1 });
            }
        }
        v
    });
    &t[(lg(h) - 2) * 7 + lg(w) - 2]
}

/// 残差の構文に使う周囲の情報。
#[derive(Clone, Copy, Default)]
pub struct ResCtx {
    pub chroma: bool,
    /// 左と上のブロックの有効バンド数 (0..=14)。周囲がなければ 15
    pub nl: u8,
    pub na: u8,
    /// 予測の向き: 0 = 平ら, 1 = 横, 2 = 縦, 3 = 斜め, 4 = 動き補償
    pub cls: u8,
    /// 色差 V: U の有効バンド数 + 1
    pub other: u8,
    /// 変換の向き (方向走査 DCT のとき 1..=6、学習した基底のとき `LEARNED` + 1..=8)
    pub dir: u8,
    /// 学習した基底を選べるブロックか (有効な係数があるときだけ種類を送る)
    pub ktx: bool,
    /// 残差の道具 (`tools`) を使えるブロックか、と使う道具の番号
    pub tools: bool,
    pub tool: u8,
    /// 予測画像の模様の強さと向き (`activity`)。0: 使わない
    pub act: u8,
    /// 参照フレームの同じ場所の要約 + 1 (`Units::hint`)。0: なし
    pub hint: u8,
}

/// 予測画像の模様: 1 + 強さ (0..8、量子化幅に対する傾きの対数) + 8 * 向き (0: 両方、1: 横に変化、2: 縦に変化)。
pub fn activity(p: &[i32], w: usize, h: usize, st: i32) -> u8 {
    let (a, b) = gradients(p, w);
    let v = (a + b) as u64 * 8192 / ((w * h) as u64 * st as u64);
    let l = (v.max(1).ilog2() as i32 - 3).clamp(0, 7) as u8;
    let d = if 2 * a > 3 * b { 1 } else if 2 * b > 3 * a { 2 } else { 0 };
    1 + l + 8 * d
}

crate::predict::simd! {
/// 横と縦の隣との差の絶対値の和。
pub fn gradients(p: &[i32], w: usize) -> (u32, u32) {
    let (mut a, mut b) = (0u32, 0u32);
    for r in p.chunks_exact(w) {
        for (x, y) in r[1..].iter().zip(r) {
            a += x.abs_diff(*y);
        }
    }
    for (x, y) in p[w..].iter().zip(p) {
        b += x.abs_diff(*y);
    }
    (a, b)
}
}

#[inline]
fn qb(n: usize) -> u32 {
    // 個数の対数的な区分 (0..15)
    match n {
        0..=4 => n as u32,
        5..=6 => 5,
        7..=9 => 6,
        10..=14 => 7,
        15..=22 => 8,
        23..=36 => 9,
        37..=60 => 10,
        61..=100 => 11,
        101..=180 => 12,
        181..=320 => 13,
        _ => 14,
    }
}

/// 残差の構文。`q` は係数の位置の順 (kw*kh)。復号時は 0 で初期化して渡す。戻り値は有効バンド数。
/// 有効バンド数、変換の種類、道具の番号を返す。
pub fn code<S: Bits>(s: &mut S, w: usize, h: usize, rc: &ResCtx, q: &mut [i32]) -> (usize, u8, u8) {
    let mut nb = 0;
    if !s.is_dec() {
        let last = scan(w, h).pos.iter().rposition(|&p| q[p as usize] != 0);
        nb = last.map_or(0, bands);
    }
    code_nb(s, w, h, rc, q, nb)
}

/// 走査順で最後の 0 でない係数の番号 -> 有効バンド数
pub fn bands(last: usize) -> usize {
    ENDS.iter().position(|&e| e > last).unwrap() + 1
}

/// `code` の、有効バンド数 `nb` を呼び出し側が知っている形 (復号時は無視する)。
fn code_nb<S: Bits>(s: &mut S, w: usize, h: usize, rc: &ResCtx, q: &mut [i32], nb: usize) -> (usize, u8, u8) {
    let sc = scan(w, h);
    let (lw, lh) = (lg(w), lg(h));
    let sz = ((lw + lh) / 2 - 2).min(6) as u32; // 0..6
    let ch = rc.chroma as u32;
    let shape = if lw > lh { 1 } else { (lw < lh) as u32 * 2 };
    let dec = s.is_dec();
    let start = |b: usize| if b == 0 { 0 } else { ENDS[b - 1] };
    let end = |b: usize| ENDS[b].min(sc.pos.len());
    let cd = rc.cls as u32;
    let oth = rc.other.min(15) as u32;
    let act = rc.act.saturating_sub(1) as u32; // 0..24
    let ex = (rc.act > 0) as usize;
    // 有効バンド数: 単項符号
    let mut k = 0usize;
    while k < sc.nbands {
        let n = k as u32;
        let (a, b) = (rc.nl.min(rc.na) as u32, rc.nl.max(rc.na) as u32);
        let m = if b == 15 { a } else { (a + b + 1) / 2 };
        let ctx = [
            n | (sz + 7 * ch) << 4 | shape << 8,
            n | m.min(15) << 4 | ch << 8 | (sz / 2) << 9,
            n | cd << 4 | sz << 7 | ch << 10,
            n | oth << 4 | (sz / 2) << 8 | ch << 10,
            n | act << 4 | (sz / 2) << 9 | ch << 11,
            n | (rc.hint.saturating_sub(1) as u32) << 4 | (sz / 2).min(3) << 10 | ch << 12,
        ];
        if s.bit(Cls::Bands, &ctx[..4 + ex + (ex > 0 && rc.hint > 0) as usize], n | ch << 4, (k < nb) as u32) == 0 {
            break;
        }
        k += 1;
    }
    let nb = k;
    let (mut tx, mut cd, mut dir) = (rc.dir, cd, rc.dir as u32);
    if rc.ktx {
        dir = 0;
        if nb > 0 {
            tx = code_kind(s, sz, cd, nb, tx);
            let k = tx.saturating_sub(LEARNED as u8);
            if k > 0 {
                cd = if k > 2 && k % 3 > 0 { 6 } else { 5 };
                dir = 1 + (k / 3 > 0) as u32 + 2 * (k % 3 > 0) as u32;
            }
        }
    }
    let mut tool = 0;
    if rc.tools && nb > 0 {
        tool = tools::code_tool(s, sz, cd, nb as u32, tx == 0, rc.tool);
        if tool == tools::E8 {
            tools::code_e8(s, w, h, nb, q);
            return (nb, tx, tool);
        }
    }
    let kw = sc.kw as i32;
    let mut prev = 0u32; // 直前のバンドの密度
    let mut tot = 0u32;
    for b in 0..nb {
        let (st, en) = (start(b), end(b));
        let min = (b + 1 == nb) as u32;
        let mut kk: u32 = if dec { 0 } else { sc.pos[st..en].iter().map(|&p| q[p as usize].unsigned_abs()).sum() };
        // K: 単項符号 + 指数ゴロム
        let left = (nb - 1 - b).min(7) as u32;
        let mut v = min;
        loop {
            let n = (v - min).min(15);
            if v - min >= 24 {
                // 大きい値は指数ゴロム (0 次)
                let r = if dec { 0 } else { kk - v };
                let mut l = 0u32;
                while l < 20 && s.bit(Cls::K, &[8176 + l.min(15), 8176 + l.min(15), 8176, 8176, 8176], 127, (!dec && (r + 1) >> (l + 1) != 0) as u32) != 0 {
                    l += 1;
                }
                let mut x = 1u32;
                for i in (0..l).rev() {
                    x = x << 1 | s.bit(Cls::K, &[8160, 8160, 8160, 8160, 8160], 126, ((r + 1) >> i) & 1);
                }
                v += x - 1;
                break;
            }
            let ctx = [
                n | (b as u32) << 4 | (sz + 7 * ch) << 8 | min << 12,
                n | prev.min(7) << 4 | left << 7 | min << 10 | ch << 11,
                n | (b as u32) << 4 | cd << 8 | min << 11,
                n | (b as u32) << 4 | tot.min(15) << 8 | ch << 12,
                n | rc.nl.max(rc.na).min(15) as u32 * 16 | (b.min(7) as u32) << 8 | min << 11 | ch << 12,
                n.min(7) | (b as u32) << 3 | act << 7 | ch << 12,
            ];
            if s.bit(Cls::K, &ctx[..5 + ex], (b.min(7) as u32) | n.min(3) << 3 | min << 5, (!dec && kk > v) as u32) == 0 {
                break;
            }
            v += 1;
        }
        if dec {
            kk = v;
        }
        tot += kk;
        prev = (kk * 4).div_ceil((en - st) as u32);
        let mut rem = kk;
        let mut i = st;
        while rem > 0 && i < en {
            let p = sc.pos[i] as i32;
            let (u, v) = (p % kw, p / kw);
            let mut m = if dec { 0 } else { q[p as usize].unsigned_abs() };
            let rest = en - i;
            let g = |du: i32, dv: i32, q: &[i32]| if u >= du && v >= dv { q[(p - du - dv * kw) as usize].unsigned_abs().min(3) } else { 0 };
            if rest == 1 {
                m = rem;
            } else {
                let (nu, nv) = (g(1, 0, q), g(0, 1, q));
                let nd = g(1, 1, q) + g(2, 0, q) + g(0, 2, q);
                let r = rem.min(8) - 1;
                let near = (nu * 2 + nv * 2 + nd).min(15);
                let ctx = [
                    (i as u32).min(127) | r.min(3) << 7 | sz << 9 | ch << 12,
                    near | r << 4 | qb(rest) << 7 | ch << 11,
                    (u.min(15) as u32) | (v.min(15) as u32) << 4 | cd << 8 | ch << 11 | r.min(1) << 12,
                    r | qb(rest) << 3 | qb(en - st) << 7 | ch << 11,
                    nu | nv << 2 | nd.min(7) << 4 | r.min(3) << 7 | qb(rest) << 9 | ch << 13,
                    (u.min(7) as u32) | (v.min(7) as u32) << 3 | (dir) << 6 | shape << 9 | sz << 11,
                    (u.min(7) as u32) | (v.min(7) as u32) << 3 | act << 6 | near.min(3) << 11 | ch << 13,
                ];
                let z = s.bit(Cls::Zero, &ctx[..6 + ex], qb(rest) | r.min(7) << 4 | ch << 7, (m != 0) as u32);
                if z == 0 {
                    i += 1;
                    continue;
                }
                // 大きさ: 残りのパルス数で打ち切る
                let mut a = 1u32;
                while a < rem {
                    let n = a.min(15) - 1;
                    let ctx = [
                        n | (rem - a).min(15) << 4 | ch << 8,
                        n | (b as u32) << 4 | ch << 8,
                        n | near << 4 | ch << 8,
                        n | qb(rest) << 4 | (rem - a).min(7) << 8 | ch << 11,
                        n | act << 4 | qb(rest).min(7) << 9,
                    ];
                    if s.bit(Cls::Mag, &ctx[..4 + ex], n | ch << 4, (m > a) as u32) == 0 {
                        break;
                    }
                    a += 1;
                }
                m = a;
            }
            let neg = {
                let e = (i as u32).min(3);
                let c = e | cd << 2 | ch << 5;
                s.bit(Cls::Sign, &[c, e | (dir) << 2 | ch << 5], ch, (!dec && q[p as usize] < 0) as u32)
            };
            if dec {
                q[p as usize] = if neg != 0 { -(m.min(1 << 20) as i32) } else { m.min(1 << 20) as i32 };
            }
            rem = rem.saturating_sub(m);
            i += 1;
        }
    }
    (nb, tx, tool)
}

/// 変換の種類: DCT かどうか、違えば縦横の組。
fn code_kind<S: Bits>(s: &mut S, sz: u32, cd: u32, nb: usize, tx: u8) -> u8 {
    let v = (tx as u32).saturating_sub(LEARNED as u32);
    let nb = (nb as u32).min(15);
    if s.bit(Cls::Tx, &[cd | sz << 3, 64 + nb, 128 + nb + 16 * sz], 0, (v != 0) as u32) == 0 {
        return 0;
    }
    let mut t = 1u32;
    for i in (0..3).rev() {
        t = t << 1 | s.bit(Cls::Tx, &[256 + t + 8 * cd, 384 + t, 256 + t + 8 * sz], t, ((v.max(1) - 1) >> i) & 1);
    }
    LEARNED as u8 + 1 + (t & 7) as u8
}

/// qp の最大値と、量子化幅が 2 倍になる qp の差。
pub const QP_MAX: i32 = 1024;
pub const QP_OCT: i32 = 64;

/// 量子化幅 (小数 `CQ` ビット、10 ビット画素の直交変換の領域)。
pub fn step(qp: i32) -> i32 {
    // 2^14 * 2^(k / 64)
    const T: [i32; 64] = [16384, 16562, 16743, 16925, 17109, 17296, 17484, 17674, 17867, 18061, 18258, 18457, 18658, 18861, 19066, 19274, 19484, 19696, 19911, 20127, 20347, 20568, 20792, 21019, 21247, 21479, 21713, 21949, 22188, 22430, 22674, 22921, 23170, 23423, 23678, 23936, 24196, 24460, 24726, 24995, 25268, 25543, 25821, 26102, 26386, 26674, 26964, 27258, 27554, 27855, 28158, 28464, 28774, 29088, 29405, 29725, 30048, 30376, 30706, 31041, 31379, 31720, 32066, 32415];
    let q = qp.clamp(0, QP_MAX);
    (((T[(q % QP_OCT) as usize] as i64) << (q / QP_OCT)) + 2048 >> 12).max(1) as i32
}

/// 逆量子化: |q| = 1 は分布の重心に合わせて少し内側に置く。
#[inline]
pub fn dequant(q: i32, st: i32) -> i32 {
    let a = q.unsigned_abs() as i64;
    let v = match a {
        0 => 0,
        1 => 61,
        _ => a * 64 - 2,
    };
    let v = ((v * st as i64 + 32) >> 6).min(1 << 26) as i32;
    if q < 0 { -v } else { v }
}

pub struct Quantized {
    pub q: Vec<i32>,
    pub bits: f32,
    /// 変換領域の歪み (残した係数の分だけ。捨てた高域は呼び出し側で足す)
    pub dist: f32,
    pub nb: usize,
}

/// レート歪み最適化量子化。λ は歪み / ビット。
pub fn quantize(m: &Frozen, w: usize, h: usize, rc: &ResCtx, c: &[f32], st: i32, lambda: f32) -> Quantized {
    let sf = st as f32 / (1 << CQ) as f32;
    let deq = |q: i32| dequant(q, st) as f32 / (1 << CQ) as f32;
    let inv = 1.0 / sf;
    let mut q: Vec<i32> = c.iter().map(|&x| { let a = (x.abs() * inv + 0.38) as i32; if x < 0.0 { -a } else { a } }).collect();
    let e0: f32 = c.iter().map(|x| x * x).sum();
    let zero = {
        let mut z = vec![0; c.len()];
        let mut s = Cost { m, c: 0.0 };
        code(&mut s, w, h, rc, &mut z);
        s.c
    };
    let mut nz: Vec<usize> = (0..q.len()).filter(|&i| q[i] != 0).collect();
    if nz.is_empty() {
        return Quantized { q, bits: zero, dist: e0, nb: 0 };
    }
    let dist = |q: &[i32]| -> f32 { e0 + q.iter().zip(c).filter(|(q, _)| **q != 0).map(|(&q, &x)| (x - deq(q)).powi(2) - x * x).sum::<f32>() };
    let cost = |q: &mut [i32]| { let mut s = Cost { m, c: 0.0 }; let nb = code(&mut s, w, h, rc, q).0; (s.c, nb) };
    let mut d = dist(&q);
    let (mut b, mut nb) = cost(&mut q);
    let mut j = d + lambda * b;
    // 走査の後ろ (高い周波数) から、値を 1 減らす / 0 にする試行を繰り返す
    let sc = scan(w, h);
    let mut rank = vec![0u16; q.len()];
    for (i, &p) in sc.pos.iter().enumerate() {
        rank[p as usize] = i as u16;
    }
    nz.sort_by_key(|&i| std::cmp::Reverse(rank[i]));
    if nz.len() > 48 {
        // 係数が多いときは、末尾の切り詰めと小さい係数だけを調べる
        nz.retain(|&i| c[i].abs() * inv < 1.1);
        nz.truncate(64);
    }
    for pass in 0..2 {
        let mut ch = false;
        // 末尾をまとめて切る
        let mut order: Vec<usize> = (0..q.len()).filter(|&i| q[i] != 0).collect();
        order.sort_by_key(|&i| rank[i]);
        if order.len() <= 48 {
            for cut in (0..order.len()).rev() {
                let old: Vec<i32> = order[cut..].iter().map(|&i| std::mem::take(&mut q[i])).collect();
                let d2 = dist(&q);
                if d2 < j {
                    let (b2, n2) = cost(&mut q);
                    if d2 + lambda * b2 < j {
                        (d, b, nb, j, ch) = (d2, b2, n2, d2 + lambda * b2, true);
                        continue;
                    }
                }
                for (o, &i) in old.iter().zip(&order[cut..]) {
                    q[i] = *o;
                }
            }
        }
        for &i in &nz {
            if q[i] == 0 {
                continue;
            }
            let o = q[i];
            let n = o - o.signum();
            let d2 = d - (c[i] - deq(o)).powi(2) + (c[i] - deq(n)).powi(2);
            if d2 >= j {
                continue;
            }
            q[i] = n;
            let (b2, n2) = cost(&mut q);
            if d2 + lambda * b2 < j {
                (d, b, nb, j, ch) = (d2, b2, n2, d2 + lambda * b2, true);
            } else {
                q[i] = o;
            }
        }
        if !ch || pass == 1 {
            break;
        }
    }
    if e0 + lambda * zero <= j {
        q.fill(0);
        return Quantized { q, bits: zero, dist: e0, nb: 0 };
    }
    Quantized { q, bits: b, dist: d, nb }
}

/// 符号量を数えながら、各ビットの (種類, 送った値の量, 反対の値の量) を残す。
struct Probe<'a> {
    m: &'a Frozen,
    log: Vec<(Cls, f32, f32)>,
}

impl Bits for Probe<'_> {
    #[inline]
    fn bit(&mut self, cls: Cls, ctx: &[u32], sel: u32, v: u32) -> u32 {
        let c = self.m.pair(cls, ctx, sel);
        self.log.push((cls, c[v as usize & 1], c[(v & 1) as usize ^ 1]));
        v
    }
}

/// 1 回の符号量計算から全係数の「1 減らす」得失をまとめて求める、速い RD 最適化量子化。
pub fn quantize_quick(m: &Frozen, w: usize, h: usize, rc: &ResCtx, c: &[f32], st: i32, lambda: f32) -> Quantized {
    let sc = scan(w, h);
    let one = 1.0 / (1 << CQ) as f32;
    let inv = 1.0 / (st as f32 * one);
    let deq = |q: i32| dequant(q, st) as f32 * one;
    let e0: f32 = energy(c);
    let mut q = vec![0i32; c.len()];
    // (走査の番号, 位置)
    let mut nz: Vec<(u16, u16)> = Vec::new();
    if peak(c) * inv + 0.38 >= 1.0 {
        for (i, &p) in sc.pos.iter().enumerate() {
            let x = c[p as usize];
            let a = (x.abs() * inv + 0.38) as i32;
            if a != 0 {
                q[p as usize] = if x < 0.0 { -a } else { a };
                nz.push((i as u16, p));
            }
        }
    }
    let mut pr = Probe { m, log: Vec::with_capacity(256) };
    let zero = zero_bits(m, w, h, rc);
    let jz = e0 + lambda * zero;
    let mut best: Option<(f32, f32, f32, usize, Vec<i32>)> = None;
    for pass in 0..2 {
        if nz.is_empty() {
            break;
        }
        pr.log.clear();
        let nb = bands(nz.last().unwrap().0 as usize);
        code_nb(&mut pr, w, h, rc, &mut q, nb);
        // 記録をバンドと係数に割り当てる
        let log = &pr.log;
        let mut k = 0;
        while k < log.len() && log[k].0 as usize == Cls::Bands as usize {
            k += 1;
        }
        let mut bb = 0.0; // バンド数の符号の累計
        let mut acc = 0.0; // バンドの中身の累計
        while k < log.len() && matches!(log[k].0, Cls::Tx | Cls::Tool) {
            acc += log[k].1;
            k += 1;
        }
        let mut dist = e0;
        let mut cut = (jz, 0usize);
        let mut z = 0; // nz の番号
        let mut drop: Vec<usize> = vec![];
        let mut full = 0.0;
        for b in 0..nb {
            bb += log[b].1;
            let (s0, en) = (if b == 0 { 0 } else { ENDS[b - 1] }, ENDS[b].min(sc.pos.len()));
            let k0 = k;
            while k < log.len() && log[k].0 as usize == Cls::K as usize {
                acc += log[k].1;
                k += 1;
            }
            let kbits: f32 = log[k0..k].iter().map(|l| l.1).sum();
            let z1 = z + nz[z..].iter().take_while(|a| (a.0 as usize) < en).count();
            let kk: i32 = nz[z..z1].iter().map(|a| q[a.1 as usize].abs()).sum();
            let kstep = kbits / (kk + 1) as f32;
            let mut i = s0;
            while z < z1 {
                let (t, p) = (nz[z].0 as usize, nz[z].1 as usize);
                // 手前の 0
                while i < t {
                    acc += log[k].1;
                    k += 1;
                    i += 1;
                }
                let mut gain = kstep;
                if i + 1 < en {
                    acc += log[k].1;
                    if q[p].abs() == 1 {
                        gain += log[k].1 - log[k].2;
                    }
                    k += 1;
                    while log[k].0 as usize == Cls::Mag as usize {
                        acc += log[k].1;
                        if q[p].abs() > 1 {
                            gain += log[k].1 * 0.5;
                        }
                        k += 1;
                    }
                }
                acc += log[k].1;
                if q[p].abs() == 1 {
                    gain += log[k].1;
                }
                k += 1;
                i += 1;
                let (x, o) = (c[p].abs(), q[p].abs());
                let (d0, d1) = ((x - deq(o)).powi(2), (x - deq(o - 1)).powi(2));
                dist += d0 - x * x;
                if d1 - d0 < lambda * gain {
                    drop.push(z);
                }
                z += 1;
            }
            let stop = if b + 1 < nb { log[b + 1].2 } else if nb < sc.nbands { log[nb].1 } else { 0.0 };
            full = bb + stop + acc;
            let j = dist + lambda * full;
            // 途中で切ったときの値は、最後のバンドの K の文脈の違いを無視した近似
            if j < cut.0 {
                cut = (j, b + 1);
            }
        }
        let j = dist + lambda * full;
        if best.as_ref().is_none_or(|a| j < a.0) {
            best = Some((j, full, dist, nb, q.clone()));
        }
        if pass == 1 {
            break;
        }
        let lim = if cut.1 == 0 { 0 } else { ENDS[cut.1 - 1] };
        let mut ch = false;
        for z in drop {
            let p = nz[z].1 as usize;
            q[p] -= q[p].signum();
            ch = true;
        }
        for a in &nz {
            if a.0 as usize >= lim && q[a.1 as usize] != 0 {
                q[a.1 as usize] = 0;
                ch = true;
            }
        }
        if !ch {
            break;
        }
        nz.retain(|a| q[a.1 as usize] != 0);
    }
    match best {
        Some((j, bits, dist, nb, q)) if j < jz => Quantized { q, bits, dist, nb },
        _ => {
            q.fill(0);
            Quantized { q, bits: zero, dist: e0, nb: 0 }
        }
    }
}

/// 係数がすべて 0 のときの符号量。
fn zero_bits(m: &Frozen, w: usize, h: usize, rc: &ResCtx) -> f32 {
    let mut s = Cost { m, c: 0.0 };
    code_nb(&mut s, w, h, rc, &mut [], 0);
    s.c
}

crate::predict::simd! {
/// 2 乗和
pub fn energy(c: &[f32]) -> f32 {
    let mut a = [0f32; 8];
    for r in c.chunks_exact(8) {
        for i in 0..8 {
            a[i] += r[i] * r[i];
        }
    }
    a.iter().sum::<f32>() + c.chunks_exact(8).remainder().iter().map(|x| x * x).sum::<f32>()
}
}

crate::predict::simd! {
/// 絶対値の最大
pub fn peak(c: &[f32]) -> f32 {
    let mut a = [0f32; 8];
    for r in c.chunks_exact(8) {
        for i in 0..8 {
            a[i] = a[i].max(r[i].abs());
        }
    }
    c.chunks_exact(8).remainder().iter().chain(&a).fold(0.0, |m, x| m.max(x.abs()))
}
}

/// 量子化せずに見積もる RD コスト (変換の向きの順位付け用)。
pub fn proxy(c: &[f32], st: i32, lambda: f32) -> f32 {
    let sf = st as f32 / (1 << CQ) as f32;
    c.iter()
        .map(|&x| {
            let a = x.abs() / sf;
            if a < 0.6 { x * x } else { (x * x).min(sf * sf / 14.0 + lambda * (5.5 + 1.6 * a.ln().max(0.0) * 1.443)) }
        })
        .sum()
}

/// 丸めだけの速い量子化 (符号量は 1 回だけ数える)。
#[allow(clippy::too_many_arguments)]
pub fn quantize_fast(m: &Frozen, w: usize, h: usize, rc: &ResCtx, c: &[f32], st: i32, lambda: f32, round: f32) -> Quantized {
    let sf = st as f32 / (1 << CQ) as f32;
    let e0: f32 = c.iter().map(|x| x * x).sum();
    let mut q = vec![0i32; c.len()];
    let mut dist = e0;
    let mut any = false;
    for (q, &x) in q.iter_mut().zip(c) {
        let v = (x.abs() / sf + round) as i32;
        if v != 0 {
            *q = if x < 0.0 { -v } else { v };
            dist += (x.abs() - dequant(v, st) as f32 / 16.0).powi(2) - x * x;
            any = true;
        }
    }
    let cost = |q: &mut [i32]| {
        let mut s = Cost { m, c: 0.0 };
        let nb = code(&mut s, w, h, rc, q).0;
        (s.c, nb)
    };
    if any {
        let (bits, nb) = cost(&mut q);
        if dist + lambda * bits < e0 + lambda {
            return Quantized { q, bits, dist, nb };
        }
        q.fill(0);
    }
    let (bits, _) = cost(&mut q);
    Quantized { q, bits, dist: e0, nb: 0 }
}
