//! 動画用の高速な符号化経路。
//! 動きは「粗い画像での推定 → 整数画素の降下 → 放物線の頂点 (閉形式)」で求め、
//! インターブロックの予測・変換・復元は 64 画素の行ごとに並列に行う。
use crate::block::{mix, Tree};
use crate::codec::RefFrame;
use crate::filter;
use crate::frame::{Frame, Plane, MAXV};
use crate::model::*;
use crate::predict::{self, sad, sad_pred, MODE_INTER};
use crate::entropy::Frozen;
use crate::residual::{dequant, quantize, step, ResCtx};
use crate::transform;
use std::sync::Arc;

/// 速さの設定。
#[derive(Clone, Copy, Debug)]
pub struct FastCfg {
    /// 1/4 画素の精密化の反復回数 (0: 放物線の頂点だけ)
    pub subpel: usize,
    /// 8x8 まで分割する
    pub small: bool,
    /// 2 枚目の参照フレームと 2 枚の重み付き和を使う
    pub ref2: bool,
    /// 平坦化のためのデッドゾーン (丸めの足し込み)
    pub round: f32,
    /// 細かい探索を打ち切る誤差 (1 画素あたり、量子化幅に対する比)
    pub quiet: f32,
    /// 動きだけの見積もりと同じ大きさのブロックで、有効バンド数がこれより少なければ分割を調べない (`rd` の経路)
    pub keep: u8,
    /// 係数の RD 最適化
    pub rdoq: bool,
    /// 最後の決定をアダマール変換後の誤差で行う
    pub satd: bool,
}

/// 粗い動き推定用の 1/4 縮小輝度。
pub fn small(p: &Plane) -> Plane {
    let (w, h) = (p.w / 4, p.h / 4);
    let mut o = Plane::new(w.max(1), h.max(1), 0);
    for y in 0..h {
        let r: [&[i16]; 4] = std::array::from_fn(|j| &p.v[(4 * y + j) * p.w..(4 * y + j + 1) * p.w]);
        for x in 0..w {
            let mut s = 8i32;
            for r in &r {
                for v in &r[4 * x..4 * x + 4] {
                    s += *v as i32;
                }
            }
            o.v[y * w + x] = (s >> 4) as i16;
        }
    }
    o
}

const CB: usize = 32; // 粗い推定のブロック (輝度の画素)

/// 縮小画像の 8x8 ブロックごとの動き (縮小画像の画素単位)。`up`: 1 段粗い動き場 (幅, 値) を 4 倍して初期値にする。
fn level(a: &Plane, b: &Plane, up: Option<&(usize, Vec<(i16, i16)>)>, range: i32) -> (usize, Vec<(i16, i16)>) {
    let (bw, bh) = (a.w.div_ceil(8), a.h.div_ceil(8));
    let mut out = vec![(0i16, 0i16); bw * bh];
    if a.w < 8 || a.h < 8 {
        return (bw, out);
    }
    let r = predict::RefPlane::new(b, 32);
    par_chunks(&mut out, bw, |by, row| {
        let mut prev = (0i32, 0i32);
        for (bx, o) in row.iter_mut().enumerate() {
            let (x, y) = ((bx * 8).min(a.w - 8), (by * 8).min(a.h - 8));
            let src = &a.v[y * a.w + x..];
            let cost = |mx: i32, my: i32, p: (i32, i32)| -> u32 {
                let q = r.off(x as i32 + mx, y as i32 + my, 8, 8);
                sad(src, a.w, &r.v[q..], r.s, 8, 8) + ((mx - p.0).abs() + (my - p.1).abs()).min(64) as u32 * 4
            };
            let mut best = (cost(0, 0, prev), 0, 0);
            let mut c = [prev; 5];
            if let Some((uw, uv)) = up {
                let uh = uv.len() / uw;
                let g = |i: usize, j: usize| { let m = uv[j.min(uh - 1) * uw + i.min(uw - 1)]; (m.0 as i32 * 4, m.1 as i32 * 4) };
                // 親と、最も近い隣の親
                let (ux, uy) = (bx / 4, by / 4);
                let nx = if bx % 4 < 2 { ux.saturating_sub(1) } else { ux + 1 };
                let ny = if by % 4 < 2 { uy.saturating_sub(1) } else { uy + 1 };
                c = [prev, g(ux, uy), g(nx, uy), g(ux, ny), g(nx, ny)];
            }
            for m in c {
                let k = cost(m.0, m.1, prev);
                if k < best.0 {
                    best = (k, m.0, m.1);
                }
            }
            if best.0 > 64 * 10 {
                // 2 画素おきの格子
                let (cx, cy) = if up.is_some() { (best.1, best.2) } else { (0, 0) };
                for my in (cy - range..=cy + range).step_by(2) {
                    for mx in (cx - range..=cx + range).step_by(2) {
                        let k = cost(mx, my, prev);
                        if k < best.0 {
                            best = (k, mx, my);
                        }
                    }
                }
            }
            for _ in 0..3 {
                let (cx, cy) = (best.1, best.2);
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let k = cost(cx + dx, cy + dy, prev);
                    if k < best.0 {
                        best = (k, cx + dx, cy + dy);
                    }
                }
                if (cx, cy) == (best.1, best.2) {
                    break;
                }
            }
            prev = (best.1, best.2);
            *o = (best.1 as i16, best.2 as i16);
        }
    });
    (bw, out)
}

/// 粗い動き: 1/16 縮小で広く (±256 画素)、1/4 縮小で狭く探す。1/4 画素単位で返す。
fn coarse(a: &Plane, b: &Plane) -> (usize, Vec<(i16, i16)>) {
    let top = level(&small(a), &small(b), None, 16);
    let (w, mut v) = level(a, b, Some(&top), 6);
    for m in &mut v {
        *m = ((m.0 * 16).clamp(-4096, 4092), (m.1 * 16).clamp(-4096, 4092));
    }
    (w, v)
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// `v` を `n` 個ずつに分けて並列に処理する。
pub fn par_chunks<T: Send>(v: &mut [T], n: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let nt = threads();
    if nt == 1 || v.len() <= n {
        v.chunks_mut(n).enumerate().for_each(|(i, c)| f(i, c));
        return;
    }
    let it = std::sync::Mutex::new(v.chunks_mut(n).enumerate());
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| loop {
                let Some((i, c)) = it.lock().unwrap().next() else { break };
                f(i, c);
            });
        }
    });
}

/// 1 行 (高さ 64) 分の書き込み先。
struct Row<'a> {
    y0: usize,
    p: [&'a mut [i16]; 3],
    trees: &'a mut [Tree],
    mvs: &'a mut [(i16, i16)],
}

pub struct Out {
    pub trees: Vec<Tree>,
    pub rec: Frame,
    /// 16x16 ごとの動き (次のフレームの初期値)
    pub mvs: Vec<(i16, i16)>,
}

/// 動き推定に使う 1 フレーム分の情報。
pub struct Ctx<'a> {
    fz: &'a Frozen,
    org: &'a Frame,
    refs: &'a [Arc<RefFrame>],
    /// 参照ごとの、前に求めた動き場を時間で伸縮したもの
    pmv: [Vec<(i16, i16)>; 2],
    /// 参照ごとの粗い動き
    cm: [(usize, Vec<(i16, i16)>); 2],
    w: usize,
    h: usize,
    mw: usize,
    st: [i32; 3],
    lam: f32,
    ls: f32,
    /// 参照までの時間の距離 (過去が正)
    dist: [i32; 2],
    /// 1 画素あたりの絶対差がこれより小さければ、残差は量子化でほぼ消える
    pub quiet: f32,
    pub c: FastCfg,
}

/// アダマールの絶対値和を絶対差の和の尺度に揃える係数。
const SATD: f32 = 1.0;
fn mvd_bits(a: (i32, i32), b: (i32, i32)) -> f32 {
    let f = |d: i32| if d == 0 { 0.5 } else { 2.5 + 2.0 * (d.unsigned_abs().ilog2() as f32) };
    if a == b { 0.7 } else { 2.0 + f(a.0 - b.0) + f(a.1 - b.1) }
}

/// 葉の候補: 参照元と、絶対差 + λ × 動きのビット数。
#[derive(Clone, Copy)]
pub struct Plan {
    pub src: Src,
    pub j: f32,
}

enum PNode {
    Leaf(Plan),
    Quad(Vec<Option<PNode>>),
}

impl Ctx<'_> {
    fn isad(&self, n: &Node, rf: u8, mv: (i32, i32)) -> f32 {
        let o = &self.org.p[0];
        let r = &self.refs[rf as usize].r.p[0];
        let q = r.off(n.x as i32 + (mv.0 >> 2), n.y as i32 + (mv.1 >> 2), n.w(), n.h());
        sad(&o.v[n.y * o.w + n.x..], o.w, &r.v[q..], r.s, n.w(), n.h()) as f32
    }

    /// 決定用の誤差: 8x8 アダマール変換の絶対値和 (設定で切り替え)。
    fn dist(&self, n: &Node, rf: u8, mv: (i32, i32), buf: &mut Vec<i32>) -> f32 {
        if !self.c.satd {
            return self.subsad(n, rf, mv);
        }
        predict::motion(&self.refs[rf as usize].r.p[0], n.x, n.y, n.w(), n.h(), mv, false, buf);
        self.err(n, buf)
    }

    fn err(&self, n: &Node, pred: &[i32]) -> f32 {
        let o = &self.org.p[0];
        let s = &o.v[n.y * o.w + n.x..];
        if self.c.satd { predict::satd_pred(s, o.w, pred, n.w()) as f32 * SATD } else { sad_pred(s, o.w, pred, n.w()) as f32 }
    }

    /// 1/4 画素の位置の絶対差。半画素画像 2 点の平均で近似する。
    fn subsad(&self, n: &Node, rf: u8, mv: (i32, i32)) -> f32 {
        let o = &self.org.p[0];
        self.subsad_to(&o.v[n.y * o.w + n.x..], o.w, n, rf, mv)
    }

    /// `subsad` の、原画の代わりに任意の目標 (幅 `os`) と比べる形。
    fn subsad_to(&self, src: &[i16], os: usize, n: &Node, rf: u8, mv: (i32, i32)) -> f32 {
        let r = &self.refs[rf as usize];
        let y = &r.r.p[0];
        // 半画素単位の点 -> (平面, 位置)
        let at = |hx: i32, hy: i32| -> &[i16] {
            let p = match (hx & 1, hy & 1) {
                (0, 0) => &y.v,
                (1, 0) => &r.half[0],
                (0, _) => &r.half[1],
                _ => &r.half[2],
            };
            &p[y.off(n.x as i32 + (hx >> 1), n.y as i32 + (hy >> 1), n.w(), n.h())..]
        };
        let a = at(mv.0 >> 1, mv.1 >> 1);
        if (mv.0 | mv.1) & 1 == 0 {
            return sad(src, os, a, y.s, n.w(), n.h()) as f32;
        }
        let b = at((mv.0 + 1) >> 1, (mv.1 + 1) >> 1);
        predict::sad_avg(src, os, a, b, y.s, n.w(), n.h()) as f32
    }

    /// 1 ブロックの動き推定。
    pub fn search(&self, n: &Node, rf: u8, cand: &[(i32, i32)], pred: (i32, i32)) -> Plan {
        let lim = |v: (i32, i32)| (v.0.clamp(-4096, 4092), v.1.clamp(-4096, 4092));
        let ls = self.ls;
        let mut b = (f32::MAX, (0, 0));
        for (i, &c) in cand.iter().enumerate() {
            let c = lim(((c.0 + 2) & !3, (c.1 + 2) & !3));
            if cand[..i].iter().any(|&d| ((d.0 + 2) & !3, (d.1 + 2) & !3) == c) {
                continue;
            }
            let j = self.isad(n, rf, c) + ls * mvd_bits(c, pred);
            if j < b.0 {
                b = (j, c);
            }
        }
        let px = (n.w() * n.h()) as f32;
        let mut nb = [f32::NAN; 4];
        if b.0 > px * self.quiet {
            for _ in 0..12 {
                let c = b.1;
                for (k, d) in [(-4, 0), (4, 0), (0, -4), (0, 4)].into_iter().enumerate() {
                    let v = lim((c.0 + d.0, c.1 + d.1));
                    nb[k] = self.isad(n, rf, v);
                    let j = nb[k] + ls * mvd_bits(v, pred);
                    if j < b.0 {
                        b = (j, v);
                    }
                }
                if b.1 == c {
                    break;
                }
            }
            // 放物線の頂点: 左右 (上下) の絶対差から 1/4 画素の位置を直接求める
            let c0 = self.isad(n, rf, b.1);
            let vtx = |l: f32, r: f32| -> i32 {
                let d = l + r - 2.0 * c0;
                if d > 0.0 { (2.0 * (l - r) / d).round().clamp(-2.0, 2.0) as i32 } else { 0 }
            };
            let sub = lim((b.1 .0 + vtx(nb[0], nb[1]), b.1 .1 + vtx(nb[2], nb[3])));
            if sub != b.1 && !nb[0].is_nan() {
                let j = self.subsad(n, rf, sub) + ls * mvd_bits(sub, pred);
                if j < b.0 {
                    b = (j, sub);
                }
            }
        }
        // 周囲と同じ動き (1/4 画素のまま) も調べる
        for &c in cand {
            if (c.0 | c.1) & 3 != 0 && c != b.1 {
                let c = lim(c);
                let j = self.subsad(n, rf, c) + ls * mvd_bits(c, pred);
                if j < b.0 {
                    b = (j, c);
                }
            }
        }
        if b.0 > px * self.quiet {
            for st in [2, 1] {
                for _ in 0..self.c.subpel {
                    let c = b.1;
                    for d in [(-st, 0), (st, 0), (0, -st), (0, st)] {
                        let v = lim((c.0 + d.0, c.1 + d.1));
                        let j = self.subsad(n, rf, v) + ls * mvd_bits(v, pred);
                        if j < b.0 {
                            b = (j, v);
                        }
                    }
                    if b.1 == c {
                        break;
                    }
                }
            }
        }
        if self.c.satd && b.0 > px * self.quiet {
            thread_local!(static B: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(vec![]) });
            b.0 = B.with_borrow_mut(|t| self.dist(n, rf, b.1, t)) + ls * mvd_bits(b.1, pred);
        }
        Plan { src: Src { mode: MODE_INTER, rf, mv: (b.1 .0 as i16, b.1 .1 as i16), ..Src::default() }, j: b.0 }
    }

    /// 時間方向と粗い推定からの出発点。
    pub fn starts(&self, n: &Node, rf: usize) -> Vec<(i32, i32)> {
        let c = Node { x: (n.x + n.w() / 2).min(self.w - 1), y: (n.y + n.h() / 2).min(self.h - 1), ..*n };
        let mut v = self.cands(&c, rf, (0, 0), (0, 0));
        v.drain(..3);
        v
    }

    /// 1 つ目の予測 a を固定し、(a + b) / 2 が原画に合うように b を取り直す。
    /// ブロックを空間の平面の一部とみて、動きと変形を最小二乗で推定する (ガウス・ニュートン法)。
    /// 線画 (原画の輪郭線) に近い画素を重く見て、隠れた部分などの大きな外れは軽く見る。
    /// `other`: 平均するもう一方の参照元。
    pub fn fit_warp(&self, n: &Node, src: Src, other: Option<Src>, base: &[i16; 6]) -> Option<Src> {
        let o = &self.org.p[0];
        let (w, h) = (n.w(), n.h());
        let (cx, cy) = ((n.x + w / 2) as i32, (n.y + h / 2) as i32);
        let pred = |s: &Src, out: &mut Vec<i32>| {
            let mv = (s.mv.0 as i32, s.mv.1 as i32);
            let r = &self.refs[s.rf as usize].r.p[0];
            if s.warped() {
                predict::warp(r, n.x, n.y, w, h, cx, cy, mv, &s.wp, false, out)
            } else {
                predict::motion(r, n.x, n.y, w, h, mv, false, out)
            }
        };
        let mut p = vec![];
        let mut t = vec![0i16; w * h];
        if let Some(b) = other {
            pred(&b, &mut p);
            predict::twice_minus(&o.v[n.y * o.w + n.x..], o.w, &p, w, &mut t);
        } else {
            for (t, r) in t.chunks_exact_mut(w).zip(o.v[n.y * o.w + n.x..].chunks(o.w)) {
                t.copy_from_slice(&r[..w]);
            }
        }
        // 線画: 原画の輪郭の強さ
        let line: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (n.x + i % w, n.y + i / w);
                let at = |x: usize, y: usize| o.v[y.min(o.h - 1) * o.w + x.min(o.w - 1)] as i32;
                let g = ((at(x + 1, y) - at(x.saturating_sub(1), y)).abs() + (at(x, y + 1) - at(x, y.saturating_sub(1))).abs()) as f32;
                0.25 + g / (g + 48.0)
            })
            .collect();
        let sad = |p: &[i32]| -> f32 { p.iter().zip(&t).zip(&line).map(|((p, t), l)| (p - *t as i32).abs() as f32 * l).sum() };
        let (hw, hh) = (w as f32 / 2.0, h as f32 / 2.0);
        let hs = hw.max(hh);
        let mut cur = src;
        pred(&cur, &mut p);
        let mut e = sad(&p);
        let e0 = e;
        let mut best = None;
        // 1 次の変形から始め、落ち着いたら遠近の項を加える
        let mut np = 6;
        for _ in 0..8 {
            let sigma = 2.0 * e / (w * h) as f32 + 4.0;
            let mut a = [[0f32; 8]; 8];
            let mut b = [0f32; 8];
            for y in 0..h {
                let r = &p[y * w..][..w];
                let (up, dn) = (&p[y.saturating_sub(1) * w..][..w], &p[(y + 1).min(h - 1) * w..][..w]);
                let gy_k = if y == 0 || y + 1 == h { 1.0 } else { 0.5 };
                let fy = (y as f32 + 0.5 - hh) / hs;
                for x in 0..w {
                    let gx = if x == 0 { (r[1] - r[0]) as f32 } else if x + 1 == w { (r[x] - r[x - 1]) as f32 } else { (r[x + 1] - r[x - 1]) as f32 * 0.5 };
                    let gy = (dn[x] - up[x]) as f32 * gy_k;
                    let d = (t[y * w + x] as i32 - r[x]) as f32;
                    let k = line[y * w + x] / (1.0 + (d / sigma) * (d / sigma));
                    let fx = (x as f32 + 0.5 - hw) / hs;
                    let q = gx * fx + gy * fy;
                    let j = [gx, gx * fx, gx * fy, gy, gy * fx, gy * fy, q * fx, q * fy];
                    for (u, a) in a.iter_mut().enumerate() {
                        let s = j[u] * k;
                        for (a, j) in a.iter_mut().zip(&j) {
                            *a += s * j;
                        }
                        b[u] += s * d;
                    }
                }
            }
            let Some(d) = solve_small(&mut a, &mut b, np) else { break };
            // 画素の動き -> 送る単位
            let c = cur.wp.map(|v| v as f32);
            let (l, q) = (512.0 / hs, 16384.0 / (hs * hs));
            let wp = warp_snap(n, base, [c[0] + d[1] * l, c[1] + d[2] * l, c[2] + d[4] * l, c[3] + d[5] * l, c[4] + d[6] * q, c[5] + d[7] * q]);
            let mv = |v: i16, d: f32| (v as f32 + (d * 4.0).clamp(-32.0, 32.0)).round().clamp(-4096.0, 4092.0) as i16;
            let next = Src { mv: (mv(cur.mv.0, d[0]), mv(cur.mv.1, d[3])), wp, ..cur };
            let same = next == cur;
            if !same {
                cur = next;
                pred(&cur, &mut p);
                let k = sad(&p);
                if k < e {
                    e = k;
                    best = Some(cur);
                    continue;
                }
            }
            if np == 8 || w.max(h) < 16 || best.is_none() {
                break;
            }
            np = 8;
            if !same {
                cur = best.unwrap();
                pred(&cur, &mut p);
            }
        }
        best.filter(|b| b.warped() && e < e0 * 0.97)
    }

    pub fn refine_bi(&self, n: &Node, a: Src, b: Src) -> Src {
        let o = &self.org.p[0];
        let (w, h) = (n.w(), n.h());
        let m = |s: Src, out: &mut Vec<i32>| predict::motion(&self.refs[s.rf as usize].r.p[0], n.x, n.y, w, h, (s.mv.0 as i32, s.mv.1 as i32), false, out);
        let mut pa = vec![];
        m(a, &mut pa);
        // 目標 = 2 x 原画 - a
        let mut t = vec![0i16; w * h];
        predict::twice_minus(&o.v[n.y * o.w + n.x..], o.w, &pa, w, &mut t);
        let cost = |s: Src| {
            let mv = (s.mv.0 as i32, s.mv.1 as i32);
            self.subsad_to(&t, w, n, s.rf, mv) * 0.5 + self.ls * mvd_bits(mv, (b.mv.0 as i32, b.mv.1 as i32))
        };
        let mut best = (cost(b), b);
        for st in [4, 2, 1] {
            for _ in 0..3 {
                let c = best.1;
                for d in [(-st, 0), (st, 0), (0, -st), (0, st)] {
                    let s = Src { mv: ((c.mv.0 + d.0).clamp(-4096, 4092), (c.mv.1 + d.1).clamp(-4096, 4092)), ..b };
                    let j = cost(s);
                    if j < best.0 {
                        best = (j, s);
                    }
                }
                if best.1 == c {
                    break;
                }
            }
        }
        best.1
    }

    /// 原画の周囲の画素を使ったイントラの見積もり。
    fn intra_plan(&self, n: &Node, buf: &mut Vec<i32>) -> Plan {
        let o = &self.org.p[0];
        let bd = predict::border(o, n.x, n.y, n.w(), n.h(), 8, |x, y| x >= 0 && y >= 0 && x < self.w as i32 && y < self.h as i32 && (y < n.y as i32 || x < n.x as i32) && y < (n.y + n.h()) as i32);
        let mut b = Plan { src: Src::default(), j: f32::MAX };
        for m in [0u8, 1, 2, 11, 27, 19] {
            predict::intra(m as usize, &bd, n.w(), n.h(), buf);
            let j = self.err(n, buf) * 1.05 + self.ls * if m < 3 { 5.0 } else { 9.0 };
            if j < b.j {
                b = Plan { src: Src { mode: m, ..Src::default() }, j };
            }
        }
        b
    }

    /// 参照 rf の動きを、もう一方の参照までの時間の距離に合わせて伸縮する。
    fn other(&self, m: (i16, i16), rf: usize) -> (i32, i32) {
        let (a, b) = (self.dist[rf].max(-64), self.dist[1 - rf]);
        let f = |v: i16| if a == 0 { 0 } else { v as i32 * b / a };
        (f(m.0), f(m.1))
    }

    fn cands(&self, n: &Node, rf: usize, left: (i32, i32), up: (i32, i32)) -> Vec<(i32, i32)> {
        let t = |a: (i16, i16)| (a.0 as i32, a.1 as i32);
        let mut v = vec![left, up, (0, 0)];
        let (gx, gy) = (n.x / 16, n.y / 16);
        let at = |x: usize, y: usize| self.pmv[rf].get(y * self.mw + x.min(self.mw - 1)).map(|&a| t(a));
        v.extend(at(gx, gy));
        v.extend(at(gx + 1, gy + 1));
        let (cw, cm) = &self.cm[rf];
        v.extend(cm.get(n.y / CB * cw + n.x / CB).map(|&a| t(a)));
        v
    }

    /// (x, y) から始まる 1 辺 2^lw の、動きだけで決めた分割。8x8 ごとの (葉の log2, 予測)。
    pub fn guide(&self, x: usize, y: usize, lw: usize) -> Vec<(u8, Src)> {
        let k = 1usize << (lw - 6);
        let s = 8 * k;
        let mut o = vec![(3u8, Src::default()); s * s];
        let mut top = vec![None; k * k];
        for j in 0..k {
            for i in 0..k {
                let (gx, gy) = (x + 64 * i, y + 64 * j);
                if gx >= self.w || gy >= self.h {
                    continue;
                }
                let g = self.guide64(gx, gy);
                top[j * k + i] = (g[0].0 == 6).then_some(g[0].1);
                for (r, q) in g.chunks_exact(8).enumerate() {
                    o[(8 * j + r) * s + 8 * i..][..8].copy_from_slice(q);
                }
            }
        }
        // 動きのほぼ同じ 64x64 の組は、大きな葉も調べる
        let near = |a: &Src, b: &Src| a.mode == b.mode && a.rf == b.rf && (a.mv.0 - b.mv.0).abs() <= 2 && (a.mv.1 - b.mv.1).abs() <= 2;
        for l in 7..=lw {
            let m = 1usize << (l - 6);
            for j in (0..k).step_by(m) {
                for i in (0..k).step_by(m) {
                    let a = top[j * k + i];
                    if a.is_some_and(|a| (0..m * m).all(|t| top[(j + t / m) * k + i + t % m].is_some_and(|b| near(&a, &b)))) {
                        for r in 8 * j..8 * (j + m) {
                            o[r * s + 8 * i..][..8 * m].iter_mut().for_each(|v| v.0 = l as u8);
                        }
                    }
                }
            }
        }
        o
    }

    fn guide64(&self, x: usize, y: usize) -> Vec<(u8, Src)> {
        let mut st = State { y0: y, s: self.w / 8, mv: vec![(0, 0); 8 * (self.w / 8)], pred: (0, 0), buf: vec![] };
        let mut o = vec![(3u8, Src::default()); 64];
        fn walk(n: &Node, p: &PNode, x: usize, y: usize, o: &mut [(u8, Src)]) {
            match p {
                PNode::Leaf(p) => {
                    for j in 0..n.h() / 8 {
                        for i in 0..n.w() / 8 {
                            o[((n.y - y) / 8 + j) * 8 + (n.x - x) / 8 + i] = (n.lw as u8, p.src);
                        }
                    }
                }
                PNode::Quad(v) => {
                    for (c, p) in n.children(Split::Quad).iter().zip(v) {
                        if let Some(p) = p {
                            walk(c, p, x, y, o);
                        }
                    }
                }
            }
        }
        let n = Node { x, y, lw: 6, lh: 6, bt: 0 };
        if let Some((_, p)) = self.plan(&n, &mut st) {
            walk(&n, &p, x, y, &mut o);
        }
        o
    }

    /// 分割と動きの決定 (下から上へまとめる)。
    fn plan(&self, n: &Node, st: &mut State) -> Option<(f32, PNode)> {
        if n.x >= self.w || n.y >= self.h {
            return None;
        }
        let forced = n.x + n.w() > self.w || n.y + n.h() > self.h;
        let ch = n.children(Split::Quad);
        let hdr = 4.0 * self.ls; // 葉 1 つ分の構文
        if !forced && n.lw >= 5 {
            // 近傍の動きのままで全体が十分に合うなら、細かく調べない
            let (l, u) = st.near(n);
            let mut c = self.cands(n, 0, l, u);
            c.truncate(4);
            let lim = 256.0 * self.quiet;
            for (i, &m) in c.iter().enumerate() {
                if c[..i].contains(&m) {
                    continue;
                }
                let mut s = 0.0;
                let mut ok = true;
                'o: for y in (0..n.h()).step_by(16) {
                    for x in (0..n.w()).step_by(16) {
                        let k = self.subsad(&Node { x: n.x + x, y: n.y + y, lw: 4, lh: 4, bt: 0 }, 0, m);
                        if k > lim {
                            ok = false;
                            break 'o;
                        }
                        s += k;
                    }
                }
                if ok {
                    st.pred = l;
                    let p = Plan { src: Src { mode: MODE_INTER, rf: 0, mv: (m.0 as i16, m.1 as i16), ..Src::default() }, j: s + self.ls * mvd_bits(m, l) + hdr };
                    st.set(n, p.src);
                    return Some((p.j, PNode::Leaf(p)));
                }
            }
        }
        if n.lw > 4 || forced {
            let mut v = vec![];
            let mut js = hdr * 0.3;
            for c in &ch {
                match self.plan(c, st) {
                    Some((j, p)) => {
                        js += j;
                        v.push(Some(p));
                    }
                    None => v.push(None),
                }
            }
            if forced {
                return Some((js, PNode::Quad(v)));
            }
            // 子の動きのどれか 1 つでまとめて表せるか
            let mut c: Vec<Src> = vec![];
            for p in v.iter().flatten() {
                match p {
                    PNode::Leaf(p) if p.src.mode == MODE_INTER => {
                        if !c.contains(&p.src) {
                            c.push(p.src);
                        }
                    }
                    _ => return Some((js, PNode::Quad(v))),
                }
            }
            let mut b = Plan { src: c[0], j: f32::MAX };
            for s in c {
                let mv = (s.mv.0 as i32, s.mv.1 as i32);
                let j = self.dist(n, s.rf, mv, &mut st.buf) + self.ls * mvd_bits(mv, st.pred) + hdr;
                if j < b.j {
                    b = Plan { src: s, j };
                }
            }
            if b.j <= js {
                st.set(n, b.src);
                return Some((b.j, PNode::Leaf(b)));
            }
            return Some((js, PNode::Quad(v)));
        }
        let (l, u) = st.near(n);
        let cd = self.cands(n, 0, l, u);
        st.pred = l;
        let mut b = self.search(n, 0, &cd, l);
        let px = (n.w() * n.h()) as f32;
        if self.c.ref2 && self.refs.len() > 1 && b.j > px * self.quiet {
            let m = self.other(b.src.mv, 0);
            let mut c = self.cands(n, 1, m, m);
            c.dedup();
            let mut p = self.search(n, 1, &c, m);
            p.j += 2.0 * self.ls;
            if p.j < b.j {
                b = p;
            }
        }
        b.j += hdr;
        if b.j > px * (self.quiet * 2.0).max(6.0) {
            let i = self.intra_plan(n, &mut st.buf);
            if i.j + hdr < b.j {
                b = Plan { j: i.j + hdr, ..i };
            }
        }
        st.set(n, b.src);
        if self.c.small && n.lw == 4 && b.j - hdr > px * (self.quiet * 1.5).max(4.0) {
            let mut js = hdr * 0.5;
            let mut v = vec![];
            let m = (b.src.mv.0 as i32, b.src.mv.1 as i32);
            for c in &ch {
                let (l, u) = st.near(c);
                let mut p = self.search(c, 0, &[m, l, u], l);
                p.j += hdr;
                js += p.j;
                st.set(c, p.src);
                v.push(Some(PNode::Leaf(p)));
                if js >= b.j {
                    break;
                }
            }
            if js < b.j {
                return Some((js, PNode::Quad(v)));
            }
            st.set(n, b.src);
        }
        Some((b.j, PNode::Leaf(b)))
    }

    /// 残差の変換と量子化。戻り値は (係数, 有効なら逆量子化した残差)。
    fn residual(&self, pl: usize, n: &Node, pred: &[i32], t: &mut Tmp) -> (Vec<i32>, bool) {
        let s = (pl > 0) as usize;
        let (x, y, w, h) = (n.x >> s, n.y >> s, n.w() >> s, n.h() >> s);
        let o = &self.org.p[pl];
        let k = w.min(32) * h.min(32);
        let sf = self.st[pl] as f32 / 16.0;
        t.res.clear();
        let mut a = 0u64;
        for j in 0..h {
            for (p, q) in o.v[(y + j) * o.w + x..(y + j) * o.w + x + w].iter().zip(&pred[j * w..(j + 1) * w]) {
                let d = *p as i32 - q;
                a += (d * d) as u64;
                t.res.push(d);
            }
        }
        // 全エネルギーが量子化の境目に届かなければ、係数はすべて 0 になる
        let th = sf * (1.0 - self.c.round);
        if (a as f32) < th * th {
            return (vec![0; k], false);
        }
        transform::forward(0, w, h, &t.res, &mut t.c);
        if self.c.rdoq {
            let rc = ResCtx { chroma: pl > 0, nl: 15, na: 15, cls: 4, other: 0, dir: 0, ktx: false, tools: false, tool: 0, act: 0, hint: 0 };
            let q = quantize(self.fz, w, h, &rc, &t.c, self.st[pl], self.lam * 0.8);
            if q.nb == 0 {
                return (q.q, false);
            }
            t.dq.clear();
            t.dq.extend(q.q.iter().map(|&q| dequant(q, self.st[pl])));
            transform::inverse(0, w, h, &t.dq, &mut t.res);
            return (q.q, true);
        }
        let (inv, r) = (1.0 / sf, self.c.round);
        let mut gain = 0f32;
        let mut bits = 4f32;
        let mut q = vec![0i32; k];
        for (q, &c) in q.iter_mut().zip(&t.c) {
            let v = (c.abs() * inv + r) as i32;
            if v != 0 {
                *q = if c < 0.0 { -v } else { v };
                let d = dequant(v, self.st[pl]) as f32 / 16.0 - c.abs();
                gain += c * c - d * d;
                bits += 5.0 + 1.6 * (v as f32).log2();
            }
        }
        if gain <= self.lam * bits {
            q.fill(0);
            return (q, false);
        }
        t.dq.clear();
        t.dq.extend(q.iter().map(|&q| dequant(q, self.st[pl])));
        transform::inverse(0, w, h, &t.dq, &mut t.res);
        (q, true)
    }

    fn realize(&self, n: &Node, p: Option<PNode>, row: &mut Row, t: &mut Tmp) -> Tree {
        match p {
            None => Tree::Split(Split::None, vec![]),
            Some(PNode::Quad(mut v)) => {
                v.resize_with(4, || None);
                let k = n.children(Split::Quad).iter().zip(v).map(|(c, p)| self.realize(c, p, row, t)).collect();
                self.merge(Tree::Split(Split::Quad, k), n)
            }
            Some(PNode::Leaf(p)) => {
                let mut lf = Leaf { src: [p.src, Src::default()], cmode: 1, ..Leaf::default() };
                if p.src.mode != MODE_INTER {
                    return Tree::Leaf(lf); // 周囲の復元が要るので後で求める
                }
                for y in n.y / 16..(n.y + n.h()).div_ceil(16) {
                    for x in n.x / 16..(n.x + n.w()).div_ceil(16).min(self.mw) {
                        row.mvs[(y - row.y0 / 16) * self.mw + x] = if p.src.rf == 0 { p.src.mv } else { let m = self.other(p.src.mv, 1); (m.0 as i16, m.1 as i16) };
                    }
                }
                let mut j = p.j;
                if self.c.ref2 && self.refs.len() > 1 {
                    j = self.try_blend(n, &mut lf, j, t);
                }
                // 左か上のブロックの予測をそのまま使う (継承) と動きのビットが要らない
                let g = [(n.x > 0).then(|| (n.x - 1, n.y + n.h() - 1)), (n.y > row.y0).then(|| (n.x + n.w() - 1, n.y - 1))];
                for (x, y) in g.into_iter().flatten() {
                    let Some(Some((s, b))) = t.done.get((y - row.y0).min(63) / 8 * (self.w / 8) + x / 8).copied() else { continue };
                    if s == lf.src && b == lf.blend {
                        break;
                    }
                    let l2 = Leaf { src: s, blend: b, ..lf.clone() };
                    self.predict(0, n, &l2, t);
                    let c = self.err(n, &t.pred) + 5.0 * self.ls;
                    if c < j {
                        j = c;
                        lf = l2;
                    }
                }
                for y in (n.y - row.y0) / 8..((n.y - row.y0 + n.h()) / 8).min(8) {
                    for x in n.x / 8..((n.x + n.w()) / 8).min(self.w / 8) {
                        t.done[y * (self.w / 8) + x] = Some((lf.src, lf.blend));
                    }
                }
                for pl in 0..3 {
                    let s = (pl > 0) as usize;
                    let (x, y, w) = (n.x >> s, (n.y - row.y0) >> s, n.w() >> s);
                    self.predict(pl, n, &lf, t);
                    let pred = std::mem::take(&mut t.pred);
                    let (q, any) = self.residual(pl, n, &pred, t);
                    lf.nb[pl] = any as u8;
                    lf.q[pl] = q;
                    put(row.p[pl], self.w >> s, x, y, w, &pred, any.then_some(&t.res));
                    t.pred = pred;
                }
                Tree::Leaf(lf)
            }
        }
    }

    fn predict(&self, pl: usize, n: &Node, lf: &Leaf, t: &mut Tmp) {
        let s = (pl > 0) as usize;
        let m = |a: Src, out: &mut Vec<i32>| predict::motion(&self.refs[a.rf as usize].r.p[pl], n.x >> s, n.y >> s, n.w() >> s, n.h() >> s, (a.mv.0 as i32, a.mv.1 as i32), pl > 0, out);
        m(lf.src[0], &mut t.pred);
        if lf.blend > 0 {
            m(lf.src[1], &mut t.buf);
            mix(&mut t.pred, &t.buf, lf.blend);
        }
    }

    /// 2 枚の参照フレームの平均が良ければ使う。
    fn try_blend(&self, n: &Node, lf: &mut Leaf, j: f32, t: &mut Tmp) -> f32 {
        if j < (n.w() * n.h()) as f32 * self.quiet {
            return j;
        }
        let a = lf.src[0];
        let m = self.other(a.mv, a.rf as usize);
        let c = self.cands(n, 1 - a.rf as usize, m, m);
        let p = self.search(n, 1 - a.rf, &c, m);
        let mut l2 = lf.clone();
        l2.src[1] = p.src;
        l2.blend = 1;
        self.predict(0, n, &l2, t);
        let c = self.err(n, &t.pred) + self.ls * (8.0 + mvd_bits((p.src.mv.0 as i32, p.src.mv.1 as i32), m));
        if c < j - 4.0 * self.ls {
            *lf = l2;
            return c + 4.0 * self.ls;
        }
        j
    }

    /// 残差がなく同じ動きの 4 つの葉は 1 つにまとめる。
    fn merge(&self, t: Tree, n: &Node) -> Tree {
        merge(t, n)
    }
}

fn merge(t: Tree, n: &Node) -> Tree {
    let Tree::Split(Split::Quad, v) = &t else { return t };
    let mut f: Option<&Leaf> = None;
    for c in v {
        let Tree::Leaf(l) = c else { return t };
        if l.nb != [0; 3] || !l.lines.is_empty() || l.src[0].mode != MODE_INTER || f.is_some_and(|f| f.src != l.src || f.blend != l.blend) {
            return t;
        }
        f = Some(l);
    }
    let Some(f) = f else { return t };
    let mut l = f.clone();
    for pl in 0..3 {
        let s = (pl > 0) as usize;
        l.q[pl] = vec![0; (n.w() >> s).min(32) * (n.h() >> s).min(32)];
    }
    Tree::Leaf(l)
}

fn put(d: &mut [i16], s: usize, x: usize, y: usize, w: usize, pred: &[i32], res: Option<&Vec<i32>>) {
    for (j, p) in pred.chunks_exact(w).enumerate() {
        let o = &mut d[(y + j) * s + x..(y + j) * s + x + w];
        match res {
            Some(r) => {
                for ((o, p), r) in o.iter_mut().zip(p).zip(&r[j * w..]) {
                    *o = (p + r).clamp(0, MAXV) as i16;
                }
            }
            None => {
                for (o, p) in o.iter_mut().zip(p) {
                    *o = *p as i16;
                }
            }
        }
    }
}

#[derive(Default)]
struct Tmp {
    pred: Vec<i32>,
    buf: Vec<i32>,
    res: Vec<i32>,
    c: Vec<f32>,
    dq: Vec<i32>,
    /// この行で決まった予測 (8x8 ごと)
    done: Vec<Option<([Src; 2], u8)>>,
}

/// 行の中での直前の動き (8x8 ごと)。
struct State {
    y0: usize,
    s: usize,
    mv: Vec<(i32, i32)>, // 8 行 x (幅 / 8)
    pred: (i32, i32),
    buf: Vec<i32>,
}

impl State {
    fn set(&mut self, n: &Node, s: Src) {
        for y in (n.y - self.y0) / 8..((n.y - self.y0 + n.h()) / 8).min(8) {
            for x in n.x / 8..((n.x + n.w()) / 8).min(self.s) {
                self.mv[y * self.s + x] = (s.mv.0 as i32, s.mv.1 as i32);
            }
        }
    }
    fn near(&self, n: &Node) -> ((i32, i32), (i32, i32)) {
        let (x, y) = (n.x / 8, (n.y - self.y0) / 8);
        let l = if x > 0 { self.mv[y * self.s + x - 1] } else { (0, 0) };
        let u = if y > 0 { self.mv[(y - 1) * self.s + x] } else { l };
        (l, u)
    }
}

/// 動き推定の準備 (粗い動きと、参照の動き場の伸縮)。
#[allow(clippy::too_many_arguments)]
pub fn prepare<'a>(org: &'a Frame, sm: &Plane, poc: i32, refs: &'a [Arc<RefFrame>], qp: i32, cqp: i32, lambda: f32, c: FastCfg, fz: &'a Frozen) -> Ctx<'a> {
    let (w, h) = (org.p[0].w, org.p[0].h);
    let refs = if c.ref2 { refs } else { &refs[..1] };
    let dist: [i32; 2] = std::array::from_fn(|i| refs.get(i).map_or(1, |r| r.gap(poc)));
    let cm: [_; 2] = std::array::from_fn(|i| refs.get(i).map_or((1, vec![]), |r| coarse(sm, &r.small)));
    // 参照フレーム自身の動き場を、今のフレームからの距離に伸縮して初期値にする
    let pmv: [Vec<(i16, i16)>; 2] = std::array::from_fn(|i| {
        let Some(r) = refs.iter().min_by_key(|r| (!r.mid, (poc - r.poc).abs(), r.mvs.is_empty())).filter(|r| r.mdist != 0) else { return vec![] };
        let f = |v: i16| (v as i32 * dist[i] / r.mdist).clamp(-4000, 4000) as i16;
        r.mvs.iter().map(|m| (f(m.0), f(m.1))).collect()
    });
    let mw = w.div_ceil(16);
    Ctx { fz, org, refs, pmv, cm, dist, w, h, mw, st: [step(qp), step(cqp), step(cqp)], lam: lambda, ls: lambda.sqrt() * 0.8, quiet: (step(qp) as f32 / 16.0 * c.quiet).max(1.2), c }
}

/// P / B フレームの高速な解析と復元。イントラの葉は `finish_intra` で埋める。
pub fn analyze(cx: &Ctx) -> Out {
    let (w, h, mw) = (cx.w, cx.h, cx.mw);
    let mut rec = Frame::new(w, h);
    let mut mvs = vec![(0, 0); mw * h.div_ceil(16)];
    let (bw, bh) = (w.div_ceil(64), h.div_ceil(64));
    let mut trees: Vec<Tree> = (0..bw * bh).map(|_| Tree::Split(Split::None, vec![])).collect();
    {
        let [a, b, d] = &mut rec.p;
        let mut rows: Vec<Row> = a
            .v
            .chunks_mut(64 * w)
            .zip(b.v.chunks_mut(32 * (w / 2)))
            .zip(d.v.chunks_mut(32 * (w / 2)))
            .zip(trees.chunks_mut(bw))
            .zip(mvs.chunks_mut(4 * mw))
            .enumerate()
            .map(|(i, ((((y, u), v), t), m))| Row { y0: i * 64, p: [y, u, v], trees: t, mvs: m })
            .collect();
        par_chunks(&mut rows, 1, |_, r| {
            let r = &mut r[0];
            let mut st = State { y0: r.y0, s: w / 8, mv: vec![(0, 0); 8 * (w / 8)], pred: (0, 0), buf: vec![] };
            let mut t = Tmp { done: vec![None; w], ..Tmp::default() };
            for i in 0..bw {
                let n = Node { x: i * 64, y: r.y0, lw: 6, lh: 6, bt: 0 };
                let p = cx.plan(&n, &mut st);
                r.trees[i] = cx.realize(&n, p.map(|p| p.1), r, &mut t);
            }
        });
    }
    // 64 の木を 256 の木にまとめる
    let mut it: Vec<Option<Tree>> = trees.into_iter().map(Some).collect();
    let mut out = vec![];
    for y in (0..h).step_by(256) {
        for x in (0..w).step_by(256) {
            out.push(gather(&mut it, bw, w, h, &Node { x, y, lw: 8, lh: 8, bt: 0 }));
        }
    }
    Out { trees: out, rec, mvs }
}

fn gather(t: &mut [Option<Tree>], bw: usize, w: usize, h: usize, n: &Node) -> Tree {
    if n.x >= w || n.y >= h {
        return Tree::Split(Split::None, vec![]);
    }
    if n.lw == 6 {
        return t[n.y / 64 * bw + n.x / 64].take().unwrap();
    }
    let v = n.children(Split::Quad).iter().map(|c| gather(t, bw, w, h, c)).collect();
    let q = Tree::Split(Split::Quad, v);
    if n.x + n.w() > w || n.y + n.h() > h { q } else { merge(q, n) }
}

// ---- デブロック ----

simd! {
/// 1 本の境界を滑らかにする。段差 d が量子化で生じうる大きさのときだけ、離れるほど弱い補正を足す。
pub fn edge_rows(r: [&mut [i16]; 6], lim: i32) {
    let [p2, p1, p0, q0, q1, q2] = r;
    let n = p2.len();
    let (p1, p0, q0, q1, q2) = (&mut p1[..n], &mut p0[..n], &mut q0[..n], &mut q1[..n], &mut q2[..n]);
    for i in 0..n {
        let (a2, a1, a0, b0, b1, b2) = (p2[i] as i32, p1[i] as i32, p0[i] as i32, q0[i] as i32, q1[i] as i32, q2[i] as i32);
        let d = b0 - a0;
        // 両側が平らで、段差だけがある場合に限る
        let act = (a2 - a1).abs() + (a1 - a0).abs() + (b1 - b0).abs() + (b2 - b1).abs();
        let on = (d.abs() < lim) as i32 & (act * 2 < lim) as i32;
        let d = d * on;
        let m = lim >> 1;
        let c = |v: i32| v.clamp(-m, m);
        p0[i] = (a0 + c((d * 3 + 4) >> 3)) as i16;
        q0[i] = (b0 - c((d * 3 + 4) >> 3)) as i16;
        p1[i] = (a1 + c((d + 2) >> 2)) as i16;
        q1[i] = (b1 - c((d + 2) >> 2)) as i16;
        p2[i] = (a2 + c((d + 4) >> 3)) as i16;
        q2[i] = (b2 - c((d + 4) >> 3)) as i16;
    }
}
}
use predict::simd;

/// 境界の強さ: 0 = 掛けない。残差か動きの違いがある所だけ。
fn strength(a: &Unit, b: &Unit) -> i32 {
    if a.mode != MODE_INTER || b.mode != MODE_INTER {
        3
    } else if a.nb[0] | b.nb[0] != 0 {
        2
    } else if a.blend != b.blend || (0..if a.blend > 0 { 2 } else { 1 }).any(|i| {
        let (p, q) = (&a.src[i], &b.src[i]);
        p.mode != q.mode || p.rf != q.rf || (p.mv.0 as i32 - q.mv.0 as i32).abs() >= 4 || (p.mv.1 as i32 - q.mv.1 as i32).abs() >= 4
    }) {
        1
    } else {
        0
    }
}

/// 参照に使う前の復元画像に掛ける軽いデブロック。
pub fn deblock(f: &mut Frame, un: &Units, qp: i32, cqp: i32) {
    for pl in 0..3 {
        let s = (pl > 0) as usize;
        let u = 8 >> s; // 1 単位の画素数
        let base = step(if pl == 0 { qp } else { cqp }) / 16;
        let lim = |k: i32| (base * [0, 5, 8, 11][k as usize] >> 3).max(if k > 0 { 1 } else { 0 });
        let w = f.p[pl].w;
        let same = |i: usize, j: usize| {
            // 同じブロックの内部か
            let (a, b) = (&un.v[i], &un.v[j]);
            a.lw == b.lw && a.lh == b.lh
        };
        // 縦の境界 (行ごとに並列)
        par_chunks(&mut f.p[pl].v, w * u * 8, |k, rows| {
            for (j, r) in rows.chunks_mut(w * u).enumerate() {
                let uy = k * 8 + j;
                for ux in 1..un.w {
                    let i = uy * un.w + ux;
                    if same(i, i - 1) && ux * 8 % (1 << un.v[i].lw) != 0 {
                        continue;
                    }
                    let l = lim(strength(&un.v[i - 1], &un.v[i]));
                    if l > 0 {
                        for r in r.chunks_mut(w) {
                            let q = &mut r[ux * u - 3..ux * u + 3];
                            let mut t = [[0i16; 1]; 6];
                            for i in 0..6 {
                                t[i][0] = q[i];
                            }
                            let [a, b, c, d, e, g] = &mut t;
                            edge_scalar([a, b, c, d, e, g], l);
                            for i in 0..6 {
                                q[i] = t[i][0];
                            }
                        }
                    }
                }
            }
        });
        // 横の境界: 境界と境界の中間で行を区切って並列にする
        let hu = u / 2;
        let (head, body) = f.p[pl].v.split_at_mut(w * hu);
        let _ = head; // 先頭の半単位には境界がない
        par_chunks(body, w * u * 8, |k, rows| {
            for (j, r) in rows.chunks_mut(w * u).enumerate() {
                let uy = k * 8 + j + 1;
                if uy >= un.h || r.len() < w * u {
                    continue;
                }
                // r は境界の上 hu 行と下 hu 行。3 画素ずつ使う (色差は 2 画素しかないので上下 1 行は次の区切りに掛かる)
                let e = hu * w;
                let (up, dn) = r.split_at_mut(e);
                for ux in 0..un.w {
                    let i = uy * un.w + ux;
                    if same(i, i - un.w) && uy * 8 % (1 << un.v[i].lh) != 0 {
                        continue;
                    }
                    let l = lim(strength(&un.v[i - un.w], &un.v[i]));
                    if l == 0 {
                        continue;
                    }
                    let (x0, x1) = (ux * u, ux * u + u);
                    if hu >= 3 {
                        let (a, b) = up[(hu - 3) * w..].split_at_mut(w);
                        let (b, c) = b.split_at_mut(w);
                        let (d, g) = dn.split_at_mut(w);
                        let (g, h) = g.split_at_mut(w);
                        edge_rows([&mut a[x0..x1], &mut b[x0..x1], &mut c[x0..x1], &mut d[x0..x1], &mut g[x0..x1], &mut h[x0..x1]], l);
                    } else {
                        // 色差: 2 画素だけを使う
                        for x in x0..x1 {
                            let (a1, a0, b0, b1) = (up[x] as i32, up[w + x] as i32, dn[x] as i32, dn[w + x] as i32);
                            let d = b0 - a0;
                            if d.abs() < l && ((a1 - a0).abs() + (b1 - b0).abs()) * 2 < l {
                                let c = (d * 3 + 4) >> 3;
                                up[w + x] = (a0 + c) as i16;
                                dn[x] = (b0 - c) as i16;
                                up[x] = (a1 + ((d + 4) >> 3)) as i16;
                                dn[w + x] = (b1 - ((d + 4) >> 3)) as i16;
                            }
                        }
                    }
                }
            }
        });
    }
}

#[inline(always)]
fn edge_scalar(r: [&mut [i16; 1]; 6], lim: i32) {
    let v = r.each_ref().map(|a| a[0] as i32);
    let d = v[3] - v[2];
    let act = (v[0] - v[1]).abs() + (v[1] - v[2]).abs() + (v[4] - v[3]).abs() + (v[5] - v[4]).abs();
    if d.abs() >= lim || act * 2 >= lim {
        return;
    }
    let m = lim >> 1;
    let c = |a: i32| a.clamp(-m, m);
    let k = [c((d + 4) >> 3), c((d + 2) >> 2), c((d * 3 + 4) >> 3)];
    for i in 0..3 {
        r[i][0] = (v[i] + k[i]) as i16;
        r[5 - i][0] = (v[5 - i] - k[i]) as i16;
    }
}

/// フィルターの種類: 0 = なし, 1 = 学習済み, 2 = 軽いデブロック。`shape`: 形で選ぶフィルターを掛ける所と、B フレームか
pub fn apply_filter(kind: u8, f: Frame, un: &Units, qp: i32, cqp: i32, shape: (crate::shape::Pick, bool), taps: &crate::restore::Taps) -> Option<Frame> {
    match kind {
        0 => Some(f),
        1 => filter::apply(&f, un, qp),
        2 | 3 => {
            let mut f = f;
            deblock(&mut f, un, qp, cqp);
            if shape.0 != [false; 2] {
                crate::shape::apply(&mut f.p[0], un, step(qp), shape.1, shape.0);
            }
            if kind == 3 {
                crate::restore::apply(&mut f, taps);
            }
            Some(f)
        }
        _ => None,
    }
}

/// 波状並列: 各フレームの行 y の x 番目は、行 y-1 の x+1 番目までが終わってから処理する。
/// 複数のフレームを同時に進め、手の空いたスレッドは処理できるブロックを順に取る。
pub fn waves(nf: usize, bw: usize, bh: usize, f: impl Fn(usize, usize, usize) + Sync) {
    use std::sync::{Condvar, Mutex};
    struct St {
        /// 行ごとの (終わった個数, 処理中か)
        row: Vec<(usize, bool)>,
        left: usize,
    }
    let st = Mutex::new(St { row: vec![(0, false); nf * bh], left: nf * bw * bh });
    let cv = Condvar::new();
    std::thread::scope(|s| {
        for _ in 0..threads().min(nf * bh.min(bw.div_ceil(2))) {
            s.spawn(|| {
                let mut g = st.lock().unwrap();
                let mut last = usize::MAX; // 直前に処理した行 (キャッシュに残っているので優先する)
                loop {
                    if g.left == 0 {
                        return;
                    }
                    let ok = |g: &St, r: usize| {
                        let (d, busy) = g.row[r];
                        !busy && d < bw && (r % bh == 0 || g.row[r - 1].0 >= (d + 2).min(bw))
                    };
                    let r = if last < nf * bh && ok(&g, last) { Some(last) } else { (0..nf * bh).find(|&r| ok(&g, r)) };
                    let Some(r) = r else {
                        g = cv.wait(g).unwrap();
                        continue;
                    };
                    g.row[r].1 = true;
                    let x = g.row[r].0;
                    drop(g);
                    f(r / bh, x, r % bh);
                    g = st.lock().unwrap();
                    g.row[r] = (x + 1, false);
                    g.left -= 1;
                    last = r;
                    cv.notify_all();
                }
            });
        }
    });
}

/// 縮小画像どうしの、動きを合わせた 1 画素あたりの誤差と、8x8 の中のばらつき。
pub fn activity(a: &Plane, b: &Plane) -> (f32, f32) {
    let (bw, cm) = coarse(a, b);
    let r = predict::RefPlane::new(b, 32);
    let (mut inter, mut intra, mut n) = (0u64, 0u64, 0u64);
    for by in 0..a.h / 8 {
        for bx in 0..a.w / 8 {
            let o = &a.v[by * 8 * a.w + bx * 8..];
            let m = cm.get(by * bw + bx).copied().unwrap_or((0, 0));
            let q = r.off((bx * 8) as i32 + (m.0 >> 4) as i32, (by * 8) as i32 + (m.1 >> 4) as i32, 8, 8);
            let avg = (0..8).map(|j| o[j * a.w..][..8].iter().map(|&v| v as i32).sum::<i32>()).sum::<i32>() >> 6;
            intra += (0..8).map(|j| o[j * a.w..][..8].iter().map(|&v| (v as i32 - avg).unsigned_abs()).sum::<u32>()).sum::<u32>() as u64;
            // 平らな所の明るさの違いも、動きでは説明できない誤差に数える
            inter += sad(o, a.w, &r.v[q..], r.s, 8, 8) as u64;
            n += 64;
        }
    }
    (inter as f32 / n.max(1) as f32, intra as f32 / n.max(1) as f32)
}

/// 動きを合わせた予測 `t` を混ぜる強さ (Q8)。4x4 の平均の差で決める: 雑音なら平均で消えるが、動きや明るさのずれは残る。
fn trust(t: &[i32], o: &[i16], os: usize, w: usize, sig: f32) -> i32 {
    let mut s = 0i32;
    for (j, t) in t.chunks_exact(4 * w).enumerate() {
        for x in (0..w).step_by(4) {
            let d: i32 = (0..4).map(|y| t[y * w + x..][..4].iter().zip(&o[(4 * j + y) * os + x..][..4]).map(|(a, &b)| a - b as i32).sum::<i32>()).sum();
            s += d * d / 16;
        }
    }
    let e = s as f32 / t.len() as f32 / (sig * 0.15).powi(2);
    (256.0 * (-0.5 * e).exp()) as i32
}

/// 参照の元になるフレームの雑音を、動きを合わせた前後の原画との加重平均で減らす。
/// `near`: 近い順の原画 (高々 16 枚)。画素の差が量子化幅に比べて小さいほど強く混ぜる。
pub fn denoise(org: &Frame, poc: i32, near: &[&(i32, Frame)], qp: i32, k: f32, c: FastCfg, fz: &Frozen) -> Frame {
    let (w, h) = (org.p[0].w, org.p[0].h);
    let sm = small(&org.p[0]);
    let refs: Vec<Arc<RefFrame>> = std::thread::scope(|s| {
        let v: Vec<_> = near
            .iter()
            .map(|(p, f)| {
                s.spawn(move || {
                    let r = predict::RefPic::new(f);
                    Arc::new(RefFrame { poc: *p, half: predict::half_planes(&r.p[0]), r, small: small(&f.p[0]), f: Frame::new(0, 0), mvs: Default::default(), note: Default::default(), mdist: 0, buf: false, mid: false })
                })
            })
            .collect();
        v.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let sf = step(qp) as f32 / 16.0;
    let cx: Vec<Ctx> = refs.chunks(2).map(|r| prepare(org, &sm, poc, r, qp, qp, sf * sf * 0.05, FastCfg { ref2: true, satd: false, quiet: 0.03, subpel: 1, ..c }, fz)).collect();
    // 混ぜる重み (Q8) を画素の差 (0..=255) から引く。距離が遠いほど弱い
    let sig = (sf * k).max(2.0);
    let tab = |d: i32| -> Vec<i32> { let wt = match d.abs() { 1 => 0.6, 2 => 0.4, _ => 0.3 }; (0..256).map(|x| (256.0 * wt * (-(x * x) as f32 / (2.0 * sig * sig)).exp()) as i32).collect() };
    let tabs: Vec<Vec<i32>> = refs.iter().map(|r| tab(r.poc - poc)).collect();
    let mut out = Frame::new(w, h);
    let [a, b, d] = &mut out.p;
    let mut rows: Vec<_> = a.v.chunks_mut(16 * w).zip(b.v.chunks_mut(8 * (w / 2))).zip(d.v.chunks_mut(8 * (w / 2))).map(|((a, b), c)| [a, b, c]).collect();
    par_chunks(&mut rows, 1, |by, r| {
        let r = &mut r[0];
        let y = by * 16;
        let mut left = [(0, 0); 16];
        let mut t = vec![];
        for x in (0..w).step_by(16) {
            // 端のはみ出しは 8 画素単位なので、ブロックを 8x8 に落とす
            let l = if x + 16 <= w && y + 16 <= h { 4 } else { 3 };
            for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)].into_iter().take(if l == 4 { 1 } else { 4 }) {
                let n = Node { x: x + dx, y: y + dy, lw: l, lh: l, bt: 0 };
                if n.x >= w || n.y >= h {
                    continue;
                }
                // 参照ごとの (動き, 混ぜる強さ)
                let mut mv: Vec<((i32, i32), i32)> = vec![];
                for i in 0..refs.len() {
                    let cx = &cx[i / 2];
                    let mut cand = cx.starts(&n, i % 2);
                    cand.extend([left[i], (0, 0)]);
                    let p = cx.search(&n, (i % 2) as u8, &cand, left[i]);
                    left[i] = (p.src.mv.0 as i32, p.src.mv.1 as i32);
                    mv.push((left[i], 0));
                }
                for pl in 0..3 {
                    let s = (pl > 0) as usize;
                    let o = &org.p[pl];
                    let (bw, bh) = (n.w() >> s, n.h() >> s);
                    let (px, py) = (n.x >> s, n.y >> s);
                    let mut acc = vec![(0i32, 256i32); bw * bh];
                    for j in 0..bh {
                        for i in 0..bw {
                            acc[j * bw + i].0 = 256 * o.v[(py + j) * o.w + px + i] as i32;
                        }
                    }
                    for (i, (mv, g)) in mv.iter_mut().enumerate() {
                        predict::motion(&refs[i].r.p[pl], px, py, bw, bh, *mv, pl > 0, &mut t);
                        if pl == 0 {
                            *g = trust(&t, &o.v[py * o.w + px..], o.w, bw, sig);
                        }
                        let g = *g;
                        for (j, (acc, t)) in acc.chunks_exact_mut(bw).zip(t.chunks_exact(bw)).enumerate() {
                            for ((a, &v), &u) in acc.iter_mut().zip(t).zip(&o.v[(py + j) * o.w + px..]) {
                                let k = tabs[i][(v - u as i32).unsigned_abs().min(255) as usize] * g >> 8;
                                a.0 += k * v;
                                a.1 += k;
                            }
                        }
                    }
                    let y0 = y >> s;
                    for j in 0..bh {
                        for q in 0..bw {
                            let (a, k) = acc[j * bw + q];
                            r[pl][(py - y0 + j) * o.w + px + q] = ((a + k / 2) / k) as i16;
                        }
                    }
                }
            }
        }
    });
    out
}

/// 原画だけを使った、GOP の中の参照の重要度の見積もり。
/// `f`: 表示順に並んだ (原画の 1/2 縮小、1/4 縮小)。先頭は前の GOP の I / P、最後がこの GOP の I / P。
/// 戻り値: フレームごとの、32x32 ごとの qp の差。
pub fn importance(f: &[(Plane, Plane)], strength: f32) -> Vec<(usize, Vec<i8>)> {
    let n = f.len();
    let (w, h) = (f[0].0.w, f[0].0.h);
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    if n < 2 || w < 16 || h < 16 {
        return vec![(0, vec![]); n];
    }
    // (フレーム, 過去の参照, 未来の参照)。符号化の順
    fn order(a: usize, b: usize, o: &mut Vec<(usize, usize, Option<usize>)>) {
        if b - a > 1 {
            let m = a + 1 + (b - a - 1) / 2;
            o.push((m, a, Some(b)));
            order(a, m, o);
            order(m, b, o);
        }
    }
    let mut ord = vec![(n - 1, 0, None)];
    order(0, n - 1, &mut ord);
    struct Est {
        intra: Vec<f32>,
        /// 参照ごとの (動き, 誤差) と、両方の平均の誤差
        inter: [Vec<((i32, i32), f32)>; 2],
        both: Vec<f32>,
    }
    let mut est: Vec<Option<Est>> = (0..ord.len()).map(|_| None).collect();
    let pads: Vec<predict::RefPlane> = f.iter().map(|p| predict::RefPlane::new(&p.0, 32)).collect();
    par_chunks(&mut est, 1, |k, e| {
        let (i, a, b) = ord[k];
        let o = &f[i].0;
        let cm: Vec<(usize, &predict::RefPlane, (usize, Vec<(i16, i16)>))> = [Some(a), b].into_iter().flatten().map(|r| (r, &pads[r], coarse(&f[i].1, &f[r].1))).collect();
        let mut r = Est { intra: vec![], inter: [vec![], vec![]], both: vec![] };
        let mut left = [(0, 0); 2];
        for by in 0..bh {
            for bx in 0..bw {
                let (x, y) = ((bx * 8).min(w - 8), (by * 8).min(h - 8));
                let src = &o.v[y * w + x..];
                // イントラ: 平均、左、上の画素からの延長のうち良いもの
                let (mut s, mut sh, mut sv) = (0i32, 0i32, 0i32);
                for j in 0..8 {
                    s += src[j * w..j * w + 8].iter().map(|&v| v as i32).sum::<i32>();
                }
                let m = s / 64;
                s = 0;
                for j in 0..8 {
                    let l = if x > 0 { o.v[(y + j) * w + x - 1] as i32 } else { m };
                    for q in 0..8 {
                        let v = src[j * w + q] as i32;
                        let t = if y > 0 { o.v[(y - 1) * w + x + q] as i32 } else { m };
                        s += (v - m).abs();
                        sh += (v - l).abs();
                        sv += (v - t).abs();
                    }
                }
                r.intra.push(s.min(sh).min(sv) as f32 + 200.0);
                let mut best = [((0, 0), f32::MAX); 2];
                for (q, (_, p, (cw, cv))) in cm.iter().enumerate() {
                    let at = |dx: i32, dy: i32| p.off(x as i32 + dx, y as i32 + dy, 8, 8);
                    let cost = |v: (i32, i32)| sad(src, w, &p.v[at(v.0, v.1)..], p.s, 8, 8) as f32 + 2.0 * ((v.0 - left[q].0).abs() + (v.1 - left[q].1).abs()).min(8) as f32;
                    // 1/4 画素単位 -> 1/2 縮小の画素
                    let c = cv[(by / 2 * cw + bx / 2).min(cv.len() - 1)];
                    let mut b = (f32::MAX, (0, 0));
                    for v in [(0, 0), left[q], (c.0 as i32 / 8, c.1 as i32 / 8)] {
                        let k = cost(v);
                        if k < b.0 {
                            b = (k, v);
                        }
                    }
                    for _ in 0..6 {
                        let c = b.1;
                        for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                            let v = (c.0 + d.0, c.1 + d.1);
                            let k = cost(v);
                            if k < b.0 {
                                b = (k, v);
                            }
                        }
                        if b.1 == c {
                            break;
                        }
                    }
                    left[q] = b.1;
                    best[q] = (b.1, b.0);
                    r.inter[q].push((b.1, b.0));
                }
                r.both.push(if cm.len() == 2 {
                    let (p, q) = (cm[0].1, cm[1].1);
                    let a = p.off(x as i32 + best[0].0 .0, y as i32 + best[0].0 .1, 8, 8);
                    let b = q.off(x as i32 + best[1].0 .0, y as i32 + best[1].0 .1, 8, 8);
                    predict::sad_avg(src, w, &p.v[a..], &q.v[b..], p.s, 8, 8) as f32
                } else {
                    f32::MAX
                });
            }
        }
        e[0] = Some(r);
    });
    // 参照されるフレームへ、逆順に重要度を伝える
    let mut prop = vec![vec![0f32; bw * bh]; n];
    for (k, &(i, a, b)) in ord.iter().enumerate().rev() {
        let e = est[k].as_ref().unwrap();
        if k == 0 {
            // 次の GOP からの参照は、この I / P 自身が予測で済む割合が続くと見て補う
            let g = 0.6;
            for (p, v) in prop[i].iter_mut().enumerate() {
                let r = (1.0 - (e.inter[0][p].1 - 60.0).max(0.0) / e.intra[p]).max(0.0) * g;
                *v = (*v + r * e.intra[p]) / (1.0 - r);
            }
        }
        for by in 0..bh {
            for bx in 0..bw {
                let p = by * bw + bx;
                let c = [e.inter[0][p].1, if b.is_some() { e.inter[1][p].1 } else { f32::MAX }];
                let m = c[0].min(c[1]).min(e.both[p]);
                let it = e.intra[p];
                let amount = (it + prop[i][p]) * (1.0 - (m - 60.0).max(0.0) / it).max(0.0);
                if amount <= 0.0 {
                    continue;
                }
                let share = if e.both[p] <= c[0].min(c[1]) { [0.5, 0.5] } else if c[0] <= c[1] { [1.0, 0.0] } else { [0.0, 1.0] };
                for (q, r) in [Some(a), b].into_iter().enumerate() {
                    let (Some(r), true) = (r, share[q] > 0.0) else { continue };
                    let v = e.inter[q][p].0;
                    // 参照先の 4 ブロックへ面積に応じて配る
                    let (x, y) = ((bx * 8) as i32 + v.0, (by * 8) as i32 + v.1);
                    let (fx, fy) = (x.rem_euclid(8), y.rem_euclid(8));
                    for (dx, dy, a) in [(0, 0, (8 - fx) * (8 - fy)), (1, 0, fx * (8 - fy)), (0, 1, (8 - fx) * fy), (1, 1, fx * fy)] {
                        let (cx, cy) = (x.div_euclid(8) + dx, y.div_euclid(8) + dy);
                        if a > 0 && cx >= 0 && cy >= 0 && (cx as usize) < bw && (cy as usize) < bh {
                            prop[r][cy as usize * bw + cx as usize] += amount * share[q] * a as f32 / 64.0;
                        }
                    }
                }
            }
        }
    }
    let intra: Vec<Option<&Vec<f32>>> = (0..n).map(|i| ord.iter().position(|o| o.0 == i).map(|k| &est[k].as_ref().unwrap().intra)).collect();
    let (dw, dh) = (w.div_ceil(16), h.div_ceil(16));
    (0..n)
        .map(|i| {
            // 先頭 (前の GOP のフレーム) のイントラ誤差は計算していないので、次のフレームのもので代用する
            let it = intra[i].or(intra[1]).unwrap();
            let r: Vec<f32> = (0..dw * dh)
                .map(|k| {
                    let (mut s, mut p) = (0.0, 0.0);
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (x, y) = ((k % dw * 2 + dx).min(bw - 1), (k / dw * 2 + dy).min(bh - 1));
                        s += it[y * bw + x];
                        p += prop[i][y * bw + x];
                    }
                    ((s + p) / s).log2()
                })
                .collect();
            let mean = r.iter().sum::<f32>() / r.len() as f32;
            (dw, r.iter().map(|v| (-(v - mean) * strength * 8.0 / DQ_STEP as f32).round().clamp(-DQ_MAX as f32, DQ_MAX as f32) as i8).collect())
        })
        .collect()
}

/// 1/2 縮小。
pub fn half_size(p: &Plane) -> Plane {
    let (w, h) = (p.w / 2, p.h / 2);
    let mut o = Plane::new(w.max(1), h.max(1), 0);
    for y in 0..h {
        let (a, b) = (&p.v[2 * y * p.w..][..p.w], &p.v[(2 * y + 1) * p.w..][..p.w]);
        for ((o, a), b) in o.v[y * w..][..w].iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
            *o = (a[0] + a[1] + b[0] + b[1] + 2) >> 2;
        }
    }
    o
}

/// 8 変数までの正定値の連立方程式 (コレスキー分解)。先頭 n 個だけを解き、残りは 0。
fn solve_small(a: &mut [[f32; 8]; 8], b: &mut [f32; 8], n: usize) -> Option<[f32; 8]> {
    let tr = (0..n).map(|i| a[i][i]).sum::<f32>() / n as f32;
    if tr <= 1.0 {
        return None;
    }
    for i in 0..n {
        a[i][i] += tr * 1e-3 + 1.0;
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f32>();
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                a[i][i] = s.sqrt();
            } else {
                a[i][j] = s / a[j][j];
            }
        }
    }
    let mut x = [0f32; 8];
    for i in 0..n {
        x[i] = (b[i] - (0..i).map(|k| a[i][k] * x[k]).sum::<f32>()) / a[i][i];
    }
    for i in (0..n).rev() {
        x[i] = (x[i] - (i + 1..n).map(|k| a[k][i] * x[k]).sum::<f32>()) / a[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}
