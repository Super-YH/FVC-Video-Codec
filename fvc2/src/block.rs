//! ブロックの復元と、符号器の探索。
use std::collections::HashMap;
use std::hash::Hasher;
use crate::entropy::{Cost, Frozen};
use crate::frame::{Frame, Plane, MAXV};
use crate::model::*;
use crate::predict::{self, RefPic, MODE_INTER, NMODE};
use crate::residual::{self, quantize, step};
use crate::tools;
use crate::line;
use crate::transform;

#[derive(Clone)]
pub struct Pic<'a> {
    pub rec: Frame,
    pub un: Units,
    pub refr: Vec<&'a RefPic>,
    pub qp: i32,
    pub cqp: i32,
    pub fc: FrameCtx,
    /// ブロックごとの qp の差 (`DQ_STEP` 単位)
    pub dq: i32,
    /// 平らなブロックの色差を細かく量子化する (`color_offset`)
    pub color: bool,
    /// 今のブロックの色差の qp を下げる量
    pub cflat: i32,
    /// 補間フィルターの辞書
    pub bank: std::sync::Arc<crate::dict::Bank>,
    /// この画像が全体の一部を切り出したものである場合の、左上の位置 (輝度の画素)
    pub ox: usize,
    pub oy: usize,
}

impl<'a> Pic<'a> {
    pub fn new(w: usize, h: usize, qp: i32, cqp: i32, refr: Vec<&'a RefPic>, dirtx: bool) -> Self {
        let nref = refr.len();
        Pic { rec: Frame::new(w, h), un: Units::new(w, h), refr, qp, cqp, fc: FrameCtx { nref, dirtx, ktx: false, tools: false }, ox: 0, oy: 0, dq: 0, color: false, cflat: 0, bank: crate::dict::Bank::fixed() }
    }
    pub fn step(&self, pl: usize) -> i32 {
        step((if pl == 0 { self.qp } else { self.cqp - self.cflat }) + self.dq * DQ_STEP)
    }

    fn border(&self, pl: usize, n: &Node) -> predict::Border {
        let s = (pl > 0) as usize;
        let ok = |x: i32, y: i32| self.un.get(x << s, y << s).is_some();
        predict::border(&self.rec.p[pl], n.x >> s, n.y >> s, n.w() >> s, n.h() >> s, 8 >> s, ok)
    }

    /// 色差の予測。0 = 輝度誘導, 1 = 輝度と同じモード, 2 = Shepard 補間, 3 = 平均
    fn chroma_pred(&self, n: &Node, lf: &Leaf, cm: u8, pl: usize, out: &mut Vec<i32>) {
        let (w, h) = (n.w() / 2, n.h() / 2);
        let (x, y) = (n.x / 2, n.y / 2);
        match cm {
            0 => {
                let l = &self.rec.p[0];
                let avg = |cx: usize, cy: usize| (l.at(2 * cx, 2 * cy) + l.at(2 * cx + 1, 2 * cy) + l.at(2 * cx, 2 * cy + 1) + l.at(2 * cx + 1, 2 * cy + 1) + 2) >> 2;
                let (mut yb, mut cb) = (vec![], vec![]);
                let mut add = |cx: i32, cy: i32| {
                    if self.un.get(cx * 2, cy * 2).is_some() {
                        yb.push(avg(cx as usize, cy as usize));
                        cb.push(self.rec.p[pl].at(cx as usize, cy as usize));
                    }
                };
                for j in (0..h).rev() {
                    add(x as i32 - 1, (y + j) as i32);
                }
                for i in 0..w {
                    add((x + i) as i32, y as i32 - 1);
                }
                if yb.is_empty() {
                    out.clear();
                    out.resize(w * h, (MAXV + 1) / 2);
                    return;
                }
                let yl: Vec<i32> = (0..w * h).map(|i| avg(x + i % w, y + i / w)).collect();
                predict::luma_guided(&yb, &cb, &yl, out);
            }
            1 => self.weighted(pl, n, lf, out),
            2 => predict::intra(2, &self.border(pl, n), w, h, out),
            _ => predict::intra(0, &self.border(pl, n), w, h, out),
        }
    }

    /// 参照元 1 つの予測。
    fn source(&self, pl: usize, n: &Node, s: Src, bd: Option<&predict::Border>, out: &mut Vec<i32>) {
        let c = (pl > 0) as usize;
        let (w, h) = (n.w() >> c, n.h() >> c);
        if s.mode == MODE_INTER {
            let r = self.refr[s.rf as usize];
            if s.warped() {
                let (cx, cy) = (n.x + self.ox + n.w() / 2, n.y + self.oy + n.h() / 2);
                predict::warp(&r.p[pl], (n.x + self.ox) >> c, (n.y + self.oy) >> c, w, h, cx as i32, cy as i32, (s.mv.0 as i32, s.mv.1 as i32), &s.wp, pl > 0, out);
                return;
            }
            if s.ft >= TAP4 && pl == 0 {
                return predict::motion_taps(&r.p[0], n.x + self.ox, n.y + self.oy, w, h, (s.mv.0 as i32, s.mv.1 as i32), s.ft == TAP16, out);
            }
            if s.ft > 0 && pl == 0 {
                return predict::motion_dict(&r.p[0], n.x + self.ox, n.y + self.oy, w, h, (s.mv.0 as i32, s.mv.1 as i32), &self.bank.sets[s.ft as usize], out);
            }
            predict::motion(&r.p[pl], (n.x + self.ox) >> c, (n.y + self.oy) >> c, w, h, (s.mv.0 as i32, s.mv.1 as i32), pl > 0, out);
        } else {
            match bd {
                Some(b) => predict::intra(s.mode as usize, b, w, h, out),
                None => predict::intra(s.mode as usize, &self.border(pl, n), w, h, out),
            }
        }
    }

    /// 参照元 2 つを合わせる。過去と未来の等しい距離のフレームなら、残る動きのずれを直しながら平均する。
    fn join(&self, pl: usize, w: usize, src: &[Src; 2], blend: u8, a: &mut [i32], b: &[i32]) {
        let d = src.map(|s| if s.mode == MODE_INTER { self.un.dist[s.rf as usize % MAX_REFS] } else { 0 });
        if pl == 0 && blend == 1 && self.un.warp && d[0] != 0 && d[0] == -d[1] {
            predict::meet(a, b, w);
        } else {
            mix(a, b, blend);
        }
    }

    /// 参照元の重み付き和。
    fn weighted(&self, pl: usize, n: &Node, lf: &Leaf, out: &mut Vec<i32>) {
        self.source(pl, n, lf.src[0], None, out);
        if lf.blend > 0 {
            let mut b = vec![];
            self.source(pl, n, lf.src[1], None, &mut b);
            self.join(pl, n.w(), &lf.src, lf.blend, out, &b);
        }
        if lf.lap > 0 {
            self.overlap(pl, n, out);
        }
    }

    /// 上と左のブロックの動きで作った予測を、縁から中央へ弱めながら混ぜる。
    fn overlap(&self, pl: usize, n: &Node, out: &mut [i32]) {
        let c = (pl > 0) as usize;
        let (w, h) = (n.w() >> c, n.h() >> c);
        let mut t = vec![];
        for left in [false, true] {
            let (len, dep) = if left { (n.h() / 8, n.w()) } else { (n.w() / 8, n.h()) };
            let ov = (dep / 2).min(16) >> c;
            // 動きと、変形があるときはその中心
            let get = |i: usize| {
                let (x, y) = if left { (n.x as i32 - 1, (n.y + 8 * i) as i32) } else { ((n.x + 8 * i) as i32, n.y as i32 - 1) };
                self.un.get(x, y).filter(|u| u.mode == MODE_INTER).map(|u| (u, if u.src.iter().any(|s| s.warped()) { self.un.center(u, x, y) } else { (0, 0) }))
            };
            let mut i = 0;
            while i < len {
                let Some((u, ce)) = get(i) else {
                    i += 1;
                    continue;
                };
                // 同じ動きの続く範囲をまとめる
                let mut j = i + 1;
                while j < len && get(j).is_some_and(|(v, c)| c == ce && v.src == u.src && v.blend == u.blend) {
                    j += 1;
                }
                let (o, l) = (8 * i >> c, 8 * (j - i) >> c);
                let (ox, oy, sw, sh) = if left { (0, o, ov, l) } else { (o, 0, l, ov) };
                self.strip(pl, ((n.x >> c) + ox, (n.y >> c) + oy, sw, sh), u, ce, &mut t);
                for y in 0..sh {
                    for x in 0..sw {
                        let d = if left { x } else { y } as i32;
                        // 縁で 1/2、ov だけ離れると 0
                        let k = (32 * (2 * ov as i32 - 2 * d - 1)) / (2 * ov as i32);
                        let p = &mut out[(oy + y) * w + ox + x];
                        *p += (k * (t[y * sw + x] - *p) + 32) >> 6;
                    }
                }
                i = j;
            }
        }
        debug_assert!(out.len() == w * h);
    }

    /// 隣のブロックの動きによる、任意の長方形の予測。
    fn strip(&self, pl: usize, r: (usize, usize, usize, usize), u: &Unit, ce: (i32, i32), out: &mut Vec<i32>) {
        let c = (pl > 0) as usize;
        let m = |s: Src, out: &mut Vec<i32>| if s.warped() {
            predict::warp(&self.refr[s.rf as usize].p[pl], r.0 + (self.ox >> c), r.1 + (self.oy >> c), r.2, r.3, ce.0 + self.ox as i32, ce.1 + self.oy as i32, (s.mv.0 as i32, s.mv.1 as i32), &s.wp, pl > 0, out)
        } else if s.ft >= TAP4 && pl == 0 {
            predict::motion_taps(&self.refr[s.rf as usize].p[0], r.0 + self.ox, r.1 + self.oy, r.2, r.3, (s.mv.0 as i32, s.mv.1 as i32), s.ft == TAP16, out)
        } else if s.ft > 0 && pl == 0 {
            predict::motion_dict(&self.refr[s.rf as usize].p[0], r.0 + self.ox, r.1 + self.oy, r.2, r.3, (s.mv.0 as i32, s.mv.1 as i32), &self.bank.sets[s.ft as usize], out)
        } else {
            predict::motion(&self.refr[s.rf as usize].p[pl], r.0 + (self.ox >> c), r.1 + (self.oy >> c), r.2, r.3, (s.mv.0 as i32, s.mv.1 as i32), pl > 0, out)
        };
        m(u.src[0], out);
        if u.blend > 0 && u.src[1].mode == MODE_INTER {
            let mut b = vec![];
            m(u.src[1], &mut b);
            mix(out, &b, u.blend);
        }
    }

    /// 予測 + 残差 を書き込む。
    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, pl: usize, n: &Node, pred: &[i32], q: &[i32], tx: u8, nb: u8, tool: u8) {
        let s = (pl > 0) as usize;
        let (x, y, w, h) = (n.x >> s, n.y >> s, n.w() >> s, n.h() >> s);
        let mut res = vec![];
        if nb > 0 {
            let st = self.step(pl);
            let c = tools::rebuild(q, st, tool, w, h);
            transform::inverse(tx as usize, w, h, &c, &mut res);
        }
        let p = &mut self.rec.p[pl];
        for j in 0..h {
            let o = &mut p.v[(y + j) * p.w + x..(y + j) * p.w + x + w];
            for i in 0..w {
                let r = if nb > 0 { res[j * w + i] } else { 0 };
                o[i] = (pred[j * w + i] + r).clamp(0, MAXV) as i16;
            }
        }
        if pl == 0 && self.color {
            self.cflat = color_offset(&self.rec.p[0], x, y, w, h, self.qp);
        }
    }

    /// 予測画像 (輝度) と、その模様。
    pub fn predict_leaf(&self, n: &Node, lf: &Leaf, p: &mut Vec<i32>) -> u8 {
        self.weighted(0, n, lf, p);
        self.activity(n, p)
    }

    /// 残差の文脈に使う予測画像の模様。ブロックごとの qp の差は、残差がなければ送らないので使わない。
    pub fn activity(&self, n: &Node, p: &[i32]) -> u8 {
        if self.fc.ktx { residual::activity(p, n.w(), n.h(), residual::step(self.qp)) } else { 0 }
    }

    /// 葉を復元する。`pred`: 輝度の予測。空なら求める
    pub fn recon(&mut self, n: &Node, lf: &Leaf, mut pred: Vec<i32>) {
        if pred.is_empty() {
            self.weighted(0, n, lf, &mut pred);
        }
        for l in &lf.lines {
            line::draw(l, n.w(), n.h(), self.step(0), &mut pred);
        }
        self.put(0, n, &pred, &lf.q[0], lf.tx, lf.nb[0], lf.tool);
        for pl in 1..3 {
            self.chroma_pred(n, lf, lf.cmode, pl, &mut pred);
            self.put(pl, n, &pred, &lf.q[pl], 0, lf.nb[pl], 0);
        }
        self.un.fill(n.x, n.y, n.w(), n.h(), unit_of(n, lf));
    }
}

/// 復元した輝度の平らさ (0..=64)。1 画素あたりの傾きが小さいほど 64 に近い、非線形の関数。
pub fn flatness(p: &Plane, x: usize, y: usize, w: usize, h: usize, qp: i32, wide: i32) -> i32 {
    let mut s = 0i32;
    for j in 0..h {
        let r = &p.v[(y + j) * p.w + x..][..w];
        s += r.windows(2).map(|v| (v[1] - v[0]).abs() as i32).sum::<i32>();
        if j > 0 {
            s += r.iter().zip(&p.v[(y + j - 1) * p.w + x..][..w]).map(|(a, b)| (a - b).abs() as i32).sum::<i32>();
        }
    }
    // 1/16 単位の平均の傾き。粗い量子化ほど、残っている細部も当てにならないので緩める
    let a = 16 * s / (w * h) as i32;
    let t = (40 + (step(qp) / 80).min(60)) * wide;
    let r = 64 * t * t / (t * t + a * a);
    // 半分より下は切り捨てる
    (2 * r - 64).max(0)
}

/// 色を重く見る度合い (0..=256)。平らさの二乗で、低いレートほど強い。
fn color_depth(qp: i32, f: i32) -> i32 {
    f * f * (qp - 480).clamp(0, 128) >> 11
}

/// 平らなブロックで色差の qp を下げる量。低いレートでだけ、平らさの二乗で効く。
fn color_offset(p: &Plane, x: usize, y: usize, w: usize, h: usize, qp: i32) -> i32 {
    (96 * color_depth(qp, flatness(p, x, y, w, h, qp, 1))) >> 8
}

/// a = (w a + (8 - w) b) / 8
pub fn mix(a: &mut [i32], b: &[i32], blend: u8) {
    let w = WEIGHT[blend as usize];
    for (a, b) in a.iter_mut().zip(b) {
        *a = (w * *a + (8 - w) * b + 4) >> 3;
    }
}

pub enum Tree {
    Leaf(Leaf),
    Split(Split, Vec<Tree>),
    /// qp の差を付けた部分木
    Dq(i32, Box<Tree>),
}

/// 探索の設定。
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// 本評価 (量子化と符号量計算) をする予測モードの数
    pub modes: usize,
    /// 長方形分割の深さ
    pub bt: usize,
    /// 重み付き和を作る上位の参照元の数 (0: 使わない)
    pub blend: usize,
    /// 方向走査 DCT を試すモードの数
    pub tx: usize,
    /// 動画用の速いイントラ決定 (方向は粗から密へ降下、量子化は丸めだけ)
    pub fast: bool,
    /// 2 枚の動きを交互に取り直す回数 (動画)
    pub bi: usize,
    /// 符号量の計算を 2〜3 回で済ませる RD 量子化を使う
    pub quick: bool,
    /// 学習した基底のうち、実際に量子化して比べる数 (動画)
    pub ktx: usize,
    /// 空間の平面としての変形を推定する候補の数 (動画)
    pub warp: usize,
    /// 3 枚目以降の参照フレームも調べる (動画)
    pub far: bool,
    /// 調べる補間フィルターの数 (動画)
    pub filt: usize,
    /// 調べる道具 (`tools::E8` などの和)
    pub tools: u8,
}

pub struct Search<'a, 'b> {
    pub pic: Pic<'a>,
    pub org: &'b Frame,
    pub m: &'b Frozen,
    pub lambda: f32,
    pub wc: f32,
    pub ef: Effort,
    /// 同じ位置・大きさ・周囲の葉の結果の使い回し
    pub memo: HashMap<u64, (f32, Leaf, Saved)>,
    pub par: bool,
    /// 動画の RD 決定用の動き推定
    /// 直前に決めた葉の予測 (分割後の動き推定の出発点)
    pub hint: [Src; 2],
    /// 速い見積もりによる分割 (最上位ブロックの中の 8x8 ごとの葉の log2 と動き)
    pub guide: Vec<(u8, Src)>,
    /// `guide` の 1 辺の数
    pub gs: usize,
    /// 32x32 ごとの qp の差 (全体の幅, 値)。空なら使わない
    pub dqs: &'b (usize, Vec<i8>),
    /// 調べる補間フィルターの番号
    pub flist: &'b [u16],
    pub me: Option<&'b crate::fast::Ctx<'b>>,
}

#[derive(Clone)]
pub struct Saved {
    px: [Vec<i16>; 3],
    un: Vec<Unit>,
}

impl Search<'_, '_> {
    /// 原画の 8x8 が、色の誤差の目立つ所か (0..=64)。平らな所と、平らな所に接した濃い色の境目 (唇など)。
    fn color_place(&self, x: usize, y: usize) -> i32 {
        let o = &self.org.p;
        let flat = |x: usize, y: usize| flatness(&o[0], x, y, 8, 8, self.pic.qp, 4);
        let f = flat(x, y);
        let range = (1..3)
            .map(|pl| {
                let (mut lo, mut hi) = (i16::MAX, 0);
                for j in 0..4 {
                    for &v in &o[pl].v[(y / 2 + j) * o[pl].w + x / 2..][..4] {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                (hi - lo) as i32
            })
            .max()
            .unwrap();
        let g = ((range - 16) * 2).clamp(0, 64);
        if g <= f {
            return f;
        }
        let near = [(x.saturating_sub(8), y), ((x + 8).min(o[0].w - 8), y), (x, y.saturating_sub(8)), (x, (y + 8).min(o[0].h - 8))];
        f.max(g * near.iter().map(|&(x, y)| flat(x, y)).max().unwrap() >> 6)
    }

    /// 色差の歪みの重み。原画の平らさだけで 8x8 ごとに決めるので、分割や予測の選び方では変わらない。
    fn color_weight(&self, n: &Node) -> f32 {
        if !self.pic.color {
            return 1.0;
        }
        let (mut s, mut k) = (0.0, 0.0);
        for y in ((n.y & !7)..n.y + n.h()).step_by(8) {
            for x in ((n.x & !7)..n.x + n.w()).step_by(8) {
                let f = self.color_place(x, y);
                s += (3.0 * color_depth(self.pic.qp, f) as f32 / 256.0).exp2();
                k += 1.0;
            }
        }
        s / k
    }

    #[allow(clippy::too_many_arguments)]
    fn quant(&self, w: usize, h: usize, rc: &residual::ResCtx, c: &[f32], st: i32, lam: f32) -> residual::Quantized {
        if self.ef.quick { residual::quantize_quick(self.m, w, h, rc, c, st, lam) } else { quantize(self.m, w, h, rc, c, st, lam) }
    }

    fn rect(&self, n: &Node, pl: usize) -> (usize, usize, usize, usize) {
        let s = (pl > 0) as usize;
        let p = &self.pic.rec.p[pl];
        let (x, y) = (n.x >> s, n.y >> s);
        (x, y, (n.w() >> s).min(p.w - x), (n.h() >> s).min(p.h - y))
    }
    fn save_units(&self, n: &Node) -> Vec<Unit> {
        let u = &self.pic.un;
        let (x0, x1) = (n.x / 8, ((n.x + n.w()) / 8).min(u.w));
        (n.y / 8..((n.y + n.h()) / 8).min(u.h)).flat_map(|j| u.v[j * u.w + x0..j * u.w + x1].iter().copied()).collect()
    }
    fn restore_units(&mut self, n: &Node, s: &[Unit]) {
        let u = &mut self.pic.un;
        let (x0, x1) = (n.x / 8, ((n.x + n.w()) / 8).min(u.w));
        for (r, j) in s.chunks(x1 - x0).zip(n.y / 8..) {
            u.v[j * u.w + x0..j * u.w + x1].copy_from_slice(r);
        }
    }
    fn save(&self, n: &Node) -> Saved {
        let px = std::array::from_fn(|pl| {
            let (x, y, w, h) = self.rect(n, pl);
            let p = &self.pic.rec.p[pl];
            let mut v = Vec::with_capacity(w * h);
            for j in y..y + h {
                v.extend_from_slice(&p.v[j * p.w + x..j * p.w + x + w]);
            }
            v
        });
        let un = self.save_units(n);
        Saved { px, un }
    }
    fn restore(&mut self, n: &Node, s: &Saved) {
        for pl in 0..3 {
            let (x, y, w, h) = self.rect(n, pl);
            let p = &mut self.pic.rec.p[pl];
            for j in 0..h {
                p.v[(y + j) * p.w + x..(y + j) * p.w + x + w].copy_from_slice(&s.px[pl][j * w..(j + 1) * w]);
            }
        }
        self.restore_units(n, &s.un);
    }

    fn residual(&self, pl: usize, n: &Node, pred: &[i32], out: &mut Vec<i32>) -> f32 {
        let s = (pl > 0) as usize;
        let (x, y, w) = (n.x >> s, n.y >> s, n.w() >> s);
        let o = &self.org.p[pl];
        predict::diff(&o.v[y * o.w + x..], o.w, pred, w, out) as f32
    }

    /// 8x8 アダマール変換の絶対値和 (モードの粗い順位付け)。
    fn satd(res: &[i32], w: usize, _h: usize) -> f32 {
        predict::satd(res, w) as f32
    }

    /// 学習した基底も含めて変換を選び、量子化する。戻り値は (J (予測のビットを除く), 量子化の結果, 変換の番号)。
    fn choose_tx(&self, n: &Node, mode: u8, act: u8, res: &[i32], e: f32) -> (f32, residual::Quantized, u8) {
        let (w, h) = (n.w(), n.h());
        let (st, lam) = (self.pic.step(0), self.lambda);
        let mut rc = res_ctx(&self.pic.un, n, 0, mode, 0, 0);
        rc.ktx = transform::learned_ok(w, h);
        rc.tools = self.pic.fc.tools;
        rc.act = act;
        if !rc.ktx || e < lam * 12.0 {
            let mut c = vec![];
            transform::forward(0, w, h, res, &mut c);
            let q = self.quant(w, h, &rc, &c, st, lam);
            return ((e - residual::energy(&c)).max(0.0) + q.dist + lam * q.bits, q, 0);
        }
        thread_local!(static T: std::cell::RefCell<[Vec<f32>; 9]> = std::cell::RefCell::default());
        T.with_borrow_mut(|all| {
            transform::forward_all(w, h, res, all);
            // 見積もりの良い順に、DCT と上位だけを実際に量子化する
            let mut r: Vec<(f32, usize)> = all.iter().enumerate().map(|(k, c)| (residual::proxy(c, st, lam) + if k > 0 { 3.0 * lam } else { 0.0 }, k)).collect();
            let j0 = r[0].0;
            r.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut best: Option<(f32, residual::Quantized, u8)> = None;
            let top: Vec<usize> = r.iter().take(self.ef.ktx).filter(|a| a.0 <= j0).map(|a| a.1).collect();
            for k in std::iter::once(0).chain(top.into_iter().filter(|&k| k > 0)) {
                let rc = residual::ResCtx { dir: if k > 0 { (transform::LEARNED + k) as u8 } else { 0 }, ..rc };
                let q = self.quant(w, h, &rc, &all[k], st, lam);
                let j = q.dist + lam * q.bits;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    let tx = if q.nb > 0 { rc.dir } else { 0 };
                    best = Some((j, q, tx));
                }
            }
            best.unwrap()
        })
    }

    /// 決まった予測に、線画と残差の道具を試す。`jr`: 今の輝度の残差のコスト。戻り値は減らせたコスト。
    fn refine(&self, n: &Node, pred: &mut Vec<i32>, lf: &mut Leaf, jr: f32) -> f32 {
        let on = self.ef.tools;
        let (w, h, lam) = (n.w(), n.h(), self.lambda);
        if !self.pic.fc.tools || on == 0 || jr < lam * 16.0 {
            return 0.0;
        }
        let (j0, mut jr) = (jr, jr);
        let mode = lf.src[0].mode;
        let st = self.pic.step(0);
        let mut res = vec![];
        let mut e = self.residual(0, n, pred, &mut res);
        // 線画: 残差の大部分を 1 本の線で説明できるとき
        let (sz, c) = ((n.lw + n.lh - 6) as u32, predict::dir_class(mode) as u32);
        let line_bits = |v: &[line::Line]| {
            let mut s = Cost { m: self.m, c: 0.0 };
            line::code(&mut s, sz, c, v);
            s.c
        };
        while on & tools::USE_LINE != 0 && line_ok(n) && lf.lines.len() < line::MAX && jr > lam * 60.0 {
            let Some(l) = line::fit(w, h, &res, st) else { break };
            let old = line_bits(&lf.lines);
            lf.lines.push(l);
            let b = line_bits(&lf.lines) - old;
            let mut p = pred.clone();
            line::draw(&l, w, h, st, &mut p);
            let mut r2 = vec![];
            let e2 = self.residual(0, n, &p, &mut r2);
            let (j2, q, tx) = self.requant(n, mode, lf.act, &r2, e2, lf.tx);
            if j2 + lam * (b + 3.0) >= jr {
                lf.lines.pop();
                break;
            }
            (jr, *pred, res, e) = (j2 + lam * b, p, r2, e2);
            (lf.tx, lf.nb[0], lf.q[0]) = (tx, q.nb as u8, q.q);
        }
        if lf.nb[0] == 0 {
            return j0 - jr;
        }
        // 残差の道具
        let mut rc = res_ctx(&self.pic.un, n, 0, mode, lf.tx, 0);
        rc.ktx = self.pic.fc.ktx && transform::learned_ok(w, h);
        rc.tools = true;
        rc.act = lf.act;
        let bits = |q: &mut [i32], tool: u8| {
            let mut s = Cost { m: self.m, c: 0.0 };
            residual::code(&mut s, w, h, &residual::ResCtx { tool, ..rc }, q);
            s.c
        };
        let b0 = bits(&mut lf.q[0], 0);
        let dense = b0 > 0.8 * residual::ENDS[lf.nb[0] as usize - 1] as f32;
        let f = if lf.tx == 0 { tools::focus(w, h, &res) } else { [(0, 0.0); 2] };
        let tns = on & tools::USE_TNS != 0 && f.iter().any(|f| f.1 > 0.4);
        let band = on & tools::USE_BAND != 0 && lf.tx == 0;
        if !(on & tools::USE_E8 != 0 && dense || tns || band) {
            return j0 - jr;
        }
        let mut c = vec![];
        transform::forward_tx(lf.tx as usize, w, h, &res, &mut c);
        // 今の量子化のままの歪みと比べる
        let sf = 1.0 / (1 << transform::CQ) as f32;
        let d0: f32 = lf.q[0].iter().zip(&c).map(|(&q, x)| (x - residual::dequant(q, st) as f32 * sf).powi(2)).sum();
        let jc = d0 + lam * b0;
        // 見積もりの誤差の分だけ、はっきり得なものに限る
        let mut best = (jc - 1.5 * lam, 0u8, None);
        if on & tools::USE_E8 != 0 && dense {
            let q = tools::quantize_e8(self.m, w, h, &rc, &c, st, lam);
            let j = q.dist + lam * q.bits;
            if j < best.0 {
                best = (j, tools::E8, Some(q));
            }
        }
        if tns {
            for (k, f) in f.iter().enumerate().filter(|f| f.1 .1 > 0.4) {
                let t = k * 8 + f.0;
                let q = tools::quantize_tns(self.m, w, h, &rc, &c, st, t);
                let j = q.dist + lam * q.bits;
                if j < best.0 {
                    best = (j, tools::TNS + t as u8, Some(q));
                }
            }
        }
        if band {
            if let Some((t, d)) = tools::find_band(&c, &lf.q[0], st, w.min(transform::KEEP), -4.0 * lam) {
                let j = d0 + d + lam * bits(&mut lf.q[0], t);
                if j < best.0 {
                    best = (j, t, None);
                }
            }
        }
        let _ = e;
        if best.1 > 0 {
            lf.tool = best.1;
            if let Some(q) = best.2 {
                lf.nb[0] = q.nb as u8;
                lf.q[0] = q.q;
                if lf.nb[0] == 0 {
                    lf.tool = 0;
                }
            }
            jr -= jc - best.0;
        }
        j0 - jr
    }

    /// 予測の変わったブロックの量子化。動画は変換も選び直す。
    fn requant(&self, n: &Node, mode: u8, act: u8, res: &[i32], e: f32, tx: u8) -> (f32, residual::Quantized, u8) {
        if self.pic.fc.ktx {
            return self.choose_tx(n, mode, act, res, e);
        }
        let (w, h, lam) = (n.w(), n.h(), self.lambda);
        let mut c = vec![];
        transform::forward(tx as usize, w, h, res, &mut c);
        let mut rc = res_ctx(&self.pic.un, n, 0, mode, tx, 0);
        rc.tools = self.pic.fc.tools;
        let q = self.quant(w, h, &rc, &c, self.pic.step(0), lam);
        let mut s = Cost { m: self.m, c: q.bits };
        if self.pic.fc.dirtx && tx_allowed(n) {
            code_tx(&mut s, n, mode, tx);
        }
        ((e - residual::energy(&c)).max(0.0) + q.dist + lam * s.c, q, tx)
    }

    fn guide_at(&self, x: usize, y: usize) -> (u8, Src) {
        {
            let s = self.gs;
            self.guide[(y + self.pic.oy) / 8 % s * s + (x + self.pic.ox) / 8 % s]
        }
    }

    fn pred_bits(&self, n: &Node, src: [Src; 2], blend: u8) -> f32 {
        let mut s = Cost { m: self.m, c: 0.0 };
        code_pred(&mut s, &self.pic.un, n, self.pic.fc.nref, src, blend);
        s.c
    }

    fn src_bits(&self, n: &Node, src: Src) -> f32 {
        self.pred_bits(n, [src, Src::default()], 0)
    }

    /// 動き推定: 近傍の動きから始め、1 画素の降下 → 1/4 画素の降下。
    fn motion_search(&self, n: &Node, rf: u8) -> (i16, i16) {
        let r = self.pic.refr[rf as usize];
        let (x, y) = (n.x as i32, n.y as i32);
        let o: &Plane = &self.org.p[0];
        let l = (self.lambda.sqrt() * 0.6).max(0.1);
        let mut buf = vec![];
        let mut cost = |mv: (i32, i32)| -> f32 {
            let c = (mv.0.clamp(-8192, 8191) as i16, mv.1.clamp(-8192, 8191) as i16);
            predict::motion(&r.p[0], n.x, n.y, n.w(), n.h(), (c.0 as i32, c.1 as i32), false, &mut buf);
            let mut s = 0i64;
            for j in 0..n.h() {
                for i in 0..n.w() {
                    s += (o.at(n.x + i, n.y + j) - buf[j * n.w() + i]).unsigned_abs() as i64;
                }
            }
            s as f32 + l * self.src_bits(n, Src { mode: MODE_INTER, rf, mv: c, ..Src::default() })
        };
        let mut cand = vec![(0, 0)];
        for (a, b) in [(x - 1, y), (x, y - 1), (x - 1, y + n.h() as i32 - 1), (x + n.w() as i32 - 1, y - 1), (x + n.w() as i32, y - 1), (x - 1, y - 1)] {
            if let Some(u) = self.pic.un.get(a, b).filter(|u| u.mode == MODE_INTER) {
                for s in u.src.iter().filter(|s| s.mode == MODE_INTER && s.rf == rf) {
                    cand.push((s.mv.0 as i32, s.mv.1 as i32));
                }
            }
        }
        cand.sort();
        cand.dedup();
        let mut best = (f32::MAX, (0, 0));
        for c in cand {
            let k = cost(c);
            if k < best.0 {
                best = (k, c);
            }
        }
        for st in [32, 16, 8, 4, 2, 1] {
            for _ in 0..8 {
                let c = best.1;
                for d in [(st, 0), (-st, 0), (0, st), (0, -st)] {
                    let v = (c.0 + d.0, c.1 + d.1);
                    let k = cost(v);
                    if k < best.0 {
                        best = (k, v);
                    }
                }
                if best.1 == c {
                    break;
                }
            }
        }
        (best.1 .0 as i16, best.1 .1 as i16)
    }

    /// 葉の結果を決める周囲の状態のハッシュ。
    fn key(&self, n: &Node) -> u64 {
        let mut k = std::collections::hash_map::DefaultHasher::new();
        k.write_usize(n.x | n.y << 20 | n.lw << 40 | n.lh << 44);
        for pl in 0..3 {
            for v in &self.pic.border(pl, n).v {
                k.write_i32(*v);
            }
        }
        let (x, y, w, h) = (n.x as i32, n.y as i32, n.w() as i32, n.h() as i32);
        for (a, b) in [(x - 1, y), (x - 1, y + h - 1), (x, y - 1), (x + w - 1, y - 1), (x + w, y - 1), (x - 1, y - 1), (x - 1, y + h)] {
            if let Some(u) = self.pic.un.get(a, b) {
                k.write(&[1, u.mode, u.src[0].rf, u.src[1].mode, u.src[1].rf, u.blend, u.nb[0], u.nb[1], u.nb[2], u.lw, u.lh]);
                for s in &u.src {
                    k.write_i32(s.mv.0 as i32 | (s.mv.1 as i32) << 16);
                }
            } else {
                k.write_u8(0);
            }
        }
        k.finish()
    }

    fn leaf(&mut self, n: &Node) -> (f32, Leaf) {
        if self.ef.bt == 0 {
            return self.leaf_eval(n); // 同じブロックに 2 度来ることがない
        }
        let k = self.key(n);
        if let Some((j, l, s)) = self.memo.get(&k) {
            let (j, l, s) = (*j, l.clone(), s.clone());
            self.restore(n, &s);
            return (j, l);
        }
        let (j, l) = self.leaf_eval(n);
        let s = self.save(n);
        self.memo.insert(k, (j, l.clone(), s));
        (j, l)
    }

    /// 葉として最良の符号化を求め、復元した状態にする。
    fn leaf_eval(&mut self, n: &Node) -> (f32, Leaf) {
        if self.me.is_some() {
            return self.leaf_video(n);
        }
        if self.ef.fast {
            return self.leaf_fast(n);
        }
        let (w, h) = (n.w(), n.h());
        let bd = self.pic.border(0, n);
        let lam = self.lambda;
        // 第 1 段: 予測誤差の粗い評価で順位付け
        struct Cand {
            j: f32,
            src: [Src; 2],
            blend: u8,
            p: Vec<i32>,
            bits: f32,
        }
        let mut cand: Vec<Cand> = vec![];
        let sl = lam.sqrt() * 0.9;
        let mut srcs: Vec<Src> = (0..self.pic.refr.len() as u8).map(|rf| Src { mode: MODE_INTER, rf, mv: self.motion_search(n, rf), ..Src::default() }).collect();
        srcs.extend((0..if bd.any { NMODE as u8 } else { 1 }).map(|mode| Src { mode, ..Src::default() }));
        let mut res = vec![];
        let mut add = |src: Src, cand: &mut Vec<Cand>| {
            let mut p = vec![];
            self.pic.source(0, n, src, Some(&bd), &mut p);
            self.residual(0, n, &p, &mut res);
            let bits = self.src_bits(n, src);
            cand.push(Cand { j: Self::satd(&res, w, h) + sl * bits, src: [src, Src::default()], blend: 0, p, bits });
        };
        if self.ef.quick && bd.any {
            // 代表的な方向から、良いものの周囲へ細かくする
            srcs.retain(|s| s.mode < 3 || s.mode % 4 == 3 || s.mode == MODE_INTER);
        }
        for src in srcs {
            add(src, &mut cand);
        }
        if self.ef.quick && bd.any {
            for d in [2, 1] {
                let Some(c) = cand.iter().filter(|c| (3..36).contains(&c.src[0].mode)).min_by(|a, b| a.j.total_cmp(&b.j)).map(|c| c.src[0].mode) else { break };
                for m in [c.saturating_sub(d), c + d] {
                    if (3..36).contains(&m) {
                        add(Src { mode: m, ..Src::default() }, &mut cand);
                    }
                }
            }
        }
        cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        // 上位どうしの重み付き和。重みは最小二乗で求めて、最も近い段に丸める
        let k = cand.len().min(self.ef.blend);
        let mut mixed = vec![];
        for a in 0..k {
            for b in a + 1..k {
                let (ca, cb) = (&cand[a], &cand[b]);
                let (x0, y0, ..) = self.rect(n, 0);
                let o = &self.org.p[0];
                let (mut nu, mut de) = (0i64, 0i64);
                for y in 0..h {
                    for x in 0..w {
                        let (p, q) = (ca.p[y * w + x], cb.p[y * w + x]);
                        nu += ((o.at(x0 + x, y0 + y) - q) * (p - q)) as i64;
                        de += ((p - q) * (p - q)) as i64;
                    }
                }
                if de < 16 {
                    continue;
                }
                let t = nu as f32 / de as f32;
                if !(0.12..0.88).contains(&t) {
                    continue;
                }
                let blend = if t > 0.625 { 2 } else if t < 0.375 { 3 } else { 1 };
                let mut p = ca.p.clone();
                mix(&mut p, &cb.p, blend);
                self.residual(0, n, &p, &mut res);
                let (sa, sb) = (ca.src[0], cb.src[0]);
                let bits = self.pred_bits(n, [sa, sb], blend);
                mixed.push(Cand { j: Self::satd(&res, w, h) + sl * bits, src: [sa, sb], blend, p, bits });
            }
        }
        mixed.sort_by(|a, b| a.j.total_cmp(&b.j));
        mixed.truncate(self.ef.modes.div_ceil(2));
        cand.extend(mixed);
        cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        cand.truncate(self.ef.modes);
        // 第 2 段: 量子化と符号量で本評価
        let st = self.pic.step(0);
        let mut best: Option<(f32, Leaf, usize)> = None;
        let mut c = vec![];
        for (ci, cd) in cand.iter().enumerate() {
            let (mode, p, mb) = (cd.src[0].mode, &cd.p, cd.bits);
            let e = self.residual(0, n, p, &mut res);
            if self.pic.fc.ktx {
                let act = self.pic.activity(n, p);
                let (j, q, tx) = self.choose_tx(n, mode, act, &res, e);
                let j = j + lam * mb;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    best = Some((j, Leaf { act, src: cd.src, blend: cd.blend, tx, nb: [q.nb as u8, 0, 0], q: [q.q, vec![], vec![]], ..Leaf::default() }, ci));
                }
                continue;
            }
            let ntx = if self.pic.fc.dirtx && tx_allowed(n) && ci < self.ef.tx { transform::NDIR } else { 1 };
            // 変換の向きは見積もりで順位を付け、2D DCT と最良の 1 つだけを本評価する
            let mut txs = vec![0];
            if ntx > 1 && e > lam * 8.0 {
                let mut r: Vec<(f32, usize)> = (0..ntx)
                    .map(|t| {
                        transform::forward(t, w, h, &res, &mut c);
                        (residual::proxy(&c, st, lam) + if t > 0 { 4.0 * lam } else { 0.0 }, t)
                    })
                    .collect();
                let j0 = r[0].0;
                r.sort_by(|a, b| a.0.total_cmp(&b.0));
                if r[0].1 != 0 && r[0].0 < j0 {
                    txs.push(r[0].1);
                }
            }
            for tx in txs {
                transform::forward(tx, w, h, &res, &mut c);
                let ec = residual::energy(&c);
                let mut rc = res_ctx(&self.pic.un, n, 0, mode, tx as u8, 0);
                rc.tools = self.pic.fc.tools;
                let q = self.quant(w, h, &rc, &c, st, lam);
                let mut s = Cost { m: self.m, c: mb + q.bits };
                if self.pic.fc.dirtx && tx_allowed(n) {
                    code_tx(&mut s, n, mode, tx as u8);
                }
                let j = (e - ec).max(0.0) + q.dist + lam * s.c;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    best = Some((j, Leaf { src: cd.src, blend: cd.blend, tx: tx as u8, nb: [q.nb as u8, 0, 0], q: [q.q, vec![], vec![]], ..Leaf::default() }, ci));
                }
            }
        }
        let (mut j, mut lf, ci) = best.unwrap();
        let mut pred = std::mem::take(&mut cand[ci].p);
        j -= self.refine(n, &mut pred, &mut lf, j - lam * cand[ci].bits);
        self.pic.put(0, n, &pred, &lf.q[0], lf.tx, lf.nb[0], lf.tool);
        // 色差
        let wc = self.wc * self.color_weight(n);
        let mut bc: Option<(f32, u8, [residual::Quantized; 2], [Vec<i32>; 2])> = None;
        for cm in 0..4u8 {
            let mut s = Cost { m: self.m, c: 0.0 };
            code_cmode(&mut s, &self.pic.un, n, lf.src[0].mode, lf.nb[0], cm);
            let mut jc = lam * s.c;
            let mut other = 0;
            let mut qs = vec![];
            let mut ps = vec![];
            for pl in 1..3 {
                let mut p = vec![];
                self.pic.chroma_pred(n, &lf, cm, pl, &mut p);
                let e = self.residual(pl, n, &p, &mut res);
                transform::forward(0, w / 2, h / 2, &res, &mut c);
                let ec = residual::energy(&c);
                let rc = residual::ResCtx { act: lf.act, ..res_ctx(&self.pic.un, n, pl, lf.src[0].mode, 0, other) };
                let q = self.quant(w / 2, h / 2, &rc, &c, self.pic.step(pl), lam / wc);
                jc += wc * ((e - ec).max(0.0) + q.dist) + lam * q.bits;
                other = if pl == 1 { q.nb as u8 + 1 } else { 0 };
                qs.push(q);
                ps.push(p);
            }
            if bc.as_ref().is_none_or(|b| jc < b.0) {
                let (b, a) = (qs.pop().unwrap(), qs.pop().unwrap());
                let (pb, pa) = (ps.pop().unwrap(), ps.pop().unwrap());
                bc = Some((jc, cm, [a, b], [pa, pb]));
            }
        }
        let (jc, cm, [qu, qv], ps) = bc.unwrap();
        j += jc;
        lf.cmode = cm;
        lf.nb = [lf.nb[0], qu.nb as u8, qv.nb as u8];
        lf.q[1] = qu.q;
        lf.q[2] = qv.q;
        for pl in 1..3 {
            self.pic.put(pl, n, &ps[pl - 1], &lf.q[pl], 0, lf.nb[pl], 0);
        }
        self.pic.un.fill(n.x, n.y, w, h, unit_of(n, &lf));
        (j, lf)
    }

    /// イントラのモードを、代表的な方向から周囲へ降りて決める。
    fn intra_mode(&self, n: &Node, bd: &predict::Border) -> u8 {
        let (w, h) = (n.w(), n.h());
        let sl = self.lambda.sqrt() * 0.9;
        let mut res = vec![];
        let mut p = vec![];
        let mut best: (f32, u8) = (f32::MAX, 0);
        let mut test = |mode: u8, best: &mut (f32, u8)| {
            predict::intra(mode as usize, bd, w, h, &mut p);
            self.residual(0, n, &p, &mut res);
            let j = Self::satd(&res, w, h) + sl * self.src_bits(n, Src { mode, ..Src::default() });
            if j < best.0 {
                *best = (j, mode);
            }
        };
        test(0, &mut best);
        if bd.any {
            for m in [1, 2, 11, 27, 19, 7, 15, 23, 31] {
                test(m, &mut best);
            }
            if best.1 >= 3 {
                for d in [2, 1] {
                    let c = best.1;
                    for m in [c.saturating_sub(d).max(3), (c + d).min(35)] {
                        test(m, &mut best);
                    }
                }
            }
        }
        best.1
    }

    /// 速いイントラ決定。
    pub fn leaf_fast(&mut self, n: &Node) -> (f32, Leaf) {
        const ROUND: f32 = 0.36;
        let (w, h) = (n.w(), n.h());
        let lam = self.lambda;
        let bd = self.pic.border(0, n);
        let mut res = vec![];
        let mode = self.intra_mode(n, &bd);
        let mut pred = vec![];
        predict::intra(mode as usize, &bd, w, h, &mut pred);
        let mut lf = Leaf { src: [Src { mode, ..Src::default() }, Src::default()], ..Leaf::default() };
        let mut bits = self.src_bits(n, lf.src[0]);
        let mut c = vec![];
        let e = self.residual(0, n, &pred, &mut res);
        transform::forward(0, w, h, &res, &mut c);
        let ec = residual::energy(&c);
        let rc = res_ctx(&self.pic.un, n, 0, mode, 0, 0);
        let q = residual::quantize_fast(self.m, w, h, &rc, &c, self.pic.step(0), lam, ROUND);
        let mut dist = (e - ec).max(0.0) + q.dist;
        bits += q.bits;
        lf.nb[0] = q.nb as u8;
        lf.q[0] = q.q;
        self.pic.put(0, n, &pred, &lf.q[0], 0, lf.nb[0], 0);
        // 色差: 輝度誘導か輝度と同じモードか
        let mut bc = (f32::MAX, 0, [vec![], vec![]]);
        for cm in 0..2u8 {
            let mut ps = [vec![], vec![]];
            let mut e = 0.0;
            for pl in 1..3 {
                self.pic.chroma_pred(n, &lf, cm, pl, &mut ps[pl - 1]);
                e += self.residual(pl, n, &ps[pl - 1], &mut res);
            }
            if e < bc.0 {
                bc = (e, cm, ps);
            }
        }
        lf.cmode = bc.1;
        let mut other = 0;
        for pl in 1..3 {
            let e = self.residual(pl, n, &bc.2[pl - 1], &mut res);
            transform::forward(0, w / 2, h / 2, &res, &mut c);
            let ec = residual::energy(&c);
            let rc = res_ctx(&self.pic.un, n, pl, mode, 0, other);
            let q = residual::quantize_fast(self.m, w / 2, h / 2, &rc, &c, self.pic.step(pl), lam, ROUND);
            dist += (e - ec).max(0.0) + q.dist;
            bits += q.bits;
            other = q.nb as u8 + 1;
            lf.nb[pl] = q.nb as u8;
            lf.q[pl] = q.q;
            self.pic.put(pl, n, &bc.2[pl - 1], &lf.q[pl], 0, lf.nb[pl], 0);
        }
        self.pic.un.fill(n.x, n.y, w, h, unit_of(n, &lf));
        (dist + lam * bits, lf)
    }

    /// 動画の葉: 動き推定・2 枚の重み付き和・継承・イントラの候補を並べ、上位を実際に量子化して選ぶ。
    fn leaf_video(&mut self, n: &Node) -> (f32, Leaf) {
        struct Cand {
            j: f32,
            src: [Src; 2],
            blend: u8,
            lap: u8,
            p: Vec<i32>,
            bits: f32,
        }
        let me = self.me.unwrap();
        let (w, h) = (n.w(), n.h());
        let (lam, sl) = (self.lambda, self.lambda.sqrt() * 0.9);
        let none = Src::default();
        let mut res = vec![];
        let mut cand: Vec<Cand> = vec![];
        let abs = Node { x: n.x + self.pic.ox, y: n.y + self.pic.oy, ..*n };
        let add = |s: &Self, src: [Src; 2], blend: u8, res: &mut Vec<i32>, cand: &mut Vec<Cand>| -> f32 {
            if let Some(c) = cand.iter().find(|c| c.src == src && c.blend == blend) {
                return c.j;
            }
            let mut p = vec![];
            let lf = Leaf { src, blend, ..Leaf::default() };
            s.pic.weighted(0, n, &lf, &mut p);
            s.residual(0, n, &p, res);
            let bits = s.pred_bits(n, src, blend);
            let j = Self::satd(res, w, h) + sl * bits;
            cand.push(Cand { j, src, blend, lap: 0, p, bits });
            j
        };
        // 周囲の予測の継承と、動き推定の出発点
        let (x, y) = (n.x as i32, n.y as i32);
        let nref = self.pic.fc.nref;
        let mut start: [Vec<(i32, i32)>; MAX_REFS] = Default::default();
        for (a, b) in [(x - 1, y + h as i32 - 1), (x + w as i32 - 1, y - 1), (x + w as i32, y - 1), (x - 1, y - 1)] {
            let Some(u) = self.pic.un.near(a, b, n).filter(|u| u.mode == MODE_INTER) else { continue };
            for s in u.src[..1 + (u.blend > 0) as usize].iter().filter(|s| s.mode == MODE_INTER) {
                start[s.rf as usize].push((s.mv.0 as i32, s.mv.1 as i32));
            }
        }
        for u in self.pic.un.merges(n, nref) {
            add(self, if u.blend > 0 { u.src } else { [u.src[0], none] }, u.blend, &mut res, &mut cand);
        }
        let st = self.pic.step(0);
        let sf = st as f32 / 16.0;
        let mut c = vec![];
        // 継承した予測のままで残差がすべて 0 に量子化され、誤差も小さければ、動き推定をせずに決める
        let mut skip = false;
        if let Some(k) = (0..cand.len()).min_by(|&a, &b| cand[a].j.total_cmp(&cand[b].j)) {
            let e = self.residual(0, n, &cand[k].p, &mut res);
            if e < (w * h) as f32 * sf * sf * 0.02 {
                transform::forward(0, w, h, &res, &mut c);
                if residual::peak(&c) < 0.62 * sf {
                    skip = true;
                    cand.swap(0, k);
                    cand.truncate(1);
                }
            }
        }
        if !skip {
        for s in self.hint.iter().filter(|s| s.mode == MODE_INTER) {
            start[s.rf as usize].push((s.mv.0 as i32, s.mv.1 as i32));
        }
        if !self.guide.is_empty() {
            let mut p = Src::default();
            for (a, b) in [(0, 0), (w / 2, h / 2)] {
                let g = self.guide_at(n.x + a, n.y + b).1;
                if g.mode == MODE_INTER && g != p {
                    start[g.rf as usize].push((g.mv.0 as i32, g.mv.1 as i32));
                    p = g;
                }
            }
        }
        let mut one: [Option<(f32, Src)>; 2] = [None, None];
        for rf in 0..nref.min(2) {
            let mut c = std::mem::take(&mut start[rf]);
            let pred = c.first().copied().unwrap_or((0, 0));
            c.extend(me.starts(&abs, rf));
            c.push((0, 0));
            let s = me.search(&abs, rf as u8, &c, pred).src;
            let j = add(self, [s, none], 0, &mut res, &mut cand);
            one[rf] = Some((j, s));
        }
        if let [Some(a), Some(b)] = one {
            // 良い方を固定して、もう一方を「和が原画に合う」ように取り直す
            let (f, g) = if a.0 <= b.0 { (a.1, b.1) } else { (b.1, a.1) };
            let mut o = [f, g];
            let mut last = add(self, o, 1, &mut res, &mut cand);
            for it in 0..self.ef.bi {
                let k = 1 - it % 2;
                let s = me.refine_bi(&abs, o[1 - k], o[k]);
                if s == o[k] {
                    break;
                }
                let mut q = o;
                q[k] = s;
                let j = add(self, q, 1, &mut res, &mut cand);
                if j >= last {
                    break;
                }
                (o, last) = (q, j);
            }
            if self.ef.blend > 0 {
                for bl in [2, 3] {
                    add(self, o, bl, &mut res, &mut cand);
                }
            }
        }
        let mut bj = cand.iter().map(|c| c.j).fold(f32::MAX, f32::min);
        // 誤差が大きければ、遠い参照フレームとブロックバッファーも調べる (隠れていた部分など)
        if nref > 2 && (self.ef.far || self.pic.un.dist[2..nref].contains(&0)) && bj > (w * h) as f32 * me.quiet * 1.5 {
            let near = one.iter().flatten().min_by(|a, b| a.0.total_cmp(&b.0)).map(|o| o.1);
            for rf in 2..nref {
                let mut c = std::mem::take(&mut start[rf]);
                let d = self.pic.un.dist;
                for (_, s) in one.iter().flatten() {
                    let k = d[s.rf as usize];
                    if k != 0 {
                        c.push(((s.mv.0 as i32 * d[rf] / k).clamp(-4096, 4092), (s.mv.1 as i32 * d[rf] / k).clamp(-4096, 4092)));
                    }
                }
                let pred = c.first().copied().unwrap_or((0, 0));
                c.push((0, 0));
                let s = me.search(&abs, rf as u8, &c, pred).src;
                let j = add(self, [s, none], 0, &mut res, &mut cand);
                if let Some(o) = near.filter(|_| j < bj * 1.3) {
                    let s = me.refine_bi(&abs, o, s);
                    add(self, [o, s], 1, &mut res, &mut cand);
                }
            }
            bj = cand.iter().map(|c| c.j).fold(f32::MAX, f32::min);
        }
        // 誤差が大きいときだけイントラも候補にする
        if bj > (w * h) as f32 * me.quiet * 2.0 && n.lw <= 6 && n.lh <= 6 {
            let bd = self.pic.border(0, n);
            if bd.any {
                let m = self.intra_mode(n, &bd);
                add(self, [Src { mode: m, ..none }, none], 0, &mut res, &mut cand);
            }
        }
        cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        // 誤差の残るブロックは、上位の動きから空間の平面としての変形を推定する
        if warp_ok(n) && cand[0].j > (w * h) as f32 * me.quiet * 0.5 {
            let top: Vec<([Src; 2], u8)> = cand.iter().filter(|c| c.src[0].mode == MODE_INTER && c.blend < 2 && (c.blend == 0 || c.src[1].mode == MODE_INTER)).take(self.ef.warp).map(|c| (c.src, c.blend)).collect();
            for (src, blend) in top {
                // 継承した変形も、送れる値に直してから始める
                let base = [warp_base(&self.pic.un, n, false, src[0].rf), warp_base(&self.pic.un, n, true, src[1].rf)];
                let mut s = src.map(|s| Src { ft: 0, ..s });
                for (s, b) in s.iter_mut().zip(&base) {
                    if s.warped() {
                        s.wp = warp_snap(n, b, s.wp.map(|v| v as f32));
                    }
                }
                for k in 0..1 + blend as usize {
                    let other = (blend > 0).then_some(s[1 - k]);
                    if let Some(f) = me.fit_warp(&abs, s[k], other, &base[k]) {
                        s[k] = f;
                        add(self, s, blend, &mut res, &mut cand);
                    }
                }
            }
            cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        }
        // 補間フィルターを辞書から選び直す
        if !self.flist.is_empty() && cand[0].j > (w * h) as f32 * me.quiet * 0.5 {
            let top: Vec<([Src; 2], u8, f32)> = cand.iter().filter(|c| c.src[0].mode == MODE_INTER && !c.src[0].warped() && c.src[0].ft == 0).take(1).map(|c| (c.src, c.blend, c.j)).collect();
            for (src, blend, j0) in top {
                // 継承した変形は、フィルターを替えると継承では送れないので、送れる値に直す
                let mut src = src;
                if src[1].warped() {
                    src[1].wp = if warp_ok(n) { warp_snap(n, &warp_base(&self.pic.un, n, true, src[1].rf), src[1].wp.map(|v| v as f32)) } else { [0; 6] };
                }
                let near = [self.pic.un.get(x - 1, y), self.pic.un.get(x, y - 1)].map(|u| u.map_or(0, |u| u.src[0].ft));
                let mut b: Option<Cand> = None;
                let mut p = vec![];
                for ft in near.into_iter().filter(|&f| f > 0).chain(self.flist.iter().copied()) {
                    let s = src.map(|s| if s.mode == MODE_INTER { Src { ft, ..s } } else { s });
                    self.pic.weighted(0, n, &Leaf { src: s, blend, ..Leaf::default() }, &mut p);
                    self.residual(0, n, &p, &mut res);
                    let d = Self::satd(&res, w, h);
                    let lim = b.as_ref().map_or(j0, |b| b.j);
                    if d < lim {
                        let bits = self.pred_bits(n, s, blend);
                        let j = d + sl * bits;
                        if j < lim {
                            b = Some(Cand { j, src: s, blend, lap: 0, p: std::mem::take(&mut p), bits });
                        }
                    }
                }
                cand.extend(b);
            }
            cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        }
        // 上位の動きで、隣の動きを縁で混ぜた形も調べる
        for i in 0..cand.len().min(self.ef.modes) {
            let (src, blend) = (cand[i].src, cand[i].blend);
            let (a, l) = lap_sides(&self.pic.un, n, &src, blend);
            if a || l {
                let mut p = cand[i].p.clone();
                self.pic.overlap(0, n, &mut p);
                self.residual(0, n, &p, &mut res);
                let mut s = Cost { m: self.m, c: 0.0 };
                code_lap(&mut s, &self.pic.un, n, &src, blend, 1);
                let bits = cand[i].bits + s.c;
                cand.push(Cand { j: Self::satd(&res, w, h) + sl * bits, src, blend, lap: 1, p, bits });
            }
        }
        cand.sort_by(|a, b| a.j.total_cmp(&b.j));
        cand.truncate(self.ef.modes);
        // 粗い評価で大きく劣る候補は量子化しない
        let l = cand[0].j * 1.1;
        cand.retain(|c| c.j <= l);
        }
        let mut best: Option<(f32, Leaf, usize)> = None;
        for (ci, cd) in cand.iter().enumerate() {
            let mode = cd.src[0].mode;
            let e = self.residual(0, n, &cd.p, &mut res);
            let act = self.pic.activity(n, &cd.p);
            let (j, q, tx) = self.choose_tx(n, mode, act, &res, e);
            let j = j + lam * cd.bits;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best = Some((j, Leaf { act, src: cd.src, blend: cd.blend, lap: cd.lap, tx, nb: [q.nb as u8, 0, 0], q: [q.q, vec![], vec![]], ..Leaf::default() }, ci));
            }
        }
        let (mut j, mut lf, ci) = best.unwrap();
        let mut pred = std::mem::take(&mut cand[ci].p);
        j -= self.refine(n, &mut pred, &mut lf, j - lam * cand[ci].bits);
        self.pic.put(0, n, &pred, &lf.q[0], lf.tx, lf.nb[0], lf.tool);
        self.hint = lf.src;
        let mode = lf.src[0].mode;
        // 色差: インターは輝度と同じ動き、イントラは輝度誘導と比べる
        let mut bc = (f32::MAX, 1, [vec![], vec![]]);
        for cm in if mode == MODE_INTER { 1..2u8 } else { 0..2 } {
            let mut ps = [vec![], vec![]];
            let e = (1..3).map(|pl| { self.pic.chroma_pred(n, &lf, cm, pl, &mut ps[pl - 1]); self.residual(pl, n, &ps[pl - 1], &mut res) }).sum::<f32>();
            if e < bc.0 {
                bc = (e, cm, ps);
            }
        }
        lf.cmode = bc.1;
        let mut s = Cost { m: self.m, c: 0.0 };
        code_cmode(&mut s, &self.pic.un, n, mode, lf.nb[0], lf.cmode);
        j += lam * s.c;
        let mut other = 0;
        for pl in 1..3 {
            let e = self.residual(pl, n, &bc.2[pl - 1], &mut res);
            transform::forward(0, w / 2, h / 2, &res, &mut c);
            let ec = residual::energy(&c);
            let rc = residual::ResCtx { act: lf.act, ..res_ctx(&self.pic.un, n, pl, mode, 0, other) };
            let wc = self.color_weight(n);
            let q = self.quant(w / 2, h / 2, &rc, &c, self.pic.step(pl), lam / wc);
            j += wc * ((e - ec).max(0.0) + q.dist) + lam * q.bits;
            other = if pl == 1 { q.nb as u8 + 1 } else { 0 };
            lf.nb[pl] = q.nb as u8;
            lf.q[pl] = q.q;
            self.pic.put(pl, n, &bc.2[pl - 1], &lf.q[pl], 0, lf.nb[pl], 0);
        }
        self.pic.un.fill(n.x, n.y, w, h, unit_of(n, &lf));
        (j, lf)
    }

    /// 高速経路の仕上げ: 符号化順にたどり、イントラの葉を周囲の復元画素から求める。
    pub fn finish_intra(&mut self, n: &Node, t: &mut Tree) {
        if n.x >= self.pic.un.w * 8 || n.y >= self.pic.un.h * 8 {
            return;
        }
        match t {
            Tree::Leaf(lf) if lf.src[0].mode == MODE_INTER => self.pic.un.fill(n.x, n.y, n.w(), n.h(), unit_of(n, lf)),
            Tree::Leaf(lf) => *lf = self.leaf_fast(n).1,
            Tree::Split(s, v) => {
                for (c, t) in n.children(*s).iter().zip(v) {
                    self.finish_intra(c, t);
                }
            }
            Tree::Dq(_, t) => self.finish_intra(n, t),
        }
    }

    fn split_bits(&self, n: &Node, sp: Split) -> f32 {
        let mut s = Cost { m: self.m, c: 0.0 };
        code_split(&mut s, &self.pic.un, n, sp);
        s.c * self.lambda
    }

    /// `limit` 以上になったら打ち切る (None)。戻るとき、復元画像は最良の状態。
    /// qp の差を決める単位のブロックなら、差を付けて探索する。
    /// 重要な (細かく量子化する) 場所の歪みを重く見るため、コストはフレームの λ に換算して返す。
    pub fn node(&mut self, n: &Node, limit: f32) -> Option<(f32, Tree)> {
        if self.dqs.1.is_empty() || !dq_unit(n) {
            return self.node_at(n, limit);
        }
        let v = self.dq_at(n);
        let l0 = self.lambda;
        let k = self.set_dq(v);
        let r = self.node_at(n, limit / k);
        self.lambda = l0;
        self.pic.dq = 0;
        r.map(|(j, t)| (j * k, Tree::Dq(v, Box::new(t))))
    }

    fn dq_at(&self, n: &Node) -> i32 {
        let (bw, v) = self.dqs;
        let (x, y) = ((n.x + self.pic.ox) >> DQ_LW, (n.y + self.pic.oy) >> DQ_LW);
        let (mut s, mut c) = (0, 0);
        for j in y..y + (n.h() >> DQ_LW).max(1) {
            for i in x..(x + (n.w() >> DQ_LW).max(1)).min(*bw) {
                if let Some(d) = v.get(j * bw + i) {
                    s += *d as i32;
                    c += 1;
                }
            }
        }
        (s as f32 / c.max(1) as f32).round() as i32
    }

    /// qp の差と、それに合う λ を設定する。戻り値は コスト -> フレームの λ でのコスト の倍率。
    fn set_dq(&mut self, v: i32) -> f32 {
        let a = self.pic.step(0) as f32;
        self.pic.dq = v;
        let k = (a / self.pic.step(0) as f32).powi(2);
        self.lambda /= k;
        k
    }

    fn node_at(&mut self, n: &Node, limit: f32) -> Option<(f32, Tree)> {
        let (pw, ph) = (self.pic.un.w * 8, self.pic.un.h * 8);
        if n.x >= pw || n.y >= ph {
            return Some((0.0, Tree::Split(Split::None, vec![])));
        }
        let forced = n.x + n.w() > pw || n.y + n.h() > ph;
        // 途中の状態に戻すには「未復号」の印だけでよい (画素は印のある所しか読まない)
        let clean = self.save_units(n);
        // 今の画素が最良の結果のものか
        let mut fresh = false;
        let mut best: Option<(f32, Tree)> = None;
        let mut bs = None;
        let mut lim = limit;
        let bits: Vec<f32> = [Split::None, Split::Quad, Split::Hor, Split::Ver].iter().map(|&s| if forced || !n.allow(s) { 0.0 } else { self.split_bits(n, s) }).collect();
        let mut simple = false;
        // 動きだけの速い見積もりがこのブロック全体をより細かく分けたなら、葉としては評価しない
        let mut dive = !self.guide.is_empty() && !forced && n.lw > 3 && n.lh > 3;
        let far = self.ef.warp > 0;
        let mut same = !self.guide.is_empty() && !forced;
        if same {
            for y in (0..n.h()).step_by(8) {
                for x in (0..n.w()).step_by(8) {
                    dive &= (self.guide_at(n.x + x, n.y + y).0 as usize) + ((far && n.lw.min(n.lh) > 3 && n.lw < 6) as usize) < n.lw.min(n.lh);
                    same &= self.guide_at(n.x + x, n.y + y).0 as usize >= n.lw.min(n.lh);
                }
            }
        }
        if !forced && !dive && !(self.ef.fast && self.me.is_none() && n.lw > 6) {
            // 単位より大きい葉は、含まれる範囲の平均の差を使う
            let big = !self.dqs.1.is_empty() && dq_big(n);
            let v = if big { self.dq_at(n) } else { 0 };
            let l0 = self.lambda;
            let k = if big { self.set_dq(v) } else { 1.0 };
            let (j, lf) = self.leaf(n);
            if big {
                self.lambda = l0;
                self.pic.dq = 0;
            }
            let j = j * k + bits[0];
            simple = same && self.me.is_some_and(|m| lf.nb[0] < m.c.keep) || lf.nb == [0; 3] && lf.lines.is_empty() && (n.lw + n.lh <= 8 || self.ef.fast && n.lw <= 5 || self.me.is_some());
            if j < lim {
                lim = j;
                best = Some((j, if big { Tree::Dq(v, Box::new(Tree::Leaf(lf))) } else { Tree::Leaf(lf) }));
                fresh = true;
            }
        }
        let sps: Vec<(usize, Split)> = [Split::Hor, Split::Ver, Split::Quad].into_iter().enumerate().filter(|&(_, sp)| !(!n.allow(sp) || (forced && sp != Split::Quad) || (sp != Split::Quad && n.bt >= self.ef.bt) || simple)).collect();
        if fresh && !sps.is_empty() {
            bs = Some(self.save(n));
        }
        if !sps.is_empty() {
            self.restore_units(n, &clean);
        }
        if self.par && self.me.is_none() && !self.ef.fast && n.lw.max(n.lh) >= 5 && n.lw.max(n.lh) <= 6 && sps.len() > 1 {
            // 分割の枝を並列に評価する
            let me = &*self;
            let r: Vec<_> = std::thread::scope(|sc| {
                let v: Vec<_> = sps
                    .iter()
                    .map(|&(i, sp)| {
                        let b = bits[[2, 3, 1][i]];
                        sc.spawn(move || {
                            let mut s = Search { pic: me.pic.clone(), org: me.org, m: me.m, lambda: me.lambda, wc: me.wc, ef: me.ef, memo: Default::default(), me: me.me, hint: me.hint, guide: vec![], gs: 1, dqs: me.dqs, flist: me.flist, par: me.par && n.lw.min(n.lh) > 5 };
                            let mut j = b;
                            let mut v = vec![];
                            for c in n.children(sp) {
                                let (k, t) = s.node(&c, lim - j)?;
                                j += k;
                                v.push(t);
                                if j >= lim {
                                    return None;
                                }
                            }
                            Some((j, Tree::Split(sp, v), s.save(n)))
                        })
                    })
                    .collect();
                v.into_iter().map(|t| t.join().unwrap()).collect()
            });
            for (j, t, s) in r.into_iter().flatten() {
                if j < lim {
                    lim = j;
                    best = Some((j, t));
                    bs = Some(s);
                }
            }
            if let Some(s) = &bs {
                self.restore(n, s);
            }
            return best;
        }
        let ns = sps.len();
        for (k, (i, sp)) in sps.into_iter().enumerate() {
            let mut j = if forced { 0.0 } else { bits[[2, 3, 1][i]] };
            let mut v = vec![];
            let mut ok = true;
            for c in n.children(sp) {
                if j >= lim {
                    ok = false;
                    break;
                }
                match self.node(&c, lim - j) {
                    Some((k, t)) => {
                        j += k;
                        v.push(t);
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            fresh = ok && j < lim;
            if fresh {
                lim = j;
                best = Some((j, Tree::Split(sp, v)));
                if k + 1 < ns {
                    bs = Some(self.save(n));
                }
            }
            if k + 1 < ns {
                self.restore_units(n, &clean);
            }
        }
        match &bs {
            _ if fresh => {}
            Some(s) => self.restore(n, s),
            None => self.restore_units(n, &clean),
        }
        best
    }
}
