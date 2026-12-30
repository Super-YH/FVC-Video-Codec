//! ブロックの復元と、符号器の探索。
use crate::entropy::{Cost, Model};
use crate::frame::{Frame, Plane, MAXV};
use crate::model::*;
use crate::predict::{self, MODE_INTER, NMODE};
use crate::residual::{self, dequant, quantize, step};
use crate::transform;

pub struct Pic<'a> {
    pub rec: Frame,
    pub un: Units,
    pub refr: Option<&'a Frame>,
    pub qp: i32,
    pub cqp: i32,
    pub fc: FrameCtx,
}

impl<'a> Pic<'a> {
    pub fn new(w: usize, h: usize, qp: i32, cqp: i32, refr: Option<&'a Frame>, dirtx: bool) -> Self {
        Pic { rec: Frame::new(w, h), un: Units::new(w, h), refr, qp, cqp, fc: FrameCtx { inter: refr.is_some(), dirtx } }
    }
    fn step(&self, pl: usize) -> i32 {
        step(if pl == 0 { self.qp } else { self.cqp })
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
            1 if lf.mode == MODE_INTER => self.motion(pl, n, lf.mv, out),
            1 => predict::intra(lf.mode as usize, &self.border(pl, n), w, h, out),
            2 => predict::intra(2, &self.border(pl, n), w, h, out),
            _ => predict::intra(0, &self.border(pl, n), w, h, out),
        }
    }

    fn motion(&self, pl: usize, n: &Node, mv: (i16, i16), out: &mut Vec<i32>) {
        let s = (pl > 0) as usize;
        let r = self.refr.expect("inter block without reference");
        predict::motion(&r.p[pl], n.x >> s, n.y >> s, n.w() >> s, n.h() >> s, (mv.0 as i32, mv.1 as i32), pl > 0, out);
    }

    /// 予測 + 残差 を書き込む。
    fn put(&mut self, pl: usize, n: &Node, pred: &[i32], q: &[i32], tx: u8, nb: u8) {
        let s = (pl > 0) as usize;
        let (x, y, w, h) = (n.x >> s, n.y >> s, n.w() >> s, n.h() >> s);
        let mut res = vec![];
        if nb > 0 {
            let st = self.step(pl);
            let c: Vec<i32> = q.iter().map(|&q| dequant(q, st)).collect();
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
    }

    /// 葉を復元する (復号器と、符号器の最終経路)。
    pub fn recon(&mut self, n: &Node, lf: &Leaf) {
        let mut pred = vec![];
        if lf.mode == MODE_INTER {
            self.motion(0, n, lf.mv, &mut pred);
        } else {
            predict::intra(lf.mode as usize, &self.border(0, n), n.w(), n.h(), &mut pred);
        }
        self.put(0, n, &pred, &lf.q[0], lf.tx, lf.nb[0]);
        for pl in 1..3 {
            self.chroma_pred(n, lf, lf.cmode, pl, &mut pred);
            self.put(pl, n, &pred, &lf.q[pl], 0, lf.nb[pl]);
        }
        self.un.fill(n.x, n.y, n.w(), n.h(), unit_of(n, lf));
    }
}

pub enum Tree {
    Leaf(Leaf),
    Split(Split, Vec<Tree>),
}

/// 探索の設定。
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// 本評価 (量子化と符号量計算) をする予測モードの数
    pub modes: usize,
    /// 長方形分割の深さ
    pub bt: usize,
    /// 方向走査 DCT を試すモードの数
    pub tx: usize,
}

pub struct Search<'a, 'b> {
    pub pic: Pic<'a>,
    pub org: &'b Frame,
    pub m: &'b Model,
    pub lambda: f32,
    pub wc: f32,
    pub ef: Effort,
}

struct Saved {
    px: [Vec<i16>; 3],
    un: Vec<Unit>,
}

impl Search<'_, '_> {
    fn rect(&self, n: &Node, pl: usize) -> (usize, usize, usize, usize) {
        let s = (pl > 0) as usize;
        let p = &self.pic.rec.p[pl];
        let (x, y) = (n.x >> s, n.y >> s);
        (x, y, (n.w() >> s).min(p.w - x), (n.h() >> s).min(p.h - y))
    }
    fn save(&self, n: &Node) -> Saved {
        let px = std::array::from_fn(|pl| {
            let (x, y, w, h) = self.rect(n, pl);
            let p = &self.pic.rec.p[pl];
            (y..y + h).flat_map(|j| p.v[j * p.w + x..j * p.w + x + w].iter().copied()).collect()
        });
        let u = &self.pic.un;
        let (x0, x1) = (n.x / 8, ((n.x + n.w()) / 8).min(u.w));
        let un = (n.y / 8..((n.y + n.h()) / 8).min(u.h)).flat_map(|j| u.v[j * u.w + x0..j * u.w + x1].iter().copied()).collect();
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
        let u = &mut self.pic.un;
        let (x0, x1) = (n.x / 8, ((n.x + n.w()) / 8).min(u.w));
        let w = x1 - x0;
        for (k, j) in (n.y / 8..((n.y + n.h()) / 8).min(u.h)).enumerate() {
            u.v[j * u.w + x0..j * u.w + x1].copy_from_slice(&s.un[k * w..(k + 1) * w]);
        }
    }

    fn residual(&self, pl: usize, n: &Node, pred: &[i32], out: &mut Vec<i32>) -> f32 {
        let (x, y, w, h) = self.rect(n, pl);
        let o = &self.org.p[pl];
        out.clear();
        let mut e = 0f32;
        for j in 0..h {
            for (a, b) in o.v[(y + j) * o.w + x..(y + j) * o.w + x + w].iter().zip(&pred[j * w..]) {
                let d = *a as i32 - b;
                e += (d * d) as f32;
                out.push(d);
            }
        }
        e
    }

    /// 8x8 アダマール変換の絶対値和 (モードの粗い順位付け)。
    fn satd(res: &[i32], w: usize, h: usize) -> f32 {
        let mut s = 0i64;
        let mut b = [0i32; 64];
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                for j in 0..8 {
                    b[j * 8..j * 8 + 8].copy_from_slice(&res[(y + j) * w + x..(y + j) * w + x + 8]);
                }
                for st in [1, 2, 4, 8, 16, 32] {
                    let mut i = 0;
                    while i < 64 {
                        for k in i..i + st {
                            let (p, q) = (b[k], b[k + st]);
                            b[k] = p + q;
                            b[k + st] = p - q;
                        }
                        i += 2 * st;
                    }
                }
                s += b.iter().map(|v| v.unsigned_abs() as i64).sum::<i64>();
            }
        }
        s as f32 / 8.0
    }

    fn mode_bits(&self, n: &Node, mode: u8, mv: (i16, i16)) -> f32 {
        let mut s = Cost { m: self.m, c: 0.0 };
        let mut mv = mv;
        code_mode(&mut s, &self.pic.un, n, self.pic.fc.inter, mode, &mut mv);
        s.c
    }

    /// 動き推定: 近傍の動きから始め、1 画素の降下 → 1/4 画素の降下。
    fn motion_search(&self, n: &Node) -> (i16, i16) {
        let r = self.pic.refr.unwrap();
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
            s as f32 + l * self.mode_bits(n, MODE_INTER, c)
        };
        let mut cand = vec![(0, 0)];
        for (a, b) in [(x - 1, y), (x, y - 1), (x - 1, y + n.h() as i32 - 1), (x + n.w() as i32 - 1, y - 1), (x + n.w() as i32, y - 1), (x - 1, y - 1)] {
            if let Some(u) = self.pic.un.get(a, b).filter(|u| u.mode == MODE_INTER) {
                cand.push((u.mv.0 as i32, u.mv.1 as i32));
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

    /// 葉として最良の符号化を求め、復元した状態にする。
    fn leaf(&mut self, n: &Node) -> (f32, Leaf) {
        let (w, h) = (n.w(), n.h());
        let bd = self.pic.border(0, n);
        let lam = self.lambda;
        // 第 1 段: 予測誤差の粗い評価で順位付け
        let mut cand: Vec<(f32, u8, Vec<i32>, f32)> = vec![];
        let sl = lam.sqrt() * 0.9;
        let mut mv = (0, 0);
        if self.pic.fc.inter {
            mv = self.motion_search(n);
        }
        let mut res = vec![];
        for mode in 0..=NMODE as u8 {
            let mut p = vec![];
            if mode == MODE_INTER {
                if !self.pic.fc.inter {
                    continue;
                }
                self.pic.motion(0, n, mv, &mut p);
            } else {
                if !bd.any && mode > 0 {
                    continue;
                }
                predict::intra(mode as usize, &bd, w, h, &mut p);
            }
            self.residual(0, n, &p, &mut res);
            let b = self.mode_bits(n, mode, mv);
            cand.push((Self::satd(&res, w, h) + sl * b, mode, p, b));
        }
        cand.sort_by(|a, b| a.0.total_cmp(&b.0));
        cand.truncate(self.ef.modes);
        // 第 2 段: 量子化と符号量で本評価
        let st = self.pic.step(0);
        let mut best: Option<(f32, Leaf, usize)> = None;
        let mut c = vec![];
        for (ci, (_, mode, p, mb)) in cand.iter().enumerate() {
            let e = self.residual(0, n, p, &mut res);
            let ntx = if self.pic.fc.dirtx && tx_allowed(n) && ci < self.ef.tx { transform::NDIR } else { 1 };
            for tx in 0..ntx {
                if tx > 0 && best.as_ref().is_some_and(|b| b.1.nb[0] == 0) {
                    break;
                }
                transform::forward(tx, w, h, &res, &mut c);
                let ec: f32 = c.iter().map(|x| x * x).sum();
                let rc = res_ctx(&self.pic.un, n, 0, *mode, tx as u8, 0);
                let q = quantize(self.m, w, h, &rc, &c, st, lam);
                let mut s = Cost { m: self.m, c: mb + q.bits };
                if self.pic.fc.dirtx && tx_allowed(n) {
                    code_tx(&mut s, n, *mode, tx as u8);
                }
                let j = (e - ec).max(0.0) + q.dist + lam * s.c;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    best = Some((j, Leaf { mode: *mode, mv: if *mode == MODE_INTER { mv } else { (0, 0) }, tx: tx as u8, nb: [q.nb as u8, 0, 0], q: [q.q, vec![], vec![]], cmode: 0 }, ci));
                }
            }
        }
        let (mut j, mut lf, ci) = best.unwrap();
        self.pic.put(0, n, &cand[ci].2, &lf.q[0], lf.tx, lf.nb[0]);
        // 色差
        let mut bc: Option<(f32, u8, [residual::Quantized; 2], [Vec<i32>; 2])> = None;
        for cm in 0..4u8 {
            let mut s = Cost { m: self.m, c: 0.0 };
            code_cmode(&mut s, &self.pic.un, n, lf.mode, lf.nb[0], cm);
            let mut jc = lam * s.c;
            let mut other = 0;
            let mut qs = vec![];
            let mut ps = vec![];
            for pl in 1..3 {
                let mut p = vec![];
                self.pic.chroma_pred(n, &lf, cm, pl, &mut p);
                let e = self.residual(pl, n, &p, &mut res);
                transform::forward(0, w / 2, h / 2, &res, &mut c);
                let ec: f32 = c.iter().map(|x| x * x).sum();
                let rc = res_ctx(&self.pic.un, n, pl, lf.mode, 0, other);
                let q = quantize(self.m, w / 2, h / 2, &rc, &c, self.pic.step(pl), lam / self.wc);
                jc += self.wc * ((e - ec).max(0.0) + q.dist) + lam * q.bits;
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
            self.pic.put(pl, n, &ps[pl - 1], &lf.q[pl], 0, lf.nb[pl]);
        }
        self.pic.un.fill(n.x, n.y, w, h, unit_of(n, &lf));
        (j, lf)
    }

    fn split_bits(&self, n: &Node, sp: Split) -> f32 {
        let mut s = Cost { m: self.m, c: 0.0 };
        code_split(&mut s, &self.pic.un, n, sp);
        s.c * self.lambda
    }

    /// `limit` 以上になったら打ち切る (None)。戻るとき、復元画像は最良の状態。
    pub fn node(&mut self, n: &Node, limit: f32) -> Option<(f32, Tree)> {
        let (pw, ph) = (self.pic.un.w * 8, self.pic.un.h * 8);
        if n.x >= pw || n.y >= ph {
            return Some((0.0, Tree::Split(Split::None, vec![])));
        }
        let forced = n.x + n.w() > pw || n.y + n.h() > ph;
        let clean = self.save(n);
        let mut best: Option<(f32, Tree)> = None;
        let mut bs = None;
        let mut lim = limit;
        let bits: Vec<f32> = [Split::None, Split::Quad, Split::Hor, Split::Ver].iter().map(|&s| if forced || !n.allow(s) { 0.0 } else { self.split_bits(n, s) }).collect();
        let mut simple = false;
        if !forced {
            let (j, lf) = self.leaf(n);
            let j = j + bits[0];
            simple = lf.nb[0] == 0 && lf.nb[1] == 0 && lf.nb[2] == 0 && n.lw + n.lh <= 8;
            if j < lim {
                lim = j;
                bs = Some(self.save(n));
                best = Some((j, Tree::Leaf(lf)));
            }
            self.restore(n, &clean);
        }
        for (i, sp) in [Split::Hor, Split::Ver, Split::Quad].into_iter().enumerate() {
            if !n.allow(sp) || (forced && sp != Split::Quad) || (sp != Split::Quad && n.bt >= self.ef.bt) || simple {
                continue;
            }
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
            if ok && j < lim {
                lim = j;
                bs = Some(self.save(n));
                best = Some((j, Tree::Split(sp, v)));
            }
            self.restore(n, &clean);
        }
        if let Some(s) = &bs {
            self.restore(n, s);
        }
        best
    }
}
