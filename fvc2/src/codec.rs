//! 入力系とビットストリーム。フレーム: I / P / COPY。
use crate::block::{Effort, Pic, Search, Tree};
use crate::entropy::{Dec, Enc, Frozen, Model, Trace, CLASSES};
use crate::frame::Frame;
use crate::model::*;

pub const MAGIC: &[u8; 3] = b"FV2";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameType {
    I = 0,
    P = 1,
    Copy = 2,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// 0..=127。8 増えると量子化幅が 2 倍
    pub qp: i32,
    /// 色差の量子化の差
    pub cqp_off: i32,
    pub effort: Effort,
    /// λ = lambda × 量子化幅^2
    pub lambda: f32,
    pub chroma_weight: f32,
    pub dirtx: bool,
    /// 学習済みフィルターを使う (フレームごとに効果を確かめて選ぶ)
    pub filter: bool,
    /// I フレームの間隔 (0: 先頭だけ)
    pub keyint: usize,
    /// 探索の枝を並列に評価する (結果は変わらない)
    pub par: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { qp: 48, cqp_off: 4, effort: Effort { modes: 3, bt: 2, tx: 1, blend: 5 }, lambda: 0.11, chroma_weight: 1.0, dirtx: true, filter: true, keyint: 0, par: true }
    }
}

fn pad8(v: usize) -> usize {
    v.div_ceil(8) * 8
}

fn put_uv(o: &mut Vec<u8>, mut v: usize) {
    while v >= 128 {
        o.push(v as u8 | 128);
        v >>= 7;
    }
    o.push(v as u8);
}

fn get_uv(d: &[u8], p: &mut usize) -> Result<usize, String> {
    let mut v = 0usize;
    for i in 0..5 {
        let b = *d.get(*p).ok_or("データが途中で終わっています")?;
        *p += 1;
        v |= (b as usize & 127) << (7 * i);
        if b < 128 {
            return Ok(v);
        }
    }
    Err("数値が不正です".into())
}

pub fn seq_header(w: usize, h: usize, fps: (u32, u32)) -> Vec<u8> {
    let mut o = MAGIC.to_vec();
    put_uv(&mut o, w);
    put_uv(&mut o, h);
    put_uv(&mut o, fps.0 as usize);
    put_uv(&mut o, fps.1 as usize);
    o
}

/// 参照フレームの更新。I フレームで以前の参照を捨てる。
fn push_ref(v: &mut Vec<Frame>, f: Frame, key: bool) {
    if key {
        v.clear();
    }
    v.insert(0, f);
    v.truncate(2);
}

fn sbs(w: usize, h: usize) -> impl Iterator<Item = Node> {
    let s = 1usize << SB;
    (0..h).step_by(s).flat_map(move |y| (0..w).step_by(s).map(move |x| Node { x, y, lw: SB, lh: SB, bt: 0 }))
}

fn write_tree(s: &mut Enc, pic: &mut Pic, n: &Node, t: &mut Tree) {
    let (w, h) = (pic.un.w * 8, pic.un.h * 8);
    if n.x >= w || n.y >= h {
        return;
    }
    let forced = n.x + n.w() > w || n.y + n.h() > h;
    match t {
        Tree::Leaf(lf) => {
            code_split(s, &pic.un, n, Split::None);
            code_leaf(s, &pic.un, &pic.fc, n, lf);
            pic.recon(n, lf);
        }
        Tree::Split(sp, v) => {
            if !forced {
                code_split(s, &pic.un, n, *sp);
            }
            for (c, t) in n.children(*sp).iter().zip(v) {
                write_tree(s, pic, c, t);
            }
        }
    }
}

fn read_tree(s: &mut Dec, pic: &mut Pic, n: &Node) -> Result<(), String> {
    let (w, h) = (pic.un.w * 8, pic.un.h * 8);
    if n.x >= w || n.y >= h {
        return Ok(());
    }
    if s.overrun() {
        return Err("データが壊れています".into());
    }
    let forced = n.x + n.w() > w || n.y + n.h() > h;
    let sp = if forced { Split::Quad } else { code_split(s, &pic.un, n, Split::None) };
    if sp == Split::None {
        let mut lf = Leaf::default();
        code_leaf(s, &pic.un, &pic.fc, n, &mut lf);
        pic.recon(n, &lf);
        return Ok(());
    }
    for c in n.children(sp) {
        read_tree(s, pic, &c)?;
    }
    Ok(())
}

/// 1 フレームの画素部分の符号化。戻り値は (データ, 復元画像, フィルターの有無, 種類ごとのビット数)。
pub fn encode_picture(org: &Frame, refr: &[&Frame], cfg: &Config, qp: i32, m: Model) -> (Vec<u8>, Frame, bool, [f64; CLASSES.len()]) {
    let (enc, mut rec, un) = encode_core(org, refr, cfg, qp, Enc::new(m));
    let mut filt = false;
    if let Some(f) = if cfg.filter { crate::filter::apply(&rec, &un, qp) } else { None } {
        let sse = |a: &Frame| -> i64 { (0..3).map(|p| a.p[p].v.iter().zip(&org.p[p].v).map(|(&x, &y)| (x as i64 - y as i64).pow(2)).sum::<i64>()).sum() };
        if sse(&f) < sse(&rec) {
            rec = f;
            filt = true;
        }
    }
    let stat = enc.stat;
    (enc.finish(), rec, filt, stat)
}

/// 学習用: 構文の記録と総ビット数。
pub fn encode_trace(org: &Frame, cfg: &Config, qp: i32, m: Model) -> (Trace, f64) {
    let mut e = Enc::new(m);
    e.trace = Some(Trace::default());
    let (e, _, _) = encode_core(org, &[], cfg, qp, e);
    (e.trace.unwrap(), e.stat.iter().sum())
}

fn encode_core(org: &Frame, refr: &[&Frame], cfg: &Config, qp: i32, mut enc: Enc) -> (Enc, Frame, Units) {
    let (w, h) = (org.p[0].w, org.p[0].h);
    let cqp = (qp + cfg.cqp_off).clamp(0, 127);
    let st = crate::residual::step(qp) as f32 / 16.0;
    let lambda = cfg.lambda * st * st;
    let mut out = Pic::new(w, h, qp, cqp, refr.to_vec(), cfg.dirtx);
    let mut sp = Pic::new(w, h, qp, cqp, refr.to_vec(), cfg.dirtx);
    for n in sbs(w, h) {
        let snap = Frozen::new(&enc.m);
        let mut s = Search { pic: sp, org, m: &snap, lambda, wc: cfg.chroma_weight, ef: cfg.effort, memo: Default::default(), par: cfg.par };
        let (_, mut t) = s.node(&n, f32::MAX).expect("search always finds a tree");
        sp = s.pic;
        write_tree(&mut enc, &mut out, &n, &mut t);
        debug_assert!(out.rec == sp.rec);
    }
    (enc, out.rec, out.un)
}

/// 学習用: フィルター前の復元画像とブロック情報。
pub fn encode_raw(org: &Frame, cfg: &Config, qp: i32, m: Model) -> (Frame, Units) {
    let (_, r, u) = encode_core(org, &[], cfg, qp, Enc::new(m));
    (r, u)
}

fn frame_header(t: FrameType, qp: i32, cfg: &Config, filt: bool) -> Vec<u8> {
    let mut o = vec![t as u8 | (cfg.dirtx as u8) << 2 | (filt as u8) << 3];
    if t != FrameType::Copy {
        o.push(qp as u8);
        o.push((cfg.cqp_off.clamp(-64, 63) + 64) as u8);
    }
    o
}

/// 復元画像を内部の大きさ (8 の倍数) で持つ符号器。
pub struct Encoder {
    pub cfg: Config,
    w: usize,
    h: usize,
    /// 参照フレーム (新しい順に最大 2 枚)
    refs: Vec<Frame>,
    n: usize,
    pub stat: [f64; CLASSES.len()],
}

pub struct Coded {
    pub ty: FrameType,
    pub data: Vec<u8>,
    pub rec: Frame,
}

impl Encoder {
    pub fn new(w: usize, h: usize, cfg: Config) -> Self {
        Encoder { cfg, w, h, refs: vec![], n: 0, stat: [0.0; CLASSES.len()] }
    }

    /// 次のフレームを符号化する (フレームの長さを付けたデータを返す)。
    pub fn frame(&mut self, f: &Frame) -> Coded {
        let org = f.resized(pad8(self.w), pad8(self.h));
        let key = self.n == 0 || (self.cfg.keyint > 0 && self.n % self.cfg.keyint == 0);
        let qp = self.cfg.qp.clamp(0, 127);
        self.n += 1;
        let ty = if key {
            FrameType::I
        } else if self.is_copy(&org, qp) {
            FrameType::Copy
        } else {
            FrameType::P
        };
        let mut body = vec![];
        if ty != FrameType::Copy {
            let r: Vec<&Frame> = if ty == FrameType::P { self.refs.iter().collect() } else { vec![] };
            let (d, rec, filt, stat) = encode_picture(&org, &r, &self.cfg, qp, Model::pretrained());
            body = frame_header(ty, qp, &self.cfg, filt);
            body.extend(d);
            push_ref(&mut self.refs, rec, ty == FrameType::I);
            self.stat = stat;
        } else {
            body.push(ty as u8);
        }
        let mut data = vec![];
        put_uv(&mut data, body.len());
        data.extend(body);
        Coded { ty, data, rec: self.refs[0].resized(self.w, self.h) }
    }

    /// 前の復元画像との差が量子化誤差の範囲に収まるブロックだけなら COPY。
    fn is_copy(&self, org: &Frame, qp: i32) -> bool {
        let r = &self.refs[0];
        let st = crate::residual::step(qp) as f64 / 16.0;
        let lim = (st * st / 24.0).max(1.0);
        for pl in 0..3 {
            let (a, b) = (&org.p[pl], &r.p[pl]);
            for y in (0..a.h).step_by(16) {
                for x in (0..a.w).step_by(16) {
                    let (mut s, mut n) = (0i64, 0i64);
                    for j in y..(y + 16).min(a.h) {
                        for i in x..(x + 16).min(a.w) {
                            let d = (a.at(i, j) - b.at(i, j)) as i64;
                            s += d * d;
                            n += 1;
                        }
                    }
                    if s as f64 > lim * n as f64 {
                        return false;
                    }
                }
            }
        }
        true
    }
}

pub struct Decoder<'a> {
    d: &'a [u8],
    p: usize,
    pub w: usize,
    pub h: usize,
    pub fps: (u32, u32),
    /// 参照フレーム (新しい順に最大 2 枚)
    refs: Vec<Frame>,
}

impl<'a> Decoder<'a> {
    pub fn new(d: &'a [u8]) -> Result<Self, String> {
        if !d.starts_with(MAGIC) {
            return Err("FVC2 のファイルではありません".into());
        }
        let mut p = MAGIC.len();
        let (w, h) = (get_uv(d, &mut p)?, get_uv(d, &mut p)?);
        let fps = (get_uv(d, &mut p)? as u32, get_uv(d, &mut p)? as u32);
        if w == 0 || h == 0 || w > 65535 || h > 65535 || w * h > 1 << 28 {
            return Err("画像の大きさが不正です".into());
        }
        Ok(Decoder { d, p, w, h, fps, refs: vec![] })
    }

    pub fn next(&mut self) -> Result<Option<Frame>, String> {
        if self.p >= self.d.len() {
            return Ok(None);
        }
        let n = get_uv(self.d, &mut self.p)?;
        let b = self.d.get(self.p..self.p + n).ok_or("データが途中で終わっています")?;
        self.p += n;
        let t = *b.first().ok_or("空のフレームです")?;
        if t & 3 != FrameType::Copy as u8 {
            if b.len() < 3 || t & 3 == 3 {
                return Err("フレームの種類が不正です".into());
            }
            let qp = b[1] as i32;
            let cqp = (qp + b[2] as i32 - 64).clamp(0, 127);
            let r: Vec<&Frame> = if t & 3 == FrameType::P as u8 { self.refs.iter().collect() } else { vec![] };
            if r.is_empty() && t & 3 == FrameType::P as u8 {
                return Err("参照フレームがありません".into());
            }
            let (w, h) = (pad8(self.w), pad8(self.h));
            let mut pic = Pic::new(w, h, qp, cqp, r, t & 4 != 0);
            let mut s = Dec::new(Model::pretrained(), &b[3..]);
            for n in sbs(w, h) {
                read_tree(&mut s, &mut pic, &n)?;
            }
            let mut rec = pic.rec;
            if t & 8 != 0 {
                rec = crate::filter::apply(&rec, &pic.un, qp).ok_or("フィルターの係数がありません")?;
            }
            push_ref(&mut self.refs, rec, t & 3 == FrameType::I as u8);
        }
        let r = self.refs.first().ok_or("参照フレームがありません")?;
        Ok(Some(r.resized(self.w, self.h)))
    }
}

/// 静止画を目標サイズ以下で最も良くなるように符号化する。
/// 軽い探索で qp の見当を付け、本来の探索で λ を 3 通り試して、2 乗誤差の最も小さいものを選ぶ。
pub fn encode_still_target(f: &Frame, cfg: &Config, target: usize) -> (Vec<u8>, Frame, i32) {
    let (w, h) = (f.p[0].w, f.p[0].h);
    let run = |qp: i32, cfg: &Config| {
        let mut o = seq_header(w, h, (0, 1));
        let c = Encoder::new(w, h, Config { qp, ..cfg.clone() }).frame(f);
        o.extend(c.data);
        (o, c.rec, qp)
    };
    let mut light = cfg.clone();
    light.effort = Effort { modes: 2, bt: 0, tx: 0, blend: 0 };
    light.filter = false;
    let (mut lo, mut hi) = (0, 127);
    while lo < hi {
        let m = (lo + hi) / 2;
        if run(m, &light).0.len() <= target { hi = m } else { lo = m + 1 }
    }
    let err = |r: &Frame| -> f64 { (0..3).map(|p| r.p[p].v.iter().zip(&f.p[p].v).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>()).sum() };
    let mut best: Option<(f64, (Vec<u8>, Frame, i32))> = None;
    let mut q = lo;
    for k in [1.0, 0.8, 1.25] {
        let c = Config { lambda: cfg.lambda * k, ..cfg.clone() };
        let mut cur = run(q, &c);
        // 収まるまで粗くし、収まったら余りがある限り細かくする
        let mut fit = None;
        while cur.0.len() > target && cur.2 < 127 {
            cur = run(cur.2 + 1, &c);
            if cur.0.len() <= target {
                fit = Some(cur.clone());
            }
        }
        if fit.is_none() {
            while cur.2 > 0 {
                let n = run(cur.2 - 1, &c);
                if n.0.len() > target {
                    break;
                }
                cur = n;
            }
            fit = Some(cur);
        }
        let r = fit.unwrap();
        q = r.2;
        let e = err(&r.1);
        let better = best.as_ref().is_none_or(|b| (r.0.len() <= target, -e) > (b.1 .0.len() <= target, -b.0));
        if better {
            best = Some((e, r));
        }
    }
    best.unwrap().1
}
