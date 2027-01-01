//! 入力系とビットストリーム。フレーム: I / P / B (階層 GOP) / COPY。
use crate::block::{Effort, Pic, Search, Tree};
use crate::dict::{self, Bank};
use crate::entropy::{Dec, Enc, Frozen, Model, Trace, CLASSES};
use crate::fast;
use crate::frame::{Frame, Plane};
use crate::model::*;
use crate::predict::{self, RefPic};
use crate::interp;
use crate::ppm;
use crate::pqmf;
use crate::prof::section;
use crate::repaint;
use crate::residual::QP_MAX;
use crate::restore;
use crate::store::{self, Store};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

pub const MAGIC: &[u8; 3] = b"FV5";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameType {
    I = 0,
    P = 1,
    /// 前後のフレームを参照する
    B = 2,
    Copy = 3,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// 0..=1024。64 増えると量子化幅が 2 倍
    pub qp: i32,
    /// 色差の量子化の差
    pub cqp_off: i32,
    pub effort: Effort,
    /// λ = lambda × 量子化幅^2
    pub lambda: f32,
    pub chroma_weight: f32,
    pub dirtx: bool,
    /// 0 = なし, 1 = 学習済みフィルター (効果のあるフレームだけ), 2 = 軽いデブロック
    pub filter: u8,
    /// I フレームの間隔 (0: 先頭だけ)
    pub keyint: usize,
    /// 探索の枝を並列に評価する (結果は変わらない)
    pub par: bool,
    /// 動画用の高速経路
    pub fast: Option<fast::FastCfg>,
    /// 動画: ブロックごとに実際の歪みとビット数で決める (波状並列)
    pub rd: bool,
    /// 後のフレームから参照される量に応じて qp を変える強さ (`rd` のときだけ)
    pub aq: f32,
    /// 参照の元になるフレームを、前後のフレームで雑音を減らしてから符号化する (`rd` のときだけ)
    pub denoise: bool,
    /// 平らな所の色を重く見る / 平らな所を塗り直す
    pub color: bool,
    pub repaint: bool,
    /// 階層 GOP の長さ (1..=64)。1 なら B フレームなし。`gop_auto` なら最大値
    pub gop: usize,
    /// 動きの大きさに応じて GOP の長さを変える
    pub gop_auto: bool,
    /// 場面の切り替わりで GOP を区切り、新しい I フレームを置く
    pub scenecut: bool,
    /// 参照フレームの最大数 (1..=8)
    pub refs: usize,
    /// 動画の最上位ブロックの log2 (6..=8)。0: 画像の大きさで決める
    pub sb: usize,
    /// 動画: ブロックバッファーと、PQMF の帯域画像による補正を使う
    pub buffer: bool,
    pub pqmf: bool,
    /// 動画: 前後のフレームから作った中間フレームを参照に加える
    pub middle: bool,
    /// 輪郭の形で係数を選ぶ固定フィルター
    pub shape: bool,
    /// qp の差: I フレーム、B フレームの階層 1, 2, 3
    pub qp_off: [i32; 6],
}

impl Default for Config {
    fn default() -> Self {
        Config { qp: 384, cqp_off: 32, effort: Effort { modes: 3, bt: 2, tx: 1, blend: 5, fast: false, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 }, lambda: 0.11, chroma_weight: 1.0, dirtx: true, filter: 1, keyint: 0, par: true, fast: None, rd: false, aq: 0.0, denoise: true, color: true, repaint: true, gop: 1, gop_auto: false, scenecut: false, refs: 4, sb: 0, buffer: true, pqmf: true, middle: true, shape: true, qp_off: [0; 6] }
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
        let b = *d.get(*p).ok_or("truncated data")?;
        *p += 1;
        v |= (b as usize & 127) << (7 * i);
        if b < 128 {
            return Ok(v);
        }
    }
    Err("invalid number".into())
}

/// 列の頭。静止画 (fps の分子が 0) では、参照フレームの最大数とブロックバッファーの有無を省く。
pub fn seq_header(w: usize, h: usize, fps: (u32, u32), cfg: &Config) -> Vec<u8> {
    let mut o = MAGIC.to_vec();
    put_uv(&mut o, w);
    put_uv(&mut o, h);
    put_uv(&mut o, fps.0 as usize);
    put_uv(&mut o, fps.1 as usize);
    if fps.0 > 0 {
        put_uv(&mut o, cfg.refs.clamp(1, 8) | (cfg.buffer as usize) << 4);
    }
    o
}

/// 復元済みのフレーム 1 枚。
pub struct RefFrame {
    /// 表示順の番号
    pub poc: i32,
    pub f: Frame,
    pub r: RefPic,
    /// 以下は符号器だけが使う: 1/4 縮小した原画、半画素画像、動き場、その動き場の参照までの距離
    pub small: Plane,
    pub half: [Vec<i16>; 3],
    pub mvs: Arc<Vec<(i16, i16)>>,
    /// 符号化の要約 (`Units::note`)。後のフレームの文脈に使う
    pub note: Arc<Vec<u8>>,
    pub mdist: i32,
    /// ブロックバッファーのページか
    pub buf: bool,
    /// 前後から作った中間フレームか (`buf` も真。`mvs` は refs[0] への動き)
    pub mid: bool,
}

impl RefFrame {
    /// フレーム poc からの時間の距離。バッファーは時間に関係しないので 0。
    pub fn gap(&self, poc: i32) -> i32 {
        if self.buf { 0 } else { poc - self.poc }
    }

    pub fn buffer(f: &Frame, half: bool) -> Self {
        let r = RefPic::new(f);
        let h = if half { predict::half_planes(&r.p[0]) } else { Default::default() };
        RefFrame { poc: i32::MIN / 2, small: if half { fast::small(&f.p[0]) } else { Plane::default() }, half: h, r, f: Frame::new(0, 0), mvs: Default::default(), note: Default::default(), mdist: 0, buf: true, mid: false }
    }
}

/// 前後の参照から作った中間フレームを、3 枚目の参照として加える。`half`: 探索用の画像も作る。
fn add_middle(refs: &mut Vec<Arc<RefFrame>>, poc: i32, half: bool) {
    let [a, b] = [0, 1].map(|i| refs[i].clone());
    let (f, mvs) = interp::between((&a.f, &a.r), (&b.f, &b.r), poc - a.poc, b.poc - poc, Some((&b.mvs, b.mdist)));
    let r = RefFrame { mvs: Arc::new(mvs), mdist: poc - a.poc, mid: true, ..RefFrame::buffer(&f, half) };
    refs.insert(2, Arc::new(r));
}

/// 中間フレームを作れるか: 過去と未来の参照がある。
fn has_middle(refs: &[Arc<RefFrame>], poc: i32) -> bool {
    refs.len() > 1 && !refs[0].buf && !refs[1].buf && refs[0].poc < poc && refs[1].poc > poc && refs[0].f.p[0].w >= 32 && refs[0].f.p[0].h >= 32
}

/// 復元済みフレームの置き場。最後の数枚の I / P と、参照される B を持つ。
#[derive(Clone)]
pub struct Dpb {
    /// 参照の最大数
    max: usize,
    anchors: Vec<Arc<RefFrame>>,
    b: Vec<Arc<RefFrame>>,
}

impl Dpb {
    fn new(max: usize) -> Self {
        Dpb { max: max.clamp(1, 8), anchors: vec![], b: vec![] }
    }
    pub fn push(&mut self, r: Arc<RefFrame>, anchor: bool) {
        if anchor {
            self.b.clear();
            self.anchors.insert(0, r);
            self.anchors.truncate(self.max.saturating_sub(2).max(2));
        } else {
            self.b.push(r);
        }
    }
    /// 表示順 poc のフレームの参照: 過去と未来の最も近い 1 枚ずつ。未来がなければ過去の 2 枚。
    /// `more`: 続けて、残りの I / P も使う。
    pub fn refs(&self, poc: i32, more: bool) -> Vec<Arc<RefFrame>> {
        let mut v: Vec<&Arc<RefFrame>> = self.anchors.iter().chain(&self.b).collect();
        v.sort_by_key(|r| ((poc - r.poc).abs(), r.poc));
        let past = v.iter().filter(|r| r.poc < poc);
        let mut o: Vec<Arc<RefFrame>> = match v.iter().find(|r| r.poc > poc) {
            Some(f) => past.take(1).chain([f]).map(|r| (*r).clone()).collect(),
            None => past.take(2).map(|r| (*r).clone()).collect(),
        };
        if more {
            for a in &self.anchors {
                if o.iter().all(|r| r.poc != a.poc) {
                    o.push(a.clone());
                }
            }
        }
        o.truncate(self.max);
        o
    }
}

/// 最上位ブロックの並び。`lw`: 大きさの log2。
fn sbs(w: usize, h: usize, lw: usize) -> impl Iterator<Item = Node> {
    let s = 1usize << lw;
    (0..h).step_by(s).flat_map(move |y| (0..w).step_by(s).map(move |x| Node { x, y, lw, lh: lw, bt: 0 }))
}

/// 有効な係数を持つ葉があるか。
/// 量子化幅を使う葉があるか (係数、または強さが量子化幅で決まる線画)。
fn has_coef(t: &Tree) -> bool {
    match t {
        Tree::Leaf(l) => l.nb != [0; 3] || !l.lines.is_empty(),
        Tree::Split(_, v) => v.iter().any(has_coef),
        Tree::Dq(_, t) => has_coef(t),
    }
}

/// 構文だけを書く (復元は探索側で済んでいる)。
/// `dq`: 直前に送った qp の差。差は、大きな葉なら分割の情報のあと、単位の大きさの節なら先頭で送る。
fn write_tree(s: &mut Enc, un: &mut Units, fc: &FrameCtx, dq: &mut i32, n: &Node, t: &mut Tree) {
    let (w, h) = (un.w * 8, un.h * 8);
    if n.x >= w || n.y >= h {
        return;
    }
    let forced = n.x + n.w() > w || n.y + n.h() > h;
    // 係数が無ければ差は復元に影響しないので、直前の値のままにする
    let want = if !has_coef(t) { *dq } else if let Tree::Dq(v, _) = t { *v } else { 0 };
    let t = match t {
        Tree::Dq(_, t) => &mut **t,
        t => t,
    };
    if fc.ktx && dq_unit(n) {
        *dq = code_dq(s, *dq, want);
    }
    match t {
        Tree::Leaf(lf) => {
            code_split(s, un, n, Split::None);
            if fc.ktx && dq_big(n) {
                *dq = code_dq(s, *dq, want);
            }
            let want = (lf.src, lf.blend, lf.lap);
            code_leaf(s, un, fc, n, lf, &mut |l| l.act);
            debug_assert!(want == (lf.src, lf.blend, lf.lap), "prediction cannot be coded: {want:?}");
            un.fill(n.x, n.y, n.w(), n.h(), unit_of(n, lf));
        }
        Tree::Split(sp, v) => {
            if !forced {
                code_split(s, un, n, *sp);
            }
            for (c, t) in n.children(*sp).iter().zip(v) {
                write_tree(s, un, fc, dq, c, t);
            }
        }
        Tree::Dq(..) => unreachable!("nested qp difference"),
    }
}

fn read_tree(s: &mut Dec, pic: &mut Pic, n: &Node) -> Result<(), String> {
    let (w, h) = (pic.un.w * 8, pic.un.h * 8);
    if n.x >= w || n.y >= h {
        return Ok(());
    }
    if s.overrun() {
        return Err("corrupt data".into());
    }
    let forced = n.x + n.w() > w || n.y + n.h() > h;
    if pic.fc.ktx && dq_unit(n) {
        pic.dq = code_dq(s, pic.dq, 0);
    }
    let sp = if forced { Split::Quad } else { code_split(s, &pic.un, n, Split::None) };
    if sp == Split::None && pic.fc.ktx && dq_big(n) {
        pic.dq = code_dq(s, pic.dq, 0);
    }
    if sp == Split::None {
        let mut lf = Leaf::default();
        let mut pred = vec![];
        code_leaf(s, &pic.un, &pic.fc, n, &mut lf, &mut |l| pic.predict_leaf(n, l, &mut pred));
        pic.recon(n, &lf, pred);
        return Ok(());
    }
    for c in n.children(sp) {
        read_tree(s, pic, &c)?;
    }
    Ok(())
}

/// 探索で決めた 1 フレーム分。
struct Decided {
    trees: Vec<Tree>,
    rec: Frame,
    un: Units,
}

/// 丁寧な探索: 最上位ブロックごとに、確率モデルを更新しながら決める。
fn decide_full(org: &Frame, refs: &[Arc<RefFrame>], cfg: &Config, qp: i32, enc: &mut Enc) -> Decided {
    let (w, h) = (org.p[0].w, org.p[0].h);
    let cqp = chroma_qp(qp, cfg);
    let mut sp = Pic::new(w, h, qp, cqp, refs.iter().map(|r| &r.r).collect(), cfg.dirtx);
    sp.color = cfg.color;
    sp.fc.tools = cfg.effort.tools > 0;
    let mut un = Units::new(w, h);
    let mut trees = vec![];
    for n in sbs(w, h, SB) {
        let snap = Frozen::new(&enc.m);
        let mut s = Search { pic: sp, org, m: &snap, lambda: lambda(cfg, qp), wc: cfg.chroma_weight, ef: cfg.effort, memo: Default::default(), me: None, hint: Default::default(), guide: vec![], gs: 1, dqs: &NO_DQ, flist: &[], par: cfg.par };
        let (_, mut t) = s.node(&n, f32::MAX).expect("search always finds a tree");
        sp = s.pic;
        write_tree(enc, &mut un, &sp.fc, &mut 0, &n, &mut t);
        trees.push(t);
    }
    Decided { trees, rec: sp.rec, un }
}

static NO_DQ: (usize, Vec<i8>) = (0, vec![]);

/// 並列に解析する 1 フレーム分の入力。
struct Task<'a> {
    org: &'a Frame,
    small: Plane,
    poc: i32,
    /// 直前の I / P の表示順
    base: i32,
    refd: bool,
    ty: FrameType,
    qp: i32,
    refs: Vec<Arc<RefFrame>>,
    fz: Arc<Frozen>,
    /// 32x32 ごとの qp の差
    dqs: (usize, Vec<i8>),
    /// 補間フィルターの辞書と、このフレームでの入れ替え
    bank: Arc<Bank>,
    upd: Vec<(u8, dict::Free)>,
    /// ブロックバッファーの状態 (I / P は後で更新する) と、参照に加えたページ + 1、更新するページ、操作
    store: Option<Arc<Store>>,
    page: u8,
    dst: u8,
    ops: Vec<store::Op>,
    /// 中間フレームを参照に加える
    mid: bool,
}

/// 調べるフィルターの番号: 番号の符号量の小さい順に `n` 個と、新しく入れ替えたもの。
fn filter_list(fz: &Frozen, bank: &Bank, n: usize) -> Vec<u16> {
    if n == 0 {
        return vec![];
    }
    let mut v: Vec<(f32, u8)> = (1..dict::FIXED as u8).chain(bank.live.iter().copied()).map(|i| (filter_bits(fz, i), i)).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut o: Vec<u16> = [TAP4, TAP16].into_iter().chain(v.iter().take(n).map(|v| v.1 as u16)).collect();
    for &i in bank.live.iter().take(n / 2) {
        if !o.contains(&(i as u16)) {
            o.push(i as u16);
        }
    }
    o
}

/// 動画の最上位ブロック (log2)。大きい画像ほど大きくする。
fn sb_size(cfg: &Config, w: usize, h: usize) -> usize {
    if cfg.sb > 0 { cfg.sb.clamp(6, 8) } else if w * h > 640 * 480 { 7 } else { 6 }
}

/// 波状並列の RD 決定。最上位ブロックごとに周囲だけを切り出した小さな画像で探索し、結果を書き戻す。
/// 互いに参照しない複数のフレームをまとめて処理する。
fn decide_waves(tasks: &[Task], cfg: &Config, fast: fast::FastCfg) -> Vec<Decided> {
    const M: usize = 8; // 上と左に持つ余白
    let (w, h) = (tasks[0].org.p[0].w, tasks[0].org.p[0].h);
    let lw = sb_size(cfg, w, h);
    let s = 1 << lw;
    let (bw, bh) = (w.div_ceil(s), h.div_ceil(s));
    let cx: Vec<Option<fast::Ctx>> = tasks
        .iter()
        .map(|t| (!t.refs.is_empty()).then(|| fast::prepare(t.org, &t.small, t.poc, &t.refs, t.qp, chroma_qp(t.qp, cfg), lambda(cfg, t.qp), fast, &t.fz)))
        .collect();
    let flist: Vec<Vec<u16>> = tasks.iter().map(|t| if t.refs.is_empty() { vec![] } else { filter_list(&t.fz, &t.bank, cfg.effort.filt) }).collect();
    let glob: Vec<_> = tasks.iter().map(|_| Mutex::new((Frame::new(w, h), Units::new(w, h), (0..bw * bh).map(|_| None).collect::<Vec<Option<Tree>>>()))).collect();
    fast::waves(tasks.len(), bw, bh, |k, bx, by| {
        let t = &tasks[k];
        let (qp, cqp) = (t.qp, chroma_qp(t.qp, cfg));
        let lam = lambda(cfg, qp);
        let (x, y) = (bx * s, by * s);
        let (x0, y0) = (x.saturating_sub(M), y.saturating_sub(M));
        let (x1, y1) = ((x + 2 * s).min(w), (y + s).min(h));
        let mut pic = Pic::new(x1 - x0, y1 - y0, qp, cqp, t.refs.iter().map(|r| &r.r).collect(), false);
        (pic.ox, pic.oy) = (x0, y0);
        (pic.un.ox, pic.un.oy) = (x0, y0);
        pic.fc.ktx = true;
        pic.fc.tools = cfg.effort.tools > 0;
        link(&mut pic.un, t.poc, &t.refs);
        pic.bank = t.bank.clone();
        pic.color = cfg.color;
        let mut o = Frame::new(x1 - x0, y1 - y0);
        for pl in 0..3 {
            copy_rect(&t.org.p[pl], x0 >> (pl > 0) as usize, y0 >> (pl > 0) as usize, &mut o.p[pl]);
        }
        {
            let g = glob[k].lock().unwrap();
            for pl in 0..3 {
                copy_rect(&g.0.p[pl], x0 >> (pl > 0) as usize, y0 >> (pl > 0) as usize, &mut pic.rec.p[pl]);
            }
            for j in 0..pic.un.h {
                let i = (y0 / 8 + j) * g.1.w + x0 / 8;
                let l = j * pic.un.w;
                let n = pic.un.w;
                pic.un.v[l..l + n].copy_from_slice(&g.1.v[i..i + n]);
            }
        }
        let n = Node { x: x - x0, y: y - y0, lw, lh: lw, bt: 0 };
        // 右隣の最上位ブロックは枠の外と同じ扱いにならないよう、幅は画像全体の端でだけ切る
        let mut sr = Search { pic, org: &o, m: &t.fz, lambda: lam, wc: 1.0, ef: cfg.effort, memo: Default::default(), par: false, me: cx[k].as_ref(), hint: Default::default(), guide: cx[k].as_ref().map_or(vec![], |c| c.guide(x, y, lw)), gs: s / 8, dqs: &t.dqs, flist: &flist[k] };
        let (_, tree) = sr.node(&n, f32::MAX).expect("search always finds a tree");
        let pic = sr.pic;
        let mut g = glob[k].lock().unwrap();
        for pl in 0..3 {
            let c = (pl > 0) as usize;
            let (px, py) = (n.x >> c, n.y >> c);
            let (cw, ch) = ((s >> c).min(pic.rec.p[pl].w - px), pic.rec.p[pl].h - py);
            let d = &mut g.0.p[pl];
            let r = &pic.rec.p[pl];
            for j in 0..ch {
                let k = ((y >> c) + j) * d.w + (x >> c);
                d.v[k..k + cw].copy_from_slice(&r.v[(py + j) * r.w + px..][..cw]);
            }
        }
        for j in n.y / 8..pic.un.h {
            for i in n.x / 8..pic.un.w.min(n.x / 8 + s / 8) {
                let k = (y0 / 8 + j) * g.1.w + x0 / 8 + i;
                g.1.v[k] = pic.un.v[j * pic.un.w + i];
            }
        }
        g.2[by * bw + bx] = Some(tree);
    });
    glob.into_iter()
        .map(|g| {
            let (rec, un, trees) = g.into_inner().unwrap();
            Decided { trees: trees.into_iter().map(|t| t.unwrap()).collect(), rec, un }
        })
        .collect()
}

fn copy_rect(s: &Plane, x: usize, y: usize, d: &mut Plane) {
    for j in 0..d.h {
        let k = (y + j) * s.w + x;
        d.v[j * d.w..(j + 1) * d.w].copy_from_slice(&s.v[k..k + d.w]);
    }
}

/// 16x16 ごとの、1 枚目の参照への動き (次のフレームの動き推定の初期値)。
/// 参照フレームまでの距離と、参照フレームの動き場を結び付ける (動きの予測に使う)。
fn link(un: &mut Units, poc: i32, refs: &[Arc<RefFrame>]) {
    un.warp = true;
    for (d, r) in un.dist.iter_mut().zip(refs) {
        *d = r.gap(poc);
    }
    un.mid = refs.iter().position(|r| r.mid).unwrap_or(0) as u8;
    un.tm = refs.iter().take(2 + (un.mid > 0) as usize).filter(|r| r.mdist != 0).min_by_key(|r| (!r.mid, (poc - r.poc).abs())).map(|r| (r.mvs.clone(), r.mdist));
    un.tw = r_width(refs);
    un.notes = refs.iter().take(2).filter(|r| !r.note.is_empty()).map(|r| r.note.clone()).collect();
    un.nw = un.w.max(refs.first().map_or(0, |r| pad8(r.f.p[0].w) / 8));
}

/// 動き場 (16x16 ごと) の横の数。
fn r_width(refs: &[Arc<RefFrame>]) -> usize {
    refs.first().map_or(0, |r| pad8(r.f.p[0].w) / 8).div_ceil(2)
}

fn motion_field(un: &Units, poc: i32, refs: &[Arc<RefFrame>]) -> Vec<(i16, i16)> {
    let d: Vec<i32> = refs.iter().map(|r| r.gap(poc)).collect();
    (0..un.h.div_ceil(2))
        .flat_map(|y| (0..un.w.div_ceil(2)).map(move |x| (x, y)))
        .map(|(x, y)| {
            let u = &un.v[2 * y * un.w + 2 * x];
            let s = u.src[0];
            if s.mode != crate::predict::MODE_INTER {
                return (0, 0);
            }
            if refs[s.rf as usize].mid {
                let m = refs[s.rf as usize].mvs[y * un.w.div_ceil(2) + x];
                return ((m.0 + s.mv.0).clamp(-4000, 4000), (m.1 + s.mv.1).clamp(-4000, 4000));
            }
            let f = |v: i16| if s.rf == 0 || d[s.rf as usize] == 0 { v } else { (v as i32 * d[0] / d[s.rf as usize]).clamp(-4000, 4000) as i16 };
            (f(s.mv.0), f(s.mv.1))
        })
        .collect()
}

/// 混合の重みを分けるための、フレームの種類。
fn frame_kind(anchor: bool, refd: bool) -> usize {
    if anchor { 0 } else if refd { 1 } else { 2 }
}

/// 色差の qp。差は 4 刻みで送る。
fn chroma_qp(qp: i32, cfg: &Config) -> i32 {
    (qp + cfg.cqp_off.clamp(-512, 508) / 4 * 4).clamp(0, QP_MAX)
}

fn lambda(cfg: &Config, qp: i32) -> f32 {
    let st = crate::residual::step(qp) as f32 / 16.0;
    cfg.lambda * st * st
}

/// 学習用: 構文の記録、総ビット数、フィルター前の復元画像とブロック情報。
pub fn encode_trace(org: &Frame, cfg: &Config, qp: i32, m: Model) -> (Trace, f64, Frame, Units) {
    let mut e = Enc::new(m);
    e.trace = Some(Trace::default());
    let d = decide_full(org, &[], cfg, qp, &mut e);
    let bits = e.stat.iter().sum();
    (e.trace.unwrap(), bits, d.rec, d.un)
}

/// 1 バイト目: 種類 2, 方向 DCT 1, フィルター 2, 参照されるか 1, 表示順の差があるか 1, 動画か 1。続いて直前の I / P からの表示順の差 + 128。
/// qp 11, 色 1, 塗り直し 1, 道具 1, 最上位ブロック 2。色差の qp の差 (4 刻み)。残りは付随情報として PPM で送る。
fn frame_header(t: FrameType, qp: i32, cfg: &Config, filt: u8, refd: bool, dpoc: i32) -> Vec<u8> {
    let mut o = vec![t as u8 | (cfg.dirtx as u8) << 2 | filt << 3 | (refd as u8) << 5];
    if t != FrameType::I || dpoc != 1 {
        o[0] |= 64;
        o.push((dpoc + 128) as u8);
    }
    if t != FrameType::Copy {
        let v = qp as u16 | (cfg.color as u16) << 11 | ((cfg.effort.tools > 0) as u16) << 13;
        o.extend(v.to_le_bytes());
        o.push((cfg.cqp_off.clamp(-512, 508) / 4) as i8 as u8);
    }
    o
}

struct Header {
    ty: FrameType,
    dirtx: bool,
    filt: u8,
    refd: bool,
    /// 最上位ブロックの log2
    sb: usize,
    dpoc: i32,
    qp: i32,
    cqp: i32,
    color: bool,
    repaint: bool,
    tools: bool,
    video: bool,
    /// 静止画の経路に付随情報があるか
    side: bool,
    len: usize,
}

/// 付随情報: 最初のバイトが中身の種類。
#[derive(Default)]
struct Side {
    taps: restore::Taps,
    /// 補間フィルターの入れ替え
    upd: Vec<(u8, dict::Free)>,
    /// PQMF の重み
    gains: Option<pqmf::Gains>,
    /// 参照に加えるバッファーのページ + 1 (0: 使わない) と、更新するページ
    page: u8,
    dst: u8,
    ops: Vec<store::Op>,
    /// 中間フレームを参照に加える
    mid: bool,
    /// 形で選ぶフィルター (`shape`) を掛ける所
    shape: crate::shape::Pick,
}

impl Side {
    /// `b`: PPM で送る項目 (動画ではフレームの頭も含む)
    fn write(&self, mut b: Vec<u8>) -> ppm::Info {
        let (mut o, mut t) = (vec![0], vec![]);
        if self.taps.iter().any(|t| t.is_some()) {
            o[0] |= 1;
            o.extend(restore::write(&self.taps));
        }
        if !self.upd.is_empty() {
            o[0] |= 2;
            o.extend(dict::write(&self.upd));
        }
        if let Some(g) = &self.gains {
            o[0] |= 4;
            pqmf::write(g, &mut t);
        }
        if self.page | self.dst > 0 {
            o[0] |= 8;
            t.extend([self.page, self.dst]);
        }
        if !self.ops.is_empty() {
            o[0] |= 16;
            store::write(&self.ops, &mut t);
        }
        o[0] |= (self.mid as u8) << 5 | (self.shape[0] as u8) << 6 | (self.shape[1] as u8) << 7;
        b.push(o.remove(0));
        b.extend(t);
        ppm::Info { b, blob: o }
    }

    /// `skip`: フレームの頭のバイト数
    fn read(i: &ppm::Info, skip: usize) -> Result<Side, String> {
        let mut s = Side::default();
        let k = *i.b.get(skip).ok_or("truncated side information")?;
        let b = &i.blob;
        let mut p = 0;
        if k & 1 != 0 {
            let (v, n) = restore::read(&b[p..])?;
            (s.taps, p) = (v, p + n);
        }
        if k & 2 != 0 {
            let (v, n) = dict::read(b.get(p..).ok_or("truncated side information")?)?;
            (s.upd, p) = (v, p + n);
        }
        let _ = p;
        const E: &str = "truncated side information";
        let mut p = skip + 1;
        if k & 4 != 0 {
            s.gains = Some(pqmf::read(&i.b, &mut p).ok_or(E)?);
        }
        if k & 8 != 0 {
            (s.page, s.dst) = (*i.b.get(p).ok_or(E)?, *i.b.get(p + 1).ok_or(E)?);
            p += 2;
        }
        if k & 16 != 0 {
            s.ops = store::read(&i.b, &mut p).ok_or(E)?;
        }
        s.mid = k & 32 != 0;
        s.shape = [k & 64 != 0, k & 128 != 0];
        Ok(s)
    }
}

fn parse_header(b: &[u8]) -> Result<Header, String> {
    let g = |i: usize| b.get(i).map(|&v| v as i32).ok_or("truncated data");
    let t = g(0)?;
    let ty = [FrameType::I, FrameType::P, FrameType::B, FrameType::Copy][(t & 3) as usize];
    let mut len = 1;
    let mut dpoc = 1;
    if t & 64 != 0 {
        dpoc = g(1)? - 128;
        len = 2;
    }
    let (mut qp, mut cqp) = (0, 0);
    let mut v = 0;
    if ty != FrameType::Copy {
        v = g(len)? | g(len + 1)? << 8;
        qp = (v & 2047).min(QP_MAX);
        cqp = (qp + g(len + 2)? as u8 as i8 as i32 * 4).clamp(0, QP_MAX);
        len += 3;
    }
    let filt = (t >> 3 & 3) as u8;
    let video = t & 128 != 0;
    let sb = if video { SB_VIDEO + (v >> 14 & 3).min(2) as usize } else { SB };
    Ok(Header { ty, dirtx: t & 4 != 0 && !video, filt, refd: t & 32 != 0, sb, dpoc, qp, cqp, color: v >> 11 & 1 != 0, repaint: v >> 12 & 1 != 0, tools: v >> 13 & 1 != 0, video, side: v >> 14 & 1 != 0 && !video, len })
}

pub struct Coded {
    pub ty: FrameType,
    /// 表示順の番号
    pub poc: usize,
    pub qp: i32,
    pub data: Vec<u8>,
    pub rec: Arc<RefFrame>,
    /// 構文要素ごとのビット数
    pub stat: [f64; CLASSES.len()],
    pub trace: Option<Trace>,
}

type Job = JoinHandle<(Coded, Model)>;
/// GOP 1 つ分のエントロピー符号化
type GopJob = JoinHandle<(Vec<Coded>, Model)>;

/// 解析が済み、エントロピー符号化を待つフレーム。
struct Ready {
    ty: FrameType,
    poc: i32,
    qp: i32,
    head: Vec<u8>,
    rec: Arc<RefFrame>,
    trees: Vec<Tree>,
    fc: FrameCtx,
    refs: Vec<Arc<RefFrame>>,
    side: ppm::Info,
    sb: usize,
    /// このフレームから学習した補間フィルター
    learned: Vec<dict::Free>,
    store: Option<Arc<Store>>,
    /// `Model::kind`
    kind: usize,
}

/// 解析を待つ GOP (最後が I / P)。
struct Gop {
    f: Vec<(i32, Frame)>,
    base: i32,
    /// フレームごとの、32x32 ごとの qp の差。最後の要素は `base` のフレームのもの
    dqs: Vec<(usize, Vec<i8>)>,
    /// 1 つ前の GOP の B と同時に解析した I / P
    anchor: Option<Ready>,
}

/// 符号器。階層 GOP の分だけ入力をためて並べ替えるので、結果は符号化順に遅れて返る。
/// 高速経路では、エントロピー符号化を次のフレームの解析と並行に行う。
pub struct Encoder {
    pub cfg: Config,
    w: usize,
    h: usize,
    dpb: Dpb,
    n: usize,
    /// 直前の I / P の表示順
    last: i32,
    pend: Vec<(i32, Frame)>,
    model: Option<Model>,
    /// 1 つ前に終わったフレームの後のモデル (RD 評価用)
    frozen: Option<Arc<Frozen>>,
    job: Option<Job>,
    /// 以下は `cfg.rd` の経路だけが使う
    gop: Option<Gop>,
    /// 直前の I / P の縮小した原画
    prev: Option<(Plane, Plane)>,
    gjob: Option<GopJob>,
    out: Vec<Coded>,
    /// 学習用に構文を記録する
    pub record: bool,
    /// 補間フィルターの辞書、次の P で送るフィルター、次に入れ替える番号
    bank: Arc<Bank>,
    learned: Vec<dict::Free>,
    slot: u8,
    /// 場面の切り替わりで I フレームにする番号
    cuts: Vec<i32>,
    /// 直前の入力の縮小画像と、今の GOP で積もった動きの誤差
    prev_small: Option<Plane>,
    moved: f32,
    /// ためているフレームの中で場面が切り替わったか
    cut: bool,
    /// ブロックバッファーと、今の場面のページ
    store: Option<Arc<Store>>,
    page: u8,
}

/// 事前学習だけの固定モデル (高速経路の符号量の見積もり)。
fn frozen() -> &'static Frozen {
    static F: OnceLock<Frozen> = OnceLock::new();
    F.get_or_init(|| Frozen::new(&Model::pretrained()))
}

impl Encoder {
    pub fn new(w: usize, h: usize, cfg: Config) -> Self {
        // 最速の経路は、色差の刻みをブロックごとに変えない
        let cfg = Config { color: cfg.color && (cfg.fast.is_none() || cfg.rd), ..cfg };
        Encoder { w, h, dpb: Dpb::new(cfg.refs), cuts: vec![], prev_small: None, moved: 0.0, cut: false, store: None, page: 0, cfg, n: 0, last: -1, pend: vec![], model: None, frozen: None, job: None, gop: None, prev: None, bank: Bank::fixed(), learned: vec![], slot: dict::FIXED as u8, gjob: None, out: vec![], record: false }
    }

    fn finish_job(&mut self) {
        if let Some(j) = self.job.take() {
            let _t = section("wait entropy");
            let (c, m) = j.join().expect("entropy coder failed");
            self.model = Some(m);
            self.out.push(c);
        }
    }

    /// 次のフレームを入れる。符号化の終わったフレームを符号化順に返す。
    pub fn push(&mut self, f: &Frame) -> Vec<Coded> {
        let poc = self.n as i32;
        self.n += 1;
        let f = f.resized(pad8(self.w), pad8(self.h));
        let max = self.cfg.gop.clamp(1, 64);
        let mut full = self.pend.len() + 1 >= max;
        if (self.cfg.scenecut || self.cfg.gop_auto) && self.w.min(self.h) >= 64 {
            let s = fast::small(&f.p[0]);
            if let Some(p) = &self.prev_small {
                let (inter, intra) = fast::activity(&s, p);
                if self.cfg.scenecut && inter > 0.6 * intra && inter > 24.0 {
                    self.cut = true;
                } else {
                    self.moved += inter / (intra + 4.0);
                }
            }
            if self.cfg.gop_auto {
                // 予測の外れが積もっていなければ 16 枚より長くする
                let n = self.pend.len() + 1;
                full |= n >= 16 && n % 8 == 0 && self.moved > 1.6;
            }
            self.prev_small = Some(s);
        }
        self.pend.push((poc, f));
        if self.is_intra(poc) || full {
            // 切り替わりを含む GOP は区切らず (間の B は両側の場面を参照できる)、次の I / P でバッファーのページを替える
            if std::mem::take(&mut self.cut) {
                self.cuts.push(poc);
            }
            self.code_gop();
            self.moved = 0.0;
        }
        std::mem::take(&mut self.out)
    }

    /// 残りをすべて符号化する。
    pub fn flush(&mut self) -> Vec<Coded> {
        self.code_gop();
        if let Some(g) = self.gop.take() {
            self.code_ahead(g, None);
        }
        self.finish_gop();
        self.finish_job();
        std::mem::take(&mut self.out)
    }

    fn is_intra(&self, poc: i32) -> bool {
        poc == 0 || (self.cfg.keyint > 0 && poc as usize % self.cfg.keyint == 0)
    }

    /// ためたフレームを、最後の 1 枚 (I / P) → 間を 2 分する B の順に符号化する。
    fn code_gop(&mut self) {
        let v = std::mem::take(&mut self.pend);
        let Some((poc, f)) = v.last() else { return };
        let base = self.last;
        if self.cfg.rd && self.cfg.fast.is_some() {
            self.last = *poc;
            let mut p: Vec<(Plane, Plane)> = vec![(Plane::default(), Plane::default()); v.len()];
            fast::par_chunks(&mut p, 1, |i, p| p[0] = (fast::half_size(&v[i].1.p[0]), fast::small(&v[i].1.p[0])));
            let last = p.last().unwrap().clone();
            let mut dqs = vec![];
            if let (Some(b), true) = (self.prev.take(), self.cfg.aq > 0.0) {
                let _t = section("importance");
                p.insert(0, b);
                dqs = fast::importance(&p, self.cfg.aq);
                dqs.rotate_left(1);
            }
            self.prev = Some(last);
            let mut next = Gop { f: v, base, anchor: None, dqs };
            if let Some(g) = self.gop.take() {
                self.code_ahead(g, Some(&mut next));
            }
            self.gop = Some(next);
            return;
        }
        self.picture(f, *poc, base, 0, true);
        self.last = *poc;
        self.code_b(&v[..v.len() - 1], 1);
    }

    /// 前の GOP のエントロピー符号化を待ち、その後の確率モデルを以後の解析の符号量の見積もりに使う。
    fn finish_gop(&mut self) {
        if let Some(j) = self.gjob.take() {
            let _t = section("wait entropy");
            let (c, m) = j.join().expect("entropy coder failed");
            self.frozen = Some(Arc::new(Frozen::new(&m)));
            self.model = Some(m);
            self.out.extend(c);
        }
    }

    /// GOP 1 つを解析する。同じ深さの B は互いに参照しないので同時に、次の GOP の I / P は最も深い B と同時に進める。
    fn code_ahead(&mut self, mut g: Gop, next: Option<&mut Gop>) {
        let nb = g.f.len() - 1;
        let mut next = next;
        let ahead_f = next.as_mut().map_or(vec![], |n| std::mem::take(&mut n.f));
        let pool: Vec<&(i32, Frame)> = g.f.iter().chain(&ahead_f).collect();
        let of = |g: &Gop, i: usize| g.dqs.get(i).cloned().unwrap_or_default();
        let anchor = g.anchor.take().unwrap_or_else(|| {
            // 先頭の I フレームは、次の GOP からの参照で決める
            let d = if g.dqs.is_empty() { next.as_ref().and_then(|n| n.dqs.last().cloned()).unwrap_or_default() } else { of(&g, nb) };
            self.analyze_set(&[(&g.f[nb], g.base, 0, true)], &pool, &[d]).pop().unwrap()
        });
        self.dpb.push(anchor.rec.clone(), true);
        let intra = anchor.ty == FrameType::I;
        // 符号化順の (番号, 深さ, 参照されるか)
        fn order(a: usize, b: usize, depth: usize, o: &mut Vec<(usize, usize, bool)>) {
            if a < b {
                let m = a + (b - a) / 2;
                o.push((m, depth, b - a > 1));
                order(a, m, depth + 1, o);
                order(m + 1, b, depth + 1, o);
            }
        }
        let mut ord = vec![];
        order(0, nb, 1, &mut ord);
        let deep = ord.iter().map(|o| o.1).max().unwrap_or(0);
        let mut ready: Vec<Option<Ready>> = (0..nb).map(|_| None).collect();
        let base = g.f[nb].0;
        for d in 1..=deep {
            let id: Vec<&(usize, usize, bool)> = ord.iter().filter(|o| o.1 == d).collect();
            let mut set: Vec<(&(i32, Frame), i32, usize, bool)> = id.iter().map(|o| (&g.f[o.0], base, d, o.2)).collect();
            let mut dq: Vec<(usize, Vec<i8>)> = id.iter().map(|o| of(&g, o.0)).collect();
            let ahead = d == deep && next.is_some();
            if let (true, Some(n)) = (ahead, &next) {
                set.push((ahead_f.last().unwrap(), n.base, 0, true));
                dq.push(of(n, ahead_f.len() - 1));
            }
            let mut r = self.analyze_set(&set, &pool, &dq);
            if ahead {
                next.as_mut().unwrap().anchor = r.pop();
            }
            for (o, r) in id.into_iter().zip(r) {
                if o.2 {
                    self.dpb.push(r.rec.clone(), false);
                }
                ready[o.0] = Some(r);
            }
        }
        if let Some(n) = next {
            n.f = ahead_f;
        }
        self.finish_gop();
        let mut list = vec![anchor];
        list.extend(ord.iter().map(|o| ready[o.0].take().unwrap()));
        let (mut model, record) = (self.model.take(), self.record);
        self.gjob = Some(std::thread::spawn(move || {
            let _t = section("entropy (thread)");
            let mut out = vec![];
            for mut r in list {
                if r.ty == FrameType::Copy {
                    let mut data = vec![];
                    put_uv(&mut data, r.head.len());
                    data.extend(r.head);
                    out.push(Coded { ty: r.ty, poc: r.poc as usize, qp: r.qp, data, rec: r.rec, stat: [0.0; CLASSES.len()], trace: None });
                    continue;
                }
                let start = if r.ty == FrameType::I { None } else { model.take() };
                let mut e = Enc::new(start.unwrap_or_else(Model::pretrained_video));
                e.trace = record.then(Trace::default);
                e.m.kind = r.kind;
                ppm::put_info(&mut e, &r.side);
                let (w, h) = (r.rec.f.p[0].w, r.rec.f.p[0].h);
                let mut un = Units::new(w, h);
                if r.fc.ktx {
                    link(&mut un, r.poc, &r.refs);
                }
                let mut dq = 0;
                for (n, t) in sbs(w, h, r.sb).zip(&mut r.trees) {
                    write_tree(&mut e, &mut un, &r.fc, &mut dq, &n, t);
                }
                let (stat, trace) = (e.stat, e.trace.take());
                let (b, m) = e.finish_with_model();
                model = Some(m);
                let mut data = vec![];
                put_uv(&mut data, r.head.len() + b.len());
                data.extend(r.head);
                data.extend(b);
                out.push(Coded { ty: r.ty, poc: r.poc as usize, qp: r.qp, data, rec: r.rec, stat, trace });
            }
            (out, model.unwrap_or_else(Model::pretrained_video))
        }));
        if intra {
            // 最初の見積もりを早く実際の統計に合わせる
            self.finish_gop();
        }
    }

    /// 互いに参照しないフレームをまとめて解析し、復元する。入力は (画像, 直前の I / P, 深さ, 参照されるか)。
    fn analyze_set(&mut self, set: &[(&(i32, Frame), i32, usize, bool)], pool: &[&(i32, Frame)], dqs: &[(usize, Vec<i8>)]) -> Vec<Ready> {
        let cfg = &self.cfg;
        let mut copies: Vec<Option<Ready>> = vec![];
        let mut tasks = vec![];
        // 参照の元になる浅い階層のフレームだけ、前後の原画で雑音を減らしてから符号化する
        let clean: Vec<Option<Frame>> = set
            .iter()
            .map(|&(f, _, depth, refd)| {
                // (強さ, 前後の枚数)。長く参照される I / P ほど強く、多くのフレームで
                let (k, far) = [if self.is_intra(f.0) { (1.3, 8) } else { (1.5, 5) }, (1.0, 4), (0.6, 4), (0.0, 0)][depth.min(3)];
                if !cfg.denoise || !refd || k == 0.0 {
                    return None;
                }
                let mut near: Vec<&(i32, Frame)> = pool.iter().copied().filter(|p| p.0 != f.0 && (p.0 - f.0).abs() <= far).collect();
                near.sort_by_key(|p| (p.0 - f.0).abs());
                if near.is_empty() {
                    return None;
                }
                let _t = section("temporal filter");
                let intra = depth == 0 && self.is_intra(f.0);
                let off = if intra { cfg.qp_off[0] } else if depth > 0 { cfg.qp_off[depth.min(5)] } else { 0 };
                Some(fast::denoise(&f.1, f.0, &near, (cfg.qp + off).clamp(0, QP_MAX), k, cfg.fast.unwrap(), frozen()))
            })
            .collect();
        for ((&(f, base, depth, refd), cl), dq) in set.iter().zip(&clean).zip(dqs) {
            let (poc, org) = (f.0, &f.1);
            let intra = depth == 0 && self.is_intra(poc);
            let cut = depth == 0 && self.cuts.contains(&poc);
            let mut ops = vec![];
            let sm = fast::small(&org.p[0]);
            if cfg.buffer && self.store.is_none() {
                self.store = Some(Arc::new(Store::new(org.p[0].w, org.p[0].h)));
            }
            if intra {
                // 決まった間隔の I フレームでは、途中から再生できるようにバッファーも空にする
                self.store = cfg.buffer.then(|| Arc::new(Store::new(org.p[0].w, org.p[0].h)));
                self.page = 0;
            }
            if let (Some(s), true) = (&self.store, cut && !intra) {
                // 前に出た場面に戻ったなら、そのページを参照する。そうでなければ次のページへ移る
                let hit = (0..s.len() as u8).filter_map(|k| Some((k, buffer_error(&sm, &s.reference(k as usize, true)?.small)))).min_by(|a, b| a.1.total_cmp(&b.1));
                match hit {
                    Some((k, e)) if e < 0.5 => {
                        self.page = k;
                    }
                    _ => {
                        self.page = (0..s.len() as u8).find(|&k| s.page(k as usize).is_none()).unwrap_or((self.page + 1) % s.len() as u8);
                        if s.page(self.page as usize).is_some() {
                            ops.push(s.clear(self.page as usize));
                        }
                    }
                }
            }
            let mut refs = if intra { vec![] } else { self.dpb.refs(poc, true) };
            let mut page = 0;
            if let (Some(s), false) = (&self.store, intra) {
                if let Some(b) = s.reference(self.page as usize, true).filter(|b| cut || buffer_helps(&sm, &b.small, &refs)) {
                    refs.push(b);
                    page = self.page + 1;
                }
            }
            if !intra && page == 0 && is_copy(org, &refs[0].f, cfg.qp) {
                let head = frame_header(FrameType::Copy, 0, &Config { dirtx: false, ..cfg.clone() }, 0, refd, poc - base);
                let s = &refs[0];
                let rec = Arc::new(RefFrame { poc, f: s.f.clone(), r: s.r.clone(), small: s.small.clone(), half: s.half.clone(), mvs: Default::default(), note: Default::default(), mdist: 0, buf: false, mid: false });
                copies.push(Some(Ready { ty: FrameType::Copy, poc, qp: cfg.qp, head, rec, trees: vec![], fc: FrameCtx { nref: 0, dirtx: false, ktx: false, tools: false }, refs: vec![], side: Default::default(), sb: SB_VIDEO, learned: vec![], store: None, kind: 0 }));
                continue;
            }
            let mid = cfg.middle && has_middle(&refs, poc);
            if mid {
                let _t = section("middle frame");
                add_middle(&mut refs, poc, true);
            }
            let ty = if intra { FrameType::I } else if depth > 0 { FrameType::B } else { FrameType::P };
            let off = if intra { cfg.qp_off[0] } else if depth > 0 { cfg.qp_off[depth.min(5)] } else { 0 };
            let fz = self.frozen.clone().filter(|_| !intra).unwrap_or_else(|| Arc::new(Frozen::new(&Model::pretrained_video())));
            let fz = Arc::new(fz.with_kind(frame_kind(depth == 0, refd)));
            let org = cl.as_ref().unwrap_or(org);
            // 辞書: I フレームで初めに戻し、P フレームで直前の P から学習した分を入れ替える
            let mut upd = vec![];
            if intra {
                self.bank = Bank::fixed();
                self.learned.clear();
            } else if depth == 0 {
                for f in self.learned.drain(..) {
                    upd.push((self.slot, f));
                    self.slot = if self.slot == 255 { dict::FIXED as u8 } else { self.slot + 1 };
                }
                self.bank = self.bank.updated(&upd);
            }
            let sm = if cl.is_some() { fast::small(&org.p[0]) } else { sm };
            let store = self.store.clone();
            tasks.push(Task { mid, bank: self.bank.clone(), upd, store, page, dst: if depth > 0 { 0 } else { self.page }, ops, org, small: sm, poc, base, refd, ty, qp: (cfg.qp + off).clamp(0, QP_MAX), refs, fz, dqs: dq.clone() });
            copies.push(None);
        }
        let mut done = vec![];
        if !tasks.is_empty() {
            let t = section("RD analysis");
            let d = decide_waves(&tasks, cfg, cfg.fast.unwrap());
            drop(t);
            let _t = section("filter + reference");
            done = std::thread::scope(|s| {
                let v: Vec<_> = tasks.into_iter().zip(d).map(|(t, d)| s.spawn(move || finish_frame(t, d, cfg))).collect();
                v.into_iter().map(|t| t.join().unwrap()).collect()
            });
        }
        let mut done = done.into_iter();
        let mut o: Vec<Ready> = copies.into_iter().map(|c| c.unwrap_or_else(|| done.next().unwrap())).collect();
        if let Some(s) = o.iter_mut().find_map(|r| r.store.take()) {
            self.store = Some(s);
        }
        if let Some(r) = o.iter_mut().find(|r| !r.learned.is_empty()) {
            self.learned = std::mem::take(&mut r.learned);
        }
        o
    }

    fn code_b(&mut self, v: &[(i32, Frame)], depth: usize) {
        if v.is_empty() {
            return;
        }
        let m = v.len() / 2;
        self.picture(&v[m].1, v[m].0, self.last, depth, v.len() > 1);
        self.code_b(&v[..m], depth + 1);
        self.code_b(&v[m + 1..], depth + 1);
    }

    /// 1 枚を符号化する。`refd`: 他のフレームから参照される。
    fn picture(&mut self, org: &Frame, poc: i32, base: i32, depth: usize, refd: bool) {
        let intra = depth == 0 && self.is_intra(poc);
        let refs = if intra { vec![] } else { self.dpb.refs(poc, false) };
        let dpoc = poc - base;
        let copy = !intra && {
            let _t = section("copy test");
            is_copy(org, &refs[0].f, self.cfg.qp)
        };
        if copy {
            let mut data = vec![];
            let h = frame_header(FrameType::Copy, 0, &Config { dirtx: false, ..self.cfg.clone() }, 0, refd, dpoc);
            put_uv(&mut data, h.len());
            data.extend(h);
            let s = &refs[0];
            let rec = Arc::new(RefFrame { poc, f: s.f.clone(), r: s.r.clone(), small: s.small.clone(), half: s.half.clone(), mvs: Default::default(), note: Default::default(), mdist: 0, buf: false, mid: false });
            if refd {
                self.dpb.push(rec.clone(), depth == 0);
            }
            let c = Coded { ty: FrameType::Copy, poc: poc as usize, qp: self.cfg.qp, data, rec, stat: [0.0; CLASSES.len()], trace: None };
            self.finish_job();
            let m = self.model.take().unwrap();
            self.job = Some(std::thread::spawn(move || (c, m)));
            return;
        }
        let ty = if intra { FrameType::I } else if depth > 0 { FrameType::B } else { FrameType::P };
        let off = if intra { self.cfg.qp_off[0] } else if depth > 0 { self.cfg.qp_off[depth.min(5)] } else { 0 };
        let qp = (self.cfg.qp + off).clamp(0, QP_MAX);
        let cqp = chroma_qp(qp, &self.cfg);
        let cfg = self.cfg.clone();
        let (fc, d, enc);
        let small = {
            let _t = section("downscale");
            fast::small(&org.p[0])
        };
        let (mut mvs, mut mdist) = (Arc::default(), 0);
        if let Some(fast) = cfg.fast {
            let lam = lambda(&cfg, qp);
            let mut pic = Pic::new(org.p[0].w, org.p[0].h, qp, cqp, refs.iter().map(|r| &r.r).collect(), false);
            let mut trees;
            if intra {
                let mut s = Search { pic, org, m: frozen(), lambda: lam, wc: 1.0, ef: cfg.effort, memo: Default::default(), me: None, hint: Default::default(), guide: vec![], gs: 1, dqs: &NO_DQ, flist: &[], par: false };
                trees = vec![];
                let _t = section("I frame");
                for n in sbs(org.p[0].w, org.p[0].h, SB) {
                    trees.push(s.node(&n, f32::MAX).unwrap().1);
                    s.memo.clear();
                }
                pic = s.pic;
            } else {
                let _t = section("analyze");
                let a = fast::analyze(&fast::prepare(org, &small, poc, &refs, qp, cqp, lam, fast, frozen()));
                mvs = Arc::new(a.mvs);
                mdist = poc - refs[0].poc;
                drop(_t);
                let _t = section("intra in P/B");
                pic.rec = a.rec;
                trees = a.trees;
                let mut s = Search { pic, org, m: frozen(), lambda: lam, wc: 1.0, ef: cfg.effort, memo: Default::default(), me: None, hint: Default::default(), guide: vec![], gs: 1, dqs: &NO_DQ, flist: &[], par: false };
                for (n, t) in sbs(org.p[0].w, org.p[0].h, SB).zip(&mut trees) {
                    s.finish_intra(&n, t);
                }
                pic = s.pic;
            }
            fc = FrameCtx { nref: if intra { 0 } else { refs.len() }, dirtx: false, ktx: false, tools: false };
            d = Decided { trees, rec: pic.rec, un: pic.un };
            self.finish_job();
            enc = None;
        } else {
            self.finish_job();
            let m = if intra { None } else { self.model.take() };
            let mut e = Enc::new(m.unwrap_or_else(Model::pretrained));
            e.trace = self.record.then(Trace::default);
            d = decide_full(org, &refs, &cfg, qp, &mut e);
            fc = FrameCtx { nref: refs.len() * (!intra) as usize, dirtx: cfg.dirtx, ktx: false, tools: cfg.effort.tools > 0 };
            enc = Some(e);
        }
        let t = section("filter");
        let (mut rec, filt, taps, _) = filtered(d.rec, &d.un, org, qp, cqp, &cfg, None);
        let paint = repainted(&mut rec, org, qp, cqp, &cfg);
        drop(t);
        let t = section("reference");
        let mut head = frame_header(ty, qp, &Config { dirtx: fc.dirtx, ..cfg.clone() }, filt, refd, dpoc);
        let k = head.len() - 2; // qp の上位バイト
        head[k] |= (paint as u8) << 4;
        // 付随情報があるときだけ送る
        let side = taps.iter().any(|t| t.is_some()).then(|| Side { taps, ..Side::default() }.write(vec![]));
        head[k] |= (side.is_some() as u8) << 6;
        let r = if refd { RefPic::new(&rec) } else { RefPic::empty() };
        let note = Arc::default();
        let rec = Arc::new(RefFrame { poc, f: rec, half: if refd && cfg.fast.is_some() { predict::half_planes(&r.p[0]) } else { Default::default() }, r, small, mvs, note, mdist, buf: false, mid: false });
        if refd {
            self.dpb.push(rec.clone(), depth == 0);
        }
        drop(t);
        // エントロピー符号化は別スレッドで行い、その間に次のフレームの解析へ進む
        let start = if intra { None } else { self.model.take() };
        let record = self.record;
        let mut trees = d.trees;
        let (w, h) = (org.p[0].w, org.p[0].h);
        self.job = Some(std::thread::spawn(move || {
            let _t = section("entropy (thread)");
            let e = enc.unwrap_or_else(|| {
                let mut e = Enc::new(start.unwrap_or_else(Model::pretrained));
                e.trace = record.then(Trace::default);
                let mut un = Units::new(w, h);
                for (n, t) in sbs(w, h, SB).zip(&mut trees) {
                    write_tree(&mut e, &mut un, &fc, &mut 0, &n, t);
                }
                e
            });
            let stat = e.stat;
            let mut e = e;
            if let Some(s) = &side {
                e.prepend(s);
            }
            let trace = e.trace.take();
            let (b, m) = e.finish_with_model();
            let mut data = vec![];
            put_uv(&mut data, head.len() + b.len());
            data.extend(head);
            data.extend(b);
            (Coded { ty, poc: poc as usize, qp, data, rec, stat, trace }, m)
        }));
    }
}

/// 解析の済んだフレームにフィルターを掛け、参照用の画像を作る。
fn finish_frame(t: Task, d: Decided, cfg: &Config) -> Ready {
    let cqp = chroma_qp(t.qp, cfg);
    let (mut rec, filt, taps, shape) = filtered(d.rec, &d.un, t.org, t.qp, cqp, cfg, cfg.shape.then_some(t.ty == FrameType::B));
    let st = crate::residual::step(t.qp);
    // 後の GOP まで参照される I / P では、そのフレームに合わせた補正が後の予測の邪魔になるので B だけに使う
    let gains = if cfg.pqmf && t.ty == FrameType::B { pqmf::fit(&mut rec.p[0], &t.org.p[0], t.refs.first().map(|r| &r.f.p[0]), st, lambda(cfg, t.qp)) } else { None };
    let paint = repainted(&mut rec, t.org, t.qp, cqp, cfg);
    let anchor = t.ty != FrameType::B;
    let store = t.store.filter(|_| anchor).map(|s| Arc::new(s.update(&rec, t.refs.first().map(|r| &r.f), t.dst as usize, st, &t.ops)));
    let nref = t.refs.len();
    let (mvs, mdist) = if nref > 0 { (Arc::new(motion_field(&d.un, t.poc, &t.refs)), t.poc - t.refs[0].poc) } else { (Arc::default(), 0) };
    let note = Arc::new(d.un.note());
    let mut head = frame_header(t.ty, t.qp, &Config { dirtx: false, ..cfg.clone() }, filt, t.refd, t.poc - t.base);
    head[0] |= 1 << 7;
    let sb = sb_size(cfg, d.un.w * 8, d.un.h * 8);
    let k = head.len() - 2; // qp の上位バイト
    head[k] |= (paint as u8) << 4 | ((sb - SB_VIDEO) as u8) << 6;
    // 動画では 1 バイト目だけを直接置き、残りは PPM で送る。表示順の差は必ず入れる
    if head[0] & 64 == 0 {
        head[0] |= 64;
        head.insert(1, 129);
    }
    let mut b = vec![head[1], head[0]];
    b.extend(&head[2..]);
    head.truncate(1);
    head[0] &= 128 | 3;
    let side = Side { taps, upd: t.upd, gains, page: t.page, dst: t.dst, ops: t.ops, mid: t.mid, shape }.write(b);
    let mut learned = vec![];
    if t.ty == FrameType::P && cfg.effort.filt > 0 {
        let y: Vec<&predict::RefPlane> = t.refs.iter().map(|r| &r.r.p[0]).collect();
        learned = dict::learn(&t.org.p[0], &d.un, &y, &t.bank, crate::residual::step(t.qp) as f32 / 16.0);
    }
    let r = if t.refd { RefPic::new(&rec) } else { RefPic::empty() };
    let half = if t.refd { predict::half_planes(&r.p[0]) } else { Default::default() };
    Ready { ty: t.ty, poc: t.poc, qp: t.qp, head, rec: Arc::new(RefFrame { poc: t.poc, f: rec, r, half, small: t.small, mvs, note, mdist, buf: false, mid: false }), trees: d.trees, fc: FrameCtx { nref, dirtx: false, ktx: true, tools: cfg.effort.tools > 0 }, refs: t.refs, side, sb, learned, store, kind: frame_kind(t.ty != FrameType::B, t.refd) }
}

/// 縮小画像での、バッファーのページとの差 (画像のばらつきに対する比)。
fn buffer_error(a: &Plane, b: &Plane) -> f32 {
    let avg = a.v.iter().map(|&v| v as i64).sum::<i64>() / a.v.len() as i64;
    let s: i64 = a.v.iter().zip(&b.v).map(|(a, b)| (a - b).abs() as i64).sum();
    let v: i64 = a.v.iter().map(|&a| (a as i64 - avg).abs()).sum();
    s as f32 / (v + a.v.len() as i64) as f32
}

/// 同じ位置のバッファーの方が、どの参照フレームよりはっきり近いブロックが十分にあるか。
fn buffer_helps(a: &Plane, b: &Plane, refs: &[Arc<RefFrame>]) -> bool {
    let (bw, bh) = (a.w / 8, a.h / 8);
    let err = |p: &Plane, x: usize, y: usize| -> i32 { (0..8).map(|j| a.v[(y * 8 + j) * a.w + x * 8..][..8].iter().zip(&p.v[(y * 8 + j) * p.w + x * 8..][..8]).map(|(a, b)| (a - b).abs() as i32).sum::<i32>()).sum() };
    let mut n = 0;
    for y in 0..bh {
        for x in 0..bw {
            let e = refs.iter().filter(|r| !r.small.v.is_empty()).map(|r| err(&r.small, x, y)).min().unwrap_or(0);
            // 1 画素あたり 12 (10 ビット) 以上の差があり、バッファーで半分以下になる所
            n += (e > 64 * 12 && err(b, x, y) * 2 < e) as usize;
        }
    }
    n * 200 > bw * bh
}

/// 平らな所の塗り直し。誤差が目立って増えるフレームでは使わない。
fn repainted(rec: &mut Frame, org: &Frame, qp: i32, cqp: i32, cfg: &Config) -> bool {
    if !cfg.repaint || qp < 384 {
        return false;
    }
    let mut f = rec.clone();
    repaint::apply(&mut f, qp, cqp);
    // 人の目に付く平らな所の色を重く見て、色差を 4 倍で数える
    let sse = |a: &Frame| -> i64 { (0..3).map(|p| [1, 4, 4][p] * a.p[p].v.iter().zip(&org.p[p].v).map(|(&x, &y)| (x as i64 - y as i64).pow(2)).sum::<i64>()).sum() };
    if sse(&f) * 100 <= sse(rec) * 101 {
        *rec = f;
        return true;
    }
    false
}

/// ループフィルターを掛ける。戻り値は (画像, 種類, 線形フィルターの係数)。種類は 0 なし, 1 学習済み, 2 デブロック, 3 デブロックと線形フィルター。
fn filtered(rec: Frame, un: &Units, org: &Frame, qp: i32, cqp: i32, cfg: &Config, shape: Option<bool>) -> (Frame, u8, restore::Taps, crate::shape::Pick) {
    let sse = |a: &Frame| -> i64 { (0..3).map(|p| a.p[p].v.iter().zip(&org.p[p].v).map(|(&x, &y)| (x as i64 - y as i64).pow(2)).sum::<i64>()).sum() };
    match cfg.filter {
        1 => {
            if let Some(f) = crate::filter::apply(&rec, un, qp) {
                if sse(&f) < sse(&rec) {
                    return (f, 1, [None; 3], [false; 2]);
                }
            }
            (rec, 0, [None; 3], [false; 2])
        }
        0 => (rec, 0, [None; 3], [false; 2]),
        k => {
            let mut f = rec;
            fast::deblock(&mut f, un, qp, cqp);
            let on = shape.map_or([false; 2], |b| crate::shape::fit(&mut f.p[0], &org.p[0], un, crate::residual::step(qp), b));
            if k == 3 {
                let l = lambda(cfg, qp);
                let t = restore::fit(&f, org, [l; 3]);
                if t.iter().any(|t| t.is_some()) {
                    restore::apply(&mut f, &t);
                    return (f, 3, t, on);
                }
            }
            (f, 2, [None; 3], on)
        }
    }
}

/// 前の復元画像との差が量子化誤差の範囲に収まるブロックだけなら COPY。
fn is_copy(org: &Frame, r: &Frame, qp: i32) -> bool {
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

#[derive(Clone, Debug)]
pub struct FrameInfo {
    /// 入れ替えた補間フィルターの数
    pub filters: usize,
    /// 最上位ブロックの 1 辺
    pub sb: usize,
    pub ty: FrameType,
    pub poc: i32,
    pub qp: i32,
    pub filter: u8,
    pub refd: bool,
    pub bytes: usize,
}

pub struct Decoder<'a> {
    d: &'a [u8],
    p: usize,
    pub w: usize,
    pub h: usize,
    pub fps: (u32, u32),
    dpb: Dpb,
    model: Option<Model>,
    last: i32,
    /// 表示待ちのフレーム
    wait: BTreeMap<i32, Arc<RefFrame>>,
    shown: i32,
    bank: Arc<Bank>,
    store: Option<Arc<Store>>,
    buffered: bool,
    /// 復号したフレームの記録 (符号化順)
    pub log: Vec<FrameInfo>,
}

impl<'a> Decoder<'a> {
    pub fn new(d: &'a [u8]) -> Result<Self, String> {
        if !d.starts_with(MAGIC) {
            return Err(if [b"FV2", b"FV3", b"FV4"].iter().any(|m| d.starts_with(*m)) { "made by an older FVC2 version, please use that version to decode it" } else { "not an FVC2 file" }.into());
        }
        let mut p = MAGIC.len();
        let (w, h) = (get_uv(d, &mut p)?, get_uv(d, &mut p)?);
        let fps = (get_uv(d, &mut p)? as u32, get_uv(d, &mut p)? as u32);
        let refs = if fps.0 == 0 { 1 } else { get_uv(d, &mut p)? };
        if w == 0 || h == 0 || w > 65535 || h > 65535 || w * h > 1 << 28 {
            return Err("invalid picture size".into());
        }
        Ok(Decoder { d, p, w, h, fps, dpb: Dpb::new(refs & 15), model: None, last: -1, wait: BTreeMap::new(), shown: -1, bank: Bank::fixed(), store: None, buffered: refs & 16 != 0, log: vec![] })
    }

    fn unit(&self, p: &mut usize) -> Result<&'a [u8], String> {
        let n = get_uv(self.d, p)?;
        let b = self.d.get(*p..*p + n).ok_or("truncated data")?;
        *p += n;
        Ok(b)
    }

    /// すべてのフレームを復号して一覧を作る (符号化順)。
    pub fn frames(&self) -> Result<Vec<FrameInfo>, String> {
        let mut d = Decoder::new(self.d)?;
        while d.next()?.is_some() {}
        Ok(d.log)
    }

    /// 表示順に次のフレームを返す。None: 終わり。
    pub fn next(&mut self) -> Result<Option<Frame>, String> {
        loop {
            let end = self.p >= self.d.len();
            // 次の表示順のフレームが揃ったか、もう読むものがなければ出す
            if let Some((&k, _)) = self.wait.first_key_value() {
                if end || k == self.shown + 1 {
                    self.shown = k;
                    let r = self.wait.remove(&k).unwrap();
                    return Ok(Some(r.f.resized(self.w, self.h)));
                }
            }
            if end {
                return Ok(None);
            }
            self.decode()?;
            if self.wait.len() > 80 {
                return Err("corrupt display order".into());
            }
        }
    }

    fn decode(&mut self) -> Result<(), String> {
        let mut p = self.p;
        let b = self.unit(&mut p)?;
        self.p = p;
        let mut start = 1;
        let mut info = None;
        // 動画: フレームの頭も rANS の列の中にある
        let ty = b.first().ok_or("truncated data")? & 3;
        let hd = if b[0] & 128 != 0 && ty != FrameType::Copy as u8 {
            let m = if ty == FrameType::I as u8 { None } else { self.model.take() };
            let mut s = Dec::new(m.unwrap_or_else(Model::pretrained_video), &b[1..]);
            let i = ppm::get_info(&mut s)?;
            if i.b.len() < 5 {
                return Err("corrupt frame header".into());
            }
            let hd = parse_header(&[&[i.b[1], i.b[0]], &i.b[2..5]].concat())?;
            if hd.ty as u8 != ty || !hd.video {
                return Err("corrupt frame header".into());
            }
            s.m.kind = frame_kind(hd.ty != FrameType::B, hd.refd);
            info = Some((s, i));
            hd
        } else {
            let hd = parse_header(b)?;
            start = hd.len;
            hd
        };
        // 正の差は I / P (直前の I / P から)、負の差は B
        let anchor = hd.dpoc > 0;
        let poc = self.last + hd.dpoc;
        let intra = hd.ty == FrameType::I;
        if poc < 0 || (hd.ty == FrameType::B && anchor) {
            return Err("corrupt display order".into());
        }
        let mut refs = if intra { vec![] } else { self.dpb.refs(poc, hd.video) };
        if refs.is_empty() && !intra {
            return Err("missing reference frame".into());
        }
        let mut filters = 0;
        let rf = if hd.ty == FrameType::Copy {
            RefFrame { poc, f: refs[0].f.clone(), r: refs[0].r.clone(), small: Plane::default(), half: Default::default(), mvs: Default::default(), note: Default::default(), mdist: 0, buf: false, mid: false }
        } else {
            let (w, h) = (pad8(self.w), pad8(self.h));
            let (mut s, side) = match info {
                Some((s, i)) => (s, Side::read(&i, 5)?),
                None => {
                    let m = if intra { None } else { self.model.take() };
                    let mut s = Dec::new(m.unwrap_or_else(Model::pretrained), &b[start..]);
                    let side = if hd.side { Side::read(&ppm::get_info(&mut s)?, 0)? } else { Side::default() };
                    (s, side)
                }
            };
            if side.page > 0 {
                let r = self.store.as_ref().and_then(|s| s.reference(side.page as usize - 1, false));
                refs.push(r.filter(|_| !intra).ok_or("missing buffer page")?);
            }
            if side.mid {
                if !has_middle(&refs, poc) {
                    return Err("missing reference frame".into());
                }
                add_middle(&mut refs, poc, false);
            }
            let mut pic = Pic::new(w, h, hd.qp, hd.cqp, refs.iter().map(|r| &r.r).collect(), hd.dirtx);
            pic.fc.ktx = hd.video;
            pic.fc.tools = hd.tools;
            pic.color = hd.color;
            filters = side.upd.len();
            if hd.video {
                link(&mut pic.un, poc, &refs);
                self.bank = if intra { Bank::fixed() } else { self.bank.updated(&side.upd) };
                pic.bank = self.bank.clone();
            }
            for n in sbs(w, h, hd.sb) {
                read_tree(&mut s, &mut pic, &n)?;
            }
            let Pic { rec, un, .. } = pic;
            let (mvs, mdist) = if un.warp && !intra { (Arc::new(motion_field(&un, poc, &refs)), poc - refs[0].poc) } else { (Arc::default(), 0) };
            let note = if un.warp { Arc::new(un.note()) } else { Arc::default() };
            self.model = Some(s.m);
            let f = fast::apply_filter(hd.filt, rec, &un, hd.qp, hd.cqp, (side.shape, hd.ty == FrameType::B), &side.taps).ok_or("unsupported filter")?;
            let mut f = f;
            let st = crate::residual::step(hd.qp);
            let prev = refs.first().filter(|r| !r.buf);
            if let Some(g) = &side.gains {
                pqmf::apply(&mut f.p[0], prev.map(|r| &r.f.p[0]), st, g);
            }
            if hd.repaint {
                repaint::apply(&mut f, hd.qp, hd.cqp);
            }
            if hd.video && anchor && self.buffered {
                let s = match self.store.take().filter(|_| !intra) {
                    Some(s) => s,
                    None => Arc::new(Store::new(w, h)),
                };
                self.store = Some(Arc::new(s.update(&f, prev.map(|r| &r.f), side.dst as usize, st, &side.ops)));
            }
            RefFrame { poc, r: if hd.refd { RefPic::new(&f) } else { RefPic::empty() }, f, small: Plane::default(), half: Default::default(), mvs, note, mdist, buf: false, mid: false }
        };
        self.log.push(FrameInfo { ty: hd.ty, poc, qp: hd.qp, filter: hd.filt, refd: hd.refd, bytes: b.len(), filters, sb: if hd.ty == FrameType::Copy { 0 } else { 1 << hd.sb } });
        let rf = Arc::new(rf);
        if hd.refd {
            self.dpb.push(rf.clone(), anchor);
        }
        if anchor {
            self.last = poc;
        }
        if poc > self.shown {
            self.wait.insert(poc, rf);
        }
        Ok(())
    }
}

/// 静止画 1 枚。
pub fn encode_still(f: &Frame, cfg: &Config) -> Coded {
    let mut e = Encoder::new(f.p[0].w, f.p[0].h, cfg.clone());
    e.push(f).into_iter().chain(e.flush()).next().unwrap()
}

/// (データ, 復元画像, qp, 構文要素ごとのビット数)
pub type Still = (Vec<u8>, Frame, i32, [f64; CLASSES.len()]);

/// 静止画を目標サイズ以下で最も良くなるように符号化する。
/// 軽い探索で qp の見当を付け、本来の探索で qp と λ を少しずつ動かして、収まる中で 2 乗誤差の最も小さいものを選ぶ。
pub fn encode_still_target(f: &Frame, cfg: &Config, target: usize) -> Still {
    let (w, h) = (f.p[0].w, f.p[0].h);
    let run = |qp: i32, cfg: &Config| {
        let mut o = seq_header(w, h, (0, 1), cfg);
        let c = encode_still(f, &Config { qp, ..cfg.clone() });
        o.extend(c.data);
        (o, c.rec.f.resized(w, h), qp, c.stat)
    };
    let mut light = cfg.clone();
    light.effort = Effort { modes: 2, bt: 0, tx: 0, blend: 0, fast: false, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 };
    light.filter = 0;
    let (mut lo, mut hi) = (0, QP_MAX / 8);
    while lo < hi {
        let m = (lo + hi) / 2;
        if run(8 * m, &light).0.len() <= target { hi = m } else { lo = m + 1 }
    }
    let err = |r: &Frame| -> f64 { (0..3).map(|p| r.p[p].v.iter().zip(&f.p[p].v).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>()).sum() };
    let mut best: Option<(f64, Still)> = None;
    // 結果を記録し、収まったかを返す
    let mut test = |q: i32, k: f32| -> bool {
        let r = run(q, &Config { lambda: cfg.lambda * k, ..cfg.clone() });
        let (fit, e) = (r.0.len() <= target, err(&r.1));
        if best.as_ref().is_none_or(|b| (fit, -e) > (b.1 .0.len() <= target, -b.0)) {
            best = Some((e, r));
        }
        fit
    };
    // 収まる最も細かい qp
    let mut q = 8 * lo;
    if test(q, 1.0) {
        while q > 0 && test(q - 8, 1.0) {
            q -= 8;
        }
    } else {
        while q < QP_MAX {
            q += 8;
            if test(q, 1.0) {
                break;
            }
        }
    }
    // 1/8 オクターブの間を細かい qp と λ で埋めて、目標サイズを使い切る
    for d in [4, 2] {
        if q >= d && test(q - d, 1.0) {
            q -= d;
        }
    }
    for k in [0.93, 0.87, 0.8, 0.73] {
        if !test(q, k) {
            break;
        }
    }
    for d in 1..=2 {
        for k in [1.08f32, 1.17, 1.27, 1.38] {
            if q >= 8 * d && test(q - 8 * d, k.powi(d)) {
                break;
            }
        }
    }
    best.unwrap().1
}
