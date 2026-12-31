//! ブロック構文 (符号器・復号器共通): 分割、モード、動き、残差。
use crate::entropy::{Bits, Cls};
use crate::line::{self, Line};
use crate::predict::{dir_class, MODE_INTER};
use crate::residual::{self, ResCtx};
use crate::transform;

/// 最上位ブロックの大きさ (log2)。
pub const SB: usize = 8;
/// 動画の RD 決定で使う最上位ブロック (log2) の最小値。フレームごとに 6..=8 から選ぶ。
pub const SB_VIDEO: usize = 6;
/// 参照の最大数 (ブロックバッファーを含む)。
pub const MAX_REFS: usize = 10;
/// `Src::ft` の特別な値: 4 タップと 16 タップ (0: 8 タップ、1..256: 辞書)
pub const TAP4: u16 = 256;
pub const TAP16: u16 = 257;
/// 最小ブロック (log2)。
pub const MINB: usize = 3;

/// 8x8 ごとの復号済み情報。
#[derive(Clone, Copy, Default, Debug)]
pub struct Unit {
    pub coded: bool,
    pub mode: u8,
    pub nb: [u8; 3],
    pub lw: u8,
    pub lh: u8,
    pub src: [Src; 2],
    pub blend: u8,
}

impl Unit {
    /// 参照フレーム rf を使う動きがあれば返す。
    fn motion(&self, rf: u8) -> Option<&Src> {
        let n = if self.blend > 0 { 2 } else { 1 };
        self.src[..n].iter().find(|s| s.mode == MODE_INTER && s.rf == rf)
    }
}

#[derive(Clone)]
pub struct Units {
    pub w: usize,
    pub h: usize,
    pub v: Vec<Unit>,
    /// 変形のある動きを使う (動画の RD 経路)
    pub warp: bool,
    /// 画像全体の中での左上の位置 (8 の倍数)。ブロックの並びの基準を全体に合わせる
    pub ox: usize,
    pub oy: usize,
    /// 参照フレームまでの時間の距離 (過去が正)
    pub dist: [i32; MAX_REFS],
    /// 参照フレームの動き場 (16x16 ごと、画像全体) と、その動きの時間の距離
    pub tm: Option<(std::sync::Arc<Vec<(i16, i16)>>, i32)>,
    pub tw: usize,
    /// 中間フレームの参照番号 (0: なし)
    pub mid: u8,
    /// 近い参照フレーム 2 枚までの、8x8 ごとの符号化の要約 (`note`)。横は `nw` 個
    pub notes: Vec<std::sync::Arc<Vec<u8>>>,
    pub nw: usize,
}

impl Units {
    pub fn new(w: usize, h: usize) -> Self {
        Units { w: w / 8, h: h / 8, v: vec![Unit::default(); w / 8 * (h / 8)], warp: false, ox: 0, oy: 0, dist: [0; MAX_REFS], tm: None, tw: 0, mid: 0, notes: vec![], nw: 0 }
    }
    /// 参照フレームとして残す要約: 残差の量 (0..4) | 分割の細かさ (0..4) << 2。
    pub fn note(&self) -> Vec<u8> {
        self.v
            .iter()
            .map(|u| {
                let nb = match u.nb[0] { 0 => 0, 1..=2 => 1, 3..=5 => 2, _ => 3 };
                nb | u.lw.min(u.lh).saturating_sub(3).min(3) << 2
            })
            .collect()
    }
    /// n と同じ場所を参照フレームがどう符号化していたか (0..64): 2 枚それぞれの残差の量と、最も細かい分割。
    pub fn hint(&self, n: &Node) -> Option<u32> {
        let a = self.notes.first()?;
        let b = self.notes.last()?;
        let (x0, y0) = ((n.x + self.ox) / 8, (n.y + self.oy) / 8);
        let (dx, dy) = (n.w() / 8 - 1, n.h() / 8 - 1);
        let (mut p, mut q, mut s) = (0, 0, 3);
        for (i, j) in [(0, 0), (dx, 0), (0, dy), (dx, dy), (dx / 2, dy / 2)] {
            let k = (y0 + j) * self.nw + (x0 + i).min(self.nw - 1);
            let (u, v) = (*a.get(k).unwrap_or(&12), *b.get(k).unwrap_or(&12));
            p = p.max(u & 3);
            q = q.max(v & 3);
            s = s.min(u >> 2).min(v >> 2);
        }
        Some((p | q << 2 | s << 4) as u32)
    }
    /// 時間の距離に比例させた動き。
    fn scale(&self, mv: (i16, i16), from: i32, rf: u8) -> (i16, i16) {
        let to = self.dist[rf as usize % MAX_REFS];
        if from == 0 || from == to {
            return mv;
        }
        let f = |v: i16| (v as i32 * to / from).clamp(-4096, 4092) as i16;
        (f(mv.0), f(mv.1))
    }
    /// n の中心で、参照フレームが持っていた動きを rf までの距離に直したもの。
    fn temporal(&self, n: &Node, rf: u8) -> Option<(i16, i16)> {
        let (v, d) = self.tm.as_ref()?;
        let x = ((n.x + n.w() / 2 + self.ox) / 16).min(self.tw.max(1) - 1);
        let m = *v.get((n.y + n.h() / 2 + self.oy) / 16 * self.tw + x)?;
        Some(self.scale(m, *d, rf))
    }
    /// 予測をまとめて継承できる候補。左、上、右上、左下、左上、時間方向の順で、重複は除く。
    pub fn merges(&self, n: &Node, nref: usize) -> Vec<Unit> {
        let (x, y, w, h) = (n.x as i32, n.y as i32, n.w() as i32, n.h() as i32);
        let (l, a) = sides(self, n, false);
        let mut o: Vec<Unit> = vec![];
        let mut add = |u: Option<Unit>| {
            if let Some(u) = u.filter(|u| u.mode == MODE_INTER) {
                if o.iter().all(|p| p.blend != u.blend || p.src[0] != u.src[0] || p.src[1] != u.src[1]) {
                    o.push(u);
                }
            }
        };
        add(l);
        add(a);
        if self.mid > 0 {
            // 中間フレームの同じ位置
            add(Some(Unit { coded: true, mode: MODE_INTER, src: [Src { mode: MODE_INTER, rf: self.mid, ..Src::default() }, Src::default()], ..Unit::default() }));
        }
        if self.warp {
            add(self.near(x + w, y - 1, n));
            add(self.near(x - 1, y + h, n));
            add(self.near(x - 1, y - 1, n));
            if nref > 1 {
                let t = |rf: u8| Some(Src { mode: MODE_INTER, rf, mv: self.temporal(n, rf)?, ..Src::default() });
                if let (Some(a), Some(b)) = (t(0), t(1)) {
                    add(Some(Unit { coded: true, mode: MODE_INTER, src: [a, b], blend: 1, ..Unit::default() }));
                }
            }
            o.truncate(5 + (self.mid > 0) as usize);
        }
        o
    }
    /// 画素 (x, y) を含むブロック u の中心 (この枠の座標)。
    pub fn center(&self, u: &Unit, x: i32, y: i32) -> (i32, i32) {
        let f = |v: i32, o: i32, l: u8| ((v + o) >> l << l) + (1 << l >> 1) - o;
        (f(x, self.ox as i32, u.lw), f(y, self.oy as i32, u.lh))
    }
    /// (x, y) のブロックの情報。動きは、同じ平面が続くとみたときの n の中心での値に直す。
    pub fn near(&self, x: i32, y: i32, n: &Node) -> Option<Unit> {
        let mut u = *self.get(x, y)?;
        if self.warp && u.src.iter().any(|s| s.warped()) {
            let c = self.center(&u, x, y);
            let (dx, dy) = ((n.x + n.w() / 2) as i32 - c.0, (n.y + n.h() / 2) as i32 - c.1);
            u.src = u.src.map(|s| s.at(dx, dy));
        }
        Some(u)
    }
    /// 画素座標の情報。画面の外と未復号は None。
    #[inline]
    pub fn get(&self, x: i32, y: i32) -> Option<&Unit> {
        if x < 0 || y < 0 {
            return None;
        }
        let (x, y) = (x as usize / 8, y as usize / 8);
        if x >= self.w || y >= self.h {
            return None;
        }
        let u = &self.v[y * self.w + x];
        u.coded.then_some(u)
    }
    pub fn fill(&mut self, x: usize, y: usize, w: usize, h: usize, u: Unit) {
        for j in y / 8..((y + h) / 8).min(self.h) {
            for i in x / 8..((x + w) / 8).min(self.w) {
                self.v[j * self.w + i] = u;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Split {
    None,
    Quad,
    /// 上下に 2 分割
    Hor,
    /// 左右に 2 分割
    Ver,
}

#[derive(Clone, Copy)]
pub struct Node {
    pub x: usize,
    pub y: usize,
    pub lw: usize,
    pub lh: usize,
    pub bt: usize,
}

impl Node {
    pub fn w(&self) -> usize {
        1 << self.lw
    }
    pub fn h(&self) -> usize {
        1 << self.lh
    }
    pub fn allow(&self, s: Split) -> bool {
        match s {
            Split::None => true,
            Split::Quad => self.bt == 0 && self.lw > MINB,
            Split::Hor => self.bt < 3 && self.lh > MINB && self.lh <= 7 && self.lw < self.lh + 3,
            Split::Ver => self.bt < 3 && self.lw > MINB && self.lw <= 7 && self.lh < self.lw + 3,
        }
    }
    pub fn children(&self, s: Split) -> Vec<Node> {
        let n = *self;
        match s {
            Split::None => vec![],
            Split::Quad => {
                let k = 1 << (n.lw - 1);
                [(0, 0), (k, 0), (0, k), (k, k)].iter().map(|&(a, b)| Node { x: n.x + a, y: n.y + b, lw: n.lw - 1, lh: n.lh - 1, bt: 0 }).collect()
            }
            Split::Hor => (0..2).map(|i| Node { y: n.y + (i << (n.lh - 1)), lh: n.lh - 1, bt: n.bt + 1, ..n }).collect(),
            Split::Ver => (0..2).map(|i| Node { x: n.x + (i << (n.lw - 1)), lw: n.lw - 1, bt: n.bt + 1, ..n }).collect(),
        }
    }
}

pub fn code_split<S: Bits>(s: &mut S, un: &Units, n: &Node, sp: Split) -> Split {
    let (x, y) = (n.x as i32, n.y as i32);
    let l = un.get(x - 1, y);
    let a = un.get(x, y - 1);
    let l2 = un.get(x - 1, y + n.h() as i32 - 1);
    let a2 = un.get(x + n.w() as i32 - 1, y - 1);
    let d = |u: Option<&Unit>, ver: bool| match u {
        None => 3u32,
        Some(u) => {
            let (a, b) = if ver { (u.lw as i32, n.lw as i32) } else { (u.lh as i32, n.lh as i32) };
            (b - a).clamp(0, 2) as u32
        }
    };
    let nb = |u: Option<&Unit>| u.map_or(3, |u| (u.nb[0] as u32).div_ceil(3).min(2));
    let sz = (n.lw as u32 - 3) + 6 * (n.lh as u32 - 3); // 0..36
    let bt = n.bt as u32;
    let hint = un.hint(n);
    let (t, m) = (hint.unwrap_or(0), 4 + hint.is_some() as usize);
    let (dl, da) = (d(l, false).max(d(l2, false)), d(a, true).max(d(a2, true)));
    let mut go = |k: u32, v: bool| {
        let c = [
            k | dl << 2 | da << 4 | (bt.min(3)) << 6,
            k | sz << 2 | bt.min(3) << 8,
            k | nb(l) << 2 | nb(a) << 4 | (n.lw as u32 + n.lh as u32 - 6) << 6,
            k | (d(l, false)) << 2 | d(l2, false) << 4 | d(a, true) << 6 | d(a2, true) << 8,
            k | sz << 2 | t << 8,
        ];
        s.bit(Cls::Split, &c[..m], k | (n.lw as u32 - 3) << 2, v as u32) != 0
    };
    let (q, h, v) = (n.allow(Split::Quad), n.allow(Split::Hor), n.allow(Split::Ver));
    if !(q || h || v) || !go(0, sp != Split::None) {
        return Split::None;
    }
    if q && (!(h || v) || go(1, sp == Split::Quad)) {
        return Split::Quad;
    }
    if h && (!v || go(2, sp == Split::Hor)) {
        return Split::Hor;
    }
    Split::Ver
}

/// 予測の参照元 1 つ。mode がインターなら、参照フレーム rf を mv だけ動かしたもの。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Src {
    pub mode: u8,
    pub rf: u8,
    pub mv: (i16, i16),
    /// 3 次元の平面の回転・前後移動・傾きによる変形 (`predict::flow`)。すべて 0 なら平行移動。
    /// `mv` はブロックの中心での動き。
    pub wp: [i16; 6],
    /// 補間フィルターの辞書の番号 (輝度、変形のないとき)。2 つの参照元で共通
    pub ft: u16,
}

/// 変形の係数の範囲。
pub const WP_LIN: i32 = 255;
pub const WP_PER: i32 = 127;

impl Src {
    pub fn warped(&self) -> bool {
        self.wp != [0; 6]
    }

    /// 同じ平面の、中心が (dx, dy) 画素だけ離れたブロックでの動き。
    pub fn at(&self, dx: i32, dy: i32) -> Src {
        if self.mode != MODE_INTER || !self.warped() {
            return *self;
        }
        let (dx, dy) = (dx.clamp(-128, 128), dy.clamp(-128, 128));
        let (u, v) = crate::predict::flow((self.mv.0 as i32, self.mv.1 as i32), &self.wp, 2 * dx, 2 * dy);
        let w = |v: i32| ((v + 8192) >> 14).clamp(-16384, 16383) as i16;
        let (p, q) = (self.wp[4] as i32, self.wp[5] as i32);
        let l = |a: i16, d: i32| (a as i32 + ((d + 16) >> 5)).clamp(-WP_LIN, WP_LIN) as i16;
        let a = &self.wp;
        Src { mv: (w(u), w(v)), wp: [l(a[0], 2 * p * dx + q * dy), l(a[1], q * dx), l(a[2], p * dy), l(a[3], p * dx + 2 * q * dy), a[4], a[5]], ..*self }
    }
}

/// 動きと変形の予測に使う左と上のブロック。`second`: 2 つ目の参照元。
fn sides(un: &Units, n: &Node, second: bool) -> (Option<Unit>, Option<Unit>) {
    let (x, y) = (n.x as i32, n.y as i32);
    let (l, a) = (un.near(x - 1, y, n), un.near(x, y - 1, n));
    if second {
        return (l, a);
    }
    (un.near(x - 1, y + n.h() as i32 - 1, n).or(l), un.near(x + n.w() as i32 - 1, y - 1, n).or(a))
}

fn base_of(l: Option<&Unit>, a: Option<&Unit>, rf: u8) -> [i16; 6] {
    [l, a].into_iter().flatten().filter_map(|u| u.motion(rf)).find(|s| s.warped()).map_or([0; 6], |s| s.wp)
}

/// 変形の係数の予測値。送るのはこれとの差。
pub fn warp_base(un: &Units, n: &Node, second: bool, rf: u8) -> [i16; 6] {
    let (l, a) = sides(un, n, second);
    base_of(l.as_ref(), a.as_ref(), rf)
}

/// 送れる値のうち最も近いもの。`v`: 係数 (送る単位の実数)
pub fn warp_snap(n: &Node, base: &[i16; 6], v: [f32; 6]) -> [i16; 6] {
    let (a, b) = warp_shift(n);
    std::array::from_fn(|i| {
        let (sh, lim) = if i < 4 { (a, WP_LIN) } else { (b, WP_PER) };
        let p = base[i] as i32;
        let d = ((v[i] - p as f32) / (1 << sh) as f32).round() as i32;
        (p + (d.clamp(-((lim + p) >> sh), (lim - p) >> sh) << sh)) as i16
    })
}

/// 変形を新しく送れるブロックか。
pub fn warp_ok(n: &Node) -> bool {
    n.lw >= 4 && n.lh >= 4
}

/// 変形の係数を送る刻み (左シフト量): (1 次, 遠近)。ブロックの端で約 1/8 画素になる。
pub fn warp_shift(n: &Node) -> (u32, u32) {
    let l = n.lw.max(n.lh).min(6) as u32;
    (7 - l, 13 - 2 * l)
}

/// 2 つの参照元の重み (1 つ目の分、/8)。0 番は 1 つ目だけを使う。
pub const WEIGHT: [i32; 4] = [8, 4, 6, 2];

/// 葉の内容。予測 = (WEIGHT[blend] * src[0] + (8 - WEIGHT[blend]) * src[1]) / 8
#[derive(Clone, Debug, Default)]
pub struct Leaf {
    pub src: [Src; 2],
    pub blend: u8,
    /// 上と左のブロックの動きを縁で混ぜる (インターだけ)
    pub lap: u8,
    pub cmode: u8,
    pub tx: u8,
    /// 残差の道具 (輝度)
    pub tool: u8,
    /// 予測に足す線画 (輝度)
    pub lines: Vec<Line>,
    /// 予測画像の模様 (`residual::activity`)
    pub act: u8,
    pub nb: [u8; 3],
    pub q: [Vec<i32>; 3],
}

fn tree<S: Bits, const N: usize>(s: &mut S, cls: Cls, bits: u32, v: u32, ctx: impl Fn(u32) -> [u32; N], sel: impl Fn(u32) -> u32) -> u32 {
    let mut n = 1u32;
    for i in (0..bits).rev() {
        n = n << 1 | s.bit(cls, &ctx(n), sel(bits - 1 - i), (v >> i) & 1);
    }
    n - (1 << bits)
}

/// 予測全体 (参照元 1 つか 2 つと重み)。
pub fn code_pred<S: Bits>(s: &mut S, un: &Units, n: &Node, nref: usize, src: [Src; 2], blend: u8) -> ([Src; 2], u8) {
    let mode = src[0].mode;
    let (l, a) = sides(un, n, false);
    let (l, a) = (l.as_ref(), a.as_ref());
    let ml = l.map_or(63, |u| u.mode as u32);
    let ma = a.map_or(63, |u| u.mode as u32);
    let sz = (n.lw + n.lh - 6) as u32; // 0..10
    let sq = (n.lw as u32 - 3) + 6 * (n.lh as u32 - 3);
    let hint = un.hint(n);
    let (t, m) = (hint.unwrap_or(0) << 5 | (sz / 2) << 11, 3 + hint.is_some() as usize);
    if nref > 0 {
        let c = [kind(ml) | kind(ma) << 3, sq, sz | (l.is_some_and(|u| u.nb[0] > 0) as u32) << 4 | (a.is_some_and(|u| u.nb[0] > 0) as u32) << 5, t];
        if s.bit(Cls::Inter, &c[..m], 0, (mode == MODE_INTER) as u32) != 0 {
            // 周囲の予測の継承 (参照元、動き、重みをまとめて)
            let same = |u: &Unit| u.blend == blend && u.src[0] == src[0] && (blend == 0 || u.src[1] == src[1]);
            let (il, ia) = (l.filter(|u| u.mode == MODE_INTER), a.filter(|u| u.mode == MODE_INTER));
            let av = il.is_some() as u32 | (ia.is_some() as u32) << 1 | (nref.min(2) as u32 - 1) << 2;
            let list = un.merges(n, nref);
            let first = il.is_none() as usize;
            for (i, u) in list.iter().enumerate() {
                let k = i as u32 + first as u32;
                let c = if k < 2 {
                    [256 + k + 2 * av + 16 * u.blend.min(1) as u32, 256 + k + 2 * sq + 128 * (nref.min(2) as u32 - 1), 256 + k + 2 * sz + 32 * u.nb[0].min(3) as u32, t | (1 + k + 2 * u.blend.min(1) as u32)]
                } else {
                    let k = (k - 2).min(3);
                    [704 + k + 4 * av + 32 * u.blend.min(1) as u32, 704 + k + 4 * sq, 704 + k + 4 * sz + 64 * (list.len() - i - 1).min(3) as u32, t | (5 + k)]
                };
                if s.bit(Cls::Inter, &c[..m], if k < 2 { 5 + k } else { 9 }, same(u) as u32) != 0 {
                    return (u.src, u.blend);
                }
            }
            let s0 = code_motion(s, un, n, l, a, nref, src[0], None);
            let (s1, b) = code_blend(s, un, n, nref, s0, src[1], blend);
            return ([s0, s1], b);
        }
    }
    let nk = kind(ml) | kind(ma) << 3;
    let k = tree(s, Cls::Mode, 2, (mode as u32).min(3), |t| [t | nk << 2, t | sz << 2 | kind(ml) << 6, t | sq << 2], |i| i);
    let s0 = if k < 3 {
        Src { mode: k as u8, ..Src::default() }
    } else {
        // 方向: 周囲の方向を文脈にした 2 分木 (33 値)
        let dir = |m: u32| if (3..36).contains(&m) { m - 3 } else { 33 };
        let (dl, da) = (dir(ml), dir(ma));
        let v = tree(s, Cls::Angle, 6, (mode as u32).max(3) - 3, |t| [t | dl << 6, t | da << 6, t | sq << 6], |i| i | ((dl < 33) as u32) << 3 | ((da < 33) as u32) << 4 | ((dl == da) as u32) << 5);
        Src { mode: v.min(32) as u8 + 3, ..Src::default() }
    };
    let (s1, b) = code_blend(s, un, n, nref, s0, src[1], blend);
    ([s0, s1], b)
}

fn kind(m: u32) -> u32 {
    match m {
        63 => 5,
        m if m == MODE_INTER as u32 => 4,
        0..=2 => m,
        _ => 3,
    }
}

/// 2 つ目の参照元と重み。1 つ目を文脈にする。
fn code_blend<S: Bits>(s: &mut S, un: &Units, n: &Node, nref: usize, src0: Src, src1: Src, blend: u8) -> (Src, u8) {
    let sq = (n.lw as u32 - 3) + 6 * (n.lh as u32 - 3);
    let m0 = src0.mode as u32;
    let p = (nref > 0) as u32;
    let hint = un.hint(n);
    let c = [m0 | p << 6, sq | p << 6, 256 + kind(m0) * 2 + p, hint.unwrap_or(0) | (sq % 6).max(sq / 6) << 6 | ((m0 == MODE_INTER as u32) as u32) << 9];
    if s.bit(Cls::Blend, &c[..3 + hint.is_some() as usize], p, (blend != 0) as u32) == 0 {
        return (Src::default(), 0);
    }
    let b1 = s.bit(Cls::Blend, &[128 + m0, 128 + kind(m0), 300], 2, (blend == 1) as u32);
    let bl = if b1 != 0 { 1 } else { 2 + s.bit(Cls::Blend, &[192 + m0, 160 + kind(m0), 301], 3, (blend == 3) as u32) as u8 };
    if nref > 0 && s.bit(Cls::Mode2, &[512 + kind(m0), 512 + sq], 4, (src1.mode == MODE_INTER) as u32) != 0 {
        let (l, a) = sides(un, n, true);
        let first = (src0.mode == MODE_INTER).then_some(src0);
        return (code_motion(s, un, n, l.as_ref(), a.as_ref(), nref, src1, first), bl);
    }
    let sz = (n.lw + n.lh - 6) as u32;
    let k = tree(s, Cls::Mode2, 2, (src1.mode as u32).min(3), |t| [t | m0 << 2, t | sz << 2 | kind(m0) << 6], |i| i);
    if k < 3 {
        return (Src { mode: k as u8, ..Src::default() }, bl);
    }
    let v = tree(s, Cls::Angle2, 6, (src1.mode as u32).max(3) - 3, |t| [t | m0 << 6, t | sq << 6], |i| i);
    (Src { mode: v.min(32) as u8 + 3, ..Src::default() }, bl)
}

/// 参照フレームと動き。`first`: 2 つ目を送るときの 1 つ目 (参照の違う方が普通)。
#[allow(clippy::too_many_arguments)]
fn code_motion<S: Bits>(s: &mut S, un: &Units, n: &Node, l: Option<&Unit>, a: Option<&Unit>, nref: usize, src: Src, first: Option<Src>) -> Src {
    let mut o = Src { mode: MODE_INTER, ..src };
    if nref > 1 {
        let c = match first {
            Some(f) => 192 + f.rf.min(3) as u32,
            None => {
                let r = |u: Option<&Unit>| u.map_or(3, |u| if u.mode == MODE_INTER { u.src[0].rf.min(2) as u32 } else { 2 });
                128 + r(l) * 4 + r(a)
            }
        };
        let far = nref > 2 && s.bit(Cls::Inter, &[208 + c - 128, 208 + c - 128, 201], 10, (o.rf >= 2) as u32) != 0;
        o.rf = if !far {
            s.bit(Cls::Inter, &[c, c, 200], 4, o.rf as u32 & 1) as u8
        } else {
            // 3 枚目以降は単項符号
            let mut k = 2;
            while k + 1 < nref {
                let c = 200 + k.min(7) as u32;
                if s.bit(Cls::Inter, &[c, c, c], 11, (o.rf as usize > k) as u32) == 0 {
                    break;
                }
                k += 1;
            }
            k as u8
        };
    } else {
        o.rf = 0;
    }
    let rf = o.rf;
    let f = |u: Option<&Unit>| u.and_then(|u| u.motion(rf).map(|s| s.mv));
    let mut pl = f(l);
    if let (Some(f), None) = (first, pl) {
        // 同じ参照なら 1 つ目の動き、違う参照なら反対向きを予測値にする
        pl = Some(if f.rf == o.rf { f.mv } else { (f.mv.0.saturating_neg(), f.mv.1.saturating_neg()) });
    }
    if un.warp && pl.is_none() && f(a).is_none() {
        // 同じ参照の動きが周囲になければ、別の参照の動きや時間方向の動きを距離に合わせて使う
        pl = [l, a].into_iter().flatten().find(|u| u.mode == MODE_INTER).map(|u| un.scale(u.src[0].mv, un.dist[u.src[0].rf as usize % MAX_REFS], rf)).or_else(|| un.temporal(n, rf));
    }
    code_mv(s, pl, f(a), &mut o.mv);
    if un.warp && warp_ok(n) {
        let w = |u: Option<&Unit>| u.is_some_and(|u| u.src.iter().any(|s| s.warped())) as u32;
        code_warp(s, n, w(l) + w(a), first.map_or(0, |f| 1 + f.warped() as u32), &base_of(l, a, o.rf), &mut o.wp);
    } else {
        o.wp = [0; 6];
    }
    if let Some(f) = first.filter(|_| un.warp) {
        o.ft = f.ft;
    } else if un.warp && !o.warped() {
        o.ft = code_filter(s, n, l, a, o.ft);
    } else {
        o.ft = 0;
    }
    o
}

/// 辞書の番号。0 (基準) かどうかと、8 ビットの 2 分木。
fn code_filter<S: Bits>(s: &mut S, n: &Node, l: Option<&Unit>, a: Option<&Unit>, v: u16) -> u16 {
    let f = |u: Option<&Unit>| u.map_or(0, |u| u.src[0].ft as u32);
    let (fl, fa) = (f(l), f(a));
    let c = (fl != 0) as u32 + (fa != 0) as u32;
    let sz = (n.lw + n.lh - 6) as u32;
    if s.bit(Cls::Inter, &[896 + c, 896 + sz, 960 + c + 3 * sz], 12, (v != 0) as u32) == 0 {
        return 0;
    }
    // 4 / 16 タップか、辞書か
    let g = |f: u32| if f == 0 { 0 } else if f < TAP4 as u32 { 1 } else { f - TAP4 as u32 + 2 };
    if s.bit(Cls::Tool, &[g(fl) + 4 * g(fa), 16 + sz], 0, (v >= TAP4) as u32) != 0 {
        return TAP4 + s.bit(Cls::Tool, &[32 + g(fl) + 4 * g(fa), 48 + sz], 1, (v == TAP16) as u32) as u16;
    }
    let near = if fl != 0 { fl } else { fa } & 255;
    let t = tree(s, Cls::Mvd, 8, v as u32 & 255, |t| [2048 + t, 2304 + ((t * 5 + near * 37) & 255)], |i| 27 + (i > 5) as u32 + 2 * (near != 0) as u32);
    t.max(1) as u16
}

/// 変形の係数。遠近の項は有無を 1 ビットで送る。
fn code_warp<S: Bits>(s: &mut S, n: &Node, near: u32, first: u32, base: &[i16; 6], wp: &mut [i16; 6]) {
    let c = near + 3 * first;
    let has = (*base != [0; 6]) as u32;
    let sz = (n.lw + n.lh - 8) as u32;
    if s.bit(Cls::Inter, &[512 + c, 512 + sz, 512 + c + 16 * sz], 7, (*wp != [0; 6]) as u32) == 0 {
        *wp = [0; 6];
        return;
    }
    let per = s.bit(Cls::Inter, &[640 + c, 640 + sz, 640], 8, (wp[4..] != base[4..]) as u32) != 0;
    let (a, b) = warp_shift(n);
    let dec = s.is_dec();
    for i in 0..6 {
        let (sh, lim) = if i < 4 { (a, WP_LIN) } else { (b, WP_PER) };
        if i >= 4 && !per {
            wp[i] = base[i];
            continue;
        }
        let p = base[i] as i32;
        let v = if dec { 0 } else { (wp[i] as i32 - p) >> sh };
        let m = v.unsigned_abs() + 1;
        // 回転と拡大では ∂v/∂y = ∂u/∂x、∂v/∂x = -∂u/∂y になるので、先に送った値を文脈にする
        let q = match i { 2 => wp[1] - base[1], 3 => wp[0] - base[0], _ => 0 } as i32;
        let g = (q >> sh).unsigned_abs().min(3);
        let k = 1536 + i as u32 * 32 + 192 * has;
        let mut len = 0;
        while len < 8 && s.bit(Cls::Mvd, &[k + len, 3072 + len + 16 * g + 64 * (i >= 4) as u32], 21 + len.min(3), (m >> (len + 1) != 0) as u32) != 0 {
            len += 1;
        }
        let mut r = 1u32;
        for j in (0..len).rev() {
            r = r << 1 | s.bit(Cls::Mvd, &[k + 12 + j, 3200 + j], 25, (m >> j) & 1);
        }
        let mut v2 = r as i32 - 1;
        if v2 != 0 && s.bit(Cls::Mvd, &[k + 24 + (q > 0) as u32 + 2 * (q < 0) as u32, 3216 + i as u32], 26, (v < 0) as u32) != 0 {
            v2 = -v2;
        }
        wp[i] = (p + (v2 << sh)).clamp(-lim, lim) as i16;
    }
}

fn code_mv<S: Bits>(s: &mut S, pl: Option<(i16, i16)>, pa: Option<(i16, i16)>, mv: &mut (i16, i16)) {
    let same = (pl == pa) as u32;
    let av = pl.is_some() as u32 | (pa.is_some() as u32) << 1 | same << 2;
    // 左か上の動きの継承
    for (i, p) in [pl, pa].into_iter().enumerate() {
        if let Some(p) = p {
            if i == 1 && pl == pa {
                break;
            }
            let c = 64 + i as u32 + av * 2;
            if s.bit(Cls::Inter, &[c, c, c], 1 + i as u32, (*mv == p) as u32) != 0 {
                *mv = p;
                return;
            }
        }
    }
    let p = pl.or(pa).unwrap_or((0, 0));
    let dec = s.is_dec();
    let mut o = [0i32; 2];
    let d = [mv.0 as i32 - p.0 as i32, mv.1 as i32 - p.1 as i32];
    for k in 0..2 {
        let v = if dec { 0 } else { d[k] };
        let m = v.unsigned_abs();
        let kk = k as u32 * 64 + if k == 1 { 128 * (o[0].unsigned_abs().min(3)) } else { 0 };
        // 指数ゴロム
        let mut len = 0u32;
        while len < 14 && s.bit(Cls::Mvd, &[len | kk, len | av << 6], len, ((m + 1) >> (len + 1) != 0) as u32) != 0 {
            len += 1;
        }
        let mut r = 1u32;
        for i in (0..len).rev() {
            let c = 16 + len + if i + 1 == len { 16 } else { 0 };
            r = r << 1 | s.bit(Cls::Mvd, &[c | kk, 1024 + c], 16 + i.min(3), ((m + 1) >> i) & 1);
        }
        let m = (r - 1) as i32;
        let neg = m != 0 && s.bit(Cls::Mvd, &[63 | kk, 2048 + k as u32], 20, (v < 0) as u32) != 0;
        o[k] = if neg { -m } else { m };
    }
    let w = |a: i16, b: i32| (a as i32 + b).clamp(-16384, 16383) as i16;
    *mv = (w(p.0, o[0]), w(p.1, o[1]));
}

pub fn res_ctx(un: &Units, n: &Node, pl: usize, mode: u8, tx: u8, other: u8) -> ResCtx {
    let (x, y) = (n.x as i32, n.y as i32);
    let g = |a: Option<&Unit>, b: Option<&Unit>| match (a, b) {
        (Some(a), Some(b)) => (a.nb[pl] + b.nb[pl]).div_ceil(2),
        (Some(a), None) | (None, Some(a)) => a.nb[pl],
        _ => 15,
    };
    ResCtx {
        chroma: pl > 0,
        nl: g(un.get(x - 1, y), un.get(x - 1, y + n.h() as i32 - 1)),
        na: g(un.get(x, y - 1), un.get(x + n.w() as i32 - 1, y - 1)),
        cls: dir_class(mode),
        other,
        dir: tx,
        ktx: false,
        tools: false,
        tool: 0,
        act: 0,
        hint: un.hint(n).map_or(0, |h| h as u8 + 1),
    }
}

pub fn code_tx<S: Bits>(s: &mut S, n: &Node, mode: u8, tx: u8) -> u8 {
    let c = dir_class(mode) as u32;
    let sz = ((n.lw + n.lh) / 2 - 3) as u32;
    // 斜めの方向は、右上がりか右下がりかも文脈にする
    let q = if (3..36).contains(&mode) { (mode as u32 - 3) / 4 } else { 9 + c };
    if s.bit(Cls::Tx, &[c | sz << 3, 64 + q, 128 + q + 16 * sz], 0, (tx != 0) as u32) == 0 {
        return 0;
    }
    let t = tree(s, Cls::Tx, 3, tx.max(1) as u32 - 1, |t| [256 + t + 8 * q, 384 + t, 256 + t + 8 * c], |i| 1 + i);
    t.min(5) as u8 + 1
}

pub fn code_cmode<S: Bits>(s: &mut S, un: &Units, n: &Node, mode: u8, nb0: u8, v: u8) -> u8 {
    let c = dir_class(mode) as u32;
    let sz = ((n.lw + n.lh) / 2 - 3) as u32;
    let av = un.get(n.x as i32 - 1, n.y as i32).is_some() as u32 + un.get(n.x as i32, n.y as i32 - 1).is_some() as u32;
    let k = (mode.min(3) as u32) | ((nb0 > 0) as u32) << 2;
    tree(s, Cls::CMode, 2, v as u32, |t| [t | c << 2 | av << 5, t | sz << 2, t | k << 2], |i| i) as u8
}

/// 使える変換の向きがあるか (小さすぎ・大きすぎるブロックでは使わない)。
pub fn tx_allowed(n: &Node) -> bool {
    n.lw <= 6 && n.lh <= 6
}

#[derive(Clone)]
pub struct FrameCtx {
    /// 使える参照フレームの数 (0: I フレーム)
    pub nref: usize,
    pub dirtx: bool,
    /// 動画: 学習した基底を使う
    pub ktx: bool,
    /// 残差の道具と線画を使う
    pub tools: bool,
}

/// ブロックごとの qp の差を送る単位 (log2) と、差の刻み。
pub const DQ_LW: usize = 5;
pub const DQ_STEP: i32 = 16;
pub const DQ_MAX: i32 = 6;

/// 差を先頭で送る節か。
pub fn dq_unit(n: &Node) -> bool {
    n.bt == 0 && n.lw == DQ_LW && n.lh == DQ_LW
}

/// 単位より大きい正方形か、それを 2 分割したもので、葉になったとき自身の差を送る節か。
pub fn dq_big(n: &Node) -> bool {
    n.lw + n.lh + n.bt > 2 * DQ_LW
}

/// 量子化の差 (`DQ_STEP` 単位)。直前に送った値 `prev` との差を送る。
pub fn code_dq<S: Bits>(s: &mut S, prev: i32, v: i32) -> i32 {
    let d = v - prev;
    let p = (prev + DQ_MAX) as u32;
    if s.bit(Cls::Filt, &[160 + p, 192], 2, (d != 0) as u32) == 0 {
        return prev;
    }
    let neg = if prev == -DQ_MAX { 0 } else if prev == DQ_MAX { 1 } else { s.bit(Cls::Filt, &[176 + p, 193], 3, (d < 0) as u32) };
    let lim = if neg != 0 { prev + DQ_MAX } else { DQ_MAX - prev };
    let mut a = 1;
    while a < lim && s.bit(Cls::Filt, &[200 + a as u32, 200 + a as u32], 2, (d.abs() > a) as u32) != 0 {
        a += 1;
    }
    if neg != 0 { prev - a } else { prev + a }
}

/// 縁の混合が意味を持つか: 違う動きの隣がある。戻り値は (上, 左)。
pub fn lap_sides(un: &Units, n: &Node, src: &[Src; 2], blend: u8) -> (bool, bool) {
    if src[0].mode != MODE_INTER {
        return (false, false);
    }
    let (x, y) = (n.x as i32, n.y as i32);
    let dif = |u: Option<Unit>| u.is_some_and(|u| u.mode == MODE_INTER && (u.blend != blend || u.src[0] != src[0] || blend > 0 && u.src[1] != src[1]));
    ((0..n.w() as i32).step_by(8).any(|i| dif(un.near(x + i, y - 1, n))), (0..n.h() as i32).step_by(8).any(|i| dif(un.near(x - 1, y + i, n))))
}

pub fn code_lap<S: Bits>(s: &mut S, un: &Units, n: &Node, src: &[Src; 2], blend: u8, v: u8) -> u8 {
    let (a, l) = lap_sides(un, n, src, blend);
    if !a && !l {
        return 0;
    }
    let k = a as u32 | (l as u32) << 1;
    let sq = (n.lw as u32 - 3) + 6 * (n.lh as u32 - 3);
    let hint = un.hint(n);
    let c = [k | sq << 2, k | ((blend > 0) as u32) << 2 | ((n.lw + n.lh - 6) as u32) << 3, k | hint.unwrap_or(0) << 2 | ((blend > 0) as u32) << 8];
    s.bit(Cls::Filt, &c[..2 + hint.is_some() as usize], (blend > 0) as u32, v as u32) as u8
}

/// 線画を使える大きさか。
pub fn line_ok(n: &Node) -> bool {
    n.lw <= 6 && n.lh <= 6
}

/// 葉の構文。復号時は `lf` を埋める。`act`: 予測の決まった葉の、予測画像の模様 (動画)
pub fn code_leaf<S: Bits>(s: &mut S, un: &Units, fc: &FrameCtx, n: &Node, lf: &mut Leaf, act: &mut dyn FnMut(&Leaf) -> u8) {
    (lf.src, lf.blend) = code_pred(s, un, n, fc.nref, lf.src, lf.blend);
    if fc.ktx {
        lf.lap = code_lap(s, un, n, &lf.src, lf.blend, lf.lap);
        lf.act = act(lf);
    }
    let mode = lf.src[0].mode;
    if fc.tools && line_ok(n) {
        lf.lines = line::code(s, (n.lw + n.lh - 6) as u32, dir_class(mode) as u32, &lf.lines);
    }
    let dec = s.is_dec();
    let (w, h) = (n.w(), n.h());
    let mut other = 0;
    for pl in 0..3 {
        let (w, h) = if pl == 0 { (w, h) } else { (w / 2, h / 2) };
        if pl == 0 {
            if !fc.ktx {
                lf.tx = if fc.dirtx && tx_allowed(n) { code_tx(s, n, mode, lf.tx) } else { 0 };
            }
        } else if pl == 1 {
            lf.cmode = code_cmode(s, un, n, mode, lf.nb[0], lf.cmode);
        }
        if dec {
            lf.q[pl] = vec![0; w.min(32) * h.min(32)];
        }
        let mut rc = res_ctx(un, n, pl, mode, if pl == 0 { lf.tx } else { 0 }, other);
        rc.ktx = pl == 0 && fc.ktx && transform::learned_ok(w, h);
        (rc.tools, rc.tool, rc.act) = (pl == 0 && fc.tools, lf.tool, lf.act);
        let (nb, tx, tool) = residual::code(s, w, h, &rc, &mut lf.q[pl]);
        if pl == 0 {
            lf.tool = tool;
        }
        lf.nb[pl] = nb as u8;
        if rc.ktx {
            lf.tx = tx;
        }
        other = if pl == 1 { lf.nb[1] + 1 } else { 0 };
    }
}

pub fn unit_of(n: &Node, lf: &Leaf) -> Unit {
    Unit { coded: true, mode: lf.src[0].mode, nb: lf.nb, lw: n.lw as u8, lh: n.lh as u8, src: lf.src, blend: lf.blend }
}

/// 辞書の番号の符号量の見積もり (順位付け用)。
pub fn filter_bits(fz: &crate::entropy::Frozen, v: u8) -> f32 {
    let mut n = 1u32;
    let mut c = 0.0;
    for i in (0..8).rev() {
        let b = (v >> i & 1) as u32;
        c += fz.cost(Cls::Mvd, &[2048 + n, 2304 + ((n * 5) & 255)], 27 + (7 - i > 5) as u32, b);
        n = n << 1 | b;
    }
    c
}
