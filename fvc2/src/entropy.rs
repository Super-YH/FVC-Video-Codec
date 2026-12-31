//! エントロピー系: コンテキスト混合 (CM) が各ビットの確率を予測し、最終段は 2 値 rANS だけで符号化する。
use std::sync::{Arc, OnceLock};

/// 構文要素の種類。`CLASSES` と同じ順。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Cls {
    Split = 0,
    Mode,
    Angle,
    CMode,
    Tx,
    Bands,
    K,
    Zero,
    Mag,
    Sign,
    Inter,
    Mvd,
    Filt,
    Blend,
    Mode2,
    Angle2,
    /// 道具の種類とその設定
    Tool,
    /// E8 格子の係数
    Lattice,
    /// 線画
    Line,
}

/// 種類ごとの (文脈表の大きさの一覧, 混合器の選択数)。
pub const CLASSES: &[(&[usize], usize)] = &[
    (&[1024, 1024, 1024, 1024], 64),          // Split
    (&[1024, 1024, 1024], 16),                // Mode
    (&[4096, 4096, 4096], 64),                // Angle
    (&[256, 256, 256], 8),                    // CMode
    (&[512, 512, 512], 8),                    // Tx
    (&[4096, 4096, 4096, 4096], 64),          // Bands
    (&[8192, 8192, 8192, 8192, 8192], 128),   // K
    (&[16384, 16384, 16384, 16384, 16384, 16384], 256), // Zero
    (&[4096, 4096, 4096, 4096], 64),          // Mag
    (&[1024, 1024], 4),                       // Sign
    (&[1024, 1024, 1024], 16),                // Inter
    (&[4096, 4096], 32),                      // Mvd
    (&[256, 256], 4),                         // Filt
    (&[512, 512, 512], 8),                    // Blend
    (&[1024, 1024], 8),                       // Mode2
    (&[4096, 4096], 32),                      // Angle2
    (&[1024, 1024], 16),                      // Tool
    (&[4096, 4096, 4096], 32),                // Lattice
    (&[1024, 1024], 16),                      // Line
];
/// 動画だけで使う追加の文脈 (種類、大きさ)。静止画の学習済みの表と並びが合うように、すべての後に置く
const EXTRA: &[(Cls, usize)] = &[(Cls::Bands, 4096), (Cls::K, 8192), (Cls::Zero, 16384), (Cls::Mag, 4096), (Cls::Bands, 8192), (Cls::Split, 16384), (Cls::Inter, 16384), (Cls::Blend, 1024), (Cls::Filt, 1024)];
const MAX_IN: usize = 7;

struct Tab {
    stretch: Vec<i16>, // 4096 段の確率 -> logit (Q8)
    squash: Vec<u16>,  // logit + 2048 (Q8) -> 16 ビット確率
    bits: Vec<f32>,    // 4096 段の -log2 p
    rate: [i32; 256],
    conf: [i32; 256],
}

/// 整数だけで作る表 (環境差で復号がずれないように、浮動小数点の指数関数を使わない)。
fn tab() -> &'static Tab {
    static T: OnceLock<Tab> = OnceLock::new();
    T.get_or_init(|| {
        // exp(-1/256) を Q62 相当の整数で持ち、累乗で exp(-k/256) を作る
        const ONE: u128 = 1 << 60;
        let e1: u128 = {
            // テイラー展開: Σ (-1/256)^n / n!
            let mut s: i128 = ONE as i128;
            let mut t: i128 = ONE as i128;
            for n in 1..12i128 {
                t = -t / (256 * n);
                s += t;
            }
            s as u128
        };
        let mut squash = vec![0u16; 4096];
        let mut e: u128 = ONE;
        for k in 0..=2048usize {
            // p = 1 / (1 + e^-x)
            let p = (ONE << 16) / (ONE + e);
            let p = (p as u32).clamp(32, 65504);
            if 2048 + k < 4096 {
                squash[2048 + k] = p as u16;
            }
            squash[2048 - k] = (65536 - p) as u16;
            e = (e * e1) >> 60;
        }
        let mut stretch = vec![0i16; 4096];
        let mut j = 0usize;
        for (i, s) in stretch.iter_mut().enumerate() {
            let target = (i as u32) * 16 + 8;
            while j < 4095 && (squash[j] as u32) < target {
                j += 1;
            }
            *s = (j as i32 - 2048) as i16;
        }
        let bits = (0..4096).map(|i| -(((i as f32) + 0.5) / 4096.0).log2()).collect();
        let mut rate = [0i32; 256];
        let mut conf = [0i32; 256];
        for i in 0..256 {
            rate[i] = (65536 * 2 / (2 * i as i32 + 3)).max(160);
            conf[i] = 256 * i as i32 / (i as i32 + 2);
        }
        Tab { stretch, squash, bits, rate, conf }
    })
}

/// 混合の重みを分けるフレームの種類の数
const KINDS: usize = 3;

/// 適応する確率モデル一式。符号器と復号器で同じ順に更新する。
#[derive(Clone)]
pub struct Model {
    p: Vec<u16>,
    n: Vec<u8>,
    /// 前半は構文の指定 (`sel`) で、後半は 3 番目の文脈で選ぶ重み
    w: Vec<i32>,
    /// 速く適応する確率 (動画)
    q: Vec<u16>,
    /// 動画: 2 組の重みと、速さの違う 2 つの確率を使う
    dual: bool,
    base: Vec<([usize; MAX_IN], usize)>,
    pub limit: u8,
    /// 混合の重みの学習率 (1/4)
    pub lr: i32,
    /// フレームの種類 (0: I / P、1: 参照される B、2: ほかの B)。混合の重みを使い分ける
    pub kind: usize,
    /// 付随情報のモデル
    pub side: crate::ppm::Ppm,
}

impl Model {
    /// 事前学習なしの初期状態。
    pub fn blank() -> Self {
        let (mut np, mut nw) = (0usize, 0usize);
        let mut base = vec![];
        let mut w = vec![];
        for (ctx, sel) in CLASSES {
            let mut b = [0usize; MAX_IN];
            for (i, s) in ctx.iter().enumerate() {
                b[i] = np;
                np += s;
            }
            base.push((b, nw));
            nw += sel * MAX_IN * KINDS;
            for _ in 0..*sel * KINDS {
                for i in 0..MAX_IN {
                    w.push(if i < ctx.len() { (65536.0 * 1.2 / ctx.len() as f32) as i32 } else { 0 });
                }
            }
        }
        let mut more = [0; CLASSES.len()];
        for &(c, s) in EXTRA {
            let c = c as usize;
            base[c].0[CLASSES[c].0.len() + more[c]] = np;
            more[c] += 1;
            np += s;
        }
        w.extend_from_within(..);
        Model { q: vec![32768; np], dual: false, p: vec![32768; np], n: vec![0; np], w, base, limit: 255, lr: 24, kind: 0, side: Default::default() }
    }

    /// 組み込みの事前学習済み状態 (静止画用)。
    pub fn pretrained() -> Self {
        static M: OnceLock<Model> = OnceLock::new();
        M.get_or_init(|| Self::builtin("FVC2_PRIOR", include_bytes!("prior.bin"))).clone()
    }

    /// 組み込みの事前学習済み状態 (最上位ブロックが 64x64 の動画用)。
    pub fn pretrained_video() -> Self {
        static M: OnceLock<Model> = OnceLock::new();
        M.get_or_init(|| Self::builtin("FVC2_VPRIOR", include_bytes!("prior_video.bin"))).clone()
    }

    fn builtin(env: &str, b: &[u8]) -> Self {
        let mut m = Model::blank();
        match std::env::var_os(env) {
            Some(path) => {
                if let Ok(b) = std::fs::read(path) {
                    m.load(&b);
                }
            }
            None => {
                m.load(b);
            }
        }
        if env == "FVC2_VPRIOR" { m.set_video() } else { m.set_runtime() }
        m
    }

    /// 動画: 1 つの動画の中で多くの観測が続くので、確率も重みもゆっくり適応させる。
    pub fn set_video(&mut self) {
        self.limit = 250;
        self.lr = 4;
        self.dual = true;
        self.q.clone_from(&self.p);
        self.n.iter_mut().for_each(|n| *n = (*n).min(80));
    }

    /// 事前学習の観測数を頭打ちにして、実行時にも画像へ適応できるようにする。
    pub fn set_runtime(&mut self) {
        self.limit = 60;
        self.lr = 8;
        for n in &mut self.n {
            *n = (*n).min(40);
        }
    }

    pub fn save(&self) -> Vec<u8> {
        let mut o = vec![];
        o.extend((self.p.len() as u32).to_le_bytes());
        o.extend((self.w.len() as u32 | 1 << 31).to_le_bytes());
        // 観測のない項目は連長でまとめる
        let mut i = 0;
        while i < self.p.len() {
            let mut z = 0;
            while i + z < self.p.len() && self.n[i + z] == 0 && z < 65535 {
                z += 1;
            }
            let mut r = 0;
            while i + z + r < self.p.len() && self.n[i + z + r] != 0 && r < 65535 {
                r += 1;
            }
            o.extend((z as u16).to_le_bytes());
            o.extend((r as u16).to_le_bytes());
            for j in i + z..i + z + r {
                o.extend(self.p[j].to_le_bytes());
                o.push(self.n[j]);
            }
            i += z + r;
        }
        for w in &self.w {
            o.extend((((*w).clamp(-8 * 65536, 8 * 65536 - 16) >> 4) as i32).to_le_bytes()[..3].iter());
        }
        o
    }

    pub fn load(&mut self, b: &[u8]) -> bool {
        let mut m = self.clone();
        if m.try_load(b).is_some() {
            *self = m;
            return true;
        }
        false
    }

    fn try_load(&mut self, b: &[u8]) -> Option<()> {
        // 構文要素が後から増えた場合は、先頭部分だけを読む
        let u = |k: usize| Some(u32::from_le_bytes(b.get(k..k + 4)?.try_into().ok()?) as usize);
        let (np, nw) = (u(0)?, u(4)? & 0x7fff_ffff);
        // 印がなければ、重みがフレームの種類で分かれていない古い形
        let dup = if u(4)? >> 31 == 0 { KINDS } else { 1 };
        if np > self.p.len() || nw * dup > self.w.len() {
            return None;
        }
        let (mut i, mut k) = (0usize, 8usize);
        while i < np {
            let z = u16::from_le_bytes([*b.get(k)?, *b.get(k + 1)?]) as usize;
            let r = u16::from_le_bytes([*b.get(k + 2)?, *b.get(k + 3)?]) as usize;
            k += 4;
            if z + r == 0 || i + z + r > np {
                return None;
            }
            i += z;
            for _ in 0..r {
                self.p[i] = u16::from_le_bytes([*b.get(k)?, *b.get(k + 1)?]);
                self.n[i] = *b.get(k + 2)?;
                k += 3;
                i += 1;
            }
        }
        for i in 0..nw {
            let v = i32::from_le_bytes([0, *b.get(k)?, *b.get(k + 1)?, *b.get(k + 2)?]) >> 8;
            for d in 0..dup {
                let j = if dup > 1 { (i / MAX_IN * dup + d) * MAX_IN + i % MAX_IN } else { i };
                self.w[j] = v << 4;
            }
            k += 3;
        }
        Some(())
    }

    #[inline]
    fn eval(&self, cls: Cls, ctx: &[u32], sel: u32, st: &mut [i32; MAX_IN]) -> (usize, u32) {
        let t = tab();
        let (b, wb) = &self.base[cls as usize];
        let wi = wb + (sel as usize * KINDS + self.kind) * MAX_IN;
        let mut s = 0i64;
        if self.dual {
            let k = self.second(cls, ctx);
            for (i, &c) in ctx.iter().enumerate() {
                debug_assert!((c as usize) < CLASSES[cls as usize].0.get(i).copied().unwrap_or(16384), "{cls:?} ctx {i} = {c}");
                let j = b[i] + c as usize;
                let v = t.stretch[(self.p[j] as usize + self.q[j] as usize) >> 5] as i32 * t.conf[self.n[j] as usize];
                st[i] = v;
                s += v as i64 * (self.w[wi + i] + self.w[k + i]) as i64;
            }
            let x = ((s >> 25) as i32).clamp(-2047, 2047);
            return (wi, t.squash[(x + 2048) as usize] as u32);
        }
        for (i, &c) in ctx.iter().enumerate() {
            debug_assert!((c as usize) < CLASSES[cls as usize].0.get(i).copied().unwrap_or(16384), "{cls:?} ctx {i} = {c}");
            let j = b[i] + c as usize;
            let v = t.stretch[(self.p[j] >> 4) as usize] as i32 * t.conf[self.n[j] as usize];
            st[i] = v;
            s += v as i64 * self.w[wi + i] as i64;
        }
        let x = ((s >> 24) as i32).clamp(-2047, 2047);
        (wi, t.squash[(x + 2048) as usize] as u32)
    }

    /// 2 組目の重みの位置。
    #[inline]
    fn second(&self, cls: Cls, ctx: &[u32]) -> usize {
        second(self.base[cls as usize].1, cls, ctx, self.kind) + self.w.len() / 2
    }

    /// ビット 1 の確率 (16 ビット)。
    #[inline]
    pub fn prob(&self, cls: Cls, ctx: &[u32], sel: u32) -> u32 {
        let mut st = [0; MAX_IN];
        self.eval(cls, ctx, sel, &mut st).1
    }

    #[inline]
    fn update(&mut self, cls: Cls, ctx: &[u32], wi: usize, st: &[i32; MAX_IN], p: u32, v: u32) {
        let t = tab();
        let err = (v << 16) as i32 - p as i32;
        let b = self.base[cls as usize].0;
        let k = self.second(cls, ctx);
        for (i, &c) in ctx.iter().enumerate() {
            let j = b[i] + c as usize;
            let dw = ((st[i] as i64 * err as i64 * self.lr as i64) >> 24) as i32;
            self.w[wi + i] += dw;
            let q = self.p[j] as i32;
            let n = self.n[j];
            let tgt = if v != 0 { 65535 } else { 0 };
            if self.dual {
                self.w[k + i] += dw;
                let f = self.q[j] as i32;
                self.q[j] = (f + (((tgt - f) as i64 * t.rate[n.min(16) as usize] as i64) >> 16) as i32).clamp(16, 65519) as u16;
            }
            self.p[j] = (q + (((tgt - q) as i64 * t.rate[n as usize] as i64) >> 16) as i32).clamp(16, 65519) as u16;
            if n < self.limit {
                self.n[j] = n + 1;
            }
        }
    }
}

/// 3 番目 (なければ最後) の文脈で選ぶ重みの、前半の並びでの位置。
#[inline]
fn second(base: usize, cls: Cls, ctx: &[u32], kind: usize) -> usize {
    base + (ctx[2.min(ctx.len() - 1)] as usize % CLASSES[cls as usize].1 * KINDS + kind) * MAX_IN
}

/// 構文の入出力。符号化・復号・符号量推定を同じ構文関数で行う。
pub trait Bits {
    fn bit(&mut self, cls: Cls, ctx: &[u32], sel: u32, v: u32) -> u32;
    /// 確率 (ビット 1、16 ビット) を直接与える。
    fn raw(&mut self, _p: u32, v: u32) -> u32 {
        v
    }
    /// 復号中か (値の引数は無視される)。
    fn is_dec(&self) -> bool {
        false
    }
}

pub struct Enc {
    pub m: Model,
    syms: Vec<(u16, u8)>,
    pub stat: [f64; CLASSES.len()],
    pub trace: Option<Trace>,
}

impl Enc {
    pub fn new(m: Model) -> Self {
        Enc { m, syms: vec![], stat: [0.0; CLASSES.len()], trace: None }
    }
    /// 付随情報を列の先頭に置く (解析の後で決まる静止画の経路用)。
    pub fn prepend(&mut self, b: &crate::ppm::Info) {
        let v = std::mem::take(&mut self.syms);
        crate::ppm::put_info(self, b);
        self.syms.extend(v);
    }
    pub fn finish(self) -> Vec<u8> {
        self.finish_with_model().0
    }
    pub fn finish_with_model(self) -> (Vec<u8>, Model) {
        // rANS は後入れ先出しなので逆順に符号化する。状態は [2^23, 2^31)
        let mut x: u32 = 1 << 23;
        let mut out = vec![];
        for &(p, v) in self.syms.iter().rev() {
            let p1 = p as u32;
            let (f, c) = if v != 0 { (p1, 0) } else { (65536 - p1, p1) };
            let lim = ((1u64 << 15) * f as u64) as u64; // ((2^23 >> 16) << 8) * f
            while x as u64 >= lim {
                out.push(x as u8);
                x >>= 8;
            }
            x = ((x / f) << 16) + (x % f) + c;
        }
        // 状態は先頭の 0 を省いて 3〜4 バイト
        out.extend([x as u8, (x >> 8) as u8, (x >> 16) as u8, (x >> 24) as u8]);
        out.reverse();
        // 末尾の 0 は復号器が補うので省略できる
        while out.last() == Some(&0) {
            out.pop();
        }
        (out, self.m)
    }
}

impl Bits for Enc {
    fn raw(&mut self, p: u32, v: u32) -> u32 {
        self.syms.push((p as u16, v as u8));
        self.stat[Cls::Filt as usize] += cost_of(p, v) as f64;
        v
    }
    #[inline]
    fn bit(&mut self, cls: Cls, ctx: &[u32], sel: u32, v: u32) -> u32 {
        let mut st = [0; MAX_IN];
        let (wi, p) = self.m.eval(cls, ctx, sel, &mut st);
        self.syms.push((p as u16, v as u8));
        if let Some(t) = &mut self.trace {
            t.push(cls, ctx, sel, v, self.m.kind);
        }
        self.stat[cls as usize] += cost_of(p, v) as f64;
        self.m.update(cls, ctx, wi, &st, p, v);
        v
    }
}

pub struct Dec<'a> {
    pub m: Model,
    d: &'a [u8],
    pos: usize,
    x: u32,
}

impl<'a> Dec<'a> {
    pub fn new(m: Model, d: &'a [u8]) -> Self {
        let mut s = Dec { m, d, pos: 0, x: 0 };
        for _ in 0..4 {
            s.x = (s.x << 8) | s.byte();
        }
        s
    }
    #[inline]
    fn byte(&mut self) -> u32 {
        let b = self.d.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b as u32
    }
    /// データの終わりを大きく越えて読んだか (壊れた入力の検出)。
    pub fn overrun(&self) -> bool {
        self.pos > self.d.len() + 64
    }
}

impl Dec<'_> {
    /// 確率 p (ビット 1) の 1 ビットを rANS の状態から取り出す。
    #[inline]
    fn take(&mut self, p: u32) -> u32 {
        let s = self.x & 0xffff;
        let v = (s < p) as u32;
        let (f, c) = if v != 0 { (p, 0) } else { (65536 - p, p) };
        self.x = f.wrapping_mul(self.x >> 16).wrapping_add(s).wrapping_sub(c);
        while self.x < 1 << 23 && self.pos <= self.d.len() + 64 {
            self.x = (self.x << 8) | self.byte();
        }
        v
    }
}

impl Bits for Dec<'_> {
    fn raw(&mut self, p: u32, _v: u32) -> u32 {
        self.take(p)
    }
    #[inline]
    fn bit(&mut self, cls: Cls, ctx: &[u32], sel: u32, _v: u32) -> u32 {
        let mut st = [0; MAX_IN];
        let (wi, p) = self.m.eval(cls, ctx, sel, &mut st);
        let v = self.take(p);
        self.m.update(cls, ctx, wi, &st, p, v);
        v
    }
    fn is_dec(&self) -> bool {
        true
    }
}

#[inline]
fn cost_of(p: u32, v: u32) -> f32 {
    let q = if v != 0 { p } else { 65536 - p };
    tab().bits[(q >> 4).min(4095) as usize]
}

/// 探索用に固定したモデル。ロジットを表引き済みにして高速に評価する。
#[derive(Clone)]
pub struct Frozen {
    sv: Arc<Vec<i32>>,
    w: Arc<Vec<i32>>,
    dual: bool,
    kind: usize,
    base: Vec<([usize; MAX_IN], usize)>,
    /// logit + 2048 -> 値 1 / 値 0 のビット数
    bits: Vec<[f32; 2]>,
}

impl Frozen {
    pub fn new(m: &Model) -> Self {
        let t = tab();
        Frozen {
            kind: m.kind,
            dual: m.dual,
            sv: Arc::new(m.p.iter().zip(&m.q).zip(&m.n).map(|((&p, &q), &n)| t.stretch[if m.dual { (p as usize + q as usize) >> 5 } else { p as usize >> 4 }] as i32 * t.conf[n as usize]).collect()),
            w: Arc::new(m.w.clone()),
            base: m.base.clone(),
            bits: t.squash.iter().map(|&p| [cost_of(p as u32, 0), cost_of(p as u32, 1)]).collect(),
        }
    }
    /// 別の種類のフレーム用。
    pub fn with_kind(&self, kind: usize) -> Self {
        Frozen { kind, ..self.clone() }
    }
    #[inline]
    pub fn cost(&self, cls: Cls, ctx: &[u32], sel: u32, v: u32) -> f32 {
        self.pair(cls, ctx, sel)[(v & 1) as usize]
    }
    /// 値 0 と値 1 の符号量。
    #[inline]
    pub fn pair(&self, cls: Cls, ctx: &[u32], sel: u32) -> [f32; 2] {
        let (b, wb) = &self.base[cls as usize];
        let w = &self.w[wb + (sel as usize * KINDS + self.kind) * MAX_IN..][..MAX_IN];
        let mut s = 0i64;
        if self.dual {
            let w2 = &self.w[self.w.len() / 2 + second(*wb, cls, ctx, self.kind)..][..MAX_IN];
            for (((&c, b), w), w2) in ctx.iter().zip(b).zip(w).zip(w2) {
                s += self.sv[b + c as usize] as i64 * (w + w2) as i64;
            }
            return self.bits[(((s >> 25) as i32).clamp(-2047, 2047) + 2048) as usize & 4095];
        }
        for ((&c, b), w) in ctx.iter().zip(b).zip(w) {
            s += self.sv[b + c as usize] as i64 * *w as i64;
        }
        self.bits[(((s >> 24) as i32).clamp(-2047, 2047) + 2048) as usize & 4095]
    }
}

/// 符号量の推定 (モデルは更新しない)。
pub struct Cost<'a> {
    pub m: &'a Frozen,
    pub c: f32,
}

impl Bits for Cost<'_> {
    fn raw(&mut self, p: u32, v: u32) -> u32 {
        self.c += cost_of(p, v);
        v
    }
    #[inline]
    fn bit(&mut self, cls: Cls, ctx: &[u32], sel: u32, v: u32) -> u32 {
        self.c += self.m.cost(cls, ctx, sel, v);
        v
    }
}

/// 学習用: 符号化したビット列の (種類, 文脈, 選択, 値) の記録。
#[derive(Clone, Default)]
pub struct Trace {
    v: Vec<u32>,
}

impl Trace {
    /// (種類 | 値 << 8 | フレームの種類 << 9 | 文脈の数 << 11 | 選択 << 16), 文脈... の並び
    pub fn words(&self) -> &[u32] {
        &self.v
    }
    fn push(&mut self, cls: Cls, ctx: &[u32], sel: u32, v: u32, kind: usize) {
        self.v.push((cls as u32) | v << 8 | (kind as u32) << 9 | (ctx.len() as u32) << 11 | sel << 16);
        self.v.extend(ctx);
    }
}

impl Model {
    /// 種類 0 の重みを、ほかの種類にも写す。
    pub fn share(&mut self) {
        for w in self.w.chunks_exact_mut(KINDS * MAX_IN) {
            let (a, b) = w.split_at_mut(MAX_IN);
            b.chunks_exact_mut(MAX_IN).for_each(|b| b.copy_from_slice(a));
        }
    }

    /// 動画用の学習を始める (2 組の重み)。
    pub fn set_dual(&mut self) {
        self.dual = true;
    }

    /// `split`: 重みをフレームの種類ごとに学習する。
    pub fn replay(&mut self, t: &Trace, split: bool) {
        let mut i = 0;
        while i < t.v.len() {
            let h = t.v[i];
            let cls = ALL[(h & 255) as usize];
            let n = (h >> 11 & 7) as usize;
            let ctx = &t.v[i + 1..i + 1 + n];
            self.kind = if split { (h >> 9 & 3) as usize } else { 0 };
            let mut st = [0; MAX_IN];
            let (wi, p) = self.eval(cls, ctx, h >> 16, &mut st);
            self.update(cls, ctx, wi, &st, p, (h >> 8) & 1);
            i += 1 + n;
        }
    }
}

const ALL: [Cls; CLASSES.len()] = [
    Cls::Split, Cls::Mode, Cls::Angle, Cls::CMode, Cls::Tx, Cls::Bands, Cls::K, Cls::Zero, Cls::Mag, Cls::Sign, Cls::Inter, Cls::Mvd, Cls::Filt, Cls::Blend, Cls::Mode2, Cls::Angle2, Cls::Tool, Cls::Lattice, Cls::Line,
];
