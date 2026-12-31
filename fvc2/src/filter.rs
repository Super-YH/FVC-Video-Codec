//! フィルター系: デブロックとデリンギングを 1 つで兼ねる、小さな学習済み畳み込みフィルター。
//! 係数は学習画像だけから求めた固定値で、計算はすべて整数 (環境やスレッド数で結果が変わらない)。
use crate::frame::{Frame, MAXV};
use crate::model::Units;
use std::sync::OnceLock;

const NIN: usize = 10;
const NOUT: usize = 6;
/// 中間値の小数ビット。
const AQ: u32 = 10;
/// 重みの小数ビット。
const WQ: u32 = 12;

struct Conv {
    ni: usize,
    no: usize,
    w: Vec<i16>, // no * ni * 9
    b: Vec<i32>, // 小数 AQ + WQ
}

struct Net {
    layers: Vec<Conv>,
}

/// 学習済み係数: [u16 チャンネル数, u16 段数, 層ごとに重み i16 とバイアス i32]
fn net() -> Option<&'static Net> {
    static N: OnceLock<Option<Net>> = OnceLock::new();
    N.get_or_init(|| match std::env::var_os("FVC2_FILTER") {
        Some(p) => parse(&std::fs::read(p).ok()?),
        None => parse(include_bytes!("filter.bin")),
    })
    .as_ref()
}

fn parse(d: &[u8]) -> Option<Net> {
    let g = |i: usize| Some(i16::from_le_bytes([*d.get(i)?, *d.get(i + 1)?]));
    let (c, n) = (g(0)? as usize, g(2)? as usize);
    let mut k = 4;
    let mut layers = vec![];
    for l in 0..2 * n + 2 {
        let ni = if l == 0 { NIN } else { c };
        let no = if l == 2 * n + 1 { NOUT } else { c };
        let mut w = Vec::with_capacity(ni * no * 9);
        for _ in 0..ni * no * 9 {
            w.push(g(k)?);
            k += 2;
        }
        let mut b = vec![];
        for _ in 0..no {
            b.push(i32::from_le_bytes([*d.get(k)?, *d.get(k + 1)?, *d.get(k + 2)?, *d.get(k + 3)?]));
            k += 4;
        }
        layers.push(Conv { ni, no, w, b });
    }
    Some(Net { layers })
}

pub fn available() -> bool {
    net().is_some()
}

/// 端を 1 画素延長した平面の並び。
struct Maps {
    s: usize, // 行の幅 = w + 2
    n: usize, // 1 チャンネルの要素数
    v: Vec<i16>,
}

impl Maps {
    fn new(c: usize, w: usize, h: usize) -> Self {
        let s = w + 2;
        Maps { s, n: s * (h + 2), v: vec![0; c * s * (h + 2)] }
    }
}

fn extend(p: &mut [i16], s: usize) {
    let h = p.len() / s;
    for y in 1..h - 1 {
        p[y * s] = p[y * s + 1];
        p[y * s + s - 1] = p[y * s + s - 2];
    }
    p.copy_within(s..2 * s, 0);
    p.copy_within((h - 2) * s..(h - 1) * s, (h - 1) * s);
}

#[inline(always)]
fn axpy_body(acc: &mut [i32], a: &[i16], b: &[i16], c: &[i16], w: [i32; 3]) {
    let n = acc.len();
    let (a, b, c) = (&a[..n], &b[..n], &c[..n]);
    for i in 0..n {
        acc[i] = acc[i]
            .wrapping_add(a[i] as i32 * w[0])
            .wrapping_add(b[i] as i32 * w[1])
            .wrapping_add(c[i] as i32 * w[2]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(acc: &mut [i32], a: &[i16], b: &[i16], c: &[i16], w: [i32; 3]) {
    axpy_body(acc, a, b, c, w)
}

#[inline]
fn axpy(acc: &mut [i32], a: &[i16], b: &[i16], c: &[i16], w: [i32; 3]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: 直前に AVX2 の有無を確かめている
        return unsafe { axpy_avx2(acc, a, b, c, w) };
    }
    axpy_body(acc, a, b, c, w)
}

fn conv(l: &Conv, x: &Maps, w: usize, h: usize, relu: bool, add: Option<&Maps>) -> Maps {
    let mut o = Maps::new(l.no, w, h);
    let (s, n) = (o.s, o.n);
    let nt = std::thread::available_parallelism().map_or(1, |n| n.get()).min(l.no);
    let per = l.no.div_ceil(nt);
    std::thread::scope(|sc| {
        for (t, out) in o.v.chunks_mut(per * n).enumerate() {
            sc.spawn(move || {
                let mut acc = vec![0i32; w];
                for (i, p) in out.chunks_mut(n).enumerate() {
                    let c = t * per + i;
                    for y in 1..=h {
                        acc.fill(l.b[c].wrapping_add(1 << (WQ - 1)));
                        for k in 0..l.ni {
                            let q = &x.v[k * n..(k + 1) * n];
                            for r in 0..3 {
                                let g = &l.w[(c * l.ni + k) * 9 + r * 3..][..3];
                                let row = &q[(y + r - 1) * s..(y + r) * s];
                                axpy(&mut acc, row, &row[1..], &row[2..], [g[0] as i32, g[1] as i32, g[2] as i32]);
                            }
                        }
                        let d = &mut p[y * s + 1..y * s + 1 + w];
                        match add {
                            Some(a) => {
                                let a = &a.v[c * n + y * s + 1..][..w];
                                for i in 0..w {
                                    d[i] = ((acc[i] >> WQ) + a[i] as i32).clamp(-32767, 32767) as i16;
                                }
                            }
                            None => {
                                let lo = if relu { 0 } else { -32767 };
                                for i in 0..w {
                                    d[i] = (acc[i] >> WQ).clamp(lo, 32767) as i16;
                                }
                            }
                        }
                    }
                    extend(p, s);
                }
            });
        }
    });
    o
}

/// 復元画像全体に掛ける。大きさは 8 の倍数。
pub fn apply(f: &Frame, un: &Units, qp: i32) -> Option<Frame> {
    let net = net()?;
    let (w, h) = (f.p[1].w, f.p[1].h);
    let mut x = Maps::new(NIN, w, h);
    let (s, n) = (x.s, x.n);
    for y in 0..h {
        for i in 0..w {
            let u = &un.v[y / 4 * un.w + i / 4];
            let (bw, bh) = (1usize << (u.lw - 1), 1usize << (u.lh - 1));
            let (px, py) = (i % bw, y % bh);
            let ev = (px == 0 && i > 0) || (px == bw - 1 && i + 1 < w);
            let eh = (py == 0 && y > 0) || (py == bh - 1 && y + 1 < h);
            let l = |a: usize, b: usize| (f.p[0].at(2 * i + a, 2 * y + b) - 512) * 4;
            let one = 1 << AQ;
            let v = [
                l(0, 0), l(1, 0), l(0, 1), l(1, 1),
                (f.p[1].at(i, y) - 512) * 4,
                (f.p[2].at(i, y) - 512) * 4,
                (qp - 640) * 8,
                if ev { one } else { 0 },
                if eh { one } else { 0 },
                if u.nb[0] > 0 { one } else { 0 },
            ];
            for (c, v) in v.iter().enumerate() {
                x.v[c * n + (y + 1) * s + i + 1] = *v as i16;
            }
        }
    }
    for c in x.v.chunks_mut(n) {
        extend(c, s);
    }
    let k = net.layers.len();
    let mut a = conv(&net.layers[0], &x, w, h, true, None);
    for p in net.layers[1..k - 1].chunks(2) {
        let b = conv(&p[0], &a, w, h, true, None);
        a = conv(&p[1], &b, w, h, false, Some(&a));
    }
    let r = conv(&net.layers[k - 1], &a, w, h, false, None);
    let mut o = f.clone();
    for y in 0..h {
        for i in 0..w {
            // 出力は画素値 / 32 (小数 AQ)
            let g = |c: usize| (r.v[c * n + (y + 1) * s + i + 1] as i32 + 16) >> 5;
            let fw = f.p[0].w;
            for c in 0..4 {
                let p = &mut o.p[0].v[(2 * y + c / 2) * fw + 2 * i + c % 2];
                *p = (*p as i32 + g(c)).clamp(0, MAXV) as i16;
            }
            for c in 0..2 {
                let p = &mut o.p[1 + c].v[y * w + i];
                *p = (*p as i32 + g(4 + c)).clamp(0, MAXV) as i16;
            }
        }
    }
    Some(o)
}
