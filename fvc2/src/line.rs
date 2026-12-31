//! 線画系の予測。1 本の線を、横・縦の位置と強さの多項式で表し、予測に足す (DCT の残差と同時に使える)。
//! 位置は、線に沿った座標 t の 2 次式 (向き・ずれ・曲がり)、強さは t の 1 次式。断面は 3 通りの太さの線と、段差。
use crate::entropy::{Bits, Cls};

/// 1 ブロックの線の最大数
pub const MAX: usize = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line {
    /// 向き: 0..32 (π / 32 刻み)
    pub dir: u8,
    /// 中心からのずれ: -47..=47 (大きさ x 3 / 128 画素の刻み)
    pub off: i8,
    /// 曲がり: -3..=3
    pub bend: i8,
    /// 強さ: -31..=31 (0 以外)
    pub amp: i8,
    /// 線に沿った強さの変化: -3..=3
    pub fade: i8,
    /// 断面: 0..3 線 (半幅 1.5, 3, 6 画素)、3 段差
    pub kind: u8,
}

/// cos, sin (1/1024)
const DIR: [(i32, i32); 32] = [
    (1024, 0), (1019, 100), (1004, 200), (980, 297), (946, 392), (903, 483), (851, 569), (792, 650), (724, 724), (650, 792), (569, 851), (483, 903), (392, 946), (297, 980), (200, 1004), (100, 1019),
    (0, 1024), (-100, 1019), (-200, 1004), (-297, 980), (-392, 946), (-483, 903), (-569, 851), (-650, 792), (-724, 724), (-792, 650), (-851, 569), (-903, 483), (-946, 392), (-980, 297), (-1004, 200), (-1019, 100),
];

/// 断面。`d`: 線からの距離 (1/16 画素)。値は 1/256
#[inline]
fn profile(kind: u8, d: i32) -> i32 {
    if kind == 3 {
        // 12 画素で消える段差
        let a = d.abs();
        return if a >= 192 { 0 } else { d.clamp(-16, 16) * (192 - a) / 12 };
    }
    let r = 24 << kind;
    if d.abs() >= r {
        return 0;
    }
    let k = 256 - 256 * d * d / (r * r);
    k * k >> 8
}

/// 強さ 1 の線の形 (1/256)。`f(画素の番号, 値)`
fn shape(l: &Line, w: usize, h: usize, mut f: impl FnMut(usize, i32)) {
    let s = w.max(h) as i32;
    let (c, n) = DIR[l.dir as usize & 31];
    // 1/16 画素単位のずれ
    let off = l.off as i32 * s * 3 / 8;
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            // 中心からの距離の 2 倍
            let (a, b) = (2 * x + 1 - w as i32, 2 * y + 1 - h as i32);
            let r = (a * c + b * n) >> 7;
            let t = (b * c - a * n) >> 7;
            let d = r - off - l.bend as i32 * (t * t / (s * 16)) / 4;
            let p = profile(l.kind, d);
            if p != 0 {
                let k = (32 + l.fade as i32 * t / (2 * s)).clamp(0, 64);
                f((y * w as i32 + x) as usize, p * k >> 5);
            }
        }
    }
}

/// 強さの刻み (1/16 画素値)。
fn unit(st: i32) -> i32 {
    (st / 8).clamp(8, 512)
}

/// 予測に線を足す。`st`: 量子化幅
pub fn draw(l: &Line, w: usize, h: usize, st: i32, p: &mut [i32]) {
    let a = l.amp as i32 * unit(st);
    shape(l, w, h, |i, v| p[i] = (p[i] + ((a * v + 2048) >> 12)).clamp(0, crate::frame::MAXV));
}

/// 線の並びの構文。`c`: 予測の種類
pub fn code<S: Bits>(s: &mut S, sz: u32, c: u32, v: &[Line]) -> Vec<Line> {
    let mut o: Vec<Line> = vec![];
    while o.len() < MAX {
        let k = o.len();
        if s.bit(Cls::Line, &[c + 8 * k as u32, 32 + sz + 16 * k as u32], k as u32, (v.len() > k) as u32) == 0 {
            break;
        }
        let l = v.get(k).copied().unwrap_or_default();
        let mut tree = |bits: u32, base: u32, v: i32, g: u32| {
            let mut n = 1;
            for i in (0..bits).rev() {
                n = n << 1 | s.bit(Cls::Line, &[base + n, base + 512 * (g > 0) as u32 + n], 2 + (bits - 1 - i).min(3), (v as u32) >> i & 1);
            }
            n as i32 - (1 << bits)
        };
        let kind = tree(2, 64, l.kind as i32, 0) as u8;
        let dir = tree(5, 128, l.dir as i32, 0) as u8;
        let off = (tree(7, 160, l.off as i32 + 64, 0) - 64).clamp(-47, 47) as i8;
        let bend = (tree(3, 72, l.bend as i32 + 4, 0) - 4).clamp(-3, 3) as i8;
        let fade = (tree(3, 80, l.fade as i32 + 4, 0) - 4).clamp(-3, 3) as i8;
        let amp = (tree(6, 320, l.amp as i32 + 32, 0) - 32).clamp(-31, 31) as i8;
        o.push(Line { dir, off, bend, amp, fade, kind });
    }
    o
}

/// 残差に最も合う線。向きごとに残差を投影し、断面との相関の最も強いずれを求めてから、曲がりと強さを最小二乗で合わせる。
pub fn fit(w: usize, h: usize, res: &[i32], st: i32) -> Option<Line> {
    let s = w.max(h);
    let mut best = (0.0f32, Line::default());
    let nb = 2 * s; // 投影の箱 (1 画素)
    let step = if s > 32 { 2 } else { 1 };
    let tot: i64 = res.iter().map(|&v| (v * v) as i64).sum();
    // 勾配の向きのそろい方から線の向きを直接求める。そろっていなければ線ではない
    let (mut gx, mut gy, mut gz) = (0f32, 0f32, 0f32);
    for (a, b) in res.chunks_exact(w).zip(res[w..].chunks_exact(w)) {
        for x in 0..w - 1 {
            let (u, v) = (a[x + 1] - a[x] + b[x + 1] - b[x], b[x] - a[x] + b[x + 1] - a[x + 1]);
            gx += (u * u) as f32;
            gy += (v * v) as f32;
            gz += (u * v) as f32;
        }
    }
    if (gx - gy).hypot(2.0 * gz) < 0.35 * (gx + gy) {
        return None;
    }
    let mid = (0.5 * (2.0 * gz).atan2(gx - gy) / std::f32::consts::PI * 32.0).round() as i32;
    for dir in (mid - 2..=mid + 2).map(|d| d.rem_euclid(32) as usize) {
        let (c, n) = DIR[dir];
        let (mut a, mut k) = (vec![0f32; nb], vec![0f32; nb]);
        for y in (0..h).step_by(step) {
            for x in (0..w).step_by(step) {
                let r = ((2 * x + 1) as i32 - w as i32) * c + ((2 * y + 1) as i32 - h as i32) * n;
                let b = ((r >> 11) + s as i32).clamp(0, nb as i32 - 1) as usize;
                a[b] += res[y * w + x] as f32;
                k[b] += 1.0;
            }
        }
        for kind in 0..4u8 {
            let rad = [2, 3, 6, 12][kind as usize];
            let g: Vec<f32> = (-rad..=rad).map(|d| profile(kind, d * 16) as f32).collect();
            for b in (s / 4..nb - s / 4).step_by(1 + (s > 16) as usize) {
                let (mut xy, mut yy) = (0.0, 0.0);
                for (i, g) in g.iter().enumerate() {
                    let j = b as i32 + i as i32 - rad;
                    if j >= 0 && j < nb as i32 {
                        xy += g * a[j as usize];
                        yy += g * g * k[j as usize];
                    }
                }
                let v = xy * xy / (yy + 1.0) * (step * step) as f32;
                if v > best.0 {
                    let o = ((b as i32 - s as i32) * 16 + 8) * 8 / (3 * s as i32);
                    best = (v, Line { dir: dir as u8, off: o.clamp(-47, 47) as i8, kind, ..Line::default() });
                }
            }
        }
    }
    // 残差のうち 2 割以上を説明できないなら使わない
    if best.0 < 0.2 * tot as f32 {
        return None;
    }
    let u = unit(st) as f32 / 16.0;
    let eval = |l: &Line| -> (f32, i8) {
        let (mut xy, mut yy) = (0f32, 0f32);
        shape(l, w, h, |i, v| {
            xy += (v * res[i]) as f32;
            yy += (v * v) as f32;
        });
        let (xy, yy) = (xy / 256.0, yy / 65536.0);
        if yy < 0.5 {
            return (0.0, 0);
        }
        let a = (xy / yy / u).round().clamp(-31.0, 31.0);
        (2.0 * a * u * xy - a * a * u * u * yy, a as i8)
    };
    let mut l = best.1;
    let mut g = eval(&l);
    // 曲がった線は投影がぼけるので、曲がりとずれの組を粗く調べてから降りる
    for (bend, d) in [(2, 0), (2, -4), (2, 4), (-2, 0), (-2, 4), (-2, -4)] {
        for kind in [best.1.kind, best.1.kind.saturating_sub(1)] {
            let t = Line { bend, off: (best.1.off + d).clamp(-47, 47), kind, ..best.1 };
            let e = eval(&t);
            if e.0 > g.0 {
                (g, l) = (e, t);
            }
        }
    }
    for _ in 0..4 {
        let l0 = l;
        for d in [-2i8, -1, 1, 2] {
            for k in 0..6 {
                let mut t = l;
                match k {
                    0 => t.off = (t.off + d).clamp(-47, 47),
                    1 => t.dir = (t.dir as i8 + d).rem_euclid(32) as u8,
                    2 => t.bend = (t.bend + d).clamp(-3, 3),
                    // 曲げると線の平均の位置も動くので、ずれで打ち消す
                    4 => (t.bend, t.off) = ((t.bend + d).clamp(-3, 3), (t.off - d).clamp(-47, 47)),
                    3 => t.kind = (t.kind as i8 + d).clamp(0, 3) as u8,
                    _ => t.fade = (t.fade + d).clamp(-3, 3),
                }
                let e = eval(&t);
                if e.0 > g.0 {
                    (g, l) = (e, t);
                }
            }
        }
        if l == l0 {
            break;
        }
    }
    l.amp = g.1;
    (l.amp != 0).then_some(l)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 描いた線を残差から見つけられる。
    #[test]
    fn finds_drawn_line() {
        for l in [Line { dir: 5, off: 8, bend: 1, amp: 14, fade: 0, kind: 1 }, Line { dir: 20, off: -12, bend: 0, amp: -20, fade: 1, kind: 3 }] {
            for (w, h) in [(16, 16), (32, 16), (64, 64)] {
                let mut p = vec![512; w * h];
                draw(&l, w, h, 400, &mut p);
                let r: Vec<i32> = p.iter().map(|v| v - 512).collect();
                let f = fit(w, h, &r, 400).unwrap();
                let mut q = vec![512; w * h];
                draw(&f, w, h, 400, &mut q);
                let e = |a: &[i32]| a.iter().map(|v| v * v).sum::<i32>() as f32;
                let d: Vec<i32> = p.iter().zip(&q).map(|(a, b)| a - b).collect();
                assert!(e(&d) < 0.25 * e(&r), "{l:?} {f:?} {w}x{h}: {} of {}", e(&d), e(&r));
            }
        }
    }
}
