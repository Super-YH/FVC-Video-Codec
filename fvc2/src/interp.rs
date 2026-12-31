//! 中間フレーム: 前後の復元フレームの間を、復号器でも同じ手順で動きを求めてつなぎ、追加の参照にする。
//! 動きは「前のフレームから後のフレームへの直線」とみなし、両側の画素が合うように縮小画像から順に求める。
//! 復号器が自分で求めるので、動きの情報を送らずに済む。すべて整数演算。
use crate::fast::{half_size, par_chunks};
use crate::frame::{Frame, MAXV};
use crate::predict::{interp, sad, RefPic, RefPlane, LZ16};

/// ブロックの間隔
const B: usize = 8;
/// 誤差を比べる窓と、重ね合わせの窓
const W: usize = 16;
type Mv = (i32, i32);

/// 時間の位置: 前のフレームから d0、後のフレームまで d1。
#[derive(Clone, Copy)]
struct Time {
    d0: i32,
    d1: i32,
}

impl Time {
    /// 全体の動き t を、前と後のフレームでの位置のずれに分ける (差は必ず t になる)。
    #[inline]
    fn split(self, t: i32) -> (i32, i32) {
        let a = -(2 * t * self.d0 + self.d0 + self.d1).div_euclid(2 * (self.d0 + self.d1));
        (a, t + a)
    }
}

struct Level {
    a: RefPlane,
    b: RefPlane,
    bw: usize,
    bh: usize,
}

impl Level {
    /// 画素単位の動き t の誤差。
    fn cost(&self, bx: usize, by: usize, t: Mv, tm: Time) -> i32 {
        let (x, y) = ((bx * B) as i32 - 4, (by * B) as i32 - 4);
        let ((ax, cx), (ay, cy)) = (tm.split(t.0), tm.split(t.1));
        let (p, q) = (self.a.off(x + ax, y + ay, W, W), self.b.off(x + cx, y + cy, W, W));
        sad(&self.a.v[p..], self.a.s, &self.b.v[q..], self.b.s, W, W) as i32
    }
}

/// 動きの滑らかさの重み (窓の画素数あたりの誤差 / 画素)。
const SMOOTH: i32 = 128;

fn dist(a: Mv, b: Mv) -> i32 {
    ((a.0 - b.0).abs() + (a.1 - b.1).abs()).min(24)
}

/// 候補から始めて、誤差の下がる方向へ 1 画素ずつ動かす。`p`: 周囲から予想される動き
fn descend(l: &Level, bx: usize, by: usize, tm: Time, cand: &[Mv], p: Mv, steps: usize) -> Mv {
    let mut best = (i32::MAX, (0, 0));
    let mut seen: Vec<Mv> = Vec::with_capacity(32);
    let mut eval = |t: Mv, best: &mut (i32, Mv)| {
        if !seen.contains(&t) {
            seen.push(t);
            let c = l.cost(bx, by, t, tm) + SMOOTH * dist(t, p) + 16 * (t.0.abs() + t.1.abs()).min(8);
            if c < best.0 {
                *best = (c, t);
            }
        }
    };
    for &t in cand {
        eval(t, &mut best);
    }
    for _ in 0..steps {
        let c = best.1;
        for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            eval((c.0 + d.0, c.1 + d.1), &mut best);
        }
        if best.1 == c {
            break;
        }
    }
    best.1
}

fn median(v: &mut [i32]) -> i32 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// 周囲 3x3 の動き (端は繰り返す)。
fn around(f: &[Mv], bw: usize, bh: usize, x: usize, y: usize) -> [Mv; 9] {
    std::array::from_fn(|i| {
        let (dx, dy) = (i % 3, i / 3);
        f[(y + dy).saturating_sub(1).min(bh - 1) * bw + (x + dx).saturating_sub(1).min(bw - 1)]
    })
}

fn mid(v: &[Mv; 9]) -> Mv {
    (median(&mut v.map(|m| m.0)), median(&mut v.map(|m| m.1)))
}

/// 縮小画像から順に求めた、8x8 ごとの動き (画素単位、前から後へ)。
/// `seed`: 後のフレームが持っていた動き (16x16 ごと) から作った候補
fn field(a: &crate::frame::Plane, b: &crate::frame::Plane, tm: Time, seed: Option<(usize, Vec<Mv>)>) -> (usize, usize, Vec<Mv>) {
    let mut pyr = vec![(a.clone(), b.clone())];
    while pyr.len() < 4 && pyr.last().unwrap().0.w.min(pyr.last().unwrap().0.h) >= 48 {
        let l = pyr.last().unwrap();
        pyr.push((half_size(&l.0), half_size(&l.1)));
    }
    let mut up: Option<(usize, usize, Vec<Mv>)> = None;
    for (k, (a, b)) in pyr.iter().enumerate().rev() {
        let l = Level { a: RefPlane::new(a, 40), b: RefPlane::new(b, 40), bw: a.w.div_ceil(B), bh: a.h.div_ceil(B) };
        let (bw, bh) = (l.bw, l.bh);
        let mut f = vec![(0, 0); bw * bh];
        par_chunks(&mut f, bw, |by, r| {
            for (bx, o) in r.iter_mut().enumerate() {
                let mut c: Vec<Mv> = vec![(0, 0)];
                let mut p = (0, 0);
                match &up {
                    None => {
                        // 最も粗い段は広く調べる
                        for y in (-9..=9).step_by(3) {
                            c.extend((-12..=12).step_by(3).map(|x| (x, y)));
                        }
                    }
                    Some((uw, uh, u)) => {
                        let n = around(u, *uw, *uh, (bx / 2).min(uw - 1), (by / 2).min(uh - 1)).map(|m| (2 * m.0, 2 * m.1));
                        p = mid(&n);
                        c.extend([n[4], n[1], n[3], n[5], n[7], p]);
                    }
                }
                if let Some((sw, s)) = seed.as_ref().filter(|_| k == 0) {
                    if let Some(&m) = s.get(by / 2 * sw + bx / 2) {
                        c.push(m);
                    }
                }
                *o = descend(&l, bx, by, tm, &c, p, if up.is_none() { 4 } else { 6 });
            }
        });
        // 周囲の動きの方が合うなら置き換える
        for _ in 0..2 {
            let g = f.clone();
            par_chunks(&mut f, bw, |by, r| {
                for (bx, o) in r.iter_mut().enumerate() {
                    let n = around(&g, bw, bh, bx, by);
                    if n.iter().any(|m| *m != n[4]) {
                        *o = descend(&l, bx, by, tm, &n, mid(&n), 1);
                    }
                }
            });
        }
        up = Some((bw, bh, f));
    }
    up.unwrap()
}

/// 1/16 画素の位置の W x W (色差は 8 x 8) の画素。
fn fetch(r: &RefPlane, x: i32, y: i32, n: usize, m: Mv, t: &mut Vec<i32>, o: &mut Vec<i32>) {
    let p = r.off(x + (m.0 >> 4), y + (m.1 >> 4), n, n);
    interp(&r.v[p - 2 * r.s - 2..], r.s, n, n, &LZ16[(m.0 & 15) as usize], &LZ16[(m.1 & 15) as usize], 12, t, o);
}

/// 勾配から求めた、2 つの画像の差を最も減らす動きの変化 (1/16 画素)。
fn slope(p: &[i32], q: &[i32]) -> Option<Mv> {
    let (mut a, mut b, mut c, mut d, mut e) = (0i64, 0i64, 0i64, 0i64, 0i64);
    for y in 1..W - 1 {
        for x in 1..W - 1 {
            let i = y * W + x;
            let g = |k: usize| p[i + k] + q[i + k] - p[i - k] - q[i - k];
            // 勾配の 4 倍
            let (u, v, w) = (g(1) as i64, g(W) as i64, (p[i] - q[i]) as i64);
            a += u * u;
            b += u * v;
            c += v * v;
            d += u * w;
            e += v * w;
        }
    }
    // 模様のない所で動きすぎないようにする
    let k = 16 * (W * W) as i64;
    (a, c) = (a + k, c + k);
    let det = a * c - b * b;
    if det <= 0 {
        return None;
    }
    Some((div(d, c, e, b, det), div(e, a, d, b, det))).filter(|m| *m != (0, 0))
}

/// 64 (a b - c d) / det を ±1 画素に制限したもの。
fn div(a: i64, b: i64, c: i64, d: i64, det: i64) -> i32 {
    (64 * (a as i128 * b as i128 - c as i128 * d as i128) / det as i128).clamp(-16, 16) as i32
}

/// 前のフレーム `a` と後のフレーム `b` の間の、a から d0、b まで d1 離れた時刻のフレーム。
/// `seed`: b の動き場 (1/4 画素、16x16 ごと) とその参照までの距離。
/// 戻り値の動きは、16x16 ごとの前のフレームへの動き (1/4 画素)。
pub fn between(a: (&Frame, &RefPic), b: (&Frame, &RefPic), d0: i32, d1: i32, seed: Option<(&[(i16, i16)], i32)>) -> (Frame, Vec<(i16, i16)>) {
    let tm = Time { d0, d1 };
    let (w, h) = (a.0.p[0].w, a.0.p[0].h);
    let sw = w.div_ceil(16);
    let seed = seed.filter(|s| s.1 > 0 && !s.0.is_empty()).map(|(m, d)| {
        let f = |v: i16| -(v as i32 * (d0 + d1) / d + 2 >> 2);
        (sw, m.iter().map(|m| (f(m.0), f(m.1))).collect())
    });
    let (bw, bh, f) = field(&a.0.p[0], &b.0.p[0], tm, seed);
    struct Block {
        v: Mv,
        p: [i16; W * W],
        c: [[i16; 64]; 2],
    }
    let mut bl: Vec<Block> = (0..bw * bh).map(|_| Block { v: (0, 0), p: [0; W * W], c: [[0; 64]; 2] }).collect();
    par_chunks(&mut bl, bw, |by, r| {
        let (mut t, mut p, mut q) = (vec![], vec![], vec![]);
        for (bx, o) in r.iter_mut().enumerate() {
            let (x, y) = ((bx * B) as i32 - 4, (by * B) as i32 - 4);
            let mut m = f[by * bw + bx];
            m = (16 * m.0, 16 * m.1);
            let mut best = u32::MAX;
            for k in 0..3 {
                let ((ax, cx), (ay, cy)) = (tm.split(m.0), tm.split(m.1));
                fetch(&a.1.p[0], x, y, W, (ax, ay), &mut t, &mut p);
                fetch(&b.1.p[0], x, y, W, (cx, cy), &mut t, &mut q);
                let s: u32 = p.iter().zip(&q).map(|(p, q)| p.abs_diff(*q)).sum();
                if s >= best {
                    break;
                }
                best = s;
                o.v = m;
                for ((o, p), q) in o.p.iter_mut().zip(&p).zip(&q) {
                    *o = ((p + q + 1) >> 1) as i16;
                }
                if k == 2 || s < (W * W) as u32 {
                    break;
                }
                let Some(d) = slope(&p, &q) else { break };
                m = (m.0 + d.0, m.1 + d.1);
            }
            let ((ax, cx), (ay, cy)) = (tm.split(o.v.0), tm.split(o.v.1));
            for pl in 0..2 {
                fetch(&a.1.p[pl + 1], x / 2, y / 2, 8, ((ax + 1) >> 1, (ay + 1) >> 1), &mut t, &mut p);
                fetch(&b.1.p[pl + 1], x / 2, y / 2, 8, ((cx + 1) >> 1, (cy + 1) >> 1), &mut t, &mut q);
                for ((o, p), q) in o.c[pl].iter_mut().zip(&p).zip(&q) {
                    *o = ((p + q + 1) >> 1) as i16;
                }
            }
        }
    });
    // 窓を重ねて合わせる
    let mut o = Frame::new(w, h);
    for (pl, o) in o.p.iter_mut().enumerate() {
        let s = if pl == 0 { B } else { B / 2 };
        let n = 2 * s;
        let win = |i: usize| (2 * i.min(n - 1 - i) + 1) as i32;
        let ow = o.w;
        par_chunks(&mut o.v, ow * s, |k, r| {
            for (j, r) in r.chunks_exact_mut(ow).enumerate() {
                let y = k * s + j;
                // この画素を含む窓は縦横に 2 つずつ
                let up = (y + s / 2) / s;
                for (x, o) in r.iter_mut().enumerate() {
                    let left = (x + s / 2) / s;
                    // 端では 2 つの窓が同じブロックになるので、重みを半分ずつにする
                    let mut v = 0;
                    for by in [up.saturating_sub(1), up.min(bh - 1)] {
                        for bx in [left.saturating_sub(1), left.min(bw - 1)] {
                            let b = &bl[by * bw + bx];
                            let (i, j) = (x + s / 2 - bx * s, y + s / 2 - by * s);
                            let (i, j) = (i.min(n - 1), j.min(n - 1));
                            let p = if pl == 0 { b.p[j * n + i] } else { b.c[pl - 1][j * n + i] } as i32;
                            let wx = if left == 0 || left >= bw { s as i32 } else { win(i) };
                            let wy = if up == 0 || up >= bh { s as i32 } else { win(j) };
                            v += p * wx * wy;
                        }
                    }
                    let q = (4 * s * s) as i32;
                    *o = ((v + q / 2) / q).clamp(0, MAXV) as i16;
                }
            }
        });
    }
    let mv = (0..h.div_ceil(16))
        .flat_map(|y| (0..sw).map(move |x| (x, y)))
        .map(|(x, y)| {
            let v = bl[(2 * y).min(bh - 1) * bw + (2 * x).min(bw - 1)].v;
            let g = |t: i32| ((tm.split(t).0 + 2) >> 2).clamp(-4000, 4000) as i16;
            (g(v.0), g(v.1))
        })
        .collect();
    (o, mv)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tex(dx: i32, dy: i32) -> Frame {
        let mut f = Frame::new(128, 96);
        for pl in 0..3 {
            let c = (pl > 0) as i32;
            let p = &mut f.p[pl];
            for i in 0..p.v.len() {
                let (x, y) = (((i % p.w) as i32 - (dx >> c)) as f32 * (1 + c) as f32, ((i / p.w) as i32 - (dy >> c)) as f32 * (1 + c) as f32);
                p.v[i] = (500.0 + 150.0 * (x * 0.21 + y * 0.05).sin() + 150.0 * (y * 0.17 - x * 0.06).cos()) as i16;
            }
        }
        f
    }
    /// 平行移動の途中のフレームを作れる。
    #[test]
    fn makes_middle_frame() {
        let (a, b) = (tex(0, 0), tex(12, -8));
        let (ra, rb) = (RefPic::new(&a), RefPic::new(&b));
        for (d0, d1, t) in [(1, 1, tex(6, -4)), (1, 3, tex(3, -2))] {
            let (o, mv) = between((&a, &ra), (&b, &rb), d0, d1, None);
            // 色差は、動きが整数画素になるときだけ比べる
            for pl in 0..if d1 == 1 { 3 } else { 1 } {
                let c = (pl > 0) as usize;
                for y in 24 >> c..72 >> c {
                    for x in 24 >> c..96 >> c {
                        assert!((o.p[pl].at(x, y) - t.p[pl].at(x, y)).abs() < 14, "{pl} {x} {y}: {} {}", o.p[pl].at(x, y), t.p[pl].at(x, y));
                    }
                }
            }
            let m = mv[3 * 8 + 4];
            assert!((m.0 as i32 + 48 * d0 / (d0 + d1)).abs() < 3 && (m.1 as i32 - 32 * d0 / (d0 + d1)).abs() < 3, "{m:?}");
        }
    }
}
