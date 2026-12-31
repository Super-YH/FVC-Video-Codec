//! 平坦化のリペイントフィルター。デブロックとは別の段で、平らな所だけを滑らかな面で塗り直す。
//! 8x8 (色差は 4x4) ごとの平均を、平らな所どうしで輪郭をまたがずに広くならし、その面へ画素を寄せる。
//! 変える量は量子化の誤差の範囲に収める。
use crate::block::flatness;
use crate::fast::par_chunks;
use crate::frame::{Frame, MAXV};
use crate::residual::step;

/// 差が `lim` に近づくほど 0 に落ちる非線形の重み (0..=64)。
#[inline(always)]
fn near(d: i32, lim: i32) -> i32 {
    let (t, l) = (d * d, lim * lim);
    if t >= l {
        return 0;
    }
    let k = 64 - 64 * t / l;
    k * k >> 6
}

/// 面ごとの、ならす差の上限 (1/16 画素値)。16x16 のブロックの平均の量子化の刻みを目安にする。
fn limit(qp: i32) -> i32 {
    (step(qp) / 10).max(8)
}

pub fn apply(f: &mut Frame, qp: i32, cqp: i32) {
    let (w, h) = (f.p[0].w, f.p[0].h);
    let (bw, bh) = (w / 8, h / 8);
    if bw < 2 || bh < 2 {
        return;
    }
    let lims = [limit(qp) * 3 / 4, limit(cqp), limit(cqp)];
    // (平らさ 0..=64, 面ごとの平均 1/16 単位)
    let mut u = vec![(0i32, [0i32; 3]); bw * bh];
    {
        let f = &*f;
        par_chunks(&mut u, bw, |by, r| {
            for (bx, r) in r.iter_mut().enumerate() {
                r.0 = flatness(&f.p[0], bx * 8, by * 8, 8, 8, qp, 1);
                for pl in 0..3 {
                    let (p, n) = (&f.p[pl], if pl == 0 { 8 } else { 4 });
                    let s: i32 = (0..n).map(|j| p.v[(by * n + j) * p.w + bx * n..][..n].iter().map(|&v| v as i32).sum::<i32>()).sum();
                    r.1[pl] = if pl == 0 { s >> 2 } else { s };
                }
            }
        });
    }
    // 間隔を 1, 2, 4 と広げながらならす
    for d in [1i32, 2, 4] {
        let src = u.clone();
        par_chunks(&mut u, bw, |by, r| {
            for (bx, r) in r.iter_mut().enumerate() {
                if r.0 == 0 {
                    continue;
                }
                let c = src[by * bw + bx].1;
                let mut a = [0i64; 3];
                let mut s = [0i64; 3];
                for j in -1..=1i32 {
                    for i in -1..=1i32 {
                        let (x, y) = (bx as i32 + i * d, by as i32 + j * d);
                        if x < 0 || y < 0 || x >= bw as i32 || y >= bh as i32 {
                            continue;
                        }
                        let v = &src[y as usize * bw + x as usize];
                        let k = v.0 * [4, 2, 1][(i.abs() + j.abs()) as usize];
                        // 色差は、輝度の差でも輪郭を見分ける
                        let l = near(v.1[0] - c[0], lims[0] * 2);
                        for pl in 0..3 {
                            let k = (k * if pl == 0 { near(v.1[0] - c[0], lims[0]) } else { l * near(v.1[pl] - c[pl], lims[pl]) >> 6 }) as i64;
                            a[pl] += k * (v.1[pl] - c[pl]) as i64;
                            s[pl] += k;
                        }
                    }
                }
                for pl in 0..3 {
                    if s[pl] > 0 {
                        r.1[pl] = c[pl] + (a[pl] / s[pl]) as i32;
                    }
                }
            }
        });
    }
    // 塗り直し: 画素の周りの 4 つの平均のうち、画素値に近いものへ寄せる
    for pl in 0..3 {
        let n = if pl == 0 { 8i32 } else { 4 };
        let (pw, lim) = (f.p[pl].w, lims[pl]);
        let den = 4 * n * n * 64 * 64;
        par_chunks(&mut f.p[pl].v, pw * n as usize, |by, rows| {
            for (j, r) in rows.chunks_exact_mut(pw).enumerate() {
                // 単位の中心を基準にした位置 (1/2 画素)
                let ty = 2 * j as i32 + 1 - n;
                let y1 = (by as i32 + if ty < 0 { -1 } else { 1 }).clamp(0, bh as i32 - 1) as usize;
                let wy = ty.abs();
                for bx in 0..bw {
                    let q = [&u[by * bw + bx], &u[y1 * bw + bx]];
                    let side = [bx.saturating_sub(1), (bx + 1).min(bw - 1)];
                    if q[0].0 | q[1].0 | u[by * bw + side[0]].0 | u[by * bw + side[1]].0 | u[y1 * bw + side[0]].0 | u[y1 * bw + side[1]].0 == 0 {
                        continue;
                    }
                    for i in 0..n {
                        let tx = 2 * i + 1 - n;
                        let x1 = side[(tx > 0) as usize];
                        let wx = tx.abs();
                        let o = &mut r[bx * n as usize + i as usize];
                        let c = *o as i32 * 16;
                        let mut a = 0i64;
                        for (g, k) in [(q[0], (2 * n - wx) * (2 * n - wy)), (&u[by * bw + x1], wx * (2 * n - wy)), (q[1], (2 * n - wx) * wy), (&u[y1 * bw + x1], wx * wy)] {
                            let d = g.1[pl] - c;
                            a += (k * g.0 * near(d, lim * 2)) as i64 * d as i64;
                        }
                        let d = ((a / den as i64) as i32).clamp(-lim, lim);
                        *o = ((c + d + 8) >> 4).clamp(0, MAXV) as i16;
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 色むらは減り、輪郭は動かない。
    #[test]
    fn flattens_blotches_only() {
        let (w, h) = (128, 96);
        let mut f = Frame::new(w, h);
        for y in 0..h {
            for x in 0..w {
                f.p[0].v[y * w + x] = if x < 64 { 300 } else { 700 };
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                // 8x8 ごとに ±6 の色むら
                f.p[1].v[y * w / 2 + x] = if x < 32 { 400 } else { 600 } + if (x / 8 + y / 8) % 2 == 0 { 6 } else { -6 };
            }
        }
        let o = f.clone();
        apply(&mut f, 656, 688);
        assert!(f.p[0].v == o.p[0].v);
        let var = |f: &Frame| (0..h / 2).flat_map(|y| (0..w / 2).map(move |x| (x, y))).map(|(x, y)| (f.p[1].v[y * w / 2 + x] as i32 - if x < 32 { 400 } else { 600 }).pow(2)).sum::<i32>();
        assert!(var(&f) * 4 < var(&o), "{} {}", var(&f), var(&o));
    }
}
