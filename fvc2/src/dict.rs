//! 動き補償の補間フィルターの辞書。256 種類: 0..64 は学習済みで固定 (予約)、64..256 はフレームの頭で入れ替えられる。
use crate::frame::Plane;
use crate::model::{Units, WEIGHT};
use crate::predict::{RefPlane, MODE_INTER};
use std::sync::{Arc, OnceLock};

/// 予約済みの数と全体の数
pub const FIXED: usize = 64;
pub const SIZE: usize = 256;
/// 1 フレームで入れ替えられる最大数
pub const MAX_UPDATE: usize = 192;
/// 1 方向の自由な係数: 整数位置 3 (対称)、1/4 画素 8 (3/4 は反転)、1/2 画素 4 (対称)
pub const HALF: usize = 15;
/// 係数の和
pub const ONE: i32 = 128;

/// 送る形の係数 (横、縦)。
pub type Free = [[i16; HALF]; 2];
/// 位相ごとの 8 タップ (横、縦)。
pub type Set = [[[i32; 8]; 4]; 2];

/// 基準 (Lanczos 4) の係数。差はこれに対して送る。
pub const BASE: [i16; HALF] = [0, 0, 0, -2, 8, -20, 114, 36, -12, 4, 0, -2, 8, -22, 80];

/// 係数を展開する。和は中央のタップで合わせる。
pub fn expand(f: &Free) -> Set {
    f.map(|f| {
        let v = f.map(|v| v as i32);
        let c = ONE - 2 * (v[0] + v[1] + v[2]);
        let p0 = [v[2], v[1], v[0], c, v[0], v[1], v[2], 0];
        let mut p1: [i32; 8] = std::array::from_fn(|i| v[3 + i]);
        p1[3] += ONE - p1.iter().sum::<i32>();
        let mut p2: [i32; 8] = std::array::from_fn(|i| v[11 + i.min(7 - i)]);
        let d = (ONE - p2.iter().sum::<i32>()) / 2;
        p2[3] += d;
        p2[4] += d;
        let mut p3 = p1;
        p3.reverse();
        [p0, p1, p2, p3]
    })
}

#[derive(Clone)]
pub struct Bank {
    pub sets: Vec<Set>,
    /// 入れ替えた番号 (新しい順)
    pub live: Vec<u8>,
}

impl Bank {
    /// 入れ替え分がすべて基準のままの辞書。
    pub fn fixed() -> Arc<Bank> {
        static B: OnceLock<Arc<Bank>> = OnceLock::new();
        B.get_or_init(|| {
            let v: Vec<i16> = include_bytes!("dict.bin").chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            let mut sets = vec![expand(&[BASE; 2])];
            sets.extend(v.chunks_exact(2 * HALF).take(FIXED - 1).map(|c| expand(&std::array::from_fn(|a| std::array::from_fn(|i| c[a * HALF + i])))));
            sets.resize(SIZE, expand(&[BASE; 2]));
            Arc::new(Bank { sets, live: vec![] })
        })
        .clone()
    }

    /// 入れ替えを反映した辞書。
    pub fn updated(self: &Arc<Bank>, u: &[(u8, Free)]) -> Arc<Bank> {
        if u.is_empty() {
            return self.clone();
        }
        let mut b = (**self).clone();
        for (i, f) in u {
            b.sets[(*i as usize).max(FIXED)] = expand(f);
            b.live.retain(|k| k != i);
            b.live.insert(0, *i);
        }
        Arc::new(b)
    }
}

/// 差 1 つのビット数 (指数ゴロム)。
fn bits_of(d: i32) -> u32 {
    let m = zigzag(d) + 1;
    2 * (31 - m.leading_zeros()) + 1
}

fn zigzag(d: i32) -> u32 {
    if d > 0 { 2 * d as u32 - 1 } else { 2 * d.unsigned_abs() }
}

/// 入れ替え 1 つを送るビット数。
pub fn cost(f: &Free) -> u32 {
    8 + f.iter().flat_map(|f| f.iter().zip(&BASE)).map(|(a, b)| bits_of((a - b) as i32 / 2)).sum::<u32>()
}

/// 入れ替えの並びをバイト列にする。係数は 2 の倍数の差に丸めておくこと (`round`)。
pub fn write(u: &[(u8, Free)]) -> Vec<u8> {
    let mut o = vec![u.len() as u8];
    let mut b: Vec<u8> = vec![];
    for (i, f) in u {
        b.extend((0..8).rev().map(|k| i >> k & 1));
        for (a, z) in f.iter().flat_map(|f| f.iter().zip(&BASE)) {
            let m = zigzag((a - z) as i32 / 2) + 1;
            let l = 31 - m.leading_zeros();
            b.extend((0..l).map(|_| 0));
            b.extend((0..=l).rev().map(|k| (m >> k & 1) as u8));
        }
    }
    o.extend(b.chunks(8).map(|c| c.iter().enumerate().fold(0, |a, (i, v)| a | v << i)));
    o
}

/// 戻り値は (入れ替え, 使ったバイト数)。
pub fn read(b: &[u8]) -> Result<(Vec<(u8, Free)>, usize), String> {
    let n = *b.first().ok_or("truncated dictionary")? as usize;
    if n > MAX_UPDATE {
        return Err("corrupt dictionary".into());
    }
    let mut p = 8;
    let mut bit = || -> Result<u32, String> {
        let v = b.get(p / 8).ok_or("truncated dictionary")? >> (p % 8) & 1;
        p += 1;
        Ok(v as u32)
    };
    let mut o = vec![];
    for _ in 0..n {
        let mut i = 0;
        for _ in 0..8 {
            i = i << 1 | bit()?;
        }
        if (i as usize) < FIXED {
            return Err("corrupt dictionary".into());
        }
        let mut f = [BASE; 2];
        for v in f.iter_mut().flatten() {
            let mut l = 0;
            while bit()? == 0 {
                l += 1;
                if l > 7 {
                    return Err("corrupt dictionary".into());
                }
            }
            let mut m = 1;
            for _ in 0..l {
                m = m << 1 | bit()?;
            }
            let z = m as i32 - 1;
            *v += 2 * (if z & 1 != 0 { (z + 1) / 2 } else { -(z / 2) }) as i16;
        }
        o.push((i as u8, f));
    }
    Ok((o, p.div_ceil(8)))
}

/// 送れる値に丸める。
pub fn round(v: &[[f32; HALF]; 2]) -> Free {
    v.map(|v| std::array::from_fn(|i| BASE[i] + 2 * ((v[i] - BASE[i] as f32) / 2.0).round().clamp(-63.0, 63.0) as i16))
}

/// 学習に使うブロック 1 つ: 16x16 の原画と、参照元ごとの (23x23 の参照画素, 位相)。
struct Sample {
    o: [f32; 256],
    r: Vec<(Vec<f32>, usize, usize)>,
    w: f32,
    ft: u16,
}

/// 符号化の済んだフレームから、新しいフィルターを作る。送るビットに見合うものだけを返す。
/// `refs`: 参照フレームの輝度、`st`: 量子化の刻み (10 ビット画素の単位)。
pub fn learn(org: &Plane, un: &Units, refs: &[&RefPlane], bank: &Bank, st: f32) -> Vec<Free> {
    // 変形のない動きの 16x16 以上のブロックから、間引いて集める
    let mut pos = vec![];
    for y in (0..un.h / 2 * 2).step_by(2) {
        for x in (0..un.w / 2 * 2).step_by(2) {
            let u = &un.v[y * un.w + x];
            let k = 1 + (u.blend > 0) as usize;
            if u.mode == MODE_INTER && u.lw >= 4 && u.lh >= 4 && u.src[..k].iter().all(|s| s.mode == MODE_INTER && !s.warped() && s.ft < SIZE as u16) {
                pos.push((x * 8, y * 8, u));
            }
        }
    }
    if pos.len() < 24 {
        return vec![];
    }
    let total = pos.len();
    let step = total.div_ceil(600);
    let s: Vec<Sample> = pos
        .iter()
        .step_by(step)
        .map(|&(x, y, u)| {
            let mut o = [0f32; 256];
            for (j, o) in o.chunks_exact_mut(16).enumerate() {
                for (i, o) in o.iter_mut().enumerate() {
                    *o = org.v[(y + j) * org.w + x + i] as f32;
                }
            }
            let r = u.src[..1 + (u.blend > 0) as usize]
                .iter()
                .map(|s| {
                    let r = refs[s.rf as usize];
                    let p = r.off(x as i32 + (s.mv.0 >> 2) as i32, y as i32 + (s.mv.1 >> 2) as i32, 16, 16);
                    let v = (0..23).flat_map(|j| r.v[p + j * r.s - 3 * r.s - 3..][..23].iter().map(|&v| v as f32)).collect();
                    (v, (s.mv.0 & 3) as usize, (s.mv.1 & 3) as usize)
                })
                .collect();
            Sample { o, r, w: WEIGHT[u.blend as usize] as f32 / 8.0, ft: u.src[0].ft }
        })
        .collect();
    let scale = total as f32 / s.len() as f32;
    let floor = st * st / 4.0 * 256.0;
    let bits = |e: f32| 64.0 * (1.0 + e / floor).log2();
    let err = |s: &Sample, f: &Set| -> f32 {
        let mut e = s.o;
        for (k, (r, px, py)) in s.r.iter().enumerate() {
            let w = if k == 0 { s.w } else { 1.0 - s.w };
            let c = vertical(r, &f[1][*py]);
            for j in 0..16 {
                for i in 0..16 {
                    let v: f32 = (0..8).map(|t| f[0][*px][t] as f32 * c[j * 23 + i + t]).sum();
                    e[j * 16 + i] -= w * v / ONE as f32;
                }
            }
        }
        e.iter().map(|v| v * v).sum()
    };
    let run = |f: &Set| -> Vec<f32> {
        let mut o = vec![0f32; s.len()];
        crate::fast::par_chunks(&mut o, 16, |i, o| o.iter_mut().zip(&s[i * 16..]).for_each(|(o, s)| *o = bits(err(s, f))));
        o
    };
    // 今のフィルターでのビット数
    let mut cur = vec![0f32; s.len()];
    crate::fast::par_chunks(&mut cur, 16, |i, o| o.iter_mut().zip(&s[i * 16..]).for_each(|(o, s)| *o = bits(err(s, &bank.sets[s.ft as usize]))));
    let mut out = vec![];
    for _ in 0..4 {
        let mut sel: Vec<usize> = (0..s.len()).collect();
        let mut z = [BASE.map(|v| v as f32); 2];
        let mut best: Option<(f32, Free, Vec<f32>)> = None;
        for _ in 0..3 {
            for _ in 0..2 {
                for a in 0..2 {
                    fit_axis(&s, &sel, &mut z, a, &cur, st);
                }
            }
            let f = round(&z);
            let c = run(&expand(&f));
            // 番号を選ぶ分として 1 ブロック 4 ビットを引く
            let gain: Vec<f32> = c.iter().zip(&cur).map(|(a, b)| b - a - 4.0).collect();
            let g = gain.iter().map(|g| g.max(0.0)).sum::<f32>() * scale - cost(&f) as f32;
            if best.as_ref().is_none_or(|b| g > b.0) {
                best = Some((g, f, c));
            }
            sel = (0..s.len()).filter(|&i| gain[i] > 0.0).collect();
            if sel.len() < 8 {
                break;
            }
        }
        let Some((g, f, c)) = best else { break };
        if g < 0.0 {
            break;
        }
        cur.iter_mut().zip(&c).for_each(|(a, b)| *a = a.min(*b + 4.0));
        out.push(f);
    }
    out
}

/// 縦に畳み込んだ 23 x 16。
fn vertical(r: &[f32], k: &[i32; 8]) -> [f32; 368] {
    let mut c = [0f32; 368];
    for (j, c) in c.chunks_exact_mut(23).enumerate() {
        for (t, &k) in k.iter().enumerate() {
            if k != 0 {
                let k = k as f32 / ONE as f32;
                c.iter_mut().zip(&r[(j + t) * 23..][..23]).for_each(|(c, r)| *c += k * r);
            }
        }
    }
    c
}

/// 片方の軸を固定して、もう片方の係数を最小二乗で求める。
fn fit_axis(s: &[Sample], sel: &[usize], z: &mut [[f32; HALF]; 2], a: usize, cur: &[f32], st: f32) {
    let f = expand(&round(z));
    let mut part = vec![([[0f64; HALF]; HALF], [0f64; HALF]); sel.len().div_ceil(32)];
    crate::fast::par_chunks(&mut part, 1, |pi, p| {
        let (m, b) = &mut p[0];
        for &si in &sel[pi * 32..(pi * 32 + 32).min(sel.len())] {
            let s = &s[si];
            // 誤差の大きいブロックに引きずられないよう、ビット数の傾きで重みを付ける
            let k = 1.0 / ((cur[si] / 64.0).exp2() * st * st) as f64;
            let mut g = [[0f32; HALF]; 256];
            let mut e = s.o;
            for (q, (r, px, py)) in s.r.iter().enumerate() {
                let w = if q == 0 { s.w } else { 1.0 - s.w };
                let (r, ph, po) = if a == 0 { (r.clone(), *px, *py) } else { ((0..529).map(|i| r[i % 23 * 23 + i / 23]).collect(), *py, *px) };
                let c = vertical(&r, &f[1 - a][po]);
                for j in 0..16 {
                    for i in 0..16 {
                        let v = &c[j * 23 + i..][..8];
                        let at = if a == 0 { j * 16 + i } else { i * 16 + j };
                        let (g, e) = (&mut g[at], &mut e[at]);
                        match ph {
                            0 => {
                                *e -= w * v[3];
                                for t in 0..3 {
                                    g[t] += w * (v[4 + t] + v[2 - t] - 2.0 * v[3]);
                                }
                            }
                            2 => {
                                *e -= w * (v[3] + v[4]) * 0.5;
                                for t in 0..4 {
                                    g[11 + t] += w * (v[t] + v[7 - t] - v[3] - v[4]);
                                }
                            }
                            _ => {
                                let x = |t: usize| if ph == 1 { v[t] } else { v[7 - t] };
                                *e -= w * x(3);
                                for t in 0..8 {
                                    g[3 + t] += w * (x(t) - x(3));
                                }
                            }
                        }
                    }
                }
            }
            for (g, e) in g.iter().zip(&e) {
                for i in 0..HALF {
                    if g[i] != 0.0 {
                        let v = g[i] as f64 * k;
                        for j in 0..=i {
                            m[i][j] += v * g[j] as f64;
                        }
                        b[i] += v * *e as f64;
                    }
                }
            }
        }
    });
    let (mut m, mut b) = ([[0f64; HALF]; HALF], [0f64; HALF]);
    for (x, y) in &part {
        for i in 0..HALF {
            b[i] += y[i];
            for j in 0..=i {
                m[i][j] += x[i][j];
            }
        }
    }
    // 基準へ引き戻す弱い正則化
    let tr = (0..HALF).map(|i| m[i][i]).sum::<f64>() / HALF as f64;
    let reg = tr * 0.003 + 1e-6;
    for i in 0..HALF {
        m[i][i] += reg;
        b[i] += reg * BASE[i] as f64 / ONE as f64;
    }
    for i in 0..HALF {
        for j in 0..=i {
            let s = m[i][j] - (0..j).map(|k| m[i][k] * m[j][k]).sum::<f64>();
            if i == j {
                if s <= 0.0 {
                    return;
                }
                m[i][i] = s.sqrt();
            } else {
                m[i][j] = s / m[j][j];
            }
        }
    }
    for i in 0..HALF {
        b[i] = (b[i] - (0..i).map(|k| m[i][k] * b[k]).sum::<f64>()) / m[i][i];
    }
    for i in (0..HALF).rev() {
        b[i] = (b[i] - (i + 1..HALF).map(|k| m[k][i] * b[k]).sum::<f64>()) / m[i][i];
    }
    z[a] = b.map(|v| v as f32 * ONE as f32);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn update_roundtrip() {
        let mut v = [[0f32; HALF]; 2];
        for (i, v) in v.iter_mut().flatten().enumerate() {
            *v = ((i * 37) % 61) as f32 - 30.0;
        }
        let f = round(&v);
        let u = vec![(64u8, f), (255, [BASE; 2]), (100, f)];
        let b = write(&u);
        let (r, n) = read(&b).unwrap();
        assert!(r == u && n == b.len());
        for s in &Bank::fixed().updated(&u).sets {
            assert!(s.iter().flatten().all(|p| p.iter().sum::<i32>() == ONE), "{s:?}");
        }
    }
}
