//! PPMd 系のバイト列モデル (可変次数の文脈、方法 D のエスケープと排除)。
//! フレームの付随情報 (フィルター係数、辞書、ブロックバッファーの操作) を、画素と同じ rANS の列で送る。
//! 記号は「これか?」という 2 値の並びに分けるので、専用の符号器は要らない。
use crate::entropy::{Bits, Enc};
use std::collections::HashMap;

const ORDER: usize = 3;
/// 並びの終わり
const END: u16 = 256;
/// 付随情報の最大の長さ
const MAX: usize = 1 << 16;

#[derive(Clone, Default)]
pub struct Ppm {
    /// (次数, 直前の記号) -> (記号, 回数) を多い順に
    ctx: HashMap<(u8, u64), Vec<(u16, u16)>>,
    /// エスケープの確率: 次数、異なる記号の数、総数の区分ごと (Q16 と観測数)
    esc: HashMap<(u8, u8, u8), (u16, u8)>,
    /// 前の並びの最初の記号 (次の並びの文脈)
    first: u16,
}

fn hash(h: &[u16], n: usize) -> u64 {
    h[h.len() - n..].iter().fold(0, |a, &v| a << 9 | v as u64)
}

impl Ppm {
    /// 1 記号。復号時の `v` は無視する。
    fn symbol<S: Bits>(&mut self, s: &mut S, h: &[u16], v: u16) -> u16 {
        let mut no = [false; 257];
        let mut got = None;
        let top = ORDER.min(h.len());
        let mut last = 0;
        for o in (0..=top).rev() {
            last = o;
            let Some(c) = self.ctx.get(&(o as u8, hash(h, o))) else { continue };
            let live: Vec<(u16, u32)> = c.iter().filter(|c| !no[c.0 as usize]).map(|c| (c.0, 2 * c.1 as u32 - 1)).collect();
            if live.is_empty() {
                continue;
            }
            // 方法 D: エスケープ = 異なる記号の数 / (2 x 総数) を初めの値として、実際の頻度に合わせていく
            let sum: u32 = live.iter().map(|c| c.1).sum();
            let d = live.len() as u32;
            let e = self.esc.entry((o as u8, d.min(7) as u8, (32 - sum.leading_zeros()) as u8)).or_insert(((65536 * d / (sum + d)) as u16, 0));
            let hit = live.iter().any(|c| c.0 == v) as u32;
            let hit = s.raw((65536 - e.0 as u32).clamp(1024, 64512), hit);
            let k = e.1.min(4) as i32 + 2;
            e.0 = (e.0 as i32 + (if hit != 0 { 0 } else { 65535 } - e.0 as i32) / k).clamp(256, 65280) as u16;
            e.1 = e.1.saturating_add(1);
            if hit != 0 {
                let mut left = sum;
                for (i, &(c, w)) in live.iter().enumerate() {
                    if i + 1 == live.len() || s.raw((65536 * w / left).clamp(64, 65472), (c == v) as u32) != 0 {
                        got = Some(c);
                        break;
                    }
                    left -= w;
                }
                break;
            }
            live.iter().for_each(|c| no[c.0 as usize] = true);
            last = 0;
        }
        let v = got.unwrap_or_else(|| {
            if s.raw(2048, (v == END) as u32) != 0 {
                return END;
            }
            (0..8).rev().fold(0, |a, i| a << 1 | s.raw(32768, (v >> i & 1) as u32) as u16)
        });
        // 使った次数以上の文脈だけを更新する
        for o in last..=top {
            let c = self.ctx.entry((o as u8, hash(h, o))).or_default();
            let mut i = c.iter().position(|c| c.0 == v).unwrap_or_else(|| {
                c.push((v, 0));
                c.len() - 1
            });
            c[i].1 += 1;
            while i > 0 && c[i - 1].1 < c[i].1 {
                c.swap(i, i - 1);
                i -= 1;
            }
            if c[0].1 > 60 {
                c.iter_mut().for_each(|c| c.1 = c.1.div_ceil(2));
            }
        }
        v
    }

    /// バイト列を送る。復号時は `b` を無視して、読んだ列を返す。None: 壊れた入力。
    pub fn code<S: Bits>(&mut self, s: &mut S, b: &[u8]) -> Option<Vec<u8>> {
        let mut h = vec![self.first, END];
        let mut o = vec![];
        loop {
            let v = b.get(o.len()).map_or(END, |&v| v as u16);
            let v = self.symbol(s, &h, v);
            if v == END {
                self.first = o.first().map_or(END, |&v| v as u16);
                return Some(o);
            }
            if o.len() >= MAX {
                return None;
            }
            o.push(v as u8);
            h.push(v);
        }
    }
}

/// 付随情報: 規則性のある `b` は PPM で、係数の塊 `blob` はそのまま送る (長さは `b` の最後の 2 バイトに足す)。
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Info {
    pub b: Vec<u8>,
    pub blob: Vec<u8>,
}

pub fn put_info(e: &mut Enc, i: &Info) {
    let mut b = i.b.clone();
    b.extend((i.blob.len() as u16).to_be_bytes());
    put(e, &b);
    for v in &i.blob {
        (0..8).for_each(|k| { e.raw(32768, (v >> k & 1) as u32); });
    }
}

pub fn get_info(d: &mut crate::entropy::Dec) -> Result<Info, String> {
    let mut b = get(d)?;
    let (Some(l), Some(h)) = (b.pop(), b.pop()) else { return Err("corrupt side information".into()) };
    let blob = (0..(h as usize) << 8 | l as usize).map(|_| (0..8).fold(0, |a, k| a | (d.raw(32768, 0) as u8) << k)).collect();
    Ok(Info { b, blob })
}

/// 付随情報を符号器の列の現在位置に置く。
pub fn put(e: &mut Enc, b: &[u8]) {
    let mut m = std::mem::take(&mut e.m.side);
    m.code(e, b);
    e.m.side = m;
}

/// `put` の逆。
pub fn get(d: &mut crate::entropy::Dec) -> Result<Vec<u8>, String> {
    let mut m = std::mem::take(&mut d.m.side);
    let r = m.code(d, &[]);
    d.m.side = m;
    r.filter(|_| !d.overrun()).ok_or("corrupt side information".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entropy::{Dec, Model};
    #[test]
    fn roundtrip_and_gain() {
        let msg: Vec<Vec<u8>> = (0..60u32).map(|i| (0..i % 23).map(|k| if k % 7 == 6 { (i * 37 + k) as u8 } else { (k * 11) as u8 }).collect()).collect();
        let mut e = Enc::new(Model::blank());
        msg.iter().for_each(|m| put(&mut e, m));
        let b = e.finish();
        let raw: usize = msg.iter().map(|m| m.len() + 1).sum();
        assert!(b.len() * 2 < raw, "{} of {raw}", b.len());
        let mut d = Dec::new(Model::blank(), &b);
        for m in &msg {
            assert_eq!(&get(&mut d).unwrap(), m);
        }
    }
}
