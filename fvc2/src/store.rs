//! ブロックバッファー: 復元したブロックを番号 (ID) で保存し、後のフレームから参照する。
//! 1 個は 32x32 画素。ID = ページ x (1 枚の個数) + 画面上の位置で、最大 65536 個。
//! ページは画面と同じ並びなので、普通の参照フレームと同じように、動き・3 次元のワープ・重み付き和で使える。
//! 入れ替えは I / P フレームの後。止まっている所は復号器も同じ規則で入れるので、番号を送らずに済む。
//! 規則と違う出し入れは、明示の操作 (ID の範囲) で送る。
use crate::frame::{Frame, Plane};
use std::sync::{Arc, OnceLock};

/// ブロックの 1 辺
pub const TILE: usize = 32;
const MAX_ID: usize = 65536;
const MAX_PAGES: usize = 8;

#[derive(Clone)]
pub struct Page {
    pub f: Frame,
    /// 入っているか
    pub have: Vec<bool>,
}

/// 明示の操作: 入れる (`put`) か消す、ID の範囲。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Op {
    pub put: bool,
    pub id: u16,
    pub n: u16,
}

#[derive(Clone)]
pub struct Store {
    bw: usize,
    bh: usize,
    pages: Vec<Option<Arc<Page>>>,
    /// 参照の形にしたページ
    refs: Vec<OnceLock<Arc<crate::codec::RefFrame>>>,
}

impl Store {
    pub fn new(w: usize, h: usize) -> Self {
        let (bw, bh) = (w.div_ceil(TILE), h.div_ceil(TILE));
        let n = (MAX_ID / (bw * bh)).clamp(1, MAX_PAGES);
        Store { bw, bh, pages: vec![None; n], refs: vec![OnceLock::new(); n] }
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn page(&self, k: usize) -> Option<&Arc<Page>> {
        self.pages.get(k)?.as_ref()
    }

    /// 参照フレームとしてのページ。`half`: 探索用の画像も作る。
    pub fn reference(&self, k: usize, half: bool) -> Option<Arc<crate::codec::RefFrame>> {
        let p = self.page(k)?;
        Some(self.refs[k].get_or_init(|| Arc::new(crate::codec::RefFrame::buffer(&p.f, half))).clone())
    }

    /// I / P フレームの後の更新。`f`: 復元画像、`prev`: 直前の I / P、`k`: 使っているページ。
    pub fn update(&self, f: &Frame, prev: Option<&Frame>, k: usize, st: i32, ops: &[Op]) -> Store {
        let mut s = self.clone();
        let k = k.min(s.pages.len() - 1);
        let n = s.bw * s.bh;
        let mut touched = vec![false; s.pages.len()];
        let mut put = |s: &mut Store, k: usize, i: usize| {
            let p = Arc::make_mut(s.pages[k].get_or_insert_with(|| Arc::new(Page { f: Frame::new(f.p[0].w, f.p[0].h), have: vec![false; n] })));
            copy(f, &mut p.f, i % s.bw * TILE, i / s.bw * TILE);
            p.have[i] = true;
            touched[k] = true;
        };
        for i in 0..n {
            let (x, y) = (i % s.bw * TILE, i / s.bw * TILE);
            let have = s.pages[k].as_ref().is_some_and(|p| p.have[i]);
            if !have || prev.is_some_and(|p| still(&f.p[0], &p.p[0], x, y, st)) {
                put(&mut s, k, i);
            }
        }
        for o in ops {
            for id in o.id as usize..(o.id as usize + o.n as usize).min(n * s.pages.len()) {
                if o.put {
                    put(&mut s, id / n, id % n);
                } else if let Some(p) = &mut s.pages[id / n] {
                    Arc::make_mut(p).have[id % n] = false;
                }
            }
        }
        for (k, t) in touched.into_iter().enumerate() {
            if t {
                s.refs[k] = OnceLock::new();
            }
        }
        // 空になったページは捨てる
        for p in &mut s.pages {
            if p.as_ref().is_some_and(|p| !p.have.contains(&true)) {
                *p = None;
            }
        }
        s
    }

    /// ページ全体を消す操作。
    pub fn clear(&self, k: usize) -> Op {
        let n = self.bw * self.bh;
        Op { put: false, id: (k * n) as u16, n: n as u16 }
    }
}

/// 直前の I / P と比べて止まっているか (平均の差が量子化の誤差より小さい)。
fn still(a: &Plane, b: &Plane, x: usize, y: usize, st: i32) -> bool {
    let (w, h) = (TILE.min(a.w - x), TILE.min(a.h - y));
    let s: i32 = (y..y + h).map(|j| a.v[j * a.w + x..][..w].iter().zip(&b.v[j * b.w + x..][..w]).map(|(a, b)| (a - b).abs() as i32).sum::<i32>()).sum();
    s * 16 < (w * h) as i32 * (st / 12 + 24)
}

fn copy(s: &Frame, d: &mut Frame, x: usize, y: usize) {
    for pl in 0..3 {
        let c = (pl > 0) as usize;
        let (s, d) = (&s.p[pl], &mut d.p[pl]);
        let (x, y, t) = (x >> c, y >> c, TILE >> c);
        let w = t.min(s.w - x);
        for j in y..(y + t).min(s.h) {
            d.v[j * s.w + x..][..w].copy_from_slice(&s.v[j * s.w + x..][..w]);
        }
    }
}

pub fn write(ops: &[Op], o: &mut Vec<u8>) {
    o.push(ops.len() as u8);
    for p in ops {
        o.push(p.put as u8);
        o.extend(p.id.to_be_bytes());
        o.extend(p.n.to_be_bytes());
    }
}

pub fn read(b: &[u8], p: &mut usize) -> Option<Vec<Op>> {
    let n = *b.get(*p)? as usize;
    *p += 1;
    let v = b.get(*p..*p + 5 * n)?;
    *p += 5 * n;
    Some(v.chunks_exact(5).map(|c| Op { put: c[0] & 1 != 0, id: u16::from_be_bytes([c[1], c[2]]), n: u16::from_be_bytes([c[3], c[4]]) }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn flat(v: i16) -> Frame {
        let mut f = Frame::new(96, 64);
        f.p[0].v.fill(v);
        f
    }
    /// 動いた所は前の内容が残り、止まった所は新しくなる。明示の操作で出し入れできる。
    #[test]
    fn keeps_background() {
        let a = flat(300);
        let s = Store::new(96, 64).update(&a, None, 0, 256, &[]);
        let mut b = flat(302);
        for y in 0..32 {
            b.p[0].v[y * 96..][..32].fill(900);
        }
        let s = s.update(&b, Some(&a), 0, 256, &[]);
        let p = s.page(0).unwrap();
        assert_eq!((p.f.p[0].at(5, 5), p.f.p[0].at(40, 5)), (300, 302));
        let op = Op { put: true, id: 6, n: 1 };
        let mut w = vec![];
        write(&[op], &mut w);
        assert_eq!(read(&w, &mut 0).unwrap(), [op]);
        let s = s.update(&b, Some(&a), 0, 256, &[op]);
        assert_eq!(s.page(1).unwrap().f.p[0].at(5, 5), 900);
        let s = s.update(&b, Some(&b), 1, 256, &[s.clear(0)]);
        assert!(s.page(0).is_none() && s.page(1).is_some());
    }
}
