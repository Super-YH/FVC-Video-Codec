use fvc2::block::Effort;
use fvc2::codec::*;
use fvc2::frame::*;

/// 模様 + 動く円の合成画像。
fn picture(w: usize, h: usize, t: usize) -> Frame {
    let mut d = vec![];
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = (30 + 3 * t as i32, 40 + t as i32);
            let r = (x as i32 - cx).pow(2) + (y as i32 - cy).pow(2);
            let b = ((x * 2 + y) % 256) as i32 / 2 + ((x / 16 + y / 16) % 2) as i32 * 30;
            let n = ((x * 7919 + y * 104729) % 13) as i32;
            let c = if r < 400 { [220, 40, 60] } else { [b + n, 200 - b, 90 + n] };
            d.extend(c.iter().map(|&v: &i32| v.clamp(0, 255) as u8));
        }
    }
    rgb_to_frame(&Rgb { w, h, d })
}

fn stream(fr: &[Frame], cfg: Config) -> (Vec<u8>, Vec<Frame>, Vec<FrameType>) {
    let (w, h) = (fr[0].p[0].w, fr[0].p[0].h);
    let mut e = Encoder::new(w, h, cfg);
    let mut o = seq_header(w, h, (30, 1));
    let (mut r, mut t) = (vec![], vec![]);
    for f in fr {
        let c = e.frame(f);
        o.extend(&c.data);
        r.push(c.rec);
        t.push(c.ty);
    }
    (o, r, t)
}

fn decode(d: &[u8]) -> Result<Vec<Frame>, String> {
    let mut s = Decoder::new(d)?;
    let mut o = vec![];
    while let Some(f) = s.next()? {
        o.push(f);
    }
    Ok(o)
}

fn cfg(qp: i32, k: usize) -> Config {
    let effort = [Effort { modes: 2, bt: 0, tx: 0, blend: 0 }, Effort { modes: 3, bt: 2, tx: 2, blend: 5 }][k];
    Config { qp, effort, ..Config::default() }
}

#[test]
fn still_matches_encoder() {
    for (w, h) in [(8, 8), (97, 61), (264, 136), (1, 1)] {
        for (q, k) in [(16, 0), (48, 1), (84, 1), (127, 0)] {
            let (d, r, _) = stream(&[picture(w, h, 0)], cfg(q, k));
            assert!(decode(&d).unwrap() == r, "{w}x{h} q{q}");
        }
    }
}

#[test]
fn video_matches_encoder() {
    let mut fr: Vec<Frame> = (0..4).map(|t| picture(120, 88, t)).collect();
    fr.push(fr[3].clone());
    let (d, r, t) = stream(&fr, cfg(64, 1));
    assert_eq!(t[..4], [FrameType::I, FrameType::P, FrameType::P, FrameType::P]);
    assert!(decode(&d).unwrap() == r);
}

#[test]
fn static_frame_is_copy() {
    let f = picture(64, 64, 0);
    let (d, r, _) = stream(std::slice::from_ref(&f), cfg(40, 1));
    // 復元画像そのものを次の入力にすると COPY になる
    let (d2, r2, t) = stream(&[f, r[0].clone()], cfg(40, 1));
    assert_eq!(t[1], FrameType::Copy);
    assert_eq!(d2.len(), d.len() + 2);
    assert!(decode(&d2).unwrap() == r2);
}

#[test]
fn quality_improves_with_rate() {
    let f = picture(128, 96, 0);
    let p: Vec<(usize, f64)> = [90, 60, 30].iter().map(|&q| { let (d, r, _) = stream(std::slice::from_ref(&f), cfg(q, 0)); (d.len(), psnr8(&f.p[0], &r[0].p[0])) }).collect();
    assert!(p[0].0 < p[1].0 && p[1].0 < p[2].0 && p[0].1 < p[1].1 && p[1].1 < p[2].1, "{p:?}");
    assert!(p[2].1 > 40.0);
}

#[test]
fn target_size_is_respected() {
    let f = picture(128, 96, 0);
    let (d, r, _) = encode_still_target(&f, &cfg(0, 0), 600);
    assert!(d.len() <= 600 && d.len() > 300, "{}", d.len());
    assert!(decode(&d).unwrap() == [r]);
}

/// 壊れた入力で異常終了しない (エラーか、壊れた画像を返す)。
#[test]
fn corrupt_input_does_not_panic() {
    let fr: Vec<Frame> = (0..2).map(|t| picture(72, 56, t)).collect();
    let (d, _, _) = stream(&fr, cfg(56, 0));
    let mut s = 12345u32;
    for i in 0..300 {
        let mut b = d.clone();
        for _ in 0..1 + i % 4 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            // 画像の大きさは変えない (巨大な確保を避ける)
            let k = 5 + (s >> 8) as usize % (b.len() - 5);
            b[k] ^= 1 << (s >> 5 & 7);
        }
        if i % 5 == 0 {
            b.truncate(s as usize % b.len());
        }
        let _ = decode(&b);
    }
}
