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

/// 戻り値は表示順の復元画像と種類。
fn stream(fr: &[Frame], cfg: Config) -> (Vec<u8>, Vec<Frame>, Vec<FrameType>) {
    let (w, h) = (fr[0].p[0].w, fr[0].p[0].h);
    let hc = cfg.clone();
    let mut e = Encoder::new(w, h, cfg);
    let mut o = seq_header(w, h, (30, 1), &hc);
    let mut v: Vec<Coded> = fr.iter().flat_map(|f| e.push(f)).collect();
    v.extend(e.flush());
    v.iter().for_each(|c| o.extend(&c.data));
    v.sort_by_key(|c| c.poc);
    (o, v.iter().map(|c| c.rec.f.resized(w, h)).collect(), v.iter().map(|c| c.ty).collect())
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
    let effort = [Effort { modes: 2, bt: 0, tx: 0, blend: 0, fast: false, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 }, Effort { modes: 3, bt: 2, tx: 2, blend: 5, fast: false, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 15 }][k];
    Config { qp, effort, ..Config::default() }
}

#[test]
fn still_matches_encoder() {
    for (w, h) in [(8, 8), (97, 61), (264, 136), (1, 1)] {
        for (q, k) in [(128, 0), (384, 1), (672, 1), (1024, 0)] {
            let (d, r, _) = stream(&[picture(w, h, 0)], cfg(q, k));
            assert!(decode(&d).unwrap() == r, "{w}x{h} q{q}");
        }
    }
}

#[test]
fn video_matches_encoder() {
    let mut fr: Vec<Frame> = (0..4).map(|t| picture(120, 88, t)).collect();
    fr.push(fr[3].clone());
    let (d, r, t) = stream(&fr, cfg(512, 1));
    assert_eq!(t[..4], [FrameType::I, FrameType::P, FrameType::P, FrameType::P]);
    assert!(decode(&d).unwrap() == r);
    let (d, r, t) = stream(&fr, Config { gop: 4, ..cfg(512, 1) });
    assert_eq!(t[..4], [FrameType::I, FrameType::B, FrameType::B, FrameType::B]);
    assert!(decode(&d).unwrap() == r);
}

/// 動画用の高速経路 (3 段階) も復号結果が一致する。
#[test]
fn realtime_path_matches_encoder() {
    use fvc2::fast::FastCfg;
    for (w, h) in [(120, 88), (333, 211), (16, 16), (8, 200)] {
        let fr: Vec<Frame> = (0..13).map(|t| picture(w, h, t)).collect();
        for (qp, k) in [(160, 2), (512, 0), (512, 1), (720, 2), (160, 3), (560, 4)] {
            let (k, rd) = if k > 2 { (2, k - 2) } else { (k, 0) };
            let fast = Some(FastCfg { subpel: k, small: k > 0, ref2: k > 1, round: 0.28, quiet: 0.05, keep: rd as u8 * 2, rdoq: k > 1, satd: k > 0 });
            let effort = match rd {
                0 => Effort { modes: 1, bt: 0, tx: 0, blend: 0, fast: true, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 },
                _ => Effort { modes: rd + 1, bt: rd * 2 - 2, tx: 0, blend: rd - 1, fast: false, bi: rd * 2, quick: rd == 1, ktx: rd, warp: rd, far: rd > 1, filt: rd * 4, tools: 15 },
            };
            let c = Config { qp, effort, fast, rd: rd > 0, filter: 2, gop: [1, 4, if rd == 2 { 16 } else { 8 }][k], qp_off: [-40, 32, 56, 72, 80, 88], keyint: 10, ..Config::default() };
            let (d, r, t) = stream(&fr, c);
            assert_eq!(t[10], FrameType::I);
            assert!(w < 100 || t.contains(&FrameType::B) == (k > 0));
            let o = decode(&d).unwrap();
            for i in 0..r.len() {
                for p in 0..3 {
                    let e = (0..r[i].p[p].v.len()).filter(|&j| o[i].p[p].v[j] != r[i].p[p].v[j]).collect::<Vec<_>>();
                    if !e.is_empty() {
                        let pw = r[i].p[p].w;
                        panic!("{w}x{h} q{qp} level {k} rd {rd}: frame {i} plane {p}: {} pixels differ, first at ({}, {})", e.len(), e[0] % pw, e[0] / pw);
                    }
                }
            }
        }
    }
}

#[test]
fn static_frame_is_copy() {
    let f = picture(64, 64, 0);
    let (d, r, _) = stream(std::slice::from_ref(&f), cfg(320, 1));
    // 復元画像そのものを次の入力にすると COPY になる
    let (d2, r2, t) = stream(&[f, r[0].clone()], cfg(320, 1));
    assert_eq!(t[1], FrameType::Copy);
    assert_eq!(d2.len(), d.len() + 3);
    assert!(decode(&d2).unwrap() == r2);
}

#[test]
fn quality_improves_with_rate() {
    let f = picture(128, 96, 0);
    let p: Vec<(usize, f64)> = [720, 480, 240].iter().map(|&q| { let (d, r, _) = stream(std::slice::from_ref(&f), cfg(q, 0)); (d.len(), psnr8(&f.p[0], &r[0].p[0])) }).collect();
    assert!(p[0].0 < p[1].0 && p[1].0 < p[2].0 && p[0].1 < p[1].1 && p[1].1 < p[2].1, "{p:?}");
    assert!(p[2].1 > 40.0);
}

#[test]
fn target_size_is_respected() {
    let f = picture(128, 96, 0);
    let (d, r, ..) = encode_still_target(&f, &cfg(0, 0), 600);
    assert!(d.len() <= 600 && d.len() > 300, "{}", d.len());
    assert!(decode(&d).unwrap() == [r]);
}

/// 壊れた入力で異常終了しない (エラーか、壊れた画像を返す)。
#[test]
fn corrupt_input_does_not_panic() {
    let fr: Vec<Frame> = (0..2).map(|t| picture(72, 56, t)).collect();
    let (d, _, _) = stream(&fr, cfg(448, 0));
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

/// 奥へ傾きながら回転・接近する平面。変形のある動きが選ばれても、復号結果は符号器と一致する。
#[test]
fn turning_plane_matches_encoder() {
    use fvc2::fast::FastCfg;
    let (w, h) = (200, 136);
    let view = |t: usize| {
        let a = t as f32 * 0.03;
        let mut d = vec![];
        for y in 0..h {
            for x in 0..w {
                let (px, py) = (x as f32 - 100.0, y as f32 - 68.0);
                let z = 1.0 + (px * 0.0004 + py * 0.0002 - 0.01) * t as f32;
                let (u, v) = ((px * a.cos() - py * a.sin()) / z, (px * a.sin() + py * a.cos()) / z);
                let s = 128.0 + 50.0 * (u * 0.31).sin() * (v * 0.23).cos() + 40.0 * (u * 0.07 + v * 0.11).sin();
                d.extend([s, 255.0 - s, s * 0.5 + 60.0].map(|v| v.clamp(0.0, 255.0) as u8));
            }
        }
        rgb_to_frame(&Rgb { w, h, d })
    };
    let fr: Vec<Frame> = (0..10).map(view).collect();
    let fast = Some(FastCfg { subpel: 1, small: true, ref2: true, round: 0.28, quiet: 0.05, keep: 2, rdoq: true, satd: true });
    let run = |warp| {
        let effort = Effort { modes: 2, bt: 1, tx: 0, blend: 0, fast: false, bi: 1, quick: true, ktx: 2, warp, far: true, filt: 12, tools: 15 };
        let c = Config { qp: 384, effort, fast, rd: true, filter: 3, aq: 1.8, gop: 4, qp_off: [-40, 32, 56, 72, 80, 88], ..Config::default() };
        let (d, r, _) = stream(&fr, c);
        assert!(decode(&d).unwrap() == r, "warp {warp}");
        d.len()
    };
    let (a, b) = (run(0), run(2));
    assert!(b < a, "{b} >= {a}");
}

/// ぼけ方の変わる平行移動。辞書の入れ替えが送られても、復号結果は符号器と一致する。
#[test]
fn filter_dictionary_matches_encoder() {
    use fvc2::fast::FastCfg;
    let (w, h) = (320, 192);
    let tex = |x: i32, y: i32| -> f32 {
        let k = (x as i64 * 7919 + y as i64 * 104729 + (x * y) as i64 * 31).rem_euclid(251);
        60.0 + k as f32 * 0.5 + 20.0 * (x as f32 * 0.2).sin()
    };
    let view = |t: usize| {
        // 1/4 画素ずつ動き、GOP ごとにぼけの強さが変わる
        let (b, s) = (0.12 * (1 + t / 4 % 3) as f32, t as f32 * 1.25);
        let mut d = vec![];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (i, f) = ((x as f32 + s).floor() as i32, (x as f32 + s).fract());
                let p = |i: i32| tex(i, y) * (1.0 - 2.0 * b) + b * (tex(i, y - 1) + tex(i, y + 1));
                let v = p(i) * (1.0 - f) + p(i + 1) * f;
                d.extend([v as u8; 3]);
            }
        }
        rgb_to_frame(&Rgb { w, h, d })
    };
    let fr: Vec<Frame> = (0..17).map(view).collect();
    let fast = Some(FastCfg { subpel: 2, small: true, ref2: true, round: 0.28, quiet: 0.05, keep: 2, rdoq: true, satd: true });
    let run = |filt| {
        let effort = Effort { modes: 2, bt: 0, tx: 0, blend: 0, fast: false, bi: 1, quick: true, ktx: 2, warp: 0, far: true, filt, tools: 15 };
        let c = Config { qp: 320, effort, fast, rd: true, filter: 3, aq: 1.8, gop: 4, qp_off: [-40, 24, 48, 72, 88, 96], ..Config::default() };
        let (d, r, _) = stream(&fr, c);
        assert!(decode(&d).unwrap() == r, "filt {filt}");
        let sent: usize = Decoder::new(&d).unwrap().frames().unwrap().iter().map(|f| f.filters).sum();
        (d.len(), sent)
    };
    let (a, b) = (run(0), run(12));
    assert!(a.1 == 0 && b.1 > 0, "filters sent: {} {}", a.1, b.1);
    assert!(b.0 < a.0, "{} >= {}", b.0, a.0);
}

/// 2 つの場面を行き来し、前を物が横切る動画。
fn scenes(w: usize, h: usize, t: usize) -> Frame {
    let b = (t / 9) % 2 == 1;
    let mut d = vec![];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let ox = (t as i32 * 11) % (w as i32 + 60) - 60;
            let k = if b { ((x / 9) * 31 + (y / 13) * 57) % 200 } else { ((x * 3 + y * 5) / 7 * 23 + (y / 21) * 90) % 220 };
            let v = if x >= ox && x < ox + 50 && y > 30 && y < 100 { 255 - (y % 16) * 5 } else { k + (x * 7 + y * 3) % 5 };
            d.extend([v, (v + 40) / 2, 200 - v / 2].map(|v| v.clamp(0, 255) as u8));
        }
    }
    rgb_to_frame(&Rgb { w, h, d })
}

/// 可変の最上位ブロック・参照・GOP、ブロックバッファー、PQMF、道具をすべて使っても、復号結果は符号器と一致する。
#[test]
fn all_tools_match_encoder() {
    use fvc2::fast::FastCfg;
    let fr: Vec<Frame> = (0..40).map(|t| scenes(328, 200, t)).collect();
    let fast = Some(FastCfg { subpel: 1, small: true, ref2: true, round: 0.28, quiet: 0.05, keep: 2, rdoq: true, satd: true });
    let effort = Effort { modes: 2, bt: 0, tx: 0, blend: 0, fast: false, bi: 1, quick: true, ktx: 2, warp: 1, far: true, filt: 4, tools: 15 };
    let base = Config { qp: 512, effort, fast, rd: true, filter: 3, aq: 1.8, scenecut: true, qp_off: [-40, 24, 48, 72, 88, 96], ..Config::default() };
    std::thread::scope(|s| {
        for (qp, sb, refs, gop, gop_auto, keyint) in [(200, 6, 4, 8, false, 0), (512, 7, 7, 32, true, 0), (640, 8, 2, 13, false, 25), (900, 8, 1, 5, false, 0)] {
            let c = Config { qp, sb, refs, gop, gop_auto, keyint, ..base.clone() };
            let fr = &fr;
            s.spawn(move || {
                let (d, r, t) = stream(fr, c);
                let o = decode(&d).unwrap();
                for (i, (a, b)) in o.iter().zip(&r).enumerate() {
                    assert!(a == b, "qp {qp} sb {sb} refs {refs} gop {gop}: frame {i} ({:?}) differs", t[i]);
                }
                assert_eq!(o.len(), r.len());
            });
        }
    });
    // 前の場面に戻ったとき、バッファーで符号量が減る
    let size = |buffer| stream(&fr, Config { buffer, gop: 8, ..base.clone() }).0.len();
    let (a, b) = (size(false), size(true));
    assert!(b < a, "{b} >= {a}");
}

/// 実写での確認: FVC2_Y4M=動画 FVC2_QPS=qp,... cargo test --release -- --ignored real_video
#[test]
#[ignore]
fn real_video_matches_encoder() {
    use fvc2::fast::FastCfg;
    let d = std::fs::read(std::env::var("FVC2_Y4M").unwrap()).unwrap();
    let e = d.iter().position(|&b| b == b'\n').unwrap();
    let hd = String::from_utf8_lossy(&d[..e]).to_string();
    let dim = |c: char| hd.split(' ').find_map(|s| s.strip_prefix(c)?.parse::<usize>().ok()).unwrap();
    let (w, h) = (dim('W'), dim('H'));
    let fr: Vec<Frame> = d[e + 1..]
        .chunks_exact(6 + w * h * 3 / 2)
        .take(std::env::var("FVC2_N").map_or(33, |v| v.parse().unwrap()))
        .map(|b| {
            let mut f = Frame::new(w, h);
            let mut p = 6;
            for pl in &mut f.p {
                let n = pl.v.len();
                pl.v.iter_mut().zip(&b[p..p + n]).for_each(|(v, &b)| *v = (b as i16) << 2);
                p += n;
            }
            f
        })
        .collect();
    let fast = Some(FastCfg { subpel: 1, small: true, ref2: true, round: 0.28, quiet: 0.05, keep: 2, rdoq: true, satd: true });
    let effort = Effort { modes: 2, bt: 1, tx: 0, blend: 0, fast: false, bi: 1, quick: true, ktx: 2, warp: 2, far: true, filt: 12, tools: std::env::var("FVC2_TOOLS").map_or(15, |v| v.parse().unwrap()) };
    for qp in std::env::var("FVC2_QPS").unwrap().split(',').map(|q| q.parse().unwrap()) {
        let c = Config { qp, effort, fast, rd: true, filter: 3, aq: 1.8, scenecut: true, qp_off: [-40, 24, 48, 72, 88, 96], refs: 4, gop: 32, gop_auto: true, keyint: 250, ..Config::default() };
        let (d, r, t) = stream(&fr, c);
        for (i, (a, b)) in decode(&d).unwrap().iter().zip(&r).enumerate() {
            let k = (0..3).find_map(|p| (0..a.p[p].v.len()).find(|&k| a.p[p].v[k] != b.p[p].v[k]).map(|k| (p, k % a.p[p].w, k / a.p[p].w)));
            assert!(k.is_none(), "qp {qp} frame {i} ({:?}): plane, x, y = {k:?}", t[i]);
        }
    }
}
