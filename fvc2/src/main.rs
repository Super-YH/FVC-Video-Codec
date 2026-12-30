use fvc2::codec::*;
use fvc2::entropy::{Cls, Model};
use fvc2::frame::*;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};

const USAGE: &str = "使い方:
  fvc2 enc <入力.ppm|.y4m> <出力.fv2> [オプション]
  fvc2 dec <入力.fv2> <出力.ppm|.y4m>
  fvc2 train <出力 prior.bin> <学習画像.ppm>...
オプション:
  -q N             量子化 (0-127、既定 48。8 増えると量子化幅が 2 倍)
  --target-bytes N 静止画を N バイト以下に収める
  --effort 0..3    探索の量 (既定 1)
  --frames N       符号化するフレーム数
  --keyint N       I フレームの間隔
  --cqp N          色差の量子化の差
  --lambda X       λ の係数
  --no-dirtx       方向走査 DCT を使わない
  --no-filter      学習済みフィルターを使わない
  --quiet          統計を出さない";

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn effort(k: usize) -> fvc2::block::Effort {
    use fvc2::block::Effort as E;
    [E { modes: 2, bt: 0, tx: 0, blend: 0 }, E { modes: 3, bt: 2, tx: 1, blend: 5 }, E { modes: 6, bt: 3, tx: 2, blend: 8 }, E { modes: 12, bt: 3, tx: 12, blend: 12 }][k.min(3)]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}

fn run() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("enc") if a.len() >= 3 => enc(&a[1], &a[2], &a[3..]),
        Some("dec") if a.len() == 3 => dec(&a[1], &a[2]),
        Some("train") if a.len() >= 3 => train(&a[1], &a[2..]),
        Some("dump") if a.len() >= 3 => dump(&a[1], &a[2..]),
        _ => Err(USAGE.into()),
    }
}

/// フィルターの学習用: (大きさ, qp, 原画, 復元画像, ブロック境界) を書き出す。
fn dump(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let qps: Vec<i32> = std::env::var("FVC2_QPS")?.split(',').map(|v| v.parse().unwrap()).collect();
    let jobs: Vec<(&String, i32)> = o.pos.iter().flat_map(|p| qps.iter().map(move |&q| (p, q))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let w = std::sync::Mutex::new(BufWriter::new(File::create(out)?));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(p, q)) = jobs.get(k) else { break };
                let f = rgb_to_frame(&read_ppm(BufReader::new(File::open(p).unwrap())).unwrap());
                let f = f.resized(f.p[0].w / 8 * 8, f.p[0].h / 8 * 8);
                let mut cfg = o.cfg.clone();
                cfg.par = false;
                let (rec, un) = encode_raw(&f, &cfg, q, Model::pretrained());
                let mut b: Vec<u8> = vec![];
                for v in [f.p[0].w as i32, f.p[0].h as i32, q] {
                    b.extend(v.to_le_bytes());
                }
                for g in [&f, &rec] {
                    for p in &g.p {
                        b.extend(p.v.iter().flat_map(|v| v.to_le_bytes()));
                    }
                }
                b.extend(un.v.iter().flat_map(|u| [u.lw, u.lh, u.nb[0], u.mode]));
                w.lock().unwrap().write_all(&b).unwrap();
            });
        }
    });
    Ok(())
}

struct Opt {
    cfg: Config,
    target: Option<usize>,
    frames: usize,
    quiet: bool,
    pos: Vec<String>,
}

fn opts(a: &[String]) -> R<Opt> {
    let mut o = Opt { cfg: Config::default(), target: None, frames: usize::MAX, quiet: false, pos: vec![] };
    let mut it = a.iter();
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or(format!("{k} に値がありません"));
        match k.as_str() {
            "-q" => o.cfg.qp = v()?.parse()?,
            "--target-bytes" => o.target = Some(v()?.parse()?),
            "--effort" => o.cfg.effort = effort(v()?.parse()?),
            "--frames" => o.frames = v()?.parse()?,
            "--keyint" => o.cfg.keyint = v()?.parse()?,
            "--cqp" => o.cfg.cqp_off = v()?.parse()?,
            "--lambda" => o.cfg.lambda = v()?.parse()?,
            "--cw" => o.cfg.chroma_weight = v()?.parse()?,
            "--no-dirtx" => o.cfg.dirtx = false,
            "--blend" => o.cfg.effort.blend = v()?.parse()?,
            "--no-filter" => o.cfg.filter = false,
            "--quiet" => o.quiet = true,
            s if s.starts_with('-') => return Err(format!("不明なオプション {s}\n{USAGE}").into()),
            s => o.pos.push(s.to_string()),
        }
    }
    Ok(o)
}

fn enc(i: &str, out: &str, rest: &[String]) -> R<()> {
    let o = opts(rest)?;
    let t0 = std::time::Instant::now();
    if i.ends_with(".y4m") {
        let mut y = Y4m::open(BufReader::new(File::open(i)?))?;
        let mut w = BufWriter::new(File::create(out)?);
        let hd = seq_header(y.w, y.h, y.fps);
        w.write_all(&hd)?;
        let mut e = Encoder::new(y.w, y.h, o.cfg);
        let (mut n, mut tot, mut ps) = (0, hd.len(), 0.0);
        while let Some(f) = if n < o.frames { y.next()? } else { None } {
            let c = e.frame(&f);
            w.write_all(&c.data)?;
            let p = psnr8(&f.p[0], &c.rec.p[0]);
            if !o.quiet {
                println!("{n} {:?} {} B  Y {p:.2} dB", c.ty, c.data.len());
            }
            n += 1;
            tot += c.data.len();
            ps += p;
        }
        w.flush()?;
        let s = t0.elapsed().as_secs_f64();
        println!("{n} フレーム  {tot} B  平均 Y {:.3} dB  {:.2} fps", ps / n.max(1) as f64, n as f64 / s);
        return Ok(());
    }
    let rgb = read_ppm(BufReader::new(File::open(i)?))?;
    let f = rgb_to_frame(&rgb);
    let (d, rec, qp, stat) = if let Some(t) = o.target {
        let (d, r, q) = encode_still_target(&f, &o.cfg, t);
        (d, r, q, None)
    } else {
        let mut e = Encoder::new(f.p[0].w, f.p[0].h, o.cfg.clone());
        let c = e.frame(&f);
        let mut d = seq_header(f.p[0].w, f.p[0].h, (0, 1));
        d.extend(&c.data);
        (d, c.rec, o.cfg.qp, Some(e.stat))
    };
    std::fs::write(out, &d)?;
    println!(
        "{} B  qp {qp}  Y {:.3}  U {:.2}  V {:.2}  RGB {:.3} dB  {:.1} 秒",
        d.len(), psnr8(&f.p[0], &rec.p[0]), psnr8(&f.p[1], &rec.p[1]), psnr8(&f.p[2], &rec.p[2]),
        psnr_rgb(&rgb, &frame_to_rgb(&rec)), t0.elapsed().as_secs_f64()
    );
    if let (Some(s), false) = (stat, o.quiet) {
        let n = [Cls::Split, Cls::Mode, Cls::Angle, Cls::CMode, Cls::Tx, Cls::Bands, Cls::K, Cls::Zero, Cls::Mag, Cls::Sign, Cls::Inter, Cls::Mvd, Cls::Filt, Cls::Blend, Cls::Mode2, Cls::Angle2];
        println!("  内訳 [B]: {}", n.iter().map(|c| format!("{c:?} {:.0}", s[*c as usize] / 8.0)).collect::<Vec<_>>().join("  "));
    }
    Ok(())
}

fn dec(i: &str, out: &str) -> R<()> {
    let b = std::fs::read(i)?;
    let mut d = Decoder::new(&b)?;
    let mut w = BufWriter::new(File::create(out)?);
    let y4m = out.ends_with(".y4m");
    if y4m {
        let f = if d.fps.0 == 0 { (1, 1) } else { d.fps };
        writeln!(w, "YUV4MPEG2 W{} H{} F{}:{} Ip A1:1 C420jpeg", d.w, d.h, f.0, f.1)?;
    }
    while let Some(f) = d.next()? {
        if y4m {
            w.write_all(b"FRAME\n")?;
            w.write_all(&f.to_yuv420())?;
        } else {
            write_ppm(&mut w, &frame_to_rgb(&f))?;
            break;
        }
    }
    w.flush()?;
    Ok(())
}

/// 学習画像を実際に符号化し、その統計で確率モデルの初期値を作る。
/// 1 周ごとに、前の周のモデルで決めた符号化結果から作り直す。
fn train(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let fr: Vec<Frame> = o.pos.iter().map(|p| Ok(rgb_to_frame(&read_ppm(BufReader::new(File::open(p)?))?))).collect::<R<_>>()?;
    let qps: Vec<i32> = std::env::var("FVC2_QPS").ok().map(|s| s.split(',').map(|v| v.parse().unwrap()).collect()).unwrap_or(vec![44, 50, 56]);
    let rounds: usize = std::env::var("FVC2_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut cur = Model::blank();
    if let Ok(b) = std::fs::read(out) {
        cur.load(&b);
    }
    let jobs: Vec<(usize, i32)> = (0..fr.len()).flat_map(|i| qps.iter().map(move |&q| (i, q))).collect();
    for r in 0..rounds {
        // 探索は固定モデルで並列に行い、復号しながら 1 つのモデルを順に更新する
        let mut search = cur.clone();
        search.set_runtime();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let res = std::sync::Mutex::new(vec![None; jobs.len()]);
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(i, q)) = jobs.get(k) else { break };
                    let f = fr[i].resized(fr[i].p[0].w / 8 * 8, fr[i].p[0].h / 8 * 8);
                    let trace = encode_trace(&f, &o.cfg, q, search.clone());
                    res.lock().unwrap()[k] = Some(trace);
                });
            }
        });
        let res = res.into_inner().unwrap();
        let bits: f64 = res.iter().map(|t| t.as_ref().unwrap().1).sum();
        let mut m = Model::blank();
        // 並びの偏りを避けるため、画像の順を混ぜて 2 周
        for (pass, lr) in [(0usize, 6), (1, 2)] {
            m.lr = lr;
            for k in 0..jobs.len() {
                m.replay(&res[(k * 37 + pass * 11) % jobs.len()].as_ref().unwrap().0);
            }
        }
        std::fs::write(out, m.save())?;
        println!("周 {r}: {:.0} B (この周の探索での合計)", bits / 8.0);
        cur = m;
    }
    Ok(())
}
