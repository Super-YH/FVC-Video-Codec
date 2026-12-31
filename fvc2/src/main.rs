use fvc2::block::Effort;
use fvc2::codec::*;
use fvc2::entropy::{Cls, Model, CLASSES};
use fvc2::fast::FastCfg;
use fvc2::frame::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, IsTerminal, Read, Write};
use std::time::Instant;

const USAGE: &str = "FVC2 - experimental image/video codec

Usage:
  fvc2 enc  <input.ppm|input.y4m|-> <output.fv2> [options]   encode (- = Y4M from stdin)
  fvc2 dec  <input.fv2> <output.ppm|output.y4m|->            decode (- = Y4M to stdout)
  fvc2 info <input.fv2>                                      list the frames in a file

Rate control:
  -q, --qp N           quantizer, 0-1024 (default 512; +64 doubles the step size)
  --target-bytes N     still images only: best quality that fits in N bytes

Speed / quality:
  -p, --preset NAME    ultrafast                        single-pass real-time path
                       fast  medium  slow               video: RD search (default: slow)
                       slower  veryslow                 more candidates, much slower
                       (still images default to slower; from slow upwards they
                       also use the learned loop filter)
  --filter MODE        none | deblock | restore | learned  override the preset's loop filter
  --cqp N              chroma quantizer offset, steps of 4 (default 32)
  --lambda X           rate-distortion multiplier (default 0.07 video, 0.11 still)

Video:
  --keyint N           distance between I frames (default 250, 0 = first frame only)
  --gop N|auto[:MAX]   group length 1-64 (1 = no B frames); auto picks 16..MAX by motion
                       (default auto:32; ultrafast 8)
  --refs N             reference frames, 1-8 (default 4)
  --sb N               superblock size 64 | 128 | 256 | auto (128 above 640x480)
  --tools LIST         all | none | any of e8,tns,band,line (default all from medium up)
  --no-buffer          do not keep blocks in the block buffer (returning scenes/background)
  --no-shape           no loop filter with coefficients chosen by local edge shape
  --no-middle          no motion-interpolated middle frame as an extra reference
  --no-pqmf            no in-loop correction of the PQMF band images
  --no-scenecut        do not detect scene cuts (a cut switches the block buffer page)
  --qpoff I,B1..B5     qp offsets of I and the five B levels
  --aq F               strength of per-block qp from temporal importance, 0 = off [1.8]
  --no-flat            do not weight colour in flat areas nor repaint them (low bitrates)
  --no-denoise         do not temporally filter reference frames before coding
                       (slow and above; the filter averages out noise)
  --frames N           stop after N frames
  --seek N             skip the first N frames

Output:
  -v, --verbose        one line per frame
  --quiet              errors only
  --no-psnr            do not measure PSNR (slightly faster)
  -h, --help           this text";

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn main() {
    let r = run();
    fvc2::prof::report();
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() || a.iter().any(|s| s == "-h" || s == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    match a[0].as_str() {
        "enc" => enc(&a[1..]),
        "dec" => dec(&a[1..]),
        "info" if a.len() == 2 => info(&a[1]),
        "train-shape" if a.len() >= 3 => train_shape(&a[1], &a[2..]),
        "train" if a.len() >= 3 => train(&a[1], &a[2..]),
        "traces" if a.len() >= 3 => traces(&a[1], &a[2..]),
        "dump" if a.len() >= 3 => dump(&a[1], &a[2..]),
        s => Err(format!("unknown command or missing arguments: {s} (try --help)").into()),
    }
}

#[derive(Default)]
struct Opt {
    preset: Option<String>,
    qp: Option<i32>,
    filter: Option<u8>,
    cqp: Option<i32>,
    lambda: Option<f32>,
    keyint: Option<usize>,
    gop: Option<usize>,
    qpoff: Option<Vec<i32>>,
    no_denoise: bool,
    no_flat: bool,
    no_scenecut: bool,
    no_buffer: bool,
    no_pqmf: bool,
    no_middle: bool,
    no_shape: bool,
    gop_auto: bool,
    refs: Option<usize>,
    tools: Option<u8>,
    sb: usize,
    aq: Option<f32>,
    target: Option<usize>,
    frames: Option<usize>,
    seek: usize,
    quiet: bool,
    verbose: bool,
    no_psnr: bool,
    pos: Vec<String>,
}

/// --tools の名前と `Effort::tools` のビット
const TOOLS: [(&str, u8); 4] = [("e8", 1), ("tns", 2), ("band", 4), ("line", 8)];

const PRESETS: [&str; 7] = ["ultrafast", "fast", "medium", "slow", "slower", "veryslow", "placebo"];

fn opts(a: &[String]) -> R<Opt> {
    let mut o = Opt::default();
    let mut it = a.iter();
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or(format!("{k} needs a value"));
        fn num<T: std::str::FromStr>(k: &str, s: &str) -> R<T> {
            s.parse().map_err(|_| format!("invalid value for {k}: {s}").into())
        }
        match k.as_str() {
            "-q" | "--qp" => {
                let q = num(k, v()?)?;
                if !(0..=1024).contains(&q) {
                    return Err("--qp must be between 0 and 1024".into());
                }
                o.qp = Some(q);
            }
            "-p" | "--preset" => {
                let p = v()?;
                if !PRESETS.contains(&p.as_str()) {
                    return Err(format!("unknown preset {p} (choose from: {})", PRESETS.join(", ")).into());
                }
                o.preset = Some(p.clone());
            }
            "--filter" => {
                o.filter = Some(match v()?.as_str() {
                    "none" => 0,
                    "learned" => 1,
                    "deblock" => 2,
                    "restore" => 3,
                    s => return Err(format!("unknown filter {s} (none, deblock, restore, learned)").into()),
                })
            }
            "--cqp" => o.cqp = Some(num(k, v()?)?),
            "--qpoff" => o.qpoff = Some(v()?.split(',').map(|s| num(k, s)).collect::<R<Vec<i32>>>()?),
            "--lambda" => o.lambda = Some(num(k, v()?)?),
            "--keyint" => o.keyint = Some(num(k, v()?)?),
            "--aq" => o.aq = Some(num(k, v()?)?),
            "--no-flat" => o.no_flat = true,
            "--no-denoise" => o.no_denoise = true,
            "--gop" => {
                let s = v()?;
                let (a, n) = s.split_once(':').unwrap_or((s, "32"));
                o.gop_auto = a == "auto";
                o.gop = Some(num(k, if o.gop_auto { n } else { a })?);
                if !matches!(o.gop, Some(1..=64)) {
                    return Err("--gop must be 1-64, auto or auto:MAX".into());
                }
            }
            "--refs" => {
                o.refs = Some(num(k, v()?)?);
                if !matches!(o.refs, Some(1..=8)) {
                    return Err("--refs must be 1-8".into());
                }
            }
            "--sb" => {
                o.sb = match v()?.as_str() {
                    "auto" => 0,
                    "64" => 6,
                    "128" => 7,
                    "256" => 8,
                    _ => return Err("--sb must be 64, 128, 256 or auto".into()),
                }
            }
            "--tools" => {
                let mut t = 0;
                for s in v()?.split(',').filter(|s| !s.is_empty() && *s != "none") {
                    t |= if s == "all" { 15 } else { TOOLS.iter().find(|t| t.0 == s).ok_or(format!("unknown tool {s} (all, none, e8, tns, band, line)"))?.1 };
                }
                o.tools = Some(t);
            }
            "--no-buffer" => o.no_buffer = true,
            "--no-middle" => o.no_middle = true,
            "--no-shape" => o.no_shape = true,
            "--no-pqmf" => o.no_pqmf = true,
            "--no-scenecut" => o.no_scenecut = true,
            "--target-bytes" => o.target = Some(num(k, v()?)?),
            "--frames" => o.frames = Some(num(k, v()?)?),
            "--seek" => o.seek = num(k, v()?)?,
            "-v" | "--verbose" => o.verbose = true,
            "--quiet" => o.quiet = true,
            "--no-psnr" => o.no_psnr = true,
            s if s.starts_with('-') && s.len() > 1 => return Err(format!("unknown option {s} (try --help)").into()),
            s => o.pos.push(s.to_string()),
        }
    }
    Ok(o)
}

fn config(o: &Opt, video: bool) -> (Config, String) {
    let name = o.preset.clone().unwrap_or(if video { "slow" } else { "slower" }.into());
    let e = |modes, bt, tx, blend| Effort { modes, bt, tx, blend, fast: false, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 };
    let quick = Effort { modes: 1, bt: 0, tx: 0, blend: 0, fast: true, bi: 0, quick: false, ktx: 0, warp: 0, far: false, filt: 0, tools: 0 };
    let v = |modes, bt, blend, bi| Effort { modes, bt, tx: 0, blend, fast: false, bi, quick: true, ktx: 2, warp: if bi > 0 { modes.div_ceil(2) } else { 0 }, far: bi > 0, filt: if bi > 0 { 12 } else { 0 }, tools: if bi > 0 { 15 } else { 0 } };
    let rdme = |subpel, quiet, keep| Some(FastCfg { subpel, small: true, ref2: true, round: 0.28, quiet, keep, rdoq: true, satd: true });
    let (mut effort, fast) = match name.as_str() {
        // 動画は波状並列の RD 決定。ultrafast だけは動きと変換を 1 度で決める経路
        "fast" if video => (v(2, 0, 0, 0), rdme(1, 0.065, 4)),
        "medium" if video => (v(2, 0, 0, 1), rdme(1, 0.05, 3)),
        "slow" if video => (v(4, 0, 0, 1), rdme(1, 0.035, 0)),
        "slower" if video => (v(5, 1, 1, 2), rdme(2, 0.035, 0)),
        "veryslow" | "placebo" if video => (v(8, 2, 1, 4), rdme(2, 0.035, 0)),
        "ultrafast" => (quick, Some(FastCfg { subpel: 0, small: false, ref2: true, round: 0.28, quiet: 0.07, keep: 0, rdoq: false, satd: false })),
        "fast" => (quick, Some(FastCfg { subpel: 1, small: true, ref2: true, round: 0.28, quiet: 0.07, keep: 0, rdoq: false, satd: true })),
        "medium" => (quick, Some(FastCfg { subpel: 2, small: true, ref2: true, round: 0.28, quiet: 0.035, keep: 0, rdoq: true, satd: true })),
        "slow" => (e(2, 0, 0, 0), None),
        "slower" => (e(3, 2, 1, 5), None),
        "veryslow" => (e(6, 3, 2, 8), None),
        _ => (e(12, 3, 12, 12), None),
    };
    if let Some(t) = o.tools.filter(|_| !effort.fast) {
        effort.tools = t;
    }
    let d = Config::default();
    let c = Config {
        qp: o.qp.unwrap_or(512),
        cqp_off: o.cqp.unwrap_or(d.cqp_off) / 4 * 4,
        effort,
        lambda: o.lambda.unwrap_or(if video && !effort.fast { 0.07 } else if video { 0.09 } else { d.lambda }),
        filter: o.filter.unwrap_or(if fast.is_none() { 1 } else if effort.fast { 2 } else { 3 }),
        keyint: o.keyint.unwrap_or(250),
        fast,
        denoise: !o.no_denoise,
        color: !effort.fast && !o.no_flat,
        repaint: !effort.fast && !o.no_flat,
        aq: o.aq.unwrap_or(1.8),
        refs: o.refs.unwrap_or(d.refs),
        sb: o.sb,
        buffer: !o.no_buffer,
        pqmf: !o.no_pqmf,
        middle: !o.no_middle && !effort.fast,
        shape: !o.no_shape && !effort.fast,
        gop_auto: video && (o.gop_auto || o.gop.is_none() && !effort.fast),
        scenecut: video && !o.no_scenecut,
        rd: fast.is_some() && !effort.fast,
        gop: if video { o.gop.unwrap_or(if effort.fast { 8 } else { 32 }) } else { 1 },
        qp_off: if let Some(Ok(v)) = o.qpoff.clone().map(<[i32; 6]>::try_from) { v } else if video && effort.fast { [-40, 24, 40, 56, 64, 72] } else if video { [-32, 16, 36, 60, 80, 92] } else { [0; 6] },
        ..d
    };
    (c, name)
}

const FILTERS: [&str; 4] = ["none", "learned", "deblock", "restore"];

fn describe(c: &Config, name: &str) {
    let e = &c.effort;
    if c.rd {
        println!("Preset : {name} (video RD search: {} candidates, rectangle depth {}, blend {}, {} bi-pred refinements)", e.modes, e.bt, e.blend, e.bi);
    } else {
        match &c.fast {
        Some(f) => println!(
            "Preset : {name} (real-time path: min block {}, sub-pel passes {}, {} reference frame{})",
            if f.small { "8x8" } else { "16x16" }, f.subpel, if f.ref2 { 2 } else { 1 }, if f.ref2 { "s" } else { "" }
        ),
        None => println!("Preset : {name} (full search: {} modes, rectangle depth {}, blend {}, directional DCT {})", e.modes, e.bt, e.blend, e.tx),
    }
    }
    println!(
        "Coding : qp {} (step {:.2}), chroma {:+}, lambda {}, loop filter: {}, threads {}",
        c.qp, fvc2::residual::step(c.qp) as f64 / 64.0, c.cqp_off, c.lambda, FILTERS[c.filter as usize],
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );
}

const NAMES: [(&str, &[Cls]); 7] = [
    ("partition", &[Cls::Split]),
    ("prediction", &[Cls::Mode, Cls::Angle, Cls::CMode, Cls::Tx, Cls::Inter, Cls::Blend, Cls::Mode2, Cls::Angle2]),
    ("motion", &[Cls::Mvd]),
    ("bands+pulses", &[Cls::Bands, Cls::K]),
    ("coefficients", &[Cls::Zero, Cls::Mag]),
    ("signs", &[Cls::Sign]),
    ("tools", &[Cls::Tool, Cls::Lattice, Cls::Line]),
];

fn breakdown(s: &[f64; CLASSES.len()]) {
    let t: f64 = s.iter().sum::<f64>().max(1.0);
    let v: Vec<String> = NAMES.iter().map(|(n, c)| format!("{n} {:.1}%", c.iter().map(|&c| s[c as usize]).sum::<f64>() / t * 100.0)).collect();
    println!("Bits   : {}", v.join(", "));
}

fn hms(s: f64) -> String {
    let s = s.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

fn size(b: usize) -> String {
    if b < 10_000 { format!("{b} bytes") } else if b < 10_000_000 { format!("{:.1} KiB", b as f64 / 1024.0) } else { format!("{:.2} MiB", b as f64 / 1048576.0) }
}

fn enc(a: &[String]) -> R<()> {
    let o = opts(a)?;
    let [input, output] = o.pos.as_slice() else { return Err("enc needs an input and an output file".into()) };
    if input != "-" && !input.ends_with(".y4m") {
        return enc_still(input, output, &o);
    }
    let bytes = if input == "-" { 0 } else { std::fs::metadata(input)?.len() as usize };
    let r: Box<dyn BufRead + Send> = if input == "-" { Box::new(BufReader::with_capacity(1 << 20, std::io::stdin())) } else { Box::new(BufReader::with_capacity(1 << 20, File::open(input)?)) };
    let y = Y4m::open(r)?;
    if o.target.is_some() {
        return Err("--target-bytes works with still images only".into());
    }
    let (cfg, name) = config(&o, true);
    let (w, h, fps) = (y.w, y.h, y.fps);
    let raw = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
    let rate = fps.0 as f64 / fps.1.max(1) as f64;
    let total = (bytes / (raw + 6)).saturating_sub(o.seek).min(o.frames.unwrap_or(usize::MAX));
    if !o.quiet {
        println!("FVC2 encoder {}", env!("CARGO_PKG_VERSION"));
        println!("Input  : {input}  {w}x{h}  {rate:.3} fps  4:2:0 8-bit{}", if total > 0 { format!("  {total} frames ({})", hms(total as f64 / rate)) } else { String::new() });
        println!("Output : {output}");
        describe(&cfg, &name);
        println!("GOP    : I every {} frames, group of {}{}, {} references, qp offsets I {:+} / B {:?}", if cfg.keyint > 0 { cfg.keyint.to_string() } else { "-".into() }, if cfg.gop_auto { "up to " } else { "" }, cfg.gop, cfg.refs, cfg.qp_off[0], &cfg.qp_off[1..]);
    }
    let mut out = BufWriter::new(File::create(output)?);
    let hd = seq_header(w, h, fps, &cfg);
    out.write_all(&hd)?;
    let t0 = Instant::now();
    // 読み込みは別スレッド
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    let (seek, max) = (o.seek, o.frames.unwrap_or(usize::MAX));
    let reader = std::thread::spawn(move || -> std::io::Result<()> {
        let mut y = y;
        for i in 0.. {
            if i >= seek.saturating_add(max) {
                break;
            }
            match y.next()? {
                Some(f) if i >= seek => {
                    if tx.send(f).is_err() {
                        break;
                    }
                }
                Some(_) => {}
                None => break,
            }
        }
        Ok(())
    });
    let mut e = Encoder::new(w, h, cfg);
    let mut st = Stats { bytes: hd.len(), rate, total, w, h, raw, t0, last: t0, tty: std::io::stdout().is_terminal(), ..Stats::default_at(t0) };
    let mut wait = std::collections::BTreeMap::new();
    let mut n = 0;
    let mut end = false;
    while !end {
        let v = match rx.recv() {
            Ok(f) => {
                let v = e.push(&f);
                wait.insert(n, f);
                n += 1;
                v
            }
            Err(_) => {
                end = true;
                e.flush()
            }
        };
        for c in v {
            out.write_all(&c.data)?;
            st.add(&c, &wait.remove(&c.poc).unwrap(), &o);
        }
    }
    reader.join().unwrap()?;
    out.flush()?;
    if st.n == 0 {
        return Err("no frames to encode".into());
    }
    st.summary(&o);
    Ok(())
}

struct Stats {
    n: usize,
    bytes: usize,
    total: usize,
    rate: f64,
    w: usize,
    h: usize,
    raw: usize,
    t0: Instant,
    last: Instant,
    tty: bool,
    ty: [(usize, usize, f64, f64); 4], // 数, バイト, qp の和, PSNR の和
    sse: [f64; 3],
    stat: [f64; CLASSES.len()],
}

impl Stats {
    fn default_at(t: Instant) -> Self {
        Stats { n: 0, bytes: 0, total: 0, rate: 0.0, w: 0, h: 0, raw: 0, t0: t, last: t, tty: false, ty: [(0, 0, 0.0, 0.0); 4], sse: [0.0; 3], stat: [0.0; CLASSES.len()] }
    }
    fn kbps(&self) -> f64 {
        self.bytes as f64 * 8.0 * self.rate / self.n.max(1) as f64 / 1000.0
    }
    fn add(&mut self, c: &Coded, f: &Frame, o: &Opt) {
        let p: Vec<f64> = if o.no_psnr {
            vec![]
        } else {
            (0..3)
                .map(|i| {
                    let e = sse8(&f.p[i], &c.rec.f.p[i]);
                    self.sse[i] += e;
                    psnr(e, f.p[i].v.len() as f64)
                })
                .collect()
        };
        let t = &mut self.ty[c.ty as usize];
        *t = (t.0 + 1, t.1 + c.data.len(), t.2 + c.qp as f64, t.3 + p.first().unwrap_or(&0.0));
        for (a, b) in self.stat.iter_mut().zip(&c.stat) {
            *a += b;
        }
        self.bytes += c.data.len();
        self.n += 1;
        if o.quiet {
            return;
        }
        let fps = self.n as f64 / self.t0.elapsed().as_secs_f64();
        if o.verbose {
            let q = if p.is_empty() { String::new() } else { format!("  PSNR Y {:6.2} U {:6.2} V {:6.2}", p[0], p[1], p[2]) };
            println!("frame {:5}  {:<4}  qp {:4}  {:8} bytes{q}  {:7.1} kbps  {fps:6.1} fps", c.poc, tname(c.ty), c.qp, c.data.len(), self.kbps());
        } else if self.tty && self.last.elapsed().as_millis() > 200 {
            self.last = Instant::now();
            let left = if self.total > 0 { format!("[{:5.1}%] {}/{}", self.n as f64 * 100.0 / self.total as f64, self.n, self.total) } else { format!("{}", self.n) };
            let eta = if self.total > self.n { format!("  eta {}", hms((self.total - self.n) as f64 / fps)) } else { String::new() };
            let q = p.first().map_or(String::new(), |p| format!("  Y {p:.2} dB"));
            print!("\r{left} frames  {fps:.1} fps  {:.1} kbps  {}{q}{eta}    ", self.kbps(), size(self.bytes));
            let _ = std::io::stdout().flush();
        }
    }
    fn summary(&self, o: &Opt) {
        let s = self.t0.elapsed().as_secs_f64();
        let nf = self.n as f64;
        if self.tty && !o.verbose && !o.quiet {
            print!("\r{:90}\r", "");
        }
        if !o.quiet {
            println!();
            for t in [FrameType::I, FrameType::P, FrameType::B, FrameType::Copy] {
                let (n, b, q, p) = self.ty[t as usize];
                if n > 0 {
                    let ps = if o.no_psnr { String::new() } else { format!("   avg PSNR Y {:.2} dB", p / n as f64) };
                    println!("{:<7}: {n:5} frames   avg qp {:5.1}   avg size {:9.1} bytes{ps}", tname(t), q / n as f64, b as f64 / n as f64);
                }
            }
            breakdown(&self.stat);
            let bpp = self.bytes as f64 * 8.0 / (nf * (self.w * self.h) as f64);
            println!("Size   : {}  ({:.1}:1, {bpp:.4} bits/pixel)", size(self.bytes), self.raw as f64 * nf / self.bytes as f64);
            if !o.no_psnr {
                let c = (self.w.div_ceil(2) * self.h.div_ceil(2)) as f64;
                println!("PSNR   : Y {:.3}  U {:.3}  V {:.3} dB (global), Y {:.3} dB (frame average)", psnr(self.sse[0] / nf, (self.w * self.h) as f64), psnr(self.sse[1] / nf, c), psnr(self.sse[2] / nf, c), self.ty.iter().map(|t| t.3).sum::<f64>() / nf);
            }
            println!("Encoded {} frames in {:.2} s: {:.2} fps, {:.2} kbps", self.n, s, nf / s, self.kbps());
        }
    }
}

fn tname(t: FrameType) -> &'static str {
    match t {
        FrameType::I => "I",
        FrameType::P => "P",
        FrameType::B => "B",
        FrameType::Copy => "COPY",
    }
}

fn enc_still(input: &str, output: &str, o: &Opt) -> R<()> {
    let rgb = read_ppm(BufReader::new(File::open(input)?))?;
    let f = rgb_to_frame(&rgb);
    let (cfg, name) = config(o, false);
    if !o.quiet {
        println!("FVC2 encoder {}", env!("CARGO_PKG_VERSION"));
        println!("Input  : {input}  {}x{}  RGB 8-bit still image", rgb.w, rgb.h);
        println!("Output : {output}{}", o.target.map_or(String::new(), |t| format!("  (target {t} bytes)")));
        describe(&cfg, &name);
    }
    let t0 = Instant::now();
    let (d, rec, qp, stat) = if let Some(t) = o.target {
        encode_still_target(&f, &cfg, t)
    } else {
        let c = encode_still(&f, &cfg);
        let mut d = seq_header(rgb.w, rgb.h, (0, 1), &cfg);
        d.extend(&c.data);
        (d, c.rec.f.resized(rgb.w, rgb.h), c.qp, c.stat)
    };
    std::fs::write(output, &d)?;
    if let Some(t) = o.target.filter(|&t| d.len() > t) {
        eprintln!("warning: could not reach {t} bytes, wrote {}", d.len());
    }
    if o.quiet {
        return Ok(());
    }
    breakdown(&stat);
    println!("Size   : {} bytes  (qp {qp}, {:.4} bits/pixel, {:.0}:1)", d.len(), d.len() as f64 * 8.0 / (rgb.w * rgb.h) as f64, rgb.d.len() as f64 / d.len() as f64);
    if !o.no_psnr {
        println!("PSNR   : Y {:.3}  U {:.3}  V {:.3}  RGB {:.3} dB", psnr8(&f.p[0], &rec.p[0]), psnr8(&f.p[1], &rec.p[1]), psnr8(&f.p[2], &rec.p[2]), psnr_rgb(&rgb, &frame_to_rgb(&rec)));
    }
    println!("Time   : {:.2} s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn dec(a: &[String]) -> R<()> {
    let o = opts(a)?;
    let [i, out] = o.pos.as_slice() else { return Err("dec needs an input and an output file".into()) };
    let b = std::fs::read(i)?;
    let mut d = Decoder::new(&b)?;
    let quiet = o.quiet || out == "-";
    let mut w: Box<dyn Write> = if out == "-" { Box::new(BufWriter::new(std::io::stdout())) } else { Box::new(BufWriter::with_capacity(1 << 20, File::create(out)?)) };
    let y4m = out == "-" || out.ends_with(".y4m");
    if !quiet {
        println!("FVC2 decoder {}", env!("CARGO_PKG_VERSION"));
        println!("Input  : {i}  {}x{}  {}", d.w, d.h, size(b.len()));
        println!("Output : {out}");
    }
    if y4m {
        let f = if d.fps.0 == 0 { (1, 1) } else { d.fps };
        writeln!(w, "YUV4MPEG2 W{} H{} F{}:{} Ip A1:1 C420jpeg", d.w, d.h, f.0, f.1)?;
    }
    let t0 = Instant::now();
    let mut n = 0;
    let mut last = t0;
    let tty = std::io::stdout().is_terminal();
    while let Some(f) = d.next()? {
        n += 1;
        if y4m {
            w.write_all(b"FRAME\n")?;
            w.write_all(&f.to_yuv420())?;
        } else {
            write_ppm(&mut w, &frame_to_rgb(&f))?;
            break;
        }
        if !quiet && tty && last.elapsed().as_millis() > 200 {
            last = Instant::now();
            print!("\r{n} frames  {:.1} fps    ", n as f64 / t0.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
    }
    w.flush()?;
    if !quiet {
        let s = t0.elapsed().as_secs_f64();
        println!("{}Decoded {n} frame{} in {s:.2} s: {:.2} fps", if tty { "\r" } else { "" }, if n == 1 { "" } else { "s" }, n as f64 / s);
    }
    Ok(())
}

fn info(p: &str) -> R<()> {
    let mut b = vec![];
    File::open(p)?.read_to_end(&mut b)?;
    let d = Decoder::new(&b)?;
    println!("{p}: {}x{}, {} fps, {}", d.w, d.h, if d.fps.0 == 0 { "still, 0".into() } else { format!("{:.3}", d.fps.0 as f64 / d.fps.1.max(1) as f64) }, size(b.len()));
    println!("frame  type  ref   qp  filter     bytes  superblock  new filters");
    for f in d.frames()? {
        println!("{:5}  {:<4}  {:<3}  {:3}  {:<8}  {:6}  {:10}  {}", f.poc, tname(f.ty), if f.refd { "yes" } else { "" }, f.qp, FILTERS.get(f.filter as usize).unwrap_or(&"?"), f.bytes, f.sb, if f.filters > 0 { f.filters.to_string() } else { String::new() });
    }
    Ok(())
}

fn load(p: &str) -> R<Frame> {
    let f = rgb_to_frame(&read_ppm(BufReader::new(File::open(p)?))?);
    Ok(f.resized(f.p[0].w / 8 * 8, f.p[0].h / 8 * 8))
}

fn env_list(k: &str, d: &[i32]) -> Vec<i32> {
    std::env::var(k).ok().map(|s| s.split(',').map(|v| v.parse().expect(k)).collect()).unwrap_or(d.to_vec())
}

fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new((0..n).map(|_| None).collect::<Vec<Option<T>>>());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let r = f(k);
                out.lock().unwrap()[k] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|v| v.unwrap()).collect()
}

/// フィルターの学習用: (大きさ, qp, 原画, 復元画像, ブロック情報) を書き出す。
fn dump(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let (cfg, _) = config(&o, false);
    let qps = env_list("FVC2_QPS", &[640]);
    let w = std::sync::Mutex::new(BufWriter::new(File::create(out)?));
    parallel(o.pos.len() * qps.len(), |k| {
        let (f, q) = (load(&o.pos[k / qps.len()]).unwrap(), qps[k % qps.len()]);
        let (_, _, rec, un) = encode_trace(&f, &Config { par: false, ..cfg.clone() }, q, Model::pretrained());
        let mut b: Vec<u8> = vec![];
        for v in [f.p[0].w as i32, f.p[0].h as i32, q] {
            b.extend(v.to_le_bytes());
        }
        for p in f.p.iter().chain(&rec.p) {
            b.extend(p.v.iter().flat_map(|v| v.to_le_bytes()));
        }
        b.extend(un.v.iter().flat_map(|u| [u.lw, u.lh, u.nb[0], u.mode]));
        w.lock().unwrap().write_all(&b).unwrap();
    });
    Ok(())
}

/// 確率モデルの実験用: フレームごとの (種類, ビットの文脈の列) を 16 ビット単位で書き出す。
fn traces(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let vq = env_list("FVC2_VQPS", &[448, 528, 608]);
    let cap = env_list("FVC2_CAP", &[100_000])[0] as usize;
    let mut w = BufWriter::new(File::create(out)?);
    for (k, p) in o.pos.iter().enumerate() {
        for i in 0..2 {
            let mut y = Y4m::open(BufReader::new(File::open(p)?))?;
            let vo = Opt { preset: o.preset.clone(), qp: Some(vq[(k + i) % vq.len()]), ..Opt::default() };
            let mut e = Encoder::new(y.w, y.h, config(&vo, true).0);
            e.record = true;
            let mut v = vec![];
            for _ in 0..o.frames.unwrap_or(17) {
                let Some(f) = y.next()? else { break };
                v.extend(e.push(&f));
            }
            v.extend(e.flush());
            for c in v {
                let Some(t) = c.trace else { continue };
                let ty = match c.ty { FrameType::I => 0u16, FrameType::P => 1, _ if !c.rec.r.p[0].v.is_empty() => 2, _ => 3 };
                let t = t.words();
                let (mut i, mut n) = (0, 0);
                let mut b: Vec<u16> = vec![];
                while i < t.len() && n < cap {
                    let l = 1 + (t[i] >> 11 & 7) as usize;
                    b.push((t[i] & 0xffff) as u16);
                    b.push((t[i] >> 16) as u16);
                    b.extend(t[i + 1..i + l].iter().map(|&x| x as u16));
                    i += l;
                    n += 1;
                }
                for x in [ty as u32, k as u32, i as u32, b.len() as u32] {
                    w.write_all(&x.to_le_bytes())?;
                }
                w.write_all(&b.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
            }
        }
    }
    Ok(())
}

/// 動画を実際に符号化し、ループフィルター (`shape`) の係数を最小二乗で求める。
fn train_shape(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let vq = env_list("FVC2_VQPS", &[432, 512, 592, 672]);
    *fvc2::shape::STATS.lock().unwrap() = Some(Default::default());
    parallel(o.pos.len(), |k| {
        let mut y = Y4m::open(BufReader::new(File::open(&o.pos[k]).unwrap())).unwrap();
        let mut e = Encoder::new(y.w, y.h, config(&Opt { preset: Some("fast".into()), qp: Some(vq[k % vq.len()]), no_shape: o.no_shape, ..Opt::default() }, true).0);
        for _ in 0..o.frames.unwrap_or(17) {
            let Some(f) = y.next().unwrap() else { break };
            e.push(&f);
        }
        e.flush();
    });
    let s = fvc2::shape::STATS.lock().unwrap().take().unwrap();
    std::fs::write(out, fvc2::shape::learn(&s))?;
    Ok(())
}

/// 学習用の画像 (.ppm) と動画 (.y4m) を実際に符号化し、その統計で確率モデルの初期値を作る。
fn train(out: &str, a: &[String]) -> R<()> {
    let o = opts(a)?;
    let qps = env_list("FVC2_QPS", &[608, 688]);
    let vq = env_list("FVC2_VQPS", &[448, 544, 640]);
    let rounds = env_list("FVC2_ROUNDS", &[2])[0];
    if let Some(p) = o.pos.iter().find(|p| !std::path::Path::new(p).is_file()) {
        return Err(format!("no such file: {p}").into());
    }
    let mut cur = Model::blank();
    if let Ok(b) = std::fs::read(out) {
        cur.load(&b);
    }
    let jobs: Vec<(&String, i32)> = o.pos.iter().enumerate().flat_map(|(i, p)| if p.ends_with(".y4m") { std::slice::from_ref(&vq[i % vq.len()]) } else { &qps[..] }.iter().map(move |&q| (p, q))).collect();
    for r in 0..rounds {
        let mut search = cur.clone();
        search.set_runtime();
        let res = parallel(jobs.len(), |k| {
            let (p, q) = jobs[k];
            if p.ends_with(".y4m") {
                let mut y = Y4m::open(BufReader::new(File::open(p).unwrap())).unwrap();
                let vo = Opt { preset: Some("slow".into()), qp: Some(q), ..Opt::default() };
                let mut e = Encoder::new(y.w, y.h, config(&vo, true).0);
                e.record = true;
                let mut v = vec![];
                for _ in 0..o.frames.unwrap_or(40) {
                    let Some(f) = y.next().unwrap() else { break };
                    v.extend(e.push(&f));
                }
                v.extend(e.flush());
                v.into_iter().filter(|c| c.trace.is_some()).map(|c| (c.trace.unwrap(), c.stat.iter().sum::<f64>())).collect()
            } else {
                let (t, b, ..) = encode_trace(&load(p).unwrap(), &Config { par: false, ..config(&o, false).0 }, q, search.clone());
                vec![(t, b)]
            }
        });
        let bits = |v: bool| -> f64 { res.iter().zip(&jobs).filter(|(_, j)| j.0.ends_with(".y4m") == v).flat_map(|(r, _)| r).map(|t| t.1).sum::<f64>() / 8.0 };
        println!("round {r}: stills {:.0} bytes, P frames {:.0} bytes", bits(false), bits(true));
        // 並びの偏りを避けるため、順を混ぜる。重みは全種類で共通に学習してから、フレームの種類ごとに仕上げる
        let mut all: Vec<&(fvc2::entropy::Trace, f64)> = res.iter().flatten().collect();
        let mut s = 1u64;
        let mut m = Model::blank();
        if jobs.iter().any(|j| j.0.ends_with(".y4m")) {
            m.set_dual();
        }
        for (lr, split) in [(24, false), (8, false), (4, true)] {
            for i in (1..all.len()).rev() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                all.swap(i, (s >> 33) as usize % (i + 1));
            }
            m.lr = lr;
            all.iter().for_each(|t| m.replay(&t.0, split));
            if !split {
                m.share();
            }
        }
        std::fs::write(out, m.save())?;
        cur = m;
    }
    Ok(())
}
