//! 画像の入れ物、PPM / Y4M の入出力、色変換。
use std::io::{self, BufRead, Read, Write};

/// 内部は 10 ビット精度。
pub const BD: u32 = 10;
pub const MAXV: i32 = (1 << BD) - 1;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub v: Vec<i16>,
}

impl Plane {
    pub fn new(w: usize, h: usize, c: i16) -> Self {
        Plane { w, h, v: vec![c; w * h] }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> i32 {
        self.v[y * self.w + x] as i32
    }
    #[inline]
    pub fn clamped(&self, x: i32, y: i32) -> i32 {
        self.at(x.clamp(0, self.w as i32 - 1) as usize, y.clamp(0, self.h as i32 - 1) as usize)
    }
    /// 右と下を端の値で埋めて大きさを変える (小さくするときは切り取り)。
    pub fn resized(&self, w: usize, h: usize) -> Plane {
        let mut o = Plane::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                o.v[y * w + x] = self.at(x.min(self.w - 1), y.min(self.h - 1)) as i16;
            }
        }
        o
    }
}

/// 4:2:0 の 1 フレーム (10 ビット)。
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Frame {
    pub p: [Plane; 3],
}

impl Frame {
    pub fn new(w: usize, h: usize) -> Self {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        Frame { p: [Plane::new(w, h, 0), Plane::new(cw, ch, 512), Plane::new(cw, ch, 512)] }
    }
    pub fn resized(&self, w: usize, h: usize) -> Frame {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        Frame { p: [self.p[0].resized(w, h), self.p[1].resized(cw, ch), self.p[2].resized(cw, ch)] }
    }
    /// 8 ビット 4:2:0 の並びから。
    pub fn from_yuv420(w: usize, h: usize, d: &[u8]) -> Option<Frame> {
        let mut f = Frame::new(w, h);
        let mut k = 0;
        for p in &mut f.p {
            for v in &mut p.v {
                *v = (*d.get(k)? as i16) << 2;
                k += 1;
            }
        }
        Some(f)
    }
    pub fn to_yuv420(&self) -> Vec<u8> {
        self.p.iter().flat_map(|p| p.v.iter().map(|&v| to8(v as i32))).collect()
    }
}

#[inline]
pub fn to8(v: i32) -> u8 {
    ((v + 2) >> 2).clamp(0, 255) as u8
}

pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub d: Vec<u8>,
}

/// BT.601 フルレンジ、色差は 2x2 平均 (中央配置)。
pub fn rgb_to_frame(r: &Rgb) -> Frame {
    let (w, h) = (r.w, r.h);
    let mut f = Frame::new(w, h);
    let (cw, ch) = (f.p[1].w, f.p[1].h);
    let px = |x: usize, y: usize| {
        let i = (y.min(h - 1) * w + x.min(w - 1)) * 3;
        (r.d[i] as f64, r.d[i + 1] as f64, r.d[i + 2] as f64)
    };
    for y in 0..h {
        for x in 0..w {
            let (a, b, c) = px(x, y);
            f.p[0].v[y * w + x] = ((0.299 * a + 0.587 * b + 0.114 * c) * 4.0).round().min(MAXV as f64) as i16;
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            let (mut u, mut v) = (0.0, 0.0);
            for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (a, b, c) = px(2 * x + i, 2 * y + j);
                u += -0.168736 * a - 0.331264 * b + 0.5 * c;
                v += 0.5 * a - 0.418688 * b - 0.081312 * c;
            }
            f.p[1].v[y * cw + x] = (u + 512.0).round().clamp(0.0, MAXV as f64) as i16;
            f.p[2].v[y * cw + x] = (v + 512.0).round().clamp(0.0, MAXV as f64) as i16;
        }
    }
    f
}

pub fn frame_to_rgb(f: &Frame) -> Rgb {
    let (w, h) = (f.p[0].w, f.p[0].h);
    let mut d = Vec::with_capacity(w * h * 3);
    // 色差は Keys 3 次補間 (位相 ±1/4) で拡大
    let k: [[f64; 4]; 2] = [
        [-0.0703125, 0.8671875, 0.2265625, -0.0234375], // 位相 +1/4
        [-0.0234375, 0.2265625, 0.8671875, -0.0703125], // 位相 +3/4
    ];
    let up = |p: &Plane| -> Vec<f64> {
        let mut t = vec![0.0; w * p.h];
        for y in 0..p.h {
            for x in 0..w {
                let (b, c) = if x % 2 == 0 { (x as i32 / 2 - 2, &k[1]) } else { (x as i32 / 2 - 1, &k[0]) };
                t[y * w + x] = (0..4).map(|i| c[i as usize] * p.clamped(b + i, y as i32) as f64).sum();
            }
        }
        let mut o = vec![0.0; w * h];
        for y in 0..h {
            let (b, c) = if y % 2 == 0 { (y as i32 / 2 - 2, &k[1]) } else { (y as i32 / 2 - 1, &k[0]) };
            for x in 0..w {
                o[y * w + x] = (0..4).map(|i| c[i as usize] * t[(b + i).clamp(0, p.h as i32 - 1) as usize * w + x]).sum();
            }
        }
        o
    };
    let (u, v) = (up(&f.p[1]), up(&f.p[2]));
    for i in 0..w * h {
        let y = f.p[0].v[i] as f64 / 4.0;
        let (u, v) = (u[i] / 4.0 - 128.0, v[i] / 4.0 - 128.0);
        for c in [y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u] {
            d.push(c.round().clamp(0.0, 255.0) as u8);
        }
    }
    Rgb { w, h, d }
}

fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.to_string())
}

pub fn read_ppm(mut r: impl Read) -> io::Result<Rgb> {
    let mut b = vec![];
    r.read_to_end(&mut b)?;
    if !b.starts_with(b"P6") {
        return Err(bad("not a P6 PPM file"));
    }
    let mut i = 2;
    let mut n = [0usize; 3];
    for v in &mut n {
        loop {
            match b.get(i) {
                Some(b'#') => while b.get(i).is_some_and(|c| *c != b'\n') { i += 1 },
                Some(c) if c.is_ascii_whitespace() => i += 1,
                _ => break,
            }
        }
        while let Some(c) = b.get(i).filter(|c| c.is_ascii_digit()) {
            *v = v.saturating_mul(10).saturating_add((c - b'0') as usize);
            i += 1;
        }
    }
    i += 1;
    let [w, h, m] = n;
    if w == 0 || h == 0 || m != 255 || w > 65535 || h > 65535 || b.len() < i + w * h * 3 {
        return Err(bad("unsupported PPM size or depth"));
    }
    Ok(Rgb { w, h, d: b[i..i + w * h * 3].to_vec() })
}

pub fn write_ppm(mut o: impl Write, r: &Rgb) -> io::Result<()> {
    write!(o, "P6\n{} {}\n255\n", r.w, r.h)?;
    o.write_all(&r.d)
}

pub struct Y4m<R> {
    r: R,
    pub w: usize,
    pub h: usize,
    pub fps: (u32, u32),
}

impl<R: BufRead> Y4m<R> {
    pub fn open(mut r: R) -> io::Result<Self> {
        let mut l = String::new();
        r.read_line(&mut l)?;
        if !l.starts_with("YUV4MPEG2") {
            return Err(bad("not a Y4M file"));
        }
        let (mut w, mut h, mut fps) = (0, 0, (30, 1));
        for t in l.trim_end().split(' ').skip(1) {
            let (k, v) = t.split_at(t.len().min(1));
            match k {
                "W" => w = v.parse().unwrap_or(0),
                "H" => h = v.parse().unwrap_or(0),
                "F" => {
                    if let Some((a, b)) = v.split_once(':') {
                        fps = (a.parse().unwrap_or(30), b.parse().unwrap_or(1));
                    }
                }
                "C" if !v.starts_with("420") || v.contains("p1") => return Err(bad("only 8-bit 4:2:0 Y4M is supported")),
                _ => {}
            }
        }
        if w == 0 || h == 0 || w > 65535 || h > 65535 {
            return Err(bad("invalid Y4M size"));
        }
        Ok(Y4m { r, w, h, fps })
    }
    pub fn next(&mut self) -> io::Result<Option<Frame>> {
        let mut l = String::new();
        if self.r.read_line(&mut l)? == 0 {
            return Ok(None);
        }
        let n = self.w * self.h + 2 * self.w.div_ceil(2) * self.h.div_ceil(2);
        let mut b = vec![0; n];
        self.r.read_exact(&mut b)?;
        Ok(Frame::from_yuv420(self.w, self.h, &b))
    }
}

/// 8 ビットに丸めた 2 乗誤差の和。b は a より大きくてよい (左上を比べる)。
pub fn sse8(a: &Plane, b: &Plane) -> f64 {
    let mut s = 0u64;
    for y in 0..a.h {
        let r: u32 = a.v[y * a.w..(y + 1) * a.w]
            .iter()
            .zip(&b.v[y * b.w..y * b.w + a.w])
            .map(|(&x, &y)| {
                let d = ((x as i32 + 2) >> 2).min(255) - ((y as i32 + 2) >> 2).min(255);
                (d * d) as u32
            })
            .sum();
        s += r as u64;
    }
    s as f64
}

pub fn psnr(sse: f64, n: f64) -> f64 {
    if sse == 0.0 { 99.0 } else { 10.0 * (65025.0 * n / sse).log10() }
}

pub fn psnr8(a: &Plane, b: &Plane) -> f64 {
    let s: f64 = a.v.iter().zip(&b.v).map(|(&x, &y)| ((to8(x as i32) as i32 - to8(y as i32) as i32) as f64).powi(2)).sum();
    if s == 0.0 { 99.0 } else { 10.0 * (255.0f64.powi(2) * a.v.len() as f64 / s).log10() }
}

pub fn psnr_rgb(a: &Rgb, b: &Rgb) -> f64 {
    let s: f64 = a.d.iter().zip(&b.d).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    if s == 0.0 { 99.0 } else { 10.0 * (255.0f64.powi(2) * a.d.len() as f64 / s).log10() }
}
