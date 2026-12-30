//! 区間ごとの所要時間 (環境変数 FVC2_PROF=1 で有効)。
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static T: Mutex<BTreeMap<&'static str, (f64, usize)>> = Mutex::new(BTreeMap::new());

fn on() -> bool {
    static O: OnceLock<bool> = OnceLock::new();
    *O.get_or_init(|| std::env::var_os("FVC2_PROF").is_some())
}

pub struct Section(&'static str, Option<Instant>);

pub fn section(n: &'static str) -> Section {
    Section(n, on().then(Instant::now))
}

impl Drop for Section {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            let mut m = T.lock().unwrap();
            let e = m.entry(self.0).or_default();
            e.0 += t.elapsed().as_secs_f64();
            e.1 += 1;
        }
    }
}

pub fn report() {
    for (n, (t, c)) in T.lock().unwrap().iter() {
        eprintln!("[prof] {n:<16} {:9.1} ms  {c:6} x {:8.3} ms", t * 1e3, t * 1e3 / *c as f64);
    }
}
