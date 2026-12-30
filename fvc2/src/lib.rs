//! FVC2: 予測 = Σ 重み × 変換器(参照元)、復号 = 予測 + 残差、を全階層で共通に使うコーデック。
//! 復号の計算はすべて整数で行う。
pub mod block;
pub mod codec;
pub mod entropy;
pub mod filter;
pub mod frame;
pub mod model;
pub mod predict;
pub mod residual;
pub mod transform;

/// 実験用の切り替え (環境変数 FVC2_X="a,b,c")。
pub fn xp(i: usize) -> i32 {
    static X: std::sync::OnceLock<[i32; 8]> = std::sync::OnceLock::new();
    X.get_or_init(|| {
        let mut o = [0; 8];
        if let Ok(s) = std::env::var("FVC2_X") {
            for (a, v) in o.iter_mut().zip(s.split(',')) {
                *a = v.parse().unwrap_or(0);
            }
        }
        o
    })[i]
}
