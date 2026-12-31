# FVC2 (Rust)

特許フリーを目指して作り直した画像・動画コーデック。予測 = Σ 重み × 変換器(参照元)、復号 = 予測 + 残差、という 1 つの式を全階層で使う。
法的に特許フリーであることを保証するものではない。

- フレーム: I / P / B (階層 GOP) / COPY
- 分割: 8x8〜256x256、四分割と縦横の二分割
- 予測: イントラ (平均、距離重み、33 方向)、動き補償、2 つの予測の重み付き和、予測の継承、輝度誘導の色差
- 残差: 2D DCT-II / 方向走査 + DCT-II、バンドごとの PVQ (K とパルス位置)
- フィルター: 学習済みの整数畳み込み、または軽いデブロック (動画用)
- エントロピー: コンテキスト混合 + 2 値 rANS (事前学習した初期値 `src/prior.bin`)

未実装: WARP、ブロックバッファー、E8、バンド間予測、線画系、PQMF、PPMd。

    cargo build --release
    cargo test --release
    target/release/fvc2 --help

学習には Kodak (検証用 4 枚を除く) と CLIC 2020 の検証画像を使った。lena は学習に使っていない。

## 測定 (4 コア、輝度 PSNR)

lena 512x512、2 KiB: 2,044 バイトで Y 30.03 dB / RGB 27.39 dB (`-p veryslow`)。
VVenC slower は 2,001 バイトで Y 30.23 / RGB 28.61 dB、libaom は 1,979 バイトで Y 29.40 / RGB 27.77 dB。

動画 (x264 medium 比の BD-rate、フレーム平均の輝度 PSNR、負が良い。CIF は 33 枚、720p は 17 枚):

| 動画 | FVC2 medium | FVC2 slow (既定) | x264 veryslow |
|---|---|---|---|
| foreman CIF | +20.8% | -7.1% | -9.0% |
| akiyo CIF | -1.6% | -14.3% | -5.3% |
| FourPeople 720p | -8.6% | -19.5% | -4.6% |
| parkrun 720p | +5.8% | -5.6% (高速化前) | -3.3% |

`slow` の速度は CIF で 27〜65 fps、720p の FourPeople で 13 fps。`slow` 以上は 64x64 ごとの波状並列の RD 決定、`medium` 以下は実時間向けの簡易経路。
