# diffusion_2d

Rust の標準ライブラリのみ（外部クレート依存なし）で、2次元点群を対象にした拡散モデル（DDPM）をゼロから実装した学習用プロジェクトです。

ニューラルネットワークの順伝播・逆伝播、線形ノイズスケジュール、時刻埋め込み、逆拡散サンプリング、PPM形式での画像出力までを手書きで構成しています。

## 特徴

- **外部クレートゼロ**：`std` のみで動作（疑似乱数生成や画像出力も自作）
- **手書きの逆伝播**：`Linear` / `Tanh` を用いた 3層MLP とミニバッチ SGD
- **CPUのみで完結**：軽量な2D点群（半径 1.0 の円周）を対象とし、一般的なCPU環境で実行可能
- **CLI引数対応**：ハイパーパラメータをコード修正なしで変更可能

## 生成結果

`initial_noise`（拡散開始時のガウスノイズ）から逆拡散を行い、`generated_circle`（生成された点群）を出力します。画像内の薄いグレーの円は基準円 $r = 1.0$、青いドットは生成点です。

<!-- PPM は GitHub 上でプレビューできないため、PNG に変換して docs/ 等に置き、パスを合わせてください -->
| 初期ノイズ | 生成結果 |
| :---: | :---: |
| ![initial noise](docs/initial_noise.png) | ![generated circle](docs/generated_circle.png) |

<!-- 手元で実行した結果を必要に応じて記入してください
実行例（デフォルト設定）:
- 最終 loss: x.xxxx
- 生成点 500 個の半径: 平均 = x.xxxx, 標準偏差 = x.xxxx
-->

## ディレクトリ構成

```text
diffusion_2d/
├── Cargo.toml
└── src/
    ├── main.rs       # 学習・逆拡散サンプリング・評価・保存の制御
    ├── config.rs     # ハイパーパラメータ管理と CLI 引数の解析
    ├── rng.rs        # 疑似乱数生成器（SplitMix64 + Box-Muller 法）
    ├── nn.rs         # Linear / Tanh / 3層 MLP（順伝播・逆伝播・SGD）
    ├── diffusion.rs  # スケジュール計算・円周点生成・順拡散・時刻埋め込み・逆拡散
    └── plot.rs       # 2D 点群の PPM (P6) 画像描画・保存
```

## 使い方

### 基本実行

Rust（`cargo`）がインストールされた環境で実行します。最適化を有効にするため `--release` の付与を推奨します。

```bash
# デフォルト設定で学習・サンプリングを実行
cargo run --release

# オプション一覧を表示
cargo run --release -- --help
```

デフォルトではプロジェクト直下に `initial_noise.ppm` と `generated_circle.ppm` が保存されます（`--out-prefix` を指定すると `<prefix>_initial_noise.ppm` / `<prefix>_generated_circle.ppm` になります）。

### オプション指定の例

```bash
# 学習ステップ数と隠れ層を増やし、別名で保存
cargo run --release -- --steps 15000 --hidden-dim 128 --lr 0.01 --log-every 1500 --out-prefix exp1

# 短時間で動作を確認する軽量実行
cargo run --release -- --timesteps 200 --steps 1000 --num-samples 200 --out-prefix quick
```

### 主なオプション一覧

| オプション | 型 | デフォルト | 内容 |
| :--- | :---: | :---: | :--- |
| `--timesteps` | `usize` | `1000` | 拡散ステップ数（2以上） |
| `--beta-start` | `f32` | `0.0001` | 開始ノイズ強度（0より大きく1未満） |
| `--beta-end` | `f32` | `0.02` | 終了ノイズ強度（`beta-start` 以上 1未満） |
| `--half-dim` | `usize` | `4` | 時刻埋め込みの周波数数（埋め込みは `2 * half_dim` 次元） |
| `--hidden-dim` | `usize` | `64` | MLP 隠れ層のユニット数 |
| `--steps` | `usize` | `5000` | 学習ステップ数 |
| `--batch-size` | `usize` | `32` | ミニバッチサイズ |
| `--lr` | `f32` | `0.02` | 学習率 |
| `--seed` | `u64` | `42` | 乱数シード |
| `--log-every` | `usize` | `500` | 学習ログ（loss）の表示間隔 |
| `--num-samples` | `usize` | `500` | 生成する点数 |
| `--img-size` | `usize` | `400` | 出力画像サイズ（px） |
| `--range` | `f32` | `2.0` | 描画範囲 `[-range, range]` |
| `--out-prefix` | `str` | なし | 出力ファイル名の接頭辞 |
| `-h`, `--help` | - | - | ヘルプ表示 |

## 実装の概要

- **順拡散 (`diffusion.rs`)**  
  線形ノイズスケジュール $\beta_t$ から $\sqrt{\bar{\alpha}_t}$ と $\sqrt{1 - \bar{\alpha}_t}$ を事前計算し、$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon$ でノイズ付き座標を生成します。
- **時刻埋め込み (`diffusion.rs`)**  
  正規化した時刻 $t$ を `sin` / `cos` の周期関数でベクトル化し、座標 $(x, y)$ と結合して MLP へ入力します。
- **ノイズ予測モデル (`nn.rs`)**  
  `Linear(2 + 2*half_dim, hidden_dim) -> Tanh -> Linear(hidden_dim, hidden_dim) -> Tanh -> Linear(hidden_dim, 2)` の 3層 MLP です。出力層はノイズ予測のため活性化関数を通しません。重みは Xavier 初期化で生成します。
- **損失と最適化 (`main.rs`, `nn.rs`)**  
  損失 $L = \frac{1}{2}\sum(\hat{\epsilon}_i - \epsilon_i)^2$ の勾配（$\hat{\epsilon} - \epsilon$）を 1サンプルずつ逆伝播して勾配を蓄積し、ミニバッチ平均で SGD 更新を行います。
- **逆拡散サンプリング (`diffusion.rs`)**  
  標準正規分布から引いた初期ノイズを $t = T-1$ から $0$ まで戻し、最終ステップ以外では $\sqrt{\beta_t}\,z$ のノイズを加えてサンプリングします。
- **可視化 (`plot.rs`)**  
  白背景に座標軸・基準円 `r = 1.0`・生成点（3×3の青ドット）を描き、PPM（P6形式）として書き出します。Windows標準のフォトアプリ等では開けないため、表示には対応ビューアや PNG 変換が必要です。

## 制作メモ

Rust と拡散モデルの仕組みを理解するための学習用プロジェクトです。設計・実装の検討にあたり、AI アシスタントとの対話も補助として利用しています。

## ライセンス

<!-- 公開方針に合わせて設定してください（例: MIT License とする場合は LICENSE ファイルを追加） -->
MIT License