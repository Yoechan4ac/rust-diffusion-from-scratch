use std::env;

pub struct Config {
    // 拡散スケジュール
    pub timesteps: usize,
    pub beta_start: f32,
    pub beta_end: f32,
    // モデル構造
    pub half_dim: usize,
    pub hidden_dim: usize,
    // 学習
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub seed: u64,
    pub log_every: usize,
    // サンプリング・画像出力
    pub num_samples: usize,
    pub img_size: usize,
    pub range: f32,
    pub out_prefix: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            timesteps: 1000,
            beta_start: 1e-4,
            beta_end: 0.02,
            half_dim: 4,
            hidden_dim: 64,
            steps: 5000,
            batch_size: 32,
            lr: 0.02,
            seed: 42,
            log_every: 500,
            num_samples: 500,
            img_size: 400,
            range: 2.0,
            out_prefix: String::new(),
        }
    }
}

impl Config {
    // コマンドライン引数を解析する
    // --help のときは Ok(None) を返す
    pub fn from_args() -> Result<Option<Self>, String> {
        let mut cfg = Self::default();
        let args: Vec<String> = env::args().skip(1).collect();
        let mut i = 0;

        while i < args.len() {
            match args[i].as_str() {
                "-h" | "--help" => {
                    Self::print_usage();
                    return Ok(None);
                }
                "--timesteps" => cfg.timesteps = parse_value(&args, &mut i, "--timesteps")?,
                "--beta-start" => cfg.beta_start = parse_value(&args, &mut i, "--beta-start")?,
                "--beta-end" => cfg.beta_end = parse_value(&args, &mut i, "--beta-end")?,
                "--half-dim" => cfg.half_dim = parse_value(&args, &mut i, "--half-dim")?,
                "--hidden-dim" => cfg.hidden_dim = parse_value(&args, &mut i, "--hidden-dim")?,
                "--steps" => cfg.steps = parse_value(&args, &mut i, "--steps")?,
                "--batch-size" => cfg.batch_size = parse_value(&args, &mut i, "--batch-size")?,
                "--lr" => cfg.lr = parse_value(&args, &mut i, "--lr")?,
                "--seed" => cfg.seed = parse_value(&args, &mut i, "--seed")?,
                "--log-every" => cfg.log_every = parse_value(&args, &mut i, "--log-every")?,
                "--num-samples" => cfg.num_samples = parse_value(&args, &mut i, "--num-samples")?,
                "--img-size" => cfg.img_size = parse_value(&args, &mut i, "--img-size")?,
                "--range" => cfg.range = parse_value(&args, &mut i, "--range")?,
                "--out-prefix" => cfg.out_prefix = parse_value(&args, &mut i, "--out-prefix")?,
                unknown => {
                    return Err(format!(
                        "不明なオプションです: {}（--help で一覧を確認できます）",
                        unknown
                    ));
                }
            }
            i += 1;
        }

        cfg.validate()?;
        Ok(Some(cfg))
    }

    // ゼロ除算や NaN の原因になる値を事前に弾く
    fn validate(&self) -> Result<(), String> {
        if self.timesteps < 2 {
            return Err("--timesteps は 2 以上にしてください".to_string());
        }
        if !self.beta_start.is_finite() || self.beta_start <= 0.0 || self.beta_start >= 1.0 {
            return Err("--beta-start は 0 より大きく 1 未満にしてください".to_string());
        }
        if !self.beta_end.is_finite() || self.beta_end <= 0.0 || self.beta_end >= 1.0 {
            return Err("--beta-end は 0 より大きく 1 未満にしてください".to_string());
        }
        if self.beta_start > self.beta_end {
            return Err("--beta-start は --beta-end 以下にしてください".to_string());
        }
        if self.half_dim == 0 {
            return Err("--half-dim は 1 以上にしてください".to_string());
        }
        if self.hidden_dim == 0 {
            return Err("--hidden-dim は 1 以上にしてください".to_string());
        }
        if self.batch_size == 0 {
            return Err("--batch-size は 1 以上にしてください".to_string());
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err("--lr は 0 より大きい有限値にしてください".to_string());
        }
        if self.log_every == 0 {
            return Err("--log-every は 1 以上にしてください".to_string());
        }
        if self.num_samples == 0 {
            return Err("--num-samples は 1 以上にしてください".to_string());
        }
        if self.img_size == 0 {
            return Err("--img-size は 1 以上にしてください".to_string());
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err("--range は 0 より大きい有限値にしてください".to_string());
        }
        Ok(())
    }

    pub fn initial_path(&self) -> String {
        if self.out_prefix.is_empty() {
            "initial_noise.ppm".to_string()
        } else {
            format!("{}_initial_noise.ppm", self.out_prefix)
        }
    }

    pub fn generated_path(&self) -> String {
        if self.out_prefix.is_empty() {
            "generated_circle.ppm".to_string()
        } else {
            format!("{}_generated_circle.ppm", self.out_prefix)
        }
    }

    pub fn print_summary(&self) {
        println!("--- 設定 ---");
        println!(
            "diffusion : timesteps={}, beta_start={}, beta_end={}",
            self.timesteps, self.beta_start, self.beta_end
        );
        println!(
            "model     : half_dim={} (埋め込み{}次元), hidden_dim={}",
            self.half_dim,
            self.half_dim * 2,
            self.hidden_dim
        );
        println!(
            "training  : steps={}, batch_size={}, lr={}, seed={}, log_every={}",
            self.steps, self.batch_size, self.lr, self.seed, self.log_every
        );
        println!(
            "output    : num_samples={}, img_size={}, range={}, prefix=\"{}\"",
            self.num_samples, self.img_size, self.range, self.out_prefix
        );
    }

    pub fn print_usage() {
        let d = Self::default();
        println!("使い方: cargo run --release -- [オプション]");
        println!();
        println!("  --timesteps <usize>    拡散ステップ数 [デフォルト: {}]", d.timesteps);
        println!("  --beta-start <f32>     開始ノイズ強度 [デフォルト: {}]", d.beta_start);
        println!("  --beta-end <f32>       終了ノイズ強度 [デフォルト: {}]", d.beta_end);
        println!("  --half-dim <usize>     時刻埋め込みの周波数数 [デフォルト: {}]", d.half_dim);
        println!("  --hidden-dim <usize>   MLP隠れ層のユニット数 [デフォルト: {}]", d.hidden_dim);
        println!("  --steps <usize>        学習ステップ数 [デフォルト: {}]", d.steps);
        println!("  --batch-size <usize>   ミニバッチサイズ [デフォルト: {}]", d.batch_size);
        println!("  --lr <f32>             学習率 [デフォルト: {}]", d.lr);
        println!("  --seed <u64>           乱数シード [デフォルト: {}]", d.seed);
        println!("  --log-every <usize>    lossの表示間隔 [デフォルト: {}]", d.log_every);
        println!("  --num-samples <usize>  生成する点数 [デフォルト: {}]", d.num_samples);
        println!("  --img-size <usize>     出力画像サイズ(px) [デフォルト: {}]", d.img_size);
        println!("  --range <f32>          描画範囲 [-range, range] [デフォルト: {}]", d.range);
        println!("  --out-prefix <str>     出力ファイル名の接頭辞 [デフォルト: なし]");
        println!("  -h, --help             このヘルプを表示");
    }
}

fn parse_value<T: std::str::FromStr>(
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<T, String> {
    *i += 1;
    let raw = args
        .get(*i)
        .ok_or_else(|| format!("{} の後に値を指定してください", flag))?;
    raw.parse::<T>()
        .map_err(|_| format!("{} の値 '{}' を解釈できませんでした", flag, raw))
}