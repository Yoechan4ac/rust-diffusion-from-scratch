// 2次元拡散モデルの学習ループを実装するためのcode
use std::f32::consts::PI;

// 標準ライブラリだけで動く簡易乱数（SplitMix64 + Box-Muller法）
use crate::rng::SimpleRng;  // MLP（全結合層の集まり）を定義するためのcode
use crate::nn::Mlp;         // 拡散モデルの順拡散・逆拡散の計算を定義するためのcode

// 線形ノイズスケジュール（sqrt(alpha_bar) と sqrt(1 - alpha_bar)）を事前計算する
pub fn make_schedule(timesteps: usize, beta_start: f32, beta_end: f32) -> (Vec<f32>, Vec<f32>) {
    let mut sqrt_alpha_bars = Vec::with_capacity(timesteps);
    let mut sqrt_one_minus_alpha_bars = Vec::with_capacity(timesteps);
    let mut prod = 1.0_f32;

    let denom = timesteps.saturating_sub(1).max(1) as f32;
    for i in 0..timesteps {
        let ratio = i as f32 / denom;
        let beta = beta_start + (beta_end - beta_start) * ratio;
        let alpha = 1.0 - beta;
        prod *= alpha;

        sqrt_alpha_bars.push(prod.sqrt());
        sqrt_one_minus_alpha_bars.push((1.0 - prod).sqrt());
    }

    (sqrt_alpha_bars, sqrt_one_minus_alpha_bars)
}

// 半径1の円周上からランダムに1点 x_0 を取る
pub fn sample_circle(rng: &mut SimpleRng) -> (f32, f32) {
    let theta = rng.next_f32() * 2.0 * PI;
    (theta.cos(), theta.sin())
}

// 順拡散: x_0 とガウスノイズ eps から時刻 t のノイズ付きデータ x_t を計算する
pub fn q_sample(
    x0: (f32, f32),
    eps: (f32, f32),
    t: usize,
    sqrt_ab: &[f32],
    sqrt_omab: &[f32],
) -> (f32, f32) {
    let x = sqrt_ab[t] * x0.0 + sqrt_omab[t] * eps.0;
    let y = sqrt_ab[t] * x0.1 + sqrt_omab[t] * eps.1;
    (x, y)
}

// 時刻 t を sin / cos のベクトル（長さ half_dim * 2）に変換する
fn time_embedding(t: usize, timesteps: usize, half_dim: usize) -> Vec<f32> {
    let t_norm = t as f32 / timesteps.saturating_sub(1).max(1) as f32;
    let mut emb = Vec::with_capacity(half_dim * 2);
    for k in 0..half_dim {
        // k=0 で半周期(PI)、k が増えるごとに細かい周波数になる
        let freq = 2.0_f32.powi(k as i32) * PI;
        let angle = t_norm * freq;
        emb.push(angle.sin());
        emb.push(angle.cos());
    }
    emb
}

// (x, y) と時刻埋め込みを1本の入力ベクトルに結合する
pub fn make_input(x: (f32, f32), t: usize, timesteps: usize, half_dim: usize) -> Vec<f32> {
    let mut input = Vec::with_capacity(2 + half_dim * 2);
    input.push(x.0);
    input.push(x.1);
    input.extend(time_embedding(t, timesteps, half_dim));
    input
}

// 逆拡散で使う beta_t と alpha_t（make_schedule と同じ線形スケジュール）
pub fn make_beta_alpha(timesteps: usize, beta_start: f32, beta_end: f32) -> (Vec<f32>, Vec<f32>) {
    let mut betas = Vec::with_capacity(timesteps);
    let mut alphas = Vec::with_capacity(timesteps);
    let denom = timesteps.saturating_sub(1).max(1) as f32;

    for i in 0..timesteps {
        let ratio = i as f32 / denom;
        let beta = beta_start + (beta_end - beta_start) * ratio;
        betas.push(beta);
        alphas.push(1.0 - beta);
    }

    (betas, alphas)
}

// 逆拡散サンプリング: 純粋なノイズ x_{T-1} から x_0 まで段階的にノイズを取り除く
// 戻り値: (開始時のノイズ座標, 生成後の座標)
pub fn sample_point(
    model: &mut Mlp,
    rng: &mut SimpleRng,
    timesteps: usize,
    half_dim: usize,
    betas: &[f32],
    alphas: &[f32],
    sqrt_omab: &[f32],
) -> ((f32, f32), (f32, f32)) {
    let start = (rng.next_normal(), rng.next_normal());
    let mut x = start;

    for t in (0..timesteps).rev() {
        let input = make_input(x, t, timesteps, half_dim);
        let pred = model.forward(&input);

        let beta = betas[t];
        let alpha = alphas[t];
        let inv_sqrt_alpha = 1.0 / alpha.sqrt();
        let coef = beta / sqrt_omab[t];

        let mut next_x = inv_sqrt_alpha * (x.0 - coef * pred[0]);
        let mut next_y = inv_sqrt_alpha * (x.1 - coef * pred[1]);

        // 最終ステップ (t == 0) 以外では sigma_t * z の揺らぎを足す
        if t > 0 {
            let sigma = beta.sqrt();
            next_x += sigma * rng.next_normal();
            next_y += sigma * rng.next_normal();
        }

        x = (next_x, next_y);
    }

    (start, x)
}