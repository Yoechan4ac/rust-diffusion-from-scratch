mod config;
mod diffusion;
mod nn;
mod plot;
mod rng;

use std::process;

use config::Config;
use diffusion::{make_beta_alpha, make_input, make_schedule, q_sample, sample_circle, sample_point};
use nn::Mlp;
use plot::save_points_ppm;
use rng::SimpleRng;

fn main() {
    let cfg = match Config::from_args() {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("引数エラー: {}", msg);
            process::exit(1);
        }
    };
    cfg.print_summary();

    let (sqrt_ab, sqrt_omab) = make_schedule(cfg.timesteps, cfg.beta_start, cfg.beta_end);
    let (betas, alphas) = make_beta_alpha(cfg.timesteps, cfg.beta_start, cfg.beta_end);
    let mut rng = SimpleRng::new(cfg.seed);

    let in_dim = 2 + cfg.half_dim * 2;
    let mut model = Mlp::new(in_dim, cfg.hidden_dim, 2, &mut rng);

    println!("--- 学習開始 ---");
    for step in 0..=cfg.steps {
        let mut loss_sum = 0.0_f32;

        for _ in 0..cfg.batch_size {
            let x0 = sample_circle(&mut rng);
            let t = (rng.next_u64() as usize) % cfg.timesteps;
            let eps = (rng.next_normal(), rng.next_normal());

            let xt = q_sample(x0, eps, t, &sqrt_ab, &sqrt_omab);
            let input = make_input(xt, t, cfg.timesteps, cfg.half_dim);

            let pred = model.forward(&input);
            let dy = [pred[0] - eps.0, pred[1] - eps.1];
            loss_sum += 0.5 * (dy[0] * dy[0] + dy[1] * dy[1]);

            model.backward(&dy);
        }

        model.step(cfg.lr / cfg.batch_size as f32);
        model.zero_grad();

        if step % cfg.log_every == 0 || step == cfg.steps {
            println!(
                "step {:>5}: loss={:.4}",
                step,
                loss_sum / cfg.batch_size as f32
            );
        }
    }

    println!("--- 逆拡散サンプリング開始 ---");
    let mut initial_points = Vec::with_capacity(cfg.num_samples);
    let mut generated_points = Vec::with_capacity(cfg.num_samples);

    for _ in 0..cfg.num_samples {
        let (start, end) = sample_point(
            &mut model,
            &mut rng,
            cfg.timesteps,
            cfg.half_dim,
            &betas,
            &alphas,
            &sqrt_omab,
        );
        initial_points.push(start);
        generated_points.push(end);
    }

    let mut sum_r = 0.0_f32;
    let mut sum_r2 = 0.0_f32;
    for &(x, y) in &generated_points {
        let r = (x * x + y * y).sqrt();
        sum_r += r;
        sum_r2 += r * r;
    }
    let n = generated_points.len() as f32;
    let mean_r = sum_r / n;
    let std_r = (sum_r2 / n - mean_r * mean_r).max(0.0).sqrt();
    println!(
        "生成点 {} 個の半径: 平均={:.4}, 標準偏差={:.4}",
        cfg.num_samples, mean_r, std_r
    );

    let initial_path = cfg.initial_path();
    let generated_path = cfg.generated_path();
    save_points_ppm(&initial_path, &initial_points, cfg.img_size, cfg.range)
        .expect("初期ノイズ画像の保存に失敗しました");
    save_points_ppm(&generated_path, &generated_points, cfg.img_size, cfg.range)
        .expect("生成結果画像の保存に失敗しました");

    println!("保存完了: {} / {}", initial_path, generated_path);
}