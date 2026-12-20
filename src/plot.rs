use std::f32::consts::PI;   // 標準ライブラリだけで動く簡易乱数（SplitMix64 + Box-Muller法）
use std::fs::File;          //  MLP（全結合層の集まり）を定義するためのcode
use std::io::Write;         // 拡散モデルの順拡散・逆拡散の計算を定義するためのcode

// 2D点群を白背景の PPM (P6) 画像として保存する（描画範囲: [-range, range]）
fn set_pixel(pixels: &mut [u8], size: usize, x: isize, y: isize, color: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as usize) < size && (y as usize) < size {
        let idx = ((y as usize) * size + (x as usize)) * 3;
        pixels[idx] = color[0];
        pixels[idx + 1] = color[1];
        pixels[idx + 2] = color[2];
    }
}

// 2D点群を白背景の PPM (P6) 画像として保存する（描画範囲: [-range, range]）
pub fn save_points_ppm(
    path: &str,
    points: &[(f32, f32)],
    size: usize,
    range: f32,
) -> std::io::Result<()> {
    let mut pixels = vec![255u8; size * size * 3];
    let center = size as f32 / 2.0;
    let scale = size as f32 / (2.0 * range);

    // 座標軸（薄いグレー）
    let axis_pos = (size / 2) as isize;
    for i in 0..size as isize {
        set_pixel(&mut pixels, size, i, axis_pos, [225, 225, 225]);
        set_pixel(&mut pixels, size, axis_pos, i, [225, 225, 225]);
    }

    // 比較用の基準円 r = 1.0（薄いグレー）
    for i in 0..720 {
        let theta = (i as f32 / 720.0) * 2.0 * PI;
        let rx = (center + theta.cos() * scale).round() as isize;
        let ry = (center - theta.sin() * scale).round() as isize;
        set_pixel(&mut pixels, size, rx, ry, [205, 205, 205]);
    }

    // 点群を 3x3 の青いドットで描画
    for &(x, y) in points {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let cx = (center + x * scale).round() as isize;
        let cy = (center - y * scale).round() as isize;
        for dy in -1..=1 {
            for dx in -1..=1 {
                set_pixel(&mut pixels, size, cx + dx, cy + dy, [30, 100, 220]);
            }
        }
    }

    let mut file = File::create(path)?;             
    let header = format!("P6\n{} {}\n255\n", size, size);
    file.write_all(header.as_bytes())?;
    file.write_all(&pixels)?;
    Ok(())
}