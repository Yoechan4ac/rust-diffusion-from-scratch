use crate::rng::SimpleRng;

// 全結合層（重み・バイアスと勾配、直前の入力を保持）
pub struct Linear {
    in_features: usize,
    out_features: usize,
    w: Vec<f32>,
    b: Vec<f32>,
    dw: Vec<f32>,
    db: Vec<f32>,
    last_x: Vec<f32>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize, rng: &mut SimpleRng) -> Self {
        let scale = (2.0 / (in_features + out_features) as f32).sqrt();
        let mut w = Vec::with_capacity(out_features * in_features);
        for _ in 0..(out_features * in_features) {
            w.push(rng.next_normal() * scale);
        }

        Self {
            in_features,
            out_features,
            w,
            b: vec![0.0; out_features],
            dw: vec![0.0; out_features * in_features],
            db: vec![0.0; out_features],
            last_x: vec![0.0; in_features],
        }
    }

    // 順伝播:xからyを計算しつつ、逆伝播用にxを控える
    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_features);
        self.last_x.copy_from_slice(x);

        let mut y = vec![0.0; self.out_features];
        for o in 0..self.out_features {
            let mut sum = self.b[o];
            let row = o * self.in_features;
            for i in 0..self.in_features {
                sum += self.w[row + i] * x[i];
            }
            y[o] = sum;
        }
        y
    }

    // 逆伝播: dy を受け取り、dw/db に勾配を足し込み、dx を返す
    pub fn backward(&mut self, dy: &[f32]) -> Vec<f32> {
        assert_eq!(dy.len(), self.out_features);
        let mut dx = vec![0.0; self.in_features];

        for o in 0..self.out_features {
            let row = o * self.in_features;
            let grad_y = dy[o];
            self.db[o] += grad_y;

            for i in 0..self.in_features {
                self.dw[row + i] += grad_y * self.last_x[i];
                dx[i] += grad_y * self.w[row + i];
            }
        }
        dx
    }

    // 更新: SGDで重みとバイアスを更新する
    pub fn step(&mut self, lr: f32) {
        for (w, dw) in self.w.iter_mut().zip(self.dw.iter()) {
            *w -= lr * dw;
        }
        for (b, db) in self.b.iter_mut().zip(self.db.iter()) {
            *b -= lr * db;
        }
    }

    // 次のバッチ・ステップに向けて勾配を0に戻す
    pub fn zero_grad(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }
}

// 活性化関数 Tanh: 順伝播の出力 y を覚えて逆伝播に使う
pub struct Tanh {
    last_y: Vec<f32>,
}

impl Tanh {
    pub fn new(size: usize) -> Self {
        Self {
            last_y: vec![0.0; size],
        }
    }

    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        let y: Vec<f32> = x.iter().map(|&v| v.tanh()).collect();
        self.last_y.copy_from_slice(&y);
        y
    }

    pub fn backward(&self, dy: &[f32]) -> Vec<f32> {
        dy.iter()
            .zip(self.last_y.iter())
            .map(|(&g, &y)| g * (1.0 - y * y))
            .collect()
    }
}

// 3層MLP（隠れ層のみ Tanh、出力層はそのまま）
pub struct Mlp {
    l1: Linear,
    a1: Tanh,
    l2: Linear,
    a2: Tanh,
    l3: Linear,
}

impl Mlp {
    pub fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, rng: &mut SimpleRng) -> Self {
        Self {
            l1: Linear::new(in_dim, hidden_dim, rng),
            a1: Tanh::new(hidden_dim),
            l2: Linear::new(hidden_dim, hidden_dim, rng),
            a2: Tanh::new(hidden_dim),
            l3: Linear::new(hidden_dim, out_dim, rng),
        }
    }

    pub fn forward(&mut self, x: &[f32]) -> Vec<f32> {
        let h1 = self.l1.forward(x);
        let h1 = self.a1.forward(&h1);
        let h2 = self.l2.forward(&h1);
        let h2 = self.a2.forward(&h2);
        self.l3.forward(&h2) // 出力層には活性化をかけない
    }

    pub fn backward(&mut self, dy: &[f32]) {
        let dh2 = self.l3.backward(dy);
        let dh2 = self.a2.backward(&dh2);
        let dh1 = self.l2.backward(&dh2);
        let dh1 = self.a1.backward(&dh1);
        let _dx = self.l1.backward(&dh1);
    }

    pub fn step(&mut self, lr: f32) {
        self.l1.step(lr);
        self.l2.step(lr);
        self.l3.step(lr);
    }

    pub fn zero_grad(&mut self) {
        self.l1.zero_grad();
        self.l2.zero_grad();
        self.l3.zero_grad();
    }
}