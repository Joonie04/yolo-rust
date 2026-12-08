//! Kalman filter for ByteTrack's `xyah` state model.
//!
//! Faithful port of the official ByteTrack `KalmanFilterXYAH` (constant-velocity
//! model, 8-dim state `[x, y, a, h, vx, vy, va, vh]`, 4-dim measurement `[x, y, a, h]`
//! in center / aspect-ratio / height coordinates). The Cholesky solve in the
//! reference is replaced by an equivalent `K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹` form with an
//! explicit 4×4 inverse (numerically equivalent for this small SPD system).

use ndarray::s;
use ndarray::{Array1, Array2};

/// Position / velocity noise weights (identical to the official ByteTrack).
const STD_WEIGHT_POSITION: f64 = 1.0 / 20.0;
const STD_WEIGHT_VELOCITY: f64 = 1.0 / 160.0;

/// Stateless Kalman filter for the `xyah` constant-velocity model.
#[derive(Debug, Clone)]
pub struct KalmanFilterXYAH {
    /// 8×8 state-transition (motion) matrix `F`.
    motion_mat: Array2<f64>,
    /// 4×8 observation matrix `H`.
    update_mat: Array2<f64>,
}

impl Default for KalmanFilterXYAH {
    fn default() -> Self {
        Self::new()
    }
}

impl KalmanFilterXYAH {
    /// Build the motion (`F`) and observation (`H`) matrices for `xyah`.
    #[must_use]
    pub fn new() -> Self {
        let mut motion_mat = Array2::<f64>::eye(8);
        for i in 0..4 {
            motion_mat[[i, 4 + i]] = 1.0;
        }

        let mut update_mat = Array2::<f64>::zeros((4, 8));
        for i in 0..4 {
            update_mat[[i, i]] = 1.0;
        }

        Self {
            motion_mat,
            update_mat,
        }
    }

    /// Create a new track from a single measurement `[x, y, a, h]`.
    ///
    /// Returns `(mean, covariance)`.
    pub fn initiate(&self, measurement: &[f64; 4]) -> (Array1<f64>, Array2<f64>) {
        let mut mean = Array1::<f64>::zeros(8);
        for (i, &m) in measurement.iter().enumerate() {
            mean[i] = m;
        }

        let h = measurement[3];
        let std = [
            2.0 * STD_WEIGHT_POSITION * h,
            2.0 * STD_WEIGHT_POSITION * h,
            1e-2,
            2.0 * STD_WEIGHT_POSITION * h,
            10.0 * STD_WEIGHT_VELOCITY * h,
            10.0 * STD_WEIGHT_VELOCITY * h,
            1e-5,
            10.0 * STD_WEIGHT_VELOCITY * h,
        ];
        let cov = Array2::from_diag(&Array1::from_vec(std.iter().map(|v| v * v).collect()));
        (mean, cov)
    }

    /// Constant-velocity prediction step.
    pub fn predict(
        &self,
        mean: &Array1<f64>,
        covariance: &Array2<f64>,
    ) -> (Array1<f64>, Array2<f64>) {
        let h = mean[3];
        let std_pos = [
            STD_WEIGHT_POSITION * h,
            STD_WEIGHT_POSITION * h,
            1e-2,
            STD_WEIGHT_POSITION * h,
        ];
        let std_vel = [
            STD_WEIGHT_VELOCITY * h,
            STD_WEIGHT_VELOCITY * h,
            1e-5,
            STD_WEIGHT_VELOCITY * h,
        ];
        let mut motion_cov = Array1::<f64>::zeros(8);
        for i in 0..4 {
            motion_cov[i] = std_pos[i] * std_pos[i];
            motion_cov[4 + i] = std_vel[i] * std_vel[i];
        }
        let motion_cov = Array2::from_diag(&motion_cov);

        let new_mean = self.motion_mat.dot(mean);
        let new_cov = self.motion_mat.dot(covariance).dot(&self.motion_mat.t()) + motion_cov;
        (new_mean, new_cov)
    }

    /// Observation update step with measurement `[x, y, a, h]`.
    pub fn update(
        &self,
        mean: &Array1<f64>,
        covariance: &Array2<f64>,
        measurement: &[f64; 4],
    ) -> (Array1<f64>, Array2<f64>) {
        let h = mean[3];
        let projected_mean = self.update_mat.dot(mean);
        let projected_cov = self.update_mat.dot(covariance).dot(&self.update_mat.t());
        let std = [
            STD_WEIGHT_POSITION * h,
            STD_WEIGHT_POSITION * h,
            1e-1,
            STD_WEIGHT_POSITION * h,
        ];
        let innovation_cov = projected_cov.clone()
            + Array2::from_diag(&Array1::from_vec(std.iter().map(|v| v * v).collect()));

        // Kalman gain K = P·Hᵀ·S⁻¹ (8×4).
        let s_inv = invert(&innovation_cov);
        let kalman_gain = covariance.dot(&self.update_mat.t()).dot(&s_inv);

        let innovation = Array1::from_vec(measurement.to_vec()) - projected_mean;
        let new_mean = mean + kalman_gain.dot(&innovation);
        let new_cov = covariance - kalman_gain.dot(&projected_cov).dot(&kalman_gain.t());
        (new_mean, new_cov)
    }
}

/// Gauss-Jordan matrix inverse (small matrices; used for the 4×4 innovation covariance).
fn invert(a: &Array2<f64>) -> Array2<f64> {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    let mut m = Array2::<f64>::zeros((n, 2 * n));
    for i in 0..n {
        for j in 0..n {
            m[[i, j]] = a[[i, j]];
        }
        m[[i, n + i]] = 1.0;
    }

    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if m[[r, col]].abs() > m[[piv, col]].abs() {
                piv = r;
            }
        }
        if m[[piv, col]].abs() < 1e-12 {
            // Singular (should not happen for SPD); leave identity-ish columns.
            continue;
        }
        for j in 0..(2 * n) {
            m.swap((col, j), (piv, j));
        }
        let pv = m[[col, col]];
        for j in 0..(2 * n) {
            m[[col, j]] /= pv;
        }
        for r in 0..n {
            if r != col {
                let f = m[[r, col]];
                for j in 0..(2 * n) {
                    m[[r, j]] -= f * m[[col, j]];
                }
            }
        }
    }

    m.slice(s![.., n..]).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict_then_update_pulls_toward_measurement() {
        let kf = KalmanFilterXYAH::new();
        let (mean, cov) = kf.initiate(&[100.0, 100.0, 0.5, 50.0]);
        let (pred_mean, pred_cov) = kf.predict(&mean, &cov);
        // Constant-velocity prediction keeps position unchanged with zero velocity.
        assert!((pred_mean[0] - 100.0).abs() < 1e-9);
        assert!((pred_mean[1] - 100.0).abs() < 1e-9);

        // A measurement 20px to the right should pull the estimate toward it.
        let (upd_mean, _) = kf.update(&pred_mean, &pred_cov, &[120.0, 100.0, 0.5, 50.0]);
        assert!(upd_mean[0] > 100.0);
        assert!(upd_mean[0] < 120.0);
    }
}
