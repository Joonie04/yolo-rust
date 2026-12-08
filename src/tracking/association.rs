//! Association primitives for ByteTrack: box IoU and optimal (Hungarian) assignment.
//!
//! The assignment solver is the classic potentials-based Hungarian algorithm
//! (e-maxx / cp-algorithms `min_assignment`), padded to square with zero-cost dummy
//! rows/columns so rectangular problems are handled directly. Infeasible pairs are
//! marked with a large finite cost by the caller, so the solver leaves them unmatched.

/// Axis-aligned box `[x1, y1, x2, y2]` in pixel coordinates.
pub type Box = [f64; 4];

/// Intersection-over-union between two boxes.
pub fn iou(a: &Box, b: &Box) -> f64 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let inter = (xx2 - xx1).max(0.0) * (yy2 - yy1).max(0.0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Pairwise IoU matrix between two box sets, shape `(a.len() × b.len())`.
pub fn iou_matrix(a: &[Box], b: &[Box]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|x| b.iter().map(|y| iou(x, y)).collect())
        .collect()
}

/// Minimize total assignment cost for a rectangular `rows × cols` cost matrix.
///
/// Returns `row -> col` mapping; `usize::MAX` means the row is left unassigned.
#[allow(clippy::needless_range_loop)] // classic index-based Hungarian; iterator form obscures it
pub fn linear_assignment(cost: &[Vec<f64>]) -> Vec<usize> {
    let n_rows = cost.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = cost[0].len();
    if n_cols == 0 {
        return vec![usize::MAX; n_rows];
    }
    let n = n_rows.max(n_cols);

    // Potentials (u: rows, v: cols), p[j]: row matched to column j (1-indexed).
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0_usize; n + 1];
    let mut way = vec![0_usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = cost_at(cost, i0, j, n_rows, n_cols) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut result = vec![usize::MAX; n_rows];
    for j in 1..=n {
        let row = p[j];
        if row >= 1 && row <= n_rows && j <= n_cols {
            result[row - 1] = j - 1;
        }
    }
    result
}

/// Cost at (1-indexed) `i, j`, returning zero for padded dummy rows/columns.
fn cost_at(cost: &[Vec<f64>], i: usize, j: usize, n_rows: usize, n_cols: usize) -> f64 {
    if i <= n_rows && j <= n_cols {
        cost[i - 1][j - 1]
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force optimal cost of a *full* assignment: each row to a distinct
    /// column (rows ≤ cols), minimizing total cost.
    fn brute_force_square(cost: &[Vec<f64>]) -> f64 {
        let n = cost.len();
        fn rec(cost: &[Vec<f64>], row: usize, used: &mut Vec<bool>) -> f64 {
            if row == cost.len() {
                return 0.0;
            }
            let mut best = f64::INFINITY;
            for c in 0..cost.len() {
                if !used[c] {
                    used[c] = true;
                    let v = cost[row][c] + rec(cost, row + 1, used);
                    used[c] = false;
                    best = best.min(v);
                }
            }
            best
        }
        let _ = n;
        let mut used = vec![false; cost.len()];
        rec(cost, 0, &mut used)
    }

    #[test]
    fn assignment_matches_brute_force() {
        // Deterministic pseudo-random square matrices.
        let mut seed = 7u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as f64) / (u32::MAX as f64)
        };
        for n in [1usize, 2, 3, 4, 5] {
            let cost: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..n).map(|_| (rng() * 10.0).floor()).collect())
                .collect();
            let assign = linear_assignment(&cost);
            // Full assignment: all columns distinct, no usize::MAX.
            assert!(assign.iter().all(|&c| c != usize::MAX));
            let mut seen = vec![false; n];
            let solver_cost: f64 = assign
                .iter()
                .enumerate()
                .map(|(row, &col)| {
                    seen[col] = true;
                    cost[row][col]
                })
                .sum();
            assert!(seen.iter().all(|&s| s), "assignment must cover all columns");
            assert!(
                (solver_cost - brute_force_square(&cost)).abs() < 1e-6,
                "cost mismatch for {n}x{n}: solver={solver_cost} brute={}",
                brute_force_square(&cost)
            );
        }
    }

    #[test]
    fn assignment_rectangular_more_cols() {
        // 2 rows, 3 cols: cheapest is row0->col2 (0), row1->col0 (1); col1 unassigned.
        let cost = vec![vec![5.0, 9.0, 0.0], vec![1.0, 8.0, 7.0]];
        let assign = linear_assignment(&cost);
        assert_eq!(assign, vec![2, 0]);
    }

    #[test]
    fn iou_fully_overlapping_is_one() {
        let a = [0.0, 0.0, 10.0, 10.0];
        let b = [0.0, 0.0, 10.0, 10.0];
        assert!((iou(&a, &b) - 1.0).abs() < 1e-9);
        let c = [20.0, 20.0, 30.0, 30.0];
        assert_eq!(iou(&a, &c), 0.0);
    }
}
