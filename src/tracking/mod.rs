//! ByteTrack multi-object tracker — a faithful Rust port of the official
//! `byte_tracker.py` (class-agnostic, two-stage association).
//!
//! The tracker is self-contained (works on plain box/score data) so it can be
//! driven from both the batch CLI path and the streaming web worker. Detections are
//! fed per frame; the return value assigns a stable `track_id` to each input
//! detection (or `-1` when no confirmed track backs it).

mod association;
mod kalman;
mod track;

use association::{Box, iou_matrix, linear_assignment};
use track::{STrack, TrackState, tlbr_to_tlwh};

/// Infeasible-assignment cost (finite, far above any feasible fused cost ≤ 1.0).
const BIG: f64 = 1e6;

/// A single detection in pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct Detection {
    /// `[x1, y1, x2, y2]`.
    pub bbox: [f32; 4],
    pub conf: f32,
    pub class: i32,
}

/// Tracker hyper-parameters (defaults match the official ByteTrack).
#[derive(Debug, Clone)]
pub struct TrackParams {
    /// High-confidence detection threshold (first association).
    pub track_thresh: f32,
    /// Low-confidence detection threshold (second association).
    pub low_thresh: f32,
    /// New-track initialization score threshold.
    pub det_thresh: f32,
    /// IoU threshold for the first (high-score) association.
    pub match_thresh: f32,
    /// IoU threshold for the second (low-score) association.
    pub second_match_thresh: f32,
    /// IoU threshold for matching unconfirmed (fresh) tracks.
    pub unconfirmed_match_thresh: f32,
    /// Frames a track may remain lost before removal (scaled by frame rate).
    pub track_buffer: usize,
    /// Source frame rate; scales `track_buffer` into an absolute frame count.
    pub frame_rate: f32,
}

impl Default for TrackParams {
    fn default() -> Self {
        Self {
            track_thresh: 0.5,
            low_thresh: 0.1,
            det_thresh: 0.6,
            match_thresh: 0.8,
            second_match_thresh: 0.5,
            unconfirmed_match_thresh: 0.7,
            track_buffer: 30,
            frame_rate: 30.0,
        }
    }
}

/// The ByteTrack tracker.
pub struct ByteTracker {
    params: TrackParams,
    tracked_stracks: Vec<STrack>,
    lost_stracks: Vec<STrack>,
    frame_id: usize,
    next_id: i64,
    max_time_lost: usize,
}

impl ByteTracker {
    pub fn new(params: TrackParams) -> Self {
        let max_time_lost = (params.frame_rate / 30.0 * params.track_buffer as f32) as usize;
        Self {
            params,
            tracked_stracks: Vec::new(),
            lost_stracks: Vec::new(),
            frame_id: 0,
            next_id: 1,
            max_time_lost,
        }
    }

    /// Forget all tracks (used when the model / source changes).
    pub fn reset(&mut self) {
        self.tracked_stracks.clear();
        self.lost_stracks.clear();
        self.frame_id = 0;
        self.next_id = 1;
    }

    /// Process one frame's detections.
    ///
    /// Returns one `track_id` per input detection (same order); `-1` means the
    /// detection is not currently backed by a confirmed track.
    pub fn update(&mut self, dets: &[Detection]) -> Vec<i64> {
        self.frame_id += 1;
        let frame = self.frame_id;
        let p = self.params.clone();
        let mut output = vec![-1i64; dets.len()];

        // 1. Split detections by score, keeping original indices.
        let mut high: Vec<usize> = Vec::new();
        let mut low: Vec<usize> = Vec::new();
        for (i, d) in dets.iter().enumerate() {
            if d.conf > p.track_thresh {
                high.push(i);
            } else if d.conf > p.low_thresh {
                low.push(i);
            }
        }

        let box_of = |i: &usize| {
            [
                dets[*i].bbox[0] as f64,
                dets[*i].bbox[1] as f64,
                dets[*i].bbox[2] as f64,
                dets[*i].bbox[3] as f64,
            ]
        };
        let high_boxes: Vec<Box> = high.iter().map(box_of).collect();
        let high_tlwh: Vec<[f64; 4]> = high_boxes.iter().map(|&b| tlbr_to_tlwh(b)).collect();
        let high_scores: Vec<f32> = high.iter().map(|&i| dets[i].conf).collect();
        let low_boxes: Vec<Box> = low.iter().map(box_of).collect();
        let low_tlwh: Vec<[f64; 4]> = low_boxes.iter().map(|&b| tlbr_to_tlwh(b)).collect();

        // 2. Drain existing tracks and partition by activation.
        let mut tracks: Vec<STrack> = std::mem::take(&mut self.tracked_stracks)
            .into_iter()
            .chain(std::mem::take(&mut self.lost_stracks))
            .collect();
        let mut pool: Vec<usize> = Vec::new(); // activated tracks
        let mut unconfirmed: Vec<usize> = Vec::new(); // fresh, not yet confirmed
        for (idx, t) in tracks.iter().enumerate() {
            if t.is_activated {
                pool.push(idx);
            } else {
                unconfirmed.push(idx);
            }
        }

        // Predict every activated track.
        for &i in &pool {
            tracks[i].predict();
        }
        let pool_boxes: Vec<Box> = pool.iter().map(|&i| tracks[i].tlbr()).collect();

        // 3. First association: activated pool vs high-confidence detections.
        let (matches1, u_pool, u_high) = associate(
            &pool_boxes,
            &high_boxes,
            &high_scores,
            f64::from(p.match_thresh),
            true,
        );
        for &(pi, di) in &matches1 {
            let ti = pool[pi];
            let tid = tracks[ti].track_id;
            tracks[ti].update(high_tlwh[di], high_scores[di], dets[high[di]].class, frame);
            output[high[di]] = tid;
        }

        // Second association: unmatched *tracked* pool tracks vs low-confidence detections.
        let r_tracked: Vec<usize> = u_pool
            .iter()
            .map(|&pi| pool[pi])
            .filter(|&ti| tracks[ti].state == TrackState::Tracked)
            .collect();
        if !r_tracked.is_empty() && !low.is_empty() {
            let r_boxes: Vec<Box> = r_tracked.iter().map(|&ti| tracks[ti].tlbr()).collect();
            let (matches2, u_r_tracked, _) = associate(
                &r_boxes,
                &low_boxes,
                &[],
                f64::from(p.second_match_thresh),
                false,
            );
            for &(ri, di) in &matches2 {
                let ti = r_tracked[ri];
                let tid = tracks[ti].track_id;
                tracks[ti].update(low_tlwh[di], dets[low[di]].conf, dets[low[di]].class, frame);
                output[low[di]] = tid;
            }
            for &ri in &u_r_tracked {
                tracks[r_tracked[ri]].mark_lost();
            }
        } else {
            // No low dets (or no tracked tracks): all remaining tracked tracks go lost.
            for &ti in &r_tracked {
                tracks[ti].mark_lost();
            }
        }

        // 4. Match unconfirmed (fresh) tracks against remaining high detections.
        let unconfirmed_boxes: Vec<Box> = unconfirmed.iter().map(|&ti| tracks[ti].tlbr()).collect();
        let rem_high_boxes: Vec<Box> = u_high.iter().map(|&di| high_boxes[di]).collect();
        let rem_high_scores: Vec<f32> = u_high.iter().map(|&di| high_scores[di]).collect();
        let rem_high_tlwh: Vec<[f64; 4]> = u_high.iter().map(|&di| high_tlwh[di]).collect();
        let (matches3, u_unconfirmed, u_high2) = associate(
            &unconfirmed_boxes,
            &rem_high_boxes,
            &rem_high_scores,
            f64::from(p.unconfirmed_match_thresh),
            true,
        );
        for &(ui, di) in &matches3 {
            let ti = unconfirmed[ui];
            let tid = tracks[ti].track_id;
            tracks[ti].update(
                rem_high_tlwh[di],
                rem_high_scores[di],
                dets[high[u_high[di]]].class,
                frame,
            );
            output[high[u_high[di]]] = tid;
        }
        for &ui in &u_unconfirmed {
            tracks[unconfirmed[ui]].mark_removed();
        }

        // 5. Init new tracks from remaining high detections (score >= det_thresh).
        for &di in &u_high2 {
            let hi = u_high[di];
            let orig = high[hi];
            let d = &dets[orig];
            if d.conf < p.det_thresh {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let mut t = STrack::new(high_tlwh[hi], d.conf, d.class);
            t.activate(id, frame);
            output[orig] = id;
            tracks.push(t);
        }

        // 6. Remove lost tracks that timed out.
        for t in tracks.iter_mut() {
            if t.state == TrackState::Lost && frame.saturating_sub(t.frame_id) > self.max_time_lost
            {
                t.mark_removed();
            }
        }

        // 7. Redistribute surviving tracks.
        for t in tracks {
            match t.state {
                TrackState::Tracked => self.tracked_stracks.push(t),
                TrackState::Lost => self.lost_stracks.push(t),
                TrackState::Removed => {}
            }
        }

        output
    }
}

/// Run the tracker over one frame's detection `boxes` and return a new `Boxes`
/// carrying `track_id` (shape `N×7`: `[x1, y1, x2, y2, track_id, conf, cls]`).
///
/// This is the bridge between the pure tracker and the vendored `Boxes` type; it
/// rebuilds the result array with the tracker's per-detection ids, which the
/// downstream JSON / annotator read via `Boxes::id()`.
pub fn track_boxes(
    boxes: &ultralytics_inference::Boxes,
    tracker: &mut ByteTracker,
) -> ultralytics_inference::Boxes {
    use ndarray::Array2;

    let n = boxes.len();
    let xyxy = boxes.xyxy();
    let conf = boxes.conf();
    let cls = boxes.cls();

    let dets: Vec<Detection> = (0..n)
        .map(|i| Detection {
            bbox: [xyxy[[i, 0]], xyxy[[i, 1]], xyxy[[i, 2]], xyxy[[i, 3]]],
            conf: conf[i],
            class: cls[i] as i32,
        })
        .collect();
    let ids = tracker.update(&dets);

    let mut data = Array2::<f32>::zeros((n, 7));
    for i in 0..n {
        data[[i, 0]] = xyxy[[i, 0]];
        data[[i, 1]] = xyxy[[i, 1]];
        data[[i, 2]] = xyxy[[i, 2]];
        data[[i, 3]] = xyxy[[i, 3]];
        data[[i, 4]] = ids[i] as f32;
        data[[i, 5]] = conf[i];
        data[[i, 6]] = cls[i];
    }
    ultralytics_inference::Boxes::new(data, boxes.orig_shape)
}

/// Match `rows` tracks to `cols` detections by (optionally fused) IoU cost.
///
/// Returns `(matches, unmatched_rows, unmatched_cols)` where matches are
/// `(row, col)` positions into the input slices.
fn associate(
    row_boxes: &[Box],
    col_boxes: &[Box],
    col_scores: &[f32],
    thresh: f64,
    fuse: bool,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    if row_boxes.is_empty() || col_boxes.is_empty() {
        let unmatched_rows = (0..row_boxes.len()).collect();
        let unmatched_cols = (0..col_boxes.len()).collect();
        return (Vec::new(), unmatched_rows, unmatched_cols);
    }

    let iou = iou_matrix(row_boxes, col_boxes);
    let mut cost: Vec<Vec<f64>> = iou
        .iter()
        .map(|row| row.iter().map(|&v| 1.0 - v).collect())
        .collect();
    if fuse {
        for row in cost.iter_mut() {
            for (c, val) in row.iter_mut().enumerate() {
                let i = 1.0 - *val;
                *val = 1.0 - i * f64::from(col_scores[c]);
            }
        }
    }
    for row in cost.iter_mut() {
        for val in row.iter_mut() {
            if *val > thresh {
                *val = BIG;
            }
        }
    }

    // Build a square (n_rows + n_cols) matrix: dummy rows/cols cost `thresh`, so
    // feasible matches (< thresh) are preferred over "unmatched" (= thresh) and
    // infeasible ones (BIG) are avoided. `linear_assignment` then always returns a
    // full assignment; a real row mapped to a dummy column means it is unmatched.
    let n_rows = row_boxes.len();
    let n_cols = col_boxes.len();
    let n = n_rows + n_cols;
    let mut m = vec![vec![thresh; n]; n];
    for (i, row) in cost.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            m[i][j] = val;
        }
    }

    let assign = linear_assignment(&m);
    let mut matches = Vec::new();
    let mut unmatched_rows = Vec::new();
    let mut matched_cols = vec![false; n_cols];
    for (r, &c) in assign.iter().enumerate().take(n_rows) {
        if c < n_cols {
            matches.push((r, c));
            matched_cols[c] = true;
        } else {
            unmatched_rows.push(r);
        }
    }
    let unmatched_cols = (0..n_cols).filter(|&c| !matched_cols[c]).collect();
    (matches, unmatched_rows, unmatched_cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, conf: f32) -> Detection {
        Detection {
            bbox: [x1, y1, x2, y2],
            conf,
            class: 0,
        }
    }

    #[test]
    fn stationary_object_keeps_same_id() {
        let mut tracker = ByteTracker::new(TrackParams::default());
        let mut prev = Vec::new();
        for _ in 0..10 {
            let ids = tracker.update(&[det(10.0, 10.0, 50.0, 50.0, 0.9)]);
            assert_eq!(ids.len(), 1);
            assert!(ids[0] >= 0);
            if let Some(p) = prev.last() {
                assert_eq!(ids[0], *p, "stationary object must keep its id");
            }
            prev.push(ids[0]);
        }
    }

    #[test]
    fn occlusion_recovers_same_id_within_buffer() {
        let mut tracker = ByteTracker::new(TrackParams::default());
        // Object present for a few frames...
        for _ in 0..3 {
            tracker.update(&[det(10.0, 10.0, 50.0, 50.0, 0.9)]);
        }
        let id_before = tracker.update(&[det(10.0, 10.0, 50.0, 50.0, 0.9)])[0];
        // ...then vanishes for 5 frames (well within track_buffer)...
        for _ in 0..5 {
            tracker.update(&[]);
        }
        // ...then reappears; should recover the same id.
        let id_after = tracker.update(&[det(11.0, 11.0, 51.0, 51.0, 0.9)])[0];
        assert_eq!(id_before, id_after);
    }

    #[test]
    fn new_object_gets_distinct_id() {
        let mut tracker = ByteTracker::new(TrackParams::default());
        let first = tracker.update(&[det(10.0, 10.0, 50.0, 50.0, 0.9)])[0];
        let second = tracker.update(&[det(100.0, 100.0, 150.0, 150.0, 0.9)])[0];
        assert_ne!(first, second);
    }

    #[test]
    fn low_confidence_detection_not_tracked_alone() {
        let mut tracker = ByteTracker::new(TrackParams::default());
        // Below track_thresh (0.5): no confirmed track is produced.
        let ids = tracker.update(&[det(10.0, 10.0, 50.0, 50.0, 0.4)]);
        assert_eq!(ids, vec![-1]);
    }
}
