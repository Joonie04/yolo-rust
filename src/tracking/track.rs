//! Single-object track state (`STrack`) and box-representation conversions.

use ndarray::{Array1, Array2};

use super::kalman::KalmanFilterXYAH;

/// Track lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackState {
    /// Currently matched and being output.
    Tracked,
    /// Not matched for one or more frames (still resumable).
    Lost,
    /// Removed and no longer considered.
    Removed,
}

/// A single tracked object with its Kalman state.
#[derive(Debug, Clone)]
pub struct STrack {
    /// Stable identity assigned at activation.
    pub track_id: i64,
    /// True once the track is confirmed (matched at least once after activation).
    pub is_activated: bool,
    pub state: TrackState,
    /// Most recent detection score.
    pub score: f32,
    /// Most recent detection class id (class-agnostic matching keeps the latest).
    pub class: i32,
    /// Kalman mean (8-dim `xyah` state).
    pub mean: Array1<f64>,
    /// Kalman covariance (8×8).
    pub covariance: Array2<f64>,
    /// Last frame index this track was matched/updated.
    pub frame_id: usize,
    /// Frame index the track was first created.
    pub start_frame: usize,
    kalman: KalmanFilterXYAH,
}

impl STrack {
    /// Create an unactivated track from a detection in `[x1, y1, w, h]` (tlwh).
    pub fn new(tlwh: [f64; 4], score: f32, class: i32) -> Self {
        let kalman = KalmanFilterXYAH::new();
        let (mean, covariance) = kalman.initiate(&tlwh_to_xyah(tlwh));
        Self {
            track_id: 0,
            is_activated: false,
            state: TrackState::Tracked,
            score,
            class,
            mean,
            covariance,
            frame_id: 0,
            start_frame: 0,
            kalman,
        }
    }

    /// Assign an identity and timestamp to a fresh track.
    pub fn activate(&mut self, track_id: i64, frame_id: usize) {
        self.track_id = track_id;
        // Original ByteTrack activates immediately only on the very first frame.
        self.is_activated = frame_id == 1;
        self.frame_id = frame_id;
        self.start_frame = frame_id;
    }

    /// Advance the Kalman state one frame (constant-velocity prediction).
    pub fn predict(&mut self) {
        let (mean, covariance) = self.kalman.predict(&self.mean, &self.covariance);
        self.mean = mean;
        self.covariance = covariance;
    }

    /// Update with a matched detection in `[x1, y1, w, h]`.
    pub fn update(&mut self, tlwh: [f64; 4], score: f32, class: i32, frame_id: usize) {
        let (mean, covariance) =
            self.kalman
                .update(&self.mean, &self.covariance, &tlwh_to_xyah(tlwh));
        self.mean = mean;
        self.covariance = covariance;
        self.state = TrackState::Tracked;
        self.is_activated = true;
        self.score = score;
        self.class = class;
        self.frame_id = frame_id;
    }

    pub fn mark_lost(&mut self) {
        self.state = TrackState::Lost;
    }

    pub fn mark_removed(&mut self) {
        self.state = TrackState::Removed;
    }

    /// Current predicted bounding box `[x1, y1, x2, y2]` in pixel coordinates.
    pub fn tlbr(&self) -> [f64; 4] {
        xyah_to_tlbr([self.mean[0], self.mean[1], self.mean[2], self.mean[3]])
    }
}

/// `[x1, y1, x2, y2]` -> `[x1, y1, w, h]`.
pub fn tlbr_to_tlwh(tlbr: [f64; 4]) -> [f64; 4] {
    [tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]]
}

/// `[x1, y1, w, h]` -> `[cx, cy, a, h]` (center, aspect ratio, height).
pub fn tlwh_to_xyah(tlwh: [f64; 4]) -> [f64; 4] {
    [
        tlwh[0] + tlwh[2] / 2.0,
        tlwh[1] + tlwh[3] / 2.0,
        if tlwh[3] > 0.0 {
            tlwh[2] / tlwh[3]
        } else {
            0.0
        },
        tlwh[3],
    ]
}

/// `[cx, cy, a, h]` -> `[x1, y1, x2, y2]`.
pub fn xyah_to_tlbr(xyah: [f64; 4]) -> [f64; 4] {
    let w = xyah[2] * xyah[3];
    [
        xyah[0] - w / 2.0,
        xyah[1] - xyah[3] / 2.0,
        xyah[0] + w / 2.0,
        xyah[1] + xyah[3] / 2.0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_conversion_round_trip() {
        let tlbr = [10.0, 20.0, 110.0, 70.0];
        let tlwh = tlbr_to_tlwh(tlbr);
        assert_eq!(tlwh, [10.0, 20.0, 100.0, 50.0]);
        let back = xyah_to_tlbr(tlwh_to_xyah(tlwh));
        for (a, b) in back.iter().zip(tlbr.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
