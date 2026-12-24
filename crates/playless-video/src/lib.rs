#[cfg(not(target_arch = "wasm32"))]
pub mod backend_ffmpeg_cli;
#[cfg(all(not(target_arch = "wasm32"), feature = "desktop-libav"))]
pub mod backend_libav;

/// YUV -> RGB color matrix standard derived from video stream metadata.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VideoColorMatrix {
    #[default]
    Bt601,
    Bt709,
    Bt2020,
}

impl VideoColorMatrix {
    #[inline]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Bt601 => 0,
            Self::Bt709 => 1,
            Self::Bt2020 => 2,
        }
    }

    pub fn from_metadata_str(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        if lower.contains("709") {
            Self::Bt709
        } else if lower.contains("2020") {
            Self::Bt2020
        } else {
            Self::Bt601
        }
    }
}

/// Video quantization range (TV/limited vs PC/full).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VideoColorRange {
    #[default]
    Limited,
    Full,
}

impl VideoColorRange {
    #[inline]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Limited => 0,
            Self::Full => 1,
        }
    }

    pub fn from_metadata_str(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        if lower == "pc" || lower == "jpeg" || lower == "full" {
            Self::Full
        } else {
            Self::Limited
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoColorSpace {
    pub matrix: VideoColorMatrix,
    pub range: VideoColorRange,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub duration_sec: Option<f64>,
    pub fps: Option<f64>,
    pub color_space: VideoColorSpace,
}

#[derive(Clone, Debug)]
pub enum VideoFrameData {
    I420 {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        y_stride: usize,
        u_stride: usize,
        v_stride: usize,
    },
    Nv12 {
        y: Vec<u8>,
        uv: Vec<u8>,
        y_stride: usize,
        uv_stride: usize,
    },
    Rgba {
        rgba: Vec<u8>,
        stride: usize,
    },
}

#[derive(Clone, Debug)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub pts_sec: f64,
    pub color_space: VideoColorSpace,
    pub data: VideoFrameData,
}

/// Single-threaded (`!Send`-safe) video frame source consumed by hosts.
pub trait VideoFrameSource {
    fn metadata(&self) -> &VideoMetadata;
    fn request_time(&mut self, video_time_sec: f64, playback_rate: f64, playing: bool);
    fn poll_frame(&mut self) -> Option<DecodedVideoFrame>;
    fn reset(&mut self);
}

/// Action decided by [`VideoSeekController`] on each requested playback target.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SeekDecision {
    /// Stay idle (standby or already at/ahead of target, or EOF).
    Idle,
    /// Continue sequential decoding toward `target_sec`.
    Decode { target_sec: f64 },
    /// Perform a seek to `anchor_sec`, flush decoder, and suppress frames with `pts < anchor_sec`.
    Seek { anchor_sec: f64 },
}

/// Shared seek/catch-up/EOF state machine aligned with the validated single-slot model:
/// - Forward jumps exceeding `forward_seek_threshold_sec` (default `0.5s`) seek to a fixed anchor.
/// - Any backward jump seeks immediately.
/// - Normal decode lag never repeatedly seeks to a moving target.
/// - After seek, frames earlier than the fixed anchor are withheld until caught up.
/// - At EOF, the last actual frame stays preserved until a backward seek occurs.
#[derive(Clone, Debug)]
pub struct VideoSeekController {
    pub forward_seek_threshold_sec: f64,
    current_pts_sec: Option<f64>,
    previous_target_sec: Option<f64>,
    seek_anchor_sec: Option<f64>,
    eof: bool,
    standby_done: bool,
}

impl Default for VideoSeekController {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl VideoSeekController {
    pub fn new(forward_seek_threshold_sec: f64) -> Self {
        Self {
            forward_seek_threshold_sec: forward_seek_threshold_sec.max(0.05),
            current_pts_sec: None,
            previous_target_sec: None,
            seek_anchor_sec: None,
            eof: false,
            standby_done: false,
        }
    }

    pub fn reset(&mut self) {
        self.current_pts_sec = None;
        self.previous_target_sec = None;
        self.seek_anchor_sec = None;
        self.eof = false;
        self.standby_done = false;
    }

    /// Evaluates what the decoder loop should do for `request_sec`.
    /// `None` encodes pre-start standby (prime frame 0 once and hold).
    pub fn plan(&mut self, request_sec: Option<f64>) -> SeekDecision {
        let is_standby = request_sec.is_none();
        let target = request_sec.unwrap_or(0.0).max(0.0);

        let needs_reset = is_standby && !self.standby_done;
        let backwards = match (self.previous_target_sec, request_sec) {
            (Some(prev), Some(cur)) => cur + 1e-6 < prev,
            (Some(prev), None) => !self.standby_done && prev > 1e-6,
            _ => false,
        };
        let forward_jump = match self.previous_target_sec {
            None => target > self.forward_seek_threshold_sec,
            Some(prev) => target - prev > self.forward_seek_threshold_sec,
        };

        self.previous_target_sec = request_sec.or(Some(0.0));
        self.standby_done = is_standby;

        if needs_reset || backwards || forward_jump {
            self.current_pts_sec = None;
            self.eof = false;
            self.seek_anchor_sec = Some(target);
            return SeekDecision::Seek { anchor_sec: target };
        }

        if self.eof || self.current_pts_sec.is_some_and(|pts| pts + 1e-6 >= target) {
            return SeekDecision::Idle;
        }

        SeekDecision::Decode { target_sec: target }
    }

    /// Records a newly decoded frame PTS. Returns `true` if the frame should be published
    /// to the single slot, or `false` if it should be withheld during post-seek catch-up.
    pub fn observe_frame(&mut self, pts_sec: f64) -> bool {
        self.current_pts_sec = Some(pts_sec);
        if let Some(anchor) = self.seek_anchor_sec {
            if pts_sec + 1e-4 < anchor {
                return false;
            }
            self.seek_anchor_sec = None;
        }
        true
    }

    /// Marks end-of-stream. Callers should publish their held `last_decoded` frame (if any)
    /// rather than clearing the slot.
    pub fn observe_eof(&mut self) {
        self.eof = true;
        self.seek_anchor_sec = None;
    }

    pub fn is_eof(&self) -> bool {
        self.eof
    }

    pub fn is_catching_up(&self) -> bool {
        self.seek_anchor_sec.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seek_controller_handles_standby_jumps_catchup_and_eof() {
        let mut ctrl = VideoSeekController::default();

        // Standby primes frame 0 once and then idles.
        assert_eq!(ctrl.plan(None), SeekDecision::Seek { anchor_sec: 0.0 });
        assert!(ctrl.observe_frame(0.0));
        assert_eq!(ctrl.plan(None), SeekDecision::Idle);

        // Exact start transitions smoothly without re-seeking.
        assert_eq!(ctrl.plan(Some(0.0)), SeekDecision::Idle);
        assert_eq!(ctrl.plan(Some(0.1)), SeekDecision::Decode { target_sec: 0.1 });
        assert!(ctrl.observe_frame(0.1));

        // Forward jump > 0.5s seeks and withholds pre-anchor frames.
        assert_eq!(ctrl.plan(Some(2.0)), SeekDecision::Seek { anchor_sec: 2.0 });
        assert!(!ctrl.observe_frame(1.5));
        assert!(!ctrl.observe_frame(1.9));
        assert!(ctrl.observe_frame(2.0));

        // Normal decode lag (< 0.5s ahead of last target) keeps decoding sequentially.
        assert_eq!(ctrl.plan(Some(2.2)), SeekDecision::Decode { target_sec: 2.2 });
        assert_eq!(ctrl.plan(Some(2.4)), SeekDecision::Decode { target_sec: 2.4 });

        // Small backward jump ALWAYS re-seeks (fixes the 500ms blind spot).
        assert_eq!(ctrl.plan(Some(2.1)), SeekDecision::Seek { anchor_sec: 2.1 });
        assert!(!ctrl.observe_frame(2.0));
        assert!(ctrl.observe_frame(2.1));

        // EOF idles forward, but still allows backward seek.
        ctrl.observe_eof();
        assert_eq!(ctrl.plan(Some(2.5)), SeekDecision::Idle);
        assert_eq!(ctrl.plan(Some(0.5)), SeekDecision::Seek { anchor_sec: 0.5 });
    }
}
