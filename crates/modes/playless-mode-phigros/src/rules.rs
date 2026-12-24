//! Phigros judgement windows, phases, results and play options.
use serde::{Deserialize, Serialize};

pub const DEFAULT_DPI: f32 = 96.0;
pub const TAP_HOLD_X_RANGE: f32 = 1.9;
pub const WIDE_X_RANGE: f32 = 2.1;
pub const BAD_SHRINK_X: f32 = 0.9;
pub const MATCH_TIME_EPS: f64 = 0.01;
pub const SCORE_DT_EPS: f64 = 0.005;
pub const DRAG_WINDOW: f64 = 0.10;
pub const HOLD_TAIL_SETTLE: f64 = 0.22;
pub const HOLD_DELAYED_MISS: f64 = 0.25;
pub const HOLD_LIFT_GRACE_SEC: f64 = 0.05;
pub const HIT_EFFECT_LIFETIME: f64 = 0.60;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JudgementProfileKind {
    Standard,
    Challenge,
}

/// Challenge-mode rolling 10-frame duration padding + Standard/Challenge windows (`cv51580017`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JudgementProfile {
    pub kind: JudgementProfileKind,
    frame_dts: [f64; 10],
    frame_count: usize,
}

impl Default for JudgementProfile {
    fn default() -> Self {
        Self::standard()
    }
}

impl JudgementProfile {
    pub fn standard() -> Self {
        Self {
            kind: JudgementProfileKind::Standard,
            frame_dts: [0.0; 10],
            frame_count: 0,
        }
    }

    pub fn challenge() -> Self {
        Self {
            kind: JudgementProfileKind::Challenge,
            frame_dts: [0.0; 10],
            frame_count: 0,
        }
    }

    pub fn record_frame_dt(&mut self, dt_sec: f64) {
        if dt_sec.is_finite() && dt_sec > 0.0 && dt_sec < 0.25 {
            self.frame_dts[self.frame_count % 10] = dt_sec;
            self.frame_count += 1;
        }
    }

    /// Returns `(perfect, good, bad, drag, flick)` half-windows in seconds.
    pub fn windows(&self) -> (f64, f64, f64, f64, f64) {
        match self.kind {
            JudgementProfileKind::Standard => (0.08, 0.18, 0.22, DRAG_WINDOW, 0.14),
            JudgementProfileKind::Challenge => {
                let n = self.frame_count.min(10);
                let t_pad = if n > 0 {
                    let sum: f64 = self.frame_dts[..n].iter().sum();
                    (sum / n as f64) * 0.5
                } else {
                    0.0
                };
                let p = 0.04 + t_pad;
                let g = 0.09 + t_pad;
                let b = 0.14 + t_pad;
                (p, g, b, DRAG_WINDOW, 1.75 * p)
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhigrosGrade {
    Perfect,
    Good,
    Bad,
    Miss,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NotePhase {
    Pending,
    Holding,
    Completed(PhigrosGrade),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FcApStatus {
    AllPerfect,
    FullCombo,
    None,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResultRank {
    Phi,
    Fc,
    V,
    S,
    A,
    B,
    C,
    F,
}

impl ResultRank {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Phi => "PHI",
            Self::Fc => "FC",
            Self::V => "V",
            Self::S => "S",
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::F => "F",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhigrosPlayResult {
    pub rank: ResultRank,
    pub score: u32,
    pub accuracy: f64,
    pub std_dev_ms: f64,
    pub combo: u32,
    pub max_combo: u32,
    pub perfect: u32,
    pub good: u32,
    pub early_good: u32,
    pub late_good: u32,
    pub bad: u32,
    pub miss: u32,
    pub fc_ap_status: FcApStatus,
    pub autoplay: bool,
    pub challenge_mode: bool,
}

/// Phigros chart flipping bitmask (`1 = FlipX`, `2 = FlipY`, `3 = FlipXY`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChartFlip {
    pub horizontal: bool,
    pub vertical: bool,
}

impl ChartFlip {
    /// Parses the shared textual flip syntax: `none/x/y/xy/flipx/flipy/flipxy/0..3`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "0" => Ok(Self::from_mask(0)),
            "x" | "flipx" | "1" => Ok(Self::from_mask(1)),
            "y" | "flipy" | "2" => Ok(Self::from_mask(2)),
            "xy" | "yx" | "flipxy" | "3" => Ok(Self::from_mask(3)),
            other => Err(format!(
                "invalid flip `{other}` (expected none, x, y, or xy)"
            )),
        }
    }
}

impl ChartFlip {
    #[inline]
    pub const fn from_mask(mask: u8) -> Self {
        Self {
            horizontal: (mask & 1) != 0,
            vertical: (mask & 2) != 0,
        }
    }

    #[inline]
    pub const fn to_mask(self) -> u8 {
        (if self.horizontal { 1 } else { 0 }) | (if self.vertical { 2 } else { 0 })
    }

    #[inline]
    pub const fn line_x_mod(self) -> f32 {
        if self.horizontal { -1.0 } else { 1.0 }
    }

    #[inline]
    pub const fn line_y_mod(self) -> f32 {
        if self.vertical { -1.0 } else { 1.0 }
    }

    #[inline]
    pub const fn rot_mod(self) -> f32 {
        if self.horizontal ^ self.vertical {
            -1.0
        } else {
            1.0
        }
    }

    #[inline]
    pub const fn rot_offset_deg(self) -> f32 {
        if self.vertical { 180.0 } else { 0.0 }
    }

    #[inline]
    pub const fn note_x_mod(self) -> f32 {
        if self.horizontal ^ self.vertical {
            -1.0
        } else {
            1.0
        }
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct ActiveHitEffect {
    pub note_id: u32,
    pub spawn_sec: f64,
    pub world_pos_px: [f32; 2],
    pub rot_rad: f32,
    pub is_good: bool,
    pub tint_override: Option<[f32; 3]>,
    pub seed: u64,
    pub z_index: f32,
}
