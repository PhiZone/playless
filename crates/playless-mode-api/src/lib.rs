use core::fmt;

use playless_core::{MusicTime, MusicalTimeline};
use playless_draw::FramePacket;
use playless_input::TimestampedInput;

/// Complete raw contact snapshot for one platform input frame.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RawContactSnapshot {
    pub time_ns: i64,
    /// All raw pointer `(device_id, pointer_id)` present in this OS input frame
    /// (including Ended/Canceled in that frame).
    pub present: Vec<(u32, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub version: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewportMetrics {
    pub physical_px: [u32; 2],
    pub logical_px: [f32; 2],
    pub scale_factor: f32,
    /// [top, right, bottom, left] safe area insets in physical pixels.
    pub safe_area_px: [f32; 4],
}

impl ViewportMetrics {
    pub fn with_scale_factor(mut self, scale: f32) -> Self {
        self.scale_factor = scale.max(0.1);
        self.logical_px = self.physical_px.map(|n| n as f32 / self.scale_factor);
        self
    }

    pub fn from_physical(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            physical_px: [w, h],
            logical_px: [w as f32, h as f32],
            scale_factor: 1.0,
            safe_area_px: [0.0; 4],
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AspectPolicy {
    Fill,
    FixedAspect(f32),
    Clamped { min: f32, max: f32 },
}

impl AspectPolicy {
    /// Parses the shared textual aspect syntax: `auto`/`fill`, `w:h`, or a numeric ratio.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("fill") || raw.eq_ignore_ascii_case("auto") {
            return Ok(Self::Fill);
        }
        if let Some((w_s, h_s)) = raw.split_once(':') {
            let w = w_s
                .trim()
                .parse::<f32>()
                .map_err(|e| format!("invalid aspect `{raw}`: {e}"))?;
            let h = h_s
                .trim()
                .parse::<f32>()
                .map_err(|e| format!("invalid aspect `{raw}`: {e}"))?;
            if w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite() {
                return Ok(Self::FixedAspect(w / h));
            }
            return Err(format!("aspect dimensions must be positive: `{raw}`"));
        }
        let ratio = raw
            .parse::<f32>()
            .map_err(|e| format!("invalid aspect `{raw}`: {e}"))?;
        if ratio <= 0.0 || !ratio.is_finite() {
            return Err(format!("aspect ratio must be positive: `{raw}`"));
        }
        Ok(Self::FixedAspect(ratio))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AudioTrigger {
    PlayHitsound {
        id: u32,
        gain: f32,
        /// When `Some(t)`, schedule sample-accurately (used by Autoplay / Replay).
        /// When `None`, trigger immediately at the start of the next audio block.
        at_music_time: Option<MusicTime>,
    },
}

/// Per-step timing handed to `GameMode::step`.
///
/// Two clocks are deliberately distinct because the physical latency chains
/// differ (see `CalibrationConfig`):
///
/// * `music_time` is the **render clock**: the chart time that is being
///   displayed for this frame (includes `display_latency` and `visual_offset`).
///   Use it for anything the player *sees*: autoplay state, effect ageing,
///   HUD smoothing, outro timers.
/// * `judge_time` is the **judgement clock**: the chart time in the same domain
///   as `TimestampedInput::music_time` (includes `input_offset`, excludes any
///   display term). Every sample in `inputs` satisfies
///   `input.music_time <= judge_time`, so a mode that advances its manual
///   judgement state (miss expiry, hold grace, stationary-contact ticks) only up
///   to `judge_time` can never receive an input "from the past".
#[derive(Copy, Clone, Debug)]
pub struct StepContext {
    pub music_time: MusicTime,
    pub judge_time: MusicTime,
    pub playback_rate: f64,
    pub viewport: ViewportMetrics,
}

impl StepContext {
    /// Context where render and judgement clocks coincide (offline pre-pass,
    /// headless export, tests).
    pub fn new(music_time: MusicTime, playback_rate: f64, viewport: ViewportMetrics) -> Self {
        Self {
            music_time,
            judge_time: music_time,
            playback_rate,
            viewport,
        }
    }

    /// Overrides the judgement clock.
    pub fn with_judge_time(mut self, judge_time: MusicTime) -> Self {
        self.judge_time = judge_time;
        self
    }
}

#[derive(Copy, Clone, Debug)]
pub struct EvalContext {
    pub music_time: MusicTime,
    pub viewport: ViewportMetrics,
}

#[derive(Clone, Debug, Default)]
pub struct StepOutput {
    pub audio_triggers: Vec<AudioTrigger>,
    pub finished: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeError(pub String);

impl fmt::Display for ModeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModeError {}

impl From<String> for ModeError {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ModeError {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

pub const PAUSE_ACTION: &str = "pause";

/// Immutable, presentation-independent summary captured at the end of a run.
/// Modes choose their own grade, judgement labels and optional artwork.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunSummary {
    pub title: String,
    pub artist: String,
    pub difficulty: String,
    pub duration_sec: f64,
    pub score: u32,
    /// Optional signed custom chart score (`rules.score` in PhiZone 0.1.0), kept separate from
    /// the standard 1,000,000-capped `score` (`baseScore`).
    pub chart_score: Option<i64>,
    pub accuracy: f64,
    pub max_combo: u32,
    pub std_dev_ms: f64,
    pub grade: &'static str,
    pub judgements: Vec<(&'static str, u32)>,
    pub autoplay: bool,
    pub challenge: bool,
    pub artwork: Option<(playless_draw::TextureId, f32)>,
    pub grade_image: Option<(playless_draw::TextureId, f32)>,
    pub ending_clip: Option<u32>,
    pub ending_loop_sec: f64,
}

impl RunSummary {
    /// Returns the actual signed chart score (`chart_score` if present, otherwise `score as i64`).
    #[inline]
    pub fn effective_score(&self) -> i64 {
        self.chart_score.unwrap_or(self.score as i64)
    }
}

/// Single-threaded (`!Send`-safe for wasm32) Layer 2 Game Mode contract.
pub trait GameMode {
    fn info(&self) -> ModeInfo;

    /// Chart encoding and judgement revision used to validate a recording.
    fn replay_format(&self) -> &'static str {
        self.info().id
    }

    fn rule_revision(&self) -> &'static str {
        self.info().version
    }

    /// Bundles can bind replays to assets as well as to the chart text.
    fn replay_content_hash(&self) -> Option<[u8; 32]> {
        None
    }

    /// OS snapshots already queued for the next simulation step, including empty frames.
    fn pending_contacts(&self) -> &[RawContactSnapshot] {
        &[]
    }

    fn queue_replay_contacts(&mut self, _snapshots: &[RawContactSnapshot]) {}

    fn aspect_policy(&self) -> AspectPolicy {
        AspectPolicy::Fill
    }
    fn timeline(&self) -> &MusicalTimeline;

    /// Deterministic gameplay / replay step using calibrated input events.
    fn step(&mut self, ctx: &StepContext, inputs: &[TimestampedInput]) -> StepOutput;

    /// Evaluates mode state at an arbitrary music time without prior step history.
    fn evaluate_at(&mut self, ctx: &EvalContext);

    /// Emits a GPU-agnostic `FramePacket` for the current state.
    fn build_frame(&self, ctx: &EvalContext, out: &mut FramePacket);

    /// Called when playback pauses so modes can release/reset ephemeral live inputs.
    fn on_pause(&mut self) {}

    /// Called after playback seeks to `target` (chart music time) so modes can rewind/resync state.
    fn on_seek(&mut self, _target: MusicTime) {}

    /// Seek notification carrying both clocks (`render` = displayed chart time,
    /// `judge` = judgement-domain chart time at the same transport position).
    /// Modes that keep a separate judgement history should override this; the
    /// default forwards the render target to `on_seek`.
    fn on_seek_at(&mut self, render: MusicTime, _judge: MusicTime) {
        self.on_seek(render);
    }

    /// Returns `true` if this mode can supply deterministic autoplay hitsounds ahead of time
    /// so hosts can mix them sample-accurately with BGM (canceling hardware/Bluetooth latency).
    fn supports_autoplay_lookahead(&self) -> bool {
        false
    }

    /// Returns `true` while autoplay is active on this mode.
    fn is_autoplay(&self) -> bool {
        false
    }

    /// Tells the mode whether the host drives autoplay hitsound lookahead scheduling
    /// (suppressing duplicate crossing-time emissions inside `step()`).
    fn set_external_autoplay_hitsounds(&mut self, _external: bool) {}

    /// Collects deterministic autoplay hitsounds with `at_music_time` in `(from_chart_time, to_chart_time]`.
    fn collect_autoplay_hitsounds(
        &self,
        _from_chart_time: MusicTime,
        _to_chart_time: MusicTime,
        _out: &mut Vec<AudioTrigger>,
    ) {
    }

    /// New attempt, unlike a seek which may retain the earlier judgement history.
    fn restart(&mut self, target: MusicTime) {
        self.on_seek(target);
    }

    /// Initial media transport time for a fresh attempt (e.g. `-1.0s` for a 1s intro).
    fn start_time(&self) -> MusicTime {
        MusicTime::ZERO
    }

    /// Whether pausing is currently allowed (e.g. blocked during intro/outro).
    fn can_pause(&self) -> bool {
        true
    }

    /// Whether normal play permits user scrubbing without a practice override.
    fn can_seek(&self) -> bool {
        true
    }

    /// Read-only chart preview. Never modify the current attempt during a drag.
    fn preview_frame(&self, ctx: &EvalContext, out: &mut FramePacket) {
        self.build_frame(ctx, out);
    }

    fn summary(&self) -> Option<RunSummary> {
        None
    }

    fn snapshot(&self) -> Option<Vec<u8>> {
        None
    }

    fn restore(&mut self, _data: &[u8]) -> Result<(), ModeError> {
        Ok(())
    }
}

/// Classification of a scene element hit by [`SceneInspectable::hit_test`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SceneHitKind {
    Node,
    NoteHead,
    NoteTail,
    Shape,
    JudgeRegion,
    Gate,
}

/// Structured spatial pick result returned by [`SceneInspectable::hit_test`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneHit {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<u64>,
    pub kind: SceneHitKind,
    pub local_pos: [f64; 2],
    pub distance_px: f32,
}

/// Toggleable overlay flags controlling [`SceneInspectable::build_overlay`].
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OverlayOptions {
    pub selected_ids: Vec<String>,
    pub hovered_id: Option<String>,
    pub show_anchors: bool,
    pub show_hit_regions: bool,
    pub show_gates: bool,
    pub show_safe_frame: bool,
    pub show_bounds: bool,
}

/// Optional spatial inspection and overlay emission hooks for a [`GameMode`].
pub trait SceneInspectable: GameMode {
    /// Returns the topmost scene element hit under `screen_px`, if any.
    fn hit_test(&self, screen_px: [f32; 2], ctx: &EvalContext) -> Option<SceneHit>;

    /// Appends diagnostic or structural overlay geometry (anchors, regions, bounds) into `out`.
    fn build_overlay(&self, ctx: &EvalContext, opts: &OverlayOptions, out: &mut FramePacket);
}

#[cfg(test)]
mod aspect_policy_tests {
    use super::AspectPolicy;

    #[test]
    fn parses_shared_aspect_syntax() {
        assert_eq!(AspectPolicy::parse("auto").unwrap(), AspectPolicy::Fill);
        assert_eq!(AspectPolicy::parse("fill").unwrap(), AspectPolicy::Fill);
        assert_eq!(
            AspectPolicy::parse("16:9").unwrap(),
            AspectPolicy::FixedAspect(16.0 / 9.0)
        );
        assert_eq!(
            AspectPolicy::parse("4:3").unwrap(),
            AspectPolicy::FixedAspect(4.0 / 3.0)
        );
        assert_eq!(
            AspectPolicy::parse("1.5").unwrap(),
            AspectPolicy::FixedAspect(1.5)
        );
        assert!(AspectPolicy::parse("0:9").is_err());
        assert!(AspectPolicy::parse("nope").is_err());
    }
}
