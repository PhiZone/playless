//! PhiZone 0.1.0 musical clock and timeline engine.
//!
//! Supports:
//! - Constant BPM and piecewise BPM with `toNext` (`linear` over `beat` (`bpm` or `secondsPerBeat`)
//!   and over `second` (`bpm`), with optional `endBpm` right before a jump)
//! - `origin { beat, audioNs }`
//! - `anchors` + `sourceRate` (strictly increasing in beat and sampleFrame, neighbor slope extrapolation)
//! - `pauses` (`delayNs` and `stopNs` at the same beat)
//! - `warps` (`from < to`, non-overlapping, skipping open-interval time integration while preserving
//!   tempo changes written inside the warp!)
//! - `meter` and `grids`
//! - Exact rational `Beat` comparisons and round-ties-even nanosecond conversion.

use playless_core::{
    Beat, Continuity, MeterChange, MeterMap, MusicTime, MusicalTimeline, RealDuration, TempoChange,
    TempoMap, TimeSignature, TimingEvent,
};

use crate::json_strict::{SAFE_INT_MAX, SAFE_INT_MIN};

const NANOS_PER_SEC_F64: f64 = 1_000_000_000.0;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TempoRampOver {
    Beat,
    Second,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TempoRampQuantity {
    Bpm,
    SecondsPerBeat,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TempoToNext {
    pub over: TempoRampOver,
    pub quantity: TempoRampQuantity,
    pub end_bpm: Option<f64>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TempoPointSpec {
    pub beat: Beat,
    pub bpm: f64,
    pub to_next: Option<TempoToNext>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OriginSpec {
    pub beat: Beat,
    pub audio_ns: i64,
}

impl Default for OriginSpec {
    fn default() -> Self {
        Self {
            beat: Beat::ZERO,
            audio_ns: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AnchorSpec {
    pub beat: Beat,
    pub sample_frame: i64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PauseSpec {
    pub beat: Beat,
    pub delay_ns: i64,
    pub stop_ns: i64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WarpSpec {
    pub from: Beat,
    pub to: Beat,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeterSpec {
    pub beat: Beat,
    pub signature: [u32; 2],
    pub groups: Option<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridSpec {
    pub at: Beat,
    pub until: Beat,
    pub ratio: [u32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct DisplayTimingSpec {
    pub bpm: Option<String>,
    pub reference_bpm: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TimingModeSpec {
    Tempo {
        origin: OriginSpec,
        points: Vec<TempoPointSpec>,
        pauses: Vec<PauseSpec>,
        warps: Vec<WarpSpec>,
    },
    Anchors {
        source_rate: u64,
        anchors: Vec<AnchorSpec>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TimingSpec {
    pub mode: TimingModeSpec,
    pub source_rate: Option<u64>,
    pub meter: Vec<MeterSpec>,
    pub grids: std::collections::BTreeMap<String, GridSpec>,
    pub display: Option<DisplayTimingSpec>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TimeSpec {
    Beat(Beat),
    AudioNs(i64),
    SampleFrame(i64),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BeatResolution {
    Normal(i64),
    Pause {
        arrival_ns: i64,
        hit_ns: i64,
        departure_ns: i64,
    },
    Skipped,
}

impl BeatResolution {
    /// Returns the hit/default music time in nanoseconds, or `None` if skipped by a warp.
    #[inline]
    pub fn hit_ns(self) -> Option<i64> {
        match self {
            Self::Normal(t) => Some(t),
            Self::Pause { hit_ns, .. } => Some(hit_ns),
            Self::Skipped => None,
        }
    }

    #[inline]
    pub fn arrival_ns(self) -> Option<i64> {
        match self {
            Self::Normal(t) => Some(t),
            Self::Pause { arrival_ns, .. } => Some(arrival_ns),
            Self::Skipped => None,
        }
    }

    #[inline]
    pub fn departure_ns(self) -> Option<i64> {
        match self {
            Self::Normal(t) => Some(t),
            Self::Pause { departure_ns, .. } => Some(departure_ns),
            Self::Skipped => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TimePhase {
    Normal,
    Delay,
    Hit,
    Stop,
    WarpJump,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimeResolution {
    pub beat: f64,
    pub phase: TimePhase,
}

#[derive(Clone, Debug, PartialEq)]
enum SegmentKind {
    /// Constant BPM over `[start_beat, end_beat)` (or unbounded if end_beat is None).
    Constant { bpm: f64 },
    /// Linear BPM over beat: `bpm(b) = a + (b_end - a) * (b - b0) / len`.
    LinearBpmOverBeat { start_bpm: f64, end_bpm: f64 },
    /// Linear BPM over second: `bpm(t) = a + (b_end - a) * (t - t0) / dur`.
    LinearBpmOverSecond { start_bpm: f64, end_bpm: f64 },
    /// Linear seconds-per-beat over beat: `spb(b) = 60/a + (60/b_end - 60/a) * u`.
    LinearSpbOverBeat { start_bpm: f64, end_bpm: f64 },
    /// Anchor linear segment: `dt/db = sec_per_beat` constant.
    AnchorLinear { sec_per_beat: f64 },
}

#[derive(Clone, Debug)]
struct CompiledSegment {
    start_beat: Beat,
    start_beat_f64: f64,
    end_beat_f64: Option<f64>,
    /// Cumulative unshifted seconds at `start_beat` (before applying origin offset).
    start_sec_f64: f64,
    /// Cumulative unshifted seconds at `end_beat` (if bounded).
    end_sec_f64: Option<f64>,
    /// Duration of this segment in seconds (0.0 for warp-skipped segments).
    dur_sec: f64,
    skipped: bool,
    kind: SegmentKind,
}

#[derive(Copy, Clone, Debug)]
struct CompiledPause {
    beat: Beat,
    beat_f64: f64,
    arrival_sec: f64,
    hit_sec: f64,
    departure_sec: f64,
    arrival_ns: i64,
    hit_ns: i64,
    departure_ns: i64,
}

#[derive(Copy, Clone, Debug)]
struct CompiledWarp {
    from: Beat,
    to: Beat,
    from_f64: f64,
    to_f64: f64,
    time_sec: f64,
    time_ns: i64,
}

#[derive(Clone, Debug)]
pub struct PhizoneTimeline {
    segments: Vec<CompiledSegment>,
    pauses: Vec<CompiledPause>,
    warps: Vec<CompiledWarp>,
    /// Offset added to raw `start_sec_f64` so that `T(origin.beat) == origin.audio_ns`.
    origin_shift_sec: f64,
    source_rate: Option<u64>,
    core_timeline: MusicalTimeline,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimingError {
    pub pointer: String,
    pub message: String,
}

impl TimingError {
    fn new(pointer: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            pointer: pointer.into(),
            message: message.into(),
        }
    }
}

/// Rounds a finite `f64` to the nearest `i64` using round-ties-even, checking safe range.
pub fn round_ties_even_ns(secs: f64) -> Result<i64, String> {
    if !secs.is_finite() {
        return Err("non-finite time value".to_string());
    }
    let ns_f = (secs * NANOS_PER_SEC_F64).round_ties_even();
    if !ns_f.is_finite() || ns_f < SAFE_INT_MIN as f64 || ns_f > SAFE_INT_MAX as f64 {
        return Err(format!(
            "time in nanoseconds out of safe integer range: {ns_f}"
        ));
    }
    Ok(ns_f as i64)
}

/// Checks if a beat falls strictly inside `(warp.from, warp.to)`.
fn beat_in_open_warp(beat: Beat, warps: &[WarpSpec]) -> Option<usize> {
    warps.iter().position(|w| beat > w.from && beat < w.to)
}

/// Duration in seconds for integrating a tempo segment over `delta_beats` beats.
fn integrate_segment_sec(kind: &SegmentKind, delta_beats: f64) -> f64 {
    if delta_beats == 0.0 {
        return 0.0;
    }
    match *kind {
        SegmentKind::Constant { bpm } => 60.0 * delta_beats / bpm,
        SegmentKind::LinearBpmOverBeat { start_bpm, end_bpm } => {
            let diff = end_bpm - start_bpm;
            if diff.abs() <= start_bpm * 1e-9 {
                let mid = 0.5 * (start_bpm + end_bpm);
                60.0 * delta_beats / mid
            } else {
                60.0 * delta_beats * (end_bpm / start_bpm).ln() / diff
            }
        }
        SegmentKind::LinearBpmOverSecond { start_bpm, end_bpm } => {
            120.0 * delta_beats / (start_bpm + end_bpm)
        }
        SegmentKind::LinearSpbOverBeat { start_bpm, end_bpm } => {
            30.0 * delta_beats * (1.0 / start_bpm + 1.0 / end_bpm)
        }
        SegmentKind::AnchorLinear { sec_per_beat } => delta_beats * sec_per_beat,
    }
}

/// Evaluates instantaneous BPM at fraction `u in [0, 1]` inside a tempo segment,
/// or restricts a sub-interval `[u0, u1]` of a parent segment.
fn slice_segment_kind(kind: &SegmentKind, u0: f64, u1: f64) -> SegmentKind {
    match *kind {
        SegmentKind::Constant { bpm } => SegmentKind::Constant { bpm },
        SegmentKind::LinearBpmOverBeat { start_bpm, end_bpm } => SegmentKind::LinearBpmOverBeat {
            start_bpm: start_bpm + (end_bpm - start_bpm) * u0,
            end_bpm: start_bpm + (end_bpm - start_bpm) * u1,
        },
        SegmentKind::LinearSpbOverBeat { start_bpm, end_bpm } => {
            let spb0 = 60.0 / start_bpm;
            let spb1 = 60.0 / end_bpm;
            let s0 = spb0 + (spb1 - spb0) * u0;
            let s1 = spb0 + (spb1 - spb0) * u1;
            SegmentKind::LinearSpbOverBeat {
                start_bpm: 60.0 / s0,
                end_bpm: 60.0 / s1,
            }
        }
        SegmentKind::LinearBpmOverSecond { start_bpm, end_bpm } => {
            // Over time, b(tau)/L = (a*tau + 0.5*(b-a)*tau^2/T) / (0.5*(a+b)*T)
            // Solve quadratic for fractional time tau/T given beat fraction u:
            // u = (2*a*s + (b-a)*s^2) / (a+b) where s = tau / T in [0, 1].
            let bpm_at_u = |u: f64| -> f64 {
                let diff = end_bpm - start_bpm;
                if diff.abs() <= start_bpm * 1e-12 {
                    start_bpm + diff * u
                } else {
                    let disc = (start_bpm * start_bpm
                        + u * (end_bpm * end_bpm - start_bpm * start_bpm))
                        .max(0.0);
                    disc.sqrt()
                }
            };
            SegmentKind::LinearBpmOverSecond {
                start_bpm: bpm_at_u(u0),
                end_bpm: bpm_at_u(u1),
            }
        }
        SegmentKind::AnchorLinear { sec_per_beat } => SegmentKind::AnchorLinear { sec_per_beat },
    }
}

/// Forward time offset (in seconds) within a bounded or unbounded segment from its start beat.
fn eval_seg_dt_from_beat(seg: &CompiledSegment, beat_f64: f64) -> f64 {
    let db = beat_f64 - seg.start_beat_f64;
    if seg.skipped || db == 0.0 {
        return 0.0;
    }
    match seg.end_beat_f64 {
        None => integrate_segment_sec(&seg.kind, db),
        Some(end_b) => {
            let len = end_b - seg.start_beat_f64;
            if len <= 0.0 {
                return 0.0;
            }
            let u = db / len;
            match seg.kind {
                SegmentKind::Constant { bpm } => 60.0 * db / bpm,
                SegmentKind::AnchorLinear { sec_per_beat } => db * sec_per_beat,
                SegmentKind::LinearBpmOverBeat { start_bpm, end_bpm } => {
                    let b_u = start_bpm + (end_bpm - start_bpm) * u;
                    integrate_segment_sec(
                        &SegmentKind::LinearBpmOverBeat {
                            start_bpm,
                            end_bpm: b_u,
                        },
                        db,
                    )
                }
                SegmentKind::LinearSpbOverBeat { start_bpm, end_bpm } => {
                    let spb0 = 60.0 / start_bpm;
                    let spb1 = 60.0 / end_bpm;
                    let spb_u = spb0 + (spb1 - spb0) * u;
                    0.5 * db * (spb0 + spb_u)
                }
                SegmentKind::LinearBpmOverSecond { start_bpm, end_bpm } => {
                    let diff = end_bpm - start_bpm;
                    if diff.abs() <= start_bpm * 1e-12 {
                        60.0 * db / (0.5 * (start_bpm + end_bpm))
                    } else {
                        // b(t) = (start_bpm * t + 0.5 * k * t^2) / 60 where k = (end_bpm - start_bpm) / T
                        // Solve: k * t^2 + 2*a*t - 120*db = 0, with T = 120*L / (a+b)
                        let total_t = seg.dur_sec;
                        let k = diff / total_t;
                        let disc = (start_bpm * start_bpm + 2.0 * k * 60.0 * db).max(0.0);
                        (disc.sqrt() - start_bpm) / k
                    }
                }
            }
        }
    }
}

/// Inverse: beat given `dt_sec = t_sec - seg.start_sec_f64` inside a non-skipped segment.
fn eval_seg_beat_from_dt(seg: &CompiledSegment, dt_sec: f64) -> f64 {
    if dt_sec == 0.0 {
        return seg.start_beat_f64;
    }
    match seg.kind {
        SegmentKind::Constant { bpm } => seg.start_beat_f64 + dt_sec * bpm / 60.0,
        SegmentKind::AnchorLinear { sec_per_beat } => seg.start_beat_f64 + dt_sec / sec_per_beat,
        SegmentKind::LinearBpmOverBeat { start_bpm, end_bpm } => {
            let len = seg.end_beat_f64.unwrap_or(seg.start_beat_f64 + 1.0) - seg.start_beat_f64;
            let diff = end_bpm - start_bpm;
            if diff.abs() <= start_bpm * 1e-9 {
                let mid = 0.5 * (start_bpm + end_bpm);
                seg.start_beat_f64 + dt_sec * mid / 60.0
            } else {
                // dt = 60*L/(B-A) * ln((A + (B-A)*u)/A) => u = A/(B-A) * (exp(dt*(B-A)/(60*L)) - 1)
                let exp_arg = dt_sec * diff / (60.0 * len);
                let u = (start_bpm / diff) * exp_arg.exp_m1();
                seg.start_beat_f64 + u * len
            }
        }
        SegmentKind::LinearBpmOverSecond { start_bpm, end_bpm } => {
            let total_t = seg.dur_sec;
            if total_t <= 0.0 {
                return seg.start_beat_f64;
            }
            let s = dt_sec / total_t;
            let avg_bpm = start_bpm + 0.5 * (end_bpm - start_bpm) * s;
            seg.start_beat_f64 + dt_sec * avg_bpm / 60.0
        }
        SegmentKind::LinearSpbOverBeat { start_bpm, end_bpm } => {
            let len = seg.end_beat_f64.unwrap_or(seg.start_beat_f64 + 1.0) - seg.start_beat_f64;
            let spb0 = 60.0 / start_bpm;
            let spb1 = 60.0 / end_bpm;
            let slope = (spb1 - spb0) / len;
            // dt = spb0 * db + 0.5 * slope * db^2
            if slope.abs() <= 1e-15 {
                seg.start_beat_f64 + dt_sec / spb0
            } else {
                let disc = (spb0 * spb0 + 2.0 * slope * dt_sec).max(0.0);
                let db = (disc.sqrt() - spb0) / slope;
                seg.start_beat_f64 + db
            }
        }
    }
}

impl PhizoneTimeline {
    pub fn compile(spec: &TimingSpec) -> Result<Self, TimingError> {
        // Validate meters.
        for (i, m) in spec.meter.iter().enumerate() {
            if m.signature[0] == 0 || m.signature[1] == 0 {
                return Err(TimingError::new(
                    format!("/timing/meter/{i}/signature"),
                    "meter signature components must be positive",
                ));
            }
            if i > 0 && m.beat <= spec.meter[i - 1].beat {
                return Err(TimingError::new(
                    format!("/timing/meter/{i}/beat"),
                    "meter beats must be strictly increasing",
                ));
            }
            if let Some(groups) = &m.groups {
                let sum: u64 = groups.iter().map(|&g| g as u64).sum();
                if sum != m.signature[0] as u64 {
                    return Err(TimingError::new(
                        format!("/timing/meter/{i}/groups"),
                        format!(
                            "meter accent groups sum ({sum}) must equal numerator ({})",
                            m.signature[0]
                        ),
                    ));
                }
            }
        }

        // Validate grids.
        for (name, g) in &spec.grids {
            if g.until <= g.at {
                return Err(TimingError::new(
                    format!("/timing/grids/{name}"),
                    "grid `until` must be strictly greater than `at`",
                ));
            }
            if g.ratio[0] == 0 || g.ratio[1] == 0 {
                return Err(TimingError::new(
                    format!("/timing/grids/{name}/ratio"),
                    "grid ratio components must be positive",
                ));
            }
        }

        match &spec.mode {
            TimingModeSpec::Anchors {
                source_rate,
                anchors,
            } => Self::compile_anchors(*source_rate, anchors, &spec.meter),
            TimingModeSpec::Tempo {
                origin,
                points,
                pauses,
                warps,
            } => Self::compile_tempo(
                *origin,
                points,
                pauses,
                warps,
                spec.source_rate,
                &spec.meter,
            ),
        }
    }

    fn compile_anchors(
        source_rate: u64,
        anchors: &[AnchorSpec],
        meters: &[MeterSpec],
    ) -> Result<Self, TimingError> {
        if source_rate == 0 {
            return Err(TimingError::new(
                "/timing/sourceRate",
                "sourceRate must be positive",
            ));
        }
        if anchors.len() < 2 {
            return Err(TimingError::new(
                "/timing/anchors",
                "anchors mode requires at least 2 anchor points",
            ));
        }
        for i in 1..anchors.len() {
            if anchors[i].beat <= anchors[i - 1].beat {
                return Err(TimingError::new(
                    format!("/timing/anchors/{i}/beat"),
                    "anchor beats must be strictly increasing",
                ));
            }
            if anchors[i].sample_frame <= anchors[i - 1].sample_frame {
                return Err(TimingError::new(
                    format!("/timing/anchors/{i}/sampleFrame"),
                    "anchor sampleFrame must be strictly increasing",
                ));
            }
        }

        let sr = source_rate as f64;
        let mut segments = Vec::with_capacity(anchors.len());
        let mut core_changes = Vec::with_capacity(anchors.len() - 1);

        for i in 0..anchors.len() - 1 {
            let a0 = anchors[i];
            let a1 = anchors[i + 1];
            let b0 = a0.beat.as_f64();
            let b1 = a1.beat.as_f64();
            let t0 = a0.sample_frame as f64 / sr;
            let t1 = a1.sample_frame as f64 / sr;
            let sec_per_beat = (t1 - t0) / (b1 - b0);
            let bpm = 60.0 / sec_per_beat;
            core_changes.push(TempoChange {
                start_beat: a0.beat,
                bpm,
            });
            segments.push(CompiledSegment {
                start_beat: a0.beat,
                start_beat_f64: b0,
                end_beat_f64: Some(b1),
                start_sec_f64: t0,
                end_sec_f64: Some(t1),
                dur_sec: t1 - t0,
                skipped: false,
                kind: SegmentKind::AnchorLinear { sec_per_beat },
            });
        }
        // Trailing extrapolation segment using the last anchor segment's slope.
        let last_anchor = anchors[anchors.len() - 1];
        let last_spb = match segments.last().unwrap().kind {
            SegmentKind::AnchorLinear { sec_per_beat } => sec_per_beat,
            _ => unreachable!(),
        };
        let last_t = last_anchor.sample_frame as f64 / sr;
        segments.push(CompiledSegment {
            start_beat: last_anchor.beat,
            start_beat_f64: last_anchor.beat.as_f64(),
            end_beat_f64: None,
            start_sec_f64: last_t,
            end_sec_f64: None,
            dur_sec: 0.0,
            skipped: false,
            kind: SegmentKind::AnchorLinear {
                sec_per_beat: last_spb,
            },
        });

        let anchor_time = MusicTime::from_nanos(
            round_ties_even_ns(anchors[0].sample_frame as f64 / sr)
                .map_err(|e| TimingError::new("/timing/anchors/0", e))?,
        );
        let core_tempo = TempoMap::new(&core_changes, anchor_time)
            .map_err(|e| TimingError::new("/timing/anchors", e.to_string()))?;
        let core_meter = build_core_meter(meters);
        let core_timeline = MusicalTimeline::new(core_tempo, core_meter, Vec::new());

        Ok(Self {
            segments,
            pauses: Vec::new(),
            warps: Vec::new(),
            origin_shift_sec: 0.0,
            source_rate: Some(source_rate),
            core_timeline,
        })
    }

    fn compile_tempo(
        origin: OriginSpec,
        points: &[TempoPointSpec],
        pauses_in: &[PauseSpec],
        warps_in: &[WarpSpec],
        source_rate: Option<u64>,
        meters: &[MeterSpec],
    ) -> Result<Self, TimingError> {
        if points.is_empty() {
            return Err(TimingError::new(
                "/timing/tempo",
                "tempo requires at least one point",
            ));
        }

        for (i, pt) in points.iter().enumerate() {
            if !pt.bpm.is_finite() || pt.bpm <= 0.0 {
                return Err(TimingError::new(
                    format!("/timing/tempo/{i}/bpm"),
                    "bpm must be finite and positive",
                ));
            }
            if i > 0 && pt.beat <= points[i - 1].beat {
                return Err(TimingError::new(
                    format!("/timing/tempo/{i}/beat"),
                    "tempo points must have strictly increasing beats",
                ));
            }
            if let Some(tn) = pt.to_next {
                if i + 1 == points.len() {
                    return Err(TimingError::new(
                        format!("/timing/tempo/{i}/toNext"),
                        "last tempo point must not have `toNext`",
                    ));
                }
                if tn.quantity == TempoRampQuantity::SecondsPerBeat
                    && tn.over != TempoRampOver::Beat
                {
                    return Err(TimingError::new(
                        format!("/timing/tempo/{i}/toNext"),
                        "`secondsPerBeat` only supports `over: \"beat\"`",
                    ));
                }
                if let Some(eb) = tn.end_bpm
                    && (!eb.is_finite() || eb <= 0.0)
                {
                    return Err(TimingError::new(
                        format!("/timing/tempo/{i}/toNext/endBpm"),
                        "endBpm must be finite and positive",
                    ));
                }
            }
        }

        // Validate and sort warps (reject from >= to and overlapping warps).
        let mut warps: Vec<WarpSpec> = warps_in.to_vec();
        for (i, w) in warps.iter().enumerate() {
            if w.to <= w.from {
                return Err(TimingError::new(
                    format!("/timing/warps/{i}"),
                    "warp requires `from < to`",
                ));
            }
        }
        warps.sort_by_key(|w| w.from);
        for i in 1..warps.len() {
            if warps[i].from < warps[i - 1].to {
                return Err(TimingError::new(
                    format!("/timing/warps/{i}"),
                    "overlapping warps are forbidden",
                ));
            }
        }

        // Reject origin inside open warp.
        if beat_in_open_warp(origin.beat, &warps).is_some() {
            return Err(TimingError::new(
                "/timing/origin/beat",
                "origin beat cannot lie strictly inside a warp interval",
            ));
        }

        // Validate pauses: positive wait, no duplicate beats, not inside open warp.
        let mut pauses: Vec<PauseSpec> = pauses_in.to_vec();
        for (i, p) in pauses.iter().enumerate() {
            if p.delay_ns < 0 || p.stop_ns < 0 || (p.delay_ns == 0 && p.stop_ns == 0) {
                return Err(TimingError::new(
                    format!("/timing/pauses/{i}"),
                    "pause must have non-negative delayNs/stopNs with at least one positive",
                ));
            }
            if beat_in_open_warp(p.beat, &warps).is_some() {
                return Err(TimingError::new(
                    format!("/timing/pauses/{i}/beat"),
                    "pause cannot lie strictly inside a warp interval",
                ));
            }
        }
        pauses.sort_by_key(|p| p.beat);
        for i in 1..pauses.len() {
            if pauses[i].beat == pauses[i - 1].beat {
                return Err(TimingError::new(
                    format!("/timing/pauses/{i}/beat"),
                    "duplicate pause at the same beat",
                ));
            }
        }

        // Build base tempo spans, then split at all warp and pause boundaries so every
        // sub-segment is cleanly either normal or warp-skipped and has no internal pauses/warps.
        let mut base_spans: Vec<(Beat, Option<Beat>, SegmentKind)> =
            Vec::with_capacity(points.len());
        for i in 0..points.len() {
            let pt = points[i];
            let next_beat = points.get(i + 1).map(|p| p.beat);
            let kind = match (pt.to_next, points.get(i + 1)) {
                (Some(tn), Some(next_pt)) => {
                    let end_bpm = tn.end_bpm.unwrap_or(next_pt.bpm);
                    match (tn.over, tn.quantity) {
                        (TempoRampOver::Beat, TempoRampQuantity::Bpm) => {
                            SegmentKind::LinearBpmOverBeat {
                                start_bpm: pt.bpm,
                                end_bpm,
                            }
                        }
                        (TempoRampOver::Second, TempoRampQuantity::Bpm) => {
                            SegmentKind::LinearBpmOverSecond {
                                start_bpm: pt.bpm,
                                end_bpm,
                            }
                        }
                        (TempoRampOver::Beat, TempoRampQuantity::SecondsPerBeat) => {
                            SegmentKind::LinearSpbOverBeat {
                                start_bpm: pt.bpm,
                                end_bpm,
                            }
                        }
                        (TempoRampOver::Second, TempoRampQuantity::SecondsPerBeat) => {
                            unreachable!("validated above")
                        }
                    }
                }
                _ => SegmentKind::Constant { bpm: pt.bpm },
            };
            base_spans.push((pt.beat, next_beat, kind));
        }

        // Collect all split beats: tempo points, warp endpoints, pause beats.
        let mut knots: Vec<Beat> = Vec::new();
        for pt in points {
            knots.push(pt.beat);
        }
        for w in &warps {
            knots.push(w.from);
            knots.push(w.to);
        }
        for p in &pauses {
            knots.push(p.beat);
        }
        knots.sort();
        knots.dedup();

        // Helper to find the base span covering interval [b0, b1).
        let span_for = |b0: Beat, b1: Option<Beat>| -> SegmentKind {
            let idx = match base_spans.binary_search_by(|(sb, _, _)| sb.cmp(&b0)) {
                Ok(i) => i,
                Err(0) => 0,
                Err(i) => i - 1,
            };
            let (sb, eb, ref kind) = base_spans[idx];
            match (eb, b1) {
                (Some(eb), Some(b1_val)) if b0 >= sb && b1_val <= eb => {
                    let total = eb.as_f64() - sb.as_f64();
                    let u0 = ((b0.as_f64() - sb.as_f64()) / total).clamp(0.0, 1.0);
                    let u1 = ((b1_val.as_f64() - sb.as_f64()) / total).clamp(u0, 1.0);
                    slice_segment_kind(kind, u0, u1)
                }
                _ => {
                    // Extrapolation before first tempo point or after last tempo point: constant BPM.
                    let bpm = match *kind {
                        SegmentKind::Constant { bpm } => bpm,
                        SegmentKind::LinearBpmOverBeat { start_bpm, .. }
                        | SegmentKind::LinearBpmOverSecond { start_bpm, .. }
                        | SegmentKind::LinearSpbOverBeat { start_bpm, .. } => start_bpm,
                        SegmentKind::AnchorLinear { sec_per_beat } => 60.0 / sec_per_beat,
                    };
                    SegmentKind::Constant { bpm }
                }
            }
        };

        // Helper: pause at exact beat.
        let pause_at = |b: Beat| -> Option<PauseSpec> {
            pauses
                .binary_search_by(|p| p.beat.cmp(&b))
                .ok()
                .map(|i| pauses[i])
        };

        // Helper: is [b0, b1) inside a warp?
        let is_skipped_interval =
            |b0: Beat, b1: Beat| -> bool { warps.iter().any(|w| b0 >= w.from && b1 <= w.to) };

        // Integrate forward across all knots starting from knots[0] at raw t = 0.0.
        // At each knot b:
        //   arrival -> +delayNs -> hit -> +stopNs -> departure -> segment [b, next_b)
        let mut compiled_segments: Vec<CompiledSegment> = Vec::with_capacity(knots.len());
        let mut compiled_pauses: Vec<CompiledPause> = Vec::with_capacity(pauses.len());
        let mut compiled_warps: Vec<CompiledWarp> = Vec::with_capacity(warps.len());
        let mut warp_time_by_from: Vec<(Beat, f64)> = Vec::new();

        let mut cursor_sec = 0.0_f64;
        for i in 0..knots.len() {
            let b0 = knots[i];
            let arrival_sec = cursor_sec;
            if let Some(p) = pause_at(b0) {
                let hit_sec = arrival_sec + p.delay_ns as f64 / NANOS_PER_SEC_F64;
                let departure_sec = hit_sec + p.stop_ns as f64 / NANOS_PER_SEC_F64;
                compiled_pauses.push(CompiledPause {
                    beat: b0,
                    beat_f64: b0.as_f64(),
                    arrival_sec,
                    hit_sec,
                    departure_sec,
                    arrival_ns: 0,
                    hit_ns: 0,
                    departure_ns: 0,
                });
                cursor_sec = departure_sec;
            }

            if warps.iter().any(|w| w.from == b0) {
                warp_time_by_from.push((b0, cursor_sec));
            }

            let b1_opt = knots.get(i + 1).copied();
            let kind = span_for(b0, b1_opt);
            if let Some(b1) = b1_opt {
                let skipped = is_skipped_interval(b0, b1);
                let db = b1.as_f64() - b0.as_f64();
                let dur = if skipped {
                    0.0
                } else {
                    integrate_segment_sec(&kind, db)
                };
                let end_sec = cursor_sec + dur;
                compiled_segments.push(CompiledSegment {
                    start_beat: b0,
                    start_beat_f64: b0.as_f64(),
                    end_beat_f64: Some(b1.as_f64()),
                    start_sec_f64: cursor_sec,
                    end_sec_f64: Some(end_sec),
                    dur_sec: dur,
                    skipped,
                    kind,
                });
                cursor_sec = end_sec;
            } else {
                compiled_segments.push(CompiledSegment {
                    start_beat: b0,
                    start_beat_f64: b0.as_f64(),
                    end_beat_f64: None,
                    start_sec_f64: cursor_sec,
                    end_sec_f64: None,
                    dur_sec: 0.0,
                    skipped: false,
                    kind,
                });
            }
        }

        // Compute raw hit time of origin.beat so that `origin_shift_sec` anchors T(origin.beat) == origin.audio_ns.
        let raw_origin_sec =
            raw_hit_sec_for_beat(origin.beat, &compiled_segments, &compiled_pauses).ok_or_else(
                || TimingError::new("/timing/origin/beat", "origin beat is unreachable"),
            )?;
        let origin_target_sec = origin.audio_ns as f64 / NANOS_PER_SEC_F64;
        let origin_shift_sec = origin_target_sec - raw_origin_sec;

        // Finalize pause and warp timestamps with origin_shift_sec applied.
        for cp in &mut compiled_pauses {
            cp.arrival_sec += origin_shift_sec;
            cp.hit_sec += origin_shift_sec;
            cp.departure_sec += origin_shift_sec;
            cp.arrival_ns = round_ties_even_ns(cp.arrival_sec)
                .map_err(|e| TimingError::new("/timing/pauses", e))?;
            cp.hit_ns = round_ties_even_ns(cp.hit_sec)
                .map_err(|e| TimingError::new("/timing/pauses", e))?;
            cp.departure_ns = round_ties_even_ns(cp.departure_sec)
                .map_err(|e| TimingError::new("/timing/pauses", e))?;
        }
        for w in &warps {
            let raw_t = warp_time_by_from
                .iter()
                .find(|(b, _)| *b == w.from)
                .map(|(_, t)| *t)
                .unwrap_or(0.0);
            let shifted = raw_t + origin_shift_sec;
            let time_ns =
                round_ties_even_ns(shifted).map_err(|e| TimingError::new("/timing/warps", e))?;
            compiled_warps.push(CompiledWarp {
                from: w.from,
                to: w.to,
                from_f64: w.from.as_f64(),
                to_f64: w.to.as_f64(),
                time_sec: shifted,
                time_ns,
            });
        }

        // Build fallback core MusicalTimeline for GameMode::timeline().
        let core_changes: Vec<TempoChange> = points
            .iter()
            .map(|p| TempoChange {
                start_beat: p.beat,
                bpm: p.bpm,
            })
            .collect();
        let first_beat_sec =
            raw_hit_sec_for_beat(points[0].beat, &compiled_segments, &compiled_pauses)
                .unwrap_or(0.0)
                + origin_shift_sec;
        let anchor_time = MusicTime::from_nanos(round_ties_even_ns(first_beat_sec).unwrap_or(0));
        let core_tempo = TempoMap::new(&core_changes, anchor_time)
            .map_err(|e| TimingError::new("/timing/tempo", e.to_string()))?;
        let core_meter = build_core_meter(meters);
        let mut core_events = Vec::new();
        for p in &pauses {
            let total = p.delay_ns.saturating_add(p.stop_ns);
            if total > 0 {
                core_events.push(TimingEvent::Stop {
                    beat: p.beat,
                    duration: RealDuration::from_nanos(total),
                });
            }
        }
        for w in &warps {
            core_events.push(TimingEvent::Warp {
                start_beat: w.from,
                delta_beat: w.to - w.from,
            });
        }
        let core_timeline = MusicalTimeline::new(core_tempo, core_meter, core_events);

        Ok(Self {
            segments: compiled_segments,
            pauses: compiled_pauses,
            warps: compiled_warps,
            origin_shift_sec,
            source_rate,
            core_timeline,
        })
    }

    pub fn core_timeline(&self) -> &MusicalTimeline {
        &self.core_timeline
    }

    pub fn source_rate(&self) -> Option<u64> {
        self.source_rate
    }

    pub fn is_beat_in_open_warp(&self, beat: Beat) -> bool {
        self.warps.iter().any(|w| beat > w.from && beat < w.to)
    }

    /// Returns all discontinuity timestamps (pauses and warps) in nanoseconds inside `(a_ns, b_ns)`.
    pub fn collect_discontinuity_ns(&self, a_ns: i64, b_ns: i64, out: &mut Vec<i64>) {
        for p in &self.pauses {
            for t in [p.arrival_ns, p.hit_ns, p.departure_ns] {
                if t > a_ns && t < b_ns {
                    out.push(t);
                }
            }
        }
        for w in &self.warps {
            if w.time_ns > a_ns && w.time_ns < b_ns {
                out.push(w.time_ns);
            }
        }
    }

    /// Resolves an exact rational `Beat` to its music-time status (`Normal`, `Pause`, or `Skipped`).
    pub fn resolve_beat(&self, beat: Beat) -> BeatResolution {
        if self.is_beat_in_open_warp(beat) {
            return BeatResolution::Skipped;
        }
        if let Ok(idx) = self.pauses.binary_search_by(|p| p.beat.cmp(&beat)) {
            let p = self.pauses[idx];
            return BeatResolution::Pause {
                arrival_ns: p.arrival_ns,
                hit_ns: p.hit_ns,
                departure_ns: p.departure_ns,
            };
        }
        let raw_sec = raw_hit_sec_for_beat(beat, &self.segments, &self.pauses)
            .expect("non-warp beat must resolve");
        let shifted = raw_sec + self.origin_shift_sec;
        let ns = round_ties_even_ns(shifted).unwrap_or(0);
        BeatResolution::Normal(ns)
    }

    /// Resolves a beat to high-precision shifted seconds (hit time for pauses), or `None` if skipped.
    pub fn beat_to_sec(&self, beat: Beat) -> Option<f64> {
        if self.is_beat_in_open_warp(beat) {
            return None;
        }
        if let Ok(idx) = self.pauses.binary_search_by(|p| p.beat.cmp(&beat)) {
            return Some(self.pauses[idx].hit_sec);
        }
        raw_hit_sec_for_beat(beat, &self.segments, &self.pauses)
            .map(|raw| raw + self.origin_shift_sec)
    }

    /// Resolves a `TimeSpec` (`beat`, `audioNs`, or `sampleFrame`) into exact nanoseconds.
    pub fn resolve_time_spec(&self, spec: TimeSpec, pointer: &str) -> Result<i64, TimingError> {
        match spec {
            TimeSpec::Beat(b) => match self.resolve_beat(b) {
                BeatResolution::Normal(ns) => Ok(ns),
                BeatResolution::Pause { hit_ns, .. } => Ok(hit_ns),
                BeatResolution::Skipped => Err(TimingError::new(
                    pointer,
                    format!("beat {b} lies strictly inside a warp interval"),
                )),
            },
            TimeSpec::AudioNs(ns) => Ok(ns),
            TimeSpec::SampleFrame(frame) => {
                let sr = self.source_rate.ok_or_else(|| {
                    TimingError::new(
                        pointer,
                        "`sampleFrame` time requires `timing.sourceRate` to be declared",
                    )
                })?;
                let secs = frame as f64 / sr as f64;
                round_ties_even_ns(secs).map_err(|e| TimingError::new(pointer, e))
            }
        }
    }

    /// Resolves music time (in seconds) to `(beat, phase)` with explicit left/right continuity.
    pub fn resolve_time_sec(&self, time_sec: f64, continuity: Continuity) -> TimeResolution {
        // 1. Check pauses.
        for p in &self.pauses {
            if time_sec >= p.arrival_sec && time_sec <= p.departure_sec {
                if time_sec == p.arrival_sec && continuity == Continuity::Left {
                    return TimeResolution {
                        beat: p.beat_f64,
                        phase: TimePhase::Normal,
                    };
                }
                if time_sec == p.departure_sec && continuity == Continuity::Right {
                    // May also jump via a warp at the same beat!
                    if let Some(w) = self.warps.iter().find(|w| w.from == p.beat) {
                        return TimeResolution {
                            beat: w.to_f64,
                            phase: TimePhase::WarpJump,
                        };
                    }
                    return TimeResolution {
                        beat: p.beat_f64,
                        phase: TimePhase::Normal,
                    };
                }
                let phase = if time_sec < p.hit_sec {
                    TimePhase::Delay
                } else if time_sec == p.hit_sec {
                    TimePhase::Hit
                } else {
                    TimePhase::Stop
                };
                return TimeResolution {
                    beat: p.beat_f64,
                    phase,
                };
            }
        }

        // 2. Check exact warp timestamps.
        for w in &self.warps {
            if (time_sec - w.time_sec).abs() <= 1e-12 {
                return match continuity {
                    Continuity::Left => TimeResolution {
                        beat: w.from_f64,
                        phase: TimePhase::Normal,
                    },
                    Continuity::Right => TimeResolution {
                        beat: w.to_f64,
                        phase: TimePhase::WarpJump,
                    },
                };
            }
        }

        let raw_t = time_sec - self.origin_shift_sec;

        // 3. Before first segment: extrapolate backwards using segment 0.
        if raw_t < self.segments[0].start_sec_f64 {
            let seg = &self.segments[0];
            let dt = raw_t - seg.start_sec_f64;
            let beat = match seg.kind {
                SegmentKind::AnchorLinear { sec_per_beat } => {
                    seg.start_beat_f64 + dt / sec_per_beat
                }
                SegmentKind::Constant { bpm } => seg.start_beat_f64 + dt * bpm / 60.0,
                SegmentKind::LinearBpmOverBeat { start_bpm, .. }
                | SegmentKind::LinearBpmOverSecond { start_bpm, .. }
                | SegmentKind::LinearSpbOverBeat { start_bpm, .. } => {
                    seg.start_beat_f64 + dt * start_bpm / 60.0
                }
            };
            return TimeResolution {
                beat,
                phase: TimePhase::Normal,
            };
        }

        // 4. Find the matching non-skipped segment.
        // Because warps have dur_sec == 0, multiple segments can share the same start_sec_f64;
        // for Continuity::Right we want the LAST segment with start_sec <= raw_t.
        let mut chosen_idx = self.segments.len() - 1;
        for (i, seg) in self.segments.iter().enumerate() {
            if seg.skipped {
                continue;
            }
            match seg.end_sec_f64 {
                Some(end_s) => {
                    let in_seg = match continuity {
                        Continuity::Right => raw_t >= seg.start_sec_f64 && raw_t < end_s,
                        Continuity::Left => raw_t > seg.start_sec_f64 && raw_t <= end_s,
                    };
                    if in_seg {
                        chosen_idx = i;
                        break;
                    }
                    if raw_t == seg.start_sec_f64 && continuity == Continuity::Left {
                        chosen_idx = i;
                        break;
                    }
                }
                None => {
                    if raw_t >= seg.start_sec_f64 {
                        chosen_idx = i;
                        break;
                    }
                }
            }
        }

        let seg = &self.segments[chosen_idx];
        let beat = eval_seg_beat_from_dt(seg, raw_t - seg.start_sec_f64);
        TimeResolution {
            beat,
            phase: TimePhase::Normal,
        }
    }

    /// Resolves music time in nanoseconds to `(beat, phase)` with right-continuity default.
    #[inline]
    pub fn resolve_time_ns(&self, time_ns: i64, continuity: Continuity) -> TimeResolution {
        // Exact integer pause/warp checks first so nanosecond rounding never drifts boundaries.
        for p in &self.pauses {
            if time_ns >= p.arrival_ns && time_ns <= p.departure_ns {
                if time_ns == p.arrival_ns && continuity == Continuity::Left {
                    return TimeResolution {
                        beat: p.beat_f64,
                        phase: TimePhase::Normal,
                    };
                }
                if time_ns == p.departure_ns && continuity == Continuity::Right {
                    if let Some(w) = self.warps.iter().find(|w| w.from == p.beat) {
                        return TimeResolution {
                            beat: w.to_f64,
                            phase: TimePhase::WarpJump,
                        };
                    }
                    return TimeResolution {
                        beat: p.beat_f64,
                        phase: TimePhase::Normal,
                    };
                }
                let phase = if time_ns < p.hit_ns {
                    TimePhase::Delay
                } else if time_ns == p.hit_ns {
                    TimePhase::Hit
                } else {
                    TimePhase::Stop
                };
                return TimeResolution {
                    beat: p.beat_f64,
                    phase,
                };
            }
        }
        for w in &self.warps {
            if time_ns == w.time_ns {
                return match continuity {
                    Continuity::Left => TimeResolution {
                        beat: w.from_f64,
                        phase: TimePhase::Normal,
                    },
                    Continuity::Right => TimeResolution {
                        beat: w.to_f64,
                        phase: TimePhase::WarpJump,
                    },
                };
            }
        }
        self.resolve_time_sec(time_ns as f64 / NANOS_PER_SEC_F64, continuity)
    }

    #[inline]
    pub fn beat_at_sec(&self, time_sec: f64) -> f64 {
        self.resolve_time_sec(time_sec, Continuity::Right).beat
    }

    #[inline]
    pub fn beat_at_ns(&self, time_ns: i64) -> f64 {
        self.resolve_time_ns(time_ns, Continuity::Right).beat
    }

    /// Evaluates continuous beat-to-second for arbitrary float beats (used by curves and integrals).
    pub fn beat_f64_to_sec(&self, beat_f64: f64) -> f64 {
        if beat_f64 < self.segments[0].start_beat_f64 {
            let seg = &self.segments[0];
            let db = beat_f64 - seg.start_beat_f64;
            let dt = match seg.kind {
                SegmentKind::AnchorLinear { sec_per_beat } => db * sec_per_beat,
                SegmentKind::Constant { bpm } => 60.0 * db / bpm,
                SegmentKind::LinearBpmOverBeat { start_bpm, .. }
                | SegmentKind::LinearBpmOverSecond { start_bpm, .. }
                | SegmentKind::LinearSpbOverBeat { start_bpm, .. } => 60.0 * db / start_bpm,
            };
            return seg.start_sec_f64 + dt + self.origin_shift_sec;
        }
        let idx = self
            .segments
            .partition_point(|s| s.start_beat_f64 <= beat_f64)
            .saturating_sub(1);
        let seg = &self.segments[idx];
        seg.start_sec_f64 + eval_seg_dt_from_beat(seg, beat_f64) + self.origin_shift_sec
    }
}

fn raw_hit_sec_for_beat(
    beat: Beat,
    segments: &[CompiledSegment],
    pauses: &[CompiledPause],
) -> Option<f64> {
    if let Ok(p_idx) = pauses.binary_search_by(|p| p.beat.cmp(&beat)) {
        return Some(pauses[p_idx].hit_sec);
    }
    if beat < segments[0].start_beat {
        let seg = &segments[0];
        let db = (beat - seg.start_beat).as_f64();
        let dt = match seg.kind {
            SegmentKind::AnchorLinear { sec_per_beat } => db * sec_per_beat,
            SegmentKind::Constant { bpm } => 60.0 * db / bpm,
            SegmentKind::LinearBpmOverBeat { start_bpm, .. }
            | SegmentKind::LinearBpmOverSecond { start_bpm, .. }
            | SegmentKind::LinearSpbOverBeat { start_bpm, .. } => 60.0 * db / start_bpm,
        };
        return Some(seg.start_sec_f64 + dt);
    }
    let idx = match segments.binary_search_by(|s| s.start_beat.cmp(&beat)) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    };
    let seg = &segments[idx];
    if seg.skipped && beat > seg.start_beat {
        return None;
    }
    Some(seg.start_sec_f64 + eval_seg_dt_from_beat(seg, beat.as_f64()))
}

fn build_core_meter(meters: &[MeterSpec]) -> MeterMap {
    if meters.is_empty() {
        return MeterMap::default();
    }
    let changes: Vec<MeterChange> = meters
        .iter()
        .map(|m| MeterChange {
            start_beat: m.beat,
            signature: TimeSignature {
                numerator: m.signature[0].min(u16::MAX as u32) as u16,
                denominator: m.signature[1].min(u16::MAX as u32) as u16,
            },
        })
        .collect();
    MeterMap::new(changes).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_stress_chart_linear_bpm_over_beat_exact_nanos() {
        let spec = TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![
                    TempoPointSpec {
                        beat: Beat::from_whole(0),
                        bpm: 126.5,
                        to_next: None,
                    },
                    TempoPointSpec {
                        beat: Beat::from_whole(4),
                        bpm: 126.5,
                        to_next: Some(TempoToNext {
                            over: TempoRampOver::Beat,
                            quantity: TempoRampQuantity::Bpm,
                            end_bpm: None,
                        }),
                    },
                    TempoPointSpec {
                        beat: Beat::from_whole(20),
                        bpm: 2024.0,
                        to_next: None,
                    },
                    TempoPointSpec {
                        beat: Beat::from_whole(36),
                        bpm: 126.5,
                        to_next: None,
                    },
                ],
                pauses: vec![],
                warps: vec![],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        };
        let tl = PhizoneTimeline::compile(&spec).unwrap();
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(4)),
            BeatResolution::Normal(1_897_233_202)
        );
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(20)),
            BeatResolution::Normal(3_299_965_836)
        );
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(36)),
            BeatResolution::Normal(3_774_274_136)
        );

        // Bidirectional round-trip inside the ramp.
        let b12_t = tl.beat_to_sec(Beat::from_whole(12)).unwrap();
        let back = tl.beat_at_sec(b12_t);
        assert!((back - 12.0).abs() < 1e-9, "got {back}");
    }

    #[test]
    fn linear_over_second_and_seconds_per_beat_formulas() {
        let make = |over, quantity| TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![
                    TempoPointSpec {
                        beat: Beat::from_whole(0),
                        bpm: 126.5,
                        to_next: Some(TempoToNext {
                            over,
                            quantity,
                            end_bpm: None,
                        }),
                    },
                    TempoPointSpec {
                        beat: Beat::from_whole(16),
                        bpm: 2024.0,
                        to_next: None,
                    },
                ],
                pauses: vec![],
                warps: vec![],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        };

        let tl_sec =
            PhizoneTimeline::compile(&make(TempoRampOver::Second, TempoRampQuantity::Bpm)).unwrap();
        assert_eq!(
            tl_sec.resolve_beat(Beat::from_whole(16)),
            BeatResolution::Normal(892_815_624)
        );
        let mid_t = tl_sec.beat_to_sec(Beat::from_whole(8)).unwrap();
        assert!((tl_sec.beat_at_sec(mid_t) - 8.0).abs() < 1e-9);

        let tl_spb = PhizoneTimeline::compile(&make(
            TempoRampOver::Beat,
            TempoRampQuantity::SecondsPerBeat,
        ))
        .unwrap();
        assert_eq!(
            tl_spb.resolve_beat(Beat::from_whole(16)),
            BeatResolution::Normal(4_031_620_553)
        );
        let mid_spb = tl_spb.beat_to_sec(Beat::from_whole(8)).unwrap();
        assert!((tl_spb.beat_at_sec(mid_spb) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn t2_anchors_48khz() {
        let spec = TimingSpec {
            mode: TimingModeSpec::Anchors {
                source_rate: 48_000,
                anchors: vec![
                    AnchorSpec {
                        beat: Beat::from_whole(0),
                        sample_frame: 2_400,
                    },
                    AnchorSpec {
                        beat: Beat::from_whole(4),
                        sample_frame: 98_400,
                    },
                    AnchorSpec {
                        beat: Beat::from_whole(8),
                        sample_frame: 186_000,
                    },
                ],
            },
            source_rate: Some(48_000),
            meter: vec![],
            grids: Default::default(),
            display: None,
        };
        let tl = PhizoneTimeline::compile(&spec).unwrap();
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(0)),
            BeatResolution::Normal(50_000_000)
        );
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(4)),
            BeatResolution::Normal(2_050_000_000)
        );
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(6)),
            BeatResolution::Normal(2_962_500_000)
        );
        assert_eq!(
            tl.resolve_beat(Beat::from_whole(8)),
            BeatResolution::Normal(3_875_000_000)
        );
        assert!((tl.beat_at_ns(2_962_500_000) - 6.0).abs() < 1e-9);
    }

    #[test]
    fn t3_delay_stop_and_warp_preserving_internal_bpm_change() {
        // Case 1: 120 BPM, beat 4 delay=100ms, stop=250ms => arrival 2000, hit 2100, dep 2350, beat 5 = 2850.
        let spec1 = TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![TempoPointSpec {
                    beat: Beat::from_whole(0),
                    bpm: 120.0,
                    to_next: None,
                }],
                pauses: vec![PauseSpec {
                    beat: Beat::from_whole(4),
                    delay_ns: 100_000_000,
                    stop_ns: 250_000_000,
                }],
                warps: vec![],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        };
        let tl1 = PhizoneTimeline::compile(&spec1).unwrap();
        assert_eq!(
            tl1.resolve_beat(Beat::from_whole(4)),
            BeatResolution::Pause {
                arrival_ns: 2_000_000_000,
                hit_ns: 2_100_000_000,
                departure_ns: 2_350_000_000,
            }
        );
        assert_eq!(
            tl1.resolve_beat(Beat::from_whole(5)),
            BeatResolution::Normal(2_850_000_000)
        );
        assert_eq!(
            tl1.resolve_time_ns(2_050_000_000, Continuity::Right).phase,
            TimePhase::Delay
        );
        assert_eq!(
            tl1.resolve_time_ns(2_100_000_000, Continuity::Right).phase,
            TimePhase::Hit
        );
        assert_eq!(
            tl1.resolve_time_ns(2_200_000_000, Continuity::Right).phase,
            TimePhase::Stop
        );

        // Case 2: 120 BPM, warp 4->8, BPM 240 at beat 6 => beat 4 & 8 at 2000ms, beat 5 skipped, beat 9 at 2250ms!
        let spec2 = TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![
                    TempoPointSpec {
                        beat: Beat::from_whole(0),
                        bpm: 120.0,
                        to_next: None,
                    },
                    TempoPointSpec {
                        beat: Beat::from_whole(6),
                        bpm: 240.0,
                        to_next: None,
                    },
                ],
                pauses: vec![],
                warps: vec![WarpSpec {
                    from: Beat::from_whole(4),
                    to: Beat::from_whole(8),
                }],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        };
        let tl2 = PhizoneTimeline::compile(&spec2).unwrap();
        assert_eq!(
            tl2.resolve_beat(Beat::from_whole(4)),
            BeatResolution::Normal(2_000_000_000)
        );
        assert_eq!(
            tl2.resolve_beat(Beat::from_whole(5)),
            BeatResolution::Skipped
        );
        assert_eq!(
            tl2.resolve_beat(Beat::from_whole(8)),
            BeatResolution::Normal(2_000_000_000)
        );
        assert_eq!(
            tl2.resolve_beat(Beat::from_whole(9)),
            BeatResolution::Normal(2_250_000_000)
        );
        assert!((tl2.resolve_time_ns(2_000_000_000, Continuity::Left).beat - 4.0).abs() < 1e-9);
        assert!((tl2.resolve_time_ns(2_000_000_000, Continuity::Right).beat - 8.0).abs() < 1e-9);
    }
}
