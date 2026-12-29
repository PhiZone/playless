//! RPE Compatibility & Author-Intent Migration Layer targeting `pzc/1` and `.pzp` (`pzp/1`).
//!
//! Reads raw RPE JSON and `extra.json` directly (never reconstructing from lossy legacy IR) and
//! supports two explicit, non-overlapping goals:
//!
//! 1. [`RpeCompatMode::MigrateIntent`]: Translates RPE author intent into a real [`PzcProject`]
//!    (`format: "pzc/1"`) and compiles it into [`CompiledProject`] -> [`NativePhigrosMode`] (the
//!    exact same runtime engine as native `pzc/1` charts), emitting an explicit
//!    [`RpeMigrationReport`] and generated shader / sprite-sheet assets ready for `.pzp` packing.
//! 2. [`RpeCompatMode::HistoricalPlayless`]: Preserves historical `phigros-rpe` playback semantics
//!    for differential comparison.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use playless_assets::{
    AnimatedTextureAtlas, CHROMATIC_WGSL, CIRCLE_BLUR_WGSL, FISHEYE_WGSL, GLITCH_WGSL,
    GRAYSCALE_WGSL, NOISE_WGSL, PIXEL_WGSL, RADIAL_BLUR_WGSL, SHOCKWAVE_WGSL, TextureData,
    VIGNETTE_WGSL,
};
use playless_core::{Beat, MeterMap, MusicalTimeline, TempoChange, TempoMap};
use playless_mode_api::ModeError;
use playless_package::{
    PzpBuilder, PzpChartEntry, PzpSongMeta, compute_chart_content_hash, inspect_image_header,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[cfg(test)]
use crate::mode::{PhigrosConfig as NativePhigrosConfig, PhigrosMode as NativePhigrosMode};
use crate::pzc::ast::{
    AnimatorGroupBy, AnimatorOpSpec, AnimatorSample, AnimatorSelectorSpec, AnimatorSpec,
    AnimatorTargetSpec, AssetKind, AssetSpec, Axis, Ease, EdgeKind, EffectFallback, EffectSpec,
    FeedbackSpec, HitSampleAt, HitSpec, KeyAt, Keyframe, LayerOp, LinearColor, MaskSpec,
    MediaFit, MetaSpec, NodeKindSpec, NodeKindTag, NodeSpec, NumberLayer, PNullableAsset,
    PZC_FORMAT_VERSION, PColor, PInt, PNumber, PVec2, PzcProject, PlaybackSpec, RegionLiteral,
    RulesSpec, ScrollSpec, ScrollUnit, SelectorOp, ShaderDefault, ShaderInputSpec, ShapeKindSpec,
    ShapeSpec, SheetSpec, Source, SpriteFrameSpec, StageAspectSpec, StageSpec, TextAlignSpec,
    TextStyleSpec, Track, TrackOver, TransformSpec, TypedProperty, Vec2Source,
};
use crate::pzc::{
    HudSlot, NoteType, PHIGROS_MODE_SPEC_V1, compile_project, phigros_mode_spec_v1,
};
use crate::pzc::bundle::analyze_chart_capabilities_and_budgets;
use crate::pzc::channel::eval_raw_ease;
use crate::pzc::timing::{OriginSpec, TempoPointSpec, TimeSpec, TimingModeSpec, TimingSpec};
use crate::pzc::CompiledProject;
use crate::rpe_compat::bundle::RpeBundle;
use crate::rpe_compat::easing::EasingSpec;
use crate::rpe_compat::rpe_shader::{
    CompiledCustomShader, UniformKind, compile_rpe_glsl_shader,
};

pub const RPE_DESIGN_WIDTH: u32 = 1350;
pub const RPE_DESIGN_HEIGHT: u32 = 900;
/// `speed_px_per_sec = pf_h * (2/15) = (pf_h / 900) * 120.0` => 120 design-units/sec per RPE speed unit.
pub const RPE_SPEED_DU_PER_SEC: f64 = 120.0;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum JudgeWidthConflictPolicy {
    #[default]
    PreferJudgeArea,
    PreferJudgeSize,
    RequireExplicit,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum JudgeZeroPolicy {
    #[default]
    ReportAmbiguity,
    ZeroAsPlane,
    ZeroAsEmpty,
}

#[derive(Clone, Debug, Default)]
pub struct RpeMigrateOptions {
    pub conflict_policy: JudgeWidthConflictPolicy,
    pub zero_policy: JudgeZeroPolicy,
    /// When true and both `judgeSize` and `judgeArea` are absent, initialize static width from
    /// `note.size`. Default false (standard RPE width 1.0).
    pub default_width_from_note_size: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagSeverity {
    Info,
    Warning,
    Unsupported,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RpeMigrationDiagnostic {
    pub severity: DiagSeverity,
    pub category: String,
    pub pointer: String,
    pub message: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RpeMigrationReport {
    pub mode: String,
    pub source_rpe_version: Option<u32>,
    pub source_offset_ms: f64,
    pub source_bpm_count: usize,
    pub source_line_count: usize,
    pub source_note_count: usize,
    pub source_playable_note_count: usize,
    pub source_fake_note_count: usize,
    pub source_effect_count: usize,
    pub source_builtin_effect_count: usize,
    pub source_custom_glsl_count: usize,
    pub migrated_custom_glsl_count: usize,
    pub source_video_count: usize,
    /// Deduplicated `zOrder -> zIndex` (`2 + r/n`) map used when a line has no explicit `zIndex`.
    pub z_order_mapping: BTreeMap<i32, f64>,
    pub has_unresolved_conflicts: bool,
    pub diagnostics: Vec<RpeMigrationDiagnostic>,
}

impl RpeMigrationReport {
    fn push(
        &mut self,
        severity: DiagSeverity,
        category: impl Into<String>,
        pointer: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.diagnostics.push(RpeMigrationDiagnostic {
            severity,
            category: category.into(),
            pointer: pointer.into(),
            message: message.into(),
        });
    }
}

/// Output of migrating raw RPE JSON + `extra.json` into a compiled native `pzc/1` project.
pub struct RpeMigratedChart {
    pub project: PzcProject,
    pub compiled: CompiledProject,
    pub report: RpeMigrationReport,
    /// Generated package-root-relative files (`.wgsl` shaders, animated sprite-sheet PNGs).
    pub generated_assets: BTreeMap<String, Vec<u8>>,
    /// Map from `project.assets[id].path` (package-root-relative) to the original RPE path.
    pub source_asset_map: BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------
// Raw RPE & extra.json schema (direct parse, zero lossy IR reverse-engineering)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawRpeChart {
    #[serde(rename = "META", default)]
    meta: RawMeta,
    #[serde(rename = "BPMList", default)]
    bpm_list: Vec<RawBpmEntry>,
    #[serde(default)]
    judge_line_list: Vec<RawJudgeLine>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawMeta {
    #[serde(default)]
    name: String,
    #[serde(default)]
    composer: String,
    #[serde(default)]
    charter: String,
    #[serde(default)]
    illustration: String,
    #[serde(default)]
    song: String,
    #[serde(default)]
    level: String,
    #[serde(default)]
    offset: f64,
    #[serde(
        rename = "RPEVersion",
        default,
        deserialize_with = "de_opt_u32_lenient"
    )]
    rpe_version: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBpmEntry {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_bpm")]
    bpm: f64,
}

#[allow(dead_code)]
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawJudgeLine {
    #[serde(default = "default_one_f64")]
    bpmfactor: f64,
    #[serde(default = "default_neg_one")]
    father: isize,
    #[serde(default)]
    rotate_with_father: bool,
    #[serde(default)]
    z_order: i32,
    #[serde(default)]
    z_index: Option<f64>,
    #[serde(default)]
    is_cover: u8,
    #[serde(default = "default_anchor")]
    anchor: [f64; 2],
    #[serde(default, rename = "attachUI", alias = "attachUi")]
    attach_ui: Option<String>,
    #[serde(rename = "Texture", default = "default_line_texture")]
    texture: String,
    #[serde(default)]
    scale_on_notes: u8,
    #[serde(default)]
    appearance_on_attach: u8,
    #[serde(default)]
    integrate_speed_easings: Option<bool>,
    #[serde(default)]
    event_layers: Vec<Option<RawEventLayer>>,
    #[serde(default)]
    extended: Option<RawExtended>,
    #[serde(default)]
    notes: Option<Vec<RawNote>>,
    #[serde(default)]
    alpha_control: Option<Vec<RawControlItem>>,
    #[serde(default)]
    pos_control: Option<Vec<RawControlItem>>,
    #[serde(default)]
    size_control: Option<Vec<RawControlItem>>,
    #[serde(default)]
    skew_control: Option<Vec<RawControlItem>>,
    #[serde(default)]
    y_control: Option<Vec<RawControlItem>>,
}

#[derive(Clone, Deserialize)]
struct RawControlItem {
    #[serde(default)]
    x: f64,
    #[serde(default = "default_easing_type")]
    easing: i64,
    #[serde(default)]
    alpha: Option<f64>,
    #[serde(default)]
    pos: Option<f64>,
    #[serde(default)]
    size: Option<f64>,
    #[serde(default)]
    skew: Option<f64>,
    #[serde(default)]
    y: Option<f64>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawEventLayer {
    #[serde(default)]
    move_x_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    move_y_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    rotate_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    alpha_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    speed_events: Option<Vec<RawFloatEvent>>,
}

#[allow(dead_code)]
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawExtended {
    #[serde(default)]
    scale_x_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    scale_y_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    color_events: Option<Vec<RawColorEvent>>,
    #[serde(default)]
    text_events: Option<Vec<RawTextEvent>>,
    #[serde(default)]
    incline_events: Option<Vec<RawFloatEvent>>,
    #[serde(default)]
    paint_events: Option<Vec<Value>>,
    #[serde(default)]
    gif_events: Option<Vec<RawFloatEvent>>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawFloatEvent {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default)]
    start: f64,
    #[serde(default)]
    end: f64,
    #[serde(default = "default_easing_type")]
    easing_type: i64,
    #[serde(default)]
    easing_left: f64,
    #[serde(default = "default_one_f64")]
    easing_right: f64,
    #[serde(default)]
    bezier: u8,
    #[serde(default)]
    bezier_points: Option<Vec<f64>>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawColorEvent {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default = "default_rgb_white")]
    start: [f64; 3],
    #[serde(default = "default_rgb_white")]
    end: [f64; 3],
    #[serde(default = "default_easing_type")]
    easing_type: i64,
    #[serde(default)]
    easing_left: f64,
    #[serde(default = "default_one_f64")]
    easing_right: f64,
    #[serde(default)]
    bezier: u8,
    #[serde(default)]
    bezier_points: Option<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTextEvent {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default)]
    start: String,
    #[serde(default)]
    end: String,
    #[serde(default = "default_easing_type")]
    easing_type: i64,
    #[serde(default)]
    easing_left: f64,
    #[serde(default = "default_one_f64")]
    easing_right: f64,
    #[serde(default)]
    bezier: u8,
    #[serde(default)]
    bezier_points: Option<Vec<f64>>,
    #[serde(default)]
    font: Option<String>,
}

#[derive(Clone, Debug)]
struct TextEvent {
    start_sec: f64,
    end_sec: f64,
    start: String,
    end: String,
    easing: EasingSpec,
    font: Option<String>,
}

struct TextTrack {
    events: Vec<TextEvent>,
}

impl TextTrack {
    fn new(mut events: Vec<TextEvent>) -> Self {
        events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        Self { events }
    }

    fn eval_at(&self, t_sec: f64) -> Option<(String, Option<String>)> {
        if self.events.is_empty() {
            return None;
        }
        if t_sec < self.events[0].start_sec {
            return Some((String::new(), None));
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= t_sec)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if t_sec >= ev.end_sec || ev.end_sec <= ev.start_sec {
            return Some((strip_p_marker(&ev.end), ev.font.clone()));
        }
        let u = ((t_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
        let p = ev.easing.evaluate(u);
        Some((interpolate_rpe_text(&ev.start, &ev.end, p), ev.font.clone()))
    }
}

fn strip_p_marker(s: &str) -> String {
    s.replace("%P%", "")
}

fn interpolate_rpe_text(start: &str, end: &str, eased_p: f64) -> String {
    if let (Some((s_pre, s_post)), Some((e_pre, e_post))) =
        (start.split_once("%P%"), end.split_once("%P%"))
    {
        let s_num_str = format!("{s_pre}{s_post}");
        let e_num_str = format!("{e_pre}{e_post}");
        let s_val = s_num_str.trim().parse::<f64>().unwrap_or(0.0);
        let e_val = e_num_str.trim().parse::<f64>().unwrap_or(0.0);
        let val = s_val + (e_val - s_val) * eased_p;
        if s_num_str.contains('.') || e_num_str.contains('.') {
            return format!("{val:.3}");
        }
        return format!("{}", val.round() as i64);
    }
    let t = eased_p.clamp(0.0, 1.0);
    let s_clean = strip_p_marker(start);
    let e_clean = strip_p_marker(end);
    if s_clean.is_empty() {
        let total = e_clean.chars().count();
        let take_n = ((total as f64) * t).round() as usize;
        return e_clean.chars().take(take_n).collect();
    }
    if e_clean.is_empty() {
        let total = s_clean.chars().count();
        let take_n = ((total as f64) * (1.0 - t)).round() as usize;
        return s_clean.chars().take(take_n).collect();
    }
    if e_clean.starts_with(&s_clean) {
        let s_len = s_clean.chars().count();
        let e_len = e_clean.chars().count();
        let take_n = s_len + (((e_len - s_len) as f64) * t).floor() as usize;
        return e_clean.chars().take(take_n).collect();
    }
    if s_clean.starts_with(&e_clean) {
        let s_len = s_clean.chars().count();
        let e_len = e_clean.chars().count();
        let take_n = e_len + (((s_len - e_len) as f64) * (1.0 - t)).round() as usize;
        return s_clean.chars().take(take_n).collect();
    }
    if t >= 0.5 { e_clean } else { s_clean }
}

impl RawTextEvent {
    fn to_event(&self, timeline: &MusicalTimeline) -> TextEvent {
        let sb = triple_to_beat(self.start_time);
        let eb = triple_to_beat(self.end_time).max(sb);
        let font = self
            .font
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        TextEvent {
            start_sec: timeline.tempo_map().beat_to_time(sb).as_secs_f64(),
            end_sec: timeline.tempo_map().beat_to_time(eb).as_secs_f64(),
            start: self.start.clone(),
            end: self.end.clone(),
            easing: easing_spec_from_raw(
                self.easing_type,
                self.easing_left,
                self.easing_right,
                self.bezier,
                self.bezier_points.as_deref(),
            ),
            font,
        }
    }
}

enum ExtraBpmParse {
    Absent,
    Valid(Vec<TempoChange>),
    Invalid,
}

fn parse_extra_bpm_changes(val: Option<&Value>) -> ExtraBpmParse {
    let Some(val) = val.filter(|v| !v.is_null()) else {
        return ExtraBpmParse::Absent;
    };
    if let Some(single) = val.as_f64() {
        return if single.is_finite() && single > 0.0 {
            ExtraBpmParse::Valid(vec![TempoChange {
                start_beat: Beat::ZERO,
                bpm: single,
            }])
        } else {
            ExtraBpmParse::Invalid
        };
    }
    let Some(arr) = val.as_array() else {
        return ExtraBpmParse::Invalid;
    };
    if arr.is_empty() {
        return ExtraBpmParse::Absent;
    }
    let mut entries: Vec<(Beat, f64)> = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            return ExtraBpmParse::Invalid;
        };
        let Some(time) = obj
            .get("time")
            .or_else(|| obj.get("startTime"))
            .and_then(|v| {
                let a = v.as_array()?;
                if a.len() < 3 {
                    return None;
                }
                Some([a[0].as_i64()?, a[1].as_i64()?, a[2].as_i64()?])
            })
        else {
            return ExtraBpmParse::Invalid;
        };
        let Some(bpm) = obj.get("bpm").and_then(Value::as_f64) else {
            return ExtraBpmParse::Invalid;
        };
        if time[2] == 0 || !bpm.is_finite() || bpm <= 0.0 {
            return ExtraBpmParse::Invalid;
        }
        entries.push((triple_to_beat(time), bpm));
    }
    entries.sort_by_key(|a| a.0);
    let mut deduped: Vec<TempoChange> = Vec::with_capacity(entries.len());
    for (beat, bpm) in entries {
        if let Some(last) = deduped.last_mut()
            && last.start_beat == beat
        {
            last.bpm = bpm;
        } else {
            deduped.push(TempoChange {
                start_beat: beat,
                bpm,
            });
        }
    }
    ExtraBpmParse::Valid(deduped)
}

fn coalesce_tempo_changes(changes: &[TempoChange]) -> Vec<TempoChange> {
    let mut out: Vec<TempoChange> = Vec::with_capacity(changes.len());
    for &tc in changes {
        if let Some(last) = out.last()
            && (last.bpm - tc.bpm).abs() < 1e-4
        {
            continue;
        }
        out.push(tc);
    }
    out
}

fn tempo_changes_equivalent(a: &[TempoChange], b: &[TempoChange]) -> bool {
    let na = coalesce_tempo_changes(a);
    let nb = coalesce_tempo_changes(b);
    na.len() == nb.len()
        && na
            .iter()
            .zip(&nb)
            .all(|(x, y)| x.start_beat == y.start_beat && (x.bpm - y.bpm).abs() < 1e-4)
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawNote {
    #[serde(rename = "type", default = "default_note_type")]
    kind: u8,
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default)]
    position_x: f64,
    #[serde(default)]
    y_offset: f64,
    #[serde(default = "default_one_u8")]
    above: u8,
    #[serde(default = "default_alpha_255")]
    alpha: f64,
    #[serde(default)]
    is_fake: u8,
    #[serde(default = "default_one_f64")]
    size: f64,
    #[serde(default = "default_one_f64")]
    speed: f64,
    #[serde(default = "default_vis_time")]
    visible_time: f64,
    #[serde(default)]
    tint: Option<[f64; 3]>,
    #[serde(default)]
    tint_hit_effects: Option<[f64; 3]>,
    #[serde(default)]
    judge_size: Option<f64>,
    #[serde(default)]
    judge_area: Option<f64>,
    #[serde(default)]
    z_index: Option<f64>,
    #[serde(default)]
    z_index_hit_effects: Option<f64>,
    #[serde(default)]
    hitsound: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawExtra {
    #[serde(default)]
    bpm: Option<Value>,
    #[serde(default)]
    effects: Vec<RawExtraEffect>,
    #[serde(default)]
    videos: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawExtraEffect {
    #[serde(default = "default_triple")]
    start: [i64; 3],
    #[serde(default = "default_triple")]
    end: [i64; 3],
    #[serde(default)]
    shader: String,
    #[serde(default)]
    global: bool,
    #[serde(default)]
    target_range: Option<RawTargetRange>,
    #[serde(default)]
    vars: HashMap<String, Value>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTargetRange {
    #[serde(default)]
    min_z_index: Option<f64>,
    #[serde(default)]
    max_z_index: Option<f64>,
    #[serde(default)]
    exclusive: bool,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawExtraVideo {
    #[serde(default)]
    path: String,
    #[serde(default = "default_triple")]
    time: [i64; 3],
    #[serde(default)]
    scale: Option<String>,
    #[serde(default)]
    alpha: Option<Value>,
    #[serde(default)]
    dim: Option<Value>,
    #[serde(default)]
    z_index: Option<f64>,
    #[serde(default)]
    attach: Option<RawVideoAttach>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawVideoAttach {
    #[serde(default)]
    line: Option<isize>,
    #[serde(default)]
    position_x_factor: Option<f64>,
    #[serde(default)]
    position_y_factor: Option<f64>,
    #[serde(default)]
    rotation_factor: Option<f64>,
    #[serde(default)]
    alpha_factor: Option<f64>,
    #[serde(default)]
    tint_factor: Option<f64>,
    #[serde(default)]
    scale_x_mode: Option<i64>,
    #[serde(default)]
    scale_y_mode: Option<i64>,
}

fn default_triple() -> [i64; 3] {
    [0, 0, 1]
}
fn default_bpm() -> f64 {
    120.0
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_neg_one() -> isize {
    -1
}
fn default_anchor() -> [f64; 2] {
    [0.5, 0.5]
}
fn default_line_texture() -> String {
    "line.png".to_string()
}
fn default_easing_type() -> i64 {
    1
}
fn default_rgb_white() -> [f64; 3] {
    [255.0, 255.0, 255.0]
}
fn default_note_type() -> u8 {
    1
}
fn default_one_u8() -> u8 {
    1
}
fn default_alpha_255() -> f64 {
    255.0
}
fn default_vis_time() -> f64 {
    999_999.0
}

fn de_opt_u32_lenient<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(match val {
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_f64().map(|f| f.max(0.0) as u64))
            .map(|v| v as u32),
        Some(Value::String(s)) => s.trim().parse::<u32>().ok(),
        _ => None,
    })
}

fn triple_to_beat(t: [i64; 3]) -> Beat {
    let den = if t[2] <= 0 { 1 } else { t[2] };
    Beat::from_triple(t[0], t[1], den)
}

fn midpoint_beat(a: Beat, b: Beat) -> Beat {
    lerp_beat(a, b, 1, 2)
}

fn lerp_beat(a: Beat, b: Beat, step: usize, total: usize) -> Beat {
    if step == 0 {
        return a;
    }
    if step >= total {
        return b;
    }
    let a_den = a.den.max(1) as i128;
    let b_den = b.den.max(1) as i128;
    let t_den = total as i128;
    let s = step as i128;
    let num = (a.num as i128) * b_den * (t_den - s) + (b.num as i128) * a_den * s;
    let den = a_den * b_den * t_den;
    let g = gcd_i128(num.abs(), den);
    let r_num = num / g;
    let r_den = (den / g).clamp(1, i64::MAX as i128);
    let whole = r_num.div_euclid(r_den);
    let rem = r_num.rem_euclid(r_den);
    Beat::from_triple(whole as i64, rem as i64, r_den as i64)
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// Maps RPE easing type `1..=28` or cubic Bezier directly to a native `pzc/1` `Ease` preset.
pub fn rpe_easing_to_pzc_ease(spec: &EasingSpec) -> Ease {
    if spec.bezier {
        let [x1, y1, x2, y2] = spec.bezier_points;
        return Ease::CubicBezier([x1.clamp(0.0, 1.0), y1, x2.clamp(0.0, 1.0), y2]);
    }
    rpe_kind_to_pzc_ease(spec.kind)
}

fn rpe_kind_to_pzc_ease(kind: u8) -> Ease {
    match kind {
        0 | 1 => Ease::Linear,
        2 => Ease::EaseOutSine,
        3 => Ease::EaseInSine,
        4 => Ease::EaseOutQuad,
        5 => Ease::EaseInQuad,
        6 => Ease::EaseInOutSine,
        7 => Ease::EaseInOutQuad,
        8 => Ease::EaseOutCubic,
        9 => Ease::EaseInCubic,
        10 => Ease::EaseOutQuart,
        11 => Ease::EaseInQuart,
        12 => Ease::EaseInOutCubic,
        13 => Ease::EaseInOutQuart,
        14 => Ease::EaseOutQuint,
        15 => Ease::EaseInQuint,
        16 => Ease::EaseOutExpo,
        17 => Ease::EaseInExpo,
        18 => Ease::EaseOutCirc,
        19 => Ease::EaseInCirc,
        20 => Ease::EaseOutBack,
        21 => Ease::EaseInBack,
        22 => Ease::EaseInOutCirc,
        23 => Ease::EaseInOutBack,
        24 => Ease::EaseOutElastic,
        25 => Ease::EaseInElastic,
        26 => Ease::EaseOutBounce,
        27 => Ease::EaseInBounce,
        28 => Ease::EaseInOutBounce,
        29 => Ease::EaseInOutElastic,
        _ => Ease::Linear,
    }
}

fn build_line_timeline(raw_bpm: &[RawBpmEntry], bpm_factor: f64) -> MusicalTimeline {
    let factor = if bpm_factor.is_finite() && bpm_factor > 0.0 {
        bpm_factor
    } else {
        1.0
    };
    let mut entries: Vec<(Beat, f64)> = raw_bpm
        .iter()
        .filter(|b| b.bpm.is_finite() && b.bpm > 0.0)
        .map(|b| (triple_to_beat(b.start_time), b.bpm / factor))
        .collect();
    if entries.is_empty() {
        entries.push((Beat::ZERO, 120.0 / factor));
    }
    entries.sort_by_key(|a| a.0);

    let mut deduped: Vec<TempoChange> = Vec::with_capacity(entries.len());
    for (beat, bpm) in entries {
        if let Some(last) = deduped.last_mut()
            && last.start_beat == beat
        {
            last.bpm = bpm;
        } else {
            deduped.push(TempoChange {
                start_beat: beat,
                bpm,
            });
        }
    }
    if let Some(first) = deduped.first().copied()
        && first.start_beat > Beat::ZERO
    {
        deduped.insert(
            0,
            TempoChange {
                start_beat: Beat::ZERO,
                bpm: first.bpm,
            },
        );
    }
    let tm = TempoMap::new(&deduped, playless_core::MusicTime::ZERO)
        .unwrap_or_else(|_| TempoMap::constant(120.0).unwrap());
    MusicalTimeline::new(tm, MeterMap::default(), Vec::new())
}

fn build_global_tempo_points(raw_bpm: &[RawBpmEntry]) -> Vec<TempoPointSpec> {
    let mut entries: Vec<(Beat, f64)> = raw_bpm
        .iter()
        .filter(|b| b.bpm.is_finite() && b.bpm > 0.0)
        .map(|b| (triple_to_beat(b.start_time), b.bpm))
        .collect();
    if entries.is_empty() {
        return vec![TempoPointSpec {
            beat: Beat::ZERO,
            bpm: 120.0,
            to_next: None,
        }];
    }
    entries.sort_by_key(|a| a.0);
    let mut deduped: Vec<(Beat, f64)> = Vec::with_capacity(entries.len());
    for (beat, bpm) in entries {
        if let Some(last) = deduped.last_mut()
            && last.0 == beat
        {
            last.1 = bpm;
        } else {
            deduped.push((beat, bpm));
        }
    }
    if deduped[0].0 > Beat::ZERO {
        let first_bpm = deduped[0].1;
        deduped.insert(0, (Beat::ZERO, first_bpm));
    }
    deduped
        .into_iter()
        .map(|(beat, bpm)| TempoPointSpec {
            beat,
            bpm,
            to_next: None,
        })
        .collect()
}

/// Computes `zOrder -> 2 + r/n` deduplicated rank mapping.
pub fn compute_z_order_mapping(z_orders: &[i32]) -> BTreeMap<i32, f64> {
    let distinct: BTreeSet<i32> = z_orders.iter().copied().collect();
    let n = distinct.len().max(1) as f64;
    distinct
        .into_iter()
        .enumerate()
        .map(|(rank, z)| (z, 2.0 + (rank as f64) / n))
        .collect()
}

fn srgb255_to_linear(rgb: [f64; 3], a: f64) -> LinearColor {
    let to_lin = |c: f64| {
        let s = (c / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    LinearColor {
        r: to_lin(rgb[0]),
        g: to_lin(rgb[1]),
        b: to_lin(rgb[2]),
        a: a.clamp(0.0, 1.0),
    }
}

fn srgb_rgba_any_to_linear(c: [f64; 4]) -> LinearColor {
    let max_rgb = c[0].max(c[1]).max(c[2]);
    if max_rgb > 1.0 || c[3] > 1.0 {
        srgb255_to_linear([c[0], c[1], c[2]], (c[3] / 255.0).clamp(0.0, 1.0))
    } else {
        srgb255_to_linear([c[0] * 255.0, c[1] * 255.0, c[2] * 255.0], c[3])
    }
}

fn easing_spec_from_raw(
    easing_type: i64,
    easing_left: f64,
    easing_right: f64,
    bezier: u8,
    bezier_points: Option<&[f64]>,
) -> EasingSpec {
    let mut pts = [0.0, 0.0, 1.0, 1.0];
    if let Some(p) = bezier_points
        && p.len() >= 4
    {
        pts = [p[0], p[1], p[2], p[3]];
    }
    let has_bezier = bezier == 1 && bezier_points.is_some_and(|p| p.len() >= 4);
    let kind = u8::try_from(easing_type)
        .ok()
        .filter(|&k| (1..=29).contains(&k))
        .unwrap_or(1);
    EasingSpec {
        kind,
        left: easing_left,
        right: easing_right,
        bezier: has_bezier,
        bezier_points: pts,
    }
    .sanitized()
}

fn push_keyframe_f64(
    keys: &mut Vec<Keyframe<f64>>,
    at: KeyAt,
    val: f64,
    ease: Ease,
    er: Option<[f64; 2]>,
) {
    let prev_is_step = keys.len() >= 2 && keys[keys.len() - 2].ease == Some(Ease::Step);
    if let Some(last) = keys.last_mut()
        && (last.at.as_f64() - at.as_f64()).abs() <= 1e-11
    {
        if !prev_is_step && last.incoming.is_none() && (last.value - val).abs() > 1e-12 {
            last.incoming = Some(last.value);
        }
        if prev_is_step {
            last.incoming = None;
        }
        last.value = val;
        last.ease = Some(ease);
        last.ease_range = er;
    } else {
        keys.push(Keyframe {
            at,
            value: val,
            incoming: None,
            ease: Some(ease),
            ease_range: er,
        });
    }
}

fn push_keyframe_color(
    keys: &mut Vec<Keyframe<LinearColor>>,
    at: KeyAt,
    val: LinearColor,
    ease: Ease,
    er: Option<[f64; 2]>,
) {
    let close = |a: LinearColor, b: LinearColor| {
        (a.r - b.r).abs() <= 1e-9
            && (a.g - b.g).abs() <= 1e-9
            && (a.b - b.b).abs() <= 1e-9
            && (a.a - b.a).abs() <= 1e-9
    };
    let prev_is_step = keys.len() >= 2 && keys[keys.len() - 2].ease == Some(Ease::Step);
    if let Some(last) = keys.last_mut()
        && (last.at.as_f64() - at.as_f64()).abs() <= 1e-11
    {
        if !prev_is_step && last.incoming.is_none() && !close(last.value, val) {
            last.incoming = Some(last.value);
        }
        if prev_is_step {
            last.incoming = None;
        }
        last.value = val;
        last.ease = Some(ease);
        last.ease_range = er;
    } else {
        keys.push(Keyframe {
            at,
            value: val,
            incoming: None,
            ease: Some(ease),
            ease_range: er,
        });
    }
}

fn emit_eased_beat_subsegment_f64(
    keys: &mut Vec<Keyframe<f64>>,
    ka: Beat,
    kb: Beat,
    pa: f64,
    pb: f64,
    v0: f64,
    v1: f64,
    spec: EasingSpec,
    native_ease: Ease,
    depth: u8,
) {
    let ya = v0 + (v1 - v0) * spec.evaluate(pa);
    let yb = v0 + (v1 - v0) * spec.evaluate(pb);
    let (base_l, base_r) = if spec.bezier {
        (0.0, 1.0)
    } else {
        (spec.left, spec.right)
    };
    let sub_l = (base_l + (base_r - base_l) * pa).clamp(0.0, 1.0);
    let sub_r = (base_l + (base_r - base_l) * pb).clamp(sub_l, 1.0);

    if native_ease == Ease::Linear || (sub_r - sub_l) <= 1e-12 {
        push_keyframe_f64(keys, KeyAt::Beat(ka), ya, Ease::Linear, None);
        return;
    }

    let fa = eval_raw_ease(native_ease, sub_l);
    let fb = eval_raw_ease(native_ease, sub_r);
    if (fb - fa).abs() >= 1e-5 {
        let er = if sub_l > 1e-9 || sub_r < 1.0 - 1e-9 {
            Some([sub_l, sub_r])
        } else {
            None
        };
        push_keyframe_f64(keys, KeyAt::Beat(ka), ya, native_ease, er);
    } else if depth < 4 && kb > ka {
        let km = midpoint_beat(ka, kb);
        let pm = 0.5 * (pa + pb);
        emit_eased_beat_subsegment_f64(keys, ka, km, pa, pm, v0, v1, spec, native_ease, depth + 1);
        emit_eased_beat_subsegment_f64(keys, km, kb, pm, pb, v0, v1, spec, native_ease, depth + 1);
    } else {
        push_keyframe_f64(keys, KeyAt::Beat(ka), ya, Ease::Linear, None);
        let _ = yb;
    }
}

/// Converts RPE float events into a `pzc/1` `Source<f64>`:
/// - When `use_beat` (`bpmfactor == 1` and global tempo map), emits `over: TrackOver::Beat` with
///   native `easings.net` presets, splitting cross-BPM events exactly via `easeRange` sub-intervals.
/// - When `!use_beat` (`bpmfactor != 1` or independent `extra.bpm`), emits `over: TrackOver::Second`
///   with native `easings.net` presets and `easeRange` (no piecewise approximation).
#[allow(clippy::too_many_arguments)]
fn convert_float_track_to_source(
    events: &[RawFloatEvent],
    line_timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
    value_scale: f64,
    value_offset: f64,
    default_value: f64,
    integrate_easings: bool,
) -> Option<Source<f64>> {
    if events.is_empty() {
        return None;
    }
    struct NormEv {
        sb: Beat,
        eb: Beat,
        t0: f64,
        t1: f64,
        v0: f64,
        v1: f64,
        spec: EasingSpec,
        idx: usize,
    }
    let mut sorted: Vec<NormEv> = Vec::with_capacity(events.len());
    for (idx, ev) in events.iter().enumerate() {
        let sb = triple_to_beat(ev.start_time);
        let eb_raw = triple_to_beat(ev.end_time);
        let eb = if eb_raw < sb { sb } else { eb_raw };
        let t0 = line_timeline.tempo_map().beat_to_time(sb).as_secs_f64() + origin_sec;
        let t1 = line_timeline.tempo_map().beat_to_time(eb).as_secs_f64() + origin_sec;
        let mut spec = easing_spec_from_raw(
            ev.easing_type,
            ev.easing_left,
            ev.easing_right,
            ev.bezier,
            ev.bezier_points.as_deref(),
        );
        if !integrate_easings {
            spec = EasingSpec::default();
        }
        sorted.push(NormEv {
            sb,
            eb,
            t0,
            t1,
            v0: ev.start * value_scale + value_offset,
            v1: ev.end * value_scale + value_offset,
            spec,
            idx,
        });
    }
    sorted.sort_by(|a, b| a.sb.cmp(&b.sb).then_with(|| a.idx.cmp(&b.idx)));

    let mut keys: Vec<Keyframe<f64>> = Vec::with_capacity(sorted.len() * 2);

    if use_beat {
        for i in 0..sorted.len() {
            let ev = &sorted[i];
            let next_sb = sorted.get(i + 1).map(|n| n.sb);
            if next_sb.is_some_and(|nb| nb <= ev.sb) {
                continue;
            }
            let effective_eb = match next_sb {
                Some(nb) if nb < ev.eb => nb,
                _ => ev.eb,
            };
            let full_dur = ev.t1 - ev.t0;
            if effective_eb <= ev.sb || full_dur <= 1e-12 || (ev.v1 - ev.v0).abs() <= 1e-12 {
                push_keyframe_f64(&mut keys, KeyAt::Beat(ev.sb), ev.v0, Ease::Step, None);
                if effective_eb > ev.sb {
                    push_keyframe_f64(&mut keys, KeyAt::Beat(effective_eb), ev.v1, Ease::Step, None);
                } else if (ev.v1 - ev.v0).abs() > 1e-12 {
                    push_keyframe_f64(&mut keys, KeyAt::Beat(ev.sb), ev.v1, Ease::Step, None);
                }
                continue;
            }

            let native_ease = rpe_easing_to_pzc_ease(&ev.spec);
            let mut knots: Vec<Beat> = Vec::new();
            knots.push(ev.sb);
            for &k in bpm_knots {
                if k > ev.sb && k < effective_eb {
                    knots.push(k);
                }
            }
            knots.push(effective_eb);

            for w in knots.windows(2) {
                let (ka, kb) = (w[0], w[1]);
                let ta = line_timeline.tempo_map().beat_to_time(ka).as_secs_f64() + origin_sec;
                let tb = line_timeline.tempo_map().beat_to_time(kb).as_secs_f64() + origin_sec;
                let pa = ((ta - ev.t0) / full_dur).clamp(0.0, 1.0);
                let pb = ((tb - ev.t0) / full_dur).clamp(pa, 1.0);
                emit_eased_beat_subsegment_f64(
                    &mut keys,
                    ka,
                    kb,
                    pa,
                    pb,
                    ev.v0,
                    ev.v1,
                    ev.spec,
                    native_ease,
                    0,
                );
            }
            let end_t = line_timeline
                .tempo_map()
                .beat_to_time(effective_eb)
                .as_secs_f64()
                + origin_sec;
            let p_end = ((end_t - ev.t0) / full_dur).clamp(0.0, 1.0);
            let v_end = ev.v0 + (ev.v1 - ev.v0) * ev.spec.evaluate(p_end);
            push_keyframe_f64(&mut keys, KeyAt::Beat(effective_eb), v_end, Ease::Step, None);
        }
        if keys.is_empty() {
            return Some(Source::Const(default_value));
        }
        if keys.len() == 1 && (keys[0].value - default_value).abs() <= 1e-12 {
            return Some(Source::Const(default_value));
        }
        if keys
            .iter()
            .all(|k| k.incoming.is_none() && (k.value - keys[0].value).abs() <= 1e-12)
        {
            return Some(Source::Const(keys[0].value));
        }
        return Some(Source::Track(Track {
            over: TrackOver::Beat,
            keys,
        }));
    }

    // Second-domain fallback (bpmfactor != 1 or independent extra.bpm), still using native easings!
    for i in 0..sorted.len() {
        let ev = &sorted[i];
        let next_t0 = sorted.get(i + 1).map(|n| n.t0);
        if next_t0.is_some_and(|nt| nt <= ev.t0 + 1e-11) {
            continue;
        }
        let eff_t1 = match next_t0 {
            Some(nt) if nt < ev.t1 - 1e-11 => nt,
            _ => ev.t1,
        };
        let full_dur = ev.t1 - ev.t0;
        let eff_dur = eff_t1 - ev.t0;
        if eff_dur <= 1e-9 || full_dur <= 1e-9 || (ev.v1 - ev.v0).abs() <= 1e-12 {
            push_keyframe_f64(&mut keys, KeyAt::Number(ev.t0), ev.v0, Ease::Step, None);
            if eff_dur > 1e-9 {
                push_keyframe_f64(&mut keys, KeyAt::Number(eff_t1), ev.v1, Ease::Step, None);
            } else if (ev.v1 - ev.v0).abs() > 1e-12 {
                push_keyframe_f64(&mut keys, KeyAt::Number(ev.t0), ev.v1, Ease::Step, None);
            }
            continue;
        }

        let native_ease = rpe_easing_to_pzc_ease(&ev.spec);
        let p_end = (eff_dur / full_dur).clamp(0.0, 1.0);
        let (base_l, base_r) = if ev.spec.bezier {
            (0.0, 1.0)
        } else {
            (ev.spec.left, ev.spec.right)
        };
        let sub_l = base_l;
        let sub_r = (base_l + (base_r - base_l) * p_end).clamp(sub_l, 1.0);
        let er = if native_ease != Ease::Linear && (sub_l > 1e-9 || sub_r < 1.0 - 1e-9) {
            Some([sub_l, sub_r])
        } else {
            None
        };
        let v_end = ev.v0 + (ev.v1 - ev.v0) * ev.spec.evaluate(p_end);
        push_keyframe_f64(&mut keys, KeyAt::Number(ev.t0), ev.v0, native_ease, er);
        push_keyframe_f64(&mut keys, KeyAt::Number(eff_t1), v_end, Ease::Step, None);
    }

    if keys.is_empty() {
        return Some(Source::Const(default_value));
    }
    if keys
        .iter()
        .all(|k| k.incoming.is_none() && (k.value - keys[0].value).abs() <= 1e-12)
    {
        return Some(Source::Const(keys[0].value));
    }
    Some(Source::Track(Track {
        over: TrackOver::Second,
        keys,
    }))
}

fn lerp_srgb255_to_linear(s0: [f64; 3], s1: [f64; 3], p: f64) -> LinearColor {
    srgb255_to_linear(
        [
            s0[0] + (s1[0] - s0[0]) * p,
            s0[1] + (s1[1] - s0[1]) * p,
            s0[2] + (s1[2] - s0[2]) * p,
        ],
        1.0,
    )
}

fn convert_color_events(
    events: &[RawColorEvent],
    line_timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
) -> Option<PColor> {
    if events.is_empty() {
        return None;
    }
    struct NormCol {
        sb: Beat,
        eb: Beat,
        t0: f64,
        t1: f64,
        srgb0: [f64; 3],
        srgb1: [f64; 3],
        c0: LinearColor,
        c1: LinearColor,
        spec: EasingSpec,
        idx: usize,
    }
    let mut sorted: Vec<NormCol> = Vec::with_capacity(events.len());
    for (idx, ev) in events.iter().enumerate() {
        let sb = triple_to_beat(ev.start_time);
        let eb_raw = triple_to_beat(ev.end_time);
        let eb = if eb_raw < sb { sb } else { eb_raw };
        let t0 = line_timeline.tempo_map().beat_to_time(sb).as_secs_f64() + origin_sec;
        let t1 = line_timeline.tempo_map().beat_to_time(eb).as_secs_f64() + origin_sec;
        let spec = easing_spec_from_raw(
            ev.easing_type,
            ev.easing_left,
            ev.easing_right,
            ev.bezier,
            ev.bezier_points.as_deref(),
        );
        sorted.push(NormCol {
            sb,
            eb,
            t0,
            t1,
            srgb0: ev.start,
            srgb1: ev.end,
            c0: srgb255_to_linear(ev.start, 1.0),
            c1: srgb255_to_linear(ev.end, 1.0),
            spec,
            idx,
        });
    }
    sorted.sort_by(|a, b| a.sb.cmp(&b.sb).then_with(|| a.idx.cmp(&b.idx)));

    // RPE colorEvents interpolate in sRGB while pzc/1 ColorTrack interpolates in linear light.
    // Sample non-constant transitions into 8 piecewise-linear segments so linear interpolation
    // reproduces RPE sRGB curves within < 0.6/255 without adding RPE-specific color modes to pzc/1.
    const SRGB_COLOR_SUBSTEPS: usize = 8;

    let mut keys: Vec<Keyframe<LinearColor>> = Vec::with_capacity(sorted.len() * 2);
    if use_beat {
        for i in 0..sorted.len() {
            let ev = &sorted[i];
            let next_sb = sorted.get(i + 1).map(|n| n.sb);
            if next_sb.is_some_and(|nb| nb <= ev.sb) {
                continue;
            }
            let effective_eb = match next_sb {
                Some(nb) if nb < ev.eb => nb,
                _ => ev.eb,
            };
            let full_dur = ev.t1 - ev.t0;
            let is_const = (ev.srgb0[0] - ev.srgb1[0]).abs() <= 1e-6
                && (ev.srgb0[1] - ev.srgb1[1]).abs() <= 1e-6
                && (ev.srgb0[2] - ev.srgb1[2]).abs() <= 1e-6;
            if is_const || effective_eb <= ev.sb || full_dur <= 1e-12 {
                push_keyframe_color(&mut keys, KeyAt::Beat(ev.sb), ev.c0, Ease::Step, None);
                if effective_eb > ev.sb && !is_const {
                    push_keyframe_color(&mut keys, KeyAt::Beat(effective_eb), ev.c1, Ease::Step, None);
                }
                continue;
            }
            let mut knots = vec![ev.sb];
            for &k in bpm_knots {
                if k > ev.sb && k < effective_eb {
                    knots.push(k);
                }
            }
            knots.push(effective_eb);
            for w in knots.windows(2) {
                let (ka, kb) = (w[0], w[1]);
                let ta = line_timeline.tempo_map().beat_to_time(ka).as_secs_f64() + origin_sec;
                let tb = line_timeline.tempo_map().beat_to_time(kb).as_secs_f64() + origin_sec;
                let pa = ((ta - ev.t0) / full_dur).clamp(0.0, 1.0);
                let pb = ((tb - ev.t0) / full_dur).clamp(pa, 1.0);
                for s in 0..SRGB_COLOR_SUBSTEPS {
                    let f = s as f64 / SRGB_COLOR_SUBSTEPS as f64;
                    let key_at = KeyAt::Beat(lerp_beat(ka, kb, s, SRGB_COLOR_SUBSTEPS));
                    let p = pa + (pb - pa) * f;
                    let col = lerp_srgb255_to_linear(ev.srgb0, ev.srgb1, ev.spec.evaluate(p));
                    push_keyframe_color(&mut keys, key_at, col, Ease::Linear, None);
                }
            }
            let end_t = line_timeline
                .tempo_map()
                .beat_to_time(effective_eb)
                .as_secs_f64()
                + origin_sec;
            let p_end = ((end_t - ev.t0) / full_dur).clamp(0.0, 1.0);
            let c_end = lerp_srgb255_to_linear(ev.srgb0, ev.srgb1, ev.spec.evaluate(p_end));
            push_keyframe_color(&mut keys, KeyAt::Beat(effective_eb), c_end, Ease::Step, None);
        }
        return Some(PColor::Source(Source::Track(Track {
            over: TrackOver::Beat,
            keys,
        })));
    }

    for i in 0..sorted.len() {
        let ev = &sorted[i];
        let next_t0 = sorted.get(i + 1).map(|n| n.t0);
        if next_t0.is_some_and(|nt| nt <= ev.t0 + 1e-11) {
            continue;
        }
        let eff_t1 = match next_t0 {
            Some(nt) if nt < ev.t1 - 1e-11 => nt,
            _ => ev.t1,
        };
        let full_dur = ev.t1 - ev.t0;
        let eff_dur = eff_t1 - ev.t0;
        let is_const = (ev.srgb0[0] - ev.srgb1[0]).abs() <= 1e-6
            && (ev.srgb0[1] - ev.srgb1[1]).abs() <= 1e-6
            && (ev.srgb0[2] - ev.srgb1[2]).abs() <= 1e-6;
        if is_const || eff_dur <= 1e-9 || full_dur <= 1e-9 {
            push_keyframe_color(&mut keys, KeyAt::Number(ev.t0), ev.c0, Ease::Step, None);
            if eff_dur > 1e-9 && !is_const {
                push_keyframe_color(&mut keys, KeyAt::Number(eff_t1), ev.c1, Ease::Step, None);
            }
            continue;
        }
        let p_end = (eff_dur / full_dur).clamp(0.0, 1.0);
        for s in 0..SRGB_COLOR_SUBSTEPS {
            let f = s as f64 / SRGB_COLOR_SUBSTEPS as f64;
            let t = ev.t0 + eff_dur * f;
            let p = p_end * f;
            let col = lerp_srgb255_to_linear(ev.srgb0, ev.srgb1, ev.spec.evaluate(p));
            push_keyframe_color(&mut keys, KeyAt::Number(t), col, Ease::Linear, None);
        }
        let c_end = lerp_srgb255_to_linear(ev.srgb0, ev.srgb1, ev.spec.evaluate(p_end));
        push_keyframe_color(&mut keys, KeyAt::Number(eff_t1), c_end, Ease::Step, None);
    }
    Some(PColor::Source(Source::Track(Track {
        over: TrackOver::Second,
        keys,
    })))
}

fn combine_number_layers(layer_sources: Vec<Source<f64>>, default_value: f64) -> Option<PNumber> {
    if layer_sources.is_empty() {
        return None;
    }
    let mut iter = layer_sources.into_iter();
    let base = iter.next().unwrap();
    let rest: Vec<Source<f64>> = iter.collect();
    if rest.is_empty() {
        if let Source::Const(v) = base
            && (v - default_value).abs() <= 1e-12
        {
            return None;
        }
        return Some(PNumber::Source(base));
    }
    let layers = rest
        .into_iter()
        .enumerate()
        .map(|(i, value)| NumberLayer {
            id: format!("layer_{}", i + 1),
            op: LayerOp::Add,
            weight: None,
            value,
        })
        .collect();
    Some(PNumber::Layered { base, layers })
}

/// Converts single-layer RPE `speedEvents` into a `pzc/1` `ScrollSpec` (`duPerSecond`).
/// Multi-speed-layer charts are already warned/invalid in RPE, so we warn and use the first
/// non-empty speed layer.
#[allow(clippy::too_many_arguments)]
fn convert_speed_layers_to_scroll(
    raw_layers: &[Option<RawEventLayer>],
    line_timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
    integrate_easings: bool,
    line_ptr: &str,
    report: &mut RpeMigrationReport,
) -> (ScrollSpec, bool) {
    let mut non_empty: Vec<&[RawFloatEvent]> = Vec::new();
    for layer in raw_layers.iter().flatten() {
        if let Some(spds) = layer.speed_events.as_deref()
            && !spds.is_empty()
        {
            non_empty.push(spds);
        }
    }
    if non_empty.len() > 1 {
        report.push(
            DiagSeverity::Warning,
            "multi-speed-layer",
            format!("{line_ptr}/eventLayers"),
            format!(
                "judge line has {} speed layers (unsupported/warned in RPE); using the first non-empty speed layer",
                non_empty.len()
            ),
        );
    }
    let Some(first_layer) = non_empty.first().copied() else {
        return (
            ScrollSpec {
                unit: ScrollUnit::DuPerSecond,
                speed: PNumber::Source(Source::Const(10.0 * RPE_SPEED_DU_PER_SEC)),
            },
            false,
        );
    };
    let has_negative_speed = first_layer.iter().any(|e| e.start < 0.0 || e.end < 0.0);
    let src = convert_float_track_to_source(
        first_layer,
        line_timeline,
        bpm_knots,
        use_beat,
        origin_sec,
        RPE_SPEED_DU_PER_SEC,
        0.0,
        10.0 * RPE_SPEED_DU_PER_SEC,
        integrate_easings,
    )
    .unwrap_or(Source::Const(10.0 * RPE_SPEED_DU_PER_SEC));
    (
        ScrollSpec {
            unit: ScrollUnit::DuPerSecond,
            speed: PNumber::Source(src),
        },
        has_negative_speed,
    )
}

/// Converts RPE text events into `pzc/1` content + optional nullable font asset source.
fn convert_text_events(
    raw: &[RawTextEvent],
    timeline: &MusicalTimeline,
    origin: f64,
    line_ptr: &str,
    assets: &mut BTreeMap<String, AssetSpec>,
    source_asset_map: &mut BTreeMap<String, String>,
    registered_fonts: &mut HashMap<String, String>,
    report: &mut RpeMigrationReport,
) -> Result<(Source<String>, Option<PNullableAsset>), ModeError> {
    let track = TextTrack::new(raw.iter().map(|event| event.to_event(timeline)).collect());
    let ptr = format!("{line_ptr}/extended/textEvents");

    // Register any custom font references and build a discrete nullable font track so events
    // without a custom font cleanly revert to `null` (host/pack default font).
    let has_custom_font = track.events.iter().any(|ev| ev.font.is_some());
    let font_source = if has_custom_font {
        let mut font_keys: Vec<Keyframe<Option<String>>> = Vec::new();
        for ev in &track.events {
            let opt_id = ev.font.as_ref().map(|f_name| {
                registered_fonts
                    .entry(f_name.clone())
                    .or_insert_with(|| {
                        let id = sanitize_id("font_", f_name);
                        let rel = normalize_subdir_asset_path("assets/fonts", f_name, "font.ttf");
                        source_asset_map.insert(rel.clone(), f_name.clone());
                        assets.insert(
                            id.clone(),
                            AssetSpec {
                                kind: AssetKind::Font,
                                path: rel,
                                inputs: BTreeMap::new(),
                            },
                        );
                        id
                    })
                    .clone()
            });
            let at_sec = ev.start_sec + origin;
            if let Some(last) = font_keys.last_mut()
                && (last.at.as_f64() - at_sec).abs() <= 1e-11
            {
                last.value = opt_id;
            } else if font_keys.last().is_none_or(|k| k.value != opt_id) {
                font_keys.push(Keyframe {
                    at: KeyAt::Number(at_sec),
                    value: opt_id,
                    incoming: None,
                    ease: Some(Ease::Step),
                    ease_range: None,
                });
            }
        }
        // Collapse trailing duplicates after same-timestamp overwrites.
        let mut dedup_fonts: Vec<Keyframe<Option<String>>> = Vec::with_capacity(font_keys.len());
        for k in font_keys {
            if dedup_fonts.last().is_none_or(|prev| prev.value != k.value) {
                dedup_fonts.push(k);
            }
        }
        match dedup_fonts.len() {
            0 => None,
            1 => dedup_fonts[0]
                .value
                .clone()
                .map(|id| Source::Const(Some(id))),
            _ => Some(Source::Track(Track {
                over: TrackOver::Second,
                keys: dedup_fonts,
            })),
        }
    } else {
        None
    };

    let mut keys: Vec<Keyframe<String>> = Vec::new();
    let mut sampled = false;
    let mut remaining_samples = 100_000usize;
    let mut remaining_bytes = 16 * 1024 * 1024usize;
    let mut remaining_work = 64 * 1024 * 1024usize;
    let mut push = |sec: f64, text: String| -> Result<(), ModeError> {
        if keys.last().is_some_and(|k| k.value == text) {
            return Ok(());
        }
        remaining_bytes = remaining_bytes
            .checked_sub(text.len())
            .ok_or_else(|| ModeError(format!("{ptr}: text track exceeds migration byte budget")))?;
        keys.push(Keyframe {
            at: KeyAt::Number(sec + origin),
            value: text,
            incoming: None,
            ease: None,
            ease_range: None,
        });
        Ok(())
    };
    if let Some(first) = track.events.first() {
        push(first.start_sec - 1.0, String::new())?;
    }
    for (i, event) in track.events.iter().enumerate() {
        let start = event.start_sec;
        let next = track
            .events
            .get(i + 1)
            .map_or(f64::INFINITY, |e| e.start_sec);
        if next <= start {
            continue;
        }
        let end = event.end_sec.min(next);
        let steps = if end > start && event.start != event.end {
            sampled = true;
            ((end - start) * 120.0).ceil().max(1.0) as usize
        } else {
            1
        };
        remaining_samples = remaining_samples.checked_sub(steps).ok_or_else(|| {
            ModeError(format!("{ptr}: text track exceeds migration sample budget"))
        })?;
        remaining_work = remaining_work
            .checked_sub(steps.saturating_mul(event.start.len() + event.end.len()))
            .ok_or_else(|| {
                ModeError(format!(
                    "{ptr}: text interpolation exceeds migration work budget"
                ))
            })?;
        for j in 0..steps {
            let t = start + (end - start) * (j as f64 / steps as f64);
            push(t, track.eval_at(t).unwrap().0)?;
        }
        if end > start && end < next {
            push(end, track.eval_at(end).unwrap().0)?;
        }
    }
    if sampled {
        report.push(
            DiagSeverity::Warning,
            "text-sampled",
            &ptr,
            "interpolated text was sampled at intervals of at most 1/120 s; intermediate changes can differ",
        );
    }
    let content = match keys.len() {
        0 => Source::Const(String::new()),
        1 => Source::Const(keys.pop().unwrap().value),
        _ => Source::Track(Track {
            over: TrackOver::Second,
            keys,
        }),
    };
    Ok((content, font_source))
}

/// Converts an RPE distance control point array (`alphaControl`, `posControl`, `sizeControl`,
/// `skewControl`, `yControl`) into a symmetric `Track { over: Distance }` (supporting both
/// `above == 1` positive distances and `above == 2` negative distances).
fn build_distance_control_track(
    items: &[RawControlItem],
    extract: impl Fn(&RawControlItem) -> Option<f64>,
    transform: impl Fn(f64) -> f64,
    default_raw: f64,
    mirror_negative: bool,
) -> Option<Source<f64>> {
    let mut pts: Vec<(f64, f64, u8)> = items
        .iter()
        .filter_map(|it| {
            let v = extract(it)?;
            if !it.x.is_finite() || !v.is_finite() {
                return None;
            }
            let e_u8 = u8::try_from(it.easing)
                .ok()
                .filter(|&k| (1..=29).contains(&k))
                .unwrap_or(1);
            Some((it.x.max(0.0), v, e_u8))
        })
        .collect();
    if pts.is_empty() || pts.iter().all(|p| (p.1 - default_raw).abs() <= 1e-9) {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut dedup: Vec<(f64, f64, u8)> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(last) = dedup.last_mut()
            && (last.0 - p.0).abs() <= 1e-9
        {
            *last = p;
        } else {
            dedup.push(p);
        }
    }

    // RPE stores the governing easing for segment [i, i+1] on node `i + 1`; shift onto node `i`.
    for i in 0..dedup.len().saturating_sub(1) {
        dedup[i].2 = dedup[i + 1].2;
    }
    if let Some(last) = dedup.last_mut() {
        last.2 = 1;
    }

    let mut keys: Vec<Keyframe<f64>> = Vec::with_capacity(dedup.len() * 2);
    if mirror_negative {
        for i in (0..dedup.len()).rev() {
            let (x, v, _) = dedup[i];
            if x <= 1e-9 {
                continue;
            }
            let ease = if i > 0 {
                rpe_kind_to_pzc_ease(dedup[i - 1].2)
            } else {
                Ease::Linear
            };
            keys.push(Keyframe {
                at: KeyAt::Number(-x),
                value: transform(v),
                incoming: None,
                ease: Some(ease),
                ease_range: None,
            });
        }
    }
    for (idx, &(x, v, easing)) in dedup.iter().enumerate() {
        let ease = if idx + 1 < dedup.len() {
            rpe_kind_to_pzc_ease(easing)
        } else {
            Ease::Step
        };
        keys.push(Keyframe {
            at: KeyAt::Number(x),
            value: transform(v),
            incoming: None,
            ease: Some(ease),
            ease_range: None,
        });
    }
    if keys.is_empty() {
        return None;
    }
    if keys.len() == 1 {
        return Some(Source::Const(keys[0].value));
    }
    Some(Source::Track(Track {
        over: TrackOver::Distance,
        keys,
    }))
}

fn sanitize_id(prefix: &str, name: &str) -> String {
    let mut out = String::from(prefix);
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.len() > 48 {
        out.truncate(48);
    }
    out
}

fn normalize_subdir_asset_path(subdir: &str, raw_path: &str, fallback_name: &str) -> String {
    let cleaned = raw_path.trim().replace('\\', "/");
    let cleaned = cleaned.trim_start_matches('/');
    let rel = if cleaned.is_empty() || !crate::pzc::ast::is_valid_asset_path(cleaned) {
        fallback_name
    } else {
        cleaned
    };
    if rel.starts_with("assets/") {
        rel.to_string()
    } else {
        format!("{subdir}/{rel}")
    }
}

fn scale_pnumber_by_rpe_x(p: PNumber) -> PNumber {
    let mul_layer = NumberLayer {
        id: "rpe_x".to_string(),
        op: LayerOp::Multiply,
        weight: None,
        value: Source::Expr("vars.rpe_x_scale".to_string()),
    };
    match p {
        PNumber::Source(base) => PNumber::Layered {
            base,
            layers: vec![mul_layer],
        },
        PNumber::Layered { base, mut layers } => {
            layers.push(mul_layer);
            PNumber::Layered { base, layers }
        }
    }
}

fn map_attach_ui(raw: &str) -> Option<HudSlot> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pause" => Some(HudSlot::Pause),
        "combonumber" => Some(HudSlot::ComboNumber),
        "combo" => Some(HudSlot::Combo),
        "score" => Some(HudSlot::Score),
        "bar" => Some(HudSlot::Bar),
        "name" => Some(HudSlot::Name),
        "level" => Some(HudSlot::Level),
        _ => None,
    }
}

struct PhiraBuiltinShaderDef {
    slug: &'static str,
    wgsl: &'static str,
}

fn lookup_phira_builtin_shader(name: &str) -> Option<PhiraBuiltinShaderDef> {
    if name.starts_with('/') {
        return None;
    }
    Some(match name.trim() {
        "vignette" => PhiraBuiltinShaderDef {
            slug: "vignette",
            wgsl: VIGNETTE_WGSL,
        },
        "chromatic" => PhiraBuiltinShaderDef {
            slug: "chromatic",
            wgsl: CHROMATIC_WGSL,
        },
        "grayscale" => PhiraBuiltinShaderDef {
            slug: "grayscale",
            wgsl: GRAYSCALE_WGSL,
        },
        "fisheye" => PhiraBuiltinShaderDef {
            slug: "fisheye",
            wgsl: FISHEYE_WGSL,
        },
        "glitch" => PhiraBuiltinShaderDef {
            slug: "glitch",
            wgsl: GLITCH_WGSL,
        },
        "noise" => PhiraBuiltinShaderDef {
            slug: "noise",
            wgsl: NOISE_WGSL,
        },
        "pixel" => PhiraBuiltinShaderDef {
            slug: "pixel",
            wgsl: PIXEL_WGSL,
        },
        "radialBlur" => PhiraBuiltinShaderDef {
            slug: "radial_blur",
            wgsl: RADIAL_BLUR_WGSL,
        },
        "circleBlur" => PhiraBuiltinShaderDef {
            slug: "circle_blur",
            wgsl: CIRCLE_BLUR_WGSL,
        },
        "shockwave" => PhiraBuiltinShaderDef {
            slug: "shockwave",
            wgsl: SHOCKWAVE_WGSL,
        },
        _ => return None,
    })
}

fn phira_builtin_shader_inputs(slug: &str) -> BTreeMap<String, ShaderInputSpec> {
    let mut m = BTreeMap::new();
    let num = |slot: u32, def: f64| ShaderInputSpec {
        slot,
        default: ShaderDefault::Number(def),
    };
    match slug {
        "vignette" => {
            m.insert("strength".into(), num(0, 0.5));
            m.insert("radius".into(), num(1, 15.0));
            m.insert("extend".into(), num(2, 0.25));
            m.insert(
                "color".into(),
                ShaderInputSpec {
                    slot: 4,
                    default: ShaderDefault::Color(LinearColor {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                },
            );
        }
        "chromatic" => {
            m.insert("shift".into(), num(0, 0.0));
            m.insert("power".into(), num(1, 0.01));
            m.insert("sampleCount".into(), num(2, 3.0));
        }
        "grayscale" => {
            m.insert("factor".into(), num(0, 1.0));
        }
        "fisheye" => {
            m.insert("power".into(), num(0, -0.1));
        }
        "glitch" => {
            m.insert("power".into(), num(0, 0.03));
            m.insert("rate".into(), num(1, 0.6));
            m.insert("speed".into(), num(2, 5.0));
            m.insert("blockCount".into(), num(3, 30.5));
            m.insert("colorRate".into(), num(4, 0.01));
        }
        "noise" => {
            m.insert("seed".into(), num(0, 81.0));
            m.insert("power".into(), num(1, 0.03));
        }
        "pixel" => {
            m.insert("size".into(), num(0, 10.0));
        }
        "radial_blur" => {
            m.insert("centerX".into(), num(0, 0.5));
            m.insert("centerY".into(), num(1, 0.5));
            m.insert("power".into(), num(2, 0.01));
            m.insert("sampleCount".into(), num(3, 6.0));
        }
        "circle_blur" => {
            m.insert("size".into(), num(0, 10.0));
        }
        "shockwave" => {
            m.insert("progress".into(), num(0, 0.2));
            m.insert("centerX".into(), num(1, 0.5));
            m.insert("centerY".into(), num(2, 0.5));
            m.insert("width".into(), num(3, 0.1));
            m.insert("distortion".into(), num(4, 0.8));
            m.insert("expand".into(), num(5, 10.0));
        }
        _ => {}
    }
    m
}

fn custom_shader_inputs(compiled: &CompiledCustomShader) -> BTreeMap<String, ShaderInputSpec> {
    let mut m = BTreeMap::new();
    for b in &compiled.layout.bindings {
        let default = match b.kind {
            UniformKind::Float => ShaderDefault::Number(b.default[0] as f64),
            UniformKind::Int => ShaderDefault::Int(b.default[0].round() as i64),
            UniformKind::Vec2 => ShaderDefault::Vec2([b.default[0] as f64, b.default[1] as f64]),
            UniformKind::Vec3 => ShaderDefault::Vec3([
                b.default[0] as f64,
                b.default[1] as f64,
                b.default[2] as f64,
            ]),
            UniformKind::Vec4 => ShaderDefault::Vec4([
                b.default[0] as f64,
                b.default[1] as f64,
                b.default[2] as f64,
                b.default[3] as f64,
            ]),
        };
        m.insert(
            b.name.clone(),
            ShaderInputSpec {
                slot: b.slot as u32,
                default,
            },
        );
    }
    m
}

fn lookup_source_file<'a>(
    files: &'a BTreeMap<String, Vec<u8>>,
    raw_name: &str,
) -> Option<&'a [u8]> {
    let norm = raw_name.trim().replace('\\', "/");
    let stripped = norm.trim_start_matches('/');
    if let Some(b) = files.get(stripped) {
        return Some(b.as_slice());
    }
    let lower = stripped.to_ascii_lowercase();
    for (k, v) in files {
        let kn = k.replace('\\', "/");
        if kn.eq_ignore_ascii_case(stripped)
            || kn
                .rsplit('/')
                .next()
                .is_some_and(|base| base.to_ascii_lowercase() == lower)
        {
            return Some(v.as_slice());
        }
    }
    None
}

fn validated_father(line_idx: usize, lines: &[RawJudgeLine]) -> Option<usize> {
    let f = lines[line_idx].father;
    if f < 0 || (f as usize) >= lines.len() || (f as usize) == line_idx {
        return None;
    }
    let mut cur = f as usize;
    let mut steps = 0;
    while steps < lines.len() {
        if cur == line_idx {
            return None;
        }
        let next = lines[cur].father;
        if next < 0 || (next as usize) >= lines.len() {
            return Some(f as usize);
        }
        cur = next as usize;
        steps += 1;
    }
    None
}

/// Migrates raw RPE JSON (and optional `extra.json`) directly into a native `pzc/1`
/// [`PzcProject`] and compiles it into [`CompiledProject`].
pub fn migrate_rpe_to_pzc(
    chart_json: &str,
    extra_json: Option<&str>,
    opts: &RpeMigrateOptions,
) -> Result<RpeMigratedChart, ModeError> {
    migrate_rpe_to_pzc_with_files(chart_json, extra_json, None, opts)
}

/// Migrates raw RPE JSON + `extra.json` with optional archive files (custom `.glsl` shaders,
/// animated GIF/APNG textures) into a complete `pzc/1` [`RpeMigratedChart`].
pub fn migrate_rpe_to_pzc_with_files(
    chart_json: &str,
    extra_json: Option<&str>,
    source_files: Option<&BTreeMap<String, Vec<u8>>>,
    opts: &RpeMigrateOptions,
) -> Result<RpeMigratedChart, ModeError> {
    let trimmed = chart_json.trim_start_matches('\u{FEFF}');
    let raw: RawRpeChart = serde_json::from_str(trimmed)
        .map_err(|e| ModeError(format!("RPE raw JSON parse error: {e}")))?;

    let raw_extra: Option<RawExtra> = match extra_json {
        Some(s) if !s.trim().is_empty() => {
            let ex: RawExtra = serde_json::from_str(s.trim_start_matches('\u{FEFF}'))
                .map_err(|e| ModeError(format!("RPE extra.json parse error: {e}")))?;
            Some(ex)
        }
        _ => None,
    };

    let mut report = RpeMigrationReport {
        mode: "migrate-intent".to_string(),
        source_rpe_version: raw.meta.rpe_version,
        source_offset_ms: raw.meta.offset,
        source_bpm_count: raw.bpm_list.len(),
        source_line_count: raw.judge_line_list.len(),
        ..Default::default()
    };

    let origin_ns = (raw.meta.offset * 1_000_000.0).round() as i64;
    let origin_sec = origin_ns as f64 * 1e-9;

    // 1. Deduplicated zOrder -> zIndex (`2 + r/n`) table across all lines.
    let z_orders: Vec<i32> = raw.judge_line_list.iter().map(|l| l.z_order).collect();
    let z_order_map = compute_z_order_mapping(&z_orders);
    report.z_order_mapping = z_order_map.clone();

    // 2. Global timeline & BPM change knots.
    let tempo_points = build_global_tempo_points(&raw.bpm_list);
    let global_tempo_changes: Vec<TempoChange> = tempo_points
        .iter()
        .map(|p| TempoChange {
            start_beat: p.beat,
            bpm: p.bpm,
        })
        .collect();
    let bpm_knots: Vec<Beat> = tempo_points.iter().map(|p| p.beat).collect();
    let global_timeline = build_line_timeline(&raw.bpm_list, 1.0);

    let mut assets: BTreeMap<String, AssetSpec> = BTreeMap::new();
    let mut generated_assets: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut source_asset_map: BTreeMap<String, String> = BTreeMap::new();

    let music_path = normalize_subdir_asset_path("assets/audio", &raw.meta.song, "song.ogg");
    if !raw.meta.song.trim().is_empty() {
        source_asset_map.insert(music_path.clone(), raw.meta.song.trim().to_string());
    }
    assets.insert(
        "music".to_string(),
        AssetSpec {
            kind: AssetKind::Audio,
            path: music_path,
            inputs: BTreeMap::new(),
        },
    );
    let cover_id = if !raw.meta.illustration.trim().is_empty() {
        let cover_path =
            normalize_subdir_asset_path("assets/images", &raw.meta.illustration, "cover.png");
        source_asset_map.insert(cover_path.clone(), raw.meta.illustration.trim().to_string());
        assets.insert(
            "cover".to_string(),
            AssetSpec {
                kind: AssetKind::Image,
                path: cover_path,
                inputs: BTreeMap::new(),
            },
        );
        Some("cover".to_string())
    } else {
        None
    };

    let mut shapes: BTreeMap<String, ShapeSpec> = BTreeMap::new();
    shapes.insert(
        "rpe_line_bar".to_string(),
        ShapeSpec {
            transform: TransformSpec::default(),
            kind: ShapeKindSpec::Rect {
                size: PVec2::Source(Vec2Source::Split {
                    x: Box::new(PNumber::Source(Source::Expr(
                        "4000 * vars.rpe_x_scale".to_string(),
                    ))),
                    y: Box::new(PNumber::Source(Source::Const(5.0))),
                }),
                edge: EdgeKind::Closed,
            },
        },
    );
    shapes.insert(
        "rpe_plane".to_string(),
        ShapeSpec {
            transform: TransformSpec::default(),
            kind: ShapeKindSpec::Plane,
        },
    );
    shapes.insert(
        "rpe_empty".to_string(),
        ShapeSpec {
            transform: TransformSpec::default(),
            kind: ShapeKindSpec::Empty,
        },
    );

    let mut scrolls: BTreeMap<String, ScrollSpec> = BTreeMap::new();
    let mut vars: BTreeMap<String, TypedProperty> = BTreeMap::new();
    vars.insert(
        "rpe_x_scale".to_string(),
        TypedProperty::Number(PNumber::Source(Source::Expr(
            "stage.width / 1350".to_string(),
        ))),
    );
    let mut nodes: Vec<NodeSpec> = Vec::new();
    let mut animators: Vec<AnimatorSpec> = Vec::new();
    let mut registered_textures: HashMap<String, String> = HashMap::new();
    let mut registered_hitsounds: HashMap<String, String> = HashMap::new();
    let mut registered_fonts: HashMap<String, String> = HashMap::new();
    let mut registered_shaders: HashMap<String, (String, Option<CompiledCustomShader>)> =
        HashMap::new();
    let mut used_cover_above = false;
    let mut used_cover_below = false;

    // Pre-scan `extra.json` video attachments so judge lines know `appearanceOnAttach` and
    // whether raw scale vars are needed before translating lines.
    let mut line_has_video_attach = vec![false; raw.judge_line_list.len()];
    let mut line_needs_raw_scale = vec![false; raw.judge_line_list.len()];
    if let Some(ex) = raw_extra.as_ref() {
        for v_val in &ex.videos {
            if let Ok(rv) = serde_json::from_value::<RawExtraVideo>(v_val.clone())
                && !rv.path.trim().is_empty()
                && let Some(att) = rv.attach.as_ref()
                && let Some(line_i) = att.line
                && line_i >= 0
                && (line_i as usize) < raw.judge_line_list.len()
            {
                let li = line_i as usize;
                line_has_video_attach[li] = true;
                if att.scale_x_mode.unwrap_or(0) != 0 || att.scale_y_mode.unwrap_or(0) != 0 {
                    line_needs_raw_scale[li] = true;
                }
            }
        }
    }

    // Pre-scan `attachUI` claims: last line claiming each slot wins (matching RPE/PhiZone).
    let mut attach_ui_owner: HashMap<HudSlot, usize> = HashMap::new();
    for (line_idx, rl) in raw.judge_line_list.iter().enumerate() {
        if let Some(slot) = rl.attach_ui.as_deref().and_then(map_attach_ui) {
            if let Some(prev) = attach_ui_owner.insert(slot, line_idx) {
                report.push(
                    DiagSeverity::Warning,
                    "duplicate-attach-ui",
                    format!("/judgeLineList/{prev}/attachUI"),
                    format!(
                        "duplicate attachUI slot {:?} overridden by later line {line_idx} (last-line-wins)",
                        slot
                    ),
                );
            }
        }
    }
    for &owner in attach_ui_owner.values() {
        line_needs_raw_scale[owner] = true;
    }

    struct LineMigrateMeta {
        base_w_rpe: f64,
        has_custom_tex: bool,
        appearance_on_attach: u8,
        has_color_events: bool,
        alpha_var: Option<String>,
        scale_x_var: Option<String>,
        scale_y_var: Option<String>,
    }
    let mut line_meta: Vec<LineMigrateMeta> = Vec::with_capacity(raw.judge_line_list.len());

    let rpe_version = raw.meta.rpe_version.unwrap_or(170);

    // 3. Translate every JudgeLine into rigid `rail` + visual `ink` + child `notes` + `hud`.
    for (line_idx, rl) in raw.judge_line_list.iter().enumerate() {
        let line_ptr = format!("/judgeLineList/{line_idx}");
        let bpm_factor = if rl.bpmfactor.is_finite() && rl.bpmfactor > 0.0 {
            rl.bpmfactor
        } else {
            report.push(
                DiagSeverity::Warning,
                "bpmfactor",
                format!("{line_ptr}/bpmfactor"),
                format!(
                    "non-positive/non-finite bpmfactor {} clamped to 1.0",
                    rl.bpmfactor
                ),
            );
            1.0
        };
        let use_beat = (bpm_factor - 1.0).abs() <= 1e-9;
        if !use_beat {
            report.push(
                DiagSeverity::Info,
                "bpmfactor",
                format!("{line_ptr}/bpmfactor"),
                format!(
                    "per-line bpmfactor={bpm_factor} converted to second-domain tracks with native easings"
                ),
            );
        }

        let line_timeline = build_line_timeline(&raw.bpm_list, bpm_factor);
        let integrate_easings = rl.integrate_speed_easings.unwrap_or(rpe_version >= 170);

        let scroll_id = format!("line_{line_idx}_scroll");
        let (scroll_spec, line_has_neg_speed) = convert_speed_layers_to_scroll(
            &rl.event_layers,
            &line_timeline,
            &bpm_knots,
            use_beat,
            origin_sec,
            integrate_easings,
            &line_ptr,
            &mut report,
        );
        scrolls.insert(scroll_id.clone(), scroll_spec);

        let mut mx_layers = Vec::new();
        let mut my_layers = Vec::new();
        let mut rot_layers = Vec::new();
        let mut alpha_layers = Vec::new();
        for layer in rl.event_layers.iter().flatten() {
            if let Some(ev) = layer.move_x_events.as_deref()
                && let Some(ch) = convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                    0.0,
                    true,
                )
            {
                mx_layers.push(ch);
            }
            if let Some(ev) = layer.move_y_events.as_deref()
                && let Some(ch) = convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    -1.0,
                    0.0,
                    0.0,
                    true,
                )
            {
                my_layers.push(ch);
            }
            if let Some(ev) = layer.rotate_events.as_deref()
                && let Some(ch) = convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                    0.0,
                    true,
                )
            {
                rot_layers.push(ch);
            }
            if let Some(ev) = layer.alpha_events.as_deref()
                && let Some(ch) = convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    1.0 / 255.0,
                    0.0,
                    1.0,
                    true,
                )
            {
                alpha_layers.push(ch);
            }
        }

        let pos_x = combine_number_layers(mx_layers, 0.0).map(scale_pnumber_by_rpe_x);
        let pos_y = combine_number_layers(my_layers, 0.0);
        let rail_pos = match (pos_x, pos_y) {
            (None, None) => None,
            (x, y) => Some(PVec2::Source(Vec2Source::Split {
                x: Box::new(x.unwrap_or(PNumber::Source(Source::Const(0.0)))),
                y: Box::new(y.unwrap_or(PNumber::Source(Source::Const(0.0)))),
            })),
        };

        let father_idx = validated_father(line_idx, &raw.judge_line_list);
        if rl.father >= 0 && father_idx.is_none() {
            report.push(
                DiagSeverity::Warning,
                "parent-cycle",
                format!("{line_ptr}/father"),
                format!("invalid or cyclic father={} detached to root", rl.father),
            );
        }

        let own_rot = combine_number_layers(rot_layers, 0.0);
        let rail_rot = if father_idx.is_some() && !rl.rotate_with_father {
            match own_rot {
                None => Some(PNumber::Source(Source::Expr(
                    "-parent.worldRotation".to_string(),
                ))),
                Some(expr) => {
                    let var_name = format!("line_{line_idx}_own_angle");
                    vars.insert(var_name.clone(), TypedProperty::Number(expr));
                    Some(PNumber::Source(Source::Expr(format!(
                        "vars.{var_name} - parent.worldRotation"
                    ))))
                }
            }
        } else {
            own_rot
        };

        let rail_id = format!("line_{line_idx}_rail");
        let rail_parent = father_idx.map(|f| format!("line_{f}_rail"));

        let ext = rl.extended.as_ref();
        let scale_x_expr = ext
            .and_then(|e| e.scale_x_events.as_deref())
            .and_then(|ev| {
                convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                    1.0,
                    true,
                )
            })
            .map(PNumber::Source);
        let scale_y_expr = ext
            .and_then(|e| e.scale_y_events.as_deref())
            .and_then(|ev| {
                convert_float_track_to_source(
                    ev,
                    &line_timeline,
                    &bpm_knots,
                    use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                    1.0,
                    true,
                )
            })
            .map(PNumber::Source);
        let color_expr = ext
            .and_then(|e| e.color_events.as_deref())
            .and_then(|ev| {
                convert_color_events(ev, &line_timeline, &bpm_knots, use_beat, origin_sec)
            });
        let has_text = ext
            .and_then(|e| e.text_events.as_deref())
            .is_some_and(|t| !t.is_empty());
        let has_gif = ext
            .and_then(|e| e.gif_events.as_deref())
            .is_some_and(|g| !g.is_empty());
        if ext
            .and_then(|e| e.paint_events.as_deref())
            .is_some_and(|p| !p.is_empty())
        {
            report.push(
                DiagSeverity::Unsupported,
                "paint-events",
                format!("{line_ptr}/extended/paintEvents"),
                "RPE paintEvents are legacy particle trails and are not auto-converted into native nodes",
            );
        }

        let has_below_notes = rl
            .notes
            .as_deref()
            .is_some_and(|ns| ns.iter().any(|n| n.above != 1));

        // Resolve custom texture/sprite metadata early so `scaleOnNotes`, `anchor`, and `video.attach`
        // all share exact texture dimensions.
        let is_custom_tex =
            !has_text && !rl.texture.eq_ignore_ascii_case("line.png") && !rl.texture.trim().is_empty();
        let tex_path = rl.texture.trim().to_string();
        let animated_atlas = if is_custom_tex && has_gif {
            source_files
                .and_then(|files| lookup_source_file(files, &tex_path))
                .and_then(|bytes| AnimatedTextureAtlas::try_from_bytes(bytes).ok().flatten())
        } else {
            None
        };
        let custom_tex_dims: Option<[f64; 2]> = if let Some(ref atlas) = animated_atlas {
            Some([atlas.frame_w as f64, atlas.frame_h as f64])
        } else if is_custom_tex {
            source_files
                .and_then(|files| lookup_source_file(files, &tex_path))
                .and_then(|bytes| TextureData::image_dimensions(bytes).ok())
                .map(|[w, h]| [w.max(1) as f64, h.max(1) as f64])
        } else {
            None
        };
        let base_line_w_rpe = if is_custom_tex {
            custom_tex_dims
                .map(|d| d[0])
                .unwrap_or(RPE_DESIGN_WIDTH as f64)
        } else {
            4000.0
        };
        let base_line_h_rpe = if is_custom_tex {
            custom_tex_dims
                .map(|d| d[1])
                .unwrap_or(RPE_DESIGN_HEIGHT as f64)
        } else {
            5.0
        };

        let need_scale_vars = rl.scale_on_notes == 1
            || rl.scale_on_notes == 2
            || line_needs_raw_scale[line_idx]
            || rl.attach_ui.is_some()
            || (!has_text && !is_custom_tex && scale_y_expr.is_some());
        let scale_x_var = if need_scale_vars && let Some(sx) = scale_x_expr.clone() {
            let vx = format!("line_{line_idx}_sx");
            vars.insert(vx.clone(), TypedProperty::Number(sx));
            Some(vx)
        } else {
            None
        };
        let scale_y_var = if need_scale_vars && let Some(sy) = scale_y_expr.clone() {
            let vy = format!("line_{line_idx}_sy");
            vars.insert(vy.clone(), TypedProperty::Number(sy));
            Some(vy)
        } else {
            None
        };

        // Migrate `inclineEvents` (only when non-zero) and the 5 distance control curves via
        // Member animators: in RPE, `inclineEvents` and `pos`/`size`/`y`/`skew` controls apply to
        // plain notes only, while `alphaControl` and `scaleOnNotes == 1` also apply to Hold notes.
        let line_plain_note_tag = format!("line_{line_idx}_plain_notes");
        let line_hold_note_tag = format!("line_{line_idx}_hold_notes");
        let line_scale_note_tag = format!("line_{line_idx}_scale_notes");
        let mut needs_plain_note_tag = false;
        let mut needs_hold_alpha_tag = false;
        let mut needs_scale_note_tag = false;
        let mut plain_note_anim_ops: Vec<AnimatorOpSpec> = Vec::new();
        let mut hold_alpha_anim_ops: Vec<AnimatorOpSpec> = Vec::new();
        let mut scale_note_anim_ops: Vec<AnimatorOpSpec> = Vec::new();

        if let Some(incline_evs) = ext.and_then(|e| e.incline_events.as_deref())
            && incline_evs
                .iter()
                .any(|e| e.start.abs() > 1e-6 || e.end.abs() > 1e-6)
            && let Some(inc_src) = convert_float_track_to_source(
                incline_evs,
                &line_timeline,
                &bpm_knots,
                use_beat,
                origin_sec,
                1.0,
                0.0,
                0.0,
                true,
            )
        {
            let inc_var = format!("line_{line_idx}_incline");
            vars.insert(inc_var.clone(), TypedProperty::Number(PNumber::Source(inc_src)));
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "look.offset".to_string(),
                op: LayerOp::Add,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Expr(format!(
                    "vec2(tanTurns((base.transform.position.x / (675 * vars.rpe_x_scale)) * (-vars.{inc_var}) / 360) * abs(distance) * vars.rpe_x_scale, 0)"
                )))),
            });
        }

        if let Some(ref ctrl) = rl.alpha_control
            && let Some(tr) =
                build_distance_control_track(ctrl, |c| c.alpha, |v| v.clamp(0.0, 1.0), 1.0, has_below_notes)
        {
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "opacity".to_string(),
                op: LayerOp::Multiply,
                value: TypedProperty::Number(PNumber::Source(tr.clone())),
            });
            // On Hold notes, RPE evaluates `alphaControl` by head distance while approaching and
            // pins the head at distance 0 once hit (`deltaBeat <= 0`).
            let alpha_at_zero = ctrl
                .iter()
                .filter_map(|c| {
                    let v = c.alpha?;
                    (c.x.is_finite() && v.is_finite()).then_some((c.x.max(0.0), v.clamp(0.0, 1.0)))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(1.0, |(_, v)| v);
            needs_hold_alpha_tag = true;
            hold_alpha_anim_ops.push(AnimatorOpSpec {
                channel: "opacity".to_string(),
                op: LayerOp::Multiply,
                value: TypedProperty::Number(PNumber::Layered {
                    base: tr,
                    layers: vec![NumberLayer {
                        id: "hold_pin".to_string(),
                        op: LayerOp::Replace,
                        weight: Some(Source::Expr("if(deltaBeat <= 0, 1, 0)".to_string())),
                        value: Source::Const(alpha_at_zero),
                    }],
                }),
            });
        }
        if let Some(ref ctrl) = rl.pos_control
            && let Some(tr) =
                build_distance_control_track(ctrl, |c| c.pos, |v| v - 1.0, 1.0, has_below_notes)
        {
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "look.offset".to_string(),
                op: LayerOp::Add,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Split {
                    x: Box::new(PNumber::Layered {
                        base: tr,
                        layers: vec![NumberLayer {
                            id: "mul_x".to_string(),
                            op: LayerOp::Multiply,
                            weight: None,
                            value: Source::Expr("base.transform.position.x".to_string()),
                        }],
                    }),
                    y: Box::new(PNumber::Source(Source::Const(0.0))),
                })),
            });
        }
        if let Some(ref ctrl) = rl.size_control
            && let Some(tr) =
                build_distance_control_track(ctrl, |c| c.size, |v| v, 1.0, has_below_notes)
        {
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "transform.scale".to_string(),
                op: LayerOp::Multiply,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Split {
                    x: Box::new(PNumber::Source(tr.clone())),
                    y: Box::new(PNumber::Source(tr)),
                })),
            });
        }
        if let Some(ref ctrl) = rl.y_control
            && let Some(tr) =
                build_distance_control_track(ctrl, |c| c.y, |v| 1.0 - v, 1.0, has_below_notes)
        {
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "look.offset".to_string(),
                op: LayerOp::Add,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Split {
                    x: Box::new(PNumber::Source(Source::Const(0.0))),
                    y: Box::new(PNumber::Layered {
                        base: tr,
                        layers: vec![NumberLayer {
                            id: "mul_dist".to_string(),
                            op: LayerOp::Multiply,
                            weight: None,
                            value: Source::Expr("distance".to_string()),
                        }],
                    }),
                })),
            });
        }
        if let Some(ref ctrl) = rl.skew_control
            && let Some(tr) =
                build_distance_control_track(ctrl, |c| c.skew, |v| v, 0.0, has_below_notes)
        {
            needs_plain_note_tag = true;
            plain_note_anim_ops.push(AnimatorOpSpec {
                channel: "transform.skewX".to_string(),
                op: LayerOp::Add,
                value: TypedProperty::Number(PNumber::Layered {
                    base: tr,
                    layers: vec![NumberLayer {
                        id: "mul_skew".to_string(),
                        op: LayerOp::Replace,
                        weight: None,
                        value: Source::Expr(
                            "clamp(-prev * (base.transform.position.x / vars.rpe_x_scale) * if(distance >= 0, 1, -1), -75, 75)"
                                .to_string(),
                        ),
                    }],
                }),
            });
        }

        // Handle `scaleOnNotes` 1 (scale X position + note width on both plain & Hold) and 2 (`strip` clip mask).
        let mut line_clip_shape: Option<String> = None;
        if rl.scale_on_notes == 1
            && let Some(ref vx) = scale_x_var
        {
            needs_scale_note_tag = true;
            scale_note_anim_ops.push(AnimatorOpSpec {
                channel: "look.offset".to_string(),
                op: LayerOp::Add,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Expr(format!(
                    "vec2(base.transform.position.x * (vars.{vx} - 1), 0)"
                )))),
            });
            scale_note_anim_ops.push(AnimatorOpSpec {
                channel: "transform.scale".to_string(),
                op: LayerOp::Multiply,
                value: TypedProperty::Vec2(PVec2::Source(Vec2Source::Expr(format!(
                    "vec2(abs(vars.{vx}), 1)"
                )))),
            });
        } else if rl.scale_on_notes == 2 && !has_text {
            let sname = format!("line_{line_idx}_clip");
            let half_base = 0.5 * base_line_w_rpe;
            let hw_expr = if let Some(ref vx) = scale_x_var {
                format!("abs(vars.{vx}) * {half_base} * vars.rpe_x_scale")
            } else {
                format!("{half_base} * vars.rpe_x_scale")
            };
            shapes.insert(
                sname.clone(),
                ShapeSpec {
                    transform: TransformSpec::default(),
                    kind: ShapeKindSpec::Strip {
                        axis: Axis::X,
                        half_width: PNumber::Source(Source::Expr(hw_expr)),
                        edge: EdgeKind::Closed,
                    },
                },
            );
            line_clip_shape = Some(sname);
        }

        let has_plain_notes = rl
            .notes
            .as_deref()
            .is_some_and(|ns| ns.iter().any(|n| n.kind != 2));
        let has_hold_notes = rl
            .notes
            .as_deref()
            .is_some_and(|ns| ns.iter().any(|n| n.kind == 2));
        if !plain_note_anim_ops.is_empty() && has_plain_notes {
            animators.push(AnimatorSpec {
                id: format!("line_{line_idx}_note_controls"),
                target: AnimatorTargetSpec {
                    ids: None,
                    kind: Some(NodeKindTag::Note),
                    tag: Some(line_plain_note_tag.clone()),
                    beats: None,
                },
                group_by: AnimatorGroupBy::None,
                sample: AnimatorSample::Member,
                selectors: vec![AnimatorSelectorSpec {
                    op: SelectorOp::Replace,
                    weight: PNumber::Source(Source::Const(1.0)),
                }],
                ops: plain_note_anim_ops,
            });
        }
        if !hold_alpha_anim_ops.is_empty() && has_hold_notes {
            animators.push(AnimatorSpec {
                id: format!("line_{line_idx}_hold_alpha_controls"),
                target: AnimatorTargetSpec {
                    ids: None,
                    kind: Some(NodeKindTag::Note),
                    tag: Some(line_hold_note_tag.clone()),
                    beats: None,
                },
                group_by: AnimatorGroupBy::None,
                sample: AnimatorSample::Member,
                selectors: vec![AnimatorSelectorSpec {
                    op: SelectorOp::Replace,
                    weight: PNumber::Source(Source::Const(1.0)),
                }],
                ops: hold_alpha_anim_ops,
            });
        }
        if !scale_note_anim_ops.is_empty() && rl.notes.as_deref().is_some_and(|ns| !ns.is_empty()) {
            animators.push(AnimatorSpec {
                id: format!("line_{line_idx}_scale_on_notes"),
                target: AnimatorTargetSpec {
                    ids: None,
                    kind: Some(NodeKindTag::Note),
                    tag: Some(line_scale_note_tag.clone()),
                    beats: None,
                },
                group_by: AnimatorGroupBy::None,
                sample: AnimatorSample::Member,
                selectors: vec![AnimatorSelectorSpec {
                    op: SelectorOp::Replace,
                    weight: PNumber::Source(Source::Const(1.0)),
                }],
                ops: scale_note_anim_ops,
            });
        }

        // Rigid `rail` Group node.
        nodes.push(NodeSpec {
            id: rail_id.clone(),
            parent: rail_parent,
            tags: Vec::new(),
            transform: TransformSpec {
                position: rail_pos,
                rotation: rail_rot,
                ..Default::default()
            },
            z_index: None,
            visible: None,
            opacity: None,
            tint: None,
            masks: Vec::new(),
            effects: Vec::new(),
            start: None,
            end: None,
            kind: NodeKindSpec::Group,
        });

        // Visual `ink` node: explicit `zIndex` priority, else `2 + r/n` from `zOrder`.
        let ink_z = rl
            .z_index
            .unwrap_or_else(|| *z_order_map.get(&rl.z_order).unwrap_or(&2.0));
        let ink_sx = if let Some(ref vx) = scale_x_var {
            Some(PNumber::Source(Source::Expr(format!("vars.{vx}"))))
        } else {
            scale_x_expr.clone()
        };
        let ink_sy = if let Some(ref vy) = scale_y_var {
            if !has_text && !is_custom_tex {
                // Match `line.png` thickness `(5.0 * sy).max(2.5)` when explicit `scaleYEvents` is present.
                Some(PNumber::Source(Source::Expr(format!(
                    "max(vars.{vy}, 0.5)"
                ))))
            } else {
                Some(PNumber::Source(Source::Expr(format!("vars.{vy}"))))
            }
        } else if !has_text && !is_custom_tex {
            // Default `line.png` scaleY is 1.35 when `scaleYEvents` is absent (PhiZone Player `Line.ts`).
            Some(PNumber::Source(Source::Const(1.35)))
        } else {
            scale_y_expr.clone()
        };
        let ink_scale = match (ink_sx, ink_sy) {
            (None, None) => None,
            (sx, sy) => Some(PVec2::Source(Vec2Source::Split {
                x: Box::new(sx.unwrap_or(PNumber::Source(Source::Const(1.0)))),
                y: Box::new(sy.unwrap_or(PNumber::Source(Source::Const(1.0)))),
            })),
        };

        let has_negative_alpha = rl
            .event_layers
            .iter()
            .flatten()
            .filter_map(|l| l.alpha_events.as_deref())
            .flatten()
            .any(|e| e.start < 0.0 || e.end < 0.0);
        let raw_alpha_combined = combine_number_layers(alpha_layers, 1.0);
        let (alpha_var, ink_opacity) = if has_negative_alpha {
            report.push(
                DiagSeverity::Info,
                "negative-alpha",
                format!("{line_ptr}/eventLayers"),
                "RPE negative alpha values preserved via visibility gate (`alpha >= 0`) and clamped opacity",
            );
            if let Some(raw_a) = raw_alpha_combined {
                let av = format!("line_{line_idx}_alpha");
                vars.insert(av.clone(), TypedProperty::Number(raw_a));
                let op = Some(PNumber::Source(Source::Expr(format!(
                    "clamp(vars.{av}, 0, 1)"
                ))));
                (Some(av), op)
            } else {
                (None, None)
            }
        } else {
            (None, raw_alpha_combined)
        };

        // Anchor conversion: `[(ax - 0.5) * W, (0.5 - ay) * H]` relative to actual line/texture dims.
        // Text lines use normalized `TextStyle.anchor` instead of static pixel-dimension offsets.
        let ink_anchor = if !has_text
            && ((rl.anchor[0] - 0.5).abs() > 1e-6 || (rl.anchor[1] - 0.5).abs() > 1e-6)
        {
            let ax_du = (rl.anchor[0] - 0.5) * base_line_w_rpe;
            let ay_du = (0.5 - rl.anchor[1]) * base_line_h_rpe;
            let ay_prop = if is_custom_tex {
                PNumber::Source(Source::Expr(format!("{ay_du} * vars.rpe_x_scale")))
            } else {
                PNumber::Source(Source::Const(ay_du))
            };
            Some(PVec2::Source(Vec2Source::Split {
                x: Box::new(PNumber::Source(Source::Expr(format!(
                    "{ax_du} * vars.rpe_x_scale"
                )))),
                y: Box::new(ay_prop),
            }))
        } else {
            None
        };

        let attached_ui_slot = rl.attach_ui.as_deref().and_then(map_attach_ui);
        let is_attached_ui = attached_ui_slot.is_some();
        let has_attach = is_attached_ui || line_has_video_attach[line_idx];
        let (mut ink_visible, ink_tint) = if has_text {
            (None, color_expr.clone())
        } else if is_custom_tex {
            let vis = if has_attach && rl.appearance_on_attach == 0 {
                Some(Source::Const(false))
            } else {
                None
            };
            (vis, color_expr.clone())
        } else if has_attach {
            match rl.appearance_on_attach {
                0 => (Some(Source::Const(false)), color_expr.clone()),
                1 => (None, color_expr.clone()),
                2 => (
                    None,
                    color_expr.clone().or(Some(PColor::Source(Source::Expr(
                        "mode.comboTint".to_string(),
                    )))),
                ),
                _ => (None, color_expr.clone()),
            }
        } else {
            (
                None,
                color_expr.clone().or(Some(PColor::Source(Source::Expr(
                    "mode.comboTint".to_string(),
                )))),
            )
        };
        if ink_visible.is_none()
            && let Some(ref av) = alpha_var
        {
            ink_visible = Some(Source::Expr(format!("vars.{av} >= 0")));
        }

        let ink_kind = if has_text {
            let texts = ext.unwrap().text_events.as_deref().unwrap();
            let (content, font_source) = convert_text_events(
                texts,
                &line_timeline,
                origin_sec,
                &line_ptr,
                &mut assets,
                &mut source_asset_map,
                &mut registered_fonts,
                &mut report,
            )?;
            NodeKindSpec::Text {
                content,
                style: TextStyleSpec {
                    font: font_source,
                    size: Some(PNumber::Source(Source::Expr(
                        "50 * vars.rpe_x_scale".to_string(),
                    ))),
                    // RPE spaces multiline text by its tight em line height (excluding font
                    // line gap), matching `lineHeight: 1.0` in `pzc/1`.
                    line_height: Some(PNumber::Source(Source::Const(1.0))),
                    // RPE left-aligns multiline text inside its bounding box and positions the
                    // box using normalized `anchor` (Y-up in RPE -> Y-down `[ax, 1 - ay]` in PZC).
                    align: Some(TextAlignSpec::Start),
                    anchor: Some(PVec2::Source(Vec2Source::Const([
                        rl.anchor[0],
                        1.0 - rl.anchor[1],
                    ]))),
                    ..Default::default()
                },
                box_size: None,
                path: None,
                runs: Vec::new(),
            }
        } else if is_custom_tex {
            if let Some(atlas) = animated_atlas
                && let Ok(png_bytes) = atlas.sheet.encode_png()
            {
                let sheet_id = sanitize_id("sprite_", &tex_path);
                let sheet_rel = format!("assets/images/{sheet_id}_sheet.png");
                generated_assets.insert(sheet_rel.clone(), png_bytes);
                assets.insert(
                    sheet_id.clone(),
                    AssetSpec {
                        kind: AssetKind::Image,
                        path: sheet_rel,
                        inputs: BTreeMap::new(),
                    },
                );
                let mut frames = Vec::with_capacity(atlas.frame_count as usize);
                let mut prev_end = 0.0_f32;
                for fi in 0..atlas.frame_count {
                    let end = atlas.frame_end_secs.get(fi as usize).copied().unwrap_or(prev_end + 1.0 / 60.0);
                    let dur_ns = ((end - prev_end).max(1.0 / 120.0) as f64 * 1e9).round() as i64;
                    prev_end = end;
                    let col = fi % atlas.cols.max(1);
                    let row = fi / atlas.cols.max(1);
                    frames.push(SpriteFrameSpec {
                        rect: [col * atlas.frame_w, row * atlas.frame_h, atlas.frame_w, atlas.frame_h],
                        duration_ns: dur_ns.max(1),
                    });
                }
                let progress = ext
                    .and_then(|e| e.gif_events.as_deref())
                    .and_then(|evs| {
                        // Ignore RPE's auto-generated dummy placeholder events (e.g. `0..1, 10 -> 10`).
                        let valid_evs: Vec<RawFloatEvent> = evs
                            .iter()
                            .filter(|ev| {
                                !(ev.start > 1.0
                                    && ev.end > 1.0
                                    && (ev.start - ev.end).abs() <= 1e-6)
                            })
                            .cloned()
                            .collect();
                        if valid_evs.is_empty() {
                            return None;
                        }
                        let prog_src = convert_float_track_to_source(
                            &valid_evs,
                            &line_timeline,
                            &bpm_knots,
                            use_beat,
                            origin_sec,
                            1.0,
                            0.0,
                            0.0,
                            true,
                        )?;
                        let prog_var = format!("line_{line_idx}_gif_prog");
                        let active_var = format!("line_{line_idx}_gif_active");
                        vars.insert(
                            prog_var.clone(),
                            TypedProperty::Number(PNumber::Source(prog_src)),
                        );

                        // Build merged active-window step track so `autoProgress` drives smooth
                        // looping outside authored `gifEvents` intervals.
                        let active_src = if use_beat {
                            let mut ivs: Vec<(Beat, Beat)> = valid_evs
                                .iter()
                                .filter_map(|ev| {
                                    let sb = triple_to_beat(ev.start_time);
                                    let eb = triple_to_beat(ev.end_time);
                                    (eb > sb).then_some((sb, eb))
                                })
                                .collect();
                            ivs.sort_by_key(|a| a.0);
                            let mut merged: Vec<(Beat, Beat)> = Vec::new();
                            for (a, b) in ivs {
                                if let Some(last) = merged.last_mut()
                                    && a <= last.1
                                {
                                    if b > last.1 {
                                        last.1 = b;
                                    }
                                } else {
                                    merged.push((a, b));
                                }
                            }
                            if merged.is_empty() {
                                Source::Const(0.0)
                            } else {
                                let mut akeys: Vec<Keyframe<f64>> =
                                    Vec::with_capacity(merged.len() * 2 + 1);
                                let lead = if merged[0].0 > Beat::ZERO {
                                    Beat::ZERO
                                } else {
                                    Beat::new(merged[0].0.num - merged[0].0.den, merged[0].0.den)
                                };
                                push_keyframe_f64(&mut akeys, KeyAt::Beat(lead), 0.0, Ease::Step, None);
                                for (a, b) in merged {
                                    push_keyframe_f64(&mut akeys, KeyAt::Beat(a), 1.0, Ease::Step, None);
                                    push_keyframe_f64(&mut akeys, KeyAt::Beat(b), 0.0, Ease::Step, None);
                                }
                                Source::Track(Track {
                                    over: TrackOver::Beat,
                                    keys: akeys,
                                })
                            }
                        } else {
                            let mut ivs: Vec<(f64, f64)> = valid_evs
                                .iter()
                                .filter_map(|ev| {
                                    let sb = triple_to_beat(ev.start_time);
                                    let eb = triple_to_beat(ev.end_time);
                                    let t0 = line_timeline.tempo_map().beat_to_time(sb).as_secs_f64()
                                        + origin_sec;
                                    let t1 = line_timeline.tempo_map().beat_to_time(eb).as_secs_f64()
                                        + origin_sec;
                                    (t1 > t0 + 1e-9).then_some((t0, t1))
                                })
                                .collect();
                            ivs.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let mut merged: Vec<(f64, f64)> = Vec::new();
                            for (a, b) in ivs {
                                if let Some(last) = merged.last_mut()
                                    && a <= last.1 + 1e-9
                                {
                                    if b > last.1 {
                                        last.1 = b;
                                    }
                                } else {
                                    merged.push((a, b));
                                }
                            }
                            if merged.is_empty() {
                                Source::Const(0.0)
                            } else {
                                let mut akeys: Vec<Keyframe<f64>> =
                                    Vec::with_capacity(merged.len() * 2 + 1);
                                let lead = (merged[0].0 - 1.0).min(0.0);
                                push_keyframe_f64(&mut akeys, KeyAt::Number(lead), 0.0, Ease::Step, None);
                                for (a, b) in merged {
                                    push_keyframe_f64(&mut akeys, KeyAt::Number(a), 1.0, Ease::Step, None);
                                    push_keyframe_f64(&mut akeys, KeyAt::Number(b), 0.0, Ease::Step, None);
                                }
                                Source::Track(Track {
                                    over: TrackOver::Second,
                                    keys: akeys,
                                })
                            }
                        };
                        vars.insert(
                            active_var.clone(),
                            TypedProperty::Number(PNumber::Source(active_src)),
                        );
                        Some(PNumber::Source(Source::Expr(format!(
                            "if(vars.{active_var} > 0.5, vars.{prog_var}, autoProgress)"
                        ))))
                    });
                let fw = atlas.frame_w as f64;
                let fh = atlas.frame_h as f64;
                NodeKindSpec::Sprite {
                    source: sheet_id,
                    size: PVec2::Source(Vec2Source::Split {
                        x: Box::new(PNumber::Source(Source::Expr(format!(
                            "{fw} * vars.rpe_x_scale"
                        )))),
                        y: Box::new(PNumber::Source(Source::Expr(format!(
                            "{fh} * vars.rpe_x_scale"
                        )))),
                    }),
                    fit: MediaFit::Stretch,
                    sheet: SheetSpec { frames },
                    playback: PlaybackSpec {
                        speed: None,
                        progress,
                        loop_playback: Some(true),
                        offset_ns: 0,
                    },
                }
            } else {
                let asset_id = registered_textures
                    .entry(tex_path.clone())
                    .or_insert_with(|| {
                        let id = sanitize_id("tex_", &tex_path);
                        let rel = normalize_subdir_asset_path("assets/images", &tex_path, "texture.png");
                        source_asset_map.insert(rel.clone(), tex_path.clone());
                        assets.insert(
                            id.clone(),
                            AssetSpec {
                                kind: AssetKind::Image,
                                path: rel,
                                inputs: BTreeMap::new(),
                            },
                        );
                        id
                    })
                    .clone();
                if has_gif {
                    report.push(
                        DiagSeverity::Info,
                        "gif-events",
                        format!("{line_ptr}/extended/gifEvents"),
                        "RPE gifEvents present without multi-frame GIF/APNG bytes in source files; kept as static image",
                    );
                }
                let (img_size, img_fit) = if let Some([tw, th]) = custom_tex_dims {
                    (
                        PVec2::Source(Vec2Source::Split {
                            x: Box::new(PNumber::Source(Source::Expr(format!(
                                "{tw} * vars.rpe_x_scale"
                            )))),
                            y: Box::new(PNumber::Source(Source::Expr(format!(
                                "{th} * vars.rpe_x_scale"
                            )))),
                        }),
                        MediaFit::Stretch,
                    )
                } else {
                    (
                        PVec2::Source(Vec2Source::Expr("vec2(stage.width, stage.height)".to_string())),
                        MediaFit::Contain,
                    )
                };
                NodeKindSpec::Image {
                    source: asset_id,
                    size: img_size,
                    fit: img_fit,
                }
            }
        } else {
            NodeKindSpec::Shape {
                geometry: Source::Const(RegionLiteral {
                    shape: "rpe_line_bar".to_string(),
                    space: None,
                }),
                fill: Some(PColor::Source(Source::Const(LinearColor::WHITE))),
                stroke: None,
            }
        };

        nodes.push(NodeSpec {
            id: format!("line_{line_idx}_ink"),
            parent: Some(rail_id.clone()),
            tags: Vec::new(),
            transform: TransformSpec {
                anchor: ink_anchor,
                scale: ink_scale,
                ..Default::default()
            },
            z_index: Some(PNumber::Source(Source::Const(ink_z))),
            visible: ink_visible,
            opacity: ink_opacity.clone(),
            tint: ink_tint,
            masks: Vec::new(),
            effects: Vec::new(),
            start: None,
            end: None,
            kind: ink_kind,
        });

        // AttachUI -> unique HUD slot node expressed purely via `pzc/1` stage-space expressions
        // (relative offset from default corner anchor + line rail `worldPivot` & `worldRotation`,
        // matching RPE / Phira / PhiZone Player semantics without altering `pzc/1` HUD semantics).
        if let Some(slot) = attached_ui_slot
            && attach_ui_owner.get(&slot).copied() == Some(line_idx)
        {
            vars.entry("rpe_ui_scale".to_string()).or_insert_with(|| {
                TypedProperty::Number(PNumber::Source(Source::Expr(
                    "min(stage.height / 1080, stage.width / 1440)".to_string(),
                )))
            });
            let default_anchor_expr = match slot {
                HudSlot::Bar => "vec2(-stage.width * 0.5, -stage.height * 0.5 + 5 * vars.rpe_ui_scale)",
                HudSlot::Pause => "vec2(-stage.width * 0.5 + 53 * vars.rpe_ui_scale, -stage.height * 0.5 + 59.5 * vars.rpe_ui_scale)",
                HudSlot::Score => "vec2(stage.width * 0.5 - 40 * vars.rpe_ui_scale, -stage.height * 0.5 + 65.5 * vars.rpe_ui_scale)",
                HudSlot::ComboNumber => "vec2(0, -stage.height * 0.5 + 60 * vars.rpe_ui_scale)",
                HudSlot::Combo => "vec2(0, -stage.height * 0.5 + 103.5 * vars.rpe_ui_scale)",
                HudSlot::Name => "vec2(-stage.width * 0.5 + 44 * vars.rpe_ui_scale, stage.height * 0.5 - 50 * vars.rpe_ui_scale)",
                HudSlot::Level => "vec2(stage.width * 0.5 - 42 * vars.rpe_ui_scale, stage.height * 0.5 - 50 * vars.rpe_ui_scale)",
                HudSlot::Accuracy => "vec2(stage.width * 0.5 - 40 * vars.rpe_ui_scale, -stage.height * 0.5 + 99.5 * vars.rpe_ui_scale)",
            };
            let hud_pos = Some(PVec2::Source(Vec2Source::Expr(format!(
                "{default_anchor_expr} + node.{rail_id}.worldPivot"
            ))));
            let hud_rot = Some(PNumber::Source(Source::Expr(format!(
                "node.{rail_id}.worldRotation"
            ))));
            let hud_scale = match (&scale_x_var, &scale_y_var) {
                (None, None) => None,
                (sx, sy) => Some(PVec2::Source(Vec2Source::Split {
                    x: Box::new(
                        sx.as_ref()
                            .map(|v| PNumber::Source(Source::Expr(format!("vars.{v}"))))
                            .unwrap_or(PNumber::Source(Source::Const(1.0))),
                    ),
                    y: Box::new(
                        sy.as_ref()
                            .map(|v| PNumber::Source(Source::Expr(format!("vars.{v}"))))
                            .unwrap_or(PNumber::Source(Source::Const(1.0))),
                    ),
                })),
            };
            let hud_visible = alpha_var
                .as_ref()
                .map(|av| Source::Expr(format!("vars.{av} >= 0")));
            nodes.push(NodeSpec {
                id: format!("line_{line_idx}_hud_{:?}", slot).to_ascii_lowercase(),
                parent: None,
                tags: Vec::new(),
                transform: TransformSpec {
                    position: hud_pos,
                    rotation: hud_rot,
                    scale: hud_scale,
                    ..Default::default()
                },
                z_index: None,
                visible: hud_visible,
                opacity: ink_opacity.clone(),
                tint: color_expr.clone(),
                masks: Vec::new(),
                effects: Vec::new(),
                start: None,
                end: None,
                kind: NodeKindSpec::Hud {
                    slot: slot.as_str().to_string(),
                },
            });
        }

        line_meta.push(LineMigrateMeta {
            base_w_rpe: base_line_w_rpe,
            has_custom_tex: is_custom_tex,
            appearance_on_attach: rl.appearance_on_attach,
            has_color_events: color_expr.is_some(),
            alpha_var: alpha_var.clone(),
            scale_x_var: scale_x_var.clone(),
            scale_y_var: scale_y_var.clone(),
        });

        // Notes on this judge line.
        if let Some(raw_notes) = rl.notes.as_deref() {
            for (n_idx, rn) in raw_notes.iter().enumerate() {
                let note_ptr = format!("{line_ptr}/notes/{n_idx}");
                report.source_note_count += 1;
                let playable = rn.is_fake == 0;
                if playable {
                    report.source_playable_note_count += 1;
                } else {
                    report.source_fake_note_count += 1;
                }

                let note_type = match rn.kind {
                    1 => NoteType::Tap,
                    2 => NoteType::Hold,
                    3 => NoteType::Flick,
                    4 => NoteType::Drag,
                    _ => NoteType::Tap,
                };

                let sb = triple_to_beat(rn.start_time);
                let eb_raw = triple_to_beat(rn.end_time);
                let eb = if eb_raw < sb { sb } else { eb_raw };
                let at_ns = line_timeline.tempo_map().beat_to_time(sb).as_nanos() + origin_ns;

                let (at, until) = if use_beat {
                    let until_b = if note_type == NoteType::Hold {
                        Some(TimeSpec::Beat(eb))
                    } else {
                        None
                    };
                    (TimeSpec::Beat(sb), until_b)
                } else {
                    let until_ns = if note_type == NoteType::Hold {
                        Some(TimeSpec::AudioNs(
                            line_timeline.tempo_map().beat_to_time(eb).as_nanos() + origin_ns,
                        ))
                    } else {
                        None
                    };
                    (TimeSpec::AudioNs(at_ns), until_ns)
                };

                let note_start = if rn.visible_time.is_finite()
                    && rn.visible_time >= 0.0
                    && rn.visible_time < 999_000.0
                {
                    let vt_ns = (rn.visible_time * 1e9).round() as i64;
                    Some(TimeSpec::AudioNs(at_ns.saturating_sub(vt_ns)))
                } else {
                    None
                };

                let hit = normalize_judge_width(
                    rn.judge_size,
                    rn.judge_area,
                    rn.size,
                    &note_ptr,
                    opts,
                    &mut report,
                );

                let feedback_sound = rn.hitsound.as_deref().and_then(|hs| {
                    let hs = hs.trim();
                    if hs.is_empty() {
                        return None;
                    }
                    let id = registered_hitsounds
                        .entry(hs.to_string())
                        .or_insert_with(|| {
                            let aid = sanitize_id("hs_", hs);
                            let rel = normalize_subdir_asset_path("assets/audio", hs, "hitsound.ogg");
                            source_asset_map.insert(rel.clone(), hs.to_string());
                            assets.insert(
                                aid.clone(),
                                AssetSpec {
                                    kind: AssetKind::Audio,
                                    path: rel,
                                    inputs: BTreeMap::new(),
                                },
                            );
                            aid
                        })
                        .clone();
                    Some(Source::Const(id))
                });

                let feedback = FeedbackSpec {
                    sound: feedback_sound,
                    gain: None,
                    visual: None,
                    z_index: rn
                        .z_index_hit_effects
                        .map(|z| PNumber::Source(Source::Const(z))),
                    tint: rn
                        .tint_hit_effects
                        .map(|c| PColor::Source(Source::Const(srgb255_to_linear(c, 1.0)))),
                };

                let mut note_masks = Vec::new();
                if let Some(ref clip_name) = line_clip_shape {
                    note_masks.push(MaskSpec::Clip {
                        region: Source::Const(RegionLiteral {
                            shape: clip_name.clone(),
                            space: Some(rail_id.clone()),
                        }),
                        invert: None,
                    });
                }

                let is_below = rn.above != 1;
                let mut note_vis_exprs: Vec<String> = Vec::new();
                if let Some(ref av) = alpha_var {
                    note_vis_exprs.push(format!("vars.{av} >= 0"));
                }
                if rl.is_cover != 0 && (line_has_neg_speed || rn.speed < 0.0 || rn.y_offset < 0.0) {
                    if note_type == NoteType::Hold {
                        let (cover_shape, vis_cond) = if is_below {
                            used_cover_below = true;
                            ("rpe_cover_below", "distance <= 0")
                        } else {
                            used_cover_above = true;
                            ("rpe_cover_above", "distance >= 0")
                        };
                        note_masks.push(MaskSpec::Clip {
                            region: Source::Expr(format!(
                                "if({vis_cond}, place(shapes.rpe_plane, node.{rail_id}.world), place(shapes.{cover_shape}, node.{rail_id}.world))"
                            )),
                            invert: None,
                        });
                    } else {
                        let expr = if is_below {
                            "(deltaBeat <= 0 || distance <= 1)"
                        } else {
                            "(deltaBeat <= 0 || distance >= -1)"
                        };
                        note_vis_exprs.push(expr.to_string());
                    }
                }
                let note_visible = if is_attached_ui {
                    Some(Source::Const(false))
                } else if note_vis_exprs.is_empty() {
                    None
                } else {
                    Some(Source::Expr(note_vis_exprs.join(" && ")))
                };

                let speed_sign = if is_below { -1.0 } else { 1.0 };
                let note_mult = speed_sign * rn.speed;
                let note_off = speed_sign * rn.y_offset * rn.speed;

                let note_alpha = (rn.alpha / 255.0).clamp(0.0, 1.0);
                let note_opacity = if (note_alpha - 1.0).abs() > 1e-6 {
                    Some(PNumber::Source(Source::Const(note_alpha)))
                } else {
                    None
                };
                let note_tint = rn
                    .tint
                    .map(|c| PColor::Source(Source::Const(srgb255_to_linear(c, 1.0))));
                let scale_y = if is_below { -1.0 } else { 1.0 };
                let note_scale = if (rn.size - 1.0).abs() > 1e-6 || is_below {
                    Some(PVec2::Source(Vec2Source::Const([rn.size, scale_y])))
                } else {
                    None
                };
                let note_pos = if rn.position_x.abs() > 1e-9 {
                    Some(PVec2::Source(Vec2Source::Split {
                        x: Box::new(PNumber::Source(Source::Expr(format!(
                            "{} * vars.rpe_x_scale",
                            rn.position_x
                        )))),
                        y: Box::new(PNumber::Source(Source::Const(0.0))),
                    }))
                } else {
                    None
                };

                let mut tags = Vec::new();
                if needs_plain_note_tag && note_type != NoteType::Hold {
                    tags.push(line_plain_note_tag.clone());
                }
                if needs_hold_alpha_tag && note_type == NoteType::Hold {
                    tags.push(line_hold_note_tag.clone());
                }
                if needs_scale_note_tag {
                    tags.push(line_scale_note_tag.clone());
                }

                nodes.push(NodeSpec {
                    id: format!("n_{line_idx}_{n_idx}"),
                    parent: Some(rail_id.clone()),
                    tags,
                    transform: TransformSpec {
                        position: note_pos,
                        scale: note_scale,
                        ..Default::default()
                    },
                    z_index: rn.z_index.map(|z| PNumber::Source(Source::Const(z))),
                    visible: note_visible,
                    opacity: note_opacity,
                    tint: note_tint,
                    masks: note_masks,
                    effects: Vec::new(),
                    start: note_start,
                    end: None,
                    kind: NodeKindSpec::Note {
                        note_type: note_type.as_str().to_string(),
                        at,
                        until,
                        scroll: Some(scroll_id.clone()),
                        multiplier: Some(PNumber::Source(Source::Const(note_mult))),
                        offset: if note_off.abs() > 1e-9 {
                            Some(PNumber::Source(Source::Const(note_off)))
                        } else {
                            None
                        },
                        skin: None,
                        playable,
                        hit,
                        feedback,
                        extra: BTreeMap::new(),
                    },
                });
            }
        }
    }

    if used_cover_above {
        shapes.insert(
            "rpe_cover_above".to_string(),
            ShapeSpec {
                transform: TransformSpec::default(),
                kind: ShapeKindSpec::HalfPlane {
                    normal: PVec2::Source(Vec2Source::Const([0.0, 1.0])),
                    offset: PNumber::Source(Source::Const(0.0)),
                    edge: EdgeKind::Closed,
                },
            },
        );
    }
    if used_cover_below {
        shapes.insert(
            "rpe_cover_below".to_string(),
            ShapeSpec {
                transform: TransformSpec::default(),
                kind: ShapeKindSpec::HalfPlane {
                    normal: PVec2::Source(Vec2Source::Const([0.0, -1.0])),
                    offset: PNumber::Source(Source::Const(0.0)),
                    edge: EdgeKind::Closed,
                },
            },
        );
    }

    // 4. Translate `extra.json` videos and effects.
    if let Some(ex) = raw_extra {
        let (extra_timeline, extra_use_beat) =
            match parse_extra_bpm_changes(ex.bpm.as_ref()) {
                ExtraBpmParse::Absent => (global_timeline.clone(), true),
                ExtraBpmParse::Invalid => {
                    report.push(
                        DiagSeverity::Warning,
                        "extra-bpm-invalid",
                        "/extra/bpm",
                        "extra.json contains a malformed BPM table; falling back to chart BPMList",
                    );
                    (global_timeline.clone(), true)
                }
                ExtraBpmParse::Valid(changes) => {
                    if tempo_changes_equivalent(&changes, &global_tempo_changes) {
                        (global_timeline.clone(), true)
                    } else if let Ok(tm) = TempoMap::new(&changes, playless_core::MusicTime::ZERO) {
                        report.push(
                            DiagSeverity::Info,
                            "extra-bpm",
                            "/extra/bpm",
                            format!(
                                "extra.json provides independent BPM table ({} entries); converted to audio seconds on global clock",
                                changes.len()
                            ),
                        );
                        (
                            MusicalTimeline::new(tm, MeterMap::default(), Vec::new()),
                            false,
                        )
                    } else {
                        report.push(
                            DiagSeverity::Warning,
                            "extra-bpm-invalid",
                            "/extra/bpm",
                            "extra.json contains a malformed BPM table; falling back to chart BPMList",
                        );
                        (global_timeline.clone(), true)
                    }
                }
            };

        for (v_idx, v_val) in ex.videos.iter().enumerate() {
            let Ok(rv) = serde_json::from_value::<RawExtraVideo>(v_val.clone()) else {
                continue;
            };
            if rv.path.trim().is_empty() {
                continue;
            }
            report.source_video_count += 1;
            let vid_asset_id = format!("video_{v_idx}");
            let vid_rel = normalize_subdir_asset_path("assets/video", &rv.path, "video.mp4");
            source_asset_map.insert(vid_rel.clone(), rv.path.trim().to_string());
            assets.insert(
                vid_asset_id.clone(),
                AssetSpec {
                    kind: AssetKind::Video,
                    path: vid_rel,
                    inputs: BTreeMap::new(),
                },
            );
            let start_beat = triple_to_beat(rv.time);
            let start_ns = extra_timeline
                .tempo_map()
                .beat_to_time(start_beat)
                .as_nanos()
                + origin_ns;
            let start_spec = if extra_use_beat {
                TimeSpec::Beat(start_beat)
            } else {
                TimeSpec::AudioNs(start_ns)
            };
            let fit = match rv.scale.as_deref().unwrap_or("cropCenter") {
                "inside" => MediaFit::Contain,
                "fit" => MediaFit::Stretch,
                _ => MediaFit::Cover,
            };

            let vid_node_id = format!("video_node_{v_idx}");
            let mut v_pos = None;
            let mut v_rot = None;
            let mut v_scale = None;
            let mut v_visible = None;
            let mut v_masks: Vec<MaskSpec> = Vec::new();
            let raw_vid_alpha = rv.alpha.as_ref().and_then(|v| {
                extract_effect_number(
                    v,
                    &extra_timeline,
                    &bpm_knots,
                    extra_use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                )
            });
            let raw_vid_dim = rv.dim.as_ref().and_then(|v| {
                extract_effect_number(
                    v,
                    &extra_timeline,
                    &bpm_knots,
                    extra_use_beat,
                    origin_sec,
                    1.0,
                    0.0,
                )
            });
            let mut v_opacity = raw_vid_alpha.clone();
            let mut line_tint_expr: Option<String> = None;

            if let Some(att) = rv.attach.as_ref()
                && let Some(line_i) = att.line
                && line_i >= 0
                && (line_i as usize) < raw.judge_line_list.len()
            {
                let li = line_i as usize;
                let lm = &line_meta[li];
                let rail_ref = format!("line_{line_i}_rail");
                let ink_ref = format!("line_{line_i}_ink");
                let fx = att.position_x_factor.unwrap_or(1.0);
                let fy = att.position_y_factor.unwrap_or(1.0);
                let fr = att.rotation_factor.unwrap_or(1.0);
                let fa = att.alpha_factor.unwrap_or(1.0);
                let ft = att.tint_factor.unwrap_or(1.0);

                if let Some(ref av) = lm.alpha_var {
                    v_visible = Some(Source::Expr(format!("vars.{av} >= 0")));
                }
                if fx.abs() > 1e-9 || fy.abs() > 1e-9 {
                    v_pos = Some(PVec2::Source(Vec2Source::Expr(format!(
                        "node.{rail_ref}.worldPivot * vec2({fx}, {fy})"
                    ))));
                }
                if fr.abs() > 1e-9 {
                    v_rot = Some(PNumber::Source(Source::Expr(format!(
                        "node.{rail_ref}.worldRotation * {fr}"
                    ))));
                }
                // Match PhiZone-player & Phira: when `video.alpha` is explicitly supplied in
                // `extra.json` (number or event track), it overrides attached line alpha.
                if fa.abs() > 1e-9 && raw_vid_alpha.is_none() {
                    let line_a_expr = format!("clamp(lerp(1, node.{ink_ref}.opacity, {fa}), 0, 1)");
                    v_opacity = Some(PNumber::Source(Source::Expr(line_a_expr)));
                }
                if ft.abs() > 1e-9
                    && (lm.has_color_events || (!lm.has_custom_tex && lm.appearance_on_attach == 2))
                {
                    if (ft - 1.0).abs() <= 1e-9 {
                        line_tint_expr = Some(format!("node.{ink_ref}.tint"));
                    } else {
                        vars.entry("rpe_white".to_string()).or_insert_with(|| {
                            TypedProperty::Color(PColor::Source(Source::Const(LinearColor::WHITE)))
                        });
                        line_tint_expr = Some(format!(
                            "lerp(vars.rpe_white, node.{ink_ref}.tint, {ft})"
                        ));
                    }
                }

                let sxm = att.scale_x_mode.unwrap_or(0);
                let sym = att.scale_y_mode.unwrap_or(0);
                let sx_expr = lm
                    .scale_x_var
                    .as_deref()
                    .map(|v| format!("vars.{v}"))
                    .unwrap_or_else(|| "1".to_string());
                let sy_expr = lm
                    .scale_y_var
                    .as_deref()
                    .map(|v| format!("vars.{v}"))
                    .unwrap_or_else(|| "1".to_string());

                if sxm != 0 || sym != 0 {
                    let vx_scale = match sxm {
                        1 => sx_expr.clone(),
                        2 | 3 => format!("if({sx_expr} < 0, -1, 1)"),
                        _ => "1".to_string(),
                    };
                    let vy_scale = match sym {
                        1 => sy_expr.clone(),
                        2 => format!("if({sy_expr} < 0, -1, 1)"),
                        _ => "1".to_string(),
                    };
                    if vx_scale != "1" || vy_scale != "1" {
                        v_scale = Some(PVec2::Source(Vec2Source::Expr(format!(
                            "vec2({vx_scale}, {vy_scale})"
                        ))));
                    }
                }

                if sxm == 2 || sxm == 3 {
                    let sname = format!("video_{v_idx}_clip_x");
                    let hw_expr = if sxm == 2 {
                        let half_w = 0.5 * lm.base_w_rpe;
                        format!("abs({sx_expr}) * {half_w} * vars.rpe_x_scale")
                    } else {
                        format!("abs({sx_expr}) * stage.width * 0.5")
                    };
                    shapes.insert(
                        sname.clone(),
                        ShapeSpec {
                            transform: TransformSpec::default(),
                            kind: ShapeKindSpec::Strip {
                                axis: Axis::X,
                                half_width: PNumber::Source(Source::Expr(hw_expr)),
                                edge: EdgeKind::Closed,
                            },
                        },
                    );
                    v_masks.push(MaskSpec::Clip {
                        region: Source::Const(RegionLiteral {
                            shape: sname,
                            space: None,
                        }),
                        invert: None,
                    });
                }
                if sym == 2 {
                    let sname = format!("video_{v_idx}_clip_y");
                    shapes.insert(
                        sname.clone(),
                        ShapeSpec {
                            transform: TransformSpec::default(),
                            kind: ShapeKindSpec::Strip {
                                axis: Axis::Y,
                                half_width: PNumber::Source(Source::Expr(format!(
                                    "abs({sy_expr}) * stage.height * 0.5"
                                ))),
                                edge: EdgeKind::Closed,
                            },
                        },
                    );
                    v_masks.push(MaskSpec::Clip {
                        region: Source::Const(RegionLiteral {
                            shape: sname,
                            space: None,
                        }),
                        invert: None,
                    });
                }
            }

            let v_tint = match (raw_vid_dim, line_tint_expr) {
                (None, None) => None,
                (None, Some(lt)) => Some(PColor::Source(Source::Expr(lt))),
                (Some(PNumber::Source(Source::Const(d))), None) => {
                    let d_clamped = d.clamp(0.0, 1.0);
                    if d_clamped <= 1e-6 {
                        None
                    } else {
                        let v = (1.0 - d_clamped) * 255.0;
                        Some(PColor::Source(Source::Const(srgb255_to_linear(
                            [v, v, v],
                            1.0,
                        ))))
                    }
                }
                (Some(dim_num), base_lt) => {
                    vars.entry("rpe_black".to_string()).or_insert_with(|| {
                        TypedProperty::Color(PColor::Source(Source::Const(LinearColor {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        })))
                    });
                    let base_expr = match base_lt {
                        Some(lt) => lt,
                        None => {
                            vars.entry("rpe_white".to_string()).or_insert_with(|| {
                                TypedProperty::Color(PColor::Source(Source::Const(
                                    LinearColor::WHITE,
                                )))
                            });
                            "vars.rpe_white".to_string()
                        }
                    };
                    let dim_var = format!("video_{v_idx}_dim");
                    vars.insert(dim_var.clone(), TypedProperty::Number(dim_num));
                    Some(PColor::Source(Source::Expr(format!(
                        "lerp(vars.rpe_black, {base_expr}, clamp(1 - vars.{dim_var}, 0, 1))"
                    ))))
                }
            };

            nodes.push(NodeSpec {
                id: vid_node_id,
                parent: None,
                tags: Vec::new(),
                transform: TransformSpec {
                    position: v_pos,
                    rotation: v_rot,
                    scale: v_scale,
                    ..Default::default()
                },
                z_index: Some(PNumber::Source(Source::Const(rv.z_index.unwrap_or(1.0)))),
                visible: v_visible,
                opacity: v_opacity,
                tint: v_tint,
                masks: v_masks,
                effects: Vec::new(),
                start: Some(start_spec),
                end: None,
                kind: NodeKindSpec::Video {
                    source: vid_asset_id,
                    size: PVec2::Source(Vec2Source::Expr(
                        "vec2(stage.width, stage.height)".to_string(),
                    )),
                    fit,
                    playback: PlaybackSpec {
                        speed: None,
                        progress: None,
                        loop_playback: Some(false),
                        offset_ns: 0,
                    },
                },
            });
        }

        // Effects: ALL 10 Phira built-in shaders + valid custom GLSL shaders transpiled to WGSL.
        let mut active_ranges: Vec<(f64, f64, i64, i64)> = Vec::new();
        for (e_idx, ef) in ex.effects.iter().enumerate() {
            report.source_effect_count += 1;
            let eff_ptr = format!("/extra/effects/{e_idx}");
            let start_beat = triple_to_beat(ef.start);
            let end_beat = triple_to_beat(ef.end).max(start_beat);
            let start_ns = extra_timeline
                .tempo_map()
                .beat_to_time(start_beat)
                .as_nanos()
                + origin_ns;
            let end_ns = (extra_timeline
                .tempo_map()
                .beat_to_time(end_beat)
                .as_nanos()
                + origin_ns)
                .max(start_ns);
            let start_sec = start_ns as f64 * 1e-9;
            let end_sec = end_ns as f64 * 1e-9;

            // Detect overlapping parameter segments.
            for (var_name, val) in &ef.vars {
                if let Some(arr) = val.as_array() {
                    let mut segs: Vec<(f64, f64)> = Vec::new();
                    for item in arr {
                        if let Ok(fe) = serde_json::from_value::<RawFloatEvent>(item.clone()) {
                            let s = extra_timeline
                                .tempo_map()
                                .beat_to_time(triple_to_beat(fe.start_time))
                                .as_secs_f64();
                            let e = extra_timeline
                                .tempo_map()
                                .beat_to_time(triple_to_beat(fe.end_time))
                                .as_secs_f64();
                            segs.push((s, e));
                        }
                    }
                    let mut overlaps = 0_usize;
                    for w in segs.windows(2) {
                        if w[1].0 < w[0].1 - 1e-6 {
                            overlaps += 1;
                        }
                    }
                    if overlaps > 0 {
                        report.push(
                            DiagSeverity::Warning,
                            "effect-var-overlap",
                            format!("{eff_ptr}/vars/{var_name}"),
                            format!(
                                "shader `{}` var `{var_name}` has {overlaps} overlapping event segment(s); resolved by last-writer-wins keyframes",
                                ef.shader
                            ),
                        );
                    }
                }
            }

            let range = if ef.global {
                None
            } else if let Some(tr) = &ef.target_range {
                let lo = tr.min_z_index.unwrap_or(-10_000.0);
                let hi = tr.max_z_index.unwrap_or(8.0);
                if tr.exclusive {
                    report.push(
                        DiagSeverity::Info,
                        "effect-exclusive",
                        format!("{eff_ptr}/targetRange/exclusive"),
                        "RPE exclusive targetRange flag is resolved at import time and not emitted on native adjustment nodes",
                    );
                }
                if hi > lo { Some([lo, hi]) } else { None }
            } else {
                Some([-10_000.0, 8.0])
            };

            if let Some([lo, hi]) = range {
                let crosses = active_ranges.iter().any(|&(a, b, sa, ea)| {
                    let time_overlap = !(ea <= start_ns || end_ns <= sa);
                    time_overlap && ((a < lo && lo < b && b < hi) || (lo < a && a < hi && hi < b))
                });
                if crosses {
                    report.push(
                        DiagSeverity::Warning,
                        "effect-partial-crossing",
                        format!("{eff_ptr}/targetRange"),
                        format!(
                            "effect `{}` range [{lo}, {hi}) partially crosses an earlier concurrent range; skipped to preserve non-crossing invariant",
                            ef.shader
                        ),
                    );
                    continue;
                }
            }

            let (start_spec, end_spec) = if extra_use_beat {
                (TimeSpec::Beat(start_beat), TimeSpec::Beat(end_beat))
            } else {
                (TimeSpec::AudioNs(start_ns), TimeSpec::AudioNs(end_ns))
            };
            let adj_z = if ef.global {
                9.0 + (e_idx as f64) * 1e-4
            } else {
                let hi = range.map(|r| r[1]).unwrap_or(8.0);
                (hi - 0.1) + (e_idx as f64) * 1e-4
            };

            if let Some(builtin) = lookup_phira_builtin_shader(&ef.shader) {
                report.source_builtin_effect_count += 1;
                let shader_key = format!("builtin:{}", builtin.slug);
                let asset_id = if let Some((id, _)) = registered_shaders.get(&shader_key) {
                    id.clone()
                } else {
                    let id = format!("shader_phira_{}", builtin.slug);
                    let rel = format!("assets/shaders/phira_{}.wgsl", builtin.slug);
                    generated_assets.insert(rel.clone(), builtin.wgsl.as_bytes().to_vec());
                    assets.insert(
                        id.clone(),
                        AssetSpec {
                            kind: AssetKind::Shader,
                            path: rel,
                            inputs: phira_builtin_shader_inputs(builtin.slug),
                        },
                    );
                    registered_shaders.insert(shader_key, (id.clone(), None));
                    id
                };

                let params = map_phira_builtin_params(
                    builtin.slug,
                    &ef.vars,
                    &extra_timeline,
                    &bpm_knots,
                    extra_use_beat,
                    origin_sec,
                );
                if let Some([lo, hi]) = range {
                    active_ranges.push((lo, hi, start_ns, end_ns));
                }
                nodes.push(NodeSpec {
                    id: format!("fx_{e_idx}_{}", builtin.slug),
                    parent: None,
                    tags: Vec::new(),
                    transform: TransformSpec::default(),
                    z_index: Some(PNumber::Source(Source::Const(adj_z))),
                    visible: None,
                    opacity: None,
                    tint: None,
                    masks: Vec::new(),
                    effects: vec![EffectSpec {
                        shader: asset_id,
                        fallback: EffectFallback::Bypass,
                        start: Some(start_spec.clone()),
                        end: Some(end_spec.clone()),
                        enabled: None,
                        params,
                    }],
                    start: Some(start_spec),
                    end: Some(end_spec),
                    kind: NodeKindSpec::Adjustment { range },
                });
            } else {
                report.source_custom_glsl_count += 1;
                let raw_name = ef.shader.trim().trim_start_matches('/');
                let shader_key = format!("custom:{}", raw_name.to_ascii_lowercase());
                let compiled_entry = if let Some(existing) = registered_shaders.get(&shader_key) {
                    existing.1.as_ref().map(|c| (existing.0.clone(), c.clone()))
                } else if let Some(bytes) =
                    source_files.and_then(|files| lookup_source_file(files, raw_name))
                {
                    match std::str::from_utf8(bytes)
                        .map_err(|e| ModeError(format!("invalid UTF-8: {e}")))
                        .and_then(compile_rpe_glsl_shader)
                    {
                        Ok(compiled_sh) => {
                            let stem = raw_name
                                .rsplit('/')
                                .next()
                                .unwrap_or(raw_name)
                                .trim_end_matches(".glsl")
                                .trim_end_matches(".frag")
                                .trim_end_matches(".fsh");
                            let id = sanitize_id("shader_", stem);
                            let rel = format!("assets/shaders/{}.wgsl", sanitize_id("", stem));
                            generated_assets
                                .insert(rel.clone(), compiled_sh.wgsl.as_bytes().to_vec());
                            assets.insert(
                                id.clone(),
                                AssetSpec {
                                    kind: AssetKind::Shader,
                                    path: rel,
                                    inputs: custom_shader_inputs(&compiled_sh),
                                },
                            );
                            registered_shaders
                                .insert(shader_key.clone(), (id.clone(), Some(compiled_sh.clone())));
                            Some((id, compiled_sh))
                        }
                        Err(err) => {
                            registered_shaders.insert(shader_key.clone(), (String::new(), None));
                            report.push(
                                DiagSeverity::Unsupported,
                                "custom-glsl-error",
                                format!("{eff_ptr}/shader"),
                                format!(
                                    "custom GLSL shader `{}` ({start_sec:.3}s..{end_sec:.3}s) failed strict transpilation/validation: {}",
                                    ef.shader, err.0
                                ),
                            );
                            None
                        }
                    }
                } else {
                    report.push(
                        DiagSeverity::Unsupported,
                        "custom-glsl-shader",
                        format!("{eff_ptr}/shader"),
                        format!(
                            "custom GLSL shader `{}` ({start_sec:.3}s..{end_sec:.3}s) source file not provided for WGSL transpilation",
                            ef.shader
                        ),
                    );
                    None
                };

                let Some((asset_id, compiled_sh)) = compiled_entry else {
                    continue;
                };
                report.migrated_custom_glsl_count += 1;
                let params = map_custom_glsl_params(
                    &compiled_sh,
                    &ef.vars,
                    &extra_timeline,
                    &bpm_knots,
                    extra_use_beat,
                    origin_sec,
                );
                if let Some([lo, hi]) = range {
                    active_ranges.push((lo, hi, start_ns, end_ns));
                }
                nodes.push(NodeSpec {
                    id: format!("fx_{e_idx}_{}", sanitize_id("", raw_name)),
                    parent: None,
                    tags: Vec::new(),
                    transform: TransformSpec::default(),
                    z_index: Some(PNumber::Source(Source::Const(adj_z))),
                    visible: None,
                    opacity: None,
                    tint: None,
                    masks: Vec::new(),
                    effects: vec![EffectSpec {
                        shader: asset_id,
                        fallback: EffectFallback::Bypass,
                        start: Some(start_spec.clone()),
                        end: Some(end_spec.clone()),
                        enabled: None,
                        params,
                    }],
                    start: Some(start_spec),
                    end: Some(end_spec),
                    kind: NodeKindSpec::Adjustment { range },
                });
            }
        }
    }

    let project = PzcProject {
        format: PZC_FORMAT_VERSION.to_string(),
        mode: phigros_mode_spec_v1(),
        requires: Vec::new(),
        mode_config: None,
        music: "music".to_string(),
        meta: MetaSpec {
            title: (!raw.meta.name.trim().is_empty()).then(|| raw.meta.name.clone()),
            artist: (!raw.meta.composer.trim().is_empty()).then(|| raw.meta.composer.clone()),
            authors: if raw.meta.charter.trim().is_empty() {
                Vec::new()
            } else {
                vec![raw.meta.charter.clone()]
            },
            level: (!raw.meta.level.trim().is_empty()).then(|| raw.meta.level.clone()),
            cover: cover_id,
        },
        stage: StageSpec {
            design: [RPE_DESIGN_WIDTH, RPE_DESIGN_HEIGHT],
            aspect: StageAspectSpec::Continuous {
                min: Source::Const(1.0),
                max: Source::Const(16.0 / 9.0),
            },
        },
        timing: TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec {
                    beat: Beat::ZERO,
                    audio_ns: origin_ns,
                },
                points: tempo_points,
                pauses: Vec::new(),
                warps: Vec::new(),
            },
            source_rate: None,
            meter: Vec::new(),
            grids: BTreeMap::new(),
            display: None,
        },
        assets,
        shapes,
        scrolls,
        vars,
        nodes,
        animators,
        events: Vec::new(),
        rules: RulesSpec::default(),
    };

    let compiled = compile_project(project.clone())
        .map_err(|d| ModeError(format!("migrated pzc/1 project failed compilation: {d}")))?;

    Ok(RpeMigratedChart {
        project,
        compiled,
        report,
        generated_assets,
        source_asset_map,
    })
}

/// Migrates an extracted [`RpeBundle`] into a self-contained `.pzp` (`pzp/1`) package archive,
/// Migrates an [`RpeBundle`] into an in-memory [`crate::pzc::PzcBundle`] ready for
/// [`NativePhigrosMode::from_bundle`] and [`crate::apply_pzc_bundle_assets`].
///
/// When `include_video_bytes` is `false` (for streaming web/mobile video hosts), video files
/// are omitted from `PzcBundle.files` so hosts can stream them from `bundle.video_sources`.
pub fn migrate_rpe_bundle_to_pzc_bundle(
    bundle: &RpeBundle,
    opts: &RpeMigrateOptions,
    max_texture_dim: Option<u32>,
    include_video_bytes: bool,
) -> Result<(crate::pzc::PzcBundle, RpeMigratedChart), ModeError> {
    let (migrated, package_files, chart_json, content_hash) =
        collect_migrated_rpe_bundle(bundle, opts, max_texture_dim, include_video_bytes)?;
    let pzc_bundle = crate::pzc::PzcBundle {
        source_label: bundle
            .title_override
            .clone()
            .or_else(|| migrated.project.meta.title.clone())
            .unwrap_or_else(|| "migrated-rpe".to_string()),
        chart_id: Some("main".to_string()),
        entry_json: chart_json,
        project: migrated.project.clone(),
        files: package_files,
        content_hash,
    };
    Ok((pzc_bundle, migrated))
}

fn collect_migrated_rpe_bundle(
    bundle: &RpeBundle,
    opts: &RpeMigrateOptions,
    max_texture_dim: Option<u32>,
    include_video_bytes: bool,
) -> Result<(RpeMigratedChart, BTreeMap<String, Vec<u8>>, String, [u8; 32]), ModeError> {
    let mut source_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    if let Some((name, bytes)) = &bundle.audio {
        source_files.insert(name.clone(), bytes.clone());
    }
    if let Some((name, bytes)) = &bundle.illustration {
        source_files.insert(name.clone(), bytes.clone());
    }
    for (k, v) in &bundle.line_textures {
        source_files.insert(k.clone(), v.clone());
    }
    for (k, v) in &bundle.custom_hitsounds {
        source_files.insert(k.clone(), v.clone());
    }
    for (k, v) in &bundle.custom_fonts {
        source_files.insert(k.clone(), v.clone());
    }
    for (k, v) in &bundle.custom_shaders {
        source_files.insert(k.clone(), v.as_bytes().to_vec());
    }

    let mut migrated = migrate_rpe_to_pzc_with_files(
        &bundle.chart_json,
        bundle.extra_json.as_deref(),
        Some(&source_files),
        opts,
    )?;

    if let Some(t) = &bundle.title_override
        && migrated.project.meta.title.is_none()
    {
        migrated.project.meta.title = Some(t.clone());
    }
    if let Some(l) = &bundle.level_override
        && migrated.project.meta.level.is_none()
    {
        migrated.project.meta.level = Some(l.clone());
    }
    if migrated.project.meta.cover.is_none()
        && let Some((illus_name, _)) = &bundle.illustration
    {
        let cover_path = normalize_subdir_asset_path("assets/images", illus_name, "cover.png");
        migrated
            .source_asset_map
            .insert(cover_path.clone(), illus_name.clone());
        migrated.project.assets.insert(
            "cover".to_string(),
            AssetSpec {
                kind: AssetKind::Image,
                path: cover_path,
                inputs: BTreeMap::new(),
            },
        );
        migrated.project.meta.cover = Some("cover".to_string());
    }

    // Collect every referenced asset into package_files, fixing image extensions and resizing if requested.
    let mut package_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let asset_ids: Vec<String> = migrated.project.assets.keys().cloned().collect();

    for aid in asset_ids {
        let (kind, cur_path) = {
            let spec = &migrated.project.assets[&aid];
            (spec.kind, spec.path.clone())
        };
        if let Some(gen_bytes) = migrated.generated_assets.get(&cur_path) {
            package_files.insert(cur_path, gen_bytes.clone());
            continue;
        }
        let orig_name = migrated
            .source_asset_map
            .get(&cur_path)
            .cloned()
            .unwrap_or_else(|| cur_path.clone());

        let raw_bytes: Option<Vec<u8>> = match kind {
            AssetKind::Audio => {
                if aid == "music" {
                    bundle
                        .audio
                        .as_ref()
                        .map(|(_, b)| b.clone())
                        .or_else(|| lookup_source_file(&source_files, &orig_name).map(|b| b.to_vec()))
                } else {
                    lookup_source_file(&source_files, &orig_name).map(|b| b.to_vec())
                }
            }
            AssetKind::Image => {
                if aid == "cover" {
                    bundle
                        .illustration
                        .as_ref()
                        .map(|(_, b)| b.clone())
                        .or_else(|| lookup_source_file(&source_files, &orig_name).map(|b| b.to_vec()))
                } else {
                    lookup_source_file(&source_files, &orig_name).map(|b| b.to_vec())
                }
            }
            AssetKind::Font | AssetKind::Shader => {
                lookup_source_file(&source_files, &orig_name).map(|b| b.to_vec())
            }
            AssetKind::Video => {
                if !include_video_bytes {
                    None
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let norm_orig = orig_name.trim().replace('\\', "/");
                        let norm_stripped = norm_orig.trim_start_matches('/');
                        let found_vs = bundle.video_sources.get(norm_stripped).or_else(|| {
                            bundle
                                .video_sources
                                .iter()
                                .find(|(k, _)| {
                                    k.eq_ignore_ascii_case(norm_stripped)
                                        || k.rsplit('/')
                                            .next()
                                            .is_some_and(|b| b.eq_ignore_ascii_case(norm_stripped))
                                })
                                .map(|(_, v)| v)
                        });
                        found_vs
                            .and_then(|vs| vs.local_path())
                            .and_then(|p| std::fs::read(p).ok())
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        None
                    }
                }
            }
        };

        let Some(mut bytes) = raw_bytes else {
            continue;
        };
        let mut final_path = cur_path.clone();

        if kind == AssetKind::Image {
            // Optional resize for oversized textures (e.g. 7087x9449 -> max 4096).
            if let Some(max_dim) = max_texture_dim
                && let Ok(tex) = TextureData::from_image_bytes(&bytes)
                && let Some(resized) = tex.downscaled_to_max_dim(max_dim)
                && let Ok(png) = resized.encode_png()
            {
                migrated.report.push(
                    DiagSeverity::Info,
                    "texture-downscaled",
                    format!("/assets/{aid}"),
                    format!(
                        "downscaled oversized image `{orig_name}` from {}x{} to {}x{}",
                        tex.width, tex.height, resized.width, resized.height
                    ),
                );
                bytes = png;
                final_path = replace_extension(&final_path, "png");
            } else if inspect_image_header(&final_path, &bytes).is_err()
                && let Some(correct_ext) = sniff_image_extension(&bytes)
            {
                // Normalize mismatched extension (e.g. PNG bytes stored with `.JPG` extension).
                let fixed = replace_extension(&final_path, correct_ext);
                migrated.report.push(
                    DiagSeverity::Info,
                    "image-ext-normalized",
                    format!("/assets/{aid}"),
                    format!(
                        "normalized mismatched image extension `{final_path}` -> `{fixed}` (actual format: {correct_ext})"
                    ),
                );
                final_path = fixed;
            }
        }

        if final_path != cur_path {
            if let Some(spec) = migrated.project.assets.get_mut(&aid) {
                spec.path = final_path.clone();
            }
        }
        package_files.insert(final_path, bytes);
    }

    // Recompile after any path/meta updates, then compute deterministic content hash.
    migrated.compiled = compile_project(migrated.project.clone())
        .map_err(|d| ModeError(format!("pzc/1 recompile failed: {d}")))?;
    let chart_json = migrated
        .project
        .to_json_pretty()
        .map_err(|d| ModeError(format!("pzc/1 serialize failed: {d}")))?;
    let ordered_assets: Vec<(&str, &str, &[u8])> = migrated
        .project
        .assets
        .iter()
        .filter_map(|(aid, spec)| {
            package_files
                .get(&spec.path)
                .map(|b| (aid.as_str(), spec.path.as_str(), b.as_slice()))
        })
        .collect();
    let content_hash = compute_chart_content_hash(&chart_json, ordered_assets);
    Ok((migrated, package_files, chart_json, content_hash))
}

/// Migrates an [`RpeBundle`] and packs it into a complete `.pzp` archive (`pzp/1`),
/// normalizing mismatched image extensions (e.g. PNG bytes stored under `.JPG`), optionally
/// downscaling oversized textures to `max_texture_dim`, and computing `capabilities`, `budgets`,
/// and `integrity.json`.
pub fn pack_rpe_bundle_to_pzp(
    bundle: &RpeBundle,
    opts: &RpeMigrateOptions,
    max_texture_dim: Option<u32>,
) -> Result<(Vec<u8>, RpeMigratedChart), ModeError> {
    let (migrated, package_files, chart_json, content_hash) =
        collect_migrated_rpe_bundle(bundle, opts, max_texture_dim, true)?;
    let (capabilities, budgets) =
        analyze_chart_capabilities_and_budgets(&migrated.compiled, &package_files)
            .map_err(|d| ModeError(format!("pzc/1 capability/budget analysis failed: {d}")))?;

    let title = migrated
        .project
        .meta
        .title
        .clone()
        .unwrap_or_else(|| "Untitled".to_string());
    let artist = migrated.project.meta.artist.clone().unwrap_or_default();
    let level = migrated
        .project
        .meta
        .level
        .clone()
        .unwrap_or_else(|| "IN Lv.15".to_string());
    let cover_rel = migrated
        .project
        .meta
        .cover
        .as_deref()
        .and_then(|cid| migrated.project.assets.get(cid))
        .map(|a| a.path.clone());
    let pkg_id = sanitize_id("pkg_", &title).to_ascii_lowercase();

    let song = PzpSongMeta {
        title,
        artist,
        cover: cover_rel,
        preview_audio: migrated.project.assets.get("music").map(|a| a.path.clone()),
        preview_range_ns: None,
    };
    let chart_entry = PzpChartEntry {
        id: "main".to_string(),
        mode: PHIGROS_MODE_SPEC_V1.to_string(),
        format: PZC_FORMAT_VERSION.to_string(),
        entry: "charts/main.pzc.json".to_string(),
        level: Some(level),
        difficulty: None,
        authors: migrated.project.meta.authors.clone(),
        cover: None,
        preview_audio: None,
        preview_range_ns: None,
        mode_meta: None,
        capabilities,
        budgets: Some(budgets),
    };

    let mut builder = PzpBuilder::new(pkg_id, song);
    builder
        .add_chart(chart_entry, chart_json, content_hash)
        .map_err(|e| ModeError(format!("failed adding chart to `.pzp`: {e}")))?;
    for (rel, data) in package_files {
        builder
            .add_file(rel, data)
            .map_err(|e| ModeError(format!("failed adding asset to `.pzp`: {e}")))?;
    }
    let pkg = builder
        .build()
        .map_err(|e| ModeError(format!("failed to finalize `.pzp` package: {e}")))?;
    let pzp_bytes = pkg
        .to_zip_bytes()
        .map_err(|e| ModeError(format!("failed to serialize `.pzp` zip: {e}")))?;

    Ok((pzp_bytes, migrated))
}

fn sniff_image_extension(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        Some("png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        Some("webp")
    } else if bytes.starts_with(b"GIF8") {
        Some("gif")
    } else {
        None
    }
}

fn replace_extension(path: &str, new_ext: &str) -> String {
    if let Some((stem, _)) = path.rsplit_once('.')
        && !stem.ends_with('/')
    {
        return format!("{stem}.{new_ext}");
    }
    format!("{path}.{new_ext}")
}

fn map_phira_builtin_params(
    slug: &str,
    vars: &HashMap<String, Value>,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
) -> BTreeMap<String, TypedProperty> {
    let mut params = BTreeMap::new();
    let get_num = |name: &str, scale: f64, offset: f64| -> Option<TypedProperty> {
        vars.get(name)
            .and_then(|v| {
                extract_effect_number(v, timeline, bpm_knots, use_beat, origin_sec, scale, offset)
            })
            .map(TypedProperty::Number)
    };
    let get_center = |params: &mut BTreeMap<String, TypedProperty>| {
        if let Some(cv) = vars.get("center") {
            if let Some((cx, cy)) =
                extract_effect_vec2_split(cv, timeline, bpm_knots, use_beat, origin_sec, true)
            {
                params.insert("centerX".into(), TypedProperty::Number(cx));
                params.insert("centerY".into(), TypedProperty::Number(cy));
            }
        }
        if let Some(p) = get_num("centerX", 1.0, 0.0) {
            params.insert("centerX".into(), p);
        }
        if let Some(p) = get_num("centerY", -1.0, 1.0) {
            params.insert("centerY".into(), p);
        }
    };

    match slug {
        "vignette" => {
            for k in ["strength", "radius", "extend"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
            if let Some(cv) = vars.get("color")
                && let Some(c) =
                    extract_effect_color(cv, timeline, bpm_knots, use_beat, origin_sec)
            {
                params.insert("color".into(), TypedProperty::Color(c));
            }
        }
        "chromatic" => {
            for k in ["shift", "power", "sampleCount"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
        }
        "grayscale" => {
            if let Some(p) = get_num("factor", 1.0, 0.0) {
                params.insert("factor".into(), p);
            }
        }
        "fisheye" => {
            if let Some(p) = get_num("power", 1.0, 0.0) {
                params.insert("power".into(), p);
            }
        }
        "glitch" => {
            for k in ["power", "rate", "speed", "blockCount", "colorRate"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
        }
        "noise" => {
            for k in ["seed", "power"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
        }
        "pixel" | "circle_blur" => {
            if let Some(p) = get_num("size", 1.0, 0.0) {
                params.insert("size".into(), p);
            }
        }
        "radial_blur" => {
            get_center(&mut params);
            for k in ["power", "sampleCount"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
        }
        "shockwave" => {
            get_center(&mut params);
            for k in ["progress", "width", "distortion", "expand"] {
                if let Some(p) = get_num(k, 1.0, 0.0) {
                    params.insert(k.into(), p);
                }
            }
        }
        _ => {}
    }
    params
}

fn map_custom_glsl_params(
    compiled: &CompiledCustomShader,
    vars: &HashMap<String, Value>,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
) -> BTreeMap<String, TypedProperty> {
    let mut params = BTreeMap::new();
    for b in &compiled.layout.bindings {
        let Some(val) = vars.get(&b.name) else {
            continue;
        };
        match b.kind {
            UniformKind::Float => {
                if let Some(p) =
                    extract_effect_number(val, timeline, bpm_knots, use_beat, origin_sec, 1.0, 0.0)
                {
                    params.insert(b.name.clone(), TypedProperty::Number(p));
                }
            }
            UniformKind::Int => {
                if let Some(n) = val.as_i64() {
                    params.insert(b.name.clone(), TypedProperty::Int(PInt::Const(n)));
                } else if let Some(f) = val.as_f64() {
                    params.insert(
                        b.name.clone(),
                        TypedProperty::Int(PInt::Const(f.round() as i64)),
                    );
                }
            }
            UniformKind::Vec2 => {
                if let Some((cx, cy)) =
                    extract_effect_vec2_split(val, timeline, bpm_knots, use_beat, origin_sec, false)
                {
                    params.insert(
                        b.name.clone(),
                        TypedProperty::Vec2(PVec2::Source(Vec2Source::Split {
                            x: Box::new(cx),
                            y: Box::new(cy),
                        })),
                    );
                }
            }
            UniformKind::Vec3 => {
                if let Some(v3) =
                    extract_effect_vecn::<3>(val, timeline, bpm_knots, use_beat, origin_sec)
                {
                    params.insert(b.name.clone(), TypedProperty::Vec3(v3));
                }
            }
            UniformKind::Vec4 => {
                if let Some(v4) =
                    extract_effect_vecn::<4>(val, timeline, bpm_knots, use_beat, origin_sec)
                {
                    params.insert(b.name.clone(), TypedProperty::Vec4(v4));
                }
            }
        }
    }
    params
}

fn extract_effect_number(
    val: &Value,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
    scale: f64,
    offset: f64,
) -> Option<PNumber> {
    if let Some(n) = val.as_f64() {
        return Some(PNumber::Source(Source::Const(n * scale + offset)));
    }
    if let Some(arr) = val.as_array() {
        let mut evs = Vec::new();
        for item in arr {
            if let Ok(fe) = serde_json::from_value::<RawFloatEvent>(item.clone()) {
                evs.push(fe);
            }
        }
        return convert_float_track_to_source(
            &evs, timeline, bpm_knots, use_beat, origin_sec, scale, offset, offset, true,
        )
        .map(PNumber::Source);
    }
    None
}

fn extract_effect_vec2_split(
    val: &Value,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
    flip_y: bool,
) -> Option<(PNumber, PNumber)> {
    let arr = val.as_array()?;
    if arr.len() == 2 && arr.iter().all(Value::is_number) {
        let x = arr[0].as_f64()?;
        let y = arr[1].as_f64()?;
        let fy = if flip_y { 1.0 - y } else { y };
        return Some((
            PNumber::Source(Source::Const(x)),
            PNumber::Source(Source::Const(fy)),
        ));
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(st) = obj.get("start").and_then(Value::as_array) else {
            continue;
        };
        let Some(en) = obj.get("end").and_then(Value::as_array) else {
            continue;
        };
        if st.len() < 2 || en.len() < 2 {
            continue;
        }
        let start_time = parse_triple_opt(obj.get("startTime")).unwrap_or([0, 0, 1]);
        let end_time = parse_triple_opt(obj.get("endTime")).unwrap_or(start_time);
        let easing_type = obj.get("easingType").and_then(Value::as_i64).unwrap_or(1);
        let easing_left = obj.get("easingLeft").and_then(Value::as_f64).unwrap_or(0.0);
        let easing_right = obj
            .get("easingRight")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let bezier = obj.get("bezier").and_then(Value::as_u64).unwrap_or(0) as u8;
        let bezier_points: Option<Vec<f64>> = obj
            .get("bezierPoints")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_f64).collect());
        let (sx, sy) = (st[0].as_f64().unwrap_or(0.0), st[1].as_f64().unwrap_or(0.0));
        let (ex, ey) = (en[0].as_f64().unwrap_or(0.0), en[1].as_f64().unwrap_or(0.0));
        xs.push(RawFloatEvent {
            start_time,
            end_time,
            start: sx,
            end: ex,
            easing_type,
            easing_left,
            easing_right,
            bezier,
            bezier_points: bezier_points.clone(),
        });
        ys.push(RawFloatEvent {
            start_time,
            end_time,
            start: sy,
            end: ey,
            easing_type,
            easing_left,
            easing_right,
            bezier,
            bezier_points,
        });
    }
    if xs.is_empty() {
        return None;
    }
    let px = convert_float_track_to_source(
        &xs, timeline, bpm_knots, use_beat, origin_sec, 1.0, 0.0, 0.0, true,
    )?;
    let (sy_scale, sy_off) = if flip_y { (-1.0, 1.0) } else { (1.0, 0.0) };
    let py = convert_float_track_to_source(
        &ys, timeline, bpm_knots, use_beat, origin_sec, sy_scale, sy_off, sy_off, true,
    )?;
    Some((PNumber::Source(px), PNumber::Source(py)))
}

fn extract_effect_vecn<const N: usize>(
    val: &Value,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
) -> Option<[PNumber; N]> {
    let arr = val.as_array()?;
    if arr.len() >= N && arr.iter().take(N).all(Value::is_number) {
        let mut out = Vec::with_capacity(N);
        for item in arr.iter().take(N) {
            out.push(PNumber::Source(Source::Const(item.as_f64()?)));
        }
        return out.try_into().ok();
    }
    let mut channels: [Vec<RawFloatEvent>; N] = std::array::from_fn(|_| Vec::new());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(st) = obj.get("start").and_then(Value::as_array) else {
            continue;
        };
        let Some(en) = obj.get("end").and_then(Value::as_array) else {
            continue;
        };
        if st.len() < N || en.len() < N {
            continue;
        }
        let start_time = parse_triple_opt(obj.get("startTime")).unwrap_or([0, 0, 1]);
        let end_time = parse_triple_opt(obj.get("endTime")).unwrap_or(start_time);
        let easing_type = obj.get("easingType").and_then(Value::as_i64).unwrap_or(1);
        let easing_left = obj.get("easingLeft").and_then(Value::as_f64).unwrap_or(0.0);
        let easing_right = obj
            .get("easingRight")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let bezier = obj.get("bezier").and_then(Value::as_u64).unwrap_or(0) as u8;
        let bezier_points: Option<Vec<f64>> = obj
            .get("bezierPoints")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_f64).collect());
        for c in 0..N {
            channels[c].push(RawFloatEvent {
                start_time,
                end_time,
                start: st[c].as_f64().unwrap_or(0.0),
                end: en[c].as_f64().unwrap_or(0.0),
                easing_type,
                easing_left,
                easing_right,
                bezier,
                bezier_points: bezier_points.clone(),
            });
        }
    }
    if channels[0].is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(N);
    for ch in &channels {
        let src = convert_float_track_to_source(
            ch, timeline, bpm_knots, use_beat, origin_sec, 1.0, 0.0, 0.0, true,
        )?;
        out.push(PNumber::Source(src));
    }
    out.try_into().ok()
}

fn extract_effect_color(
    val: &Value,
    timeline: &MusicalTimeline,
    bpm_knots: &[Beat],
    use_beat: bool,
    origin_sec: f64,
) -> Option<PColor> {
    let arr = val.as_array()?;
    if arr.len() >= 3 && arr.iter().all(Value::is_number) {
        let c = [
            arr[0].as_f64().unwrap_or(0.0),
            arr[1].as_f64().unwrap_or(0.0),
            arr[2].as_f64().unwrap_or(0.0),
            arr.get(3).and_then(Value::as_f64).unwrap_or(255.0),
        ];
        return Some(PColor::Source(Source::Const(srgb_rgba_any_to_linear(c))));
    }
    let mut evs = Vec::new();
    for item in arr {
        if let Ok(ce) = serde_json::from_value::<RawColorEvent>(item.clone()) {
            evs.push(ce);
        }
    }
    convert_color_events(&evs, timeline, bpm_knots, use_beat, origin_sec)
}

fn parse_triple_opt(v: Option<&Value>) -> Option<[i64; 3]> {
    let a = v?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_i64()?, a[1].as_i64()?, a[2].as_i64()?])
}

/// Normalizes RPE `judgeSize` and `judgeArea`.
fn normalize_judge_width(
    judge_size: Option<f64>,
    judge_area: Option<f64>,
    note_size: f64,
    pointer: &str,
    opts: &RpeMigrateOptions,
    report: &mut RpeMigrationReport,
) -> Option<HitSpec> {
    let chosen: Option<f64> = match (judge_size, judge_area) {
        (None, None) => {
            if opts.default_width_from_note_size && (note_size - 1.0).abs() > 1e-6 {
                report.push(
                    DiagSeverity::Info,
                    "judge-width-default",
                    pointer,
                    format!("defaulting static hit width from note.size={note_size}"),
                );
                Some(note_size)
            } else {
                None
            }
        }
        (Some(s), None) => Some(s),
        (None, Some(a)) => Some(a),
        (Some(s), Some(a)) => {
            if (s - a).abs() <= 1e-6 {
                report.push(
                    DiagSeverity::Info,
                    "judge-width-duplicate",
                    pointer,
                    format!(
                        "both judgeSize={s} and judgeArea={a} present with equal value; applied once as scale=[{s}, 1]"
                    ),
                );
                Some(s)
            } else {
                match opts.conflict_policy {
                    JudgeWidthConflictPolicy::PreferJudgeArea => {
                        report.push(
                            DiagSeverity::Warning,
                            "judge-width-conflict",
                            pointer,
                            format!(
                                "conflicting judgeSize={s} and judgeArea={a}; selected judgeArea={a} per PreferJudgeArea"
                            ),
                        );
                        Some(a)
                    }
                    JudgeWidthConflictPolicy::PreferJudgeSize => {
                        report.push(
                            DiagSeverity::Warning,
                            "judge-width-conflict",
                            pointer,
                            format!(
                                "conflicting judgeSize={s} and judgeArea={a}; selected judgeSize={s} per PreferJudgeSize"
                            ),
                        );
                        Some(s)
                    }
                    JudgeWidthConflictPolicy::RequireExplicit => {
                        report.has_unresolved_conflicts = true;
                        report.push(
                            DiagSeverity::Warning,
                            "judge-width-conflict",
                            pointer,
                            format!(
                                "unresolved conflict between judgeSize={s} and judgeArea={a}; keeping standard width until explicitly resolved"
                            ),
                        );
                        None
                    }
                }
            }
        }
    };

    let width = chosen?;
    if !width.is_finite() || width < 0.0 {
        report.has_unresolved_conflicts = true;
        report.push(
            DiagSeverity::Unsupported,
            "judge-width-negative",
            pointer,
            format!("negative or non-finite judge width {width} rejected for native release"),
        );
        return None;
    }
    if width == 0.0 {
        match opts.zero_policy {
            JudgeZeroPolicy::ZeroAsPlane => {
                report.push(
                    DiagSeverity::Info,
                    "judge-width-zero",
                    pointer,
                    "judge width 0 mapped to rpe_plane per ZeroAsPlane policy",
                );
                return Some(HitSpec {
                    transform: TransformSpec::default(),
                    at: HitSampleAt::InputTime,
                    region: Some(Source::Const(RegionLiteral {
                        shape: "rpe_plane".to_string(),
                        space: Some("hit".to_string()),
                    })),
                    phases: Default::default(),
                });
            }
            JudgeZeroPolicy::ZeroAsEmpty => {
                report.push(
                    DiagSeverity::Info,
                    "judge-width-zero",
                    pointer,
                    "judge width 0 mapped to rpe_empty per ZeroAsEmpty policy",
                );
                return Some(HitSpec {
                    transform: TransformSpec::default(),
                    at: HitSampleAt::InputTime,
                    region: Some(Source::Const(RegionLiteral {
                        shape: "rpe_empty".to_string(),
                        space: Some("hit".to_string()),
                    })),
                    phases: Default::default(),
                });
            }
            JudgeZeroPolicy::ReportAmbiguity => {
                report.has_unresolved_conflicts = true;
                report.push(
                    DiagSeverity::Warning,
                    "judge-width-zero",
                    pointer,
                    "ambiguous judge width 0 (could mean full-plane in legacy judgeSize or 0.01 in judgeArea); preserved as diagnostic",
                );
                return None;
            }
        }
    }

    if (width - 1.0).abs() <= 1e-9 {
        return None;
    }
    Some(HitSpec {
        transform: TransformSpec {
            scale: Some(PVec2::Source(Vec2Source::Const([width, 1.0]))),
            ..Default::default()
        },
        at: HitSampleAt::InputTime,
        region: None,
        phases: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use playless_core::MusicTime;
    use playless_input::{InputDeviceId, PointerId, PointerPhase, RawInputKind, TimestampedInput};
    use playless_mode_api::{GameMode, StepContext, ViewportMetrics};

    use super::*;

    #[test]
    fn migrates_text_cuts_interpolation_and_distance_controls_natively() {
        let chart = r#"{
          "META":{"RPEVersion":170,"offset":0},
          "BPMList":[{"startTime":[0,0,1],"bpm":120}],
          "judgeLineList":[{
            "eventLayers":[],
            "posControl":[{"x":0,"pos":1},{"x":100,"pos":2}],
            "alphaControl":[{"x":0,"alpha":1},{"x":100,"alpha":1}],
            "notes":[{"type":1,"startTime":[2,0,1],"endTime":[2,0,1],"positionX":100}],
            "extended":{"textEvents":[
              {"startTime":[0,0,1],"endTime":[2,0,1],"start":"","end":"一二三四"},
              {"startTime":[3,0,1],"endTime":[5,0,1],"start":"0%P%","end":"100%P%"},
              {"startTime":[4,0,1],"endTime":[4,0,1],"start":"a","end":"done"}
            ]}
          }]}
        "#;
        let out = migrate_rpe_to_pzc(chart, None, &RpeMigrateOptions::default()).unwrap();
        let Some(crate::pzc::CompiledSource::Track(t)) =
            out.compiled.nodes.iter().find_map(|n| n.text.as_ref())
        else {
            panic!("missing text track")
        };
        for (sec, expected) in [
            (0., ""),
            (0.5, "一二"),
            (1.2, "一二三四"),
            (1.75, "25"),
            (2.0, "done"),
            (3., "done"),
        ] {
            assert_eq!(crate::pzc::channel::eval_discrete_track(t, sec), expected);
        }
        // posControl is now migrated natively as a Member Animator!
        assert_eq!(out.project.animators.len(), 1);
        assert!(
            out.project.animators[0]
                .ops
                .iter()
                .any(|op| op.channel == "look.offset")
        );
        assert!(
            out.report
                .diagnostics
                .iter()
                .any(|d| d.category == "text-sampled")
        );
    }

    #[test]
    fn cross_bpm_event_preserves_over_beat_with_exact_ease_range_split() {
        // BPM 120 on [0, 4) (2.0s), BPM 240 on [4, 8] (1.0s) => total duration 3.0s.
        // Single easeOutQuad event from beat 0 -> beat 8 (value 0 -> 900).
        // At beat 4 (t = 2.0s, frac = 2/3): easeOutQuad(2/3) = 1 - (1/3)^2 = 8/9 => value 800.
        // At beat 6 (t = 2.5s, frac = 5/6): easeOutQuad(5/6) = 1 - (1/6)^2 = 35/36 => value 875.
        let rpe = r#"{
          "META":{"RPEVersion":170,"offset":0},
          "BPMList":[
            {"startTime":[0,0,1],"bpm":120},
            {"startTime":[4,0,1],"bpm":240}
          ],
          "judgeLineList":[{
            "eventLayers":[{
              "moveXEvents":[
                {"startTime":[0,0,1],"endTime":[8,0,1],"start":0,"end":900,"easingType":4}
              ]
            }]
          }]
        }"#;
        let mig = migrate_rpe_to_pzc(rpe, None, &RpeMigrateOptions::default()).unwrap();
        let rail = mig
            .project
            .nodes
            .iter()
            .find(|n| n.id == "line_0_rail")
            .unwrap();
        let Some(PVec2::Source(Vec2Source::Split { x, .. })) = &rail.transform.position else {
            panic!("expected split pos");
        };
        let tr = match x.as_ref() {
            PNumber::Source(Source::Track(tr)) | PNumber::Layered { base: Source::Track(tr), .. } => tr,
            other => panic!("expected beat track, got {other:?}"),
        };
        assert_eq!(tr.over, TrackOver::Beat);
        assert!(tr.keys.iter().any(|k| k.ease == Some(Ease::EaseOutQuad)));
        assert!(tr.keys.iter().any(|k| k.ease_range.is_some()));

        let snap = crate::pzc::RuleEvalSnapshot::default();
        let l0 = mig.compiled.node_index["line_0_rail"];
        let (_, _, poses_b4) = mig
            .compiled
            .eval_scene_at(2_000_000_000, [1350.0, 900.0], &snap)
            .unwrap();
        assert!(
            (poses_b4[l0].transform.position[0] - 800.0).abs() < 1e-4,
            "beat 4 x expected 800, got {}",
            poses_b4[l0].transform.position[0]
        );
        let (_, _, poses_b6) = mig
            .compiled
            .eval_scene_at(2_500_000_000, [1350.0, 900.0], &snap)
            .unwrap();
        assert!(
            (poses_b6[l0].transform.position[0] - 875.0).abs() < 1e-4,
            "beat 6 x expected 875, got {}",
            poses_b6[l0].transform.position[0]
        );
    }

    #[test]
    fn migrates_all_phira_builtin_and_valid_custom_glsl_into_pzp() {
        let rpe = r#"{
          "META":{"RPEVersion":170,"name":"ShaderTest","offset":0},
          "BPMList":[{"startTime":[0,0,1],"bpm":120}],
          "judgeLineList":[{
            "notes":[{"type":1,"startTime":[2,0,1],"endTime":[2,0,1]}]
          }]
        }"#;
        let extra = r#"{
          "effects":[
            {"start":[0,0,1],"end":[2,0,1],"shader":"chromatic","vars":{"power":0.02,"sampleCount":5}},
            {"start":[2,0,1],"end":[4,0,1],"shader":"radialBlur","vars":{"center":[0.5,0.25],"power":0.03}},
            {"start":[4,0,1],"end":[6,0,1],"shader":"/tint.glsl","vars":{"strength":0.75}},
            {"start":[6,0,1],"end":[8,0,1],"shader":"/broken.glsl","vars":{"strength":0.5}}
          ]
        }"#;
        let mut bundle = RpeBundle {
            chart_json: rpe.to_string(),
            extra_json: Some(extra.to_string()),
            ..Default::default()
        };
        bundle.custom_shaders.insert(
            "tint.glsl".to_string(),
            r#"
            uniform sampler2D screenTexture;
            uniform float strength; // %0.5%
            void main() {
                vec4 c = texture2D(screenTexture, uv);
                gl_FragColor = vec4(c.rgb * strength, c.a);
            }
            "#
            .to_string(),
        );
        bundle.custom_shaders.insert(
            "broken.glsl".to_string(),
            r#"
            uniform sampler2D screenTexture;
            uniform float strength; // %0.1$
            void main() { gl_FragColor = texture2D(screenTexture, uv); }
            "#
            .to_string(),
        );

        let (pzp_bytes, mig) =
            pack_rpe_bundle_to_pzp(&bundle, &RpeMigrateOptions::default(), None).unwrap();
        assert_eq!(mig.report.source_builtin_effect_count, 2);
        assert_eq!(mig.report.source_custom_glsl_count, 2);
        assert_eq!(mig.report.migrated_custom_glsl_count, 1);
        assert!(
            mig.report
                .diagnostics
                .iter()
                .any(|d| d.category == "custom-glsl-error")
        );

        // Load back from `.pzp` and verify integrity + compiled PhigrosMode!
        let pkg = playless_package::PzpPackage::from_zip_bytes(
            &pzp_bytes,
            "shader_test.pzp",
            playless_package::PackageLimits::default(),
        )
        .unwrap();
        pkg.verify_integrity().unwrap();
        assert!(pkg.files.contains_key("assets/shaders/phira_chromatic.wgsl"));
        assert!(pkg.files.contains_key("assets/shaders/phira_radial_blur.wgsl"));
        assert!(pkg.files.contains_key("assets/shaders/tint.wgsl"));
        assert!(pkg.manifest.charts[0]
            .capabilities
            .contains(&"shaders".to_string()));
        let loaded = crate::pzc::PzcBundle::from_pzp_package_with_schema(
            &pkg,
            None,
            false,
            &crate::pzc::PhigrosPzcSchema,
        )
        .unwrap();
        let mode = NativePhigrosMode::from_bundle(&loaded, NativePhigrosConfig::default()).unwrap();
        assert_eq!(mode.judge.playable_notes.len(), 1);
    }

    fn tap_input(t_sec: f64, x_px: f32, y_px: f32, phase: PointerPhase) -> TimestampedInput {
        TimestampedInput {
            device: InputDeviceId(0),
            host_time: playless_core::HostTime::from_secs_f64(t_sec),
            music_time: MusicTime::from_secs_f64(t_sec),
            kind: RawInputKind::Pointer {
                id: PointerId(1),
                phase,
                pos_px: [x_px, y_px],
                pos_norm: [x_px / 1920.0, y_px / 1080.0],
            },
        }
    }

    #[test]
    fn equivalent_synthetic_rpe_and_native_pzc_match_on_shared_engine() {
        let rpe_json = r#"{
          "META": { "RPEVersion": 170, "name": "Equiv", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 120.0 }],
          "judgeLineList": [{
            "eventLayers": [{
              "speedEvents": [{ "startTime": [0,0,1], "endTime": [10,0,1], "start": 5.0, "end": 5.0, "easingType": 1 }]
            }],
            "notes": [
              { "type": 1, "startTime": [2,0,1], "endTime": [2,0,1], "positionX": 0.0, "above": 1 },
              { "type": 2, "startTime": [4,0,1], "endTime": [6,0,1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let native_json = r#"{
          "format": "pzc/1",
          "mode": "phigros/1",
          "music": "m",
          "assets": { "m": { "kind": "audio", "path": "m.wav" } },
          "stage": { "design": [1350, 900], "minAspect": 1.0, "maxAspect": 1.7777777777777777 },
          "timing": { "tempo": 120 },
          "scrolls": { "s": { "unit": "duPerSecond", "speed": 600 } },
          "nodes": [
            { "id": "rail", "kind": "group" },
            { "id": "n0", "kind": "note", "parent": "rail", "type": "tap", "at": { "beat": 2 }, "scroll": "s" },
            { "id": "n1", "kind": "note", "parent": "rail", "type": "hold", "at": { "beat": 4 }, "until": { "beat": 6 }, "scroll": "s" }
          ]
        }"#;

        let mig = migrate_rpe_to_pzc(rpe_json, None, &RpeMigrateOptions::default())
            .expect("migrate RPE");
        let mut rpe_mode = NativePhigrosMode::from_compiled(
            mig.compiled,
            NativePhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        );
        let mut nat_mode = NativePhigrosMode::from_json_str(
            native_json,
            NativePhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .expect("native mode");

        assert_eq!(rpe_mode.judge.playable_notes.len(), 2);
        assert_eq!(nat_mode.judge.playable_notes.len(), 2);
        for i in 0..2 {
            assert_eq!(
                rpe_mode.judge.playable_notes[i].info.at_ns,
                nat_mode.judge.playable_notes[i].info.at_ns
            );
            assert_eq!(
                rpe_mode.judge.playable_notes[i].info.until_ns,
                nat_mode.judge.playable_notes[i].info.until_ns
            );
        }
        let d_rpe = rpe_mode.compiled.scrolls["line_0_scroll"]
            .position_at(1.0, &rpe_mode.compiled.timeline);
        let d_nat = nat_mode.compiled.scrolls["s"].position_at(1.0, &nat_mode.compiled.timeline);
        assert!((d_rpe - 600.0).abs() < 1e-6);
        assert!((d_rpe - d_nat).abs() < 1e-6);

        let vp = ViewportMetrics::from_physical(1920, 1080);
        for ms in (0..=4000).step_by(16) {
            let t = MusicTime::from_millis(ms);
            let ctx = StepContext {
                music_time: t,
                judge_time: t,
                playback_rate: 1.0,
                viewport: vp,
            };
            rpe_mode.step(&ctx, &[]);
            nat_mode.step(&ctx, &[]);
        }
        assert_eq!(rpe_mode.base_score(), 1_000_000);
        assert_eq!(nat_mode.base_score(), 1_000_000);
        assert_eq!(rpe_mode.judge.play_result().perfect, 2);
        assert_eq!(nat_mode.judge.play_result().perfect, 2);
    }

    #[test]
    fn multi_bpm_bpmfactor_offset_and_zero_net_displacement_scroll() {
        let rpe = r#"{
          "META": { "RPEVersion": 170, "name": "BpmFactor", "offset": 125.0 },
          "BPMList": [
            { "startTime": [0, 0, 1], "bpm": 120.0 },
            { "startTime": [4, 0, 1], "bpm": 240.0 }
          ],
          "judgeLineList": [
            { "bpmfactor": 0.5, "notes": [{ "type": 1, "startTime": [6,0,1], "endTime": [6,0,1] }] },
            { "bpmfactor": 1.0,
              "eventLayers": [{
                "speedEvents": [
                  { "startTime": [0,0,1], "endTime": [2,0,1], "start": 5.0, "end": 5.0, "easingType": 1 },
                  { "startTime": [2,0,1], "endTime": [4,0,1], "start": -5.0, "end": -5.0, "easingType": 1 },
                  { "startTime": [4,0,1], "endTime": [6,0,1], "start": 0.0, "end": 0.0, "easingType": 1 }
                ]
              }],
              "notes": [{ "type": 1, "startTime": [6,0,1], "endTime": [6,0,1] }]
            },
            { "bpmfactor": 2.0, "notes": [{ "type": 1, "startTime": [6,0,1], "endTime": [6,0,1] }] }
          ]
        }"#;

        let mig = migrate_rpe_to_pzc(rpe, None, &RpeMigrateOptions::default()).unwrap();

        match &mig.project.timing.mode {
            TimingModeSpec::Tempo { origin, .. } => assert_eq!(origin.audio_ns, 125_000_000),
            _ => panic!("expected tempo timing"),
        }

        let mode = NativePhigrosMode::from_compiled(mig.compiled, NativePhigrosConfig::default());
        let expected_sec = [1.25 + 0.125, 2.5 + 0.125, 5.0 + 0.125];
        for i in 0..3 {
            let nat_sec = mode.judge.playable_notes[i].info.at_ns as f64 * 1e-9;
            assert!(
                (nat_sec - expected_sec[i]).abs() < 1e-6,
                "note {i}: nat={nat_sec} expected={}",
                expected_sec[i]
            );
        }

        // Scroll on line 1 (offset 0.125s): 0.125..1.125s at +600 du/s, 1.125..2.125s at -600 du/s.
        let s0 = mode.compiled.scrolls["line_1_scroll"].position_at(0.125, &mode.compiled.timeline);
        let s_mid =
            mode.compiled.scrolls["line_1_scroll"].position_at(1.125, &mode.compiled.timeline);
        let s_end =
            mode.compiled.scrolls["line_1_scroll"].position_at(2.125, &mode.compiled.timeline);
        assert!(
            ((s_mid - s0) - 600.0).abs() < 1e-3,
            "mid delta={}",
            s_mid - s0
        );
        assert!(
            (s_end - s0).abs() < 1e-3,
            "zero-net-displacement expected 0, got {}",
            s_end - s0
        );
    }

    #[test]
    fn h3_judge_area_vs_judge_size_intent_vs_historical_and_duplicate_no_multiply() {
        let make_rpe = |extra_fields: &str| {
            format!(
                r#"{{
                  "META": {{ "RPEVersion": 170, "name": "H3", "offset": 0 }},
                  "BPMList": [{{ "startTime": [0,0,1], "bpm": 60.0 }}],
                  "judgeLineList": [{{
                    "notes": [{{
                      "type": 1, "startTime": [1,0,1], "endTime": [1,0,1],
                      "positionX": 0.0, "above": 1 {extra_fields}
                    }}]
                  }}]
                }}"#
            )
        };
        let vp = ViewportMetrics::from_physical(1920, 1080);
        let down = tap_input(0.795, 1284.0, 540.0, PointerPhase::Down);
        let up = tap_input(0.805, 1284.0, 540.0, PointerPhase::Up);

        let run_case = |fields: &str| -> (u32, u32, u32, u32) {
            let json = make_rpe(fields);
            let mig = migrate_rpe_to_pzc(&json, None, &RpeMigrateOptions::default()).unwrap();
            let mut mode =
                NativePhigrosMode::from_compiled(mig.compiled, NativePhigrosConfig::default());
            for ms in (0..=1500).step_by(10) {
                let t = MusicTime::from_millis(ms);
                let prev = MusicTime::from_millis(ms.saturating_sub(10));
                let mut evs = Vec::new();
                if down.music_time > prev && down.music_time <= t {
                    evs.push(down);
                }
                if up.music_time > prev && up.music_time <= t {
                    evs.push(up);
                }
                let ctx = StepContext {
                    music_time: t,
                    judge_time: t,
                    playback_rate: 1.0,
                    viewport: vp,
                };
                mode.step(&ctx, &evs);
            }
            let r = mode.judge.play_result();
            (r.perfect, r.good, r.bad, r.miss)
        };

        assert_eq!(run_case(r#", "judgeArea": 2.0"#), (0, 0, 0, 1));
        assert_eq!(run_case(r#", "judgeSize": 2.0"#), (0, 0, 0, 1));

        let mig_both = migrate_rpe_to_pzc(
            &make_rpe(r#", "judgeArea": 2.0, "judgeSize": 2.0"#),
            None,
            &RpeMigrateOptions::default(),
        )
        .unwrap();
        let note = mig_both
            .project
            .nodes
            .iter()
            .find(|n| n.id == "n_0_0")
            .unwrap();
        if let NodeKindSpec::Note { hit: Some(h), .. } = &note.kind {
            assert_eq!(
                h.transform.scale,
                Some(PVec2::Source(Vec2Source::Const([2.0, 1.0])))
            );
        } else {
            panic!("expected hit.transform.scale = [2, 1]");
        }
    }

    #[test]
    fn z_order_dedup_rotate_with_father_3gen_anchor_scale_on_notes_and_extra_overlap() {
        let rpe = r#"{
          "META": { "RPEVersion": 170, "name": "StructTest", "offset": 0 },
          "BPMList": [{ "startTime": [0,0,1], "bpm": 120.0 }],
          "judgeLineList": [
            { "zOrder": 0, "anchor": [0.25, 1.0], "scaleOnNotes": 1,
              "eventLayers": [{ "rotateEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 30, "end": 30 }] }],
              "extended": { "scaleXEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 2.0, "end": 2.0 }] },
              "notes": [{ "type": 1, "startTime": [2,0,1], "endTime": [2,0,1], "positionX": 100.0 }]
            },
            { "zOrder": 0, "father": 0, "rotateWithFather": true, "scaleOnNotes": 2,
              "eventLayers": [{ "rotateEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 15, "end": 15 }] }],
              "extended": { "scaleXEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 0.5, "end": 0.5 }] },
              "notes": [{ "type": 1, "startTime": [2,0,1], "endTime": [2,0,1], "positionX": 0.0 }]
            },
            { "zOrder": 5, "father": 1, "rotateWithFather": false,
              "eventLayers": [{ "rotateEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 10, "end": 10 }] }]
            }
          ]
        }"#;
        let extra = r#"{
          "effects": [
            { "start": [0,0,1], "end": [4,0,1], "shader": "grayscale", "vars": { "factor": 0.5 } },
            { "start": [95,3,4], "end": [100,0,1], "shader": "/gate.glsl", "vars": {
                "power": [
                  { "startTime": [95,3,4], "endTime": [98,0,1], "start": 1.0, "end": 0.0 },
                  { "startTime": [96,0,1], "endTime": [99,0,1], "start": 0.5, "end": 0.2 }
                ]
            } }
          ],
          "videos": [
            { "path": "bg.mp4", "time": [0,0,1], "attach": { "line": 0, "positionXFactor": 1.0, "positionYFactor": -1.0, "rotationFactor": 0.5 } }
          ]
        }"#;

        let mig = migrate_rpe_to_pzc(rpe, Some(extra), &RpeMigrateOptions::default()).unwrap();
        assert_eq!(mig.report.z_order_mapping.get(&0), Some(&2.0));
        assert_eq!(mig.report.z_order_mapping.get(&5), Some(&2.5));
        assert_eq!(mig.report.source_builtin_effect_count, 1);
        assert_eq!(mig.report.source_custom_glsl_count, 1);
        assert_eq!(mig.report.source_video_count, 1);
        assert!(mig.generated_assets.contains_key("assets/shaders/phira_grayscale.wgsl"));
        assert!(
            mig.report
                .diagnostics
                .iter()
                .any(|d| d.category == "effect-var-overlap")
        );
        assert!(
            mig.report
                .diagnostics
                .iter()
                .any(|d| d.category == "custom-glsl-shader"
                    && d.severity == DiagSeverity::Unsupported)
        );
        assert_eq!(mig.project.animators.len(), 1);
        let n0 = mig.project.nodes.iter().find(|n| n.id == "n_0_0").unwrap();
        let n1 = mig.project.nodes.iter().find(|n| n.id == "n_1_0").unwrap();
        assert!(matches!(n0.kind, NodeKindSpec::Note { hit: None, .. }));
        assert!(matches!(n1.kind, NodeKindSpec::Note { hit: None, .. }));
        assert_eq!(n1.masks.len(), 1);

        let (_layout, _vars, poses) = mig
            .compiled
            .eval_scene_at(
                500_000_000,
                [1920.0, 1080.0],
                &crate::pzc::RuleEvalSnapshot::default(),
            )
            .unwrap();
        let l2_idx = mig.compiled.node_index["line_2_rail"];
        assert!(
            (poses[l2_idx].world_rotation - 10.0).abs() < 1e-6,
            "3-gen rotateWithFather=false expected 10.0°, got {}",
            poses[l2_idx].world_rotation
        );

        // Line 0 uses `line.png` (`4000 * rpe_x_scale` x `5.0`, scaled by default `sy = 1.35`)
        // with anchor `[0.25, 1.0]`: local anchor is `(-1000 * rpe_x_scale, -2.5)`.
        let l0_ink = mig
            .project
            .nodes
            .iter()
            .find(|n| n.id == "line_0_ink")
            .unwrap();
        assert_eq!(
            l0_ink.transform.anchor,
            Some(PVec2::Source(Vec2Source::Split {
                x: Box::new(PNumber::Source(Source::Expr(
                    "-1000 * vars.rpe_x_scale".to_string()
                ))),
                y: Box::new(PNumber::Source(Source::Const(-2.5))),
            }))
        );
    }

    #[test]
    fn migrate_extra_bpm_phira_time_matching_independent_and_malformed() {
        let rpe = r#"{
          "META": { "RPEVersion": 160, "name": "ExtraBpmTest", "offset": 0 },
          "BPMList": [
            { "startTime": [0, 0, 1], "bpm": 200.0 },
            { "startTime": [10, 0, 1], "bpm": 100.0 },
            { "startTime": [20, 0, 1], "bpm": 75.0 }
          ],
          "judgeLineList": [{}]
        }"#;

        // 1. Matching multi-BPM extra.json using Phira's `time` key: must reuse chart timeline
        //    in Beat domain without emitting `extra-bpm` and without collapsing to the last BPM.
        let matching_extra = r#"{
          "bpm": [
            { "time": [0, 0, 1], "bpm": 200.0 },
            { "time": [10, 0, 1], "bpm": 100.0 },
            { "time": [20, 0, 1], "bpm": 75.0 }
          ],
          "videos": [{ "path": "bg.mp4", "time": [10, 0, 1] }],
          "effects": [
            { "start": [10, 0, 1], "end": [20, 0, 1], "shader": "grayscale", "vars": { "factor": 0.5 } }
          ]
        }"#;
        let mig_match =
            migrate_rpe_to_pzc(rpe, Some(matching_extra), &RpeMigrateOptions::default()).unwrap();
        assert!(
            !mig_match
                .report
                .diagnostics
                .iter()
                .any(|d| d.category == "extra-bpm" || d.category == "extra-bpm-invalid"),
            "matching extra.bpm should fold cleanly onto chart timeline: {:?}",
            mig_match.report.diagnostics
        );
        let vid_idx = mig_match.compiled.node_index["video_node_0"];
        assert_eq!(
            mig_match.project.nodes[vid_idx].start,
            Some(TimeSpec::Beat(Beat::from_whole(10)))
        );
        // 10 beats at 200 BPM = 3.0s; 10..20 beats at 100 BPM = 3.0s..9.0s.
        assert_eq!(mig_match.compiled.nodes[vid_idx].start_ns, Some(3_000_000_000));
        let fx_idx = mig_match.compiled.node_index["fx_0_grayscale"];
        assert_eq!(mig_match.compiled.nodes[fx_idx].start_ns, Some(3_000_000_000));
        assert_eq!(mig_match.compiled.nodes[fx_idx].end_ns, Some(9_000_000_000));

        // 2. Independent Phira scalar BPM (`"bpm": 60`) converts beat 10 -> 10.0s in AudioNs.
        let scalar_extra = r#"{
          "bpm": 60,
          "videos": [{ "path": "bg.mp4", "time": [10, 0, 1] }],
          "effects": [
            { "start": [10, 0, 1], "end": [12, 0, 1], "shader": "grayscale", "vars": { "factor": 0.5 } }
          ]
        }"#;
        let mig_scalar =
            migrate_rpe_to_pzc(rpe, Some(scalar_extra), &RpeMigrateOptions::default()).unwrap();
        assert!(
            mig_scalar
                .report
                .diagnostics
                .iter()
                .any(|d| d.category == "extra-bpm" && d.severity == DiagSeverity::Info)
        );
        let vid_idx = mig_scalar.compiled.node_index["video_node_0"];
        assert_eq!(
            mig_scalar.project.nodes[vid_idx].start,
            Some(TimeSpec::AudioNs(10_000_000_000))
        );
        let fx_idx = mig_scalar.compiled.node_index["fx_0_grayscale"];
        assert_eq!(mig_scalar.compiled.nodes[fx_idx].start_ns, Some(10_000_000_000));
        assert_eq!(mig_scalar.compiled.nodes[fx_idx].end_ns, Some(12_000_000_000));

        // 3. Independent multi-BPM extra.json (`time` key) uses its own tempo map accurately.
        let indie_list_extra = r#"{
          "bpm": [
            { "time": [0, 0, 1], "bpm": 120.0 },
            { "time": [4, 0, 1], "bpm": 60.0 }
          ],
          "effects": [
            { "start": [4, 0, 1], "end": [6, 0, 1], "shader": "grayscale", "vars": { "factor": 0.5 } }
          ]
        }"#;
        let mig_indie =
            migrate_rpe_to_pzc(rpe, Some(indie_list_extra), &RpeMigrateOptions::default()).unwrap();
        let fx_idx = mig_indie.compiled.node_index["fx_0_grayscale"];
        // 4 beats @ 120 BPM = 2.0s; +2 beats @ 60 BPM = 4.0s.
        assert_eq!(mig_indie.compiled.nodes[fx_idx].start_ns, Some(2_000_000_000));
        assert_eq!(mig_indie.compiled.nodes[fx_idx].end_ns, Some(4_000_000_000));

        // 4. Malformed extra.bpm missing `time`/`startTime` must NOT silently default to beat 0.
        let malformed_extra = r#"{
          "bpm": [
            { "bpm": 200.0 },
            { "bpm": 75.0 }
          ],
          "videos": [{ "path": "bg.mp4", "time": [10, 0, 1] }]
        }"#;
        let mig_bad =
            migrate_rpe_to_pzc(rpe, Some(malformed_extra), &RpeMigrateOptions::default()).unwrap();
        assert!(
            mig_bad
                .report
                .diagnostics
                .iter()
                .any(|d| d.category == "extra-bpm-invalid" && d.severity == DiagSeverity::Warning)
        );
        let vid_idx = mig_bad.compiled.node_index["video_node_0"];
        assert_eq!(mig_bad.compiled.nodes[vid_idx].start_ns, Some(3_000_000_000));
    }

    #[test]
    fn rpe_compat_nonzero_bpm_text_anchor_nullable_font_easings_skew_neg_hold_and_hold_alpha() {
        use playless_draw::FramePacket;
        use playless_mode_api::{EvalContext, GameMode, ViewportMetrics};
        use playless_core::MusicTime;

        let rpe = r#"{
          "META": { "RPEVersion": 170, "name": "Regression", "composer": "T", "charter": "T", "level": "AT", "offset": -50, "song": "m.wav", "background": "b.png" },
          "BPMList": [{ "startTime": [15, 0, 1], "bpm": 120.0 }],
          "judgeLineList": [
            {
              "Name": "TextAndEasings",
              "Texture": "line.png",
              "anchor": [1.0, 1.0],
              "bpmfactor": 0.5,
              "eventLayers": [{
                "moveXEvents": [
                  { "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 100.0, "easingType": 6, "easingLeft": 1.0, "easingRight": 0.5 },
                  { "startTime": [2, 0, 1], "endTime": [4, 0, 1], "start": 100.0, "end": 200.0, "easingType": 29, "easingLeft": 0.0, "easingRight": 1.0 }
                ],
                "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }],
                "speedEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 10.0, "end": 10.0, "easingType": 1 }]
              }],
              "extended": {
                "textEvents": [
                  { "startTime": [4, 0, 1], "endTime": [6, 0, 1], "start": "default1", "end": "default1", "easingType": 1 },
                  { "startTime": [6, 0, 1], "endTime": [8, 0, 1], "start": "custom", "end": "custom", "easingType": 1, "font": "MiSans.ttf" },
                  { "startTime": [8, 0, 1], "endTime": [10, 0, 1], "start": "default2", "end": "default2", "easingType": 1 }
                ]
              },
              "notes": []
            },
            {
              "Name": "NegSpeedHold",
              "Texture": "line.png",
              "isCover": 0,
              "eventLayers": [{
                "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": -200.0, "end": -200.0, "easingType": 1 }],
                "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }],
                "speedEvents": [{ "startTime": [0, 0, 1], "endTime": [10, 0, 1], "start": -8.0, "end": -8.0, "easingType": 1 }]
              }],
              "notes": [
                { "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": -200.0, "above": 1, "speed": -1.0, "alpha": 255, "size": 1.0, "visibleTime": 999999.0 },
                { "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": 200.0, "above": 1, "speed": 0.5, "alpha": 255, "size": 1.0, "visibleTime": 999999.0 }
              ]
            },
            {
              "Name": "ControlsAndSkew",
              "Texture": "line.png",
              "alphaControl": [{ "x": 0.0, "alpha": 1.0, "easing": 1 }, { "x": 300.0, "alpha": 0.25, "easing": 1 }, { "x": 9999999.0, "alpha": 0.25, "easing": 1 }],
              "posControl": [{ "x": 0.0, "pos": 1.0, "easing": 1 }, { "x": 300.0, "pos": 0.5, "easing": 1 }, { "x": 9999999.0, "pos": 0.5, "easing": 1 }],
              "sizeControl": [{ "x": 0.0, "size": 1.0, "easing": 1 }, { "x": 300.0, "size": 0.4, "easing": 1 }, { "x": 9999999.0, "size": 0.4, "easing": 1 }],
              "skewControl": [{ "x": 0.0, "skew": 0.0, "easing": 1 }, { "x": 400.0, "skew": 0.155, "easing": 1 }, { "x": 9999999.0, "skew": 0.155, "easing": 1 }],
              "eventLayers": [{
                "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": -200.0, "end": -200.0, "easingType": 1 }],
                "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }],
                "speedEvents": [{ "startTime": [0, 0, 1], "endTime": [10, 0, 1], "start": 5.0, "end": 5.0, "easingType": 1 }]
              }],
              "notes": [
                { "type": 1, "startTime": [4, 0, 1], "endTime": [4, 0, 1], "positionX": -300.0, "above": 1, "speed": 1.0, "alpha": 255, "size": 1.0, "visibleTime": 999999.0 },
                { "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": 300.0, "above": 1, "speed": 1.0, "alpha": 255, "size": 1.0, "visibleTime": 999999.0 }
              ]
            }
          ]
        }"#;

        let mig = migrate_rpe_to_pzc(rpe, None, &RpeMigrateOptions::default()).unwrap();

        // #1: origin.beat is always Beat::ZERO even when BPMList[0].startTime > 0.
        match &mig.project.timing.mode {
            TimingModeSpec::Tempo { origin, .. } => {
                assert_eq!(origin.beat, Beat::ZERO);
                assert_eq!(origin.audio_ns, -50_000_000);
            }
            _ => panic!("expected tempo mode"),
        }
        // Global beat 15 at 120 BPM with -50ms offset => 7.45s.
        let b15_ns = mig
            .compiled
            .timeline
            .resolve_beat(Beat::from_whole(15))
            .hit_ns()
            .unwrap();
        assert!((b15_ns - 7_450_000_000).abs() <= 1);

        // #3 & #5: Text line has no 4000x5 transform.anchor, has style.anchor = [1, 0],
        // style.align = Start, and nullable Track font `[None, Some(font_id), None]`.
        let text_idx = mig.compiled.node_index["line_0_ink"];
        let text_node = &mig.project.nodes[text_idx];
        assert!(text_node.transform.anchor.is_none());
        match &text_node.kind {
            NodeKindSpec::Text { style, .. } => {
                assert_eq!(style.align, Some(TextAlignSpec::Start));
                assert_eq!(
                    style.anchor,
                    Some(PVec2::Source(Vec2Source::Const([1.0, 0.0])))
                );
                match &style.font {
                    Some(Source::Track(tr)) => {
                        assert_eq!(tr.keys.len(), 3);
                        assert_eq!(tr.keys[0].value, None);
                        assert!(tr.keys[1].value.is_some());
                        assert_eq!(tr.keys[2].value, None);
                    }
                    other => panic!("expected 3-key nullable font track, got {other:?}"),
                }
            }
            other => panic!("expected Text node, got {other:?}"),
        }

        // #4: Before first textEvent (beat 4 on bpmfactor=0.5 => t=0.95s), text is empty.
        let mode = NativePhigrosMode::from_project(
            mig.project.clone(),
            NativePhigrosConfig::default(),
        )
        .unwrap();
        let vp = ViewportMetrics::from_physical(1350, 900);
        let mut pkt = FramePacket::default();
        mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(0.5),
                viewport: vp,
            },
            &mut pkt,
        );
        let has_default1_early = pkt
            .layers
            .iter()
            .flat_map(|l| &l.texts)
            .any(|t| t.text == "default1");
        assert!(!has_default1_early, "text must not backfill before first textEvent");

        // At t = 1.2s (after first textEvent at 0.95s on bpmfactor=0.5), `default1` renders with anchor [1, 0].
        pkt = FramePacket::default();
        mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(1.2),
                viewport: vp,
            },
            &mut pkt,
        );
        let td = pkt
            .layers
            .iter()
            .flat_map(|l| &l.texts)
            .find(|t| t.text == "default1")
            .expect("default1 text should render");
        assert_eq!(td.anchor, [1.0, 0.0]);
        assert_eq!(
            td.typography.as_deref().and_then(|t| t.line_height),
            Some(1.0),
            "RPE migrated text must lock lineHeight=1.0 to match RPE multiline spacing"
        );

        // #7, #8, #12: At t = 1.2833s (beat 4 is at 1.95s; dt = 0.6667s => dist = 5*120*0.6667 = 400du):
        // - NegSpeedHold (both double-negative and single-negative) emit Hold body meshes!
        // - ControlsAndSkew Tap (posX=-300, dist=400, skew=0.155) has skew_x ≈ +46.5° (NOT 11.6°)
        //   matching RPE / PhiZone-player `-posX * skew` convention and emits a skewed MeshDraw!
        // - ControlsAndSkew Hold gets alphaControl (~0.25 opacity) while keeping size=1.0, posX=+300, skew=0!
        let check_t_ns = 1_283_333_333_i64; // 1.95s - 0.6667s => 400 du on speed=5
        let (_, _, poses) = mig
            .compiled
            .eval_scene_at(
                check_t_ns,
                [1350.0, 900.0],
                &crate::pzc::RuleEvalSnapshot::default(),
            )
            .unwrap();
        let tap_idx = mig.compiled.node_index["n_2_0"];
        let hold_idx = mig.compiled.node_index["n_2_1"];
        assert!(
            (poses[tap_idx].transform.skew_x - 46.5).abs() < 1.0,
            "expected full skew_x ≈ +46.5 deg, got {}",
            poses[tap_idx].transform.skew_x
        );
        assert!(
            (poses[hold_idx].opacity - 0.25).abs() < 0.05,
            "Hold should inherit alphaControl ≈ 0.25, got {}",
            poses[hold_idx].opacity
        );
        assert!(
            poses[hold_idx].transform.skew_x.abs() < 1e-6
                && (poses[hold_idx].transform.scale[0] - 1.0).abs() < 1e-6
                && poses[hold_idx].look_offset[0].abs() < 1e-6,
            "Hold must skip skew/size/pos controls"
        );

        // Once Hold is held (past hit time 1.95s, at 2.2s), alphaControl pins to alpha(0) = 1.0.
        let (_, _, held_poses) = mig
            .compiled
            .eval_scene_at(
                2_200_000_000,
                [1350.0, 900.0],
                &crate::pzc::RuleEvalSnapshot::default(),
            )
            .unwrap();
        assert!(
            (held_poses[hold_idx].opacity - 1.0).abs() < 1e-4,
            "Held Hold must pin alphaControl at distance 0 => 1.0, got {}",
            held_poses[hold_idx].opacity
        );

        // Render at check_t_ns and verify both negative-speed Hold bodies AND skewed Tap emit meshes.
        pkt = FramePacket::default();
        mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_nanos(check_t_ns),
                viewport: vp,
            },
            &mut pkt,
        );
        let mesh_count: usize = pkt.layers.iter().map(|l| l.meshes.len()).sum();
        assert!(
            mesh_count >= 4,
            "expected >=4 meshes (2 neg-speed Holds + 1 Controls Hold + 1 skewed Tap), got {mesh_count}"
        );

        // #9 & #10: Verify Line 0 (bpmfactor=0.5, 240 BPM) reverse-clipped InOutSine (t=-0.05..0.45s)
        // and Easing 29 InOutElastic (t=0.45..0.95s) match direct RPE math!
        let rail0 = mig.compiled.node_index["line_0_rail"];
        let (_, _, p_mid_rev) = mig
            .compiled
            .eval_scene_at(
                200_000_000,
                [1350.0, 900.0],
                &crate::pzc::RuleEvalSnapshot::default(),
            )
            .unwrap();
        // u = 0.5 on InOutSine [1.0, 0.5] => (f(0.75) - f(1.0)) / (f(0.5) - f(1.0))
        // = (0.85355339 - 1.0) / (0.5 - 1.0) = 0.29289322 -> moveX = 29.289322
        let expected_x = 100.0 * crate::rpe_compat::easing::eval_clipped_easing(6, 1.0, 0.5, 0.5);
        assert!(
            (p_mid_rev[rail0].transform.position[0] - expected_x).abs() < 0.05,
            "reverse clipped InOutSine mismatch: got {} expected {expected_x}",
            p_mid_rev[rail0].transform.position[0]
        );
        let (_, _, p_e29) = mig
            .compiled
            .eval_scene_at(
                625_000_000,
                [1350.0, 900.0],
                &crate::pzc::RuleEvalSnapshot::default(),
            )
            .unwrap();
        // u = (0.625 - 0.45) / 0.5 = 0.35 on Easing 29 (InOutElastic)
        let expected_e29 = 100.0 + 100.0 * crate::rpe_compat::easing::eval_easing(29, 0.35);
        assert!(
            (p_e29[rail0].transform.position[0] - expected_e29).abs() < 0.05,
            "easing 29 InOutElastic mismatch: got {} expected {expected_e29}",
            p_e29[rail0].transform.position[0]
        );
    }
}
