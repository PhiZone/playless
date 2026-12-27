use std::collections::HashMap;

use playless_core::{Beat, MeterMap, MusicalTimeline, TempoChange, TempoMap};
use playless_draw::{ShaderId, TextAlign};
use playless_mode_api::ModeError;
use serde::Deserialize;
use serde_json::Value;

use crate::rpe_compat::easing::EasingSpec;
use crate::rpe_compat::ir::{
    AttachUi, CUSTOM_HITSOUND_BASE, CUSTOM_SHADER_BASE, ChartMeta, ChartNote, ColorEvent,
    ColorTrack, ControlNode, ControlTrack, EventLayer, FloatEvent, FloatTrack, JudgeLine,
    NoteExtras, NoteKind, PhigrosChart, ShaderEffectIr, ShaderVarIr, ShaderVarValue, SpeedEvent,
    SpeedLayer, SpeedTrack, TargetRangeIr, TextEvent, TextTrack, VideoAttachIr, VideoIr,
    VideoScaleMode,
};

pub const RPE_MIN_ASPECT: f32 = 1.0;
pub const RPE_MAX_ASPECT: f32 = 16.0 / 9.0;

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
    level: String,
    #[serde(default)]
    offset: f64,
    #[serde(default)]
    duration: Option<f64>,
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
    z_index: Option<f32>,
    #[serde(default)]
    is_cover: u8,
    #[serde(default = "default_anchor")]
    anchor: [f32; 2],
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

#[derive(Deserialize)]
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
    easing_type: u8,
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
struct RawColorEvent {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default = "default_rgb_white")]
    start: [f32; 3],
    #[serde(default = "default_rgb_white")]
    end: [f32; 3],
    #[serde(default = "default_easing_type")]
    easing_type: u8,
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
pub(super) struct RawTextEvent {
    #[serde(default = "default_triple")]
    start_time: [i64; 3],
    #[serde(default = "default_triple")]
    end_time: [i64; 3],
    #[serde(default)]
    start: String,
    #[serde(default)]
    end: String,
    #[serde(default = "default_easing_type")]
    easing_type: u8,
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

impl RawTextEvent {
    pub(super) fn to_event(&self, timeline: &MusicalTimeline) -> TextEvent {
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
            align: TextAlign::Center,
            font,
        }
    }
}

#[derive(Deserialize)]
struct RawControlItem {
    #[serde(default)]
    x: f64,
    #[serde(default = "default_easing_type")]
    easing: u8,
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
    position_x: f32,
    #[serde(default)]
    y_offset: f32,
    #[serde(default = "default_one_u8")]
    above: u8,
    #[serde(default = "default_alpha_255")]
    alpha: f32,
    #[serde(default)]
    is_fake: u8,
    #[serde(default = "default_one_f32")]
    size: f32,
    #[serde(default = "default_one_f32")]
    speed: f32,
    #[serde(default = "default_vis_time")]
    visible_time: f32,
    #[serde(default)]
    tint: Option<[f32; 3]>,
    #[serde(default)]
    tint_hit_effects: Option<[f32; 3]>,
    #[serde(default)]
    judge_size: Option<f32>,
    #[serde(default)]
    judge_area: Option<f32>,
    #[serde(default)]
    z_index: Option<f32>,
    #[serde(default)]
    z_index_hit_effects: Option<f32>,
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
    z_index: Option<f32>,
    #[serde(default)]
    attach: Option<RawVideoAttach>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawVideoAttach {
    #[serde(default)]
    line: Option<isize>,
    #[serde(default)]
    position_x_factor: Option<f32>,
    #[serde(default)]
    position_y_factor: Option<f32>,
    #[serde(default)]
    rotation_factor: Option<f32>,
    #[serde(default)]
    alpha_factor: Option<f32>,
    #[serde(default)]
    tint_factor: Option<f32>,
    #[serde(default)]
    scale_x_mode: Option<i64>,
    #[serde(default)]
    scale_y_mode: Option<i64>,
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
    min_z_index: Option<f32>,
    #[serde(default)]
    max_z_index: Option<f32>,
    #[serde(default)]
    exclusive: bool,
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
fn default_one_f32() -> f32 {
    1.0
}
fn default_one_u8() -> u8 {
    1
}
fn default_neg_one() -> isize {
    -1
}
fn default_anchor() -> [f32; 2] {
    [0.5, 0.5]
}
fn default_line_texture() -> String {
    "line.png".to_string()
}
fn default_easing_type() -> u8 {
    1
}
fn default_rgb_white() -> [f32; 3] {
    [255.0, 255.0, 255.0]
}
fn default_note_type() -> u8 {
    1
}
fn default_alpha_255() -> f32 {
    255.0
}
fn default_vis_time() -> f32 {
    999_999.0
}

fn de_opt_u32_lenient<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(match val {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| n.as_f64().map(|f| f.max(0.0) as u32)),
        Some(Value::String(s)) => s.trim().parse::<u32>().ok(),
        _ => None,
    })
}

fn triple_to_beat(t: [i64; 3]) -> Beat {
    if t[1] == 0 || t[2] == 0 {
        Beat::from_whole(t[0])
    } else {
        Beat::from_triple(t[0], t[1], t[2])
    }
}

fn easing_spec_from_raw(
    kind: u8,
    left: f64,
    right: f64,
    bezier: u8,
    bezier_points: Option<&[f64]>,
) -> EasingSpec {
    let mut pts = [0.0, 0.0, 1.0, 1.0];
    if let Some(src) = bezier_points
        && src.len() >= 4
    {
        pts = [src[0], src[1], src[2], src[3]];
    }
    let has_bezier = bezier == 1 && bezier_points.is_some_and(|p| p.len() >= 4);
    EasingSpec {
        kind,
        left,
        right,
        bezier: has_bezier,
        bezier_points: pts,
    }
    .sanitized()
}

fn build_tempo_changes(raw_bpm: &[RawBpmEntry], bpm_factor: f64) -> Vec<TempoChange> {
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

    // Deduplicate identical beats keeping the later entry (matching RPE overwrite behavior).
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
    deduped
}

fn convert_float_events(
    raw: Option<&[RawFloatEvent]>,
    timeline: &MusicalTimeline,
) -> Vec<FloatEvent> {
    let Some(list) = raw else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.len());
    for ev in list {
        let sb = triple_to_beat(ev.start_time);
        let eb_raw = triple_to_beat(ev.end_time);
        let eb = if eb_raw < sb { sb } else { eb_raw };
        let start_sec = timeline.tempo_map().beat_to_time(sb).as_secs_f64();
        let end_sec = timeline.tempo_map().beat_to_time(eb).as_secs_f64();
        out.push(FloatEvent {
            start_sec,
            end_sec,
            start_beat: sb.as_f64(),
            end_beat: eb.as_f64(),
            start: ev.start,
            end: ev.end,
            easing: easing_spec_from_raw(
                ev.easing_type,
                ev.easing_left,
                ev.easing_right,
                ev.bezier,
                ev.bezier_points.as_deref(),
            ),
        });
    }
    out
}

fn parse_control_track(
    raw: Option<&[RawControlItem]>,
    key: &str,
    default_val: f64,
) -> ControlTrack {
    let Some(items) = raw else {
        return ControlTrack::from_raw(Vec::new(), default_val);
    };
    let mut nodes = Vec::with_capacity(items.len());
    for item in items {
        let val = match key {
            "alpha" => item.alpha.unwrap_or(default_val),
            "pos" => item.pos.unwrap_or(default_val),
            "size" => item.size.unwrap_or(default_val),
            "skew" => item.skew.unwrap_or(default_val),
            "y" => item.y.unwrap_or(default_val),
            _ => default_val,
        };
        nodes.push(ControlNode {
            x: item.x,
            value: val,
            easing: item.easing,
        });
    }
    ControlTrack::from_raw(nodes, default_val)
}

fn normalize_rgb(c: [f32; 3]) -> [f32; 4] {
    let scale = if c[0] > 1.0 || c[1] > 1.0 || c[2] > 1.0 {
        1.0 / 255.0
    } else {
        1.0
    };
    [
        (c[0] * scale).clamp(0.0, 1.0),
        (c[1] * scale).clamp(0.0, 1.0),
        (c[2] * scale).clamp(0.0, 1.0),
        1.0,
    ]
}

fn parse_rpe_chart_impl(
    chart_json: &str,
    extra_json: Option<&str>,
) -> Result<PhigrosChart, ModeError> {
    let raw: RawRpeChart = serde_json::from_str(chart_json)
        .map_err(|e| ModeError(format!("RPE JSON parse error: {e}")))?;

    let mut diagnostics = Vec::new();
    let global_changes = build_tempo_changes(&raw.bpm_list, 1.0);
    let global_tempo = TempoMap::new(&global_changes, playless_core::MusicTime::ZERO)
        .map_err(|e| ModeError(format!("Invalid BPMList: {e}")))?;
    let global_timeline = MusicalTimeline::new(global_tempo, MeterMap::default(), Vec::new());

    let default_integrate_speed = raw.meta.rpe_version.unwrap_or(0) >= 170;

    let mut lines = Vec::with_capacity(raw.judge_line_list.len());
    let mut max_time_sec = 0.0_f64;

    struct StagedNote {
        note: ChartNote,
        quant_beat: i64,
        tint: Option<[f32; 3]>,
        tint_hit_effects: Option<[f32; 3]>,
        judge_size: Option<f32>,
        judge_area: Option<f32>,
        z_index: Option<f32>,
        z_index_hit_effects: Option<f32>,
        hitsound_slot: Option<u32>,
    }
    let mut staged_notes: Vec<StagedNote> = Vec::new();
    let mut beat_counts: HashMap<i64, u32> = HashMap::new();
    let mut custom_hitsounds: Vec<String> = Vec::new();
    let mut hitsound_lookup: HashMap<String, u32> = HashMap::new();
    let mut custom_fonts: Vec<String> = Vec::new();
    let mut font_seen: HashMap<String, usize> = HashMap::new();

    let line_count = raw.judge_line_list.len();
    for (idx, rl) in raw.judge_line_list.iter().enumerate() {
        let bpm_factor = if rl.bpmfactor.is_finite() && rl.bpmfactor > 0.0 {
            rl.bpmfactor
        } else {
            1.0
        };
        let line_changes = build_tempo_changes(&raw.bpm_list, bpm_factor);
        let line_tempo = TempoMap::new(&line_changes, playless_core::MusicTime::ZERO)
            .map_err(|e| ModeError(format!("Invalid line BPM table: {e}")))?;
        let line_timeline = MusicalTimeline::new(line_tempo, MeterMap::default(), Vec::new());

        let integrate_easings = rl
            .integrate_speed_easings
            .unwrap_or(default_integrate_speed);

        let mut event_layers = Vec::new();
        let mut speed_layers = Vec::new();
        for layer_opt in &rl.event_layers {
            let Some(layer) = layer_opt else {
                continue;
            };
            let mx = convert_float_events(layer.move_x_events.as_deref(), &line_timeline);
            let my = convert_float_events(layer.move_y_events.as_deref(), &line_timeline);
            let rot = convert_float_events(layer.rotate_events.as_deref(), &line_timeline);
            let alpha = convert_float_events(layer.alpha_events.as_deref(), &line_timeline);
            let spd_raw = convert_float_events(layer.speed_events.as_deref(), &line_timeline);

            for e in mx
                .iter()
                .chain(&my)
                .chain(&rot)
                .chain(&alpha)
                .chain(&spd_raw)
            {
                max_time_sec = max_time_sec.max(e.end_sec);
            }

            if !spd_raw.is_empty() {
                let spd_events: Vec<SpeedEvent> = spd_raw
                    .into_iter()
                    .map(|e| {
                        SpeedEvent::new(
                            e.start_sec,
                            e.end_sec,
                            e.start_beat,
                            e.end_beat,
                            e.start,
                            e.end,
                            e.easing,
                        )
                    })
                    .collect();
                speed_layers.push(SpeedLayer::build(spd_events, integrate_easings));
            }

            if !mx.is_empty() || !my.is_empty() || !rot.is_empty() || !alpha.is_empty() {
                event_layers.push(EventLayer {
                    move_x: FloatTrack::new(mx, 0.0),
                    move_y: FloatTrack::new(my, 0.0),
                    rotate: FloatTrack::new(rot, 0.0),
                    alpha: if alpha.is_empty() {
                        None
                    } else {
                        Some(FloatTrack::new(alpha, 255.0))
                    },
                });
            }
        }

        let speed_track = SpeedTrack {
            layers: speed_layers,
            integrate_easings,
        };

        let (scale_x, scale_y, color, text, incline, gif) = if let Some(ext) = &rl.extended {
            if ext.paint_events.as_ref().is_some_and(|v| !v.is_empty()) {
                diagnostics.push(format!(
                    "line {idx}: paintEvents not yet supported and skipped"
                ));
            }
            let gif = ext
                .gif_events
                .as_deref()
                .filter(|v| !v.is_empty())
                .map(|raw_gif| {
                    FloatTrack::new(convert_float_events(Some(raw_gif), &line_timeline), 0.0)
                });
            let sx = FloatTrack::new(
                convert_float_events(ext.scale_x_events.as_deref(), &line_timeline),
                1.0,
            );
            let sy = FloatTrack::new(
                convert_float_events(ext.scale_y_events.as_deref(), &line_timeline),
                1.0,
            );
            let inc = FloatTrack::new(
                convert_float_events(ext.incline_events.as_deref(), &line_timeline),
                0.0,
            );
            let col_events = ext
                .color_events
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|c| {
                    let sb = triple_to_beat(c.start_time);
                    let eb = triple_to_beat(c.end_time).max(sb);
                    ColorEvent {
                        start_sec: line_timeline.tempo_map().beat_to_time(sb).as_secs_f64(),
                        end_sec: line_timeline.tempo_map().beat_to_time(eb).as_secs_f64(),
                        start: normalize_rgb(c.start),
                        end: normalize_rgb(c.end),
                        easing: easing_spec_from_raw(
                            c.easing_type,
                            c.easing_left,
                            c.easing_right,
                            c.bezier,
                            c.bezier_points.as_deref(),
                        ),
                    }
                })
                .collect();
            let txt_events = ext
                .text_events
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|t| {
                    let ev = t.to_event(&line_timeline);
                    if let Some(ref f_name) = ev.font {
                        let key = f_name.to_ascii_lowercase();
                        if let std::collections::hash_map::Entry::Vacant(e) = font_seen.entry(key) {
                            e.insert(custom_fonts.len());
                            custom_fonts.push(f_name.clone());
                        }
                    }
                    ev
                })
                .collect();
            (
                sx,
                sy,
                ColorTrack::new(col_events),
                TextTrack::new(txt_events),
                inc,
                gif,
            )
        } else {
            (
                FloatTrack::new(Vec::new(), 1.0),
                FloatTrack::new(Vec::new(), 1.0),
                ColorTrack::default(),
                TextTrack::default(),
                FloatTrack::new(Vec::new(), 0.0),
                None,
            )
        };

        if let Some(raw_notes) = &rl.notes {
            for rn in raw_notes {
                let kind = match rn.kind {
                    1 => NoteKind::Tap,
                    2 => NoteKind::Hold,
                    3 => NoteKind::Flick,
                    4 => NoteKind::Drag,
                    _ => NoteKind::Tap,
                };
                let sb = triple_to_beat(rn.start_time);
                let eb = if kind == NoteKind::Hold {
                    triple_to_beat(rn.end_time)
                } else {
                    sb
                };
                let hit_sec = line_timeline.tempo_map().beat_to_time(sb).as_secs_f64();
                let end_sec = line_timeline.tempo_map().beat_to_time(eb).as_secs_f64();
                let baked_height = speed_track.height_at(hit_sec);
                let end_height = if kind == NoteKind::Hold {
                    speed_track.height_at(end_sec)
                } else {
                    baked_height
                };
                max_time_sec = max_time_sec.max(hit_sec).max(end_sec);

                let sb_f64 = sb.as_f64();
                let quant_beat = (hit_sec * 10_000.0).round() as i64;
                *beat_counts.entry(quant_beat).or_insert(0) += 1;

                let hitsound_slot = rn
                    .hitsound
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|name| {
                        let key = name.replace('\\', "/").to_ascii_lowercase();
                        if let Some(&slot) = hitsound_lookup.get(&key) {
                            slot
                        } else {
                            let slot = CUSTOM_HITSOUND_BASE + custom_hitsounds.len() as u32;
                            hitsound_lookup.insert(key, slot);
                            custom_hitsounds.push(name.to_string());
                            slot
                        }
                    });

                staged_notes.push(StagedNote {
                    note: ChartNote {
                        id: 0,
                        line_index: idx as u32,
                        kind,
                        hit_time_sec: hit_sec,
                        end_time_sec: end_sec,
                        start_beat: sb_f64,
                        end_beat: eb.as_f64(),
                        baked_height,
                        end_height,
                        position_x: rn.position_x,
                        y_offset_scaled: rn.y_offset * rn.speed,
                        speed: rn.speed,
                        size: rn.size.max(0.0),
                        alpha: (rn.alpha.clamp(0.0, 255.0)) / 255.0,
                        visible_time: rn.visible_time,
                        above: rn.above == 1,
                        is_fake: rn.is_fake != 0,
                        is_highlight: false,
                    },
                    quant_beat,
                    tint: rn.tint.map(|c| {
                        let n = normalize_rgb(c);
                        [n[0], n[1], n[2]]
                    }),
                    tint_hit_effects: rn.tint_hit_effects.map(|c| {
                        let n = normalize_rgb(c);
                        [n[0], n[1], n[2]]
                    }),
                    judge_size: rn.judge_size,
                    judge_area: rn.judge_area,
                    z_index: rn.z_index,
                    z_index_hit_effects: rn.z_index_hit_effects,
                    hitsound_slot,
                });
            }
        }

        let father =
            if rl.father >= 0 && (rl.father as usize) < line_count && (rl.father as usize) != idx {
                Some(rl.father as usize)
            } else {
                None
            };

        lines.push(JudgeLine {
            index: idx,
            father,
            rotate_with_father: rl.rotate_with_father,
            z_order: rl.z_order,
            z_index: rl.z_index,
            is_cover: rl.is_cover != 0,
            bpm_factor,
            anchor: rl.anchor,
            attach_ui: rl.attach_ui.as_deref().and_then(AttachUi::from_rpe_str),
            texture: rl.texture.clone(),
            scale_on_notes: rl.scale_on_notes,
            appearance_on_attach: rl.appearance_on_attach,
            event_layers,
            scale_x,
            scale_y,
            color,
            text,
            incline,
            gif,
            alpha_ctrl: parse_control_track(rl.alpha_control.as_deref(), "alpha", 1.0),
            pos_ctrl: parse_control_track(rl.pos_control.as_deref(), "pos", 1.0),
            size_ctrl: parse_control_track(rl.size_control.as_deref(), "size", 1.0),
            skew_ctrl: parse_control_track(rl.skew_control.as_deref(), "skew", 0.0),
            y_ctrl: parse_control_track(rl.y_control.as_deref(), "y", 1.0),
            speed_track,
            line_timeline,
        });
    }

    // Apply multi-hit highlights and stably sort notes globally while remapping sparse extras.
    for sn in &mut staged_notes {
        if beat_counts.get(&sn.quant_beat).copied().unwrap_or(0) >= 2 {
            sn.note.is_highlight = true;
        }
    }

    let mut perm: Vec<usize> = (0..staged_notes.len()).collect();
    perm.sort_by(|&a, &b| {
        staged_notes[a]
            .note
            .hit_time_sec
            .total_cmp(&staged_notes[b].note.hit_time_sec)
            .then_with(|| a.cmp(&b))
    });

    let mut notes = Vec::with_capacity(staged_notes.len());
    let mut extras = NoteExtras::default();
    let mut hittable_count = 0_u32;

    for (sorted_idx, &orig_idx) in perm.iter().enumerate() {
        let sn = &staged_notes[orig_idx];
        let mut note = sn.note;
        let nid = sorted_idx as u32;
        note.id = nid;
        if !note.is_fake {
            hittable_count += 1;
        }
        notes.push(note);

        if let Some(v) = sn.tint {
            extras.tint.push((nid, v));
        }
        if let Some(v) = sn.tint_hit_effects {
            extras.tint_hit_effects.push((nid, v));
        }
        if let Some(v) = sn.judge_size {
            extras.judge_size.push((nid, v));
        }
        if let Some(v) = sn.judge_area {
            extras.judge_area.push((nid, v));
        }
        if let Some(v) = sn.z_index {
            extras.z_index.push((nid, v));
        }
        if let Some(v) = sn.z_index_hit_effects {
            extras.z_index_hit_effects.push((nid, v));
        }
        if let Some(v) = sn.hitsound_slot {
            extras.hitsound.push((nid, v));
        }
    }

    let topo_order = compute_topo_order(&mut lines, &mut diagnostics);
    let mut line_draw_order: Vec<usize> = (0..lines.len()).collect();
    line_draw_order.sort_by(|&a, &b| {
        let za = lines[a].z_index.unwrap_or(lines[a].z_order as f32);
        let zb = lines[b].z_index.unwrap_or(lines[b].z_order as f32);
        za.total_cmp(&zb).then_with(|| a.cmp(&b))
    });

    let mut custom_shaders: Vec<(ShaderId, String)> = Vec::new();
    let (effects, videos) = if let Some(ex_str) = extra_json {
        parse_extra_section(
            ex_str,
            &global_timeline,
            &global_changes,
            lines.len(),
            &mut max_time_sec,
            &mut custom_shaders,
            &mut diagnostics,
        )
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(PhigrosChart {
        meta: ChartMeta {
            name: raw.meta.name,
            composer: raw.meta.composer,
            charter: raw.meta.charter,
            illustration: raw.meta.illustration,
            level: raw.meta.level,
            rpe_version: raw.meta.rpe_version,
            offset_ms: raw.meta.offset,
            min_aspect: Some(RPE_MIN_ASPECT),
            max_aspect: Some(RPE_MAX_ASPECT),
        },
        timeline: global_timeline,
        lines,
        topo_order,
        line_draw_order,
        notes,
        extras,
        effects,
        videos,
        noise_blocks: Vec::new(),
        custom_hitsounds,
        custom_fonts,
        custom_shaders,
        duration_sec: raw
            .meta
            .duration
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(0.0)
            .max((max_time_sec + 1.5).max(3.0)),
        hittable_count,
        diagnostics,
    })
}

pub fn parse_rpe_chart(
    chart_json: &str,
    extra_json: Option<&str>,
) -> Result<PhigrosChart, ModeError> {
    parse_rpe_chart_impl(chart_json, extra_json)
}

fn compute_topo_order(lines: &mut [JudgeLine], diagnostics: &mut Vec<String>) -> Vec<usize> {
    let n = lines.len();
    // 0 = unvisited, 1 = visiting, 2 = done
    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);

    fn visit(
        u: usize,
        lines: &mut [JudgeLine],
        state: &mut [u8],
        order: &mut Vec<usize>,
        diagnostics: &mut Vec<String>,
    ) {
        if state[u] == 2 {
            return;
        }
        state[u] = 1;
        if let Some(p) = lines[u].father {
            if state[p] == 1 {
                diagnostics.push(format!("line {u}: cycle broken on father={p}"));
                lines[u].father = None;
            } else if state[p] == 0 {
                visit(p, lines, state, order, diagnostics);
            }
        }
        state[u] = 2;
        order.push(u);
    }

    for i in 0..n {
        if state[i] == 0 {
            visit(i, lines, &mut state, &mut order, diagnostics);
        }
    }
    order
}

fn parse_extra_section(
    extra_json: &str,
    timeline: &MusicalTimeline,
    chart_tempo: &[TempoChange],
    line_count: usize,
    max_time_sec: &mut f64,
    custom_shaders: &mut Vec<(ShaderId, String)>,
    diagnostics: &mut Vec<String>,
) -> (Vec<ShaderEffectIr>, Vec<VideoIr>) {
    let Ok(raw) = serde_json::from_str::<RawExtra>(extra_json) else {
        diagnostics.push("extra.json: invalid JSON ignored".to_string());
        return (Vec::new(), Vec::new());
    };
    let has_timed_items = !raw.effects.is_empty() || !raw.videos.is_empty();
    let extra_timeline_owned = match parse_extra_bpm_changes(raw.bpm.as_ref()) {
        ExtraBpmParse::Absent => None,
        ExtraBpmParse::Invalid => {
            if has_timed_items {
                diagnostics.push(
                    "extra.json: malformed bpm table ignored; using chart timeline".to_string(),
                );
            }
            None
        }
        ExtraBpmParse::Valid(changes) => {
            if tempo_changes_equivalent(&changes, chart_tempo) {
                None
            } else {
                match TempoMap::new(&changes, playless_core::MusicTime::ZERO) {
                    Ok(tm) => {
                        if has_timed_items {
                            diagnostics.push(
                                "extra.json: bpm table differs from chart BPMList; using extra.json timeline"
                                    .to_string(),
                            );
                        }
                        Some(MusicalTimeline::new(tm, MeterMap::default(), Vec::new()))
                    }
                    Err(_) => {
                        if has_timed_items {
                            diagnostics.push(
                                "extra.json: malformed bpm table ignored; using chart timeline"
                                    .to_string(),
                            );
                        }
                        None
                    }
                }
            }
        }
    };
    let active_timeline = extra_timeline_owned.as_ref().unwrap_or(timeline);

    let videos = parse_extra_videos(&raw.videos, active_timeline, line_count, diagnostics);

    let mut shader_map: HashMap<String, ShaderId> = HashMap::new();
    let mut out = Vec::new();
    for ef in raw.effects {
        let raw_shader = ef.shader.trim();
        // A leading `/` is an explicit asset reference (PhiZone convention), so even
        // `/vignette.glsl` must be compiled as a custom shader instead of resolving to the
        // built-in `vignette` shader. Built-in names remain accepted without the slash.
        let explicit_asset_ref = raw_shader.starts_with('/');
        let shader_name = raw_shader.trim_start_matches('/').to_string();
        if shader_name.is_empty() {
            continue;
        }
        let shader_id = if !explicit_asset_ref {
            if let Some(builtin) = ShaderId::from_name(raw_shader) {
                builtin
            } else {
                resolve_custom_shader_id(&shader_name, &mut shader_map, custom_shaders)
            }
        } else {
            resolve_custom_shader_id(&shader_name, &mut shader_map, custom_shaders)
        };
        let sb = triple_to_beat(ef.start);
        let eb = triple_to_beat(ef.end).max(sb);
        let start_sec = active_timeline.tempo_map().beat_to_time(sb).as_secs_f64();
        let end_sec = active_timeline.tempo_map().beat_to_time(eb).as_secs_f64();
        *max_time_sec = (*max_time_sec).max(end_sec);

        let mut vars = Vec::new();
        for (name, val) in ef.vars {
            if let Some(parsed) = parse_extra_var(&name, &val, active_timeline, diagnostics) {
                vars.push(parsed);
            }
        }

        let target_range = match &ef.target_range {
            Some(tr) => match (tr.min_z_index, tr.max_z_index) {
                (Some(min_z), Some(max_z))
                    if min_z.is_finite() && max_z.is_finite() && max_z > min_z =>
                {
                    Some(TargetRangeIr {
                        min_z,
                        max_z,
                        exclusive: tr.exclusive,
                    })
                }
                (Some(min_z), Some(max_z)) => {
                    diagnostics.push(format!(
                        "extra.json: invalid targetRange [{min_z}, {max_z}) for shader `{}` ignored",
                        ef.shader
                    ));
                    None
                }
                _ => {
                    diagnostics.push(format!(
                        "extra.json: incomplete targetRange for shader `{}` ignored",
                        ef.shader
                    ));
                    None
                }
            },
            None => None,
        };

        out.push(ShaderEffectIr {
            start_sec,
            end_sec,
            start_beat: sb.as_f64(),
            end_beat: eb.as_f64(),
            shader_id,
            shader_name: shader_name.clone(),
            global: ef.global,
            target_range,
            vars,
        });
    }
    (out, videos)
}

/// Validates and normalizes a chart-relative video path, rejecting absolute paths,
/// Windows drive prefixes, UNC paths, and `..` traversal components.
pub fn normalize_video_rel_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    if trimmed.starts_with('\\') || normalized.starts_with("//") {
        return None;
    }
    let rel = normalized.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return None;
    }
    let mut parts = Vec::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Result of parsing `extra.json`'s `bpm` field (Phira `BpmForm`: single scalar or `[{"time", "bpm"}]`).
pub(super) enum ExtraBpmParse {
    Absent,
    Valid(Vec<TempoChange>),
    Invalid,
}

pub(super) fn parse_extra_bpm_changes(val: Option<&Value>) -> ExtraBpmParse {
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
            .and_then(parse_json_triple)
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

pub(super) fn tempo_changes_equivalent(a: &[TempoChange], b: &[TempoChange]) -> bool {
    let na = coalesce_tempo_changes(a);
    let nb = coalesce_tempo_changes(b);
    na.len() == nb.len()
        && na
            .iter()
            .zip(&nb)
            .all(|(x, y)| x.start_beat == y.start_beat && (x.bpm - y.bpm).abs() < 1e-4)
}

fn parse_extra_videos(
    raw_videos: &[Value],
    timeline: &MusicalTimeline,
    line_count: usize,
    diagnostics: &mut Vec<String>,
) -> Vec<VideoIr> {
    let mut out = Vec::with_capacity(raw_videos.len());
    for (idx, item) in raw_videos.iter().enumerate() {
        let Ok(rv) = serde_json::from_value::<RawExtraVideo>(item.clone()) else {
            diagnostics.push(format!("extra.json: videos[{idx}] malformed entry skipped"));
            continue;
        };
        let Some(path) = normalize_video_rel_path(&rv.path) else {
            diagnostics.push(format!(
                "extra.json: videos[{idx}] invalid or unsafe path `{}` skipped",
                rv.path
            ));
            continue;
        };
        let scale = match rv.scale.as_deref().map(|s| s.trim()) {
            None | Some("") => VideoScaleMode::CropCenter,
            Some(s) if s.eq_ignore_ascii_case("cropCenter") => VideoScaleMode::CropCenter,
            Some(s) if s.eq_ignore_ascii_case("inside") => VideoScaleMode::Inside,
            Some(s) if s.eq_ignore_ascii_case("fit") => VideoScaleMode::Fit,
            Some(other) => {
                diagnostics.push(format!(
                    "extra.json: videos[{idx}] unknown scale `{other}`, falling back to cropCenter"
                ));
                VideoScaleMode::CropCenter
            }
        };
        let z_index = match rv.z_index {
            Some(z) if z.is_finite() => z,
            Some(z) => {
                diagnostics.push(format!(
                    "extra.json: videos[{idx}] non-finite zIndex `{z}`, falling back to 1.0"
                ));
                1.0
            }
            None => 1.0,
        };
        let attach = if let Some(att) = rv.attach {
            let Some(line_raw) = att.line else {
                diagnostics.push(format!(
                    "extra.json: videos[{idx}] attach missing `line`, video skipped"
                ));
                continue;
            };
            if line_raw < 0 || (line_raw as usize) >= line_count {
                diagnostics.push(format!(
                    "extra.json: videos[{idx}] attach.line={line_raw} out of bounds (0..{line_count}), video skipped"
                ));
                continue;
            }
            let finite_or_one = |v: Option<f32>| match v {
                Some(x) if x.is_finite() => x,
                _ => 1.0,
            };
            let scale_x_mode = match att.scale_x_mode.unwrap_or(0) {
                m @ 0..=3 => m as u8,
                other => {
                    diagnostics.push(format!(
                        "extra.json: videos[{idx}] invalid scaleXMode={other}, falling back to 0"
                    ));
                    0
                }
            };
            let scale_y_mode = match att.scale_y_mode.unwrap_or(0) {
                m @ 0..=2 => m as u8,
                other => {
                    diagnostics.push(format!(
                        "extra.json: videos[{idx}] invalid scaleYMode={other}, falling back to 0"
                    ));
                    0
                }
            };
            Some(VideoAttachIr {
                line: line_raw as usize,
                position_x_factor: finite_or_one(att.position_x_factor),
                position_y_factor: finite_or_one(att.position_y_factor),
                rotation_factor: finite_or_one(att.rotation_factor),
                alpha_factor: finite_or_one(att.alpha_factor),
                tint_factor: finite_or_one(att.tint_factor),
                scale_x_mode,
                scale_y_mode,
            })
        } else {
            None
        };

        let sb = triple_to_beat(rv.time);
        let start_sec = timeline.tempo_map().beat_to_time(sb).as_secs_f64();
        let alpha =
            parse_video_scalar_track(rv.alpha.as_ref(), 1.0, timeline, idx, "alpha", diagnostics);
        let dim = parse_video_scalar_track(rv.dim.as_ref(), 0.0, timeline, idx, "dim", diagnostics);

        out.push(VideoIr {
            path,
            start_sec,
            scale,
            alpha,
            dim,
            z_index,
            attach,
        });
    }
    out
}

fn parse_video_scalar_track(
    val: Option<&Value>,
    default_val: f64,
    timeline: &MusicalTimeline,
    video_idx: usize,
    field: &str,
    diagnostics: &mut Vec<String>,
) -> FloatTrack {
    match val {
        None | Some(Value::Null) => FloatTrack::new(Vec::new(), default_val),
        Some(Value::Number(n)) => {
            let v = n.as_f64().filter(|x| x.is_finite()).unwrap_or(default_val);
            FloatTrack::new(Vec::new(), v)
        }
        Some(Value::Array(arr)) => {
            let mut events = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(obj) = item.as_object() else {
                    diagnostics.push(format!(
                        "extra.json: videos[{video_idx}].{field} contains non-object keyframe ignored"
                    ));
                    continue;
                };
                let (Some(st), Some(et), Some(sv), Some(ev)) = (
                    obj.get("startTime").and_then(parse_json_triple),
                    obj.get("endTime").and_then(parse_json_triple),
                    obj.get("start").and_then(Value::as_f64),
                    obj.get("end").and_then(Value::as_f64),
                ) else {
                    diagnostics.push(format!(
                        "extra.json: videos[{video_idx}].{field} contains incomplete keyframe ignored"
                    ));
                    continue;
                };
                if !sv.is_finite() || !ev.is_finite() {
                    continue;
                }
                let sb = triple_to_beat(st);
                let eb = triple_to_beat(et).max(sb);
                let s_sec = timeline.tempo_map().beat_to_time(sb).as_secs_f64();
                let e_sec = timeline.tempo_map().beat_to_time(eb).as_secs_f64();
                let easing_type = obj.get("easingType").and_then(Value::as_u64).unwrap_or(1) as u8;
                let left = obj.get("easingLeft").and_then(Value::as_f64).unwrap_or(0.0);
                let right = obj
                    .get("easingRight")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                let bezier = obj.get("bezier").and_then(Value::as_u64).unwrap_or(0) as u8;
                let bezier_pts: Option<Vec<f64>> = obj
                    .get("bezierPoints")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_f64).collect());
                let easing =
                    easing_spec_from_raw(easing_type, left, right, bezier, bezier_pts.as_deref());
                events.push(FloatEvent {
                    start_sec: s_sec,
                    end_sec: e_sec,
                    start_beat: sb.as_f64(),
                    end_beat: eb.as_f64(),
                    start: sv,
                    end: ev,
                    easing,
                });
            }
            FloatTrack::new(events, default_val)
        }
        Some(_) => {
            diagnostics.push(format!(
                "extra.json: videos[{video_idx}].{field} has unsupported type, using default {default_val}"
            ));
            FloatTrack::new(Vec::new(), default_val)
        }
    }
}

fn resolve_custom_shader_id(
    shader_name: &str,
    shader_map: &mut HashMap<String, ShaderId>,
    custom_shaders: &mut Vec<(ShaderId, String)>,
) -> ShaderId {
    let key = shader_name.to_ascii_lowercase();
    if let Some(&id) = shader_map.get(&key) {
        id
    } else {
        let id = ShaderId(CUSTOM_SHADER_BASE + custom_shaders.len() as u32);
        shader_map.insert(key, id);
        custom_shaders.push((id, shader_name.to_string()));
        id
    }
}

fn parse_extra_var(
    name: &str,
    val: &Value,
    timeline: &MusicalTimeline,
    diagnostics: &mut Vec<String>,
) -> Option<ShaderVarIr> {
    match val {
        Value::Number(n) => Some(ShaderVarIr {
            name: name.to_string(),
            value: ShaderVarValue::Float(Vec::new(), n.as_f64().unwrap_or(0.0)),
        }),
        Value::Array(arr) => {
            if arr.is_empty() {
                return None;
            }
            if arr.iter().all(Value::is_number) {
                let nums: Vec<f64> = arr.iter().filter_map(Value::as_f64).collect();
                if nums.len() == 2 {
                    return Some(ShaderVarIr {
                        name: name.to_string(),
                        value: ShaderVarValue::Vec2(Vec::new(), Vec::new(), [nums[0], nums[1]]),
                    });
                }
                if nums.len() >= 3 {
                    let c = [nums[0] as f32, nums[1] as f32, nums[2] as f32];
                    let mut col = normalize_rgb(c);
                    if nums.len() >= 4 {
                        let a = nums[3] as f32;
                        col[3] = if a > 1.0 { a / 255.0 } else { a }.clamp(0.0, 1.0);
                    }
                    return Some(ShaderVarIr {
                        name: name.to_string(),
                        value: ShaderVarValue::Color(ColorTrack::default(), col),
                    });
                }
                return None;
            }
            // Keyframe array
            let mut float_events = Vec::new();
            let mut vec2_x = Vec::new();
            let mut vec2_y = Vec::new();
            let mut col_events = Vec::new();

            for item in arr {
                let obj = item.as_object()?;
                let st = parse_json_triple(obj.get("startTime")?)?;
                let et = parse_json_triple(obj.get("endTime")?)?;
                let sb = triple_to_beat(st);
                let eb = triple_to_beat(et).max(sb);
                let s_sec = timeline.tempo_map().beat_to_time(sb).as_secs_f64();
                let e_sec = timeline.tempo_map().beat_to_time(eb).as_secs_f64();
                let easing_type = obj.get("easingType").and_then(Value::as_u64).unwrap_or(1) as u8;
                let left = obj.get("easingLeft").and_then(Value::as_f64).unwrap_or(0.0);
                let right = obj
                    .get("easingRight")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                let bezier = obj.get("bezier").and_then(Value::as_u64).unwrap_or(0) as u8;
                let bezier_pts: Option<Vec<f64>> = obj
                    .get("bezierPoints")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_f64).collect());
                let easing =
                    easing_spec_from_raw(easing_type, left, right, bezier, bezier_pts.as_deref());

                let sv = obj.get("start")?;
                let ev = obj.get("end")?;
                if let (Some(a), Some(b)) = (sv.as_f64(), ev.as_f64()) {
                    float_events.push(FloatEvent {
                        start_sec: s_sec,
                        end_sec: e_sec,
                        start_beat: sb.as_f64(),
                        end_beat: eb.as_f64(),
                        start: a,
                        end: b,
                        easing,
                    });
                } else if let (Some(sa), Some(ea)) = (sv.as_array(), ev.as_array()) {
                    if sa.len() == 2 && ea.len() == 2 {
                        let sx = sa[0].as_f64().unwrap_or(0.0);
                        let sy = sa[1].as_f64().unwrap_or(0.0);
                        let ex = ea[0].as_f64().unwrap_or(0.0);
                        let ey = ea[1].as_f64().unwrap_or(0.0);
                        vec2_x.push(FloatEvent {
                            start_sec: s_sec,
                            end_sec: e_sec,
                            start_beat: sb.as_f64(),
                            end_beat: eb.as_f64(),
                            start: sx,
                            end: ex,
                            easing,
                        });
                        vec2_y.push(FloatEvent {
                            start_sec: s_sec,
                            end_sec: e_sec,
                            start_beat: sb.as_f64(),
                            end_beat: eb.as_f64(),
                            start: sy,
                            end: ey,
                            easing,
                        });
                    } else if sa.len() >= 3 && ea.len() >= 3 {
                        let mut sc = normalize_rgb([
                            sa[0].as_f64().unwrap_or(255.0) as f32,
                            sa[1].as_f64().unwrap_or(255.0) as f32,
                            sa[2].as_f64().unwrap_or(255.0) as f32,
                        ]);
                        let mut ec = normalize_rgb([
                            ea[0].as_f64().unwrap_or(255.0) as f32,
                            ea[1].as_f64().unwrap_or(255.0) as f32,
                            ea[2].as_f64().unwrap_or(255.0) as f32,
                        ]);
                        if sa.len() >= 4 {
                            let a = sa[3].as_f64().unwrap_or(1.0) as f32;
                            sc[3] = if a > 1.0 { a / 255.0 } else { a }.clamp(0.0, 1.0);
                        }
                        if ea.len() >= 4 {
                            let a = ea[3].as_f64().unwrap_or(1.0) as f32;
                            ec[3] = if a > 1.0 { a / 255.0 } else { a }.clamp(0.0, 1.0);
                        }
                        col_events.push(ColorEvent {
                            start_sec: s_sec,
                            end_sec: e_sec,
                            start: sc,
                            end: ec,
                            easing,
                        });
                    }
                }
            }

            if !float_events.is_empty() {
                float_events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
                let def = float_events[0].start;
                return Some(ShaderVarIr {
                    name: name.to_string(),
                    value: ShaderVarValue::Float(float_events, def),
                });
            }
            if !vec2_x.is_empty() {
                vec2_x.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
                vec2_y.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
                let def = [vec2_x[0].start, vec2_y[0].start];
                return Some(ShaderVarIr {
                    name: name.to_string(),
                    value: ShaderVarValue::Vec2(vec2_x, vec2_y, def),
                });
            }
            if !col_events.is_empty() {
                let ct = ColorTrack::new(col_events);
                let def = ct.events[0].start;
                return Some(ShaderVarIr {
                    name: name.to_string(),
                    value: ShaderVarValue::Color(ct, def),
                });
            }
            None
        }
        Value::String(s) => {
            diagnostics.push(format!(
                "extra.json: texture var `{name}={s}` skipped"
            ));
            None
        }
        _ => None,
    }
}

fn parse_json_triple(v: &Value) -> Option<[i64; 3]> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_i64()?, a[1].as_i64()?, a[2].as_i64()?])
}

/// Built-in rich multi-line RPE showcase chart demonstrating dynamic BPM (`140 -> 175`),
/// parent-child `father` + `rotateWithFather`, eased/overlapping speeds, `%P%` text,
/// skew/incline controls, and simultaneous multi-hit `*HL` chords across all 4 note types.
pub fn sample_rpe_chart_json() -> &'static str {
    r#"{
  "META": {
    "RPEVersion": 170,
    "name": "Playless Built-in Showcase",
    "composer": "PhiZone",
    "charter": "Playless Clean-Room",
    "level": "IN Lv.14",
    "offset": 0
  },
  "BPMList": [
    { "startTime": [0, 0, 1], "bpm": 140.0 },
    { "startTime": [8, 0, 1], "bpm": 175.0 }
  ],
  "judgeLineList": [
    {
      "zOrder": 0,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": -70.0, "easingType": 6 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -70.0, "end": 0.0, "easingType": 6 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": -240.0, "end": -240.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": -240.0, "end": -180.0, "easingType": 2 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -180.0, "end": -240.0, "easingType": 2 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [4, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 },
            { "startTime": [4, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": -8.0, "easingType": 6 },
            { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": -8.0, "end": 0.0, "easingType": 6 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 160.0, "end": 255.0, "easingType": 2 },
            { "startTime": [1, 0, 1], "endTime": [16, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": 10.0, "end": 10.0, "easingType": 1 },
            { "startTime": [8, 0, 1], "endTime": [10, 0, 1], "start": 10.0, "end": 13.0, "easingType": 2 },
            { "startTime": [10, 0, 1], "endTime": [16, 0, 1], "start": 13.0, "end": 13.0, "easingType": 1 }
          ]
        }
      ],
      "extended": {
        "inclineEvents": [
          { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 12.0, "end": 12.0, "easingType": 1 }
        ],
        "scaleXEvents": [
          { "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.6, "end": 1.0, "easingType": 2 }
        ]
      },
      "notes": [
        { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": -240.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 240.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [2, 0, 1], "endTime": [2, 0, 1], "positionX": -120.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [2, 1, 2], "endTime": [2, 1, 2], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [3, 0, 1], "endTime": [3, 0, 1], "positionX": 140.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": -160.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 180.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [6, 1, 2], "endTime": [6, 1, 2], "positionX": 80.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 1, "startTime": [8, 0, 1], "endTime": [8, 0, 1], "positionX": -260.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 3, "startTime": [8, 0, 1], "endTime": [8, 0, 1], "positionX": 260.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 2, "startTime": [9, 0, 1], "endTime": [11, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [12, 0, 1], "endTime": [12, 0, 1], "positionX": -150.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [12, 1, 2], "endTime": [12, 1, 2], "positionX": 150.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "father": 0,
      "rotateWithFather": true,
      "zOrder": 1,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 440.0, "end": 440.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": 0.0, "end": 12.0, "easingType": 6 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 210.0, "end": 210.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 9.0, "end": 9.0, "easingType": 1 }
          ]
        }
      ],
      "skewControl": [
        { "x": 0.0, "easing": 1, "skew": 0.0 },
        { "x": 600.0, "easing": 2, "skew": 0.08 }
      ],
      "notes": [
        { "type": 1, "startTime": [3, 0, 1], "endTime": [3, 0, 1], "positionX": -220.0, "above": 2, "alpha": 255, "speed": 1.0, "size": 1.0 },
        { "type": 4, "startTime": [7, 0, 1], "endTime": [7, 0, 1], "positionX": 220.0, "above": 2, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 2,
      "isCover": 0,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": -360.0, "end": -360.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 90.0, "end": 90.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 200.0, "easingType": 2 },
            { "startTime": [2, 0, 1], "endTime": [16, 0, 1], "start": 200.0, "end": 200.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 8.0, "end": 8.0, "easingType": 1 }
          ]
        }
      ],
      "extended": {
        "colorEvents": [
          { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": [130, 210, 255], "end": [255, 225, 160], "easingType": 6 }
        ]
      },
      "notes": [
        { "type": 1, "startTime": [10, 0, 1], "endTime": [10, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 3,
      "isCover": 1,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 360.0, "end": 360.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [12, 0, 1], "start": -90.0, "end": -90.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 200.0, "easingType": 2 },
            { "startTime": [2, 0, 1], "endTime": [16, 0, 1], "start": 200.0, "end": 200.0, "easingType": 1 }
          ],
          "speedEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 8.0, "end": 8.0, "easingType": 1 }
          ]
        }
      ],
      "notes": [
        { "type": 3, "startTime": [11, 0, 1], "endTime": [11, 0, 1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
      ]
    },
    {
      "zOrder": 5,
      "Texture": "line.png",
      "eventLayers": [
        {
          "moveXEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "moveYEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 270.0, "end": 270.0, "easingType": 1 }
          ],
          "rotateEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
          ],
          "alphaEvents": [
            { "startTime": [0, 0, 1], "endTime": [16, 0, 1], "start": 255.0, "end": 255.0, "easingType": 1 }
          ],
          "speedEvents": []
        }
      ],
      "extended": {
        "textEvents": [
          { "startTime": [0, 0, 1], "endTime": [8, 0, 1], "start": "%P%140", "end": "%P%175", "easingType": 4 },
          { "startTime": [8, 0, 1], "endTime": [12, 0, 1], "start": "PLAYLESS", "end": "PLAYLESS PHIGROS", "easingType": 2 }
        ]
      },
      "notes": []
    }
  ]
}"#
}

pub fn sample_extra_json() -> &'static str {
    r#"{
  "effects": [
    {
      "start": [0, 0, 1],
      "end": [16, 0, 1],
      "shader": "vignette",
      "global": false,
      "vars": {
        "extend": 0.25,
        "radius": 14.0,
        "color": [8, 12, 24, 255]
      }
    },
    {
      "start": [7, 1, 2],
      "end": [9, 0, 1],
      "shader": "chromatic",
      "global": true,
      "vars": {
        "power": [
          { "startTime": [7, 1, 2], "endTime": [8, 0, 1], "start": 0.0, "end": 0.015, "easingType": 2 },
          { "startTime": [8, 0, 1], "endTime": [9, 0, 1], "start": 0.015, "end": 0.0, "easingType": 3 }
        ],
        "sampleCount": 5
      }
    }
  ]
}"#
}
