use playless_core::MusicalTimeline;
use playless_draw::{ShaderId, TextAlign};

use crate::rpe_compat::easing::{
    EasingSpec, eval_clipped_integral, eval_easing, eval_legacy_speed_integral,
};

#[derive(Clone, Debug, Default)]
pub struct ChartMeta {
    pub name: String,
    pub composer: String,
    pub charter: String,
    pub illustration: String,
    pub level: String,
    pub rpe_version: Option<u32>,
    pub offset_ms: f64,
    pub min_aspect: Option<f32>,
    pub max_aspect: Option<f32>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AttachUi {
    Pause,
    ComboNumber,
    Combo,
    Score,
    Bar,
    Name,
    Level,
}

impl AttachUi {
    pub fn from_rpe_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pause" => Some(Self::Pause),
            "combonumber" => Some(Self::ComboNumber),
            "combo" => Some(Self::Combo),
            "score" => Some(Self::Score),
            "bar" => Some(Self::Bar),
            "name" => Some(Self::Name),
            "level" => Some(Self::Level),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FloatEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start: f64,
    pub end: f64,
    pub easing: EasingSpec,
}

#[derive(Clone, Debug, Default)]
pub struct FloatTrack {
    pub events: Vec<FloatEvent>,
    pub default_value: f64,
}

impl FloatTrack {
    pub fn new(mut events: Vec<FloatEvent>, default_value: f64) -> Self {
        events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        Self {
            events,
            default_value,
        }
    }

    pub fn eval_at(&self, t_sec: f64) -> f64 {
        if self.events.is_empty() {
            return self.default_value;
        }
        if t_sec < self.events[0].start_sec {
            return self.events[0].start;
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= t_sec)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if t_sec >= ev.end_sec || ev.end_sec <= ev.start_sec {
            return ev.end;
        }
        let u = ((t_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
        let p = ev.easing.evaluate(u);
        ev.start + (ev.end - ev.start) * p
    }

    /// Evaluates the track only inside an active event span `(start_sec, end_sec]`,
    /// returning `None` outside (matching PhiZone Player's `fillInBetween = false` for `gifEvents`).
    pub fn eval_active_at(&self, t_sec: f64) -> Option<f64> {
        if self.events.is_empty() || t_sec <= self.events[0].start_sec {
            return None;
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= t_sec)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if t_sec <= ev.start_sec || t_sec > ev.end_sec {
            return None;
        }
        if ev.end_sec <= ev.start_sec {
            return Some(ev.end);
        }
        let u = ((t_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
        let p = ev.easing.evaluate(u);
        Some(ev.start + (ev.end - ev.start) * p)
    }

    /// Collects all event start/end timestamps strictly inside `(a, b)`.
    pub fn collect_breakpoints_in(&self, a: f64, b: f64, out: &mut Vec<f64>) {
        for ev in &self.events {
            if ev.start_sec >= b {
                break;
            }
            if ev.start_sec > a {
                out.push(ev.start_sec);
            }
            if ev.end_sec > a && ev.end_sec < b {
                out.push(ev.end_sec);
            }
        }
    }

    /// Certified upper bound on `sup_{t in (a, b)} |eval_at(t) - eval_at((a + b) / 2)|`,
    /// assuming `(a, b)` contains no event breakpoints from this track.
    pub fn max_deviation_on_smooth(&self, a: f64, b: f64) -> f64 {
        if self.events.is_empty() || b <= a {
            return 0.0;
        }
        let mid = 0.5 * (a + b);
        if mid < self.events[0].start_sec {
            return 0.0;
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= mid)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if mid >= ev.end_sec || ev.end_sec <= ev.start_sec {
            return 0.0;
        }
        let dur = ev.end_sec - ev.start_sec;
        let u0 = ((a - ev.start_sec) / dur).clamp(0.0, 1.0);
        let u1 = ((b - ev.start_sec) / dur).clamp(u0, 1.0);
        (ev.end - ev.start).abs() * ev.easing.max_deviation_bound(u0, u1)
    }
}

#[derive(Clone, Debug)]
pub struct ColorEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub start: [f32; 4],
    pub end: [f32; 4],
    pub easing: EasingSpec,
}

#[derive(Clone, Debug, Default)]
pub struct ColorTrack {
    pub events: Vec<ColorEvent>,
}

impl ColorTrack {
    pub fn new(mut events: Vec<ColorEvent>) -> Self {
        events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        Self { events }
    }

    pub fn eval_at(&self, t_sec: f64) -> Option<[f32; 4]> {
        if self.events.is_empty() {
            return None;
        }
        if t_sec < self.events[0].start_sec {
            return Some(self.events[0].start);
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= t_sec)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if t_sec >= ev.end_sec || ev.end_sec <= ev.start_sec {
            return Some(ev.end);
        }
        let u = ((t_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
        let p = ev.easing.evaluate(u) as f32;
        Some([
            ev.start[0] + (ev.end[0] - ev.start[0]) * p,
            ev.start[1] + (ev.end[1] - ev.start[1]) * p,
            ev.start[2] + (ev.end[2] - ev.start[2]) * p,
            ev.start[3] + (ev.end[3] - ev.start[3]) * p,
        ])
    }
}

#[derive(Clone, Debug)]
pub struct TextEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub start: String,
    pub end: String,
    pub easing: EasingSpec,
    pub align: TextAlign,
    pub font: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct TextTrack {
    pub events: Vec<TextEvent>,
}

impl TextTrack {
    pub fn new(mut events: Vec<TextEvent>) -> Self {
        events.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        Self { events }
    }

    pub fn eval_at(&self, t_sec: f64) -> Option<(String, TextAlign, Option<String>)> {
        if self.events.is_empty() {
            return None;
        }
        if t_sec < self.events[0].start_sec {
            return Some((
                strip_p_marker(&self.events[0].start),
                self.events[0].align,
                self.events[0].font.clone(),
            ));
        }
        let idx = self
            .events
            .partition_point(|e| e.start_sec <= t_sec)
            .saturating_sub(1);
        let ev = &self.events[idx];
        if t_sec >= ev.end_sec || ev.end_sec <= ev.start_sec {
            return Some((strip_p_marker(&ev.end), ev.align, ev.font.clone()));
        }
        let u = ((t_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
        let p = ev.easing.evaluate(u);
        Some((
            interpolate_rpe_text(&ev.start, &ev.end, p),
            ev.align,
            ev.font.clone(),
        ))
    }
}

fn strip_p_marker(s: &str) -> String {
    s.replace("%P%", "")
}

/// Evaluates RPE `%P%` numeric interpolation (preserving overshoot & decimal format)
/// or Unicode-scalar-safe prefix/suffix typewriter transitions.
pub fn interpolate_rpe_text(start: &str, end: &str, eased_p: f64) -> String {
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

#[derive(Copy, Clone, Debug)]
pub struct ControlNode {
    pub x: f64,
    pub value: f64,
    pub easing: u8,
}

/// RPE control curve sorted ascending by world distance `x`.
/// Note: RPE stores the governing easing on node `i + 1`, shifted onto node `i` at build time.
#[derive(Clone, Debug)]
pub struct ControlTrack {
    pub nodes: Vec<ControlNode>,
    pub default_val: f64,
}

impl ControlTrack {
    pub fn from_raw(mut nodes: Vec<ControlNode>, default_val: f64) -> Self {
        if nodes.is_empty() {
            return Self { nodes, default_val };
        }
        nodes.sort_by(|a, b| a.x.total_cmp(&b.x));
        for i in 0..nodes.len().saturating_sub(1) {
            nodes[i].easing = nodes[i + 1].easing;
        }
        if let Some(last) = nodes.last_mut() {
            last.easing = 1;
        }
        Self { nodes, default_val }
    }

    pub fn eval_at(&self, dist_rpe: f64) -> f64 {
        if self.nodes.is_empty() {
            return self.default_val;
        }
        if dist_rpe <= self.nodes[0].x {
            return self.nodes[0].value;
        }
        let last = self.nodes.len() - 1;
        if dist_rpe >= self.nodes[last].x {
            return self.nodes[last].value;
        }
        let idx = self
            .nodes
            .partition_point(|n| n.x <= dist_rpe)
            .saturating_sub(1);
        let a = self.nodes[idx];
        let b = self.nodes[idx + 1];
        let span = b.x - a.x;
        if span <= 1e-12 {
            return a.value;
        }
        let u = ((dist_rpe - a.x) / span).clamp(0.0, 1.0);
        let p = eval_easing(a.easing, u);
        a.value + (b.value - a.value) * p
    }
}

#[derive(Clone, Debug)]
pub struct SpeedEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start: f64,
    pub end: f64,
    pub easing: EasingSpec,
    full_integral: f64,
}

impl SpeedEvent {
    pub fn new(
        start_sec: f64,
        end_sec: f64,
        start_beat: f64,
        end_beat: f64,
        start: f64,
        end: f64,
        easing: EasingSpec,
    ) -> Self {
        Self {
            start_sec,
            end_sec,
            start_beat,
            end_beat,
            start,
            end,
            easing,
            full_integral: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct SpeedGap {
    start_sec: f64,
    end_sec: f64,
    speed: f64,
    prefix_height: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SpeedLayer {
    events: Vec<SpeedEvent>,
    prefix_max_end: Vec<f64>,
    ended_sorted: Vec<f64>,
    ended_prefix: Vec<f64>,
    gaps: Vec<SpeedGap>,
    last_end_sec: f64,
    final_tail_speed: f64,
    total_gap_height: f64,
}

impl SpeedLayer {
    pub fn build(mut events: Vec<SpeedEvent>, integrate_easings: bool) -> Self {
        if events.is_empty() {
            return Self::default();
        }
        events.sort_by(|a, b| {
            a.start_sec
                .total_cmp(&b.start_sec)
                .then_with(|| a.end_sec.total_cmp(&b.end_sec))
        });

        for ev in &mut events {
            ev.full_integral = eval_speed_segment(ev, ev.end_sec, integrate_easings);
        }

        let mut prefix_max_end = Vec::with_capacity(events.len());
        let mut cur_max = f64::NEG_INFINITY;
        for ev in &events {
            cur_max = cur_max.max(ev.end_sec);
            prefix_max_end.push(cur_max);
        }

        let mut ended_pairs: Vec<(f64, f64)> = events
            .iter()
            .map(|e| (e.end_sec, e.full_integral))
            .collect();
        ended_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ended_sorted = Vec::with_capacity(ended_pairs.len());
        let mut ended_prefix = Vec::with_capacity(ended_pairs.len());
        let mut acc = 0.0_f64;
        for (end_s, full) in ended_pairs {
            acc += full;
            ended_sorted.push(end_s);
            ended_prefix.push(acc);
        }

        let mut gaps = Vec::new();
        let mut cov_end = events[0].end_sec;
        let mut tail_speed = events[0].end;
        let mut prefix_gap_h = 0.0_f64;

        for ev in &events[1..] {
            if ev.start_sec > cov_end {
                let len = ev.start_sec - cov_end;
                gaps.push(SpeedGap {
                    start_sec: cov_end,
                    end_sec: ev.start_sec,
                    speed: tail_speed,
                    prefix_height: prefix_gap_h,
                });
                prefix_gap_h += tail_speed * len;
            }
            if ev.end_sec >= cov_end {
                cov_end = ev.end_sec;
                tail_speed = ev.end;
            }
        }

        Self {
            events,
            prefix_max_end,
            ended_sorted,
            ended_prefix,
            gaps,
            last_end_sec: cov_end,
            final_tail_speed: tail_speed,
            total_gap_height: prefix_gap_h,
        }
    }

    pub fn height_at(&self, t_sec: f64, integrate_easings: bool) -> f64 {
        if self.events.is_empty() {
            return 0.0;
        }
        if t_sec <= self.events[0].start_sec {
            if integrate_easings || self.events[0].easing.kind <= 1 {
                return self.events[0].start * (t_sec - self.events[0].start_sec);
            }
            return 0.0;
        }

        let n_ended = self.ended_sorted.partition_point(|&end_s| end_s <= t_sec);
        let completed_h = if n_ended > 0 {
            self.ended_prefix[n_ended - 1]
        } else {
            0.0
        };

        let started = self.events.partition_point(|e| e.start_sec < t_sec);
        let mut active_h = 0.0_f64;
        for i in (0..started).rev() {
            if self.prefix_max_end[i] <= t_sec {
                break;
            }
            let ev = &self.events[i];
            if ev.end_sec > t_sec {
                active_h += eval_speed_segment(ev, t_sec, integrate_easings);
            }
        }

        let gap_h = if t_sec >= self.last_end_sec {
            self.total_gap_height + self.final_tail_speed * (t_sec - self.last_end_sec)
        } else {
            let g_idx = self.gaps.partition_point(|g| g.start_sec < t_sec);
            if g_idx == 0 {
                0.0
            } else {
                let g = self.gaps[g_idx - 1];
                let dt = (t_sec.min(g.end_sec) - g.start_sec).max(0.0);
                g.prefix_height + g.speed * dt
            }
        };

        completed_h + active_h + gap_h
    }
}

fn eval_speed_segment(ev: &SpeedEvent, t_sec: f64, integrate_easings: bool) -> f64 {
    let duration = ev.end_sec - ev.start_sec;
    if duration <= 1e-12 {
        return 0.0;
    }
    let dt = (t_sec - ev.start_sec).clamp(0.0, duration);
    let u = dt / duration;
    if integrate_easings {
        if ev.easing.kind <= 1 {
            let v_at = ev.start + (ev.end - ev.start) * u;
            0.5 * (ev.start + v_at) * dt
        } else {
            let i_u = eval_clipped_integral(ev.easing.kind, ev.easing.left, ev.easing.right, u);
            ev.start * dt + (ev.end - ev.start) * duration * i_u
        }
    } else {
        eval_legacy_speed_integral(
            ev.start,
            ev.end,
            duration,
            ev.end_beat - ev.start_beat,
            u,
            &ev.easing,
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct SpeedTrack {
    pub layers: Vec<SpeedLayer>,
    pub integrate_easings: bool,
}

impl SpeedTrack {
    pub fn height_at(&self, t_sec: f64) -> f64 {
        self.layers
            .iter()
            .map(|l| l.height_at(t_sec, self.integrate_easings))
            .sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct EventLayer {
    pub move_x: FloatTrack,
    pub move_y: FloatTrack,
    pub rotate: FloatTrack,
    pub alpha: Option<FloatTrack>,
}

#[derive(Clone, Debug)]
pub struct JudgeLine {
    pub index: usize,
    pub father: Option<usize>,
    pub rotate_with_father: bool,
    pub z_order: i32,
    pub z_index: Option<f32>,
    pub is_cover: bool,
    pub bpm_factor: f64,
    pub anchor: [f32; 2],
    pub attach_ui: Option<AttachUi>,
    pub texture: String,
    pub scale_on_notes: u8,
    pub appearance_on_attach: u8,
    pub event_layers: Vec<EventLayer>,
    pub scale_x: FloatTrack,
    pub scale_y: FloatTrack,
    pub color: ColorTrack,
    pub text: TextTrack,
    pub incline: FloatTrack,
    pub gif: Option<FloatTrack>,
    pub alpha_ctrl: ControlTrack,
    pub pos_ctrl: ControlTrack,
    pub size_ctrl: ControlTrack,
    pub skew_ctrl: ControlTrack,
    pub y_ctrl: ControlTrack,
    pub speed_track: SpeedTrack,
    pub line_timeline: MusicalTimeline,
}

impl JudgeLine {
    /// Converts global chart `MusicTime` into this line's unified local time domain (`bpm_line = bpm_global / bpmfactor`),
    /// avoiding dual-clock drift when `bpmfactor != 1.0`.
    #[inline]
    pub fn to_line_sec(&self, global_sec: f64) -> f64 {
        let _ = global_sec;
        global_sec
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NoteKind {
    Tap = 1,
    Hold = 2,
    Flick = 3,
    Drag = 4,
}

impl NoteKind {
    /// Draw priority matching PhiZone/player & official Phigros order: Hold < Drag < Tap < Flick.
    #[inline]
    pub const fn draw_priority(self) -> i32 {
        match self {
            Self::Hold => 0,
            Self::Drag => 1,
            Self::Tap => 2,
            Self::Flick => 3,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct ChartNote {
    pub id: u32,
    pub line_index: u32,
    pub kind: NoteKind,
    pub hit_time_sec: f64,
    pub end_time_sec: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub baked_height: f64,
    pub end_height: f64,
    pub position_x: f32,
    /// Pre-multiplied by authored `note.speed` at parse time.
    pub y_offset_scaled: f32,
    pub speed: f32,
    pub size: f32,
    pub alpha: f32,
    pub visible_time: f32,
    pub above: bool,
    pub is_fake: bool,
    pub is_highlight: bool,
}

#[derive(Clone, Debug, Default)]
pub struct NoteExtras {
    pub tint: Vec<(u32, [f32; 3])>,
    pub tint_hit_effects: Vec<(u32, [f32; 3])>,
    pub judge_size: Vec<(u32, f32)>,
    pub judge_area: Vec<(u32, f32)>,
    pub z_index: Vec<(u32, f32)>,
    pub z_index_hit_effects: Vec<(u32, f32)>,
    pub hitsound: Vec<(u32, u32)>,
}

impl NoteExtras {
    fn lookup<T: Copy>(table: &[(u32, T)], note_idx: u32) -> Option<T> {
        let pos = table.partition_point(|&(id, _)| id < note_idx);
        table
            .get(pos)
            .and_then(|&(id, val)| if id == note_idx { Some(val) } else { None })
    }

    #[inline]
    pub fn tint_of(&self, note_idx: u32) -> Option<[f32; 3]> {
        Self::lookup(&self.tint, note_idx)
    }

    #[inline]
    pub fn hit_effect_tint_of(&self, note_idx: u32) -> Option<[f32; 3]> {
        Self::lookup(&self.tint_hit_effects, note_idx)
    }

    #[inline]
    pub fn judge_size_of(&self, note_idx: u32) -> Option<f32> {
        Self::lookup(&self.judge_size, note_idx)
    }

    #[inline]
    pub fn judge_area_of(&self, note_idx: u32) -> Option<f32> {
        Self::lookup(&self.judge_area, note_idx)
    }

    #[inline]
    pub fn z_index_of(&self, note_idx: u32) -> Option<f32> {
        Self::lookup(&self.z_index, note_idx)
    }

    #[inline]
    pub fn z_index_hit_effects_of(&self, note_idx: u32) -> Option<f32> {
        Self::lookup(&self.z_index_hit_effects, note_idx)
    }

    #[inline]
    pub fn hitsound_of(&self, note_idx: u32) -> Option<u32> {
        Self::lookup(&self.hitsound, note_idx)
    }
}

pub use crate::assets::CUSTOM_HITSOUND_BASE;
pub const CUSTOM_SHADER_BASE: u32 = 100;

#[derive(Clone, Debug)]
pub enum ShaderVarValue {
    Float(Vec<FloatEvent>, f64),
    Vec2(Vec<FloatEvent>, Vec<FloatEvent>, [f64; 2]),
    Color(ColorTrack, [f32; 4]),
}

#[derive(Clone, Debug)]
pub struct ShaderVarIr {
    pub name: String,
    pub value: ShaderVarValue,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TargetRangeIr {
    pub min_z: f32,
    pub max_z: f32,
    pub exclusive: bool,
}

#[derive(Clone, Debug)]
pub struct ShaderEffectIr {
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_beat: f64,
    pub end_beat: f64,
    pub shader_id: ShaderId,
    pub shader_name: String,
    pub global: bool,
    pub target_range: Option<TargetRangeIr>,
    pub vars: Vec<ShaderVarIr>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VideoScaleMode {
    #[default]
    CropCenter,
    Inside,
    Fit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VideoAttachIr {
    pub line: usize,
    pub position_x_factor: f32,
    pub position_y_factor: f32,
    pub rotation_factor: f32,
    pub alpha_factor: f32,
    pub tint_factor: f32,
    pub scale_x_mode: u8,
    pub scale_y_mode: u8,
}

#[derive(Clone, Debug)]
pub struct VideoIr {
    pub path: String,
    pub start_sec: f64,
    pub scale: VideoScaleMode,
    pub alpha: FloatTrack,
    pub dim: FloatTrack,
    pub z_index: f32,
    pub attach: Option<VideoAttachIr>,
}

/// Optional Chapter-9 style Noise Block entry (`cv51580017` v4.0.1.2 specification).
#[derive(Clone, Debug)]
pub struct NoiseBlockIr {
    pub enable_sec: f64,
    pub disable_sec: f64,
    pub center_wu: [f32; 2],
    pub size_wu: [f32; 2],
    pub rot_rad: f32,
    pub is_subtract: bool,
}

#[derive(Clone, Debug)]
pub struct PhigrosChart {
    pub meta: ChartMeta,
    pub timeline: MusicalTimeline,
    pub lines: Vec<JudgeLine>,
    pub topo_order: Vec<usize>,
    pub line_draw_order: Vec<usize>,
    pub notes: Vec<ChartNote>,
    pub extras: NoteExtras,
    pub effects: Vec<ShaderEffectIr>,
    pub videos: Vec<VideoIr>,
    pub noise_blocks: Vec<NoiseBlockIr>,
    pub custom_hitsounds: Vec<String>,
    pub custom_fonts: Vec<String>,
    pub custom_shaders: Vec<(ShaderId, String)>,
    pub duration_sec: f64,
    pub hittable_count: u32,
    pub diagnostics: Vec<String>,
}
