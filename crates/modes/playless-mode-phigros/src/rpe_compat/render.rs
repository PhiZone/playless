use core::f32::consts::TAU;
use std::collections::HashMap;

use playless_assets::AnimatedTextureAtlas;
use playless_draw::{
    BlendMode, EffectPass, FontId, FramePacket, MeshDraw, MeshVertex, QuadDraw, ShaderId,
    TextAlign, TextDraw, TextureId,
};
use playless_mode_api::{AspectPolicy, ViewportMetrics};

use crate::respack::{
    NoteTexDims, ParticleStyle, PhigrosResourcePack, PhigrosSkinMetrics, PhigrosTextureSlots,
};
use crate::rpe_compat::ir::{
    AttachUi, ChartNote, NoteKind, PhigrosChart, ShaderEffectIr, ShaderVarValue, VideoIr,
    VideoScaleMode,
};
use crate::rpe_compat::judge::{
    ChartFlip, FcApStatus, HIT_EFFECT_LIFETIME, JudgeEngine, NotePhase, PhigrosGrade,
};
use crate::rpe_compat::rpe_shader::CustomShaderLayout;

pub use crate::depth::*;
pub const SORT_BG: i32 = 0;
/// PhiZone default non-global `targetRange` is `[0, 8)`: apply the shader after every
/// gameplay object with depth `< 8` (including hit effects at depth 7) and before HUD.
pub const SORT_POST_FX_NONGOBAL: i32 = 7_999;
/// Editor overlay sits above all default HUD elements (max HUD depth = 15).
pub const SORT_EDITOR_OVERLAY: i32 = 16_000;
pub const SORT_POST_FX_GLOBAL: i32 = i32::MAX - 1;

#[inline]
const fn note_default_z_index(kind: NoteKind) -> f32 {
    match kind {
        NoteKind::Hold => 3.0,
        NoteKind::Drag => 4.0,
        NoteKind::Tap => 5.0,
        NoteKind::Flick => 6.0,
    }
}

#[derive(Clone, Debug)]
pub struct AnimatedLineMeta {
    pub frame_w: u32,
    pub frame_h: u32,
    pub cols: u32,
    pub sheet_w: u32,
    pub sheet_h: u32,
    pub frame_count: u32,
    pub frame_end_secs: Vec<f32>,
    pub total_duration_sec: f32,
}

impl AnimatedLineMeta {
    pub fn from_atlas(atlas: &AnimatedTextureAtlas) -> Self {
        Self {
            frame_w: atlas.frame_w,
            frame_h: atlas.frame_h,
            cols: atlas.cols,
            sheet_w: atlas.sheet.width,
            sheet_h: atlas.sheet.height,
            frame_count: atlas.frame_count,
            frame_end_secs: atlas.frame_end_secs.clone(),
            total_duration_sec: atlas.total_duration_sec,
        }
    }

    #[inline]
    pub fn frame_uv(&self, frame_idx: u32) -> [f32; 4] {
        let idx = frame_idx.min(self.frame_count.saturating_sub(1));
        let cols = self.cols.max(1);
        let col = idx % cols;
        let row = idx / cols;
        let sw = self.sheet_w.max(1) as f32;
        let sh = self.sheet_h.max(1) as f32;
        let fw = self.frame_w as f32;
        let fh = self.frame_h as f32;
        [
            (col as f32 * fw) / sw,
            (row as f32 * fh) / sh,
            ((col + 1) as f32 * fw) / sw,
            ((row + 1) as f32 * fh) / sh,
        ]
    }

    #[inline]
    pub fn frame_uv_at_progress(&self, progress: f32) -> [f32; 4] {
        let p = progress.clamp(0.0, 1.0);
        let target_t = p * self.total_duration_sec;
        let idx = self
            .frame_end_secs
            .partition_point(|&end_t| end_t < target_t)
            .min(self.frame_count.saturating_sub(1) as usize) as u32;
        self.frame_uv(idx)
    }

    #[inline]
    pub fn frame_uv_at_time(&self, t_sec: f64) -> [f32; 4] {
        let dur = (self.total_duration_sec as f64).max(1e-4);
        let wrapped = t_sec.rem_euclid(dur) as f32;
        let idx = self
            .frame_end_secs
            .partition_point(|&end_t| end_t <= wrapped)
            .min(self.frame_count.saturating_sub(1) as usize) as u32;
        self.frame_uv(idx)
    }
}

#[derive(Clone, Debug)]
pub struct CustomLineTexture {
    pub texture: TextureId,
    pub width: f32,
    pub height: f32,
    pub animated: Option<AnimatedLineMeta>,
}

impl CustomLineTexture {
    #[inline]
    pub fn static_tex(texture: TextureId, width: f32, height: f32) -> Self {
        Self {
            texture,
            width,
            height,
            animated: None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct PlayfieldLayout {
    pub vp_w: f32,
    pub vp_h: f32,
    pub pf_x0: f32,
    pub pf_y0: f32,
    pub pf_w: f32,
    pub pf_h: f32,
    pub pf_center_x: f32,
    pub pf_center_y: f32,
    pub ppu_x: f32,
    pub ppu_y: f32,
    pub world_unit_px: f32,
    pub speed_px_per_sec: f32,
    pub note_scale_base: f32,
}

impl PlayfieldLayout {
    pub fn compute(
        viewport: ViewportMetrics,
        policy: AspectPolicy,
        aspect_bounds: (f32, f32),
        user_note_scale: f32,
        tap_skin_w: f32,
    ) -> Self {
        let vp_w = viewport.physical_px[0].max(1) as f32;
        let vp_h = viewport.physical_px[1].max(1) as f32;
        let min_asp = aspect_bounds.0.max(0.1);
        let max_asp = aspect_bounds.1.max(min_asp);
        let vp_asp = vp_w / vp_h;

        let target_asp = match policy {
            AspectPolicy::Fill => vp_asp.clamp(min_asp, max_asp),
            AspectPolicy::Clamped { min, max } => {
                let lo = min.max(0.1);
                let hi = max.max(lo);
                vp_asp.clamp(lo, hi)
            }
            AspectPolicy::FixedAspect(target) => target.clamp(min_asp, max_asp),
        };

        let (pf_w, pf_h) = if (vp_asp - target_asp).abs() < 1e-4 {
            (vp_w, vp_h)
        } else if vp_asp > target_asp {
            (vp_h * target_asp, vp_h)
        } else {
            (vp_w, vp_w / target_asp)
        };

        let pf_x0 = (vp_w - pf_w) * 0.5;
        let pf_y0 = (vp_h - pf_h) * 0.5;
        let ppu_x = pf_w / 1350.0;
        let ppu_y = pf_h / 900.0;
        let world_unit_px = pf_h / 10.0;
        let speed_px_per_sec = pf_h * (2.0 / 15.0);
        let note_scale_base =
            (989.0 / tap_skin_w.max(1.0)) * (0.19 * user_note_scale / 1350.0) * pf_w;

        Self {
            vp_w,
            vp_h,
            pf_x0,
            pf_y0,
            pf_w,
            pf_h,
            pf_center_x: pf_x0 + pf_w * 0.5,
            pf_center_y: pf_y0 + pf_h * 0.5,
            ppu_x,
            ppu_y,
            world_unit_px,
            speed_px_per_sec,
            note_scale_base,
        }
    }

    pub fn stage_clip_rect(&self) -> Option<[u32; 4]> {
        if self.pf_w >= self.vp_w - 0.5 && self.pf_h >= self.vp_h - 0.5 {
            None
        } else {
            Some([
                self.pf_x0.round().max(0.0) as u32,
                self.pf_y0.round().max(0.0) as u32,
                self.pf_w.round().max(1.0) as u32,
                self.pf_h.round().max(1.0) as u32,
            ])
        }
    }
}

#[inline]
fn cover_uv_rect(src_asp: f32, dst_asp: f32) -> [f32; 4] {
    let src_asp = src_asp.max(0.05);
    let dst_asp = dst_asp.max(0.05);
    if src_asp > dst_asp {
        let span = (dst_asp / src_asp).clamp(0.01, 1.0);
        let pad = (1.0 - span) * 0.5;
        [pad, 0.0, 1.0 - pad, 1.0]
    } else if src_asp < dst_asp {
        let span = (src_asp / dst_asp).clamp(0.01, 1.0);
        let pad = (1.0 - span) * 0.5;
        [0.0, pad, 1.0, 1.0 - pad]
    } else {
        [0.0, 0.0, 1.0, 1.0]
    }
}

#[derive(Clone, Debug)]
pub struct LineWorldPose {
    pub center_px: [f32; 2],
    pub rot_rad: f32,
    pub alpha_raw: f32,
    pub alpha: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub color: Option<[f32; 4]>,
    pub text: Option<(String, TextAlign, Option<String>)>,
    pub incline_deg: f32,
    pub gif_progress: Option<f32>,
    pub height: f64,
}

impl Default for LineWorldPose {
    fn default() -> Self {
        Self {
            center_px: [0.0, 0.0],
            rot_rad: 0.0,
            alpha_raw: 255.0,
            alpha: 1.0,
            scale_x: 1.0,
            scale_y: 1.0,
            color: None,
            text: None,
            incline_deg: 0.0,
            gif_progress: None,
            height: 0.0,
        }
    }
}

/// Evaluates all judge line world poses in load-time topological parent-child order.
pub fn evaluate_line_poses(
    chart: &PhigrosChart,
    now_sec: f64,
    layout: &PlayfieldLayout,
    flip: ChartFlip,
) -> Vec<LineWorldPose> {
    let mut poses = vec![LineWorldPose::default(); chart.lines.len()];
    let x_mod = flip.line_x_mod();
    let y_mod = flip.line_y_mod();
    let rot_mod = flip.rot_mod();
    let rot_off = flip.rot_offset_deg();

    for &idx in &chart.topo_order {
        let line = &chart.lines[idx];
        let t = line.to_line_sec(now_sec);

        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut rot_deg = 0.0_f64;
        let mut alpha_sum = 0.0_f64;
        let mut has_alpha = false;

        for layer in &line.event_layers {
            mx += layer.move_x.eval_at(t);
            my += layer.move_y.eval_at(t);
            rot_deg += layer.rotate.eval_at(t);
            if let Some(a_track) = &layer.alpha {
                alpha_sum += a_track.eval_at(t);
                has_alpha = true;
            }
        }
        let alpha_raw = if has_alpha { alpha_sum as f32 } else { 255.0 };
        let alpha = (alpha_raw / 255.0).clamp(0.0, 1.0);

        let lx = (mx as f32) * x_mod * layout.ppu_x;
        let ly = -(my as f32) * y_mod * layout.ppu_y;
        let local_rot = ((rot_deg as f32) * rot_mod + rot_off).to_radians();

        let (center_px, rot_rad) = if let Some(p_idx) = line.father {
            let parent = &poses[p_idx];
            let (s, c) = parent.rot_rad.sin_cos();
            let wx = parent.center_px[0] + lx * c - ly * s;
            let wy = parent.center_px[1] + lx * s + ly * c;
            let wrot = if line.rotate_with_father {
                local_rot + parent.rot_rad
            } else {
                local_rot
            };
            ([wx, wy], wrot)
        } else {
            (
                [layout.pf_center_x + lx, layout.pf_center_y + ly],
                local_rot,
            )
        };

        poses[idx] = LineWorldPose {
            center_px,
            rot_rad,
            alpha_raw,
            alpha,
            scale_x: line.scale_x.eval_at(t) as f32,
            scale_y: line.scale_y.eval_at(t) as f32,
            color: line.color.eval_at(t),
            text: line.text.eval_at(t),
            incline_deg: line.incline.eval_at(t) as f32,
            gif_progress: line
                .gif
                .as_ref()
                .and_then(|g| g.eval_active_at(t))
                .map(|v| v as f32),
            height: line.speed_track.height_at(t),
        };
    }

    poses
}

/// Evaluates `(center_px, rot_rad)` and each ancestor's local displacement `[lx, ly]`
/// in topological root-to-target order for a single line's father chain (used by
/// Drag Lipschitz branch-and-bound).
pub(crate) fn evaluate_pose_chain(
    chart: &PhigrosChart,
    chain: &[usize],
    now_sec: f64,
    layout: &PlayfieldLayout,
    flip: ChartFlip,
) -> ([f32; 2], f32, Vec<[f32; 2]>) {
    let x_mod = flip.line_x_mod();
    let y_mod = flip.line_y_mod();
    let rot_mod = flip.rot_mod();
    let rot_off = flip.rot_offset_deg();

    let mut parent_center = [layout.pf_center_x, layout.pf_center_y];
    let mut parent_rot = 0.0_f32;
    let mut locals = Vec::with_capacity(chain.len());

    for (depth, &idx) in chain.iter().enumerate() {
        let line = &chart.lines[idx];
        let t = line.to_line_sec(now_sec);

        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut rot_deg = 0.0_f64;
        for layer in &line.event_layers {
            mx += layer.move_x.eval_at(t);
            my += layer.move_y.eval_at(t);
            rot_deg += layer.rotate.eval_at(t);
        }

        let lx = (mx as f32) * x_mod * layout.ppu_x;
        let ly = -(my as f32) * y_mod * layout.ppu_y;
        let local_rot = ((rot_deg as f32) * rot_mod + rot_off).to_radians();
        locals.push([lx, ly]);

        if depth == 0 && line.father.is_none() {
            parent_center = [layout.pf_center_x + lx, layout.pf_center_y + ly];
            parent_rot = local_rot;
        } else {
            let (s, c) = parent_rot.sin_cos();
            let wx = parent_center[0] + lx * c - ly * s;
            let wy = parent_center[1] + lx * s + ly * c;
            let wrot = if line.rotate_with_father {
                local_rot + parent_rot
            } else {
                local_rot
            };
            parent_center = [wx, wy];
            parent_rot = wrot;
        }
    }

    (parent_center, parent_rot, locals)
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct VideoRuntimeMeta {
    pub texture_id: TextureId,
    pub source_size: [u32; 2],
    pub duration_sec: Option<f64>,
    pub ready: bool,
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub user_note_scale: f32,
    pub negative_length_hold: bool,
    pub note_uniform_scale: bool,
    pub note_size_override: f32,
    pub combo_label: String,
    pub hide_score_subline: bool,
    pub line_thickness: f32,
    pub fc_ap_indicator: bool,
    pub simultaneous_note_hint: bool,
    pub has_background_texture: bool,
    pub has_outer_background_texture: bool,
    pub background_aspect: f32,
    pub flip: ChartFlip,
    pub skin: PhigrosSkinMetrics,
    pub custom_line_textures: HashMap<String, CustomLineTexture>,
    pub named_fonts: HashMap<String, FontId>,
    pub custom_shader_layouts: HashMap<ShaderId, CustomShaderLayout>,
    pub video_states: Vec<VideoRuntimeMeta>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            user_note_scale: 1.0,
            negative_length_hold: false,
            note_uniform_scale: false,
            note_size_override: 1.0,
            combo_label: "COMBO".to_string(),
            hide_score_subline: false,
            line_thickness: 1.0,
            fc_ap_indicator: true,
            simultaneous_note_hint: true,
            has_background_texture: false,
            has_outer_background_texture: false,
            background_aspect: 16.0 / 9.0,
            flip: ChartFlip::default(),
            skin: PhigrosResourcePack::default_skin_metrics(),
            custom_line_textures: HashMap::new(),
            named_fonts: HashMap::new(),
            custom_shader_layouts: HashMap::new(),
            video_states: Vec::new(),
        }
    }
}

struct StageTransition {
    chart_eval_sec: f64,
    stage_alpha: f32,
    upper_hud_dy: f32,
    lower_hud_dy: f32,
    hud_visible: bool,
    in_intro: bool,
    in_outro: bool,
    hud_progress: f32,
}

impl StageTransition {
    fn evaluate(chart: &PhigrosChart, now_sec: f64, layout: &PlayfieldLayout) -> Self {
        let chart_zero_sec = -chart.meta.offset_ms / 1000.0;
        let slide_dist = (100.0 / 1350.0) * layout.pf_w;
        if now_sec < chart_zero_sec {
            let intro_start = chart_zero_sec - crate::INTRO_DURATION_SEC;
            let u = ((now_sec - intro_start) / crate::INTRO_DURATION_SEC).clamp(0.0, 1.0) as f32;
            let rem = (1.0 - u).powi(3);
            Self {
                chart_eval_sec: chart_zero_sec,
                stage_alpha: (std::f32::consts::FRAC_PI_2 * u).sin(),
                upper_hud_dy: -slide_dist * rem,
                lower_hud_dy: slide_dist * rem,
                hud_visible: true,
                in_intro: true,
                in_outro: false,
                hud_progress: 0.0,
            }
        } else if now_sec >= chart.duration_sec {
            let u =
                ((now_sec - chart.duration_sec) / crate::OUTRO_DURATION_SEC).clamp(0.0, 1.0) as f32;
            let eased = u.powi(3);
            Self {
                chart_eval_sec: chart.duration_sec,
                stage_alpha: (std::f32::consts::FRAC_PI_2 * u).cos(),
                upper_hud_dy: -slide_dist * eased,
                lower_hud_dy: slide_dist * eased,
                hud_visible: u < 1.0,
                in_intro: false,
                in_outro: true,
                hud_progress: 1.0,
            }
        } else {
            Self {
                chart_eval_sec: now_sec,
                stage_alpha: 1.0,
                upper_hud_dy: 0.0,
                lower_hud_dy: 0.0,
                hud_visible: true,
                in_intro: false,
                in_outro: false,
                hud_progress: (now_sec / chart.duration_sec.max(0.001)).clamp(0.0, 1.0) as f32,
            }
        }
    }
}

pub fn build_phigros_frame(
    chart: &PhigrosChart,
    judge: &JudgeEngine,
    now_sec: f64,
    layout: &PlayfieldLayout,
    opts: &RenderOptions,
    out: &mut FramePacket,
) {
    let tr = StageTransition::evaluate(chart, now_sec, layout);
    let eval_sec = tr.chart_eval_sec;
    let beat = chart
        .timeline
        .tempo_map()
        .time_to_beat(playless_core::MusicTime::from_secs_f64(eval_sec))
        .as_f64() as f32;
    out.reset([layout.vp_w, layout.vp_h], now_sec as f32, beat);

    let stage_clip = layout.stage_clip_rect();

    // 1. Outer desaturated/dimmed backdrop when stage aspect is clamped + inner stage background.
    if stage_clip.is_some() {
        let vp_asp = layout.vp_w / layout.vp_h.max(1.0);
        let bg_asp = opts.background_aspect.max(0.05);
        if opts.has_outer_background_texture || opts.has_background_texture {
            let (tex, tint) = if opts.has_outer_background_texture {
                (PhigrosTextureSlots::BACKGROUND_OUTER, [1.0, 1.0, 1.0, 1.0])
            } else {
                (PhigrosTextureSlots::BACKGROUND, [0.45, 0.45, 0.45, 1.0])
            };
            out.push_quad(
                LAYER_BG_OUTER,
                SORT_BG_OUTER,
                QuadDraw::textured(
                    tex,
                    [layout.vp_w * 0.5, layout.vp_h * 0.5],
                    [layout.vp_w, layout.vp_h],
                    0.0,
                    cover_uv_rect(bg_asp, vp_asp),
                    tint,
                    BlendMode::Alpha,
                ),
            );
        } else {
            out.push_quad(
                LAYER_BG_OUTER,
                SORT_BG_OUTER,
                QuadDraw::solid(
                    [layout.vp_w * 0.5, layout.vp_h * 0.5],
                    [layout.vp_w, layout.vp_h],
                    0.0,
                    [0.014, 0.018, 0.032, 1.0],
                ),
            );
        }
    }

    if opts.has_background_texture {
        out.clear_color = [0.0, 0.0, 0.0, 1.0];
        let pf_asp = layout.pf_w / layout.pf_h.max(1.0);
        let bg_asp = opts.background_aspect.max(0.05);
        out.push_quad(
            LAYER_STAGE,
            SORT_BG,
            QuadDraw::textured(
                PhigrosTextureSlots::BACKGROUND,
                [layout.pf_center_x, layout.pf_center_y],
                [layout.pf_w, layout.pf_h],
                0.0,
                cover_uv_rect(bg_asp, pf_asp),
                [1.0, 1.0, 1.0, 1.0],
                BlendMode::Alpha,
            ),
        );
    } else {
        out.clear_color = [0.015, 0.020, 0.036, 1.0];
        out.push_quad(
            LAYER_STAGE,
            SORT_BG,
            QuadDraw::solid(
                [layout.pf_center_x, layout.pf_center_y],
                [layout.pf_w, layout.pf_h],
                0.0,
                [0.055, 0.072, 0.120, 1.0],
            ),
        );
        out.push_quad(
            LAYER_STAGE,
            SORT_BG,
            QuadDraw::solid(
                [layout.pf_center_x, layout.pf_center_y],
                [layout.pf_w * 0.96, layout.pf_h * 0.92],
                0.0,
                [0.040, 0.052, 0.092, 0.65],
            ),
        );
    }

    let poses = evaluate_line_poses(chart, eval_sec, layout, opts.flip);
    let mut line_depths = vec![2.0_f32; chart.lines.len()];
    let n_lines = chart.lines.len().max(1) as f32;
    for (rank, &idx) in chart.line_draw_order.iter().enumerate() {
        line_depths[idx] = chart.lines[idx]
            .z_index
            .unwrap_or_else(|| 2.0 + (rank as f32) / n_lines);
    }

    let default_line_tint = if opts.fc_ap_indicator {
        match judge.fc_ap_status() {
            FcApStatus::AllPerfect => [
                opts.skin.hit_effects.color_perfect[0],
                opts.skin.hit_effects.color_perfect[1],
                opts.skin.hit_effects.color_perfect[2],
                1.0,
            ],
            FcApStatus::FullCombo => [
                opts.skin.hit_effects.color_good[0],
                opts.skin.hit_effects.color_good[1],
                opts.skin.hit_effects.color_good[2],
                1.0,
            ],
            FcApStatus::None => [1.0, 1.0, 1.0, 1.0],
        }
    } else {
        [1.0, 1.0, 1.0, 1.0]
    };

    // Capture attachUI poses (last line claiming each slot wins).
    let mut attached_ui: [Option<(usize, &LineWorldPose)>; 7] = [None; 7];
    for (idx, line) in chart.lines.iter().enumerate() {
        if let Some(slot) = line.attach_ui {
            attached_ui[attach_ui_slot(slot)] = Some((idx, &poses[idx]));
        }
    }

    let mut note_clip_half_w: Vec<Option<f32>> = vec![None; chart.lines.len()];
    let mut line_has_video_attach = vec![false; chart.lines.len()];
    for video in &chart.videos {
        if let Some(att) = &video.attach
            && att.line < line_has_video_attach.len()
        {
            line_has_video_attach[att.line] = true;
        }
    }
    let mut line_display_widths = vec![0.0_f32; chart.lines.len()];
    let mut line_has_custom_tex = vec![false; chart.lines.len()];

    // 2. Judge lines + chart text events + animated line textures.
    if tr.stage_alpha > 0.001 {
        for &idx in &chart.line_draw_order {
            let line = &chart.lines[idx];
            let pose = &poses[idx];
            let has_attach = line.attach_ui.is_some() || line_has_video_attach[idx];

            let custom_tex = if line.texture.eq_ignore_ascii_case("line.png") {
                None
            } else {
                let key = line.texture.trim().replace('\\', "/").to_ascii_lowercase();
                opts.custom_line_textures.get(&key).or_else(|| {
                    let base = key.rsplit('/').next().unwrap_or(&key);
                    opts.custom_line_textures.get(base)
                })
            };
            line_has_custom_tex[idx] = custom_tex.is_some();
            line_display_widths[idx] = if let Some(ct) = custom_tex {
                ct.width * layout.ppu_x * pose.scale_x.abs()
            } else {
                4000.0 * layout.ppu_x * pose.scale_x.abs()
            };

            if line.scale_on_notes == 2 && pose.text.is_none() {
                note_clip_half_w[idx] = Some((0.5 * line_display_widths[idx]).max(0.0));
            }

            let line_alpha = pose.alpha * tr.stage_alpha;
            if pose.alpha_raw < 0.0 || line_alpha <= 0.001 {
                continue;
            }
            if has_attach && line.appearance_on_attach == 0 && pose.text.is_none() {
                continue;
            }

            let line_sort_key = depth_to_sort_key(line_depths[idx]);

            if let Some((txt, align, font_name)) = &pose.text {
                if !txt.is_empty() && pose.scale_x.abs() > 1e-3 && pose.scale_y.abs() > 1e-3 {
                    let base_col = pose.color.unwrap_or([1.0, 1.0, 1.0, 1.0]);
                    let sy = pose.scale_y.abs();
                    let stretch_x = pose.scale_x / sy.max(1e-3);
                    let font = lookup_named_font(&opts.named_fonts, font_name.as_deref());
                    out.push_text(
                        LAYER_STAGE,
                        line_sort_key,
                        TextDraw {
                            max_width: None,
                            pos: pose.center_px,
                            size_px: (50.0 * layout.ppu_x * sy).clamp(8.0, 220.0),
                            color: [
                                base_col[0],
                                base_col[1],
                                base_col[2],
                                base_col[3] * line_alpha,
                            ],
                            align: *align,
                            font,
                            rotation: pose.rot_rad,
                            scale: [stretch_x, pose.scale_y.signum()],
                            text: txt.clone(),
                        },
                    );
                }
                continue;
            }

            let mut base_col = if let Some(c) = pose.color {
                c
            } else if custom_tex.is_some() || (has_attach && line.appearance_on_attach == 1) {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                default_line_tint
            };
            base_col[3] *= line_alpha;

            let (tex, line_w, line_h, line_uv) = if let Some(ct) = custom_tex {
                let uv = if let Some(anim) = &ct.animated {
                    match pose.gif_progress {
                        Some(p) if (0.0..=1.0).contains(&p) => anim.frame_uv_at_progress(p),
                        _ => anim.frame_uv_at_time(eval_sec),
                    }
                } else {
                    [0.0, 0.0, 1.0, 1.0]
                };
                (
                    ct.texture,
                    ct.width * layout.ppu_x * pose.scale_x,
                    ct.height * layout.ppu_y * pose.scale_y,
                    uv,
                )
            } else {
                let tex = if line.texture.eq_ignore_ascii_case("line.png") {
                    PhigrosTextureSlots::LINE
                } else {
                    TextureId::WHITE
                };
                let w = 4000.0 * layout.ppu_x * pose.scale_x;
                let h = (5.0 * layout.ppu_y * opts.line_thickness * pose.scale_y * 1.35)
                    .max(2.5 * layout.ppu_y);
                (tex, w, h, [0.0, 0.0, 1.0, 1.0])
            };
            let (ax, ay) = (line.anchor[0], 1.0 - line.anchor[1]);
            let anchor_ox = (0.5 - ax) * line_w;
            let anchor_oy = (0.5 - ay) * line_h;
            let (s, c) = pose.rot_rad.sin_cos();
            let draw_pos = [
                pose.center_px[0] + anchor_ox * c - anchor_oy * s,
                pose.center_px[1] + anchor_ox * s + anchor_oy * c,
            ];

            out.push_quad(
                LAYER_STAGE,
                line_sort_key,
                QuadDraw::textured(
                    tex,
                    draw_pos,
                    [line_w.abs(), line_h.abs()],
                    pose.rot_rad,
                    line_uv,
                    base_col,
                    BlendMode::Alpha,
                ),
            );
        }

        // 2.5. Videos (`extra.json` `videos`, sorted globally by `zIndex` with default 1.0).
        if !(tr.in_outro && !tr.hud_visible) && !chart.videos.is_empty() {
            emit_videos(
                chart,
                &poses,
                &line_display_widths,
                &line_has_custom_tex,
                default_line_tint,
                eval_sec,
                tr.stage_alpha,
                layout,
                opts,
                out,
            );
        }

        // 3. Notes (ordered globally via per-note `zIndex` with `[Hold, Drag, Tap, Flick]` fallback).
        for note in &chart.notes {
            let l_idx = note.line_index as usize;
            let line = &chart.lines[l_idx];
            if line.attach_ui.is_some() {
                continue;
            }
            let pose = &poses[l_idx];
            if pose.alpha_raw < 0.0 {
                continue;
            }
            if eval_sec < note.hit_time_sec - note.visible_time as f64 {
                continue;
            }
            let st = judge.states[note.id as usize];
            let note_z = chart
                .extras
                .z_index_of(note.id)
                .unwrap_or_else(|| note_default_z_index(note.kind));
            let sort_key = depth_to_sort_key(note_z);
            let clip_half_w = note_clip_half_w[l_idx];
            if note.kind == NoteKind::Hold {
                emit_hold_note(
                    chart,
                    note,
                    st,
                    line,
                    pose,
                    eval_sec,
                    tr.stage_alpha,
                    layout,
                    opts,
                    sort_key,
                    clip_half_w,
                    out,
                );
            } else {
                emit_plain_note(
                    chart,
                    note,
                    st,
                    line,
                    pose,
                    eval_sec,
                    tr.stage_alpha,
                    layout,
                    opts,
                    sort_key,
                    clip_half_w,
                    out,
                );
            }
        }
    }

    // 4. HitEffects (sorted globally per-note via `zIndexHitEffects`).
    emit_hit_effects(judge, now_sec, layout, opts, out);

    // 5. Post-FX (`extra.json` non-global target ranges, global after all layers).
    if !(tr.in_outro && !tr.hud_visible) {
        for ef in &chart.effects {
            if eval_sec > ef.start_sec && eval_sec <= ef.end_sec {
                let (sort_key, target_range, exclusive) = if ef.global {
                    // targetRange has no effect when `global` is true (PhiZone convention).
                    (SORT_POST_FX_GLOBAL, (i32::MIN, i32::MAX), false)
                } else {
                    let range = ef
                        .target_range
                        .map(|tr| (depth_to_sort_key(tr.min_z), depth_to_sort_key(tr.max_z)))
                        .unwrap_or((i32::MIN, depth_to_sort_key(8.0)));
                    if range.1 <= range.0 {
                        continue;
                    }
                    (
                        SORT_POST_FX_NONGOBAL,
                        range,
                        ef.target_range.is_some_and(|tr| tr.exclusive),
                    )
                };
                let params = pack_shader_params(ef, eval_sec, &opts.custom_shader_layouts);
                if is_builtin_effect_noop(ef.shader_id, &params) {
                    continue;
                }
                out.push_effect(EffectPass {
                    sort_key,
                    shader: ef.shader_id,
                    params,
                    target_range,
                    exclusive,
                });
            }
        }
    }

    // 6. HUD Layer (`attachUI`-aware global depth).
    emit_hud(chart, judge, &tr, layout, &attached_ui, opts, out);
    if let Some(clip) = stage_clip {
        out.set_clip_rect_except(LAYER_BG_OUTER, clip);
    }
    out.sort_layers();
}

#[allow(clippy::too_many_arguments)]
fn emit_videos(
    chart: &PhigrosChart,
    poses: &[LineWorldPose],
    line_display_widths: &[f32],
    line_has_custom_tex: &[bool],
    default_line_tint: [f32; 4],
    eval_sec: f64,
    stage_alpha: f32,
    layout: &PlayfieldLayout,
    opts: &RenderOptions,
    out: &mut FramePacket,
) {
    if eval_sec < 0.0 || opts.video_states.is_empty() {
        return;
    }
    for (idx, video) in chart.videos.iter().enumerate() {
        let Some(meta) = opts.video_states.get(idx) else {
            continue;
        };
        if !meta.ready || meta.source_size[0] == 0 || meta.source_size[1] == 0 {
            continue;
        }
        if eval_sec < video.start_sec {
            continue;
        }
        if let Some(dur) = meta.duration_sec
            && eval_sec >= video.start_sec + dur
        {
            continue;
        }
        let Some(quad) = build_video_quad(
            chart,
            video,
            meta,
            poses,
            line_display_widths,
            line_has_custom_tex,
            default_line_tint,
            eval_sec,
            stage_alpha,
            layout,
        ) else {
            continue;
        };
        out.push_quad(LAYER_STAGE, depth_to_sort_key(video.z_index), quad);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_video_quad(
    chart: &PhigrosChart,
    video: &VideoIr,
    meta: &VideoRuntimeMeta,
    poses: &[LineWorldPose],
    line_display_widths: &[f32],
    line_has_custom_tex: &[bool],
    default_line_tint: [f32; 4],
    eval_sec: f64,
    stage_alpha: f32,
    layout: &PlayfieldLayout,
) -> Option<QuadDraw> {
    let src_asp = meta.source_size[0] as f32 / meta.source_size[1].max(1) as f32;
    let pf_asp = layout.pf_w / layout.pf_h.max(1.0);
    let (base_w, base_h, base_uv) = match video.scale {
        VideoScaleMode::Fit => (layout.pf_w, layout.pf_h, [0.0, 0.0, 1.0, 1.0]),
        VideoScaleMode::CropCenter => (layout.pf_w, layout.pf_h, cover_uv_rect(src_asp, pf_asp)),
        VideoScaleMode::Inside => {
            if src_asp > pf_asp {
                let h = layout.pf_w / src_asp.max(0.05);
                (layout.pf_w, h, [0.0, 0.0, 1.0, 1.0])
            } else {
                let w = layout.pf_h * src_asp;
                (w, layout.pf_h, [0.0, 0.0, 1.0, 1.0])
            }
        }
    };

    let vid_alpha = (video.alpha.eval_at(eval_sec) as f32).clamp(0.0, 1.0);
    let dim = (video.dim.eval_at(eval_sec) as f32).clamp(0.0, 1.0);
    let dim_mul = 1.0 - dim;

    let mut pos = [layout.pf_center_x, layout.pf_center_y];
    let mut rot = 0.0_f32;
    let mut w = base_w;
    let mut h = base_h;
    let [mut u0, mut v0, mut u1, mut v1] = base_uv;
    let mut rgb = [dim_mul, dim_mul, dim_mul];
    let mut final_alpha = vid_alpha * stage_alpha;

    if let Some(att) = &video.attach {
        let line = chart.lines.get(att.line)?;
        let pose = poses.get(att.line)?;
        if pose.alpha_raw < 0.0 {
            return None;
        }
        pos = [
            layout.pf_center_x + (pose.center_px[0] - layout.pf_center_x) * att.position_x_factor,
            layout.pf_center_y + (pose.center_px[1] - layout.pf_center_y) * att.position_y_factor,
        ];
        rot = pose.rot_rad * att.rotation_factor;
        // Interpolate line alpha by alphaFactor so 0 decouples from the line (matching tintFactor/pos/rot)
        // and 1 fully multiplies by the line's alpha.
        let af = att.alpha_factor;
        let line_alpha_mul = (pose.alpha * af + (1.0 - af)).clamp(0.0, 1.0);
        final_alpha = (vid_alpha * line_alpha_mul * stage_alpha).clamp(0.0, 1.0);

        let line_rgb = if let Some(c) = pose.color {
            [c[0], c[1], c[2]]
        } else if !line_has_custom_tex.get(att.line).copied().unwrap_or(false)
            && line.appearance_on_attach == 2
        {
            [
                default_line_tint[0],
                default_line_tint[1],
                default_line_tint[2],
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let tf = att.tint_factor;
        rgb = [
            (line_rgb[0] * tf + (1.0 - tf)).clamp(0.0, 1.0) * dim_mul,
            (line_rgb[1] * tf + (1.0 - tf)).clamp(0.0, 1.0) * dim_mul,
            (line_rgb[2] * tf + (1.0 - tf)).clamp(0.0, 1.0) * dim_mul,
        ];

        let sx = pose.scale_x;
        let sy = pose.scale_y;
        if att.scale_x_mode == 1 {
            w = base_w * sx.abs();
        }
        if att.scale_y_mode == 1 {
            h = base_h * sy.abs();
        }

        let clip_w = match att.scale_x_mode {
            2 => Some(line_display_widths.get(att.line).copied().unwrap_or(0.0)),
            3 => Some(base_w * sx.abs()),
            _ => None,
        };
        if let Some(cw) = clip_w {
            if cw <= 0.5 || w <= 0.5 {
                return None;
            }
            if cw < w {
                let keep = (cw / w).clamp(0.0, 1.0);
                let du = (u1 - u0) * 0.5 * (1.0 - keep);
                u0 += du;
                u1 -= du;
                w = cw;
            }
        }

        let clip_h = (att.scale_y_mode == 2).then_some(base_h * sy.abs());
        if let Some(ch) = clip_h {
            if ch <= 0.5 || h <= 0.5 {
                return None;
            }
            if ch < h {
                let keep = (ch / h).clamp(0.0, 1.0);
                let dv = (v1 - v0) * 0.5 * (1.0 - keep);
                v0 += dv;
                v1 -= dv;
                h = ch;
            }
        }

        if att.scale_x_mode != 0 && sx < 0.0 {
            std::mem::swap(&mut u0, &mut u1);
        }
        if att.scale_y_mode != 0 && sy < 0.0 {
            std::mem::swap(&mut v0, &mut v1);
        }
    }

    if final_alpha <= 0.001 || w <= 0.5 || h <= 0.5 {
        return None;
    }

    Some(QuadDraw::textured(
        meta.texture_id,
        pos,
        [w, h],
        rot,
        [u0, v0, u1, v1],
        [rgb[0], rgb[1], rgb[2], final_alpha],
        BlendMode::Alpha,
    ))
}

fn emit_hit_effects(
    judge: &JudgeEngine,
    now_sec: f64,
    layout: &PlayfieldLayout,
    opts: &RenderOptions,
    out: &mut FramePacket,
) {
    let he = &opts.skin.hit_effects;
    let fx_sprite_scale = (256.0 / he.frame_w.max(1) as f32)
        * (1.1 * he.scale * opts.user_note_scale / 1350.0)
        * layout.pf_w;
    let fx_disp_w = he.frame_w as f32 * fx_sprite_scale;
    let fx_disp_h = he.frame_h as f32 * fx_sprite_scale;
    let particle_base_scale = fx_sprite_scale * 27.0;
    let particle_spread = fx_sprite_scale * 400.0;
    let sheet_duration = he.duration_sec();
    let max_lifetime = HIT_EFFECT_LIFETIME.max(sheet_duration as f64) as f32;

    for fx in &judge.hit_effects {
        let age = (now_sec - fx.spawn_sec) as f32;
        if !(0.0..=max_lifetime).contains(&age) {
            continue;
        }
        let fx_sort_key = depth_to_sort_key(fx.z_index);
        let base_rgba = if !he.tinted {
            [1.0, 1.0, 1.0, 1.0]
        } else if let Some(ov) = fx.tint_override {
            let a = if fx.is_good {
                he.color_good[3]
            } else {
                he.color_perfect[3]
            };
            [ov[0], ov[1], ov[2], a]
        } else if fx.is_good {
            he.color_good
        } else {
            he.color_perfect
        };

        if age < sheet_duration {
            let frame_idx = (age * he.frame_rate) as u32;
            let uv = he.frame_uv(frame_idx);
            let rot = if he.rotate { fx.rot_rad } else { 0.0 };
            out.push_quad(
                LAYER_STAGE,
                fx_sort_key,
                QuadDraw::textured(
                    PhigrosTextureSlots::HIT_EFFECTS,
                    fx.world_pos_px,
                    [fx_disp_w, fx_disp_h],
                    rot,
                    uv,
                    base_rgba,
                    BlendMode::Alpha,
                ),
            );
        }

        if he.particle_count == 0 || age > HIT_EFFECT_LIFETIME as f32 {
            continue;
        }
        let pos_t = 1.0 - (1.0 - (age / 0.8).clamp(0.0, 1.0)).powi(5);
        let scale_t = if age < 0.3 {
            1.0 - (1.0 - age / 0.3).powi(3)
        } else {
            (1.0 - ((age - 0.3) / 0.5).powi(3)).max(0.0)
        };
        let alpha_t = (1.0 - (age / 0.6).powi(3)).max(0.0);
        let p_size = particle_base_scale * scale_t;
        if p_size <= 0.25 || alpha_t <= 0.01 {
            continue;
        }
        let p_col = [base_rgba[0], base_rgba[1], base_rgba[2], alpha_t];
        for p_i in 0..he.particle_count as u64 {
            let (u_r, u_theta) = particle_rand_pair(fx.seed, p_i);
            let r = u_r * particle_spread * pos_t;
            let theta = u_theta * TAU;
            let px = fx.world_pos_px[0] + r * theta.cos();
            let py = fx.world_pos_px[1] + r * theta.sin();
            match &he.particle_style {
                ParticleStyle::Square => {
                    out.push_quad(
                        LAYER_STAGE,
                        fx_sort_key,
                        QuadDraw::solid([px, py], [p_size, p_size], theta, p_col),
                    );
                }
                ParticleStyle::Circle => {
                    push_regular_polygon_particle(
                        [px, py],
                        p_size * 0.5,
                        12,
                        theta,
                        p_col,
                        fx_sort_key,
                        out,
                    );
                }
                ParticleStyle::Polygon(pts) if pts.len() >= 3 => {
                    push_custom_polygon_particle(
                        [px, py],
                        p_size * 0.5,
                        pts,
                        theta,
                        p_col,
                        fx_sort_key,
                        out,
                    );
                }
                ParticleStyle::Polygon(_) => {
                    out.push_quad(
                        LAYER_STAGE,
                        fx_sort_key,
                        QuadDraw::solid([px, py], [p_size, p_size], theta, p_col),
                    );
                }
            }
        }
    }
}

fn push_regular_polygon_particle(
    center: [f32; 2],
    radius: f32,
    sides: usize,
    rot: f32,
    color: [f32; 4],
    sort_key: i32,
    out: &mut FramePacket,
) {
    let mut vertices = Vec::with_capacity(sides + 1);
    vertices.push(MeshVertex {
        pos: center,
        uv: [0.5, 0.5],
        color,
    });
    for i in 0..sides {
        let a = rot + (i as f32 / sides as f32) * TAU;
        vertices.push(MeshVertex {
            pos: [center[0] + radius * a.cos(), center[1] + radius * a.sin()],
            uv: [0.5, 0.5],
            color,
        });
    }
    let mut indices = Vec::with_capacity(sides * 3);
    for i in 0..sides {
        let next = if i + 1 < sides { i + 2 } else { 1 };
        indices.extend_from_slice(&[0, (i + 1) as u32, next as u32]);
    }
    out.push_mesh(
        LAYER_STAGE,
        sort_key,
        MeshDraw {
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
            vertices,
            indices,
        },
    );
}

fn push_custom_polygon_particle(
    center: [f32; 2],
    scale: f32,
    pts: &[[f32; 2]],
    rot: f32,
    color: [f32; 4],
    sort_key: i32,
    out: &mut FramePacket,
) {
    let (s, c) = rot.sin_cos();
    let mut vertices = Vec::with_capacity(pts.len() + 1);
    vertices.push(MeshVertex {
        pos: center,
        uv: [0.5, 0.5],
        color,
    });
    for &[px, py] in pts {
        let rx = (px * c - py * s) * scale;
        let ry = (px * s + py * c) * scale;
        vertices.push(MeshVertex {
            pos: [center[0] + rx, center[1] + ry],
            uv: [0.5, 0.5],
            color,
        });
    }
    let n = pts.len();
    let mut indices = Vec::with_capacity(n * 3);
    for i in 0..n {
        let next = if i + 1 < n { i + 2 } else { 1 };
        indices.extend_from_slice(&[0, (i + 1) as u32, next as u32]);
    }
    out.push_mesh(
        LAYER_STAGE,
        sort_key,
        MeshDraw {
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
            vertices,
            indices,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_plain_note(
    chart: &PhigrosChart,
    note: &ChartNote,
    st: crate::rpe_compat::judge::NoteRuntimeState,
    line: &crate::rpe_compat::ir::JudgeLine,
    pose: &LineWorldPose,
    now_sec: f64,
    stage_alpha: f32,
    layout: &PlayfieldLayout,
    opts: &RenderOptions,
    sort_key: i32,
    clip_half_w: Option<f32>,
    out: &mut FramePacket,
) {
    let mut tint = chart.extras.tint_of(note.id).unwrap_or([1.0, 1.0, 1.0]);
    let mut alpha_scale = note.alpha * stage_alpha;

    match st.phase {
        NotePhase::Completed(PhigrosGrade::Perfect | PhigrosGrade::Good) => return,
        NotePhase::Completed(PhigrosGrade::Bad) => {
            let Some(bad_sec) = st.bad_at_sec else {
                return;
            };
            let age = (now_sec - bad_sec) as f32;
            if !(0.0..=0.5).contains(&age) {
                return;
            }
            tint = [
                0x6b as f32 / 255.0,
                0x3b as f32 / 255.0,
                0x3a as f32 / 255.0,
            ];
            alpha_scale *= (1.0 - (age / 0.5).powi(3)).max(0.0);
        }
        NotePhase::Completed(PhigrosGrade::Miss) => {
            if !line.is_cover {
                let age = (now_sec - note.hit_time_sec) as f32;
                alpha_scale *= (1.0 - (age / 0.16).clamp(0.0, 1.0)).max(0.0);
            } else {
                return;
            }
        }
        NotePhase::Pending | NotePhase::Holding => {
            if note.is_fake && now_sec >= note.hit_time_sec && line.is_cover {
                return;
            }
        }
    }

    let eval_sec = if matches!(st.phase, NotePhase::Completed(PhigrosGrade::Bad)) {
        st.bad_at_sec.unwrap_or(now_sec)
    } else {
        now_sec
    };
    let eval_height = if (eval_sec - now_sec).abs() < 1e-6 {
        pose.height
    } else {
        line.speed_track.height_at(eval_sec)
    };

    let dist_px = (note.baked_height - eval_height) as f32 * note.speed * layout.speed_px_per_sec
        + note.y_offset_scaled * layout.ppu_y;
    if line.is_cover
        && now_sec < note.hit_time_sec
        && !matches!(st.phase, NotePhase::Completed(PhigrosGrade::Bad))
        && (dist_px * note.speed.signum()) < -1.0
    {
        return;
    }

    let dist_rpe = (dist_px / layout.ppu_y.max(1e-4)) as f64;
    alpha_scale *= line.alpha_ctrl.eval_at(dist_rpe) as f32;
    if !matches!(st.phase, NotePhase::Completed(_)) && now_sec > note.hit_time_sec {
        let win = match note.kind {
            NoteKind::Drag => 0.10,
            NoteKind::Flick => 0.14,
            _ => 0.18,
        };
        alpha_scale *= (1.0 - ((now_sec - note.hit_time_sec) / win).clamp(0.0, 1.0)) as f32;
    }
    if alpha_scale <= 0.004 {
        return;
    }

    let pos_ctrl = line.pos_ctrl.eval_at(dist_rpe) as f32;
    let size_ctrl = line.size_ctrl.eval_at(dist_rpe) as f32;
    let y_ctrl = line.y_ctrl.eval_at(dist_rpe) as f32;
    let skew_ctrl = line.skew_ctrl.eval_at(dist_rpe) as f32;

    let note_x_rpe = note.position_x * opts.flip.note_x_mod();
    let incline_off = if pose.incline_deg.abs() > 1e-4 {
        ((note_x_rpe / 675.0) * (-pose.incline_deg))
            .to_radians()
            .tan()
            * (dist_rpe as f32)
    } else {
        0.0
    };
    let mut lx = (note_x_rpe * pos_ctrl + incline_off) * layout.ppu_x;
    if line.scale_on_notes == 1 {
        lx *= pose.scale_x;
    }
    let y_mod = if note.above { -1.0_f32 } else { 1.0_f32 };
    let ly = y_mod * dist_px * y_ctrl;

    let (s, c) = pose.rot_rad.sin_cos();
    let center = [
        pose.center_px[0] + lx * c - ly * s,
        pose.center_px[1] + lx * s + ly * c,
    ];
    if center[0] < -layout.vp_w * 0.4
        || center[0] > layout.vp_w * 1.4
        || center[1] < -layout.vp_h * 0.4
        || center[1] > layout.vp_h * 1.4
    {
        return;
    }

    let hl = note.is_highlight && opts.simultaneous_note_hint;
    let (tex, dims) = note_texture_and_dims(note.kind, hl, &opts.skin);
    let scale_x_factor = note.size * opts.note_size_override * size_ctrl;
    let scale_y_factor = if opts.note_uniform_scale {
        scale_x_factor
    } else {
        size_ctrl
    };
    let w = dims.w * scale_x_factor * layout.note_scale_base;
    let h = dims.h * scale_y_factor * layout.note_scale_base;
    let uv = if note.above {
        [0.0, 0.0, 1.0, 1.0]
    } else {
        [0.0, 1.0, 1.0, 0.0]
    };
    let col = [tint[0], tint[1], tint[2], alpha_scale.clamp(0.0, 1.0)];

    let skew_deg = -note_x_rpe * y_mod * skew_ctrl;
    if skew_deg.abs() > 0.05 {
        let tan_k = skew_deg.clamp(-75.0, 75.0).to_radians().tan();
        let hw = w * 0.5;
        let hh = h * 0.5;
        let poly = vec![
            ([lx - hw + hh * tan_k, ly - hh], [uv[0], uv[1]]),
            ([lx + hw + hh * tan_k, ly - hh], [uv[2], uv[1]]),
            ([lx + hw - hh * tan_k, ly + hh], [uv[2], uv[3]]),
            ([lx - hw - hh * tan_k, ly + hh], [uv[0], uv[3]]),
        ];
        let clipped = if let Some(half_w) = clip_half_w {
            clip_local_poly_x(poly, half_w)
        } else {
            poly
        };
        if clipped.len() < 3 {
            return;
        }
        let verts: Vec<MeshVertex> = clipped
            .iter()
            .map(|&(p, p_uv)| MeshVertex {
                pos: [
                    pose.center_px[0] + p[0] * c - p[1] * s,
                    pose.center_px[1] + p[0] * s + p[1] * c,
                ],
                uv: p_uv,
                color: col,
            })
            .collect();
        let mut indices = Vec::with_capacity((verts.len() - 2) * 3);
        for k in 1..(verts.len() - 1) {
            indices.extend_from_slice(&[0, k as u32, (k + 1) as u32]);
        }
        out.push_mesh(
            LAYER_STAGE,
            sort_key,
            MeshDraw {
                texture: tex,
                blend: BlendMode::Alpha,
                vertices: verts,
                indices,
            },
        );
    } else if let Some((c_lx, c_w, c_uv)) = clip_local_quad_x(lx, w, uv, clip_half_w) {
        let draw_center = [
            pose.center_px[0] + c_lx * c - ly * s,
            pose.center_px[1] + c_lx * s + ly * c,
        ];
        out.push_quad(
            LAYER_STAGE,
            sort_key,
            QuadDraw::textured(
                tex,
                draw_center,
                [c_w, h],
                pose.rot_rad,
                c_uv,
                col,
                BlendMode::Alpha,
            ),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hold_note(
    chart: &PhigrosChart,
    note: &ChartNote,
    st: crate::rpe_compat::judge::NoteRuntimeState,
    line: &crate::rpe_compat::ir::JudgeLine,
    pose: &LineWorldPose,
    now_sec: f64,
    stage_alpha: f32,
    layout: &PlayfieldLayout,
    opts: &RenderOptions,
    sort_key: i32,
    clip_half_w: Option<f32>,
    out: &mut FramePacket,
) {
    if now_sec >= note.end_time_sec {
        return;
    }
    let tint = chart.extras.tint_of(note.id).unwrap_or([1.0, 1.0, 1.0]);
    let mut alpha = note.alpha * stage_alpha;
    if matches!(st.phase, NotePhase::Completed(PhigrosGrade::Miss)) {
        alpha *= 0.5;
    }
    if alpha <= 0.004 {
        return;
    }

    let head_dist_raw =
        (note.baked_height - pose.height) as f32 * note.speed * layout.speed_px_per_sec
            + note.y_offset_scaled * layout.ppu_y;
    let tail_dist_raw =
        (note.end_height - pose.height) as f32 * note.speed * layout.speed_px_per_sec
            + note.y_offset_scaled * layout.ppu_y;

    let pinned_y = note.y_offset_scaled * layout.ppu_y;
    let active = now_sec >= note.hit_time_sec;
    let head_dist = if active { pinned_y } else { head_dist_raw };

    let partial_cover = line.is_cover;
    let tail_visible = !partial_cover || tail_dist_raw * note.speed >= 0.0;

    let mut lx = note.position_x * opts.flip.note_x_mod() * layout.ppu_x;
    if line.scale_on_notes == 1 {
        lx *= pose.scale_x;
    }

    let y_mod = if note.above { -1.0_f32 } else { 1.0_f32 };
    let (s, c) = pose.rot_rad.sin_cos();
    let to_world = |wx_local: f32, ly: f32| -> [f32; 2] {
        [
            pose.center_px[0] + wx_local * c - ly * s,
            pose.center_px[1] + wx_local * s + ly * c,
        ]
    };

    let hl = note.is_highlight && opts.simultaneous_note_hint;
    let (head_tex, tail_tex, body_tex, head_dims, body_dims, tail_dims) = if hl {
        (
            PhigrosTextureSlots::HOLD_HEAD_HL,
            PhigrosTextureSlots::HOLD_TAIL_HL,
            PhigrosTextureSlots::HOLD_BODY_HL,
            opts.skin.hold_head_hl,
            opts.skin.hold_body_hl,
            opts.skin.hold_tail_hl,
        )
    } else {
        (
            PhigrosTextureSlots::HOLD_HEAD,
            PhigrosTextureSlots::HOLD_TAIL,
            PhigrosTextureSlots::HOLD_BODY,
            opts.skin.hold_head,
            opts.skin.hold_body,
            opts.skin.hold_tail,
        )
    };

    let sx = note.size * opts.note_size_override * layout.note_scale_base;
    let sy = layout.note_scale_base;
    let draw_head_h = head_dims.h * sy;
    let draw_tail_h = tail_dims.h * sy;
    let uv = if note.above {
        [0.0, 0.0, 1.0, 1.0]
    } else {
        [0.0, 1.0, 1.0, 0.0]
    };
    let col = [tint[0], tint[1], tint[2], alpha.clamp(0.0, 1.0)];

    let body_start_d = if line.is_cover {
        head_dist.max(0.0)
    } else {
        head_dist
    };
    let raw_len = tail_dist_raw - body_start_d;

    let body_len = if partial_cover {
        raw_len.max(0.0)
    } else if raw_len >= 0.0 || opts.negative_length_hold {
        raw_len.abs()
    } else {
        0.0
    };
    if tail_visible
        && body_len > 0.0
        && let Some((b_lx, b_w, b_uv)) = clip_local_quad_x(lx, body_dims.w * sx, uv, clip_half_w)
    {
        if opts.skin.hold_options.body_repeat {
            let tile_h = (body_dims.h * sy).max(4.0);
            let mut rem = body_len;
            let mut cursor_d = body_start_d;
            while rem > 0.01 {
                let seg_h = rem.min(tile_h);
                let frac = (seg_h / tile_h).clamp(0.0, 1.0);
                let seg_uv = if note.above {
                    [b_uv[0], 1.0 - frac, b_uv[2], 1.0]
                } else {
                    [b_uv[0], 1.0, b_uv[2], 1.0 - frac]
                };
                let mid_d = cursor_d + seg_h * 0.5;
                out.push_quad(
                    LAYER_STAGE,
                    sort_key,
                    QuadDraw::textured(
                        body_tex,
                        to_world(b_lx, y_mod * mid_d),
                        [b_w, seg_h],
                        pose.rot_rad,
                        seg_uv,
                        col,
                        BlendMode::Alpha,
                    ),
                );
                cursor_d += seg_h;
                rem -= seg_h;
            }
        } else {
            let mid_d = body_start_d + body_len * 0.5;
            out.push_quad(
                LAYER_STAGE,
                sort_key,
                QuadDraw::textured(
                    body_tex,
                    to_world(b_lx, y_mod * mid_d),
                    [b_w, body_len],
                    pose.rot_rad,
                    b_uv,
                    col,
                    BlendMode::Alpha,
                ),
            );
        }
    }

    let hold_opts = opts.skin.hold_options;
    if tail_visible
        && (partial_cover || raw_len >= 0.0 || opts.negative_length_hold)
        && let Some((t_lx, t_w, t_uv)) = clip_local_quad_x(lx, tail_dims.w * sx, uv, clip_half_w)
    {
        let tail_center_d = if hold_opts.compact {
            tail_dist_raw
        } else if partial_cover || raw_len >= 0.0 {
            tail_dist_raw + draw_tail_h * 0.5
        } else {
            tail_dist_raw - draw_tail_h * 0.5
        };
        out.push_quad(
            LAYER_STAGE,
            sort_key,
            QuadDraw::textured(
                tail_tex,
                to_world(t_lx, y_mod * tail_center_d),
                [t_w, draw_tail_h],
                pose.rot_rad,
                t_uv,
                col,
                BlendMode::Alpha,
            ),
        );
    }

    let head_visible =
        (!active || hold_opts.keep_head) && (!partial_cover || head_dist * note.speed >= 0.0);
    if head_visible
        && let Some((h_lx, h_w, h_uv)) = clip_local_quad_x(lx, head_dims.w * sx, uv, clip_half_w)
    {
        let head_center_d = if hold_opts.compact {
            head_dist
        } else {
            head_dist - draw_head_h * 0.5
        };
        out.push_quad(
            LAYER_STAGE,
            sort_key,
            QuadDraw::textured(
                head_tex,
                to_world(h_lx, y_mod * head_center_d),
                [h_w, draw_head_h],
                pose.rot_rad,
                h_uv,
                col,
                BlendMode::Alpha,
            ),
        );
    }
}

#[inline]
fn clip_local_quad_x(
    lx: f32,
    w: f32,
    uv: [f32; 4],
    clip_half_w: Option<f32>,
) -> Option<(f32, f32, [f32; 4])> {
    let Some(half_w) = clip_half_w else {
        return Some((lx, w, uv));
    };
    let x0 = lx - w * 0.5;
    let x1 = lx + w * 0.5;
    let cx0 = x0.max(-half_w);
    let cx1 = x1.min(half_w);
    if cx1 - cx0 <= 1e-3 {
        return None;
    }
    let span = (x1 - x0).max(1e-5);
    let t0 = ((cx0 - x0) / span).clamp(0.0, 1.0);
    let t1 = ((cx1 - x0) / span).clamp(0.0, 1.0);
    let new_uv = [
        uv[0] + (uv[2] - uv[0]) * t0,
        uv[1],
        uv[0] + (uv[2] - uv[0]) * t1,
        uv[3],
    ];
    Some(((cx0 + cx1) * 0.5, cx1 - cx0, new_uv))
}

fn clip_local_poly_x(poly: Vec<([f32; 2], [f32; 2])>, half_w: f32) -> Vec<([f32; 2], [f32; 2])> {
    fn clip_plane(
        input: &[([f32; 2], [f32; 2])],
        inside: impl Fn(f32) -> bool,
        edge_x: f32,
    ) -> Vec<([f32; 2], [f32; 2])> {
        let mut out = Vec::with_capacity(input.len() + 2);
        if input.is_empty() {
            return out;
        }
        let n = input.len();
        for i in 0..n {
            let (p0, uv0) = input[i];
            let (p1, uv1) = input[(i + 1) % n];
            let in0 = inside(p0[0]);
            let in1 = inside(p1[0]);
            let intersect = || {
                let dx = p1[0] - p0[0];
                let t = if dx.abs() < 1e-6 {
                    0.0
                } else {
                    ((edge_x - p0[0]) / dx).clamp(0.0, 1.0)
                };
                (
                    [edge_x, p0[1] + (p1[1] - p0[1]) * t],
                    [
                        uv0[0] + (uv1[0] - uv0[0]) * t,
                        uv0[1] + (uv1[1] - uv0[1]) * t,
                    ],
                )
            };
            match (in0, in1) {
                (true, true) => out.push((p1, uv1)),
                (true, false) => out.push(intersect()),
                (false, true) => {
                    out.push(intersect());
                    out.push((p1, uv1));
                }
                (false, false) => {}
            }
        }
        out
    }

    let step1 = clip_plane(&poly, |x| x >= -half_w, -half_w);
    clip_plane(&step1, |x| x <= half_w, half_w)
}

fn lookup_named_font(map: &HashMap<String, FontId>, requested: Option<&str>) -> FontId {
    let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return FontId::DEFAULT;
    };
    let key = req.replace('\\', "/").to_ascii_lowercase();
    if let Some(&id) = map.get(&key) {
        return id;
    }
    let base = key.rsplit('/').next().unwrap_or(&key);
    if let Some(&id) = map.get(base) {
        return id;
    }
    if let Some((stem, _)) = base.rsplit_once('.')
        && let Some(&id) = map.get(stem)
    {
        return id;
    }
    FontId::DEFAULT
}

fn note_texture_and_dims(
    kind: NoteKind,
    hl: bool,
    skin: &PhigrosSkinMetrics,
) -> (TextureId, NoteTexDims) {
    match (kind, hl) {
        (NoteKind::Tap, false) => (PhigrosTextureSlots::TAP, skin.tap),
        (NoteKind::Tap, true) => (PhigrosTextureSlots::TAP_HL, skin.tap_hl),
        (NoteKind::Drag, false) => (PhigrosTextureSlots::DRAG, skin.drag),
        (NoteKind::Drag, true) => (PhigrosTextureSlots::DRAG_HL, skin.drag_hl),
        (NoteKind::Flick, false) => (PhigrosTextureSlots::FLICK, skin.flick),
        (NoteKind::Flick, true) => (PhigrosTextureSlots::FLICK_HL, skin.flick_hl),
        (NoteKind::Hold, false) => (PhigrosTextureSlots::HOLD_HEAD, skin.hold_head),
        (NoteKind::Hold, true) => (PhigrosTextureSlots::HOLD_HEAD_HL, skin.hold_head_hl),
    }
}

fn particle_rand_pair(seed: u64, idx: u64) -> (f32, f32) {
    let mut z = seed ^ idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let r1 = ((z >> 32) as u32) as f32 / (u32::MAX as f32);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let r2 = ((z >> 32) as u32) as f32 / (u32::MAX as f32);
    (r1, r2)
}

fn eval_shader_float(events: &[crate::rpe_compat::ir::FloatEvent], def: f64, now_sec: f64) -> f32 {
    if events.is_empty() {
        return def as f32;
    }
    if now_sec < events[0].start_sec {
        return events[0].start as f32;
    }
    let idx = events
        .partition_point(|e| e.start_sec <= now_sec)
        .saturating_sub(1);
    let ev = &events[idx];
    if now_sec >= ev.end_sec || ev.end_sec <= ev.start_sec {
        return ev.end as f32;
    }
    let u = ((now_sec - ev.start_sec) / (ev.end_sec - ev.start_sec)).clamp(0.0, 1.0);
    let p = ev.easing.evaluate(u);
    (ev.start + (ev.end - ev.start) * p) as f32
}

fn pack_shader_params(
    ef: &ShaderEffectIr,
    now_sec: f64,
    custom_layouts: &HashMap<ShaderId, CustomShaderLayout>,
) -> [f32; playless_draw::FX_PARAM_COUNT] {
    let mut params = [0.0_f32; playless_draw::FX_PARAM_COUNT];
    let get_f = |name: &str, default: f32| -> f32 {
        for var in &ef.vars {
            if var.name.eq_ignore_ascii_case(name)
                && let ShaderVarValue::Float(evs, def) = &var.value
            {
                return eval_shader_float(evs, *def, now_sec);
            }
        }
        default
    };
    let get_vec2 = |name: &str, default: [f32; 2]| -> [f32; 2] {
        for var in &ef.vars {
            if var.name.eq_ignore_ascii_case(name)
                && let ShaderVarValue::Vec2(ex, ey, def) = &var.value
            {
                return [
                    eval_shader_float(ex, def[0], now_sec),
                    eval_shader_float(ey, def[1], now_sec),
                ];
            }
        }
        default
    };
    let get_col = |name: &str, default: [f32; 4]| -> [f32; 4] {
        for var in &ef.vars {
            if var.name.eq_ignore_ascii_case(name)
                && let ShaderVarValue::Color(track, def) = &var.value
            {
                return track.eval_at(now_sec).unwrap_or(*def);
            }
        }
        default
    };

    if let Some(layout) = custom_layouts.get(&ef.shader_id) {
        for b in &layout.bindings {
            let count = b
                .kind
                .scalar_count()
                .min(playless_draw::FX_PARAM_COUNT.saturating_sub(b.slot));
            let var_opt = ef
                .vars
                .iter()
                .find(|v| v.name.eq_ignore_ascii_case(&b.name));
            match var_opt.map(|v| &v.value) {
                Some(ShaderVarValue::Float(evs, def)) if count >= 1 => {
                    params[b.slot] = eval_shader_float(evs, *def, now_sec);
                }
                Some(ShaderVarValue::Vec2(ex, ey, def)) if count >= 2 => {
                    params[b.slot] = eval_shader_float(ex, def[0], now_sec);
                    params[b.slot + 1] = eval_shader_float(ey, def[1], now_sec);
                }
                Some(ShaderVarValue::Color(track, def)) => {
                    let c = track.eval_at(now_sec).unwrap_or(*def);
                    for k in 0..count {
                        params[b.slot + k] = c[k];
                    }
                }
                _ => {
                    for k in 0..count {
                        params[b.slot + k] = b.default[k];
                    }
                }
            }
        }
        return params;
    }

    match ef.shader_id {
        ShaderId::VIGNETTE => {
            params[0] = get_f("strength", 0.5);
            params[1] = get_f("radius", 15.0);
            params[2] = get_f("extend", 0.25);
            let c = get_col("color", [0.0, 0.0, 0.0, 1.0]);
            params[4..8].copy_from_slice(&c);
        }
        ShaderId::CHROMATIC => {
            params[0] = get_f("shift", 0.0);
            params[1] = get_f("power", 0.01);
            params[2] = get_f("sampleCount", 3.0);
        }
        ShaderId::GRAYSCALE => {
            params[0] = get_f("factor", 1.0);
        }
        ShaderId::FISHEYE => {
            params[0] = get_f("power", -0.1);
        }
        ShaderId::GLITCH => {
            params[0] = get_f("power", 0.03);
            params[1] = get_f("rate", 0.6);
            params[2] = get_f("speed", 5.0);
            params[3] = get_f("blockCount", 30.5);
            params[4] = get_f("colorRate", 0.01);
        }
        ShaderId::NOISE => {
            params[0] = get_f("seed", 81.0);
            params[1] = get_f("power", 0.03);
        }
        ShaderId::PIXEL => {
            params[0] = get_f("size", 10.0);
        }
        ShaderId::RADIAL_BLUR => {
            let center_v = get_vec2("center", [get_f("centerX", 0.5), get_f("centerY", 0.5)]);
            params[0] = center_v[0];
            // RPE shader centers use bottom-left UV; the built-in WGSL ABI is top-left.
            params[1] = 1.0 - center_v[1];
            params[2] = get_f("power", 0.01);
            params[3] = get_f("sampleCount", 6.0);
        }
        ShaderId::CIRCLE_BLUR => {
            params[0] = get_f("size", 10.0);
        }
        ShaderId::SHOCKWAVE => {
            let center_v = get_vec2("center", [get_f("centerX", 0.5), get_f("centerY", 0.5)]);
            params[0] = get_f("progress", 0.2);
            params[1] = center_v[0];
            // RPE shader centers use bottom-left UV; the built-in WGSL ABI is top-left.
            params[2] = 1.0 - center_v[1];
            params[3] = get_f("width", 0.1);
            params[4] = get_f("distortion", 0.8);
            params[5] = get_f("expand", 10.0);
        }
        _ => {}
    }
    params
}

fn is_builtin_effect_noop(shader: ShaderId, params: &[f32; playless_draw::FX_PARAM_COUNT]) -> bool {
    match shader {
        ShaderId::GRAYSCALE => params[0] <= 1e-4,
        ShaderId::CHROMATIC => params[1].abs() < 1e-6,
        ShaderId::FISHEYE => params[0].abs() < 1e-5,
        ShaderId::GLITCH => params[1] <= 0.0 || (params[0].abs() < 1e-6 && params[4].abs() < 1e-6),
        ShaderId::NOISE => params[1].abs() < 1e-6,
        ShaderId::PIXEL => params[0] <= 1.0,
        ShaderId::RADIAL_BLUR => params[2].abs() < 1e-6 || params[3] <= 1.5,
        ShaderId::CIRCLE_BLUR => params[0] < 0.5,
        ShaderId::SHOCKWAVE => params[0] <= 0.0 || params[0] >= 1.0 || params[4].abs() < 1e-6,
        _ => false,
    }
}

fn attach_ui_slot(ui: AttachUi) -> usize {
    match ui {
        AttachUi::Pause => 0,
        AttachUi::ComboNumber => 1,
        AttachUi::Combo => 2,
        AttachUi::Score => 3,
        AttachUi::Bar => 4,
        AttachUi::Name => 5,
        AttachUi::Level => 6,
    }
}

fn format_level_text(level: &str) -> String {
    let level = level.trim();
    if level.is_empty() {
        return "IN Lv.14".to_string();
    }
    if level.to_ascii_lowercase().contains("lv") {
        return level.to_string();
    }
    if let Some((grade, value)) = level.rsplit_once(' ')
        && !grade.is_empty()
        && !value.is_empty()
        && value
            .chars()
            .all(|ch| ch.is_ascii_digit() || matches!(ch, '.' | '+' | '-'))
    {
        return format!("{grade} Lv.{value}");
    }
    level.to_string()
}

fn attached_tint_and_alpha(pose: Option<&LineWorldPose>, default_alpha: f32) -> [f32; 4] {
    match pose {
        Some(p) => {
            let mut col = p.color.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            col[3] *= p.alpha;
            col
        }
        None => [1.0, 1.0, 1.0, default_alpha],
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hud(
    chart: &PhigrosChart,
    judge: &JudgeEngine,
    tr: &StageTransition,
    layout: &PlayfieldLayout,
    attached_ui: &[Option<(usize, &LineWorldPose)>; 7],
    opts: &RenderOptions,
    out: &mut FramePacket,
) {
    if !tr.hud_visible {
        return;
    }
    let any_attached_offset = attached_ui.iter().flatten().any(|(_, p)| {
        (p.center_px[1] - layout.pf_center_y).abs() > 1.0
            || p.rot_rad.sin().abs() > 1e-3
            || p.rot_rad.cos() < 0.999
    });
    // Match PhiZone Player's GameUI.out()/in() guard: if any attached HUD element is displaced
    // vertically or rotated, skip the slide transition (and hide the HUD immediately on outro).
    if tr.in_outro && any_attached_offset {
        return;
    }
    let hud_interactive = !tr.in_intro && !tr.in_outro;
    let upper_dy = if tr.in_intro && any_attached_offset {
        0.0
    } else {
        tr.upper_hud_dy
    };
    let lower_dy = if tr.in_intro && any_attached_offset {
        0.0
    } else {
        tr.lower_hud_dy
    };
    let attach_for = |slot: usize| -> Option<&LineWorldPose> { attached_ui[slot].map(|(_, p)| p) };
    let ui_scale = (layout.pf_h / 1080.0).min(layout.pf_w / 1440.0);
    let progress = tr.hud_progress;
    let default_hud_depth = |slot: usize| -> f32 {
        match slot {
            0 => HUD_DEPTH_PAUSE,
            1 => HUD_DEPTH_COMBO_NUMBER,
            2 => HUD_DEPTH_COMBO_LABEL,
            3 => HUD_DEPTH_SCORE,
            4 => HUD_DEPTH_PROGRESS,
            5 => HUD_DEPTH_NAME,
            6 => HUD_DEPTH_LEVEL,
            _ => HUD_DEPTH_COMBO_LABEL,
        }
    };
    // `attachUI` binds a HUD element's transform to a line but does not change its HUD depth
    // (matching PhiZone: component depth stays 8..15 for shader targetRange selection).
    let attach_sort = |slot: usize| -> i32 { depth_to_sort_key(default_hud_depth(slot)) };

    // 1. Top progress bar + right-edge white leading cap (`Progress.png` parity).
    let bar_h = 10.0 * ui_scale;
    let bar_w = layout.pf_w * progress;
    let bar_slot = attach_ui_slot(AttachUi::Bar);
    let bar_sort = attach_sort(bar_slot);
    if let Some(p) = attach_for(bar_slot) {
        if p.alpha > 0.01 && p.alpha_raw >= 0.0 {
            let col = attached_tint_and_alpha(Some(p), 1.0);
            let h = bar_h * p.scale_y.abs().max(0.1);
            out.push_quad(
                LAYER_STAGE,
                bar_sort,
                QuadDraw::solid(
                    [p.center_px[0], p.center_px[1] + upper_dy],
                    [bar_w.max(2.0), h],
                    p.rot_rad,
                    [0.569 * col[0], 0.569 * col[1], 0.569 * col[2], col[3]],
                ),
            );
        }
    } else if bar_w > 0.2 {
        let bar_y = layout.pf_y0 + bar_h * 0.5 + upper_dy;
        out.push_quad(
            LAYER_STAGE,
            bar_sort,
            QuadDraw::solid(
                [layout.pf_x0 + bar_w * 0.5, bar_y],
                [bar_w, bar_h],
                0.0,
                [145.0 / 255.0, 145.0 / 255.0, 145.0 / 255.0, 1.0],
            ),
        );
        let tip_w = (2.0 * ui_scale).min(bar_w);
        out.push_quad(
            LAYER_STAGE,
            bar_sort,
            QuadDraw::solid(
                [layout.pf_x0 + bar_w - tip_w * 0.5, bar_y],
                [tip_w, bar_h],
                0.0,
                [1.0, 1.0, 1.0, 1.0],
            ),
        );
    }

    // 2. Top-left Pause icon (10px wide bars at x=37..46 & x=59..68, y=40..78 at 1080p, no shadow).
    let pause_slot = attach_ui_slot(AttachUi::Pause);
    let pause_pose = attach_for(pause_slot);
    let pause_col = attached_tint_and_alpha(pause_pose, 1.0);
    if pause_col[3] > 0.01 && pause_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
        let pause_center = pause_pose
            .map(|p| [p.center_px[0], p.center_px[1] + upper_dy])
            .unwrap_or([
                layout.pf_x0 + 53.0 * ui_scale,
                layout.pf_y0 + 59.5 * ui_scale + upper_dy,
            ]);
        let psx = pause_pose.map_or(1.0, |p| p.scale_x.abs());
        let psy = pause_pose.map_or(1.0, |p| p.scale_y.abs());
        let pause_rot = pause_pose.map_or(0.0, |p| p.rot_rad);
        let bar_size = [10.0 * ui_scale * psx, 39.0 * ui_scale * psy];
        let half_gap = 11.0 * ui_scale * psx;
        let (s, c) = pause_rot.sin_cos();
        let p_sort = attach_sort(pause_slot);
        if hud_interactive && psx > 0.0 && psy > 0.0 {
            let min_target = (ui_scale * 136.0).max(44.0);
            out.actions.push(playless_draw::ActionRegion {
                id: playless_mode_api::PAUSE_ACTION,
                center: pause_center,
                size: [
                    (54.0 * ui_scale * psx).max(min_target),
                    (60.0 * ui_scale * psy).max(min_target),
                ],
                rotation: pause_rot,
            });
        }
        for sign in [-1.0_f32, 1.0_f32] {
            let ox = sign * half_gap;
            out.push_quad(
                LAYER_STAGE,
                p_sort,
                QuadDraw::solid(
                    [pause_center[0] + ox * c, pause_center[1] + ox * s],
                    bar_size,
                    pause_rot,
                    pause_col,
                ),
            );
        }
    }

    // 3. Top-right Score + PhiZone Player Sub-line (`AUTOPLAY` or `stdDev ms · acc%`, hidden in video export).
    let score_val = judge.display_score_u32();
    let score_str = format!("{score_val:07}");
    let score_sz = 53.5 * ui_scale;
    let score_slot = attach_ui_slot(AttachUi::Score);
    let score_pose = attach_for(score_slot);
    let score_col = attached_tint_and_alpha(score_pose, 1.0);
    let score_default_y = if opts.hide_score_subline {
        65.5 * ui_scale
    } else {
        59.5 * ui_scale
    };
    let score_pos = score_pose
        .map(|p| [p.center_px[0], p.center_px[1] + upper_dy])
        .unwrap_or([
            layout.pf_x0 + layout.pf_w - 40.0 * ui_scale,
            layout.pf_y0 + score_default_y + upper_dy,
        ]);
    let score_scale = score_pose.map_or([1.0, 1.0], |p| [p.scale_x, p.scale_y]);
    let score_rot = score_pose.map_or(0.0, |p| p.rot_rad);
    if score_col[3] > 0.01 && score_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
        let s_sort = attach_sort(score_slot);
        out.push_text(
            LAYER_STAGE,
            s_sort,
            TextDraw {
                max_width: None,
                pos: score_pos,
                size_px: score_sz,
                color: score_col,
                align: TextAlign::Right,
                font: FontId::DEFAULT,
                rotation: score_rot,
                scale: score_scale,
                text: score_str,
            },
        );

        if !opts.hide_score_subline {
            let sub_offset_y = 40.0 * ui_scale * score_scale[1];
            let (s, c) = score_rot.sin_cos();
            let sub_pos = [
                score_pos[0] - sub_offset_y * s,
                score_pos[1] + sub_offset_y * c,
            ];
            let sub_sz = (22.0 / 46.0) * score_sz;
            let sub_text = if judge.autoplay {
                "AUTOPLAY".to_string()
            } else {
                format!(
                    "{:.3} ms \u{00B7} {:.2}%",
                    judge.display_std_dev_ms(),
                    judge.accuracy() * 100.0
                )
            };
            let sub_sort = depth_to_sort_key(HUD_DEPTH_ACCURACY);
            out.push_text(
                LAYER_STAGE,
                sub_sort,
                TextDraw {
                    max_width: None,
                    pos: sub_pos,
                    size_px: sub_sz,
                    color: [score_col[0], score_col[1], score_col[2], score_col[3] * 0.7],
                    align: TextAlign::Right,
                    font: FontId::DEFAULT,
                    rotation: score_rot,
                    scale: score_scale,
                    text: sub_text,
                },
            );
        }
    }

    // 4. Center Combo (`combo >= 3`): number + label (`FontId::DEFAULT`).
    if judge.combo >= 3 {
        let combo_sz = 73.5 * ui_scale;
        let label_sz = 26.5 * ui_scale;
        let cn_slot = attach_ui_slot(AttachUi::ComboNumber);
        let c_pose = attach_for(cn_slot);
        let c_col = attached_tint_and_alpha(c_pose, 1.0);
        if c_col[3] > 0.01 && c_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
            out.push_text(
                LAYER_STAGE,
                attach_sort(cn_slot),
                TextDraw {
                    max_width: None,
                    pos: c_pose
                        .map(|p| [p.center_px[0], p.center_px[1] + upper_dy])
                        .unwrap_or([
                            layout.pf_center_x,
                            layout.pf_y0 + 60.0 * ui_scale + upper_dy,
                        ]),
                    size_px: combo_sz,
                    color: c_col,
                    align: TextAlign::Center,
                    font: FontId::DEFAULT,
                    rotation: c_pose.map_or(0.0, |p| p.rot_rad),
                    scale: c_pose.map_or([1.0, 1.0], |p| [p.scale_x, p.scale_y]),
                    text: judge.combo.to_string(),
                },
            );
        }

        let lbl_slot = attach_ui_slot(AttachUi::Combo);
        let lbl_pose = attach_for(lbl_slot);
        let lbl_col = attached_tint_and_alpha(lbl_pose, 1.0);
        if lbl_col[3] > 0.01 && lbl_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
            out.push_text(
                LAYER_STAGE,
                attach_sort(lbl_slot),
                TextDraw {
                    max_width: None,
                    pos: lbl_pose
                        .map(|p| [p.center_px[0], p.center_px[1] + upper_dy])
                        .unwrap_or([
                            layout.pf_center_x,
                            layout.pf_y0 + 103.5 * ui_scale + upper_dy,
                        ]),
                    size_px: label_sz,
                    color: lbl_col,
                    align: TextAlign::Center,
                    font: FontId::DEFAULT,
                    rotation: lbl_pose.map_or(0.0, |p| p.rot_rad),
                    scale: lbl_pose.map_or([1.0, 1.0], |p| [p.scale_x, p.scale_y]),
                    text: opts.combo_label.clone(),
                },
            );
        }
    }

    // 5. Bottom-left Song Title & Bottom-right Level (`FontId::DEFAULT`, no left bar).
    let meta_sz = 38.5 * ui_scale;
    let title = if chart.meta.name.is_empty() {
        "PLAYLESS PHIGROS"
    } else {
        &chart.meta.name
    };
    let name_slot = attach_ui_slot(AttachUi::Name);
    let name_pose = attach_for(name_slot);
    let name_col = attached_tint_and_alpha(name_pose, 1.0);
    if name_col[3] > 0.01 && name_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
        out.push_text(
            LAYER_STAGE,
            attach_sort(name_slot),
            TextDraw {
                max_width: None,
                pos: name_pose
                    .map(|p| [p.center_px[0], p.center_px[1] + lower_dy])
                    .unwrap_or([
                        layout.pf_x0 + 44.0 * ui_scale,
                        layout.pf_y0 + layout.pf_h - 50.0 * ui_scale + lower_dy,
                    ]),
                size_px: meta_sz,
                color: name_col,
                align: TextAlign::Left,
                font: FontId::DEFAULT,
                rotation: name_pose.map_or(0.0, |p| p.rot_rad),
                scale: name_pose.map_or([1.0, 1.0], |p| [p.scale_x, p.scale_y]),
                text: title.to_string(),
            },
        );
    }

    let level = format_level_text(&chart.meta.level);
    let lvl_slot = attach_ui_slot(AttachUi::Level);
    let lvl_pose = attach_for(lvl_slot);
    let lvl_col = attached_tint_and_alpha(lvl_pose, 1.0);
    if lvl_col[3] > 0.01 && lvl_pose.is_none_or(|p| p.alpha_raw >= 0.0) {
        out.push_text(
            LAYER_STAGE,
            attach_sort(lvl_slot),
            TextDraw {
                max_width: None,
                pos: lvl_pose
                    .map(|p| [p.center_px[0], p.center_px[1] + lower_dy])
                    .unwrap_or([
                        layout.pf_x0 + layout.pf_w - 42.0 * ui_scale,
                        layout.pf_y0 + layout.pf_h - 50.0 * ui_scale + lower_dy,
                    ]),
                size_px: meta_sz,
                color: lvl_col,
                align: TextAlign::Right,
                font: FontId::DEFAULT,
                rotation: lvl_pose.map_or(0.0, |p| p.rot_rad),
                scale: lvl_pose.map_or([1.0, 1.0], |p| [p.scale_x, p.scale_y]),
                text: level,
            },
        );
    }
}
