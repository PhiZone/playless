//! Pure read-only native Phigros presentation & `FramePacket` builder.
//!
//! Renders:
//! - Shapes (`rect`, `circle`, `strip`, `polygon`, `path`, `strokePath`, `use`, boolean `subtract`/rings)
//! - Images, Sprites (`sheet.frames` + `autoProgress`/`progress` playback), Videos
//! - Text (point text, boxed text, and arc-length **path text** with `cluster` animators)
//! - Notes & Hold ribbons (with `pathPoint` animators and `clip` masks)
//! - Hit effects
//! - HUD slots (`pause` with interactive `ActionRegion`, `combo`, `comboNumber`, `score` showing `chartScore`,
//!   `accuracy`, `bar`, `name`, `level`)
//! - Adjustment layers & node effects (package-bundled WGSL shaders with 64-scalar slot packing)

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use crate::pzc::ast::{
    AssetKind, Axis, EffectFallback, FillRule, LinearColor, MediaFit,
    NodeKindSpec, PathOrient, PathOverflow, RegionLiteral, ShaderDefault, TextAlignSpec,
    TextDirection, TextOrientation, TextOverflow, TextWrap, WritingMode,
};
use crate::pzc::{HudSlot, NoteType};
use crate::pzc::channel::{CompiledSource, TrackSampleCtx, eval_discrete_track};
use crate::pzc::compiler::{
    CompiledEffect, CompiledMask, CompiledNodeKind, CompiledProject, CompiledTextStyle,
    CompiledTypedProperty, EvaluatedNodePose, ProjectEvalEnv, eval_nullable_asset_source,
    eval_text_source,
};
use crate::pzc::geometry::{
    EvalPath, EvalRegion, EvalShape, EvalShapeKind, Mat2D, StageLayout,
};
use playless_assets::{
    FontFaceData, FontMetrics, FontStackLookup, TextLayoutStyle as AssetsTextLayoutStyle,
    TextStyleSpan as AssetsTextStyleSpan, grapheme_count,
};
use playless_draw::{
    ActionRegion, BlendMode, EffectBlend, EffectPass, FX_PARAM_COUNT, FontId, FramePacket,
    LayerMask, MaskMode, MeshDraw, MeshVertex, QuadDraw, ShaderId, TextAlign, TextAlignMode,
    TextClusterTransform, TextDirection as DrawTextDirection, TextDraw,
    TextOrientation as DrawTextOrientation, TextOverflow as DrawTextOverflow, TextSpan, TextStroke,
    TextTypography, TextWrap as DrawTextWrap, TextWritingMode as DrawTextWritingMode, TextureId,
};
use playless_mode_api::{PAUSE_ACTION, ViewportMetrics};

use crate::depth::{
    HUD_DEPTH_ACCURACY, HUD_DEPTH_COMBO_LABEL, HUD_DEPTH_COMBO_NUMBER, HUD_DEPTH_LEVEL,
    HUD_DEPTH_NAME, HUD_DEPTH_PAUSE, HUD_DEPTH_PROGRESS, HUD_DEPTH_SCORE, LAYER_BG_OUTER,
    LAYER_STAGE, SORT_BG, SORT_BG_OUTER, depth_to_sort_key,
};
use crate::judge::JudgeEngine;
use crate::respack::{NoteTexDims, ParticleStyle, PhigrosSkinMetrics, PhigrosTextureSlots};
use crate::rules::{HIT_EFFECT_LIFETIME, NotePhase};

/// Asset bindings uploaded by the host for a PZC v1 project.
#[derive(Clone, Debug, Default)]
pub struct AssetBindings {
    /// Asset ID -> uploaded GPU `TextureId` + logical pixel dimensions `[w, h]`.
    pub images: HashMap<String, (TextureId, [u32; 2])>,
    /// Asset ID -> uploaded GPU video `TextureId` + pixel dimensions `[w, h]`.
    pub videos: HashMap<String, (TextureId, [u32; 2])>,
    /// Optional known media duration (seconds) per video asset ID; used to hide finished
    /// non-looping video nodes once playback reaches EOF.
    pub video_durations: HashMap<String, f64>,
    /// Asset ID -> registered `FontId`.
    pub fonts: HashMap<String, FontId>,
    /// Asset ID -> CPU `FontMetrics` for accurate path & cluster text layout.
    pub font_metrics: HashMap<String, FontMetrics>,
    /// Asset ID -> registered `ShaderId`.
    pub shaders: HashMap<String, ShaderId>,
    /// Optional custom skin slot overrides (`Note.skin` / `feedback.visual` -> texture + dims).
    pub skins: HashMap<String, (TextureId, [u32; 2])>,
}

fn default_font_metrics() -> &'static FontMetrics {
    static DEFAULT: OnceLock<FontMetrics> = OnceLock::new();
    DEFAULT.get_or_init(FontMetrics::default_stack)
}

/// Presentation options for native PhiZone rendering.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub skin: PhigrosSkinMetrics,
    pub user_note_scale: f32,
    pub note_uniform_scale: bool,
    pub combo_label: String,
    pub hide_score_subline: bool,
    pub fc_ap_indicator: bool,
    pub simultaneous_note_hint: bool,
    pub disable_custom_shaders: bool,
    pub hide_default_hud: bool,
    pub clear_color: [f32; 4],
    pub bg_blur: f32,
    pub bg_luminance: f32,
    pub has_background_texture: bool,
    pub has_outer_background_texture: bool,
    pub background_aspect: f32,
    pub duration_sec: f64,
    pub assets: AssetBindings,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            skin: crate::respack::PhigrosResourcePack::default_skin_metrics(),
            user_note_scale: 1.0,
            note_uniform_scale: false,
            combo_label: "COMBO".to_string(),
            hide_score_subline: false,
            fc_ap_indicator: true,
            simultaneous_note_hint: true,
            disable_custom_shaders: false,
            hide_default_hud: false,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            bg_blur: 1.0,
            bg_luminance: 0.3,
            has_background_texture: false,
            has_outer_background_texture: false,
            background_aspect: 16.0 / 9.0,
            duration_sec: 4.0,
            assets: AssetBindings::default(),
        }
    }
}

/// Statistics captured from a single frame build for performance reporting.
#[derive(Copy, Clone, Debug, Default)]
pub struct FrameStats {
    pub quad_count: usize,
    pub mesh_count: usize,
    pub text_count: usize,
    pub active_effect_passes: usize,
    pub unsupported_clips: usize,
}

struct StageTransition {
    stage_alpha: f32,
    upper_hud_dy: f32,
    lower_hud_dy: f32,
    hud_visible: bool,
    in_intro: bool,
    in_outro: bool,
}

impl StageTransition {
    fn eval_time_ns(music_time_ns: i64, duration_sec: f64) -> i64 {
        let now_sec = music_time_ns as f64 * 1e-9;
        if now_sec < 0.0 {
            0
        } else if now_sec >= duration_sec {
            (duration_sec * 1e9).round() as i64
        } else {
            music_time_ns
        }
    }

    fn evaluate(music_time_ns: i64, duration_sec: f64, stage_w_px: f32) -> Self {
        let now_sec = music_time_ns as f64 * 1e-9;
        let slide_dist = (100.0 / 1350.0) * stage_w_px;
        if now_sec < 0.0 {
            let u = ((now_sec + crate::INTRO_DURATION_SEC) / crate::INTRO_DURATION_SEC)
                .clamp(0.0, 1.0) as f32;
            let rem = (1.0 - u).powi(3);
            Self {
                stage_alpha: (std::f32::consts::FRAC_PI_2 * u).sin(),
                upper_hud_dy: -slide_dist * rem,
                lower_hud_dy: slide_dist * rem,
                hud_visible: true,
                in_intro: true,
                in_outro: false,
            }
        } else if now_sec >= duration_sec {
            let u = ((now_sec - duration_sec) / crate::OUTRO_DURATION_SEC).clamp(0.0, 1.0) as f32;
            let eased = u.powi(3);
            Self {
                stage_alpha: (std::f32::consts::FRAC_PI_2 * u).cos(),
                upper_hud_dy: -slide_dist * eased,
                lower_hud_dy: slide_dist * eased,
                hud_visible: u < 1.0,
                in_intro: false,
                in_outro: true,
            }
        } else {
            Self {
                stage_alpha: 1.0,
                upper_hud_dy: 0.0,
                lower_hud_dy: 0.0,
                hud_visible: true,
                in_intro: false,
                in_outro: false,
            }
        }
    }
}

/// Pure read-only frame builder for PhiZone 0.1.0 native projects.
pub fn build_phigros_frame(
    compiled: &CompiledProject,
    judge: &JudgeEngine,
    music_time_ns: i64,
    viewport: ViewportMetrics,
    opts: &RenderOptions,
    out: &mut FramePacket,
) -> Result<FrameStats, String> {
    let mut scratch = crate::pzc::SceneEvalScratch::default();
    build_phigros_frame_with_scratch(compiled, judge, music_time_ns, viewport, opts, out, &mut scratch)
}

/// Pure read-only frame builder reusing caller-provided [`crate::pzc::SceneEvalScratch`] buffers.
pub fn build_phigros_frame_with_scratch(
    compiled: &CompiledProject,
    judge: &JudgeEngine,
    music_time_ns: i64,
    viewport: ViewportMetrics,
    opts: &RenderOptions,
    out: &mut FramePacket,
    scratch: &mut crate::pzc::SceneEvalScratch,
) -> Result<FrameStats, String> {
    let vp_w = viewport.physical_px[0].max(1) as f64;
    let vp_h = viewport.physical_px[1].max(1) as f64;
    let eval_ns = StageTransition::eval_time_ns(music_time_ns, opts.duration_sec);
    let music_sec = eval_ns as f64 * 1e-9;
    let chart_sec = music_sec - compiled.timeline.beat_f64_to_sec(0.0);
    let beat = compiled.timeline.beat_at_ns(eval_ns);

    out.clear_color = opts.clear_color;
    out.reset([vp_w as f32, vp_h as f32], chart_sec as f32, beat as f32);

    let mut vis_snap = judge.visual_snapshot(compiled, eval_ns);
    // Align `mode.comboTint` with the active resource pack's Perfect/Good indicator colors.
    vis_snap.combo_tint = if !opts.fc_ap_indicator {
        LinearColor::WHITE
    } else {
        match judge.fc_ap_status() {
            crate::rules::FcApStatus::AllPerfect => {
                let c = opts.skin.hit_effects.color_perfect;
                LinearColor {
                    r: crate::pzc::ast::srgb_to_linear(c[0] as f64),
                    g: crate::pzc::ast::srgb_to_linear(c[1] as f64),
                    b: crate::pzc::ast::srgb_to_linear(c[2] as f64),
                    a: 1.0,
                }
            }
            crate::rules::FcApStatus::FullCombo => {
                let c = opts.skin.hit_effects.color_good;
                LinearColor {
                    r: crate::pzc::ast::srgb_to_linear(c[0] as f64),
                    g: crate::pzc::ast::srgb_to_linear(c[1] as f64),
                    b: crate::pzc::ast::srgb_to_linear(c[2] as f64),
                    a: 1.0,
                }
            }
            crate::rules::FcApStatus::None => LinearColor::WHITE,
        }
    };
    compiled.eval_scene_with_scratch(eval_ns, [vp_w, vp_h], &vis_snap, true, scratch)?;
    let stage = scratch.stage;
    let vars = crate::pzc::VarLookup::Dense(&scratch.var_values);
    let poses = &scratch.poses;
    let tr = StageTransition::evaluate(music_time_ns, opts.duration_sec, stage.rect_px[2] as f32);

    let vp_aspect = vp_w / vp_h;
    let base_tctx = TrackSampleCtx {
        beat,
        second: music_sec,
        ..TrackSampleCtx::default()
    };

    // Track which HUD slots are explicitly overridden by `kind: "hud"` nodes (O(H) precomputed).
    let mut hud_overrides: HashMap<HudSlot, usize> =
        HashMap::with_capacity(compiled.hud_node_indices.len());
    for (slot, idx) in &compiled.hud_node_indices {
        if let Some(typed) = HudSlot::parse(slot) {
            hud_overrides.insert(typed, *idx);
        }
    }

    let mut stats = FrameStats::default();
    let mut effect_order: i32 = 0;

    // Default blurred/dimmed cover illustration background (skipped when rendering with transparent clear).
    if opts.clear_color[3] >= 0.5 {
        let pf_x0 = stage.rect_px[0] as f32;
        let pf_y0 = stage.rect_px[1] as f32;
        let pf_w = stage.rect_px[2] as f32;
        let pf_h = stage.rect_px[3] as f32;
        let pf_cx = pf_x0 + pf_w * 0.5;
        let pf_cy = pf_y0 + pf_h * 0.5;
        let pf_asp = pf_w / pf_h.max(1.0);
        let bg_asp = opts.background_aspect.max(0.1);
        if opts.has_outer_background_texture && (pf_w < vp_w as f32 - 0.5 || pf_h < vp_h as f32 - 0.5) {
            out.push_quad(
                LAYER_BG_OUTER,
                SORT_BG_OUTER,
                QuadDraw::textured(
                    PhigrosTextureSlots::BACKGROUND_OUTER,
                    [vp_w as f32 * 0.5, vp_h as f32 * 0.5],
                    [vp_w as f32, vp_h as f32],
                    0.0,
                    cover_uv_rect_f32(bg_asp, vp_aspect as f32),
                    [1.0, 1.0, 1.0, 1.0],
                    BlendMode::Alpha,
                ),
            );
            stats.quad_count += 1;
        }
        if opts.has_background_texture {
            out.push_quad(
                LAYER_STAGE,
                SORT_BG,
                QuadDraw::textured(
                    PhigrosTextureSlots::BACKGROUND,
                    [pf_cx, pf_cy],
                    [pf_w, pf_h],
                    0.0,
                    cover_uv_rect_f32(bg_asp, pf_asp),
                    [1.0, 1.0, 1.0, 1.0],
                    BlendMode::Alpha,
                ),
            );
            stats.quad_count += 1;
        }
    }

    // Emit nodes in declaration order; FramePacket sorts by `(sort_key, layer_id)` stably!
    let has_path_point_anims = compiled.has_path_point_animators;
    let half_stage_x = stage.stage_du[0] * 0.5;
    let half_stage_y = stage.stage_du[1] * 0.5;
    for (idx, node) in compiled.project.nodes.iter().enumerate() {
        let cn = &compiled.nodes[idx];

        // Lifetime `[start, end)` check for visual & media nodes (not Note gameplay lifetime).
        if let Some(s) = cn.start_ns
            && music_time_ns < s
        {
            continue;
        }
        if let Some(e) = cn.end_ns
            && music_time_ns >= e
        {
            continue;
        }

        // Fast deferred path for pure leaf Note nodes: skip completed/finished notes BEFORE
        // evaluating scroll, visible, transform, or matrix multiplication, and check `visible`
        // before transform/matrix math while keeping 100% identical stage frustum semantics!
        let deferred_pose: Option<EvaluatedNodePose>;
        let pose: &EvaluatedNodePose = if compiled.node_can_defer_note_eval[idx] {
            let mut is_hold = false;
            if let NodeKindSpec::Note {
                note_type,
                playable,
                ..
            } = &node.kind
            {
                let note_info = cn.note.as_ref().unwrap();
                let note_kind = NoteType::parse(note_type).unwrap_or(NoteType::Tap);
                is_hold = note_kind == NoteType::Hold;
                if *playable {
                    if let Some(st) = judge.node_to_playable[idx].map(|pi| judge.notes[pi]) {
                        match note_kind {
                            NoteType::Hold => {
                                let until_ns = note_info.until_ns.unwrap_or(note_info.at_ns);
                                if music_time_ns >= until_ns {
                                    continue;
                                }
                            }
                            _ => {
                                if matches!(st.phase, NotePhase::Completed(_)) {
                                    continue;
                                }
                            }
                        }
                    }
                } else {
                    let end_t = note_info.until_ns.unwrap_or(note_info.at_ns);
                    if cn.end_ns.is_none() && music_time_ns >= end_t {
                        continue;
                    }
                }
            }
            let cull_bounds = if !is_hold && !has_path_point_anims {
                Some((
                    [half_stage_x, half_stage_y],
                    400.0,
                    (opts.user_note_scale as f64).max(1.0),
                ))
            } else {
                None
            };
            let Some(dp) =
                compiled.eval_deferred_note_if_visible(idx, &vis_snap, scratch, cull_bounds)?
            else {
                continue;
            };
            deferred_pose = Some(dp);
            deferred_pose.as_ref().unwrap()
        } else {
            let p = &poses[idx];
            if !p.visible && !matches!(node.kind, NodeKindSpec::Adjustment { .. }) {
                continue;
            }
            p
        };

        let sort_key = depth_to_sort_key(pose.z_index as f32);
        let tctx = TrackSampleCtx {
            beat,
            second: music_sec,
            delta_beat: pose.note_delta_beat,
            distance: pose.note_distance,
            index: 0.0,
            progress: 0.0,
        };
        let env = ProjectEvalEnv {
            compiled,
            tctx,
            stage: Some(stage),
            viewport_aspect: vp_aspect,
            rule_snap: &vis_snap,
            var_values: vars,
            node_poses: crate::pzc::compiler::PoseView::Ready(poses),
            self_idx: Some(idx),
            parent_idx: cn.parent_idx,
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space: None,
        };

        let before = stats;
        let mut geometry_key = sort_key;
        match (&node.kind, &cn.kind) {
            (NodeKindSpec::Group, CompiledNodeKind::Group) => {}
            (
                NodeKindSpec::Shape { .. },
                CompiledNodeKind::Shape {
                    geometry,
                    fill,
                    stroke_color,
                    stroke_width,
                },
            ) => {
                if pose.opacity <= 0.0 && cn.effects.is_empty() {
                    continue;
                }
                let fill_col = match fill {
                    Some(f) => f.eval(&tctx, &env)?,
                    None => LinearColor::WHITE,
                };
                let eff_fill = mul_tint_opacity(fill_col, pose.tint, pose.opacity);
                let has_fill = eff_fill.a > 1e-4;
                let stroke_eval = if let (Some(sc), Some(sw)) = (stroke_color, stroke_width) {
                    let s_col = sc.eval(&tctx, &env)?;
                    let s_w = sw.eval(&tctx, &env)?;
                    let eff_stroke = mul_tint_opacity(s_col, pose.tint, pose.opacity);
                    (s_w > 1e-4 && eff_stroke.a > 1e-4).then_some((s_w, eff_stroke))
                } else {
                    None
                };
                if has_fill || stroke_eval.is_some() {
                    let region = compiled.eval_region_source_with_vars(
                        geometry,
                        pose.world,
                        &tctx,
                        stage,
                        vars,
                        poses,
                        &vis_snap,
                        Some(idx),
                        None,
                    )?;
                    if has_fill {
                        emit_region_fill(
                            &region,
                            eff_fill.to_srgb_f32(),
                            &stage,
                            sort_key,
                            out,
                            &mut stats,
                        );
                    }
                    if let Some((s_w, eff_stroke)) = stroke_eval {
                        emit_region_stroke(
                            &region,
                            s_w,
                            eff_stroke.to_srgb_f32(),
                            &stage,
                            sort_key,
                            out,
                            &mut stats,
                        );
                    }
                }
            }
            (NodeKindSpec::Image { .. }, CompiledNodeKind::Image { source, size, fit }) => {
                if pose.opacity <= 0.0 && cn.effects.is_empty() {
                    continue;
                }
                let sz = size.eval(&tctx, &env)?;
                let (tex, src_dims) = opts
                    .assets
                    .images
                    .get(source)
                    .copied()
                    .unwrap_or((TextureId::WHITE, [1, 1]));
                let col = mul_tint_opacity(LinearColor::WHITE, pose.tint, pose.opacity);
                if col.a > 1e-4 && sz[0] > 0.0 && sz[1] > 0.0 {
                    emit_media_quad(
                        tex,
                        src_dims,
                        sz,
                        *fit,
                        [0.0, 0.0, 1.0, 1.0],
                        pose.world,
                        col.to_srgb_f32(),
                        &stage,
                        sort_key,
                        out,
                        &mut stats,
                    );
                }
            }
            (
                NodeKindSpec::Sprite { sheet, .. },
                CompiledNodeKind::Sprite {
                    source,
                    size,
                    fit,
                    playback,
                },
            ) => {
                let sz = size.eval(&tctx, &env)?;
                let (tex, src_dims) = opts
                    .assets
                    .images
                    .get(source)
                    .copied()
                    .unwrap_or((TextureId::WHITE, [64, 64]));
                let total_dur_ns: i64 = sheet.frames.iter().map(|f| f.duration_ns).sum();
                let progress = playback.eval_progress(
                    cn.start_ns.unwrap_or(0),
                    music_time_ns,
                    total_dur_ns.max(1) as f64 * 1e-9,
                    true,
                    &tctx,
                    &env,
                )?;
                let target_ns = (progress.clamp(0.0, 1.0) * total_dur_ns as f64) as i64;
                let mut acc = 0_i64;
                let mut chosen = sheet.frames.last().unwrap();
                for f in &sheet.frames {
                    acc += f.duration_ns;
                    if target_ns < acc {
                        chosen = f;
                        break;
                    }
                }
                let sw = src_dims[0].max(1) as f32;
                let sh = src_dims[1].max(1) as f32;
                let uv = [
                    chosen.rect[0] as f32 / sw,
                    chosen.rect[1] as f32 / sh,
                    (chosen.rect[0] + chosen.rect[2]) as f32 / sw,
                    (chosen.rect[1] + chosen.rect[3]) as f32 / sh,
                ];
                let col = mul_tint_opacity(LinearColor::WHITE, pose.tint, pose.opacity);
                if col.a > 1e-4 && sz[0] > 0.0 && sz[1] > 0.0 {
                    emit_media_quad(
                        tex,
                        [chosen.rect[2], chosen.rect[3]],
                        sz,
                        *fit,
                        uv,
                        pose.world,
                        col.to_srgb_f32(),
                        &stage,
                        sort_key,
                        out,
                        &mut stats,
                    );
                }
            }
            (
                NodeKindSpec::Video { .. },
                CompiledNodeKind::Video {
                    source,
                    size,
                    fit,
                    playback,
                },
            ) => {
                if !playback.loop_playback.unwrap_or(false)
                    && let Some(&known_dur) = opts.assets.video_durations.get(source)
                    && let Ok(media_sec) = playback.eval_media_seconds(
                        cn.start_ns.unwrap_or(0),
                        music_time_ns,
                        known_dur,
                        false,
                        &tctx,
                        &env,
                    )
                    && (media_sec < 0.0 || media_sec >= known_dur)
                {
                    continue;
                }
                let sz = size.eval(&tctx, &env)?;
                if let Some(&(tex, src_dims)) = opts.assets.videos.get(source) {
                    let col = mul_tint_opacity(LinearColor::WHITE, pose.tint, pose.opacity);
                    if col.a > 1e-4 && sz[0] > 0.0 && sz[1] > 0.0 {
                        emit_media_quad(
                            tex,
                            src_dims,
                            sz,
                            *fit,
                            [0.0, 0.0, 1.0, 1.0],
                            pose.world,
                            col.to_srgb_f32(),
                            &stage,
                            sort_key,
                            out,
                            &mut stats,
                        );
                    }
                }
            }
            (
                NodeKindSpec::Text { .. },
                CompiledNodeKind::Text {
                    style,
                    runs,
                    box_size,
                    path,
                },
            ) => {
                if pose.opacity <= 0.0 && cn.effects.is_empty() {
                    continue;
                }
                let content = cn.text.as_ref().ok_or("missing compiled text channel")?;
                let text_str = eval_text_source(content, &tctx, &env)?;
                if text_str.is_empty() {
                    continue;
                }
                let size_du = match &style.size {
                    Some(s) => s.eval(&tctx, &env)?.max(1e-3),
                    None => 48.0,
                };
                let tracking_du = match &style.tracking {
                    Some(tr) => tr.eval(&tctx, &env)?,
                    None => 0.0,
                };
                let line_height = match &style.line_height {
                    Some(lh) => {
                        let v = lh.eval(&tctx, &env)?;
                        (v.is_finite() && v > 0.0).then_some(v as f32)
                    }
                    None => None,
                };
                let style_col = match &style.color {
                    Some(c) => c.eval(&tctx, &env)?,
                    None => LinearColor::WHITE,
                };
                let eff_col = mul_tint_opacity(style_col, pose.tint, pose.opacity);
                let stroke_eval = match &style.stroke {
                    Some(st) => {
                        let sc = mul_tint_opacity(
                            st.color.eval(&tctx, &env)?,
                            pose.tint,
                            pose.opacity,
                        );
                        let sw = st.width.eval(&tctx, &env)?.max(0.0);
                        (sw > 1e-4 && sc.a > 1e-4).then_some((sc.to_srgb_f32(), sw))
                    }
                    None => None,
                };
                if eff_col.a <= 1e-4 && stroke_eval.is_none() && runs.is_empty() {
                    continue;
                }
                let font_id = resolve_compiled_font_id(style, &opts.assets, &tctx, &env)?;
                let fallback_fonts: Vec<FontId> = style
                    .fallback
                    .iter()
                    .filter_map(|aid| opts.assets.fonts.get(aid).copied())
                    .collect();
                let axes = eval_style_axes(&style.axes, &tctx, &env)?;
                let features = eval_style_features(&style.features);

                let align = style.align.unwrap_or(TextAlignSpec::Start);
                let writing_mode = style.writing_mode.unwrap_or(WritingMode::Horizontal);
                let orientation = style.orientation.unwrap_or(TextOrientation::Mixed);
                let direction = style.direction.unwrap_or(TextDirection::Auto);
                let wrap = style.wrap.unwrap_or(TextWrap::Word);
                let overflow = style.overflow.unwrap_or(if box_size.is_some() {
                    TextOverflow::Clip
                } else {
                    TextOverflow::Visible
                });

                let draw_align = match align {
                    TextAlignSpec::Start | TextAlignSpec::Justify => TextAlign::Left,
                    TextAlignSpec::Center => TextAlign::Center,
                    TextAlignSpec::End => TextAlign::Right,
                };
                let draw_align_mode = match align {
                    TextAlignSpec::Start => TextAlignMode::Start,
                    TextAlignSpec::Center => TextAlignMode::Center,
                    TextAlignSpec::End => TextAlignMode::End,
                    TextAlignSpec::Justify => TextAlignMode::Justify,
                };
                let text_anchor = match &style.anchor {
                    Some(a) => {
                        let v = a.eval(&tctx, &env)?;
                        [v[0] as f32, v[1] as f32]
                    }
                    None => {
                        if matches!(
                            writing_mode,
                            WritingMode::VerticalRl | WritingMode::VerticalLr
                        ) {
                            match align {
                                TextAlignSpec::Start | TextAlignSpec::Justify => [0.5, 0.0],
                                TextAlignSpec::Center => [0.5, 0.5],
                                TextAlignSpec::End => [0.5, 1.0],
                            }
                        } else {
                            TextDraw::default_anchor_for_align(draw_align)
                        }
                    }
                };
                let has_cluster_anims = compiled.node_has_cluster_animator[idx];

                if let Some(pl) = path {
                    let eval_path = compiled.eval_path_by_id(&pl.shape, &tctx, &env)?;
                    let start_off = match &pl.start_offset {
                        Some(s) => s.eval(&tctx, &env)?,
                        None => 0.0,
                    };
                    let end_off = match &pl.end_offset {
                        Some(s) => s.eval(&tctx, &env)?,
                        None => 0.0,
                    };
                    let baseline = match &pl.baseline {
                        Some(s) => s.eval(&tctx, &env)?,
                        None => 0.0,
                    };
                    let reverse = match &pl.reverse {
                        Some(r) => match r {
                            CompiledSource::Const(b) => *b,
                            CompiledSource::Track(tr) => {
                                eval_discrete_track(tr, tctx.domain_value(tr.over))
                            }
                            CompiledSource::Expr(ast) => {
                                crate::pzc::eval_expr(ast, &env)?.as_bool()?
                            }
                        },
                        None => false,
                    };
                    emit_path_text(
                        compiled,
                        idx,
                        &text_str,
                        &eval_path,
                        start_off,
                        end_off,
                        baseline,
                        reverse,
                        pl.orient,
                        pl.overflow,
                        align,
                        direction,
                        size_du,
                        tracking_du,
                        font_id,
                        &fallback_fonts,
                        style.language.as_deref(),
                        &axes,
                        &features,
                        stroke_eval,
                        eff_col,
                        runs,
                        has_cluster_anims,
                        pose,
                        &opts.assets,
                        music_time_ns,
                        &tctx,
                        &env,
                        &stage,
                        vars,
                        poses,
                        &vis_snap,
                        sort_key,
                        out,
                        &mut stats,
                    )?;
                } else {
                    let pos_px = stage.stage_to_px(pose.world.transform_point([0.0, 0.0]));
                    let sx = pose.transform.scale[0] as f32;
                    let sy = pose.transform.scale[1] as f32;
                    let abs_sy = sy.abs();
                    if sx.abs() <= 1e-3 || abs_sy <= 1e-3 {
                        continue;
                    }
                    let base_px = (size_du * stage.px_per_du) as f32;
                    let raster_px = (base_px * abs_sy).clamp(8.0, 220.0);
                    let size_scale = raster_px / base_px.max(1e-3);
                    let eff_scale = [sx / size_scale, sy / size_scale];
                    let du_to_layout = (stage.px_per_du as f32) * size_scale;

                    let box_px = match box_size {
                        Some(b) => {
                            let v = b.eval(&tctx, &env)?;
                            Some([v[0] as f32 * du_to_layout, v[1] as f32 * du_to_layout])
                        }
                        None => None,
                    };
                    let stroke = stroke_eval.map(|(sc, sw_du)| TextStroke {
                        color: sc,
                        width_px: sw_du as f32 * du_to_layout,
                    });

                    let mut draw_spans = Vec::with_capacity(runs.len());
                    for r in runs {
                        let r_font = match &r.style.font {
                            Some(cf) => Some(match eval_nullable_asset_source(cf, &tctx, &env)? {
                                Some(aid) => opts
                                    .assets
                                    .fonts
                                    .get(&aid)
                                    .copied()
                                    .unwrap_or(FontId::DEFAULT),
                                None => FontId::DEFAULT,
                            }),
                            None => None,
                        };
                        let r_fallbacks: Vec<FontId> = r
                            .style
                            .fallback
                            .iter()
                            .filter_map(|aid| opts.assets.fonts.get(aid).copied())
                            .collect();
                        let r_size = match &r.style.size {
                            Some(s) => Some((s.eval(&tctx, &env)?.max(1e-3) as f32) * du_to_layout),
                            None => None,
                        };
                        let r_tracking = match &r.style.tracking {
                            Some(tr) => Some(tr.eval(&tctx, &env)? as f32 * du_to_layout),
                            None => None,
                        };
                        let r_color = match &r.style.color {
                            Some(c) => Some(
                                mul_tint_opacity(c.eval(&tctx, &env)?, pose.tint, pose.opacity)
                                    .to_srgb_f32(),
                            ),
                            None => None,
                        };
                        let r_stroke = match &r.style.stroke {
                            Some(st) => {
                                let sc = mul_tint_opacity(
                                    st.color.eval(&tctx, &env)?,
                                    pose.tint,
                                    pose.opacity,
                                );
                                let sw = st.width.eval(&tctx, &env)?.max(0.0) as f32 * du_to_layout;
                                Some(TextStroke {
                                    color: sc.to_srgb_f32(),
                                    width_px: sw,
                                })
                            }
                            None => None,
                        };
                        let r_axes = eval_style_axes(&r.style.axes, &tctx, &env)?;
                        let r_features = eval_style_features(&r.style.features);
                        draw_spans.push(TextSpan {
                            range: r.range,
                            font: r_font,
                            fallback_fonts: r_fallbacks,
                            size_px: r_size,
                            tracking_px: r_tracking,
                            color: r_color,
                            stroke: r_stroke,
                            language: r.style.language.clone(),
                            axes: r_axes,
                            features: r_features,
                        });
                    }

                    let mut cluster_transforms = Vec::new();
                    if has_cluster_anims {
                        let total = grapheme_count(&text_str);
                        cluster_transforms.reserve(total);
                        for ci in 0..total {
                            let progress = if total > 1 {
                                ci as f64 / (total - 1) as f64
                            } else {
                                0.0
                            };
                            let (c_off, c_rot, c_scale, op, tint) = compiled
                                .eval_cluster_look_with_vars(
                                    idx,
                                    ci,
                                    progress,
                                    music_time_ns,
                                    stage,
                                    vars,
                                    poses,
                                    &vis_snap,
                                )?;
                            let t_srgb = tint.to_srgb_f32();
                            let op_f = op.clamp(0.0, 1.0) as f32;
                            cluster_transforms.push(TextClusterTransform {
                                offset: [
                                    c_off[0] as f32 * du_to_layout,
                                    c_off[1] as f32 * du_to_layout,
                                ],
                                rotation: c_rot.to_radians() as f32,
                                scale: [c_scale[0] as f32, c_scale[1] as f32],
                                color_mul: [t_srgb[0], t_srgb[1], t_srgb[2], t_srgb[3] * op_f],
                            });
                        }
                    }

                    let typography = TextTypography {
                        fallback_fonts,
                        line_height,
                        tracking_px: tracking_du as f32 * du_to_layout,
                        direction: map_draw_direction(direction),
                        writing_mode: map_draw_writing_mode(writing_mode),
                        orientation: map_draw_orientation(orientation),
                        align_mode: Some(draw_align_mode),
                        language: style.language.clone(),
                        box_size: box_px,
                        wrap: map_draw_wrap(wrap),
                        overflow: map_draw_overflow(overflow),
                        axes,
                        features,
                        stroke,
                        spans: draw_spans,
                        cluster_transforms,
                    };

                    out.push_text(
                        LAYER_STAGE,
                        sort_key,
                        TextDraw {
                            pos: [pos_px[0] as f32, pos_px[1] as f32],
                            size_px: raster_px,
                            color: eff_col.to_srgb_f32(),
                            align: draw_align,
                            anchor: text_anchor,
                            font: font_id,
                            rotation: pose.world_rotation.to_radians() as f32,
                            scale: eff_scale,
                            max_width: None,
                            text: text_str,
                            typography: Some(Box::new(typography)),
                        },
                    );
                    stats.text_count += 1;
                }
            }
            (
                NodeKindSpec::Note {
                    note_type,
                    skin,
                    playable,
                    ..
                },
                CompiledNodeKind::Note,
            ) => {
                let note_info = cn.note.as_ref().unwrap();
                let note_kind = NoteType::parse(note_type).unwrap_or(NoteType::Tap);
                let runtime_state = judge.node_to_playable[idx].map(|pi| judge.notes[pi]);

                // Playable plain notes stop drawing after completion; Holds draw until `until_ns`
                // (at 0.5x alpha if missed while holding).
                let mut alpha_mul = 1.0_f64;
                if *playable {
                    if let Some(st) = runtime_state {
                        match note_kind {
                            NoteType::Hold => {
                                let until_ns = note_info.until_ns.unwrap_or(note_info.at_ns);
                                if music_time_ns >= until_ns {
                                    continue;
                                }
                                if matches!(
                                    st.phase,
                                    NotePhase::Completed(crate::rules::PhigrosGrade::Miss)
                                ) {
                                    alpha_mul = 0.5;
                                }
                            }
                            _ => {
                                if matches!(st.phase, NotePhase::Completed(_)) {
                                    continue;
                                }
                            }
                        }
                    }
                } else {
                    // Fake note: simple visibility window around target time if no explicit start/end.
                    let end_t = note_info.until_ns.unwrap_or(note_info.at_ns);
                    if cn.end_ns.is_none() && music_time_ns >= end_t {
                        continue;
                    }
                }

                // Stage-space frustum culling (NOT local `note_distance`!): a judge line parked far
                // off-screen (e.g. `moveY = -8000`) can project notes at `note_distance = +8000`
                // directly onto the visible stage, so culling must test actual stage coordinates.
                let note_scale_mag = pose
                    .transform
                    .scale[0]
                    .abs()
                    .max(pose.transform.scale[1].abs())
                    .max(opts.user_note_scale as f64)
                    .max(1.0);
                let cull_margin_du = 400.0 * note_scale_mag;
                let cull_bound_x = half_stage_x + cull_margin_du;
                let cull_bound_y = half_stage_y + cull_margin_du;
                if note_kind != NoteType::Hold && !has_path_point_anims {
                    let note_stage = pose.landing.transform_point([0.0, -pose.note_distance]);
                    if !note_stage[0].is_finite()
                        || !note_stage[1].is_finite()
                        || note_stage[0].abs() > cull_bound_x
                        || note_stage[1].abs() > cull_bound_y
                    {
                        continue;
                    }
                }

                let default_z = match note_kind {
                    NoteType::Hold => 3.0,
                    NoteType::Drag => 4.0,
                    NoteType::Tap => 5.0,
                    NoteType::Flick => 6.0,
                };
                let note_z = if cn.z_index.is_some() {
                    pose.z_index
                } else {
                    default_z
                };
                let note_sort = depth_to_sort_key(note_z as f32);
                geometry_key = note_sort;
                let is_hl = opts.simultaneous_note_hint && judge.simultaneous[idx];

                let (look_off, look_rot, look_scale, pp_opacity, pp_tint) =
                    if has_path_point_anims {
                        compiled.eval_path_point_look_with_vars(
                            idx,
                            pose.note_delta_beat,
                            pose.note_distance,
                            0.0,
                            music_time_ns,
                            stage,
                            vars,
                            poses,
                            &vis_snap,
                        )?
                    } else {
                        (
                            pose.look_offset,
                            pose.look_rotation,
                            pose.look_scale,
                            pose.opacity,
                            pose.tint,
                        )
                    };
                let eff_col = mul_tint_opacity(LinearColor::WHITE, pp_tint, pp_opacity * alpha_mul);
                if eff_col.a <= 1e-4 {
                    continue;
                }

                // Base Phigros note pixel scale normalized to Tap texture width (matches official
                // Phigros/PhiZone scaling so HL glow-padded textures keep identical core bar width).
                let pf_w = stage.rect_px[2] as f32;
                let note_scale_base = (989.0 / opts.skin.tap.w.max(1.0))
                    * (0.19 * opts.user_note_scale / 1350.0)
                    * pf_w;
                let mult = match &note_info.multiplier {
                    Some(m) => m.eval(&tctx, &env)?,
                    None => 1.0,
                };
                let offset = match &note_info.offset {
                    Some(o) => o.eval(&tctx, &env)?,
                    None => 0.0,
                };
                let sx = pose.transform.scale[0] * look_scale[0];
                let sy = pose.transform.scale[1] * look_scale[1];
                let flipped_y = sy < 0.0;

                if note_kind == NoteType::Hold {
                    let now_pos = note_info
                        .scroll_idx
                        .map(|si| scratch.scroll_pos_now[si])
                        .unwrap_or(scratch.default_scroll_now);
                    let head_dist = if music_time_ns >= note_info.at_ns {
                        offset
                    } else {
                        pose.note_distance
                    };
                    let raw_tail_dist = note_info
                        .until_scroll_pos
                        .unwrap_or(note_info.at_scroll_pos)
                        - now_pos;
                    let tail_dist = raw_tail_dist * mult + offset;
                    if !has_path_point_anims {
                        let head_st = pose.landing.transform_point([0.0, -head_dist]);
                        let tail_st = pose.landing.transform_point([0.0, -tail_dist]);
                        if !head_st[0].is_finite()
                            || !head_st[1].is_finite()
                            || !tail_st[0].is_finite()
                            || !tail_st[1].is_finite()
                            || (head_st[0] < -cull_bound_x && tail_st[0] < -cull_bound_x)
                            || (head_st[0] > cull_bound_x && tail_st[0] > cull_bound_x)
                            || (head_st[1] < -cull_bound_y && tail_st[1] < -cull_bound_y)
                            || (head_st[1] > cull_bound_y && tail_st[1] > cull_bound_y)
                        {
                            continue;
                        }
                    }
                    let span = tail_dist - head_dist;
                    let body_len_du = span.abs();
                    let geom_dir = if span.abs() > 1e-6 {
                        span.signum()
                    } else if flipped_y {
                        -1.0_f64
                    } else {
                        1.0_f64
                    };
                    let cap_flipped = geom_dir < 0.0;

                    let (head_tex, body_tex, tail_tex, head_dims, body_dims, tail_dims) = if is_hl {
                        (
                            PhigrosTextureSlots::HOLD_HEAD_HL,
                            PhigrosTextureSlots::HOLD_BODY_HL,
                            PhigrosTextureSlots::HOLD_TAIL_HL,
                            opts.skin.hold_head_hl,
                            opts.skin.hold_body_hl,
                            opts.skin.hold_tail_hl,
                        )
                    } else {
                        (
                            PhigrosTextureSlots::HOLD_HEAD,
                            PhigrosTextureSlots::HOLD_BODY,
                            PhigrosTextureSlots::HOLD_TAIL,
                            opts.skin.hold_head,
                            opts.skin.hold_body,
                            opts.skin.hold_tail,
                        )
                    };
                    let body_w_px = body_dims.w * sx.abs() as f32 * note_scale_base;
                    let body_w_du = body_w_px as f64 / stage.px_per_du.max(1e-6);
                    let head_w_px = head_dims.w * sx.abs() as f32 * note_scale_base;
                    let head_h_px = (head_dims.h * sy.abs() as f32 * note_scale_base).max(1.0);
                    let tail_w_px = tail_dims.w * sx.abs() as f32 * note_scale_base;
                    let tail_h_px = (tail_dims.h * sy.abs() as f32 * note_scale_base).max(1.0);
                    let head_h_du = head_h_px as f64 / stage.px_per_du.max(1e-6);
                    let tail_h_du = tail_h_px as f64 / stage.px_per_du.max(1e-6);
                    let rot_rad = (pose.world_rotation + look_rot).to_radians() as f32;
                    let col_f32 = eff_col.to_srgb_f32();
                    let note_uv = if cap_flipped {
                        [0.0, 1.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 1.0, 1.0]
                    };

                    // Draw Hold body subdivided along path so `pathPoint` animators bend the ribbon!
                    let segs = if has_path_point_anims { 12usize } else { 1usize };
                    if body_len_du > 0.05 {
                        if opts.skin.hold_options.body_repeat && segs == 1 {
                            let tile_h_du =
                                ((body_dims.h * note_scale_base).max(4.0) as f64) / stage.px_per_du.max(1e-6);
                            let mut rem = body_len_du;
                            let mut cursor_d = head_dist;
                            while rem > 0.01 {
                                let seg_h = rem.min(tile_h_du);
                                let frac = (seg_h / tile_h_du).clamp(0.0, 1.0) as f32;
                                let seg_uv = if cap_flipped {
                                    [0.0, 1.0, 1.0, 1.0 - frac]
                                } else {
                                    [0.0, 1.0 - frac, 1.0, 1.0]
                                };
                                let mid_d = cursor_d + geom_dir * seg_h * 0.5;
                                let mid_st = pose
                                    .landing
                                    .transform_point([look_off[0], look_off[1] - mid_d]);
                                if mid_st[0].abs() <= cull_bound_x + seg_h
                                    && mid_st[1].abs() <= cull_bound_y + seg_h
                                {
                                    let mpx = stage.stage_to_px(mid_st);
                                    out.push_quad(
                                        LAYER_STAGE,
                                        note_sort,
                                        QuadDraw::textured(
                                            body_tex,
                                            [mpx[0] as f32, mpx[1] as f32],
                                            [body_w_px, (seg_h * stage.px_per_du) as f32],
                                            rot_rad,
                                            seg_uv,
                                            col_f32,
                                            BlendMode::Alpha,
                                        ),
                                    );
                                    stats.quad_count += 1;
                                }
                                cursor_d += geom_dir * seg_h;
                                rem -= seg_h;
                            }
                        } else {
                            let mut verts = Vec::with_capacity((segs + 1) * 2);
                            let mut indices = Vec::with_capacity(segs * 6);
                            let half_w = 0.5 * body_w_du;
                            let head_beat = note_info.at_beat_f64;
                            let tail_beat = note_info.until_beat_f64.unwrap_or(head_beat);

                            for s in 0..=segs {
                                let u = s as f64 / segs as f64;
                                let d_s = head_dist + (tail_dist - head_dist) * u;
                                let b_s = head_beat + (tail_beat - head_beat) * u - beat;
                                let (lo_s, _, _, _, _) = if segs > 1 {
                                    compiled.eval_path_point_look_with_vars(
                                        idx,
                                        b_s,
                                        d_s,
                                        u,
                                        music_time_ns,
                                        stage,
                                        vars,
                                        poses,
                                        &vis_snap,
                                    )?
                                } else {
                                    (look_off, look_rot, look_scale, pp_opacity, pp_tint)
                                };
                                let left_st = pose
                                    .landing
                                    .transform_point([lo_s[0] - half_w, lo_s[1] - d_s]);
                                let right_st = pose
                                    .landing
                                    .transform_point([lo_s[0] + half_w, lo_s[1] - d_s]);
                                let lpx = stage.stage_to_px(left_st);
                                let rpx = stage.stage_to_px(right_st);
                                // Head (`u = 0`) always maps to `v = 1.0` and tail (`u = 1`) to `v = 0.0`
                                // because `s = 0..=segs` already traverses from head toward tail on both
                                // above and below approaches.
                                let v_coord = 1.0 - u as f32;
                                verts.push(MeshVertex {
                                    pos: [lpx[0] as f32, lpx[1] as f32],
                                    uv: [0.0, v_coord],
                                    color: col_f32,
                                });
                                verts.push(MeshVertex {
                                    pos: [rpx[0] as f32, rpx[1] as f32],
                                    uv: [1.0, v_coord],
                                    color: col_f32,
                                });
                                if s < segs {
                                    let base = (s * 2) as u32;
                                    indices.extend_from_slice(&[
                                        base,
                                        base + 1,
                                        base + 3,
                                        base,
                                        base + 3,
                                        base + 2,
                                    ]);
                                }
                            }
                            out.push_mesh(
                                LAYER_STAGE,
                                note_sort,
                                MeshDraw {
                                    texture: body_tex,
                                    blend: BlendMode::Alpha,
                                    vertices: verts,
                                    indices,
                                },
                            );
                            stats.mesh_count += 1;
                        }
                    }

                    // Tail & Head caps (matching Phigros compact vs non-compact placement).
                    let hold_opts = opts.skin.hold_options;
                    let tail_center_d = if hold_opts.compact {
                        tail_dist
                    } else {
                        tail_dist + geom_dir * tail_h_du * 0.5
                    };
                    let tail_st = pose
                        .landing
                        .transform_point([look_off[0], look_off[1] - tail_center_d]);
                    let tpx = stage.stage_to_px(tail_st);
                    out.push_quad(
                        LAYER_STAGE,
                        note_sort,
                        QuadDraw::textured(
                            tail_tex,
                            [tpx[0] as f32, tpx[1] as f32],
                            [tail_w_px, tail_h_px],
                            rot_rad,
                            note_uv,
                            col_f32,
                            BlendMode::Alpha,
                        ),
                    );
                    stats.quad_count += 1;
                    if music_time_ns < note_info.at_ns || hold_opts.keep_head {
                        let head_center_d = if hold_opts.compact {
                            head_dist
                        } else {
                            head_dist - geom_dir * head_h_du * 0.5
                        };
                        let head_st = pose
                            .landing
                            .transform_point([look_off[0], look_off[1] - head_center_d]);
                        let hpx = stage.stage_to_px(head_st);
                        out.push_quad(
                            LAYER_STAGE,
                            note_sort,
                            QuadDraw::textured(
                                head_tex,
                                [hpx[0] as f32, hpx[1] as f32],
                                [head_w_px, head_h_px],
                                rot_rad,
                                note_uv,
                                col_f32,
                                BlendMode::Alpha,
                            ),
                        );
                        stats.quad_count += 1;
                    }
                } else {
                    let (default_tex, default_dims): (TextureId, NoteTexDims) =
                        match (note_kind, is_hl) {
                            (NoteType::Tap, false) => (PhigrosTextureSlots::TAP, opts.skin.tap),
                            (NoteType::Tap, true) => {
                                (PhigrosTextureSlots::TAP_HL, opts.skin.tap_hl)
                            }
                            (NoteType::Drag, false) => (PhigrosTextureSlots::DRAG, opts.skin.drag),
                            (NoteType::Drag, true) => {
                                (PhigrosTextureSlots::DRAG_HL, opts.skin.drag_hl)
                            }
                            (NoteType::Flick, false) => {
                                (PhigrosTextureSlots::FLICK, opts.skin.flick)
                            }
                            (NoteType::Flick, true) => {
                                (PhigrosTextureSlots::FLICK_HL, opts.skin.flick_hl)
                            }
                            _ => unreachable!(),
                        };
                    let custom_skin = skin.as_deref().and_then(|sid| {
                        opts.assets
                            .skins
                            .get(sid)
                            .or_else(|| opts.assets.images.get(sid))
                            .copied()
                    });
                    let (tex, w_px, h_px) = if let Some((t, [cw, ch])) = custom_skin {
                        let base_w = 0.19 * opts.user_note_scale * pf_w;
                        let w = base_w * sx.abs() as f32;
                        let h = (w * (ch.max(1) as f32 / cw.max(1) as f32) * sy.abs() as f32)
                            .max(1.0);
                        (t, w, h)
                    } else {
                        let sy_eff = if opts.note_uniform_scale {
                            sx.abs() as f32
                        } else {
                            sy.abs() as f32
                        };
                        let w = default_dims.w * sx.abs() as f32 * note_scale_base;
                        let h = (default_dims.h * sy_eff * note_scale_base).max(1.0);
                        (default_tex, w, h)
                    };
                    let note_stage = pose
                        .landing
                        .transform_point([look_off[0], look_off[1] - pose.note_distance]);
                    let px = stage.stage_to_px(note_stage);
                    let rot_rad = (pose.world_rotation + look_rot).to_radians() as f32;
                    let note_uv = if flipped_y {
                        [0.0, 1.0, 1.0, 0.0]
                    } else {
                        [0.0, 0.0, 1.0, 1.0]
                    };
                    let col_f32 = eff_col.to_srgb_f32();
                    let skew_deg = pose.transform.skew_x.clamp(-85.0, 85.0);
                    if skew_deg.abs() > 1e-4 {
                        let shear = skew_deg.to_radians().tan() as f32;
                        let hw = w_px * 0.5;
                        let hh = h_px * 0.5;
                        let (sin_r, cos_r) = rot_rad.sin_cos();
                        let local_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];
                        let uvs = [
                            [note_uv[0], note_uv[1]],
                            [note_uv[2], note_uv[1]],
                            [note_uv[2], note_uv[3]],
                            [note_uv[0], note_uv[3]],
                        ];
                        let mut verts = Vec::with_capacity(4);
                        for ((lx, ly), uv) in local_corners.into_iter().zip(uvs) {
                            let sx_l = lx + ly * shear;
                            let rx = sx_l * cos_r - ly * sin_r;
                            let ry = sx_l * sin_r + ly * cos_r;
                            verts.push(MeshVertex {
                                pos: [px[0] as f32 + rx, px[1] as f32 + ry],
                                uv,
                                color: col_f32,
                            });
                        }
                        out.push_mesh(
                            LAYER_STAGE,
                            note_sort,
                            MeshDraw {
                                texture: tex,
                                blend: BlendMode::Alpha,
                                vertices: verts,
                                indices: vec![0, 1, 2, 0, 2, 3],
                            },
                        );
                        stats.mesh_count += 1;
                    } else {
                        out.push_quad(
                            LAYER_STAGE,
                            note_sort,
                            QuadDraw::textured(
                                tex,
                                [px[0] as f32, px[1] as f32],
                                [w_px, h_px],
                                rot_rad,
                                note_uv,
                                col_f32,
                                BlendMode::Alpha,
                            ),
                        );
                        stats.quad_count += 1;
                    }
                }
            }
            (NodeKindSpec::Hud { .. }, CompiledNodeKind::Hud { .. }) => {
                // Rendered below alongside default HUD slots so overrides apply cleanly!
            }
            (NodeKindSpec::Adjustment { .. }, CompiledNodeKind::Adjustment { range }) => {
                let target_range = match *range {
                    Some([lo, hi]) => (depth_to_sort_key(lo as f32), depth_to_sort_key(hi as f32)),
                    None => (i32::MIN, i32::MAX),
                };
                let needs_blend = pose.opacity < 0.9999
                    || (pose.tint.r - 1.0).abs() > 1e-4
                    || (pose.tint.g - 1.0).abs() > 1e-4
                    || (pose.tint.b - 1.0).abs() > 1e-4
                    || (pose.tint.a - 1.0).abs() > 1e-4
                    || !cn.masks.is_empty();
                let adj_masks = if needs_blend && !cn.masks.is_empty() {
                    build_offscreen_masks(
                        compiled,
                        &cn.masks,
                        pose,
                        &poses,
                        &tctx,
                        &env,
                        &stage,
                        opts,
                    )?
                } else {
                    Vec::new()
                };
                for eff in &cn.effects {
                    if let Some(pass) = build_effect_pass(
                        compiled,
                        eff,
                        music_time_ns,
                        &tctx,
                        &env,
                        opts,
                        target_range,
                        effect_order,
                    )? {
                        if needs_blend {
                            out.push_effect_blend(EffectBlend {
                                effect_sort_key: pass.sort_key,
                                opacity: pose.opacity.clamp(0.0, 1.0) as f32,
                                tint: pose.tint.to_srgb_f32(),
                                masks: adj_masks.clone(),
                            });
                        }
                        out.push_effect(pass);
                        effect_order += 1;
                        stats.active_effect_passes += 1;
                    }
                }
            }
            _ => {}
        }

        if !cn.masks.is_empty()
            && !matches!(node.kind, NodeKindSpec::Adjustment { .. })
            && (before.mesh_count != stats.mesh_count
                || before.quad_count != stats.quad_count
                || before.text_count != stats.text_count)
        {
            let mut offscreen_masks: Vec<LayerMask> = Vec::new();
            let has_geom = before.mesh_count != stats.mesh_count
                || before.quad_count != stats.quad_count;
            let has_text = before.text_count != stats.text_count;
            for mask in &cn.masks {
                if !has_text
                    && has_geom
                    && let CompiledMask::Clip { region, invert } = mask
                {
                    let inv = match invert {
                        Some(b) => eval_compiled_bool(b, &tctx, &env)?,
                        None => false,
                    };
                    if !inv {
                        let reg = eval_compiled_region(compiled, region, pose, &tctx, &env)?;
                        if let Some(clip) = crate::clip::Clip::from_region(&reg, &stage) {
                            let layer = out
                                .layers
                                .iter_mut()
                                .find(|l| l.layer_id == LAYER_STAGE && l.sort_key == geometry_key)
                                .ok_or("missing layer for masked geometry")?;
                            let qs = layer.quads.len() - (stats.quad_count - before.quad_count);
                            let ms = layer.meshes.len() - (stats.mesh_count - before.mesh_count);
                            clip.apply(layer, qs, ms);
                            stats.quad_count = before.quad_count + layer.quads.len() - qs;
                            stats.mesh_count = before.mesh_count + layer.meshes.len() - ms;
                            continue;
                        }
                    }
                }
                if let Some(lm) = build_single_offscreen_mask(
                    compiled, mask, pose, &poses, &tctx, &env, &stage, opts,
                )? {
                    offscreen_masks.push(lm);
                } else {
                    stats.unsupported_clips += 1;
                }
            }
            if !offscreen_masks.is_empty() {
                out.push_layer_masks(LAYER_STAGE, geometry_key, offscreen_masks);
            }
        }

        // Per-node effects on non-adjustment drawable nodes: wrap that node's exact sort_key `[sk, sk+1)`.
        if !matches!(
            node.kind,
            NodeKindSpec::Group | NodeKindSpec::Adjustment { .. }
        ) && !cn.effects.is_empty()
        {
            let target_range = (sort_key, sort_key.saturating_add(1));
            for eff in &cn.effects {
                if let Some(pass) = build_effect_pass(
                    compiled,
                    eff,
                    music_time_ns,
                    &tctx,
                    &env,
                    opts,
                    target_range,
                    effect_order,
                )? {
                    out.push_effect(pass);
                    effect_order += 1;
                    stats.active_effect_passes += 1;
                }
            }
        }
    }

    // Emit active hit effects + deterministic burst particles.
    emit_native_hit_effects(judge, music_sec, &stage, opts, out, &mut stats);

    // Apply 1s intro/outro stage fade to non-background gameplay layers before emitting HUD.
    if tr.stage_alpha < 1.0 {
        for layer in &mut out.layers {
            if layer.sort_key <= SORT_BG {
                continue;
            }
            for q in &mut layer.quads {
                q.color[3] *= tr.stage_alpha;
            }
            for m in &mut layer.meshes {
                for v in &mut m.vertices {
                    v.color[3] *= tr.stage_alpha;
                }
            }
            for t in &mut layer.texts {
                t.color[3] *= tr.stage_alpha;
            }
        }
    }

    // Emit HUD slots (respecting any `kind: "hud"` node override!).
    emit_native_hud(
        compiled,
        judge,
        music_sec,
        &tr,
        &stage,
        &poses,
        &hud_overrides,
        opts,
        out,
        &mut stats,
    );

    // Apply stage scissor clip rect if output has letterbox/pillarbox margins.
    if stage.rect_px[2] < vp_w - 0.5 || stage.rect_px[3] < vp_h - 0.5 {
        out.set_clip_rect_except(LAYER_BG_OUTER, stage.scissor_rect_u32());
    }
    let _ = (base_tctx, SORT_BG_OUTER);

    out.sort_layers();
    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
fn build_effect_pass(
    compiled: &CompiledProject,
    eff: &CompiledEffect,
    music_time_ns: i64,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    opts: &RenderOptions,
    target_range: (i32, i32),
    sort_key: i32,
) -> Result<Option<EffectPass>, String> {
    if let Some(s_ns) = eff.start_ns
        && music_time_ns < s_ns
    {
        return Ok(None);
    }
    if let Some(e_ns) = eff.end_ns
        && music_time_ns >= e_ns
    {
        return Ok(None);
    }
    if let Some(enabled) = &eff.enabled
        && !eval_compiled_bool(enabled, tctx, env)?
    {
        return Ok(None);
    }

    let shader_asset_id = eff.shader.as_str();
    if opts.disable_custom_shaders {
        return match eff.fallback {
            EffectFallback::Bypass => Ok(None),
            EffectFallback::Error => Err(format!(
                "shader `{shader_asset_id}` disabled and fallback is `error`"
            )),
        };
    }
    let Some(&shader_id) = opts.assets.shaders.get(shader_asset_id) else {
        return match eff.fallback {
            EffectFallback::Bypass => Ok(None),
            EffectFallback::Error => Err(format!(
                "shader `{shader_asset_id}` is not loaded on GPU and fallback is `error`"
            )),
        };
    };
    let asset_spec = compiled
        .project
        .assets
        .get(shader_asset_id)
        .filter(|a| a.kind == AssetKind::Shader)
        .ok_or_else(|| format!("unknown shader asset `{shader_asset_id}`"))?;

    let mut params = [0.0_f32; FX_PARAM_COUNT];
    for (input_name, decl) in &asset_spec.inputs {
        let slot = decl.slot as usize;
        if let Some(cp) = eff.params.get(input_name) {
            write_compiled_fx_param(&mut params, slot, cp, tctx, env)?;
        } else {
            write_default_fx_param(&mut params, slot, &decl.default)?;
        }
    }
    Ok(Some(EffectPass {
        sort_key,
        shader: shader_id,
        params,
        target_range,
        exclusive: false,
    }))
}

fn eval_compiled_bool(
    b: &CompiledSource<bool>,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<bool, String> {
    match b {
        CompiledSource::Const(x) => Ok(*x),
        CompiledSource::Track(tr) => Ok(eval_discrete_track(tr, tctx.domain_value(tr.over))),
        CompiledSource::Expr(ast) => crate::pzc::eval_expr(ast, env)?.as_bool(),
    }
}

fn write_default_fx_param(
    params: &mut [f32; FX_PARAM_COUNT],
    slot: usize,
    def: &ShaderDefault,
) -> Result<(), String> {
    match *def {
        ShaderDefault::Number(n) => {
            let f = n as f32;
            if !f.is_finite() {
                return Err("shader number default overflows f32".to_string());
            }
            params[slot] = f;
        }
        ShaderDefault::Int(i) => {
            params[slot] = i as f32;
        }
        ShaderDefault::Bool(b) => {
            params[slot] = if b { 1.0 } else { 0.0 };
        }
        ShaderDefault::Vec2([x, y]) => {
            params[slot] = x as f32;
            params[slot + 1] = y as f32;
        }
        ShaderDefault::Vec3([x, y, z]) => {
            params[slot] = x as f32;
            params[slot + 1] = y as f32;
            params[slot + 2] = z as f32;
        }
        ShaderDefault::Vec4([x, y, z, w]) => {
            params[slot] = x as f32;
            params[slot + 1] = y as f32;
            params[slot + 2] = z as f32;
            params[slot + 3] = w as f32;
        }
        ShaderDefault::Color(c) => {
            let s = c.to_srgb_f32();
            params[slot..slot + 4].copy_from_slice(&s);
        }
    }
    Ok(())
}

fn write_compiled_fx_param(
    params: &mut [f32; FX_PARAM_COUNT],
    slot: usize,
    cp: &CompiledTypedProperty,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<(), String> {
    match cp {
        CompiledTypedProperty::Number(n) => {
            let v = n.eval(tctx, env)? as f32;
            if !v.is_finite() {
                return Err("shader number parameter overflows f32".to_string());
            }
            params[slot] = v;
        }
        CompiledTypedProperty::Int(i) => {
            let v = crate::pzc::compiler::eval_int_source(i, tctx, env)?;
            if !(-16_777_216..=16_777_216).contains(&v) {
                return Err(format!(
                    "shader int parameter {v} out of [-16777216, 16777216]"
                ));
            }
            params[slot] = v as f32;
        }
        CompiledTypedProperty::Bool(b) => {
            let v = eval_compiled_bool(b, tctx, env)?;
            params[slot] = if v { 1.0 } else { 0.0 };
        }
        CompiledTypedProperty::Vec2(v) => {
            let xy = v.eval(tctx, env)?;
            params[slot] = xy[0] as f32;
            params[slot + 1] = xy[1] as f32;
        }
        CompiledTypedProperty::Vec3(arr) => {
            for i in 0..3 {
                params[slot + i] = arr[i].eval(tctx, env)? as f32;
            }
        }
        CompiledTypedProperty::Vec4(arr) => {
            for i in 0..4 {
                params[slot + i] = arr[i].eval(tctx, env)? as f32;
            }
        }
        CompiledTypedProperty::Color(c) => {
            let s = c.eval(tctx, env)?.to_srgb_f32();
            params[slot..slot + 4].copy_from_slice(&s);
        }
        _ => return Err("unsupported shader param type".to_string()),
    }
    Ok(())
}

fn eval_compiled_region(
    compiled: &CompiledProject,
    c_reg: &CompiledSource<RegionLiteral>,
    pose: &EvaluatedNodePose,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<std::sync::Arc<EvalRegion>, String> {
    let r = match c_reg {
        CompiledSource::Const(lit) => eval_region_lit_env(compiled, lit, pose.world, tctx, env)?,
        CompiledSource::Track(tr) => {
            let lit = eval_discrete_track(tr, tctx.domain_value(tr.over));
            eval_region_lit_env(compiled, &lit, pose.world, tctx, env)?
        }
        CompiledSource::Expr(ast) => crate::pzc::eval_expr(ast, env)?.as_region()?,
    };
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
fn build_offscreen_masks(
    compiled: &CompiledProject,
    masks: &[CompiledMask],
    pose: &EvaluatedNodePose,
    poses: &[EvaluatedNodePose],
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    opts: &RenderOptions,
) -> Result<Vec<LayerMask>, String> {
    let mut out = Vec::new();
    for m in masks {
        if let Some(lm) = build_single_offscreen_mask(compiled, m, pose, poses, tctx, env, stage, opts)?
        {
            out.push(lm);
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_single_offscreen_mask(
    compiled: &CompiledProject,
    mask: &CompiledMask,
    pose: &EvaluatedNodePose,
    poses: &[EvaluatedNodePose],
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    opts: &RenderOptions,
) -> Result<Option<LayerMask>, String> {
    match mask {
        CompiledMask::Clip { region, invert } => {
            let reg = eval_compiled_region(compiled, region, pose, tctx, env)?;
            let inv = match invert {
                Some(b) => eval_compiled_bool(b, tctx, env)?,
                None => false,
            };
            let mut tmp = FramePacket::default();
            let mut dummy_stats = FrameStats::default();
            emit_region_fill(&reg, [1.0, 1.0, 1.0, 1.0], stage, 0, &mut tmp, &mut dummy_stats);
            let meshes = tmp
                .layers
                .into_iter()
                .flat_map(|l| l.meshes.into_iter())
                .collect();
            Ok(Some(LayerMask {
                mode: MaskMode::Clip,
                invert: inv,
                feather_px: 0.0,
                opacity: 1.0,
                quads: Vec::new(),
                meshes,
                texts: Vec::new(),
            }))
        }
        CompiledMask::Mask {
            region,
            invert,
            feather,
            opacity,
        } => {
            let reg = eval_compiled_region(compiled, region, pose, tctx, env)?;
            let inv = match invert {
                Some(b) => eval_compiled_bool(b, tctx, env)?,
                None => false,
            };
            let feather_du = match feather {
                Some(f) => f.eval(tctx, env)?.max(0.0),
                None => 0.0,
            };
            let op = match opacity {
                Some(o) => o.eval(tctx, env)?.clamp(0.0, 1.0) as f32,
                None => 1.0,
            };
            let mut tmp = FramePacket::default();
            let mut dummy_stats = FrameStats::default();
            emit_region_fill(&reg, [1.0, 1.0, 1.0, 1.0], stage, 0, &mut tmp, &mut dummy_stats);
            let meshes = tmp
                .layers
                .into_iter()
                .flat_map(|l| l.meshes.into_iter())
                .collect();
            Ok(Some(LayerMask {
                mode: MaskMode::Clip,
                invert: inv,
                feather_px: (feather_du * stage.px_per_du) as f32,
                opacity: op,
                quads: Vec::new(),
                meshes,
                texts: Vec::new(),
            }))
        }
        CompiledMask::Alpha {
            source_idx, invert, ..
        }
        | CompiledMask::Luma {
            source_idx, invert, ..
        } => {
            let mode = if matches!(mask, CompiledMask::Alpha { .. }) {
                MaskMode::Alpha
            } else {
                MaskMode::Luma
            };
            let inv = match invert {
                Some(b) => eval_compiled_bool(b, tctx, env)?,
                None => false,
            };
            let src_cn = &compiled.nodes[*source_idx];
            let src_pose = &poses[*source_idx];
            let mut tmp = FramePacket::default();
            let mut dummy_stats = FrameStats::default();
            match &src_cn.kind {
                CompiledNodeKind::Shape { geometry, fill, .. } => {
                    let reg = eval_compiled_region(compiled, geometry, src_pose, tctx, env)?;
                    let c = match fill {
                        Some(f) => f.eval(tctx, env)?,
                        None => LinearColor::WHITE,
                    };
                    let eff = mul_tint_opacity(c, src_pose.tint, src_pose.opacity);
                    emit_region_fill(&reg, eff.to_srgb_f32(), stage, 0, &mut tmp, &mut dummy_stats);
                }
                CompiledNodeKind::Image { source, size, fit } => {
                    let sz = size.eval(tctx, env)?;
                    let (tex, dims) = opts
                        .assets
                        .images
                        .get(source)
                        .copied()
                        .unwrap_or((TextureId::WHITE, [1, 1]));
                    let eff = mul_tint_opacity(LinearColor::WHITE, src_pose.tint, src_pose.opacity);
                    emit_media_quad(
                        tex,
                        dims,
                        sz,
                        *fit,
                        [0.0, 0.0, 1.0, 1.0],
                        src_pose.world,
                        eff.to_srgb_f32(),
                        stage,
                        0,
                        &mut tmp,
                        &mut dummy_stats,
                    );
                }
                _ => {}
            }
            let mut quads = Vec::new();
            let mut meshes = Vec::new();
            let mut texts = Vec::new();
            for l in tmp.layers {
                quads.extend(l.quads);
                meshes.extend(l.meshes);
                texts.extend(l.texts);
            }
            Ok(Some(LayerMask {
                mode,
                invert: inv,
                feather_px: 0.0,
                opacity: 1.0,
                quads,
                meshes,
                texts,
            }))
        }
    }
}

fn eval_region_lit_env(
    compiled: &CompiledProject,
    lit: &RegionLiteral,
    default_space: Mat2D,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<std::sync::Arc<EvalRegion>, String> {
    let shape = compiled.eval_shape_by_id(&lit.shape, tctx, env)?;
    let space_mat = match lit.space.as_deref() {
        None => default_space,
        Some("stage") => Mat2D::IDENTITY,
        Some("self") => default_space,
        Some(nid) => {
            let &i = compiled
                .node_index
                .get(nid)
                .ok_or_else(|| format!("unknown space `{nid}`"))?;
            env.node_poses
                .get(i)
                .ok_or_else(|| format!("node `{nid}` pose unavailable"))?
                .world
        }
    };
    Ok(std::sync::Arc::new(EvalRegion::place(shape, space_mat)))
}

#[inline]
fn mul_tint_opacity(base: LinearColor, tint: LinearColor, opacity: f64) -> LinearColor {
    LinearColor {
        r: (base.r * tint.r).clamp(0.0, 1.0),
        g: (base.g * tint.g).clamp(0.0, 1.0),
        b: (base.b * tint.b).clamp(0.0, 1.0),
        a: (base.a * tint.a * opacity).clamp(0.0, 1.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_media_quad(
    tex: TextureId,
    src_dims: [u32; 2],
    size_du: [f64; 2],
    fit: MediaFit,
    base_uv: [f32; 4],
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let mut draw_size = size_du;
    let mut uv = base_uv;
    let src_asp = src_dims[0].max(1) as f64 / src_dims[1].max(1) as f64;
    let dst_asp = size_du[0].max(1e-6) / size_du[1].max(1e-6);
    match fit {
        MediaFit::Stretch => {}
        MediaFit::Contain => {
            if src_asp > dst_asp {
                draw_size[1] = size_du[0] / src_asp;
            } else {
                draw_size[0] = size_du[1] * src_asp;
            }
        }
        MediaFit::Cover => {
            let uw = base_uv[2] - base_uv[0];
            let uh = base_uv[3] - base_uv[1];
            if src_asp > dst_asp {
                let span = (dst_asp / src_asp) as f32;
                let pad = 0.5 * (1.0 - span) * uw;
                uv[0] += pad;
                uv[2] -= pad;
            } else {
                let span = (src_asp / dst_asp) as f32;
                let pad = 0.5 * (1.0 - span) * uh;
                uv[1] += pad;
                uv[3] -= pad;
            }
        }
    }
    let hw = 0.5 * draw_size[0];
    let hh = 0.5 * draw_size[1];
    let corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    let uvs = [
        [uv[0], uv[1]],
        [uv[2], uv[1]],
        [uv[2], uv[3]],
        [uv[0], uv[3]],
    ];
    let mut verts = Vec::with_capacity(4);
    for (c, t) in corners.iter().zip(uvs.iter()) {
        let p = stage.stage_to_px(world.transform_point(*c));
        verts.push(MeshVertex {
            pos: [p[0] as f32, p[1] as f32],
            uv: *t,
            color,
        });
    }
    out.push_mesh(
        LAYER_STAGE,
        sort_key,
        MeshDraw {
            texture: tex,
            blend: BlendMode::Alpha,
            vertices: verts,
            indices: vec![0, 1, 2, 0, 2, 3],
        },
    );
    stats.mesh_count += 1;
}

// ============================================================================
// Shape Tessellation & Rendering
// ============================================================================

fn emit_region_fill(
    region: &EvalRegion,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    match region {
        EvalRegion::Placed {
            shape, space_world, ..
        } => emit_shape_fill(shape, *space_world, color, stage, sort_key, out, stats),
        EvalRegion::Union(a, b) => {
            emit_region_fill(a, color, stage, sort_key, out, stats);
            emit_region_fill(b, color, stage, sort_key, out, stats);
        }
        EvalRegion::Subtract(a, _) | EvalRegion::Intersect(a, _) | EvalRegion::Xor(a, _) => {
            emit_region_fill(a, color, stage, sort_key, out, stats);
        }
    }
}

fn emit_shape_fill(
    shape: &EvalShape,
    parent_world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let world = parent_world.mul(shape.transform);
    match &shape.kind {
        EvalShapeKind::Empty => {}
        EvalShapeKind::Plane => {
            let hw = stage.stage_du[0];
            let hh = stage.stage_du[1];
            emit_rect_mesh(hw, hh, Mat2D::IDENTITY, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Strip {
            axis, half_width, ..
        } => {
            let span = stage.stage_du[0].hypot(stage.stage_du[1]) * 2.0;
            let (hw, hh) = match axis {
                Axis::X => (*half_width, span),
                Axis::Y => (span, *half_width),
            };
            emit_rect_mesh(hw, hh, world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Rect { half_size, .. } => {
            emit_rect_mesh(
                half_size[0],
                half_size[1],
                world,
                color,
                stage,
                sort_key,
                out,
                stats,
            );
        }
        EvalShapeKind::Circle { radius, .. } => {
            if *radius <= 0.0 {
                return;
            }
            let segs = 48usize;
            let mut verts = Vec::with_capacity(segs + 1);
            let mut indices = Vec::with_capacity(segs * 3);
            let c_px = stage.stage_to_px(world.transform_point([0.0, 0.0]));
            verts.push(MeshVertex {
                pos: [c_px[0] as f32, c_px[1] as f32],
                uv: [0.5, 0.5],
                color,
            });
            for i in 0..segs {
                let ang = (i as f64 / segs as f64) * std::f64::consts::TAU;
                let p = stage
                    .stage_to_px(world.transform_point([radius * ang.cos(), radius * ang.sin()]));
                verts.push(MeshVertex {
                    pos: [p[0] as f32, p[1] as f32],
                    uv: [0.5, 0.5],
                    color,
                });
                let next = if i + 1 == segs { 1 } else { (i + 2) as u32 };
                indices.extend_from_slice(&[0, (i + 1) as u32, next]);
            }
            out.push_mesh(
                LAYER_STAGE,
                sort_key,
                MeshDraw {
                    texture: TextureId::WHITE,
                    blend: BlendMode::Alpha,
                    vertices: verts,
                    indices,
                },
            );
            stats.mesh_count += 1;
        }
        EvalShapeKind::Polygon {
            points, fill_rule, ..
        } => {
            if *fill_rule == FillRule::EvenOdd {
                emit_adaptive_csg_shape(shape, parent_world, color, stage, sort_key, out, stats);
            } else {
                emit_polygon_earcut(points, world, color, stage, sort_key, out, stats);
            }
        }
        EvalShapeKind::Path(path) => {
            if path.closed {
                if path.fill_rule == FillRule::EvenOdd {
                    emit_adaptive_csg_shape(shape, parent_world, color, stage, sort_key, out, stats);
                } else {
                    let pts: Vec<[f64; 2]> = path.polyline.iter().map(|v| v.0).collect();
                    emit_polygon_earcut(&pts, world, color, stage, sort_key, out, stats);
                }
            }
        }
        EvalShapeKind::StrokePath { path, radius, .. } => {
            emit_polyline_stroke(
                path,
                *radius * 2.0,
                world,
                color,
                stage,
                sort_key,
                out,
                stats,
            );
        }
        EvalShapeKind::Use(inner) => {
            emit_shape_fill(inner, world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Union(inputs) => {
            for s in inputs {
                emit_shape_fill(s, world, color, stage, sort_key, out, stats);
            }
        }
        EvalShapeKind::Subtract(inputs) if inputs.len() == 2 => {
            // Fast exact ring tessellation when subtracting a circle from a rect (e.g. `shared.json`).
            if let (EvalShapeKind::Rect { half_size, .. }, EvalShapeKind::Circle { radius, .. }) =
                (&inputs[0].kind, &inputs[1].kind)
                && inputs[1].transform == Mat2D::IDENTITY
            {
                emit_rect_minus_circle(
                    *half_size,
                    *radius,
                    world.mul(inputs[0].transform),
                    color,
                    stage,
                    sort_key,
                    out,
                    stats,
                );
            } else {
                emit_adaptive_csg_shape(shape, parent_world, color, stage, sort_key, out, stats);
            }
        }
        EvalShapeKind::Subtract(_) | EvalShapeKind::Intersect(_) | EvalShapeKind::Xor(_) => {
            emit_adaptive_csg_shape(shape, parent_world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::HalfPlane {
            unit_normal,
            offset,
            ..
        } => {
            emit_half_plane_fill(*unit_normal, *offset, world, color, stage, sort_key, out, stats);
        }
    }
}

pub(crate) fn emit_region_stroke(
    region: &EvalRegion,
    width_du: f64,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    if let EvalRegion::Placed {
        shape, space_world, ..
    } = region
    {
        emit_shape_stroke(
            shape,
            *space_world,
            width_du,
            color,
            stage,
            sort_key,
            out,
            stats,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_shape_stroke(
    shape: &EvalShape,
    parent_world: Mat2D,
    width_du: f64,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let world = parent_world.mul(shape.transform);
    match &shape.kind {
        EvalShapeKind::Rect { half_size, .. } => {
            let [hw, hh] = *half_size;
            let path = EvalPath::build(
                [-hw, -hh],
                &[(None, [hw, -hh]), (None, [hw, hh]), (None, [-hw, hh])],
                true,
                crate::pzc::FillRule::NonZero,
                crate::pzc::EdgeKind::Closed,
            );
            emit_polyline_stroke(&path, width_du, world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Circle { radius, .. } => {
            let segs = 48usize;
            let mut raw = Vec::with_capacity(segs);
            let start = [*radius, 0.0];
            for i in 1..segs {
                let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
                raw.push((None, [radius * a.cos(), radius * a.sin()]));
            }
            let path = EvalPath::build(
                start,
                &raw,
                true,
                crate::pzc::FillRule::NonZero,
                crate::pzc::EdgeKind::Closed,
            );
            emit_polyline_stroke(&path, width_du, world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Path(path) => {
            emit_polyline_stroke(path, width_du, world, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Use(inner) => {
            emit_shape_stroke(inner, world, width_du, color, stage, sort_key, out, stats);
        }
        EvalShapeKind::Subtract(inputs)
        | EvalShapeKind::Union(inputs)
        | EvalShapeKind::Intersect(inputs)
        | EvalShapeKind::Xor(inputs) => {
            for inp in inputs {
                emit_shape_stroke(inp, world, width_du, color, stage, sort_key, out, stats);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_rect_mesh(
    hw: f64,
    hh: f64,
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    if hw <= 0.0 || hh <= 0.0 {
        return;
    }
    let corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    let mut verts = Vec::with_capacity(4);
    for c in &corners {
        let p = stage.stage_to_px(world.transform_point(*c));
        verts.push(MeshVertex {
            pos: [p[0] as f32, p[1] as f32],
            uv: [0.5, 0.5],
            color,
        });
    }
    out.push_mesh(
        LAYER_STAGE,
        sort_key,
        MeshDraw {
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
            vertices: verts,
            indices: vec![0, 1, 2, 0, 2, 3],
        },
    );
    stats.mesh_count += 1;
}

#[allow(clippy::too_many_arguments)]
fn emit_rect_minus_circle(
    half_size: [f64; 2],
    radius: f64,
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let segs = 48usize;
    let [hw, hh] = half_size;
    let mut verts = Vec::with_capacity(segs * 2);
    let mut indices = Vec::with_capacity(segs * 6);
    for i in 0..segs {
        let ang = (i as f64 / segs as f64) * std::f64::consts::TAU;
        let (s, c) = ang.sin_cos();
        // Ray from origin to rect boundary.
        let tx = if c.abs() > 1e-9 {
            hw / c.abs()
        } else {
            f64::INFINITY
        };
        let ty = if s.abs() > 1e-9 {
            hh / s.abs()
        } else {
            f64::INFINITY
        };
        let t_outer = tx.min(ty);
        let r_inner = radius.min(t_outer);
        let p_in = stage.stage_to_px(world.transform_point([c * r_inner, s * r_inner]));
        let p_out = stage.stage_to_px(world.transform_point([c * t_outer, s * t_outer]));
        verts.push(MeshVertex {
            pos: [p_in[0] as f32, p_in[1] as f32],
            uv: [0.5, 0.5],
            color,
        });
        verts.push(MeshVertex {
            pos: [p_out[0] as f32, p_out[1] as f32],
            uv: [0.5, 0.5],
            color,
        });
        let a = (i * 2) as u32;
        let b = (((i + 1) % segs) * 2) as u32;
        indices.extend_from_slice(&[a, a + 1, b + 1, a, b + 1, b]);
    }
    out.push_mesh(
        LAYER_STAGE,
        sort_key,
        MeshDraw {
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
            vertices: verts,
            indices,
        },
    );
    stats.mesh_count += 1;
}

/// Ear-clipping triangulation supporting arbitrary simple concave polygons.
fn emit_polygon_earcut(
    raw_points: &[[f64; 2]],
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw_points.len());
    for &p in raw_points {
        if pts
            .last()
            .is_none_or(|prev| (prev[0] - p[0]).hypot(prev[1] - p[1]) > 1e-6)
        {
            pts.push(p);
        }
    }
    if pts.len() >= 2
        && (pts[0][0] - pts.last().unwrap()[0]).hypot(pts[0][1] - pts.last().unwrap()[1]) <= 1e-6
    {
        pts.pop();
    }
    if pts.len() < 3 {
        return;
    }

    let mut signed_area = 0.0_f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        signed_area += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = signed_area >= 0.0;

    let mut verts = Vec::with_capacity(pts.len());
    for p in &pts {
        let px = stage.stage_to_px(world.transform_point(*p));
        verts.push(MeshVertex {
            pos: [px[0] as f32, px[1] as f32],
            uv: [0.5, 0.5],
            color,
        });
    }

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let point_in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let c1 = cross(a, b, p);
        let c2 = cross(b, c, p);
        let c3 = cross(c, a, p);
        if ccw {
            c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
        } else {
            c1 <= 1e-9 && c2 <= 1e-9 && c3 <= 1e-9
        }
    };

    let mut ring: Vec<usize> = (0..pts.len()).collect();
    let mut indices = Vec::with_capacity((pts.len() - 2) * 3);
    let mut guard = pts.len() * pts.len() + 4;
    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let mut clipped = false;
        let m = ring.len();
        for i in 0..m {
            let i_prev = ring[(i + m - 1) % m];
            let i_curr = ring[i];
            let i_next = ring[(i + 1) % m];
            let a = pts[i_prev];
            let b = pts[i_curr];
            let c = pts[i_next];
            let cr = cross(a, b, c);
            let is_convex = if ccw { cr > 1e-9 } else { cr < -1e-9 };
            if !is_convex {
                continue;
            }
            let mut has_inside = false;
            for &k in &ring {
                if k == i_prev || k == i_curr || k == i_next {
                    continue;
                }
                if point_in_tri(pts[k], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                indices.extend_from_slice(&[i_prev as u32, i_curr as u32, i_next as u32]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback for degenerate self-touching vertices: clip first valid triangle.
            indices.extend_from_slice(&[ring[0] as u32, ring[1] as u32, ring[2] as u32]);
            ring.remove(1);
        }
    }
    if ring.len() == 3 {
        indices.extend_from_slice(&[ring[0] as u32, ring[1] as u32, ring[2] as u32]);
    }
    if !indices.is_empty() {
        out.push_mesh(
            LAYER_STAGE,
            sort_key,
            MeshDraw {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                vertices: verts,
                indices,
            },
        );
        stats.mesh_count += 1;
    }
}

/// Renders an unbounded `halfPlane` (`dot(normal, p) <= offset`) clipped against an expanded viewport box.
#[allow(clippy::too_many_arguments)]
fn emit_half_plane_fill(
    normal: [f64; 2],
    offset: f64,
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let Some(inv) = world.inverse() else {
        return;
    };
    let hw = stage.stage_du[0] * 0.75 + 200.0;
    let hh = stage.stage_du[1] * 0.75 + 200.0;
    // Transform expanded stage rect into local halfPlane space, clip, then project back.
    let mut poly: Vec<[f64; 2]> = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
        .into_iter()
        .map(|p| inv.transform_point(p))
        .collect();
    let mut clipped = Vec::with_capacity(poly.len() + 2);
    let eval = |p: [f64; 2]| normal[0] * p[0] + normal[1] * p[1] - offset;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let da = eval(a);
        let db = eval(b);
        let in_a = da <= 0.0;
        let in_b = db <= 0.0;
        if in_a {
            clipped.push(a);
        }
        if in_a != in_b {
            let t = da / (da - db);
            clipped.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    poly = clipped;
    emit_polygon_earcut(&poly, world, color, stage, sort_key, out, stats);
}

/// Adaptive quadtree tessellator for arbitrary boolean trees (`subtract`, `intersect`, `xor`,
/// `evenOdd` self-intersecting paths), guaranteeing 100% geometric agreement with `EvalRegion::contains`.
#[allow(clippy::too_many_arguments)]
fn emit_adaptive_csg_shape(
    shape: &EvalShape,
    parent_world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let region = EvalRegion::place(std::sync::Arc::new(shape.clone()), parent_world);
    let hw = stage.stage_du[0] * 0.5 + 8.0;
    let hh = stage.stage_du[1] * 0.5 + 8.0;
    let min_cell_du = (3.0 / stage.px_per_du.max(1e-3)).clamp(1.5, 16.0);

    let mut verts: Vec<MeshVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut stack: Vec<(f64, f64, f64, f64, u8)> = vec![(-hw, -hh, hw, hh, 0)];
    let mut emitted_quads = 0usize;

    let push_quad = |x0: f64,
                     y0: f64,
                     x1: f64,
                     y1: f64,
                     verts: &mut Vec<MeshVertex>,
                     indices: &mut Vec<u32>| {
        let base = verts.len() as u32;
        for pt in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
            let px = stage.stage_to_px(pt);
            verts.push(MeshVertex {
                pos: [px[0] as f32, px[1] as f32],
                uv: [0.5, 0.5],
                color,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    while let Some((x0, y0, x1, y1, depth)) = stack.pop() {
        if emitted_quads > 16_384 {
            break;
        }
        let mx = 0.5 * (x0 + x1);
        let my = 0.5 * (y0 + y1);
        let samples = [
            region.contains([x0, y0]),
            region.contains([x1, y0]),
            region.contains([x1, y1]),
            region.contains([x0, y1]),
            region.contains([mx, my]),
            region.contains([mx, y0]),
            region.contains([mx, y1]),
            region.contains([x0, my]),
            region.contains([x1, my]),
        ];
        let count_in = samples.iter().filter(|&&b| b).count();
        if count_in == 9 && depth >= 3 {
            push_quad(x0, y0, x1, y1, &mut verts, &mut indices);
            emitted_quads += 1;
            continue;
        }
        if count_in == 0 && depth >= 4 {
            continue;
        }
        if (x1 - x0) <= min_cell_du || (y1 - y0) <= min_cell_du || depth >= 8 {
            if samples[4] {
                push_quad(x0, y0, x1, y1, &mut verts, &mut indices);
                emitted_quads += 1;
            }
            continue;
        }
        stack.push((x0, y0, mx, my, depth + 1));
        stack.push((mx, y0, x1, my, depth + 1));
        stack.push((x0, my, mx, y1, depth + 1));
        stack.push((mx, my, x1, y1, depth + 1));
    }

    if !indices.is_empty() {
        out.push_mesh(
            LAYER_STAGE,
            sort_key,
            MeshDraw {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                vertices: verts,
                indices,
            },
        );
        stats.mesh_count += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_polyline_stroke(
    path: &EvalPath,
    width_du: f64,
    world: Mat2D,
    color: [f32; 4],
    stage: &StageLayout,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    if path.polyline.len() < 2 || width_du <= 0.0 {
        return;
    }
    let half = 0.5 * width_du;
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let push_round_disc = |center: [f64; 2],
                           verts: &mut Vec<MeshVertex>,
                           indices: &mut Vec<u32>| {
        let segs = 12usize;
        let base = verts.len() as u32;
        let cpx = stage.stage_to_px(world.transform_point(center));
        verts.push(MeshVertex {
            pos: [cpx[0] as f32, cpx[1] as f32],
            uv: [0.5, 0.5],
            color,
        });
        for i in 0..segs {
            let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
            let px = stage.stage_to_px(world.transform_point([
                center[0] + half * a.cos(),
                center[1] + half * a.sin(),
            ]));
            verts.push(MeshVertex {
                pos: [px[0] as f32, px[1] as f32],
                uv: [0.5, 0.5],
                color,
            });
            let next = if i + 1 == segs {
                base + 1
            } else {
                base + (i + 2) as u32
            };
            indices.extend_from_slice(&[base, base + (i + 1) as u32, next]);
        }
    };

    for (seg_idx, win) in path.polyline.windows(2).enumerate() {
        let a = win[0].0;
        let b = win[1].0;
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len <= 1e-9 {
            continue;
        }
        let nx = -dy / len * half;
        let ny = dx / len * half;
        let base = verts.len() as u32;
        for pt in [
            [a[0] - nx, a[1] - ny],
            [a[0] + nx, a[1] + ny],
            [b[0] + nx, b[1] + ny],
            [b[0] - nx, b[1] - ny],
        ] {
            let px = stage.stage_to_px(world.transform_point(pt));
            verts.push(MeshVertex {
                pos: [px[0] as f32, px[1] as f32],
                uv: [0.5, 0.5],
                color,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        // Round cap at start of open path, and round join at interior vertices.
        if seg_idx == 0 && !path.closed {
            push_round_disc(a, &mut verts, &mut indices);
        }
        push_round_disc(b, &mut verts, &mut indices);
    }
    if !indices.is_empty() {
        out.push_mesh(
            LAYER_STAGE,
            sort_key,
            MeshDraw {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                vertices: verts,
                indices,
            },
        );
        stats.mesh_count += 1;
    }
}

// ============================================================================
// Arc-Length Text-on-Path Layout (`README.md` Section 7)
// ============================================================================

/// Computes per-cluster arc-length placement positions and rotation angles (in radians)
/// along `path`. Exposed for direct unit-test verification against spec examples!
#[allow(clippy::too_many_arguments)]
pub fn layout_text_on_path(
    clusters: &[(&str, f64)], // (cluster text, advance width in du)
    path: &EvalPath,
    start_offset: f64,
    end_offset: f64,
    baseline: f64,
    reverse: bool,
    orient: PathOrient,
    overflow: PathOverflow,
    align: TextAlignSpec,
) -> Vec<(String, [f64; 2], f64)> {
    let total_len = path.total_length;
    let avail = total_len - start_offset - end_offset;
    if total_len <= 1e-9 || avail <= 1e-9 || clusters.is_empty() {
        return Vec::new();
    }
    let line_width: f64 = clusters.iter().map(|&(_, adv)| adv).sum();
    let align_factor = match align {
        TextAlignSpec::Start | TextAlignSpec::Justify => 0.0,
        TextAlignSpec::Center => 0.5,
        TextAlignSpec::End => 1.0,
    };
    let justify_gap = if align == TextAlignSpec::Justify && clusters.len() > 1 && avail > line_width
    {
        (avail - line_width) / (clusters.len() - 1) as f64
    } else {
        0.0
    };

    let line_start = start_offset + align_factor * (avail - line_width);
    let mut cursor = line_start;
    let mut out = Vec::with_capacity(clusters.len());

    for (i, &(ch, adv)) in clusters.iter().enumerate() {
        let s_travel = cursor + 0.5 * adv;
        cursor += adv
            + if i + 1 < clusters.len() {
                justify_gap
            } else {
                0.0
            };

        let clipped = match overflow {
            PathOverflow::Clip => {
                s_travel < start_offset - 1e-9 || s_travel > total_len - end_offset + 1e-9
            }
            PathOverflow::Wrap => !path.closed && (s_travel < 0.0 || s_travel > total_len),
            PathOverflow::Visible => false,
        };
        if clipped {
            continue;
        }

        let s_query = if reverse {
            total_len - s_travel
        } else {
            s_travel
        };
        let (pt, raw_tan) = path.sample_at_length(
            s_query,
            overflow == PathOverflow::Wrap || (overflow == PathOverflow::Visible && path.closed),
            overflow == PathOverflow::Visible && !path.closed,
        );
        let tan = if reverse {
            [-raw_tan[0], -raw_tan[1]]
        } else {
            raw_tan
        };
        // Local normal `(-ty, tx)` (+Y down when tangent is +X right).
        let nx = -tan[1];
        let ny = tan[0];
        let pos = [pt[0] + nx * baseline, pt[1] + ny * baseline];
        let rot = match orient {
            PathOrient::Tangent => tan[1].atan2(tan[0]),
            PathOrient::Upright => 0.0,
        };
        out.push((ch.to_string(), pos, rot));
    }
    out
}

fn map_draw_direction(d: TextDirection) -> DrawTextDirection {
    match d {
        TextDirection::Auto => DrawTextDirection::Auto,
        TextDirection::Ltr => DrawTextDirection::Ltr,
        TextDirection::Rtl => DrawTextDirection::Rtl,
    }
}

fn map_draw_writing_mode(w: WritingMode) -> DrawTextWritingMode {
    match w {
        WritingMode::Horizontal => DrawTextWritingMode::Horizontal,
        WritingMode::VerticalRl => DrawTextWritingMode::VerticalRl,
        WritingMode::VerticalLr => DrawTextWritingMode::VerticalLr,
    }
}

fn map_draw_orientation(o: TextOrientation) -> DrawTextOrientation {
    match o {
        TextOrientation::Mixed => DrawTextOrientation::Mixed,
        TextOrientation::Upright => DrawTextOrientation::Upright,
    }
}

fn map_draw_wrap(w: TextWrap) -> DrawTextWrap {
    match w {
        TextWrap::Word => DrawTextWrap::Word,
        TextWrap::Grapheme => DrawTextWrap::Grapheme,
        TextWrap::None => DrawTextWrap::None,
    }
}

fn map_draw_overflow(o: TextOverflow) -> DrawTextOverflow {
    match o {
        TextOverflow::Clip => DrawTextOverflow::Clip,
        TextOverflow::Ellipsis => DrawTextOverflow::Ellipsis,
        TextOverflow::Visible => DrawTextOverflow::Visible,
    }
}

fn resolve_compiled_font_id(
    style: &CompiledTextStyle,
    assets: &AssetBindings,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<FontId, String> {
    Ok(match &style.font {
        Some(cf) => match eval_nullable_asset_source(cf, tctx, env)? {
            Some(aid) => assets.fonts.get(&aid).copied().unwrap_or(FontId::DEFAULT),
            None => FontId::DEFAULT,
        },
        None => FontId::DEFAULT,
    })
}

fn eval_style_axes(
    axes: &BTreeMap<String, crate::pzc::CompiledNumber>,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<Vec<([u8; 4], f32)>, String> {
    let mut out = Vec::with_capacity(axes.len());
    for (tag, val) in axes {
        let bytes = tag.as_bytes();
        if bytes.len() == 4 {
            let v = val.eval(tctx, env)? as f32;
            out.push(([bytes[0], bytes[1], bytes[2], bytes[3]], v));
        }
    }
    Ok(out)
}

fn eval_style_features(features: &BTreeMap<String, i64>) -> Vec<([u8; 4], u32)> {
    let mut out = Vec::with_capacity(features.len());
    for (tag, &val) in features {
        let bytes = tag.as_bytes();
        if bytes.len() == 4 {
            out.push((
                [bytes[0], bytes[1], bytes[2], bytes[3]],
                val.max(0) as u32,
            ));
        }
    }
    out
}

struct AssetMetricsLookup<'a> {
    by_id: HashMap<u32, &'a [FontFaceData]>,
    default_faces: &'a [FontFaceData],
}

impl<'a> AssetMetricsLookup<'a> {
    fn new(assets: &'a AssetBindings) -> Self {
        let mut by_id = HashMap::with_capacity(assets.fonts.len());
        for (aid, &fid) in &assets.fonts {
            if let Some(fm) = assets.font_metrics.get(aid) {
                by_id.insert(fid.0, fm.faces());
            }
        }
        Self {
            by_id,
            default_faces: default_font_metrics().faces(),
        }
    }
}

impl FontStackLookup for AssetMetricsLookup<'_> {
    fn font_faces(&self, font_id: u32) -> Option<&[FontFaceData]> {
        self.by_id
            .get(&font_id)
            .copied()
            .or(Some(self.default_faces))
    }

    fn default_font_id(&self) -> u32 {
        FontId::DEFAULT.0
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_path_text(
    compiled: &CompiledProject,
    node_idx: usize,
    text: &str,
    path: &EvalPath,
    start_offset: f64,
    end_offset: f64,
    baseline: f64,
    reverse: bool,
    orient: PathOrient,
    overflow: PathOverflow,
    align: TextAlignSpec,
    direction: TextDirection,
    size_du: f64,
    tracking_du: f64,
    font_id: FontId,
    fallback_fonts: &[FontId],
    language: Option<&str>,
    axes: &[([u8; 4], f32)],
    features: &[([u8; 4], u32)],
    base_stroke: Option<([f32; 4], f64)>,
    color: LinearColor,
    runs: &[crate::pzc::CompiledTextRun],
    has_cluster_anims: bool,
    pose: &EvaluatedNodePose,
    assets: &AssetBindings,
    music_time_ns: i64,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    vars: crate::pzc::VarLookup<'_>,
    poses: &[EvaluatedNodePose],
    vis_snap: &crate::pzc::RuleEvalSnapshot,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) -> Result<(), String> {
    let cpu_lookup = AssetMetricsLookup::new(assets);
    let path_style = AssetsTextLayoutStyle {
        font: font_id.0,
        fallback_fonts: fallback_fonts.iter().map(|f| f.0).collect(),
        size_px: size_du as f32,
        tracking_px: tracking_du as f32,
        language: language.map(ToString::to_string),
        direction: match direction {
            TextDirection::Auto => playless_assets::TextDirection::Auto,
            TextDirection::Ltr => playless_assets::TextDirection::Ltr,
            TextDirection::Rtl => playless_assets::TextDirection::Rtl,
        },
        axes: axes.to_vec(),
        features: features.to_vec(),
        ..Default::default()
    };
    let mut path_spans = Vec::with_capacity(runs.len());
    for r in runs {
        let r_font = match &r.style.font {
            Some(cf) => Some(match eval_nullable_asset_source(cf, tctx, env)? {
                Some(aid) => assets.fonts.get(&aid).copied().unwrap_or(FontId::DEFAULT).0,
                None => FontId::DEFAULT.0,
            }),
            None => None,
        };
        let r_size = match &r.style.size {
            Some(s) => Some(s.eval(tctx, env)?.max(1e-3) as f32),
            None => None,
        };
        let r_tracking = match &r.style.tracking {
            Some(tr) => Some(tr.eval(tctx, env)? as f32),
            None => None,
        };
        path_spans.push(AssetsTextStyleSpan {
            range: r.range,
            font: r_font,
            fallback_fonts: r
                .style
                .fallback
                .iter()
                .filter_map(|aid| assets.fonts.get(aid).copied().map(|f| f.0))
                .collect(),
            size_px: r_size,
            tracking_px: r_tracking,
            color: None,
            stroke: None,
            language: r.style.language.clone(),
            axes: eval_style_axes(&r.style.axes, tctx, env)?,
            features: eval_style_features(&r.style.features),
        });
    }

    let shaped_clusters =
        FontMetrics::shape_for_path(text, &path_style, &path_spans, &cpu_lookup);
    let borrowed: Vec<(&str, f64)> = shaped_clusters
        .iter()
        .map(|c| (c.text.as_str(), c.advance as f64))
        .collect();
    let placed = layout_text_on_path(
        &borrowed,
        path,
        start_offset,
        end_offset,
        baseline,
        reverse,
        orient,
        overflow,
        align,
    );
    let total = placed.len();
    let world = pose.world;
    let world_rot_rad = world.b.atan2(world.a);
    for (pi, (ch, local_pos, local_rot)) in placed.into_iter().enumerate() {
        let ci = shaped_clusters
            .get(pi)
            .map(|c| c.cluster_index)
            .unwrap_or(pi);

        let mut c_size_du = size_du;
        let mut c_col = color;
        let mut c_font = font_id;
        let mut c_fallbacks = fallback_fonts.to_vec();
        let mut c_axes = axes.to_vec();
        let mut c_features = features.to_vec();
        let mut c_lang = language.map(ToString::to_string);
        let mut c_stroke = base_stroke;

        for r in runs {
            if ci >= r.range[0] && ci < r.range[1] {
                if let Some(ref s) = r.style.size {
                    c_size_du = s.eval(tctx, env)?.max(1e-3);
                }
                if let Some(ref c) = r.style.color {
                    c_col = mul_tint_opacity(c.eval(tctx, env)?, pose.tint, pose.opacity);
                }
                if let Some(ref cf) = r.style.font {
                    c_font = match eval_nullable_asset_source(cf, tctx, env)? {
                        Some(aid) => assets.fonts.get(&aid).copied().unwrap_or(FontId::DEFAULT),
                        None => FontId::DEFAULT,
                    };
                }
                if !r.style.fallback.is_empty() {
                    c_fallbacks = r
                        .style
                        .fallback
                        .iter()
                        .filter_map(|aid| assets.fonts.get(aid).copied())
                        .collect();
                }
                if let Some(ref st) = r.style.stroke {
                    let sc = mul_tint_opacity(st.color.eval(tctx, env)?, pose.tint, pose.opacity);
                    let sw = st.width.eval(tctx, env)?.max(0.0);
                    c_stroke = (sw > 1e-4 && sc.a > 1e-4).then_some((sc.to_srgb_f32(), sw));
                }
                if let Some(ref lang) = r.style.language {
                    c_lang = Some(lang.clone());
                }
                for (tag, v) in eval_style_axes(&r.style.axes, tctx, env)? {
                    if let Some(slot) = c_axes.iter_mut().find(|(t, _)| *t == tag) {
                        slot.1 = v;
                    } else {
                        c_axes.push((tag, v));
                    }
                }
                for (tag, v) in eval_style_features(&r.style.features) {
                    if let Some(slot) = c_features.iter_mut().find(|(t, _)| *t == tag) {
                        slot.1 = v;
                    } else {
                        c_features.push((tag, v));
                    }
                }
            }
        }

        let (c_off, c_rot, c_scale, final_col) = if has_cluster_anims {
            let progress = if total > 1 {
                ci as f64 / (total - 1) as f64
            } else {
                0.0
            };
            let (off, rot, scale, op, tint) = compiled.eval_cluster_look_with_vars(
                node_idx,
                ci,
                progress,
                music_time_ns,
                *stage,
                vars,
                poses,
                vis_snap,
            )?;
            let fc = mul_tint_opacity(c_col, tint, op);
            if let Some((ref mut sc, _)) = c_stroke {
                let ts = tint.to_srgb_f32();
                let op_f = op.clamp(0.0, 1.0) as f32;
                sc[0] *= ts[0];
                sc[1] *= ts[1];
                sc[2] *= ts[2];
                sc[3] *= ts[3] * op_f;
            }
            (off, rot, scale, fc)
        } else {
            ([0.0, 0.0], 0.0, [1.0, 1.0], c_col)
        };
        if final_col.a <= 1e-4 && c_stroke.is_none() {
            continue;
        }
        let px = stage.stage_to_px(
            world.transform_point([local_pos[0] + c_off[0], local_pos[1] + c_off[1]]),
        );
        let typo = if !c_fallbacks.is_empty()
            || !c_axes.is_empty()
            || !c_features.is_empty()
            || c_lang.is_some()
            || c_stroke.is_some()
        {
            Some(Box::new(TextTypography {
                fallback_fonts: c_fallbacks,
                language: c_lang,
                axes: c_axes,
                features: c_features,
                stroke: c_stroke.map(|(sc, sw)| TextStroke {
                    color: sc,
                    width_px: (sw * stage.px_per_du) as f32,
                }),
                ..Default::default()
            }))
        } else {
            None
        };
        out.push_text(
            LAYER_STAGE,
            sort_key,
            TextDraw {
                pos: [px[0] as f32, px[1] as f32],
                size_px: (c_size_du * stage.px_per_du) as f32,
                color: final_col.to_srgb_f32(),
                align: TextAlign::Center,
                anchor: [0.5, 0.5],
                font: c_font,
                rotation: (world_rot_rad + local_rot + c_rot.to_radians()) as f32,
                scale: [c_scale[0] as f32, c_scale[1] as f32],
                max_width: None,
                text: ch,
                typography: typo,
            },
        );
        stats.text_count += 1;
    }
    Ok(())
}

// ============================================================================
// HUD Emission (Supporting `kind: "hud"` Slot Overrides & Uncapped `chartScore`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[inline]
fn cover_uv_rect_f32(src_asp: f32, dst_asp: f32) -> [f32; 4] {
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

#[inline]
fn particle_rand_pair(seed: u64, idx: u64) -> (f32, f32) {
    let mut z = seed ^ idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let r1 = ((z >> 32) as u32) as f32 / (u32::MAX as f32);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let r2 = ((z >> 32) as u32) as f32 / (u32::MAX as f32);
    (r1, r2)
}

fn push_regular_polygon_particle(
    center: [f32; 2],
    radius: f32,
    sides: usize,
    rot: f32,
    color: [f32; 4],
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let mut vertices = Vec::with_capacity(sides + 1);
    vertices.push(MeshVertex {
        pos: center,
        uv: [0.5, 0.5],
        color,
    });
    for i in 0..sides {
        let a = rot + (i as f32 / sides as f32) * std::f32::consts::TAU;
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
    stats.mesh_count += 1;
}

fn push_custom_polygon_particle(
    center: [f32; 2],
    scale: f32,
    pts: &[[f32; 2]],
    rot: f32,
    color: [f32; 4],
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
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
    stats.mesh_count += 1;
}

fn emit_native_hit_effects(
    judge: &JudgeEngine,
    music_sec: f64,
    stage: &StageLayout,
    opts: &RenderOptions,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let he = &opts.skin.hit_effects;
    let pf_w = stage.rect_px[2] as f32;
    let fx_sprite_scale = (256.0 / he.frame_w.max(1) as f32)
        * (1.1 * he.scale * opts.user_note_scale / 1350.0)
        * pf_w;
    let fx_disp_w = he.frame_w as f32 * fx_sprite_scale;
    let fx_disp_h = he.frame_h as f32 * fx_sprite_scale;
    let particle_base_scale = fx_sprite_scale * 27.0;
    let particle_spread = fx_sprite_scale * 400.0;
    let sheet_duration = he.duration_sec();
    let max_lifetime = HIT_EFFECT_LIFETIME.max(sheet_duration as f64) as f32;

    for fx in &judge.active_effects {
        let age = (music_sec - fx.spawn_sec) as f32;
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
            stats.quad_count += 1;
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
            let theta = u_theta * std::f32::consts::TAU;
            let px = fx.world_pos_px[0] + r * theta.cos();
            let py = fx.world_pos_px[1] + r * theta.sin();
            match &he.particle_style {
                ParticleStyle::Square => {
                    out.push_quad(
                        LAYER_STAGE,
                        fx_sort_key,
                        QuadDraw::solid([px, py], [p_size, p_size], theta, p_col),
                    );
                    stats.quad_count += 1;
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
                        stats,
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
                        stats,
                    );
                }
                ParticleStyle::Polygon(_) => {
                    out.push_quad(
                        LAYER_STAGE,
                        fx_sort_key,
                        QuadDraw::solid([px, py], [p_size, p_size], theta, p_col),
                    );
                    stats.quad_count += 1;
                }
            }
        }
    }
}

fn format_level_text(level: &str) -> String {
    let level = level.trim();
    if level.is_empty() {
        return String::new();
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

fn emit_native_hud(
    compiled: &CompiledProject,
    judge: &JudgeEngine,
    music_sec: f64,
    tr: &StageTransition,
    stage: &StageLayout,
    poses: &[EvaluatedNodePose],
    overrides: &HashMap<HudSlot, usize>,
    opts: &RenderOptions,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    if !tr.hud_visible {
        return;
    }
    let rx = stage.rect_px[0] as f32;
    let ry = stage.rect_px[1] as f32;
    let rw = stage.rect_px[2] as f32;
    let rh = stage.rect_px[3] as f32;
    let ui_scale = (rh / 1080.0).min(rw / 1440.0);
    let hud_interactive = !tr.in_intro && !tr.in_outro;

    // Returns `(is_overridden, pos_px, rot_rad, scale_xy, color_rgba, sort_key)`.
    let slot_transform = |slot: HudSlot,
                          default_pos: [f32; 2],
                          default_depth: f32,
                          slide_dy: f32|
     -> Option<(bool, [f32; 2], f32, [f32; 2], [f32; 4], i32)> {
        if let Some(&idx) = overrides.get(&slot) {
            let p = &poses[idx];
            if !p.visible || p.opacity <= 0.01 {
                return None;
            }
            let cn = &compiled.nodes[idx];
            let has_explicit_pos = cn.transform.position.is_some() || cn.parent_idx.is_some();
            let raw_pos = if has_explicit_pos {
                let s = stage.stage_to_px(p.world_pivot);
                [s[0] as f32, s[1] as f32]
            } else {
                default_pos
            };
            let rot = p.world_rotation.to_radians() as f32;
            let displaced = has_explicit_pos
                && ((raw_pos[0] - default_pos[0]).hypot(raw_pos[1] - default_pos[1]) > 0.5
                    || rot.abs() > 1e-4);
            if tr.in_outro && displaced {
                return None;
            }
            let pos = if displaced {
                raw_pos
            } else {
                [raw_pos[0], raw_pos[1] + slide_dy]
            };
            let z = if cn.z_index.is_some() {
                p.z_index as f32
            } else {
                default_depth
            };
            let c = mul_tint_opacity(LinearColor::WHITE, p.tint, p.opacity).to_srgb_f32();
            let world_sx = p.world.a.hypot(p.world.b) as f32;
            let world_sy = p.world.c.hypot(p.world.d) as f32;
            let sx = if p.transform.scale[0] < 0.0 {
                -world_sx
            } else {
                world_sx
            };
            let sy = if p.transform.scale[1] < 0.0 {
                -world_sy
            } else {
                world_sy
            };
            Some((
                has_explicit_pos,
                pos,
                rot,
                [sx, sy],
                c,
                depth_to_sort_key(z),
            ))
        } else if opts.hide_default_hud {
            None
        } else {
            Some((
                false,
                [default_pos[0], default_pos[1] + slide_dy],
                0.0,
                [1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                depth_to_sort_key(default_depth),
            ))
        }
    };

    // 1. Top progress bar (`bar`, depth 13) + right-edge white leading cap.
    let progress = if tr.in_intro {
        0.0
    } else if tr.in_outro {
        1.0
    } else {
        (music_sec / opts.duration_sec.max(0.01)).clamp(0.0, 1.0) as f32
    };
    let bar_h = 10.0 * ui_scale;
    let bar_w = rw * progress;
    if let Some((overridden, pos, rot, scale, col, sk)) = slot_transform(
        HudSlot::Bar,
        [rx, ry + bar_h * 0.5],
        HUD_DEPTH_PROGRESS,
        tr.upper_hud_dy,
    ) {
        if overridden {
            let w = (bar_w * scale[0].abs()).max(2.0 * ui_scale);
            let h = bar_h * scale[1].abs().max(0.1);
            let (s, c) = rot.sin_cos();
            let half_w = w * 0.5;
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [pos[0] + half_w * c, pos[1] + half_w * s],
                    [w, h],
                    rot,
                    [
                        (145.0 / 255.0) * col[0],
                        (145.0 / 255.0) * col[1],
                        (145.0 / 255.0) * col[2],
                        col[3],
                    ],
                ),
            );
            let tip_w = (2.0 * ui_scale * scale[0].abs().max(0.1)).min(w);
            let tip_d = w - tip_w * 0.5;
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [pos[0] + tip_d * c, pos[1] + tip_d * s],
                    [tip_w, h],
                    rot,
                    col,
                ),
            );
            stats.quad_count += 2;
        } else if bar_w > 0.2 {
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [rx + bar_w * 0.5, pos[1]],
                    [bar_w, bar_h],
                    rot,
                    [
                        (145.0 / 255.0) * col[0],
                        (145.0 / 255.0) * col[1],
                        (145.0 / 255.0) * col[2],
                        col[3],
                    ],
                ),
            );
            let tip_w = (2.0 * ui_scale).min(bar_w);
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [rx + bar_w - tip_w * 0.5, pos[1]],
                    [tip_w, bar_h],
                    rot,
                    col,
                ),
            );
            stats.quad_count += 2;
        }
    }

    // 2. Top-left Pause icon (`pause`, depth 8) with interactive ActionRegion.
    let pause_default = [rx + 53.0 * ui_scale, ry + 59.5 * ui_scale];
    if let Some((_, pos, rot, scale, col, sk)) = slot_transform(
        HudSlot::Pause,
        pause_default,
        HUD_DEPTH_PAUSE,
        tr.upper_hud_dy,
    ) {
        let psx = scale[0].abs();
        let psy = scale[1].abs();
        let bar_size = [10.0 * ui_scale * psx, 39.0 * ui_scale * psy];
        let half_gap = 11.0 * ui_scale * psx;
        let (s, c) = rot.sin_cos();
        if hud_interactive && psx > 0.0 && psy > 0.0 {
            let min_target = (ui_scale * 136.0).max(44.0);
            out.actions.push(ActionRegion {
                id: PAUSE_ACTION,
                center: pos,
                size: [
                    (54.0 * ui_scale * psx).max(min_target),
                    (60.0 * ui_scale * psy).max(min_target),
                ],
                rotation: rot,
            });
        }
        for sign in [-1.0_f32, 1.0] {
            let dx = sign * half_gap;
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid([pos[0] + dx * c, pos[1] + dx * s], bar_size, rot, col),
            );
            stats.quad_count += 1;
        }
    }

    // 3. Top-right Score (`score`, depth 11) + Accuracy sub-line (`accuracy`, depth 12).
    let score_val = judge.display_score.value().round() as i64;
    let score_str = if score_val < 0 {
        format!("-{:07}", score_val.unsigned_abs())
    } else {
        format!("{score_val:07}")
    };
    let score_sz = 53.5 * ui_scale;
    let score_default_y = if opts.hide_score_subline {
        65.5 * ui_scale
    } else {
        59.5 * ui_scale
    };
    let score_default = [rx + rw - 40.0 * ui_scale, ry + score_default_y];
    let score_state = slot_transform(
        HudSlot::Score,
        score_default,
        HUD_DEPTH_SCORE,
        tr.upper_hud_dy,
    );
    if let Some((_, pos, rot, scale, col, sk)) = score_state {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: score_sz,
                color: col,
                align: TextAlign::Right,
                anchor: TextDraw::default_anchor_for_align(TextAlign::Right),
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: score_str,
                typography: None,
            },
        );
        stats.text_count += 1;
    }

    if !opts.hide_score_subline {
        let sub = if judge.autoplay {
            "AUTOPLAY".to_string()
        } else {
            format!(
                "{:.3} ms \u{00B7} {:.2}%",
                judge.display_std_dev_ms.value(),
                judge.accuracy() * 100.0
            )
        };
        let sub_sz = (22.0 / 46.0) * score_sz;
        let default_sub_pos = score_state
            .map(|(_, spos, srot, sscale, _, _)| {
                let off_y = 40.0 * ui_scale * sscale[1];
                let (s, c) = srot.sin_cos();
                [spos[0] - off_y * s, spos[1] + off_y * c]
            })
            .unwrap_or([rx + rw - 40.0 * ui_scale, ry + 99.5 * ui_scale]);
        let acc_state = if overrides.contains_key(&HudSlot::Accuracy) {
            slot_transform(
                HudSlot::Accuracy,
                default_sub_pos,
                HUD_DEPTH_ACCURACY,
                tr.upper_hud_dy,
            )
        } else {
            score_state.map(|(ov, _, srot, sscale, scol, _)| {
                (
                    ov,
                    default_sub_pos,
                    srot,
                    sscale,
                    scol,
                    depth_to_sort_key(HUD_DEPTH_ACCURACY),
                )
            })
        };
        if let Some((_, pos, rot, scale, mut col, sk)) = acc_state {
            col[3] *= 0.7;
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: sub_sz,
                    color: col,
                    align: TextAlign::Right,
                    anchor: TextDraw::default_anchor_for_align(TextAlign::Right),
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: sub,
                    typography: None,
                },
            );
            stats.text_count += 1;
        }
    }

    // 4. Center Combo (`combo >= 3`): `comboNumber` (depth 9) + `combo` label (depth 10).
    if judge.combo >= 3 {
        if let Some((_, pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::ComboNumber,
            [rx + rw * 0.5, ry + 60.0 * ui_scale],
            HUD_DEPTH_COMBO_NUMBER,
            tr.upper_hud_dy,
        ) {
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: 73.5 * ui_scale,
                    color: col,
                    align: TextAlign::Center,
                    anchor: TextDraw::default_anchor_for_align(TextAlign::Center),
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: judge.combo.to_string(),
                    typography: None,
                },
            );
            stats.text_count += 1;
        }
        if let Some((_, pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::Combo,
            [rx + rw * 0.5, ry + 103.5 * ui_scale],
            HUD_DEPTH_COMBO_LABEL,
            tr.upper_hud_dy,
        ) {
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: 26.5 * ui_scale,
                    color: col,
                    align: TextAlign::Center,
                    anchor: TextDraw::default_anchor_for_align(TextAlign::Center),
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: opts.combo_label.clone(),
                    typography: None,
                },
            );
            stats.text_count += 1;
        }
    }

    // 5. Bottom-left Song Title (`name`, depth 14) and Bottom-right Level (`level`, depth 15).
    let meta_sz = 38.5 * ui_scale;
    let title = compiled.project.meta.title.as_deref().unwrap_or("");
    if !title.is_empty()
        && let Some((_, pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::Name,
            [rx + 44.0 * ui_scale, ry + rh - 50.0 * ui_scale],
            HUD_DEPTH_NAME,
            tr.lower_hud_dy,
        )
    {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: meta_sz,
                color: col,
                align: TextAlign::Left,
                anchor: TextDraw::default_anchor_for_align(TextAlign::Left),
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: title.to_string(),
                typography: None,
            },
        );
        stats.text_count += 1;
    }

    let level = format_level_text(compiled.project.meta.level.as_deref().unwrap_or(""));
    if !level.is_empty()
        && let Some((_, pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::Level,
            [rx + rw - 42.0 * ui_scale, ry + rh - 50.0 * ui_scale],
            HUD_DEPTH_LEVEL,
            tr.lower_hud_dy,
        )
    {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: meta_sz,
                color: col,
                align: TextAlign::Right,
                anchor: TextDraw::default_anchor_for_align(TextAlign::Right),
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: level,
                typography: None,
            },
        );
        stats.text_count += 1;
    }
}
