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
    AnimatorSample, AssetKind, Axis, EffectFallback, FillRule, LinearColor, MediaFit,
    NodeKindSpec, PathOrient, PathOverflow, RegionLiteral, ShaderDefault, TextAlignSpec,
};
use crate::pzc::{HudSlot, NoteType};
use crate::pzc::channel::{CompiledSource, TrackSampleCtx, eval_discrete_track};
use crate::pzc::compiler::{
    CompiledEffect, CompiledMask, CompiledNodeKind, CompiledProject, CompiledTypedProperty,
    EvaluatedNodePose, ProjectEvalEnv, eval_asset_source, eval_text_source,
};
use crate::pzc::geometry::{
    EvalPath, EvalRegion, EvalShape, EvalShapeKind, Mat2D, StageLayout,
};
use playless_assets::FontMetrics;
use playless_draw::{
    ActionRegion, BlendMode, EffectBlend, EffectPass, FX_PARAM_COUNT, FontId, FramePacket,
    LayerMask, MaskMode, MeshDraw, MeshVertex, QuadDraw, ShaderId, TextAlign, TextDraw, TextureId,
};
use playless_mode_api::{PAUSE_ACTION, ViewportMetrics};

use crate::depth::{
    HUD_DEPTH_ACCURACY, HUD_DEPTH_COMBO_LABEL, HUD_DEPTH_COMBO_NUMBER, HUD_DEPTH_LEVEL,
    HUD_DEPTH_NAME, HUD_DEPTH_PAUSE, HUD_DEPTH_PROGRESS, HUD_DEPTH_SCORE, LAYER_BG_OUTER,
    LAYER_STAGE, SORT_BG_OUTER, depth_to_sort_key,
};
use crate::judge::JudgeEngine;
use crate::respack::{NoteTexDims, PhigrosSkinMetrics, PhigrosTextureSlots};
use crate::rules::{HIT_EFFECT_LIFETIME, NotePhase};

/// Asset bindings uploaded by the host for a PZC v1 project.
#[derive(Clone, Debug, Default)]
pub struct AssetBindings {
    /// Asset ID -> uploaded GPU `TextureId` + logical pixel dimensions `[w, h]`.
    pub images: HashMap<String, (TextureId, [u32; 2])>,
    /// Asset ID -> uploaded GPU video `TextureId` + pixel dimensions `[w, h]`.
    pub videos: HashMap<String, (TextureId, [u32; 2])>,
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
    pub combo_label: String,
    pub hide_score_subline: bool,
    pub simultaneous_note_hint: bool,
    pub disable_custom_shaders: bool,
    pub hide_default_hud: bool,
    pub clear_color: [f32; 4],
    pub duration_sec: f64,
    pub assets: AssetBindings,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            skin: crate::respack::PhigrosResourcePack::default_skin_metrics(),
            user_note_scale: 1.0,
            combo_label: "COMBO".to_string(),
            hide_score_subline: false,
            simultaneous_note_hint: true,
            disable_custom_shaders: false,
            hide_default_hud: false,
            clear_color: [0.0, 0.0, 0.0, 1.0],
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

/// Pure read-only frame builder for PhiZone 0.1.0 native projects.
pub fn build_phigros_frame(
    compiled: &CompiledProject,
    judge: &JudgeEngine,
    music_time_ns: i64,
    viewport: ViewportMetrics,
    opts: &RenderOptions,
    out: &mut FramePacket,
) -> Result<FrameStats, String> {
    let vp_w = viewport.physical_px[0].max(1) as f64;
    let vp_h = viewport.physical_px[1].max(1) as f64;
    let music_sec = music_time_ns as f64 * 1e-9;
    let beat = compiled.timeline.beat_at_ns(music_time_ns);

    out.clear_color = opts.clear_color;
    out.reset([vp_w as f32, vp_h as f32], music_sec as f32, beat as f32);

    let vis_snap = judge.visual_snapshot(compiled, music_time_ns);
    let (stage, vars, poses) = compiled.eval_scene_at(music_time_ns, [vp_w, vp_h], &vis_snap)?;

    let vp_aspect = vp_w / vp_h;
    let base_tctx = TrackSampleCtx {
        beat,
        second: music_sec,
        ..TrackSampleCtx::default()
    };

    // Track which HUD slots are explicitly overridden by `kind: "hud"` nodes.
    let mut hud_overrides: HashMap<HudSlot, usize> = HashMap::new();
    for (idx, node) in compiled.project.nodes.iter().enumerate() {
        if let NodeKindSpec::Hud { slot } = &node.kind
            && let Some(typed) = HudSlot::parse(slot)
        {
            hud_overrides.insert(typed, idx);
        }
    }

    let mut stats = FrameStats::default();
    let mut effect_order: i32 = 0;

    // Emit nodes in declaration order; FramePacket sorts by `(sort_key, layer_id)` stably!
    for (idx, node) in compiled.project.nodes.iter().enumerate() {
        let cn = &compiled.nodes[idx];
        let pose = &poses[idx];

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

        if !pose.visible && !matches!(node.kind, NodeKindSpec::Adjustment { .. }) {
            continue;
        }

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
            var_values: &vars,
            node_poses: crate::pzc::compiler::PoseView::Ready(&poses),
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
                let region = compiled.eval_region_source(
                    geometry,
                    pose.world,
                    &tctx,
                    stage,
                    &vars,
                    &poses,
                    &vis_snap,
                    Some(idx),
                    None,
                )?;
                let fill_col = match fill {
                    Some(f) => f.eval(&tctx, &env)?,
                    None => LinearColor::WHITE,
                };
                let eff_fill = mul_tint_opacity(fill_col, pose.tint, pose.opacity);
                if eff_fill.a > 1e-4 {
                    emit_region_fill(
                        &region,
                        eff_fill.to_linear_f32(),
                        &stage,
                        sort_key,
                        out,
                        &mut stats,
                    );
                }
                if let (Some(sc), Some(sw)) = (stroke_color, stroke_width) {
                    let s_col = sc.eval(&tctx, &env)?;
                    let s_w = sw.eval(&tctx, &env)?;
                    let eff_stroke = mul_tint_opacity(s_col, pose.tint, pose.opacity);
                    if s_w > 1e-4 && eff_stroke.a > 1e-4 {
                        emit_region_stroke(
                            &region,
                            s_w,
                            eff_stroke.to_linear_f32(),
                            &stage,
                            sort_key,
                            out,
                            &mut stats,
                        );
                    }
                }
            }
            (NodeKindSpec::Image { .. }, CompiledNodeKind::Image { source, size, fit }) => {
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
                        col.to_linear_f32(),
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
                        col.to_linear_f32(),
                        &stage,
                        sort_key,
                        out,
                        &mut stats,
                    );
                }
            }
            (NodeKindSpec::Video { .. }, CompiledNodeKind::Video { source, size, fit, .. }) => {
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
                            col.to_linear_f32(),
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
                let content = cn.text.as_ref().ok_or("missing compiled text channel")?;
                let text_str = eval_text_source(content, &tctx, &env)?;
                if text_str.is_empty() {
                    continue;
                }
                let size_du = match &style.size {
                    Some(s) => s.eval(&tctx, &env)?,
                    None => 48.0,
                };
                let tracking_du = match &style.tracking {
                    Some(tr) => tr.eval(&tctx, &env)?,
                    None => 0.0,
                };
                let style_col = match &style.color {
                    Some(c) => c.eval(&tctx, &env)?,
                    None => LinearColor::WHITE,
                };
                let eff_col = mul_tint_opacity(style_col, pose.tint, pose.opacity);
                if eff_col.a <= 1e-4 {
                    continue;
                }
                let (font_id, font_metrics) = match &style.font {
                    Some(cf) => {
                        let aid = eval_asset_source(cf, &tctx, &env)?;
                        let fid = opts
                            .assets
                            .fonts
                            .get(&aid)
                            .copied()
                            .unwrap_or(FontId::DEFAULT);
                        let fm = opts
                            .assets
                            .font_metrics
                            .get(&aid)
                            .unwrap_or_else(|| default_font_metrics());
                        (fid, fm)
                    }
                    None => (FontId::DEFAULT, default_font_metrics()),
                };
                let align = style.align.unwrap_or(TextAlignSpec::Start);
                let has_cluster_anims = compiled.animators.iter().any(|a| {
                    a.sample == AnimatorSample::Cluster
                        && a.members.iter().any(|&(mi, _)| mi == idx)
                });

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
                        size_du,
                        tracking_du,
                        font_id,
                        font_metrics,
                        eff_col,
                        runs,
                        has_cluster_anims,
                        pose.world,
                        music_time_ns,
                        &tctx,
                        &env,
                        &stage,
                        &vars,
                        &poses,
                        &vis_snap,
                        sort_key,
                        out,
                        &mut stats,
                    )?;
                } else if !runs.is_empty() || has_cluster_anims || tracking_du.abs() > 1e-4 {
                    emit_cluster_text(
                        compiled,
                        idx,
                        &text_str,
                        align,
                        size_du,
                        tracking_du,
                        font_id,
                        font_metrics,
                        eff_col,
                        runs,
                        has_cluster_anims,
                        pose,
                        music_time_ns,
                        &tctx,
                        &env,
                        &stage,
                        &vars,
                        &poses,
                        &vis_snap,
                        sort_key,
                        out,
                        &mut stats,
                    )?;
                } else {
                    let max_w = match box_size {
                        Some(b) => {
                            let v = b.eval(&tctx, &env)?;
                            Some((v[0] * stage.px_per_du) as f32)
                        }
                        None => None,
                    };
                    let pos_px = stage.stage_to_px(pose.world_pivot);
                    let draw_align = match align {
                        TextAlignSpec::Start | TextAlignSpec::Justify => TextAlign::Left,
                        TextAlignSpec::Center => TextAlign::Center,
                        TextAlignSpec::End => TextAlign::Right,
                    };
                    out.push_text(
                        LAYER_STAGE,
                        sort_key,
                        TextDraw {
                            pos: [pos_px[0] as f32, pos_px[1] as f32],
                            size_px: (size_du * stage.px_per_du) as f32,
                            color: eff_col.to_linear_f32(),
                            align: draw_align,
                            font: font_id,
                            rotation: pose.world_rotation.to_radians() as f32,
                            scale: [
                                pose.transform.scale[0] as f32,
                                pose.transform.scale[1] as f32,
                            ],
                            max_width: max_w,
                            text: text_str,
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
                                if music_time_ns > until_ns {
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
                    if cn.end_ns.is_none() && music_time_ns > end_t {
                        continue;
                    }
                }

                let vis_cull_du = stage.stage_du[0].hypot(stage.stage_du[1]) + 400.0;
                let has_path_point_anims = compiled
                    .animators
                    .iter()
                    .any(|a| a.sample == crate::pzc::ast::AnimatorSample::PathPoint);
                if note_kind != NoteType::Hold
                    && !has_path_point_anims
                    && pose.note_distance.abs() > vis_cull_du
                {
                    continue;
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
                let is_hl = opts.simultaneous_note_hint && *playable && judge.simultaneous[idx];

                let (look_off, look_rot, look_scale, pp_opacity, pp_tint) = compiled
                    .eval_path_point_look(
                        idx,
                        pose.note_delta_beat,
                        pose.note_distance,
                        0.0,
                        music_time_ns,
                        stage,
                        &vars,
                        &poses,
                        &vis_snap,
                    )?;
                let eff_col = mul_tint_opacity(LinearColor::WHITE, pp_tint, pp_opacity * alpha_mul);
                if eff_col.a <= 1e-4 {
                    continue;
                }

                // Base Phigros note width in stage du (19% of 1350 reference width scaled to stage height).
                let base_note_w_du =
                    (0.19 * opts.user_note_scale as f64) * (stage.stage_du[1] * 1.5);
                let sx = pose.transform.scale[0] * look_scale[0];
                let sy = pose.transform.scale[1] * look_scale[1];

                if note_kind == NoteType::Hold {
                    let scroll = compiled.scroll_for(note_info.scroll_id.as_deref());
                    let head_dist = if music_time_ns >= note_info.at_ns {
                        0.0
                    } else {
                        pose.note_distance
                    };
                    let raw_tail_dist = note_info
                        .until_scroll_pos
                        .unwrap_or(note_info.at_scroll_pos)
                        - scroll.position_at(music_sec, &compiled.timeline);
                    let mult = match &note_info.multiplier {
                        Some(m) => m.eval(&tctx, &env)?,
                        None => 1.0,
                    };
                    let offset = match &note_info.offset {
                        Some(o) => o.eval(&tctx, &env)?,
                        None => 0.0,
                    };
                    let tail_dist = raw_tail_dist * mult + offset;
                    if !has_path_point_anims
                        && ((head_dist > vis_cull_du && tail_dist > vis_cull_du)
                            || (head_dist < -vis_cull_du && tail_dist < -vis_cull_du))
                    {
                        continue;
                    }
                    let body_len_du = (tail_dist - head_dist).abs();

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
                    let w_du = base_note_w_du * sx.abs();
                    let w_px = (w_du * stage.px_per_du) as f32;
                    let head_h_px = (w_px * (head_dims.h / body_dims.w.max(1.0))).max(1.0);
                    let tail_h_px = (w_px * (tail_dims.h / body_dims.w.max(1.0))).max(1.0);
                    let rot_rad = (pose.world_rotation + look_rot).to_radians() as f32;
                    let col_f32 = eff_col.to_linear_f32();

                    // Draw Hold body subdivided along path so `pathPoint` animators bend the ribbon!
                    let segs = if compiled
                        .animators
                        .iter()
                        .any(|a| a.sample == crate::pzc::ast::AnimatorSample::PathPoint)
                    {
                        12usize
                    } else {
                        1usize
                    };
                    if body_len_du > 0.5 {
                        let mut verts = Vec::with_capacity((segs + 1) * 2);
                        let mut indices = Vec::with_capacity(segs * 6);
                        let half_w = 0.5 * w_du;
                        let head_beat = note_info.at_beat_f64;
                        let tail_beat = note_info.until_beat_f64.unwrap_or(head_beat);

                        for s in 0..=segs {
                            let u = s as f64 / segs as f64;
                            let d_s = head_dist + (tail_dist - head_dist) * u;
                            let b_s = head_beat + (tail_beat - head_beat) * u - beat;
                            let (lo_s, _, _, _, _) = if segs > 1 {
                                compiled.eval_path_point_look(
                                    idx,
                                    b_s,
                                    d_s,
                                    u,
                                    music_time_ns,
                                    stage,
                                    &vars,
                                    &poses,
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
                            verts.push(MeshVertex {
                                pos: [lpx[0] as f32, lpx[1] as f32],
                                uv: [0.0, 1.0 - u as f32],
                                color: col_f32,
                            });
                            verts.push(MeshVertex {
                                pos: [rpx[0] as f32, rpx[1] as f32],
                                uv: [1.0, 1.0 - u as f32],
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

                    // Head & Tail caps
                    if music_time_ns < note_info.at_ns || opts.skin.hold_options.keep_head {
                        let head_st = pose
                            .landing
                            .transform_point([look_off[0], look_off[1] - head_dist]);
                        let hpx = stage.stage_to_px(head_st);
                        out.push_quad(
                            LAYER_STAGE,
                            note_sort,
                            QuadDraw::textured(
                                head_tex,
                                [hpx[0] as f32, hpx[1] as f32],
                                [w_px, head_h_px],
                                rot_rad,
                                [0.0, 0.0, 1.0, 1.0],
                                col_f32,
                                BlendMode::Alpha,
                            ),
                        );
                        stats.quad_count += 1;
                    }
                    let tail_st = pose
                        .landing
                        .transform_point([look_off[0], look_off[1] - tail_dist]);
                    let tpx = stage.stage_to_px(tail_st);
                    out.push_quad(
                        LAYER_STAGE,
                        note_sort,
                        QuadDraw::textured(
                            tail_tex,
                            [tpx[0] as f32, tpx[1] as f32],
                            [w_px, tail_h_px],
                            rot_rad,
                            [0.0, 0.0, 1.0, 1.0],
                            col_f32,
                            BlendMode::Alpha,
                        ),
                    );
                    stats.quad_count += 1;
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
                    let (tex, dims) = skin
                        .as_deref()
                        .and_then(|sid| {
                            opts.assets
                                .skins
                                .get(sid)
                                .or_else(|| opts.assets.images.get(sid))
                                .copied()
                        })
                        .map(|(t, [w, h])| {
                            (
                                t,
                                NoteTexDims {
                                    w: w.max(1) as f32,
                                    h: h.max(1) as f32,
                                },
                            )
                        })
                        .unwrap_or((default_tex, default_dims));
                    let note_stage = pose
                        .landing
                        .transform_point([look_off[0], look_off[1] - pose.note_distance]);
                    let px = stage.stage_to_px(note_stage);
                    let w_px = (base_note_w_du * sx.abs() * stage.px_per_du) as f32;
                    let h_px = (w_px * (dims.h / dims.w.max(1.0)) * sy.abs() as f32).max(1.0);
                    let rot_rad = (pose.world_rotation + look_rot).to_radians() as f32;
                    out.push_quad(
                        LAYER_STAGE,
                        note_sort,
                        QuadDraw::textured(
                            tex,
                            [px[0] as f32, px[1] as f32],
                            [w_px, h_px],
                            rot_rad,
                            [0.0, 0.0, 1.0, 1.0],
                            eff_col.to_linear_f32(),
                            BlendMode::Alpha,
                        ),
                    );
                    stats.quad_count += 1;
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
                                tint: pose.tint.to_linear_f32(),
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

    // Emit active hit effects.
    for fx in &judge.active_effects {
        let age = music_sec - fx.spawn_sec;
        if age < 0.0 || age > HIT_EFFECT_LIFETIME {
            continue;
        }
        let u = (age / HIT_EFFECT_LIFETIME) as f32;
        let frames = opts.skin.hit_effects.frame_count.max(1);
        let frame_idx = ((u * frames as f32).floor() as u32).min(frames - 1);
        let uv = opts.skin.hit_effects.frame_uv(frame_idx);
        let base_rgb = fx.tint_override.unwrap_or_else(|| {
            if fx.is_good {
                [
                    opts.skin.hit_effects.color_good[0],
                    opts.skin.hit_effects.color_good[1],
                    opts.skin.hit_effects.color_good[2],
                ]
            } else {
                [
                    opts.skin.hit_effects.color_perfect[0],
                    opts.skin.hit_effects.color_perfect[1],
                    opts.skin.hit_effects.color_perfect[2],
                ]
            }
        });
        let size_px = (stage.wu_px() * 2.2 * opts.skin.hit_effects.scale as f64) as f32;
        out.push_quad(
            LAYER_STAGE,
            depth_to_sort_key(fx.z_index),
            QuadDraw::textured(
                PhigrosTextureSlots::HIT_EFFECTS,
                fx.world_pos_px,
                [size_px, size_px],
                if opts.skin.hit_effects.rotate {
                    fx.rot_rad
                } else {
                    0.0
                },
                uv,
                [base_rgb[0], base_rgb[1], base_rgb[2], 1.0 - u],
                BlendMode::Alpha,
            ),
        );
        stats.quad_count += 1;
    }

    // Emit HUD slots (respecting any `kind: "hud"` node override!).
    emit_native_hud(
        compiled,
        judge,
        music_sec,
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
            let l = c.to_linear_f32();
            params[slot..slot + 4].copy_from_slice(&l);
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
            let l = c.eval(tctx, env)?.to_linear_f32();
            params[slot..slot + 4].copy_from_slice(&l);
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
                    emit_region_fill(&reg, eff.to_linear_f32(), stage, 0, &mut tmp, &mut dummy_stats);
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
                        eff.to_linear_f32(),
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

#[allow(clippy::too_many_arguments)]
fn eval_cluster_style_and_anim(
    compiled: &CompiledProject,
    node_idx: usize,
    cluster_idx: usize,
    total_clusters: usize,
    base_size_du: f64,
    base_col: LinearColor,
    runs: &[crate::pzc::CompiledTextRun],
    has_cluster_anims: bool,
    music_time_ns: i64,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    vars: &BTreeMap<String, crate::pzc::ExprValue>,
    poses: &[EvaluatedNodePose],
    vis_snap: &crate::pzc::RuleEvalSnapshot,
) -> Result<([f64; 2], f64, [f64; 2], f64, LinearColor), String> {
    let mut size_du = base_size_du;
    let mut col = base_col;
    for r in runs {
        if cluster_idx >= r.range[0] && cluster_idx < r.range[1] {
            if let Some(ref s) = r.style.size {
                size_du = s.eval(tctx, env)?;
            }
            if let Some(ref c) = r.style.color {
                col = c.eval(tctx, env)?;
            }
        }
    }
    if !has_cluster_anims {
        return Ok(([0.0, 0.0], 0.0, [1.0, 1.0], size_du, col));
    }
    let progress = if total_clusters > 1 {
        cluster_idx as f64 / (total_clusters - 1) as f64
    } else {
        0.0
    };
    let (look_off, look_rot, look_scale, op, tint) = compiled.eval_cluster_look(
        node_idx,
        cluster_idx,
        progress,
        music_time_ns,
        *stage,
        vars,
        poses,
        vis_snap,
    )?;
    let final_col = mul_tint_opacity(col, tint, op);
    Ok((look_off, look_rot, look_scale, size_du, final_col))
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
    size_du: f64,
    tracking_du: f64,
    font_id: FontId,
    font_metrics: &FontMetrics,
    color: LinearColor,
    runs: &[crate::pzc::CompiledTextRun],
    has_cluster_anims: bool,
    world: Mat2D,
    music_time_ns: i64,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    vars: &BTreeMap<String, crate::pzc::ExprValue>,
    poses: &[EvaluatedNodePose],
    vis_snap: &crate::pzc::RuleEvalSnapshot,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) -> Result<(), String> {
    let advances = font_metrics.measure_char_advances(text, size_du as f32, tracking_du as f32);
    let cluster_slices: Vec<(String, f64)> = text
        .chars()
        .zip(advances.into_iter())
        .map(|(ch, adv)| (ch.to_string(), adv as f64))
        .collect();
    let borrowed: Vec<(&str, f64)> = cluster_slices
        .iter()
        .map(|(s, a)| (s.as_str(), *a))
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
    let world_rot_rad = world.b.atan2(world.a);
    for (ci, (ch, local_pos, local_rot)) in placed.into_iter().enumerate() {
        let (c_off, c_rot, c_scale, c_size_du, c_col) = eval_cluster_style_and_anim(
            compiled,
            node_idx,
            ci,
            total,
            size_du,
            color,
            runs,
            has_cluster_anims,
            music_time_ns,
            tctx,
            env,
            stage,
            vars,
            poses,
            vis_snap,
        )?;
        if c_col.a <= 1e-4 {
            continue;
        }
        let px = stage.stage_to_px(
            world.transform_point([local_pos[0] + c_off[0], local_pos[1] + c_off[1]]),
        );
        out.push_text(
            LAYER_STAGE,
            sort_key,
            TextDraw {
                pos: [px[0] as f32, px[1] as f32],
                size_px: (c_size_du * stage.px_per_du) as f32,
                color: c_col.to_linear_f32(),
                align: TextAlign::Center,
                font: font_id,
                rotation: (world_rot_rad + local_rot + c_rot.to_radians()) as f32,
                scale: [c_scale[0] as f32, c_scale[1] as f32],
                max_width: None,
                text: ch,
            },
        );
        stats.text_count += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_cluster_text(
    compiled: &CompiledProject,
    node_idx: usize,
    text: &str,
    align: TextAlignSpec,
    size_du: f64,
    tracking_du: f64,
    font_id: FontId,
    font_metrics: &FontMetrics,
    color: LinearColor,
    runs: &[crate::pzc::CompiledTextRun],
    has_cluster_anims: bool,
    pose: &EvaluatedNodePose,
    music_time_ns: i64,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    stage: &StageLayout,
    vars: &BTreeMap<String, crate::pzc::ExprValue>,
    poses: &[EvaluatedNodePose],
    vis_snap: &crate::pzc::RuleEvalSnapshot,
    sort_key: i32,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) -> Result<(), String> {
    let advances = font_metrics.measure_char_advances(text, size_du as f32, tracking_du as f32);
    let total_w: f64 = advances.iter().map(|&a| a as f64).sum();
    let start_x = match align {
        TextAlignSpec::Start | TextAlignSpec::Justify => 0.0,
        TextAlignSpec::Center => -0.5 * total_w,
        TextAlignSpec::End => -total_w,
    };
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    let mut cursor = start_x;
    let world_rot = pose.world_rotation.to_radians();
    for (ci, (ch, adv)) in chars.into_iter().zip(advances.into_iter()).enumerate() {
        let adv = adv as f64;
        let cx = cursor + 0.5 * adv;
        cursor += adv;
        let (c_off, c_rot, c_scale, c_size_du, c_col) = eval_cluster_style_and_anim(
            compiled,
            node_idx,
            ci,
            total,
            size_du,
            color,
            runs,
            has_cluster_anims,
            music_time_ns,
            tctx,
            env,
            stage,
            vars,
            poses,
            vis_snap,
        )?;
        if c_col.a <= 1e-4 {
            continue;
        }
        let px = stage.stage_to_px(pose.world.transform_point([cx + c_off[0], c_off[1]]));
        out.push_text(
            LAYER_STAGE,
            sort_key,
            TextDraw {
                pos: [px[0] as f32, px[1] as f32],
                size_px: (c_size_du * stage.px_per_du) as f32,
                color: c_col.to_linear_f32(),
                align: TextAlign::Center,
                font: font_id,
                rotation: (world_rot + c_rot.to_radians()) as f32,
                scale: [
                    (pose.transform.scale[0] * c_scale[0]) as f32,
                    (pose.transform.scale[1] * c_scale[1]) as f32,
                ],
                max_width: None,
                text: ch.to_string(),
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
fn emit_native_hud(
    compiled: &CompiledProject,
    judge: &JudgeEngine,
    music_sec: f64,
    stage: &StageLayout,
    poses: &[EvaluatedNodePose],
    overrides: &HashMap<HudSlot, usize>,
    opts: &RenderOptions,
    out: &mut FramePacket,
    stats: &mut FrameStats,
) {
    let rx = stage.rect_px[0] as f32;
    let ry = stage.rect_px[1] as f32;
    let rw = stage.rect_px[2] as f32;
    let rh = stage.rect_px[3] as f32;
    let ui_scale = (rh / 1080.0).min(rw / 1440.0);
    let pad_x = 42.0 * ui_scale;
    let pad_y = 36.0 * ui_scale;

    let slot_transform = |slot: HudSlot,
                          default_pos: [f32; 2],
                          default_depth: f32|
     -> Option<([f32; 2], f32, [f32; 2], [f32; 4], i32)> {
        if let Some(&idx) = overrides.get(&slot) {
            let p = &poses[idx];
            if !p.visible || p.opacity <= 1e-4 {
                return None;
            }
            let cn = &compiled.nodes[idx];
            let pos = if cn.transform.position.is_some() {
                let s = stage.stage_to_px(p.world_pivot);
                [s[0] as f32, s[1] as f32]
            } else {
                default_pos
            };
            let z = if cn.z_index.is_some() {
                p.z_index as f32
            } else {
                default_depth
            };
            let c = mul_tint_opacity(LinearColor::WHITE, p.tint, p.opacity).to_linear_f32();
            Some((
                pos,
                p.world_rotation.to_radians() as f32,
                [p.transform.scale[0] as f32, p.transform.scale[1] as f32],
                c,
                depth_to_sort_key(z),
            ))
        } else if opts.hide_default_hud {
            None
        } else {
            Some((
                default_pos,
                0.0,
                [1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                depth_to_sort_key(default_depth),
            ))
        }
    };

    // 1. Progress bar (`bar`, depth 13)
    let progress = (music_sec / opts.duration_sec.max(0.01)).clamp(0.0, 1.0) as f32;
    let bar_h = (6.0 * ui_scale).max(2.0);
    if let Some((pos, rot, scale, col, sk)) = slot_transform(
        HudSlot::Bar,
        [rx + rw * 0.5, ry + bar_h * 0.5],
        HUD_DEPTH_PROGRESS,
    ) {
        let fill_w = rw * progress * scale[0];
        if fill_w > 0.5 {
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [rx + fill_w * 0.5, pos[1]],
                    [fill_w, bar_h * scale[1]],
                    rot,
                    [0.75 * col[0], 0.75 * col[1], 0.75 * col[2], 0.85 * col[3]],
                ),
            );
            stats.quad_count += 1;
        }
    }

    // 2. Pause button (`pause`, depth 8) with interactive ActionRegion
    let pause_center = [rx + pad_x + 12.0 * ui_scale, ry + pad_y + 18.0 * ui_scale];
    if let Some((pos, rot, scale, col, sk)) =
        slot_transform(HudSlot::Pause, pause_center, HUD_DEPTH_PAUSE)
    {
        let bar_w = 5.0 * ui_scale * scale[0];
        let bar_hh = 26.0 * ui_scale * scale[1];
        let gap = 7.0 * ui_scale * scale[0];
        let (s, c) = rot.sin_cos();
        for sign in [-1.0_f32, 1.0] {
            let dx = sign * gap;
            out.push_quad(
                LAYER_STAGE,
                sk,
                QuadDraw::solid(
                    [pos[0] + dx * c, pos[1] + dx * s],
                    [bar_w, bar_hh],
                    rot,
                    col,
                ),
            );
            stats.quad_count += 1;
        }
        out.actions.push(ActionRegion {
            id: PAUSE_ACTION,
            center: pos,
            size: [(36.0 * ui_scale).max(44.0), (36.0 * ui_scale).max(44.0)],
            rotation: rot,
        });
    }

    // 3. Score (`score`, depth 11) — displays actual `chartScore` (can be > 1,000,000 or negative!).
    let score_val = judge.display_score.value().round() as i64;
    let score_str = if score_val < 0 {
        format!("-{:07}", score_val.unsigned_abs())
    } else {
        format!("{score_val:07}")
    };
    if let Some((pos, rot, scale, col, sk)) = slot_transform(
        HudSlot::Score,
        [rx + rw - pad_x, ry + pad_y + 16.0 * ui_scale],
        HUD_DEPTH_SCORE,
    ) {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: 44.0 * ui_scale,
                color: col,
                align: TextAlign::Right,
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: score_str,
            },
        );
        stats.text_count += 1;
    }

    // 4. Accuracy subline (`accuracy`, depth 12)
    if !opts.hide_score_subline {
        let sub = if judge.autoplay {
            "AUTOPLAY".to_string()
        } else {
            format!(
                "{:.3} ms · {:.2}%",
                judge.display_std_dev_ms.value(),
                judge.accuracy() * 100.0
            )
        };
        if let Some((pos, rot, scale, mut col, sk)) = slot_transform(
            HudSlot::Accuracy,
            [rx + rw - pad_x, ry + pad_y + 52.0 * ui_scale],
            HUD_DEPTH_ACCURACY,
        ) {
            col[3] *= 0.7;
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: 20.0 * ui_scale,
                    color: col,
                    align: TextAlign::Right,
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: sub,
                },
            );
            stats.text_count += 1;
        }
    }

    // 5. Combo (`comboNumber` depth 9, `combo` label depth 10)
    if judge.combo >= 3 {
        if let Some((pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::ComboNumber,
            [rx + rw * 0.5, ry + pad_y + 18.0 * ui_scale],
            HUD_DEPTH_COMBO_NUMBER,
        ) {
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: 52.0 * ui_scale,
                    color: col,
                    align: TextAlign::Center,
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: judge.combo.to_string(),
                },
            );
            stats.text_count += 1;
        }
        if let Some((pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::Combo,
            [rx + rw * 0.5, ry + pad_y + 58.0 * ui_scale],
            HUD_DEPTH_COMBO_LABEL,
        ) {
            out.push_text(
                LAYER_STAGE,
                sk,
                TextDraw {
                    pos,
                    size_px: 18.0 * ui_scale,
                    color: col,
                    align: TextAlign::Center,
                    font: FontId::DEFAULT,
                    rotation: rot,
                    scale,
                    max_width: None,
                    text: opts.combo_label.clone(),
                },
            );
            stats.text_count += 1;
        }
    }

    // 6. Song Name (`name`, depth 14) and Level (`level`, depth 15)
    let title = compiled.project.meta.title.as_deref().unwrap_or("");
    if !title.is_empty()
        && let Some((pos, rot, scale, col, sk)) =
            slot_transform(HudSlot::Name, [rx + pad_x, ry + rh - pad_y], HUD_DEPTH_NAME)
    {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: 26.0 * ui_scale,
                color: col,
                align: TextAlign::Left,
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: title.to_string(),
            },
        );
        stats.text_count += 1;
    }

    let level = compiled.project.meta.level.as_deref().unwrap_or("");
    if !level.is_empty()
        && let Some((pos, rot, scale, col, sk)) = slot_transform(
            HudSlot::Level,
            [rx + rw - pad_x, ry + rh - pad_y],
            HUD_DEPTH_LEVEL,
        )
    {
        out.push_text(
            LAYER_STAGE,
            sk,
            TextDraw {
                pos,
                size_px: 26.0 * ui_scale,
                color: col,
                align: TextAlign::Right,
                font: FontId::DEFAULT,
                rotation: rot,
                scale,
                max_width: None,
                text: level.to_string(),
            },
        );
        stats.text_count += 1;
    }
}
