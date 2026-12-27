//! RPE parsing, conversion and reference playback for differential testing.
mod migrate;
use crate::{
    INTRO_DURATION_SEC, OUTRO_DURATION_SEC, PhigrosResourcePack, PhigrosSkinMetrics,
    PhigrosTextureSlots,
};
pub mod assets;
pub mod bundle;
pub mod easing;
pub mod ir;
pub mod judge;
pub mod render;
pub mod rpe_codec;
mod rpe_glsl_rewrite;
pub mod rpe_shader;

use std::collections::{HashMap, HashSet};

use playless_core::MusicalTimeline;
use playless_draw::{FontId, FramePacket, QuadDraw, ShaderId, TextAlign, TextDraw};
use playless_input::TimestampedInput;
use playless_mode_api::{
    AspectPolicy, EvalContext, GameMode, ModeError, ModeInfo, OverlayOptions, SceneHit,
    SceneHitKind, SceneInspectable, StepContext, StepOutput,
};

pub use assets::{
    BackgroundStyle, BundleApplyReport, HitsoundClipSpec, PackAssetReport, PhigrosAssetSink,
    apply_background_texture, apply_bundle_assets, apply_ending_assets, apply_resource_pack,
    hitsound_clip_specs,
};
pub use bundle::{
    BundleLoadOptions, RpeBundle, VideoSource, extract_extra_video_paths, lookup_bundle_asset,
};
pub use ir::{
    CUSTOM_HITSOUND_BASE, CUSTOM_SHADER_BASE, ChartMeta, NoteKind, PhigrosChart, VideoAttachIr,
    VideoIr, VideoScaleMode,
};
pub use judge::{
    ActiveHitEffect, ChartFlip, FcApStatus, JudgeEngine, JudgementProfile, JudgementProfileKind,
    PhigrosGrade, PhigrosPlayResult, ResultRank,
};
pub use migrate::{
    DiagSeverity, JudgeWidthConflictPolicy, JudgeZeroPolicy, RpeCompatMode, RpeCompatRunner,
    RpeMigrateOptions, RpeMigratedChart, RpeMigrationDiagnostic, RpeMigrationReport,
    compute_z_order_mapping, load_rpe_compat_runner, migrate_rpe_to_pzc,
    migrate_rpe_to_pzc_with_files, pack_rpe_bundle_to_pzp, rpe_easing_to_pzc_ease,
};
pub use render::{
    AnimatedLineMeta, CustomLineTexture, PlayfieldLayout, RenderOptions, VideoRuntimeMeta,
    build_phigros_frame, depth_to_sort_key, evaluate_line_poses,
};
pub use rpe_codec::{
    RPE_MAX_ASPECT, RPE_MIN_ASPECT, parse_rpe_chart, sample_extra_json, sample_rpe_chart_json,
};
pub use rpe_shader::{
    CompiledCustomShader, CustomShaderLayout, UniformBinding, UniformKind, compile_rpe_glsl_shader,
};

#[derive(Clone, Debug)]
pub struct PhigrosConfig {
    pub autoplay: bool,
    pub challenge_mode: bool,
    pub aspect_policy: AspectPolicy,
    /// Optional stage min aspect override (`None` -> `chart.meta.min_aspect`, then `RPE_MIN_ASPECT`).
    pub min_aspect: Option<f32>,
    /// Optional stage max aspect override (`None` -> `chart.meta.max_aspect`, then `RPE_MAX_ASPECT`).
    pub max_aspect: Option<f32>,
    pub note_scale: f32,
    pub combo_label: String,
    pub hide_score_subline: bool,
    pub line_thickness: f32,
    pub fc_ap_indicator: bool,
    pub simultaneous_note_hint: bool,
    pub has_background_texture: bool,
    pub has_outer_background_texture: bool,
    pub background_aspect: f32,
    pub chart_flip: ChartFlip,
    pub skin: PhigrosSkinMetrics,
    pub custom_line_textures: HashMap<String, CustomLineTexture>,
    pub named_fonts: HashMap<String, FontId>,
    pub loaded_custom_hitsounds: HashSet<u32>,
    pub custom_shader_layouts: HashMap<ShaderId, CustomShaderLayout>,
    pub video_states: Vec<VideoRuntimeMeta>,
    pub ending: assets::EndingAssets,
    pub negative_length_hold: bool,
    pub note_uniform_scale: bool,
    pub dpi: f32,
}

impl Default for PhigrosConfig {
    fn default() -> Self {
        Self {
            autoplay: false,
            challenge_mode: false,
            aspect_policy: AspectPolicy::Fill,
            min_aspect: None,
            max_aspect: None,
            note_scale: 1.0,
            combo_label: "COMBO".to_string(),
            hide_score_subline: false,
            line_thickness: 1.0,
            fc_ap_indicator: true,
            simultaneous_note_hint: true,
            has_background_texture: false,
            has_outer_background_texture: false,
            background_aspect: 16.0 / 9.0,
            chart_flip: ChartFlip::default(),
            skin: PhigrosResourcePack::default_skin_metrics(),
            custom_line_textures: HashMap::new(),
            named_fonts: HashMap::new(),
            loaded_custom_hitsounds: HashSet::new(),
            custom_shader_layouts: HashMap::new(),
            video_states: Vec::new(),
            ending: Default::default(),
            negative_length_hold: false,
            note_uniform_scale: false,
            dpi: judge::DEFAULT_DPI,
        }
    }
}

impl PhigrosConfig {
    /// Clears chart-bundle-derived asset state while preserving user settings and the
    /// resource-pack-provided named font table supplied by the caller.
    pub fn reset_loaded_assets(&mut self, pack_named_fonts: HashMap<String, FontId>) {
        self.has_background_texture = false;
        self.has_outer_background_texture = false;
        self.background_aspect = 16.0 / 9.0;
        self.custom_line_textures.clear();
        self.custom_shader_layouts.clear();
        self.video_states.clear();
        self.loaded_custom_hitsounds.clear();
        self.named_fonts = pack_named_fonts;
    }
}

pub struct PhigrosMode {
    pub config: PhigrosConfig,
    pub chart: PhigrosChart,
    pub judge: JudgeEngine,
    now_sec: f64,
    outro_flushed: bool,
    external_autoplay_hitsounds: bool,
}

impl PhigrosMode {
    pub fn from_rpe_json(
        chart_json: &str,
        extra_json: Option<&str>,
        config: PhigrosConfig,
    ) -> Result<Self, ModeError> {
        let chart = parse_rpe_chart(chart_json, extra_json)?;
        let profile = if config.challenge_mode {
            JudgementProfile::challenge()
        } else {
            JudgementProfile::standard()
        };
        let judge = JudgeEngine::new(&chart, config.autoplay, profile, config.dpi);
        Ok(Self {
            config,
            chart,
            judge,
            now_sec: 0.0,
            outro_flushed: false,
            external_autoplay_hitsounds: false,
        })
    }

    pub fn new_sample(config: PhigrosConfig) -> Self {
        Self::from_rpe_json(sample_rpe_chart_json(), Some(sample_extra_json()), config)
            .expect("built-in sample RPE chart must parse cleanly")
    }

    #[inline]
    pub fn chart_meta(&self) -> &ChartMeta {
        &self.chart.meta
    }

    #[inline]
    pub fn duration_sec(&self) -> f64 {
        self.chart.duration_sec
    }

    #[inline]
    pub fn chart_zero_sec(&self) -> f64 {
        -self.chart.meta.offset_ms / 1000.0
    }

    #[inline]
    pub fn finish_sec(&self) -> f64 {
        self.chart.duration_sec + OUTRO_DURATION_SEC
    }

    #[inline]
    pub fn now_sec(&self) -> f64 {
        self.now_sec
    }

    #[inline]
    pub fn score(&self) -> u32 {
        self.judge.score(self.chart.hittable_count)
    }

    #[inline]
    pub fn accuracy(&self) -> f64 {
        self.judge.accuracy()
    }

    #[inline]
    pub fn combo(&self) -> u32 {
        self.judge.combo
    }

    #[inline]
    pub fn max_combo(&self) -> u32 {
        self.judge.max_combo
    }

    #[inline]
    pub fn counts(&self) -> (u32, u32, u32, u32) {
        (
            self.judge.perfect,
            self.judge.good,
            self.judge.bad,
            self.judge.miss,
        )
    }

    #[inline]
    pub fn play_result(&self) -> PhigrosPlayResult {
        self.judge.play_result(&self.chart)
    }

    #[inline]
    pub fn set_chart_flip(&mut self, flip: ChartFlip) {
        self.config.chart_flip = flip;
    }

    #[inline]
    pub fn set_autoplay(&mut self, autoplay: bool) {
        if self.config.autoplay == autoplay {
            return;
        }
        self.config.autoplay = autoplay;
        self.reset_judgement_at(self.now_sec);
    }

    pub fn reset_judgement_at(&mut self, now_sec: f64) {
        let profile = self.judge.profile.clone();
        self.now_sec = now_sec;
        self.outro_flushed = now_sec >= self.chart.duration_sec;
        self.judge = JudgeEngine::new(&self.chart, self.config.autoplay, profile, self.config.dpi);
        self.judge.emit_autoplay_hitsounds = !self.external_autoplay_hitsounds;
        self.judge.last_now_sec = now_sec;
        self.judge.last_judge_sec = now_sec;
        self.judge.suppress_hit_effects_through(now_sec);
    }

    #[inline]
    pub fn set_challenge_mode(&mut self, challenge: bool) {
        self.config.challenge_mode = challenge;
        self.judge.profile = if challenge {
            JudgementProfile::challenge()
        } else {
            JudgementProfile::standard()
        };
    }

    #[inline]
    pub fn set_aspect_policy(&mut self, policy: AspectPolicy) {
        self.config.aspect_policy = policy;
    }

    #[inline]
    pub fn effective_aspect_bounds(&self) -> (f32, f32) {
        let min_a = self
            .config
            .min_aspect
            .or(self.chart.meta.min_aspect)
            .unwrap_or(RPE_MIN_ASPECT)
            .max(0.1);
        let max_a = self
            .config
            .max_aspect
            .or(self.chart.meta.max_aspect)
            .unwrap_or(RPE_MAX_ASPECT)
            .max(min_a);
        (min_a, max_a)
    }

    fn layout(&self, viewport: playless_mode_api::ViewportMetrics) -> PlayfieldLayout {
        PlayfieldLayout::compute(
            viewport,
            self.config.aspect_policy,
            self.effective_aspect_bounds(),
            self.config.note_scale,
            self.config.skin.tap_w,
        )
    }

    fn render_opts(&self) -> RenderOptions {
        RenderOptions {
            user_note_scale: self.config.note_scale,
            negative_length_hold: self.config.negative_length_hold,
            note_uniform_scale: self.config.note_uniform_scale,
            note_size_override: 1.0,
            combo_label: self.config.combo_label.clone(),
            hide_score_subline: self.config.hide_score_subline,
            line_thickness: self.config.line_thickness,
            fc_ap_indicator: self.config.fc_ap_indicator,
            simultaneous_note_hint: self.config.simultaneous_note_hint,
            has_background_texture: self.config.has_background_texture,
            has_outer_background_texture: self.config.has_outer_background_texture,
            background_aspect: self.config.background_aspect,
            flip: self.config.chart_flip,
            skin: self.config.skin.clone(),
            custom_line_textures: self.config.custom_line_textures.clone(),
            named_fonts: self.config.named_fonts.clone(),
            custom_shader_layouts: self.config.custom_shader_layouts.clone(),
            video_states: self.config.video_states.clone(),
        }
    }
}

impl GameMode for PhigrosMode {
    fn info(&self) -> ModeInfo {
        ModeInfo {
            id: "phigros-rpe",
            name: "Phigros (RPE)",
            version: "0.3.0",
        }
    }

    fn aspect_policy(&self) -> AspectPolicy {
        let (min, max) = self.effective_aspect_bounds();
        match self.config.aspect_policy {
            AspectPolicy::Fill => AspectPolicy::Clamped { min, max },
            other => other,
        }
    }

    fn timeline(&self) -> &MusicalTimeline {
        &self.chart.timeline
    }

    fn step(&mut self, ctx: &StepContext, inputs: &[TimestampedInput]) -> StepOutput {
        let prev_sec = self.now_sec;
        self.now_sec = ctx.music_time.as_secs_f64();
        let judge_sec = ctx.judge_time.as_secs_f64();
        let chart_zero = self.chart_zero_sec();
        if self.now_sec < chart_zero {
            self.judge.last_now_sec = self.now_sec;
            self.judge.last_judge_sec = judge_sec;
            return StepOutput::default();
        }
        let layout = self.layout(ctx.viewport);
        let mut audio_triggers = Vec::new();
        if self.now_sec >= self.chart.duration_sec {
            if !self.outro_flushed {
                if prev_sec < self.chart.duration_sec {
                    self.judge.step(
                        &self.chart,
                        self.chart.duration_sec,
                        judge_sec.min(self.chart.duration_sec),
                        ctx.playback_rate,
                        inputs,
                        &layout,
                        self.config.chart_flip,
                        &self.config.loaded_custom_hitsounds,
                        &mut audio_triggers,
                    );
                }
                self.judge
                    .flush_at_end(&self.chart, self.chart.duration_sec);
                self.outro_flushed = true;
            } else {
                let frame_dt = (self.now_sec - prev_sec).max(0.0);
                self.judge.tick_outro(
                    self.now_sec,
                    frame_dt,
                    ctx.playback_rate,
                    self.chart.hittable_count,
                );
            }
            return StepOutput {
                audio_triggers,
                finished: self.now_sec >= self.finish_sec(),
            };
        }
        self.judge.step(
            &self.chart,
            self.now_sec,
            judge_sec,
            ctx.playback_rate,
            inputs,
            &layout,
            self.config.chart_flip,
            &self.config.loaded_custom_hitsounds,
            &mut audio_triggers,
        );
        StepOutput {
            audio_triggers,
            finished: false,
        }
    }

    fn evaluate_at(&mut self, ctx: &EvalContext) {
        self.now_sec = ctx.music_time.as_secs_f64();
        if self.config.autoplay {
            let layout = self.layout(ctx.viewport);
            self.judge.evaluate_autoplay_at(
                &self.chart,
                self.now_sec,
                ctx.viewport,
                &layout,
                self.config.chart_flip,
            );
        } else {
            self.judge.last_now_sec = self.now_sec;
        }
    }

    fn build_frame(&self, ctx: &EvalContext, out: &mut FramePacket) {
        let eval_sec = ctx.music_time.as_secs_f64();
        let layout = self.layout(ctx.viewport);
        build_phigros_frame(
            &self.chart,
            &self.judge,
            eval_sec,
            &layout,
            &self.render_opts(),
            out,
        );
        // Keep the pause target usable on high-density touch displays.
        if let Some(region) = out
            .actions
            .iter_mut()
            .find(|r| r.id == playless_mode_api::PAUSE_ACTION)
        {
            region.size = region.size.map(|v| v.max(44. * ctx.viewport.scale_factor));
        }
    }

    fn on_pause(&mut self) {
        self.judge.clear_active_inputs();
    }

    fn on_seek(&mut self, target: playless_core::MusicTime) {
        self.on_seek_at(target, target);
    }

    fn on_seek_at(&mut self, render: playless_core::MusicTime, judge: playless_core::MusicTime) {
        self.now_sec = render.as_secs_f64();
        self.outro_flushed = self.now_sec >= self.chart.duration_sec;
        self.judge
            .on_seek_at(&self.chart, self.now_sec, judge.as_secs_f64());
    }

    fn supports_autoplay_lookahead(&self) -> bool {
        true
    }

    fn is_autoplay(&self) -> bool {
        self.config.autoplay
    }

    fn set_external_autoplay_hitsounds(&mut self, external: bool) {
        self.external_autoplay_hitsounds = external;
        self.judge.emit_autoplay_hitsounds = !external;
    }

    fn collect_autoplay_hitsounds(
        &self,
        from_chart_time: playless_core::MusicTime,
        to_chart_time: playless_core::MusicTime,
        out: &mut Vec<playless_mode_api::AudioTrigger>,
    ) {
        if !self.config.autoplay || to_chart_time < from_chart_time {
            return;
        }
        let from_sec = from_chart_time.as_secs_f64();
        let to_sec = to_chart_time.as_secs_f64();
        let start_idx = self
            .chart
            .notes
            .partition_point(|note| note.hit_time_sec <= from_sec);
        for note in &self.chart.notes[start_idx..] {
            if note.hit_time_sec > to_sec {
                break;
            }
            if note.is_fake {
                continue;
            }
            out.push(playless_mode_api::AudioTrigger::PlayHitsound {
                id: judge::hitsound_id_for_note(
                    &self.chart,
                    note,
                    &self.config.loaded_custom_hitsounds,
                ),
                gain: 0.75,
                at_music_time: Some(playless_core::MusicTime::from_secs_f64(note.hit_time_sec)),
            });
        }
    }

    fn restart(&mut self, target: playless_core::MusicTime) {
        self.reset_judgement_at(target.as_secs_f64());
    }

    fn start_time(&self) -> playless_core::MusicTime {
        playless_core::MusicTime::from_secs_f64(-INTRO_DURATION_SEC)
    }

    fn can_pause(&self) -> bool {
        self.now_sec >= self.chart_zero_sec() && self.now_sec < self.chart.duration_sec
    }

    fn can_seek(&self) -> bool {
        self.config.autoplay
    }

    fn preview_frame(&self, ctx: &EvalContext, out: &mut FramePacket) {
        let layout = self.layout(ctx.viewport);
        let mut preview = JudgeEngine::new(
            &self.chart,
            true,
            self.judge.profile.clone(),
            self.config.dpi,
        );
        let time = ctx.music_time.as_secs_f64();
        preview.evaluate_autoplay_at(
            &self.chart,
            time,
            ctx.viewport,
            &layout,
            self.config.chart_flip,
        );
        build_phigros_frame(
            &self.chart,
            &preview,
            time,
            &layout,
            &self.render_opts(),
            out,
        );
    }

    fn summary(&self) -> Option<playless_mode_api::RunSummary> {
        let r = self.play_result();
        let grade = r.rank.as_str();
        let meta = &self.chart.meta;
        Some(playless_mode_api::RunSummary {
            title: meta.name.clone(),
            artist: meta.composer.clone(),
            difficulty: meta.level.clone(),
            duration_sec: self.duration_sec(),
            score: r.score,
            chart_score: None,
            accuracy: r.accuracy,
            max_combo: r.max_combo,
            std_dev_ms: r.std_dev_ms,
            grade,
            judgements: vec![
                ("Perfect", r.perfect),
                ("Good", r.good),
                ("Bad", r.bad),
                ("Miss", r.miss),
            ],
            autoplay: r.autoplay,
            challenge: r.challenge_mode,
            artwork: self
                .config
                .has_background_texture
                .then_some((PhigrosTextureSlots::ARTWORK, self.config.background_aspect)),
            grade_image: self.config.ending.images.get(grade).copied(),
            ending_clip: self.config.ending.music,
            ending_loop_sec: self.config.ending.loop_sec,
        })
    }

    fn snapshot(&self) -> Option<Vec<u8>> {
        serde_json::to_vec(&self.judge).ok()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), ModeError> {
        let restored: JudgeEngine = serde_json::from_slice(data)
            .map_err(|e| ModeError(format!("failed to decode PhigrosMode snapshot: {e}")))?;
        self.now_sec = restored.last_now_sec;
        self.outro_flushed = self.now_sec >= self.chart.duration_sec;
        self.judge = restored;
        Ok(())
    }
}

impl SceneInspectable for PhigrosMode {
    fn hit_test(&self, screen_px: [f32; 2], ctx: &EvalContext) -> Option<SceneHit> {
        let now_sec = ctx.music_time.as_secs_f64();
        let layout = self.layout(ctx.viewport);
        let poses = evaluate_line_poses(&self.chart, now_sec, &layout, self.config.chart_flip);
        let pick_r = 18.0 * layout.ppu_x.max(0.5);

        // Check judge line origins in reverse draw order first -> returns `line_index as u64`.
        for &idx in self.chart.line_draw_order.iter().rev() {
            let p = &poses[idx];
            let dx = screen_px[0] - p.center_px[0];
            let dy = screen_px[1] - p.center_px[1];
            let dist_sq = dx * dx + dy * dy;
            if dist_sq <= pick_r * pick_r {
                return Some(SceneHit {
                    id: format!("line_{idx}"),
                    index: Some(idx as u64),
                    kind: SceneHitKind::Node,
                    local_pos: [dx as f64, dy as f64],
                    distance_px: dist_sq.sqrt(),
                });
            }
        }
        None
    }

    fn build_overlay(&self, ctx: &EvalContext, opts: &OverlayOptions, out: &mut FramePacket) {
        if !opts.show_anchors && opts.selected_ids.is_empty() && opts.hovered_id.is_none() {
            return;
        }
        let now_sec = ctx.music_time.as_secs_f64();
        let layout = self.layout(ctx.viewport);
        let poses = evaluate_line_poses(&self.chart, now_sec, &layout, self.config.chart_flip);

        for (idx, pose) in poses.iter().enumerate() {
            if pose.alpha_raw < 0.0 {
                continue;
            }
            let id = format!("line_{idx}");
            let is_selected = opts.selected_ids.iter().any(|s| s == &id);
            if !opts.show_anchors && !is_selected && opts.hovered_id.as_deref() != Some(id.as_str())
            {
                continue;
            }
            let col = if is_selected {
                [1.0, 0.82, 0.25, 0.95]
            } else {
                [0.25, 0.95, 0.65, 0.85]
            };
            out.push_quad(
                render::LAYER_STAGE,
                render::SORT_OVERLAY,
                QuadDraw::solid(pose.center_px, [10.0, 2.0], pose.rot_rad, col),
            );
            out.push_quad(
                render::LAYER_STAGE,
                render::SORT_OVERLAY,
                QuadDraw::solid(pose.center_px, [2.0, 10.0], pose.rot_rad, col),
            );
            out.push_text(
                render::LAYER_STAGE,
                render::SORT_OVERLAY + 1,
                TextDraw::new(
                    [pose.center_px[0] + 10.0, pose.center_px[1] - 12.0],
                    11.0,
                    col,
                    TextAlign::Left,
                    format!("L{idx}"),
                ),
            );
        }
        out.sort_layers();
    }
}

#[cfg(test)]
mod tests {
    use playless_core::{HostTime, MusicTime};
    use playless_draw::TextureId;
    use playless_input::{InputDeviceId, PointerId, PointerPhase, RawInputKind, TimestampedInput};
    use playless_mode_api::{EvalContext, GameMode, StepContext, ViewportMetrics};

    use super::*;
    use crate::rpe_compat::easing::EasingSpec;
    use crate::rpe_compat::ir::{NoiseBlockIr, SpeedEvent, SpeedLayer, interpolate_rpe_text};

    fn is_hud_depth(sort_key: i32) -> bool {
        (depth_to_sort_key(render::HUD_DEPTH_PAUSE)..=depth_to_sort_key(render::HUD_DEPTH_LEVEL))
            .contains(&sort_key)
    }

    #[test]
    fn manual_evaluate_does_not_autoplay_and_toggling_off_clears_autoplay_results() {
        let vp = ViewportMetrics::from_physical(640, 360);
        let mut mode = PhigrosMode::new_sample(PhigrosConfig::default());

        mode.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(10.0),
            viewport: vp,
        });
        assert_eq!(mode.counts(), (0, 0, 0, 0));
        assert!(
            mode.judge
                .states
                .iter()
                .all(|state| state.phase == crate::rpe_compat::judge::NotePhase::Pending)
        );

        mode.set_autoplay(true);
        mode.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(10.0),
            viewport: vp,
        });
        assert!(mode.counts().0 > 0);

        mode.set_autoplay(false);
        assert_eq!(mode.counts(), (0, 0, 0, 0));
        assert!(
            mode.judge
                .states
                .iter()
                .all(|state| state.phase == crate::rpe_compat::judge::NotePhase::Pending)
        );
    }

    #[test]
    fn autoplay_hold_hit_effect_ticks_continue_after_tail_across_bpm_changes() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "HoldFxTail", "offset": 0 },
          "BPMList": [
            { "startTime": [0, 0, 1], "bpm": 60.0 },
            { "startTime": [1, 0, 1], "bpm": 120.0 }
          ],
          "judgeLineList": [{
            "notes": [
              { "type": 2, "startTime": [0, 0, 1], "endTime": [2, 1, 2], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(640, 360);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        mode.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(2.0),
            viewport: vp,
        });

        let mut tick_times = mode
            .judge
            .hit_effects
            .iter()
            .filter(|effect| effect.note_id == 0)
            .map(|effect| effect.spawn_sec)
            .collect::<Vec<_>>();
        tick_times.sort_by(f64::total_cmp);
        assert_eq!(tick_times.len(), 1);
        assert!((tick_times[0] - 1.50).abs() < 1e-6);
    }

    #[test]
    fn cover_hold_clips_the_body_at_the_judgment_line() {
        fn render_hold(above: u8, head_height: f64, tail_height: f64) -> Vec<QuadDraw> {
            let json = format!(
                r#"{{
                  "META": {{ "RPEVersion": 170, "name": "PartialHold", "offset": 0 }},
                  "BPMList": [{{ "startTime": [0, 0, 1], "bpm": 60.0 }}],
                  "judgeLineList": [{{
                    "isCover": 1,
                    "eventLayers": [{{ "speedEvents": [
                      {{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": -1.5, "end": -1.5, "easingType": 1 }}
                    ] }}],
                    "notes": [{{ "type": 2, "startTime": [4, 0, 1], "endTime": [6, 0, 1], "positionX": 0.0, "speed": 1.0, "above": {above} }}]
                  }}]
                }}"#
            );
            let vp = ViewportMetrics::from_physical(1280, 720);
            let mut mode = PhigrosMode::from_rpe_json(&json, None, PhigrosConfig::default())
                .expect("partial-cover fixture parses");

            // At t=2 the negative-speed line height is -3. Set the endpoint
            // heights to exercise each side of the judgment-line crossing.
            mode.chart.notes[0].baked_height = head_height;
            mode.chart.notes[0].end_height = tail_height;
            let mut packet = FramePacket::default();
            mode.build_frame(
                &EvalContext {
                    music_time: MusicTime::from_secs_f64(2.0),
                    viewport: vp,
                },
                &mut packet,
            );

            packet
                .layers
                .iter()
                .flat_map(|layer| layer.quads.iter().copied())
                .collect()
        }

        let vp = ViewportMetrics::from_physical(1280, 720);
        for above in [1, 0] {
            let quads = render_hold(above, -5.0, -2.0);
            let body = quads
                .iter()
                .find(|quad| quad.texture == PhigrosTextureSlots::HOLD_BODY)
                .expect("clipped hold body remains visible");
            assert!(body.size[1] > 0.0);
            assert!(
                !quads
                    .iter()
                    .any(|quad| quad.texture == PhigrosTextureSlots::HOLD_HEAD),
                "the head behind the judgment line stays covered"
            );
            assert!(
                quads
                    .iter()
                    .any(|quad| quad.texture == PhigrosTextureSlots::HOLD_TAIL),
                "the tail beyond the judgment line remains visible"
            );
            let layout = PlayfieldLayout::compute(
                vp,
                AspectPolicy::FixedAspect(16.0 / 9.0),
                (1.0, 16.0 / 9.0),
                1.0,
                1000.0,
            );
            let expected_side = if above == 1 { -1.0 } else { 1.0 };
            assert_eq!((body.pos[1] - layout.pf_center_y).signum(), expected_side);
            assert!((body.size[1] - 1.0 * layout.speed_px_per_sec).abs() < 1e-3);
        }

        let head_only_quads = render_hold(1, -1.0, -4.0);
        assert!(
            head_only_quads
                .iter()
                .any(|quad| quad.texture == PhigrosTextureSlots::HOLD_HEAD),
            "a head on the visible side remains visible when the tail is covered"
        );
        assert!(
            !head_only_quads.iter().any(|quad| matches!(
                quad.texture,
                PhigrosTextureSlots::HOLD_BODY | PhigrosTextureSlots::HOLD_TAIL
            )),
            "body and tail stay covered while the head is visible"
        );

        let tail_only_quads = render_hold(1, -1.0, -2.0);
        let tail = tail_only_quads
            .iter()
            .find(|quad| quad.texture == PhigrosTextureSlots::HOLD_TAIL)
            .expect("a visible tail is emitted even when the raw body length is negative");
        assert!(
            !tail_only_quads
                .iter()
                .any(|quad| quad.texture == PhigrosTextureSlots::HOLD_BODY),
            "a reversed endpoint pair does not create a negative-length body"
        );
        let layout = PlayfieldLayout::compute(
            vp,
            AspectPolicy::FixedAspect(16.0 / 9.0),
            (1.0, 16.0 / 9.0),
            1.0,
            1000.0,
        );
        let expected_tail_y =
            layout.pf_center_y - (layout.speed_px_per_sec + 25.0 * layout.note_scale_base);
        assert!(
            (tail.pos[1] - expected_tail_y).abs() < 1e-3,
            "the tail remains anchored at tailDist when the body is clipped"
        );
    }

    #[test]
    fn rpe_parser_handles_lenient_version_bpmfactor_empty_layers_and_yoffset() {
        let json = r#"{
          "META": { "RPEVersion": "170", "name": "EdgeTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 120.0 }],
          "judgeLineList": [{
            "bpmfactor": 0.5,
            "eventLayers": [null, { "speedEvents": [] }],
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "yOffset": 50.0, "speed": 2.0, "alpha": 256, "above": 2 }
            ]
          }]
        }"#;
        let chart = parse_rpe_chart(json, None).expect("lenient parse");
        assert_eq!(chart.meta.rpe_version, Some(170));
        assert_eq!(chart.notes.len(), 1);
        let n = &chart.notes[0];
        // bpm_line = 120 / 0.5 = 240 BPM => 1 beat = 0.25s
        assert!((n.hit_time_sec - 0.25).abs() < 1e-6);
        assert!((n.y_offset_scaled - 100.0).abs() < 1e-6);
        assert!((n.alpha - 1.0).abs() < 1e-6);
        assert!(!n.above);
    }

    #[test]
    fn overlapping_and_symmetric_speed_events_integrate_accurately() {
        let e1 = SpeedEvent::new(0.0, 2.0, 0.0, 4.0, 4.0, -4.0, EasingSpec::default());
        let layer_sym = SpeedLayer::build(vec![e1.clone()], true);
        // Symmetric 4 -> -4 linear over 2s: peak at t=1 is (4+0)/2 * 1 = 2.0; full at t=2 is 0.0!
        assert!((layer_sym.height_at(1.0, true) - 2.0).abs() < 1e-9);
        assert!(layer_sym.height_at(2.0, true).abs() < 1e-9);

        // Overlapping events sum independently
        let ea = SpeedEvent::new(0.0, 4.0, 0.0, 8.0, 2.0, 2.0, EasingSpec::default());
        let eb = SpeedEvent::new(1.0, 3.0, 2.0, 6.0, 3.0, 3.0, EasingSpec::default());
        let overlap = SpeedLayer::build(vec![ea, eb], true);
        // At t=2.0: ea contributed 2*2=4, eb contributed 3*1=3 => 7.0
        assert!((overlap.height_at(2.0, true) - 7.0).abs() < 1e-9);
        // At t=5.0: ea full=8 + eb full=6 + trailing (5-4)*2.0 = 16.0
        assert!((overlap.height_at(5.0, true) - 16.0).abs() < 1e-9);
    }

    #[test]
    fn text_percent_p_and_unicode_transitions_preserve_precision() {
        assert_eq!(interpolate_rpe_text("%P%100", "%P%200", 1.25), "225");
        assert_eq!(interpolate_rpe_text("%P%1.0", "%P%2.0", 0.5), "1.500");
        assert_eq!(interpolate_rpe_text("", "你好世界", 0.5), "你好");
    }

    #[test]
    fn standard_judgement_bad_shrink_yellow_red_protection_and_flick_work() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "JudgeSpec", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 3, "startTime": [2, 0, 1], "endTime": [2, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 1, "startTime": [2, 3, 25], "endTime": [2, 3, 25], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(1280, 720);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Tap note at t=1.0s hit at t=0.80s (dt = +200ms) at dx = 1.5wu:
        // Bad shrink B' = 0.22 - (1.5 - 0.9)*0.08*0.5 = 0.196s -> 0.200 > 0.196 => NOT matched as Bad!
        let layout = mode.layout(vp);
        let edge_px = [
            layout.pf_center_x + 1.5 * layout.world_unit_px,
            layout.pf_center_y,
        ];
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(0.80),
                judge_time: MusicTime::from_secs_f64(0.80),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(800),
                music_time: MusicTime::from_secs_f64(0.80),
                kind: RawInputKind::Pointer {
                    id: PointerId(1),
                    phase: PointerPhase::Down,
                    pos_px: edge_px,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert_eq!(
            mode.counts().2,
            0,
            "Bad shrink should reject early 200ms @ 1.5wu"
        );

        // Now hit center at t=0.95s (dt = +50ms < 80ms) => Perfect!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(0.95),
                judge_time: MusicTime::from_secs_f64(0.95),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(950),
                music_time: MusicTime::from_secs_f64(0.95),
                kind: RawInputKind::Pointer {
                    id: PointerId(2),
                    phase: PointerPhase::Down,
                    pos_px: [layout.pf_center_x, layout.pf_center_y],
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert_eq!(mode.counts().0, 1);

        // Red Note Protection: Flick at t=2.00s, Tap at t=2.12s.
        // Tapping at t=2.01s hits Flick as closest in CheckNote, protecting Tap without marking Flick!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(2.01),
                judge_time: MusicTime::from_secs_f64(2.01),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(2010),
                music_time: MusicTime::from_secs_f64(2.01),
                kind: RawInputKind::Pointer {
                    id: PointerId(3),
                    phase: PointerPhase::Down,
                    pos_px: [layout.pf_center_x, layout.pf_center_y],
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert!(
            !mode.judge.states[2].click_matched,
            "Red note protected later Tap"
        );
        assert!(
            !mode.judge.states[1].click_matched,
            "Flick did not consume click_matched"
        );

        // Fast swipe triggers Flick!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(2.02),
                judge_time: MusicTime::from_secs_f64(2.02),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(2020),
                music_time: MusicTime::from_secs_f64(2.02),
                kind: RawInputKind::Pointer {
                    id: PointerId(3),
                    phase: PointerPhase::Move,
                    pos_px: [layout.pf_center_x + 40.0, layout.pf_center_y],
                    pos_norm: [0.55, 0.5],
                },
            }],
        );
        assert_eq!(mode.counts().0, 2, "Swipe resolves Flick to Perfect");
    }

    #[test]
    fn noise_blocks_shield_finger_until_lifted() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "NoiseTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(1280, 720);
        let mut mode = PhigrosMode::from_rpe_json(json, None, PhigrosConfig::default()).unwrap();
        mode.chart.noise_blocks.push(NoiseBlockIr {
            enable_sec: 0.0,
            disable_sec: 5.0,
            center_wu: [0.0, 0.0],
            size_wu: [4.0, 4.0],
            rot_rad: 0.0,
            is_subtract: false,
        });
        let layout = mode.layout(vp);
        // Press inside noise block -> blocked!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.0),
                judge_time: MusicTime::from_secs_f64(1.0),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(1000),
                music_time: MusicTime::from_secs_f64(1.0),
                kind: RawInputKind::Pointer {
                    id: PointerId(1),
                    phase: PointerPhase::Down,
                    pos_px: [layout.pf_center_x, layout.pf_center_y],
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert_eq!(mode.counts().0, 0, "Blocked finger cannot score Tap");
    }

    #[test]
    fn autoplay_seek_parity_and_snapshot_roundtrip() {
        let vp = ViewportMetrics::from_physical(640, 360);
        let mut stepped = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            ..Default::default()
        });
        let mut t = 0.0_f64;
        while t <= 3.0 {
            stepped.step(
                &StepContext {
                    music_time: MusicTime::from_secs_f64(t),
                    judge_time: MusicTime::from_secs_f64(t),
                    playback_rate: 1.0,
                    viewport: vp,
                },
                &[],
            );
            t += 1.0 / 60.0;
        }
        let mut pkt_stepped = FramePacket::default();
        stepped.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(3.0),
                viewport: vp,
            },
            &mut pkt_stepped,
        );

        let mut jumped = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            ..Default::default()
        });
        jumped.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(5.0),
            viewport: vp,
        });
        jumped.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(3.0),
            viewport: vp,
        });
        let mut pkt_jumped = FramePacket::default();
        jumped.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(3.0),
                viewport: vp,
            },
            &mut pkt_jumped,
        );

        let mut jumped_direct = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            ..Default::default()
        });
        jumped_direct.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(3.0),
            viewport: vp,
        });
        let mut pkt_jumped_direct = FramePacket::default();
        jumped_direct.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(3.0),
                viewport: vp,
            },
            &mut pkt_jumped_direct,
        );

        assert_eq!(stepped.score(), jumped.score());
        assert_eq!(stepped.combo(), jumped.combo());
        assert!(stepped.judge.display_score() <= stepped.score() as f64);
        assert_eq!(pkt_stepped.layers.len(), pkt_jumped.layers.len());
        for (a, b) in pkt_stepped.layers.iter().zip(&pkt_jumped.layers) {
            assert_eq!(a.quads, b.quads);
            assert_eq!(a.meshes, b.meshes);
            if a.sort_key == depth_to_sort_key(render::HUD_DEPTH_SCORE) {
                // Stepped autoplay smooths the score display while a direct seek snaps it.
                assert_eq!(a.texts.len(), b.texts.len());
            } else {
                assert_eq!(a.texts, b.texts);
            }
        }
        assert_eq!(pkt_jumped.layers.len(), pkt_jumped_direct.layers.len());
        for (a, b) in pkt_jumped.layers.iter().zip(&pkt_jumped_direct.layers) {
            assert_eq!(a.quads, b.quads);
            assert_eq!(a.meshes, b.meshes);
            assert_eq!(a.texts, b.texts);
        }

        let snap = stepped.snapshot().expect("snapshot");
        let mut restored = PhigrosMode::new_sample(PhigrosConfig::default());
        restored.restore(&snap).expect("restore");
        assert_eq!(restored.score(), stepped.score());
        assert_eq!(restored.judge.states.len(), stepped.judge.states.len());
        assert!(matches!(
            restored.judge.states[0].phase,
            crate::rpe_compat::judge::NotePhase::Completed(PhigrosGrade::Perfect)
        ));
    }

    #[test]
    fn challenge_windows_yellow_protection_and_hold_tail_settle_work() {
        let mut prof = JudgementProfile::challenge();
        for _ in 0..10 {
            prof.record_frame_dt(1.0 / 60.0);
        }
        let (p, g, b, d, f) = prof.windows();
        let pad = 0.5 / 60.0;
        assert!((p - (0.04 + pad)).abs() < 1e-6);
        assert!((g - (0.09 + pad)).abs() < 1e-6);
        assert!((b - (0.14 + pad)).abs() < 1e-6);
        assert!((d - 0.10).abs() < 1e-6);
        assert!((f - 1.75 * p).abs() < 1e-6);

        let json = r#"{
          "META": { "RPEVersion": 170, "name": "HoldAndYellow", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 1, "startTime": [1, 3, 25], "endTime": [1, 3, 25], "positionX": 0.0, "above": 1 },
              { "type": 2, "startTime": [3, 0, 1], "endTime": [4, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(1280, 720);
        let mut mode = PhigrosMode::from_rpe_json(json, None, PhigrosConfig::default()).unwrap();
        let layout = mode.layout(vp);
        let center = [layout.pf_center_x, layout.pf_center_y];

        // Tap at t=1.01s -> Yellow note protection: Drag at 1.00s absorbs click_matched, protecting Tap at 1.12s!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.01),
                judge_time: MusicTime::from_secs_f64(1.01),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(1010),
                music_time: MusicTime::from_secs_f64(1.01),
                kind: RawInputKind::Pointer {
                    id: PointerId(10),
                    phase: PointerPhase::Down,
                    pos_px: center,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert_eq!(mode.counts().0, 1, "Drag settles Perfect");
        assert!(
            !mode.judge.states[1].click_matched,
            "Later Tap was protected"
        );

        // Hold head hit at t=3.02s, release briefly at t=3.20s (within 50ms lift grace), re-hold at t=3.23s,
        // and settle cleanly past 3.79s (> tailTime - 220ms = 3.78s)!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(3.02),
                judge_time: MusicTime::from_secs_f64(3.02),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(3020),
                music_time: MusicTime::from_secs_f64(3.02),
                kind: RawInputKind::Pointer {
                    id: PointerId(11),
                    phase: PointerPhase::Down,
                    pos_px: center,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(3.20),
                judge_time: MusicTime::from_secs_f64(3.20),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(3200),
                music_time: MusicTime::from_secs_f64(3.20),
                kind: RawInputKind::Pointer {
                    id: PointerId(11),
                    phase: PointerPhase::Up,
                    pos_px: center,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        // 30ms later (inside 50ms grace), re-grab with another finger!
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(3.23),
                judge_time: MusicTime::from_secs_f64(3.23),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(3230),
                music_time: MusicTime::from_secs_f64(3.23),
                kind: RawInputKind::Pointer {
                    id: PointerId(12),
                    phase: PointerPhase::Down,
                    pos_px: center,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        // Settle past 3.78s (4.0 - 0.22)
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(3.80),
                judge_time: MusicTime::from_secs_f64(3.80),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(matches!(
            mode.judge.states[2].phase,
            crate::rpe_compat::judge::NotePhase::Completed(PhigrosGrade::Perfect)
        ));
    }

    #[test]
    fn hud_emits_phizone_subline_when_enabled_and_hides_on_video_export() {
        let vp = ViewportMetrics::from_physical(1620, 1080);
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(2.0),
            viewport: vp,
        };

        // 1. Live Autoplay: shows COMBO + AUTOPLAY sub-line at alpha 0.7.
        let mut auto_mode = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            hide_score_subline: false,
            ..Default::default()
        });
        auto_mode.evaluate_at(&eval);
        let mut pkt_auto = FramePacket::default();
        auto_mode.build_frame(&eval, &mut pkt_auto);
        let ui_texts_auto: Vec<&TextDraw> = pkt_auto
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .flat_map(|l| &l.texts)
            .collect();
        assert!(ui_texts_auto.iter().any(|t| t.text == "COMBO"));
        let sub_auto = ui_texts_auto
            .iter()
            .find(|t| t.text == "AUTOPLAY")
            .expect("autoplay subline present");
        assert!((sub_auto.color[3] - 0.7).abs() < 1e-4);

        // 2. Live Manual: shows `0.000 ms · 100.00%` sub-line.
        let manual_mode = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: false,
            hide_score_subline: false,
            ..Default::default()
        });
        let mut pkt_manual = FramePacket::default();
        manual_mode.build_frame(&eval, &mut pkt_manual);
        let ui_texts_manual: Vec<&TextDraw> = pkt_manual
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .flat_map(|l| &l.texts)
            .collect();
        assert!(
            ui_texts_manual
                .iter()
                .any(|t| t.text == "0.000 ms \u{00B7} 100.00%")
        );

        // 3. Video export (`hide_score_subline: true`): sub-line is omitted.
        let mut export_mode = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            hide_score_subline: true,
            ..Default::default()
        });
        export_mode.evaluate_at(&eval);
        let mut pkt_export = FramePacket::default();
        export_mode.build_frame(&eval, &mut pkt_export);
        let ui_texts_export: Vec<&TextDraw> = pkt_export
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .flat_map(|l| &l.texts)
            .collect();
        assert!(!ui_texts_export.iter().any(|t| t.text == "AUTOPLAY"));
        assert!(!ui_texts_export.iter().any(|t| t.text.contains("ms")));
    }

    #[test]
    fn manual_backward_seek_rewinds_plain_and_hold_notes_and_restores_counters() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "RewindTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 2, "startTime": [2, 0, 1], "endTime": [4, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Hit Tap at t=1.00s.
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.00),
                judge_time: MusicTime::from_secs_f64(1.00),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(1000),
                music_time: MusicTime::from_secs_f64(1.00),
                kind: RawInputKind::Key {
                    code: playless_input::KeyCode::KeyD,
                    pressed: true,
                },
            }],
        );
        assert_eq!(mode.counts(), (1, 0, 0, 0));
        assert_eq!(mode.combo(), 1);

        // Hold head hit at t=2.00s, held through settle at 3.80s.
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(2.00),
                judge_time: MusicTime::from_secs_f64(2.00),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(2000),
                music_time: MusicTime::from_secs_f64(2.00),
                kind: RawInputKind::Key {
                    code: playless_input::KeyCode::KeyF,
                    pressed: true,
                },
            }],
        );
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(3.85),
                judge_time: MusicTime::from_secs_f64(3.85),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert_eq!(mode.counts(), (2, 0, 0, 0));
        assert_eq!(mode.combo(), 2);

        // Seek back to t=1.50s (after Tap at 1.0, before Hold at 2.0..4.0).
        mode.on_seek(MusicTime::from_secs_f64(1.50));
        assert_eq!(mode.counts(), (1, 0, 0, 0));
        assert_eq!(mode.combo(), 1);
        assert!(matches!(
            mode.judge.states[0].phase,
            crate::rpe_compat::judge::NotePhase::Completed(PhigrosGrade::Perfect)
        ));
        assert_eq!(
            mode.judge.states[1].phase,
            crate::rpe_compat::judge::NotePhase::Pending,
            "rewound Hold must return to Pending so it can be hit again"
        );

        // Seek back to t=0.50s (before Tap as well).
        mode.on_seek(MusicTime::from_secs_f64(0.50));
        assert_eq!(mode.counts(), (0, 0, 0, 0));
        assert_eq!(mode.combo(), 0);
        assert_eq!(mode.score(), 0);
        assert_eq!(
            mode.judge.states[0].phase,
            crate::rpe_compat::judge::NotePhase::Pending
        );
    }

    #[test]
    fn manual_direct_backward_step_does_not_retain_future_hit_effects() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "ManualRewindFx", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: false,
                ..Default::default()
            },
        )
        .unwrap();

        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.00),
                judge_time: MusicTime::from_secs_f64(1.00),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(1000),
                music_time: MusicTime::from_secs_f64(1.00),
                kind: RawInputKind::Key {
                    code: playless_input::KeyCode::KeyD,
                    pressed: true,
                },
            }],
        );
        assert_eq!(mode.counts(), (1, 0, 0, 0));
        assert_eq!(mode.judge.hit_effects.len(), 1);

        // Direct backward step without on_seek must drop the effect permanently.
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(0.50),
                judge_time: MusicTime::from_secs_f64(0.50),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(mode.judge.hit_effects.is_empty());

        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.00),
                judge_time: MusicTime::from_secs_f64(1.00),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(
            mode.judge.hit_effects.is_empty(),
            "cleared future effects must not reappear when time catches up"
        );
    }

    #[test]
    fn autoplay_smooths_score_and_mutes_skipped_notes_on_forward_seek() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "AutoplaySmooth", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": -100.0, "above": 1 },
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 100.0, "above": 1 },
              { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Advance frame across t=1.00s chord: both simultaneous hitsounds must fire and display_score must smooth!
        let _ = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(0.99),
                judge_time: MusicTime::from_secs_f64(0.99),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        let out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.016),
                judge_time: MusicTime::from_secs_f64(1.016),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert_eq!(out.audio_triggers.len(), 2);
        assert_eq!(
            mode.judge.hit_effects.len(),
            2,
            "notes crossed within the 100ms real-time lag must still spawn hit effects"
        );
        let target = mode.score() as f64;
        let smoothed = mode.judge.display_score();
        assert!(
            smoothed > 0.0 && smoothed < target,
            "autoplay display_score ({smoothed}) should smoothly lag behind target ({target})"
        );

        // Now fast-forward jump straight from t=1.016s to t=5.30s without on_seek:
        // Note at 5.00s is 300ms behind (> 100ms mute guard) so hitsound must be muted!
        let jump_out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.30),
                judge_time: MusicTime::from_secs_f64(5.30),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(
            jump_out.audio_triggers.is_empty(),
            "notes jumped over by >= 100ms fast-forward must be muted"
        );
        assert!(
            mode.judge.hit_effects.is_empty(),
            "notes jumped over by >= 100ms fast-forward must not spawn hit effects"
        );
    }

    #[test]
    fn autoplay_seek_does_not_resurrect_trailing_hit_effects() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "AutoplaySeekFx", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 1, "startTime": [5, 1, 2], "endTime": [5, 1, 2], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Forward seek to 5.30s: note at 5.00s is inside the 0.6s effect window but was skipped.
        mode.on_seek(MusicTime::from_secs_f64(5.30));
        let step_out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.30),
                judge_time: MusicTime::from_secs_f64(5.30),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(step_out.audio_triggers.is_empty());
        assert!(
            mode.judge.hit_effects.is_empty(),
            "seek must not rebuild hit effects for notes before the target"
        );

        // The skipped note is still inside the trailing window, and must stay suppressed.
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.52),
                judge_time: MusicTime::from_secs_f64(5.52),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(
            mode.judge
                .hit_effects
                .iter()
                .all(|fx| (fx.spawn_sec - 5.52).abs() > 1e-6),
            "trailing skipped-note effects must remain suppressed after seek"
        );

        // A note crossed normally after the seek still spawns its hit effect.
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.55),
                judge_time: MusicTime::from_secs_f64(5.55),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(
            mode.judge
                .hit_effects
                .iter()
                .any(|fx| (fx.spawn_sec - 5.50).abs() < 1e-6),
            "notes crossed normally after seek must keep their hit effects"
        );
        assert!(
            mode.judge
                .hit_effects
                .iter()
                .all(|fx| (fx.spawn_sec - 5.50).abs() < 1e-6),
            "skipped notes before seek target must stay suppressed"
        );
    }

    #[test]
    fn autoplay_rewind_seek_suppresses_trailing_hit_effects() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "AutoplayRewindFx", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(4.99),
                judge_time: MusicTime::from_secs_f64(4.99),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        let out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.016),
                judge_time: MusicTime::from_secs_f64(5.016),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert_eq!(out.audio_triggers.len(), 1);
        assert_eq!(mode.judge.hit_effects.len(), 1);

        // Seek slightly backward across the hit, then keep playing forward.
        mode.on_seek(MusicTime::from_secs_f64(5.05));
        assert!(mode.judge.hit_effects.is_empty());
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.06),
                judge_time: MusicTime::from_secs_f64(5.06),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(5.30),
                judge_time: MusicTime::from_secs_f64(5.30),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        assert!(
            mode.judge.hit_effects.is_empty(),
            "rewind must not resurrect hit effects for notes before the seek target"
        );
    }

    #[test]
    fn offline_evaluate_stays_independent_of_seek_suppression() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "OfflineFxParity", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [5, 0, 1], "endTime": [5, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        // A prior seek marks streaming suppression, but offline evaluation ignores it.
        mode.on_seek(MusicTime::from_secs_f64(5.30));
        mode.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(5.30),
            viewport: vp,
        });
        assert_eq!(mode.judge.hit_effects.len(), 1);
        assert!((mode.judge.hit_effects[0].spawn_sec - 5.00).abs() < 1e-6);

        let mut fresh = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();
        fresh.evaluate_at(&EvalContext {
            music_time: MusicTime::from_secs_f64(5.30),
            viewport: vp,
        });
        assert_eq!(mode.judge.hit_effects.len(), fresh.judge.hit_effects.len());
        for (a, b) in mode.judge.hit_effects.iter().zip(&fresh.judge.hit_effects) {
            assert_eq!(a.note_id, b.note_id);
            assert_eq!(a.spawn_sec.to_bits(), b.spawn_sec.to_bits());
            assert_eq!(a.seed, b.seed);
        }
    }

    #[test]
    fn stage_and_hud_clamp_within_one_to_one_and_sixteen_by_nine_with_outer_bg() {
        let mut mode = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            has_background_texture: true,
            has_outer_background_texture: true,
            ..Default::default()
        });

        // Ultra-wide 21:9 (2520x1080) clamps stage to 16:9 (1920x1080) centered at x=300.
        let uw = ViewportMetrics::from_physical(2520, 1080);
        let layout_uw = mode.layout(uw);
        assert!((layout_uw.pf_w - 1920.0).abs() < 1e-2);
        assert!((layout_uw.pf_h - 1080.0).abs() < 1e-2);
        assert!((layout_uw.pf_x0 - 300.0).abs() < 1e-2);
        assert_eq!(layout_uw.stage_clip_rect(), Some([300, 0, 1920, 1080]));

        let eval_uw = EvalContext {
            music_time: MusicTime::from_secs_f64(2.0),
            viewport: uw,
        };
        mode.evaluate_at(&eval_uw);
        let mut pkt_uw = FramePacket::default();
        mode.build_frame(&eval_uw, &mut pkt_uw);
        let outer = pkt_uw
            .layers
            .iter()
            .find(|l| l.layer_id == render::LAYER_BG_OUTER)
            .expect("outer backdrop layer emitted");
        assert_eq!(outer.clip_rect, None);
        assert_eq!(
            outer.quads[0].texture,
            PhigrosTextureSlots::BACKGROUND_OUTER
        );
        let ui_layers: Vec<_> = pkt_uw
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .collect();
        assert!(!ui_layers.is_empty(), "UI layers present");
        let mut saw_ui_text = false;
        for ui in &ui_layers {
            assert_eq!(ui.clip_rect, Some([300, 0, 1920, 1080]));
            assert!(
                ui.texts
                    .iter()
                    .all(|t| t.pos[0] >= 300.0 && t.pos[0] <= 2220.0),
                "all HUD text positions must remain inside the clamped 16:9 stage"
            );
            saw_ui_text |= !ui.texts.is_empty();
        }
        assert!(saw_ui_text, "HUD text layers present");

        // Portrait 9:16 (540x960) clamps stage to 1:1 (540x540) centered at y=210.
        let pt = ViewportMetrics::from_physical(540, 960);
        let layout_pt = mode.layout(pt);
        assert!((layout_pt.pf_w - 540.0).abs() < 1e-2);
        assert!((layout_pt.pf_h - 540.0).abs() < 1e-2);
        assert!((layout_pt.pf_y0 - 210.0).abs() < 1e-2);
        assert_eq!(layout_pt.stage_clip_rect(), Some([0, 210, 540, 540]));
    }

    #[test]
    fn global_zindex_interleaves_lines_notes_and_hit_effects_across_layers() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "DepthTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "zIndex": 5.5,
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1, "zIndexHitEffects": 4.5 },
              { "type": 1, "startTime": [2, 0, 1], "endTime": [2, 0, 1], "positionX": 50.0, "above": 1, "zIndex": 8.0 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(1.10),
            viewport: vp,
        };
        mode.evaluate_at(&eval);
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);

        let fx_key = depth_to_sort_key(4.5);
        let line_key = depth_to_sort_key(5.5);
        let note_key = depth_to_sort_key(8.0);
        let fx_layer = pkt
            .layers
            .iter()
            .find(|l| l.sort_key == fx_key)
            .expect("fx layer");
        let line_layer = pkt
            .layers
            .iter()
            .find(|l| l.sort_key == line_key)
            .expect("line layer");
        let note_layer = pkt
            .layers
            .iter()
            .find(|l| l.sort_key == note_key)
            .expect("note layer");

        assert_eq!(fx_layer.sort_key, depth_to_sort_key(4.5));
        assert_eq!(line_layer.sort_key, depth_to_sort_key(5.5));
        assert_eq!(note_layer.sort_key, depth_to_sort_key(8.0));
        assert!(
            note_layer
                .quads
                .iter()
                .any(|q| q.texture == PhigrosTextureSlots::TAP),
            "note at zIndex 8.0 is emitted at its global depth"
        );
        // Layers must be sorted strictly: HitFX (4.5) < Line (5.5) < Note (8.0).
        let fx_pos = pkt
            .layers
            .iter()
            .position(|l| l.sort_key == fx_key)
            .unwrap();
        let line_pos = pkt
            .layers
            .iter()
            .position(|l| l.sort_key == line_key)
            .unwrap();
        let note_pos = pkt
            .layers
            .iter()
            .position(|l| l.sort_key == note_key)
            .unwrap();
        assert!(fx_pos < line_pos && line_pos < note_pos);
    }

    #[test]
    fn scale_on_notes_2_geometrically_clips_regular_and_skewed_notes() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "ClipTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "scaleOnNotes": 2,
            "Texture": "custom_line.png",
            "extended": {
              "scaleXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 1.0, "end": 1.0 }]
            },
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 95.0, "above": 1 },
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 500.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(1350, 900);
        let mut custom_line_textures = HashMap::new();
        // Custom line width = 200px in RPE units -> half_w = 100px at 1350x900 (ppu_x = 1.0)
        custom_line_textures.insert(
            "custom_line.png".to_string(),
            CustomLineTexture::static_tex(TextureId(100), 200.0, 10.0),
        );
        let mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                custom_line_textures,
                simultaneous_note_hint: false,
                ..Default::default()
            },
        )
        .unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(0.5),
            viewport: vp,
        };
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);

        let note_quads: Vec<_> = pkt
            .layers
            .iter()
            .flat_map(|l| &l.quads)
            .filter(|q| q.texture == PhigrosTextureSlots::TAP)
            .collect();
        // Note at x=500 is completely outside [-100, 100]; note at x=95 is half-clipped!
        assert_eq!(note_quads.len(), 1);
        let q = note_quads[0];
        let full_w = 1000.0 * mode.layout(vp).note_scale_base;
        assert!(q.size[0] < full_w - 1.0, "quad width must be clipped");
        assert!(q.uv_rect[2] < 0.99, "right UV edge must be trimmed");
    }

    #[test]
    fn chart_flip_mirrors_line_notes_and_manual_touch_hitbox_consistently() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "FlipTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "eventLayers": [{
              "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 100.0, "end": 100.0 }],
              "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 30.0, "end": 30.0 }]
            }],
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 150.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(1350, 900);
        let flip = ChartFlip::from_mask(1); // FlipX
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                chart_flip: flip,
                ..Default::default()
            },
        )
        .unwrap();
        let layout = mode.layout(vp);
        let poses = evaluate_line_poses(&mode.chart, 1.0, &layout, flip);
        assert!((poses[0].center_px[0] - (layout.pf_center_x - 100.0)).abs() < 1e-2);
        assert!((poses[0].rot_rad - (-30.0_f32).to_radians()).abs() < 1e-4);

        // Compute mirrored note world hit position along rotated line axis.
        let r = (-30.0_f32).to_radians();
        let tap_px = [
            poses[0].center_px[0] - 150.0 * r.cos(),
            poses[0].center_px[1] - 150.0 * r.sin(),
        ];
        mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.0),
                judge_time: MusicTime::from_secs_f64(1.0),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[TimestampedInput {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(1000),
                music_time: MusicTime::from_secs_f64(1.0),
                kind: RawInputKind::Pointer {
                    id: PointerId(1),
                    phase: PointerPhase::Down,
                    pos_px: tap_px,
                    pos_norm: [0.5, 0.5],
                },
            }],
        );
        assert_eq!(mode.counts().0, 1, "mirrored touch must hit mirrored note");
    }

    #[test]
    fn custom_hitsound_named_font_gif_progress_and_rank_work_end_to_end() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "ExtrasTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "Texture": "anim.gif",
            "extended": {
              "gifEvents": [{ "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 1.0 }],
              "textEvents": [{ "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": "HI", "end": "HI", "font": "MyFont.ttf" }]
            },
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1, "hitsound": "snare.ogg" },
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 50.0, "above": 1, "hitsound": "missing.ogg" }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut custom_line_textures = HashMap::new();
        custom_line_textures.insert(
            "anim.gif".to_string(),
            CustomLineTexture {
                texture: TextureId(100),
                width: 200.0,
                height: 100.0,
                animated: Some(AnimatedLineMeta {
                    frame_w: 100,
                    frame_h: 100,
                    cols: 2,
                    sheet_w: 200,
                    sheet_h: 100,
                    frame_count: 2,
                    frame_end_secs: vec![0.5, 1.0],
                    total_duration_sec: 1.0,
                }),
            },
        );
        let mut named_fonts = HashMap::new();
        named_fonts.insert("myfont.ttf".to_string(), FontId(10));
        let mut loaded_custom_hitsounds = HashSet::new();
        loaded_custom_hitsounds.insert(CUSTOM_HITSOUND_BASE); // snare.ogg loaded; missing.ogg not loaded

        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                custom_line_textures,
                named_fonts,
                loaded_custom_hitsounds,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            mode.chart.custom_hitsounds,
            vec!["snare.ogg", "missing.ogg"]
        );
        assert_eq!(mode.chart.custom_fonts, vec!["MyFont.ttf"]);

        let _ = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(0.99),
                judge_time: MusicTime::from_secs_f64(0.99),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        let out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.01),
                judge_time: MusicTime::from_secs_f64(1.01),
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        let ids: Vec<u32> = out
            .audio_triggers
            .iter()
            .map(|t| match *t {
                playless_mode_api::AudioTrigger::PlayHitsound { id, .. } => id,
            })
            .collect();
        assert_eq!(ids, vec![CUSTOM_HITSOUND_BASE, 0]);
        assert_eq!(mode.play_result().rank, ResultRank::Phi);

        // At t=1.5s, gifEvents progress = 0.75 -> second frame [0.5, 0.0, 1.0, 1.0].
        // Also verify named font applies cleanly.
        let mut pkt = FramePacket::default();
        let json_txt = json.replace("\"Texture\": \"anim.gif\",", "");
        let txt_mode = PhigrosMode::from_rpe_json(
            &json_txt,
            None,
            PhigrosConfig {
                named_fonts: HashMap::from([("myfont.ttf".to_string(), FontId(10))]),
                ..Default::default()
            },
        )
        .unwrap();
        txt_mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(1.5),
                viewport: vp,
            },
            &mut pkt,
        );
        let line_texts: Vec<_> = pkt.layers.iter().flat_map(|l| &l.texts).collect();
        assert!(line_texts.iter().any(|t| t.font == FontId(10)));
        assert!(line_texts.iter().any(|t| t.text == "HI"));

        // Animated quad frame check at t=1.5s:
        let json_anim = json.replace("\"textEvents\"", "\"unusedTextEvents\"");
        let anim_mode = PhigrosMode::from_rpe_json(
            &json_anim,
            None,
            PhigrosConfig {
                custom_line_textures: mode.config.custom_line_textures.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        let mut pkt_anim = FramePacket::default();
        anim_mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(1.5),
                viewport: vp,
            },
            &mut pkt_anim,
        );
        let anim_quad = pkt_anim
            .layers
            .iter()
            .flat_map(|l| &l.quads)
            .find(|q| q.texture == TextureId(100))
            .expect("animated custom line quad");
        assert_eq!(anim_quad.uv_rect, [0.5, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn hud_matches_phizone_depths_and_non_global_post_fx_stops_before_hud() {
        let vp = ViewportMetrics::from_physical(960, 540);
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(2.0),
            viewport: vp,
        };
        let mut mode = PhigrosMode::new_sample(PhigrosConfig {
            autoplay: true,
            ..Default::default()
        });
        mode.evaluate_at(&eval);
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);

        let mut ui_depths: Vec<i32> = pkt
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .map(|l| l.sort_key)
            .collect();
        ui_depths.sort_unstable();
        ui_depths.dedup();
        for depth in [
            render::HUD_DEPTH_PAUSE,
            render::HUD_DEPTH_COMBO_NUMBER,
            render::HUD_DEPTH_COMBO_LABEL,
            render::HUD_DEPTH_SCORE,
            render::HUD_DEPTH_ACCURACY,
            render::HUD_DEPTH_PROGRESS,
            render::HUD_DEPTH_NAME,
            render::HUD_DEPTH_LEVEL,
        ] {
            assert!(
                ui_depths.contains(&depth_to_sort_key(depth)),
                "missing HUD depth {depth}; got {ui_depths:?}"
            );
        }
        assert!(
            pkt.layers
                .iter()
                .filter(|l| is_hud_depth(l.sort_key))
                .all(|l| l.sort_key >= 8_000 && l.sort_key <= 15_000),
            "HUD must stay within depth 8..15"
        );
        // Non-global Post-FX defaults to PhiZone targetRange [0, 8): just below HUD depth 8.0.
        assert_eq!(render::SORT_POST_FX_NONGOBAL, depth_to_sort_key(8.0) - 1);
        assert!(render::SORT_POST_FX_NONGOBAL > depth_to_sort_key(7.0));
        assert!(render::SORT_POST_FX_NONGOBAL < depth_to_sort_key(8.0));
        assert!(render::SORT_OVERLAY > depth_to_sort_key(15.0));
    }

    #[test]
    fn non_global_extra_effect_emits_before_hud_depth_boundary() {
        let extra = r#"{
          "effects": [
            { "start": [0, 0, 1], "end": [64, 0, 1], "shader": "grayscale", "global": false }
          ]
        }"#;
        let content = sample_rpe_chart_json();
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            content,
            Some(extra),
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(2.0),
            viewport: vp,
        };
        mode.evaluate_at(&eval);
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);
        let non_global = pkt
            .effects
            .iter()
            .find(|e| e.sort_key == render::SORT_POST_FX_NONGOBAL)
            .expect("non-global effect pass emitted");
        assert_eq!(non_global.sort_key, depth_to_sort_key(8.0) - 1);
        assert_eq!(non_global.target_range, (i32::MIN, depth_to_sort_key(8.0)));
        assert!(
            pkt.layers
                .iter()
                .filter(|l| is_hud_depth(l.sort_key))
                .all(|l| l.sort_key > non_global.sort_key)
        );
    }

    #[test]
    fn leading_slash_shader_is_custom_asset_even_when_name_matches_builtin() {
        let extra = r#"{
          "effects": [
            { "start": [0, 0, 1], "end": [1, 0, 1], "shader": "/vignette.glsl", "global": true },
            { "start": [0, 0, 1], "end": [1, 0, 1], "shader": "vignette", "global": true }
          ]
        }"#;
        let chart = crate::rpe_compat::parse_rpe_chart(sample_rpe_chart_json(), Some(extra))
            .expect("parse chart with custom shader asset");
        assert_eq!(chart.custom_shaders.len(), 1);
        assert_eq!(chart.custom_shaders[0].1, "vignette.glsl");
        let custom_id = chart.custom_shaders[0].0;
        assert!(custom_id.0 >= CUSTOM_SHADER_BASE);
        assert_eq!(chart.effects[0].shader_id, custom_id);
        assert_eq!(chart.effects[0].shader_name, "vignette.glsl");
        assert_eq!(
            chart.effects[1].shader_id,
            playless_draw::ShaderId::VIGNETTE
        );
    }

    #[test]
    fn target_range_parses_maps_to_sort_keys_and_global_ignores_it() {
        let extra = r#"{
          "effects": [
            {
              "start": [0, 0, 1], "end": [64, 0, 1],
              "shader": "grayscale", "global": false,
              "targetRange": { "minZIndex": 3.0, "maxZIndex": 6.5, "exclusive": true }
            },
            {
              "start": [0, 0, 1], "end": [64, 0, 1],
              "shader": "vignette", "global": true,
              "targetRange": { "minZIndex": 3.0, "maxZIndex": 4.0 }
            },
            {
              "start": [0, 0, 1], "end": [64, 0, 1],
              "shader": "noise", "global": false,
              "targetRange": { "minZIndex": 5.0, "maxZIndex": 5.0 }
            }
          ]
        }"#;
        let chart =
            crate::rpe_compat::parse_rpe_chart(sample_rpe_chart_json(), Some(extra)).unwrap();
        assert_eq!(chart.effects.len(), 3);
        let tr = chart.effects[0].target_range.expect("parsed target range");
        assert!((tr.min_z - 3.0).abs() < 1e-6);
        assert!((tr.max_z - 6.5).abs() < 1e-6);
        assert!(tr.exclusive);
        assert!(chart.effects[1].target_range.is_some());
        // Invalid empty range was ignored with a diagnostic.
        assert!(chart.effects[2].target_range.is_none());
        assert!(
            chart
                .diagnostics
                .iter()
                .any(|d| d.contains("invalid targetRange"))
        );

        let vp = ViewportMetrics::from_physical(640, 360);
        let mut mode = PhigrosMode::from_rpe_json(
            sample_rpe_chart_json(),
            Some(extra),
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(0.5),
            viewport: vp,
        };
        mode.evaluate_at(&eval);
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);
        let ranged = pkt
            .effects
            .iter()
            .find(|e| e.target_range == (depth_to_sort_key(3.0), depth_to_sort_key(6.5)))
            .expect("targetRange effect mapped to sort key interval");
        assert!(ranged.exclusive);
        let global = pkt
            .effects
            .iter()
            .find(|e| e.sort_key == render::SORT_POST_FX_GLOBAL)
            .expect("global effect emitted");
        assert_eq!(
            global.target_range,
            (i32::MIN, i32::MAX),
            "global ignores targetRange and covers all layers"
        );
    }

    #[test]
    fn attach_ui_component_keeps_its_hud_depth() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "AttachDepth", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 120.0 }],
          "judgeLineList": [{
            "attachUI": "bar",
            "notes": []
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mode = PhigrosMode::from_rpe_json(json, None, PhigrosConfig::default()).unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(1.0),
            viewport: vp,
        };
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);
        let bar_key = depth_to_sort_key(render::HUD_DEPTH_PROGRESS);
        let ui_layers: Vec<_> = pkt
            .layers
            .iter()
            .filter(|l| is_hud_depth(l.sort_key))
            .collect();
        assert!(
            ui_layers
                .iter()
                .any(|l| l.sort_key == bar_key && !l.quads.is_empty()),
            "attached progress bar must stay at HUD depth 13"
        );
        assert!(
            ui_layers
                .iter()
                .all(|l| l.sort_key >= 8_000 && l.sort_key <= 15_000),
            "attached HUD must not inherit line depth"
        );
    }

    #[test]
    fn attach_ui_persists_through_intro_and_outro_transitions() {
        // Case 1: progress bar attached to centered, unrotated line with alpha = 0 (Designant pattern).
        let hidden_bar_json = r#"{
          "META": { "RPEVersion": 160, "name": "HiddenBar", "offset": 0, "duration": 2.0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "attachUI": "bar",
            "eventLayers": [{
              "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0, "end": 0, "easingType": 1 }]
            }],
            "notes": []
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mode =
            PhigrosMode::from_rpe_json(hidden_bar_json, None, PhigrosConfig::default()).unwrap();
        let bar_key = depth_to_sort_key(render::HUD_DEPTH_PROGRESS);
        let pause_key = depth_to_sort_key(render::HUD_DEPTH_PAUSE);
        for t in [-0.5_f64, 1.0, mode.chart.duration_sec + 0.5] {
            let mut pkt = FramePacket::default();
            mode.build_frame(
                &EvalContext {
                    music_time: MusicTime::from_secs_f64(t),
                    viewport: vp,
                },
                &mut pkt,
            );
            let bar_quads = pkt
                .layers
                .iter()
                .filter(|l| l.sort_key == bar_key)
                .map(|l| l.quads.len())
                .sum::<usize>();
            assert_eq!(
                bar_quads, 0,
                "hidden attached bar must stay hidden at t={t}"
            );
            assert!(
                pkt.layers
                    .iter()
                    .any(|l| l.sort_key == pause_key && !l.quads.is_empty()),
                "unattached HUD must remain visible during transition at t={t}"
            );
        }

        // Case 2: attached progress bar with alpha = 128 (~0.5) keeps its alpha and slides on outro.
        let translucent_bar_json = r#"{
          "META": { "RPEVersion": 160, "name": "HalfBar", "offset": 0, "duration": 2.0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "attachUI": "bar",
            "eventLayers": [{
              "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 128, "end": 128, "easingType": 1 }]
            }],
            "notes": []
          }]
        }"#;
        let mode2 =
            PhigrosMode::from_rpe_json(translucent_bar_json, None, PhigrosConfig::default())
                .unwrap();
        let mut mid = FramePacket::default();
        mode2.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(1.0),
                viewport: vp,
            },
            &mut mid,
        );
        let mut outro = FramePacket::default();
        mode2.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(mode2.chart.duration_sec + 0.5),
                viewport: vp,
            },
            &mut outro,
        );
        let mid_bar = mid
            .layers
            .iter()
            .find(|l| l.sort_key == bar_key)
            .and_then(|l| l.quads.first())
            .expect("translucent attached bar should render during play");
        let outro_bar = outro
            .layers
            .iter()
            .find(|l| l.sort_key == bar_key)
            .and_then(|l| l.quads.first())
            .expect("translucent attached bar should remain bound during outro");
        assert!(
            (outro_bar.color[3] - mid_bar.color[3]).abs() < 1e-3 && outro_bar.color[3] < 0.6,
            "attached bar must preserve its bound alpha during outro: mid={} outro={}",
            mid_bar.color[3],
            outro_bar.color[3]
        );
        assert!(
            outro_bar.pos[1] < mid_bar.pos[1] - 1.0,
            "attached upper HUD should slide upward during outro when y==0 && rot==0"
        );

        // Case 3: displaced attached HUD skips intro slide (keeps bound pose) and hides HUD on outro.
        let displaced_json = r#"{
          "META": { "RPEVersion": 160, "name": "DisplacedBar", "offset": 0, "duration": 2.0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "attachUI": "bar",
            "eventLayers": [{
              "moveXEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "moveYEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 100.0, "end": 100.0, "easingType": 1 }],
              "rotateEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }],
              "alphaEvents": [{ "startTime": [0, 0, 1], "endTime": [1, 0, 1], "start": 255, "end": 255, "easingType": 1 }]
            }],
            "notes": []
          }]
        }"#;
        let mode3 =
            PhigrosMode::from_rpe_json(displaced_json, None, PhigrosConfig::default()).unwrap();
        let mut intro3 = FramePacket::default();
        mode3.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(-0.5),
                viewport: vp,
            },
            &mut intro3,
        );
        let mut play3 = FramePacket::default();
        mode3.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(1.0),
                viewport: vp,
            },
            &mut play3,
        );
        let intro_bar = intro3
            .layers
            .iter()
            .find(|l| l.sort_key == bar_key)
            .and_then(|l| l.quads.first())
            .expect("displaced attached bar should render at bound pose during intro");
        let play_bar = play3
            .layers
            .iter()
            .find(|l| l.sort_key == bar_key)
            .and_then(|l| l.quads.first())
            .expect("displaced attached bar should render during play");
        assert!(
            (intro_bar.pos[1] - play_bar.pos[1]).abs() < 1e-2,
            "displaced attached HUD must skip intro slide and keep bound y"
        );
        let mut outro3 = FramePacket::default();
        mode3.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(mode3.chart.duration_sec + 0.5),
                viewport: vp,
            },
            &mut outro3,
        );
        assert!(
            outro3.layers.iter().all(|l| !is_hud_depth(l.sort_key)),
            "displaced attached HUD must hide all HUD immediately during outro"
        );
    }

    #[test]
    fn gif_events_autoplay_outside_active_span() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "GifAutoplay", "offset": 0, "duration": 6.0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "Texture": "anim.gif",
            "extended": {
              "gifEvents": [
                { "startTime": [2, 0, 1], "endTime": [4, 0, 1], "start": 0.0, "end": 0.0, "easingType": 1 }
              ]
            },
            "notes": []
          }]
        }"#;
        let mut cfg = PhigrosConfig::default();
        cfg.custom_line_textures.insert(
            "anim.gif".to_string(),
            render::CustomLineTexture {
                texture: playless_draw::TextureId(99),
                width: 100.0,
                height: 100.0,
                animated: Some(render::AnimatedLineMeta {
                    frame_w: 50,
                    frame_h: 50,
                    cols: 2,
                    sheet_w: 100,
                    sheet_h: 50,
                    frame_count: 2,
                    frame_end_secs: vec![0.5, 1.0],
                    total_duration_sec: 1.0,
                }),
            },
        );
        let mode = PhigrosMode::from_rpe_json(json, None, cfg).unwrap();
        let vp = ViewportMetrics::from_physical(960, 540);
        let line_uv_at = |t: f64| -> [f32; 4] {
            let mut pkt = FramePacket::default();
            mode.build_frame(
                &EvalContext {
                    music_time: MusicTime::from_secs_f64(t),
                    viewport: vp,
                },
                &mut pkt,
            );
            pkt.layers
                .iter()
                .flat_map(|l| &l.quads)
                .find(|q| q.texture == playless_draw::TextureId(99))
                .expect("animated line quad must render")
                .uv_rect
        };
        // Before event [2, 4]: auto-loops (at t=0.75s -> frame 1: u in [0.5, 1.0]).
        assert_eq!(line_uv_at(0.75), [0.5, 0.0, 1.0, 1.0]);
        // Inside event (2, 4]: pinned to progress 0.0 -> frame 0: u in [0.0, 0.5].
        assert_eq!(line_uv_at(3.0), [0.0, 0.0, 0.5, 1.0]);
        // After event [2, 4]: resumes auto-looping (at t=4.75s -> frame 1: u in [0.5, 1.0]).
        assert_eq!(line_uv_at(4.75), [0.5, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn autoplay_display_score_converges_at_high_refresh_rate() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "AutoplayHighHz", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": -100.0, "above": 1 },
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 100.0, "above": 1 }
            ]
          }]
        }"#;
        let vp = ViewportMetrics::from_physical(960, 540);
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Simulate a 100 Hz display: per-frame dt is only 10 ms (0.2 * tau_ms).
        let mut t = 0.0_f64;
        let dt = 0.01_f64;
        let mut finished = false;
        while t < mode.finish_sec() + 0.5 {
            t += dt;
            let out = mode.step(
                &StepContext {
                    music_time: MusicTime::from_secs_f64(t),
                    judge_time: MusicTime::from_secs_f64(t),
                    playback_rate: 1.0,
                    viewport: vp,
                },
                &[],
            );
            if (1.2..=1.5).contains(&t) {
                let target = mode.score() as f64;
                let display = mode.judge.display_score();
                assert!(
                    display > target * 0.8,
                    "autoplay display_score {display} collapsed below target {target} at {t}s"
                );
            }
            if out.finished {
                finished = true;
                break;
            }
        }
        assert!(finished);
        assert_eq!(mode.score(), 1_000_000);
        assert_eq!(
            mode.judge.display_score_u32(),
            1_000_000,
            "finished autoplay display score must converge to full score"
        );
    }

    #[test]
    fn builtin_center_y_vars_reflect_from_bottom_left_into_top_left_abi() {
        let extra = r#"{
          "effects": [
            {
              "start": [0, 0, 1], "end": [64, 0, 1],
              "shader": "radialBlur", "global": true,
              "vars": { "centerX": 0.25, "centerY": 0.2 }
            },
            {
              "start": [0, 0, 1], "end": [64, 0, 1],
              "shader": "shockwave", "global": true,
              "vars": { "centerX": 0.75, "centerY": 0.3 }
            }
          ]
        }"#;
        let vp = ViewportMetrics::from_physical(640, 360);
        let mut mode = PhigrosMode::from_rpe_json(
            sample_rpe_chart_json(),
            Some(extra),
            PhigrosConfig::default(),
        )
        .unwrap();
        let eval = EvalContext {
            music_time: MusicTime::from_secs_f64(0.5),
            viewport: vp,
        };
        mode.evaluate_at(&eval);
        let mut pkt = FramePacket::default();
        mode.build_frame(&eval, &mut pkt);

        let radial = pkt
            .effects
            .iter()
            .find(|e| e.shader == ShaderId::RADIAL_BLUR)
            .expect("radialBlur pass emitted");
        assert!((radial.params[0] - 0.25).abs() < 1e-6);
        assert!((radial.params[1] - 0.8).abs() < 1e-6);

        let shock = pkt
            .effects
            .iter()
            .find(|e| e.shader == ShaderId::SHOCKWAVE)
            .expect("shockwave pass emitted");
        assert!((shock.params[1] - 0.75).abs() < 1e-6);
        assert!((shock.params[2] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn collect_autoplay_hitsounds_filters_window_and_fakes_and_suppresses_step_duplicates() {
        let json = r#"{
          "META": { "RPEVersion": 170, "name": "LookaheadTest", "offset": 0 },
          "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
          "judgeLineList": [{
            "notes": [
              { "type": 1, "startTime": [0, 0, 1], "endTime": [0, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 1, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1, "isFake": 1 },
              { "type": 3, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0.0, "above": 1 },
              { "type": 4, "startTime": [2, 0, 1], "endTime": [2, 0, 1], "positionX": 0.0, "above": 1 }
            ]
          }]
        }"#;
        let mut mode = PhigrosMode::from_rpe_json(
            json,
            None,
            PhigrosConfig {
                autoplay: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut out = Vec::new();
        mode.collect_autoplay_hitsounds(
            MusicTime::from_secs_f64(-0.001),
            MusicTime::from_secs_f64(1.0),
            &mut out,
        );
        assert_eq!(
            out.len(),
            2,
            "must include t=0 and real t=1, skip fake t=1 and t=2"
        );
        let times: Vec<f64> = out
            .iter()
            .filter_map(|t| match t {
                playless_mode_api::AudioTrigger::PlayHitsound {
                    at_music_time: Some(mt),
                    ..
                } => Some(mt.as_secs_f64()),
                _ => None,
            })
            .collect();
        assert!((times[0] - 0.0).abs() < 1e-6);
        assert!((times[1] - 1.0).abs() < 1e-6);

        out.clear();
        mode.collect_autoplay_hitsounds(
            MusicTime::from_secs_f64(1.0),
            MusicTime::from_secs_f64(2.0),
            &mut out,
        );
        assert_eq!(out.len(), 1, "window must be half-open (from, to]");
        match out[0] {
            playless_mode_api::AudioTrigger::PlayHitsound {
                at_music_time: Some(mt),
                ..
            } => assert!((mt.as_secs_f64() - 2.0).abs() < 1e-6),
            _ => panic!("expected scheduled hitsound at t=2.0"),
        }

        // External lookahead mode must suppress step() autoplay hitsound emission even after set_autoplay toggles.
        mode.set_external_autoplay_hitsounds(true);
        mode.set_autoplay(false);
        mode.set_autoplay(true);
        let step_out = mode.step(
            &StepContext {
                music_time: MusicTime::from_secs_f64(1.5),
                judge_time: MusicTime::from_secs_f64(1.5),
                playback_rate: 1.0,
                viewport: ViewportMetrics::from_physical(640, 360),
            },
            &[],
        );
        assert!(
            step_out.audio_triggers.is_empty(),
            "step() must not emit duplicate autoplay hitsounds when external lookahead is enabled"
        );
    }

    #[test]
    fn extra_json_videos_parse_defaults_validation_and_bpm_diagnostics() {
        let chart = r#"{
            "META": { "RPEVersion": 170, "name": "VidTest", "offset": 0 },
            "BPMList": [{ "startTime": [0, 0, 1], "bpm": 120.0 }],
            "judgeLineList": [{ "eventLayers": [], "notes": [] }]
        }"#;
        let extra = r#"{
            "bpm": 140,
            "videos": [
                { "path": "movies\\intro.mp4", "time": [2, 0, 1] },
                {
                    "path": "/pv.mp4",
                    "time": [0, 0, 1],
                    "scale": "inside",
                    "zIndex": 3.5,
                    "alpha": [{ "startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 0.0, "end": 1.0, "easingType": 1 }],
                    "dim": 0.25,
                    "attach": {
                        "line": 0,
                        "positionXFactor": 0.5,
                        "positionYFactor": 0.25,
                        "rotationFactor": 2.0,
                        "alphaFactor": 0.8,
                        "tintFactor": 0.6,
                        "scaleXMode": 3,
                        "scaleYMode": 2
                    }
                },
                { "path": "../escape.mp4" },
                { "path": "C:/abs.mp4" },
                { "path": "\\\\server\\share\\v.mp4" },
                { "path": "badline.mp4", "attach": { "line": 9 } },
                { "path": "badmodes.mp4", "scale": "bogus", "attach": { "line": 0, "scaleXMode": 9, "scaleYMode": 7 } }
            ]
        }"#;
        let parsed = parse_rpe_chart(chart, Some(extra)).unwrap();
        assert_eq!(parsed.videos.len(), 3);
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("bpm table differs"))
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("../escape.mp4"))
        );
        assert!(parsed.diagnostics.iter().any(|d| d.contains("C:/abs.mp4")));
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("attach.line=9"))
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("unknown scale"))
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("invalid scaleXMode=9"))
        );
        assert!(
            parsed
                .diagnostics
                .iter()
                .any(|d| d.contains("invalid scaleYMode=7"))
        );

        let v0 = &parsed.videos[0];
        assert_eq!(v0.path, "movies/intro.mp4");
        // extra.json specifies `"bpm": 140`, so beat 2 resolves to 2 * 60 / 140 = 6/7 s.
        let expected_beat2_sec = 2.0 * 60.0 / 140.0;
        assert!((v0.start_sec - expected_beat2_sec).abs() < 1e-6);
        assert_eq!(v0.scale, VideoScaleMode::CropCenter);
        assert!((v0.z_index - 1.0).abs() < 1e-6);
        assert!((v0.alpha.eval_at(expected_beat2_sec) - 1.0).abs() < 1e-6);
        assert!((v0.dim.eval_at(expected_beat2_sec) - 0.0).abs() < 1e-6);
        assert!(v0.attach.is_none());

        let v1 = &parsed.videos[1];
        assert_eq!(v1.path, "pv.mp4");
        assert_eq!(v1.scale, VideoScaleMode::Inside);
        assert!((v1.z_index - 3.5).abs() < 1e-6);
        assert!((v1.alpha.eval_at(expected_beat2_sec * 0.5) - 0.5).abs() < 1e-6);
        assert!((v1.dim.eval_at(expected_beat2_sec * 0.5) - 0.25).abs() < 1e-6);
        let att = v1.attach.as_ref().unwrap();
        assert_eq!(att.line, 0);
        assert!((att.position_x_factor - 0.5).abs() < 1e-6);
        assert!((att.position_y_factor - 0.25).abs() < 1e-6);
        assert!((att.rotation_factor - 2.0).abs() < 1e-6);
        assert!((att.alpha_factor - 0.8).abs() < 1e-6);
        assert!((att.tint_factor - 0.6).abs() < 1e-6);
        assert_eq!(att.scale_x_mode, 3);
        assert_eq!(att.scale_y_mode, 2);

        let v2 = &parsed.videos[2];
        assert_eq!(v2.scale, VideoScaleMode::CropCenter);
        let att2 = v2.attach.as_ref().unwrap();
        assert_eq!(att2.scale_x_mode, 0);
        assert_eq!(att2.scale_y_mode, 0);
    }

    #[test]
    fn video_bundle_streams_from_zip_and_cleans_up_tempfile() {
        let chart = br#"{"META":{"name":"ZipVid","offset":0},"judgeLineList":[]}"#;
        let extra = br#"{"videos":[{"path":"videos/bg.mp4","time":[0,0,1]}]}"#;
        let fake_video = b"fake-mp4-stream-payload-123456";
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default();
            use std::io::Write;
            for (name, data) in [
                ("pkg/chart.json", chart.as_slice()),
                ("pkg/extra.json", extra.as_slice()),
                ("pkg/videos/bg.mp4", fake_video.as_slice()),
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }
        let bundle =
            RpeBundle::from_zip_bytes(&cursor.into_inner(), &BundleLoadOptions::default()).unwrap();
        let src = bundle.video_sources.get("videos/bg.mp4").unwrap();
        let path = src.local_path().unwrap().to_path_buf();
        assert_eq!(std::fs::read(&path).unwrap(), fake_video);
        drop(bundle);
        assert!(!path.exists(), "TempVideoFile must be deleted on drop");
    }

    #[test]
    fn video_render_semantics_scale_zindex_attach_clip_and_appearance() {
        let chart = r#"{
            "META": { "RPEVersion": 170, "name": "VidRender", "offset": 0 },
            "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
            "judgeLineList": [
                {
                    "zOrder": 0,
                    "appearanceOnAttach": 0,
                    "eventLayers": [{
                        "moveXEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 100.0, "end": 100.0, "easingType": 1 }],
                        "moveYEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 0.0, "end": 0.0, "easingType": 1 }],
                        "rotateEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 30.0, "end": 30.0, "easingType": 1 }],
                        "alphaEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 127.5, "end": 127.5, "easingType": 1 }]
                    }],
                    "extended": {
                        "scaleXEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": -0.5, "end": -0.5, "easingType": 1 }],
                        "scaleYEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 0.5, "end": 0.5, "easingType": 1 }],
                        "colorEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": [255, 0, 0], "end": [255, 0, 0], "easingType": 1 }]
                    },
                    "notes": [
                        { "type": 1, "startTime": [2,0,1], "endTime": [2,0,1], "positionX": 0.0, "above": 1, "alpha": 255, "speed": 1.0, "size": 1.0 }
                    ]
                }
            ]
        }"#;
        let extra = r#"{
            "videos": [
                { "path": "bg.mp4", "time": [0,0,1], "scale": "inside" },
                {
                    "path": "att.mp4",
                    "time": [0,0,1],
                    "scale": "fit",
                    "zIndex": 4.5,
                    "alpha": 0.8,
                    "dim": 0.5,
                    "attach": {
                        "line": 0,
                        "positionXFactor": 0.5,
                        "rotationFactor": 2.0,
                        "alphaFactor": 0.5,
                        "tintFactor": 0.5,
                        "scaleXMode": 3,
                        "scaleYMode": 2
                    }
                }
            ]
        }"#;
        let tex_bg = playless_draw::TextureId(PhigrosTextureSlots::VIDEO_BASE);
        let tex_att = playless_draw::TextureId(PhigrosTextureSlots::VIDEO_BASE + 1);
        let mut mode = PhigrosMode::from_rpe_json(
            chart,
            Some(extra),
            PhigrosConfig {
                autoplay: true,
                aspect_policy: AspectPolicy::FixedAspect(16.0 / 9.0),
                video_states: vec![
                    VideoRuntimeMeta {
                        texture_id: tex_bg,
                        source_size: [1000, 1000],
                        duration_sec: Some(2.0),
                        ready: true,
                    },
                    VideoRuntimeMeta {
                        texture_id: tex_att,
                        source_size: [1600, 900],
                        duration_sec: Some(2.0),
                        ready: true,
                    },
                ],
                ..Default::default()
            },
        )
        .unwrap();

        let vp = ViewportMetrics::from_physical(1280, 720);
        let mut frame = FramePacket::default();
        let ctx1 = EvalContext {
            music_time: playless_core::MusicTime::from_secs_f64(1.0),
            viewport: vp,
        };
        mode.evaluate_at(&ctx1);
        mode.build_frame(&ctx1, &mut frame);

        let find_tex = |f: &FramePacket,
                        tid: playless_draw::TextureId|
         -> Option<(i32, playless_draw::QuadDraw)> {
            for layer in &f.layers {
                for q in &layer.quads {
                    if q.texture == tid {
                        return Some((layer.sort_key, *q));
                    }
                }
            }
            None
        };

        // 1. Detached square video in 16:9 stage uses `inside` (height=720, width=720) at zIndex=1.0 -> 1000.
        let (bg_key, bg_q) = find_tex(&frame, tex_bg).expect("detached video quad must render");
        assert_eq!(bg_key, depth_to_sort_key(1.0));
        assert!((bg_q.size[0] - 720.0).abs() < 1e-2);
        assert!((bg_q.size[1] - 720.0).abs() < 1e-2);
        assert_eq!(bg_q.uv_rect, [0.0, 0.0, 1.0, 1.0]);

        // 2. Attached video at zIndex=4.5 -> 4500 with README alphaFactor, per-channel tintFactor, dim, rotationFactor, clip & negative-scale UV flip.
        let (att_key, att_q) = find_tex(&frame, tex_att).expect("attached video quad must render");
        assert_eq!(att_key, depth_to_sort_key(4.5));
        let expected_dx = 100.0 * (1280.0 / 1350.0) * 0.5;
        assert!((att_q.pos[0] - (640.0 + expected_dx)).abs() < 1e-2);
        assert!((att_q.rotation - 60.0_f32.to_radians()).abs() < 1e-4);
        assert!(
            (att_q.size[0] - 640.0).abs() < 1e-2,
            "scaleXMode=3 clips to base_w * |scaleX|"
        );
        assert!(
            (att_q.size[1] - 360.0).abs() < 1e-2,
            "scaleYMode=2 clips to base_h * |scaleY|"
        );
        // Negative scaleX flips u0/u1; cropped [0.25, 0.75] becomes [0.75, 0.25].
        assert!((att_q.uv_rect[0] - 0.75).abs() < 1e-4);
        assert!((att_q.uv_rect[2] - 0.25).abs() < 1e-4);
        assert!((att_q.uv_rect[1] - 0.25).abs() < 1e-4);
        assert!((att_q.uv_rect[3] - 0.75).abs() < 1e-4);
        // tint_rgb = lerp([1,1,1], [1,0,0], 0.5) = [1.0, 0.5, 0.5]; * (1 - dim=0.5) = [0.5, 0.25, 0.25].
        assert!((att_q.color[0] - 0.5).abs() < 1e-3);
        assert!((att_q.color[1] - 0.25).abs() < 1e-3);
        assert!((att_q.color[2] - 0.25).abs() < 1e-3);
        // alpha = vid(0.8) * lerp(1.0, line(0.5), alphaFactor(0.5)) * stage(1.0) = 0.8 * 0.75 = 0.6.
        assert!((att_q.color[3] - 0.6).abs() < 1e-3);

        // 3. Judge line hidden by appearanceOnAttach=0, while its Tap note STILL renders!
        let has_line_quad = frame
            .layers
            .iter()
            .flat_map(|l| &l.quads)
            .any(|q| q.texture == PhigrosTextureSlots::LINE);
        let has_tap_quad = frame
            .layers
            .iter()
            .flat_map(|l| &l.quads)
            .any(|q| q.texture == PhigrosTextureSlots::TAP);
        assert!(
            !has_line_quad,
            "line with attached video and appearanceOnAttach=0 must hide"
        );
        assert!(
            has_tap_quad,
            "notes on video-attached line must remain visible"
        );

        // 4. Past duration window: both videos disappear.
        let ctx_after = EvalContext {
            music_time: playless_core::MusicTime::from_secs_f64(2.1),
            viewport: vp,
        };
        mode.evaluate_at(&ctx_after);
        mode.build_frame(&ctx_after, &mut frame);
        assert!(find_tex(&frame, tex_bg).is_none());
        assert!(find_tex(&frame, tex_att).is_none());

        // 5. ChartFlip mirrors attached video position/angle via pose, not detached fullscreen video.
        mode.set_chart_flip(ChartFlip::from_mask(1));
        mode.evaluate_at(&ctx1);
        mode.build_frame(&ctx1, &mut frame);
        let (_, bg_flipped) = find_tex(&frame, tex_bg).unwrap();
        let (_, att_flipped) = find_tex(&frame, tex_att).unwrap();
        assert!((bg_flipped.pos[0] - 640.0).abs() < 1e-2);
        assert!((bg_flipped.uv_rect[0] - 0.0).abs() < 1e-4);
        assert!((att_flipped.pos[0] - (640.0 - expected_dx)).abs() < 1e-2);

        // 6. alphaFactor=0 decouples video opacity from a fully transparent attached line (e.g. curtain-clip videos).
        let zero_line_chart = r#"{
            "META": { "RPEVersion": 170, "name": "VidZeroAlphaFactor", "offset": 0 },
            "BPMList": [{ "startTime": [0, 0, 1], "bpm": 60.0 }],
            "judgeLineList": [{
                "zOrder": 0,
                "appearanceOnAttach": 0,
                "eventLayers": [{
                    "alphaEvents": [{ "startTime": [0,0,1], "endTime": [4,0,1], "start": 0.0, "end": 0.0, "easingType": 1 }]
                }]
            }]
        }"#;
        let zero_line_extra = r#"{
            "videos": [{
                "path": "clip.mp4",
                "time": [0,0,1],
                "scale": "cropCenter",
                "zIndex": 1.5,
                "alpha": 0.9,
                "attach": {
                    "line": 0,
                    "positionXFactor": 0,
                    "positionYFactor": 0,
                    "rotationFactor": 0,
                    "alphaFactor": 0,
                    "tintFactor": 0,
                    "scaleXMode": 2
                }
            }]
        }"#;
        let mut mode_zero = PhigrosMode::from_rpe_json(
            zero_line_chart,
            Some(zero_line_extra),
            PhigrosConfig {
                autoplay: true,
                aspect_policy: AspectPolicy::FixedAspect(16.0 / 9.0),
                video_states: vec![VideoRuntimeMeta {
                    texture_id: tex_att,
                    source_size: [1920, 1080],
                    duration_sec: Some(2.0),
                    ready: true,
                }],
                ..Default::default()
            },
        )
        .unwrap();
        let mut frame_zero = FramePacket::default();
        mode_zero.evaluate_at(&ctx1);
        mode_zero.build_frame(&ctx1, &mut frame_zero);
        let (z_key, z_q) =
            find_tex(&frame_zero, tex_att).expect("video with alphaFactor=0 must remain visible");
        assert_eq!(z_key, depth_to_sort_key(1.5));
        assert!((z_q.color[3] - 0.9).abs() < 1e-3);
    }
}
