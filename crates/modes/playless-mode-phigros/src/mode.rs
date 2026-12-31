//! `PhigrosMode`: native PZC `GameMode` implementation for Phigros.
//!
//! Cleanly separates:
//! - Headless rule plan & simulation (`JudgeEngine`)
//! - Stateless/read-only presentation (`build_phigros_frame`)
//! - Strict WGSL post-FX shader & asset binding

use std::collections::HashMap;

use crate::pzc::{
    ChannelSampleRequest, ChannelSamples, CompiledProject, Diagnostic, PatchReport,
    PhigrosPzcSchema, PzcBundle, PzcProject, PzcPatch, SceneSnapshot,
};
use playless_core::{MusicTime, MusicalTimeline};
use playless_draw::{FramePacket, QuadDraw, TextAlign, TextDraw, TextureId};
use playless_input::TimestampedInput;
use playless_mode_api::{
    AspectPolicy, AudioTrigger, EvalContext, GameMode, ModeError, ModeInfo, OverlayOptions,
    RunSummary, SceneHit, SceneHitKind, SceneInspectable, StepContext, StepOutput, ViewportMetrics,
};

use crate::judge::{
    RULE_REVISION, JudgeEngine, RuleSnapshot, RawContactSnapshot,
};
use crate::render::{
    AssetBindings, FrameStats, RenderOptions, build_phigros_frame_with_scratch,
};
use crate::rules::{ChartFlip, DEFAULT_DPI, JudgementProfile};
use crate::{INTRO_DURATION_SEC, OUTRO_DURATION_SEC};

#[derive(Clone, Debug)]
pub struct PhigrosConfig {
    pub autoplay: bool,
    pub challenge_mode: bool,
    pub dpi: f64,
    pub flip: ChartFlip,
    pub duration_sec: Option<f64>,
    pub render: RenderOptions,
    pub ending: crate::assets::EndingAssets,
}

impl Default for PhigrosConfig {
    fn default() -> Self {
        Self {
            autoplay: false,
            challenge_mode: false,
            dpi: DEFAULT_DPI as f64,
            flip: ChartFlip::default(),
            duration_sec: None,
            render: RenderOptions::default(),
            ending: crate::assets::EndingAssets::default(),
        }
    }
}

/// Native PhiZone 0.1.0 Phigros `GameMode`.
pub struct PhigrosMode {
    pub compiled: CompiledProject,
    pub config: PhigrosConfig,
    pub judge: JudgeEngine,
    pub duration_sec: f64,
    now_ns: i64,
    outro_flushed: bool,
    external_autoplay_hitsounds: bool,
    pending_raw_snapshots: Vec<RawContactSnapshot>,
    content_hash: Option<[u8; 32]>,
    eval_scratch: std::cell::RefCell<crate::pzc::SceneEvalScratch>,
}

impl PhigrosMode {
    pub fn from_compiled(compiled: CompiledProject, mut config: PhigrosConfig) -> Self {
        let profile = if config.challenge_mode {
            JudgementProfile::challenge()
        } else {
            JudgementProfile::standard()
        };
        let mut judge = JudgeEngine::new(&compiled, config.autoplay, profile, config.dpi);
        judge.flip = config.flip;

        // Determine default duration from last playable note/event if audio duration wasn't explicitly supplied.
        let mut last_ns: i64 = 0;
        for n in &judge.playable_notes {
            last_ns = last_ns.max(n.info.until_ns.unwrap_or(n.info.at_ns));
        }
        for cn in &compiled.nodes {
            if let Some(s) = cn.start_ns {
                last_ns = last_ns.max(s);
            }
            if let Some(e) = cn.end_ns {
                last_ns = last_ns.max(e);
            }
        }
        for ev in &compiled.static_events {
            last_ns = last_ns.max(ev.time_ns);
        }
        let duration_sec = config
            .duration_sec
            .unwrap_or_else(|| (last_ns as f64 * 1e-9 + 1.0).max(4.0));
        config.render.duration_sec = duration_sec;

        Self {
            compiled,
            config,
            judge,
            duration_sec,
            now_ns: 0,
            outro_flushed: false,
            external_autoplay_hitsounds: false,
            pending_raw_snapshots: Vec::new(),
            content_hash: None,
            eval_scratch: std::cell::RefCell::new(crate::pzc::SceneEvalScratch::default()),
        }
    }

    pub fn from_json_str(src: &str, config: PhigrosConfig) -> Result<Self, ModeError> {
        let compiled =
            crate::pzc::compile_project_str(src).map_err(|d| ModeError(d.to_string()))?;
        let mut mode = Self::from_compiled(compiled, config);
        mode.content_hash = Some(playless_gameplay::compute_chart_hash(src.as_bytes()));
        Ok(mode)
    }

    pub fn from_project(
        project: PzcProject,
        config: PhigrosConfig,
    ) -> Result<Self, ModeError> {
        let compiled = crate::pzc::compile_project(project).map_err(|d| ModeError(d.to_string()))?;
        Ok(Self::from_compiled(compiled, config))
    }

    pub fn from_bundle(
        bundle: &PzcBundle,
        config: PhigrosConfig,
    ) -> Result<Self, ModeError> {
        let mut mode = Self::from_project(bundle.project.clone(), config)?;
        mode.content_hash = Some(bundle.content_hash);
        Ok(mode)
    }

    /// Constructs the built-in 17-note native `pzc/1` showcase chart for smoke tests and previews.
    pub fn new_sample(config: PhigrosConfig) -> Self {
        Self::from_json_str(sample_pzc_chart_json(), config)
            .expect("built-in sample pzc/1 chart must compile")
    }

    pub fn rule_revision(&self) -> &'static str {
        RULE_REVISION
    }

    pub fn score(&self) -> u32 {
        self.judge.play_result().score
    }

    pub fn display_score(&self) -> u32 {
        self.judge.play_result().score
    }

    pub fn counts(&self) -> (u32, u32, u32, u32) {
        let r = self.judge.play_result();
        (r.perfect, r.good, r.bad, r.miss)
    }

    pub fn combo(&self) -> u32 {
        self.judge.combo
    }

    pub fn max_combo(&self) -> u32 {
        self.judge.max_combo
    }

    pub fn accuracy(&self) -> f64 {
        self.judge.play_result().accuracy
    }

    pub fn std_dev_ms(&self) -> f64 {
        self.judge.play_result().std_dev_ms
    }

    pub fn rank(&self) -> crate::rules::ResultRank {
        self.judge.play_result().rank
    }

    pub fn beat_at(&self, sec: f64) -> f64 {
        self.compiled.timeline.beat_at_sec(sec)
    }

    pub fn bpm_at(&self, sec: f64) -> f64 {
        let beat = self.beat_at(sec);
        let scaled = (beat * 1024.0).round() as i64;
        self.timeline()
            .tempo_map()
            .bpm_at_beat(playless_core::Beat::new(scaled, 1024))
    }

    pub fn title(&self) -> &str {
        self.compiled.project.meta.title.as_deref().unwrap_or("")
    }

    pub fn artist(&self) -> &str {
        self.compiled.project.meta.artist.as_deref().unwrap_or("")
    }

    pub fn charter(&self) -> &str {
        self.compiled
            .project
            .meta
            .authors
            .first()
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn level(&self) -> &str {
        self.compiled.project.meta.level.as_deref().unwrap_or("")
    }

    pub fn set_flip(&mut self, flip: ChartFlip) {
        self.config.flip = flip;
        self.judge.flip = flip;
    }

    pub fn set_dpi(&mut self, dpi: f64) {
        self.config.dpi = dpi;
        self.judge.dpi = dpi;
    }

    pub fn set_challenge_mode(&mut self, challenge_mode: bool) {
        if self.config.challenge_mode == challenge_mode {
            return;
        }
        self.config.challenge_mode = challenge_mode;
        self.judge.profile = if challenge_mode {
            JudgementProfile::challenge()
        } else {
            JudgementProfile::standard()
        };
    }

    pub fn set_duration_sec(&mut self, dur: f64) {
        self.duration_sec = dur.max(0.01);
        self.config.render.duration_sec = self.duration_sec;
    }

    pub fn asset_bindings_mut(&mut self) -> &mut AssetBindings {
        &mut self.config.render.assets
    }

    pub fn set_custom_hitsound_slots(&mut self, slots: HashMap<String, u32>) {
        self.judge.custom_hitsound_slots = slots;
    }

    /// Queues a raw OS contact snapshot to be consumed on the next `step()` call (for `onAbsent` gates).
    pub fn push_raw_contact_snapshot(&mut self, snap: RawContactSnapshot) {
        self.pending_raw_snapshots.push(snap);
    }

    pub fn duration_sec(&self) -> f64 {
        self.duration_sec
    }

    pub fn play_result(&self) -> crate::rules::PhigrosPlayResult {
        self.judge.play_result()
    }

    pub fn finish_sec(&self) -> f64 {
        self.duration_sec + OUTRO_DURATION_SEC
    }

    pub fn base_score(&self) -> i64 {
        self.judge.base_score
    }

    pub fn chart_score(&self) -> i64 {
        self.judge.chart_score
    }

    pub fn set_autoplay(&mut self, autoplay: bool) {
        if self.config.autoplay == autoplay {
            return;
        }
        self.config.autoplay = autoplay;
        self.judge.autoplay = autoplay;
        self.judge.reset(&self.compiled, self.now_ns);
        self.outro_flushed = false;
    }

    fn rebuild_judge_for_compiled(&mut self) {
        let profile = if self.config.challenge_mode {
            JudgementProfile::challenge()
        } else {
            JudgementProfile::standard()
        };
        let saved_hitsounds = std::mem::take(&mut self.judge.custom_hitsound_slots);
        let mut judge = JudgeEngine::new(
            &self.compiled,
            self.config.autoplay,
            profile,
            self.config.dpi,
        );
        judge.flip = self.config.flip;
        judge.custom_hitsound_slots = saved_hitsounds;
        judge.emit_autoplay_hitsounds = !self.external_autoplay_hitsounds;

        if self.config.duration_sec.is_none() {
            let mut last_ns: i64 = 0;
            for n in &judge.playable_notes {
                last_ns = last_ns.max(n.info.until_ns.unwrap_or(n.info.at_ns));
            }
            for cn in &self.compiled.nodes {
                if let Some(s) = cn.start_ns {
                    last_ns = last_ns.max(s);
                }
                if let Some(e) = cn.end_ns {
                    last_ns = last_ns.max(e);
                }
            }
            for ev in &self.compiled.static_events {
                last_ns = last_ns.max(ev.time_ns);
            }
            self.duration_sec = (last_ns as f64 * 1e-9 + 1.0).max(4.0);
            self.config.render.duration_sec = self.duration_sec;
        }

        self.judge = judge;
        self.outro_flushed = self.now_ns >= (self.duration_sec * 1e9).round() as i64;
        self.judge.suppress_sound_and_fx_until_ns = Some(self.now_ns);
        if self.config.autoplay {
            let mut dummy = Vec::new();
            let _ = self.judge.step(
                &self.compiled,
                self.now_ns,
                self.now_ns,
                1.0,
                [1920.0, 1080.0],
                &[],
                &[],
                &mut dummy,
            );
        }
        self.judge.suppress_sound_and_fx_until_ns = None;
    }

    /// Replaces the compiled chart in place while preserving uploaded GPU [`AssetBindings`]
    /// and custom hitsound slot mappings, then resyncs judgement state to the current timestamp.
    pub fn update_compiled(&mut self, compiled: CompiledProject) {
        self.compiled = compiled;
        self.rebuild_judge_for_compiled();
    }

    /// Applies a structured [`PzcPatch`] atomically while preserving uploaded GPU [`AssetBindings`].
    /// On the O(K) in-place fast path, avoids cloning the compiled project or rebuilding unchanged
    /// judgement tables.
    pub fn apply_patch(&mut self, patch: &PzcPatch) -> Result<PatchReport, Diagnostic> {
        // `CompiledProject::apply_patch` is already atomic on error (leaves `self.compiled` intact).
        let report = self.compiled.apply_patch(patch, &PhigrosPzcSchema)?;
        if report.full_rebuild {
            self.rebuild_judge_for_compiled();
        } else {
            let timing_changed = self
                .judge
                .sync_fast_patched_notes(&self.compiled, &report.touched_nodes);
            if timing_changed {
                let target_ns = self.now_ns;
                self.judge.reset(&self.compiled, i64::MIN / 4);
                self.judge.suppress_sound_and_fx_until_ns = Some(target_ns - 600_000_000);
                if self.config.autoplay {
                    let saved_emit = self.judge.emit_autoplay_hitsounds;
                    self.judge.emit_autoplay_hitsounds = false;
                    let mut dummy = Vec::new();
                    let _ = self.judge.step(
                        &self.compiled,
                        target_ns,
                        target_ns,
                        1.0,
                        [1920.0, 1080.0],
                        &[],
                        &[],
                        &mut dummy,
                    );
                    self.judge.emit_autoplay_hitsounds = saved_emit;
                }
                self.judge.suppress_sound_and_fx_until_ns = None;
            }
        }
        Ok(report)
    }

    /// Evaluates offline playback/scrubbing state at `ctx` incrementally when advancing forward,
    /// avoiding O(N) judge resets and redundant hit-effect scene re-evaluations on every frame.
    pub fn evaluate_offline_at(&mut self, ctx: &EvalContext, force_resync: bool) {
        let target_ns = ctx.music_time.as_nanos();
        self.now_ns = target_ns;
        if !self.config.autoplay {
            return;
        }
        let output_px = [
            ctx.viewport.physical_px[0].max(1) as f64,
            ctx.viewport.physical_px[1].max(1) as f64,
        ];
        let prev_ns = self.judge.last_music_ns;
        let can_step_forward = !force_resync
            && prev_ns > i64::MIN / 8
            && target_ns >= prev_ns
            && target_ns - prev_ns <= 1_000_000_000;

        let saved_emit = self.judge.emit_autoplay_hitsounds;
        self.judge.emit_autoplay_hitsounds = false;
        let mut dummy = Vec::new();
        if can_step_forward {
            if target_ns > prev_ns {
                let _ = self.judge.step(
                    &self.compiled,
                    target_ns,
                    target_ns,
                    1.0,
                    output_px,
                    &[],
                    &[],
                    &mut dummy,
                );
            }
        } else {
            self.judge.reset(&self.compiled, i64::MIN / 4);
            self.judge.suppress_sound_and_fx_until_ns = Some(target_ns - 600_000_000);
            let _ = self.judge.step(
                &self.compiled,
                target_ns,
                target_ns,
                1.0,
                output_px,
                &[],
                &[],
                &mut dummy,
            );
            self.judge.suppress_sound_and_fx_until_ns = None;
        }
        self.judge.emit_autoplay_hitsounds = saved_emit;
        self.judge.display_score.snap(self.judge.chart_score as f64);
        self.judge
            .display_std_dev_ms
            .snap(self.judge.timing_stats.std_dev_ms());
    }

    /// Evaluates a serializable read-only [`SceneSnapshot`] at `ctx`.
    pub fn query_scene(&self, ctx: &EvalContext) -> Result<SceneSnapshot, String> {
        let time_ns = ctx.music_time.as_nanos();
        let vp = [
            ctx.viewport.physical_px[0].max(1) as f64,
            ctx.viewport.physical_px[1].max(1) as f64,
        ];
        let vis_snap = self.judge.visual_snapshot(&self.compiled, time_ns);
        self.compiled.query_scene(time_ns, vp, &vis_snap)
    }

    /// Samples a property channel or variable across a beat or second range.
    pub fn sample_channel(
        &self,
        req: &ChannelSampleRequest,
    ) -> Result<ChannelSamples, String> {
        let vis_snap = self.judge.visual_snapshot(&self.compiled, self.now_ns);
        self.compiled.sample_channel(req, &vis_snap)
    }

    pub fn build_frame_with_stats(
        &self,
        ctx: &EvalContext,
        out: &mut FramePacket,
    ) -> Result<FrameStats, String> {
        if let Ok(mut scratch) = self.eval_scratch.try_borrow_mut() {
            build_phigros_frame_with_scratch(
                &self.compiled,
                &self.judge,
                ctx.music_time.as_nanos(),
                ctx.viewport,
                &self.config.render,
                out,
                &mut scratch,
            )
        } else {
            let mut scratch = crate::pzc::SceneEvalScratch::default();
            build_phigros_frame_with_scratch(
                &self.compiled,
                &self.judge,
                ctx.music_time.as_nanos(),
                ctx.viewport,
                &self.config.render,
                out,
                &mut scratch,
            )
        }
    }
    /// Evaluates active video nodes at `music_time_ns` and returns `(asset_id, media_time_sec)`
    /// using each video node's pre-integrated `playback.speed` and optional `playback.progress`.
    pub fn active_video_timestamps(
        &self,
        music_time_ns: i64,
        media_durations: &HashMap<String, f64>,
    ) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        let music_sec = music_time_ns as f64 * 1e-9;
        let beat = self.compiled.timeline.beat_at_ns(music_time_ns);
        let vis_snap = self.judge.visual_snapshot(&self.compiled, music_time_ns);
        let Ok((stage, vars, poses)) =
            self.compiled.eval_scene_at(music_time_ns, [1920.0, 1080.0], &vis_snap)
        else {
            return out;
        };
        let tctx = crate::pzc::TrackSampleCtx {
            beat,
            second: music_sec,
            ..Default::default()
        };
        for (idx, cn) in self.compiled.nodes.iter().enumerate() {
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
            if let crate::pzc::CompiledNodeKind::Video {
                source, playback, ..
            } = &cn.kind
            {
                let env = crate::pzc::compiler::ProjectEvalEnv {
                    compiled: &self.compiled,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: 16.0 / 9.0,
                    rule_snap: &vis_snap,
                    var_values: crate::pzc::VarLookup::Map(&vars),
                    node_poses: crate::pzc::compiler::PoseView::Ready(&poses),
                    self_idx: Some(idx),
                    parent_idx: cn.parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let known_dur = media_durations.get(source).copied();
                let dur = known_dur.unwrap_or(self.duration_sec);
                if let Ok(t_sec) = playback.eval_media_seconds(
                    cn.start_ns.unwrap_or(0),
                    music_time_ns,
                    dur,
                    false,
                    &tctx,
                    &env,
                ) {
                    let do_loop = playback.loop_playback.unwrap_or(false);
                    if !do_loop
                        && let Some(d) = known_dur
                        && t_sec >= d
                    {
                        continue;
                    }
                    out.push((source.clone(), t_sec));
                }
            }
        }
        out
    }
}

impl GameMode for PhigrosMode {
    fn info(&self) -> ModeInfo {
        ModeInfo {
            id: "phigros",
            name: "Phigros",
            version: "1",
        }
    }

    fn replay_format(&self) -> &'static str {
        crate::pzc::PZC_FORMAT_VERSION
    }

    fn rule_revision(&self) -> &'static str {
        RULE_REVISION
    }

    fn replay_content_hash(&self) -> Option<[u8; 32]> {
        self.content_hash
    }

    fn pending_contacts(&self) -> &[RawContactSnapshot] {
        &self.pending_raw_snapshots
    }

    fn queue_replay_contacts(&mut self, snapshots: &[RawContactSnapshot]) {
        self.pending_raw_snapshots.extend_from_slice(snapshots);
    }

    fn aspect_policy(&self) -> AspectPolicy {
        AspectPolicy::Fill
    }

    fn timeline(&self) -> &MusicalTimeline {
        self.compiled.timeline.core_timeline()
    }

    fn start_time(&self) -> MusicTime {
        MusicTime::from_secs_f64(-INTRO_DURATION_SEC)
    }

    fn can_pause(&self) -> bool {
        self.now_ns >= 0 && (self.now_ns as f64 * 1e-9) < self.duration_sec
    }

    fn can_seek(&self) -> bool {
        self.config.autoplay
    }

    fn step(&mut self, ctx: &StepContext, inputs: &[TimestampedInput]) -> StepOutput {
        let music_ns = ctx.music_time.as_nanos();
        let judge_ns = ctx.judge_time.as_nanos();
        self.now_ns = music_ns;

        let output_px = [
            ctx.viewport.physical_px[0].max(1) as f64,
            ctx.viewport.physical_px[1].max(1) as f64,
        ];
        let snaps = std::mem::take(&mut self.pending_raw_snapshots);
        let mut audio_triggers = Vec::new();
        if music_ns < 0 {
            return StepOutput {
                audio_triggers,
                finished: false,
            };
        }
        let dur_ns = (self.duration_sec * 1e9).round() as i64;

        if music_ns >= dur_ns {
            if !self.outro_flushed {
                let _ = self.judge.step(
                    &self.compiled,
                    dur_ns,
                    judge_ns.min(dur_ns),
                    ctx.playback_rate,
                    output_px,
                    inputs,
                    &snaps,
                    &mut audio_triggers,
                );
                let _ = self.judge.flush_at_end(
                    &self.compiled,
                    dur_ns,
                    judge_ns.min(dur_ns),
                    output_px,
                );
                self.outro_flushed = true;
            }
            return StepOutput {
                audio_triggers,
                finished: music_ns as f64 * 1e-9 >= self.finish_sec(),
            };
        }

        let _ = self.judge.step(
            &self.compiled,
            music_ns,
            judge_ns,
            ctx.playback_rate,
            output_px,
            inputs,
            &snaps,
            &mut audio_triggers,
        );

        StepOutput {
            audio_triggers,
            finished: false,
        }
    }

    fn evaluate_at(&mut self, ctx: &EvalContext) {
        self.now_ns = ctx.music_time.as_nanos();
        if self.config.autoplay {
            let saved_emit = self.judge.emit_autoplay_hitsounds;
            self.judge.reset(&self.compiled, i64::MIN / 4);
            self.judge.emit_autoplay_hitsounds = false;
            self.judge.suppress_sound_and_fx_until_ns = Some(self.now_ns - 600_000_000);
            let mut dummy = Vec::new();
            let output_px = [
                ctx.viewport.physical_px[0].max(1) as f64,
                ctx.viewport.physical_px[1].max(1) as f64,
            ];
            let _ = self.judge.step(
                &self.compiled,
                self.now_ns,
                self.now_ns,
                1.0,
                output_px,
                &[],
                &[],
                &mut dummy,
            );
            self.judge.emit_autoplay_hitsounds = saved_emit;
            self.judge.suppress_sound_and_fx_until_ns = None;
        }
    }

    fn build_frame(&self, ctx: &EvalContext, out: &mut FramePacket) {
        let _ = self.build_frame_with_stats(ctx, out);
        if let Some(region) = out
            .actions
            .iter_mut()
            .find(|r| r.id == playless_mode_api::PAUSE_ACTION)
        {
            region.size = region.size.map(|v| v.max(44.0 * ctx.viewport.scale_factor));
        }
    }

    fn on_pause(&mut self) {
        self.judge.clear_active_inputs();
    }

    fn on_seek(&mut self, target: MusicTime) {
        self.on_seek_at(target, target);
    }

    fn on_seek_at(&mut self, render: MusicTime, judge: MusicTime) {
        self.now_ns = render.as_nanos();
        self.outro_flushed = self.now_ns >= (self.duration_sec * 1e9).round() as i64;
        self.judge.reset(&self.compiled, judge.as_nanos());
        self.judge.suppress_sound_and_fx_until_ns = Some(render.as_nanos());
        if self.config.autoplay {
            let mut dummy = Vec::new();
            let _ = self.judge.step(
                &self.compiled,
                render.as_nanos(),
                judge.as_nanos(),
                1.0,
                [1920.0, 1080.0],
                &[],
                &[],
                &mut dummy,
            );
        }
        self.judge.suppress_sound_and_fx_until_ns = None;
    }

    fn restart(&mut self, target: MusicTime) {
        self.now_ns = target.as_nanos();
        self.outro_flushed = false;
        self.pending_raw_snapshots.clear();
        self.judge.reset(&self.compiled, target.as_nanos());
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
        from_chart_time: MusicTime,
        to_chart_time: MusicTime,
        out: &mut Vec<AudioTrigger>,
    ) {
        if !self.config.autoplay {
            return;
        }
        let from_ns = from_chart_time.as_nanos();
        let to_ns = to_chart_time.as_nanos();
        for entry in &self.judge.playable_notes {
            if entry.info.at_ns > from_ns && entry.info.at_ns <= to_ns {
                let default_slot = match entry.info.note_type.as_str() {
                    "tap" | "hold" => 0u32,
                    "drag" => 1u32,
                    "flick" => 2u32,
                    _ => 0u32,
                };
                let slot = match &entry.info.feedback_sound {
                    Some(crate::pzc::CompiledSource::Const(aid)) => self
                        .judge
                        .custom_hitsound_slots
                        .get(aid)
                        .copied()
                        .unwrap_or(default_slot),
                    _ => default_slot,
                };
                out.push(AudioTrigger::PlayHitsound {
                    id: slot,
                    gain: 1.0,
                    at_music_time: Some(MusicTime::from_nanos(entry.info.at_ns)),
                });
            }
        }
    }

    fn summary(&self) -> Option<RunSummary> {
        if self.judge.aborted.is_some() {
            return None;
        }
        let res = self.judge.play_result();
        let cover_tex: Option<(TextureId, f32)> = self
            .compiled
            .project
            .meta
            .cover
            .as_deref()
            .and_then(|cid| self.config.render.assets.images.get(cid))
            .map(|&(tex, [w, h])| (tex, w.max(1) as f32 / h.max(1) as f32));
        Some(RunSummary {
            title: self.compiled.project.meta.title.clone().unwrap_or_default(),
            artist: self
                .compiled
                .project
                .meta
                .artist
                .clone()
                .unwrap_or_default(),
            difficulty: self.compiled.project.meta.level.clone().unwrap_or_default(),
            duration_sec: self.duration_sec,
            score: res.score,
            chart_score: Some(self.judge.chart_score),
            accuracy: res.accuracy,
            max_combo: res.max_combo,
            std_dev_ms: res.std_dev_ms,
            grade: res.rank.as_str(),
            judgements: vec![
                ("PERFECT", res.perfect),
                ("GOOD", res.good),
                ("BAD", res.bad),
                ("MISS", res.miss),
            ],
            autoplay: res.autoplay,
            challenge: res.challenge_mode,
            artwork: cover_tex,
            grade_image: self.config.ending.images.get(res.rank.as_str()).copied(),
            ending_clip: self.config.ending.music,
            ending_loop_sec: self.config.ending.loop_sec,
        })
    }

    fn snapshot(&self) -> Option<Vec<u8>> {
        if self.judge.aborted.is_some() {
            return None;
        }
        serde_json::to_vec(&(self.now_ns, self.outro_flushed, self.judge.snapshot())).ok()
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), ModeError> {
        let (now, flushed, snap): (i64, bool, RuleSnapshot) = serde_json::from_slice(data)
            .map_err(|e| ModeError(format!("invalid native snapshot: {e}")))?;
        if snap.notes.len() != self.judge.notes.len()
            || snap.hook_once_run.len() != self.compiled.hooks.len()
        {
            return Err(ModeError(
                "native snapshot does not match chart layout".into(),
            ));
        }
        self.judge.restore(snap);
        self.pending_raw_snapshots.clear();
        self.now_ns = now;
        self.outro_flushed = flushed;
        Ok(())
    }
}

impl SceneInspectable for PhigrosMode {
    fn hit_test(&self, screen_px: [f32; 2], ctx: &EvalContext) -> Option<SceneHit> {
        let time_ns = ctx.music_time.as_nanos();
        let vp = [
            ctx.viewport.physical_px[0].max(1) as f64,
            ctx.viewport.physical_px[1].max(1) as f64,
        ];
        let vis_snap = self.judge.visual_snapshot(&self.compiled, time_ns);
        let (stage, vars, poses) = self.compiled.eval_scene_at(time_ns, vp, &vis_snap).ok()?;
        let pt_px = [screen_px[0] as f64, screen_px[1] as f64];
        let stage_pt = stage.px_to_stage(pt_px);
        let scale = ctx.viewport.scale_factor.max(0.5) as f64;
        let pick_r = 24.0 * scale;
        let beat = self.compiled.timeline.beat_at_ns(time_ns);
        let music_sec = time_ns as f64 * 1e-9;

        // Order active visible nodes front-to-back by `(z_index, idx)`.
        let mut order: Vec<usize> = (0..self.compiled.nodes.len())
            .filter(|&i| {
                let cn = &self.compiled.nodes[i];
                let active = cn.start_ns.is_none_or(|s| time_ns >= s)
                    && cn.end_ns.is_none_or(|e| time_ns < e);
                active && poses[i].visible
            })
            .collect();
        order.sort_by(|&a, &b| {
            poses[b]
                .z_index
                .total_cmp(&poses[a].z_index)
                .then_with(|| b.cmp(&a))
        });

        for idx in order {
            let spec = &self.compiled.project.nodes[idx];
            let cn = &self.compiled.nodes[idx];
            let pose = &poses[idx];
            let local_pos = pose
                .world
                .inverse()
                .map(|inv| inv.transform_point(stage_pt))
                .unwrap_or([0.0, 0.0]);

            match (&spec.kind, &cn.kind) {
                (crate::pzc::NodeKindSpec::Note { .. }, crate::pzc::CompiledNodeKind::Note) => {
                    let note_stage = pose.world.transform_point([0.0, 0.0]);
                    let note_px = stage.stage_to_px(note_stage);
                    let dist = ((pt_px[0] - note_px[0]).powi(2) + (pt_px[1] - note_px[1]).powi(2))
                        .sqrt();
                    if dist <= pick_r {
                        return Some(SceneHit {
                            id: spec.id.clone(),
                            index: Some(idx as u64),
                            kind: SceneHitKind::NoteHead,
                            local_pos,
                            distance_px: dist as f32,
                        });
                    }
                }
                (
                    crate::pzc::NodeKindSpec::Shape { .. },
                    crate::pzc::CompiledNodeKind::Shape { geometry, .. },
                ) => {
                    let tctx = crate::pzc::TrackSampleCtx {
                        beat,
                        second: music_sec,
                        ..Default::default()
                    };
                    if let Ok(region) = self.compiled.eval_region_source(
                        geometry,
                        pose.world,
                        &tctx,
                        stage,
                        &vars,
                        &poses,
                        &vis_snap,
                        Some(idx),
                        None,
                    ) && region.contains(stage_pt)
                    {
                        return Some(SceneHit {
                            id: spec.id.clone(),
                            index: Some(idx as u64),
                            kind: SceneHitKind::Shape,
                            local_pos,
                            distance_px: 0.0,
                        });
                    }
                }
                (
                    crate::pzc::NodeKindSpec::Image { .. }
                    | crate::pzc::NodeKindSpec::Sprite { .. }
                    | crate::pzc::NodeKindSpec::Video { .. },
                    crate::pzc::CompiledNodeKind::Image { size, .. }
                    | crate::pzc::CompiledNodeKind::Sprite { size, .. }
                    | crate::pzc::CompiledNodeKind::Video { size, .. },
                ) => {
                    let tctx = crate::pzc::TrackSampleCtx {
                        beat,
                        second: music_sec,
                        ..Default::default()
                    };
                    let env = crate::pzc::compiler::ProjectEvalEnv {
                        compiled: &self.compiled,
                        tctx,
                        stage: Some(stage),
                        viewport_aspect: vp[0] / vp[1],
                        rule_snap: &vis_snap,
                        var_values: crate::pzc::VarLookup::Map(&vars),
                        node_poses: crate::pzc::compiler::PoseView::Ready(&poses),
                        self_idx: Some(idx),
                        parent_idx: cn.parent_idx,
                        base_pose: None,
                        anim_value: None,
                        auto_progress: None,
                        hit_space: None,
                    };
                    if let Ok(sz) = size.eval(&tctx, &env)
                        && local_pos[0].abs() <= sz[0] * 0.5
                        && local_pos[1].abs() <= sz[1] * 0.5
                    {
                        return Some(SceneHit {
                            id: spec.id.clone(),
                            index: Some(idx as u64),
                            kind: SceneHitKind::Node,
                            local_pos,
                            distance_px: 0.0,
                        });
                    }
                }
                _ => {
                    let pivot_px = stage.stage_to_px(pose.world_pivot);
                    let dist = ((pt_px[0] - pivot_px[0]).powi(2)
                        + (pt_px[1] - pivot_px[1]).powi(2))
                    .sqrt();
                    if dist <= pick_r {
                        return Some(SceneHit {
                            id: spec.id.clone(),
                            index: Some(idx as u64),
                            kind: SceneHitKind::Node,
                            local_pos,
                            distance_px: dist as f32,
                        });
                    }
                }
            }
        }
        None
    }

    fn build_overlay(&self, ctx: &EvalContext, opts: &OverlayOptions, out: &mut FramePacket) {
        let time_ns = ctx.music_time.as_nanos();
        let vp = [
            ctx.viewport.physical_px[0].max(1) as f64,
            ctx.viewport.physical_px[1].max(1) as f64,
        ];
        let vis_snap = self.judge.visual_snapshot(&self.compiled, time_ns);
        let Ok((stage, vars, poses)) = self.compiled.eval_scene_at(time_ns, vp, &vis_snap) else {
            return;
        };
        let beat = self.compiled.timeline.beat_at_ns(time_ns);
        let music_sec = time_ns as f64 * 1e-9;
        let tctx = crate::pzc::TrackSampleCtx {
            beat,
            second: music_sec,
            ..Default::default()
        };
        let base_sort = crate::depth::SORT_OVERLAY;
        let mut stats = FrameStats::default();

        // 1. Safe-frame / logical stage boundary
        if opts.show_safe_frame {
            let [x, y, w, h] = stage.rect_px;
            let border = 2.0_f32;
            let col = [0.22, 0.74, 0.97, 0.75];
            let edges = [
                ([x as f32 + w as f32 * 0.5, y as f32], [w as f32, border]),
                (
                    [x as f32 + w as f32 * 0.5, (y + h) as f32],
                    [w as f32, border],
                ),
                ([x as f32, y as f32 + h as f32 * 0.5], [border, h as f32]),
                (
                    [(x + w) as f32, y as f32 + h as f32 * 0.5],
                    [border, h as f32],
                ),
            ];
            for (pos, size) in edges {
                out.push_quad(
                    crate::depth::LAYER_STAGE,
                    base_sort,
                    QuadDraw::solid(pos, size, 0.0, col),
                );
            }
        }

        // 2. Active input gates
        if opts.show_gates {
            let gate_col = [0.97, 0.32, 0.32, 0.85];
            for gate in &self.compiled.gates {
                if time_ns < gate.start_ns || time_ns >= gate.end_ns {
                    continue;
                }
                if let Ok(region) = self.compiled.eval_region_source(
                    &gate.region,
                    crate::pzc::Mat2D::IDENTITY,
                    &tctx,
                    stage,
                    &vars,
                    &poses,
                    &vis_snap,
                    None,
                    None,
                ) {
                    crate::render::emit_region_stroke(
                        &region,
                        4.0,
                        gate_col,
                        &stage,
                        base_sort + 1,
                        out,
                        &mut stats,
                    );
                }
            }
        }

        // 3. Custom hit regions for upcoming/active playable notes
        if opts.show_hit_regions {
            let hit_col = [0.2, 0.92, 0.85, 0.8];
            for cn in &self.compiled.nodes {
                let Some(note) = &cn.note else { continue };
                if !note.playable {
                    continue;
                }
                let end_ns = note.until_ns.unwrap_or(note.at_ns);
                if time_ns < note.at_ns - 2_000_000_000 || time_ns > end_ns + 200_000_000 {
                    continue;
                }
                if let Some(hr) = &note.hit_region {
                    let pose = &poses[cn.idx];
                    if let Ok(region) = self.compiled.eval_region_source(
                        hr,
                        pose.landing,
                        &tctx,
                        stage,
                        &vars,
                        &poses,
                        &vis_snap,
                        Some(cn.idx),
                        None,
                    ) {
                        crate::render::emit_region_stroke(
                            &region,
                            3.0,
                            hit_col,
                            &stage,
                            base_sort + 2,
                            out,
                            &mut stats,
                        );
                    }
                }
            }
        }

        // 4. Node anchors, selection highlights & bounds
        for (idx, spec) in self.compiled.project.nodes.iter().enumerate() {
            let cn = &self.compiled.nodes[idx];
            if cn.start_ns.is_some_and(|s| time_ns < s) || cn.end_ns.is_some_and(|e| time_ns >= e) {
                continue;
            }
            let is_selected = opts.selected_ids.iter().any(|s| s == &spec.id);
            let is_hovered = opts.hovered_id.as_deref() == Some(spec.id.as_str());
            let show_this = opts.show_anchors || is_selected || is_hovered;
            if !show_this {
                continue;
            }
            let pose = &poses[idx];
            let p_px = stage.stage_to_px(pose.world_pivot);
            let center = [p_px[0] as f32, p_px[1] as f32];
            let rot_rad = (pose.world_rotation as f32).to_radians();
            let (col, arm) = if is_selected {
                ([1.0, 0.82, 0.25, 0.98], 16.0_f32)
            } else if is_hovered {
                ([0.45, 0.88, 1.0, 0.95], 13.0_f32)
            } else {
                ([0.25, 0.95, 0.65, 0.78], 10.0_f32)
            };
            let sort = if is_selected {
                base_sort + 5
            } else {
                base_sort + 3
            };
            out.push_quad(
                crate::depth::LAYER_STAGE,
                sort,
                QuadDraw::solid(center, [arm, 2.0], rot_rad, col),
            );
            out.push_quad(
                crate::depth::LAYER_STAGE,
                sort,
                QuadDraw::solid(center, [2.0, arm], rot_rad, col),
            );
            if is_selected || opts.show_bounds {
                let box_sz = if is_selected { 26.0 } else { 18.0 };
                let t = 1.5_f32;
                let h = box_sz * 0.5;
                out.push_quad(
                    crate::depth::LAYER_STAGE,
                    sort,
                    QuadDraw::solid([center[0], center[1] - h], [box_sz, t], 0.0, col),
                );
                out.push_quad(
                    crate::depth::LAYER_STAGE,
                    sort,
                    QuadDraw::solid([center[0], center[1] + h], [box_sz, t], 0.0, col),
                );
                out.push_quad(
                    crate::depth::LAYER_STAGE,
                    sort,
                    QuadDraw::solid([center[0] - h, center[1]], [t, box_sz], 0.0, col),
                );
                out.push_quad(
                    crate::depth::LAYER_STAGE,
                    sort,
                    QuadDraw::solid([center[0] + h, center[1]], [t, box_sz], 0.0, col),
                );
            }
            out.push_text(
                crate::depth::LAYER_STAGE,
                sort + 1,
                TextDraw::new(
                    [center[0] + 10.0, center[1] - 12.0],
                    11.0,
                    col,
                    TextAlign::Left,
                    spec.id.clone(),
                ),
            );
        }
    }
}

/// Built-in 17-note native `pzc/1` showcase chart used by sample playback and tests.
pub fn sample_pzc_chart_json() -> &'static str {
    r##"{
  "format": "pzc/1",
  "mode": "phigros/1",
  "meta": {
    "title": "Playless Built-in Showcase",
    "artist": "PhiZone",
    "authors": ["Playless Clean-Room"],
    "level": "IN Lv.14"
  },
  "music": "bgm",
  "assets": {
    "bgm": { "kind": "audio", "path": "bgm.ogg" }
  },
  "timing": {
    "tempo": [
      { "beat": 0, "bpm": 140 },
      { "beat": 8, "bpm": 175 }
    ]
  },
  "stage": {
    "design": [1350, 900]
  },
  "shapes": {
    "bar": { "kind": "rect", "size": [4000, 6.75] }
  },
  "scrolls": {
    "main": { "unit": "duPerSecond", "speed": 1200 },
    "side": { "unit": "duPerSecond", "speed": 960 }
  },
  "nodes": [
    {
      "id": "line_0",
      "kind": "group",
      "transform": { "position": [0, 240] }
    },
    {
      "id": "line_0_ink",
      "parent": "line_0",
      "kind": "shape",
      "geometry": { "shape": "bar" }
    },
    { "id": "n0",  "parent": "line_0", "kind": "note", "type": "tap",   "at": { "beat": 1 },    "scroll": "main", "transform": { "position": [-240, 0] } },
    { "id": "n1",  "parent": "line_0", "kind": "note", "type": "tap",   "at": { "beat": 1 },    "scroll": "main", "transform": { "position": [240, 0] } },
    { "id": "n2",  "parent": "line_0", "kind": "note", "type": "drag",  "at": { "beat": 2 },    "scroll": "main", "transform": { "position": [-120, 0] } },
    { "id": "n3",  "parent": "line_0", "kind": "note", "type": "drag",  "at": { "beat": [2, 1, 2] },  "scroll": "main", "transform": { "position": [0, 0] } },
    { "id": "n4",  "parent": "line_0", "kind": "note", "type": "flick", "at": { "beat": 3 },    "scroll": "main", "transform": { "position": [140, 0] } },
    { "id": "n5",  "parent": "line_0", "kind": "note", "type": "hold",  "at": { "beat": 4 },    "until": { "beat": 6 },  "scroll": "main", "transform": { "position": [-160, 0] } },
    { "id": "n6",  "parent": "line_0", "kind": "note", "type": "tap",   "at": { "beat": 5 },    "scroll": "main", "transform": { "position": [180, 0] } },
    { "id": "n7",  "parent": "line_0", "kind": "note", "type": "flick", "at": { "beat": [6, 1, 2] },  "scroll": "main", "transform": { "position": [80, 0] } },
    { "id": "n8",  "parent": "line_0", "kind": "note", "type": "tap",   "at": { "beat": 8 },    "scroll": "main", "transform": { "position": [-260, 0] } },
    { "id": "n9",  "parent": "line_0", "kind": "note", "type": "flick", "at": { "beat": 8 },    "scroll": "main", "transform": { "position": [260, 0] } },
    { "id": "n10", "parent": "line_0", "kind": "note", "type": "hold",  "at": { "beat": 9 },    "until": { "beat": 11 }, "scroll": "main", "transform": { "position": [0, 0] } },
    { "id": "n11", "parent": "line_0", "kind": "note", "type": "drag",  "at": { "beat": 12 },   "scroll": "main", "transform": { "position": [-150, 0] } },
    { "id": "n12", "parent": "line_0", "kind": "note", "type": "drag",  "at": { "beat": [12, 1, 2] }, "scroll": "main", "transform": { "position": [150, 0] } },
    {
      "id": "line_1",
      "kind": "group",
      "transform": { "position": [0, -200], "rotation": 180 }
    },
    { "id": "n13", "parent": "line_1", "kind": "note", "type": "tap",   "at": { "beat": 3 },    "scroll": "side", "transform": { "position": [-220, 0] } },
    { "id": "n14", "parent": "line_1", "kind": "note", "type": "drag",  "at": { "beat": 7 },    "scroll": "side", "transform": { "position": [220, 0] } },
    { "id": "n15", "parent": "line_0", "kind": "note", "type": "tap",   "at": { "beat": 10 },   "scroll": "side", "transform": { "position": [-180, 0] } },
    { "id": "n16", "parent": "line_0", "kind": "note", "type": "flick", "at": { "beat": 11 },   "scroll": "side", "transform": { "position": [180, 0] } }
  ]
}"##
}

/// Helper to build a `ViewportMetrics` from width and height.
pub fn viewport_px(w: u32, h: u32) -> ViewportMetrics {
    ViewportMetrics::from_physical(w, h)
}

/// Host GPU/asset registration sink for binding a `PzcBundle` to `PhigrosMode`.
pub trait PzcAssetSink {
    fn register_texture(&mut self, id: TextureId, data: &playless_assets::TextureData);
    fn register_truetype_font(
        &mut self,
        id: playless_draw::FontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String>;
    fn register_shader(
        &mut self,
        id: playless_draw::ShaderId,
        fragment_wgsl: &str,
    ) -> Result<(), String>;
}

/// Summary of loaded and rejected assets from a `PzcBundle`.
#[derive(Clone, Debug, Default)]
pub struct PzcAssetLoadReport {
    pub images_loaded: usize,
    pub fonts_loaded: usize,
    pub shaders_loaded: usize,
    /// `(asset_id, relative_path, raw_audio_bytes)` for all audio assets in the bundle.
    pub audio_assets: Vec<(String, String, Vec<u8>)>,
    /// `(asset_id, relative_path)` for all video assets in the bundle.
    pub video_assets: Vec<(String, String)>,
    /// Non-fatal warnings (e.g., rejected custom shaders that fall back to bypass).
    pub warnings: Vec<String>,
}

/// Decodes and binds all images, fonts, WGSL shaders, and collects audio/video assets
/// from a `PzcBundle` into `PhigrosMode` + host GPU sink.
pub fn apply_pzc_bundle_assets(
    bundle: &PzcBundle,
    mode: &mut PhigrosMode,
    sink: &mut dyn PzcAssetSink,
) -> PzcAssetLoadReport {
    let mut report = PzcAssetLoadReport::default();
    report
        .warnings
        .extend(mode.compiled.diagnostics.iter().map(ToString::to_string));
    let mut next_tex: u32 = 2000;
    let mut next_font: u32 = 100;
    let mut next_shader: u32 = 100;

    let cover_asset_id = bundle.project.meta.cover.as_deref();
    for (asset_id, asset) in &bundle.project.assets {
        let path = asset.path.as_str();
        let Some(bytes) = bundle.files.get(path) else {
            report.warnings.push(format!(
                "asset `{asset_id}` path `{path}` not present in bundle files"
            ));
            continue;
        };
        match asset.kind {
            crate::pzc::AssetKind::Image => {
                match playless_assets::TextureData::from_image_bytes(bytes) {
                    Ok(tex) => {
                        let tid = TextureId(next_tex);
                        next_tex += 1;
                        sink.register_texture(tid, &tex);
                        mode.asset_bindings_mut()
                            .images
                            .insert(asset_id.clone(), (tid, [tex.width, tex.height]));
                        if cover_asset_id == Some(asset_id.as_str()) {
                            let bg_aspect = tex.width.max(1) as f32 / tex.height.max(1) as f32;
                            let processed = tex.blurred_and_dimmed(
                                mode.config.render.bg_blur,
                                mode.config.render.bg_luminance,
                            );
                            let outer = processed.desaturated_and_dimmed(0.25, 0.55);
                            sink.register_texture(
                                crate::PhigrosTextureSlots::BACKGROUND,
                                &processed,
                            );
                            sink.register_texture(
                                crate::PhigrosTextureSlots::BACKGROUND_OUTER,
                                &outer,
                            );
                            mode.config.render.has_background_texture = true;
                            mode.config.render.has_outer_background_texture = true;
                            mode.config.render.background_aspect = bg_aspect;
                        }
                        report.images_loaded += 1;
                    }
                    Err(e) => {
                        report.warnings.push(format!(
                            "failed to decode image asset `{asset_id}` (`{path}`): {e}"
                        ));
                    }
                }
            }
            crate::pzc::AssetKind::Font => {
                let fid = playless_draw::FontId(next_font);
                next_font += 1;
                match sink.register_truetype_font(fid, vec![bytes.clone()]) {
                    Ok(()) => {
                        mode.asset_bindings_mut()
                            .fonts
                            .insert(asset_id.clone(), fid);
                        if let Ok(metrics) =
                            playless_assets::FontMetrics::from_font_bytes(&[bytes.clone()])
                        {
                            mode.asset_bindings_mut()
                                .font_metrics
                                .insert(asset_id.clone(), metrics);
                        }
                        report.fonts_loaded += 1;
                    }
                    Err(e) => {
                        report.warnings.push(format!(
                            "failed to register font asset `{asset_id}` (`{path}`): {e}"
                        ));
                    }
                }
            }
            crate::pzc::AssetKind::Shader => match std::str::from_utf8(bytes) {
                Ok(wgsl) => {
                    let sid = playless_draw::ShaderId(next_shader);
                    next_shader += 1;
                    match sink.register_shader(sid, wgsl) {
                        Ok(()) => {
                            mode.asset_bindings_mut()
                                .shaders
                                .insert(asset_id.clone(), sid);
                            report.shaders_loaded += 1;
                        }
                        Err(e) => {
                            report.warnings.push(format!(
                                "shader `{asset_id}` (`{path}`) rejected (will bypass): {e}"
                            ));
                        }
                    }
                }
                Err(e) => {
                    report.warnings.push(format!(
                        "shader asset `{asset_id}` (`{path}`) is not valid UTF-8: {e}"
                    ));
                }
            },
            crate::pzc::AssetKind::Audio => {
                report
                    .audio_assets
                    .push((asset_id.clone(), path.to_string(), bytes.clone()));
            }
            crate::pzc::AssetKind::Video => {
                report
                    .video_assets
                    .push((asset_id.clone(), path.to_string()));
                if !mode.config.render.assets.videos.contains_key(asset_id) {
                    report.warnings.push(format!(
                        "video asset `{asset_id}` (`{path}`) awaiting host video texture binding"
                    ));
                }
            }
        }
    }

    report
}
