//! `PhigrosMode`: native PZC `GameMode` implementation for Phigros.
//!
//! Cleanly separates:
//! - Headless rule plan & simulation (`JudgeEngine`)
//! - Stateless/read-only presentation (`build_phigros_frame`)
//! - Strict WGSL post-FX shader & asset binding

use std::collections::HashMap;

use crate::pzc::{CompiledProject, PhizoneBundle, PhizoneProject};
use playless_core::{MusicTime, MusicalTimeline};
use playless_draw::{FramePacket, TextureId};
use playless_input::TimestampedInput;
use playless_mode_api::{
    AspectPolicy, AudioTrigger, EvalContext, GameMode, ModeError, ModeInfo, RunSummary,
    StepContext, StepOutput, ViewportMetrics,
};

use crate::judge::{
    RULE_REVISION, JudgeEngine, RuleSnapshot, RawContactSnapshot,
};
use crate::render::{
    AssetBindings, FrameStats, RenderOptions, build_phigros_frame,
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
        project: PhizoneProject,
        config: PhigrosConfig,
    ) -> Result<Self, ModeError> {
        let compiled = crate::pzc::compile_project(project).map_err(|d| ModeError(d.to_string()))?;
        Ok(Self::from_compiled(compiled, config))
    }

    pub fn from_bundle(
        bundle: &PhizoneBundle,
        config: PhigrosConfig,
    ) -> Result<Self, ModeError> {
        let mut mode = Self::from_project(bundle.project.clone(), config)?;
        mode.content_hash = Some(bundle.content_hash);
        Ok(mode)
    }

    pub fn rule_revision(&self) -> &'static str {
        RULE_REVISION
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

    pub fn build_frame_with_stats(
        &self,
        ctx: &EvalContext,
        out: &mut FramePacket,
    ) -> Result<FrameStats, String> {
        build_phigros_frame(
            &self.compiled,
            &self.judge,
            ctx.music_time.as_nanos(),
            ctx.viewport,
            &self.config.render,
            out,
        )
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
                    var_values: &vars,
                    node_poses: crate::pzc::compiler::PoseView::Ready(&poses),
                    self_idx: Some(idx),
                    parent_idx: cn.parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let dur = media_durations
                    .get(source)
                    .copied()
                    .unwrap_or(self.duration_sec);
                if let Ok(t_sec) = playback.eval_media_seconds(
                    cn.start_ns.unwrap_or(0),
                    music_time_ns,
                    dur,
                    false,
                    &tctx,
                    &env,
                ) {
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
        let _ = build_phigros_frame(
            &self.compiled,
            &self.judge,
            ctx.music_time.as_nanos(),
            ctx.viewport,
            &self.config.render,
            out,
        );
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
            grade_image: None,
            ending_clip: None,
            ending_loop_sec: 0.0,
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

/// Helper to build a `ViewportMetrics` from width and height.
pub fn viewport_px(w: u32, h: u32) -> ViewportMetrics {
    ViewportMetrics::from_physical(w, h)
}

/// Host GPU/asset registration sink for binding a `PhizoneBundle` to `PhigrosMode`.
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

/// Summary of loaded and rejected assets from a `PhizoneBundle`.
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
/// from a `PhizoneBundle` into `PhigrosMode` + host GPU sink.
pub fn apply_pzc_bundle_assets(
    bundle: &PhizoneBundle,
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
