use std::collections::BTreeMap;
use std::sync::Arc;

use playless_audio::anchor::ClockAnchorSlot;
use playless_audio::mixer::AudioCommand;
use playless_core::{
    AudioPllClock, Beat, CalibrationConfig, ClockProvider, ClockSnapshot, Continuity, HostTime,
    ManualClock, MediaClock, MonotonicClock, MusicTime,
};
use playless_draw::FramePacket;
use playless_gameplay::{
    ReplayCursor, ReplayError, ReplayFile, ReplayFrame, ReplayHeader, ReplayMetadata,
    compute_chart_hash,
};
use playless_input::{
    InputDeviceId, InputPipeline, PointerId, PointerPhase, RawInputEvent, RawInputKind,
    TimestampedInput,
};
use playless_mode_api::{
    AudioTrigger, EvalContext, GameMode, RunSummary, StepContext, ViewportMetrics,
};
use rtrb::Producer;

#[derive(Clone, Debug)]
pub struct FrameTickOutput {
    pub snapshot: ClockSnapshot,
    pub render_time: MusicTime,
    pub audio_triggers: Vec<AudioTrigger>,
    pub finished: bool,
}

/// Internal hook allowing `Session::tick` to pull atomic audio anchors only when
/// driven by `AudioPllClock`, while keeping `ManualClock`/`MonotonicClock` zero-overhead.
pub trait AnchorSink {
    fn sync_from_slot(&mut self, _slot: &ClockAnchorSlot) {}
    fn set_snap_threshold(&mut self, _threshold: playless_core::RealDuration) {}
}

impl AnchorSink for AudioPllClock {
    #[inline]
    fn sync_from_slot(&mut self, slot: &ClockAnchorSlot) {
        if let Some(anchor) = slot.load() {
            self.push_anchor(anchor);
        }
    }

    #[inline]
    fn set_snap_threshold(&mut self, threshold: playless_core::RealDuration) {
        AudioPllClock::set_snap_threshold(self, threshold);
    }
}

impl AnchorSink for ManualClock {}
impl AnchorSink for MonotonicClock {}
impl AnchorSink for MediaClock {}

/// Fixed real-time resume countdown used when enabled.
pub const RESUME_COUNTDOWN_MS: u32 = 3000;

/// Controls which gameplay hitsounds are emitted (ending music uses music volume instead).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum HitsoundMode {
    Off = 0,
    AutoplayOnly = 1,
    #[default]
    On = 2,
}

impl HitsoundMode {
    #[inline]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            0 => Self::Off,
            1 => Self::AutoplayOnly,
            _ => Self::On,
        }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::AutoplayOnly => "autoplay",
            Self::On => "on",
        }
    }

    #[inline]
    pub const fn allows_autoplay(self) -> bool {
        matches!(self, Self::AutoplayOnly | Self::On)
    }

    #[inline]
    pub const fn allows_manual(self) -> bool {
        matches!(self, Self::On)
    }
}

impl std::str::FromStr for HitsoundMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "mute" | "none" | "0" => Ok(Self::Off),
            "autoplay" | "autoplay-only" | "autoplay_only" | "auto" | "1" => Ok(Self::AutoplayOnly),
            "on" | "all" | "2" => Ok(Self::On),
            other => Err(format!(
                "unknown hitsound mode `{other}` (expected `off`, `autoplay`, or `on`)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
struct ReplayState {
    file: ReplayFile,
    cursor: ReplayCursor,
}

#[derive(Clone, Copy, Debug)]
struct ActivePointerRecord {
    host_time: HostTime,
    music_time: MusicTime,
    pos_px: [f32; 2],
    pos_norm: [f32; 2],
}

#[derive(Clone, Debug)]
struct ReplayRecorder {
    enabled: bool,
    events: Vec<TimestampedInput>,
    frames: Vec<ReplayFrame>,
    active_pointers: BTreeMap<(u32, u64), ActivePointerRecord>,
    viewport_px: Option<[u32; 2]>,
    playback_rate: f64,
    input_offset_ns: i64,
}

impl Default for ReplayRecorder {
    fn default() -> Self {
        Self {
            enabled: true,
            events: Vec::new(),
            frames: Vec::new(),
            active_pointers: BTreeMap::new(),
            viewport_px: None,
            playback_rate: 1.0,
            input_offset_ns: 0,
        }
    }
}

impl ReplayRecorder {
    fn clear(&mut self) {
        self.events.clear();
        self.frames.clear();
        self.active_pointers.clear();
        self.viewport_px = None;
    }

    fn record_batch(
        &mut self,
        inputs: &[TimestampedInput],
        ctx: &StepContext,
        contacts: &[playless_mode_api::RawContactSnapshot],
        input_offset_ns: i64,
    ) {
        if !self.enabled {
            return;
        }
        let viewport_px = ctx.viewport.physical_px;
        self.viewport_px.get_or_insert(viewport_px);
        if self.frames.is_empty() {
            self.playback_rate = ctx.playback_rate;
        }
        self.frames.push(ReplayFrame {
            judge_ns: ctx.judge_time.as_nanos(),
            music_ns: ctx.music_time.as_nanos(),
            playback_rate: ctx.playback_rate,
            viewport_px,
            event_end: self.events.len() + inputs.len(),
            contacts: contacts.to_vec(),
        });
        self.input_offset_ns = input_offset_ns;
        for &ev in inputs {
            self.events.push(ev);
            if let RawInputKind::Pointer {
                id,
                phase,
                pos_px,
                pos_norm,
            } = ev.kind
            {
                let key = (ev.device.0, id.0);
                match phase {
                    PointerPhase::Down | PointerPhase::Move => {
                        self.active_pointers.insert(
                            key,
                            ActivePointerRecord {
                                host_time: ev.host_time,
                                music_time: ev.music_time,
                                pos_px,
                                pos_norm,
                            },
                        );
                    }
                    PointerPhase::Up | PointerPhase::Cancel => {
                        self.active_pointers.remove(&key);
                    }
                }
            }
        }
    }

    fn cancel_active_pointers(&mut self, at_music_time: MusicTime) {
        if !self.enabled || self.active_pointers.is_empty() {
            self.active_pointers.clear();
            return;
        }
        let active = std::mem::take(&mut self.active_pointers);
        for ((device, id), rec) in active {
            self.events.push(TimestampedInput {
                device: InputDeviceId(device),
                host_time: rec.host_time,
                // Never place a synthetic pause-Cancel earlier than the pointer's last event
                // (e.g. when visual_offset is negative or input_offset is positive).
                music_time: at_music_time.max(rec.music_time),
                kind: RawInputKind::Pointer {
                    id: PointerId(id),
                    phase: PointerPhase::Cancel,
                    pos_px: rec.pos_px,
                    pos_norm: rec.pos_norm,
                },
            });
        }
        if let Some(last) = self.frames.last() {
            self.frames.push(ReplayFrame {
                judge_ns: at_music_time.as_nanos(),
                event_end: self.events.len(),
                contacts: Vec::new(),
                ..last.clone()
            });
        }
    }

    fn truncate_after(&mut self, target: MusicTime) {
        let count = self
            .frames
            .partition_point(|f| f.judge_ns <= target.as_nanos());
        self.frames.truncate(count);
        self.events
            .truncate(self.frames.last().map_or(0, |f| f.event_end));
        self.viewport_px = self.frames.first().map(|f| f.viewport_px);
        self.active_pointers.clear();
    }
}

/// Loading belongs to the host. A constructed session is ready to play.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionPhase {
    Ready,
    Playing,
    Paused,
    Countdown,
    Finished,
}

impl SessionPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Playing => "playing",
            Self::Paused => "paused",
            Self::Countdown => "countdown",
            Self::Finished => "finished",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionAction {
    Pause,
    Resume,
    Retry,
    Exit,
}

/// GPU-agnostic session orchestrator tying together Clock, Audio commands, Input
/// calibration, Replay playback, and a single-threaded `GameMode`.
pub struct Session<M: GameMode, C: ClockProvider> {
    mode: M,
    clock: C,
    calibration: CalibrationConfig,
    input_pipeline: InputPipeline,
    audio_tx: Option<Producer<AudioCommand>>,
    anchor_slot: Option<Arc<ClockAnchorSlot>>,
    frame_packet: FramePacket,
    frame_viewport: Option<ViewportMetrics>,
    generation: u64,
    replay: Option<ReplayState>,
    recorder: ReplayRecorder,
    rate: f64,
    phase: SessionPhase,
    result: Option<RunSummary>,
    countdown_deadline: Option<HostTime>,
    countdown_ms: u32,
    resume_countdown_ms: u32,
    resume_countdown: bool,
    stop_on_finish: bool,
    practice: bool,
    last_render_time: MusicTime,
    last_judge_time: MusicTime,
    hitsound_mode: HitsoundMode,
    hitsound_volume: f32,
    music_volume: f32,
    autoplay_schedule_cursor: Option<MusicTime>,
    autoplay_trigger_buf: Vec<AudioTrigger>,
}

impl<M: GameMode, C: ClockProvider> Session<M, C> {
    pub fn new(mut mode: M, mut clock: C, calibration: CalibrationConfig) -> Self {
        clock.set_playing(false);
        if mode.supports_autoplay_lookahead() {
            mode.set_external_autoplay_hitsounds(true);
        }
        Self {
            mode,
            clock,
            calibration,
            input_pipeline: InputPipeline,
            audio_tx: None,
            anchor_slot: None,
            frame_packet: FramePacket::default(),
            frame_viewport: None,
            generation: 1,
            replay: None,
            recorder: ReplayRecorder {
                enabled: true,
                input_offset_ns: calibration.input_offset.as_nanos(),
                ..ReplayRecorder::default()
            },
            rate: 1.0,
            phase: SessionPhase::Ready,
            result: None,
            countdown_deadline: None,
            countdown_ms: 0,
            resume_countdown_ms: RESUME_COUNTDOWN_MS,
            resume_countdown: true,
            stop_on_finish: true,
            practice: false,
            last_render_time: calibration.render_time(MusicTime::ZERO),
            last_judge_time: calibration.judge_time(MusicTime::ZERO),
            hitsound_mode: HitsoundMode::default(),
            hitsound_volume: 1.0,
            music_volume: 1.0,
            autoplay_schedule_cursor: None,
            autoplay_trigger_buf: Vec::new(),
        }
    }

    pub fn attach_audio(
        &mut self,
        audio_tx: Producer<AudioCommand>,
        anchor_slot: Arc<ClockAnchorSlot>,
    ) {
        self.audio_tx = Some(audio_tx);
        self.anchor_slot = Some(anchor_slot);
        self.autoplay_schedule_cursor = None;
        self.send_audio(AudioCommand::SetMusicVolume(self.music_volume));
        self.send_audio(AudioCommand::SetHitsoundVolume(self.hitsound_volume));
    }

    #[inline]
    pub fn hitsound_mode(&self) -> HitsoundMode {
        self.hitsound_mode
    }

    pub fn set_hitsound_mode(&mut self, mode: HitsoundMode) {
        if self.hitsound_mode == mode {
            return;
        }
        let had_autoplay = self.hitsound_mode.allows_autoplay();
        self.hitsound_mode = mode;
        if had_autoplay && !mode.allows_autoplay() {
            self.autoplay_schedule_cursor = None;
            self.send_audio(AudioCommand::ClearScheduledHitsounds);
        }
    }

    #[inline]
    pub fn hitsound_volume(&self) -> f32 {
        self.hitsound_volume
    }

    pub fn set_hitsound_volume(&mut self, volume: f32) {
        if !volume.is_finite() {
            return;
        }
        let clamped = volume.clamp(0.0, 2.0);
        if (self.hitsound_volume - clamped).abs() <= 1e-5 {
            return;
        }
        self.hitsound_volume = clamped;
        self.send_audio(AudioCommand::SetHitsoundVolume(clamped));
    }

    #[inline]
    pub fn music_volume(&self) -> f32 {
        self.music_volume
    }

    pub fn set_music_volume(&mut self, volume: f32) {
        if !volume.is_finite() {
            return;
        }
        let clamped = volume.clamp(0.0, 2.0);
        if (self.music_volume - clamped).abs() <= 1e-5 {
            return;
        }
        self.music_volume = clamped;
        self.send_audio(AudioCommand::SetMusicVolume(clamped));
    }

    /// Queries deterministic autoplay hitsounds within `(from_chart_time, to_chart_time]`
    /// (for hosts driving their own lookahead scheduler, such as WebAudio).
    pub fn collect_autoplay_hitsounds(
        &self,
        from_chart_time: MusicTime,
        to_chart_time: MusicTime,
        out: &mut Vec<AudioTrigger>,
    ) {
        if self.hitsound_mode.allows_autoplay() && self.mode.supports_autoplay_lookahead() {
            self.mode
                .collect_autoplay_hitsounds(from_chart_time, to_chart_time, out);
        }
    }

    #[inline]
    pub fn mode(&self) -> &M {
        &self.mode
    }

    #[inline]
    pub fn mode_mut(&mut self) -> &mut M {
        self.frame_viewport = None;
        &mut self.mode
    }

    #[inline]
    pub fn clock(&self) -> &C {
        &self.clock
    }

    #[inline]
    pub fn calibration(&self) -> CalibrationConfig {
        self.calibration
    }

    #[inline]
    pub fn clock_mut(&mut self) -> &mut C {
        &mut self.clock
    }

    #[inline]
    pub fn rate(&self) -> f64 {
        self.rate
    }

    #[inline]
    pub fn is_playing(&self) -> bool {
        self.phase == SessionPhase::Playing
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.phase == SessionPhase::Finished
    }

    pub fn phase(&self) -> SessionPhase {
        self.phase
    }
    pub fn result(&self) -> Option<&RunSummary> {
        self.result.as_ref()
    }
    pub fn countdown_ms(&self) -> u32 {
        self.countdown_ms
    }
    pub fn resume_countdown_ms(&self) -> u32 {
        self.resume_countdown_ms
    }
    pub fn set_resume_countdown_ms(&mut self, ms: u32) {
        self.resume_countdown_ms = ms;
        if ms == 0 && self.phase == SessionPhase::Countdown {
            self.play();
        }
    }
    pub fn set_clock_snap_threshold(&mut self, threshold: playless_core::RealDuration)
    where
        C: AnchorSink,
    {
        self.clock.set_snap_threshold(threshold);
    }
    pub fn set_resume_countdown(&mut self, enabled: bool) {
        self.resume_countdown = enabled;
        if !enabled && self.phase == SessionPhase::Countdown {
            self.play();
        }
    }

    /// Offline steppers may need to sample beyond the final note.
    pub fn set_stop_on_finish(&mut self, stop: bool) {
        self.stop_on_finish = stop;
    }

    fn transition(&mut self, phase: SessionPhase) {
        self.phase = phase;
        self.countdown_deadline = None;
        self.countdown_ms = 0;
        if phase != SessionPhase::Finished {
            self.result = None;
        }
    }

    #[inline]
    pub fn render_time(&self) -> MusicTime {
        self.last_render_time
    }

    /// Judgement-domain chart time (input clock) at the last tick.
    #[inline]
    pub fn judge_time(&self) -> MusicTime {
        self.last_judge_time
    }

    #[inline]
    pub fn set_practice(&mut self, practice: bool) {
        self.practice = practice;
    }

    pub fn is_practice(&self) -> bool {
        self.practice
    }
    pub fn can_seek(&self) -> bool {
        self.practice || self.is_replay_active() || self.mode.can_seek()
    }

    /// Unclamped position in the host media, before applying chart and latency calibration.
    pub fn raw_media_time(&self) -> MusicTime {
        MusicTime(self.last_render_time.0 - self.calibration.render_time(MusicTime::ZERO).0)
    }

    /// Position in the host media, before applying chart and latency calibration.
    pub fn media_time(&self) -> MusicTime {
        MusicTime(self.raw_media_time().0.max(0))
    }
    pub fn media_duration(&self, chart_sec: f64) -> f64 {
        (chart_sec - self.calibration.render_time(MusicTime::ZERO).as_secs_f64()).max(0.)
    }
    pub fn preview_frame(
        &self,
        media: MusicTime,
        viewport: ViewportMetrics,
        packet: &mut FramePacket,
    ) {
        let music_time = self.calibration.render_time(media);
        let beat = self.mode.timeline().beat_at(music_time, Continuity::Right);
        packet.reset(
            viewport.physical_px.map(|n| n as f32),
            music_time.as_secs_f64() as f32,
            beat.as_f64() as f32,
        );
        self.mode.preview_frame(
            &EvalContext {
                music_time,
                viewport,
            },
            packet,
        );
        packet.sort_layers();
    }
    pub fn scrub_paused(&mut self, target: MusicTime, vp: ViewportMetrics) {
        if self.phase == SessionPhase::Paused && self.can_seek() {
            self.seek_with_viewport(target, vp);
            self.transition(SessionPhase::Paused);
            self.refresh_frame(vp);
        }
    }

    pub fn is_replay_active(&self) -> bool {
        self.replay.is_some()
    }

    #[inline]
    pub fn set_recording_enabled(&mut self, enabled: bool) {
        self.recorder.enabled = enabled;
        if !enabled {
            self.recorder.clear();
        }
    }

    #[inline]
    pub fn is_recording_enabled(&self) -> bool {
        self.recorder.enabled
    }

    #[inline]
    pub fn recorded_event_count(&self) -> usize {
        self.recorder.events.len()
    }

    #[inline]
    pub fn recorded_events(&self) -> &[TimestampedInput] {
        &self.recorder.events
    }

    #[inline]
    pub fn recorded_viewport_px(&self) -> Option<[u32; 2]> {
        self.recorder.viewport_px
    }

    /// Packages the current attempt's recorded inputs into a deterministic `ReplayFile`.
    /// Every event preserves its exact calibrated nanosecond `music_time` and hardware `host_time`.
    pub fn build_replay(
        &self,
        chart_hash: [u8; 32],
        dpi: Option<f32>,
        challenge_mode: bool,
        flip_mask: u8,
        aspect_mode: u32,
    ) -> ReplayFile {
        let info = self.mode.info();
        let events = self.recorder.events.clone();
        let outcome_hash = if self.is_finished() {
            self.mode.snapshot().map(|bytes| compute_chart_hash(&bytes))
        } else {
            None
        };
        ReplayFile {
            header: ReplayHeader {
                mode_id: info.id.to_string(),
                mode_semver: info.version.to_string(),
                chart_hash: self.mode.replay_content_hash().unwrap_or(chart_hash),
                playback_rate: self.recorder.playback_rate,
                rng_seed: 0,
                calibration_input_offset_ns: self.recorder.input_offset_ns,
                dpi,
                viewport_px: self.recorder.viewport_px,
                challenge_mode,
                flip_mask,
                aspect_mode,
            },
            events,
            outcome_hash,
            metadata: ReplayMetadata {
                format_id: self.mode.replay_format().to_owned(),
                rule_revision: self.mode.rule_revision().to_owned(),
                frames: self.recorder.frames.clone(),
                final_chart_score: self.result.as_ref().and_then(|s| s.chart_score),
            },
        }
    }

    #[inline]
    pub fn set_calibration(&mut self, calibration: CalibrationConfig) {
        if self.calibration.chart_offset != calibration.chart_offset {
            self.autoplay_schedule_cursor = None;
            self.send_audio(AudioCommand::ClearScheduledHitsounds);
        }
        self.calibration = calibration;
    }

    #[inline]
    pub fn frame_packet(&self) -> &FramePacket {
        &self.frame_packet
    }

    pub fn play(&mut self) {
        if self.is_playing() {
            return;
        }
        if self.is_finished() {
            self.reset_attempt_at(self.mode.start_time());
        } else if self.phase == SessionPhase::Ready
            && self.mode.start_time() < MusicTime::ZERO
            && self.raw_media_time() == MusicTime::ZERO
        {
            self.seek_transport(self.mode.start_time());
            self.mode.restart(self.last_render_time);
        }
        self.transition(SessionPhase::Playing);
        self.clock.set_playing(true);
        self.send_audio(AudioCommand::Play);
    }

    pub fn pause(&mut self) {
        if self.phase == SessionPhase::Playing && !self.mode.can_pause() {
            return;
        }
        self.suspend();
    }

    /// Freeze playback on focus loss or an OS interruption, even during
    /// sections where the mode disables the player's pause button.
    pub fn suspend(&mut self) {
        if !matches!(self.phase, SessionPhase::Playing | SessionPhase::Countdown) {
            return;
        }
        self.clock.set_playing(false);
        self.transition(SessionPhase::Paused);
        self.autoplay_schedule_cursor = None;
        self.send_audio(AudioCommand::Pause);
        self.send_audio(AudioCommand::ClearScheduledHitsounds);
        // A replay has no physical fingers to lift on pause. Its next sample
        // may be a Move on a contact that began before pausing.
        if self.replay.is_none() {
            self.recorder.cancel_active_pointers(self.last_judge_time);
            self.mode.on_pause();
        }
        self.frame_viewport = None;
    }

    fn reset_attempt(&mut self) {
        self.reset_attempt_at(MusicTime::ZERO);
    }

    fn reset_attempt_at(&mut self, target: MusicTime) {
        self.clock.set_playing(false);
        self.send_audio(AudioCommand::Pause);
        self.transition(SessionPhase::Ready);
        self.seek_transport(target);
        if let Some(replay) = &mut self.replay {
            replay.cursor = ReplayCursor::default();
        }
        self.recorder.clear();
        self.recorder.playback_rate = self.rate;
        self.recorder.input_offset_ns = self.calibration.input_offset.as_nanos();
        self.mode.restart(self.last_render_time);
    }

    /// Dispatch a user action. Resume uses wall time, independent of media rate.
    pub fn dispatch(&mut self, action: SessionAction, now: HostTime) {
        match action {
            SessionAction::Pause => self.pause(),
            SessionAction::Resume
                if self.phase == SessionPhase::Paused
                    && self.resume_countdown
                    && self.resume_countdown_ms > 0 =>
            {
                let duration_ms = self.resume_countdown_ms;
                self.transition(SessionPhase::Countdown);
                self.countdown_ms = duration_ms;
                self.countdown_deadline =
                    Some(now + playless_core::RealDuration::from_millis(duration_ms as i64));
            }
            SessionAction::Resume if self.phase != SessionPhase::Countdown => self.play(),
            SessionAction::Resume => (),
            SessionAction::Retry => {
                self.reset_attempt_at(self.mode.start_time());
                self.play();
            }
            SessionAction::Exit => self.reset_attempt(),
        }
    }

    pub fn toggle_action(&self) -> SessionAction {
        match self.phase {
            SessionPhase::Playing | SessionPhase::Countdown => SessionAction::Pause,
            SessionPhase::Finished => SessionAction::Retry,
            _ => SessionAction::Resume,
        }
    }

    pub fn seek(&mut self, target: MusicTime) {
        self.seek_internal(target, None);
    }

    /// Seeks and, when a replay is loaded, deterministically rebuilds the mode state at the
    /// target time using the replay events and the supplied viewport for judgment geometry.
    pub fn seek_with_viewport(&mut self, target: MusicTime, viewport: ViewportMetrics) {
        self.seek_internal(target, Some(viewport));
    }

    fn seek_transport(&mut self, target: MusicTime) {
        self.frame_viewport = None;
        self.clock.seek(target);
        self.generation += 1;
        self.send_audio(AudioCommand::Seek {
            target,
            generation: self.generation,
        });
        self.send_audio(AudioCommand::ClearScheduledHitsounds);
        self.autoplay_schedule_cursor = None;
        self.last_render_time = self.calibration.render_time_at_rate(target, self.rate);
        self.last_judge_time = self.calibration.judge_time_at_rate(target, self.rate);
    }

    fn seek_internal(&mut self, target: MusicTime, viewport: Option<ViewportMetrics>) {
        self.seek_transport(target);
        let chart_target = self.last_render_time;
        // Recorded and replayed inputs live in the judgement domain.
        let judge_target = self.last_judge_time;
        self.mode.on_seek_at(chart_target, judge_target);
        if !self.is_playing() {
            self.transition(SessionPhase::Ready);
        }
        if let Some(mut replay) = self.replay.take() {
            let [w, h] = replay.file.header.viewport_px.unwrap_or([1920, 1080]);
            let viewport = viewport.unwrap_or_else(|| ViewportMetrics::from_physical(w, h));
            replay.cursor = ReplayCursor::default();
            self.mode
                .restart(self.mode.start_time().min(MusicTime::ZERO));
            let _ = replay.cursor.advance(
                &mut self.mode,
                &replay.file,
                &StepContext {
                    music_time: chart_target,
                    judge_time: judge_target,
                    playback_rate: self.rate,
                    viewport,
                },
            );
            self.replay = Some(replay);
        } else {
            self.recorder.truncate_after(judge_target);
        }
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.rate = rate;
        self.clock.set_rate(rate);
        self.send_audio(AudioCommand::SetRate(rate));
    }

    /// Loads a replay whose events are played back instead of live raw inputs.
    pub fn load_replay(&mut self, replay: ReplayFile) -> Result<(), ReplayError> {
        let hash = self
            .mode
            .replay_content_hash()
            .unwrap_or(replay.header.chart_hash);
        replay.validate_for(&self.mode, hash)?;
        let rate = replay.header.playback_rate;
        self.recorder.clear();
        self.replay = Some(ReplayState {
            file: replay,
            cursor: ReplayCursor::default(),
        });
        self.set_rate(rate);
        if self.is_finished() {
            self.transition(SessionPhase::Ready);
        }
        Ok(())
    }

    pub fn clear_replay(&mut self) {
        self.replay = None;
    }

    /// Replaces the mode while resetting transport state (used when loading a new chart).
    pub fn replace_mode(&mut self, mut mode: M) {
        if mode.supports_autoplay_lookahead() {
            mode.set_external_autoplay_hitsounds(true);
        }
        self.mode = mode;
        self.replay = None;
        self.autoplay_schedule_cursor = None;
        self.reset_attempt();
    }

    pub fn tick(
        &mut self,
        now: HostTime,
        raw_inputs: &[RawInputEvent],
        viewport: ViewportMetrics,
    ) -> FrameTickOutput
    where
        C: AnchorSink,
    {
        if let Some(slot) = &self.anchor_slot {
            self.clock.sync_from_slot(slot);
        }

        let mut snap = self.clock.sample(now);
        let resuming = self.countdown_deadline.is_some_and(|end| now >= end);
        if resuming {
            self.play();
            snap = self.clock.sample(now);
        } else if let Some(end) = self.countdown_deadline {
            self.countdown_ms = ((end.0 - now.0 + 999_999) / 1_000_000).max(1) as u32;
        }

        // Two clocks: `sim_time` is what is drawn (render clock); `judge_time` is the
        // input-domain clock that manual judgement advances on. Every mapped input is
        // `<= judge_time`, so judgement can never see an event older than its own clock.
        let (sim_time, judge_time) = if self.is_playing() {
            (
                self.calibration
                    .render_time_at_rate(snap.audio_time, snap.playback_rate),
                self.calibration
                    .judge_time_at_rate(snap.audio_time, snap.playback_rate),
            )
        } else {
            (self.last_render_time, self.last_judge_time)
        };
        self.last_render_time = sim_time;
        self.last_judge_time = judge_time;
        let raw_inputs = if resuming { &[][..] } else { raw_inputs };
        let step_out = if self.is_playing() {
            let step_ctx = StepContext {
                music_time: sim_time,
                judge_time,
                playback_rate: snap.playback_rate,
                viewport,
            };
            let mut out = if let Some(replay) = self.replay.as_mut() {
                replay
                    .cursor
                    .advance(&mut self.mode, &replay.file, &step_ctx)
            } else {
                let inputs = self.input_pipeline.map_events_at_rate(
                    raw_inputs,
                    &self.clock,
                    &self.calibration,
                    snap.playback_rate,
                );
                if !self.mode.is_autoplay() {
                    self.recorder.record_batch(
                        &inputs,
                        &step_ctx,
                        self.mode.pending_contacts(),
                        self.calibration.input_offset.as_nanos(),
                    );
                }
                self.mode.step(&step_ctx, &inputs)
            };
            if out.finished && self.stop_on_finish {
                self.result = self.mode.summary();
                self.transition(SessionPhase::Finished);
                self.clock.set_playing(false);
                snap.is_playing = false;
                self.mode.on_pause();
                self.autoplay_schedule_cursor = None;
                self.send_audio(AudioCommand::Pause);
                self.send_audio(AudioCommand::ClearScheduledHitsounds);
                out.audio_triggers.clear();
                if let Some(id) = self.result.as_ref().and_then(|r| r.ending_clip) {
                    out.audio_triggers.push(AudioTrigger::PlayHitsound {
                        id,
                        gain: 0.8,
                        at_music_time: None,
                    });
                }
            }
            // Schedule deterministic autoplay hitsounds directly on `raw_audio_time` so they
            // are mixed into the exact same PCM frames as BGM — completely immune to Bluetooth
            // or OS-reported `audio_latency` and `display_latency`.
            if self.is_playing()
                && self.audio_tx.is_some()
                && self.mode.supports_autoplay_lookahead()
            {
                if self.mode.is_autoplay() && self.hitsound_mode.allows_autoplay() {
                    let rate = snap.playback_rate.max(0.05);
                    let raw_audio = snap.audio_time;
                    let lookahead = playless_core::RealDuration::from_millis(120).scale_f64(rate);
                    let horizon_audio = MusicTime(raw_audio.0 + lookahead.0);
                    let start_audio = match self.autoplay_schedule_cursor {
                        Some(prev) if horizon_audio >= prev => prev,
                        Some(_) => {
                            self.send_audio(AudioCommand::ClearScheduledHitsounds);
                            MusicTime(raw_audio.0.saturating_sub(1))
                        }
                        None => MusicTime(raw_audio.0.saturating_sub(1)),
                    };
                    let min_audio = MusicTime(
                        raw_audio.0
                            - playless_core::RealDuration::from_millis(100)
                                .scale_f64(rate)
                                .0,
                    );
                    let clamped_start = if start_audio < min_audio {
                        min_audio
                    } else {
                        start_audio
                    };
                    let chart_offset = self.calibration.chart_offset.0;
                    let from_chart = MusicTime(clamped_start.0 + chart_offset);
                    let to_chart = MusicTime(horizon_audio.0 + chart_offset);
                    let mut planned = std::mem::take(&mut self.autoplay_trigger_buf);
                    planned.clear();
                    self.mode
                        .collect_autoplay_hitsounds(from_chart, to_chart, &mut planned);
                    for trigger in &planned {
                        if let AudioTrigger::PlayHitsound {
                            id,
                            gain,
                            at_music_time: Some(chart_t),
                        } = *trigger
                        {
                            let audio_t = MusicTime(chart_t.0 - chart_offset);
                            self.send_audio(AudioCommand::ScheduleHitsound {
                                id,
                                music_time: audio_t,
                                gain,
                            });
                        }
                    }
                    self.autoplay_trigger_buf = planned;
                    self.autoplay_schedule_cursor = Some(horizon_audio);
                } else if self.autoplay_schedule_cursor.take().is_some() {
                    self.send_audio(AudioCommand::ClearScheduledHitsounds);
                }
            }
            for trigger in &out.audio_triggers {
                match *trigger {
                    AudioTrigger::PlayHitsound {
                        id,
                        gain,
                        at_music_time: None,
                    } => {
                        if let Some(result) =
                            self.result.as_ref().filter(|r| r.ending_clip == Some(id))
                        {
                            self.send_audio(AudioCommand::LoopMusic {
                                id,
                                gain,
                                period_sec: result.ending_loop_sec,
                            });
                        } else if self.hitsound_mode.allows_manual() {
                            self.send_audio(AudioCommand::TriggerHitsound { id, gain })
                        }
                    }
                    AudioTrigger::PlayHitsound {
                        id,
                        gain,
                        at_music_time: Some(chart_t),
                    } => {
                        if self.hitsound_mode.allows_autoplay() {
                            let audio_t = MusicTime(chart_t.0 - self.calibration.chart_offset.0);
                            self.send_audio(AudioCommand::ScheduleHitsound {
                                id,
                                music_time: audio_t,
                                gain,
                            });
                        }
                    }
                }
            }
            out
        } else {
            playless_mode_api::StepOutput::default()
        };

        // Frozen charts can keep their draw list while the countdown animates.
        // Always rebuild the tick that captured a final result.
        if self.is_playing() || step_out.finished || self.frame_viewport != Some(viewport) {
            self.build_frame_at(sim_time, viewport);
        }

        FrameTickOutput {
            snapshot: snap,
            render_time: sim_time,
            audio_triggers: step_out.audio_triggers,
            finished: step_out.finished,
        }
    }

    /// Rebuilds the frame packet from the current mode state at an arbitrary `time`
    /// without stepping or timeline evaluation.
    pub fn build_frame_at(&mut self, time: MusicTime, viewport: ViewportMetrics) -> &FramePacket {
        self.last_render_time = time;
        let eval_ctx = EvalContext {
            music_time: time,
            viewport,
        };
        let beat: Beat = self.mode.timeline().beat_at(time, Continuity::Right);
        self.frame_packet.reset(
            [
                viewport.physical_px[0] as f32,
                viewport.physical_px[1] as f32,
            ],
            time.as_secs_f64() as f32,
            beat.as_f64() as f32,
        );
        self.mode.build_frame(&eval_ctx, &mut self.frame_packet);
        self.frame_packet.sort_layers();
        self.frame_viewport = Some(viewport);
        &self.frame_packet
    }

    /// Rebuilds the frame packet for the current mode state at its last render time
    /// without calling `evaluate_at` (used for pure UI/state re-renders while paused).
    pub fn refresh_frame(&mut self, viewport: ViewportMetrics) -> &FramePacket {
        let time = self.last_render_time;
        self.build_frame_at(time, viewport)
    }

    /// Evaluates mode state and builds a frame at `time` without advancing playback transport.
    pub fn evaluate_offline(&mut self, time: MusicTime, viewport: ViewportMetrics) -> &FramePacket {
        self.last_render_time = time;
        self.last_judge_time =
            MusicTime(time.0 - self.calibration.render_lead_at_rate(self.rate).0);
        let eval_ctx = EvalContext {
            music_time: time,
            viewport,
        };
        self.mode.evaluate_at(&eval_ctx);
        self.build_frame_at(time, viewport)
    }

    /// Updates cached offline render/judge timestamps without triggering an extra frame build.
    pub fn set_offline_time(&mut self, time: MusicTime) {
        self.last_render_time = time;
        self.last_judge_time =
            MusicTime(time.0 - self.calibration.render_lead_at_rate(self.rate).0);
    }

    fn send_audio(&mut self, cmd: AudioCommand) {
        if let Some(tx) = &mut self.audio_tx {
            let _ = tx.push(cmd);
        }
    }
}

#[cfg(test)]
mod tests {
    use playless_core::{MeterMap, MusicalTimeline, RealDuration, TempoMap};
    use playless_draw::QuadDraw;
    use playless_input::{InputDeviceId, KeyCode, RawInputKind};
    use playless_mode_api::ModeInfo;

    use super::*;

    struct TestMode {
        timeline: MusicalTimeline,
        last_seen_input: Option<MusicTime>,
        pause_allowed: bool,
        pause_calls: u32,
        last_seek: Option<MusicTime>,
        judge_violations: u32,
        lead_mismatches: u32,
        expected_lead: Option<i64>,
    }

    impl GameMode for TestMode {
        fn info(&self) -> ModeInfo {
            ModeInfo {
                id: "test",
                name: "Test",
                version: "0.1.0",
            }
        }

        fn timeline(&self) -> &MusicalTimeline {
            &self.timeline
        }

        fn step(
            &mut self,
            ctx: &StepContext,
            inputs: &[playless_input::TimestampedInput],
        ) -> playless_mode_api::StepOutput {
            let mut triggers = Vec::new();
            if let Some(lead) = self.expected_lead
                && ctx.music_time.0 - ctx.judge_time.0 != lead
            {
                self.lead_mismatches += 1;
            }
            for ev in inputs {
                if ev.music_time > ctx.judge_time {
                    self.judge_violations += 1;
                }
                self.last_seen_input = Some(ev.music_time);
                triggers.push(AudioTrigger::PlayHitsound {
                    id: 0,
                    gain: 1.0,
                    at_music_time: None,
                });
            }
            playless_mode_api::StepOutput {
                audio_triggers: triggers,
                finished: false,
            }
        }

        fn evaluate_at(&mut self, _ctx: &EvalContext) {}

        fn on_pause(&mut self) {
            self.pause_calls += 1;
        }

        fn can_pause(&self) -> bool {
            self.pause_allowed
        }

        fn on_seek(&mut self, target: MusicTime) {
            self.last_seek = Some(target);
        }

        fn build_frame(&self, _ctx: &EvalContext, out: &mut FramePacket) {
            out.push_quad(
                1,
                10,
                QuadDraw::solid([100.0, 100.0], [20.0, 20.0], 0.0, [1.0; 4]),
            );
            out.push_quad(
                0,
                0,
                QuadDraw::solid([50.0, 50.0], [10.0, 10.0], 0.0, [0.5; 4]),
            );
        }
    }

    #[test]
    fn session_orchestrates_input_audio_and_sorted_frame_packet() {
        let mode = test_mode();
        let (tx, mut rx) = rtrb::RingBuffer::new(16);
        let slot = Arc::new(ClockAnchorSlot::new());
        let mut session = Session::new(
            mode,
            AudioPllClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        session.attach_audio(tx, slot);
        session.play();

        let _ = session.tick(
            HostTime::from_millis(0),
            &[],
            ViewportMetrics::from_physical(640, 360),
        );
        let out = session.tick(
            HostTime::from_millis(16),
            &[RawInputEvent {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(12),
                kind: RawInputKind::Key {
                    code: KeyCode::KeyD,
                    pressed: true,
                },
            }],
            ViewportMetrics::from_physical(640, 360),
        );

        assert_eq!(
            session.mode().last_seen_input,
            Some(MusicTime::from_millis(12))
        );
        assert_eq!(out.audio_triggers.len(), 1);
        assert_eq!(session.frame_packet().layers.len(), 2);
        assert_eq!(session.frame_packet().layers[0].sort_key, 0);
        assert_eq!(session.frame_packet().layers[1].sort_key, 10);

        // AudioCommand::SetMusicVolume, SetHitsoundVolume, Play and TriggerHitsound must be queued.
        assert_eq!(rx.pop(), Ok(AudioCommand::SetMusicVolume(1.0)));
        assert_eq!(rx.pop(), Ok(AudioCommand::SetHitsoundVolume(1.0)));
        assert_eq!(rx.pop(), Ok(AudioCommand::Play));
        assert_eq!(
            rx.pop(),
            Ok(AudioCommand::TriggerHitsound { id: 0, gain: 1.0 })
        );
    }

    #[test]
    fn paused_session_ignores_inputs_and_calls_on_pause() {
        let mode = test_mode();
        let mut session = Session::new(
            mode,
            MonotonicClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        session.play();
        let _ = session.tick(
            HostTime::from_millis(0),
            &[],
            ViewportMetrics::from_physical(640, 360),
        );
        session.pause();
        assert_eq!(session.mode().pause_calls, 1);

        let out = session.tick(
            HostTime::from_millis(50),
            &[RawInputEvent {
                device: InputDeviceId(0),
                host_time: HostTime::from_millis(45),
                kind: RawInputKind::Key {
                    code: KeyCode::KeyD,
                    pressed: true,
                },
            }],
            ViewportMetrics::from_physical(640, 360),
        );
        assert!(out.audio_triggers.is_empty());
        assert_eq!(session.mode().last_seen_input, None);
    }

    #[test]
    fn seek_notifies_mode_and_clears_scheduled_audio() {
        let mode = test_mode();
        let (tx, mut rx) = rtrb::RingBuffer::new(16);
        let slot = Arc::new(ClockAnchorSlot::new());
        let cal = CalibrationConfig {
            chart_offset: playless_core::RealDuration::from_millis(-100),
            ..Default::default()
        };
        let mut session = Session::new(mode, ManualClock::new(MusicTime::ZERO), cal);
        session.attach_audio(tx, slot);
        assert_eq!(rx.pop(), Ok(AudioCommand::SetMusicVolume(1.0)));
        assert_eq!(rx.pop(), Ok(AudioCommand::SetHitsoundVolume(1.0)));

        session.seek(MusicTime::from_millis(1000));
        assert_eq!(session.mode().last_seek, Some(MusicTime::from_millis(900)));
        assert_eq!(
            rx.pop(),
            Ok(AudioCommand::Seek {
                target: MusicTime::from_millis(1000),
                generation: 2
            })
        );
        assert_eq!(rx.pop(), Ok(AudioCommand::ClearScheduledHitsounds));
    }

    fn replay_file_with_events(events: Vec<TimestampedInput>) -> ReplayFile {
        ReplayFile::from_inputs(
            playless_gameplay::ReplayHeader {
                mode_id: "test".to_string(),
                mode_semver: "0.1.0".to_string(),
                chart_hash: [0u8; 32],
                playback_rate: 1.0,
                rng_seed: 1,
                calibration_input_offset_ns: 0,
                dpi: None,
                viewport_px: None,
                challenge_mode: false,
                flip_mask: 0,
                aspect_mode: 0,
            },
            events,
            [1920, 1080],
        )
    }

    fn test_mode() -> TestMode {
        TestMode {
            timeline: MusicalTimeline::new(
                TempoMap::constant(120.0).unwrap(),
                MeterMap::default(),
                vec![],
            ),
            last_seen_input: None,
            pause_allowed: true,
            pause_calls: 0,
            last_seek: None,
            judge_violations: 0,
            lead_mismatches: 0,
            expected_lead: None,
        }
    }

    #[test]
    fn inputs_never_exceed_the_judgement_clock_for_any_offset_combination() {
        let vp = ViewportMetrics::from_physical(640, 360);
        for visual_ms in [-60, 0, 60] {
            for input_ms in [-40, 0, 40] {
                for display_ms in [0, 16] {
                    let cal = CalibrationConfig {
                        chart_offset: RealDuration::from_millis(7),
                        audio_latency: RealDuration::from_millis(30),
                        display_latency: RealDuration::from_millis(display_ms),
                        visual_offset: RealDuration::from_millis(visual_ms),
                        input_offset: RealDuration::from_millis(input_ms),
                    };
                    let mut mode = test_mode();
                    mode.expected_lead = Some(cal.render_lead_at_rate(1.0).0);
                    let mut clock = MonotonicClock::new(MusicTime::ZERO);
                    clock.set_playing(true);
                    let mut session = Session::new(mode, clock, cal);
                    session.play();
                    let mut host_ms = 0i64;
                    session.tick(HostTime::from_millis(host_ms), &[], vp);
                    for frame in 0..90 {
                        let prev = host_ms;
                        host_ms += 8 + (frame % 3);
                        // One touch landing strictly inside every frame interval.
                        let ev_ms = prev + 1 + (frame % 5);
                        let raw = RawInputEvent {
                            device: InputDeviceId(1),
                            host_time: HostTime::from_millis(ev_ms.min(host_ms)),
                            kind: RawInputKind::Key {
                                code: KeyCode::KeyF,
                                pressed: frame % 2 == 0,
                            },
                        };
                        session.tick(HostTime::from_millis(host_ms), &[raw], vp);
                    }
                    let mode = session.mode();
                    assert_eq!(
                        mode.judge_violations, 0,
                        "visual={visual_ms} input={input_ms} display={display_ms}"
                    );
                    assert_eq!(mode.lead_mismatches, 0);
                }
            }
        }
    }

    #[test]
    fn suspension_overrides_pause_lock_and_cancels_countdown() {
        let mut mode = test_mode();
        mode.pause_allowed = false;
        let mut session = Session::new(
            mode,
            ManualClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        session.play();
        session.pause();
        assert!(session.is_playing());
        session.suspend();
        assert_eq!(session.phase(), SessionPhase::Paused);
        assert_eq!(session.mode().pause_calls, 1);
        session.dispatch(SessionAction::Resume, HostTime::ZERO);
        assert_eq!(session.phase(), SessionPhase::Countdown);
        session.suspend();
        assert_eq!(session.countdown_ms(), 0);
        session.tick(
            HostTime::from_millis(4000),
            &[],
            ViewportMetrics::from_physical(640, 360),
        );
        assert_eq!(session.phase(), SessionPhase::Paused);
    }

    #[test]
    fn pausing_replay_preserves_active_contacts() {
        let mut session = Session::new(
            test_mode(),
            ManualClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        session
            .load_replay(replay_file_with_events(vec![]))
            .unwrap();
        session.play();
        session.pause();
        assert_eq!(session.phase(), SessionPhase::Paused);
        assert_eq!(session.mode().pause_calls, 0);
        session.clear_replay();
        session.play();
        session.pause();
        assert_eq!(session.mode().pause_calls, 1);
    }

    #[test]
    fn replay_playback_and_seek_use_shared_session_path() {
        let mut session = Session::new(
            test_mode(),
            ManualClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        session.play();
        let event = TimestampedInput {
            device: InputDeviceId(0),
            host_time: HostTime::from_millis(100),
            music_time: MusicTime::from_millis(100),
            kind: RawInputKind::Key {
                code: KeyCode::KeyD,
                pressed: true,
            },
        };
        session
            .load_replay(replay_file_with_events(vec![event]))
            .unwrap();
        let vp = ViewportMetrics::from_physical(640, 360);

        // Seeking to the beginning rebuilds replay state and rewinds the cursor.
        session.seek_with_viewport(MusicTime::ZERO, vp);
        session.clock_mut().set_time(MusicTime::from_millis(50));
        session.tick(HostTime::ZERO, &[], vp);
        assert_eq!(session.mode().last_seen_input, None);

        session.clock_mut().set_time(MusicTime::from_millis(150));
        let out = session.tick(HostTime::ZERO, &[], vp);
        assert_eq!(
            session.mode().last_seen_input,
            Some(MusicTime::from_millis(100))
        );
        assert_eq!(out.audio_triggers.len(), 1);

        // Seeking back rewinds via on_seek(0) and re-applies the event on replay.
        session.seek_with_viewport(MusicTime::ZERO, vp);
        assert_eq!(session.mode().last_seek, Some(MusicTime::ZERO));
        session.clock_mut().set_time(MusicTime::from_millis(150));
        session.tick(HostTime::ZERO, &[], vp);
        assert_eq!(
            session.mode().last_seen_input,
            Some(MusicTime::from_millis(100))
        );
    }

    #[test]
    fn media_clock_sync_applies_calibration_and_input_offsets() {
        let calibration = CalibrationConfig {
            chart_offset: RealDuration::from_millis(10),
            audio_latency: RealDuration::from_millis(20),
            display_latency: RealDuration::ZERO,
            visual_offset: RealDuration::from_millis(-5),
            input_offset: RealDuration::from_millis(8),
        };
        let mut session = Session::new(test_mode(), MediaClock::new(MusicTime::ZERO), calibration);
        session.play();
        let vp = ViewportMetrics::from_physical(640, 360);
        let host_now = HostTime::from_millis(1000);
        session
            .clock_mut()
            .sync_media_time(host_now, MusicTime::from_millis(5000));
        session.tick(
            host_now,
            &[RawInputEvent {
                device: InputDeviceId(0),
                host_time: host_now,
                kind: RawInputKind::Key {
                    code: KeyCode::KeyF,
                    pressed: true,
                },
            }],
            vp,
        );
        // render_time = 5000 - 20 + 10 + 5 = 4995; input_time = 5000 - 20 + 10 - 8 = 4982.
        assert_eq!(session.render_time(), MusicTime::from_millis(4995));
        assert_eq!(
            session.mode().last_seen_input,
            Some(MusicTime::from_millis(4982))
        );
        let beat = session
            .mode()
            .timeline()
            .beat_at(session.render_time(), Continuity::Right);
        let _ = beat;
    }

    struct LookaheadTestMode {
        timeline: MusicalTimeline,
        external: bool,
        autoplay: bool,
        note_time: MusicTime,
        emitted_manual: bool,
    }

    impl GameMode for LookaheadTestMode {
        fn info(&self) -> playless_mode_api::ModeInfo {
            playless_mode_api::ModeInfo {
                id: "lookahead-test",
                name: "Lookahead Test",
                version: "0.1.0",
            }
        }
        fn timeline(&self) -> &MusicalTimeline {
            &self.timeline
        }
        fn supports_autoplay_lookahead(&self) -> bool {
            true
        }
        fn is_autoplay(&self) -> bool {
            self.autoplay
        }
        fn set_external_autoplay_hitsounds(&mut self, external: bool) {
            self.external = external;
        }
        fn collect_autoplay_hitsounds(
            &self,
            from_chart_time: MusicTime,
            to_chart_time: MusicTime,
            out: &mut Vec<AudioTrigger>,
        ) {
            if self.autoplay && self.note_time > from_chart_time && self.note_time <= to_chart_time
            {
                out.push(AudioTrigger::PlayHitsound {
                    id: 1,
                    gain: 0.75,
                    at_music_time: Some(self.note_time),
                });
            }
        }
        fn step(
            &mut self,
            _ctx: &StepContext,
            _inputs: &[TimestampedInput],
        ) -> playless_mode_api::StepOutput {
            let mut audio_triggers = Vec::new();
            if self.emitted_manual {
                self.emitted_manual = false;
                audio_triggers.push(AudioTrigger::PlayHitsound {
                    id: 0,
                    gain: 1.0,
                    at_music_time: None,
                });
            }
            playless_mode_api::StepOutput {
                audio_triggers,
                finished: false,
            }
        }
        fn evaluate_at(&mut self, _ctx: &EvalContext) {}
        fn build_frame(&self, _ctx: &EvalContext, _out: &mut FramePacket) {}
    }

    #[test]
    fn autoplay_lookahead_ignores_bluetooth_latency_and_respects_hitsound_mode() {
        let mode = LookaheadTestMode {
            timeline: MusicalTimeline::new(
                TempoMap::constant(120.0).unwrap(),
                MeterMap::default(),
                vec![],
            ),
            external: false,
            autoplay: true,
            note_time: MusicTime::from_millis(1000),
            emitted_manual: false,
        };
        let (tx, mut rx) = rtrb::RingBuffer::new(32);
        let slot = Arc::new(ClockAnchorSlot::new());
        let cal = CalibrationConfig {
            audio_latency: RealDuration::from_millis(220),
            display_latency: RealDuration::from_millis(18),
            chart_offset: RealDuration::from_millis(25),
            ..Default::default()
        };
        let mut session = Session::new(mode, ManualClock::new(MusicTime::ZERO), cal);
        assert!(session.mode().external);
        session.attach_audio(tx, slot);
        session.set_music_volume(0.6);
        session.set_hitsound_volume(0.4);
        session.play();
        let vp = ViewportMetrics::from_physical(640, 360);

        // At raw audio time = 900ms, visual render_time is only ~723ms (still 277ms before the note),
        // yet the lookahead horizon (900 + 120 = 1020ms raw -> 1045ms chart) already schedules
        // the note at audio_t = 1000 - 25 = 975ms so BGM and hitsound traverse Bluetooth together!
        session.clock_mut().set_time(MusicTime::from_millis(900));
        session.tick(HostTime::ZERO, &[], vp);
        let mut scheduled = Vec::new();
        while let Ok(cmd) = rx.pop() {
            scheduled.push(cmd);
        }
        assert!(scheduled.contains(&AudioCommand::SetMusicVolume(0.6)));
        assert!(scheduled.contains(&AudioCommand::SetHitsoundVolume(0.4)));
        assert!(scheduled.contains(&AudioCommand::ScheduleHitsound {
            id: 1,
            music_time: MusicTime::from_millis(975),
            gain: 0.75,
        }));

        // HitsoundMode::AutoplayOnly suppresses manual TriggerHitsound while keeping autoplay.
        session.set_hitsound_mode(HitsoundMode::AutoplayOnly);
        session.mode_mut().emitted_manual = true;
        session.tick(HostTime::from_millis(16), &[], vp);
        while let Ok(cmd) = rx.pop() {
            assert!(
                !matches!(cmd, AudioCommand::TriggerHitsound { .. }),
                "AutoplayOnly must suppress manual TriggerHitsound"
            );
        }

        // Switching to HitsoundMode::Off immediately clears scheduled hitsounds.
        session.set_hitsound_mode(HitsoundMode::Off);
        assert_eq!(rx.pop(), Ok(AudioCommand::ClearScheduledHitsounds));
    }

    #[test]
    fn replay_recording_is_default_on_preserves_exact_timestamps_and_clears_on_reset() {
        let cal = CalibrationConfig {
            audio_latency: RealDuration::from_millis(20),
            display_latency: RealDuration::from_millis(12),
            chart_offset: RealDuration::from_millis(10),
            input_offset: RealDuration::from_millis(5),
            visual_offset: RealDuration::from_millis(-50),
        };
        let mut clock = MonotonicClock::new(MusicTime::ZERO);
        clock.set_playing(false);
        let mut session = Session::new(test_mode(), clock, cal);
        assert!(session.is_recording_enabled());
        assert_eq!(session.recorded_event_count(), 0);

        let vp = ViewportMetrics::from_physical(2556, 1179);
        session.play();
        session.tick(HostTime::from_millis(0), &[], vp);

        let raw_down = RawInputEvent {
            device: InputDeviceId(1),
            host_time: HostTime::from_millis(123),
            kind: RawInputKind::Pointer {
                id: PointerId(7),
                phase: PointerPhase::Down,
                pos_px: [500.0, 600.0],
                pos_norm: [500.0 / 2556.0, 600.0 / 1179.0],
            },
        };
        let raw_move = RawInputEvent {
            device: InputDeviceId(1),
            host_time: HostTime::from_millis(131),
            kind: RawInputKind::Pointer {
                id: PointerId(7),
                phase: PointerPhase::Move,
                pos_px: [560.0, 600.0],
                pos_norm: [560.0 / 2556.0, 600.0 / 1179.0],
            },
        };
        session.tick(HostTime::from_millis(140), &[raw_down, raw_move], vp);
        assert_eq!(session.recorded_event_count(), 2);

        // Pausing while pointer 7 is still down appends a Cancel matching live `on_pause`.
        session.suspend();
        assert_eq!(session.recorded_event_count(), 3);
        assert!(matches!(
            session.recorded_events()[2].kind,
            RawInputKind::Pointer {
                id: PointerId(7),
                phase: PointerPhase::Cancel,
                ..
            }
        ));

        let replay = session.build_replay([3u8; 32], Some(460.0), true, 1, 2);
        assert_eq!(replay.header.dpi, Some(460.0));
        assert_eq!(replay.header.viewport_px, Some([2556, 1179]));
        assert!(replay.header.challenge_mode);
        assert_eq!(replay.header.flip_mask, 1);
        assert_eq!(replay.header.aspect_mode, 2);
        // 123ms - 20ms (audio) + 10ms (chart) - 5ms (input) = 108ms (visual_offset ignored).
        assert_eq!(replay.events[0].host_time, HostTime::from_millis(123));
        assert_eq!(replay.events[0].music_time, MusicTime::from_millis(108));
        assert_eq!(replay.events[1].host_time, HostTime::from_millis(131));
        assert_eq!(replay.events[1].music_time, MusicTime::from_millis(116));

        let encoded = replay.encode_bytes().unwrap();
        let decoded = ReplayFile::decode_bytes(&encoded).unwrap();
        assert_eq!(decoded, replay);

        // Retry clears recorded inputs for the new attempt.
        session.dispatch(SessionAction::Retry, HostTime::from_millis(200));
        assert_eq!(session.recorded_event_count(), 0);

        // Replace mode (switching charts) also clears recorded inputs.
        session.tick(HostTime::from_millis(216), &[raw_down], vp);
        assert_eq!(session.recorded_event_count(), 1);
        session.replace_mode(test_mode());
        assert_eq!(session.recorded_event_count(), 0);
    }
}
