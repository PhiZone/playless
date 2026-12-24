//! Optional presentation. The source frame remains available for clean exports.
use std::f32::consts::{FRAC_PI_2, TAU};
use std::str::FromStr;

use playless_core::{ClockProvider, HostTime, MusicTime};
use playless_draw::{BlendMode, FramePacket, MeshDraw, MeshVertex, QuadDraw, TextureId};
use playless_mode_api::{GameMode, PAUSE_ACTION, RunSummary, ViewportMetrics};
use playless_runtime::{Session, SessionAction, SessionPhase};

mod motion;
mod spectrum;
mod themes;

use motion::{Motion, ease, planar_wave_envelope, wave_envelope};
use spectrum::EndingSpectrum;
use themes::{CountdownView, MenuView, theme_impl};

pub(crate) type Color = [f32; 4];
pub(crate) const Z: i32 = i32::MAX - 32;
pub(crate) const UI_LAYER: u32 = 2;
pub(crate) const SHOW_MENU_ACTION: &str = "show_menu";

/// Outcome of a pointer-down hit test against the presentation overlay.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OverlayHit {
    /// Handled internally by the overlay (for example, restoring the pause menu from scrub preview).
    Handled,
    /// A session-level action that the host should dispatch.
    Action(SessionAction),
}

/// Selectable presentation theme for pause, countdown, and results overlays.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum UiThemeId {
    #[default]
    Nocturne = 0,
    Protocol = 1,
}

impl UiThemeId {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nocturne => "nocturne",
            Self::Protocol => "protocol",
        }
    }

    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Nocturne => "Nocturne",
            Self::Protocol => "Protocol",
        }
    }

    #[inline]
    pub const fn from_u32(value: u32) -> Self {
        match value {
            1 => Self::Protocol,
            _ => Self::Nocturne,
        }
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

impl FromStr for UiThemeId {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nocturne" | "0" => Ok(Self::Nocturne),
            "protocol" | "endfield" | "1" => Ok(Self::Protocol),
            other => Err(format!(
                "unknown ui theme `{other}` (expected `nocturne` or `protocol`)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dial {
    pub center: [f32; 2],
    pub radius: f32,
    pub duration: f64,
    pub vp: ViewportMetrics,
}

impl Dial {
    fn fraction(self, pos: [f32; 2]) -> f32 {
        let x = pos[0] - self.center[0];
        let y = pos[1] - self.center[1];
        (x.atan2(-y) / TAU).rem_euclid(1.)
    }

    fn distance(self, pos: [f32; 2]) -> f32 {
        (pos[0] - self.center[0]).hypot(pos[1] - self.center[1])
    }
}

struct Drag {
    dial: Dial,
    owner: u64,
    fraction: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ScrubAnim {
    from: f32,
    to: f32,
    since: HostTime,
    last_fraction: f32,
    last_time: f64,
}

impl ScrubAnim {
    fn amount(self, now: HostTime) -> f32 {
        if (self.to - self.from).abs() < 1e-4 {
            return self.to;
        }
        let elapsed = now.duration_since(self.since).as_secs_f64().max(0.) as f32;
        let dur = if self.to > self.from { 0.18 } else { 0.22 };
        let k = ease(elapsed, 0., dur);
        self.from + (self.to - self.from) * k
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FadeAnim {
    from: f32,
    to: f32,
    since: HostTime,
}

impl FadeAnim {
    fn amount(self, now: HostTime) -> f32 {
        if (self.to - self.from).abs() < 1e-4 {
            return self.to;
        }
        let elapsed = now.duration_since(self.since).as_secs_f64().max(0.) as f32;
        let dur = if self.to > self.from { 0.18 } else { 0.14 };
        let k = ease(elapsed, 0., dur);
        self.from + (self.to - self.from) * k
    }

    fn set(&mut self, to: f32, now: HostTime) {
        let cur = self.amount(now);
        if (self.to - to).abs() < 1e-4 && (cur - to).abs() < 1e-4 {
            return;
        }
        self.from = cur;
        self.to = to;
        self.since = now;
    }
}

pub struct Overlay {
    pub enabled: bool,
    theme: UiThemeId,
    build_stamp: Option<String>,
    frame: FramePacket,
    phase: SessionPhase,
    since: HostTime,
    last_now: Option<HostTime>,
    outgoing: Option<FramePacket>,
    outgoing_scrub_exit: bool,
    dial: Option<Dial>,
    drag: Option<Drag>,
    scrub: ScrubAnim,
    scrub_hold: bool,
    preview_buttons: FadeAnim,
    song: Vec<f32>,
    ending: EndingSpectrum,
}

impl Default for Overlay {
    fn default() -> Self {
        Self {
            enabled: true,
            theme: UiThemeId::default(),
            build_stamp: None,
            frame: FramePacket::default(),
            phase: SessionPhase::Ready,
            since: HostTime::ZERO,
            last_now: None,
            outgoing: None,
            outgoing_scrub_exit: false,
            dial: None,
            drag: None,
            scrub: ScrubAnim::default(),
            scrub_hold: false,
            preview_buttons: FadeAnim::default(),
            song: vec![],
            ending: EndingSpectrum::default(),
        }
    }
}

impl Overlay {
    pub fn theme(&self) -> UiThemeId {
        self.theme
    }

    pub fn set_theme(&mut self, theme: UiThemeId) {
        if self.theme != theme {
            self.theme = theme;
            self.outgoing = None;
            self.outgoing_scrub_exit = false;
        }
    }

    pub fn set_build_stamp(&mut self, stamp: Option<String>) {
        self.build_stamp = stamp;
    }

    pub fn set_song(&mut self, samples: &[f32], channels: usize) {
        self.song = wave_envelope(samples, channels);
    }

    pub fn set_song_planar(&mut self, left: &[f32], right: &[f32]) {
        self.song = planar_wave_envelope(left, right);
    }

    pub fn set_ending(&mut self, samples: &[f32], channels: usize, sample_rate: u32) {
        self.ending.set_pcm(samples, channels, sample_rate);
    }

    pub fn cancel_drag(&mut self) {
        if self.drag.take().is_some() {
            let now = self.last_now.unwrap_or(HostTime::ZERO);
            self.scrub_hold = false;
            self.scrub.from = self.scrub.amount(now);
            self.scrub.to = 0.;
            self.scrub.since = now;
            self.preview_buttons.set(0., now);
        }
    }

    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    pub fn scrub_previewing(&self) -> bool {
        self.scrub_hold
    }

    pub fn show_menu(&mut self) -> bool {
        if !self.scrub_hold {
            return false;
        }
        let now = self.last_now.unwrap_or(HostTime::ZERO);
        self.scrub_hold = false;
        self.scrub.from = self.scrub.amount(now);
        self.scrub.to = 0.;
        self.scrub.since = now;
        self.preview_buttons.set(0., now);
        true
    }

    /// Begin a drag at the current playhead (keyboard and headless previews).
    pub fn begin_at_progress<M: GameMode, C: ClockProvider>(
        &mut self,
        session: &Session<M, C>,
        owner: u64,
    ) -> bool {
        let Some(dial) = self.dial else {
            return false;
        };
        let fraction = (session.media_time().as_secs_f64() / dial.duration).clamp(0., 1.) as f32;
        let (s, c) = (fraction * TAU).sin_cos();
        self.begin_drag(
            session,
            owner,
            [
                dial.center[0] + s * dial.radius,
                dial.center[1] - c * dial.radius,
            ],
        )
    }

    pub fn begin_drag<M: GameMode, C: ClockProvider>(
        &mut self,
        session: &Session<M, C>,
        owner: u64,
        pos: [f32; 2],
    ) -> bool {
        if self.drag.is_some() {
            return true;
        }
        let Some(dial) = self.dial else {
            return false;
        };
        if !self.enabled || session.phase() != SessionPhase::Paused || !session.can_seek() {
            return false;
        }
        let hit_slop = (22. * dial.vp.scale_factor)
            .max(0.13 * dial.radius)
            .min(0.46 * dial.radius);
        if (dial.distance(pos) - dial.radius * 0.985).abs() > hit_slop {
            return false;
        }
        let mut fraction = dial.fraction(pos);
        if fraction < 0.02 && session.media_time().as_secs_f64() > dial.duration * 0.98 {
            fraction = 1.;
        }
        let now = self.last_now.unwrap_or(HostTime::ZERO);
        self.scrub_hold = false;
        self.preview_buttons.set(0., now);
        self.scrub = ScrubAnim {
            from: self.scrub.amount(now),
            to: 1.,
            since: now,
            last_fraction: fraction,
            last_time: dial.duration * fraction as f64,
        };
        self.drag = Some(Drag {
            dial,
            owner,
            fraction,
        });
        true
    }

    pub fn move_drag(&mut self, owner: u64, pos: [f32; 2]) -> bool {
        let Some(drag) = &mut self.drag else {
            return false;
        };
        if owner == drag.owner && drag.dial.distance(pos) > drag.dial.radius * 0.24 {
            let f = drag.dial.fraction(pos);
            // Clamp at the twelve o'clock seam instead of wrapping the whole song.
            drag.fraction = if f < 0.20 && drag.fraction > 0.80 {
                1.
            } else if f > 0.80 && drag.fraction < 0.20 {
                0.
            } else {
                f
            };
            self.scrub.last_fraction = drag.fraction;
            self.scrub.last_time = drag.dial.duration * drag.fraction as f64;
        }
        true
    }

    pub fn end_drag<M: GameMode, C: ClockProvider>(
        &mut self,
        session: &mut Session<M, C>,
        owner: u64,
        cancel: bool,
    ) -> bool {
        if self.drag.as_ref().is_none_or(|d| d.owner != owner) {
            return false;
        }
        let drag = self.drag.take().unwrap();
        let now = self.last_now.unwrap_or(HostTime::ZERO);
        self.scrub.from = self.scrub.amount(now);
        self.scrub.since = now;
        if !cancel && self.enabled {
            let target = MusicTime::from_secs_f64(drag.dial.duration * drag.fraction as f64);
            session.scrub_paused(target, drag.dial.vp);
            self.scrub_hold = true;
            self.scrub.to = 1.;
            self.scrub.last_fraction = drag.fraction;
            self.scrub.last_time = drag.dial.duration * drag.fraction as f64;
            self.preview_buttons.set(1., now);
        } else {
            self.scrub_hold = false;
            self.scrub.to = 0.;
            self.preview_buttons.set(0., now);
        }
        true
    }

    /// Only down events are actionable. A stale button cannot consume a gameplay input.
    pub fn press_at<M: GameMode, C: ClockProvider>(
        &mut self,
        session: &Session<M, C>,
        pos: [f32; 2],
    ) -> Option<OverlayHit> {
        if !self.enabled || self.dragging() {
            return None;
        }
        let regions = match session.phase() {
            SessionPhase::Playing => &session.frame_packet().actions,
            SessionPhase::Paused | SessionPhase::Finished if session.phase() == self.phase => {
                &self.frame.actions
            }
            _ => return None,
        };
        let id = regions.iter().find(|r| r.contains(pos))?.id;
        match id {
            PAUSE_ACTION => Some(OverlayHit::Action(SessionAction::Pause)),
            "retry" => Some(OverlayHit::Action(SessionAction::Retry)),
            "resume" => Some(OverlayHit::Action(SessionAction::Resume)),
            "exit" => Some(OverlayHit::Action(SessionAction::Exit)),
            SHOW_MENU_ACTION => {
                self.show_menu();
                Some(OverlayHit::Handled)
            }
            _ => None,
        }
    }

    /// A settled frame, for deterministic still previews and consumers without a timer.
    pub fn present<'a, M: GameMode, C: ClockProvider>(
        &'a mut self,
        session: &'a Session<M, C>,
        vp: ViewportMetrics,
    ) -> &'a FramePacket {
        self.phase = session.phase();
        self.since = HostTime::ZERO;
        self.last_now = None;
        self.outgoing = None;
        self.outgoing_scrub_exit = false;
        self.scrub_hold = false;
        self.preview_buttons = FadeAnim::default();
        self.ending.reset_smoothing();
        self.present_at(session, vp, HostTime::from_millis(1800))
    }

    /// Host time advances even when the song is frozen. Nothing here steps judgement.
    pub fn present_at<'a, M: GameMode, C: ClockProvider>(
        &'a mut self,
        session: &'a Session<M, C>,
        vp: ViewportMetrics,
        now: HostTime,
    ) -> &'a FramePacket {
        self.last_now = Some(now);
        let source = session.frame_packet();
        let phase = session.phase();
        if !self.enabled {
            self.drag = None;
            self.scrub = ScrubAnim::default();
            self.scrub_hold = false;
            self.preview_buttons = FadeAnim::default();
            self.dial = None;
            self.outgoing = None;
            self.outgoing_scrub_exit = false;
            self.phase = SessionPhase::Ready;
            return source;
        }
        if phase != self.phase {
            let was_scrub_preview = self.phase == SessionPhase::Paused
                && (self.scrub_hold || self.scrub.amount(now) > 0.001);
            self.outgoing = if matches!(self.phase, SessionPhase::Paused | SessionPhase::Finished)
                && !self.dragging()
                && !matches!(phase, SessionPhase::Paused | SessionPhase::Finished)
            {
                Some(std::mem::take(&mut self.frame))
            } else {
                None
            };
            self.outgoing_scrub_exit = self.outgoing.is_some() && was_scrub_preview;
            self.drag = None;
            self.scrub = ScrubAnim::default();
            self.scrub_hold = false;
            self.preview_buttons = FadeAnim::default();
            self.dial = None;
            self.ending.reset_smoothing();
            self.phase = phase;
            self.since = now;
        }
        let elapsed = now.duration_since(self.since).as_secs_f64().max(0.) as f32;
        if elapsed >= 0.19
            || self
                .outgoing
                .as_ref()
                .is_some_and(|f| f.resolution != source.resolution)
        {
            self.outgoing = None;
            self.outgoing_scrub_exit = false;
        }
        if self
            .drag
            .as_ref()
            .is_some_and(|d| d.dial.vp != vp || !session.can_seek())
        {
            self.drag = None;
            self.scrub = ScrubAnim::default();
            self.scrub_hold = false;
            self.preview_buttons = FadeAnim::default();
        }
        if self.scrub_hold && (phase != SessionPhase::Paused || !session.can_seek()) {
            self.scrub_hold = false;
            self.scrub.from = self.scrub.amount(now);
            self.scrub.to = 0.;
            self.scrub.since = now;
            self.preview_buttons.set(0., now);
        }
        let theme = theme_impl(self.theme);
        if matches!(
            phase,
            SessionPhase::Playing | SessionPhase::Ready | SessionPhase::Countdown
        ) {
            if self.outgoing.is_none() && phase != SessionPhase::Countdown {
                return source;
            }
            self.frame.clone_from(source);
            prepare_chart(&mut self.frame);
            if phase == SessionPhase::Countdown {
                theme.paint_countdown(
                    &mut self.frame,
                    CountdownView {
                        ms: session.countdown_ms(),
                        duration_ms: session.resume_countdown_ms(),
                        elapsed,
                    },
                );
            }
            if let Some(old) = &self.outgoing {
                if self.outgoing_scrub_exit {
                    fade_overlay_layers(&mut self.frame, old, 1. - ease(elapsed, 0., 0.19));
                } else {
                    theme.compose_exit(&mut self.frame, old, elapsed);
                }
            }
        } else {
            let summary;
            let data = if let Some(result) = session.result() {
                result
            } else {
                summary = session.mode().summary();
                let Some(data) = summary.as_ref() else {
                    return source;
                };
                data
            };
            let duration = session.media_duration(data.duration_sec);
            let time = session.media_time().as_secs_f64();
            let base_progress = (time / duration.max(0.001)).clamp(0., 1.) as f32;
            let finished = session.is_finished();
            let scrub = if finished { 0. } else { self.scrub.amount(now) };
            let preview_buttons = if finished {
                0.
            } else {
                self.preview_buttons.amount(now)
            };
            if self.scrub_hold {
                self.scrub.last_time = time;
                self.scrub.last_fraction = base_progress;
            }
            let (display_time, display_progress) = if let Some(drag) = &self.drag {
                (drag.dial.duration * drag.fraction as f64, drag.fraction)
            } else if self.scrub_hold {
                (time, base_progress)
            } else if scrub > 0.001 {
                (
                    time + (self.scrub.last_time - time) * scrub as f64,
                    base_progress + (self.scrub.last_fraction - base_progress) * scrub,
                )
            } else {
                (time, base_progress)
            };
            let live_wave = if finished {
                self.ending
                    .update(elapsed as f64, data.ending_loop_sec, now)
            } else {
                &[]
            };
            let live_spectrum = !live_wave.is_empty();
            let wave = if live_spectrum { live_wave } else { &self.song };
            let motion = Motion::new(elapsed, finished, live_spectrum, wave);
            let view = MenuView {
                vp,
                data,
                time: display_time,
                progress: display_progress,
                duration,
                rate: session.rate(),
                replay: session.is_replay_active(),
                seekable: session.can_seek(),
                practice: session.is_practice(),
                scrub,
                dragging: self.drag.is_some(),
                scrub_hold: self.scrub_hold,
                preview_buttons,
                motion,
                build_stamp: self.build_stamp.as_deref(),
            };
            let mut menu = FramePacket::default();
            menu.reset(
                vp.physical_px.map(|n| n as f32),
                theme.menu_clock_secs(elapsed),
                0.,
            );
            menu.clear_color = theme.clear_color(&view);
            let d = theme.paint_menu(&mut menu, &view);
            self.dial = (!finished && session.can_seek() && duration > 0.).then_some(d);
            if scrub > 0.001 {
                if self.drag.is_some() {
                    session.preview_frame(
                        MusicTime::from_secs_f64(display_time),
                        vp,
                        &mut self.frame,
                    );
                } else {
                    self.frame.clone_from(source);
                }
                prepare_chart(&mut self.frame);
                let intro_alpha = if elapsed < 0.22 {
                    ease(elapsed, 0., 0.22)
                } else {
                    1.
                };
                theme.compose_scrub(&mut self.frame, &menu, intro_alpha);
                if self.drag.is_none() {
                    self.frame.actions = menu.actions;
                }
            } else if elapsed < 0.22 {
                self.frame.clone_from(source);
                prepare_chart(&mut self.frame);
                theme.compose_enter(&mut self.frame, &menu, ease(elapsed, 0., 0.22));
                self.frame.actions = menu.actions;
            } else {
                self.frame = menu;
            }
        }
        self.frame.sort_layers();
        &self.frame
    }
}

fn prepare_chart(frame: &mut FramePacket) {
    frame.actions.clear();
    for fx in &mut frame.effects {
        fx.target_range.1 = fx.target_range.1.min(Z);
    }
    // Reserve clear clipping for the high presentation layers. A mode may use
    // the menu's layer ID for its own gameplay content below this boundary.
    for layer in &mut frame.layers {
        if layer.sort_key >= Z {
            layer.clip_rect = None;
        }
    }
}

/// Uniformly fades out only the on-screen overlay elements (record and buttons)
/// without introducing a theme backdrop or shutter wipe.
fn fade_overlay_layers(dst: &mut FramePacket, src: &FramePacket, alpha: f32) {
    if alpha <= 0.001 {
        return;
    }
    for layer in &src.layers {
        if layer.sort_key < Z {
            continue;
        }
        let mut layer = layer.clone();
        layer.clip_rect = None;
        for q in &mut layer.quads {
            q.color[3] *= alpha;
        }
        for t in &mut layer.texts {
            t.color[3] *= alpha;
        }
        for m in &mut layer.meshes {
            for v in &mut m.vertices {
                v.color[3] *= alpha;
            }
        }
        layer.sort_key = layer.sort_key.saturating_add(2).min(i32::MAX - 1);
        layer.layer_id = UI_LAYER;
        dst.layers.push(layer);
    }
}

pub(crate) fn rect(out: &mut FramePacket, z: i32, pos: [f32; 2], size: [f32; 2], color: Color) {
    out.push_quad(UI_LAYER, z, QuadDraw::solid(pos, size, 0., color));
}

pub(crate) fn mesh() -> MeshDraw {
    MeshDraw {
        texture: TextureId::WHITE,
        blend: BlendMode::Alpha,
        vertices: Vec::new(),
        indices: Vec::new(),
    }
}

pub(crate) fn strip(m: &mut MeshDraw, a: MeshVertex, b: MeshVertex, connect: bool) {
    let k = m.vertices.len() as u32;
    m.vertices.extend([a, b]);
    if connect {
        m.indices.extend([k - 2, k - 1, k, k, k - 1, k + 1]);
    }
}

pub(crate) fn vertex(pos: [f32; 2], color: Color) -> MeshVertex {
    MeshVertex {
        pos,
        uv: [0.5; 2],
        color,
    }
}

/// Ring or radial gradient, starting at twelve o'clock.
pub(crate) fn ring(
    m: &mut MeshDraw,
    [x, y]: [f32; 2],
    radii: [f32; 2],
    colors: [Color; 2],
    fraction: f32,
) {
    let steps = (fraction * 192.).ceil().max(1.) as usize;
    for i in 0..=steps {
        let (s, c) = (TAU * fraction * i as f32 / steps as f32 - FRAC_PI_2).sin_cos();
        let point = |j: usize| vertex([x + c * radii[j], y + s * radii[j]], colors[j]);
        strip(m, point(0), point(1), i != 0);
    }
}

pub(crate) fn timestamp(sec: f64) -> String {
    let t = sec.max(0.) as u32;
    format!("{}:{:02}", t / 60, t % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn countdown_keeps_the_gameplay_scissor_when_layer_ids_coincide() {
        let mut chart = FramePacket::default();
        rect(&mut chart, 10, [50., 30.], [100., 60.], [1.; 4]);
        let clip = Some([4, 8, 64, 48]);
        chart.layers[0].clip_rect = clip;
        rect(&mut chart, Z + 1, [50., 30.], [100., 60.], [1.; 4]);
        chart.layers[1].layer_id = 99;
        chart.layers[1].clip_rect = clip;
        prepare_chart(&mut chart);
        theme_impl(UiThemeId::Nocturne).paint_countdown(
            &mut chart,
            CountdownView {
                ms: 1500,
                duration_ms: playless_runtime::RESUME_COUNTDOWN_MS,
                elapsed: 0.5,
            },
        );
        assert_eq!(chart.layers[0].clip_rect, clip);
        assert_eq!(chart.layers[1].clip_rect, None);
        assert!(chart.layers[1..].iter().all(|l| l.clip_rect.is_none()));
    }
}
