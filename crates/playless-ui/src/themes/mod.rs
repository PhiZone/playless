use super::*;

pub(crate) struct MenuView<'a> {
    pub vp: ViewportMetrics,
    pub data: &'a RunSummary,
    pub time: f64,
    pub progress: f32,
    pub duration: f64,
    pub rate: f64,
    pub replay: bool,
    pub seekable: bool,
    pub practice: bool,
    pub scrub: f32,
    pub dragging: bool,
    pub scrub_hold: bool,
    pub preview_buttons: f32,
    pub motion: Motion<'a>,
    pub build_stamp: Option<&'a str>,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct CountdownView {
    pub ms: u32,
    pub duration_ms: u32,
    pub elapsed: f32,
}

pub(crate) trait UiTheme: Sync {
    fn menu_clock_secs(&self, _elapsed: f32) -> f32 {
        0.
    }
    fn clear_color(&self, view: &MenuView<'_>) -> Color;
    fn paint_menu(&self, out: &mut FramePacket, view: &MenuView<'_>) -> Dial;
    fn paint_countdown(&self, out: &mut FramePacket, view: CountdownView);
    fn compose_enter(&self, dst: &mut FramePacket, src: &FramePacket, open: f32);
    fn compose_scrub(&self, dst: &mut FramePacket, src: &FramePacket, open: f32);
    fn compose_exit(&self, dst: &mut FramePacket, src: &FramePacket, elapsed: f32);
}

pub mod nocturne;
pub mod protocol;

pub(crate) fn format_score(score: i64) -> String {
    if score < 0 {
        format!("-{:07}", score.unsigned_abs())
    } else {
        format!("{score:07}")
    }
}

pub(crate) fn theme_impl(id: UiThemeId) -> &'static dyn UiTheme {
    match id {
        UiThemeId::Nocturne => &nocturne::NocturneTheme,
        UiThemeId::Protocol => &protocol::ProtocolTheme,
    }
}
