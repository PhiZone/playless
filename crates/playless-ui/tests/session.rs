use playless_core::{CalibrationConfig, HostTime, ManualClock, MusicTime, RealDuration};
use playless_gameplay::{ReplayFile, ReplayHeader};
use playless_input::{InputDeviceId, KeyCode, RawInputEvent, RawInputKind, TimestampedInput};
use playless_mode_api::{GameMode, ViewportMetrics};
use playless_mode_phigros::rpe_compat::{RpeMigrateOptions, migrate_rpe_to_pzc};
use playless_mode_phigros::{PhigrosConfig, PhigrosMode};
use playless_runtime::{Session, SessionAction, SessionPhase};
use playless_ui::{Overlay, OverlayHit, UiThemeId};

fn mode_from_rpe(json: &str, cfg: PhigrosConfig) -> PhigrosMode {
    let mig = migrate_rpe_to_pzc(json, None, &RpeMigrateOptions::default()).unwrap();
    PhigrosMode::from_compiled(mig.compiled, cfg)
}

type Player = Session<PhigrosMode, ManualClock>;
fn player(autoplay: bool) -> Player {
    let mode = PhigrosMode::new_sample(PhigrosConfig {
        autoplay,
        ..Default::default()
    });
    let mut session = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    session.play();
    session
}
fn viewport() -> ViewportMetrics {
    ViewportMetrics::from_physical(960, 540)
}
fn key() -> RawInputEvent {
    RawInputEvent {
        device: InputDeviceId(0),
        host_time: HostTime::ZERO,
        kind: RawInputKind::Key {
            code: KeyCode::KeyD,
            pressed: true,
        },
    }
}

#[test]
fn result_is_one_shot_and_restart_clears_the_attempt() {
    let mut s = player(true);
    let end_ms = (s.mode().finish_sec() * 1000.0).ceil() as i64 + 10;
    s.clock_mut().set_time(MusicTime::from_millis(end_ms));
    assert!(s.tick(HostTime::ZERO, &[], viewport()).finished);
    assert_eq!(s.phase(), SessionPhase::Finished);
    let result = s.result().unwrap().clone();
    assert_eq!(
        (result.grade, result.score, result.max_combo),
        ("PHI", 1_000_000, 17)
    );
    s.clock_mut().advance_by(RealDuration::from_millis(300));
    let next = s.tick(HostTime::from_millis(500), &[key()], viewport());
    assert!(!next.finished && !next.snapshot.is_playing && next.audio_triggers.is_empty());
    assert_eq!(s.result(), Some(&result));
    s.dispatch(SessionAction::Retry, HostTime::ZERO);
    assert_eq!(s.phase(), SessionPhase::Playing);
    assert!(s.result().is_none());
    assert_eq!(s.mode().counts(), (0, 0, 0, 0));
    assert_eq!(s.render_time(), MusicTime::from_millis(-1000));
    s.dispatch(SessionAction::Exit, HostTime::ZERO);
    assert_eq!(s.phase(), SessionPhase::Ready);
    assert_eq!(s.render_time(), MusicTime::ZERO);
}

#[test]
fn resume_uses_real_time_and_seek_cancels_countdown() {
    let mut s = player(false);
    s.set_rate(2.);
    s.clock_mut().set_time(MusicTime::from_millis(400));
    s.tick(HostTime::ZERO, &[], viewport());
    s.pause();
    let before = s.mode().snapshot().unwrap();
    s.dispatch(SessionAction::Resume, HostTime::from_millis(500));
    let out = s.tick(HostTime::from_millis(2500), &[key()], viewport());
    assert_eq!(s.countdown_ms(), 1000);
    assert_eq!(out.render_time, MusicTime::from_millis(400));
    assert_eq!(s.mode().snapshot().unwrap(), before);
    assert!(out.audio_triggers.is_empty());
    s.tick(HostTime::from_millis(3500), &[key()], viewport());
    assert_eq!(s.phase(), SessionPhase::Playing);
    assert_eq!(s.mode().score(), 0);
    s.pause();
    s.dispatch(SessionAction::Resume, HostTime::from_millis(3600));
    s.seek(MusicTime::from_millis(500));
    s.tick(HostTime::from_millis(9000), &[], viewport());
    assert_eq!(s.phase(), SessionPhase::Ready);
    assert_eq!(s.countdown_ms(), 0);
    s.play();
    s.pause();
    s.set_resume_countdown(false);
    s.dispatch(SessionAction::Resume, HostTime::ZERO);
    assert!(s.is_playing());
}

#[test]
fn countdown_resize_and_immediate_resume_never_reuse_menu_actions() {
    for theme in [UiThemeId::Nocturne, UiThemeId::Protocol] {
        let mut ui = Overlay::default();
        ui.set_theme(theme);
        let mut s = player(true);
        let phone = ViewportMetrics::from_physical(390, 844);
        s.clock_mut().set_time(MusicTime::from_millis(1000));
        s.tick(HostTime::ZERO, &[], viewport());
        s.pause();
        let resume = ui.present(&s, viewport()).actions.last().unwrap().center;
        s.dispatch(SessionAction::Resume, HostTime::ZERO);
        assert_eq!(ui.press_at(&s, resume), None);
        s.tick(HostTime::from_millis(100), &[], phone);
        let countdown = ui.present(&s, phone);
        assert_eq!(countdown.resolution, [390., 844.]);
        assert!(countdown.actions.is_empty());
        assert!(!s.frame_packet().actions.is_empty());
        s.set_resume_countdown(false);
        assert!(s.is_playing());
        assert!(std::ptr::eq(ui.present(&s, phone), s.frame_packet()));
        assert_eq!(s.countdown_ms(), 0);
        assert_eq!(s.render_time(), MusicTime::from_millis(1000));
    }
}

#[test]
fn replay_retry_rewinds_the_cursor_and_preserves_rate() {
    let mut s = player(false);
    let at = MusicTime::from_nanos(s.mode().judge.playable_notes[0].info.at_ns);
    let mut replay = ReplayFile::from_inputs(
        ReplayHeader {
            mode_id: "phigros".into(),
            mode_semver: "1".into(),
            chart_hash: s.mode().replay_content_hash().unwrap_or([0; 32]),
            playback_rate: 1.25,
            rng_seed: 0,
            calibration_input_offset_ns: 0,
            dpi: None,
            viewport_px: None,
            challenge_mode: false,
            flip_mask: 0,
            aspect_mode: 0,
        },
        vec![TimestampedInput {
            device: key().device,
            host_time: HostTime::ZERO,
            music_time: at,
            kind: key().kind,
        }],
        viewport().physical_px,
    );
    replay.metadata.format_id = "pzc/1".into();
    replay.metadata.rule_revision = "phigros/1".into();
    s.load_replay(replay).unwrap();
    for _ in 0..2 {
        s.clock_mut().set_time(at);
        s.tick(HostTime::ZERO, &[], viewport());
        assert_eq!(s.mode().counts().0, 1);
        s.dispatch(SessionAction::Retry, HostTime::ZERO);
        assert!(s.is_replay_active());
        assert_eq!(s.rate(), 1.25);
        assert_eq!(s.mode().counts(), (0, 0, 0, 0));
    }
}

#[test]
fn controls_follow_rendered_geometry_and_stay_inside_safe_area() {
    for theme in [UiThemeId::Nocturne, UiThemeId::Protocol] {
        let mut ui = Overlay::default();
        ui.set_theme(theme);
        for (w, h) in [
            (320, 568),
            (390, 844),
            (844, 390),
            (1024, 768),
            (768, 1024),
            (800, 800),
            (2400, 1080),
        ] {
            let mut vp = ViewportMetrics::from_physical(w, h);
            vp.safe_area_px = [28., 14., 20., 14.];
            let mut s = player(true);
            s.clock_mut().set_time(MusicTime::from_millis(100));
            s.tick(HostTime::ZERO, &[], vp);
            let target = ui.present(&s, vp).actions[0];
            assert_eq!(
                ui.press_at(&s, target.center),
                Some(OverlayHit::Action(SessionAction::Pause))
            );
            s.pause();
            for finished in [false, true] {
                if finished {
                    s.play();
                    let end_ms = (s.mode().finish_sec() * 1000.0).ceil() as i64 + 100;
                    s.clock_mut().set_time(MusicTime::from_millis(end_ms));
                    s.tick(HostTime::ZERO, &[], vp);
                }
                let buttons = ui.present(&s, vp).actions.clone();
                assert_eq!(buttons.len(), if finished { 2 } else { 3 });
                for button in &buttons {
                    let [x, y] = button.center;
                    let [bw, bh] = button.size;
                    assert!(x - bw / 2. >= 14. && x + bw / 2. <= w as f32 - 14.);
                    assert!(y - bh / 2. >= 28. && y + bh / 2. <= h as f32 - 20.);
                    assert!(ui.press_at(&s, button.center).is_some());
                    assert_eq!(
                        buttons.iter().filter(|b| b.contains(button.center)).count(),
                        1
                    );
                }
                assert_eq!(
                    ui.press_at(&s, buttons.last().unwrap().center),
                    Some(OverlayHit::Action(if finished {
                        SessionAction::Retry
                    } else {
                        SessionAction::Resume
                    }))
                );
                ui.enabled = false;
                assert!(std::ptr::eq(ui.present(&s, vp), s.frame_packet()));
                assert!(ui.press_at(&s, buttons[0].center).is_none());
                ui.enabled = true;
            }
        }
    }
}

#[test]
fn offline_stepping_is_clean_and_can_extend_past_the_results() {
    let mut s = player(true);
    s.set_stop_on_finish(false);
    s.clock_mut().set_time(MusicTime::from_millis(10000));
    s.tick(HostTime::ZERO, &[], viewport());
    assert!(s.is_playing() && !s.is_finished());
    assert!(s.result().is_none());
    assert_eq!(s.render_time(), MusicTime::from_millis(10000));
}

#[test]
fn attached_pause_uses_the_transformed_hud_position() {
    let chart = r#"{
        "META":{"RPEVersion":170,"name":"Pause","offset":0},
        "BPMList":[{"startTime":[0,0,1],"bpm":120.0}],
        "judgeLineList":[{"attachUI":"pause","notes":[],"eventLayers":[{
            "moveXEvents":[{"startTime":[0,0,1],"endTime":[1,0,1],"start":180,"end":180}],
            "rotateEvents":[{"startTime":[0,0,1],"endTime":[1,0,1],"start":30,"end":30}]
        }]}]
    }"#;
    let mode = mode_from_rpe(chart, PhigrosConfig::default());
    let mut s = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    let vp = viewport().with_scale_factor(2.);
    s.play();
    s.clock_mut().set_time(MusicTime::ZERO);
    s.tick(HostTime::ZERO, &[], vp);
    let mut ui = Overlay::default();
    use playless_mode_phigros::depth::{HUD_DEPTH_PAUSE, depth_to_sort_key};
    let bars = &s
        .frame_packet()
        .layers
        .iter()
        .find(|l| l.sort_key == depth_to_sort_key(HUD_DEPTH_PAUSE))
        .unwrap()
        .quads;
    assert_eq!(bars.len(), 2);
    let region = s.frame_packet().actions[0];
    assert!((region.rotation - 30_f32.to_radians()).abs() < 1e-4);
    for bar in bars {
        assert_eq!(bar.rotation, region.rotation);
        assert_eq!(
            ui.press_at(&s, bar.pos),
            Some(OverlayHit::Action(SessionAction::Pause))
        );
    }
    for i in 0..2 {
        assert!(((bars[0].pos[i] + bars[1].pos[i]) / 2. - region.center[i]).abs() < 0.001);
    }
    assert_eq!(ui.press_at(&s, [480., 270.]), None);
    assert_eq!(ui.press_at(&s, [27., 30.]), None);
    assert!(region.size[0] >= 88.);
    assert!(!region.contains(region.center.map(|v| v + 42.)));
}

#[test]
fn ending_music_fires_once_and_restarts_after_retry() {
    let mut s = player(true);
    s.mode_mut().config.ending.music = Some(5);
    let end_ms = (s.mode().finish_sec() * 1000.0).ceil() as i64 + 100;
    for _ in 0..2 {
        s.clock_mut().set_time(MusicTime::from_millis(end_ms));
        let end = s.tick(HostTime::ZERO, &[], viewport());
        assert!(matches!(
            end.audio_triggers.as_slice(),
            [playless_mode_api::AudioTrigger::PlayHitsound { id: 5, .. }]
        ));
        assert!(
            s.tick(HostTime::ZERO, &[], viewport())
                .audio_triggers
                .is_empty()
        );
        s.dispatch(SessionAction::Retry, HostTime::ZERO);
    }
}

#[test]
fn pause_scrub_is_in_place_smooth_and_never_clipped() {
    for theme in [UiThemeId::Nocturne, UiThemeId::Protocol] {
        let mut ui = Overlay::default();
        ui.set_theme(theme);
        let mut s = player(true);
        for (w, h) in [(390, 844), (2400, 1080), (960, 540)] {
            let vp = ViewportMetrics::from_physical(w, h);
            s.clock_mut().set_time(MusicTime::from_millis(1200));
            s.tick(HostTime::ZERO, &[], vp);
            s.pause();

            ui.present_at(&s, vp, HostTime::from_millis(1800));
            assert!(ui.begin_at_progress(&s, 1));
            assert!(ui.dragging());

            // Mid-transition and settled drag frames keep vinyl disc + never have overlay clip_rect.
            for ms in [1890, 2200] {
                let pkt = ui.present_at(&s, vp, HostTime::from_millis(ms));
                let overlay_layers: Vec<_> = pkt
                    .layers
                    .iter()
                    .filter(|l| l.sort_key >= i32::MAX - 32)
                    .collect();
                assert!(!overlay_layers.is_empty());
                for layer in &overlay_layers {
                    assert!(
                        layer.clip_rect.is_none(),
                        "overlay layer clipped at {w}x{h}: {:?}",
                        layer.clip_rect
                    );
                }
                // Chart preview layers sit underneath while dragging.
                assert!(pkt.layers.iter().any(|l| l.sort_key < i32::MAX - 32));
                // Settled pause vinyl disc keeps its concentric grooves + progress ring + handle.
                let mesh_count: usize = overlay_layers.iter().map(|l| l.meshes.len()).sum();
                assert!(mesh_count >= 1);
                assert!(pkt.actions.is_empty());
            }

            // Release keeps the chart preview visible and fades in two bottom-right buttons.
            assert!(ui.end_drag(&mut s, 1, false));
            assert!(ui.scrub_previewing());
            let mid_fade_in = ui.present_at(&s, vp, HostTime::from_millis(2260));
            assert!(
                mid_fade_in
                    .layers
                    .iter()
                    .any(|l| l.sort_key < i32::MAX - 32)
            );
            let settled_preview = ui.present_at(&s, vp, HostTime::from_millis(2500));
            assert!(
                settled_preview
                    .layers
                    .iter()
                    .any(|l| l.sort_key < i32::MAX - 32),
                "releasing scrub must keep chart preview visible"
            );
            let preview_actions = settled_preview.actions.clone();
            assert_eq!(preview_actions.len(), 2);
            assert_eq!(preview_actions[0].id, "show_menu");
            assert_eq!(preview_actions[1].id, "resume");
            assert!(preview_actions[0].center[0] < preview_actions[1].center[0]);
            for button in &preview_actions {
                let [bx, by] = button.center;
                let [bw, bh] = button.size;
                assert!(bx - bw / 2. >= 0. && bx + bw / 2. <= w as f32);
                assert!(by - bh / 2. >= 0. && by + bh / 2. <= h as f32);
                assert!(
                    by > h as f32 * 0.7,
                    "preview button should sit at bottom-right"
                );
            }
            for layer in settled_preview
                .layers
                .iter()
                .filter(|l| l.sort_key >= i32::MAX - 32)
            {
                assert!(layer.clip_rect.is_none());
            }

            // Dragging again hides the two preview buttons.
            assert!(ui.begin_at_progress(&s, 2));
            assert!(!ui.scrub_previewing());
            let redrag = ui.present_at(&s, vp, HostTime::from_millis(2700));
            assert!(redrag.actions.is_empty());
            assert!(ui.end_drag(&mut s, 2, false));
            let preview_again = ui.present_at(&s, vp, HostTime::from_millis(3000));
            assert_eq!(preview_again.actions.len(), 2);
            let show_menu_center = preview_again.actions[0].center;

            // Clicking "Show UI" smoothly restores the full pause menu with 3 buttons.
            assert_eq!(ui.press_at(&s, show_menu_center), Some(OverlayHit::Handled));
            assert!(!ui.scrub_previewing());
            let mid_restore = ui.present_at(&s, vp, HostTime::from_millis(3100));
            assert!(
                mid_restore
                    .layers
                    .iter()
                    .any(|l| l.sort_key < i32::MAX - 32)
            );
            let settled_menu = ui.present_at(&s, vp, HostTime::from_millis(3400));
            assert_eq!(settled_menu.actions.len(), 3);
            for layer in settled_menu
                .layers
                .iter()
                .filter(|l| l.sort_key >= i32::MAX - 32)
            {
                assert!(layer.clip_rect.is_none());
            }
        }
    }
}

#[test]
fn resume_from_scrub_preview_skips_menu_exit_and_fades_elements_into_countdown() {
    use playless_draw::ShaderId;

    for theme in [UiThemeId::Nocturne, UiThemeId::Protocol] {
        for countdown in [true, false] {
            let mut ui = Overlay::default();
            ui.set_theme(theme);
            let mut s = player(false);
            s.set_practice(true);
            s.set_resume_countdown(countdown);
            let vp = viewport();
            s.clock_mut().set_time(MusicTime::from_millis(1200));
            s.tick(HostTime::ZERO, &[], vp);
            s.pause();

            ui.present_at(&s, vp, HostTime::from_millis(1800));
            assert!(ui.begin_at_progress(&s, 7));
            ui.present_at(&s, vp, HostTime::from_millis(2100));
            assert!(ui.end_drag(&mut s, 7, false));

            let preview = ui.present_at(&s, vp, HostTime::from_millis(2400));
            assert_eq!(preview.actions.len(), 2);
            let resume_center = preview.actions[1].center;
            assert_eq!(
                ui.press_at(&s, resume_center),
                Some(OverlayHit::Action(SessionAction::Resume))
            );

            let resume_now = HostTime::from_millis(2400);
            s.dispatch(SessionAction::Resume, resume_now);
            assert_eq!(
                s.phase(),
                if countdown {
                    SessionPhase::Countdown
                } else {
                    SessionPhase::Playing
                }
            );
            // Frame at dt=0 captures the outgoing scrub preview (record + buttons).
            s.tick(resume_now, &[], vp);
            let start = ui.present_at(&s, vp, resume_now);
            assert!(!start.effects.iter().any(|e| e.shader == ShaderId::SHUTTER));

            // Mid-exit (95ms): record and buttons uniformly fade out without Protocol's shutter
            // wipe or Nocturne's full-screen INK menu backdrop.
            let mid_now = HostTime::from_millis(2495);
            s.tick(mid_now, &[], vp);
            let mid = ui.present_at(&s, vp, mid_now);
            assert!(
                !mid.effects.iter().any(|e| e.shader == ShaderId::SHUTTER),
                "resume from scrub preview must skip Protocol shutter exit"
            );
            let full_screen_exits = mid
                .layers
                .iter()
                .filter(|l| l.sort_key >= i32::MAX - 30)
                .flat_map(|l| &l.quads)
                .filter(|q| q.size[0] >= 950. && q.size[1] >= 530.)
                .count();
            assert_eq!(
                full_screen_exits, 0,
                "resume from scrub preview must not flash a full-screen menu backdrop"
            );
            // Fading record/button meshes remain visible above the chart at partial alpha.
            let max_fade_alpha = mid
                .layers
                .iter()
                .filter(|l| l.sort_key >= i32::MAX - 28)
                .flat_map(|l| &l.meshes)
                .flat_map(|m| &m.vertices)
                .map(|v| v.color[3])
                .fold(0.0_f32, f32::max);
            assert!(
                max_fade_alpha > 0.05 && max_fade_alpha < 0.95,
                "expected partial fade alpha for record+buttons, got {max_fade_alpha}"
            );
            if countdown {
                assert!(
                    mid.layers
                        .iter()
                        .flat_map(|l| &l.texts)
                        .any(|t| t.text == "3"),
                    "countdown should run concurrently with scrub preview fade-out"
                );
            }

            // After 190ms, outgoing elements have completely faded out.
            let done_now = HostTime::from_millis(2600);
            s.tick(done_now, &[], vp);
            let done = ui.present_at(&s, vp, done_now);
            if !countdown {
                assert!(std::ptr::eq(done, s.frame_packet()));
            }
        }
    }
}

#[test]
fn phigros_intro_and_outro_match_phizone_spec() {
    let json = r#"{
        "META":{"RPEVersion":170,"name":"IntroOutro","offset":0,"duration":4.0},
        "BPMList":[{"startTime":[0,0,1],"bpm":60.0}],
        "judgeLineList":[{
            "notes":[{"type":1,"startTime":[0,0,1],"endTime":[0,0,1],"positionX":0.0,"above":1}],
            "eventLayers":[{
                "alphaEvents":[{"startTime":[0,0,1],"endTime":[4,0,1],"start":255,"end":255}]
            }]
        }]
    }"#;
    let mode = mode_from_rpe(
        json,
        PhigrosConfig {
            autoplay: true,
            duration_sec: Some(4.0),
            ..Default::default()
        },
    );
    let mut s = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    let vp = viewport();
    s.play();
    assert_eq!(s.render_time(), MusicTime::from_millis(-1000));

    // At t = -500ms (halfway through 1s intro): pause is blocked, no notes judged, HUD slides in.
    s.clock_mut().set_time(MusicTime::from_millis(-500));
    let intro_tick = s.tick(HostTime::ZERO, &[], vp);
    assert!(!intro_tick.finished);
    assert!(intro_tick.audio_triggers.is_empty());
    assert_eq!(s.mode().counts(), (0, 0, 0, 0));
    s.pause();
    assert!(
        s.is_playing(),
        "pausing must be blocked during the 1s intro"
    );
    assert!(s.frame_packet().actions.is_empty());

    // Verify HUD upper/lower slide-in positions and line alpha at u = 0.5.
    let slide_dist = (100.0_f32 / 1350.0) * 960.0;
    let rem = 0.5_f32.powi(3);
    let expected_upper_dy = -slide_dist * rem;
    let expected_lower_dy = slide_dist * rem;
    let title_text = s
        .frame_packet()
        .layers
        .iter()
        .flat_map(|l| &l.texts)
        .find(|t| t.text == "IntroOutro")
        .unwrap();
    let ui_scale = (540.0_f32 / 1080.0).min(960.0 / 1440.0);
    let rest_title_y = 540.0 - 50.0 * ui_scale;
    assert!((title_text.pos[1] - (rest_title_y + expected_lower_dy)).abs() < 0.1);
    let score_text = s
        .frame_packet()
        .layers
        .iter()
        .flat_map(|l| &l.texts)
        .find(|t| t.text == "0000000")
        .unwrap();
    let rest_score_y = 59.5 * ui_scale;
    assert!((score_text.pos[1] - (rest_score_y + expected_upper_dy)).abs() < 0.1);
    let line_layer = s
        .frame_packet()
        .layers
        .iter()
        .find(|l| l.sort_key == 2000)
        .unwrap();
    let line_alpha = line_layer
        .quads
        .first()
        .map(|q| q.color[3])
        .or_else(|| line_layer.meshes.first().and_then(|m| m.vertices.first()).map(|v| v.color[3]))
        .unwrap();
    assert!((line_alpha - std::f32::consts::FRAC_PI_4.sin()).abs() < 0.02);

    // At t = duration: chart does not finish yet; enters 1s outro, pause blocked.
    let dur_ms = (s.mode().duration_sec() * 1000.0).round() as i64;
    s.clock_mut().set_time(MusicTime::from_millis(dur_ms));
    assert!(!s.tick(HostTime::ZERO, &[], vp).finished);
    s.clock_mut().set_time(MusicTime::from_millis(dur_ms + 500));
    let outro_tick = s.tick(HostTime::ZERO, &[], vp);
    assert!(!outro_tick.finished);
    s.pause();
    assert!(
        s.is_playing(),
        "pausing must be blocked during the 1s outro"
    );
    assert!(s.frame_packet().actions.is_empty());

    // At u = 0.5 into outro: Cubic.easeIn -> y shifted by ±slide_dist * 0.5^3, Sine.easeIn alpha.
    let outro_title = s
        .frame_packet()
        .layers
        .iter()
        .flat_map(|l| &l.texts)
        .find(|t| t.text == "IntroOutro")
        .unwrap();
    assert!((outro_title.pos[1] - (rest_title_y + slide_dist * 0.125)).abs() < 0.1);
    let outro_layer = s
        .frame_packet()
        .layers
        .iter()
        .find(|l| l.sort_key == 2000)
        .unwrap();
    let outro_alpha = outro_layer
        .quads
        .first()
        .map(|q| q.color[3])
        .or_else(|| outro_layer.meshes.first().and_then(|m| m.vertices.first()).map(|v| v.color[3]))
        .unwrap();
    assert!((outro_alpha - std::f32::consts::FRAC_PI_4.cos()).abs() < 0.02);

    // At t = duration + 1s: finishes and transitions to Finished.
    s.clock_mut()
        .set_time(MusicTime::from_millis(dur_ms + 1000));
    assert!(s.tick(HostTime::ZERO, &[], vp).finished);
    assert_eq!(s.phase(), SessionPhase::Finished);
}

#[test]
fn attached_hud_hides_immediately_on_outro_when_displaced() {
    let chart = r#"{
        "META":{"RPEVersion":170,"name":"Attached","offset":0,"duration":3.0},
        "BPMList":[{"startTime":[0,0,1],"bpm":120.0}],
        "judgeLineList":[{"attachUI":"name","notes":[],"eventLayers":[{
            "moveYEvents":[{"startTime":[0,0,1],"endTime":[6,0,1],"start":120,"end":120}]
        }]}]
    }"#;
    let mode = mode_from_rpe(
        chart,
        PhigrosConfig {
            autoplay: true,
            duration_sec: Some(3.0),
            ..Default::default()
        },
    );
    let mut s = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    let vp = viewport();
    s.play();
    let dur_ms = (s.mode().duration_sec() * 1000.0).round() as i64;
    s.clock_mut().set_time(MusicTime::from_millis(dur_ms + 200));
    s.tick(HostTime::ZERO, &[], vp);
    let has_title = s
        .frame_packet()
        .layers
        .iter()
        .flat_map(|l| &l.texts)
        .any(|t| t.text == "Attached");
    assert!(
        !has_title,
        "displaced attachUI HUD must hide immediately on outro"
    );
}

#[test]
fn shutter_and_resume_follow_host_time_without_changing_the_chart() {
    use playless_draw::{FontId, ShaderId};
    let mut ui = Overlay::default();
    ui.set_theme(UiThemeId::Protocol);
    let mut session = player(false);
    let vp = viewport();
    session.clock_mut().set_time(MusicTime::from_millis(1500));
    session.tick(HostTime::ZERO, &[], vp);
    session.pause();
    let chart = session.frame_packet().clone();
    ui.present_at(&session, vp, HostTime::ZERO);
    let intro = ui.present_at(&session, vp, HostTime::from_millis(80));
    assert!(intro.effects.iter().any(|e| e.shader == ShaderId::SHUTTER));
    let title = ui.present_at(&session, vp, HostTime::from_millis(250));
    let glitch = title
        .effects
        .iter()
        .find(|e| e.shader == ShaderId::GLITCH)
        .unwrap();
    let (lo, hi) = glitch.target_range;
    let names: Vec<_> = title
        .layers
        .iter()
        .filter(|l| (lo..hi).contains(&l.sort_key))
        .flat_map(|l| &l.texts)
        .map(|t| t.text.as_str())
        .collect();
    assert_eq!(names, ["PAUSED"]);
    let now = HostTime::from_millis(1800);
    let resume = ui
        .present_at(&session, vp, now)
        .actions
        .last()
        .unwrap()
        .center;
    assert_eq!(
        ui.press_at(&session, resume),
        Some(OverlayHit::Action(SessionAction::Resume))
    );
    session.dispatch(SessionAction::Resume, now);
    for (dt, digit) in [
        (0, "3"),
        (95, "3"),
        (190, "3"),
        (999, "3"),
        (1000, "2"),
        (1999, "2"),
        (2000, "1"),
        (2999, "1"),
    ] {
        let time = HostTime::from_millis(1800 + dt);
        session.tick(time, &[], vp);
        let packet = ui.present_at(&session, vp, time);
        assert!(packet.actions.is_empty());
        let wipe = packet
            .effects
            .iter()
            .find(|e| e.shader == ShaderId::SHUTTER);
        assert_eq!(wipe.is_some(), dt > 0 && dt < 190);
        assert!(
            packet
                .layers
                .iter()
                .filter(|l| l.sort_key == i32::MAX - 31)
                .flat_map(|l| &l.texts)
                .any(|t| t.font == FontId::PROTOCOL_DISPLAY && t.text == digit)
        );
        assert_eq!(session.frame_packet().effects, chart.effects);
        assert_eq!(session.render_time(), MusicTime::from_millis(1500));
    }
    let end = HostTime::from_millis(4800);
    session.tick(end, &[], vp);
    assert!(std::ptr::eq(
        ui.present_at(&session, vp, end),
        session.frame_packet()
    ));
}

#[test]
fn score_lands_exactly_and_reserves_space_for_the_result_arrows() {
    let mut ui = Overlay::default();
    ui.set_theme(UiThemeId::Protocol);
    let mut session = player(true);
    let end = MusicTime::from_secs_f64(session.mode().finish_sec() + 0.1);
    session.clock_mut().set_time(end);
    session.tick(HostTime::ZERO, &[], viewport());
    for (w, h) in [
        (320, 800),
        (390, 844),
        (820, 768),
        (1024, 768),
        (2520, 1080),
    ] {
        let vp = ViewportMetrics::from_physical(w, h);
        let menu = ui.present(&session, vp);
        let score = menu
            .layers
            .iter()
            .flat_map(|l| &l.texts)
            .find(|t| t.text == "1000000")
            .unwrap();
        let max_width = score.max_width.unwrap();
        let button = menu.actions.last().unwrap();
        let edge = button.center[0] + button.size[0] * 0.5;
        assert!(score.pos[0] + max_width < edge - 0.08 * w as f32);
        assert!(menu.effects.is_empty());
    }
}

#[test]
fn mixed_cjk_metadata_keeps_theme_fonts_and_supports_hot_switching() {
    use playless_draw::FontId;
    let chart = r#"{
        "META":{"RPEVersion":170,"name":"Rrhar'il 望影の方舟Six","composer":"测试作曲家","level":"AT Lv.16","offset":0,"duration":4.0},
        "BPMList":[{"startTime":[0,0,1],"bpm":120.0}],
        "judgeLineList":[{"notes":[],"eventLayers":[]}]
    }"#;
    let mode = mode_from_rpe(chart, PhigrosConfig::default());
    let mut s = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    let vp = viewport();
    s.play();
    s.clock_mut().set_time(MusicTime::from_millis(1200));
    s.tick(HostTime::ZERO, &[], vp);
    s.pause();

    let mut ui = Overlay::default();
    ui.set_build_stamp(Some("v0.1.0-dev · 2026-12-19 01:00 · test".to_string()));

    let nocturne = ui.present(&s, vp);
    assert!(
        nocturne
            .layers
            .iter()
            .flat_map(|l| &l.texts)
            .any(|t| t.font == FontId::NOCTURNE_UI && t.text.contains("望影の方舟Six"))
    );

    ui.set_theme(UiThemeId::Protocol);
    let protocol = ui.present(&s, vp);
    let texts: Vec<_> = protocol.layers.iter().flat_map(|l| &l.texts).collect();
    assert!(
        texts
            .iter()
            .any(|t| t.font == FontId::PROTOCOL_DISPLAY && t.text.contains("望影の方舟Six"))
    );
    assert!(
        texts
            .iter()
            .any(|t| t.font == FontId::PROTOCOL_BODY && t.text.contains("测试作曲家"))
    );
    assert!(
        texts
            .iter()
            .any(|t| t.font == FontId::PROTOCOL_BODY && t.text.contains("v0.1.0-dev"))
    );
}

#[test]
fn live_recorded_replay_reproduces_exact_timing_and_drag_flick_outcome() {
    use playless_core::{MonotonicClock, RealDuration};
    use playless_input::{PointerId, PointerPhase};

    let chart = r#"{
        "META": {"name": "live-replay", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "notes": [
                {"type": 1, "startTime": [0, 1, 2], "endTime": [0, 1, 2], "positionX": 0, "above": 1},
                {"type": 4, "startTime": [0, 4, 5], "endTime": [0, 4, 5], "positionX": -250, "above": 1},
                {"type": 3, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    }"#;

    let cfg = PhigrosConfig {
        autoplay: false,
        dpi: 460.0,
        ..Default::default()
    };
    let cal = CalibrationConfig {
        audio_latency: RealDuration::from_millis(25),
        display_latency: RealDuration::from_millis(10),
        input_offset: RealDuration::from_millis(5),
        ..Default::default()
    };
    let vp = ViewportMetrics::from_physical(2556, 1179);
    let mode = mode_from_rpe(chart, cfg.clone());
    let mut live = Session::new(mode, MonotonicClock::new(MusicTime::ZERO), cal);
    live.play();
    // Anchor clock at host=0 (music=0 -> start_time is -1.0s, let's seek to 0 for clean timing).
    live.seek_with_viewport(MusicTime::ZERO, vp);
    live.play();
    live.tick(HostTime::from_millis(0), &[], vp);

    let mk_ptr = |id: u64, phase: PointerPhase, host_ms: i64, x: f32| RawInputEvent {
        device: InputDeviceId(1),
        host_time: HostTime::from_millis(host_ms),
        kind: RawInputKind::Pointer {
            id: PointerId(id),
            phase,
            pos_px: [x, 590.0],
            pos_norm: [x / 2556.0, 590.0 / 1179.0],
        },
    };

    // With audio_latency=25ms, input_offset=5ms, input music_time = host_time - 30ms.
    // Tap at 500ms -> tap at host=550ms -> music_time=520ms (+20ms late Perfect).
    // Drag at 800ms -> Down at host=780ms (music=750ms), then continuous swipe through Flick at 1000ms.
    let mut swipe_events = vec![
        mk_ptr(1, PointerPhase::Down, 550, 1278.0),
        mk_ptr(1, PointerPhase::Up, 560, 1278.0),
        mk_ptr(2, PointerPhase::Down, 780, 900.0),
    ];
    for i in 1..=25 {
        swipe_events.push(mk_ptr(
            2,
            PointerPhase::Move,
            780 + i * 8,
            900.0 + (i as f32) * 30.0,
        ));
    }
    swipe_events.push(mk_ptr(2, PointerPhase::Up, 988, 1650.0));

    let mut ev_idx = 0;
    for frame in 1..=160 {
        let host_ms = frame * 16;
        let start = ev_idx;
        while ev_idx < swipe_events.len()
            && swipe_events[ev_idx].host_time <= HostTime::from_millis(host_ms)
        {
            ev_idx += 1;
        }
        live.tick(
            HostTime::from_millis(host_ms),
            &swipe_events[start..ev_idx],
            vp,
        );
    }

    let live_res = live.mode().play_result();
    assert_eq!(
        (live_res.perfect, live_res.good, live_res.bad, live_res.miss),
        (3, 0, 0, 0)
    );
    assert!(live.recorded_event_count() == swipe_events.len());

    let encoded = live
        .build_replay([9u8; 32], Some(460.0), false, 0, 0)
        .encode_bytes()
        .unwrap();
    let decoded = ReplayFile::decode_bytes(&encoded).unwrap();
    assert_eq!(decoded.header.viewport_px, Some([2556, 1179]));
    assert_eq!(decoded.header.dpi, Some(460.0));
    // Verify exact calibrated tap time: 550 - 25 - 5 = 520ms.
    assert_eq!(decoded.events[0].music_time, MusicTime::from_millis(520));

    // Replay at a completely different frame cadence (30 FPS, zero calibration offsets).
    let replay_mode = mode_from_rpe(chart, cfg);
    let mut replay_session = Session::new(
        replay_mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    replay_session.load_replay(decoded).unwrap();
    replay_session.play();
    for frame in 0..=80 {
        let t_ms = frame * 33;
        replay_session
            .clock_mut()
            .set_time(MusicTime::from_millis(t_ms));
        replay_session.tick(HostTime::from_millis(t_ms), &[], vp);
    }

    let replay_res = replay_session.mode().play_result();
    assert_eq!(replay_res.score, live_res.score);
    assert_eq!(replay_res.perfect, live_res.perfect);
    assert_eq!(replay_res.good, live_res.good);
    assert_eq!(replay_res.bad, live_res.bad);
    assert_eq!(replay_res.miss, live_res.miss);
    assert!((replay_res.std_dev_ms - live_res.std_dev_ms).abs() < 1e-6);
}

#[test]
fn native_recording_replays_original_steps_contacts_and_score_after_seek() {
    use playless_input::{PointerId, PointerPhase};
    use playless_mode_phigros::{PhigrosConfig as NativeCfg, PhigrosMode as NativeMode, RawContactSnapshot};

    let events_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../playless-pzc/fixtures/events.json");
    let events_src = std::fs::read_to_string(&events_path).expect("read events.json fixture");
    let create = || {
        let mode = NativeMode::from_json_str(
            &events_src,
            NativeCfg {
                challenge_mode: true,
                ..Default::default()
            },
        )
        .unwrap();
        Session::new(
            mode,
            ManualClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        )
    };
    let mut live = create();
    live.play();
    for ms in [0, 1800, 1850, 1900, 1950, 2000, 2050, 2100, 5100] {
        let vp = if ms < 1850 {
            viewport()
        } else {
            ViewportMetrics::from_physical(1600, 900)
        };
        live.clock_mut().set_time(MusicTime::from_millis(ms));
        let mut inputs = Vec::new();
        if ms == 2000 || ms == 2050 {
            inputs.push(RawInputEvent {
                device: InputDeviceId(7),
                host_time: HostTime::from_millis(ms),
                kind: RawInputKind::Pointer {
                    id: PointerId(42),
                    phase: if ms == 2000 {
                        PointerPhase::Down
                    } else {
                        PointerPhase::Up
                    },
                    pos_px: [800., 450.],
                    pos_norm: [0.5, 0.5],
                },
            });
        }
        live.mode_mut()
            .push_raw_contact_snapshot(RawContactSnapshot {
                time_ns: ms * 1_000_000,
                present: if inputs.is_empty() {
                    vec![]
                } else {
                    vec![(7, 42)]
                },
            });
        live.tick(HostTime::from_millis(ms), &inputs, vp);
    }
    assert!(live.is_finished());
    let file = live.build_replay([0; 32], Some(96.), true, 0, 0);
    assert_eq!(file.metadata.format_id, "pzc/1");
    assert_eq!(file.metadata.rule_revision, live.mode().rule_revision());
    assert_eq!(file.metadata.frames.len(), 9);
    assert_eq!(file.metadata.frames[5].contacts[0].present, vec![(7, 42)]);
    assert!(file.metadata.frames[7].contacts[0].present.is_empty());
    assert_eq!(file.metadata.frames[0].viewport_px, [960, 540]);
    assert_eq!(file.metadata.frames[5].viewport_px, [1600, 900]);
    assert_eq!(file.metadata.final_chart_score, Some(1_005_000));
    let mut file = ReplayFile::decode_bytes(&file.encode_bytes().unwrap()).unwrap();
    let mut playback = create();
    let mut wrong = file.clone();
    wrong.header.chart_hash[0] ^= 1;
    assert!(playback.load_replay(wrong).is_err());
    let mut wrong = file.clone();
    wrong.metadata.rule_revision.push_str("-other");
    assert!(playback.load_replay(wrong).is_err());
    assert!(!playback.is_replay_active());
    file.metadata.final_chart_score = Some(-1); // Never trust a stored result.
    playback.load_replay(file).unwrap();
    playback.play();
    let vp = ViewportMetrics::from_physical(480, 800);
    playback.clock_mut().set_time(MusicTime::from_millis(2200));
    playback.tick(HostTime::ZERO, &[], vp);
    assert_eq!(
        playback.mode().judge.judgement_log,
        live.mode().judge.judgement_log
    );
    playback.seek_with_viewport(MusicTime::from_millis(1900), vp);
    assert!(playback.mode().judge.judgement_log.is_empty());
    playback.seek_with_viewport(MusicTime::from_millis(2200), vp);
    assert_eq!(
        playback.mode().judge.judgement_log,
        live.mode().judge.judgement_log
    );
    assert_eq!(playback.mode().chart_score(), 1_005_000);
}
