use super::*;
use crate::rpe_compat::{PhigrosConfig, PhigrosMode};
use playless_core::HostTime;
use playless_input::{InputDeviceId, PointerId, PointerPhase::*};
use playless_mode_api::{GameMode, StepContext};
use serde_json::json;

fn mode(kinds: &[u8]) -> PhigrosMode {
    let notes: Vec<_> = kinds
        .iter()
        .map(|&kind| {
            json!({
                "type": kind, "startTime": [1,0,1], "endTime": [if kind==2 {2} else {1},0,1],
                "positionX": 0, "above": 1
            })
        })
        .collect();
    let chart = json!({
        "META":{"name":"input","RPEVersion":170,"offset":0},
        "BPMList":[{"startTime":[0,0,1],"bpm":60}],
        "judgeLineList":[{"notes":notes}]
    });
    PhigrosMode::from_rpe_json(&chart.to_string(), None, PhigrosConfig::default()).unwrap()
}

fn touch(ms: i64, phase: PointerPhase, dx: f32) -> TimestampedInput {
    TimestampedInput {
        device: InputDeviceId(1),
        host_time: HostTime::from_millis(ms),
        music_time: MusicTime::from_millis(ms),
        kind: RawInputKind::Pointer {
            id: PointerId(1),
            phase,
            pos_px: [900. + dx, 500.],
            pos_norm: [0.5 + dx / 1800., 0.5],
        },
    }
}

fn step(m: &mut PhigrosMode, ms: i64, events: &[TimestampedInput]) {
    m.step(
        &StepContext {
            music_time: MusicTime::from_millis(ms),
            judge_time: MusicTime::from_millis(ms),
            playback_rate: 1.0,
            viewport: ViewportMetrics::from_physical(1800, 1000),
        },
        events,
    );
}

#[test]
fn batched_moves_and_lift_preserve_one_swipe() {
    let input = [
        touch(992, Down, 0.),
        touch(1000, Move, 20.),
        touch(1008, Move, 40.),
        touch(1009, Up, 40.),
    ];
    for split in 0..=input.len() {
        let mut m = mode(&[3, 3]);
        if split > 0 {
            step(
                &mut m,
                input[split - 1].music_time.as_nanos() / 1_000_000,
                &input[..split],
            );
        }
        step(&mut m, 1200, &input[split..]);
        assert_eq!(m.counts(), (1, 0, 0, 1), "split at {split}");
    }
}

#[test]
fn flick_expires_uses_endpoint_and_obeys_open_window() {
    for (t, x, perfect) in [
        (800, 20., 0),
        (860, 20., 0),
        (861, 20., 1),
        (1120, 20., 1),
        (1139, 20., 1),
        (1140, 20., 0),
        (1000, 300., 0),
    ] {
        let mut m = mode(&[3]);
        step(&mut m, 1155, &[touch(t - 8, Down, 0.), touch(t, Move, x)]);
        assert_eq!(m.counts(), (perfect, 0, 0, 1 - perfect), "t={t}, x={x}");
    }
    let mut m = mode(&[3]);
    step(
        &mut m,
        1200,
        &[
            touch(992, Down, 0.),
            touch(1000, Move, 25.),
            touch(1000, Move, 340.),
        ],
    );
    assert_eq!(m.counts(), (0, 0, 0, 1));
}

#[test]
fn flick_stops_reverses_and_preserves_short_vector_rule() {
    for (x1, x2, n) in [(20., 0., 2), (8., 16., 2), (20., 40., 1), (1., 2., 0)] {
        let mut m = mode(&[3, 3]);
        step(
            &mut m,
            1200,
            &[
                touch(980, Down, 0.),
                touch(988, Move, x1),
                touch(996, Move, x2),
            ],
        );
        assert_eq!(m.counts(), (n, 0, 0, 2 - n));
    }
    let mut m = mode(&[3, 3]);
    step(
        &mut m,
        1200,
        &[
            touch(880, Down, 0.),
            touch(888, Move, 20.),
            touch(1000, Move, 40.),
        ],
    );
    assert_eq!(m.counts(), (2, 0, 0, 0));
}

#[test]
fn host_time_controls_velocity_and_challenge_padding() {
    let mut m = mode(&[3]);
    let mut mv = touch(1000, Move, 6.);
    mv.host_time = HostTime::from_millis(988);
    m.judge.profile = JudgementProfile::challenge();
    m.judge.last_now_sec = 0.98;
    m.step(
        &StepContext {
            music_time: MusicTime::from_millis(1000),
            judge_time: MusicTime::from_millis(1000),
            playback_rate: 2.,
            viewport: ViewportMetrics::from_physical(1800, 1000),
        },
        &[touch(980, Down, 0.), mv],
    );
    assert_eq!(m.counts(), (1, 0, 0, 0));
    assert!((m.judge.profile.windows().0 - 0.045).abs() < 1e-9);
}

#[test]
fn clock_boundaries_grade_at_sample_and_never_allow_late_bad() {
    for (t, grade) in [
        (780, PhigrosGrade::Miss),
        (781, PhigrosGrade::Bad),
        (820, PhigrosGrade::Bad),
        (920, PhigrosGrade::Good),
        (921, PhigrosGrade::Perfect),
        (1079, PhigrosGrade::Perfect),
        (1080, PhigrosGrade::Good),
        (1180, PhigrosGrade::Miss),
    ] {
        let mut m = mode(&[1]);
        step(&mut m, 1250, &[touch(t, Down, 0.)]);
        assert_eq!(
            m.judge.states[0].phase,
            NotePhase::Completed(grade),
            "t={t}"
        );
        if grade != PhigrosGrade::Miss {
            assert_eq!(m.judge.judgement_log[0].delta_ms, Some((t - 1000) as f64));
        }
    }
    for t in [900, 1100] {
        let mut m = mode(&[4]);
        step(&mut m, 1200, &[touch(t, Down, 0.), touch(t + 1, Up, 0.)]);
        assert_eq!(m.counts(), (1, 0, 0, 0));
    }
}

#[test]
fn hold_regrab_checks_continuous_gap_even_inside_one_render_frame() {
    for gap in [49, 50, 51, 100] {
        let mut m = mode(&[2]);
        step(
            &mut m,
            1900,
            &[
                touch(1077, Down, 0.),
                touch(1203, Up, 0.),
                touch(1203 + gap, Down, 0.),
            ],
        );
        assert_eq!(
            m.counts(),
            if gap <= 50 {
                (1, 0, 0, 0)
            } else {
                (0, 0, 0, 1)
            },
            "gap={gap}"
        );
    }
}

#[test]
fn pause_cancel_and_snapshot_restore_have_distinct_lifecycles() {
    let mut m = mode(&[3]);
    step(&mut m, 995, &[touch(995, Down, 0.)]);
    let bytes = m.snapshot().unwrap();
    m.on_pause();
    step(&mut m, 1200, &[touch(1003, Move, 20.)]);
    assert_eq!(m.counts(), (0, 0, 0, 1));
    m.restore(&bytes).unwrap();
    step(
        &mut m,
        1200,
        &[touch(1003, Move, 20.), touch(1003, Cancel, 20.)],
    );
    assert_eq!(m.counts(), (0, 0, 0, 1));
    m.restore(&bytes).unwrap();
    step(&mut m, 1200, &[touch(1003, Move, 20.)]);
    assert_eq!(m.counts(), (1, 0, 0, 0));
}

#[test]
fn keyboard_repeat_does_not_clear_a_chord_of_flicks() {
    let mut m = mode(&[3, 3]);
    let mut press = touch(1000, Down, 0.);
    press.kind = RawInputKind::Key {
        code: KeyCode::KeyD,
        pressed: true,
    };
    step(&mut m, 1200, &[press, press]);
    assert_eq!(m.counts(), (1, 0, 0, 1));
}

#[test]
fn drag_into_flick_continuous_swipe_hits_at_mobile_dpi() {
    // Drag at t=0.80s, Flick at t=1.00s. Finger holds on Drag and slides continuously
    // across the Flick at iPhone DPI (460) and iPad DPI (264).
    let chart = json!({
        "META": {"name": "drag-flick", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "notes": [
                {"type": 4, "startTime": [0, 4, 5], "endTime": [0, 4, 5], "positionX": -300, "above": 1},
                {"type": 3, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    });
    for dpi in [96.0_f32, 264.0, 460.0] {
        // Case A: slide starts early in time (t=780ms, outside Flick's +-140ms window)
        // and continues smoothly into the Flick window.
        let mut m = PhigrosMode::from_rpe_json(
            &chart.to_string(),
            None,
            PhigrosConfig {
                dpi,
                ..Default::default()
            },
        )
        .unwrap();
        let mut events = vec![touch(760, Down, -300.0)];
        for i in 1..=25 {
            // 8ms steps, +20px per step (25 wu/s > 5u at 460 DPI, |d0| = 0.20 wu > 0.1 wu).
            events.push(touch(760 + i * 8, Move, -300.0 + (i as f32) * 20.0));
        }
        events.push(touch(968, Up, 200.0));
        step(&mut m, 1250, &events);
        assert_eq!(m.counts(), (2, 0, 0, 0), "early time drag->flick dpi={dpi}");

        // Case B: slide starts inside time window (t=900ms) but outside Flick's +-2.1 wu
        // horizontal range (x=-350px = -3.5 wu), then sweeps right across x=0.
        let mut m = PhigrosMode::from_rpe_json(
            &chart.to_string(),
            None,
            PhigrosConfig {
                dpi,
                ..Default::default()
            },
        )
        .unwrap();
        let mut events = vec![touch(780, Down, -350.0)];
        for i in 1..=16 {
            // 8ms steps, +25px per step from -350px to +50px.
            events.push(touch(900 + i * 8, Move, -350.0 + (i as f32) * 25.0));
        }
        step(&mut m, 1250, &events);
        assert_eq!(m.counts(), (2, 0, 0, 0), "horizontal drag->flick dpi={dpi}");
    }
}

#[test]
fn continuous_swipe_consumes_only_one_flick_at_mobile_dpi() {
    let mut m = mode(&[3, 3]);
    m.config.dpi = 460.0;
    m.judge.dpi = 460.0;
    let mut events = vec![touch(940, Down, -280.0)];
    for i in 1..=18 {
        events.push(touch(940 + i * 8, Move, -280.0 + (i as f32) * 25.0));
    }
    step(&mut m, 1250, &events);
    assert_eq!(m.counts(), (1, 0, 0, 1));
}

#[test]
fn fast_swipe_displacement_on_up_matches_flick() {
    // Down -> Up with fast displacement (no intermediate Move).
    let mut m = mode(&[3]);
    m.config.dpi = 460.0;
    m.judge.dpi = 460.0;
    step(
        &mut m,
        1200,
        &[touch(992, Down, 0.0), touch(1000, Up, 25.0)],
    );
    assert_eq!(m.counts(), (1, 0, 0, 0));

    // Held on screen (>33ms), initial Move clamped to 1/60s is below 5u, then Up completes swipe.
    let mut m = mode(&[3]);
    m.config.dpi = 460.0;
    m.judge.dpi = 460.0;
    step(
        &mut m,
        1200,
        &[
            touch(700, Down, 0.0),
            touch(992, Move, 20.0),
            touch(1000, Up, 45.0),
        ],
    );
    assert_eq!(m.counts(), (1, 0, 0, 0));
}

fn step_clocks(
    m: &mut PhigrosMode,
    render_ms: i64,
    judge_ms: i64,
    rate: f64,
    events: &[TimestampedInput],
) {
    m.step(
        &StepContext {
            music_time: MusicTime::from_millis(render_ms),
            judge_time: MusicTime::from_millis(judge_ms),
            playback_rate: rate,
            viewport: ViewportMetrics::from_physical(1800, 1000),
        },
        events,
    );
}

#[test]
fn render_clock_ahead_of_input_clock_keeps_late_window_hits() {
    // Tap at 1000 ms; Standard good half-window is 180 ms. The render clock runs 20 ms
    // ahead of the judgement clock (display lead). A tap at input time 1170 ms is a legal
    // late Good even though the render clock already passed 1180 ms before it was delivered.
    let mut m = mode(&[1]);
    step_clocks(&mut m, 1190, 1170, 1.0, &[]);
    step_clocks(
        &mut m,
        1206,
        1186,
        1.0,
        &[touch(1170, Down, 0.), touch(1171, Up, 0.)],
    );
    step_clocks(&mut m, 1300, 1280, 1.0, &[]);
    assert_eq!(m.counts(), (0, 1, 0, 0));
}

#[test]
fn outcome_is_independent_of_frame_cadence_and_render_lead() {
    let events = [touch(1170, Down, 0.), touch(1171, Up, 0.)];
    let run = |lead: i64, frames: &[i64]| {
        let mut m = mode(&[1]);
        let mut fed = false;
        for &judge in frames {
            let batch: &[TimestampedInput] = if !fed && judge >= 1171 {
                fed = true;
                &events
            } else {
                &[]
            };
            step_clocks(&mut m, judge + lead, judge, 1.0, batch);
        }
        (m.counts(), m.judge.judgement_log.clone())
    };
    let frames_a = [1100, 1175, 1300];
    let frames_b = [1050, 1120, 1175, 1179, 1181, 1200, 1300];
    let base = run(0, &frames_a);
    for lead in [-30, 0, 20, 60] {
        for frames in [&frames_a[..], &frames_b[..]] {
            let got = run(lead, frames);
            assert_eq!(got.0, base.0, "lead={lead}");
            assert_eq!(got.0, (0, 1, 0, 0));
        }
    }
}

#[test]
fn hit_windows_are_real_time_under_playback_rate() {
    // 150 ms real-time late at 2.0x = 300 ms of chart time: inside the 180 ms real-time Good window.
    let mut m = mode(&[1]);
    step_clocks(&mut m, 1300, 1300, 2.0, &[touch(1300, Down, 0.), touch(1301, Up, 0.)]);
    step_clocks(&mut m, 1500, 1500, 2.0, &[]);
    assert_eq!(m.counts(), (0, 1, 0, 0));
    // 250 ms real-time late at 2.0x (500 ms chart) is outside it.
    let mut m = mode(&[1]);
    step_clocks(&mut m, 1500, 1500, 2.0, &[touch(1500, Down, 0.), touch(1501, Up, 0.)]);
    step_clocks(&mut m, 1700, 1700, 2.0, &[]);
    assert_eq!(m.counts().1, 0);
}

#[test]
fn lipschitz_drag_sweep_catches_phase_locked_spinning_line_and_keeps_true_dead_zone() {
    // 180 deg per 120 Hz tick (21,600 deg/s = 60 rev/s): every discrete tick sits at 0 deg
    // (vertical line? No, 90 deg -> horizontal? Use start=90, end=90+21600 over 1s so every
    // 120 Hz tick sees 90 deg mod 180!). With finger at (900, 50) (4.5 wu straight above center
    // (900, 500)), a 90 deg line has dx = |dy| = 4.5 wu > 2.1 wu on EVERY 120 Hz tick!
    // Continuous Lipschitz bisection catches the sweep at 0 deg / 180 deg between ticks.
    let locked_chart = json!({
        "META": {"name": "locked-spin", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "eventLayers": [{
                "rotateEvents": [{"startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 90.0, "end": 43290.0, "easingType": 1}]
            }],
            "notes": [
                {"type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    });
    let mut m = PhigrosMode::from_rpe_json(&locked_chart.to_string(), None, PhigrosConfig::default())
        .unwrap();
    let finger_down = TimestampedInput {
        device: InputDeviceId(1),
        host_time: HostTime::from_millis(850),
        music_time: MusicTime::from_millis(850),
        kind: RawInputKind::Pointer {
            id: PointerId(1),
            phase: Down,
            pos_px: [900.0, 50.0],
            pos_norm: [0.5, 0.05],
        },
    };
    step(&mut m, 1200, &[finger_down]);
    assert_eq!(m.counts(), (1, 0, 0, 0), "phase-locked spinning Drag must hit");

    // Static 90 deg line at center (900, 500): true geometric dead zone for finger at (900, 50).
    let static_chart = json!({
        "META": {"name": "static-90", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "eventLayers": [{
                "rotateEvents": [{"startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 90.0, "end": 90.0, "easingType": 1}]
            }],
            "notes": [
                {"type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    });
    let mut m2 = PhigrosMode::from_rpe_json(&static_chart.to_string(), None, PhigrosConfig::default())
        .unwrap();
    step(&mut m2, 1200, &[finger_down]);
    assert_eq!(m2.counts(), (0, 0, 0, 1), "true geometric dead zone must still miss");

    // Parent-child rotating Drag: parent stays fixed at center while spinning phase-locked 180 deg/tick,
    // child inherits rotation with local offset so it sweeps past finger between ticks.
    let child_chart = json!({
        "META": {"name": "parent-spin", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [
            {
                "father": -1,
                "eventLayers": [{
                    "rotateEvents": [{"startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 90.0, "end": 43290.0, "easingType": 1}]
                }],
                "notes": []
            },
            {
                "father": 0,
                "rotateWithFather": true,
                "eventLayers": [{
                    "moveYEvents": [{"startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 100.0, "end": 100.0, "easingType": 1}]
                }],
                "notes": [
                    {"type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
                ]
            }
        ]
    });
    let mut m3 = PhigrosMode::from_rpe_json(&child_chart.to_string(), None, PhigrosConfig::default())
        .unwrap();
    step(&mut m3, 1200, &[finger_down]);
    assert_eq!(m3.counts(), (1, 0, 0, 0), "parent-child phase-locked Drag must hit");
}

#[test]
fn lipschitz_drag_sweep_handles_non_linear_easings_and_frame_cadence() {
    // OutElastic / InOutBack fast sweep that crosses only briefly between 120 Hz ticks.
    // A 1-beat linear move of 9999 deg at 129.61296 BPM also hits exact 180 deg/tick lock-in!
    let chart = json!({
        "META": {"name": "bpm-lock", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 129.61296129612962}],
        "judgeLineList": [{
            "eventLayers": [{
                "rotateEvents": [
                    {"startTime": [2, 0, 1], "endTime": [3, 0, 1], "start": 90.0, "end": 10089.0, "easingType": 1}
                ]
            }],
            "notes": [
                {"type": 4, "startTime": [2, 1, 2], "endTime": [2, 1, 2], "positionX": 0, "above": 1}
            ]
        }]
    });
    let down = TimestampedInput {
        device: InputDeviceId(1),
        host_time: HostTime::from_millis(900),
        music_time: MusicTime::from_millis(900),
        kind: RawInputKind::Pointer {
            id: PointerId(1),
            phase: Down,
            pos_px: [900.0, 50.0],
            pos_norm: [0.5, 0.05],
        },
    };
    for step_ms in [8_i64, 16, 33, 400] {
        let mut m = PhigrosMode::from_rpe_json(&chart.to_string(), None, PhigrosConfig::default())
            .unwrap();
        let mut fed = false;
        let mut t = 800_i64;
        while t <= 1600 {
            let batch: &[TimestampedInput] = if !fed && t >= 900 {
                fed = true;
                std::slice::from_ref(&down)
            } else {
                &[]
            };
            step(&mut m, t, batch);
            t += step_ms;
        }
        if t < 1600 {
            step(&mut m, 1600, &[]);
        }
        assert_eq!(m.counts(), (1, 0, 0, 0), "step_ms={step_ms}");
    }
}

#[test]
fn lipschitz_drag_sweep_respects_noise_block_and_window_edge() {
    // Blocked finger must not sweep-hit a spinning Drag.
    let chart = json!({
        "META": {"name": "blocked-spin", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "eventLayers": [{
                "rotateEvents": [{"startTime": [0, 0, 1], "endTime": [2, 0, 1], "start": 90.0, "end": 43290.0, "easingType": 1}]
            }],
            "notes": [
                {"type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    });
    let mut m =
        PhigrosMode::from_rpe_json(&chart.to_string(), None, PhigrosConfig::default()).unwrap();
    m.chart
        .noise_blocks
        .push(crate::rpe_compat::ir::NoiseBlockIr {
            enable_sec: 0.0,
            disable_sec: 2.0,
            center_wu: [0.0, -4.5],
            size_wu: [4.0, 4.0],
            rot_rad: 0.0,
            is_subtract: false,
        });
    let down = TimestampedInput {
        device: InputDeviceId(1),
        host_time: HostTime::from_millis(850),
        music_time: MusicTime::from_millis(850),
        kind: RawInputKind::Pointer {
            id: PointerId(1),
            phase: Down,
            pos_px: [900.0, 50.0],
            pos_norm: [0.5, 0.05],
        },
    };
    step(&mut m, 1200, &[down]);
    assert_eq!(m.counts(), (0, 0, 0, 1), "blocked finger must stay blocked");

    // Fast linear sweep strictly inside [0.999, 1.001] (between 120 Hz ticks 1.000 and 1.00833):
    // line stays at 90 deg everywhere except a brief jump to 0 deg during [1.002, 1.005].
    let pulse = json!({
        "META": {"name": "subtick-pulse", "RPEVersion": 170, "offset": 0},
        "BPMList": [{"startTime": [0, 0, 1], "bpm": 60}],
        "judgeLineList": [{
            "eventLayers": [{
                "rotateEvents": [
                    {"startTime": [0, 0, 1], "endTime": [1, 2, 1000], "start": 90.0, "end": 90.0, "easingType": 1},
                    {"startTime": [1, 2, 1000], "endTime": [1, 5, 1000], "start": 0.0, "end": 0.0, "easingType": 1},
                    {"startTime": [1, 5, 1000], "endTime": [2, 0, 1], "start": 90.0, "end": 90.0, "easingType": 1}
                ]
            }],
            "notes": [
                {"type": 4, "startTime": [1, 0, 1], "endTime": [1, 0, 1], "positionX": 0, "above": 1}
            ]
        }]
    });
    let mut mp = PhigrosMode::from_rpe_json(&pulse.to_string(), None, PhigrosConfig::default())
        .unwrap();
    step(&mut mp, 1200, &[down]);
    assert_eq!(mp.counts(), (1, 0, 0, 0), "sub-tick breakpoint pulse must hit");
}