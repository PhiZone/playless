//! Comprehensive acceptance tests for PhiZone 0.1.0 native Phigros judgement,
//! continuous Drag sweep, gates, hooks/score/signals, path text, and multi-FPS determinism.

use std::path::PathBuf;

use crate::pzc::ast::{PathOrient, PathOverflow, TextAlignSpec};
use crate::pzc::geometry::EvalPath;
use playless_core::{HostTime, MusicTime};
use playless_draw::{FramePacket, ShaderId};
use playless_input::{InputDeviceId, PointerId, PointerPhase, RawInputKind, TimestampedInput};
use playless_mode_api::{EvalContext, GameMode, StepContext, ViewportMetrics};

use crate::judge::RawContactSnapshot;
use crate::mode::{PhigrosConfig, PhigrosMode};
use crate::render::layout_text_on_path;
use crate::rules::{JudgementProfile, PhigrosGrade};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_example_str(name: &str) -> String {
    let p = repo_root()
        .join("crates")
        .join("playless-pzc")
        .join("fixtures")
        .join(name);
    std::fs::read_to_string(&p).expect("read fixture")
}

fn ptr_event(
    t_sec: f64,
    id: u64,
    phase: PointerPhase,
    stage_x: f64,
    stage_y: f64,
) -> TimestampedInput {
    // Assumes 1920x1080 16:9 full-screen stage (1 du = 1 px, center = (960, 540)).
    let px = [(960.0 + stage_x) as f32, (540.0 + stage_y) as f32];
    let t_ns = (t_sec * 1e9).round() as i64;
    TimestampedInput {
        device: InputDeviceId(0),
        host_time: HostTime::from_nanos(t_ns.max(0)),
        music_time: MusicTime::from_nanos(t_ns),
        kind: RawInputKind::Pointer {
            id: PointerId(id),
            phase,
            pos_px: px,
            pos_norm: [px[0] / 1920.0, px[1] / 1080.0],
        },
    }
}

fn run_manual_sim(
    mode: &mut PhigrosMode,
    inputs: &[TimestampedInput],
    end_sec: f64,
    fps: u32,
) -> Vec<playless_mode_api::AudioTrigger> {
    let vp = ViewportMetrics::from_physical(1920, 1080);
    let mut all_audio = Vec::new();
    let total_frames = (end_sec * fps as f64).ceil() as usize;
    let mut cursor = 0usize;
    let mut sorted = inputs.to_vec();
    sorted.sort_by_key(|e| e.music_time);

    for frame in 0..=total_frames {
        let t_ns = ((frame as f64 / fps as f64) * 1e9).round() as i64;
        let start_idx = cursor;
        while cursor < sorted.len() && sorted[cursor].music_time.as_nanos() <= t_ns {
            cursor += 1;
        }
        let ctx = StepContext::new(MusicTime::from_nanos(t_ns), 1.0, vp);
        let out = mode.step(&ctx, &sorted[start_idx..cursor]);
        all_audio.extend(out.audio_triggers);
    }
    all_audio
}

#[test]
fn basic_example_perfect_miss_bad_early_release_and_seek_retry() {
    let src = load_example_str("basic.json");
    let vp = ViewportMetrics::from_physical(1920, 1080);

    // 1. Perfect manual play: Tap at (-180, 160) @ 1.6s, Hold at (180, 160) @ 1.6s..2.4s => 1,000,000!
    let mut mode = PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
    let inputs = vec![
        ptr_event(1.600, 1, PointerPhase::Down, -180.0, 160.0),
        ptr_event(1.600, 2, PointerPhase::Down, 180.0, 160.0),
        ptr_event(1.650, 1, PointerPhase::Up, -180.0, 160.0),
        ptr_event(2.400, 2, PointerPhase::Up, 180.0, 160.0),
    ];
    let audio = run_manual_sim(&mut mode, &inputs, 3.0, 60);
    assert_eq!(mode.judge.perfect, 2);
    assert_eq!(mode.judge.base_score, 1_000_000);
    assert_eq!(mode.judge.chart_score, 1_000_000);
    // Tap fires once, Hold fires ONCE on head confirm (never twice at tail settle!).
    assert_eq!(audio.len(), 2);

    // 2. Empty input => both Miss, score 0, zero hitsounds.
    let mut mode_empty =
        PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
    let audio_empty = run_manual_sim(&mut mode_empty, &[], 3.0, 60);
    assert_eq!(mode_empty.judge.miss, 2);
    assert_eq!(mode_empty.judge.base_score, 0);
    assert!(audio_empty.is_empty());

    // 3. Early Hold release (> 50ms gap) => Hold Miss; <= 50ms recovery => Hold Perfect!
    let mut mode_drop =
        PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
    let inputs_drop = vec![
        ptr_event(1.600, 1, PointerPhase::Down, -180.0, 160.0),
        ptr_event(1.600, 2, PointerPhase::Down, 180.0, 160.0),
        ptr_event(1.700, 2, PointerPhase::Up, 180.0, 160.0),
        ptr_event(1.760, 2, PointerPhase::Down, 180.0, 160.0), // 60ms missing > 50ms grace -> Miss!
        ptr_event(2.400, 2, PointerPhase::Up, 180.0, 160.0),
    ];
    run_manual_sim(&mut mode_drop, &inputs_drop, 3.0, 120);
    assert_eq!(mode_drop.judge.perfect, 1);
    assert_eq!(mode_drop.judge.miss, 1);

    let mut mode_grace =
        PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
    let inputs_grace = vec![
        ptr_event(1.600, 1, PointerPhase::Down, -180.0, 160.0),
        ptr_event(1.600, 2, PointerPhase::Down, 180.0, 160.0),
        ptr_event(1.700, 2, PointerPhase::Up, 180.0, 160.0),
        ptr_event(1.745, 2, PointerPhase::Down, 180.0, 160.0), // 45ms <= 50ms -> survives!
        ptr_event(2.400, 2, PointerPhase::Up, 180.0, 160.0),
    ];
    run_manual_sim(&mut mode_grace, &inputs_grace, 3.0, 120);
    assert_eq!(mode_grace.judge.perfect, 2);

    // 4. Snapshot/restore & restart consistency.
    let snap = mode.snapshot().unwrap();
    mode.restart(MusicTime::ZERO);
    assert_eq!(mode.judge.perfect, 0);
    mode.restore(&snap).unwrap();
    assert_eq!(mode.judge.perfect, 2);
    let mut pkt = FramePacket::default();
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.0),
            viewport: vp,
        },
        &mut pkt,
    );
    assert!(!pkt.layers.is_empty());
}

#[test]
fn drag_continuous_sweep_hits_2ms_window_between_120hz_ticks_and_respects_controls() {
    let src = load_example_str("drag.json");

    // 1. Exact spec scenario: stationary finger at stage center (0,0) held from 0.85s to 1.2s.
    // Circle sweeps x=-432 at 1.000s to +432 at 1.008s (radius 108); covers center only during [1.003s, 1.005s]!
    let inputs = vec![
        ptr_event(0.850, 1, PointerPhase::Down, 0.0, 0.0),
        ptr_event(1.200, 1, PointerPhase::Up, 0.0, 0.0),
    ];
    let mut mode = PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
    run_manual_sim(&mut mode, &inputs, 1.5, 60);
    assert_eq!(mode.judge.perfect, 1, "2ms continuous sweep must hit!");
    assert_eq!(mode.judge.miss, 0);

    // 2. Multi-FPS parity: 30, 60, 144 FPS all get exact same event log & score!
    for fps in [30, 60, 144] {
        let mut m =
            PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();
        run_manual_sim(&mut m, &inputs, 1.5, fps);
        assert_eq!(m.judge.perfect, 1, "fps={fps}");
        assert_eq!(m.judge.chart_score, 1_000_000, "fps={fps}");
    }

    // 3. Control A: change `hit.at` to `hitTime` (freezes disc at x=-432 at t=1.0s) => Miss!
    let frozen_src = src.replace(
        r#""hit": { "phases": { "drag": { "shape": "disc" } } }"#,
        r#""hit": { "at": "hitTime", "phases": { "drag": { "shape": "disc" } } }"#,
    );
    let mut m_frozen =
        PhigrosMode::from_json_str(&frozen_src, PhigrosConfig::default()).unwrap();
    run_manual_sim(&mut m_frozen, &inputs, 1.5, 60);
    assert_eq!(m_frozen.judge.miss, 1, "hitTime freeze must Miss");

    // 4. Control B: remove custom `hit` (uses standard infinite band, half-width 2.1*108=226.8du) => Perfect!
    let std_band_src = src.replace(
        r#", "hit": { "phases": { "drag": { "shape": "disc" } } }"#,
        "",
    );
    let mut m_band =
        PhigrosMode::from_json_str(&std_band_src, PhigrosConfig::default()).unwrap();
    run_manual_sim(&mut m_band, &inputs, 1.5, 60);
    assert_eq!(
        m_band.judge.perfect, 1,
        "standard band continuous sweep must hit"
    );

    // 5. Control C: step teleport from -432 to +432 (no intermediate coverage!) => Miss!
    let step_src = src.replace(
        r#"{ "at": 1, "value": -432 },"#,
        r#"{ "at": 1, "value": -432, "ease": "step" },"#,
    );
    let mut m_step =
        PhigrosMode::from_json_str(&step_src, PhigrosConfig::default()).unwrap();
    run_manual_sim(&mut m_step, &inputs, 1.5, 60);
    assert_eq!(m_step.judge.miss, 1, "step teleport must NOT fabricate hit");

    // 6. Control D: gate denying drag during [1.002, 1.006) blocks the 2ms sweep => Miss!
    //    Gate starting at 1.006s leaves earlier hit intact => Perfect!
    let with_gate_blocking = src.replace(
        "\n}",
        r#",
  "rules": {
    "gates": [{
      "id": "g",
      "region": { "shape": "disc", "space": "stage" },
      "start": { "audioNs": 1002000000 },
      "end": { "audioNs": 1006000000 },
      "deny": ["drag"],
      "release": "onExit"
    }]
  }
}"#,
    );
    let mut m_blk =
        PhigrosMode::from_json_str(&with_gate_blocking, PhigrosConfig::default())
            .unwrap();
    run_manual_sim(&mut m_blk, &inputs, 1.5, 60);
    assert_eq!(
        m_blk.judge.miss, 1,
        "gate over [1.002, 1.006) must block sweep"
    );

    let with_gate_late = src.replace(
        "\n}",
        r#",
  "rules": {
    "gates": [{
      "id": "g",
      "region": { "shape": "disc", "space": "stage" },
      "start": { "audioNs": 1006000000 },
      "end": { "audioNs": 1010000000 },
      "deny": ["drag"],
      "release": "onExit"
    }]
  }
}"#,
    );
    let mut m_late =
        PhigrosMode::from_json_str(&with_gate_late, PhigrosConfig::default()).unwrap();
    run_manual_sim(&mut m_late, &inputs, 1.5, 60);
    assert_eq!(
        m_late.judge.perfect, 1,
        "late gate at 1.006s must not undo earlier sweep hit"
    );
}

#[test]
fn events_example_hooks_score_signals_and_effect_params_match_spec_table() {
    let src = load_example_str("events.json");
    let vp = ViewportMetrics::from_physical(1920, 1080);

    let mut cfg = PhigrosConfig::default();
    cfg.render
        .assets
        .shaders
        .insert("grayFx".to_string(), ShaderId::GRAYSCALE);
    cfg.render
        .assets
        .shaders
        .insert("flashFx".to_string(), ShaderId(100));
    let mut mode = PhigrosMode::from_json_str(&src, cfg.clone()).unwrap();

    // Check 0.5s: grayscale starts with factor=0, flash unseen (count=0, age=0).
    let mut pkt = FramePacket::default();
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(0.5),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 1);
    assert_eq!(pkt.effects[0].shader, ShaderId::GRAYSCALE);
    assert!((pkt.effects[0].params[0] - 0.0).abs() < 1e-6);

    // Check 1.0s: beat 2 static event fires flash (count=1, grayscale factor=1, flash amount=1).
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.0),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 2);
    assert!((pkt.effects[0].params[0] - 1.0).abs() < 1e-6);
    assert_eq!(pkt.effects[1].shader, ShaderId(100));
    assert!((pkt.effects[1].params[0] - 1.0).abs() < 1e-6);
    // tint is #FF0000FF at slot 4..8!
    assert_eq!(&pkt.effects[1].params[4..8], &[1.0, 0.0, 0.0, 1.0]);

    // Check 1.125s: age=0.125 => amount=0.5.
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.125),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 2);
    assert!((pkt.effects[1].params[0] - 0.5).abs() < 1e-6);

    // Check 1.25s: flash disabled, grayscale still active; 1.5s: both inactive.
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.25),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 1);
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.5),
            viewport: vp,
        },
        &mut pkt,
    );
    assert!(pkt.effects.is_empty());

    // Hit Tap at 2.0s => Perfect => baseScore=1,000,000, bonus=5000, chartScore=1,005,000, flash count=2!
    let perfect_inputs = vec![
        ptr_event(2.000, 1, PointerPhase::Down, 0.0, 0.0),
        ptr_event(2.050, 1, PointerPhase::Up, 0.0, 0.0),
    ];
    run_manual_sim(&mut mode, &perfect_inputs, 2.2, 60);
    assert_eq!(mode.judge.base_score, 1_000_000);
    assert_eq!(mode.judge.chart_score, 1_005_000);
    assert_eq!(mode.summary().unwrap().chart_score, Some(1_005_000));

    // At 2.125s: flash amount=0.5, params[0..8] == [0.5, 0, 0, 0, 1, 0, 0, 1]!
    mode.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(2.125),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 1);
    assert_eq!(
        &pkt.effects[0].params[0..8],
        &[0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    );

    // Repeated build_frame never double-counts bonus or signals!
    for _ in 0..5 {
        mode.build_frame(
            &EvalContext {
                music_time: MusicTime::from_secs_f64(2.125),
                viewport: vp,
            },
            &mut pkt,
        );
    }
    assert_eq!(mode.judge.chart_score, 1_005_000);
    assert_eq!(mode.judge.emitted_signals.len(), 1);

    // Good hit (120ms early = 1.880s) => baseScore=685,000, bonus=0, chartScore=685,000, no 2nd flash!
    let mut mode_good = PhigrosMode::from_json_str(&src, cfg.clone()).unwrap();
    let good_inputs = vec![
        ptr_event(1.880, 1, PointerPhase::Down, 0.0, 0.0),
        ptr_event(1.920, 1, PointerPhase::Up, 0.0, 0.0),
    ];
    run_manual_sim(&mut mode_good, &good_inputs, 2.2, 60);
    assert_eq!(mode_good.judge.good, 1);
    assert_eq!(mode_good.judge.base_score, 685_000);
    assert_eq!(mode_good.judge.chart_score, 685_000);
    assert!(mode_good.judge.emitted_signals.is_empty());

    // Disabling shaders with `fallback: bypass` bypasses all post-fx while preserving signal count and score!
    let mut cfg_no_fx = cfg;
    cfg_no_fx.render.disable_custom_shaders = true;
    let mut mode_no_fx = PhigrosMode::from_json_str(&src, cfg_no_fx).unwrap();
    run_manual_sim(&mut mode_no_fx, &perfect_inputs, 2.2, 60);
    assert_eq!(mode_no_fx.judge.chart_score, 1_005_000);
    assert_eq!(mode_no_fx.judge.emitted_signals.len(), 1);
    mode_no_fx.build_frame(
        &EvalContext {
            music_time: MusicTime::from_secs_f64(1.0),
            viewport: vp,
        },
        &mut pkt,
    );
    assert_eq!(pkt.effects.len(), 0);
}

#[test]
fn reference_section_2_5_judgement_vectors_and_gates() {
    // Single Tap at beat 2 (1.0s @ 120 BPM) at stage center (0, 0).
    let single_tap = |extra_hit: &str| {
        format!(
            r#"{{
              "format":"pzc/1","mode":"phigros/1","music":"s",
              "assets":{{"s":{{"kind":"audio","path":"a.wav"}}}},
              "timing":{{"tempo":120}},
              "nodes":[{{"id":"t","kind":"note","type":"tap","at":{{"beat":2}}{extra_hit}}}]
            }}"#
        )
    };

    // 1. 79ms -> Perfect, 80ms -> Good, 180ms -> Bad, 220ms -> no match (becomes Miss).
    for (early_ms, expected) in [
        (79.0, PhigrosGrade::Perfect),
        (80.0, PhigrosGrade::Good),
        (180.0, PhigrosGrade::Bad),
        (220.0, PhigrosGrade::Miss),
    ] {
        let mut m =
            PhigrosMode::from_json_str(&single_tap(""), PhigrosConfig::default())
                .unwrap();
        let inputs = vec![
            ptr_event(1.0 - early_ms / 1000.0, 1, PointerPhase::Down, 0.0, 0.0),
            ptr_event(
                1.0 - early_ms / 1000.0 + 0.01,
                1,
                PointerPhase::Up,
                0.0,
                0.0,
            ),
        ];
        run_manual_sim(&mut m, &inputs, 1.5, 60);
        assert_eq!(
            m.judge.judgement_log[0].grade, expected,
            "early_ms={early_ms}"
        );
    }

    // 2. Lateral distance 1.4 wu: B' = 220 - (1.4 - 0.9)*40 = 200ms.
    //    200ms -> Bad, 201ms -> no match (Miss). Exactly 1.9 wu -> open edge outside (Miss).
    //    Use 1600x1000 stage (`design: [1600, 1000]`) so 1 wu = 100 px and 1.4 wu = 140 px, 1.9 wu = 190 px are exact in f32!
    let single_tap_1000 = r#"{
        "format":"pzc/1","mode":"phigros/1","music":"s",
        "stage":{"design":[1600,1000]},
        "assets":{"s":{"kind":"audio","path":"a.wav"}},
        "timing":{"tempo":120},
        "nodes":[{"id":"t","kind":"note","type":"tap","at":{"beat":2}}]
    }"#;
    let vp1000 = ViewportMetrics::from_physical(1600, 1000);
    for (wu_x, early_ms, expected) in [
        (1.4_f64, 200.0_f64, PhigrosGrade::Bad),
        (1.4_f64, 201.0_f64, PhigrosGrade::Miss),
        (1.9_f64, 0.0_f64, PhigrosGrade::Miss),
    ] {
        let mut m =
            PhigrosMode::from_json_str(single_tap_1000, PhigrosConfig::default())
                .unwrap();
        let px_x = (800.0 + wu_x * 100.0) as f32;
        let t_dn = ((1.0 - early_ms / 1000.0) * 1e9).round() as i64;
        let t_up = t_dn + 10_000_000;
        let dn = TimestampedInput {
            device: InputDeviceId(0),
            host_time: HostTime::from_nanos(t_dn),
            music_time: MusicTime::from_nanos(t_dn),
            kind: RawInputKind::Pointer {
                id: PointerId(1),
                phase: PointerPhase::Down,
                pos_px: [px_x, 500.0],
                pos_norm: [px_x / 1600.0, 0.5],
            },
        };
        let up = TimestampedInput {
            device: InputDeviceId(0),
            host_time: HostTime::from_nanos(t_up),
            music_time: MusicTime::from_nanos(t_up),
            kind: RawInputKind::Pointer {
                id: PointerId(1),
                phase: PointerPhase::Up,
                pos_px: [px_x, 500.0],
                pos_norm: [px_x / 1600.0, 0.5],
            },
        };
        m.step(
            &StepContext::new(MusicTime::from_nanos(t_dn), 1.0, vp1000),
            &[dn],
        );
        m.step(
            &StepContext::new(MusicTime::from_nanos(t_up), 1.0, vp1000),
            &[up],
        );
        m.step(
            &StepContext::new(MusicTime::from_secs_f64(1.5), 1.0, vp1000),
            &[],
        );
        assert_eq!(
            m.judge.judgement_log[0].grade, expected,
            "wu={wu_x}, early={early_ms}"
        );
    }

    // 3. Width extension `hit.transform.scale = [2, 1]` at x = 3 wu (d = 1.5, B' = 196ms):
    //    205ms early -> Miss; 195ms early -> Bad; and tie-break with closer unscaled Tap at 1.4 wu favors closer Tap!
    let tie_chart = r#"{
        "format":"pzc/1","mode":"phigros/1","music":"s",
        "assets":{"s":{"kind":"audio","path":"a.wav"}},
        "timing":{"tempo":120},
        "nodes":[
            {"id":"a","kind":"note","type":"tap","at":{"beat":2},"transform":{"position":[0,0]}},
            {"id":"b","kind":"note","type":"tap","at":{"beat":2},"transform":{"position":[367.2,0]},"hit":{"transform":{"scale":[2,1]}}}
        ]
    }"#;
    // Touch at x = 1.4 * 108 = 151.2 du: dist to A = 1.4 wu, dist to B = |151.2 - 367.2|/108 = 2.0 wu (scaled d=1.0).
    // Tie-break uses ACTUAL landing distance => A (1.4) beats B (2.0)!
    let mut m_tie =
        PhigrosMode::from_json_str(tie_chart, PhigrosConfig::default()).unwrap();
    let inputs_tie = vec![
        ptr_event(1.0, 1, PointerPhase::Down, 151.2, 0.0),
        ptr_event(1.02, 1, PointerPhase::Up, 151.2, 0.0),
    ];
    run_manual_sim(&mut m_tie, &inputs_tie, 1.5, 60);
    let a_ev = m_tie
        .judge
        .judgement_log
        .iter()
        .find(|e| e.note_id == "a")
        .unwrap();
    let b_ev = m_tie
        .judge
        .judgement_log
        .iter()
        .find(|e| e.note_id == "b")
        .unwrap();
    assert_eq!(a_ev.grade, PhigrosGrade::Perfect);
    assert_eq!(b_ev.grade, PhigrosGrade::Miss);

    // 4. 60 Hz Challenge mode windows: q ~ 8.333ms, P ~ 48.333ms, F ~ 84.583ms.
    let mut chal = JudgementProfile::challenge();
    for _ in 0..10 {
        chal.record_frame_dt(1.0 / 60.0);
    }
    let (p, g, b, d, f) = chal.windows();
    assert!((p - (0.04 + 1.0 / 120.0)).abs() < 1e-6);
    assert!((g - (0.09 + 1.0 / 120.0)).abs() < 1e-6);
    assert!((b - (0.14 + 1.0 / 120.0)).abs() < 1e-6);
    assert!((d - 0.10).abs() < 1e-6);
    assert!((f - 1.75 * p).abs() < 1e-6);

    // 5. `onAbsent` vs `onLift` when pointer ID 1 lifts and is immediately reused in the next snapshot!
    let make_gate_chart = |release: &str| {
        format!(
            r#"{{
              "format":"pzc/1","mode":"phigros/1","music":"s",
              "assets":{{"s":{{"kind":"audio","path":"a.wav"}}}},
              "timing":{{"tempo":120}},
              "shapes":{{"box":{{"kind":"rect","size":[200,200]}}}},
              "nodes":[{{"id":"t","kind":"note","type":"tap","at":{{"beat":4}}}}],
              "rules":{{
                "gates":[{{
                  "id":"g","region":{{"shape":"box"}},
                  "start":{{"beat":0}},"end":{{"beat":2}},
                  "deny":["press"],"release":"{release}"
                }}]
              }}
            }}"#
        )
    };
    let vp = ViewportMetrics::from_physical(1920, 1080);
    for (release, expect_hit) in [("onLift", true), ("onAbsent", false)] {
        let mut m = PhigrosMode::from_json_str(
            &make_gate_chart(release),
            PhigrosConfig::default(),
        )
        .unwrap();
        // t=0.5s: pointer 1 presses inside box -> captured by gate!
        let d1 = ptr_event(0.5, 1, PointerPhase::Down, 0.0, 0.0);
        m.push_raw_contact_snapshot(RawContactSnapshot {
            time_ns: 500_000_000,
            present: vec![(0, 1)],
        });
        m.step(
            &StepContext::new(MusicTime::from_secs_f64(0.5), 1.0, vp),
            &[d1],
        );

        // A live pointer and its gate locks must survive JSON checkpoints.
        let saved = m.snapshot().expect("checkpoint with active contacts");
        m.restart(MusicTime::ZERO);
        m.restore(&saved).unwrap();
        assert_eq!(m.snapshot().unwrap(), saved);

        // t=1.5s (gate expired at beat 2 = 1.0s): pointer 1 lifts (still in snapshot!)
        let u1 = ptr_event(1.5, 1, PointerPhase::Up, 0.0, 0.0);
        m.push_raw_contact_snapshot(RawContactSnapshot {
            time_ns: 1_500_000_000,
            present: vec![(0, 1)],
        });
        m.step(
            &StepContext::new(MusicTime::from_secs_f64(1.5), 1.0, vp),
            &[u1],
        );

        // t=2.0s (beat 4): pointer 1 immediately reuses ID 1 without an intervening absent snapshot!
        let d2 = ptr_event(2.0, 1, PointerPhase::Down, 0.0, 0.0);
        m.push_raw_contact_snapshot(RawContactSnapshot {
            time_ns: 2_000_000_000,
            present: vec![(0, 1)],
        });
        m.step(
            &StepContext::new(MusicTime::from_secs_f64(2.0), 1.0, vp),
            &[d2],
        );

        m.step(
            &StepContext::new(MusicTime::from_secs_f64(2.5), 1.0, vp),
            &[],
        );
        if expect_hit {
            assert_eq!(
                m.judge.perfect, 1,
                "release={release} should unlock on lift"
            );
        } else {
            assert_eq!(
                m.judge.miss, 1,
                "release={release} should stay locked until absent snapshot"
            );
        }
    }
}

#[test]
fn motion_dynamic_aspect_stationary_finger_produces_zero_false_flicks_and_path_text_coords() {
    // 1. Dynamic aspect shrinking in `motion.json` with a Flick note and stationary finger => NO false Flick!
    let flick_motion =
        load_example_str("motion.json").replace(r#""type": "tap""#, r#""type": "flick""#);
    let mut m =
        PhigrosMode::from_json_str(&flick_motion, PhigrosConfig::default()).unwrap();
    // Hold stationary at (0, 0) from 0.0s to 2.5s while aspect smoothly narrows from 16:9 to 4:3!
    let inputs = vec![
        ptr_event(0.1, 1, PointerPhase::Down, 0.0, 0.0),
        ptr_event(1.0, 1, PointerPhase::Move, 0.0, 0.0),
        ptr_event(1.25, 1, PointerPhase::Move, 0.0, 0.0),
        ptr_event(2.0, 1, PointerPhase::Up, 0.0, 0.0),
    ];
    run_manual_sim(&mut m, &inputs, 2.5, 60);
    assert_eq!(
        m.judge.miss, 1,
        "stationary finger during dynamic aspect change must NOT trigger false Flick"
    );

    // 2. Spec Section 7 path text checkpoint: baseline (0,0)->(100,0), startOffset=10, endOffset=10,
    //    baseline=-4, align=center, two 20-du clusters "A","B" => (40, -4), (60, -4); reversed => (60, 4), (40, 4)!
    let path = EvalPath::build(
        [0.0, 0.0],
        &[(None, [100.0, 0.0])],
        false,
        crate::pzc::FillRule::NonZero,
        crate::pzc::EdgeKind::Closed,
    );
    let fwd = layout_text_on_path(
        &[("A", 20.0), ("B", 20.0)],
        &path,
        10.0,
        10.0,
        -4.0,
        false,
        PathOrient::Tangent,
        PathOverflow::Clip,
        TextAlignSpec::Center,
    );
    assert_eq!(fwd.len(), 2);
    assert!((fwd[0].1[0] - 40.0).abs() < 1e-9 && (fwd[0].1[1] - (-4.0)).abs() < 1e-9);
    assert!((fwd[1].1[0] - 60.0).abs() < 1e-9 && (fwd[1].1[1] - (-4.0)).abs() < 1e-9);

    let rev = layout_text_on_path(
        &[("A", 20.0), ("B", 20.0)],
        &path,
        10.0,
        10.0,
        -4.0,
        true,
        PathOrient::Tangent,
        PathOverflow::Clip,
        TextAlignSpec::Center,
    );
    assert_eq!(rev.len(), 2);
    assert!((rev[0].1[0] - 60.0).abs() < 1e-9 && (rev[0].1[1] - 4.0).abs() < 1e-9);
    assert!((rev[1].1[0] - 40.0).abs() < 1e-9 && (rev[1].1[1] - 4.0).abs() < 1e-9);
}

#[test]
fn shared_example_multitouch_hole_gate_and_reward_hook() {
    let src = load_example_str("shared.json");
    let mut m = PhigrosMode::from_json_str(&src, PhigrosConfig::default()).unwrap();

    // Beat 6 = 3.0s:
    // - Finger 1 at (-450, 120): note `a` landing at (-360, 120), scale=[1.5,1], dx=90 < 1.5*1.9*108 => Perfect + 5000 bonus + lit=true!
    // - Finger 2 at (0, 120): inside hole of `vars.frame`, NOT locked by gate -> starts Hold `b`, holds until beat 8 (4.0s) => Perfect!
    let inputs = vec![
        ptr_event(3.000, 1, PointerPhase::Down, -450.0, 120.0),
        ptr_event(3.000, 2, PointerPhase::Down, 0.0, 120.0),
        ptr_event(3.050, 1, PointerPhase::Up, -450.0, 120.0),
        ptr_event(4.000, 2, PointerPhase::Up, 0.0, 120.0),
    ];
    run_manual_sim(&mut m, &inputs, 4.5, 60);
    assert_eq!(m.judge.perfect, 2);
    assert_eq!(m.judge.base_score, 1_000_000);
    assert_eq!(m.judge.chart_score, 1_005_000);
    assert_eq!(
        m.judge.state.get("lit"),
        Some(&crate::pzc::StateValue::Bool(true))
    );
}

#[test]
fn native_checkpoint_restores_held_keys_and_audio_deduplication() {
    use playless_input::KeyCode;
    let events_src = load_example_str("events.json");
    let mut mode = PhigrosMode::from_json_str(&events_src, PhigrosConfig::default()).unwrap();
    let ctx = StepContext::new(
        MusicTime::from_millis(2000),
        1.0,
        ViewportMetrics::from_physical(960, 540),
    );
    let mut input = ptr_event(2.0, 1, PointerPhase::Down, 0., 0.);
    input.kind = RawInputKind::Key {
        code: KeyCode::KeyA,
        pressed: true,
    };
    mode.step(&ctx, &[input]);
    let before = mode.snapshot().unwrap();
    mode.restart(MusicTime::ZERO);
    mode.restore(&before).unwrap();
    let restored = mode.judge.snapshot();
    assert_eq!(restored.held_keys, vec![KeyCode::KeyA]);
    assert_eq!(restored.emitted_audio_keys.len(), 1);
    assert_eq!(mode.snapshot().unwrap(), before);
}

#[test]
fn native_clip_slices_note_uv_and_hold_body_without_changing_judgement() {
    let json = r#"{
        "format":"pzc/1","mode":"phigros/1","music":"song",
        "assets":{"song":{"kind":"audio","path":"song.wav"}},
        "timing":{"tempo":120},
        "shapes":{"cut":{"kind":"strip","axis":"x","halfWidth":40}},
        "nodes":[
          {"id":"a","kind":"note","type":"tap","at":{"beat":0},
           "masks":[{"kind":"clip","region":{"shape":"cut","space":"stage"}}]},
          {"id":"b","kind":"note","type":"hold","at":{"beat":0},"until":{"beat":2},
           "masks":[{"kind":"clip","region":{"shape":"cut","space":"stage"}}]}
        ]
    }"#;
    let mut mode = PhigrosMode::from_json_str(json, PhigrosConfig::default()).unwrap();
    mode.config.render.hide_default_hud = true;
    let vp = ViewportMetrics::from_physical(1920, 1080);
    let mut packet = FramePacket::default();
    let stats = mode
        .build_frame_with_stats(
            &EvalContext {
                music_time: MusicTime::ZERO,
                viewport: vp,
            },
            &mut packet,
        )
        .unwrap();
    assert_eq!(stats.unsupported_clips, 0);
    assert!(stats.mesh_count >= 3);
    for mesh in packet.layers.iter().flat_map(|l| &l.meshes) {
        assert!(
            mesh.vertices
                .iter()
                .all(|v| (v.pos[0] - 960.).abs() <= 40.001)
        );
        assert!(mesh.vertices.iter().any(|v| v.uv[0] > 0. && v.uv[0] < 1.));
    }
    // This press is outside the visible strip and inside the default hit area.
    mode.step(
        &StepContext::new(MusicTime::ZERO, 1., vp),
        &[
            ptr_event(0., 1, PointerPhase::Down, 75., 0.),
            ptr_event(0., 2, PointerPhase::Down, 75., 0.),
        ],
    );
    assert_eq!(mode.judge.perfect, 1);
}

#[test]
fn native_mode_patch_preserves_asset_bindings_and_scene_inspectable_picks_and_overlays() {
    use crate::pzc::{ModeSpatialDomain, PhigrosPzcSchema, PzcModeSchema, PzcPatch};
    use playless_draw::{FramePacket, TextureId};
    use playless_mode_api::{OverlayOptions, SceneHitKind, SceneInspectable};

    // 1. ModeSchemaDescriptor exports domain contract cleanly.
    let desc = PhigrosPzcSchema.descriptor();
    assert_eq!(desc.mode_id, "phigros");
    assert_eq!(desc.supported_majors, vec![1]);
    assert!(matches!(
        desc.spatial_domain,
        ModeSpatialDomain::ContinuousAxis { .. }
    ));
    assert!(desc.note_types.iter().any(|n| n.id == "hold" && n.requires_until));

    // 2. Patch preserves uploaded GPU AssetBindings.
    let src = r##"{
        "format": "pzc/1",
        "mode": "phigros/1",
        "music": "bgm",
        "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
        "timing": { "tempo": 120 },
        "shapes": { "box": { "kind": "rect", "size": [200, 100] } },
        "nodes": [
            { "id": "rail", "kind": "group", "transform": { "position": [0, 0] } },
            { "id": "panel", "kind": "shape", "parent": "rail", "geometry": { "shape": "box" }, "fill": "#ffffff80" },
            { "id": "n1", "kind": "note", "parent": "rail", "type": "tap", "at": { "beat": 2 }, "transform": { "position": [0, 0] } }
        ]
    }"##;
    let mut mode = PhigrosMode::from_json_str(
        src,
        PhigrosConfig {
            autoplay: true,
            ..Default::default()
        },
    )
    .expect("load native mode");
    mode.asset_bindings_mut()
        .images
        .insert("custom_tex".to_string(), (TextureId(2042), [512, 512]));

    let patch = PzcPatch::UpsertNode {
        node: serde_json::json!({
            "id": "n1",
            "kind": "note",
            "parent": "rail",
            "type": "tap",
            "at": { "beat": 4 },
            "transform": { "position": [100, 0] }
        }),
    };
    let report = mode.apply_patch(&patch).expect("apply patch");
    assert_eq!(report.touched_nodes, vec!["n1"]);
    assert_eq!(
        mode.config.render.assets.images.get("custom_tex"),
        Some(&(TextureId(2042), [512, 512])),
        "patch must preserve uploaded GPU AssetBindings"
    );

    // 3. Spatial hit_test & overlay emission work on native PZC scenes.
    let vp = crate::mode::viewport_px(1920, 1080);
    let ctx = EvalContext {
        music_time: MusicTime::from_secs_f64(2.0), // Beat 4 @ 120 BPM
        viewport: vp,
    };
    // Center of 1920x1080 is stage (0, 0), covered by `panel` rect [200, 100].
    let hit = mode.hit_test([960.0, 540.0], &ctx).expect("should hit shape");
    assert_eq!(hit.id, "panel");
    assert_eq!(hit.kind, SceneHitKind::Shape);

    let mut packet = FramePacket::default();
    mode.build_overlay(
        &ctx,
        &OverlayOptions {
            selected_ids: vec!["rail".to_string()],
            hovered_id: Some("n1".to_string()),
            show_anchors: true,
            show_hit_regions: true,
            show_gates: true,
            show_safe_frame: true,
            show_bounds: true,
        },
        &mut packet,
    );
    assert!(
        packet
            .layers
            .iter()
            .any(|l| l.sort_key >= crate::depth::SORT_OVERLAY && !l.quads.is_empty()),
        "overlay must emit quads above HUD sort key"
    );
}

#[test]
fn offscreen_line_far_distance_notes_render_when_visible_on_stage() {
    // Verifies stage-space frustum culling when a judge line is positioned far off-screen
    // (`y = +8000 du`) so notes with large positive `note_distance` project onto the visible stage.
    let src = r##"{
        "format": "pzc/1",
        "mode": "phigros/1",
        "music": "bgm",
        "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
        "timing": { "tempo": 120 },
        "scrolls": { "fast": { "unit": "duPerSecond", "speed": 4000 } },
        "nodes": [
            { "id": "rail", "kind": "group", "transform": { "position": [0, 8000] } },
            { "id": "tap_visible", "kind": "note", "parent": "rail", "type": "tap", "at": { "beat": 4 }, "scroll": "fast", "transform": { "position": [0, 0] } },
            { "id": "hold_visible", "kind": "note", "parent": "rail", "type": "hold", "at": { "beat": 4 }, "until": { "beat": [4, 1, 4] }, "scroll": "fast", "transform": { "position": [200, 0] } },
            { "id": "tap_far_offscreen", "kind": "note", "parent": "rail", "type": "tap", "at": { "beat": 30 }, "scroll": "fast", "transform": { "position": [0, 0] } }
        ]
    }"##;
    let mode = PhigrosMode::from_json_str(
        src,
        PhigrosConfig {
            autoplay: true,
            ..Default::default()
        },
    )
    .expect("load offscreen-line chart");

    let vp = crate::mode::viewport_px(1920, 1080);
    let ctx = EvalContext {
        music_time: MusicTime::from_secs_f64(0.0),
        viewport: vp,
    };
    let mut packet = FramePacket::default();
    mode.build_frame(&ctx, &mut packet);

    let tap_quads = packet
        .layers
        .iter()
        .flat_map(|l| l.quads.iter())
        .filter(|q| {
            q.texture == crate::PhigrosTextureSlots::TAP
                || q.texture == crate::PhigrosTextureSlots::TAP_HL
        })
        .count();
    let hold_draws = packet
        .layers
        .iter()
        .flat_map(|l| l.meshes.iter())
        .filter(|m| {
            m.texture == crate::PhigrosTextureSlots::HOLD_BODY
                || m.texture == crate::PhigrosTextureSlots::HOLD_BODY_HL
        })
        .count();

    assert_eq!(
        tap_quads, 1,
        "only the on-stage far-distance tap (y=0) should render while the y=-52000 tap stays culled"
    );
    assert_eq!(
        hold_draws, 1,
        "on-stage far-distance hold crossing stage center must not be culled by local note_distance"
    );
}

#[test]
fn rich_text_node_lowers_all_typography_fields_runs_and_cluster_animator() {
    use playless_draw::{
        FontId, FramePacket, TextAlignMode, TextDirection, TextOrientation, TextOverflow,
        TextWrap, TextWritingMode,
    };

    let src = r##"{
        "format": "pzc/1",
        "mode": "phigros/1",
        "music": "bgm",
        "assets": {
            "bgm": { "kind": "audio", "path": "bgm.wav" },
            "f_main": { "kind": "font", "path": "main.ttf" },
            "f_fb": { "kind": "font", "path": "fb.ttf" }
        },
        "timing": { "tempo": 120 },
        "nodes": [
            {
                "id": "lyric",
                "kind": "text",
                "content": "AB\nCD",
                "box": [240, 120],
                "style": {
                    "font": "f_main",
                    "fallback": ["f_fb"],
                    "size": 40,
                    "tracking": 4,
                    "lineHeight": 1.35,
                    "language": "ja",
                    "direction": "rtl",
                    "writingMode": "verticalRL",
                    "orientation": "upright",
                    "align": "justify",
                    "anchor": [0.5, 0.0],
                    "wrap": "grapheme",
                    "overflow": "ellipsis",
                    "axes": { "wght": 700 },
                    "features": { "tnum": 1 },
                    "color": "#ffffffff",
                    "stroke": { "color": "#000000ff", "width": 3 }
                },
                "runs": [
                    {
                        "range": [0, 2],
                        "style": {
                            "font": "f_fb",
                            "size": 50,
                            "color": "#ff0000ff",
                            "stroke": { "color": "#00ff00ff", "width": 2 }
                        }
                    }
                ]
            }
        ],
        "animators": [
            {
                "id": "wave",
                "target": { "ids": ["lyric"] },
                "sample": "cluster",
                "ops": [
                    { "channel": "look.offset", "op": "add", "value": { "type": "vec2", "value": [0, 10] } }
                ]
            }
        ]
    }"##;

    let mut mode = PhigrosMode::from_json_str(
        src,
        PhigrosConfig {
            autoplay: true,
            ..Default::default()
        },
    )
    .expect("compile rich text chart");
    mode.config.render.hide_default_hud = true;
    mode.asset_bindings_mut()
        .fonts
        .insert("f_main".to_string(), FontId(100));
    mode.asset_bindings_mut()
        .fonts
        .insert("f_fb".to_string(), FontId(101));

    let vp = crate::mode::viewport_px(1350, 900);
    let mut pkt = FramePacket::default();
    mode.build_frame_with_stats(
        &EvalContext {
            music_time: MusicTime::ZERO,
            viewport: vp,
        },
        &mut pkt,
    )
    .expect("build_frame_with_stats must succeed");

    let texts: Vec<_> = pkt.layers.iter().flat_map(|l| &l.texts).collect();
    assert_eq!(texts.len(), 1, "rich text with runs + cluster anim must emit 1 unified TextDraw");
    let td = texts[0];
    assert_eq!(td.font, FontId(100));
    assert_eq!(td.anchor, [0.5, 0.0]);
    let typo = td.typography.as_deref().expect("typography payload present");
    assert_eq!(typo.fallback_fonts, vec![FontId(101)]);
    assert_eq!(typo.line_height, Some(1.35));
    assert!(typo.tracking_px > 0.0);
    assert_eq!(typo.language.as_deref(), Some("ja"));
    assert_eq!(typo.direction, TextDirection::Rtl);
    assert_eq!(typo.writing_mode, TextWritingMode::VerticalRl);
    assert_eq!(typo.orientation, TextOrientation::Upright);
    assert_eq!(typo.align_mode, Some(TextAlignMode::Justify));
    assert_eq!(typo.wrap, TextWrap::Grapheme);
    assert_eq!(typo.overflow, TextOverflow::Ellipsis);
    assert!(typo.box_size.is_some());
    assert_eq!(typo.axes, vec![(*b"wght", 700.0)]);
    assert_eq!(typo.features, vec![(*b"tnum", 1)]);
    assert!(typo.stroke.is_some());
    assert_eq!(typo.spans.len(), 1);
    assert_eq!(typo.spans[0].font, Some(FontId(101)));
    assert!(typo.spans[0].stroke.is_some());
    assert_eq!(typo.cluster_transforms.len(), 5, "AB\\nCD has 5 grapheme clusters");
    assert!(typo.cluster_transforms[0].offset[1].abs() > 1.0);
}
