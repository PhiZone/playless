pub mod animated;
pub mod judgement;
pub mod outcome;
pub mod replay;
pub mod rng;

pub use animated::{SmoothedValue, TimingStats};
pub use judgement::{HitGrade, JudgementWindows, ScoreTracker};
pub use outcome::{
    OutcomeLog, ResolvedOutcome, StateCheckpoint, restore_and_seek, run_replay_prepass,
};
pub use replay::{
    REPLAY_MAGIC, REPLAY_VERSION, ReplayCursor, ReplayError, ReplayFile, ReplayFrame, ReplayHeader,
    ReplayMetadata, compute_chart_hash,
};
pub use rng::PlaylessRng;

#[cfg(test)]
mod tests {
    use playless_core::{HostTime, MeterMap, MusicTime, MusicalTimeline, RealDuration, TempoMap};
    use playless_draw::FramePacket;
    use playless_input::{
        InputDeviceId, KeyCode, PointerId, PointerPhase, RawInputKind, TimestampedInput,
    };
    use playless_mode_api::{
        EvalContext, GameMode, ModeError, ModeInfo, StepContext, StepOutput, ViewportMetrics,
    };

    use super::*;

    #[test]
    fn rng_sequence_is_deterministic() {
        let mut a = PlaylessRng::from_seed(0xDEAD_BEEF_CAFE_BABE);
        let mut b = PlaylessRng::from_seed(0xDEAD_BEEF_CAFE_BABE);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn replay_binary_envelope_round_trip() {
        let chart_hash = compute_chart_hash(b"dummy-chart-v1");
        let replay = {
            let mut r = ReplayFile::from_inputs(
                ReplayHeader {
                    mode_id: "dummy-4k".to_string(),
                    mode_semver: "0.1.0".to_string(),
                    chart_hash,
                    playback_rate: 1.0,
                    rng_seed: 42,
                    calibration_input_offset_ns: -5_000_000,
                    dpi: Some(460.0),
                    viewport_px: Some([2556, 1179]),
                    challenge_mode: true,
                    flip_mask: 1,
                    aspect_mode: 2,
                },
                vec![
                    TimestampedInput {
                        device: InputDeviceId(0),
                        host_time: HostTime::from_millis(100),
                        music_time: MusicTime::from_millis(95),
                        kind: RawInputKind::Key {
                            code: KeyCode::KeyD,
                            pressed: true,
                        },
                    },
                    TimestampedInput {
                        device: InputDeviceId(1),
                        host_time: HostTime::from_millis(250),
                        music_time: MusicTime::from_millis(245),
                        kind: RawInputKind::Pointer {
                            id: PointerId(3),
                            phase: PointerPhase::Down,
                            pos_px: [320.0, 200.0],
                            pos_norm: [0.5, 0.55],
                        },
                    },
                ],
                [1920, 1080],
            );
            r.outcome_hash = Some([7u8; 32]);
            r
        };

        let encoded = replay.encode_bytes().expect("encode replay");
        let decoded = ReplayFile::decode_bytes(&encoded).expect("decode replay");
        assert_eq!(decoded, replay);
    }

    struct CounterMode {
        timeline: MusicalTimeline,
        acc: u64,
    }

    impl CounterMode {
        fn new() -> Self {
            Self {
                timeline: MusicalTimeline::new(
                    TempoMap::constant(120.0).unwrap(),
                    MeterMap::default(),
                    vec![],
                ),
                acc: 0,
            }
        }
    }

    impl GameMode for CounterMode {
        fn info(&self) -> ModeInfo {
            ModeInfo {
                id: "counter",
                name: "Counter",
                version: "0.1.0",
            }
        }
        fn timeline(&self) -> &MusicalTimeline {
            &self.timeline
        }
        fn step(&mut self, ctx: &StepContext, inputs: &[TimestampedInput]) -> StepOutput {
            self.acc = self
                .acc
                .wrapping_add(ctx.music_time.as_nanos() as u64 ^ (inputs.len() as u64 * 17));
            StepOutput::default()
        }
        fn evaluate_at(&mut self, _ctx: &EvalContext) {}
        fn build_frame(&self, _ctx: &EvalContext, _out: &mut FramePacket) {}
        fn snapshot(&self) -> Option<Vec<u8>> {
            Some(self.acc.to_le_bytes().to_vec())
        }
        fn restore(&mut self, data: &[u8]) -> Result<(), ModeError> {
            let bytes: [u8; 8] = data
                .try_into()
                .map_err(|_| ModeError("bad snapshot".to_string()))?;
            self.acc = u64::from_le_bytes(bytes);
            Ok(())
        }
    }

    #[test]
    fn replay_prepass_and_checkpoint_seek_are_bit_identical() {
        let replay = ReplayFile::from_inputs(
            ReplayHeader {
                mode_id: "counter".to_string(),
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
            vec![
                TimestampedInput {
                    device: InputDeviceId(0),
                    host_time: HostTime::from_millis(333),
                    music_time: MusicTime::from_millis(333),
                    kind: RawInputKind::Key {
                        code: KeyCode::KeyF,
                        pressed: true,
                    },
                },
                TimestampedInput {
                    device: InputDeviceId(0),
                    host_time: HostTime::from_millis(1120),
                    music_time: MusicTime::from_millis(1120),
                    kind: RawInputKind::Key {
                        code: KeyCode::KeyJ,
                        pressed: true,
                    },
                },
                TimestampedInput {
                    device: InputDeviceId(0),
                    host_time: HostTime::ZERO,
                    music_time: MusicTime::ZERO,
                    kind: RawInputKind::Key {
                        code: KeyCode::KeyA,
                        pressed: true,
                    },
                },
            ],
            [1920, 1080],
        );

        let vp = ViewportMetrics::from_physical(640, 360);
        let mut full_mode = CounterMode::new();
        let log = run_replay_prepass(
            &mut full_mode,
            &replay,
            vp,
            MusicTime::ZERO,
            MusicTime::from_millis(1500),
            RealDuration::from_millis(10),
            RealDuration::from_millis(400),
        );

        let mut worker = CounterMode::new();
        restore_and_seek(
            &mut worker,
            &log,
            &replay,
            vp,
            MusicTime::from_millis(390),
            RealDuration::from_millis(10),
        )
        .unwrap();
        let mut early = CounterMode::new();
        run_replay_prepass(
            &mut early,
            &replay,
            vp,
            MusicTime::ZERO,
            MusicTime::from_millis(390),
            RealDuration::from_millis(10),
            RealDuration::from_millis(400),
        );
        assert_eq!(worker.snapshot(), early.snapshot());
        restore_and_seek(
            &mut worker,
            &log,
            &replay,
            vp,
            MusicTime::from_millis(1500),
            RealDuration::from_millis(10),
        )
        .expect("restore_and_seek");

        assert_eq!(worker.snapshot(), full_mode.snapshot());
    }
}
