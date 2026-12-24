pub mod events;
pub mod pipeline;
pub mod queue;

pub use events::{
    InputDeviceId, KeyCode, PointerId, PointerPhase, RawInputEvent, RawInputKind, TimestampedInput,
};
pub use pipeline::InputPipeline;
pub use queue::{InputConsumer, InputProducer, raw_input_channel};

#[cfg(test)]
mod tests {
    use playless_core::{
        CalibrationConfig, ClockProvider, HostTime, MonotonicClock, MusicTime, RealDuration,
    };

    use super::*;

    #[test]
    fn sub_frame_historical_touch_timestamps_and_calibration_are_preserved() {
        let mut clock = MonotonicClock::new(MusicTime::ZERO);
        clock.set_playing(true);
        // Frame sampled at 16ms.
        let _ = clock.sample(HostTime::from_millis(0));
        let _ = clock.sample(HostTime::from_millis(16));

        let cal = CalibrationConfig {
            chart_offset: RealDuration::from_millis(10),
            audio_latency: RealDuration::from_millis(20),
            display_latency: RealDuration::ZERO,
            visual_offset: RealDuration::from_millis(-100), // must not affect input!
            input_offset: RealDuration::from_millis(5),
        };

        let (mut tx, mut rx) = raw_input_channel(32);
        // Two historical touches between frames (18ms and 22ms), pushed out of order.
        tx.try_push(RawInputEvent {
            device: InputDeviceId(0),
            host_time: HostTime::from_millis(22),
            kind: RawInputKind::Pointer {
                id: PointerId(1),
                phase: PointerPhase::Move,
                pos_px: [200.0, 300.0],
                pos_norm: [0.5, 0.5],
            },
        })
        .unwrap();
        tx.try_push(RawInputEvent {
            device: InputDeviceId(0),
            host_time: HostTime::from_millis(18),
            kind: RawInputKind::Pointer {
                id: PointerId(1),
                phase: PointerPhase::Down,
                pos_px: [190.0, 300.0],
                pos_norm: [0.475, 0.5],
            },
        })
        .unwrap();

        let mut buf = Vec::new();
        assert_eq!(rx.drain_into(&mut buf), 2);

        let mapped = InputPipeline.map_events(&buf, &clock, &cal);
        assert_eq!(mapped.len(), 2);
        // 18ms - 20ms + 10ms - 5ms = 3ms; 22ms -> 7ms.
        assert_eq!(mapped[0].music_time, MusicTime::from_millis(3));
        assert_eq!(mapped[1].music_time, MusicTime::from_millis(7));
    }
}
