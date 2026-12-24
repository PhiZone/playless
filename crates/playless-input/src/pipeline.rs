use playless_core::{CalibrationConfig, ClockProvider};

use crate::events::{RawInputEvent, TimestampedInput};

/// Maps raw OS-timestamped events onto calibrated `MusicTime` and sorts stably.
#[derive(Copy, Clone, Debug, Default)]
pub struct InputPipeline;

impl InputPipeline {
    pub fn map_events(
        &self,
        raw: &[RawInputEvent],
        clock: &impl ClockProvider,
        calibration: &CalibrationConfig,
    ) -> Vec<TimestampedInput> {
        self.map_events_at_rate(raw, clock, calibration, 1.0)
    }

    pub fn map_events_at_rate(
        &self,
        raw: &[RawInputEvent],
        clock: &impl ClockProvider,
        calibration: &CalibrationConfig,
        playback_rate: f64,
    ) -> Vec<TimestampedInput> {
        let mut mapped: Vec<TimestampedInput> = raw
            .iter()
            .map(|ev| {
                let raw_audio = clock.map_host_time(ev.host_time);
                let music_time = calibration.input_time_at_rate(raw_audio, playback_rate);
                TimestampedInput {
                    device: ev.device,
                    host_time: ev.host_time,
                    music_time,
                    kind: ev.kind,
                }
            })
            .collect();

        mapped.sort_by_key(|ev| (ev.music_time, ev.host_time));
        mapped
    }
}
