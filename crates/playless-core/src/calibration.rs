use crate::time::{MusicTime, RealDuration};

/// Separated timing calibration so chart sync, hardware audio/display latency,
/// visual calibration, and judgement calibration never pollute each other.
///
/// # Sign convention
///
/// * `audio_latency` / `display_latency` are *physical latencies* measured or
///   reported by the platform. Positive means the pipeline is slower.
/// * `visual_offset` / `input_offset` are *user offsets* and follow the same
///   convention as Phira, PhiZone Player and Phigrim: **positive = later**.
///   - `visual_offset > 0`: notes reach the judge line later on screen
///     (use when the picture is perceived *ahead* of the sound).
///   - `input_offset > 0`: the touch is considered to have arrived late, so it
///     is judged earlier (use when you consistently hit "late").
/// * `chart_offset` is in chart-time (`chart_time = audio_time + chart_offset`;
///   RPE `META.offset` is stored negated).
///
/// # Clocks
///
/// All clocks are derived from the raw audio write-head `raw`:
///
/// ```text
/// heard(h)      = raw(h) - audio_latency                       // what the ear hears at h
/// render_time   = raw(now) - audio_latency + display_latency + chart_offset - visual_offset
/// input_time(e) = raw(e)   - audio_latency + chart_offset - input_offset
/// judge_time    = input_time evaluated at `now`
/// ```
///
/// `render_time` drives what is drawn; `judge_time` drives manual judgement and
/// is in the same domain as `input_time`, so an input can never be older than
/// the judgement clock that evaluates it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CalibrationConfig {
    /// Chart-intrinsic offset relative to the audio stream (moves with the chart).
    pub chart_offset: RealDuration,
    /// Measured or reported audio output pipeline latency (real time).
    pub audio_latency: RealDuration,
    /// Estimated display presentation pipeline lead time (real time; shifts only visuals).
    pub display_latency: RealDuration,
    /// User display offset (real time; positive = chart shown later; shifts only what is rendered).
    pub visual_offset: RealDuration,
    /// User judgement offset (real time; positive = input arrived late, judged earlier;
    /// shifts only mapped input timestamps and the judgement clock).
    pub input_offset: RealDuration,
}

impl CalibrationConfig {
    /// Derives the logical music time to evaluate visuals at `rate = 1.0`.
    #[inline]
    pub const fn render_time(&self, raw_audio_time: MusicTime) -> MusicTime {
        MusicTime(
            raw_audio_time.0 - self.audio_latency.0 + self.display_latency.0 + self.chart_offset.0
                - self.visual_offset.0,
        )
    }

    /// Derives the logical music time to evaluate visuals at the given `playback_rate`.
    /// Hardware and perceptual offsets are real-time durations, so they scale with `rate`;
    /// `chart_offset` is already in song time.
    #[inline]
    pub fn render_time_at_rate(&self, raw_audio_time: MusicTime, playback_rate: f64) -> MusicTime {
        let rate = playback_rate.max(0.05);
        let real_shift = RealDuration(
            self.display_latency.0 - self.audio_latency.0 - self.visual_offset.0,
        )
        .scale_f64(rate);
        MusicTime(raw_audio_time.0 + real_shift.0 + self.chart_offset.0)
    }

    /// Derives the logical music time of a hardware input event at `rate = 1.0`.
    #[inline]
    pub const fn input_time(&self, raw_audio_time_at_event: MusicTime) -> MusicTime {
        MusicTime(
            raw_audio_time_at_event.0 - self.audio_latency.0 + self.chart_offset.0
                - self.input_offset.0,
        )
    }

    /// Derives the logical music time of a hardware input event at the given `playback_rate`.
    /// `display_latency` and `visual_offset` intentionally do not affect input timing.
    #[inline]
    pub fn input_time_at_rate(
        &self,
        raw_audio_time_at_event: MusicTime,
        playback_rate: f64,
    ) -> MusicTime {
        let rate = playback_rate.max(0.05);
        let real_shift = RealDuration(-self.audio_latency.0 - self.input_offset.0).scale_f64(rate);
        MusicTime(raw_audio_time_at_event.0 + real_shift.0 + self.chart_offset.0)
    }

    /// Judgement clock at `rate = 1.0`: the input-domain chart time of "now".
    #[inline]
    pub const fn judge_time(&self, raw_audio_time_now: MusicTime) -> MusicTime {
        self.input_time(raw_audio_time_now)
    }

    /// Judgement clock at the given `playback_rate`.
    #[inline]
    pub fn judge_time_at_rate(&self, raw_audio_time_now: MusicTime, playback_rate: f64) -> MusicTime {
        self.input_time_at_rate(raw_audio_time_now, playback_rate)
    }

    /// `render_time - judge_time` at the given rate (display lead over the judgement clock).
    #[inline]
    pub fn render_lead_at_rate(&self, playback_rate: f64) -> RealDuration {
        let rate = playback_rate.max(0.05);
        RealDuration(self.display_latency.0 - self.visual_offset.0 + self.input_offset.0)
            .scale_f64(rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_and_input_offsets_are_independent() {
        let cfg = CalibrationConfig {
            chart_offset: RealDuration::from_millis(10),
            audio_latency: RealDuration::from_millis(25),
            display_latency: RealDuration::from_millis(12),
            visual_offset: RealDuration::from_millis(-5),
            input_offset: RealDuration::from_millis(8),
        };
        let audio = MusicTime::from_millis(1000);
        // render = 1000 - 25 + 12 + 10 + 5 = 1002; input = 1000 - 25 + 10 - 8 = 977 (display ignored).
        assert_eq!(cfg.render_time(audio), MusicTime::from_millis(1002));
        assert_eq!(cfg.input_time(audio), MusicTime::from_millis(977));
        assert_eq!(cfg.judge_time(audio), cfg.input_time(audio));
    }

    #[test]
    fn positive_offsets_mean_later() {
        let base = CalibrationConfig::default();
        let audio = MusicTime::from_millis(1000);
        let v = CalibrationConfig {
            visual_offset: RealDuration::from_millis(30),
            ..base
        };
        let i = CalibrationConfig {
            input_offset: RealDuration::from_millis(30),
            ..base
        };
        // Chart shown later => smaller chart time at the same audio position.
        assert_eq!(v.render_time(audio), MusicTime::from_millis(970));
        assert_eq!(v.input_time(audio), audio);
        // Input compensated as late => judged earlier.
        assert_eq!(i.input_time(audio), MusicTime::from_millis(970));
        assert_eq!(i.render_time(audio), audio);
    }

    #[test]
    fn real_time_latencies_scale_with_playback_rate_while_chart_offset_stays_fixed() {
        let cfg = CalibrationConfig {
            chart_offset: RealDuration::from_millis(10),
            audio_latency: RealDuration::from_millis(200),
            display_latency: RealDuration::from_millis(20),
            visual_offset: RealDuration::from_millis(-10),
            input_offset: RealDuration::from_millis(5),
        };
        let audio = MusicTime::from_millis(1000);
        // At 2.0x: render = 1000 + (20 - 200 + 10) * 2 + 10 = 670; input = 1000 + (-200 - 5) * 2 + 10 = 600.
        assert_eq!(
            cfg.render_time_at_rate(audio, 2.0),
            MusicTime::from_millis(670)
        );
        assert_eq!(
            cfg.input_time_at_rate(audio, 2.0),
            MusicTime::from_millis(600)
        );
        assert_eq!(cfg.judge_time_at_rate(audio, 2.0), MusicTime::from_millis(600));
    }

    #[test]
    fn render_lead_is_render_minus_judge_clock() {
        let cfg = CalibrationConfig {
            chart_offset: RealDuration::from_millis(7),
            audio_latency: RealDuration::from_millis(40),
            display_latency: RealDuration::from_millis(16),
            visual_offset: RealDuration::from_millis(-20),
            input_offset: RealDuration::from_millis(12),
        };
        let audio = MusicTime::from_millis(5000);
        for rate in [0.5, 1.0, 2.0] {
            let lead = cfg.render_time_at_rate(audio, rate).0 - cfg.judge_time_at_rate(audio, rate).0;
            assert_eq!(lead, cfg.render_lead_at_rate(rate).0, "rate={rate}");
        }
    }
}