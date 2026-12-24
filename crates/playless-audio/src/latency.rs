//! Output-latency smoothing shared by every native audio backend.

/// Low-pass filter for per-callback output-latency measurements.
///
/// Audio callbacks report `playback - callback` timestamps that jitter by a few hundred
/// microseconds. `audio_latency` feeds both the render clock and the input clock, so the raw
/// value must not be applied directly: this filter seeds from the first valid sample (the
/// start-up estimate is only a buffer-size guess), then follows an exponential moving average,
/// ignoring non-positive or implausible (>= 1 s) samples.
#[derive(Copy, Clone, Debug, Default)]
pub struct LatencyFilter {
    value_ns: Option<f64>,
}

impl LatencyFilter {
    /// EMA weight of a new sample (about 16 callbacks of memory).
    const ALPHA: f64 = 1.0 / 16.0;
    /// Samples further than this from the running value re-seed the filter (device/route change).
    const RESEED_NS: f64 = 20_000_000.0;

    pub const fn new() -> Self {
        Self { value_ns: None }
    }

    /// Feeds one measurement and returns the filtered latency, or `None` if the sample was
    /// rejected and nothing has been accepted yet.
    pub fn update(&mut self, sample_ns: i64) -> Option<i64> {
        if sample_ns <= 0 || sample_ns >= 1_000_000_000 {
            return self.value_ns.map(|v| v.round() as i64);
        }
        let s = sample_ns as f64;
        let next = match self.value_ns {
            None => s,
            Some(v) if (s - v).abs() > Self::RESEED_NS => s,
            Some(v) => v + (s - v) * Self::ALPHA,
        };
        self.value_ns = Some(next);
        Some(next.round() as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_from_first_sample_and_rejects_invalid_values() {
        let mut f = LatencyFilter::new();
        assert_eq!(f.update(-5), None);
        assert_eq!(f.update(2_000_000_000), None);
        assert_eq!(f.update(12_000_000), Some(12_000_000));
        assert_eq!(f.update(0), Some(12_000_000));
    }

    #[test]
    fn averages_out_jitter_but_follows_route_changes() {
        let mut f = LatencyFilter::new();
        f.update(10_000_000);
        let mut max_dev = 0.0_f64;
        for i in 0..400 {
            let jitter = if i % 2 == 0 { 400_000 } else { -400_000 };
            let v = f.update(10_000_000 + jitter).unwrap();
            max_dev = max_dev.max((v - 10_000_000).abs() as f64);
        }
        assert!(max_dev < 100_000.0, "jitter leaked through: {max_dev}");
        // A Bluetooth route switch jumps by 150 ms: re-seed immediately.
        assert_eq!(f.update(160_000_000), Some(160_000_000));
    }
}