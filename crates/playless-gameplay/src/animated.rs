use serde::{Deserialize, Serialize};

/// Frame-rate-independent asymptotic number smoother (used for rolling score / metric displays
/// such as PhiZone Player and Arcaea).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmoothedValue {
    current: f64,
    target: f64,
    /// Exponential time constant in milliseconds (`50.0` ms in PhiZone Player).
    pub tau_ms: f64,
}

impl Default for SmoothedValue {
    fn default() -> Self {
        Self::new(0.0, 50.0)
    }
}

impl SmoothedValue {
    #[inline]
    pub fn new(initial: f64, tau_ms: f64) -> Self {
        Self {
            current: initial,
            target: initial,
            tau_ms: tau_ms.max(1e-3),
        }
    }

    #[inline]
    pub fn set_target(&mut self, target: f64) {
        self.target = target;
    }

    #[inline]
    pub fn snap(&mut self, value: f64) {
        self.current = value;
        self.target = value;
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.current
    }

    #[inline]
    pub fn target(&self) -> f64 {
        self.target
    }

    /// Advances `current` toward `target` using `min(dt_ms * time_scale / tau_ms, 1.0)`.
    ///
    /// Computed in `f64` so high-FPS updates never stall below `target` due to `f32` ULP quantization.
    #[inline]
    pub fn advance(&mut self, dt_sec: f64, time_scale: f64) -> f64 {
        let delta_ms = dt_sec.max(0.0) * 1000.0 * time_scale.max(0.0);
        let factor = (delta_ms / self.tau_ms.max(1e-3)).min(1.0);
        self.current += (self.target - self.current) * factor;
        self.current
    }
}

/// Online population timing statistics (Welford's algorithm) in milliseconds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimingStats {
    count: u64,
    mean_ms: f64,
    m2_ms2: f64,
}

impl TimingStats {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn record_ms(&mut self, signed_delta_ms: f64) {
        if !signed_delta_ms.is_finite() {
            return;
        }
        self.count += 1;
        let delta = signed_delta_ms - self.mean_ms;
        self.mean_ms += delta / self.count as f64;
        let delta2 = signed_delta_ms - self.mean_ms;
        self.m2_ms2 += delta * delta2;
    }

    #[inline]
    pub fn count(&self) -> u64 {
        self.count
    }

    #[inline]
    pub fn mean_ms(&self) -> f64 {
        self.mean_ms
    }

    /// Uncorrected (population) standard deviation in milliseconds: `sqrt(sum((x - mean)^2) / N)`.
    /// Returns `0.0` when fewer than 2 samples have been recorded.
    #[inline]
    pub fn std_dev_ms(&self) -> f64 {
        if self.count <= 1 {
            0.0
        } else {
            (self.m2_ms2 / self.count as f64).sqrt()
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.count = 0;
        self.mean_ms = 0.0;
        self.m2_ms2 = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothed_value_converges_and_snaps_cleanly() {
        let mut s = SmoothedValue::new(0.0, 50.0);
        s.set_target(1_000_000.0);
        // Simulate 120 FPS (~8.333 ms/frame) for 2 seconds -> must reach 1_000_000 cleanly without f32 stall.
        for _ in 0..240 {
            s.advance(1.0 / 120.0, 1.0);
        }
        assert!(
            (s.value() - 1_000_000.0).abs() < 1e-3,
            "expected convergence, got {}",
            s.value()
        );
        assert_eq!(s.value().round() as u32, 1_000_000);

        // Large dt >= tau snaps immediately.
        s.set_target(500_000.0);
        s.advance(0.06, 1.0);
        assert_eq!(s.value(), 500_000.0);

        s.snap(123_456.0);
        assert_eq!(s.value(), 123_456.0);
        assert_eq!(s.target(), 123_456.0);
    }

    #[test]
    fn timing_stats_matches_population_std_dev() {
        let mut stats = TimingStats::new();
        assert_eq!(stats.std_dev_ms(), 0.0);
        stats.record_ms(12.0);
        assert_eq!(stats.std_dev_ms(), 0.0);

        let samples = [12.0_f64, 18.0, 15.0, 27.0, 8.0];
        let mut stats = TimingStats::new();
        for &v in &samples {
            stats.record_ms(v);
        }
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let var = samples
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / samples.len() as f64;
        let expected = var.sqrt();
        assert!((stats.mean_ms() - mean).abs() < 1e-12);
        assert!((stats.std_dev_ms() - expected).abs() < 1e-12);
    }
}
