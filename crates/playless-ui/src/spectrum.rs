use playless_core::HostTime;
use std::f32::consts::TAU;

pub(super) const FFT_SIZE: usize = 2048;
pub(super) const HALF_BANDS: usize = 80;
pub(super) const RADIAL_BINS: usize = 160;
const F_MIN: f32 = 45.0;
const F_MAX: f32 = 12_000.0;

pub(super) struct EndingSpectrum {
    mono: Vec<f32>,
    sample_rate: u32,
    bars: [f32; RADIAL_BINS],
    last_now: Option<HostTime>,
    hann: [f32; FFT_SIZE],
}

impl Default for EndingSpectrum {
    fn default() -> Self {
        let mut hann = [0.0_f32; FFT_SIZE];
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (TAU * i as f32 / FFT_SIZE as f32).cos());
        }
        Self {
            mono: Vec::new(),
            sample_rate: 48_000,
            bars: [0.0; RADIAL_BINS],
            last_now: None,
            hann,
        }
    }
}

impl EndingSpectrum {
    pub fn set_pcm(&mut self, samples: &[f32], channels: usize, sample_rate: u32) {
        self.sample_rate = sample_rate.max(1);
        let ch = channels.max(1);
        let frames = samples.len() / ch;
        self.mono.clear();
        self.mono.reserve(frames);
        let inv = 1.0 / ch as f32;
        for frame in samples.chunks_exact(ch) {
            let sum: f32 = frame.iter().copied().sum();
            self.mono.push(sum * inv);
        }
        self.reset_smoothing();
    }

    pub fn reset_smoothing(&mut self) {
        self.bars = [0.0; RADIAL_BINS];
        self.last_now = None;
    }

    pub fn update(&mut self, elapsed_sec: f64, loop_sec: f64, now: HostTime) -> &[f32] {
        if self.mono.is_empty() {
            return &[];
        }
        let sr = self.sample_rate as f64;
        let clip_sec = self.mono.len() as f64 / sr;
        let period_sec = if loop_sec > 0.0 && loop_sec <= clip_sec {
            loop_sec
        } else {
            clip_sec
        };
        let loop_frames = ((period_sec * sr).round() as usize).clamp(1, self.mono.len());
        let target_t = elapsed_sec.max(0.0).rem_euclid(period_sec.max(1e-4));

        if let Some(prev) = self.last_now {
            let dt = (now.duration_since(prev).as_secs_f64() as f32).clamp(0.0, 0.1);
            let instant = self.sample_instant_spectrum(target_t, period_sec, loop_frames);
            self.apply_ballistics(&instant, dt);
        } else if elapsed_sec > 0.12 {
            // Warm up ballistics for deterministic single-frame/headless snapshots.
            for step in 0..4 {
                let offset = (3 - step) as f64 * 0.04;
                let t = (elapsed_sec - offset)
                    .max(0.0)
                    .rem_euclid(period_sec.max(1e-4));
                let instant = self.sample_instant_spectrum(t, period_sec, loop_frames);
                if step == 0 {
                    self.bars = instant;
                } else {
                    self.apply_ballistics(&instant, 0.04);
                }
            }
        } else {
            self.bars = self.sample_instant_spectrum(target_t, period_sec, loop_frames);
        }
        self.last_now = Some(now);
        &self.bars
    }

    fn apply_ballistics(&mut self, instant: &[f32; RADIAL_BINS], dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let attack = 1.0 - (-dt / 0.035).exp();
        let release = 1.0 - (-dt / 0.14).exp();
        for (cur, &target) in self.bars.iter_mut().zip(instant.iter()) {
            let alpha = if target > *cur { attack } else { release };
            *cur += (target - *cur) * alpha;
        }
    }

    fn sample_instant_spectrum(
        &self,
        t_sec: f64,
        period_sec: f64,
        loop_frames: usize,
    ) -> [f32; RADIAL_BINS] {
        let mut re = [0.0_f32; FFT_SIZE];
        let mut im = [0.0_f32; FFT_SIZE];
        let sr = self.sample_rate as f64;
        let center = (t_sec.rem_euclid(period_sec.max(1e-4)) * sr).round() as isize;
        let half = (FFT_SIZE / 2) as isize;
        let lf = loop_frames as isize;
        for (i, w) in self.hann.iter().enumerate() {
            let idx = (center - half + i as isize).rem_euclid(lf) as usize;
            re[i] = self.mono[idx] * *w;
        }

        fft_in_place(&mut re, &mut im);

        let nyquist_bin = FFT_SIZE / 2;
        let norm_scale = 1.0 / (FFT_SIZE as f32 * 0.25);
        let mut mag = [0.0_f32; FFT_SIZE / 2 + 1];
        for k in 0..=nyquist_bin {
            mag[k] = re[k].hypot(im[k]) * norm_scale;
        }

        let sr_f = self.sample_rate as f32;
        let f_max = F_MAX.min(sr_f * 0.45).max(F_MIN + 10.0);
        let ratio = f_max / F_MIN;
        let bin_hz = sr_f / FFT_SIZE as f32;

        let mut bands = [0.0_f32; HALF_BANDS];
        for (b, out) in bands.iter_mut().enumerate() {
            let f_lo = F_MIN * ratio.powf(b as f32 / HALF_BANDS as f32);
            let f_hi = F_MIN * ratio.powf((b + 1) as f32 / HALF_BANDS as f32);
            let f_mid = (f_lo * f_hi).sqrt();
            let bin_lo = f_lo / bin_hz;
            let bin_hi = f_hi / bin_hz;

            let val = if bin_hi - bin_lo < 1.0 {
                let bin_mid = (f_mid / bin_hz).clamp(0.0, nyquist_bin as f32);
                let k0 = (bin_mid.floor() as usize).min(nyquist_bin);
                let k1 = (k0 + 1).min(nyquist_bin);
                let frac = bin_mid - k0 as f32;
                mag[k0] + (mag[k1] - mag[k0]) * frac
            } else {
                let k_start = (bin_lo.floor() as usize).clamp(1, nyquist_bin);
                let k_end = (bin_hi.ceil() as usize).clamp(k_start, nyquist_bin);
                let mut sum_sq = 0.0_f32;
                let mut peak = 0.0_f32;
                let count = (k_end - k_start + 1) as f32;
                for &m in &mag[k_start..=k_end] {
                    sum_sq += m * m;
                    peak = peak.max(m);
                }
                let rms = (sum_sq / count).sqrt();
                0.55 * rms + 0.45 * peak
            };

            let tilt = (f_mid / 200.0).powf(0.32).clamp(0.75, 2.6);
            let db = 20.0 * (val * tilt).max(1e-6).log10();
            *out = ((db + 56.0) / 48.0).clamp(0.0, 1.0).powf(1.25);
        }

        let mut smoothed = [0.0_f32; HALF_BANDS];
        for b in 0..HALF_BANDS {
            let prev = bands[b.saturating_sub(1)];
            let next = bands[(b + 1).min(HALF_BANDS - 1)];
            smoothed[b] = prev * 0.20 + bands[b] * 0.60 + next * 0.20;
        }

        // Mirror symmetrically: bass (band 0) at 6 o'clock (i = 80), treble (band 79) at 12 o'clock (i = 0).
        let mut radial = [0.0_f32; RADIAL_BINS];
        for (i, slot) in radial.iter_mut().enumerate() {
            let dist_from_top = i.min(RADIAL_BINS - i);
            let frac = dist_from_top as f32 / (RADIAL_BINS / 2) as f32;
            let band = ((HALF_BANDS - 1) as f32 * (1.0 - frac)).round() as usize;
            *slot = smoothed[band.min(HALF_BANDS - 1)];
        }
        radial
    }
}

fn fft_in_place(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE]) {
    let n = FFT_SIZE;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -TAU / len as f32;
        let (w_step_im, w_step_re) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let even = start + k;
                let odd = even + half;
                let t_re = re[odd] * w_re - im[odd] * w_im;
                let t_im = re[odd] * w_im + im[odd] * w_re;
                re[odd] = re[even] - t_re;
                im[odd] = im[even] - t_im;
                re[even] += t_re;
                im[even] += t_im;
                let next_w_re = w_re * w_step_re - w_im * w_step_im;
                w_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_w_re;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use playless_core::RealDuration;

    fn sine_wave(freq_hz: f32, sample_rate: u32, seconds: f32) -> Vec<f32> {
        let frames = (sample_rate as f32 * seconds) as usize;
        (0..frames)
            .map(|i| 0.5 * (TAU * freq_hz * i as f32 / sample_rate as f32).sin())
            .collect()
    }

    #[test]
    fn spectrum_is_symmetric_selective_and_silent_for_zero_pcm() {
        let sr = 48_000;
        let mut spec = EndingSpectrum::default();
        spec.set_pcm(&vec![0.0; sr], 1, sr as u32);
        let zero_bars = spec.update(0.2, 1.0, HostTime::ZERO);
        assert_eq!(zero_bars.len(), RADIAL_BINS);
        assert!(zero_bars.iter().all(|&v| v == 0.0));

        let low = sine_wave(180.0, sr as u32, 1.0);
        spec.set_pcm(&low, 1, sr as u32);
        let low_bars = spec.update(0.5, 1.0, HostTime::ZERO).to_vec();
        for i in 1..(RADIAL_BINS / 2) {
            assert!(
                (low_bars[i] - low_bars[RADIAL_BINS - i]).abs() < 1e-6,
                "symmetry mismatch at {i}"
            );
        }
        let low_peak_idx = (0..=RADIAL_BINS / 2)
            .max_by(|&a, &b| low_bars[a].total_cmp(&low_bars[b]))
            .unwrap();

        let high = sine_wave(4500.0, sr as u32, 1.0);
        spec.set_pcm(&high, 1, sr as u32);
        let high_bars = spec.update(0.5, 1.0, HostTime::ZERO).to_vec();
        let high_peak_idx = (0..=RADIAL_BINS / 2)
            .max_by(|&a, &b| high_bars[a].total_cmp(&high_bars[b]))
            .unwrap();

        assert!(
            low_peak_idx > high_peak_idx + 25,
            "180Hz peak ({low_peak_idx}, near bass/bottom) should be much closer to 80 than 4500Hz peak ({high_peak_idx}, near treble/top)"
        );
        assert!(low_bars[low_peak_idx] > 0.5 && high_bars[high_peak_idx] > 0.5);
    }

    #[test]
    fn spectrum_smooths_attack_and_release_across_host_time() {
        let sr = 48_000_u32;
        let mut pcm = sine_wave(440.0, sr, 0.5);
        pcm.extend(vec![0.0; sr as usize]);
        let mut spec = EndingSpectrum::default();
        spec.set_pcm(&pcm, 1, sr);

        let t0 = HostTime::ZERO;
        let at_tone = spec.update(0.25, 1.5, t0).to_vec();
        let peak_bin = (0..=RADIAL_BINS / 2)
            .max_by(|&a, &b| at_tone[a].total_cmp(&at_tone[b]))
            .unwrap();
        let initial_level = at_tone[peak_bin];
        assert!(initial_level > 0.4);

        let after_silence = spec
            .update(1.0, 1.5, t0 + RealDuration::from_millis(50))
            .to_vec();
        assert!(
            after_silence[peak_bin] < initial_level && after_silence[peak_bin] > 0.1,
            "expected smooth release decay from {initial_level}, got {}",
            after_silence[peak_bin]
        );
    }
}
