use super::*;

/// Pool PCM energy once at load time. Stereo cancellation cannot erase a beat.
pub(crate) fn wave_envelope(samples: &[f32], channels: usize) -> Vec<f32> {
    let frames = samples.len().checked_div(channels).unwrap_or(0);
    envelope(frames, |a, b| {
        mean_power(&samples[a * channels..b * channels])
    })
}

pub(crate) fn planar_wave_envelope(left: &[f32], right: &[f32]) -> Vec<f32> {
    if left.len() != right.len() {
        return wave_envelope(left, 1);
    }
    envelope(left.len(), |a, b| {
        (mean_power(&left[a..b]) + mean_power(&right[a..b])) * 0.5
    })
}

fn mean_power(samples: &[f32]) -> f32 {
    samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32
}

fn envelope(frames: usize, power: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    const BINS: usize = 160;
    if frames == 0 {
        return Vec::new();
    }
    let mut rms = [0f32; BINS];
    for (i, value) in rms.iter_mut().enumerate() {
        let a = i * frames / BINS;
        let b = ((i + 1) * frames / BINS).max(a + 1);
        *value = power(a, b).sqrt();
    }
    let mut sorted = rms;
    sorted.sort_by(f32::total_cmp);
    let peak = sorted[BINS * 97 / 100]
        .max(sorted[BINS - 1] * 0.4)
        .max(0.001);
    (0..BINS)
        .map(|i| {
            let value =
                rms[i] * 0.64 + rms[i.saturating_sub(1)] * 0.18 + rms[(i + 1).min(BINS - 1)] * 0.18;
            (value / peak).clamp(0., 1.).powf(1.35)
        })
        .collect()
}

pub(crate) fn ease(t: f32, start: f32, length: f32) -> f32 {
    1. - (1. - ((t - start) / length).clamp(0., 1.)).powi(3)
}

pub(crate) struct Motion<'a> {
    pub elapsed: f32,
    pub finished: bool,
    pub live_spectrum: bool,
    pub wave: &'a [f32],
    pace: f32,
}

impl<'a> Motion<'a> {
    pub fn new(elapsed: f32, finished: bool, live_spectrum: bool, wave: &'a [f32]) -> Self {
        Self {
            elapsed,
            finished,
            live_spectrum,
            wave,
            pace: if finished { 0.86 } else { 0.60 },
        }
    }

    pub fn at(&self, delay: f32, seconds: f32) -> f32 {
        ease(self.elapsed / self.pace, delay, seconds)
    }

    /// Stagger lines independently. Keep the point of alignment fixed while scaling.
    pub fn lift(&self, out: &mut FramePacket, delay: f32, amount: f32) {
        let t = self.at(delay, 0.43);
        let Some(run) = out
            .layers
            .iter_mut()
            .find(|l| l.sort_key == Z + 7)
            .and_then(|l| l.texts.last_mut())
        else {
            return;
        };
        run.pos[1] += (1. - t) * amount;
        run.color[3] *= t;
        run.scale = run.scale.map(|s| s * (0.94 + 0.06 * t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_loud_and_opposite_phase_stereo_are_preserved() {
        let mut samples = vec![0.; 640];
        for pair in samples[320..].as_chunks_mut::<2>().0 {
            pair.copy_from_slice(&[0.8, -0.8]);
        }
        let w = wave_envelope(&samples, 2);
        assert_eq!(w.len(), 160);
        assert_eq!(w[0], 0.);
        assert!(w[79] > w[78] && w[79] < w[80] && w[81] > 0.99);
        assert!(wave_envelope(&[0.; 160], 1).iter().all(|&v| v == 0.));
        let (left, right): (Vec<_>, Vec<_>) = samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| (p[0], p[1]))
            .unzip();
        assert_eq!(w, planar_wave_envelope(&left, &right));
    }
}
