use playless_core::RealDuration;

/// Interleaved `f32` PCM audio buffer in `[-1.0, 1.0]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PcmBuffer {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl PcmBuffer {
    pub fn empty_stereo(sample_rate: u32) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: 2,
            samples: Vec::new(),
        }
    }

    #[inline]
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    #[inline]
    pub fn duration(&self) -> RealDuration {
        let frames = self.frame_count() as i128;
        let nanos = (frames * 1_000_000_000) / self.sample_rate.max(1) as i128;
        RealDuration::from_nanos(nanos as i64)
    }

    /// Normalizes arbitrary channel counts (mono, stereo, multi-channel) to interleaved stereo.
    pub fn to_stereo(&self) -> Self {
        let frames = self.frame_count();
        let ch = self.channels as usize;
        if ch == 2 {
            return self.clone();
        }
        let mut out = Vec::with_capacity(frames * 2);
        match ch {
            0 => {}
            1 => {
                for &s in &self.samples {
                    out.push(s);
                    out.push(s);
                }
            }
            _ => {
                for frame in self.samples.chunks_exact(ch) {
                    out.push(frame[0]);
                    out.push(frame[1]);
                }
            }
        }
        Self {
            sample_rate: self.sample_rate,
            channels: 2,
            samples: out,
        }
    }

    /// Linearly resamples this buffer to `target_rate`.
    pub fn resample_linear(&self, target_rate: u32) -> Self {
        let target_rate = target_rate.max(1);
        if self.sample_rate == target_rate || self.frame_count() <= 1 || self.channels == 0 {
            return Self {
                sample_rate: target_rate,
                channels: self.channels,
                samples: self.samples.clone(),
            };
        }

        let ch = self.channels as usize;
        let src_frames = self.frame_count();
        let ratio = target_rate as f64 / self.sample_rate as f64;
        let dst_frames = ((src_frames as f64) * ratio).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(dst_frames * ch);

        for i in 0..dst_frames {
            let src_pos = (i as f64) / ratio;
            let idx0 = (src_pos.floor() as usize).min(src_frames - 1);
            let idx1 = (idx0 + 1).min(src_frames - 1);
            let frac = (src_pos - idx0 as f64) as f32;
            for c in 0..ch {
                let s0 = self.samples[idx0 * ch + c];
                let s1 = self.samples[idx1 * ch + c];
                out.push(s0 + (s1 - s0) * frac);
            }
        }

        Self {
            sample_rate: target_rate,
            channels: self.channels,
            samples: out,
        }
    }

    /// Extracts `(min, max)` amplitude peak buckets across all channels for Chart Editor waveforms.
    pub fn extract_waveform_peaks(&self, bucket_count: usize) -> Vec<(f32, f32)> {
        let frames = self.frame_count();
        if bucket_count == 0 || frames == 0 || self.channels == 0 {
            return Vec::new();
        }
        let ch = self.channels as usize;
        let mut peaks = Vec::with_capacity(bucket_count);

        for b in 0..bucket_count {
            let start = (b * frames) / bucket_count;
            let end = (((b + 1) * frames) / bucket_count)
                .max(start + 1)
                .min(frames);
            let mut min_v = 0.0_f32;
            let mut max_v = 0.0_f32;
            for f in start..end {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    sum += self.samples[f * ch + c];
                }
                let mono = sum / ch as f32;
                min_v = min_v.min(mono);
                max_v = max_v.max(mono);
            }
            peaks.push((min_v, max_v));
        }
        peaks
    }
}

/// Synthesizes a crisp 30ms stereo click hitsound with 0.5ms attack and exponential decay.
pub fn generate_click_hitsound(sample_rate: u32) -> PcmBuffer {
    generate_tone_click(sample_rate, 1760.0, 0.030, 0.75)
}

/// Synthesizes a deterministic beat-aligned metronome track matching `timeline`
/// (with accented downbeats on beat 0 of each bar via `MeterMap`).
pub fn generate_metronome_track(
    timeline: &playless_core::MusicalTimeline,
    duration: RealDuration,
    sample_rate: u32,
) -> PcmBuffer {
    let sample_rate = sample_rate.max(1);
    let total_frames =
        ((duration.as_secs_f64().max(0.0) * sample_rate as f64).ceil() as usize).max(1);
    let mut samples = vec![0.0_f32; total_frames * 2];

    let accent = generate_tone_click(sample_rate, 1320.0, 0.045, 0.55);
    let normal = generate_tone_click(sample_rate, 880.0, 0.035, 0.35);

    let mut beat_idx: i64 = 0;
    let mut bar_beat_counter: u16 = 0;
    loop {
        let beat = playless_core::Beat::from_whole(beat_idx);
        let t = timeline.beat_to_time(beat);
        if t.0 >= duration.0 {
            break;
        }
        if t.0 >= 0 {
            let start_frame =
                ((t.as_secs_f64() * sample_rate as f64).round() as usize).min(total_frames - 1);
            let sig = timeline.meter_map().signature_at(beat);
            let click = if bar_beat_counter == 0 {
                &accent
            } else {
                &normal
            };
            let click_frames = click.frame_count();
            for i in 0..click_frames {
                let dst = start_frame + i;
                if dst >= total_frames {
                    break;
                }
                samples[dst * 2] = (samples[dst * 2] + click.samples[i * 2]).clamp(-1.0, 1.0);
                samples[dst * 2 + 1] =
                    (samples[dst * 2 + 1] + click.samples[i * 2 + 1]).clamp(-1.0, 1.0);
            }
            bar_beat_counter = (bar_beat_counter + 1) % sig.numerator.max(1);
        }
        beat_idx += 1;
    }

    PcmBuffer {
        sample_rate,
        channels: 2,
        samples,
    }
}

fn generate_tone_click(sample_rate: u32, freq_hz: f32, dur_secs: f32, amp: f32) -> PcmBuffer {
    let sample_rate = sample_rate.max(1);
    let frames = ((sample_rate as f32 * dur_secs).round() as usize).max(1);
    let attack_frames = ((sample_rate as f32 * 0.0005).round() as usize).max(1);
    let mut samples = Vec::with_capacity(frames * 2);

    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let attack = if i < attack_frames {
            i as f32 / attack_frames as f32
        } else {
            1.0
        };
        let decay = (-t * 140.0).exp();
        let env = amp * attack * decay;
        let wave = (core::f32::consts::TAU * freq_hz * t).sin()
            + 0.35 * (core::f32::consts::TAU * (freq_hz * 2.0) * t).sin();
        let s = (wave * env).clamp(-1.0, 1.0);
        samples.push(s);
        samples.push(s);
    }

    PcmBuffer {
        sample_rate,
        channels: 2,
        samples,
    }
}
