use std::sync::Arc;

use playless_core::{ClockAnchor, HostTime, MusicTime};
use rtrb::Consumer;

use crate::anchor::ClockAnchorSlot;
use crate::pcm::PcmBuffer;

pub const MAX_ACTIVE_VOICES: usize = 64;
pub const MAX_SCHEDULED_HITSOUNDS: usize = 1024;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AudioCommand {
    Play,
    Pause,
    Seek {
        target: MusicTime,
        generation: u64,
    },
    SetRate(f64),
    SetMasterVolume(f32),
    SetMusicVolume(f32),
    SetHitsoundVolume(f32),
    LoopMusic {
        id: u32,
        gain: f32,
        period_sec: f64,
    },
    TriggerHitsound {
        id: u32,
        gain: f32,
    },
    ScheduleHitsound {
        id: u32,
        music_time: MusicTime,
        gain: f32,
    },
    ClearScheduledHitsounds,
}

#[derive(Clone, Debug, Default)]
pub struct HitsoundBank {
    clips: Vec<Arc<PcmBuffer>>,
}

impl HitsoundBank {
    pub fn new(clips: Vec<Arc<PcmBuffer>>) -> Self {
        Self { clips }
    }

    pub fn push(&mut self, clip: Arc<PcmBuffer>) -> u32 {
        let id = self.clips.len() as u32;
        self.clips.push(clip);
        id
    }

    #[inline]
    pub fn get(&self, id: u32) -> Option<&Arc<PcmBuffer>> {
        self.clips.get(id as usize)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct ActiveVoice {
    active: bool,
    bank_id: u32,
    frame_cursor: usize,
    loop_frames: Option<usize>,
    gain: f32,
    is_music: bool,
}

#[derive(Copy, Clone, Debug, Default)]
struct ScheduledHitsound {
    active: bool,
    id: u32,
    music_time: MusicTime,
    gain: f32,
}

/// Real-time safe, allocation-free audio mixer combining a streaming/resident BGM
/// track with a 64-voice pre-decoded PCM hitsound pool.
pub struct AudioMixer {
    sample_rate: u32,
    bgm: Arc<PcmBuffer>,
    bank: HitsoundBank,
    cmd_rx: Consumer<AudioCommand>,
    anchor_slot: Arc<ClockAnchorSlot>,
    cursor_frames: f64,
    rate: f64,
    playing: bool,
    generation: u64,
    master_volume: f32,
    music_volume: f32,
    hitsound_volume: f32,
    voices: [ActiveVoice; MAX_ACTIVE_VOICES],
    scheduled: [ScheduledHitsound; MAX_SCHEDULED_HITSOUNDS],
    scheduled_len: usize,
}

impl AudioMixer {
    pub fn new(
        sample_rate: u32,
        bgm: Arc<PcmBuffer>,
        bank: HitsoundBank,
        cmd_rx: Consumer<AudioCommand>,
        anchor_slot: Arc<ClockAnchorSlot>,
    ) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            bgm,
            bank,
            cmd_rx,
            anchor_slot,
            cursor_frames: 0.0,
            rate: 1.0,
            playing: false,
            generation: 1,
            master_volume: 1.0,
            music_volume: 1.0,
            hitsound_volume: 1.0,
            voices: [ActiveVoice::default(); MAX_ACTIVE_VOICES],
            scheduled: [ScheduledHitsound::default(); MAX_SCHEDULED_HITSOUNDS],
            scheduled_len: 0,
        }
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[inline]
    pub fn cursor_music_time(&self) -> MusicTime {
        frames_to_music_time(self.cursor_frames, self.sample_rate)
    }

    fn spawn_voice(&mut self, id: u32, gain: f32, loop_frames: Option<usize>, is_music: bool) {
        if self.bank.get(id).is_none() {
            return;
        }
        // Prefer an inactive slot; if all 64 voices are saturated, steal the furthest-along non-music voice.
        let mut target_idx = None;
        let mut oldest_idx = 0;
        let mut oldest_cursor = 0usize;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                target_idx = Some(i);
                break;
            }
            if !v.is_music && v.frame_cursor >= oldest_cursor {
                oldest_cursor = v.frame_cursor;
                oldest_idx = i;
            }
        }
        let idx = target_idx.unwrap_or(oldest_idx);
        self.voices[idx] = ActiveVoice {
            active: true,
            bank_id: id,
            frame_cursor: 0,
            loop_frames,
            gain,
            is_music,
        };
    }

    fn enqueue_scheduled(&mut self, id: u32, music_time: MusicTime, gain: f32) {
        if self.scheduled_len < MAX_SCHEDULED_HITSOUNDS {
            self.scheduled[self.scheduled_len] = ScheduledHitsound {
                active: true,
                id,
                music_time,
                gain,
            };
            self.scheduled_len += 1;
        }
    }

    fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.pop() {
            match cmd {
                AudioCommand::Play => self.playing = true,
                AudioCommand::Pause => {
                    self.playing = false;
                    self.voices.fill(ActiveVoice::default());
                }
                AudioCommand::Seek { target, generation } => {
                    self.cursor_frames = music_time_to_frames(target, self.sample_rate);
                    self.generation = generation;
                    for v in &mut self.voices {
                        v.active = false;
                    }
                    for s in &mut self.scheduled[..self.scheduled_len] {
                        s.active = false;
                    }
                    self.scheduled_len = 0;
                }
                AudioCommand::SetRate(r) => {
                    if r.is_finite() && r > 0.0 {
                        self.rate = r.clamp(0.25, 4.0);
                    }
                }
                AudioCommand::SetMasterVolume(v) => {
                    if v.is_finite() {
                        self.master_volume = v.clamp(0.0, 2.0);
                    }
                }
                AudioCommand::SetMusicVolume(v) => {
                    if v.is_finite() {
                        self.music_volume = v.clamp(0.0, 2.0);
                    }
                }
                AudioCommand::SetHitsoundVolume(v) => {
                    if v.is_finite() {
                        self.hitsound_volume = v.clamp(0.0, 2.0);
                    }
                }
                AudioCommand::LoopMusic {
                    id,
                    gain,
                    period_sec,
                } => {
                    if let Some(clip) = self.bank.get(id) {
                        let frames = clip.frame_count();
                        if frames > 0 {
                            let n = (self.sample_rate as f64 * period_sec).round() as usize;
                            let period = if n == 0 || n > frames + self.sample_rate as usize {
                                frames
                            } else {
                                n
                            };
                            self.spawn_voice(id, gain, Some(period), true);
                        }
                    }
                }
                AudioCommand::TriggerHitsound { id, gain } => {
                    self.spawn_voice(id, gain, None, false);
                }
                AudioCommand::ScheduleHitsound {
                    id,
                    music_time,
                    gain,
                } => {
                    self.enqueue_scheduled(id, music_time, gain);
                }
                AudioCommand::ClearScheduledHitsounds => {
                    for s in &mut self.scheduled[..self.scheduled_len] {
                        s.active = false;
                    }
                    self.scheduled_len = 0;
                }
            }
        }
    }

    /// Mixes `out.len() / channels` interleaved frames with zero heap allocations,
    /// publishes a fresh `ClockAnchor` into `ClockAnchorSlot`, and returns it.
    pub fn render_frames(
        &mut self,
        out: &mut [f32],
        channels: usize,
        host_time: HostTime,
    ) -> ClockAnchor {
        self.render_samples(out, channels, host_time, std::convert::identity)
    }

    /// Write directly into the device's buffer so even an unusually large
    /// callback never needs to grow an intermediate conversion buffer.
    pub(crate) fn render_samples<T: Copy>(
        &mut self,
        out: &mut [T],
        channels: usize,
        host_time: HostTime,
        convert: impl Fn(f32) -> T,
    ) -> ClockAnchor {
        self.drain_commands();
        out.fill(convert(0.0));

        let ch = channels.max(1);
        let frames = out.len() / ch;
        let bgm_frames = self.bgm.frame_count();
        let bgm_ch = self.bgm.channels as usize;

        // Publish anchor representing the music time at the start of this audio block.
        let anchor = ClockAnchor {
            audio_time: self.cursor_music_time(),
            host_time,
            playback_rate: if self.playing { self.rate } else { 0.0 },
            generation: self.generation,
        };
        self.anchor_slot.publish(anchor);

        for f in 0..frames {
            let mut l = 0.0_f32;
            let mut r = 0.0_f32;

            if self.playing {
                if self.scheduled_len > 0 {
                    let frame_time = frames_to_music_time(self.cursor_frames, self.sample_rate);
                    // Fire any hitsounds scheduled at or before this exact sample frame.
                    let mut i = 0;
                    while i < self.scheduled_len {
                        if self.scheduled[i].music_time <= frame_time {
                            let id = self.scheduled[i].id;
                            let gain = self.scheduled[i].gain;
                            self.scheduled_len -= 1;
                            self.scheduled[i] = self.scheduled[self.scheduled_len];
                            self.scheduled[self.scheduled_len].active = false;
                            self.spawn_voice(id, gain, None, false);
                        } else {
                            i += 1;
                        }
                    }
                }

                if self.cursor_frames >= 0.0 && bgm_frames > 0 && bgm_ch > 0 {
                    let idx0 = self.cursor_frames.floor() as usize;
                    if idx0 < bgm_frames {
                        let idx1 = (idx0 + 1).min(bgm_frames - 1);
                        let frac = (self.cursor_frames - idx0 as f64) as f32;
                        let l0 = self.bgm.samples[idx0 * bgm_ch];
                        let l1 = self.bgm.samples[idx1 * bgm_ch];
                        l += (l0 + (l1 - l0) * frac) * self.music_volume;

                        let r_off = if bgm_ch >= 2 { 1 } else { 0 };
                        let r0 = self.bgm.samples[idx0 * bgm_ch + r_off];
                        let r1 = self.bgm.samples[idx1 * bgm_ch + r_off];
                        r += (r0 + (r1 - r0) * frac) * self.music_volume;
                    }
                }

                self.cursor_frames += self.rate;
            }

            // Mix active hitsound and ending music voices with their respective bus volumes.
            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                if let Some(clip) = self.bank.get(v.bank_id) {
                    let clip_frames = clip.frame_count();
                    let clip_ch = clip.channels as usize;
                    if v.frame_cursor < clip_frames && clip_ch > 0 {
                        let bus = if v.is_music {
                            self.music_volume
                        } else {
                            self.hitsound_volume
                        };
                        let g = v.gain * bus;
                        let base = v.frame_cursor * clip_ch;
                        l += clip.samples[base] * g;
                        let r_off = if clip_ch >= 2 { 1 } else { 0 };
                        r += clip.samples[base + r_off] * g;
                    }
                    v.frame_cursor += 1;
                    if let Some(period) = v.loop_frames {
                        if v.frame_cursor >= period {
                            v.frame_cursor = 0;
                        }
                    } else if v.frame_cursor >= clip_frames {
                        v.active = false;
                    }
                } else {
                    v.active = false;
                }
            }

            l = (l * self.master_volume).clamp(-1.0, 1.0);
            r = (r * self.master_volume).clamp(-1.0, 1.0);

            let out_base = f * ch;
            if ch == 1 {
                out[out_base] = convert(0.5 * (l + r));
            } else {
                out[out_base] = convert(l);
                out[out_base + 1] = convert(r);
            }
        }

        anchor
    }
}

#[inline]
pub fn frames_to_music_time(frames: f64, sample_rate: u32) -> MusicTime {
    let nanos = (frames * 1_000_000_000.0) / sample_rate.max(1) as f64;
    MusicTime::from_nanos(nanos.round() as i64)
}

#[inline]
pub fn music_time_to_frames(time: MusicTime, sample_rate: u32) -> f64 {
    (time.as_nanos() as f64 * sample_rate.max(1) as f64) / 1_000_000_000.0
}

#[cfg(test)]
mod tests {
    use rtrb::RingBuffer;

    use super::*;

    fn constant_bgm(sample_rate: u32, frames: usize, value: f32) -> Arc<PcmBuffer> {
        Arc::new(PcmBuffer {
            sample_rate,
            channels: 2,
            samples: vec![value; frames * 2],
        })
    }

    fn impulse_hitsound(sample_rate: u32, amp: f32) -> Arc<PcmBuffer> {
        Arc::new(PcmBuffer {
            sample_rate,
            channels: 2,
            samples: vec![amp, amp, 0.0, 0.0],
        })
    }

    #[test]
    fn large_device_buffer_uses_one_anchor_and_silences_extra_channels() {
        let (mut tx, rx) = RingBuffer::new(16);
        let mut mixer = AudioMixer::new(
            48_000,
            constant_bgm(48_000, 4096, 0.25),
            HitsoundBank::default(),
            rx,
            Arc::new(ClockAnchorSlot::new()),
        );
        tx.push(AudioCommand::Play).unwrap();
        let mut out = vec![0_u16; 4096 * 4];
        let anchor = mixer.render_samples(&mut out, 4, HostTime::ZERO, |s| {
            (32768.0 + s * 32768.0) as u16
        });
        assert_eq!(anchor.audio_time, MusicTime::ZERO);
        assert_eq!(
            mixer.cursor_music_time(),
            frames_to_music_time(4096.0, 48_000)
        );
        let (frames, remainder) = out.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert!(frames.iter().all(|f| *f == [40960, 40960, 32768, 32768]));
    }

    #[test]
    fn pause_cuts_active_voices_and_allows_an_ending_clip_over_frozen_bgm() {
        let sr = 1000;
        let (mut tx, rx) = RingBuffer::new(16);
        let mut bank = HitsoundBank::default();
        let id = bank.push(constant_bgm(sr, 10, 0.25));
        let mut mixer = AudioMixer::new(
            sr,
            constant_bgm(sr, 10, 0.5),
            bank,
            rx,
            Arc::new(ClockAnchorSlot::new()),
        );
        let mut out = [0.; 2];
        tx.push(AudioCommand::Play).unwrap();
        tx.push(AudioCommand::TriggerHitsound { id, gain: 1. })
            .unwrap();
        mixer.render_frames(&mut out, 2, HostTime::ZERO);
        assert_eq!(out, [0.75; 2]);
        tx.push(AudioCommand::Pause).unwrap();
        let frozen = mixer.render_frames(&mut out, 2, HostTime::from_millis(1));
        assert_eq!(out, [0.; 2]);
        tx.push(AudioCommand::TriggerHitsound { id, gain: 1. })
            .unwrap();
        let end = mixer.render_frames(&mut out, 2, HostTime::from_millis(2));
        assert_eq!(end.audio_time, frozen.audio_time);
        assert_eq!(out, [0.25; 2]);
        tx.push(AudioCommand::Pause).unwrap();
        tx.push(AudioCommand::Play).unwrap();
        mixer.render_frames(&mut out, 2, HostTime::from_millis(3));
        assert_eq!(out, [0.5; 2]);
    }

    #[test]
    fn loop_music_wraps_at_requested_period() {
        let sr = 1000;
        let (mut tx, rx) = RingBuffer::new(16);
        let mut bank = HitsoundBank::default();
        let id = bank.push(Arc::new(PcmBuffer {
            sample_rate: sr,
            channels: 2,
            samples: vec![0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4],
        }));
        let mut mixer = AudioMixer::new(
            sr,
            constant_bgm(sr, 8, 0.0),
            bank,
            rx,
            Arc::new(ClockAnchorSlot::new()),
        );
        tx.push(AudioCommand::Play).unwrap();
        tx.push(AudioCommand::LoopMusic {
            id,
            gain: 1.0,
            period_sec: 0.002,
        })
        .unwrap();
        let mut out = [0.; 2 * 5];
        mixer.render_frames(&mut out, 2, HostTime::ZERO);
        assert_eq!(&out[..8], &[0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.2, 0.2]);
    }

    #[test]
    fn negative_preroll_outputs_silence_then_crosses_zero_seamlessly() {
        let sr = 1000; // 1 frame == 1 ms
        let (mut tx, rx) = RingBuffer::new(16);
        let slot = Arc::new(ClockAnchorSlot::new());
        let mut mixer = AudioMixer::new(
            sr,
            constant_bgm(sr, 500, 0.4),
            HitsoundBank::default(),
            rx,
            slot.clone(),
        );

        tx.push(AudioCommand::Seek {
            target: MusicTime::from_millis(-10),
            generation: 2,
        })
        .unwrap();
        tx.push(AudioCommand::Play).unwrap();

        let mut out = vec![0.0_f32; 20 * 2]; // 20ms block: [-10ms .. +10ms)
        let anchor = mixer.render_frames(&mut out, 2, HostTime::from_millis(100));
        assert_eq!(anchor.audio_time, MusicTime::from_millis(-10));
        assert_eq!(anchor.generation, 2);

        // First 10 frames are pre-roll silence; frames 10..20 are BGM (0.4).
        for f in 0..10 {
            assert_eq!(out[f * 2], 0.0, "pre-roll frame {f} must be silent");
        }
        for f in 10..20 {
            assert!(
                (out[f * 2] - 0.4).abs() < 1e-6,
                "post-zero frame {f} must play BGM"
            );
        }
        assert_eq!(slot.load(), Some(anchor));
    }

    #[test]
    fn sample_accurate_scheduled_hitsound_and_playback_rate() {
        let sr = 48_000;
        let (mut tx, rx) = RingBuffer::new(16);
        let slot = Arc::new(ClockAnchorSlot::new());
        let mut bank = HitsoundBank::default();
        let click_id = bank.push(impulse_hitsound(sr, 0.75));
        let mut mixer = AudioMixer::new(sr, constant_bgm(sr, sr as usize, 0.0), bank, rx, slot);

        // Schedule at 10ms = frame 480 at 1.0x, or reached at frame 240 at 2.0x!
        tx.push(AudioCommand::SetRate(2.0)).unwrap();
        tx.push(AudioCommand::ScheduleHitsound {
            id: click_id,
            music_time: MusicTime::from_millis(10),
            gain: 1.0,
        })
        .unwrap();
        tx.push(AudioCommand::Play).unwrap();

        let mut out = vec![0.0_f32; 512 * 2];
        mixer.render_frames(&mut out, 2, HostTime::ZERO);

        let peak_frame = (0..512)
            .find(|&f| (out[f * 2] - 0.75).abs() < 1e-5)
            .expect("scheduled impulse must fire within block");
        assert!(
            peak_frame.abs_diff(240) <= 1,
            "expected sample-accurate onset near frame 240, got {peak_frame}"
        );
    }

    #[test]
    fn sixty_four_voice_saturation_never_panics_or_allocates() {
        let sr = 48_000;
        let (mut tx, rx) = RingBuffer::new(256);
        let slot = Arc::new(ClockAnchorSlot::new());
        let mut bank = HitsoundBank::default();
        let id = bank.push(impulse_hitsound(sr, 0.5));
        let mut mixer = AudioMixer::new(sr, constant_bgm(sr, 1024, 0.0), bank, rx, slot);

        for _ in 0..100 {
            tx.push(AudioCommand::TriggerHitsound { id, gain: 0.2 })
                .unwrap();
        }
        let mut out = vec![0.0_f32; 128 * 2];
        mixer.render_frames(&mut out, 2, HostTime::ZERO);
        assert!(out[0] <= 1.0 && out[0] >= -1.0);
    }

    #[test]
    fn music_and_hitsound_volumes_are_independent_including_ending_loop() {
        let sr = 1000;
        let (mut tx, rx) = RingBuffer::new(16);
        let mut bank = HitsoundBank::default();
        let hs_id = bank.push(constant_bgm(sr, 4, 0.5));
        let end_id = bank.push(constant_bgm(sr, 4, 0.4));
        let mut mixer = AudioMixer::new(
            sr,
            constant_bgm(sr, 4, 0.5),
            bank,
            rx,
            Arc::new(ClockAnchorSlot::new()),
        );
        tx.push(AudioCommand::SetMusicVolume(0.2)).unwrap();
        tx.push(AudioCommand::SetHitsoundVolume(0.5)).unwrap();
        tx.push(AudioCommand::Play).unwrap();
        tx.push(AudioCommand::TriggerHitsound {
            id: hs_id,
            gain: 1.0,
        })
        .unwrap();
        let mut out = [0.0_f32; 2];
        mixer.render_frames(&mut out, 2, HostTime::ZERO);
        // BGM (0.5 * 0.2 = 0.1) + hitsound (0.5 * 0.5 = 0.25) = 0.35.
        assert!((out[0] - 0.35).abs() < 1e-6, "got {}", out[0]);

        tx.push(AudioCommand::Pause).unwrap();
        tx.push(AudioCommand::SetHitsoundVolume(0.0)).unwrap();
        tx.push(AudioCommand::LoopMusic {
            id: end_id,
            gain: 1.0,
            period_sec: 0.004,
        })
        .unwrap();
        mixer.render_frames(&mut out, 2, HostTime::from_millis(1));
        // Ending music uses music_volume (0.4 * 0.2 = 0.08), unaffected by hitsound_volume = 0.
        assert!((out[0] - 0.08).abs() < 1e-6, "got {}", out[0]);
    }

    #[test]
    fn chunked_scheduling_fires_beyond_1024_hitsounds() {
        let sr = 1000;
        let (mut tx, rx) = RingBuffer::new(256);
        let mut bank = HitsoundBank::default();
        let hs_id = bank.push(constant_bgm(sr, 2, 0.5));
        let mut mixer = AudioMixer::new(
            sr,
            constant_bgm(sr, 10_000, 0.0),
            bank,
            rx,
            Arc::new(ClockAnchorSlot::new()),
        );
        tx.push(AudioCommand::Play).unwrap();

        let total_notes = 1500_usize;
        let note_spacing_frames = 4_usize;
        let total_frames = total_notes * note_spacing_frames + 16;
        let mut audio = vec![0.0_f32; total_frames * 2];
        let mut next_note = 0_usize;
        let mut pos = 0_usize;
        while pos < total_frames {
            let block = (total_frames - pos).min(128);
            let block_end = pos + block;
            while next_note < total_notes && next_note * note_spacing_frames < block_end {
                let frame = next_note * note_spacing_frames;
                tx.push(AudioCommand::ScheduleHitsound {
                    id: hs_id,
                    music_time: MusicTime::from_millis(frame as i64),
                    gain: 1.0,
                })
                .unwrap();
                next_note += 1;
            }
            mixer.render_frames(&mut audio[pos * 2..block_end * 2], 2, HostTime::ZERO);
            pos = block_end;
        }
        // Verify hitsounds both before and well past the 1024th note fired cleanly.
        assert!((audio[100 * note_spacing_frames * 2] - 0.5).abs() < 1e-6);
        assert!((audio[1200 * note_spacing_frames * 2] - 0.5).abs() < 1e-6);
        assert!((audio[1499 * note_spacing_frames * 2] - 0.5).abs() < 1e-6);
    }
}
