use crate::time::{HostTime, MusicTime, RealDuration};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClockSnapshot {
    pub audio_time: MusicTime,
    pub host_time: HostTime,
    pub playback_rate: f64,
    pub is_playing: bool,
    pub generation: u64,
}

/// Unified time authority interface across live audio playback, silent preview,
/// scrubbing/looping in editors & Web Viewer, and deterministic offline rendering.
pub trait ClockProvider {
    fn sample(&mut self, now: HostTime) -> ClockSnapshot;
    fn map_host_time(&self, event_host: HostTime) -> MusicTime;
    fn seek(&mut self, target: MusicTime);
    fn set_rate(&mut self, rate: f64);
    fn set_playing(&mut self, playing: bool);
}

fn wrap_loop(time: MusicTime, loop_region: Option<(MusicTime, MusicTime)>) -> MusicTime {
    if let Some((start, end)) = loop_region {
        let span = end.0 - start.0;
        if span > 0 && time.0 >= end.0 {
            let over = (time.0 - start.0).rem_euclid(span);
            return MusicTime(start.0 + over);
        }
    }
    time
}

/// Deterministic manual clock for offline rendering, unit tests, and Golden Tests.
#[derive(Clone, Debug)]
pub struct ManualClock {
    time: MusicTime,
    host_time: HostTime,
    rate: f64,
    playing: bool,
    generation: u64,
    loop_region: Option<(MusicTime, MusicTime)>,
}

impl ManualClock {
    pub fn new(initial: MusicTime) -> Self {
        Self {
            time: initial,
            host_time: HostTime::ZERO,
            rate: 1.0,
            playing: true,
            generation: 1,
            loop_region: None,
        }
    }

    pub fn set_time(&mut self, time: MusicTime) {
        self.time = wrap_loop(time, self.loop_region);
    }

    pub fn advance_by(&mut self, delta: RealDuration) {
        if self.playing {
            let scaled = delta.scale_f64(self.rate);
            self.time = wrap_loop(self.time + scaled, self.loop_region);
            self.host_time = self.host_time + delta;
        }
    }

    pub fn set_loop_region(&mut self, region: Option<(MusicTime, MusicTime)>) {
        self.loop_region = region;
    }

    #[inline]
    pub fn current_time(&self) -> MusicTime {
        self.time
    }
}

impl ClockProvider for ManualClock {
    fn sample(&mut self, now: HostTime) -> ClockSnapshot {
        self.host_time = now;
        ClockSnapshot {
            audio_time: self.time,
            host_time: now,
            playback_rate: self.rate,
            is_playing: self.playing,
            generation: self.generation,
        }
    }

    fn map_host_time(&self, _event_host: HostTime) -> MusicTime {
        self.time
    }

    fn seek(&mut self, target: MusicTime) {
        self.time = wrap_loop(target, self.loop_region);
        self.generation += 1;
    }

    fn set_rate(&mut self, rate: f64) {
        assert!(
            rate.is_finite() && rate > 0.0,
            "playback rate must be positive"
        );
        self.rate = rate;
    }

    fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
    }
}

/// Monotonic host clock for silent preview, Web autoplay-gated start, or Chart Editor scrubbing.
#[derive(Clone, Debug)]
pub struct MonotonicClock {
    anchor_music: MusicTime,
    anchor_host: Option<HostTime>,
    last_host: HostTime,
    rate: f64,
    playing: bool,
    generation: u64,
    loop_region: Option<(MusicTime, MusicTime)>,
}

impl MonotonicClock {
    pub fn new(initial: MusicTime) -> Self {
        Self {
            anchor_music: initial,
            anchor_host: None,
            last_host: HostTime::ZERO,
            rate: 1.0,
            playing: false,
            generation: 1,
            loop_region: None,
        }
    }

    pub fn set_loop_region(&mut self, region: Option<(MusicTime, MusicTime)>) {
        self.loop_region = region;
    }

    fn eval_at(&self, host: HostTime) -> MusicTime {
        let raw = match (self.playing, self.anchor_host) {
            (true, Some(ah)) => {
                let dt = host.duration_since(ah);
                self.anchor_music + dt.scale_f64(self.rate)
            }
            _ => self.anchor_music,
        };
        wrap_loop(raw, self.loop_region)
    }
}

impl ClockProvider for MonotonicClock {
    fn sample(&mut self, now: HostTime) -> ClockSnapshot {
        if self.anchor_host.is_none() {
            self.anchor_host = Some(now);
        }
        self.last_host = now;
        let current = self.eval_at(now);
        if self.playing {
            self.anchor_music = current;
            self.anchor_host = Some(now);
        }
        ClockSnapshot {
            audio_time: current,
            host_time: now,
            playback_rate: self.rate,
            is_playing: self.playing,
            generation: self.generation,
        }
    }

    fn map_host_time(&self, event_host: HostTime) -> MusicTime {
        self.eval_at(event_host)
    }

    fn seek(&mut self, target: MusicTime) {
        self.anchor_music = wrap_loop(target, self.loop_region);
        self.anchor_host = Some(self.last_host);
        self.generation += 1;
    }

    fn set_rate(&mut self, rate: f64) {
        assert!(
            rate.is_finite() && rate > 0.0,
            "playback rate must be positive"
        );
        if self.playing {
            self.anchor_music = self.eval_at(self.last_host);
            self.anchor_host = Some(self.last_host);
        }
        self.rate = rate;
    }

    fn set_playing(&mut self, playing: bool) {
        if self.playing != playing {
            if self.playing {
                self.anchor_music = self.eval_at(self.last_host);
            }
            self.anchor_host = Some(self.last_host);
            self.playing = playing;
        }
    }
}

/// Host-advanced clock synchronized to an external media element (e.g. browser
/// `HTMLAudioElement.currentTime`). Between external syncs it advances smoothly from
/// host time so visuals stay responsive even when media time updates at a lower rate.
///
/// Browser media clocks advance in render-quantum steps and are sampled at frame rate, so a
/// raw `currentTime` is a staircase with several milliseconds of jitter. After the first
/// (snapping) sync following a seek/start, further syncs only pull the host-advanced estimate
/// towards the media time by `sync_gain` of the error; errors beyond `snap_threshold`
/// (stalls, buffering, external seeks) still snap.
#[derive(Clone, Debug)]
pub struct MediaClock {
    anchor_music: MusicTime,
    anchor_host: Option<HostTime>,
    last_host: HostTime,
    rate: f64,
    playing: bool,
    generation: u64,
    needs_snap: bool,
    sync_gain: f64,
    snap_threshold: RealDuration,
}

impl MediaClock {
    pub fn new(initial: MusicTime) -> Self {
        Self {
            anchor_music: initial,
            anchor_host: None,
            last_host: HostTime::ZERO,
            rate: 1.0,
            playing: false,
            generation: 1,
            needs_snap: true,
            sync_gain: 0.1,
            snap_threshold: RealDuration::from_millis(30),
        }
    }

    pub fn with_smoothing(mut self, sync_gain: f64, snap_threshold: RealDuration) -> Self {
        self.sync_gain = sync_gain.clamp(0.01, 1.0);
        self.snap_threshold = snap_threshold;
        self
    }

    /// Feeds an authoritative media element timestamp observed at `host_now`.
    ///
    /// The first sync after construction, seek, or resume snaps; later small errors are
    /// low-pass filtered so staircase media time does not become visual/input jitter.
    pub fn sync_media_time(&mut self, host_now: HostTime, media_time: MusicTime) {
        let smooth = self.playing && !self.needs_snap && self.anchor_host.is_some();
        if smooth {
            let expected = self.eval_at(host_now);
            let error = media_time - expected;
            if error.abs() <= self.snap_threshold {
                self.anchor_music = expected + error.scale_f64(self.sync_gain);
                self.anchor_host = Some(host_now);
                self.last_host = host_now;
                return;
            }
        }
        self.anchor_music = media_time;
        self.anchor_host = Some(host_now);
        self.last_host = host_now;
        self.needs_snap = false;
    }

    fn eval_at(&self, host: HostTime) -> MusicTime {
        match (self.playing, self.anchor_host) {
            (true, Some(ah)) => self.anchor_music + host.duration_since(ah).scale_f64(self.rate),
            _ => self.anchor_music,
        }
    }
}

impl ClockProvider for MediaClock {
    fn sample(&mut self, now: HostTime) -> ClockSnapshot {
        if self.anchor_host.is_none() {
            self.anchor_host = Some(now);
        }
        self.last_host = now;
        let current = self.eval_at(now);
        if self.playing {
            self.anchor_music = current;
            self.anchor_host = Some(now);
        }
        ClockSnapshot {
            audio_time: current,
            host_time: now,
            playback_rate: self.rate,
            is_playing: self.playing,
            generation: self.generation,
        }
    }

    fn map_host_time(&self, event_host: HostTime) -> MusicTime {
        self.eval_at(event_host)
    }

    fn seek(&mut self, target: MusicTime) {
        self.anchor_music = target;
        self.anchor_host = Some(self.last_host);
        self.generation += 1;
        self.needs_snap = true;
    }

    fn set_rate(&mut self, rate: f64) {
        assert!(
            rate.is_finite() && rate > 0.0,
            "playback rate must be positive"
        );
        if self.playing {
            self.anchor_music = self.eval_at(self.last_host);
            self.anchor_host = Some(self.last_host);
        }
        self.rate = rate;
    }

    fn set_playing(&mut self, playing: bool) {
        if self.playing != playing {
            if self.playing {
                self.anchor_music = self.eval_at(self.last_host);
                self.anchor_host = Some(self.last_host);
            } else {
                // Re-anchor on the first sample after starting so resume does not skip a frame.
                self.anchor_host = None;
                self.needs_snap = true;
            }
            self.playing = playing;
        }
    }
}

/// Atomic progress anchor published by the real-time audio callback thread.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClockAnchor {
    pub audio_time: MusicTime,
    pub host_time: HostTime,
    pub playback_rate: f64,
    pub generation: u64,
}

/// Audio-to-Monotonic Phase-Locked Loop clock.
///
/// Prevents 120 Hz staircase micro-stutter caused by discrete audio buffer updates
/// (e.g. 128–512 samples) while staying locked to the hardware audio clock over
/// arbitrarily long sessions. Also handles negative pre-roll (`audio_time < 0`)
/// smoothly via `HostTime` before handing off to audio anchors at `>= 0`.
#[derive(Clone, Debug)]
pub struct AudioPllClock {
    estimated_music: MusicTime,
    last_host: Option<HostTime>,
    latest_anchor: Option<ClockAnchor>,
    rate: f64,
    playing: bool,
    generation: u64,
    snap_threshold: RealDuration,
    /// Fraction of phase error corrected per `sample()` step (e.g., 0.15).
    pll_gain: f64,
    /// Maximum correction per frame as a fraction of frame delta `dt` (default 0.02 = ±2%).
    max_slew_ratio: f64,
}

impl AudioPllClock {
    pub fn new(initial: MusicTime) -> Self {
        Self {
            estimated_music: initial,
            last_host: None,
            latest_anchor: None,
            rate: 1.0,
            playing: false,
            generation: 1,
            snap_threshold: RealDuration::from_millis(15),
            pll_gain: 0.15,
            max_slew_ratio: 0.02,
        }
    }

    pub fn with_tuning(mut self, snap_threshold: RealDuration, pll_gain: f64) -> Self {
        self.snap_threshold = snap_threshold;
        self.pll_gain = pll_gain.clamp(0.01, 1.0);
        self
    }

    pub fn with_slew_limit(mut self, max_slew_ratio: f64) -> Self {
        self.max_slew_ratio = max_slew_ratio.clamp(0.001, 1.0);
        self
    }

    /// Computes a PLL hard-snap threshold that scales with the audio buffer period
    /// so large-buffer devices do not spuriously snap on normal callback jitter.
    pub fn adaptive_snap_threshold(buffer_latency: RealDuration) -> RealDuration {
        let min_ns = RealDuration::from_millis(15).as_nanos();
        let max_ns = RealDuration::from_millis(150).as_nanos();
        let scaled = buffer_latency.scale_f64(1.5).as_nanos();
        RealDuration::from_nanos(scaled.clamp(min_ns, max_ns))
    }

    pub fn set_snap_threshold(&mut self, threshold: RealDuration) {
        let min_ns = RealDuration::from_millis(5).as_nanos();
        let max_ns = RealDuration::from_millis(500).as_nanos();
        self.snap_threshold = RealDuration::from_nanos(threshold.as_nanos().clamp(min_ns, max_ns));
    }

    /// Accepts a new hardware audio anchor from the audio thread.
    /// Stale anchors from previous seek generations are ignored.
    pub fn push_anchor(&mut self, anchor: ClockAnchor) {
        if anchor.generation < self.generation {
            return;
        }
        self.latest_anchor = Some(anchor);
    }

    fn expected_anchor_time_at(&self, now: HostTime) -> Option<MusicTime> {
        let anchor = self.latest_anchor?;
        if anchor.generation != self.generation {
            return None;
        }
        let dt = RealDuration(now.0 - anchor.host_time.0);
        Some(anchor.audio_time + dt.scale_f64(anchor.playback_rate))
    }
}

impl ClockProvider for AudioPllClock {
    fn sample(&mut self, now: HostTime) -> ClockSnapshot {
        if self.playing
            && let Some(prev) = self.last_host
        {
            let dt = now.duration_since(prev);
            self.estimated_music += dt.scale_f64(self.rate);

            // Only engage PLL correction once we have a matching-generation audio anchor
            // and we are in (or past) the active audio region (>= 0).
            if self.estimated_music >= MusicTime::ZERO
                && let Some(expected) = self.expected_anchor_time_at(now)
                && expected >= MusicTime::ZERO
            {
                let error = expected - self.estimated_music;
                if error.abs() > self.snap_threshold {
                    self.estimated_music = expected;
                } else {
                    // Normalize correction gain per 60 Hz reference frame so 120/240 Hz
                    // displays share the exact same phase convergence bandwidth.
                    let dt_sec = dt.as_secs_f64();
                    let eff_gain = if dt_sec > 0.0 {
                        1.0 - (1.0 - self.pll_gain).powf((dt_sec * 60.0).clamp(0.05, 4.0))
                    } else {
                        self.pll_gain
                    };
                    let raw_corr = error.scale_f64(eff_gain);
                    let max_step = dt.scale_f64(self.max_slew_ratio).abs();
                    let clamped = RealDuration(raw_corr.0.clamp(-max_step.0, max_step.0));
                    self.estimated_music += clamped;
                }
            }
        } else if !self.playing
            && let Some(anchor) = self.latest_anchor
            && anchor.generation == self.generation
            && anchor.audio_time >= MusicTime::ZERO
        {
            // Keep paused view aligned if an anchor settled right at pause.
            self.estimated_music = anchor.audio_time;
        }

        self.last_host = Some(now);
        ClockSnapshot {
            audio_time: self.estimated_music,
            host_time: now,
            playback_rate: self.rate,
            is_playing: self.playing,
            generation: self.generation,
        }
    }

    fn map_host_time(&self, event_host: HostTime) -> MusicTime {
        if !self.playing {
            return self.estimated_music;
        }
        if let Some(last) = self.last_host {
            let dt = RealDuration(event_host.0 - last.0);
            return self.estimated_music + dt.scale_f64(self.rate);
        }
        self.estimated_music
    }

    fn seek(&mut self, target: MusicTime) {
        self.estimated_music = target;
        self.latest_anchor = None;
        self.generation += 1;
    }

    fn set_rate(&mut self, rate: f64) {
        assert!(
            rate.is_finite() && rate > 0.0,
            "playback rate must be positive"
        );
        self.rate = rate;
    }

    fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pll_smooth_interpolation_under_coarse_audio_anchors_and_preroll() {
        let mut clk = AudioPllClock::new(MusicTime::from_millis(-100));
        clk.set_playing(true);

        // Pre-roll from -100ms to 0ms at 120Hz (~8.333ms/frame).
        let mut host_ns = 0i64;
        let frame_ns = 8_333_333i64;
        for _ in 0..12 {
            let snap = clk.sample(HostTime::from_nanos(host_ns));
            assert!(snap.audio_time <= MusicTime::from_millis(5));
            host_ns += frame_ns;
        }

        // Now in audio region; audio thread only pushes an anchor every ~20ms (2 frames),
        // with a small 2ms drift. Frame deltas should stay smooth (no 20ms staircase jumps).
        let mut prev_audio = clk.sample(HostTime::from_nanos(host_ns)).audio_time;
        for step in 1..=24 {
            host_ns += frame_ns;
            if step % 2 == 0 {
                clk.push_anchor(ClockAnchor {
                    audio_time: MusicTime::from_nanos(prev_audio.0 + frame_ns + 2_000_000),
                    host_time: HostTime::from_nanos(host_ns),
                    playback_rate: 1.0,
                    generation: 1,
                });
            }
            let snap = clk.sample(HostTime::from_nanos(host_ns));
            let delta = (snap.audio_time - prev_audio).as_millis_f64();
            assert!(
                (7.0..=10.5).contains(&delta),
                "unexpected frame step delta: {delta}ms"
            );
            prev_audio = snap.audio_time;
        }
    }

    #[test]
    fn pll_snaps_on_large_discrepancy_and_ignores_stale_generation() {
        let mut clk = AudioPllClock::new(MusicTime::ZERO);
        clk.set_playing(true);
        clk.sample(HostTime::from_millis(0));

        // Large 40ms error -> hard snap.
        clk.push_anchor(ClockAnchor {
            audio_time: MusicTime::from_millis(50),
            host_time: HostTime::from_millis(10),
            playback_rate: 1.0,
            generation: 1,
        });
        let snap = clk.sample(HostTime::from_millis(10));
        assert_eq!(snap.audio_time, MusicTime::from_millis(50));

        // Seek increments generation to 2; old generation=1 anchor is ignored.
        clk.seek(MusicTime::from_millis(200));
        clk.push_anchor(ClockAnchor {
            audio_time: MusicTime::from_millis(999),
            host_time: HostTime::from_millis(20),
            playback_rate: 1.0,
            generation: 1,
        });
        let snap2 = clk.sample(HostTime::from_millis(20));
        assert_eq!(snap2.audio_time, MusicTime::from_millis(210));
    }

    #[test]
    fn monotonic_clock_loop_region() {
        let mut clk = MonotonicClock::new(MusicTime::from_millis(1000));
        clk.set_loop_region(Some((
            MusicTime::from_millis(1000),
            MusicTime::from_millis(2000),
        )));
        clk.set_playing(true);
        assert_eq!(
            clk.sample(HostTime::from_millis(0)).audio_time,
            MusicTime::from_millis(1000)
        );
        assert_eq!(
            clk.sample(HostTime::from_millis(1500)).audio_time,
            MusicTime::from_millis(1500)
        );
    }

    #[test]
    fn pll_slew_limits_120hz_jitter_under_noisy_anchors() {
        let mut clk = AudioPllClock::new(MusicTime::ZERO);
        clk.set_playing(true);
        let frame_ns = 8_333_333i64; // 120 Hz
        let mut host_ns = 0i64;
        let mut prev = clk.sample(HostTime::from_nanos(host_ns)).audio_time;

        let mut max_jitter_ms = 0.0_f64;
        for step in 1..=1200 {
            host_ns += frame_ns;
            if step % 3 == 0 {
                // Simulate 50 ppm quartz drift + deterministic ±1.5 ms callback jitter.
                let drift_ns = (host_ns as f64 * 50e-6) as i64;
                let jitter_ns = if (step / 3) % 2 == 0 {
                    1_500_000
                } else {
                    -1_500_000
                };
                clk.push_anchor(ClockAnchor {
                    audio_time: MusicTime::from_nanos(host_ns + drift_ns + jitter_ns),
                    host_time: HostTime::from_nanos(host_ns),
                    playback_rate: 1.0,
                    generation: 1,
                });
            }
            let cur = clk.sample(HostTime::from_nanos(host_ns)).audio_time;
            let dt = (cur - prev).as_nanos();
            let jitter_ms = (dt - frame_ns).abs() as f64 / 1_000_000.0;
            max_jitter_ms = max_jitter_ms.max(jitter_ms);
            prev = cur;
        }

        assert!(
            max_jitter_ms < 0.30,
            "120Hz clock jitter exceeded 0.30ms budget: {max_jitter_ms:.4}ms"
        );
    }

    #[test]
    fn pll_convergence_is_frame_rate_independent() {
        let simulate = |frame_ns: i64, frames: i64| {
            let mut clk = AudioPllClock::new(MusicTime::ZERO).with_slew_limit(0.5);
            clk.set_playing(true);
            clk.sample(HostTime::ZERO);
            for step in 1..=frames {
                let host = HostTime::from_nanos(step * frame_ns);
                clk.push_anchor(ClockAnchor {
                    audio_time: MusicTime::from_nanos(step * frame_ns + 5_000_000),
                    host_time: host,
                    playback_rate: 1.0,
                    generation: 1,
                });
                clk.sample(host);
            }
            let total_ns = frames * frame_ns;
            (clk.sample(HostTime::from_nanos(total_ns)).audio_time.0 - total_ns) as f64 / 1e6
        };
        let err_60 = simulate(16_666_667, 6); // 100 ms
        let err_120 = simulate(8_333_333, 12); // 100 ms
        assert!(
            (err_60 - err_120).abs() < 0.15,
            "60Hz ({err_60:.3}ms) and 120Hz ({err_120:.3}ms) PLL convergence diverged"
        );
    }

    #[test]
    fn adaptive_snap_threshold_scales_with_audio_buffer_latency() {
        assert_eq!(
            AudioPllClock::adaptive_snap_threshold(RealDuration::from_millis(5)),
            RealDuration::from_millis(15)
        );
        assert_eq!(
            AudioPllClock::adaptive_snap_threshold(RealDuration::from_millis(40)),
            RealDuration::from_millis(60)
        );
        assert_eq!(
            AudioPllClock::adaptive_snap_threshold(RealDuration::from_millis(200)),
            RealDuration::from_millis(150)
        );
    }
}

#[cfg(test)]
mod media_clock_tests {
    use super::*;

    #[test]
    fn external_sync_reanchors_and_host_time_advances_between_syncs() {
        let mut clock = MediaClock::new(MusicTime::ZERO);
        clock.set_playing(true);
        let t0 = HostTime::from_millis(1000);
        clock.sync_media_time(t0, MusicTime::from_millis(5000));
        let snap = clock.sample(t0);
        assert_eq!(snap.audio_time, MusicTime::from_millis(5000));
        let snap = clock.sample(HostTime::from_millis(1016));
        assert_eq!(snap.audio_time, MusicTime::from_millis(5016));
        // 8 ms ahead of the host-advanced estimate (5032): only 10% of the error is applied.
        clock.sync_media_time(HostTime::from_millis(1032), MusicTime::from_millis(5040));
        let snap = clock.sample(HostTime::from_millis(1032));
        assert_eq!(snap.audio_time, MusicTime::from_micros(5032_800));
        clock.set_playing(false);
        let paused = clock.sample(HostTime::from_millis(1100));
        assert_eq!(paused.audio_time, MusicTime::from_micros(5032_800));
    }

    #[test]
    fn staircase_media_time_is_low_pass_filtered_but_large_errors_and_seeks_snap() {
        let mut clock = MediaClock::new(MusicTime::ZERO);
        clock.set_playing(true);
        clock.sample(HostTime::ZERO);
        clock.sync_media_time(HostTime::ZERO, MusicTime::ZERO);
        // Media time updates in 10 ms quanta while the host ticks at ~120 Hz: a raw re-anchor
        // would wobble by up to 10 ms; the filtered clock must stay within 2 ms of truth.
        let mut worst = 0.0_f64;
        for i in 1..=600i64 {
            let host_ns = i * 8_333_333;
            let host = HostTime::from_nanos(host_ns);
            let quantised = (host_ns / 10_000_000) * 10_000_000;
            clock.sync_media_time(host, MusicTime::from_nanos(quantised));
            let t = clock.sample(host).audio_time;
            if i > 120 {
                // Quantised media time lags truth by 5 ms on average.
                worst = worst.max(((t.0 - host_ns) as f64 / 1e6 + 5.0).abs());
            }
        }
        assert!(worst < 2.0, "filtered media clock wobbled {worst:.2} ms");

        // A 200 ms stall snaps immediately.
        let host = HostTime::from_millis(5_000);
        clock.sync_media_time(host, MusicTime::from_millis(4_800));
        assert_eq!(clock.sample(host).audio_time, MusicTime::from_millis(4_800));

        // A seek snaps even for a small jump.
        let host = HostTime::from_millis(5_016);
        clock.seek(MusicTime::from_millis(1_000));
        clock.sync_media_time(host, MusicTime::from_millis(1_010));
        assert_eq!(clock.sample(host).audio_time, MusicTime::from_millis(1_010));
    }
}
