use core::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use playless_core::{ClockAnchor, HostTime, MusicTime};

/// Lock-free seqlock slot for sharing the latest `ClockAnchor` from the real-time
/// audio callback thread to the main simulation/render thread with zero mutex locks.
pub struct ClockAnchorSlot {
    seq: AtomicU64,
    audio_nanos: AtomicI64,
    host_nanos: AtomicI64,
    rate_bits: AtomicU64,
    generation: AtomicU64,
}

impl Default for ClockAnchorSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl ClockAnchorSlot {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            audio_nanos: AtomicI64::new(0),
            host_nanos: AtomicI64::new(0),
            rate_bits: AtomicU64::new(1.0_f64.to_bits()),
            generation: AtomicU64::new(0),
        }
    }

    /// Wait-free single-writer publish from the real-time audio thread.
    pub fn publish(&self, anchor: ClockAnchor) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        self.audio_nanos
            .store(anchor.audio_time.as_nanos(), Ordering::Relaxed);
        self.host_nanos
            .store(anchor.host_time.as_nanos(), Ordering::Relaxed);
        self.rate_bits
            .store(anchor.playback_rate.to_bits(), Ordering::Relaxed);
        self.generation.store(anchor.generation, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free reader load on the main/render thread. Returns `None` if no anchor
    /// has been published yet.
    pub fn load(&self) -> Option<ClockAnchor> {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if s1 & 1 == 1 {
                core::hint::spin_loop();
                continue;
            }
            let audio_nanos = self.audio_nanos.load(Ordering::Relaxed);
            let host_nanos = self.host_nanos.load(Ordering::Relaxed);
            let rate = f64::from_bits(self.rate_bits.load(Ordering::Relaxed));
            let generation = self.generation.load(Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return Some(ClockAnchor {
                    audio_time: MusicTime::from_nanos(audio_nanos),
                    host_time: HostTime::from_nanos(host_nanos),
                    playback_rate: rate,
                    generation,
                });
            }
        }
    }
}
