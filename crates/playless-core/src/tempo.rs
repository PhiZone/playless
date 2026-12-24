use core::fmt;

use crate::time::{Beat, MusicTime};

const NANOS_PER_MINUTE_F64: f64 = 60_000_000_000.0;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TempoChange {
    pub start_beat: Beat,
    pub bpm: f64,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TempoSegment {
    pub start_beat: Beat,
    pub start_time: MusicTime,
    pub bpm: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TempoError {
    Empty,
    NonPositiveOrInvalidBpm { index: usize },
    DuplicateOrUnsortedBeat { index: usize },
}

impl fmt::Display for TempoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "TempoMap requires at least one TempoChange"),
            Self::NonPositiveOrInvalidBpm { index } => {
                write!(
                    f,
                    "TempoChange at index {index} has non-positive or non-finite BPM"
                )
            }
            Self::DuplicateOrUnsortedBeat { index } => {
                write!(
                    f,
                    "TempoChange at index {index} is not strictly after the previous beat"
                )
            }
        }
    }
}

/// Strictly monotonic bijection between `Beat` and `MusicTime`.
/// Non-monotonic effects such as stops and warps belong in `MusicalTimeline`.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoMap {
    segments: Vec<TempoSegment>,
}

impl TempoMap {
    /// Builds a `TempoMap` from strictly increasing `start_beat` entries.
    /// `anchor_time` specifies the `MusicTime` at `changes[0].start_beat` (usually `MusicTime::ZERO`).
    pub fn new(changes: &[TempoChange], anchor_time: MusicTime) -> Result<Self, TempoError> {
        if changes.is_empty() {
            return Err(TempoError::Empty);
        }

        let mut segments = Vec::with_capacity(changes.len());
        for (i, ch) in changes.iter().enumerate() {
            if !ch.bpm.is_finite() || ch.bpm <= 0.0 {
                return Err(TempoError::NonPositiveOrInvalidBpm { index: i });
            }
            if i == 0 {
                segments.push(TempoSegment {
                    start_beat: ch.start_beat,
                    start_time: anchor_time,
                    bpm: ch.bpm,
                });
            } else {
                let prev = &segments[i - 1];
                if ch.start_beat <= prev.start_beat {
                    return Err(TempoError::DuplicateOrUnsortedBeat { index: i });
                }
                let delta_beats = ch.start_beat - prev.start_beat;
                let delta_nanos = beats_to_nanos(delta_beats, prev.bpm);
                segments.push(TempoSegment {
                    start_beat: ch.start_beat,
                    start_time: MusicTime(prev.start_time.0 + delta_nanos),
                    bpm: ch.bpm,
                });
            }
        }

        Ok(Self { segments })
    }

    pub fn constant(bpm: f64) -> Result<Self, TempoError> {
        Self::new(
            &[TempoChange {
                start_beat: Beat::ZERO,
                bpm,
            }],
            MusicTime::ZERO,
        )
    }

    #[inline]
    pub fn segments(&self) -> &[TempoSegment] {
        &self.segments
    }

    /// Converts a musical beat to `MusicTime` in O(log N).
    /// Beats earlier than `segments[0].start_beat` extrapolate backwards using the first BPM.
    pub fn beat_to_time(&self, beat: Beat) -> MusicTime {
        let idx = match self.segments.binary_search_by(|s| s.start_beat.cmp(&beat)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        let seg = &self.segments[idx];
        let delta = beat - seg.start_beat;
        let delta_nanos = beats_to_nanos(delta, seg.bpm);
        MusicTime(seg.start_time.0 + delta_nanos)
    }

    /// Converts a `MusicTime` to `Beat` in O(log N).
    pub fn time_to_beat(&self, time: MusicTime) -> Beat {
        let idx = match self.segments.binary_search_by(|s| s.start_time.cmp(&time)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        let seg = &self.segments[idx];
        let dt_nanos = (time.0 as i128) - (seg.start_time.0 as i128);
        if dt_nanos == 0 {
            return seg.start_beat;
        }
        let delta_beats_f64 = (dt_nanos as f64 * seg.bpm) / NANOS_PER_MINUTE_F64;
        let delta_beat = f64_to_beat(delta_beats_f64, dt_nanos, seg.bpm);
        seg.start_beat + delta_beat
    }

    pub fn bpm_at_time(&self, time: MusicTime) -> f64 {
        let idx = match self.segments.binary_search_by(|s| s.start_time.cmp(&time)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        self.segments[idx].bpm
    }

    pub fn bpm_at_beat(&self, beat: Beat) -> f64 {
        let idx = match self.segments.binary_search_by(|s| s.start_beat.cmp(&beat)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        self.segments[idx].bpm
    }
}

#[inline]
fn beats_to_nanos(beat: Beat, bpm: f64) -> i64 {
    let num = beat.num as f64 * NANOS_PER_MINUTE_F64;
    let den = beat.den as f64 * bpm;
    (num / den).round_ties_even() as i64
}

fn f64_to_beat(delta_beats_f64: f64, expected_nanos: i128, bpm: f64) -> Beat {
    let whole = delta_beats_f64.floor() as i64;
    let frac = delta_beats_f64 - whole as f64;
    if frac.abs() < 1e-12 {
        return Beat::from_whole(whole);
    }

    // Try a small-denominator rational approximation first so exact tuplets (e.g. 1/3, 1/6, 1/7)
    // survive beat -> time -> beat round-trips without quantization error.
    if let Some((num, den)) = approximate_fraction(frac, 10_000) {
        let candidate = Beat::from_triple(whole, num, den);
        if (beats_to_nanos(candidate, bpm) as i128 - expected_nanos).abs() <= 1 {
            return candidate;
        }
    }

    const FALLBACK_DEN: i64 = 1_000_000;
    let num = (frac * FALLBACK_DEN as f64).round_ties_even() as i64;
    Beat::from_triple(whole, num, FALLBACK_DEN)
}

fn approximate_fraction(target: f64, max_den: i64) -> Option<(i64, i64)> {
    // Continued fraction expansion in [0, 1].
    let mut x = target;
    let mut h0: i64 = 0;
    let mut k0: i64 = 1;
    let mut h1: i64 = 1;
    let mut k1: i64 = 0;

    for _ in 0..32 {
        let a = x.floor() as i64;
        let h2 = a.saturating_mul(h1).saturating_add(h0);
        let k2 = a.saturating_mul(k1).saturating_add(k0);
        if k2 > max_den {
            break;
        }
        h0 = h1;
        k0 = k1;
        h1 = h2;
        k1 = k2;

        let err = (h1 as f64 / k1 as f64 - target).abs();
        if err < 1e-11 {
            return Some((h1, k1));
        }

        let rem = x - a as f64;
        if rem < 1e-12 {
            break;
        }
        x = 1.0 / rem;
    }

    if k1 > 0 { Some((h1, k1)) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_bpm_and_negative_lead_in() {
        let map = TempoMap::constant(120.0).unwrap();
        assert_eq!(map.beat_to_time(Beat::ZERO), MusicTime::ZERO);
        assert_eq!(
            map.beat_to_time(Beat::from_whole(2)),
            MusicTime::from_millis(1000)
        );
        assert_eq!(
            map.beat_to_time(Beat::from_whole(-1)),
            MusicTime::from_millis(-500)
        );
        assert_eq!(
            map.time_to_beat(MusicTime::from_millis(-500)),
            Beat::from_whole(-1)
        );
    }

    #[test]
    fn multi_bpm_round_trip_long_duration_no_drift() {
        let map = TempoMap::new(
            &[
                TempoChange {
                    start_beat: Beat::ZERO,
                    bpm: 120.0,
                },
                TempoChange {
                    start_beat: Beat::from_whole(4),
                    bpm: 180.0,
                },
                TempoChange {
                    start_beat: Beat::from_whole(16),
                    bpm: 150.0,
                },
            ],
            MusicTime::ZERO,
        )
        .unwrap();

        // Beat 0..4 @ 120 BPM = 2000ms
        // Beat 4..16 (12 beats) @ 180 BPM = 4000ms -> Beat 16 at 6000ms
        assert_eq!(
            map.beat_to_time(Beat::from_whole(16)),
            MusicTime::from_millis(6000)
        );

        // 10+ minutes later at Beat 1516 (1500 beats @ 150 BPM = 600,000ms) -> 606,000ms
        let target_beat = Beat::from_triple(1516, 1, 3);
        let t = map.beat_to_time(target_beat);
        assert_eq!(map.time_to_beat(t), target_beat);
        assert!((t.as_millis_f64() - (606_000.0 + 400.0 / 3.0)).abs() < 0.001);
    }

    #[test]
    fn validation_rejects_invalid_inputs() {
        assert_eq!(TempoMap::new(&[], MusicTime::ZERO), Err(TempoError::Empty));
        assert_eq!(
            TempoMap::constant(0.0),
            Err(TempoError::NonPositiveOrInvalidBpm { index: 0 })
        );
        assert_eq!(
            TempoMap::new(
                &[
                    TempoChange {
                        start_beat: Beat::from_whole(4),
                        bpm: 120.0
                    },
                    TempoChange {
                        start_beat: Beat::from_whole(4),
                        bpm: 140.0
                    },
                ],
                MusicTime::ZERO,
            ),
            Err(TempoError::DuplicateOrUnsortedBeat { index: 1 })
        );
    }
}
