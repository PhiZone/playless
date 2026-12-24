use core::fmt;

use crate::tempo::TempoMap;
use crate::time::{Beat, MusicTime, RealDuration};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TimeSignature {
    pub numerator: u16,
    pub denominator: u16,
}

impl Default for TimeSignature {
    fn default() -> Self {
        Self {
            numerator: 4,
            denominator: 4,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MeterChange {
    pub start_beat: Beat,
    pub signature: TimeSignature,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeterError {
    Empty,
    InvalidSignature { index: usize },
    DuplicateOrUnsortedBeat { index: usize },
}

impl fmt::Display for MeterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "MeterMap requires at least one MeterChange"),
            Self::InvalidSignature { index } => {
                write!(
                    f,
                    "MeterChange at index {index} has zero numerator or denominator"
                )
            }
            Self::DuplicateOrUnsortedBeat { index } => {
                write!(
                    f,
                    "MeterChange at index {index} is not strictly after the previous beat"
                )
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeterMap {
    changes: Vec<MeterChange>,
}

impl Default for MeterMap {
    fn default() -> Self {
        Self {
            changes: vec![MeterChange {
                start_beat: Beat::ZERO,
                signature: TimeSignature::default(),
            }],
        }
    }
}

impl MeterMap {
    pub fn new(changes: Vec<MeterChange>) -> Result<Self, MeterError> {
        if changes.is_empty() {
            return Err(MeterError::Empty);
        }
        for (i, ch) in changes.iter().enumerate() {
            if ch.signature.numerator == 0 || ch.signature.denominator == 0 {
                return Err(MeterError::InvalidSignature { index: i });
            }
            if i > 0 && ch.start_beat <= changes[i - 1].start_beat {
                return Err(MeterError::DuplicateOrUnsortedBeat { index: i });
            }
        }
        Ok(Self { changes })
    }

    pub fn signature_at(&self, beat: Beat) -> TimeSignature {
        let idx = match self.changes.binary_search_by(|c| c.start_beat.cmp(&beat)) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        self.changes[idx].signature
    }

    pub fn changes(&self) -> &[MeterChange] {
        &self.changes
    }
}

/// Non-monotonic musical timeline gimmicks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TimingEvent {
    /// Freezes musical beat progression at `beat` for `duration` of real music time.
    Stop { beat: Beat, duration: RealDuration },
    /// Instantly skips `delta_beat` forward at `start_beat` in zero music time.
    Warp { start_beat: Beat, delta_beat: Beat },
}

impl TimingEvent {
    #[inline]
    pub fn beat(&self) -> Beat {
        match *self {
            Self::Stop { beat, .. } => beat,
            Self::Warp { start_beat, .. } => start_beat,
        }
    }
}

/// Disambiguates left/right limits at discontinuities caused by `Stop` or `Warp`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Continuity {
    Left,
    Right,
}

/// Complete musical timeline combining a strictly bijective `TempoMap`, `MeterMap`,
/// and optional non-monotonic `TimingEvent`s (`Stop` / `Warp`).
///
/// Carries a monotonic `version` counter so chart editors can mutate timing data
/// in-place and notify downstream caches/UI cleanly.
#[derive(Clone, Debug, PartialEq)]
pub struct MusicalTimeline {
    tempo_map: TempoMap,
    meter_map: MeterMap,
    timing_events: Vec<TimingEvent>,
    version: u64,
}

impl MusicalTimeline {
    pub fn new(
        tempo_map: TempoMap,
        meter_map: MeterMap,
        mut timing_events: Vec<TimingEvent>,
    ) -> Self {
        timing_events.sort_by_key(TimingEvent::beat);
        Self {
            tempo_map,
            meter_map,
            timing_events,
            version: 1,
        }
    }

    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    #[inline]
    pub fn tempo_map(&self) -> &TempoMap {
        &self.tempo_map
    }

    #[inline]
    pub fn meter_map(&self) -> &MeterMap {
        &self.meter_map
    }

    #[inline]
    pub fn timing_events(&self) -> &[TimingEvent] {
        &self.timing_events
    }

    /// Editor-friendly live replacement of the TempoMap (increments `version`).
    pub fn replace_tempo_map(&mut self, tempo_map: TempoMap) {
        self.tempo_map = tempo_map;
        self.version += 1;
    }

    /// Editor-friendly live replacement of MeterMap (increments `version`).
    pub fn replace_meter_map(&mut self, meter_map: MeterMap) {
        self.meter_map = meter_map;
        self.version += 1;
    }

    /// Editor-friendly live replacement of TimingEvents (increments `version`).
    pub fn set_timing_events(&mut self, mut events: Vec<TimingEvent>) {
        events.sort_by_key(TimingEvent::beat);
        self.timing_events = events;
        self.version += 1;
    }

    /// Maps a `Beat` to its `(entry_time, exit_time)` span on the `MusicTime` axis.
    /// Without a `Stop` at `beat`, `entry_time == exit_time`.
    pub fn beat_to_time_span(&self, beat: Beat) -> (MusicTime, MusicTime) {
        let mut warp_shift = Beat::ZERO;
        let mut stop_before = RealDuration::ZERO;
        let mut stop_at = RealDuration::ZERO;

        for ev in &self.timing_events {
            match *ev {
                TimingEvent::Stop { beat: sb, duration } => {
                    if sb < beat {
                        stop_before += duration;
                    } else if sb == beat {
                        stop_at += duration;
                    }
                }
                TimingEvent::Warp {
                    start_beat,
                    delta_beat,
                } => {
                    if start_beat < beat {
                        warp_shift += delta_beat;
                    }
                }
            }
        }

        let effective_beat = beat - warp_shift;
        let base = self.tempo_map.beat_to_time(effective_beat);
        let entry = base + stop_before;
        let exit = entry + stop_at;
        (entry, exit)
    }

    /// Convenience helper returning the entry `MusicTime` of `beat`.
    #[inline]
    pub fn beat_to_time(&self, beat: Beat) -> MusicTime {
        self.beat_to_time_span(beat).0
    }

    /// Evaluates the musical beat at `time`, explicitly resolving `Stop`/`Warp`
    /// discontinuities via `continuity` (`Left` vs `Right`).
    pub fn beat_at(&self, time: MusicTime, continuity: Continuity) -> Beat {
        if self.timing_events.is_empty() {
            return self.tempo_map.time_to_beat(time);
        }

        let mut acc_stop = RealDuration::ZERO;
        let mut acc_warp = Beat::ZERO;

        for ev in &self.timing_events {
            match *ev {
                TimingEvent::Stop { beat, duration } => {
                    let effective_beat = beat - acc_warp;
                    let entry = self.tempo_map.beat_to_time(effective_beat) + acc_stop;
                    let exit = entry + duration;
                    if time < entry || (time == entry && continuity == Continuity::Left) {
                        let base_time = time - acc_stop;
                        return self.tempo_map.time_to_beat(base_time) + acc_warp;
                    }
                    if time < exit || (time == exit && continuity == Continuity::Left) {
                        return beat;
                    }
                    acc_stop += duration;
                }
                TimingEvent::Warp {
                    start_beat,
                    delta_beat,
                } => {
                    let effective_beat = start_beat - acc_warp;
                    let warp_time = self.tempo_map.beat_to_time(effective_beat) + acc_stop;
                    if time < warp_time || (time == warp_time && continuity == Continuity::Left) {
                        let base_time = time - acc_stop;
                        return self.tempo_map.time_to_beat(base_time) + acc_warp;
                    }
                    acc_warp += delta_beat;
                }
            }
        }

        let base_time = time - acc_stop;
        self.tempo_map.time_to_beat(base_time) + acc_warp
    }

    /// Returns the instantaneous BPM at `time` (0.0 if currently inside a `Stop`).
    pub fn bpm_at(&self, time: MusicTime, continuity: Continuity) -> f64 {
        let mut acc_stop = RealDuration::ZERO;
        let mut acc_warp = Beat::ZERO;

        for ev in &self.timing_events {
            match *ev {
                TimingEvent::Stop { beat, duration } => {
                    let entry = self.tempo_map.beat_to_time(beat - acc_warp) + acc_stop;
                    let exit = entry + duration;
                    if time > entry && time < exit {
                        return 0.0;
                    }
                    if (time == entry && continuity == Continuity::Right)
                        || (time == exit && continuity == Continuity::Left)
                    {
                        return 0.0;
                    }
                    if time >= exit {
                        acc_stop += duration;
                    }
                }
                TimingEvent::Warp {
                    start_beat,
                    delta_beat,
                } => {
                    let warp_time = self.tempo_map.beat_to_time(start_beat - acc_warp) + acc_stop;
                    if time > warp_time || (time == warp_time && continuity == Continuity::Right) {
                        acc_warp += delta_beat;
                    }
                }
            }
        }

        self.tempo_map.bpm_at_time(time - acc_stop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_and_warp_continuity_semantics() {
        // 120 BPM => 500ms per beat.
        let tempo = TempoMap::constant(120.0).unwrap();
        let timeline = MusicalTimeline::new(
            tempo,
            MeterMap::default(),
            vec![
                TimingEvent::Stop {
                    beat: Beat::from_whole(2),
                    duration: RealDuration::from_millis(500),
                },
                TimingEvent::Warp {
                    start_beat: Beat::from_whole(4),
                    delta_beat: Beat::from_whole(2),
                },
            ],
        );

        // Beat 2 occupies [1000ms, 1500ms].
        assert_eq!(
            timeline.beat_to_time_span(Beat::from_whole(2)),
            (MusicTime::from_millis(1000), MusicTime::from_millis(1500))
        );
        assert_eq!(
            timeline.beat_at(MusicTime::from_millis(1250), Continuity::Left),
            Beat::from_whole(2)
        );
        assert_eq!(
            timeline.bpm_at(MusicTime::from_millis(1250), Continuity::Left),
            0.0
        );

        // Beat 4 is at 2000ms + 500ms stop = 2500ms, where Warp jumps +2 beats -> Beat 6.
        assert_eq!(
            timeline.beat_at(MusicTime::from_millis(2500), Continuity::Left),
            Beat::from_whole(4)
        );
        assert_eq!(
            timeline.beat_at(MusicTime::from_millis(2500), Continuity::Right),
            Beat::from_whole(6)
        );
    }

    #[test]
    fn editor_mutation_bumps_version() {
        let mut timeline = MusicalTimeline::new(
            TempoMap::constant(120.0).unwrap(),
            MeterMap::default(),
            vec![],
        );
        assert_eq!(timeline.version(), 1);
        timeline.replace_tempo_map(TempoMap::constant(140.0).unwrap());
        assert_eq!(timeline.version(), 2);
        timeline.set_timing_events(vec![]);
        assert_eq!(timeline.version(), 3);
    }
}
