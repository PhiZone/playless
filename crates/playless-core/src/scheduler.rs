use crate::time::MusicTime;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledEvent<T> {
    pub id: u64,
    pub time: MusicTime,
    pub payload: T,
}

/// Deterministic timeline event scheduler supporting forward progression,
/// arbitrary seeking (for scrubbing/looping), and live event replacement (for chart editing).
#[derive(Clone, Debug)]
pub struct EventScheduler<T> {
    events: Vec<ScheduledEvent<T>>,
    cursor: usize,
    last_time: Option<MusicTime>,
}

impl<T> Default for EventScheduler<T> {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl<T> EventScheduler<T> {
    pub fn new(mut events: Vec<ScheduledEvent<T>>) -> Self {
        events.sort_by_key(|e| (e.time, e.id));
        Self {
            events,
            cursor: 0,
            last_time: None,
        }
    }

    #[inline]
    pub fn events(&self) -> &[ScheduledEvent<T>] {
        &self.events
    }

    /// Replaces all scheduled events (e.g. from a live chart edit) and re-positions
    /// the cursor so already-passed events before `current_time` do not re-fire.
    pub fn replace_events(&mut self, mut events: Vec<ScheduledEvent<T>>, current_time: MusicTime) {
        events.sort_by_key(|e| (e.time, e.id));
        self.events = events;
        self.seek(current_time);
    }

    /// Repositions the cursor for a jump/loop to `target`. Events strictly before
    /// `target` are marked already passed; events at or after `target` will fire
    /// when playback reaches them.
    pub fn seek(&mut self, target: MusicTime) {
        self.cursor = self.events.partition_point(|e| e.time < target);
        self.last_time = Some(target);
    }

    /// Advances up to `target` (inclusive) and returns the slice of newly triggered events.
    /// If `target` stepped backwards (e.g. loop wrap), resets the cursor to `target`
    /// without firing skipped events backward.
    pub fn advance_to(&mut self, target: MusicTime) -> &[ScheduledEvent<T>] {
        if let Some(prev) = self.last_time
            && target < prev
        {
            self.seek(target);
            return &[];
        }
        let start = self.cursor;
        while self.cursor < self.events.len() && self.events[self.cursor].time <= target {
            self.cursor += 1;
        }
        self.last_time = Some(target);
        &self.events[start..self.cursor]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_seek_and_loop_wrap() {
        let mut sched = EventScheduler::new(vec![
            ScheduledEvent {
                id: 1,
                time: MusicTime::from_millis(100),
                payload: "a",
            },
            ScheduledEvent {
                id: 2,
                time: MusicTime::from_millis(200),
                payload: "b",
            },
            ScheduledEvent {
                id: 3,
                time: MusicTime::from_millis(300),
                payload: "c",
            },
        ]);

        let fired: Vec<_> = sched
            .advance_to(MusicTime::from_millis(200))
            .iter()
            .map(|e| e.payload)
            .collect();
        assert_eq!(fired, vec!["a", "b"]);

        // Backward jump (loop wrap to 50ms) resets cleanly without firing, then re-fires from 100ms.
        assert!(sched.advance_to(MusicTime::from_millis(50)).is_empty());
        let fired_again: Vec<_> = sched
            .advance_to(MusicTime::from_millis(150))
            .iter()
            .map(|e| e.payload)
            .collect();
        assert_eq!(fired_again, vec!["a"]);
    }
}
