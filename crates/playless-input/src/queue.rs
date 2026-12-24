use rtrb::{Consumer, Producer, RingBuffer};

use crate::events::RawInputEvent;

pub struct InputProducer {
    tx: Producer<RawInputEvent>,
}

pub struct InputConsumer {
    rx: Consumer<RawInputEvent>,
}

/// Creates a lock-free SPSC ring buffer between a dedicated input capture thread
/// and the single-threaded simulation/render loop.
pub fn raw_input_channel(capacity: usize) -> (InputProducer, InputConsumer) {
    let (tx, rx) = RingBuffer::new(capacity.max(16));
    (InputProducer { tx }, InputConsumer { rx })
}

impl InputProducer {
    /// Enqueues an input event without blocking. Returns `Err(event)` if full.
    #[inline]
    pub fn try_push(&mut self, event: RawInputEvent) -> Result<(), RawInputEvent> {
        self.tx.push(event).map_err(|e| match e {
            rtrb::PushError::Full(ev) => ev,
        })
    }
}

impl InputConsumer {
    /// Drains all currently queued events into `out` without allocating if capacity suffices.
    pub fn drain_into(&mut self, out: &mut Vec<RawInputEvent>) -> usize {
        let mut count = 0;
        while let Ok(ev) = self.rx.pop() {
            out.push(ev);
            count += 1;
        }
        count
    }
}
