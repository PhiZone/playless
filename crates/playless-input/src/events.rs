use playless_core::{HostTime, MusicTime};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InputDeviceId(pub u32);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PointerId(pub u64);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PointerPhase {
    Down,
    Move,
    Up,
    Cancel,
}

/// Platform-independent key identifiers (mapped from winit / Android / iOS / Web).
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum KeyCode {
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    Space,
    Escape,
    Enter,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    BracketLeft,
    BracketRight,
    Minus,
    Equal,
    Comma,
    Period,
    Unknown(u32),
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RawInputKind {
    Pointer {
        id: PointerId,
        phase: PointerPhase,
        pos_px: [f32; 2],
        pos_norm: [f32; 2],
    },
    Key {
        code: KeyCode,
        pressed: bool,
    },
}

/// Raw hardware input captured at the platform boundary with its OS monotonic timestamp
/// (including unpacked historical / coalesced touch points).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RawInputEvent {
    pub device: InputDeviceId,
    pub host_time: HostTime,
    pub kind: RawInputKind,
}

/// Input event mapped onto the calibrated chart `MusicTime` axis for Mode judgement.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimestampedInput {
    pub device: InputDeviceId,
    pub host_time: HostTime,
    pub music_time: MusicTime,
    pub kind: RawInputKind,
}
