//! Unified facade crate for the `playless` modular rhythm game runtime.
//!
//! Enable only the subsystems you need via Cargo features:
//! - Headless rule validation / replay scoring: `default-features = false, features = ["phigros", "runtime"]`
//! - Full rendering + PZC + Phigros + RPE compatibility: `features = ["full"]`

pub use playless_core as core;
pub use playless_draw as draw;
pub use playless_mode_api as mode_api;
pub use playless_package as package;

#[cfg(feature = "assets")]
pub use playless_assets as assets;
#[cfg(feature = "audio")]
pub use playless_audio as audio;
#[cfg(feature = "gameplay")]
pub use playless_gameplay as gameplay;
#[cfg(feature = "headless")]
pub use playless_platform_headless as headless;
#[cfg(feature = "input")]
pub use playless_input as input;
#[cfg(feature = "pzc")]
pub use playless_pzc as pzc;
#[cfg(feature = "render")]
pub use playless_render as render;
#[cfg(feature = "runtime")]
pub use playless_runtime as runtime;
#[cfg(feature = "ui")]
pub use playless_ui as ui;
#[cfg(feature = "video")]
pub use playless_video as video;

/// Built-in game mode implementations.
pub mod modes {
    #[cfg(feature = "phigros")]
    pub use playless_mode_phigros as phigros;
}
