//! Phigros drawing layers and HUD depths.
/// Dedicated full-viewport backdrop layer excluded from stage clipping.
pub const LAYER_BG_OUTER: u32 = 1;
/// Unified stage layer; global depth is expressed solely through `sort_key`.
pub const LAYER_STAGE: u32 = 0;

pub const SORT_BG_OUTER: i32 = i32::MIN;
/// Stage background depth (`z = 0`).
pub const SORT_BG: i32 = 0;
/// Canonical PhiZone HUD element depths (shared with `targetRange` selection semantics).
pub const HUD_DEPTH_PAUSE: f32 = 8.0;
pub const HUD_DEPTH_COMBO_NUMBER: f32 = 9.0;
pub const HUD_DEPTH_COMBO_LABEL: f32 = 10.0;
pub const HUD_DEPTH_SCORE: f32 = 11.0;
pub const HUD_DEPTH_ACCURACY: f32 = 12.0;
pub const HUD_DEPTH_PROGRESS: f32 = 13.0;
pub const HUD_DEPTH_NAME: f32 = 14.0;
pub const HUD_DEPTH_LEVEL: f32 = 15.0;

/// Sort key band for diagnostic/structural overlays rendered above all HUD elements.
pub const SORT_OVERLAY: i32 = 16_000;

#[inline]
pub fn depth_to_sort_key(z: f32) -> i32 {
    (z.clamp(-2_000_000.0, 2_000_000.0) * 1000.0).round() as i32
}
