//! Phigros gameplay with PZC v1 charts (`.pzc.json` / `.pzp`) and an optional RPE importer/player.
pub mod assets;
mod clip;
pub mod depth;
pub mod judge;
pub mod mode;
pub mod pzc;
pub mod render;
pub mod respack;
#[cfg(feature = "rpe-compat")]
pub mod rpe_compat;
pub mod rules;
#[cfg(test)]
mod tests;

pub use assets::{
    BACKGROUND_OUTER_DIM, BACKGROUND_OUTER_SATURATION, BackgroundStyle, CUSTOM_HITSOUND_BASE,
    EndingAssets, HitsoundClipSpec, PackAssetReport, PhigrosAssetSink, apply_background_texture,
    apply_ending_assets, apply_resource_pack, pzc_hitsound_clip_specs,
};
pub use depth::depth_to_sort_key;
pub use judge::{
    EmittedSignalRecord, FAST_FORWARD_MUTE_REAL_LAG_SEC, JudgeEngine, JudgementEvent,
    RULE_REVISION, RawContactSnapshot, RuleAbort, RuleSnapshot,
};
pub use mode::{
    PhigrosConfig, PhigrosMode, PzcAssetLoadReport, PzcAssetSink, apply_pzc_bundle_assets,
    sample_pzc_chart_json,
};
pub use render::{
    AssetBindings, FrameStats, RenderOptions, build_phigros_frame, layout_text_on_path,
};
pub use respack::{
    HitEffectsConfig, HoldSkinOptions, NoteTexDims, ParticleStyle, PhigrosHitsounds,
    PhigrosResourcePack, PhigrosSkinMetrics, PhigrosTextureSlots,
};
pub use rules::{
    ActiveHitEffect, ChartFlip, FcApStatus, JudgementProfile, JudgementProfileKind, PhigrosGrade,
    PhigrosPlayResult, ResultRank,
};

pub const INTRO_DURATION_SEC: f64 = 1.0;
pub const OUTRO_DURATION_SEC: f64 = 1.0;
