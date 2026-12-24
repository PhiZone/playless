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

pub use assets::{CUSTOM_HITSOUND_BASE, PackAssetReport, PhigrosAssetSink, apply_resource_pack};
pub use depth::depth_to_sort_key;
pub use judge::{
    EmittedSignalRecord, JudgeEngine, JudgementEvent, RULE_REVISION, RawContactSnapshot,
    RuleAbort, RuleSnapshot,
};
pub use mode::{
    PhigrosConfig, PhigrosMode, PzcAssetLoadReport, PzcAssetSink, apply_pzc_bundle_assets,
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
