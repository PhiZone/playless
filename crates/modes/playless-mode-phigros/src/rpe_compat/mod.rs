//! RPE/PEZ archive parsing, GLSL shader rewriting, and RPE-to-PZC (`phigros/1`) migration.
//!
//! PZC (`pzc/1`) is the sole native playback format in `playless`. This module converts
//! RPE/PEZ inputs into native `PhizoneBundle` / `.pzp` artifacts without maintaining a
//! parallel runtime.

pub mod bundle;
pub mod easing;
mod migrate;
mod rpe_glsl_rewrite;
pub mod rpe_shader;
mod sample;

pub use bundle::{
    BundleLoadOptions, RpeBundle, VideoSource, extract_extra_video_paths, lookup_bundle_asset,
    normalize_video_rel_path,
};
pub use migrate::{
    DiagSeverity, JudgeWidthConflictPolicy, JudgeZeroPolicy, RPE_DESIGN_HEIGHT, RPE_DESIGN_WIDTH,
    RPE_SPEED_DU_PER_SEC, RpeMigrateOptions, RpeMigratedChart, RpeMigrationDiagnostic,
    RpeMigrationReport, compute_z_order_mapping, migrate_rpe_bundle_to_pzc_bundle,
    migrate_rpe_to_pzc, migrate_rpe_to_pzc_with_files, pack_rpe_bundle_to_pzp,
    rpe_easing_to_pzc_ease,
};
pub use rpe_shader::{
    CompiledCustomShader, CustomShaderLayout, UniformBinding, UniformKind, compile_rpe_glsl_shader,
};
pub use sample::{sample_extra_json, sample_rpe_chart_json};
