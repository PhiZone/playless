//! Phigros mode schema registration (`mode: "phigros/1"`) and typed adapters over
//! the mode-agnostic [`playless_pzc`] crate.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

pub use playless_pzc::{
    AssetKind, AssetSpec, Axis, BeatResolution, BundleLimits, ChannelLayerSamples,
    ChannelSampleRequest, ChannelSampleValue, ChannelSamples, ChannelTarget, CompiledAnimator,
    CompiledColor, CompiledEffect, CompiledGate, CompiledHook, CompiledHookCommand, CompiledMask,
    CompiledNode, CompiledNodeKind, CompiledNoteInfo, CompiledNumber, CompiledPathLayout,
    CompiledPlayback, CompiledProject, CompiledScroll, CompiledSource, CompiledStaticEvent,
    CompiledTextRun, CompiledTextStyle, CompiledTransform, CompiledTypedProperty, CompiledVec2,
    CompiledWhen, DEFAULT_MAX_ASPECT, DEFAULT_MIN_ASPECT, DetectedFormat, Diagnostic,
    DiagnosticSeverity, DiagnosticStage, EdgeKind, EffectFallback, EffectSpec, EvalPath,
    EvalPathSeg, EvalRegion, EvalShape, EvalShapeKind, EvaluatedNodePose, EvaluatedTransform,
    ExprAst, ExprDeps, ExprEnv, ExprValue, FillRule, GateRelease, HitPhasesSpec, HitSampleAt,
    HookOnce, HookTrigger, JudgeGrade, LayerOp, LinearColor, MaskSpec, MaskStage, Mat2D, MediaFit,
    MetaSpec, ModeCapabilityDescriptor, ModeCapabilityDoc, ModeFieldDescriptor, ModeFieldDoc,
    ModeNoteTypeDescriptor, ModeNoteTypeDoc, ModeSchemaDescriptor, ModeSpatialDomain, ModeSpecId,
    ModeVarDescriptor, ModeVarDoc, NodeKindSpec, NodeKindTag, NodeSpec, PAsset, PNullableAsset,
    PZC_FORMAT_VERSION, PatchReport, PathOrient, PathOverflow, PermissiveModeSchema,
    PhizoneTimeline, PzcBundle, PzcModeSchema, PzcPatch, PzcProject, RuleEvalSnapshot,
    SAFE_INT_MAX, SAFE_INT_MIN, SampleDomain, SceneEvalScratch, SceneNodeSnapshot, SceneSnapshot,
    SceneStageSnapshot, SceneTransformSnapshot, ScrollUnit, ShaderDefault, ShaderInputSpec,
    ShapeKindSpec, ShapeSpec, SignalSnapshot, StageLayout, StateValue, TextAlignSpec, TimePhase,
    TimeResolution, TimeSpec, TimingError, TrackSampleCtx, ValueType, VarLookup, analyze_chart_capabilities_and_budgets, ast, bundle,
    channel, clipped_ease_max_deviation, compiler, compute_bundle_hash, detect_json_text,
    eval_clipped_ease, eval_cubic_bezier, eval_expr, eval_raw_ease, expr, geometry, json_strict,
    mode_schema, parse_expr, parse_strict_json, patch, query, raw_ease_max_deviation,
    round_ties_even_ns, serialize, timing, validate, validate_project, validate_project_str,
};

pub const PHIGROS_MODE_ID: &str = "phigros";
pub const PHIGROS_MODE_SPEC_V1: &str = "phigros/1";

#[inline]
pub fn phigros_mode_spec_v1() -> ModeSpecId {
    ModeSpecId::new(PHIGROS_MODE_ID, 1)
}

/// Typed Phigros HUD slot identifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HudSlot {
    Pause,
    Combo,
    ComboNumber,
    Score,
    Accuracy,
    Bar,
    Name,
    Level,
}

impl HudSlot {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pause => "pause",
            Self::Combo => "combo",
            Self::ComboNumber => "comboNumber",
            Self::Score => "score",
            Self::Accuracy => "accuracy",
            Self::Bar => "bar",
            Self::Name => "name",
            Self::Level => "level",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "pause" => Some(Self::Pause),
            "combo" => Some(Self::Combo),
            "comboNumber" => Some(Self::ComboNumber),
            "score" => Some(Self::Score),
            "accuracy" => Some(Self::Accuracy),
            "bar" => Some(Self::Bar),
            "name" => Some(Self::Name),
            "level" => Some(Self::Level),
            _ => None,
        }
    }
}

/// Typed Phigros note types.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NoteType {
    Tap,
    Hold,
    Drag,
    Flick,
}

impl NoteType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tap => "tap",
            Self::Hold => "hold",
            Self::Drag => "drag",
            Self::Flick => "flick",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "tap" => Some(Self::Tap),
            "hold" => Some(Self::Hold),
            "drag" => Some(Self::Drag),
            "flick" => Some(Self::Flick),
            _ => None,
        }
    }
}

/// Typed Phigros hit / gate actions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HitAction {
    Press,
    Flick,
    Drag,
    Sustain,
    Release,
}

impl HitAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Press => "press",
            Self::Flick => "flick",
            Self::Drag => "drag",
            Self::Sustain => "sustain",
            Self::Release => "release",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "press" => Some(Self::Press),
            "flick" => Some(Self::Flick),
            "drag" => Some(Self::Drag),
            "sustain" => Some(Self::Sustain),
            "release" => Some(Self::Release),
            _ => None,
        }
    }
}

/// Official `phigros/1` PZC mode schema contract.
#[derive(Copy, Clone, Debug, Default)]
pub struct PhigrosPzcSchema;

const PHIGROS_MAJORS: &[u32] = &[1];
const PHIGROS_HUD_SLOTS: &[&str] = &[
    "pause",
    "combo",
    "comboNumber",
    "score",
    "accuracy",
    "bar",
    "name",
    "level",
];
const PHIGROS_HIT_ACTIONS: &[&str] = &["press", "flick", "drag", "sustain", "release"];
const PHIGROS_JUDGE_GRADES: &[&str] = &["Perfect", "Good", "Bad", "Miss"];
const PHIGROS_NOTE_TYPES: &[ModeNoteTypeDoc] = &[
    ModeNoteTypeDoc {
        id: "tap",
        requires_until: false,
        description: "Single press note judged against Tap timing windows.",
    },
    ModeNoteTypeDoc {
        id: "hold",
        requires_until: true,
        description: "Sustained note with required `until` tail time and 50 ms lift grace.",
    },
    ModeNoteTypeDoc {
        id: "drag",
        requires_until: false,
        description: "Continuous-sweep contact note judged across the ±100 ms Drag window.",
    },
    ModeNoteTypeDoc {
        id: "flick",
        requires_until: false,
        description: "Directional velocity gesture note judged on valid flick endpoints.",
    },
];
const PHIGROS_MODE_VARS: &[ModeVarDoc] = &[ModeVarDoc {
    name: "comboTint",
    value_type: ValueType::Color,
    visual_only: true,
    description: "Current FC/AP indicator tint color exposed to visual expressions.",
}];
const PHIGROS_CAPABILITIES: &[ModeCapabilityDoc] = &[
    ModeCapabilityDoc {
        id: "phigros.customHitRegion",
        description: "Custom geometric hit regions or per-phase hit overrides on playable notes.",
    },
    ModeCapabilityDoc {
        id: "phigros.dynamicAspect",
        description: "Animated or expression-driven stage aspect ratio policies.",
    },
    ModeCapabilityDoc {
        id: "phigros.rulesHooks",
        description: "Custom rule state, input gates, hooks, or custom score formulas.",
    },
    ModeCapabilityDoc {
        id: "phigros.customShader",
        description: "Package-bundled WGSL post-processing shaders.",
    },
];

impl PzcModeSchema for PhigrosPzcSchema {
    fn mode_id(&self) -> &'static str {
        PHIGROS_MODE_ID
    }

    fn supported_majors(&self) -> &'static [u32] {
        PHIGROS_MAJORS
    }

    fn supported_capabilities(&self) -> &'static [ModeCapabilityDoc] {
        PHIGROS_CAPABILITIES
    }

    fn hud_slots(&self) -> &'static [&'static str] {
        PHIGROS_HUD_SLOTS
    }

    fn hit_actions(&self) -> &'static [&'static str] {
        PHIGROS_HIT_ACTIONS
    }

    fn judge_grades(&self) -> &'static [&'static str] {
        PHIGROS_JUDGE_GRADES
    }

    fn note_types(&self) -> &'static [ModeNoteTypeDoc] {
        PHIGROS_NOTE_TYPES
    }

    fn mode_readonly_vars(&self) -> &'static [ModeVarDoc] {
        PHIGROS_MODE_VARS
    }

    fn spatial_domain(&self) -> ModeSpatialDomain {
        ModeSpatialDomain::ContinuousAxis {
            min: -675.0,
            max: 675.0,
        }
    }
}

/// Strictly parses a `pzc/1` JSON string against [`PhigrosPzcSchema`] (`mode: "phigros/1"`).
pub fn parse_project_str(src: &str) -> Result<PzcProject, Diagnostic> {
    playless_pzc::parse_project_str_with_schema(src, &PhigrosPzcSchema)
}

/// Strictly compiles a [`PzcProject`] against [`PhigrosPzcSchema`].
pub fn compile_project(project: PzcProject) -> Result<CompiledProject, Diagnostic> {
    CompiledProject::compile_with_schema(project, &PhigrosPzcSchema)
}

/// Strictly parses and compiles a `pzc/1` JSON string against [`PhigrosPzcSchema`].
pub fn compile_project_str(src: &str) -> Result<CompiledProject, Diagnostic> {
    playless_pzc::compile_project_str_with_schema(src, &PhigrosPzcSchema)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_bundle_from_path(
    path: &Path,
    chart_id: Option<&str>,
    limits: BundleLimits,
    require_assets: bool,
) -> Result<PzcBundle, Diagnostic> {
    PzcBundle::from_path_with_schema(path, chart_id, limits, require_assets, &PhigrosPzcSchema)
}

pub fn load_bundle_from_zip_bytes(
    bytes: &[u8],
    source_label: impl Into<String>,
    limits: BundleLimits,
    require_assets: bool,
) -> Result<PzcBundle, Diagnostic> {
    PzcBundle::from_zip_bytes_with_schema(
        bytes,
        source_label,
        limits,
        require_assets,
        &PhigrosPzcSchema,
    )
}

pub fn load_bundle_from_pzp(
    pkg: &playless_package::PzpPackage,
    chart_id: Option<&str>,
    require_assets: bool,
) -> Result<PzcBundle, Diagnostic> {
    PzcBundle::from_pzp_package_with_schema(pkg, chart_id, require_assets, &PhigrosPzcSchema)
}
