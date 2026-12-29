//! PhiZone 0.1.0 typed AST and strict JSON decoder with JSON Pointer diagnostics.

use std::collections::BTreeMap;
use std::fmt;

use playless_core::Beat;

use crate::json_strict::{
    JsonObject, JsonValue, SAFE_INT_MAX, SAFE_INT_MIN, join_pointer, join_pointer_index,
    parse_strict_json,
};
use crate::mode_schema::{ModeSpecId, PermissiveModeSchema, PzcModeSchema, is_valid_capability_id};
use crate::timing::{
    AnchorSpec, DisplayTimingSpec, GridSpec, MeterSpec, OriginSpec, PauseSpec, TempoPointSpec,
    TempoRampOver, TempoRampQuantity, TempoToNext, TimeSpec, TimingModeSpec, TimingSpec, WarpSpec,
};

pub const PZC_FORMAT_VERSION: &str = "pzc/1";

#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DiagnosticStage {
    Structure,
    Semantic,
    Asset,
    Runtime,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DiagnosticSeverity {
    Error,
    Warning,
    Info,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Diagnostic {
    pub stage: DiagnosticStage,
    pub severity: DiagnosticSeverity,
    pub source_path: Option<String>,
    pub pointer: String,
    pub object_id: Option<String>,
    pub message: String,
}

impl Diagnostic {
    pub fn error(
        stage: DiagnosticStage,
        pointer: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            stage,
            severity: DiagnosticSeverity::Error,
            source_path: None,
            pointer: pointer.into(),
            object_id: None,
            message: message.into(),
        }
    }

    pub fn warning(
        stage: DiagnosticStage,
        pointer: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            stage,
            severity: DiagnosticSeverity::Warning,
            source_path: None,
            pointer: pointer.into(),
            object_id: None,
            message: message.into(),
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.object_id = Some(id.into());
        self
    }

    pub fn with_source(mut self, path: impl Into<String>) -> Self {
        self.source_path = Some(path.into());
        self
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{:?}/{:?}]", self.stage, self.severity)?;
        if let Some(src) = &self.source_path {
            write!(f, " {src}")?;
        }
        if !self.pointer.is_empty() {
            write!(f, " {}", self.pointer)?;
        }
        if let Some(id) = &self.object_id {
            write!(f, " (id={id})")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for Diagnostic {}

/// Unpremultiplied linear RGBA color in `[0, 1]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LinearColor {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl Default for LinearColor {
    fn default() -> Self {
        Self::WHITE
    }
}

impl LinearColor {
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };

    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    pub fn from_srgb_hex(hex: &str) -> Option<Self> {
        let b = hex.as_bytes();
        if b.len() != 9 || b[0] != b'#' {
            return None;
        }
        let r = u8::from_str_radix(&hex[1..3], 16).ok()? as f64 / 255.0;
        let g = u8::from_str_radix(&hex[3..5], 16).ok()? as f64 / 255.0;
        let bl = u8::from_str_radix(&hex[5..7], 16).ok()? as f64 / 255.0;
        let a = u8::from_str_radix(&hex[7..9], 16).ok()? as f64 / 255.0;
        Some(Self {
            r: srgb_to_linear(r),
            g: srgb_to_linear(g),
            b: srgb_to_linear(bl),
            a,
        })
    }

    pub fn clamped(self) -> Self {
        Self {
            r: self.r.clamp(0.0, 1.0),
            g: self.g.clamp(0.0, 1.0),
            b: self.b.clamp(0.0, 1.0),
            a: self.a.clamp(0.0, 1.0),
        }
    }

    pub fn to_linear_f32(self) -> [f32; 4] {
        let c = self.clamped();
        [c.r as f32, c.g as f32, c.b as f32, c.a as f32]
    }

    pub fn to_srgb_f32(self) -> [f32; 4] {
        let c = self.clamped();
        [
            linear_to_srgb(c.r) as f32,
            linear_to_srgb(c.g) as f32,
            linear_to_srgb(c.b) as f32,
            c.a as f32,
        ]
    }
}

#[inline]
pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub fn is_valid_id(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn is_reserved_node_id(s: &str) -> bool {
    matches!(s, "self" | "stage" | "hit")
}

pub fn is_valid_asset_path(s: &str) -> bool {
    if s.is_empty() || s.starts_with('/') || s.ends_with('/') {
        return false;
    }
    if s.contains('\\') || s.contains(':') || s.contains("//") {
        return false;
    }
    if s.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return false;
    }
    for seg in s.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

// ============================================================================
// Property / Curve / Layer AST
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrackOver {
    Beat,
    Second,
    DeltaBeat,
    Distance,
    Index,
    Progress,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Ease {
    Step,
    Linear,
    EaseInSine,
    EaseOutSine,
    EaseInOutSine,
    EaseInQuad,
    EaseOutQuad,
    EaseInOutQuad,
    EaseInCubic,
    EaseOutCubic,
    EaseInOutCubic,
    EaseInQuart,
    EaseOutQuart,
    EaseInOutQuart,
    EaseInQuint,
    EaseOutQuint,
    EaseInOutQuint,
    EaseInExpo,
    EaseOutExpo,
    EaseInOutExpo,
    EaseInCirc,
    EaseOutCirc,
    EaseInOutCirc,
    EaseInBack,
    EaseOutBack,
    EaseInOutBack,
    EaseInElastic,
    EaseOutElastic,
    EaseInOutElastic,
    EaseInBounce,
    EaseOutBounce,
    EaseInOutBounce,
    CubicBezier([f64; 4]),
}

impl Ease {
    /// Complete ordered list of all named easing presets supported by `pzc/1`.
    pub const ALL_NAMED: &'static [Self] = &[
        Self::Step,
        Self::Linear,
        Self::EaseInSine,
        Self::EaseOutSine,
        Self::EaseInOutSine,
        Self::EaseInQuad,
        Self::EaseOutQuad,
        Self::EaseInOutQuad,
        Self::EaseInCubic,
        Self::EaseOutCubic,
        Self::EaseInOutCubic,
        Self::EaseInQuart,
        Self::EaseOutQuart,
        Self::EaseInOutQuart,
        Self::EaseInQuint,
        Self::EaseOutQuint,
        Self::EaseInOutQuint,
        Self::EaseInExpo,
        Self::EaseOutExpo,
        Self::EaseInOutExpo,
        Self::EaseInCirc,
        Self::EaseOutCirc,
        Self::EaseInOutCirc,
        Self::EaseInBack,
        Self::EaseOutBack,
        Self::EaseInOutBack,
        Self::EaseInElastic,
        Self::EaseOutElastic,
        Self::EaseInOutElastic,
        Self::EaseInBounce,
        Self::EaseOutBounce,
        Self::EaseInOutBounce,
    ];

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL_NAMED
            .iter()
            .copied()
            .find(|e| e.as_name() == Some(name))
    }

    pub fn as_name(self) -> Option<&'static str> {
        match self {
            Self::Step => Some("step"),
            Self::Linear => Some("linear"),
            Self::EaseInSine => Some("easeInSine"),
            Self::EaseOutSine => Some("easeOutSine"),
            Self::EaseInOutSine => Some("easeInOutSine"),
            Self::EaseInQuad => Some("easeInQuad"),
            Self::EaseOutQuad => Some("easeOutQuad"),
            Self::EaseInOutQuad => Some("easeInOutQuad"),
            Self::EaseInCubic => Some("easeInCubic"),
            Self::EaseOutCubic => Some("easeOutCubic"),
            Self::EaseInOutCubic => Some("easeInOutCubic"),
            Self::EaseInQuart => Some("easeInQuart"),
            Self::EaseOutQuart => Some("easeOutQuart"),
            Self::EaseInOutQuart => Some("easeInOutQuart"),
            Self::EaseInQuint => Some("easeInQuint"),
            Self::EaseOutQuint => Some("easeOutQuint"),
            Self::EaseInOutQuint => Some("easeInOutQuint"),
            Self::EaseInExpo => Some("easeInExpo"),
            Self::EaseOutExpo => Some("easeOutExpo"),
            Self::EaseInOutExpo => Some("easeInOutExpo"),
            Self::EaseInCirc => Some("easeInCirc"),
            Self::EaseOutCirc => Some("easeOutCirc"),
            Self::EaseInOutCirc => Some("easeInOutCirc"),
            Self::EaseInBack => Some("easeInBack"),
            Self::EaseOutBack => Some("easeOutBack"),
            Self::EaseInOutBack => Some("easeInOutBack"),
            Self::EaseInElastic => Some("easeInElastic"),
            Self::EaseOutElastic => Some("easeOutElastic"),
            Self::EaseInOutElastic => Some("easeInOutElastic"),
            Self::EaseInBounce => Some("easeInBounce"),
            Self::EaseOutBounce => Some("easeOutBounce"),
            Self::EaseInOutBounce => Some("easeInOutBounce"),
            Self::CubicBezier(_) => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum KeyAt {
    Beat(Beat),
    Number(f64),
}

impl KeyAt {
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Beat(b) => b.as_f64(),
            Self::Number(n) => n,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe<T> {
    pub at: KeyAt,
    pub value: T,
    pub incoming: Option<T>,
    pub ease: Option<Ease>,
    pub ease_range: Option<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track<T> {
    pub over: TrackOver,
    pub keys: Vec<Keyframe<T>>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerOp {
    Add,
    Multiply,
    Replace,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source<T> {
    Const(T),
    Track(Track<T>),
    Expr(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct NumberLayer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<Source<f64>>,
    pub value: Source<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PNumber {
    Source(Source<f64>),
    Layered {
        base: Source<f64>,
        layers: Vec<NumberLayer>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Vec2Source {
    Const([f64; 2]),
    Track(Track<[f64; 2]>),
    Expr(String),
    Split { x: Box<PNumber>, y: Box<PNumber> },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Vec2LayerValue {
    Vec2(Vec2Source),
    Axis(Axis, Source<f64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Vec2Layer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<Source<f64>>,
    pub value: Vec2LayerValue,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PVec2 {
    Source(Vec2Source),
    Layered {
        base: Vec2Source,
        layers: Vec<Vec2Layer>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorLayer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<Source<f64>>,
    pub value: Source<LinearColor>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PColor {
    Source(Source<LinearColor>),
    Layered {
        base: Source<LinearColor>,
        layers: Vec<ColorLayer>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionLiteral {
    pub shape: String,
    pub space: Option<String>,
}

pub type PBool = Source<bool>;
pub type PInt = Source<i64>;
pub type PText = Source<String>;
pub type PAsset = Source<String>;
pub type PNullableAsset = Source<Option<String>>;
pub type PRegion = Source<RegionLiteral>;
pub type PRatio = Source<f64>;

#[derive(Clone, Debug, PartialEq)]
pub enum PRatios {
    List(Vec<PRatio>),
    Expr(String),
    Track(Track<Vec<f64>>),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ValueType {
    Number,
    Vec2,
    Vec3,
    Vec4,
    Color,
    Int,
    Bool,
    Text,
    Asset,
    Region,
    Ratio,
    Ratios,
}

impl ValueType {
    /// Complete ordered list of all declared PZC property/value types.
    pub const ALL: &'static [Self] = &[
        Self::Number,
        Self::Vec2,
        Self::Vec3,
        Self::Vec4,
        Self::Color,
        Self::Int,
        Self::Bool,
        Self::Text,
        Self::Asset,
        Self::Region,
        Self::Ratio,
        Self::Ratios,
    ];

    pub const fn as_name(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Vec2 => "vec2",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
            Self::Color => "color",
            Self::Int => "int",
            Self::Bool => "bool",
            Self::Text => "text",
            Self::Asset => "asset",
            Self::Region => "region",
            Self::Ratio => "ratio",
            Self::Ratios => "ratios",
        }
    }

    pub const fn is_shader_only(self) -> bool {
        matches!(self, Self::Vec3 | Self::Vec4)
    }

    /// Number of `f32` scalar slots occupied in `EffectParams.params` when used as a shader input.
    pub const fn shader_scalar_width(self) -> Option<usize> {
        match self {
            Self::Number | Self::Int | Self::Bool => Some(1),
            Self::Vec2 => Some(2),
            Self::Vec3 => Some(3),
            Self::Vec4 | Self::Color => Some(4),
            Self::Text | Self::Asset | Self::Region | Self::Ratio | Self::Ratios => None,
        }
    }

    /// Packing convention for shader uniform scalar slots.
    pub const fn shader_packing_doc(self) -> Option<&'static str> {
        match self {
            Self::Number => Some("Finite `f32`"),
            Self::Int => Some("Safe exact integer `[-16777216, 16777216]` converted to `f32`"),
            Self::Bool => Some("`0.0` (false) or `1.0` (true)"),
            Self::Vec2 => Some("`[x, y]`"),
            Self::Vec3 => Some("`[x, y, z]`"),
            Self::Vec4 => Some("`[x, y, z, w]` (no sRGB conversion)"),
            Self::Color => Some("Unpremultiplied linear `[r, g, b, a]` decoded from sRGB `#RRGGBBAA`"),
            Self::Text | Self::Asset | Self::Region | Self::Ratio | Self::Ratios => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypedProperty {
    Number(PNumber),
    Vec2(PVec2),
    Vec3([PNumber; 3]),
    Vec4([PNumber; 4]),
    Color(PColor),
    Int(PInt),
    Bool(PBool),
    Text(PText),
    Asset(PAsset),
    Region(PRegion),
    Ratio(PRatio),
    Ratios(PRatios),
}

impl TypedProperty {
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::Number(_) => ValueType::Number,
            Self::Vec2(_) => ValueType::Vec2,
            Self::Vec3(_) => ValueType::Vec3,
            Self::Vec4(_) => ValueType::Vec4,
            Self::Color(_) => ValueType::Color,
            Self::Int(_) => ValueType::Int,
            Self::Bool(_) => ValueType::Bool,
            Self::Text(_) => ValueType::Text,
            Self::Asset(_) => ValueType::Asset,
            Self::Region(_) => ValueType::Region,
            Self::Ratio(_) => ValueType::Ratio,
            Self::Ratios(_) => ValueType::Ratios,
        }
    }
}

// ============================================================================
// Root Project AST
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetaSpec {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub authors: Vec<String>,
    pub level: Option<String>,
    pub cover: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StageAspectSpec {
    DefaultRange,
    Continuous { min: PRatio, max: PRatio },
    StrictList(PRatios),
}

#[derive(Clone, Debug, PartialEq)]
pub struct StageSpec {
    pub design: [u32; 2],
    pub aspect: StageAspectSpec,
}

impl Default for StageSpec {
    fn default() -> Self {
        Self {
            design: [1920, 1080],
            aspect: StageAspectSpec::DefaultRange,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AssetKind {
    Audio,
    Image,
    Video,
    Font,
    Shader,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ShaderDefault {
    Number(f64),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Color(LinearColor),
    Int(i64),
    Bool(bool),
}

impl ShaderDefault {
    pub fn scalar_width(&self) -> u32 {
        match self {
            Self::Number(_) | Self::Int(_) | Self::Bool(_) => 1,
            Self::Vec2(_) => 2,
            Self::Vec3(_) => 3,
            Self::Vec4(_) | Self::Color(_) => 4,
        }
    }

    pub fn value_type(&self) -> ValueType {
        match self {
            Self::Number(_) => ValueType::Number,
            Self::Vec2(_) => ValueType::Vec2,
            Self::Vec3(_) => ValueType::Vec3,
            Self::Vec4(_) => ValueType::Vec4,
            Self::Color(_) => ValueType::Color,
            Self::Int(_) => ValueType::Int,
            Self::Bool(_) => ValueType::Bool,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShaderInputSpec {
    pub slot: u32,
    pub default: ShaderDefault,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssetSpec {
    pub kind: AssetKind,
    pub path: String,
    pub inputs: BTreeMap<String, ShaderInputSpec>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScrollUnit {
    DuPerSecond,
    DuPerBeat,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScrollSpec {
    pub unit: ScrollUnit,
    pub speed: PNumber,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransformSpec {
    pub position: Option<PVec2>,
    pub rotation: Option<PNumber>,
    pub scale: Option<PVec2>,
    pub anchor: Option<PVec2>,
    pub skew_x: Option<PNumber>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EdgeKind {
    #[default]
    Closed,
    Open,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PathSegmentSpec {
    pub to: PVec2,
    pub controls: Option<[PVec2; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ShapeKindSpec {
    Empty,
    Plane,
    Strip {
        axis: Axis,
        half_width: PNumber,
        edge: EdgeKind,
    },
    HalfPlane {
        normal: PVec2,
        offset: PNumber,
        edge: EdgeKind,
    },
    Rect {
        size: PVec2,
        edge: EdgeKind,
    },
    Circle {
        radius: PNumber,
        edge: EdgeKind,
    },
    Polygon {
        points: Vec<PVec2>,
        fill_rule: FillRule,
        edge: EdgeKind,
    },
    Path {
        start: PVec2,
        segments: Vec<PathSegmentSpec>,
        closed: bool,
        fill_rule: FillRule,
        edge: EdgeKind,
    },
    StrokePath {
        path: String,
        radius: PNumber,
        edge: EdgeKind,
    },
    Use {
        source: String,
    },
    Union {
        inputs: Vec<String>,
    },
    Intersect {
        inputs: Vec<String>,
    },
    Subtract {
        inputs: Vec<String>,
    },
    Xor {
        inputs: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShapeSpec {
    pub transform: TransformSpec,
    pub kind: ShapeKindSpec,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MaskStage {
    BeforeEffects,
    #[default]
    AfterEffects,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MaskSpec {
    Clip {
        region: PRegion,
        invert: Option<PBool>,
    },
    Mask {
        region: PRegion,
        invert: Option<PBool>,
        feather: Option<PNumber>,
        opacity: Option<PNumber>,
    },
    Alpha {
        source: String,
        invert: Option<PBool>,
        stage: MaskStage,
    },
    Luma {
        source: String,
        invert: Option<PBool>,
        stage: MaskStage,
    },
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EffectFallback {
    #[default]
    Error,
    Bypass,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectSpec {
    pub shader: String,
    pub start: Option<TimeSpec>,
    pub end: Option<TimeSpec>,
    pub enabled: Option<PBool>,
    pub fallback: EffectFallback,
    pub params: BTreeMap<String, TypedProperty>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StrokeSpec {
    pub color: PColor,
    pub width: PNumber,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MediaFit {
    #[default]
    Contain,
    Cover,
    Stretch,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaybackSpec {
    pub speed: Option<PNumber>,
    pub progress: Option<PNumber>,
    pub loop_playback: Option<bool>,
    pub offset_ns: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpriteFrameSpec {
    pub rect: [u32; 4],
    pub duration_ns: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheetSpec {
    pub frames: Vec<SpriteFrameSpec>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextDirection {
    #[default]
    Auto,
    Ltr,
    Rtl,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum WritingMode {
    #[default]
    Horizontal,
    VerticalRl,
    VerticalLr,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextOrientation {
    #[default]
    Mixed,
    Upright,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextAlignSpec {
    #[default]
    Start,
    Center,
    End,
    Justify,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextWrap {
    #[default]
    Word,
    Grapheme,
    None,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TextOverflow {
    #[default]
    Clip,
    Ellipsis,
    Visible,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextStyleSpec {
    pub font: Option<PNullableAsset>,
    pub fallback: Vec<String>,
    pub size: Option<PNumber>,
    pub tracking: Option<PNumber>,
    pub line_height: Option<PNumber>,
    pub language: Option<String>,
    pub direction: Option<TextDirection>,
    pub writing_mode: Option<WritingMode>,
    pub orientation: Option<TextOrientation>,
    pub align: Option<TextAlignSpec>,
    pub anchor: Option<PVec2>,
    pub wrap: Option<TextWrap>,
    pub overflow: Option<TextOverflow>,
    pub axes: BTreeMap<String, PNumber>,
    pub features: BTreeMap<String, i64>,
    pub color: Option<PColor>,
    pub stroke: Option<StrokeSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextRunSpec {
    pub range: [u32; 2],
    pub style: TextStyleSpec,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PathOrient {
    #[default]
    Tangent,
    Upright,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PathOverflow {
    #[default]
    Clip,
    Wrap,
    Visible,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PathLayoutSpec {
    pub shape: String,
    pub start_offset: Option<PNumber>,
    pub end_offset: Option<PNumber>,
    pub baseline: Option<PNumber>,
    pub reverse: Option<PBool>,
    pub orient: PathOrient,
    pub overflow: PathOverflow,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HitSampleAt {
    #[default]
    InputTime,
    HitTime,
}

/// Mode-registered per-action hit region overrides (e.g. `press`, `drag`, `flick`, `sustain`, `release`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HitPhasesSpec {
    pub phases: BTreeMap<String, PRegion>,
}

impl HitPhasesSpec {
    pub fn get(&self, action: &str) -> Option<&PRegion> {
        self.phases.get(action)
    }

    pub fn is_empty(&self) -> bool {
        self.phases.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HitSpec {
    pub transform: TransformSpec,
    pub at: HitSampleAt,
    pub region: Option<PRegion>,
    pub phases: HitPhasesSpec,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FeedbackSpec {
    pub sound: Option<PAsset>,
    pub gain: Option<PNumber>,
    pub visual: Option<String>,
    pub z_index: Option<PNumber>,
    pub tint: Option<PColor>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NodeKindTag {
    Group,
    Shape,
    Image,
    Sprite,
    Video,
    Text,
    Hud,
    Note,
    Adjustment,
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodeKindSpec {
    Group,
    Shape {
        geometry: PRegion,
        fill: Option<PColor>,
        stroke: Option<StrokeSpec>,
    },
    Image {
        source: String,
        size: PVec2,
        fit: MediaFit,
    },
    Sprite {
        source: String,
        size: PVec2,
        fit: MediaFit,
        sheet: SheetSpec,
        playback: PlaybackSpec,
    },
    Video {
        source: String,
        size: PVec2,
        fit: MediaFit,
        playback: PlaybackSpec,
    },
    Text {
        content: PText,
        style: TextStyleSpec,
        box_size: Option<PVec2>,
        path: Option<PathLayoutSpec>,
        runs: Vec<TextRunSpec>,
    },
    Hud {
        slot: String,
    },
    Note {
        note_type: String,
        at: TimeSpec,
        until: Option<TimeSpec>,
        scroll: Option<String>,
        multiplier: Option<PNumber>,
        offset: Option<PNumber>,
        skin: Option<String>,
        playable: bool,
        hit: Option<HitSpec>,
        feedback: FeedbackSpec,
        /// Optional mode-specific extra fields validated by [`PzcModeSchema::validate_note_extra`].
        extra: BTreeMap<String, serde_json::Value>,
    },
    Adjustment {
        range: Option<[f64; 2]>,
    },
}

impl NodeKindSpec {
    pub fn tag(&self) -> NodeKindTag {
        match self {
            Self::Group => NodeKindTag::Group,
            Self::Shape { .. } => NodeKindTag::Shape,
            Self::Image { .. } => NodeKindTag::Image,
            Self::Sprite { .. } => NodeKindTag::Sprite,
            Self::Video { .. } => NodeKindTag::Video,
            Self::Text { .. } => NodeKindTag::Text,
            Self::Hud { .. } => NodeKindTag::Hud,
            Self::Note { .. } => NodeKindTag::Note,
            Self::Adjustment { .. } => NodeKindTag::Adjustment,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeSpec {
    pub id: String,
    pub parent: Option<String>,
    pub tags: Vec<String>,
    pub transform: TransformSpec,
    pub z_index: Option<PNumber>,
    pub visible: Option<PBool>,
    pub opacity: Option<PNumber>,
    pub tint: Option<PColor>,
    pub masks: Vec<MaskSpec>,
    pub effects: Vec<EffectSpec>,
    pub start: Option<TimeSpec>,
    pub end: Option<TimeSpec>,
    pub kind: NodeKindSpec,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimatorTargetSpec {
    pub ids: Option<Vec<String>>,
    pub kind: Option<NodeKindTag>,
    pub tag: Option<String>,
    pub beats: Option<[Beat; 2]>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum AnimatorGroupBy {
    #[default]
    None,
    HitBeat,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AnimatorSample {
    Member,
    PathPoint,
    Cluster,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SelectorOp {
    Replace,
    Multiply,
    Max,
    Subtract,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimatorSelectorSpec {
    pub op: SelectorOp,
    pub weight: PNumber,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimatorOpSpec {
    pub channel: String,
    pub op: LayerOp,
    pub value: TypedProperty,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimatorSpec {
    pub id: String,
    pub target: AnimatorTargetSpec,
    pub group_by: AnimatorGroupBy,
    pub sample: AnimatorSample,
    pub selectors: Vec<AnimatorSelectorSpec>,
    pub ops: Vec<AnimatorOpSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventSpec {
    pub id: String,
    pub at: TimeSpec,
    pub name: String,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum GateRelease {
    #[default]
    OnExit,
    OnLift,
    OnAbsent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GateSpec {
    pub id: String,
    pub region: PRegion,
    pub start: TimeSpec,
    pub end: TimeSpec,
    pub enabled: Option<PBool>,
    pub deny: Vec<String>,
    pub release: GateRelease,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StateValue {
    Int(i64),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub enum CommandValue {
    Int(i64),
    Bool(bool),
    Expr(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum HookCommandSpec {
    Set { target: String, value: CommandValue },
    Add { target: String, value: CommandValue },
    Emit { name: String },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HookTrigger {
    Judged,
    ScoreCrossedUp,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HookOnce {
    #[default]
    Event,
    Run,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BoolOrExpr {
    Bool(bool),
    Expr(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HookSpec {
    pub id: String,
    pub on: HookTrigger,
    pub note: Option<String>,
    pub threshold: Option<i64>,
    pub when: Option<BoolOrExpr>,
    pub once: HookOnce,
    pub priority: i64,
    pub commands: Vec<HookCommandSpec>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RulesSpec {
    pub gates: Vec<GateSpec>,
    pub state: BTreeMap<String, StateValue>,
    pub hooks: Vec<HookSpec>,
    pub score: Option<PInt>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PzcProject {
    pub format: String,
    pub mode: ModeSpecId,
    pub requires: Vec<String>,
    pub mode_config: Option<serde_json::Value>,
    pub meta: MetaSpec,
    pub stage: StageSpec,
    pub music: String,
    pub assets: BTreeMap<String, AssetSpec>,
    pub timing: TimingSpec,
    pub vars: BTreeMap<String, TypedProperty>,
    pub scrolls: BTreeMap<String, ScrollSpec>,
    pub shapes: BTreeMap<String, ShapeSpec>,
    pub nodes: Vec<NodeSpec>,
    pub animators: Vec<AnimatorSpec>,
    pub events: Vec<EventSpec>,
    pub rules: RulesSpec,
}

// ============================================================================
// Strict Parser Implementation
// ============================================================================

/// Parses a PZC v1 JSON string using the mode-agnostic [`PermissiveModeSchema`].
pub fn parse_project_str(src: &str) -> Result<PzcProject, Diagnostic> {
    parse_project_str_with_schema(src, &PermissiveModeSchema)
}

/// Parses a PZC v1 JSON string strictly against a mode-specific [`PzcModeSchema`].
pub fn parse_project_str_with_schema(
    src: &str,
    schema: &dyn PzcModeSchema,
) -> Result<PzcProject, Diagnostic> {
    let val = parse_strict_json(src)
        .map_err(|e| Diagnostic::error(DiagnosticStage::Structure, e.pointer, e.message))?;
    parse_project_value_with_schema(&val, schema)
}

pub fn parse_project_value(val: &JsonValue) -> Result<PzcProject, Diagnostic> {
    parse_project_value_with_schema(val, &PermissiveModeSchema)
}

pub fn parse_project_value_with_schema(
    val: &JsonValue,
    schema: &dyn PzcModeSchema,
) -> Result<PzcProject, Diagnostic> {
    let obj = expect_object(val, "")?;
    check_allowed_keys(
        obj,
        "",
        &[
            "format",
            "mode",
            "requires",
            "modeConfig",
            "meta",
            "stage",
            "music",
            "assets",
            "timing",
            "vars",
            "scrolls",
            "shapes",
            "nodes",
            "animators",
            "rules",
            "events",
        ],
    )?;

    let format = expect_string(req(obj, "format", "")?, "/format")?;
    if format != PZC_FORMAT_VERSION {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            "/format",
            format!("unsupported format `{format}` (expected `{PZC_FORMAT_VERSION}`)"),
        ));
    }

    let mode_raw = expect_string(req(obj, "mode", "")?, "/mode")?;
    let mode = ModeSpecId::parse(mode_raw)
        .map_err(|msg| Diagnostic::error(DiagnosticStage::Structure, "/mode", msg))?;
    if !schema.supports_mode(&mode) {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            "/mode",
            format!(
                "unsupported mode `{mode}` for schema `{}` (supported majors: {:?})",
                schema.mode_id(),
                schema.supported_majors()
            ),
        ));
    }

    let mut requires = Vec::new();
    if let Some(rv) = obj.get("requires") {
        let arr = expect_array(rv, "/requires")?;
        for (i, item) in arr.iter().enumerate() {
            let rp = join_pointer_index("/requires", i);
            let cap = expect_string(item, &rp)?;
            if !is_valid_capability_id(cap) {
                return Err(err_struct(&rp, format!("invalid capability id `{cap}`")));
            }
            if !schema.supports_capability(cap) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Structure,
                    &rp,
                    format!(
                        "mode `{mode}` does not support required capability `{cap}`"
                    ),
                ));
            }
            if requires.iter().any(|existing: &String| existing == cap) {
                return Err(err_struct(&rp, format!("duplicate capability `{cap}` in `requires`")));
            }
            requires.push(cap.to_string());
        }
    }

    let mode_config = match obj.get("modeConfig") {
        Some(v) => {
            let serde_v = v.to_serde_value();
            schema.validate_mode_config(&serde_v, "/modeConfig")?;
            Some(serde_v)
        }
        None => None,
    };

    let meta = match obj.get("meta") {
        Some(v) => parse_meta(v, "/meta")?,
        None => MetaSpec::default(),
    };
    let stage = match obj.get("stage") {
        Some(v) => parse_stage(v, "/stage")?,
        None => StageSpec::default(),
    };
    let music = parse_id(req(obj, "music", "")?, "/music")?;
    let assets = parse_assets(req(obj, "assets", "")?, "/assets")?;
    let timing = parse_timing(req(obj, "timing", "")?, "/timing")?;

    let vars = match obj.get("vars") {
        Some(v) => parse_id_map(v, "/vars", parse_variable)?,
        None => BTreeMap::new(),
    };
    let scrolls = match obj.get("scrolls") {
        Some(v) => parse_id_map(v, "/scrolls", parse_scroll)?,
        None => BTreeMap::new(),
    };
    let shapes = match obj.get("shapes") {
        Some(v) => parse_id_map(v, "/shapes", parse_shape)?,
        None => BTreeMap::new(),
    };

    let nodes_arr = expect_array(req(obj, "nodes", "")?, "/nodes")?;
    if nodes_arr.is_empty() {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            "/nodes",
            "`nodes` must contain at least one node",
        ));
    }
    let mut nodes = Vec::with_capacity(nodes_arr.len());
    for (i, nv) in nodes_arr.iter().enumerate() {
        nodes.push(parse_node(nv, &join_pointer_index("/nodes", i), schema)?);
    }

    let mut animators = Vec::new();
    if let Some(av) = obj.get("animators") {
        let arr = expect_array(av, "/animators")?;
        for (i, item) in arr.iter().enumerate() {
            animators.push(parse_animator(item, &join_pointer_index("/animators", i))?);
        }
    }

    let mut events = Vec::new();
    if let Some(ev) = obj.get("events") {
        let arr = expect_array(ev, "/events")?;
        for (i, item) in arr.iter().enumerate() {
            events.push(parse_event(item, &join_pointer_index("/events", i))?);
        }
    }

    let rules = match obj.get("rules") {
        Some(v) => parse_rules(v, "/rules", schema)?,
        None => RulesSpec::default(),
    };

    Ok(PzcProject {
        format: format.to_string(),
        mode,
        requires,
        mode_config,
        meta,
        stage,
        music,
        assets,
        timing,
        vars,
        scrolls,
        shapes,
        nodes,
        animators,
        events,
        rules,
    })
}

fn err_struct(ptr: &str, msg: impl Into<String>) -> Diagnostic {
    Diagnostic::error(DiagnosticStage::Structure, ptr, msg)
}

fn expect_object<'a>(val: &'a JsonValue, ptr: &str) -> Result<&'a JsonObject, Diagnostic> {
    val.as_object()
        .ok_or_else(|| err_struct(ptr, format!("expected object, got {}", val.type_name())))
}

fn expect_array<'a>(val: &'a JsonValue, ptr: &str) -> Result<&'a [JsonValue], Diagnostic> {
    val.as_array()
        .ok_or_else(|| err_struct(ptr, format!("expected array, got {}", val.type_name())))
}

fn expect_string<'a>(val: &'a JsonValue, ptr: &str) -> Result<&'a str, Diagnostic> {
    val.as_str()
        .ok_or_else(|| err_struct(ptr, format!("expected string, got {}", val.type_name())))
}

fn expect_bool(val: &JsonValue, ptr: &str) -> Result<bool, Diagnostic> {
    val.as_bool()
        .ok_or_else(|| err_struct(ptr, format!("expected boolean, got {}", val.type_name())))
}

fn expect_safe_int(val: &JsonValue, ptr: &str) -> Result<i64, Diagnostic> {
    match val {
        JsonValue::Int(n) => {
            if *n < SAFE_INT_MIN || *n > SAFE_INT_MAX {
                Err(err_struct(
                    ptr,
                    format!("integer {n} exceeds safe range [{SAFE_INT_MIN}, {SAFE_INT_MAX}]"),
                ))
            } else {
                Ok(*n)
            }
        }
        _ => Err(err_struct(
            ptr,
            format!("expected integer, got {}", val.type_name()),
        )),
    }
}

fn expect_number(val: &JsonValue, ptr: &str) -> Result<f64, Diagnostic> {
    val.as_f64().ok_or_else(|| {
        err_struct(
            ptr,
            format!("expected finite number, got {}", val.type_name()),
        )
    })
}

fn expect_pos_number(val: &JsonValue, ptr: &str) -> Result<f64, Diagnostic> {
    let n = expect_number(val, ptr)?;
    if n <= 0.0 {
        return Err(err_struct(
            ptr,
            format!("expected positive number, got {n}"),
        ));
    }
    Ok(n)
}

fn req<'a>(obj: &'a JsonObject, key: &str, ptr: &str) -> Result<&'a JsonValue, Diagnostic> {
    obj.get(key).ok_or_else(|| {
        err_struct(
            &join_pointer(ptr, key),
            format!("missing required field `{key}`"),
        )
    })
}

fn check_allowed_keys(obj: &JsonObject, ptr: &str, allowed: &[&str]) -> Result<(), Diagnostic> {
    for (k, _) in obj.iter() {
        if !allowed.contains(&k) {
            return Err(err_struct(
                &join_pointer(ptr, k),
                format!("unknown field `{k}`"),
            ));
        }
    }
    Ok(())
}

fn parse_id(val: &JsonValue, ptr: &str) -> Result<String, Diagnostic> {
    let s = expect_string(val, ptr)?;
    if !is_valid_id(s) {
        return Err(err_struct(
            ptr,
            format!("invalid identifier `{s}` (must match [A-Za-z_][A-Za-z0-9_]*)"),
        ));
    }
    Ok(s.to_string())
}

fn parse_id_map<T, F>(
    val: &JsonValue,
    ptr: &str,
    mut f: F,
) -> Result<BTreeMap<String, T>, Diagnostic>
where
    F: FnMut(&JsonValue, &str) -> Result<T, Diagnostic>,
{
    let obj = expect_object(val, ptr)?;
    let mut map = BTreeMap::new();
    for (k, v) in obj.iter() {
        let child_ptr = join_pointer(ptr, k);
        if !is_valid_id(k) {
            return Err(err_struct(
                &child_ptr,
                format!("invalid identifier key `{k}`"),
            ));
        }
        map.insert(k.to_string(), f(v, &child_ptr)?);
    }
    Ok(map)
}

pub fn parse_beat(val: &JsonValue, ptr: &str) -> Result<Beat, Diagnostic> {
    match val {
        JsonValue::Int(_) => {
            let whole = expect_safe_int(val, ptr)?;
            Ok(Beat::from_whole(whole))
        }
        JsonValue::Array(arr) => {
            if arr.len() != 3 {
                return Err(err_struct(
                    ptr,
                    "mixed beat must be a 3-element integer array [whole, numerator, denominator]",
                ));
            }
            let whole = expect_safe_int(&arr[0], &join_pointer_index(ptr, 0))?;
            let num = expect_safe_int(&arr[1], &join_pointer_index(ptr, 1))?;
            let den = expect_safe_int(&arr[2], &join_pointer_index(ptr, 2))?;
            if den <= 0 {
                return Err(err_struct(
                    &join_pointer_index(ptr, 2),
                    format!("beat denominator must be positive, got {den}"),
                ));
            }
            if num < 0 || num >= den {
                return Err(err_struct(
                    &join_pointer_index(ptr, 1),
                    format!(
                        "beat numerator must satisfy 0 <= numerator < denominator ({num}/{den})"
                    ),
                ));
            }
            let combined = (whole as i128)
                .checked_mul(den as i128)
                .and_then(|p| p.checked_add(num as i128))
                .ok_or_else(|| err_struct(ptr, "beat numerator overflow"))?;
            let g = gcd_u128(combined.unsigned_abs(), den as u128) as i128;
            let n_red = i64::try_from(combined / g)
                .map_err(|_| err_struct(ptr, "reduced beat numerator exceeds i64"))?;
            let d_red = i64::try_from(den as i128 / g)
                .map_err(|_| err_struct(ptr, "reduced beat denominator exceeds i64"))?;
            Ok(Beat {
                num: n_red,
                den: d_red,
            })
        }
        _ => Err(err_struct(
            ptr,
            format!(
                "expected integer or [whole, num, den] beat, got {}",
                val.type_name()
            ),
        )),
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}

fn parse_time(val: &JsonValue, ptr: &str) -> Result<TimeSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["beat", "audioNs", "sampleFrame"])?;
    if obj.len() != 1 {
        return Err(err_struct(
            ptr,
            "Time must contain exactly one of `beat`, `audioNs`, or `sampleFrame`",
        ));
    }
    if let Some(b) = obj.get("beat") {
        Ok(TimeSpec::Beat(parse_beat(b, &join_pointer(ptr, "beat"))?))
    } else if let Some(ns) = obj.get("audioNs") {
        Ok(TimeSpec::AudioNs(expect_safe_int(
            ns,
            &join_pointer(ptr, "audioNs"),
        )?))
    } else if let Some(sf) = obj.get("sampleFrame") {
        Ok(TimeSpec::SampleFrame(expect_safe_int(
            sf,
            &join_pointer(ptr, "sampleFrame"),
        )?))
    } else {
        Err(err_struct(ptr, "invalid Time object"))
    }
}

fn parse_color_lit(val: &JsonValue, ptr: &str) -> Result<LinearColor, Diagnostic> {
    let s = expect_string(val, ptr)?;
    LinearColor::from_srgb_hex(s)
        .ok_or_else(|| err_struct(ptr, format!("invalid color `{s}` (expected `#RRGGBBAA`)")))
}

fn parse_vec2_lit(val: &JsonValue, ptr: &str) -> Result<[f64; 2], Diagnostic> {
    let arr = expect_array(val, ptr)?;
    if arr.len() != 2 {
        return Err(err_struct(ptr, "vec2 literal must have exactly 2 numbers"));
    }
    Ok([
        expect_number(&arr[0], &join_pointer_index(ptr, 0))?,
        expect_number(&arr[1], &join_pointer_index(ptr, 1))?,
    ])
}

fn parse_ratio_lit(val: &JsonValue, ptr: &str) -> Result<f64, Diagnostic> {
    match val {
        JsonValue::Int(_) | JsonValue::Float(_) => expect_pos_number(val, ptr),
        JsonValue::Array(arr) => {
            if arr.len() != 2 {
                return Err(err_struct(
                    ptr,
                    "ratio pair must have 2 positive integers [w, h]",
                ));
            }
            let w = expect_safe_int(&arr[0], &join_pointer_index(ptr, 0))?;
            let h = expect_safe_int(&arr[1], &join_pointer_index(ptr, 1))?;
            if w < 1 || h < 1 {
                return Err(err_struct(ptr, "ratio pair components must be >= 1"));
            }
            Ok(w as f64 / h as f64)
        }
        _ => Err(err_struct(
            ptr,
            format!(
                "expected positive number or [w, h] ratio, got {}",
                val.type_name()
            ),
        )),
    }
}

fn parse_region_lit(val: &JsonValue, ptr: &str) -> Result<RegionLiteral, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["shape", "space"])?;
    let shape = parse_id(req(obj, "shape", ptr)?, &join_pointer(ptr, "shape"))?;
    let space = match obj.get("space") {
        Some(v) => Some(parse_id(v, &join_pointer(ptr, "space"))?),
        None => None,
    };
    Ok(RegionLiteral { shape, space })
}

fn parse_expr_obj(obj: &JsonObject, ptr: &str) -> Result<String, Diagnostic> {
    check_allowed_keys(obj, ptr, &["expr"])?;
    let s = expect_string(req(obj, "expr", ptr)?, &join_pointer(ptr, "expr"))?;
    if s.is_empty() {
        return Err(err_struct(
            &join_pointer(ptr, "expr"),
            "expression cannot be empty",
        ));
    }
    Ok(s.to_string())
}

fn parse_track_over(
    val: &JsonValue,
    ptr: &str,
    allowed: &[TrackOver],
) -> Result<TrackOver, Diagnostic> {
    let s = expect_string(val, ptr)?;
    let over = match s {
        "beat" => TrackOver::Beat,
        "second" => TrackOver::Second,
        "deltaBeat" => TrackOver::DeltaBeat,
        "distance" => TrackOver::Distance,
        "index" => TrackOver::Index,
        "progress" => TrackOver::Progress,
        _ => return Err(err_struct(ptr, format!("unknown track domain `{s}`"))),
    };
    if !allowed.contains(&over) {
        return Err(err_struct(
            ptr,
            format!("track domain `{s}` is not allowed here"),
        ));
    }
    Ok(over)
}

const ALL_OVERS: &[TrackOver] = &[
    TrackOver::Beat,
    TrackOver::Second,
    TrackOver::DeltaBeat,
    TrackOver::Distance,
    TrackOver::Index,
    TrackOver::Progress,
];
const STAGE_OVERS: &[TrackOver] = &[TrackOver::Beat, TrackOver::Second];

fn parse_ease(val: &JsonValue, ptr: &str) -> Result<Ease, Diagnostic> {
    match val {
        JsonValue::String(s) => {
            Ease::from_name(s).ok_or_else(|| err_struct(ptr, format!("unknown ease `{s}`")))
        }
        JsonValue::Array(arr) => {
            if arr.len() != 4 {
                return Err(err_struct(
                    ptr,
                    "cubic bezier ease must have 4 numbers [x1,y1,x2,y2]",
                ));
            }
            let x1 = expect_number(&arr[0], &join_pointer_index(ptr, 0))?;
            let y1 = expect_number(&arr[1], &join_pointer_index(ptr, 1))?;
            let x2 = expect_number(&arr[2], &join_pointer_index(ptr, 2))?;
            let y2 = expect_number(&arr[3], &join_pointer_index(ptr, 3))?;
            if !(0.0..=1.0).contains(&x1) {
                return Err(err_struct(
                    &join_pointer_index(ptr, 0),
                    "bezier x1 must be in [0, 1]",
                ));
            }
            if !(0.0..=1.0).contains(&x2) {
                return Err(err_struct(
                    &join_pointer_index(ptr, 2),
                    "bezier x2 must be in [0, 1]",
                ));
            }
            Ok(Ease::CubicBezier([x1, y1, x2, y2]))
        }
        _ => Err(err_struct(ptr, "invalid ease value")),
    }
}

fn parse_track<T, F>(
    obj: &JsonObject,
    ptr: &str,
    continuous: bool,
    allowed_overs: &[TrackOver],
    mut parse_val: F,
) -> Result<Track<T>, Diagnostic>
where
    T: PartialEq,
    F: FnMut(&JsonValue, &str) -> Result<T, Diagnostic>,
{
    check_allowed_keys(obj, ptr, &["over", "keys"])?;
    let over = parse_track_over(
        req(obj, "over", ptr)?,
        &join_pointer(ptr, "over"),
        allowed_overs,
    )?;
    let keys_ptr = join_pointer(ptr, "keys");
    let arr = expect_array(req(obj, "keys", ptr)?, &keys_ptr)?;
    if arr.is_empty() {
        return Err(err_struct(
            &keys_ptr,
            "track `keys` must have at least one keyframe",
        ));
    }

    let is_beat_domain = matches!(over, TrackOver::Beat | TrackOver::DeltaBeat);
    let mut keys: Vec<Keyframe<T>> = Vec::with_capacity(arr.len());

    for (i, kv) in arr.iter().enumerate() {
        let kp = join_pointer_index(&keys_ptr, i);
        let kobj = expect_object(kv, &kp)?;
        if continuous {
            check_allowed_keys(kobj, &kp, &["at", "value", "ease", "incoming", "easeRange"])?;
        } else {
            check_allowed_keys(kobj, &kp, &["at", "value"])?;
        }

        let at_ptr = join_pointer(&kp, "at");
        let at_val = req(kobj, "at", &kp)?;
        let at = if is_beat_domain {
            KeyAt::Beat(parse_beat(at_val, &at_ptr)?)
        } else {
            KeyAt::Number(expect_number(at_val, &at_ptr)?)
        };

        if let Some(prev) = keys.last() {
            let strictly_greater = match (prev.at, at) {
                (KeyAt::Beat(a), KeyAt::Beat(b)) => b > a,
                (KeyAt::Number(a), KeyAt::Number(b)) => b > a,
                _ => false,
            };
            if !strictly_greater {
                return Err(err_struct(
                    &at_ptr,
                    "keyframe `at` must be strictly increasing",
                ));
            }
        }

        let value = parse_val(req(kobj, "value", &kp)?, &join_pointer(&kp, "value"))?;
        let incoming = match kobj.get("incoming") {
            Some(v) => Some(parse_val(v, &join_pointer(&kp, "incoming"))?),
            None => None,
        };
        let ease = match kobj.get("ease") {
            Some(v) => Some(parse_ease(v, &join_pointer(&kp, "ease"))?),
            None => None,
        };
        let ease_range = match kobj.get("easeRange") {
            Some(v) => {
                let erp = join_pointer(&kp, "easeRange");
                let er_arr = expect_array(v, &erp)?;
                if er_arr.len() != 2 {
                    return Err(err_struct(&erp, "easeRange must be [l, r]"));
                }
                let l = expect_number(&er_arr[0], &join_pointer_index(&erp, 0))?;
                let r = expect_number(&er_arr[1], &join_pointer_index(&erp, 1))?;
                if !(0.0..=1.0).contains(&l) || !(0.0..=1.0).contains(&r) || l >= r {
                    return Err(err_struct(
                        &erp,
                        format!("easeRange must satisfy 0 <= l < r <= 1, got [{l}, {r}]"),
                    ));
                }
                if matches!(ease, Some(Ease::Step)) {
                    return Err(err_struct(&erp, "`step` ease does not support `easeRange`"));
                }
                Some([l, r])
            }
            None => None,
        };

        // Check step segment conflicting incoming on right keyframe.
        if let Some(prev) = keys.last()
            && matches!(prev.ease, Some(Ease::Step))
            && let Some(ref inc) = incoming
            && inc != &prev.value
        {
            return Err(err_struct(
                &join_pointer(&kp, "incoming"),
                "right keyframe of a `step` segment cannot specify a conflicting `incoming` value",
            ));
        }

        keys.push(Keyframe {
            at,
            value,
            incoming,
            ease,
            ease_range,
        });
    }

    Ok(Track { over, keys })
}

fn parse_source<T, F>(
    val: &JsonValue,
    ptr: &str,
    continuous: bool,
    allowed_overs: &[TrackOver],
    mut parse_lit: F,
) -> Result<Source<T>, Diagnostic>
where
    T: PartialEq,
    F: FnMut(&JsonValue, &str) -> Result<T, Diagnostic>,
{
    if let Some(obj) = val.as_object() {
        if obj.contains_key("expr") {
            return Ok(Source::Expr(parse_expr_obj(obj, ptr)?));
        }
        if obj.contains_key("over") || obj.contains_key("keys") {
            return Ok(Source::Track(parse_track(
                obj,
                ptr,
                continuous,
                allowed_overs,
                parse_lit,
            )?));
        }
    }
    Ok(Source::Const(parse_lit(val, ptr)?))
}

fn parse_layer_op(val: &JsonValue, ptr: &str) -> Result<LayerOp, Diagnostic> {
    match expect_string(val, ptr)? {
        "add" => Ok(LayerOp::Add),
        "multiply" => Ok(LayerOp::Multiply),
        "replace" => Ok(LayerOp::Replace),
        other => Err(err_struct(ptr, format!("unknown layer op `{other}`"))),
    }
}

fn parse_p_number(val: &JsonValue, ptr: &str) -> Result<PNumber, Diagnostic> {
    if let Some(obj) = val.as_object()
        && (obj.contains_key("base") || obj.contains_key("layers"))
    {
        check_allowed_keys(obj, ptr, &["base", "layers"])?;
        let base = parse_source(
            req(obj, "base", ptr)?,
            &join_pointer(ptr, "base"),
            true,
            ALL_OVERS,
            expect_number,
        )?;
        let layers_ptr = join_pointer(ptr, "layers");
        let arr = expect_array(req(obj, "layers", ptr)?, &layers_ptr)?;
        if arr.is_empty() {
            return Err(err_struct(&layers_ptr, "`layers` must not be empty"));
        }
        let mut layers = Vec::with_capacity(arr.len());
        let mut seen = std::collections::HashSet::new();
        for (i, lv) in arr.iter().enumerate() {
            let lp = join_pointer_index(&layers_ptr, i);
            let lobj = expect_object(lv, &lp)?;
            check_allowed_keys(lobj, &lp, &["id", "op", "weight", "value"])?;
            let id = parse_id(req(lobj, "id", &lp)?, &join_pointer(&lp, "id"))?;
            if !seen.insert(id.clone()) {
                return Err(err_struct(
                    &join_pointer(&lp, "id"),
                    format!("duplicate layer id `{id}`"),
                ));
            }
            let op = parse_layer_op(req(lobj, "op", &lp)?, &join_pointer(&lp, "op"))?;
            let weight = match lobj.get("weight") {
                Some(w) => Some(parse_source(
                    w,
                    &join_pointer(&lp, "weight"),
                    true,
                    ALL_OVERS,
                    expect_number,
                )?),
                None => None,
            };
            let value = parse_source(
                req(lobj, "value", &lp)?,
                &join_pointer(&lp, "value"),
                true,
                ALL_OVERS,
                expect_number,
            )?;
            layers.push(NumberLayer {
                id,
                op,
                weight,
                value,
            });
        }
        return Ok(PNumber::Layered { base, layers });
    }
    Ok(PNumber::Source(parse_source(
        val,
        ptr,
        true,
        ALL_OVERS,
        expect_number,
    )?))
}

fn parse_vec2_source(val: &JsonValue, ptr: &str) -> Result<Vec2Source, Diagnostic> {
    if let Some(obj) = val.as_object() {
        if obj.contains_key("expr") {
            return Ok(Vec2Source::Expr(parse_expr_obj(obj, ptr)?));
        }
        if obj.contains_key("over") || obj.contains_key("keys") {
            return Ok(Vec2Source::Track(parse_track(
                obj,
                ptr,
                true,
                ALL_OVERS,
                parse_vec2_lit,
            )?));
        }
        if obj.contains_key("x") || obj.contains_key("y") {
            check_allowed_keys(obj, ptr, &["x", "y"])?;
            let x = parse_p_number(req(obj, "x", ptr)?, &join_pointer(ptr, "x"))?;
            let y = parse_p_number(req(obj, "y", ptr)?, &join_pointer(ptr, "y"))?;
            return Ok(Vec2Source::Split {
                x: Box::new(x),
                y: Box::new(y),
            });
        }
        return Err(err_struct(ptr, "invalid vec2 source object"));
    }
    Ok(Vec2Source::Const(parse_vec2_lit(val, ptr)?))
}

fn parse_p_vec2(val: &JsonValue, ptr: &str) -> Result<PVec2, Diagnostic> {
    if let Some(obj) = val.as_object()
        && (obj.contains_key("base") || obj.contains_key("layers"))
    {
        check_allowed_keys(obj, ptr, &["base", "layers"])?;
        let base = parse_vec2_source(req(obj, "base", ptr)?, &join_pointer(ptr, "base"))?;
        let layers_ptr = join_pointer(ptr, "layers");
        let arr = expect_array(req(obj, "layers", ptr)?, &layers_ptr)?;
        if arr.is_empty() {
            return Err(err_struct(&layers_ptr, "`layers` must not be empty"));
        }
        let mut layers = Vec::with_capacity(arr.len());
        let mut seen = std::collections::HashSet::new();
        for (i, lv) in arr.iter().enumerate() {
            let lp = join_pointer_index(&layers_ptr, i);
            let lobj = expect_object(lv, &lp)?;
            check_allowed_keys(lobj, &lp, &["id", "axis", "op", "weight", "value"])?;
            let id = parse_id(req(lobj, "id", &lp)?, &join_pointer(&lp, "id"))?;
            if !seen.insert(id.clone()) {
                return Err(err_struct(
                    &join_pointer(&lp, "id"),
                    format!("duplicate layer id `{id}`"),
                ));
            }
            let op = parse_layer_op(req(lobj, "op", &lp)?, &join_pointer(&lp, "op"))?;
            let weight = match lobj.get("weight") {
                Some(w) => Some(parse_source(
                    w,
                    &join_pointer(&lp, "weight"),
                    true,
                    ALL_OVERS,
                    expect_number,
                )?),
                None => None,
            };
            let val_ptr = join_pointer(&lp, "value");
            let val_raw = req(lobj, "value", &lp)?;
            let value = match lobj.get("axis") {
                Some(ax_v) => {
                    let axis = match expect_string(ax_v, &join_pointer(&lp, "axis"))? {
                        "x" => Axis::X,
                        "y" => Axis::Y,
                        other => {
                            return Err(err_struct(
                                &join_pointer(&lp, "axis"),
                                format!("invalid axis `{other}`"),
                            ));
                        }
                    };
                    Vec2LayerValue::Axis(
                        axis,
                        parse_source(val_raw, &val_ptr, true, ALL_OVERS, expect_number)?,
                    )
                }
                None => Vec2LayerValue::Vec2(parse_vec2_source(val_raw, &val_ptr)?),
            };
            layers.push(Vec2Layer {
                id,
                op,
                weight,
                value,
            });
        }
        return Ok(PVec2::Layered { base, layers });
    }
    Ok(PVec2::Source(parse_vec2_source(val, ptr)?))
}

fn parse_p_color(val: &JsonValue, ptr: &str) -> Result<PColor, Diagnostic> {
    if let Some(obj) = val.as_object()
        && (obj.contains_key("base") || obj.contains_key("layers"))
    {
        check_allowed_keys(obj, ptr, &["base", "layers"])?;
        let base = parse_source(
            req(obj, "base", ptr)?,
            &join_pointer(ptr, "base"),
            true,
            ALL_OVERS,
            parse_color_lit,
        )?;
        let layers_ptr = join_pointer(ptr, "layers");
        let arr = expect_array(req(obj, "layers", ptr)?, &layers_ptr)?;
        if arr.is_empty() {
            return Err(err_struct(&layers_ptr, "`layers` must not be empty"));
        }
        let mut layers = Vec::with_capacity(arr.len());
        let mut seen = std::collections::HashSet::new();
        for (i, lv) in arr.iter().enumerate() {
            let lp = join_pointer_index(&layers_ptr, i);
            let lobj = expect_object(lv, &lp)?;
            check_allowed_keys(lobj, &lp, &["id", "op", "weight", "value"])?;
            let id = parse_id(req(lobj, "id", &lp)?, &join_pointer(&lp, "id"))?;
            if !seen.insert(id.clone()) {
                return Err(err_struct(
                    &join_pointer(&lp, "id"),
                    format!("duplicate layer id `{id}`"),
                ));
            }
            let op = parse_layer_op(req(lobj, "op", &lp)?, &join_pointer(&lp, "op"))?;
            let weight = match lobj.get("weight") {
                Some(w) => Some(parse_source(
                    w,
                    &join_pointer(&lp, "weight"),
                    true,
                    ALL_OVERS,
                    expect_number,
                )?),
                None => None,
            };
            let value = parse_source(
                req(lobj, "value", &lp)?,
                &join_pointer(&lp, "value"),
                true,
                ALL_OVERS,
                parse_color_lit,
            )?;
            layers.push(ColorLayer {
                id,
                op,
                weight,
                value,
            });
        }
        return Ok(PColor::Layered { base, layers });
    }
    Ok(PColor::Source(parse_source(
        val,
        ptr,
        true,
        ALL_OVERS,
        parse_color_lit,
    )?))
}

fn parse_p_bool(val: &JsonValue, ptr: &str) -> Result<PBool, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, expect_bool)
}

fn parse_p_int(val: &JsonValue, ptr: &str) -> Result<PInt, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, expect_safe_int)
}

fn parse_p_text(val: &JsonValue, ptr: &str) -> Result<PText, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, |v, p| {
        expect_string(v, p).map(ToString::to_string)
    })
}

fn parse_p_asset(val: &JsonValue, ptr: &str) -> Result<PAsset, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, parse_id)
}

fn parse_nullable_id(val: &JsonValue, ptr: &str) -> Result<Option<String>, Diagnostic> {
    if matches!(val, JsonValue::Null) {
        Ok(None)
    } else {
        parse_id(val, ptr).map(Some)
    }
}

fn parse_p_nullable_asset(val: &JsonValue, ptr: &str) -> Result<PNullableAsset, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, parse_nullable_id)
}

fn parse_p_region(val: &JsonValue, ptr: &str) -> Result<PRegion, Diagnostic> {
    parse_source(val, ptr, false, ALL_OVERS, parse_region_lit)
}

fn parse_p_ratio(val: &JsonValue, ptr: &str) -> Result<PRatio, Diagnostic> {
    parse_source(val, ptr, true, STAGE_OVERS, parse_ratio_lit)
}

fn parse_p_ratios(val: &JsonValue, ptr: &str) -> Result<PRatios, Diagnostic> {
    match val {
        JsonValue::Array(arr) => {
            let mut list = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                list.push(parse_p_ratio(item, &join_pointer_index(ptr, i))?);
            }
            Ok(PRatios::List(list))
        }
        JsonValue::Object(obj) => {
            if obj.contains_key("expr") {
                Ok(PRatios::Expr(parse_expr_obj(obj, ptr)?))
            } else if obj.contains_key("over") || obj.contains_key("keys") {
                Ok(PRatios::Track(parse_track(
                    obj,
                    ptr,
                    false,
                    STAGE_OVERS,
                    |v, p| {
                        let a = expect_array(v, p)?;
                        let mut out = Vec::with_capacity(a.len());
                        for (i, item) in a.iter().enumerate() {
                            out.push(parse_ratio_lit(item, &join_pointer_index(p, i))?);
                        }
                        Ok(out)
                    },
                )?))
            } else {
                Err(err_struct(ptr, "invalid `ratios` property"))
            }
        }
        _ => Err(err_struct(
            ptr,
            "expected array, expr, or track for `ratios`",
        )),
    }
}

pub(crate) fn parse_variable(val: &JsonValue, ptr: &str) -> Result<TypedProperty, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["type", "value"])?;
    let ty = expect_string(req(obj, "type", ptr)?, &join_pointer(ptr, "type"))?;
    let v = req(obj, "value", ptr)?;
    let vp = join_pointer(ptr, "value");
    match ty {
        "number" => Ok(TypedProperty::Number(parse_p_number(v, &vp)?)),
        "vec2" => Ok(TypedProperty::Vec2(parse_p_vec2(v, &vp)?)),
        "color" => Ok(TypedProperty::Color(parse_p_color(v, &vp)?)),
        "int" => Ok(TypedProperty::Int(parse_p_int(v, &vp)?)),
        "bool" => Ok(TypedProperty::Bool(parse_p_bool(v, &vp)?)),
        "text" => Ok(TypedProperty::Text(parse_p_text(v, &vp)?)),
        "asset" => Ok(TypedProperty::Asset(parse_p_asset(v, &vp)?)),
        "region" => Ok(TypedProperty::Region(parse_p_region(v, &vp)?)),
        "ratio" => Ok(TypedProperty::Ratio(parse_p_ratio(v, &vp)?)),
        "ratios" => Ok(TypedProperty::Ratios(parse_p_ratios(v, &vp)?)),
        other => Err(err_struct(
            &join_pointer(ptr, "type"),
            format!("unknown value type `{other}`"),
        )),
    }
}

fn parse_fx_value(val: &JsonValue, ptr: &str) -> Result<TypedProperty, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["type", "value"])?;
    let ty = expect_string(req(obj, "type", ptr)?, &join_pointer(ptr, "type"))?;
    let v = req(obj, "value", ptr)?;
    let vp = join_pointer(ptr, "value");
    match ty {
        "number" => Ok(TypedProperty::Number(parse_p_number(v, &vp)?)),
        "vec2" => Ok(TypedProperty::Vec2(parse_p_vec2(v, &vp)?)),
        "vec3" => {
            let arr = expect_array(v, &vp)?;
            if arr.len() != 3 {
                return Err(err_struct(&vp, "vec3 effect value must have 3 elements"));
            }
            Ok(TypedProperty::Vec3([
                parse_p_number(&arr[0], &join_pointer_index(&vp, 0))?,
                parse_p_number(&arr[1], &join_pointer_index(&vp, 1))?,
                parse_p_number(&arr[2], &join_pointer_index(&vp, 2))?,
            ]))
        }
        "vec4" => {
            let arr = expect_array(v, &vp)?;
            if arr.len() != 4 {
                return Err(err_struct(&vp, "vec4 effect value must have 4 elements"));
            }
            Ok(TypedProperty::Vec4([
                parse_p_number(&arr[0], &join_pointer_index(&vp, 0))?,
                parse_p_number(&arr[1], &join_pointer_index(&vp, 1))?,
                parse_p_number(&arr[2], &join_pointer_index(&vp, 2))?,
                parse_p_number(&arr[3], &join_pointer_index(&vp, 3))?,
            ]))
        }
        "color" => Ok(TypedProperty::Color(parse_p_color(v, &vp)?)),
        "int" => Ok(TypedProperty::Int(parse_p_int(v, &vp)?)),
        "bool" => Ok(TypedProperty::Bool(parse_p_bool(v, &vp)?)),
        other => Err(err_struct(
            &join_pointer(ptr, "type"),
            format!("unsupported effect parameter type `{other}`"),
        )),
    }
}

pub(crate) fn parse_meta(val: &JsonValue, ptr: &str) -> Result<MetaSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["title", "artist", "authors", "level", "cover"])?;
    let mut authors = Vec::new();
    if let Some(av) = obj.get("authors") {
        let arr = expect_array(av, &join_pointer(ptr, "authors"))?;
        for (i, item) in arr.iter().enumerate() {
            authors.push(
                expect_string(item, &join_pointer_index(&join_pointer(ptr, "authors"), i))?
                    .to_string(),
            );
        }
    }
    Ok(MetaSpec {
        title: obj
            .get("title")
            .map(|v| expect_string(v, &join_pointer(ptr, "title")).map(ToString::to_string))
            .transpose()?,
        artist: obj
            .get("artist")
            .map(|v| expect_string(v, &join_pointer(ptr, "artist")).map(ToString::to_string))
            .transpose()?,
        authors,
        level: obj
            .get("level")
            .map(|v| expect_string(v, &join_pointer(ptr, "level")).map(ToString::to_string))
            .transpose()?,
        cover: obj
            .get("cover")
            .map(|v| parse_id(v, &join_pointer(ptr, "cover")))
            .transpose()?,
    })
}

pub(crate) fn parse_stage(val: &JsonValue, ptr: &str) -> Result<StageSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["design", "minAspect", "maxAspect", "aspects"])?;
    let design_ptr = join_pointer(ptr, "design");
    let design_arr = expect_array(req(obj, "design", ptr)?, &design_ptr)?;
    if design_arr.len() != 2 {
        return Err(err_struct(&design_ptr, "stage.design must be [W, H]"));
    }
    let w = expect_safe_int(&design_arr[0], &join_pointer_index(&design_ptr, 0))?;
    let h = expect_safe_int(&design_arr[1], &join_pointer_index(&design_ptr, 1))?;
    if w < 1 || h < 1 || w > u32::MAX as i64 || h > u32::MAX as i64 {
        return Err(err_struct(
            &design_ptr,
            "stage.design dimensions must be positive integers",
        ));
    }

    let has_min = obj.contains_key("minAspect");
    let has_max = obj.contains_key("maxAspect");
    let has_aspects = obj.contains_key("aspects");
    if has_min != has_max {
        return Err(err_struct(
            ptr,
            "`minAspect` and `maxAspect` must either both be specified or both omitted",
        ));
    }
    if has_min && has_aspects {
        return Err(err_struct(
            ptr,
            "`minAspect`/`maxAspect` and `aspects` are mutually exclusive",
        ));
    }

    let aspect = if has_min {
        StageAspectSpec::Continuous {
            min: parse_p_ratio(req(obj, "minAspect", ptr)?, &join_pointer(ptr, "minAspect"))?,
            max: parse_p_ratio(req(obj, "maxAspect", ptr)?, &join_pointer(ptr, "maxAspect"))?,
        }
    } else if has_aspects {
        StageAspectSpec::StrictList(parse_p_ratios(
            req(obj, "aspects", ptr)?,
            &join_pointer(ptr, "aspects"),
        )?)
    } else {
        StageAspectSpec::DefaultRange
    };

    Ok(StageSpec {
        design: [w as u32, h as u32],
        aspect,
    })
}

pub(crate) fn parse_assets(val: &JsonValue, ptr: &str) -> Result<BTreeMap<String, AssetSpec>, Diagnostic> {
    parse_id_map(val, ptr, parse_single_asset)
}

pub(crate) fn parse_single_asset(av: &JsonValue, ap: &str) -> Result<AssetSpec, Diagnostic> {
        let obj = expect_object(av, ap)?;
        let kind_str = expect_string(req(obj, "kind", ap)?, &join_pointer(ap, "kind"))?;
        let kind = match kind_str {
            "audio" => AssetKind::Audio,
            "image" => AssetKind::Image,
            "video" => AssetKind::Video,
            "font" => AssetKind::Font,
            "shader" => AssetKind::Shader,
            other => {
                return Err(err_struct(
                    &join_pointer(ap, "kind"),
                    format!("unknown asset kind `{other}`"),
                ));
            }
        };
        let path_ptr = join_pointer(ap, "path");
        let path = expect_string(req(obj, "path", ap)?, &path_ptr)?;
        if !is_valid_asset_path(path) {
            return Err(err_struct(
                &path_ptr,
                format!("invalid relative asset path `{path}`"),
            ));
        }

        if kind == AssetKind::Shader {
            check_allowed_keys(obj, ap, &["kind", "path", "inputs"])?;
            let inputs_ptr = join_pointer(ap, "inputs");
            let inputs_obj = expect_object(req(obj, "inputs", ap)?, &inputs_ptr)?;
            if inputs_obj.len() > 64 {
                return Err(err_struct(
                    &inputs_ptr,
                    "shader inputs cannot exceed 64 entries",
                ));
            }
            let mut inputs = BTreeMap::new();
            let mut occupied = [false; 64];
            for (ik, iv) in inputs_obj.iter() {
                let ip = join_pointer(&inputs_ptr, ik);
                if !is_valid_id(ik) {
                    return Err(err_struct(&ip, format!("invalid shader input name `{ik}`")));
                }
                let iobj = expect_object(iv, &ip)?;
                check_allowed_keys(iobj, &ip, &["type", "slot", "default"])?;
                let ty = expect_string(req(iobj, "type", &ip)?, &join_pointer(&ip, "type"))?;
                let slot_i = expect_safe_int(req(iobj, "slot", &ip)?, &join_pointer(&ip, "slot"))?;
                let def_v = req(iobj, "default", &ip)?;
                let def_p = join_pointer(&ip, "default");
                let default = match ty {
                    "number" => ShaderDefault::Number(expect_number(def_v, &def_p)?),
                    "vec2" => ShaderDefault::Vec2(parse_vec2_lit(def_v, &def_p)?),
                    "vec3" => {
                        let arr = expect_array(def_v, &def_p)?;
                        if arr.len() != 3 {
                            return Err(err_struct(&def_p, "vec3 default must have 3 numbers"));
                        }
                        ShaderDefault::Vec3([
                            expect_number(&arr[0], &join_pointer_index(&def_p, 0))?,
                            expect_number(&arr[1], &join_pointer_index(&def_p, 1))?,
                            expect_number(&arr[2], &join_pointer_index(&def_p, 2))?,
                        ])
                    }
                    "vec4" => {
                        let arr = expect_array(def_v, &def_p)?;
                        if arr.len() != 4 {
                            return Err(err_struct(&def_p, "vec4 default must have 4 numbers"));
                        }
                        ShaderDefault::Vec4([
                            expect_number(&arr[0], &join_pointer_index(&def_p, 0))?,
                            expect_number(&arr[1], &join_pointer_index(&def_p, 1))?,
                            expect_number(&arr[2], &join_pointer_index(&def_p, 2))?,
                            expect_number(&arr[3], &join_pointer_index(&def_p, 3))?,
                        ])
                    }
                    "color" => ShaderDefault::Color(parse_color_lit(def_v, &def_p)?),
                    "int" => {
                        let n = expect_safe_int(def_v, &def_p)?;
                        if !(-16_777_216..=16_777_216).contains(&n) {
                            return Err(err_struct(
                                &def_p,
                                "shader int default must be in [-16777216, 16777216]",
                            ));
                        }
                        ShaderDefault::Int(n)
                    }
                    "bool" => ShaderDefault::Bool(expect_bool(def_v, &def_p)?),
                    other => {
                        return Err(err_struct(
                            &join_pointer(&ip, "type"),
                            format!("unsupported shader input type `{other}`"),
                        ));
                    }
                };
                let width = default.scalar_width() as i64;
                if slot_i < 0 || slot_i + width > 64 {
                    return Err(err_struct(
                        &join_pointer(&ip, "slot"),
                        format!(
                            "shader input `{ik}` slot [{slot_i}, {}) out of [0, 64)",
                            slot_i + width
                        ),
                    ));
                }
                for s in slot_i..(slot_i + width) {
                    if occupied[s as usize] {
                        return Err(err_struct(
                            &join_pointer(&ip, "slot"),
                            format!("shader input `{ik}` overlaps scalar slot {s}"),
                        ));
                    }
                    occupied[s as usize] = true;
                }
                inputs.insert(
                    ik.to_string(),
                    ShaderInputSpec {
                        slot: slot_i as u32,
                        default,
                    },
                );
            }
            Ok(AssetSpec {
                kind,
                path: path.to_string(),
                inputs,
            })
        } else {
            check_allowed_keys(obj, ap, &["kind", "path"])?;
            Ok(AssetSpec {
                kind,
                path: path.to_string(),
                inputs: BTreeMap::new(),
            })
        }
}

pub(crate) fn parse_timing(val: &JsonValue, ptr: &str) -> Result<TimingSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &[
            "origin",
            "tempo",
            "sourceRate",
            "anchors",
            "meter",
            "grids",
            "pauses",
            "warps",
            "display",
        ],
    )?;

    let has_tempo = obj.contains_key("tempo");
    let has_anchors = obj.contains_key("anchors");
    if has_tempo == has_anchors {
        return Err(err_struct(
            ptr,
            "`timing` must specify exactly one of `tempo` or `anchors`",
        ));
    }

    let source_rate = match obj.get("sourceRate") {
        Some(v) => {
            let sr = expect_safe_int(v, &join_pointer(ptr, "sourceRate"))?;
            if sr < 1 {
                return Err(err_struct(
                    &join_pointer(ptr, "sourceRate"),
                    "sourceRate must be >= 1",
                ));
            }
            Some(sr as u64)
        }
        None => None,
    };

    let mode = if has_anchors {
        if obj.contains_key("origin") || obj.contains_key("pauses") || obj.contains_key("warps") {
            return Err(err_struct(
                ptr,
                "anchors timing mode cannot be combined with `origin`, `pauses`, or `warps`",
            ));
        }
        let sr = source_rate.ok_or_else(|| {
            err_struct(
                &join_pointer(ptr, "sourceRate"),
                "anchors timing mode requires `sourceRate`",
            )
        })?;
        let anchors_ptr = join_pointer(ptr, "anchors");
        let arr = expect_array(req(obj, "anchors", ptr)?, &anchors_ptr)?;
        if arr.len() < 2 {
            return Err(err_struct(
                &anchors_ptr,
                "`anchors` requires at least 2 entries",
            ));
        }
        let mut anchors = Vec::with_capacity(arr.len());
        for (i, av) in arr.iter().enumerate() {
            let ap = join_pointer_index(&anchors_ptr, i);
            let aobj = expect_object(av, &ap)?;
            check_allowed_keys(aobj, &ap, &["beat", "sampleFrame"])?;
            let beat = parse_beat(req(aobj, "beat", &ap)?, &join_pointer(&ap, "beat"))?;
            let sample_frame = expect_safe_int(
                req(aobj, "sampleFrame", &ap)?,
                &join_pointer(&ap, "sampleFrame"),
            )?;
            anchors.push(AnchorSpec { beat, sample_frame });
        }
        TimingModeSpec::Anchors {
            source_rate: sr,
            anchors,
        }
    } else {
        let origin = match obj.get("origin") {
            Some(ov) => {
                let op = join_pointer(ptr, "origin");
                let oobj = expect_object(ov, &op)?;
                check_allowed_keys(oobj, &op, &["beat", "audioNs"])?;
                OriginSpec {
                    beat: parse_beat(req(oobj, "beat", &op)?, &join_pointer(&op, "beat"))?,
                    audio_ns: expect_safe_int(
                        req(oobj, "audioNs", &op)?,
                        &join_pointer(&op, "audioNs"),
                    )?,
                }
            }
            None => OriginSpec::default(),
        };

        let tempo_ptr = join_pointer(ptr, "tempo");
        let tempo_v = req(obj, "tempo", ptr)?;
        let points = match tempo_v {
            JsonValue::Int(_) | JsonValue::Float(_) => vec![TempoPointSpec {
                beat: Beat::ZERO,
                bpm: expect_pos_number(tempo_v, &tempo_ptr)?,
                to_next: None,
            }],
            JsonValue::Array(arr) => {
                if arr.is_empty() {
                    return Err(err_struct(&tempo_ptr, "`tempo` array cannot be empty"));
                }
                let mut pts = Vec::with_capacity(arr.len());
                for (i, pv) in arr.iter().enumerate() {
                    let pp = join_pointer_index(&tempo_ptr, i);
                    let pobj = expect_object(pv, &pp)?;
                    check_allowed_keys(pobj, &pp, &["beat", "bpm", "toNext"])?;
                    let beat = parse_beat(req(pobj, "beat", &pp)?, &join_pointer(&pp, "beat"))?;
                    let bpm = expect_pos_number(req(pobj, "bpm", &pp)?, &join_pointer(&pp, "bpm"))?;
                    let to_next = match pobj.get("toNext") {
                        Some(tnv) => {
                            let tnp = join_pointer(&pp, "toNext");
                            let tnobj = expect_object(tnv, &tnp)?;
                            check_allowed_keys(
                                tnobj,
                                &tnp,
                                &["curve", "over", "quantity", "endBpm"],
                            )?;
                            let curve = expect_string(
                                req(tnobj, "curve", &tnp)?,
                                &join_pointer(&tnp, "curve"),
                            )?;
                            if curve != "linear" {
                                return Err(err_struct(
                                    &join_pointer(&tnp, "curve"),
                                    format!("unsupported tempo curve `{curve}`"),
                                ));
                            }
                            let over = match expect_string(
                                req(tnobj, "over", &tnp)?,
                                &join_pointer(&tnp, "over"),
                            )? {
                                "beat" => TempoRampOver::Beat,
                                "second" => TempoRampOver::Second,
                                other => {
                                    return Err(err_struct(
                                        &join_pointer(&tnp, "over"),
                                        format!("invalid tempo ramp over `{other}`"),
                                    ));
                                }
                            };
                            let quantity = match tnobj.get("quantity") {
                                Some(qv) => {
                                    match expect_string(qv, &join_pointer(&tnp, "quantity"))? {
                                        "bpm" => TempoRampQuantity::Bpm,
                                        "secondsPerBeat" => TempoRampQuantity::SecondsPerBeat,
                                        other => {
                                            return Err(err_struct(
                                                &join_pointer(&tnp, "quantity"),
                                                format!("invalid tempo ramp quantity `{other}`"),
                                            ));
                                        }
                                    }
                                }
                                None => TempoRampQuantity::Bpm,
                            };
                            if quantity == TempoRampQuantity::SecondsPerBeat
                                && over != TempoRampOver::Beat
                            {
                                return Err(err_struct(
                                    &tnp,
                                    "`secondsPerBeat` requires `over: \"beat\"`",
                                ));
                            }
                            let end_bpm = tnobj
                                .get("endBpm")
                                .map(|eb| expect_pos_number(eb, &join_pointer(&tnp, "endBpm")))
                                .transpose()?;
                            Some(TempoToNext {
                                over,
                                quantity,
                                end_bpm,
                            })
                        }
                        None => None,
                    };
                    pts.push(TempoPointSpec { beat, bpm, to_next });
                }
                pts
            }
            _ => {
                return Err(err_struct(
                    &tempo_ptr,
                    "tempo must be a positive number or array",
                ));
            }
        };

        let mut pauses = Vec::new();
        if let Some(pv) = obj.get("pauses") {
            let pp = join_pointer(ptr, "pauses");
            for (i, item) in expect_array(pv, &pp)?.iter().enumerate() {
                let ip = join_pointer_index(&pp, i);
                let iobj = expect_object(item, &ip)?;
                check_allowed_keys(iobj, &ip, &["beat", "delayNs", "stopNs"])?;
                let beat = parse_beat(req(iobj, "beat", &ip)?, &join_pointer(&ip, "beat"))?;
                let delay_ns = match iobj.get("delayNs") {
                    Some(v) => expect_safe_int(v, &join_pointer(&ip, "delayNs"))?,
                    None => 0,
                };
                let stop_ns = match iobj.get("stopNs") {
                    Some(v) => expect_safe_int(v, &join_pointer(&ip, "stopNs"))?,
                    None => 0,
                };
                if delay_ns < 0 || stop_ns < 0 || (delay_ns == 0 && stop_ns == 0) {
                    return Err(err_struct(
                        &ip,
                        "pause must specify at least one positive `delayNs` or `stopNs`",
                    ));
                }
                pauses.push(PauseSpec {
                    beat,
                    delay_ns,
                    stop_ns,
                });
            }
        }

        let mut warps = Vec::new();
        if let Some(wv) = obj.get("warps") {
            let wp = join_pointer(ptr, "warps");
            for (i, item) in expect_array(wv, &wp)?.iter().enumerate() {
                let ip = join_pointer_index(&wp, i);
                let iobj = expect_object(item, &ip)?;
                check_allowed_keys(iobj, &ip, &["from", "to"])?;
                let from = parse_beat(req(iobj, "from", &ip)?, &join_pointer(&ip, "from"))?;
                let to = parse_beat(req(iobj, "to", &ip)?, &join_pointer(&ip, "to"))?;
                warps.push(WarpSpec { from, to });
            }
        }

        TimingModeSpec::Tempo {
            origin,
            points,
            pauses,
            warps,
        }
    };

    let mut meter = Vec::new();
    if let Some(mv) = obj.get("meter") {
        let mp = join_pointer(ptr, "meter");
        let arr = expect_array(mv, &mp)?;
        if arr.is_empty() {
            return Err(err_struct(
                &mp,
                "`meter` array cannot be empty when specified",
            ));
        }
        for (i, item) in arr.iter().enumerate() {
            let ip = join_pointer_index(&mp, i);
            let iobj = expect_object(item, &ip)?;
            check_allowed_keys(iobj, &ip, &["beat", "signature", "groups"])?;
            let beat = parse_beat(req(iobj, "beat", &ip)?, &join_pointer(&ip, "beat"))?;
            let sig_p = join_pointer(&ip, "signature");
            let sig_arr = expect_array(req(iobj, "signature", &ip)?, &sig_p)?;
            if sig_arr.len() != 2 {
                return Err(err_struct(&sig_p, "signature must be [num, den]"));
            }
            let s0 = expect_safe_int(&sig_arr[0], &join_pointer_index(&sig_p, 0))?;
            let s1 = expect_safe_int(&sig_arr[1], &join_pointer_index(&sig_p, 1))?;
            if s0 < 1 || s1 < 1 || s0 > u32::MAX as i64 || s1 > u32::MAX as i64 {
                return Err(err_struct(
                    &sig_p,
                    "signature entries must be positive integers",
                ));
            }
            let groups = match iobj.get("groups") {
                Some(gv) => {
                    let gp = join_pointer(&ip, "groups");
                    let garr = expect_array(gv, &gp)?;
                    if garr.is_empty() {
                        return Err(err_struct(&gp, "meter groups cannot be empty"));
                    }
                    let mut out = Vec::with_capacity(garr.len());
                    for (j, g) in garr.iter().enumerate() {
                        let gn = expect_safe_int(g, &join_pointer_index(&gp, j))?;
                        if gn < 1 || gn > u32::MAX as i64 {
                            return Err(err_struct(
                                &join_pointer_index(&gp, j),
                                "group must be >= 1",
                            ));
                        }
                        out.push(gn as u32);
                    }
                    Some(out)
                }
                None => None,
            };
            meter.push(MeterSpec {
                beat,
                signature: [s0 as u32, s1 as u32],
                groups,
            });
        }
    }

    let grids = match obj.get("grids") {
        Some(gv) => parse_id_map(gv, &join_pointer(ptr, "grids"), |v, gp| {
            let gobj = expect_object(v, gp)?;
            check_allowed_keys(gobj, gp, &["at", "until", "ratio"])?;
            let at = parse_beat(req(gobj, "at", gp)?, &join_pointer(gp, "at"))?;
            let until = parse_beat(req(gobj, "until", gp)?, &join_pointer(gp, "until"))?;
            let rp = join_pointer(gp, "ratio");
            let rarr = expect_array(req(gobj, "ratio", gp)?, &rp)?;
            if rarr.len() != 2 {
                return Err(err_struct(&rp, "grid ratio must be [p, q]"));
            }
            let r0 = expect_safe_int(&rarr[0], &join_pointer_index(&rp, 0))?;
            let r1 = expect_safe_int(&rarr[1], &join_pointer_index(&rp, 1))?;
            if r0 < 1 || r1 < 1 || r0 > u32::MAX as i64 || r1 > u32::MAX as i64 {
                return Err(err_struct(
                    &rp,
                    "grid ratio components must be positive integers",
                ));
            }
            Ok(GridSpec {
                at,
                until,
                ratio: [r0 as u32, r1 as u32],
            })
        })?,
        None => BTreeMap::new(),
    };

    let display = match obj.get("display") {
        Some(dv) => {
            let dp = join_pointer(ptr, "display");
            let dobj = expect_object(dv, &dp)?;
            check_allowed_keys(dobj, &dp, &["bpm", "referenceBpm"])?;
            Some(DisplayTimingSpec {
                bpm: dobj
                    .get("bpm")
                    .map(|v| expect_string(v, &join_pointer(&dp, "bpm")).map(ToString::to_string))
                    .transpose()?,
                reference_bpm: dobj
                    .get("referenceBpm")
                    .map(|v| expect_pos_number(v, &join_pointer(&dp, "referenceBpm")))
                    .transpose()?,
            })
        }
        None => None,
    };

    Ok(TimingSpec {
        mode,
        source_rate,
        meter,
        grids,
        display,
    })
}

pub(crate) fn parse_scroll(val: &JsonValue, ptr: &str) -> Result<ScrollSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["unit", "speed"])?;
    let unit = match expect_string(req(obj, "unit", ptr)?, &join_pointer(ptr, "unit"))? {
        "duPerSecond" => ScrollUnit::DuPerSecond,
        "duPerBeat" => ScrollUnit::DuPerBeat,
        other => {
            return Err(err_struct(
                &join_pointer(ptr, "unit"),
                format!("unknown scroll unit `{other}`"),
            ));
        }
    };
    let speed = parse_p_number(req(obj, "speed", ptr)?, &join_pointer(ptr, "speed"))?;
    Ok(ScrollSpec { unit, speed })
}

fn parse_transform(val: &JsonValue, ptr: &str) -> Result<TransformSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &["position", "rotation", "scale", "anchor", "skewX"],
    )?;
    Ok(TransformSpec {
        position: obj
            .get("position")
            .map(|v| parse_p_vec2(v, &join_pointer(ptr, "position")))
            .transpose()?,
        rotation: obj
            .get("rotation")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "rotation")))
            .transpose()?,
        scale: obj
            .get("scale")
            .map(|v| parse_p_vec2(v, &join_pointer(ptr, "scale")))
            .transpose()?,
        anchor: obj
            .get("anchor")
            .map(|v| parse_p_vec2(v, &join_pointer(ptr, "anchor")))
            .transpose()?,
        skew_x: obj
            .get("skewX")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "skewX")))
            .transpose()?,
    })
}

fn parse_edge(obj: &JsonObject, ptr: &str) -> Result<EdgeKind, Diagnostic> {
    match obj.get("edge") {
        None => Ok(EdgeKind::Closed),
        Some(v) => match expect_string(v, &join_pointer(ptr, "edge"))? {
            "closed" => Ok(EdgeKind::Closed),
            "open" => Ok(EdgeKind::Open),
            other => Err(err_struct(
                &join_pointer(ptr, "edge"),
                format!("unknown edge `{other}`"),
            )),
        },
    }
}

fn parse_fill_rule(obj: &JsonObject, ptr: &str) -> Result<FillRule, Diagnostic> {
    match obj.get("fillRule") {
        None => Ok(FillRule::NonZero),
        Some(v) => match expect_string(v, &join_pointer(ptr, "fillRule"))? {
            "nonZero" => Ok(FillRule::NonZero),
            "evenOdd" => Ok(FillRule::EvenOdd),
            other => Err(err_struct(
                &join_pointer(ptr, "fillRule"),
                format!("unknown fillRule `{other}`"),
            )),
        },
    }
}

pub(crate) fn parse_shape(val: &JsonValue, ptr: &str) -> Result<ShapeSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    let kind_str = expect_string(req(obj, "kind", ptr)?, &join_pointer(ptr, "kind"))?;
    let transform = match obj.get("transform") {
        Some(t) => parse_transform(t, &join_pointer(ptr, "transform"))?,
        None => TransformSpec::default(),
    };
    let kind = match kind_str {
        "empty" => {
            check_allowed_keys(obj, ptr, &["kind", "transform"])?;
            ShapeKindSpec::Empty
        }
        "plane" => {
            check_allowed_keys(obj, ptr, &["kind", "transform"])?;
            ShapeKindSpec::Plane
        }
        "strip" => {
            check_allowed_keys(
                obj,
                ptr,
                &["kind", "transform", "axis", "halfWidth", "edge"],
            )?;
            let axis = match expect_string(req(obj, "axis", ptr)?, &join_pointer(ptr, "axis"))? {
                "x" => Axis::X,
                "y" => Axis::Y,
                other => {
                    return Err(err_struct(
                        &join_pointer(ptr, "axis"),
                        format!("invalid strip axis `{other}`"),
                    ));
                }
            };
            let half_width =
                parse_p_number(req(obj, "halfWidth", ptr)?, &join_pointer(ptr, "halfWidth"))?;
            let edge = parse_edge(obj, ptr)?;
            ShapeKindSpec::Strip {
                axis,
                half_width,
                edge,
            }
        }
        "halfPlane" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "normal", "offset", "edge"])?;
            let normal = parse_p_vec2(req(obj, "normal", ptr)?, &join_pointer(ptr, "normal"))?;
            let offset = parse_p_number(req(obj, "offset", ptr)?, &join_pointer(ptr, "offset"))?;
            let edge = parse_edge(obj, ptr)?;
            ShapeKindSpec::HalfPlane {
                normal,
                offset,
                edge,
            }
        }
        "rect" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "size", "edge"])?;
            let size = parse_p_vec2(req(obj, "size", ptr)?, &join_pointer(ptr, "size"))?;
            let edge = parse_edge(obj, ptr)?;
            ShapeKindSpec::Rect { size, edge }
        }
        "circle" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "radius", "edge"])?;
            let radius = parse_p_number(req(obj, "radius", ptr)?, &join_pointer(ptr, "radius"))?;
            let edge = parse_edge(obj, ptr)?;
            ShapeKindSpec::Circle { radius, edge }
        }
        "polygon" => {
            check_allowed_keys(
                obj,
                ptr,
                &["kind", "transform", "points", "fillRule", "edge"],
            )?;
            let pp = join_pointer(ptr, "points");
            let arr = expect_array(req(obj, "points", ptr)?, &pp)?;
            if arr.len() < 3 {
                return Err(err_struct(&pp, "polygon requires at least 3 points"));
            }
            let mut points = Vec::with_capacity(arr.len());
            for (i, pv) in arr.iter().enumerate() {
                points.push(parse_p_vec2(pv, &join_pointer_index(&pp, i))?);
            }
            ShapeKindSpec::Polygon {
                points,
                fill_rule: parse_fill_rule(obj, ptr)?,
                edge: parse_edge(obj, ptr)?,
            }
        }
        "path" => {
            check_allowed_keys(
                obj,
                ptr,
                &[
                    "kind",
                    "transform",
                    "start",
                    "segments",
                    "closed",
                    "fillRule",
                    "edge",
                ],
            )?;
            let start = parse_p_vec2(req(obj, "start", ptr)?, &join_pointer(ptr, "start"))?;
            let sp = join_pointer(ptr, "segments");
            let arr = expect_array(req(obj, "segments", ptr)?, &sp)?;
            if arr.is_empty() {
                return Err(err_struct(&sp, "path requires at least 1 segment"));
            }
            let mut segments = Vec::with_capacity(arr.len());
            for (i, sv) in arr.iter().enumerate() {
                let segp = join_pointer_index(&sp, i);
                let sobj = expect_object(sv, &segp)?;
                check_allowed_keys(sobj, &segp, &["to", "controls"])?;
                let to = parse_p_vec2(req(sobj, "to", &segp)?, &join_pointer(&segp, "to"))?;
                let controls = match sobj.get("controls") {
                    Some(cv) => {
                        let cp = join_pointer(&segp, "controls");
                        let carr = expect_array(cv, &cp)?;
                        if carr.len() != 2 {
                            return Err(err_struct(
                                &cp,
                                "path segment controls must have 2 points",
                            ));
                        }
                        Some([
                            parse_p_vec2(&carr[0], &join_pointer_index(&cp, 0))?,
                            parse_p_vec2(&carr[1], &join_pointer_index(&cp, 1))?,
                        ])
                    }
                    None => None,
                };
                segments.push(PathSegmentSpec { to, controls });
            }
            let closed = expect_bool(req(obj, "closed", ptr)?, &join_pointer(ptr, "closed"))?;
            ShapeKindSpec::Path {
                start,
                segments,
                closed,
                fill_rule: parse_fill_rule(obj, ptr)?,
                edge: parse_edge(obj, ptr)?,
            }
        }
        "strokePath" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "path", "radius", "edge"])?;
            let path = parse_id(req(obj, "path", ptr)?, &join_pointer(ptr, "path"))?;
            let radius = parse_p_number(req(obj, "radius", ptr)?, &join_pointer(ptr, "radius"))?;
            let edge = parse_edge(obj, ptr)?;
            ShapeKindSpec::StrokePath { path, radius, edge }
        }
        "use" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "source"])?;
            let source = parse_id(req(obj, "source", ptr)?, &join_pointer(ptr, "source"))?;
            ShapeKindSpec::Use { source }
        }
        "union" | "intersect" | "subtract" | "xor" => {
            check_allowed_keys(obj, ptr, &["kind", "transform", "inputs"])?;
            let ip = join_pointer(ptr, "inputs");
            let arr = expect_array(req(obj, "inputs", ptr)?, &ip)?;
            if arr.len() < 2 {
                return Err(err_struct(&ip, "boolean shape requires at least 2 inputs"));
            }
            let mut inputs = Vec::with_capacity(arr.len());
            for (i, iv) in arr.iter().enumerate() {
                inputs.push(parse_id(iv, &join_pointer_index(&ip, i))?);
            }
            match kind_str {
                "union" => ShapeKindSpec::Union { inputs },
                "intersect" => ShapeKindSpec::Intersect { inputs },
                "subtract" => ShapeKindSpec::Subtract { inputs },
                "xor" => ShapeKindSpec::Xor { inputs },
                _ => unreachable!(),
            }
        }
        other => {
            return Err(err_struct(
                &join_pointer(ptr, "kind"),
                format!("unknown shape kind `{other}`"),
            ));
        }
    };
    Ok(ShapeSpec { transform, kind })
}

fn parse_mask(val: &JsonValue, ptr: &str) -> Result<MaskSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    let kind = expect_string(req(obj, "kind", ptr)?, &join_pointer(ptr, "kind"))?;
    match kind {
        "clip" => {
            check_allowed_keys(obj, ptr, &["kind", "region", "invert"])?;
            Ok(MaskSpec::Clip {
                region: parse_p_region(req(obj, "region", ptr)?, &join_pointer(ptr, "region"))?,
                invert: obj
                    .get("invert")
                    .map(|v| parse_p_bool(v, &join_pointer(ptr, "invert")))
                    .transpose()?,
            })
        }
        "mask" => {
            check_allowed_keys(
                obj,
                ptr,
                &["kind", "region", "invert", "feather", "opacity"],
            )?;
            Ok(MaskSpec::Mask {
                region: parse_p_region(req(obj, "region", ptr)?, &join_pointer(ptr, "region"))?,
                invert: obj
                    .get("invert")
                    .map(|v| parse_p_bool(v, &join_pointer(ptr, "invert")))
                    .transpose()?,
                feather: obj
                    .get("feather")
                    .map(|v| parse_p_number(v, &join_pointer(ptr, "feather")))
                    .transpose()?,
                opacity: obj
                    .get("opacity")
                    .map(|v| parse_p_number(v, &join_pointer(ptr, "opacity")))
                    .transpose()?,
            })
        }
        "alpha" | "luma" => {
            check_allowed_keys(obj, ptr, &["kind", "source", "invert", "stage"])?;
            let source = parse_id(req(obj, "source", ptr)?, &join_pointer(ptr, "source"))?;
            let invert = obj
                .get("invert")
                .map(|v| parse_p_bool(v, &join_pointer(ptr, "invert")))
                .transpose()?;
            let stage = match obj.get("stage") {
                None => MaskStage::AfterEffects,
                Some(sv) => match expect_string(sv, &join_pointer(ptr, "stage"))? {
                    "beforeEffects" => MaskStage::BeforeEffects,
                    "afterEffects" => MaskStage::AfterEffects,
                    other => {
                        return Err(err_struct(
                            &join_pointer(ptr, "stage"),
                            format!("invalid mask stage `{other}`"),
                        ));
                    }
                },
            };
            if kind == "alpha" {
                Ok(MaskSpec::Alpha {
                    source,
                    invert,
                    stage,
                })
            } else {
                Ok(MaskSpec::Luma {
                    source,
                    invert,
                    stage,
                })
            }
        }
        other => Err(err_struct(
            &join_pointer(ptr, "kind"),
            format!("unknown mask kind `{other}`"),
        )),
    }
}

fn parse_effect(val: &JsonValue, ptr: &str) -> Result<EffectSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &["shader", "start", "end", "enabled", "fallback", "params"],
    )?;
    let shader = parse_id(req(obj, "shader", ptr)?, &join_pointer(ptr, "shader"))?;
    let start = obj
        .get("start")
        .map(|v| parse_time(v, &join_pointer(ptr, "start")))
        .transpose()?;
    let end = obj
        .get("end")
        .map(|v| parse_time(v, &join_pointer(ptr, "end")))
        .transpose()?;
    let enabled = obj
        .get("enabled")
        .map(|v| parse_p_bool(v, &join_pointer(ptr, "enabled")))
        .transpose()?;
    let fallback = match obj.get("fallback") {
        None => EffectFallback::Error,
        Some(v) => match expect_string(v, &join_pointer(ptr, "fallback"))? {
            "error" => EffectFallback::Error,
            "bypass" => EffectFallback::Bypass,
            other => {
                return Err(err_struct(
                    &join_pointer(ptr, "fallback"),
                    format!("unknown fallback `{other}`"),
                ));
            }
        },
    };
    let params = match obj.get("params") {
        Some(pv) => parse_id_map(pv, &join_pointer(ptr, "params"), parse_fx_value)?,
        None => BTreeMap::new(),
    };

    Ok(EffectSpec {
        shader,
        start,
        end,
        enabled,
        fallback,
        params,
    })
}

fn parse_playback(val: &JsonValue, ptr: &str) -> Result<PlaybackSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["speed", "progress", "loop", "offsetNs"])?;
    Ok(PlaybackSpec {
        speed: obj
            .get("speed")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "speed")))
            .transpose()?,
        progress: obj
            .get("progress")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "progress")))
            .transpose()?,
        loop_playback: obj
            .get("loop")
            .map(|v| expect_bool(v, &join_pointer(ptr, "loop")))
            .transpose()?,
        offset_ns: match obj.get("offsetNs") {
            Some(v) => expect_safe_int(v, &join_pointer(ptr, "offsetNs"))?,
            None => 0,
        },
    })
}

fn parse_sheet(val: &JsonValue, ptr: &str) -> Result<SheetSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["frames"])?;
    let fp = join_pointer(ptr, "frames");
    let arr = expect_array(req(obj, "frames", ptr)?, &fp)?;
    if arr.is_empty() {
        return Err(err_struct(&fp, "sheet.frames must have at least one frame"));
    }
    let mut frames = Vec::with_capacity(arr.len());
    for (i, fv) in arr.iter().enumerate() {
        let p = join_pointer_index(&fp, i);
        let fobj = expect_object(fv, &p)?;
        check_allowed_keys(fobj, &p, &["rect", "durationNs"])?;
        let rp = join_pointer(&p, "rect");
        let rarr = expect_array(req(fobj, "rect", &p)?, &rp)?;
        if rarr.len() != 4 {
            return Err(err_struct(&rp, "frame rect must be [x, y, w, h]"));
        }
        let x = expect_safe_int(&rarr[0], &join_pointer_index(&rp, 0))?;
        let y = expect_safe_int(&rarr[1], &join_pointer_index(&rp, 1))?;
        let w = expect_safe_int(&rarr[2], &join_pointer_index(&rp, 2))?;
        let h = expect_safe_int(&rarr[3], &join_pointer_index(&rp, 3))?;
        if x < 0 || y < 0 || w < 1 || h < 1 {
            return Err(err_struct(
                &rp,
                "frame rect requires x>=0, y>=0, w>=1, h>=1",
            ));
        }
        let dur = expect_safe_int(
            req(fobj, "durationNs", &p)?,
            &join_pointer(&p, "durationNs"),
        )?;
        if dur < 1 {
            return Err(err_struct(
                &join_pointer(&p, "durationNs"),
                "durationNs must be >= 1",
            ));
        }
        frames.push(SpriteFrameSpec {
            rect: [x as u32, y as u32, w as u32, h as u32],
            duration_ns: dur,
        });
    }
    Ok(SheetSpec { frames })
}

fn parse_stroke(sv: &JsonValue, sp: &str) -> Result<StrokeSpec, Diagnostic> {
    let sobj = expect_object(sv, sp)?;
    check_allowed_keys(sobj, sp, &["color", "width"])?;
    Ok(StrokeSpec {
        color: parse_p_color(req(sobj, "color", sp)?, &join_pointer(sp, "color"))?,
        width: parse_p_number(req(sobj, "width", sp)?, &join_pointer(sp, "width"))?,
    })
}

fn parse_text_style(val: &JsonValue, ptr: &str) -> Result<TextStyleSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &[
            "font",
            "fallback",
            "size",
            "tracking",
            "lineHeight",
            "language",
            "direction",
            "writingMode",
            "orientation",
            "align",
            "anchor",
            "wrap",
            "overflow",
            "axes",
            "features",
            "color",
            "stroke",
        ],
    )?;
    let mut fallback = Vec::new();
    if let Some(fv) = obj.get("fallback") {
        let fp = join_pointer(ptr, "fallback");
        for (i, item) in expect_array(fv, &fp)?.iter().enumerate() {
            fallback.push(parse_id(item, &join_pointer_index(&fp, i))?);
        }
    }
    Ok(TextStyleSpec {
        font: obj
            .get("font")
            .map(|v| parse_p_nullable_asset(v, &join_pointer(ptr, "font")))
            .transpose()?,
        fallback,
        size: obj
            .get("size")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "size")))
            .transpose()?,
        tracking: obj
            .get("tracking")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "tracking")))
            .transpose()?,
        line_height: obj
            .get("lineHeight")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "lineHeight")))
            .transpose()?,
        language: obj
            .get("language")
            .map(|v| expect_string(v, &join_pointer(ptr, "language")).map(ToString::to_string))
            .transpose()?,
        direction: obj
            .get("direction")
            .map(
                |v| match expect_string(v, &join_pointer(ptr, "direction"))? {
                    "auto" => Ok(TextDirection::Auto),
                    "ltr" => Ok(TextDirection::Ltr),
                    "rtl" => Ok(TextDirection::Rtl),
                    other => Err(err_struct(
                        &join_pointer(ptr, "direction"),
                        format!("invalid direction `{other}`"),
                    )),
                },
            )
            .transpose()?,
        writing_mode: obj
            .get("writingMode")
            .map(
                |v| match expect_string(v, &join_pointer(ptr, "writingMode"))? {
                    "horizontal" => Ok(WritingMode::Horizontal),
                    "verticalRL" => Ok(WritingMode::VerticalRl),
                    "verticalLR" => Ok(WritingMode::VerticalLr),
                    other => Err(err_struct(
                        &join_pointer(ptr, "writingMode"),
                        format!("invalid writingMode `{other}`"),
                    )),
                },
            )
            .transpose()?,
        orientation: obj
            .get("orientation")
            .map(
                |v| match expect_string(v, &join_pointer(ptr, "orientation"))? {
                    "mixed" => Ok(TextOrientation::Mixed),
                    "upright" => Ok(TextOrientation::Upright),
                    other => Err(err_struct(
                        &join_pointer(ptr, "orientation"),
                        format!("invalid orientation `{other}`"),
                    )),
                },
            )
            .transpose()?,
        align: obj
            .get("align")
            .map(|v| match expect_string(v, &join_pointer(ptr, "align"))? {
                "start" => Ok(TextAlignSpec::Start),
                "center" => Ok(TextAlignSpec::Center),
                "end" => Ok(TextAlignSpec::End),
                "justify" => Ok(TextAlignSpec::Justify),
                other => Err(err_struct(
                    &join_pointer(ptr, "align"),
                    format!("invalid align `{other}`"),
                )),
            })
            .transpose()?,
        anchor: obj
            .get("anchor")
            .map(|v| parse_p_vec2(v, &join_pointer(ptr, "anchor")))
            .transpose()?,
        wrap: obj
            .get("wrap")
            .map(|v| match expect_string(v, &join_pointer(ptr, "wrap"))? {
                "word" => Ok(TextWrap::Word),
                "grapheme" => Ok(TextWrap::Grapheme),
                "none" => Ok(TextWrap::None),
                other => Err(err_struct(
                    &join_pointer(ptr, "wrap"),
                    format!("invalid wrap `{other}`"),
                )),
            })
            .transpose()?,
        overflow: obj
            .get("overflow")
            .map(
                |v| match expect_string(v, &join_pointer(ptr, "overflow"))? {
                    "clip" => Ok(TextOverflow::Clip),
                    "ellipsis" => Ok(TextOverflow::Ellipsis),
                    "visible" => Ok(TextOverflow::Visible),
                    other => Err(err_struct(
                        &join_pointer(ptr, "overflow"),
                        format!("invalid overflow `{other}`"),
                    )),
                },
            )
            .transpose()?,
        axes: match obj.get("axes") {
            Some(v) => parse_id_map(v, &join_pointer(ptr, "axes"), parse_p_number)?,
            None => BTreeMap::new(),
        },
        features: match obj.get("features") {
            Some(v) => parse_id_map(v, &join_pointer(ptr, "features"), expect_safe_int)?,
            None => BTreeMap::new(),
        },
        color: obj
            .get("color")
            .map(|v| parse_p_color(v, &join_pointer(ptr, "color")))
            .transpose()?,
        stroke: obj
            .get("stroke")
            .map(|sv| parse_stroke(sv, &join_pointer(ptr, "stroke")))
            .transpose()?,
    })
}

fn parse_path_layout(val: &JsonValue, ptr: &str) -> Result<PathLayoutSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &[
            "shape",
            "startOffset",
            "endOffset",
            "baseline",
            "reverse",
            "orient",
            "overflow",
        ],
    )?;
    let shape = parse_id(req(obj, "shape", ptr)?, &join_pointer(ptr, "shape"))?;
    let orient = match obj.get("orient") {
        None => PathOrient::Tangent,
        Some(v) => match expect_string(v, &join_pointer(ptr, "orient"))? {
            "tangent" => PathOrient::Tangent,
            "upright" => PathOrient::Upright,
            other => {
                return Err(err_struct(
                    &join_pointer(ptr, "orient"),
                    format!("invalid orient `{other}`"),
                ));
            }
        },
    };
    let overflow = match obj.get("overflow") {
        None => PathOverflow::Clip,
        Some(v) => match expect_string(v, &join_pointer(ptr, "overflow"))? {
            "clip" => PathOverflow::Clip,
            "wrap" => PathOverflow::Wrap,
            "visible" => PathOverflow::Visible,
            other => {
                return Err(err_struct(
                    &join_pointer(ptr, "overflow"),
                    format!("invalid overflow `{other}`"),
                ));
            }
        },
    };
    Ok(PathLayoutSpec {
        shape,
        start_offset: obj
            .get("startOffset")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "startOffset")))
            .transpose()?,
        end_offset: obj
            .get("endOffset")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "endOffset")))
            .transpose()?,
        baseline: obj
            .get("baseline")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "baseline")))
            .transpose()?,
        reverse: obj
            .get("reverse")
            .map(|v| parse_p_bool(v, &join_pointer(ptr, "reverse")))
            .transpose()?,
        orient,
        overflow,
    })
}

fn parse_hit(
    val: &JsonValue,
    ptr: &str,
    schema: &dyn PzcModeSchema,
) -> Result<HitSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["transform", "at", "region", "phases"])?;
    let transform = match obj.get("transform") {
        Some(t) => parse_transform(t, &join_pointer(ptr, "transform"))?,
        None => TransformSpec::default(),
    };
    let at = match obj.get("at") {
        None => HitSampleAt::InputTime,
        Some(v) => match expect_string(v, &join_pointer(ptr, "at"))? {
            "inputTime" => HitSampleAt::InputTime,
            "hitTime" => HitSampleAt::HitTime,
            other => {
                return Err(err_struct(
                    &join_pointer(ptr, "at"),
                    format!("invalid hit.at `{other}`"),
                ));
            }
        },
    };
    let region = obj
        .get("region")
        .map(|v| parse_p_region(v, &join_pointer(ptr, "region")))
        .transpose()?;
    let phases = match obj.get("phases") {
        None => HitPhasesSpec::default(),
        Some(pv) => {
            let pp = join_pointer(ptr, "phases");
            let pobj = expect_object(pv, &pp)?;
            let mut map = BTreeMap::new();
            for (k, v) in pobj.iter() {
                let kp = join_pointer(&pp, k);
                if !schema.has_hit_action(k) {
                    return Err(err_struct(
                        &kp,
                        format!("unknown hit phase action `{k}` for mode `{}`", schema.mode_id()),
                    ));
                }
                map.insert(k.to_string(), parse_p_region(v, &kp)?);
            }
            HitPhasesSpec { phases: map }
        }
    };
    Ok(HitSpec {
        transform,
        at,
        region,
        phases,
    })
}

fn parse_feedback(val: &JsonValue, ptr: &str) -> Result<FeedbackSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["sound", "gain", "visual", "zIndex", "tint"])?;
    Ok(FeedbackSpec {
        sound: obj
            .get("sound")
            .map(|v| parse_p_asset(v, &join_pointer(ptr, "sound")))
            .transpose()?,
        gain: obj
            .get("gain")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "gain")))
            .transpose()?,
        visual: obj
            .get("visual")
            .map(|v| parse_id(v, &join_pointer(ptr, "visual")))
            .transpose()?,
        z_index: obj
            .get("zIndex")
            .map(|v| parse_p_number(v, &join_pointer(ptr, "zIndex")))
            .transpose()?,
        tint: obj
            .get("tint")
            .map(|v| parse_p_color(v, &join_pointer(ptr, "tint")))
            .transpose()?,
    })
}

fn parse_media_fit(obj: &JsonObject, ptr: &str) -> Result<MediaFit, Diagnostic> {
    match obj.get("fit") {
        None => Ok(MediaFit::Contain),
        Some(v) => match expect_string(v, &join_pointer(ptr, "fit"))? {
            "contain" => Ok(MediaFit::Contain),
            "cover" => Ok(MediaFit::Cover),
            "stretch" => Ok(MediaFit::Stretch),
            other => Err(err_struct(
                &join_pointer(ptr, "fit"),
                format!("unknown fit `{other}`"),
            )),
        },
    }
}

pub(crate) fn parse_node(
    val: &JsonValue,
    ptr: &str,
    schema: &dyn PzcModeSchema,
) -> Result<NodeSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    let id = parse_id(req(obj, "id", ptr)?, &join_pointer(ptr, "id"))?;
    if is_reserved_node_id(&id) {
        return Err(err_struct(
            &join_pointer(ptr, "id"),
            format!("node id `{id}` is reserved"),
        ));
    }
    let kind_str = expect_string(req(obj, "kind", ptr)?, &join_pointer(ptr, "kind"))?;

    let base_keys: &[&str] = &[
        "id",
        "kind",
        "parent",
        "tags",
        "transform",
        "zIndex",
        "visible",
        "opacity",
        "tint",
        "masks",
        "effects",
        "start",
        "end",
    ];
    let extra_keys: &[&str] = match kind_str {
        "group" => &[],
        "shape" => &["geometry", "fill", "stroke"],
        "image" => &["source", "size", "fit"],
        "sprite" => &["source", "size", "fit", "sheet", "playback"],
        "video" => &["source", "size", "fit", "playback"],
        "text" => &["content", "style", "box", "path", "runs"],
        "hud" => &["slot"],
        "note" => &[
            "type",
            "at",
            "until",
            "scroll",
            "multiplier",
            "offset",
            "skin",
            "playable",
            "hit",
            "feedback",
        ],
        "adjustment" => &["range"],
        other => {
            return Err(err_struct(
                &join_pointer(ptr, "kind"),
                format!("unknown node kind `{other}`"),
            ));
        }
    };

    let mut note_extra = BTreeMap::new();
    for (k, v) in obj.iter() {
        if !base_keys.contains(&k) && !extra_keys.contains(&k) {
            if kind_str == "note" {
                note_extra.insert(k.to_string(), v.to_serde_value());
            } else {
                return Err(err_struct(
                    &join_pointer(ptr, k),
                    format!("unknown field `{k}` on `{kind_str}` node"),
                )
                .with_id(id));
            }
        }
    }
    if kind_str == "note" && !note_extra.is_empty() {
        schema
            .validate_note_extra(&note_extra, ptr)
            .map_err(|d| d.with_id(&id))?;
    }

    if kind_str == "group" && obj.contains_key("effects") {
        return Err(err_struct(
            &join_pointer(ptr, "effects"),
            "`group` nodes cannot have `effects`",
        )
        .with_id(id));
    }

    let parent = obj
        .get("parent")
        .map(|v| parse_id(v, &join_pointer(ptr, "parent")))
        .transpose()?;
    let mut tags = Vec::new();
    if let Some(tv) = obj.get("tags") {
        let tp = join_pointer(ptr, "tags");
        for (i, item) in expect_array(tv, &tp)?.iter().enumerate() {
            tags.push(parse_id(item, &join_pointer_index(&tp, i))?);
        }
    }
    let transform = match obj.get("transform") {
        Some(t) => parse_transform(t, &join_pointer(ptr, "transform"))?,
        None => TransformSpec::default(),
    };
    let z_index = obj
        .get("zIndex")
        .map(|v| parse_p_number(v, &join_pointer(ptr, "zIndex")))
        .transpose()?;
    let visible = obj
        .get("visible")
        .map(|v| parse_p_bool(v, &join_pointer(ptr, "visible")))
        .transpose()?;
    let opacity = obj
        .get("opacity")
        .map(|v| parse_p_number(v, &join_pointer(ptr, "opacity")))
        .transpose()?;
    let tint = obj
        .get("tint")
        .map(|v| parse_p_color(v, &join_pointer(ptr, "tint")))
        .transpose()?;
    let mut masks = Vec::new();
    if let Some(mv) = obj.get("masks") {
        let mp = join_pointer(ptr, "masks");
        for (i, item) in expect_array(mv, &mp)?.iter().enumerate() {
            masks.push(parse_mask(item, &join_pointer_index(&mp, i))?);
        }
    }
    let mut effects = Vec::new();
    if let Some(ev) = obj.get("effects") {
        let ep = join_pointer(ptr, "effects");
        for (i, item) in expect_array(ev, &ep)?.iter().enumerate() {
            effects.push(parse_effect(item, &join_pointer_index(&ep, i))?);
        }
    }
    let start = obj
        .get("start")
        .map(|v| parse_time(v, &join_pointer(ptr, "start")))
        .transpose()?;
    let end = obj
        .get("end")
        .map(|v| parse_time(v, &join_pointer(ptr, "end")))
        .transpose()?;

    let kind = match kind_str {
        "group" => NodeKindSpec::Group,
        "shape" => {
            let geometry =
                parse_p_region(req(obj, "geometry", ptr)?, &join_pointer(ptr, "geometry"))?;
            let fill = obj
                .get("fill")
                .map(|v| parse_p_color(v, &join_pointer(ptr, "fill")))
                .transpose()?;
            let stroke = obj
                .get("stroke")
                .map(|sv| parse_stroke(sv, &join_pointer(ptr, "stroke")))
                .transpose()?;
            NodeKindSpec::Shape {
                geometry,
                fill,
                stroke,
            }
        }
        "image" => NodeKindSpec::Image {
            source: parse_id(req(obj, "source", ptr)?, &join_pointer(ptr, "source"))?,
            size: parse_p_vec2(req(obj, "size", ptr)?, &join_pointer(ptr, "size"))?,
            fit: parse_media_fit(obj, ptr)?,
        },
        "sprite" => NodeKindSpec::Sprite {
            source: parse_id(req(obj, "source", ptr)?, &join_pointer(ptr, "source"))?,
            size: parse_p_vec2(req(obj, "size", ptr)?, &join_pointer(ptr, "size"))?,
            fit: parse_media_fit(obj, ptr)?,
            sheet: parse_sheet(req(obj, "sheet", ptr)?, &join_pointer(ptr, "sheet"))?,
            playback: match obj.get("playback") {
                Some(pv) => parse_playback(pv, &join_pointer(ptr, "playback"))?,
                None => PlaybackSpec::default(),
            },
        },
        "video" => NodeKindSpec::Video {
            source: parse_id(req(obj, "source", ptr)?, &join_pointer(ptr, "source"))?,
            size: parse_p_vec2(req(obj, "size", ptr)?, &join_pointer(ptr, "size"))?,
            fit: parse_media_fit(obj, ptr)?,
            playback: match obj.get("playback") {
                Some(pv) => parse_playback(pv, &join_pointer(ptr, "playback"))?,
                None => PlaybackSpec::default(),
            },
        },
        "text" => {
            if obj.contains_key("box") && obj.contains_key("path") {
                return Err(
                    err_struct(ptr, "`text` node cannot specify both `box` and `path`").with_id(id),
                );
            }
            let content = parse_p_text(req(obj, "content", ptr)?, &join_pointer(ptr, "content"))?;
            let style = match obj.get("style") {
                Some(sv) => parse_text_style(sv, &join_pointer(ptr, "style"))?,
                None => TextStyleSpec::default(),
            };
            let box_size = obj
                .get("box")
                .map(|v| parse_p_vec2(v, &join_pointer(ptr, "box")))
                .transpose()?;
            let path = obj
                .get("path")
                .map(|v| parse_path_layout(v, &join_pointer(ptr, "path")))
                .transpose()?;
            let mut runs = Vec::new();
            if let Some(rv) = obj.get("runs") {
                let rp = join_pointer(ptr, "runs");
                for (i, item) in expect_array(rv, &rp)?.iter().enumerate() {
                    let ip = join_pointer_index(&rp, i);
                    let iobj = expect_object(item, &ip)?;
                    check_allowed_keys(iobj, &ip, &["range", "style"])?;
                    let rng_p = join_pointer(&ip, "range");
                    let rarr = expect_array(req(iobj, "range", &ip)?, &rng_p)?;
                    if rarr.len() != 2 {
                        return Err(err_struct(&rng_p, "run range must be [lo, hi]"));
                    }
                    let lo = expect_safe_int(&rarr[0], &join_pointer_index(&rng_p, 0))?;
                    let hi = expect_safe_int(&rarr[1], &join_pointer_index(&rng_p, 1))?;
                    if lo < 0 || hi < lo {
                        return Err(err_struct(&rng_p, "run range must satisfy 0 <= lo <= hi"));
                    }
                    runs.push(TextRunSpec {
                        range: [lo as u32, hi as u32],
                        style: parse_text_style(
                            req(iobj, "style", &ip)?,
                            &join_pointer(&ip, "style"),
                        )?,
                    });
                }
            }
            NodeKindSpec::Text {
                content,
                style,
                box_size,
                path,
                runs,
            }
        }
        "hud" => {
            let slot_raw = expect_string(req(obj, "slot", ptr)?, &join_pointer(ptr, "slot"))?;
            if !schema.has_hud_slot(slot_raw) {
                return Err(err_struct(
                    &join_pointer(ptr, "slot"),
                    format!("unknown hud slot `{slot_raw}` for mode `{}`", schema.mode_id()),
                )
                .with_id(id));
            }
            NodeKindSpec::Hud {
                slot: slot_raw.to_string(),
            }
        }
        "note" => {
            let note_type_raw = expect_string(req(obj, "type", ptr)?, &join_pointer(ptr, "type"))?;
            let Some(note_doc) = schema.find_note_type(note_type_raw) else {
                return Err(err_struct(
                    &join_pointer(ptr, "type"),
                    format!(
                        "unknown note type `{note_type_raw}` for mode `{}`",
                        schema.mode_id()
                    ),
                )
                .with_id(id));
            };
            let at = parse_time(req(obj, "at", ptr)?, &join_pointer(ptr, "at"))?;
            let until = obj
                .get("until")
                .map(|v| parse_time(v, &join_pointer(ptr, "until")))
                .transpose()?;
            if note_doc.requires_until && until.is_none() {
                return Err(err_struct(
                    &join_pointer(ptr, "until"),
                    format!("note type `{note_type_raw}` requires `until`"),
                )
                .with_id(id));
            }
            if schema.mode_id() != "*" && !note_doc.requires_until && until.is_some() {
                return Err(err_struct(
                    &join_pointer(ptr, "until"),
                    format!("note type `{note_type_raw}` must not specify `until`"),
                )
                .with_id(id));
            }
            let scroll = obj
                .get("scroll")
                .map(|v| parse_id(v, &join_pointer(ptr, "scroll")))
                .transpose()?;
            let multiplier = obj
                .get("multiplier")
                .map(|v| parse_p_number(v, &join_pointer(ptr, "multiplier")))
                .transpose()?;
            let offset = obj
                .get("offset")
                .map(|v| parse_p_number(v, &join_pointer(ptr, "offset")))
                .transpose()?;
            let skin = obj
                .get("skin")
                .map(|v| parse_id(v, &join_pointer(ptr, "skin")))
                .transpose()?;
            let playable = match obj.get("playable") {
                Some(v) => expect_bool(v, &join_pointer(ptr, "playable"))?,
                None => true,
            };
            let hit = obj
                .get("hit")
                .map(|v| parse_hit(v, &join_pointer(ptr, "hit"), schema))
                .transpose()?;
            let feedback = match obj.get("feedback") {
                Some(v) => parse_feedback(v, &join_pointer(ptr, "feedback"))?,
                None => FeedbackSpec::default(),
            };
            NodeKindSpec::Note {
                note_type: note_type_raw.to_string(),
                at,
                until,
                scroll,
                multiplier,
                offset,
                skin,
                playable,
                hit,
                feedback,
                extra: note_extra,
            }
        }
        "adjustment" => {
            if effects.is_empty() {
                return Err(err_struct(
                    &join_pointer(ptr, "effects"),
                    "`adjustment` node requires at least one effect",
                )
                .with_id(id));
            }
            let range = match obj.get("range") {
                Some(rv) => {
                    let rp = join_pointer(ptr, "range");
                    let rarr = expect_array(rv, &rp)?;
                    if rarr.len() != 2 {
                        return Err(err_struct(&rp, "adjustment.range must be [lo, hi]"));
                    }
                    let lo = expect_number(&rarr[0], &join_pointer_index(&rp, 0))?;
                    let hi = expect_number(&rarr[1], &join_pointer_index(&rp, 1))?;
                    if lo >= hi {
                        return Err(err_struct(&rp, "adjustment.range requires lo < hi"));
                    }
                    Some([lo, hi])
                }
                None => None,
            };
            NodeKindSpec::Adjustment { range }
        }
        _ => unreachable!(),
    };

    Ok(NodeSpec {
        id,
        parent,
        tags,
        transform,
        z_index,
        visible,
        opacity,
        tint,
        masks,
        effects,
        start,
        end,
        kind,
    })
}

pub(crate) fn parse_animator(val: &JsonValue, ptr: &str) -> Result<AnimatorSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(
        obj,
        ptr,
        &["id", "target", "groupBy", "sample", "selectors", "ops"],
    )?;
    let id = parse_id(req(obj, "id", ptr)?, &join_pointer(ptr, "id"))?;
    let tp = join_pointer(ptr, "target");
    let tobj = expect_object(req(obj, "target", ptr)?, &tp)?;
    check_allowed_keys(tobj, &tp, &["ids", "kind", "tag", "beats"])?;
    let ids = match tobj.get("ids") {
        Some(v) => {
            let ip = join_pointer(&tp, "ids");
            let arr = expect_array(v, &ip)?;
            if arr.is_empty() {
                return Err(err_struct(&ip, "target.ids cannot be empty"));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                out.push(parse_id(item, &join_pointer_index(&ip, i))?);
            }
            Some(out)
        }
        None => None,
    };
    let kind = match tobj.get("kind") {
        Some(v) => Some(match expect_string(v, &join_pointer(&tp, "kind"))? {
            "group" => NodeKindTag::Group,
            "shape" => NodeKindTag::Shape,
            "image" => NodeKindTag::Image,
            "sprite" => NodeKindTag::Sprite,
            "video" => NodeKindTag::Video,
            "text" => NodeKindTag::Text,
            "hud" => NodeKindTag::Hud,
            "note" => NodeKindTag::Note,
            "adjustment" => NodeKindTag::Adjustment,
            other => {
                return Err(err_struct(
                    &join_pointer(&tp, "kind"),
                    format!("unknown kind `{other}`"),
                ));
            }
        }),
        None => None,
    };
    let tag = tobj
        .get("tag")
        .map(|v| parse_id(v, &join_pointer(&tp, "tag")))
        .transpose()?;
    let beats = match tobj.get("beats") {
        Some(v) => {
            let bp = join_pointer(&tp, "beats");
            let arr = expect_array(v, &bp)?;
            if arr.len() != 2 {
                return Err(err_struct(&bp, "target.beats must be [start, end]"));
            }
            let a = parse_beat(&arr[0], &join_pointer_index(&bp, 0))?;
            let b = parse_beat(&arr[1], &join_pointer_index(&bp, 1))?;
            if b <= a {
                return Err(err_struct(&bp, "target.beats requires start < end"));
            }
            Some([a, b])
        }
        None => None,
    };
    let group_by = match obj.get("groupBy") {
        None => AnimatorGroupBy::None,
        Some(v) => match expect_string(v, &join_pointer(ptr, "groupBy"))? {
            "none" => AnimatorGroupBy::None,
            "hitBeat" => AnimatorGroupBy::HitBeat,
            other => {
                return Err(err_struct(
                    &join_pointer(ptr, "groupBy"),
                    format!("invalid groupBy `{other}`"),
                ));
            }
        },
    };
    let sample = match expect_string(req(obj, "sample", ptr)?, &join_pointer(ptr, "sample"))? {
        "member" => AnimatorSample::Member,
        "pathPoint" => AnimatorSample::PathPoint,
        "cluster" => AnimatorSample::Cluster,
        other => {
            return Err(err_struct(
                &join_pointer(ptr, "sample"),
                format!("invalid sample `{other}`"),
            ));
        }
    };

    let mut selectors = Vec::new();
    if let Some(sv) = obj.get("selectors") {
        let sp = join_pointer(ptr, "selectors");
        for (i, item) in expect_array(sv, &sp)?.iter().enumerate() {
            let ip = join_pointer_index(&sp, i);
            let iobj = expect_object(item, &ip)?;
            check_allowed_keys(iobj, &ip, &["op", "weight"])?;
            let op = match expect_string(req(iobj, "op", &ip)?, &join_pointer(&ip, "op"))? {
                "replace" => SelectorOp::Replace,
                "multiply" => SelectorOp::Multiply,
                "max" => SelectorOp::Max,
                "subtract" => SelectorOp::Subtract,
                other => {
                    return Err(err_struct(
                        &join_pointer(&ip, "op"),
                        format!("invalid selector op `{other}`"),
                    ));
                }
            };
            let weight = parse_p_number(req(iobj, "weight", &ip)?, &join_pointer(&ip, "weight"))?;
            selectors.push(AnimatorSelectorSpec { op, weight });
        }
    }

    let op_ptr = join_pointer(ptr, "ops");
    let ops_arr = expect_array(req(obj, "ops", ptr)?, &op_ptr)?;
    if ops_arr.is_empty() {
        return Err(err_struct(&op_ptr, "animator.ops cannot be empty"));
    }
    let mut ops = Vec::with_capacity(ops_arr.len());
    for (i, item) in ops_arr.iter().enumerate() {
        let ip = join_pointer_index(&op_ptr, i);
        let iobj = expect_object(item, &ip)?;
        check_allowed_keys(iobj, &ip, &["channel", "op", "value"])?;
        let channel =
            expect_string(req(iobj, "channel", &ip)?, &join_pointer(&ip, "channel"))?.to_string();
        let op = parse_layer_op(req(iobj, "op", &ip)?, &join_pointer(&ip, "op"))?;
        let value = parse_variable(req(iobj, "value", &ip)?, &join_pointer(&ip, "value"))?;
        ops.push(AnimatorOpSpec { channel, op, value });
    }

    Ok(AnimatorSpec {
        id,
        target: AnimatorTargetSpec {
            ids,
            kind,
            tag,
            beats,
        },
        group_by,
        sample,
        selectors,
        ops,
    })
}

pub(crate) fn parse_event(val: &JsonValue, ptr: &str) -> Result<EventSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["id", "at", "name"])?;
    Ok(EventSpec {
        id: parse_id(req(obj, "id", ptr)?, &join_pointer(ptr, "id"))?,
        at: parse_time(req(obj, "at", ptr)?, &join_pointer(ptr, "at"))?,
        name: parse_id(req(obj, "name", ptr)?, &join_pointer(ptr, "name"))?,
    })
}

pub(crate) fn parse_rules(
    val: &JsonValue,
    ptr: &str,
    schema: &dyn PzcModeSchema,
) -> Result<RulesSpec, Diagnostic> {
    let obj = expect_object(val, ptr)?;
    check_allowed_keys(obj, ptr, &["gates", "state", "hooks", "score"])?;

    let mut gates = Vec::new();
    if let Some(gv) = obj.get("gates") {
        let gp = join_pointer(ptr, "gates");
        for (i, item) in expect_array(gv, &gp)?.iter().enumerate() {
            let ip = join_pointer_index(&gp, i);
            let iobj = expect_object(item, &ip)?;
            check_allowed_keys(
                iobj,
                &ip,
                &["id", "region", "start", "end", "enabled", "deny", "release"],
            )?;
            let id = parse_id(req(iobj, "id", &ip)?, &join_pointer(&ip, "id"))?;
            let region = parse_p_region(req(iobj, "region", &ip)?, &join_pointer(&ip, "region"))?;
            let start = parse_time(req(iobj, "start", &ip)?, &join_pointer(&ip, "start"))?;
            let end = parse_time(req(iobj, "end", &ip)?, &join_pointer(&ip, "end"))?;
            let enabled = iobj
                .get("enabled")
                .map(|v| parse_p_bool(v, &join_pointer(&ip, "enabled")))
                .transpose()?;
            let dp = join_pointer(&ip, "deny");
            let darr = expect_array(req(iobj, "deny", &ip)?, &dp)?;
            if darr.is_empty() {
                return Err(err_struct(&dp, "gate.deny must have at least one action"));
            }
            let mut deny = Vec::with_capacity(darr.len());
            for (j, dv) in darr.iter().enumerate() {
                let jp = join_pointer_index(&dp, j);
                let act_raw = expect_string(dv, &jp)?;
                if !schema.has_hit_action(act_raw) {
                    return Err(err_struct(
                        &jp,
                        format!(
                            "unknown hit action `{act_raw}` for mode `{}`",
                            schema.mode_id()
                        ),
                    ));
                }
                let act = act_raw.to_string();
                if deny.contains(&act) {
                    return Err(err_struct(&jp, "duplicate action in gate.deny"));
                }
                deny.push(act);
            }
            let release = match iobj.get("release") {
                None => GateRelease::OnExit,
                Some(rv) => match expect_string(rv, &join_pointer(&ip, "release"))? {
                    "onExit" => GateRelease::OnExit,
                    "onLift" => GateRelease::OnLift,
                    "onAbsent" => GateRelease::OnAbsent,
                    other => {
                        return Err(err_struct(
                            &join_pointer(&ip, "release"),
                            format!("unknown gate release `{other}`"),
                        ));
                    }
                },
            };
            gates.push(GateSpec {
                id,
                region,
                start,
                end,
                enabled,
                deny,
                release,
            });
        }
    }

    let state = match obj.get("state") {
        Some(sv) => parse_id_map(sv, &join_pointer(ptr, "state"), |v, p| match v {
            JsonValue::Int(_) => Ok(StateValue::Int(expect_safe_int(v, p)?)),
            JsonValue::Bool(b) => Ok(StateValue::Bool(*b)),
            _ => Err(err_struct(
                p,
                "rules.state value must be integer or boolean",
            )),
        })?,
        None => BTreeMap::new(),
    };

    let mut hooks = Vec::new();
    if let Some(hv) = obj.get("hooks") {
        let hp = join_pointer(ptr, "hooks");
        for (i, item) in expect_array(hv, &hp)?.iter().enumerate() {
            let ip = join_pointer_index(&hp, i);
            let iobj = expect_object(item, &ip)?;
            check_allowed_keys(
                iobj,
                &ip,
                &[
                    "id",
                    "on",
                    "note",
                    "threshold",
                    "when",
                    "once",
                    "priority",
                    "do",
                ],
            )?;
            let id = parse_id(req(iobj, "id", &ip)?, &join_pointer(&ip, "id"))?;
            let on = match expect_string(req(iobj, "on", &ip)?, &join_pointer(&ip, "on"))? {
                "judged" => HookTrigger::Judged,
                "scoreCrossedUp" => HookTrigger::ScoreCrossedUp,
                other => {
                    return Err(err_struct(
                        &join_pointer(&ip, "on"),
                        format!("unknown hook trigger `{other}`"),
                    ));
                }
            };
            let note = iobj
                .get("note")
                .map(|v| parse_id(v, &join_pointer(&ip, "note")))
                .transpose()?;
            let threshold = iobj
                .get("threshold")
                .map(|v| expect_safe_int(v, &join_pointer(&ip, "threshold")))
                .transpose()?;
            match on {
                HookTrigger::ScoreCrossedUp => {
                    if threshold.is_none() {
                        return Err(err_struct(
                            &join_pointer(&ip, "threshold"),
                            "`scoreCrossedUp` hook requires `threshold`",
                        ));
                    }
                    if note.is_some() {
                        return Err(err_struct(
                            &join_pointer(&ip, "note"),
                            "`scoreCrossedUp` hook cannot specify `note`",
                        ));
                    }
                }
                HookTrigger::Judged => {
                    if threshold.is_some() {
                        return Err(err_struct(
                            &join_pointer(&ip, "threshold"),
                            "`judged` hook cannot specify `threshold`",
                        ));
                    }
                }
            }
            let when = match iobj.get("when") {
                None => None,
                Some(JsonValue::Bool(b)) => Some(BoolOrExpr::Bool(*b)),
                Some(JsonValue::Object(o)) => Some(BoolOrExpr::Expr(parse_expr_obj(
                    o,
                    &join_pointer(&ip, "when"),
                )?)),
                Some(_) => {
                    return Err(err_struct(
                        &join_pointer(&ip, "when"),
                        "hook.when must be boolean or expr",
                    ));
                }
            };
            let once = match iobj.get("once") {
                None => HookOnce::Event,
                Some(v) => match expect_string(v, &join_pointer(&ip, "once"))? {
                    "event" => HookOnce::Event,
                    "run" => HookOnce::Run,
                    other => {
                        return Err(err_struct(
                            &join_pointer(&ip, "once"),
                            format!("invalid hook.once `{other}`"),
                        ));
                    }
                },
            };
            let priority = match iobj.get("priority") {
                None => 0,
                Some(v) => expect_safe_int(v, &join_pointer(&ip, "priority"))?,
            };
            let do_p = join_pointer(&ip, "do");
            let do_arr = expect_array(req(iobj, "do", &ip)?, &do_p)?;
            if do_arr.is_empty() {
                return Err(err_struct(&do_p, "hook.do must have at least one command"));
            }
            let mut commands = Vec::with_capacity(do_arr.len());
            for (j, cv) in do_arr.iter().enumerate() {
                let cp = join_pointer_index(&do_p, j);
                let cobj = expect_object(cv, &cp)?;
                let op = expect_string(req(cobj, "op", &cp)?, &join_pointer(&cp, "op"))?;
                if on == HookTrigger::ScoreCrossedUp && op != "emit" {
                    return Err(err_struct(
                        &join_pointer(&cp, "op"),
                        "`scoreCrossedUp` hook only allows `emit` commands",
                    ));
                }
                match op {
                    "set" | "add" => {
                        check_allowed_keys(cobj, &cp, &["op", "target", "value"])?;
                        let target =
                            parse_id(req(cobj, "target", &cp)?, &join_pointer(&cp, "target"))?;
                        let vp = join_pointer(&cp, "value");
                        let value = match req(cobj, "value", &cp)? {
                            JsonValue::Int(_) => {
                                CommandValue::Int(expect_safe_int(req(cobj, "value", &cp)?, &vp)?)
                            }
                            JsonValue::Bool(b) => {
                                if op == "add" {
                                    return Err(err_struct(
                                        &vp,
                                        "`add` command cannot take boolean",
                                    ));
                                }
                                CommandValue::Bool(*b)
                            }
                            JsonValue::Object(o) => CommandValue::Expr(parse_expr_obj(o, &vp)?),
                            _ => {
                                return Err(err_struct(
                                    &vp,
                                    "command value must be integer, boolean, or expr",
                                ));
                            }
                        };
                        if op == "set" {
                            commands.push(HookCommandSpec::Set { target, value });
                        } else {
                            commands.push(HookCommandSpec::Add { target, value });
                        }
                    }
                    "emit" => {
                        check_allowed_keys(cobj, &cp, &["op", "name"])?;
                        let name = parse_id(req(cobj, "name", &cp)?, &join_pointer(&cp, "name"))?;
                        commands.push(HookCommandSpec::Emit { name });
                    }
                    other => {
                        return Err(err_struct(
                            &join_pointer(&cp, "op"),
                            format!("unknown command op `{other}`"),
                        ));
                    }
                }
            }
            hooks.push(HookSpec {
                id,
                on,
                note,
                threshold,
                when,
                once,
                priority,
                commands,
            });
        }
    }

    let score = obj
        .get("score")
        .map(|v| parse_p_int(v, &join_pointer(ptr, "score")))
        .transpose()?;

    Ok(RulesSpec {
        gates,
        state,
        hooks,
        score,
    })
}
