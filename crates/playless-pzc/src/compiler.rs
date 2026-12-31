//! Semantic validator, dependency graph & cycle checker, scroll pre-integrator,
//! and stateless/context-driven project evaluator (`CompiledProject`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use playless_core::{Beat, Continuity};

use crate::ast::{
    AnimatorGroupBy, AnimatorSample, AnimatorSpec, AssetKind, BoolOrExpr, CommandValue, Diagnostic,
    DiagnosticStage, EffectFallback, GateSpec, HookCommandSpec, HookSpec, HookTrigger,
    LinearColor, MaskSpec, MaskStage, MediaFit, NodeKindSpec, NodeKindTag, NodeSpec, PBool, PColor,
    PInt, PNumber, PRatio, PRatios, PRegion, PText, PVec2, PathOrient, PathOverflow,
    PlaybackSpec, PzcProject, RegionLiteral, ScrollSpec, ScrollUnit, ShapeKindSpec, ShapeSpec,
    Source, StageAspectSpec, StateValue, TextAlignSpec, TextDirection, TextOrientation,
    TextOverflow, TextStyleSpec, TextWrap, TrackOver, TransformSpec, TypedProperty, ValueType,
    Vec2LayerValue, Vec2Source, WritingMode,
};
use crate::mode_schema::{PermissiveModeSchema, PzcModeSchema};
use crate::channel::{
    CompiledColor, CompiledNumber, CompiledScroll, CompiledSource, CompiledVec2, TrackSampleCtx,
    blend_color, blend_scalar, blend_vec2, collect_track_knots_for_scroll, eval_continuous_track,
    eval_continuous_track_sided, eval_discrete_track, eval_num_source,
};
use crate::expr::{
    ExprAst, ExprDeps, ExprEnv, ExprValue, JudgeGrade, ResolvedPath, eval_expr, eval_expr_bool,
    parse_expr,
};
use crate::geometry::{
    EvalPath, EvalRegion, EvalShape, EvalShapeKind, Mat2D, StageLayout,
};
use crate::timing::{PhizoneTimeline, TimeSpec};

/// Signal snapshot passed into visual expression evaluation.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SignalSnapshot {
    pub count: i64,
    pub last_time_sec: Option<f64>,
}

/// Rule state snapshot passed into evaluation (committed state for rendering/rules,
/// or working state inside hooks).
#[derive(Clone, Debug, Default)]
pub struct RuleEvalSnapshot {
    pub state: BTreeMap<String, StateValue>,
    pub base_score: i64,
    pub chart_score: i64,
    pub event_grade: Option<JudgeGrade>,
    pub signals: BTreeMap<String, SignalSnapshot>,
    pub combo_tint: LinearColor,
    /// Optional additional read-only `mode.<name>` values exposed by non-default modes.
    pub mode_vars: BTreeMap<String, ExprValue>,
    /// When true, accessing visual-only signals/mode vars is rejected at runtime as well.
    pub rule_mode: bool,
}

impl RuleEvalSnapshot {
    pub fn initial_for(project: &PzcProject) -> Self {
        Self {
            state: project.rules.state.clone(),
            base_score: 0,
            chart_score: 0,
            event_grade: None,
            signals: BTreeMap::new(),
            combo_tint: LinearColor::WHITE,
            mode_vars: BTreeMap::new(),
            rule_mode: false,
        }
    }
}

/// Compiled static event from root `events[]`, sorted by `(time_ns, is_abs, beat, decl_index)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledStaticEvent {
    pub id: String,
    pub name: String,
    pub time_ns: i64,
    pub beat: Option<Beat>,
    pub is_absolute: bool,
    pub decl_index: usize,
}

#[derive(Clone, Debug)]
pub struct CompiledTransform {
    pub position: Option<CompiledVec2>,
    pub rotation: Option<CompiledNumber>,
    pub scale: Option<CompiledVec2>,
    pub anchor: Option<CompiledVec2>,
    pub skew_x: Option<CompiledNumber>,
}

impl CompiledTransform {
    pub fn resolve_paths(&mut self, var_index: &HashMap<String, usize>) {
        if let Some(p) = &mut self.position {
            p.resolve_paths(var_index);
        }
        if let Some(r) = &mut self.rotation {
            r.resolve_paths(var_index);
        }
        if let Some(s) = &mut self.scale {
            s.resolve_paths(var_index);
        }
        if let Some(a) = &mut self.anchor {
            a.resolve_paths(var_index);
        }
        if let Some(k) = &mut self.skew_x {
            k.resolve_paths(var_index);
        }
    }

    pub fn is_const_identity(&self) -> bool {
        self.position.is_none()
            && self.rotation.is_none()
            && self.scale.is_none()
            && self.anchor.is_none()
            && self.skew_x.is_none()
    }

    pub fn compile(t: &TransformSpec, ptr: &str) -> Result<Self, Diagnostic> {
        let map_err = |field: &str, e: String| {
            Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/{field}"), e)
        };
        Ok(Self {
            position: t
                .position
                .as_ref()
                .map(|p| CompiledVec2::compile(p).map_err(|e| map_err("position", e)))
                .transpose()?,
            rotation: t
                .rotation
                .as_ref()
                .map(|p| CompiledNumber::compile(p).map_err(|e| map_err("rotation", e)))
                .transpose()?,
            scale: t
                .scale
                .as_ref()
                .map(|p| CompiledVec2::compile(p).map_err(|e| map_err("scale", e)))
                .transpose()?,
            anchor: t
                .anchor
                .as_ref()
                .map(|p| CompiledVec2::compile(p).map_err(|e| map_err("anchor", e)))
                .transpose()?,
            skew_x: t
                .skew_x
                .as_ref()
                .map(|p| CompiledNumber::compile(p).map_err(|e| map_err("skewX", e)))
                .transpose()?,
        })
    }

    pub fn eval(
        &self,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<EvaluatedTransform, String> {
        let (position, scale) = self.eval_pos_scale(tctx, env)?;
        self.eval_rest_with_pos_scale(position, scale, tctx, env)
    }

    #[inline]
    pub fn eval_pos_scale(
        &self,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<([f64; 2], [f64; 2]), String> {
        let position = match &self.position {
            Some(p) => p.eval(tctx, env)?,
            None => [0.0, 0.0],
        };
        let scale = match &self.scale {
            Some(s) => s.eval(tctx, env)?,
            None => [1.0, 1.0],
        };
        Ok((position, scale))
    }

    #[inline]
    pub fn eval_rest_with_pos_scale(
        &self,
        position: [f64; 2],
        scale: [f64; 2],
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<EvaluatedTransform, String> {
        let rotation = match &self.rotation {
            Some(r) => r.eval(tctx, env)?,
            None => 0.0,
        };
        let anchor = match &self.anchor {
            Some(a) => a.eval(tctx, env)?,
            None => [0.0, 0.0],
        };
        let skew_x = match &self.skew_x {
            Some(k) => k.eval(tctx, env)?,
            None => 0.0,
        };
        let local = if rotation == 0.0 && skew_x == 0.0 && anchor == [0.0, 0.0] {
            Mat2D {
                a: scale[0],
                d: scale[1],
                tx: position[0],
                ty: position[1],
                ..Mat2D::IDENTITY
            }
        } else {
            Mat2D::from_transform(position, rotation, scale, anchor, skew_x)?
        };
        Ok(EvaluatedTransform {
            position,
            rotation,
            scale,
            anchor,
            skew_x,
            local,
        })
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EvaluatedTransform {
    pub position: [f64; 2],
    pub rotation: f64,
    pub scale: [f64; 2],
    pub anchor: [f64; 2],
    pub skew_x: f64,
    pub local: Mat2D,
}

impl Default for EvaluatedTransform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
            anchor: [0.0, 0.0],
            skew_x: 0.0,
            local: Mat2D::IDENTITY,
        }
    }
}

#[derive(Clone, Debug)]
pub enum CompiledStageAspect {
    DefaultRange,
    Continuous {
        min: CompiledSource<f64>,
        max: CompiledSource<f64>,
    },
    StrictList(CompiledRatios),
}

impl CompiledStageAspect {
    #[inline]
    pub fn uses_expr(&self) -> bool {
        match self {
            Self::DefaultRange => false,
            Self::Continuous { min, max } => {
                matches!(min, CompiledSource::Expr(_)) || matches!(max, CompiledSource::Expr(_))
            }
            Self::StrictList(r) => match r {
                CompiledRatios::Expr(_) => true,
                CompiledRatios::Track(_) => false,
                CompiledRatios::List(items) => {
                    items.iter().any(|s| matches!(s, CompiledSource::Expr(_)))
                }
            },
        }
    }
}

#[derive(Clone, Debug)]
pub enum CompiledRatios {
    List(Vec<CompiledSource<f64>>),
    Expr(ExprAst),
    Track(crate::ast::Track<Vec<f64>>),
}

#[derive(Clone, Debug)]
pub enum CompiledTypedProperty {
    Number(CompiledNumber),
    Vec2(CompiledVec2),
    Vec3([CompiledNumber; 3]),
    Vec4([CompiledNumber; 4]),
    Color(CompiledColor),
    Int(CompiledSource<i64>),
    Bool(CompiledSource<bool>),
    Text(CompiledSource<String>),
    Asset(CompiledSource<String>),
    Region(CompiledSource<RegionLiteral>),
    Ratio(CompiledSource<f64>),
    Ratios(CompiledRatios),
}

impl CompiledTypedProperty {
    pub fn resolve_paths(&mut self, var_index: &HashMap<String, usize>) {
        match self {
            Self::Number(n) => n.resolve_paths(var_index),
            Self::Vec2(v) => v.resolve_paths(var_index),
            Self::Vec3(arr) => {
                for n in arr {
                    n.resolve_paths(var_index);
                }
            }
            Self::Vec4(arr) => {
                for n in arr {
                    n.resolve_paths(var_index);
                }
            }
            Self::Color(c) => c.resolve_paths(var_index),
            Self::Int(s) => s.resolve_paths(var_index),
            Self::Bool(s) => s.resolve_paths(var_index),
            Self::Text(s) => s.resolve_paths(var_index),
            Self::Asset(s) => s.resolve_paths(var_index),
            Self::Region(s) => s.resolve_paths(var_index),
            Self::Ratio(s) => s.resolve_paths(var_index),
            Self::Ratios(r) => match r {
                CompiledRatios::List(items) => {
                    for it in items {
                        it.resolve_paths(var_index);
                    }
                }
                CompiledRatios::Expr(ast) => ast.resolve_paths(var_index),
                CompiledRatios::Track(_) => {}
            },
        }
    }

    pub fn compile(prop: &TypedProperty, ptr: &str) -> Result<Self, Diagnostic> {
        let err = |e: String| Diagnostic::error(DiagnosticStage::Semantic, ptr, e);
        Ok(match prop {
            TypedProperty::Number(p) => Self::Number(CompiledNumber::compile(p).map_err(err)?),
            TypedProperty::Vec2(p) => Self::Vec2(CompiledVec2::compile(p).map_err(err)?),
            TypedProperty::Vec3(arr) => Self::Vec3([
                CompiledNumber::compile(&arr[0]).map_err(err)?,
                CompiledNumber::compile(&arr[1]).map_err(err)?,
                CompiledNumber::compile(&arr[2]).map_err(err)?,
            ]),
            TypedProperty::Vec4(arr) => Self::Vec4([
                CompiledNumber::compile(&arr[0]).map_err(err)?,
                CompiledNumber::compile(&arr[1]).map_err(err)?,
                CompiledNumber::compile(&arr[2]).map_err(err)?,
                CompiledNumber::compile(&arr[3]).map_err(err)?,
            ]),
            TypedProperty::Color(p) => Self::Color(CompiledColor::compile(p).map_err(err)?),
            TypedProperty::Int(p) => Self::Int(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Bool(p) => Self::Bool(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Text(p) => Self::Text(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Asset(p) => Self::Asset(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Region(p) => Self::Region(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Ratio(p) => Self::Ratio(CompiledSource::compile(p).map_err(err)?),
            TypedProperty::Ratios(p) => Self::Ratios(compile_ratios(p, ptr)?),
        })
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
            Self::Text(_) => ValueType::Text,
            Self::Asset(_) => ValueType::Asset,
            Self::Region(_) => ValueType::Region,
            Self::Ratio(_) => ValueType::Ratio,
            Self::Ratios(_) => ValueType::Ratios,
        }
    }
}

fn compile_ratios(p: &PRatios, ptr: &str) -> Result<CompiledRatios, Diagnostic> {
    let err = |e: String| Diagnostic::error(DiagnosticStage::Semantic, ptr, e);
    match p {
        PRatios::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(CompiledSource::compile(item).map_err(err)?);
            }
            Ok(CompiledRatios::List(out))
        }
        PRatios::Expr(s) => Ok(CompiledRatios::Expr(parse_expr(s).map_err(err)?)),
        PRatios::Track(t) => Ok(CompiledRatios::Track(t.clone())),
    }
}

#[derive(Clone, Debug)]
pub struct CompiledNoteInfo {
    pub node_idx: usize,
    pub id: String,
    pub note_type: String,
    pub at_ns: i64,
    pub at_beat_f64: f64,
    pub at_beat_exact: Option<Beat>,
    pub until_ns: Option<i64>,
    pub until_beat_f64: Option<f64>,
    pub scroll_id: Option<String>,
    /// Pre-resolved dense index into [`CompiledProject::scrolls_vec`], or `None` for default scroll.
    pub scroll_idx: Option<usize>,
    pub at_scroll_pos: f64,
    pub until_scroll_pos: Option<f64>,
    pub playable: bool,
    pub multiplier: Option<CompiledNumber>,
    pub offset: Option<CompiledNumber>,
    pub hit_transform: Option<CompiledTransform>,
    pub hit_at: crate::ast::HitSampleAt,
    pub hit_region: Option<CompiledSource<RegionLiteral>>,
    pub hit_phases: BTreeMap<String, CompiledSource<RegionLiteral>>,
    pub feedback_sound: Option<CompiledSource<String>>,
    pub feedback_gain: Option<CompiledNumber>,
    pub feedback_z_index: Option<CompiledNumber>,
    pub feedback_tint: Option<CompiledColor>,
}

impl CompiledNoteInfo {
    #[inline]
    pub fn hit_phase(&self, action: &str) -> Option<&CompiledSource<RegionLiteral>> {
        self.hit_phases.get(action)
    }
}

#[derive(Clone, Debug)]
pub struct CompiledPlayback {
    pub speed_integral: CompiledScroll,
    pub progress: Option<CompiledNumber>,
    pub loop_playback: Option<bool>,
    pub offset_ns: i64,
}

impl CompiledPlayback {
    /// Evaluates media normalized progress in `[0, 1]` using exact pre-integrated speed
    /// over `[start_ns, music_time_ns]`.
    pub fn eval_progress(
        &self,
        start_ns: i64,
        music_time_ns: i64,
        media_dur_sec: f64,
        default_loop: bool,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<f64, String> {
        let s_now = self.speed_integral.integral_at(music_time_ns as f64 * 1e-9);
        let s_start = self.speed_integral.integral_at(start_ns as f64 * 1e-9);
        let elapsed_media_sec = (s_now - s_start) + self.offset_ns as f64 * 1e-9;
        let raw = elapsed_media_sec / media_dur_sec.max(1e-6);
        let do_loop = self.loop_playback.unwrap_or(default_loop);
        let auto_p = if do_loop {
            raw.rem_euclid(1.0)
        } else {
            raw.clamp(0.0, 1.0)
        };
        if let Some(ref prog) = self.progress {
            struct AutoProgEnv<'a> {
                inner: &'a dyn ExprEnv,
                auto_p: f64,
            }
            impl ExprEnv for AutoProgEnv<'_> {
                fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String> {
                    if segs.len() == 1 && segs[0] == "autoProgress" {
                        return Ok(ExprValue::Number(self.auto_p));
                    }
                    self.inner.resolve_path(segs)
                }
                fn resolve_fast(
                    &self,
                    path: crate::expr::ResolvedPath,
                ) -> Result<ExprValue, String> {
                    if path == crate::expr::ResolvedPath::AutoProgress {
                        return Ok(ExprValue::Number(self.auto_p));
                    }
                    self.inner.resolve_fast(path)
                }
                fn resolve_path_shape(&self, shape_id: &str) -> Result<Arc<EvalPath>, String> {
                    self.inner.resolve_path_shape(shape_id)
                }
            }
            let wrapped = AutoProgEnv {
                inner: env,
                auto_p,
            };
            return Ok(prog.eval(tctx, &wrapped)?.clamp(0.0, 1.0));
        }
        Ok(auto_p)
    }

    /// Evaluates target source media timestamp in seconds for video decoders.
    pub fn eval_media_seconds(
        &self,
        start_ns: i64,
        music_time_ns: i64,
        media_dur_sec: f64,
        default_loop: bool,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<f64, String> {
        if self.progress.is_some() {
            let p = self.eval_progress(start_ns, music_time_ns, media_dur_sec, default_loop, tctx, env)?;
            return Ok(p * media_dur_sec.max(0.0));
        }
        let s_now = self.speed_integral.integral_at(music_time_ns as f64 * 1e-9);
        let s_start = self.speed_integral.integral_at(start_ns as f64 * 1e-9);
        let sec = (s_now - s_start) + self.offset_ns as f64 * 1e-9;
        let do_loop = self.loop_playback.unwrap_or(default_loop);
        if do_loop && media_dur_sec > 1e-6 {
            Ok(sec.rem_euclid(media_dur_sec))
        } else {
            Ok(sec.max(0.0))
        }
    }
}

#[derive(Clone, Debug)]
pub enum CompiledMask {
    Clip {
        region: CompiledSource<RegionLiteral>,
        invert: Option<CompiledSource<bool>>,
    },
    Mask {
        region: CompiledSource<RegionLiteral>,
        invert: Option<CompiledSource<bool>>,
        feather: Option<CompiledNumber>,
        opacity: Option<CompiledNumber>,
    },
    Alpha {
        source_idx: usize,
        invert: Option<CompiledSource<bool>>,
        stage: MaskStage,
    },
    Luma {
        source_idx: usize,
        invert: Option<CompiledSource<bool>>,
        stage: MaskStage,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledEffect {
    pub shader: String,
    pub start_ns: Option<i64>,
    pub end_ns: Option<i64>,
    pub enabled: Option<CompiledSource<bool>>,
    pub fallback: EffectFallback,
    pub params: BTreeMap<String, CompiledTypedProperty>,
}

#[derive(Clone, Debug)]
pub struct CompiledPathLayout {
    pub shape: String,
    pub start_offset: Option<CompiledNumber>,
    pub end_offset: Option<CompiledNumber>,
    pub baseline: Option<CompiledNumber>,
    pub reverse: Option<CompiledSource<bool>>,
    pub orient: PathOrient,
    pub overflow: PathOverflow,
}

#[derive(Clone, Debug)]
pub struct CompiledStroke {
    pub color: CompiledColor,
    pub width: CompiledNumber,
}

#[derive(Clone, Debug)]
pub struct CompiledTextStyle {
    pub font: Option<CompiledSource<Option<String>>>,
    pub fallback: Vec<String>,
    pub size: Option<CompiledNumber>,
    pub tracking: Option<CompiledNumber>,
    pub line_height: Option<CompiledNumber>,
    pub language: Option<String>,
    pub direction: Option<TextDirection>,
    pub writing_mode: Option<WritingMode>,
    pub orientation: Option<TextOrientation>,
    pub align: Option<TextAlignSpec>,
    pub anchor: Option<CompiledVec2>,
    pub wrap: Option<TextWrap>,
    pub overflow: Option<TextOverflow>,
    pub axes: BTreeMap<String, CompiledNumber>,
    pub features: BTreeMap<String, i64>,
    pub color: Option<CompiledColor>,
    pub stroke: Option<CompiledStroke>,
}

#[derive(Clone, Debug)]
pub struct CompiledTextRun {
    pub range: [usize; 2],
    pub style: CompiledTextStyle,
}

#[derive(Clone, Debug)]
pub enum CompiledNodeKind {
    Group,
    Shape {
        geometry: CompiledSource<RegionLiteral>,
        fill: Option<CompiledColor>,
        stroke_color: Option<CompiledColor>,
        stroke_width: Option<CompiledNumber>,
    },
    Image {
        source: String,
        size: CompiledVec2,
        fit: MediaFit,
    },
    Sprite {
        source: String,
        size: CompiledVec2,
        fit: MediaFit,
        playback: CompiledPlayback,
    },
    Video {
        source: String,
        size: CompiledVec2,
        fit: MediaFit,
        playback: CompiledPlayback,
    },
    Text {
        style: CompiledTextStyle,
        runs: Vec<CompiledTextRun>,
        box_size: Option<CompiledVec2>,
        path: Option<CompiledPathLayout>,
    },
    Hud {
        slot: String,
    },
    Note,
    Adjustment {
        range: Option<[f64; 2]>,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledNode {
    pub idx: usize,
    pub id: String,
    pub parent_idx: Option<usize>,
    pub transform: CompiledTransform,
    pub z_index: Option<CompiledNumber>,
    pub visible: Option<CompiledSource<bool>>,
    pub opacity: Option<CompiledNumber>,
    pub tint: Option<CompiledColor>,
    pub start_ns: Option<i64>,
    pub end_ns: Option<i64>,
    pub note: Option<CompiledNoteInfo>,
    pub text: Option<CompiledSource<String>>,
    pub kind: CompiledNodeKind,
    pub masks: Vec<CompiledMask>,
    pub effects: Vec<CompiledEffect>,
}

#[derive(Clone, Debug)]
pub struct CompiledGate {
    pub id: String,
    pub region: CompiledSource<RegionLiteral>,
    pub start_ns: i64,
    pub end_ns: i64,
    pub enabled: Option<CompiledSource<bool>>,
    pub deny: Vec<String>,
    pub release: crate::ast::GateRelease,
}

#[derive(Clone, Debug)]
pub enum CompiledCommandValue {
    Int(i64),
    Bool(bool),
    Expr(ExprAst),
}

#[derive(Clone, Debug)]
pub enum CompiledHookCommand {
    Set {
        target: String,
        value: CompiledCommandValue,
    },
    Add {
        target: String,
        value: CompiledCommandValue,
    },
    Emit {
        name: String,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledHook {
    pub id: String,
    pub decl_index: usize,
    pub on: HookTrigger,
    pub note: Option<String>,
    pub threshold: Option<i64>,
    pub when: Option<CompiledWhen>,
    pub once: crate::ast::HookOnce,
    pub priority: i64,
    pub commands: Vec<CompiledHookCommand>,
}

#[derive(Clone, Debug)]
pub enum CompiledWhen {
    Bool(bool),
    Expr(ExprAst),
}

#[derive(Clone, Debug)]
pub struct CompiledAnimatorSelector {
    pub op: crate::ast::SelectorOp,
    pub weight: CompiledNumber,
}

#[derive(Clone, Debug)]
pub struct CompiledAnimatorOp {
    pub channel: String,
    pub op: crate::ast::LayerOp,
    pub value: CompiledTypedProperty,
}

#[derive(Clone, Debug)]
pub struct CompiledAnimator {
    pub id: String,
    pub sample: AnimatorSample,
    pub group_by: AnimatorGroupBy,
    /// Ordered `(node_idx, group_index)` for every matched member.
    pub members: Vec<(usize, usize)>,
    pub selectors: Vec<CompiledAnimatorSelector>,
    pub ops: Vec<CompiledAnimatorOp>,
}

#[derive(Clone, Debug)]
pub enum CompiledShapeKind {
    Empty,
    Plane,
    Strip {
        axis: crate::ast::Axis,
        half_width: CompiledNumber,
        edge: crate::ast::EdgeKind,
    },
    HalfPlane {
        normal: CompiledVec2,
        offset: CompiledNumber,
        edge: crate::ast::EdgeKind,
    },
    Rect {
        size: CompiledVec2,
        edge: crate::ast::EdgeKind,
    },
    Circle {
        radius: CompiledNumber,
        edge: crate::ast::EdgeKind,
    },
    Polygon {
        points: Vec<CompiledVec2>,
        fill_rule: crate::ast::FillRule,
        edge: crate::ast::EdgeKind,
    },
    Path {
        start: CompiledVec2,
        segments: Vec<(Option<[CompiledVec2; 2]>, CompiledVec2)>,
        closed: bool,
        fill_rule: crate::ast::FillRule,
        edge: crate::ast::EdgeKind,
    },
    StrokePath {
        path: String,
        radius: CompiledNumber,
        edge: crate::ast::EdgeKind,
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

#[derive(Clone, Debug)]
pub struct CompiledShape {
    pub transform: CompiledTransform,
    pub kind: CompiledShapeKind,
    /// Pre-evaluated constant shape when neither transform nor geometry depends on time or vars.
    pub const_eval: Option<Arc<EvalShape>>,
}

/// Reusable per-frame evaluation scratch buffers eliminating per-frame heap churn.
#[derive(Clone, Debug, Default)]
pub struct SceneEvalScratch {
    pub stage: StageLayout,
    pub var_values: Vec<Option<ExprValue>>,
    pub var_gen: Vec<u64>,
    pub single_gen: u64,
    pub scroll_pos_now: Vec<f64>,
    pub default_scroll_now: f64,
    pub poses: Vec<EvaluatedNodePose>,
    pub pose_ready: Vec<bool>,
    pub base_snapshot: Vec<EvaluatedNodePose>,
    pub beat: f64,
    pub time_sec: f64,
    pub vp_aspect: f64,
}

#[derive(Clone, Debug)]
pub struct CompiledProject {
    pub project: PzcProject,
    pub timeline: PhizoneTimeline,
    pub stage_aspect: CompiledStageAspect,
    pub vars: BTreeMap<String, CompiledTypedProperty>,
    pub var_order: Vec<String>,
    pub var_index: HashMap<String, usize>,
    pub var_props_ordered: Vec<CompiledTypedProperty>,
    pub var_tainted_flags: Vec<bool>,
    pub var_needs_nodes: Vec<bool>,
    pub any_var_needs_nodes: bool,
    pub var_direct_deps: Vec<Vec<usize>>,
    pub scrolls: BTreeMap<String, CompiledScroll>,
    pub scroll_index: HashMap<String, usize>,
    pub scrolls_vec: Vec<CompiledScroll>,
    pub default_scroll: CompiledScroll,
    pub compiled_shapes: HashMap<String, CompiledShape>,
    pub nodes: Vec<CompiledNode>,
    pub node_index: HashMap<String, usize>,
    pub topo_order: Vec<usize>,
    pub animators: Vec<CompiledAnimator>,
    pub has_member_animators: bool,
    pub has_path_point_animators: bool,
    pub node_has_cluster_animator: Vec<bool>,
    pub node_referenced_by_others: Vec<bool>,
    pub node_reads_other_nodes: Vec<bool>,
    pub node_transform_var_deps: Vec<Vec<usize>>,
    pub node_can_defer_note_eval: Vec<bool>,
    pub hud_node_indices: Vec<(String, usize)>,
    pub static_events: Vec<CompiledStaticEvent>,
    pub signal_names: BTreeSet<String>,
    pub gates: Vec<CompiledGate>,
    pub hooks: Vec<CompiledHook>,
    pub score_expr: Option<CompiledSource<i64>>,
    pub diagnostics: Vec<Diagnostic>,
    /// True if any node or var references `signal.*`.
    pub var_tainted_by_signal: HashSet<String>,
}

/// Per-node evaluated pose and attributes at a given timestamp.
#[derive(Clone, Debug)]
pub struct EvaluatedNodePose {
    pub idx: usize,
    pub transform: EvaluatedTransform,
    pub landing: Mat2D,
    pub world: Mat2D,
    pub world_pivot: [f64; 2],
    pub world_rotation: f64,
    pub look_offset: [f64; 2],
    pub look_rotation: f64,
    pub look_scale: [f64; 2],
    pub z_index: f64,
    pub visible: bool,
    pub opacity: f64,
    pub tint: LinearColor,
    /// For note nodes: remaining scroll distance `(S(tau) - S(t)) * mult + offset`.
    pub note_distance: f64,
    pub note_delta_beat: f64,
}

impl CompiledProject {
    /// Compiles a project using the mode-agnostic [`PermissiveModeSchema`].
    pub fn compile(project: PzcProject) -> Result<Self, Diagnostic> {
        Self::compile_with_schema(project, &PermissiveModeSchema)
    }

    /// Compiles and semantically validates a project strictly against a mode's [`PzcModeSchema`].
    pub fn compile_with_schema(
        project: PzcProject,
        schema: &dyn PzcModeSchema,
    ) -> Result<Self, Diagnostic> {
        if !schema.supports_mode(&project.mode) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                "/mode",
                format!(
                    "unsupported mode `{}` for schema `{}` (supported majors: {:?})",
                    project.mode,
                    schema.mode_id(),
                    schema.supported_majors()
                ),
            ));
        }
        for (i, cap) in project.requires.iter().enumerate() {
            if !schema.supports_capability(cap) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/requires/{i}"),
                    format!(
                        "mode `{}` does not support required capability `{cap}`",
                        project.mode
                    ),
                ));
            }
        }
        if let Some(cfg) = &project.mode_config {
            schema.validate_mode_config(cfg, "/modeConfig")?;
        }
        let mut diagnostics = Vec::new();
        let timeline = PhizoneTimeline::compile(&project.timing)
            .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message))?;

        // 1. Validate root asset references.
        match project.assets.get(&project.music) {
            Some(a) if a.kind == AssetKind::Audio => {}
            Some(_) => {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    "/music",
                    format!("music asset `{}` must have kind `audio`", project.music),
                ));
            }
            None => {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    "/music",
                    format!(
                        "music asset `{}` is not declared in `assets`",
                        project.music
                    ),
                ));
            }
        }
        if let Some(cover) = &project.meta.cover {
            match project.assets.get(cover) {
                Some(a) if a.kind == AssetKind::Image => {}
                Some(_) => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        "/meta/cover",
                        format!("cover asset `{cover}` must have kind `image`"),
                    ));
                }
                None => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        "/meta/cover",
                        format!("cover asset `{cover}` is not declared"),
                    ));
                }
            }
        }

        // 2. Index nodes, validate unique IDs, mode-registered slots/notes, parent links, and topological sort (cycle check).
        let mut node_index = HashMap::with_capacity(project.nodes.len());
        let mut used_hud_slots: HashSet<String> = HashSet::new();
        for (i, n) in project.nodes.iter().enumerate() {
            if node_index.insert(n.id.clone(), i).is_some() {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/nodes/{i}/id"),
                    format!("duplicate node id `{}`", n.id),
                )
                .with_id(&n.id));
            }
            if let NodeKindSpec::Hud { slot } = &n.kind {
                if !schema.has_hud_slot(slot) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/slot"),
                        format!("unknown HUD slot `{slot}` for mode `{}`", project.mode),
                    )
                    .with_id(&n.id));
                }
                if !used_hud_slots.insert(slot.clone()) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/slot"),
                        format!("HUD slot `{slot}` may be overridden at most once"),
                    )
                    .with_id(&n.id));
                }
            }
            if let NodeKindSpec::Note {
                note_type,
                until,
                hit,
                extra,
                ..
            } = &n.kind
            {
                let Some(note_doc) = schema.find_note_type(note_type) else {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/type"),
                        format!("unknown note type `{note_type}` for mode `{}`", project.mode),
                    )
                    .with_id(&n.id));
                };
                if note_doc.requires_until && until.is_none() {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/until"),
                        format!("note type `{note_type}` requires `until`"),
                    )
                    .with_id(&n.id));
                }
                if schema.mode_id() != "*" && !note_doc.requires_until && until.is_some() {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/until"),
                        format!("note type `{note_type}` must not specify `until`"),
                    )
                    .with_id(&n.id));
                }
                if !extra.is_empty() {
                    schema
                        .validate_note_extra(extra, &format!("/nodes/{i}"))
                        .map_err(|d| d.with_id(&n.id))?;
                }
                if let Some(h) = hit {
                    for action in h.phases.phases.keys() {
                        if !schema.has_hit_action(action) {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("/nodes/{i}/hit/phases/{action}"),
                                format!(
                                    "unknown hit phase action `{action}` for mode `{}`",
                                    project.mode
                                ),
                            )
                            .with_id(&n.id));
                        }
                    }
                }
            }
        }
        for (gi, g) in project.rules.gates.iter().enumerate() {
            for (ai, action) in g.deny.iter().enumerate() {
                if !schema.has_hit_action(action) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/rules/gates/{gi}/deny/{ai}"),
                        format!("unknown hit action `{action}` for mode `{}`", project.mode),
                    )
                    .with_id(&g.id));
                }
            }
        }

        let mut parent_indices = Vec::with_capacity(project.nodes.len());
        for (i, n) in project.nodes.iter().enumerate() {
            let p_idx = match &n.parent {
                None => None,
                Some(pid) => {
                    let Some(&idx) = node_index.get(pid) else {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/parent"),
                            format!("unknown parent node `{pid}`"),
                        )
                        .with_id(&n.id));
                    };
                    Some(idx)
                }
            };
            parent_indices.push(p_idx);
        }

        // Topological sort of parent chain with cycle detection.
        let topo_order = topo_sort_parents(&project.nodes, &parent_indices)?;

        // 3. Validate shape DAG (references, cycles, strokePath targets).
        validate_shapes(&project.shapes)?;

        // 4. Validate mask DAG (references, drawable sources, cycles).
        validate_masks(&project.nodes, &node_index)?;
        for (idx, node) in project.nodes.iter().enumerate() {
            for (mi, mask) in node.masks.iter().enumerate() {
                let warning = match mask {
                    MaskSpec::Alpha { .. } | MaskSpec::Luma { .. } => {
                        Some("alpha/luma masks need an offscreen pass and are not rendered")
                    }
                    MaskSpec::Mask { .. } => Some("soft masks are not rendered"),
                    MaskSpec::Clip {
                        invert: Some(v), ..
                    } if !matches!(v, Source::Const(false)) => {
                        Some("inverted or animated-inversion clips are not rendered")
                    }
                    MaskSpec::Clip { .. }
                        if !matches!(
                            &node.kind,
                            NodeKindSpec::Note { .. }
                                | NodeKindSpec::Shape { .. }
                                | NodeKindSpec::Image { .. }
                                | NodeKindSpec::Video { .. }
                                | NodeKindSpec::Sprite { .. }
                        ) =>
                    {
                        Some("clip masks apply only to mesh and quad geometry")
                    }
                    MaskSpec::Clip { region, .. } => {
                        let mut visiting_vars = HashSet::new();
                        if region_source_is_straight_convex_clip(region, &project, &mut visiting_vars)
                        {
                            None
                        } else {
                            Some(
                                "only intersections of straight-sided strips, rectangles and half-planes are clipped; other geometry is skipped",
                            )
                        }
                    }
                };
                if let Some(message) = warning {
                    diagnostics.push(
                        Diagnostic::warning(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{idx}/masks/{mi}"),
                            message,
                        )
                        .with_id(node.id.clone()),
                    );
                }
            }
        }

        // 5. Collect signal names from static events and hooks.
        let mut signal_names: BTreeSet<String> = BTreeSet::new();
        let mut static_events = Vec::with_capacity(project.events.len());
        let mut seen_event_ids = HashSet::new();
        for (i, ev) in project.events.iter().enumerate() {
            if !seen_event_ids.insert(ev.id.clone()) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/events/{i}/id"),
                    format!("duplicate event id `{}`", ev.id),
                ));
            }
            let ptr = format!("/events/{i}/at");
            let time_ns = timeline.resolve_time_spec(ev.at, &ptr).map_err(|e| {
                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message).with_id(&ev.id)
            })?;
            let (beat, is_absolute) = match ev.at {
                TimeSpec::Beat(b) => (Some(b), false),
                TimeSpec::AudioNs(_) | TimeSpec::SampleFrame(_) => (None, true),
            };
            signal_names.insert(ev.name.clone());
            static_events.push(CompiledStaticEvent {
                id: ev.id.clone(),
                name: ev.name.clone(),
                time_ns,
                beat,
                is_absolute,
                decl_index: i,
            });
        }
        static_events.sort_by(|a, b| {
            a.time_ns
                .cmp(&b.time_ns)
                .then_with(|| a.is_absolute.cmp(&b.is_absolute))
                .then_with(|| a.beat.cmp(&b.beat))
                .then_with(|| a.decl_index.cmp(&b.decl_index))
        });

        let mut seen_hook_ids = HashSet::new();
        for (i, hk) in project.rules.hooks.iter().enumerate() {
            if !seen_hook_ids.insert(hk.id.clone()) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/rules/hooks/{i}/id"),
                    format!("duplicate hook id `{}`", hk.id),
                ));
            }
            for cmd in &hk.commands {
                if let HookCommandSpec::Emit { name } = cmd {
                    signal_names.insert(name.clone());
                }
            }
        }

        // 6. Compile `vars`, build dependency graph & topological order, check cycles & signal taint.
        let mut compiled_vars = BTreeMap::new();
        let mut var_deps: BTreeMap<String, ExprDeps> = BTreeMap::new();
        for (vid, prop) in &project.vars {
            let ptr = format!("/vars/{vid}/value");
            let deps = collect_typed_prop_deps(prop, &ptr)?;
            validate_expr_refs(
                &deps,
                &project,
                schema,
                &node_index,
                &signal_names,
                &ptr,
                false,
                false,
                false,
            )?;
            compiled_vars.insert(vid.clone(), CompiledTypedProperty::compile(prop, &ptr)?);
            var_deps.insert(vid.clone(), deps);
        }
        let var_order = topo_sort_vars(&var_deps)?;
        let mut var_tainted_by_signal: HashSet<String> = HashSet::new();
        for vid in &var_order {
            let d = &var_deps[vid];
            if !d.signals.is_empty()
                || d.uses_combo_tint
                || d.uses_auto_progress
                || d.vars.iter().any(|v| var_tainted_by_signal.contains(v))
            {
                var_tainted_by_signal.insert(vid.clone());
            }
        }

        // 7. Compile `stage` aspect and validate it doesn't read stage.width/height, signals, etc.
        let stage_aspect = match &project.stage.aspect {
            StageAspectSpec::DefaultRange => CompiledStageAspect::DefaultRange,
            StageAspectSpec::Continuous { min, max } => {
                let d_min = collect_source_deps_f64(min, "/stage/minAspect")?;
                let d_max = collect_source_deps_f64(max, "/stage/maxAspect")?;
                validate_stage_deps(&d_min, &var_tainted_by_signal, "/stage/minAspect")?;
                validate_stage_deps(&d_max, &var_tainted_by_signal, "/stage/maxAspect")?;
                validate_expr_refs(
                    &d_min,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    "/stage/minAspect",
                    false,
                    false,
                    false,
                )?;
                validate_expr_refs(
                    &d_max,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    "/stage/maxAspect",
                    false,
                    false,
                    false,
                )?;
                CompiledStageAspect::Continuous {
                    min: CompiledSource::compile(min).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, "/stage/minAspect", e)
                    })?,
                    max: CompiledSource::compile(max).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, "/stage/maxAspect", e)
                    })?,
                }
            }
            StageAspectSpec::StrictList(ratios) => {
                let d = collect_ratios_deps(ratios, "/stage/aspects")?;
                validate_stage_deps(&d, &var_tainted_by_signal, "/stage/aspects")?;
                validate_expr_refs(
                    &d,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    "/stage/aspects",
                    false,
                    false,
                    false,
                )?;
                CompiledStageAspect::StrictList(compile_ratios(ratios, "/stage/aspects")?)
            }
        };

        // 8. Compile `scrolls` (pre-integrated speed functions).
        let mut compiled_scrolls = BTreeMap::new();
        for (sid, sspec) in &project.scrolls {
            let ptr = format!("/scrolls/{sid}/speed");
            let deps = collect_p_number_deps(&sspec.speed, &ptr)?;
            if !deps.signals.is_empty()
                || deps.uses_target_vars
                || deps.uses_combo_tint
                || deps.uses_auto_progress
                || deps.vars.iter().any(|v| var_tainted_by_signal.contains(v))
            {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    &ptr,
                    "scroll speed cannot depend on signals, target variables, or visual-only properties",
                )
                .with_id(sid));
            }
            validate_expr_refs(
                &deps,
                &project,
                schema,
                &node_index,
                &signal_names,
                &ptr,
                false,
                false,
                false,
            )?;
            let compiled_speed = CompiledNumber::compile(&sspec.speed)
                .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &ptr, e).with_id(sid))?;
            let scroll = preintegrate_scroll(
                sspec,
                &compiled_speed,
                &timeline,
                &compiled_vars,
                &var_order,
                &project,
            )
            .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &ptr, e).with_id(sid))?;
            compiled_scrolls.insert(sid.clone(), scroll);
        }

        // 9. Compile nodes and validate per-node references, times, effects, and assets.
        let mut compiled_nodes = Vec::with_capacity(project.nodes.len());
        for (i, n) in project.nodes.iter().enumerate() {
            let ptr = format!("/nodes/{i}");
            let start_ns = n
                .start
                .map(|t| {
                    timeline
                        .resolve_time_spec(t, &format!("{ptr}/start"))
                        .map_err(|e| {
                            Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                                .with_id(&n.id)
                        })
                })
                .transpose()?;
            let end_ns = n
                .end
                .map(|t| {
                    timeline
                        .resolve_time_spec(t, &format!("{ptr}/end"))
                        .map_err(|e| {
                            Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                                .with_id(&n.id)
                        })
                })
                .transpose()?;
            if let (Some(s), Some(e)) = (start_ns, end_ns)
                && e <= s
            {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    &ptr,
                    "node `end` must be strictly after `start`",
                )
                .with_id(&n.id));
            }

            // Validate node-kind specific references.
            validate_node_kind_refs(n, i, &project,
                schema, &node_index, &signal_names, &timeline)?;

            // Validate effects on this node.
            for (ei, eff) in n.effects.iter().enumerate() {
                let eptr = format!("{ptr}/effects/{ei}");
                let es = eff
                    .start
                    .map(|t| {
                        timeline
                            .resolve_time_spec(t, &format!("{eptr}/start"))
                            .map_err(|e| {
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                            })
                    })
                    .transpose()?;
                let ee = eff
                    .end
                    .map(|t| {
                        timeline
                            .resolve_time_spec(t, &format!("{eptr}/end"))
                            .map_err(|e| {
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                            })
                    })
                    .transpose()?;
                if let (Some(s), Some(e)) = (es, ee)
                    && e <= s
                {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        &eptr,
                        "effect `end` must be strictly after `start`",
                    ));
                }
                let sid = &eff.shader;
                let Some(asset) = project.assets.get(sid) else {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{eptr}/shader"),
                        format!("unknown shader asset `{sid}`"),
                    ));
                };
                if asset.kind != AssetKind::Shader {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{eptr}/shader"),
                        format!("asset `{sid}` is not a shader"),
                    ));
                }
                for (pk, pv) in &eff.params {
                    let Some(decl) = asset.inputs.get(pk) else {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("{eptr}/params/{pk}"),
                            format!("unknown parameter `{pk}` for shader `{sid}`"),
                        ));
                    };
                    if decl.default.value_type() != pv.value_type() {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("{eptr}/params/{pk}"),
                            format!(
                                "parameter `{pk}` expects {:?}, got {:?}",
                                decl.default.value_type(),
                                pv.value_type()
                            ),
                        ));
                    }
                }
                if let Some(en) = &eff.enabled {
                    let d = collect_source_deps_bool(en, &format!("{eptr}/enabled"))?;
                    validate_expr_refs(
                        &d,
                        &project,
                schema,
                        &node_index,
                        &signal_names,
                        &format!("{eptr}/enabled"),
                        false,
                        false,
                        false,
                    )?;
                }
                for (pk, pv) in &eff.params {
                    let d = collect_typed_prop_deps(pv, &format!("{eptr}/params/{pk}"))?;
                    validate_expr_refs(
                        &d,
                        &project,
                schema,
                        &node_index,
                        &signal_names,
                        &format!("{eptr}/params/{pk}"),
                        false,
                        false,
                        false,
                    )?;
                }
            }

            let transform = CompiledTransform::compile(&n.transform, &format!("{ptr}/transform"))?;
            let z_index = n
                .z_index
                .as_ref()
                .map(|z| {
                    CompiledNumber::compile(z).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/zIndex"), e)
                    })
                })
                .transpose()?;
            let visible = n
                .visible
                .as_ref()
                .map(|v| {
                    CompiledSource::compile(v).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/visible"), e)
                    })
                })
                .transpose()?;
            let opacity = n
                .opacity
                .as_ref()
                .map(|o| {
                    CompiledNumber::compile(o).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/opacity"), e)
                    })
                })
                .transpose()?;
            let tint = n
                .tint
                .as_ref()
                .map(|c| {
                    CompiledColor::compile(c).map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/tint"), e)
                    })
                })
                .transpose()?;

            let note = if let NodeKindSpec::Note {
                note_type,
                at,
                until,
                scroll,
                multiplier,
                offset,
                playable,
                hit,
                feedback,
                ..
            } = &n.kind
            {
                let at_ns = timeline
                    .resolve_time_spec(*at, &format!("{ptr}/at"))
                    .map_err(|e| {
                        Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                            .with_id(&n.id)
                    })?;
                let (at_beat_exact, at_beat_f64) = match *at {
                    TimeSpec::Beat(b) => (Some(b), b.as_f64()),
                    _ => (None, timeline.beat_at_ns(at_ns)),
                };
                let (until_ns, until_beat_f64) = match *until {
                    Some(u) => {
                        let uns = timeline
                            .resolve_time_spec(u, &format!("{ptr}/until"))
                            .map_err(|e| {
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                                    .with_id(&n.id)
                            })?;
                        if uns <= at_ns {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{ptr}/until"),
                                "Hold `until` must be strictly later than `at`",
                            )
                            .with_id(&n.id));
                        }
                        let ub = match u {
                            TimeSpec::Beat(b) => b.as_f64(),
                            _ => timeline.beat_at_ns(uns),
                        };
                        (Some(uns), Some(ub))
                    }
                    None => (None, None),
                };
                if let Some(sid) = scroll
                    && !project.scrolls.contains_key(sid)
                {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/scroll"),
                        format!("unknown scroll track `{sid}`"),
                    )
                    .with_id(&n.id));
                }

                // Rule purity check for hit transforms/regions on playable notes.
                if *playable {
                    // Also check ancestor transforms are not signal-tainted.
                    let mut cur = parent_indices[i];
                    while let Some(pi) = cur {
                        let pn = &project.nodes[pi];
                        let tdeps = collect_transform_deps(
                            &pn.transform,
                            &format!("/nodes/{pi}/transform"),
                        )?;
                        if !tdeps.signals.is_empty()
                            || tdeps.vars.iter().any(|v| var_tainted_by_signal.contains(v))
                        {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("/nodes/{pi}/transform"),
                                format!(
                                    "ancestor `{}` of playable note `{}` cannot bind visual signals into transform",
                                    pn.id, n.id
                                ),
                            )
                            .with_id(&pn.id));
                        }
                        cur = parent_indices[pi];
                    }
                }

                let (hit_transform, hit_at, hit_region, hit_phases) = if let Some(h) = hit {
                    let ht =
                        CompiledTransform::compile(&h.transform, &format!("{ptr}/hit/transform"))?;
                    let hr = h
                        .region
                        .as_ref()
                        .map(|r| {
                            compile_region_checked(
                                r,
                                &format!("{ptr}/hit/region"),
                                &project,
                                schema,
                                &node_index,
                                &signal_names,
                                &var_tainted_by_signal,
                                *playable,
                            )
                        })
                        .transpose()?;
                    let mut compiled_phases = BTreeMap::new();
                    for (action, r) in &h.phases.phases {
                        let cp = compile_region_checked(
                            r,
                            &format!("{ptr}/hit/phases/{action}"),
                            &project,
                                schema,
                            &node_index,
                            &signal_names,
                            &var_tainted_by_signal,
                            *playable,
                        )?;
                        compiled_phases.insert(action.clone(), cp);
                    }
                    (Some(ht), h.at, hr, compiled_phases)
                } else {
                    (
                        None,
                        crate::ast::HitSampleAt::InputTime,
                        None,
                        BTreeMap::new(),
                    )
                };

                let default_sc = CompiledScroll::default_phigros();
                let scroll_ref = scroll
                    .as_deref()
                    .and_then(|sid| compiled_scrolls.get(sid))
                    .unwrap_or(&default_sc);
                let at_scroll_pos =
                    scroll_ref.position_at(at_ns as f64 / 1_000_000_000.0, &timeline);
                let until_scroll_pos = until_ns
                    .map(|uns| scroll_ref.position_at(uns as f64 / 1_000_000_000.0, &timeline));
                Some(CompiledNoteInfo {
                    node_idx: i,
                    id: n.id.clone(),
                    note_type: note_type.clone(),
                    at_ns,
                    at_beat_f64,
                    at_beat_exact,
                    until_ns,
                    until_beat_f64,
                    scroll_id: scroll.clone(),
                    scroll_idx: None,
                    at_scroll_pos,
                    until_scroll_pos,
                    playable: *playable,
                    multiplier: multiplier
                        .as_ref()
                        .map(|m| {
                            CompiledNumber::compile(m).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/multiplier"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                    offset: offset
                        .as_ref()
                        .map(|o| {
                            CompiledNumber::compile(o).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/offset"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                    hit_transform,
                    hit_at,
                    hit_region,
                    hit_phases,
                    feedback_sound: feedback
                        .sound
                        .as_ref()
                        .map(|s| {
                            CompiledSource::compile(s).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/feedback/sound"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                    feedback_gain: feedback
                        .gain
                        .as_ref()
                        .map(|g| {
                            CompiledNumber::compile(g).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/feedback/gain"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                    feedback_z_index: feedback
                        .z_index
                        .as_ref()
                        .map(|z| {
                            CompiledNumber::compile(z).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/feedback/zIndex"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                    feedback_tint: feedback
                        .tint
                        .as_ref()
                        .map(|c| {
                            CompiledColor::compile(c).map_err(|e| {
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/feedback/tint"),
                                    e,
                                )
                            })
                        })
                        .transpose()?,
                })
            } else {
                None
            };

            let compiled_kind = compile_node_kind(
                &n.kind,
                &ptr,
                &timeline,
                &compiled_vars,
                &var_order,
                &project,
            )?;
            let mut compiled_masks = Vec::with_capacity(n.masks.len());
            for (mi, mask) in n.masks.iter().enumerate() {
                let mptr = format!("{ptr}/masks/{mi}");
                compiled_masks.push(compile_mask(mask, &mptr, &node_index)?);
            }
            let mut compiled_effects = Vec::with_capacity(n.effects.len());
            for (ei, eff) in n.effects.iter().enumerate() {
                let eptr = format!("{ptr}/effects/{ei}");
                let es = eff
                    .start
                    .map(|t| {
                        timeline
                            .resolve_time_spec(t, &format!("{eptr}/start"))
                            .map_err(|e| {
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                            })
                    })
                    .transpose()?;
                let ee = eff
                    .end
                    .map(|t| {
                        timeline
                            .resolve_time_spec(t, &format!("{eptr}/end"))
                            .map_err(|e| {
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                            })
                    })
                    .transpose()?;
                let enabled = eff
                    .enabled
                    .as_ref()
                    .map(|en| {
                        CompiledSource::compile(en).map_err(|e| {
                            Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{eptr}/enabled"),
                                e,
                            )
                        })
                    })
                    .transpose()?;
                let mut params = BTreeMap::new();
                for (pk, pv) in &eff.params {
                    params.insert(
                        pk.clone(),
                        CompiledTypedProperty::compile(pv, &format!("{eptr}/params/{pk}"))?,
                    );
                }
                compiled_effects.push(CompiledEffect {
                    shader: eff.shader.clone(),
                    start_ns: es,
                    end_ns: ee,
                    enabled,
                    fallback: eff.fallback,
                    params,
                });
            }

            compiled_nodes.push(CompiledNode {
                idx: i,
                id: n.id.clone(),
                parent_idx: parent_indices[i],
                transform,
                z_index,
                visible,
                opacity,
                tint,
                start_ns,
                end_ns,
                note,
                text: match &n.kind {
                    NodeKindSpec::Text { content, .. } => {
                        Some(CompiledSource::compile(content).map_err(|e| {
                            Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{ptr}/content"),
                                e,
                            )
                        })?)
                    }
                    _ => None,
                },
                kind: compiled_kind,
                masks: compiled_masks,
                effects: compiled_effects,
            });
        }

        // Check partially crossing adjustment ranges that can overlap in time.
        validate_adjustment_ranges(&project.nodes, &compiled_nodes)?;

        // 10. Compile animators and resolve target member sets at compile time.
        let mut compiled_animators = Vec::with_capacity(project.animators.len());
        let mut seen_anim_ids = HashSet::new();
        for (i, anim) in project.animators.iter().enumerate() {
            let ptr = format!("/animators/{i}");
            if !seen_anim_ids.insert(anim.id.clone()) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/id"),
                    format!("duplicate animator id `{}`", anim.id),
                ));
            }
            let members =
                resolve_animator_members(anim, &project.nodes, &compiled_nodes, &node_index, &ptr)?;
            let mut selectors = Vec::with_capacity(anim.selectors.len());
            for (si, sel) in anim.selectors.iter().enumerate() {
                let sp = format!("{ptr}/selectors/{si}/weight");
                let d = collect_p_number_deps(&sel.weight, &sp)?;
                validate_expr_refs(
                    &d,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    &sp,
                    false,
                    true,
                    false,
                )?;
                selectors.push(CompiledAnimatorSelector {
                    op: sel.op,
                    weight: CompiledNumber::compile(&sel.weight)
                        .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &sp, e))?,
                });
            }
            let mut ops = Vec::with_capacity(anim.ops.len());
            for (oi, op) in anim.ops.iter().enumerate() {
                let op_p = format!("{ptr}/ops/{oi}/value");
                let d = collect_typed_prop_deps(&op.value, &op_p)?;
                validate_expr_refs(
                    &d,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    &op_p,
                    false,
                    true,
                    false,
                )?;
                ops.push(CompiledAnimatorOp {
                    channel: op.channel.clone(),
                    op: op.op,
                    value: CompiledTypedProperty::compile(&op.value, &op_p)?,
                });
            }
            compiled_animators.push(CompiledAnimator {
                id: anim.id.clone(),
                sample: anim.sample,
                group_by: anim.group_by,
                members,
                selectors,
                ops,
            });
        }

        // 11. Compile rules (gates, hooks, score).
        let mut compiled_gates = Vec::with_capacity(project.rules.gates.len());
        let mut seen_gate_ids = HashSet::new();
        for (i, g) in project.rules.gates.iter().enumerate() {
            let ptr = format!("/rules/gates/{i}");
            if !seen_gate_ids.insert(g.id.clone()) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/id"),
                    format!("duplicate gate id `{}`", g.id),
                ));
            }
            let start_ns = timeline
                .resolve_time_spec(g.start, &format!("{ptr}/start"))
                .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message))?;
            let end_ns = timeline
                .resolve_time_spec(g.end, &format!("{ptr}/end"))
                .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message))?;
            if end_ns <= start_ns {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    &ptr,
                    "gate `end` must be strictly after `start`",
                ));
            }
            let region = compile_region_checked(
                &g.region,
                &format!("{ptr}/region"),
                &project,
                                schema,
                &node_index,
                &signal_names,
                &var_tainted_by_signal,
                true,
            )?;
            let enabled = g
                .enabled
                .as_ref()
                .map(|en| {
                    let ep = format!("{ptr}/enabled");
                    let d = collect_source_deps_bool(en, &ep)?;
                    if !d.signals.is_empty()
                        || d.vars.iter().any(|v| var_tainted_by_signal.contains(v))
                    {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            &ep,
                            "gate.enabled cannot depend on visual signals",
                        ));
                    }
                    validate_expr_refs(
                        &d,
                        &project,
                schema,
                        &node_index,
                        &signal_names,
                        &ep,
                        false,
                        false,
                        false,
                    )?;
                    CompiledSource::compile(en)
                        .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &ep, e))
                })
                .transpose()?;
            compiled_gates.push(CompiledGate {
                id: g.id.clone(),
                region,
                start_ns,
                end_ns,
                enabled,
                deny: g.deny.clone(),
                release: g.release,
            });
        }

        let mut compiled_hooks = Vec::with_capacity(project.rules.hooks.len());
        for (i, hk) in project.rules.hooks.iter().enumerate() {
            let ptr = format!("/rules/hooks/{i}");
            if let Some(nid) = &hk.note {
                let Some(&idx) = node_index.get(nid) else {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/note"),
                        format!("hook references unknown note `{nid}`"),
                    ));
                };
                match &project.nodes[idx].kind {
                    NodeKindSpec::Note { playable: true, .. } => {}
                    _ => {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("{ptr}/note"),
                            format!("hook target `{nid}` must be a playable note"),
                        ));
                    }
                }
            }
            let allow_event_grade = hk.on == HookTrigger::Judged;
            let when = match &hk.when {
                None => None,
                Some(BoolOrExpr::Bool(b)) => Some(CompiledWhen::Bool(*b)),
                Some(BoolOrExpr::Expr(s)) => {
                    let wp = format!("{ptr}/when");
                    let ast = parse_expr(s)
                        .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &wp, e))?;
                    let d = ExprDeps::collect(&ast)
                        .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &wp, e))?;
                    if !d.signals.is_empty()
                        || d.vars.iter().any(|v| var_tainted_by_signal.contains(v))
                    {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            &wp,
                            "hook.when cannot read visual signals",
                        ));
                    }
                    validate_expr_refs(
                        &d,
                        &project,
                schema,
                        &node_index,
                        &signal_names,
                        &wp,
                        allow_event_grade,
                        false,
                        false,
                    )?;
                    Some(CompiledWhen::Expr(ast))
                }
            };
            let mut commands = Vec::with_capacity(hk.commands.len());
            for (ci, cmd) in hk.commands.iter().enumerate() {
                let cp = format!("{ptr}/do/{ci}");
                match cmd {
                    HookCommandSpec::Set { target, value } => {
                        let Some(st) = project.rules.state.get(target) else {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{cp}/target"),
                                format!("unknown rules.state `{target}`"),
                            ));
                        };
                        let cv = compile_command_val(
                            value,
                            matches!(st, StateValue::Int(_)),
                            &cp,
                            &project,
                            schema,
                            &node_index,
                            &signal_names,
                            &var_tainted_by_signal,
                            allow_event_grade,
                        )?;
                        commands.push(CompiledHookCommand::Set {
                            target: target.clone(),
                            value: cv,
                        });
                    }
                    HookCommandSpec::Add { target, value } => {
                        let Some(st) = project.rules.state.get(target) else {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{cp}/target"),
                                format!("unknown rules.state `{target}`"),
                            ));
                        };
                        if !matches!(st, StateValue::Int(_)) {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{cp}/target"),
                                format!("`add` requires integer state `{target}`"),
                            ));
                        }
                        let cv = compile_command_val(
                            value,
                            true,
                            &cp,
                            &project,
                            schema,
                            &node_index,
                            &signal_names,
                            &var_tainted_by_signal,
                            allow_event_grade,
                        )?;
                        commands.push(CompiledHookCommand::Add {
                            target: target.clone(),
                            value: cv,
                        });
                    }
                    HookCommandSpec::Emit { name } => {
                        commands.push(CompiledHookCommand::Emit { name: name.clone() });
                    }
                }
            }
            compiled_hooks.push(CompiledHook {
                id: hk.id.clone(),
                decl_index: i,
                on: hk.on,
                note: hk.note.clone(),
                threshold: hk.threshold,
                when,
                once: hk.once,
                priority: hk.priority,
                commands,
            });
        }

        let score_expr = match &project.rules.score {
            None => None,
            Some(sc) => {
                let ptr = "/rules/score";
                let d = collect_source_deps_int(sc, ptr)?;
                if d.uses_chart_score {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        ptr,
                        "`rules.score` cannot read `chartScore` recursively",
                    ));
                }
                if d.uses_event_grade {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        ptr,
                        "`rules.score` cannot read `event.grade`",
                    ));
                }
                if !d.signals.is_empty() || d.vars.iter().any(|v| var_tainted_by_signal.contains(v))
                {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        ptr,
                        "`rules.score` cannot read visual signals",
                    ));
                }
                validate_expr_refs(
                    &d,
                    &project,
                schema,
                    &node_index,
                    &signal_names,
                    ptr,
                    false,
                    false,
                    false,
                )?;
                Some(
                    CompiledSource::compile(sc)
                        .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, ptr, e))?,
                )
            }
        };

        let mut compiled = Self {
            project,
            timeline,
            stage_aspect,
            vars: compiled_vars,
            var_order,
            var_index: HashMap::new(),
            var_props_ordered: Vec::new(),
            var_tainted_flags: Vec::new(),
            var_needs_nodes: Vec::new(),
            any_var_needs_nodes: false,
            var_direct_deps: Vec::new(),
            scrolls: compiled_scrolls,
            scroll_index: HashMap::new(),
            scrolls_vec: Vec::new(),
            default_scroll: CompiledScroll::default_phigros(),
            compiled_shapes: HashMap::new(),
            nodes: compiled_nodes,
            node_index,
            topo_order,
            animators: compiled_animators,
            has_member_animators: false,
            has_path_point_animators: false,
            node_has_cluster_animator: Vec::new(),
            node_referenced_by_others: Vec::new(),
            node_reads_other_nodes: Vec::new(),
            node_transform_var_deps: Vec::new(),
            node_can_defer_note_eval: Vec::new(),
            hud_node_indices: Vec::new(),
            static_events,
            signal_names,
            gates: compiled_gates,
            hooks: compiled_hooks,
            score_expr,
            diagnostics,
            var_tainted_by_signal,
        };
        compiled.rebuild_eval_cache();
        Ok(compiled)
    }

    /// Rebuilds dense variable/scroll indices, pre-compiled shapes, resolved AST paths, and
    /// static fast-path dependency metadata.
    pub(crate) fn rebuild_eval_cache(&mut self) {
        self.var_index.clear();
        self.var_props_ordered.clear();
        self.var_tainted_flags.clear();
        self.var_needs_nodes.clear();
        self.var_direct_deps.clear();

        self.var_index.reserve(self.var_order.len());
        for (i, vid) in self.var_order.iter().enumerate() {
            self.var_index.insert(vid.clone(), i);
        }
        self.var_props_ordered.reserve(self.var_order.len());
        self.var_tainted_flags.reserve(self.var_order.len());
        self.var_needs_nodes.reserve(self.var_order.len());
        self.var_direct_deps.reserve(self.var_order.len());

        let mut referenced_nodes: Vec<bool> = vec![false; self.nodes.len()];
        for n in &self.nodes {
            if let Some(p) = n.parent_idx {
                referenced_nodes[p] = true;
            }
        }

        for vid in &self.var_order {
            let mut prop = self.vars[vid].clone();
            prop.resolve_paths(&self.var_index);
            self.vars.insert(vid.clone(), prop.clone());
            self.var_props_ordered.push(prop);
            self.var_tainted_flags
                .push(self.var_tainted_by_signal.contains(vid));
            let deps = self
                .project
                .vars
                .get(vid)
                .and_then(|spec| collect_typed_prop_deps(spec, "").ok())
                .unwrap_or_default();
            let mut needs_nodes = !deps.nodes.is_empty() || !deps.shapes.is_empty();
            if let Some(TypedProperty::Region(rsrc)) = self.project.vars.get(vid) {
                let mut check_space = |space: Option<&str>| {
                    if let Some(nid) = space
                        && nid != "stage"
                        && nid != "self"
                        && nid != "hit"
                        && let Some(&nidx) = self.node_index.get(nid)
                    {
                        referenced_nodes[nidx] = true;
                        needs_nodes = true;
                    }
                };
                match rsrc {
                    Source::Const(lit) => check_space(lit.space.as_deref()),
                    Source::Track(tr) => {
                        for k in &tr.keys {
                            check_space(k.value.space.as_deref());
                        }
                    }
                    Source::Expr(_) => {}
                }
            }
            for (nid, _) in &deps.nodes {
                if let Some(&idx) = self.node_index.get(nid) {
                    referenced_nodes[idx] = true;
                }
            }
            let mut vdeps: Vec<usize> = deps
                .vars
                .iter()
                .filter_map(|v| self.var_index.get(v).copied())
                .collect();
            vdeps.sort_unstable();
            vdeps.dedup();
            if vdeps.iter().any(|&dep| self.var_needs_nodes.get(dep).copied().unwrap_or(false)) {
                needs_nodes = true;
            }
            self.var_needs_nodes.push(needs_nodes);
            self.var_direct_deps.push(vdeps);
        }
        self.any_var_needs_nodes = self.var_needs_nodes.iter().any(|&b| b);

        // Dense scroll table.
        self.scroll_index.clear();
        self.scrolls_vec.clear();
        for (sid, sc) in &self.scrolls {
            let idx = self.scrolls_vec.len();
            self.scroll_index.insert(sid.clone(), idx);
            self.scrolls_vec.push(sc.clone());
        }

        // Pre-compile shapes & cache constant shapes.
        self.compiled_shapes.clear();
        for (sid, spec) in &self.project.shapes {
            if let Ok(mut cs) = compile_shape_spec(spec) {
                resolve_shape_paths(&mut cs, &self.var_index);
                self.compiled_shapes.insert(sid.clone(), cs);
            }
            let sdeps = collect_shape_spec_deps(spec);
            for (nid, _) in &sdeps.nodes {
                if let Some(&idx) = self.node_index.get(nid) {
                    referenced_nodes[idx] = true;
                }
            }
        }
        // Populate constant cached shapes in dependency order (simple fixpoint).
        let shape_ids: Vec<String> = self.compiled_shapes.keys().cloned().collect();
        for _ in 0..4 {
            let mut changed = false;
            for sid in &shape_ids {
                if self.compiled_shapes[sid].const_eval.is_some() {
                    continue;
                }
                if let Some(ev) = try_eval_const_shape(&self.compiled_shapes, sid) {
                    self.compiled_shapes.get_mut(sid).unwrap().const_eval = Some(ev);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Animator flags & membership.
        self.has_member_animators = self
            .animators
            .iter()
            .any(|a| a.sample == AnimatorSample::Member);
        self.has_path_point_animators = self
            .animators
            .iter()
            .any(|a| a.sample == AnimatorSample::PathPoint);
        let mut in_member_anim = vec![false; self.nodes.len()];
        self.node_has_cluster_animator = vec![false; self.nodes.len()];
        for anim in &mut self.animators {
            for sel in &mut anim.selectors {
                sel.weight.resolve_paths(&self.var_index);
            }
            for op in &mut anim.ops {
                op.value.resolve_paths(&self.var_index);
            }
            match anim.sample {
                AnimatorSample::Member => {
                    for &(ni, _) in &anim.members {
                        if ni < in_member_anim.len() {
                            in_member_anim[ni] = true;
                        }
                    }
                }
                AnimatorSample::Cluster => {
                    for &(ni, _) in &anim.members {
                        if ni < self.node_has_cluster_animator.len() {
                            self.node_has_cluster_animator[ni] = true;
                        }
                    }
                }
                AnimatorSample::PathPoint => {}
            }
        }

        // Collect all cross-node references from gates, hooks, animators, and nodes.
        for g in &self.project.rules.gates {
            if let Ok(d) = collect_source_deps_region(&g.region, "") {
                for (nid, _) in &d.nodes {
                    if let Some(&idx) = self.node_index.get(nid) {
                        referenced_nodes[idx] = true;
                    }
                }
            }
        }
        for hk in &self.project.rules.hooks {
            if let Some(nid) = &hk.note
                && let Some(&idx) = self.node_index.get(nid)
            {
                referenced_nodes[idx] = true;
            }
            if let Some(BoolOrExpr::Expr(s)) = &hk.when
                && let Ok(ast) = parse_expr(s)
                && let Ok(d) = ExprDeps::collect(&ast)
            {
                for (nid, _) in &d.nodes {
                    if let Some(&idx) = self.node_index.get(nid) {
                        referenced_nodes[idx] = true;
                    }
                }
            }
        }
        for anim_spec in &self.project.animators {
            for sel in &anim_spec.selectors {
                if let Ok(d) = collect_p_number_deps(&sel.weight, "") {
                    for (nid, _) in &d.nodes {
                        if let Some(&idx) = self.node_index.get(nid) {
                            referenced_nodes[idx] = true;
                        }
                    }
                }
            }
            for op in &anim_spec.ops {
                if let Ok(d) = collect_typed_prop_deps(&op.value, "") {
                    for (nid, _) in &d.nodes {
                        if let Some(&idx) = self.node_index.get(nid) {
                            referenced_nodes[idx] = true;
                        }
                    }
                }
            }
        }

        let n_nodes = self.nodes.len();
        self.node_reads_other_nodes = vec![false; n_nodes];
        self.node_transform_var_deps = vec![Vec::new(); n_nodes];
        self.hud_node_indices.clear();
        let mut visible_uses_self = vec![false; n_nodes];

        for i in 0..n_nodes {
            let spec = &self.project.nodes[i];
            if let NodeKindSpec::Hud { slot } = &spec.kind {
                self.hud_node_indices.push((slot.clone(), i));
            }
            // Mark nodes referenced by this node's masks/regions/expressions.
            for m in &spec.masks {
                match m {
                    MaskSpec::Clip { region, .. } | MaskSpec::Mask { region, .. } => {
                        if let Ok(d) = collect_source_deps_region(region, "") {
                            for (nid, _) in &d.nodes {
                                if let Some(&idx) = self.node_index.get(nid) {
                                    referenced_nodes[idx] = true;
                                }
                            }
                        }
                    }
                    MaskSpec::Alpha { source, .. } | MaskSpec::Luma { source, .. } => {
                        if let Some(&idx) = self.node_index.get(source) {
                            referenced_nodes[idx] = true;
                        }
                    }
                }
            }
            if let Some(Source::Expr(s)) = &spec.visible
                && let Ok(ast) = parse_expr(s)
                && let Ok(d) = ExprDeps::collect(&ast)
            {
                visible_uses_self[i] = !d.self_props.is_empty();
                for (nid, _) in &d.nodes {
                    if let Some(&idx) = self.node_index.get(nid) {
                        referenced_nodes[idx] = true;
                    }
                }
            }

            // Collect transform + note multiplier/offset + feedback deps for targeted single-node eval.
            let mut tdeps = collect_transform_deps(&spec.transform, "").unwrap_or_default();
            if let NodeKindSpec::Note {
                multiplier,
                offset,
                feedback,
                ..
            } = &spec.kind
            {
                if let Some(m) = multiplier
                    && let Ok(d) = collect_p_number_deps(m, "")
                {
                    tdeps.merge(&d);
                }
                if let Some(o) = offset
                    && let Ok(d) = collect_p_number_deps(o, "")
                {
                    tdeps.merge(&d);
                }
                if let Some(z) = &feedback.z_index
                    && let Ok(d) = collect_p_number_deps(z, "")
                {
                    tdeps.merge(&d);
                }
                if let Some(c) = &feedback.tint
                    && let Ok(d) = collect_p_color_deps(c, "")
                {
                    tdeps.merge(&d);
                }
            }
            for (nid, _) in &tdeps.nodes {
                if let Some(&idx) = self.node_index.get(nid) {
                    referenced_nodes[idx] = true;
                }
            }
            self.node_reads_other_nodes[i] = !tdeps.nodes.is_empty()
                || !tdeps.shapes.is_empty()
                || !tdeps.self_props.is_empty()
                || !tdeps.parent_props.is_empty();
            let mut vdeps: Vec<usize> = tdeps
                .vars
                .iter()
                .filter_map(|v| self.var_index.get(v).copied())
                .collect();
            vdeps.sort_unstable();
            vdeps.dedup();
            self.node_transform_var_deps[i] = vdeps;

            // Also scan remaining node props for node.<id> references.
            let mut other_deps = ExprDeps::default();
            if let Some(z) = &spec.z_index
                && let Ok(d) = collect_p_number_deps(z, "")
            {
                other_deps.merge(&d);
            }
            if let Some(o) = &spec.opacity
                && let Ok(d) = collect_p_number_deps(o, "")
            {
                other_deps.merge(&d);
            }
            if let Some(c) = &spec.tint
                && let Ok(d) = collect_p_color_deps(c, "")
            {
                other_deps.merge(&d);
            }
            if let NodeKindSpec::Shape { geometry, .. } = &spec.kind
                && let Ok(d) = collect_source_deps_region(geometry, "")
            {
                other_deps.merge(&d);
            }
            for (nid, _) in &other_deps.nodes {
                if let Some(&idx) = self.node_index.get(nid) {
                    referenced_nodes[idx] = true;
                }
            }
        }

        // Resolve AST paths & scroll_idx on every compiled node.
        let var_index = &self.var_index;
        let scroll_index = &self.scroll_index;
        for cn in &mut self.nodes {
            resolve_compiled_node_paths(cn, var_index, scroll_index);
        }

        self.node_referenced_by_others = referenced_nodes;
        self.node_can_defer_note_eval = (0..n_nodes)
            .map(|i| {
                let cn = &self.nodes[i];
                cn.note.is_some()
                    && !self.node_referenced_by_others[i]
                    && cn.masks.is_empty()
                    && cn.effects.is_empty()
                    && !in_member_anim[i]
                    && !visible_uses_self[i]
            })
            .collect();
    }

    pub(crate) fn resolve_fast_patched_node(&mut self, idx: usize) {
        let var_index = &self.var_index;
        let scroll_index = &self.scroll_index;
        resolve_compiled_node_paths(&mut self.nodes[idx], var_index, scroll_index);
        // Refresh single-node transform var deps for the patched node.
        let spec = &self.project.nodes[idx];
        let mut tdeps = collect_transform_deps(&spec.transform, "").unwrap_or_default();
        if let NodeKindSpec::Note {
            multiplier,
            offset,
            feedback,
            ..
        } = &spec.kind
        {
            if let Some(m) = multiplier
                && let Ok(d) = collect_p_number_deps(m, "")
            {
                tdeps.merge(&d);
            }
            if let Some(o) = offset
                && let Ok(d) = collect_p_number_deps(o, "")
            {
                tdeps.merge(&d);
            }
            if let Some(z) = &feedback.z_index
                && let Ok(d) = collect_p_number_deps(z, "")
            {
                tdeps.merge(&d);
            }
            if let Some(c) = &feedback.tint
                && let Ok(d) = collect_p_color_deps(c, "")
            {
                tdeps.merge(&d);
            }
        }
        self.node_reads_other_nodes[idx] = !tdeps.nodes.is_empty()
            || !tdeps.shapes.is_empty()
            || !tdeps.self_props.is_empty()
            || !tdeps.parent_props.is_empty();
        let mut vdeps: Vec<usize> = tdeps
            .vars
            .iter()
            .filter_map(|v| self.var_index.get(v).copied())
            .collect();
        vdeps.sort_unstable();
        vdeps.dedup();
        self.node_transform_var_deps[idx] = vdeps;
    }

    #[inline]
    pub fn scroll_by_idx(&self, idx: Option<usize>) -> &CompiledScroll {
        idx.and_then(|i| self.scrolls_vec.get(i))
            .unwrap_or(&self.default_scroll)
    }

    pub fn scroll_for(&self, id: Option<&str>) -> &CompiledScroll {
        id.and_then(|s| self.scrolls.get(s))
            .unwrap_or(&self.default_scroll)
    }

    /// Evaluates the dynamic `StageLayout` at `time_ns` for output pixel dimensions `output_px`.
    pub fn eval_stage_layout(
        &self,
        time_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<StageLayout, String> {
        let wo = output_px[0].max(1.0);
        let ho = output_px[1].max(1.0);
        let design = self.project.stage.design;

        // Fast path: DefaultRange requires neither timeline lookup nor variable evaluation.
        if matches!(self.stage_aspect, CompiledStageAspect::DefaultRange) {
            return StageLayout::solve_continuous(
                [wo, ho],
                design,
                crate::geometry::DEFAULT_MIN_ASPECT,
                crate::geometry::DEFAULT_MAX_ASPECT,
            );
        }

        let time_sec = time_ns as f64 / 1_000_000_000.0;
        let beat = self.timeline.beat_at_ns(time_ns);
        let tctx = TrackSampleCtx {
            beat,
            second: time_sec,
            ..TrackSampleCtx::default()
        };
        let vp_aspect = wo / ho;

        let empty_nodes = Vec::new();
        let vars_vals = if self.stage_aspect.uses_expr() {
            self.eval_pure_vars_before_stage(&tctx, vp_aspect, rule_snap)?
        } else {
            BTreeMap::new()
        };
        let env = ProjectEvalEnv {
            compiled: self,
            tctx,
            stage: None,
            viewport_aspect: vp_aspect,
            rule_snap,
            var_values: VarLookup::Map(&vars_vals),
            node_poses: PoseView::Partial(&empty_nodes),
            self_idx: None,
            parent_idx: None,
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space: None,
        };

        match &self.stage_aspect {
            CompiledStageAspect::DefaultRange => unreachable!(),
            CompiledStageAspect::Continuous { min, max } => {
                let min_v = eval_num_source(min, &tctx, &env, false)?;
                let max_v = eval_num_source(max, &tctx, &env, false)?;
                StageLayout::solve_continuous([wo, ho], design, min_v, max_v)
            }
            CompiledStageAspect::StrictList(ratios) => {
                let list = eval_compiled_ratios(ratios, &tctx, &env)?;
                StageLayout::solve_strict_list([wo, ho], design, &list)
            }
        }
    }

    fn eval_pure_vars_before_stage(
        &self,
        tctx: &TrackSampleCtx,
        viewport_aspect: f64,
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<BTreeMap<String, ExprValue>, String> {
        let mut out = BTreeMap::new();
        let empty_nodes = Vec::new();
        for (i, vid) in self.var_order.iter().enumerate() {
            if self.var_tainted_flags[i] || self.var_needs_nodes[i] {
                continue;
            }
            let prop = &self.var_props_ordered[i];
            let env = ProjectEvalEnv {
                compiled: self,
                tctx: *tctx,
                stage: None,
                viewport_aspect,
                rule_snap,
                var_values: VarLookup::Map(&out),
                node_poses: PoseView::Partial(&empty_nodes),
                self_idx: None,
                parent_idx: None,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };
            if let Ok(v) = eval_typed_prop(prop, tctx, &env, None) {
                out.insert(vid.clone(), v);
            }
        }
        Ok(out)
    }

    /// Evaluates all vars and all nodes in topological order (including `member` animators).
    pub fn eval_scene_at(
        &self,
        time_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<
        (
            StageLayout,
            BTreeMap<String, ExprValue>,
            Vec<EvaluatedNodePose>,
        ),
        String,
    > {
        let mut scratch = SceneEvalScratch::default();
        self.eval_scene_with_scratch(time_ns, output_px, rule_snap, false, &mut scratch)?;
        let mut var_map = BTreeMap::new();
        for (i, vid) in self.var_order.iter().enumerate() {
            if let Some(v) = scratch.var_values[i].take() {
                var_map.insert(vid.clone(), v);
            }
        }
        Ok((scratch.stage, var_map, scratch.poses))
    }

    /// Evaluates the scene into reusable [`SceneEvalScratch`] buffers with zero per-frame heap
    /// churn. When `skip_deferrable_notes` is `true`, pure leaf note nodes whose poses are never
    /// read by any other node, variable, mask, effect, or animator are skipped so the caller can
    /// lazily evaluate only live/visible notes via [`Self::eval_deferred_note_if_visible`].
    pub fn eval_scene_with_scratch(
        &self,
        time_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
        skip_deferrable_notes: bool,
        scratch: &mut SceneEvalScratch,
    ) -> Result<(), String> {
        let stage = self.eval_stage_layout(time_ns, output_px, rule_snap)?;
        let time_sec = time_ns as f64 / 1_000_000_000.0;
        let beat = self.timeline.beat_at_ns(time_ns);
        let base_tctx = TrackSampleCtx {
            beat,
            second: time_sec,
            ..TrackSampleCtx::default()
        };
        let vp_aspect = stage.output_px[0] / stage.output_px[1];

        scratch.stage = stage;
        scratch.beat = beat;
        scratch.time_sec = time_sec;
        scratch.vp_aspect = vp_aspect;

        let n_vars = self.var_props_ordered.len();
        scratch.var_values.clear();
        scratch.var_values.resize(n_vars, None);

        let n_nodes = self.nodes.len();
        if scratch.poses.len() != n_nodes {
            scratch.poses.resize_with(n_nodes, default_evaluated_pose);
        }
        scratch.pose_ready.clear();
        scratch.pose_ready.resize(n_nodes, false);

        // Pass 1: evaluate vars that do not depend on nodes.
        let mut any_deferred_var = self.any_var_needs_nodes;
        for i in 0..n_vars {
            if self.var_needs_nodes[i] {
                continue;
            }
            if rule_snap.rule_mode && self.var_tainted_flags[i] {
                continue;
            }
            let prop = &self.var_props_ordered[i];
            let env = ProjectEvalEnv {
                compiled: self,
                tctx: base_tctx,
                stage: Some(stage),
                viewport_aspect: vp_aspect,
                rule_snap,
                var_values: VarLookup::Dense(&scratch.var_values),
                node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                self_idx: None,
                parent_idx: None,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };
            if let Ok(v) = eval_typed_prop(prop, &base_tctx, &env, None) {
                scratch.var_values[i] = Some(v);
            } else {
                any_deferred_var = true;
            }
        }

        // Pre-compute current scroll position ONCE per unique scroll per frame (O(S)).
        let beat_at_sec = self.timeline.beat_at_sec(time_sec);
        scratch.default_scroll_now = self
            .default_scroll
            .position_at_sec_beat(time_sec, beat_at_sec);
        scratch.scroll_pos_now.clear();
        scratch.scroll_pos_now.reserve(self.scrolls_vec.len());
        for sc in &self.scrolls_vec {
            scratch
                .scroll_pos_now
                .push(sc.position_at_sec_beat(time_sec, beat_at_sec));
        }

        // Pass 2: evaluate nodes in topological order (parents before children).
        for &idx in &self.topo_order {
            if skip_deferrable_notes && self.node_can_defer_note_eval[idx] {
                continue;
            }
            let cn = &self.nodes[idx];
            let mut tctx = base_tctx;
            let mut note_distance = 0.0;
            let mut note_delta_beat = 0.0;
            if let Some(note) = &cn.note {
                note_delta_beat = note.at_beat_f64 - beat;
                tctx.delta_beat = note_delta_beat;
                let now_pos = note
                    .scroll_idx
                    .map(|si| scratch.scroll_pos_now[si])
                    .unwrap_or(scratch.default_scroll_now);
                let base_dist = note.at_scroll_pos - now_pos;
                let mult = match &note.multiplier {
                    Some(CompiledNumber::Source(CompiledSource::Const(v))) => *v,
                    Some(m) => {
                        let env = ProjectEvalEnv {
                            compiled: self,
                            tctx,
                            stage: Some(stage),
                            viewport_aspect: vp_aspect,
                            rule_snap,
                            var_values: VarLookup::Dense(&scratch.var_values),
                            node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                            self_idx: Some(idx),
                            parent_idx: cn.parent_idx,
                            base_pose: None,
                            anim_value: None,
                            auto_progress: None,
                            hit_space: None,
                        };
                        m.eval(&tctx, &env)?
                    }
                    None => 1.0,
                };
                let offset = match &note.offset {
                    Some(CompiledNumber::Source(CompiledSource::Const(v))) => *v,
                    Some(o) => {
                        let env = ProjectEvalEnv {
                            compiled: self,
                            tctx,
                            stage: Some(stage),
                            viewport_aspect: vp_aspect,
                            rule_snap,
                            var_values: VarLookup::Dense(&scratch.var_values),
                            node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                            self_idx: Some(idx),
                            parent_idx: cn.parent_idx,
                            base_pose: None,
                            anim_value: None,
                            auto_progress: None,
                            hit_space: None,
                        };
                        o.eval(&tctx, &env)?
                    }
                    None => 0.0,
                };
                note_distance = base_dist * mult + offset;
                tctx.distance = note_distance;
            }

            let env = ProjectEvalEnv {
                compiled: self,
                tctx,
                stage: Some(stage),
                viewport_aspect: vp_aspect,
                rule_snap,
                var_values: VarLookup::Dense(&scratch.var_values),
                node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                self_idx: Some(idx),
                parent_idx: cn.parent_idx,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };

            let transform = cn.transform.eval(&tctx, &env)?;
            let (parent_world, parent_rot) = match cn.parent_idx {
                Some(pi) if scratch.pose_ready[pi] => {
                    let p = &scratch.poses[pi];
                    (p.world, p.world_rotation)
                }
                _ => (Mat2D::IDENTITY, 0.0),
            };

            let (landing, world) = if cn.note.is_some() {
                let landing = parent_world.mul(Mat2D::translation(
                    transform.position[0],
                    transform.position[1],
                ));
                let mut local = transform.local;
                local.ty -= note_distance;
                let world = parent_world.mul(local);
                (landing, world)
            } else {
                let world = parent_world.mul(transform.local);
                (world, world)
            };
            let world_pivot = world.transform_point(transform.anchor);
            let world_rotation = parent_rot + transform.rotation;

            scratch.poses[idx] = EvaluatedNodePose {
                idx,
                transform,
                landing,
                world,
                world_pivot,
                world_rotation,
                look_offset: [0.0, 0.0],
                look_rotation: 0.0,
                look_scale: [1.0, 1.0],
                z_index: 0.0,
                visible: true,
                opacity: 1.0,
                tint: LinearColor::WHITE,
                note_distance,
                note_delta_beat,
            };
            scratch.pose_ready[idx] = true;
        }

        // Pass 3: evaluate any remaining vars that depended on node poses.
        if any_deferred_var {
            for i in 0..n_vars {
                if scratch.var_values[i].is_some() {
                    continue;
                }
                if rule_snap.rule_mode && self.var_tainted_flags[i] {
                    continue;
                }
                let prop = &self.var_props_ordered[i];
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx: base_tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values: VarLookup::Dense(&scratch.var_values),
                    node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                    self_idx: None,
                    parent_idx: None,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let v = eval_typed_prop(prop, &base_tctx, &env, None)?;
                scratch.var_values[i] = Some(v);
            }
        }

        if rule_snap.rule_mode {
            return Ok(());
        }

        // Pass 4: evaluate node visual props (`zIndex`, `visible`, `opacity`, `tint`).
        for &idx in &self.topo_order {
            if skip_deferrable_notes && self.node_can_defer_note_eval[idx] {
                continue;
            }
            let cn = &self.nodes[idx];
            if cn.opacity.is_none()
                && cn.visible.is_none()
                && cn.tint.is_none()
                && cn.z_index.is_none()
            {
                continue;
            }
            let pose = &scratch.poses[idx];
            let tctx = TrackSampleCtx {
                beat,
                second: time_sec,
                delta_beat: pose.note_delta_beat,
                distance: pose.note_distance,
                index: 0.0,
                progress: 0.0,
            };
            let env = ProjectEvalEnv {
                compiled: self,
                tctx,
                stage: Some(stage),
                viewport_aspect: vp_aspect,
                rule_snap,
                var_values: VarLookup::Dense(&scratch.var_values),
                node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                self_idx: Some(idx),
                parent_idx: cn.parent_idx,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };
            let z_index = match &cn.z_index {
                Some(z) => z.eval(&tctx, &env)?,
                None => 0.0,
            };
            let visible = match &cn.visible {
                Some(v) => eval_bool_source(v, &tctx, &env)?,
                None => true,
            };
            let opacity = match &cn.opacity {
                Some(o) => o.eval(&tctx, &env)?.clamp(0.0, 1.0),
                None => 1.0,
            };
            let tint = match &cn.tint {
                Some(c) => c.eval(&tctx, &env)?.clamped(),
                None => LinearColor::WHITE,
            };
            let pose_mut = &mut scratch.poses[idx];
            pose_mut.z_index = z_index;
            pose_mut.visible = visible;
            pose_mut.opacity = opacity;
            pose_mut.tint = tint;
        }

        // Pass 5: run `sample: "member"` animators in array order.
        if self.has_member_animators {
            scratch.base_snapshot.clear();
            scratch.base_snapshot.extend_from_slice(&scratch.poses);
            for anim in &self.animators {
                if anim.sample != AnimatorSample::Member {
                    continue;
                }
                for &(nidx, group_idx) in &anim.members {
                    let cn = &self.nodes[nidx];
                    let base_pose = &scratch.base_snapshot[nidx];
                    let tctx = TrackSampleCtx {
                        beat,
                        second: time_sec,
                        delta_beat: base_pose.note_delta_beat,
                        distance: base_pose.note_distance,
                        index: group_idx as f64,
                        progress: 0.0,
                    };
                    let mut weight = 1.0_f64;
                    for sel in &anim.selectors {
                        let env = ProjectEvalEnv {
                            compiled: self,
                            tctx,
                            stage: Some(stage),
                            viewport_aspect: vp_aspect,
                            rule_snap,
                            var_values: VarLookup::Dense(&scratch.var_values),
                            node_poses: PoseView::ReadyFlagged(
                                &scratch.poses,
                                &scratch.pose_ready,
                            ),
                            self_idx: Some(nidx),
                            parent_idx: cn.parent_idx,
                            base_pose: Some(base_pose),
                            anim_value: None,
                            auto_progress: None,
                            hit_space: None,
                        };
                        let sw = sel.weight.eval(&tctx, &env)?.clamp(0.0, 1.0);
                        weight = match sel.op {
                            crate::ast::SelectorOp::Replace => sw,
                            crate::ast::SelectorOp::Multiply => weight * sw,
                            crate::ast::SelectorOp::Max => weight.max(sw),
                            crate::ast::SelectorOp::Subtract => (weight - sw).max(0.0),
                        }
                        .clamp(0.0, 1.0);
                    }

                    for op in &anim.ops {
                        let cur_val = read_animator_channel(&scratch.poses[nidx], &op.channel)?;
                        let env = ProjectEvalEnv {
                            compiled: self,
                            tctx,
                            stage: Some(stage),
                            viewport_aspect: vp_aspect,
                            rule_snap,
                            var_values: VarLookup::Dense(&scratch.var_values),
                            node_poses: PoseView::ReadyFlagged(
                                &scratch.poses,
                                &scratch.pose_ready,
                            ),
                            self_idx: Some(nidx),
                            parent_idx: cn.parent_idx,
                            base_pose: Some(base_pose),
                            anim_value: Some(cur_val.clone()),
                            auto_progress: None,
                            hit_space: None,
                        };
                        let operand = eval_typed_prop(&op.value, &tctx, &env, None)?;
                        let next_val = apply_animator_op(op.op, cur_val, operand, weight)?;
                        write_animator_channel(&mut scratch.poses[nidx], &op.channel, next_val)?;
                    }

                    let (parent_world, parent_rot) = match cn.parent_idx {
                        Some(pi) if scratch.pose_ready[pi] => {
                            let p = &scratch.poses[pi];
                            (p.world, p.world_rotation)
                        }
                        _ => (Mat2D::IDENTITY, 0.0),
                    };
                    recompute_node_world(cn, &mut scratch.poses[nidx], parent_world, parent_rot)?;
                }
            }
        }

        Ok(())
    }

    /// Lazily evaluates a deferred pure leaf note node (`self.node_can_defer_note_eval[idx]`).
    /// Checks `visible` BEFORE evaluating transform & matrix multiplication, and when
    /// `cull_stage_bounds` (`Some(([half_x, half_y], margin_per_scale, min_scale))`) is provided,
    /// tests the exact stage-space point `parent_world * [pos.x, pos.y - note_distance]` using
    /// only `position` and `scale` before evaluating remaining transform/visual channels.
    pub fn eval_deferred_note_if_visible(
        &self,
        idx: usize,
        rule_snap: &RuleEvalSnapshot,
        scratch: &SceneEvalScratch,
        cull_stage_bounds: Option<([f64; 2], f64, f64)>,
    ) -> Result<Option<EvaluatedNodePose>, String> {
        let cn = &self.nodes[idx];
        let note = cn.note.as_ref().ok_or("node is not a note")?;
        let beat = scratch.beat;
        let time_sec = scratch.time_sec;
        let stage = scratch.stage;
        let vp_aspect = scratch.vp_aspect;

        let note_delta_beat = note.at_beat_f64 - beat;
        let now_pos = note
            .scroll_idx
            .map(|si| scratch.scroll_pos_now[si])
            .unwrap_or(scratch.default_scroll_now);
        let base_dist = note.at_scroll_pos - now_pos;

        let mut tctx = TrackSampleCtx {
            beat,
            second: time_sec,
            delta_beat: note_delta_beat,
            distance: 0.0,
            index: 0.0,
            progress: 0.0,
        };
        let mult = match &note.multiplier {
            Some(CompiledNumber::Source(CompiledSource::Const(v))) => *v,
            Some(m) => {
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values: VarLookup::Dense(&scratch.var_values),
                    node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                    self_idx: Some(idx),
                    parent_idx: cn.parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                m.eval(&tctx, &env)?
            }
            None => 1.0,
        };
        let offset = match &note.offset {
            Some(CompiledNumber::Source(CompiledSource::Const(v))) => *v,
            Some(o) => {
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values: VarLookup::Dense(&scratch.var_values),
                    node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
                    self_idx: Some(idx),
                    parent_idx: cn.parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                o.eval(&tctx, &env)?
            }
            None => 0.0,
        };
        let note_distance = base_dist * mult + offset;
        tctx.distance = note_distance;

        let env = ProjectEvalEnv {
            compiled: self,
            tctx,
            stage: Some(stage),
            viewport_aspect: vp_aspect,
            rule_snap,
            var_values: VarLookup::Dense(&scratch.var_values),
            node_poses: PoseView::ReadyFlagged(&scratch.poses, &scratch.pose_ready),
            self_idx: Some(idx),
            parent_idx: cn.parent_idx,
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space: None,
        };

        // Evaluate `visible` FIRST (statically guaranteed not to reference `self.*`).
        if let Some(v) = &cn.visible
            && !eval_bool_source(v, &tctx, &env)?
        {
            return Ok(None);
        }

        let (parent_world, parent_rot) = match cn.parent_idx {
            Some(pi) if scratch.pose_ready[pi] => {
                let p = &scratch.poses[pi];
                (p.world, p.world_rotation)
            }
            _ => (Mat2D::IDENTITY, 0.0),
        };

        let (position, scale) = cn.transform.eval_pos_scale(&tctx, &env)?;
        if let Some(([hx, hy], margin_per_scale, min_scale)) = cull_stage_bounds {
            let note_stage =
                parent_world.transform_point([position[0], position[1] - note_distance]);
            let scale_mag = scale[0].abs().max(scale[1].abs()).max(min_scale);
            let margin = margin_per_scale * scale_mag;
            if !note_stage[0].is_finite()
                || !note_stage[1].is_finite()
                || note_stage[0].abs() > hx + margin
                || note_stage[1].abs() > hy + margin
            {
                return Ok(None);
            }
        }

        let transform = cn
            .transform
            .eval_rest_with_pos_scale(position, scale, &tctx, &env)?;
        let landing = parent_world.mul(Mat2D::translation(
            transform.position[0],
            transform.position[1],
        ));
        let mut local = transform.local;
        local.ty -= note_distance;
        let world = parent_world.mul(local);
        let world_pivot = world.transform_point(transform.anchor);
        let world_rotation = parent_rot + transform.rotation;

        let z_index = match &cn.z_index {
            Some(z) => z.eval(&tctx, &env)?,
            None => 0.0,
        };
        let opacity = match &cn.opacity {
            Some(o) => o.eval(&tctx, &env)?.clamp(0.0, 1.0),
            None => 1.0,
        };
        let tint = match &cn.tint {
            Some(c) => c.eval(&tctx, &env)?.clamped(),
            None => LinearColor::WHITE,
        };

        Ok(Some(EvaluatedNodePose {
            idx,
            transform,
            landing,
            world,
            world_pivot,
            world_rotation,
            look_offset: [0.0, 0.0],
            look_rotation: 0.0,
            look_scale: [1.0, 1.0],
            z_index,
            visible: true,
            opacity,
            tint,
            note_distance,
            note_delta_beat,
        }))
    }

    /// Evaluates a single target node (and its ancestor chain + transitive variable dependencies)
    /// at `time_ns` into `scratch`, falling back to full scene evaluation if the chain has
    /// cross-node references or member animators.
    pub fn eval_single_node_pose_at(
        &self,
        target_idx: usize,
        time_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
        scratch: &mut SceneEvalScratch,
    ) -> Result<(), String> {
        if self.has_member_animators || self.any_var_needs_nodes || self.stage_aspect.uses_expr() {
            return self.eval_scene_with_scratch(time_ns, output_px, rule_snap, false, scratch);
        }

        let mut chain = [0usize; 32];
        let mut chain_len = 0usize;
        let mut cur = Some(target_idx);
        while let Some(idx) = cur {
            if self.node_reads_other_nodes[idx] || chain_len >= chain.len() {
                return self.eval_scene_with_scratch(time_ns, output_px, rule_snap, false, scratch);
            }
            chain[chain_len] = idx;
            chain_len += 1;
            cur = self.nodes[idx].parent_idx;
        }
        chain[..chain_len].reverse();

        let stage = self.eval_stage_layout(time_ns, output_px, rule_snap)?;
        let time_sec = time_ns as f64 / 1_000_000_000.0;
        let beat = self.timeline.beat_at_ns(time_ns);
        let base_tctx = TrackSampleCtx {
            beat,
            second: time_sec,
            ..TrackSampleCtx::default()
        };
        let vp_aspect = stage.output_px[0] / stage.output_px[1];

        scratch.stage = stage;
        scratch.beat = beat;
        scratch.time_sec = time_sec;
        scratch.vp_aspect = vp_aspect;

        let n_vars = self.var_props_ordered.len();
        if scratch.var_values.len() != n_vars {
            scratch.var_values.resize(n_vars, None);
        }
        if scratch.var_gen.len() != n_vars {
            scratch.var_gen.resize(n_vars, 0);
        }
        scratch.single_gen = scratch.single_gen.wrapping_add(1);
        if scratch.single_gen == 0 {
            scratch.var_gen.fill(0);
            scratch.single_gen = 1;
        }
        let generation = scratch.single_gen;

        let n_nodes = self.nodes.len();
        if scratch.poses.len() != n_nodes {
            scratch.poses.resize_with(n_nodes, default_evaluated_pose);
        }
        if scratch.pose_ready.len() != n_nodes {
            scratch.pose_ready.resize(n_nodes, false);
        }

        // Recursively evaluate only transitive var deps of nodes in `chain`.
        for &nidx in &chain[..chain_len] {
            for &vid in &self.node_transform_var_deps[nidx] {
                self.eval_var_lazy(
                    vid,
                    generation,
                    &base_tctx,
                    stage,
                    vp_aspect,
                    rule_snap,
                    scratch,
                )?;
            }
        }

        let mut parent_world = Mat2D::IDENTITY;
        let mut parent_rot = 0.0_f64;
        for &idx in &chain[..chain_len] {
            let cn = &self.nodes[idx];
            let mut tctx = base_tctx;
            let mut note_distance = 0.0;
            let mut note_delta_beat = 0.0;
            if let Some(note) = &cn.note {
                note_delta_beat = note.at_beat_f64 - beat;
                tctx.delta_beat = note_delta_beat;
                let now_pos = self
                    .scroll_by_idx(note.scroll_idx)
                    .position_at(time_sec, &self.timeline);
                let base_dist = note.at_scroll_pos - now_pos;
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values: VarLookup::DenseGen(
                        &scratch.var_values,
                        &scratch.var_gen,
                        generation,
                    ),
                    node_poses: PoseView::Ready(&scratch.poses),
                    self_idx: Some(idx),
                    parent_idx: cn.parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let mult = match &note.multiplier {
                    Some(m) => m.eval(&tctx, &env)?,
                    None => 1.0,
                };
                let offset = match &note.offset {
                    Some(o) => o.eval(&tctx, &env)?,
                    None => 0.0,
                };
                note_distance = base_dist * mult + offset;
                tctx.distance = note_distance;
            }

            let env = ProjectEvalEnv {
                compiled: self,
                tctx,
                stage: Some(stage),
                viewport_aspect: vp_aspect,
                rule_snap,
                var_values: VarLookup::DenseGen(
                    &scratch.var_values,
                    &scratch.var_gen,
                    generation,
                ),
                node_poses: PoseView::Ready(&scratch.poses),
                self_idx: Some(idx),
                parent_idx: cn.parent_idx,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };
            let transform = cn.transform.eval(&tctx, &env)?;
            let (landing, world) = if cn.note.is_some() {
                let landing = parent_world.mul(Mat2D::translation(
                    transform.position[0],
                    transform.position[1],
                ));
                let mut local = transform.local;
                local.ty -= note_distance;
                let world = parent_world.mul(local);
                (landing, world)
            } else {
                let world = parent_world.mul(transform.local);
                (world, world)
            };
            let world_pivot = world.transform_point(transform.anchor);
            let world_rotation = parent_rot + transform.rotation;
            scratch.poses[idx] = EvaluatedNodePose {
                idx,
                transform,
                landing,
                world,
                world_pivot,
                world_rotation,
                look_offset: [0.0, 0.0],
                look_rotation: 0.0,
                look_scale: [1.0, 1.0],
                z_index: 0.0,
                visible: true,
                opacity: 1.0,
                tint: LinearColor::WHITE,
                note_distance,
                note_delta_beat,
            };
            scratch.pose_ready[idx] = true;
            parent_world = world;
            parent_rot = world_rotation;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_var_lazy(
        &self,
        vid: usize,
        generation: u64,
        tctx: &TrackSampleCtx,
        stage: StageLayout,
        vp_aspect: f64,
        rule_snap: &RuleEvalSnapshot,
        scratch: &mut SceneEvalScratch,
    ) -> Result<(), String> {
        if scratch.var_gen[vid] == generation {
            return Ok(());
        }
        for &dep in &self.var_direct_deps[vid] {
            self.eval_var_lazy(dep, generation, tctx, stage, vp_aspect, rule_snap, scratch)?;
        }
        if rule_snap.rule_mode && self.var_tainted_flags[vid] {
            scratch.var_values[vid] = None;
            scratch.var_gen[vid] = generation;
            return Ok(());
        }
        let prop = &self.var_props_ordered[vid];
        let env = ProjectEvalEnv {
            compiled: self,
            tctx: *tctx,
            stage: Some(stage),
            viewport_aspect: vp_aspect,
            rule_snap,
            var_values: VarLookup::DenseGen(
                &scratch.var_values,
                &scratch.var_gen,
                generation,
            ),
            node_poses: PoseView::Ready(&scratch.poses),
            self_idx: None,
            parent_idx: None,
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space: None,
        };
        scratch.var_values[vid] = eval_typed_prop(prop, tctx, &env, None).ok();
        scratch.var_gen[vid] = generation;
        Ok(())
    }

    /// Evaluates `pathPoint` animators for a single Note/Hold sample point.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_path_point_look(
        &self,
        node_idx: usize,
        delta_beat: f64,
        distance: f64,
        progress: f64,
        time_ns: i64,
        stage: StageLayout,
        var_values: &BTreeMap<String, ExprValue>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<([f64; 2], f64, [f64; 2], f64, LinearColor), String> {
        self.eval_path_point_look_with_vars(
            node_idx,
            delta_beat,
            distance,
            progress,
            time_ns,
            stage,
            VarLookup::Map(var_values),
            node_poses,
            rule_snap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_path_point_look_with_vars(
        &self,
        node_idx: usize,
        delta_beat: f64,
        distance: f64,
        progress: f64,
        time_ns: i64,
        stage: StageLayout,
        var_values: VarLookup<'_>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<([f64; 2], f64, [f64; 2], f64, LinearColor), String> {
        let base_pose = &node_poses[node_idx];
        let mut look_offset = base_pose.look_offset;
        let mut look_rotation = base_pose.look_rotation;
        let mut look_scale = base_pose.look_scale;
        let mut opacity = base_pose.opacity;
        let mut tint = base_pose.tint;
        if !self.has_path_point_animators {
            return Ok((look_offset, look_rotation, look_scale, opacity, tint));
        }

        let time_sec = time_ns as f64 / 1_000_000_000.0;
        let beat = self.timeline.beat_at_ns(time_ns);
        let vp_aspect = stage.output_px[0] / stage.output_px[1];

        for anim in &self.animators {
            if anim.sample != AnimatorSample::PathPoint {
                continue;
            }
            let Some(&(_, group_idx)) = anim.members.iter().find(|&&(ni, _)| ni == node_idx) else {
                continue;
            };
            let tctx = TrackSampleCtx {
                beat,
                second: time_sec,
                delta_beat,
                distance,
                index: group_idx as f64,
                progress,
            };
            let mut weight = 1.0_f64;
            for sel in &anim.selectors {
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values,
                    node_poses: PoseView::Ready(node_poses),
                    self_idx: Some(node_idx),
                    parent_idx: self.nodes[node_idx].parent_idx,
                    base_pose: Some(base_pose),
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let sw = sel.weight.eval(&tctx, &env)?.clamp(0.0, 1.0);
                weight = match sel.op {
                    crate::ast::SelectorOp::Replace => sw,
                    crate::ast::SelectorOp::Multiply => weight * sw,
                    crate::ast::SelectorOp::Max => weight.max(sw),
                    crate::ast::SelectorOp::Subtract => (weight - sw).max(0.0),
                }
                .clamp(0.0, 1.0);
            }

            for op in &anim.ops {
                let cur_val = match op.channel.as_str() {
                    "look.offset" => ExprValue::Vec2(look_offset),
                    "look.rotation" => ExprValue::Number(look_rotation),
                    "look.scale" => ExprValue::Vec2(look_scale),
                    "opacity" => ExprValue::Number(opacity),
                    "tint" => ExprValue::Color(tint),
                    other => return Err(format!("unsupported pathPoint channel `{other}`")),
                };
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values,
                    node_poses: PoseView::Ready(node_poses),
                    self_idx: Some(node_idx),
                    parent_idx: self.nodes[node_idx].parent_idx,
                    base_pose: Some(base_pose),
                    anim_value: Some(cur_val.clone()),
                    auto_progress: None,
                    hit_space: None,
                };
                let operand = eval_typed_prop(&op.value, &tctx, &env, None)?;
                let next_val = apply_animator_op(op.op, cur_val, operand, weight)?;
                match op.channel.as_str() {
                    "look.offset" => look_offset = next_val.as_vec2()?,
                    "look.rotation" => look_rotation = next_val.as_number()?,
                    "look.scale" => look_scale = next_val.as_vec2()?,
                    "opacity" => opacity = next_val.as_number()?.clamp(0.0, 1.0),
                    "tint" => tint = next_val.as_color()?.clamped(),
                    _ => unreachable!(),
                }
            }
        }

        Ok((look_offset, look_rotation, look_scale, opacity, tint))
    }

    /// Evaluates `AnimatorSample::Cluster` animators for a single text cluster (`index`, `progress`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cluster_look(
        &self,
        node_idx: usize,
        cluster_index: usize,
        progress: f64,
        time_ns: i64,
        stage: StageLayout,
        var_values: &BTreeMap<String, ExprValue>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<([f64; 2], f64, [f64; 2], f64, LinearColor), String> {
        self.eval_cluster_look_with_vars(
            node_idx,
            cluster_index,
            progress,
            time_ns,
            stage,
            VarLookup::Map(var_values),
            node_poses,
            rule_snap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_cluster_look_with_vars(
        &self,
        node_idx: usize,
        cluster_index: usize,
        progress: f64,
        time_ns: i64,
        stage: StageLayout,
        var_values: VarLookup<'_>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<([f64; 2], f64, [f64; 2], f64, LinearColor), String> {
        let base_pose = &node_poses[node_idx];
        let mut look_offset = [0.0_f64, 0.0_f64];
        let mut look_rotation = 0.0_f64;
        let mut look_scale = [1.0_f64, 1.0_f64];
        let mut opacity = 1.0_f64;
        let mut tint = LinearColor::WHITE;

        let time_sec = time_ns as f64 / 1_000_000_000.0;
        let beat = self.timeline.beat_at_ns(time_ns);
        let vp_aspect = stage.output_px[0] / stage.output_px[1];

        for anim in &self.animators {
            if anim.sample != AnimatorSample::Cluster {
                continue;
            }
            if !anim.members.iter().any(|&(ni, _)| ni == node_idx) {
                continue;
            }
            let tctx = TrackSampleCtx {
                beat,
                second: time_sec,
                delta_beat: 0.0,
                distance: 0.0,
                index: cluster_index as f64,
                progress,
            };
            let mut weight = 1.0_f64;
            for sel in &anim.selectors {
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values,
                    node_poses: PoseView::Ready(node_poses),
                    self_idx: Some(node_idx),
                    parent_idx: self.nodes[node_idx].parent_idx,
                    base_pose: Some(base_pose),
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                let sw = sel.weight.eval(&tctx, &env)?.clamp(0.0, 1.0);
                weight = match sel.op {
                    crate::ast::SelectorOp::Replace => sw,
                    crate::ast::SelectorOp::Multiply => weight * sw,
                    crate::ast::SelectorOp::Max => weight.max(sw),
                    crate::ast::SelectorOp::Subtract => (weight - sw).max(0.0),
                }
                .clamp(0.0, 1.0);
            }

            for op in &anim.ops {
                let cur_val = match op.channel.as_str() {
                    "look.offset" => ExprValue::Vec2(look_offset),
                    "look.rotation" => ExprValue::Number(look_rotation),
                    "look.scale" => ExprValue::Vec2(look_scale),
                    "opacity" => ExprValue::Number(opacity),
                    "tint" => ExprValue::Color(tint),
                    other => return Err(format!("unsupported cluster channel `{other}`")),
                };
                let env = ProjectEvalEnv {
                    compiled: self,
                    tctx,
                    stage: Some(stage),
                    viewport_aspect: vp_aspect,
                    rule_snap,
                    var_values,
                    node_poses: PoseView::Ready(node_poses),
                    self_idx: Some(node_idx),
                    parent_idx: self.nodes[node_idx].parent_idx,
                    base_pose: Some(base_pose),
                    anim_value: Some(cur_val.clone()),
                    auto_progress: None,
                    hit_space: None,
                };
                let operand = eval_typed_prop(&op.value, &tctx, &env, None)?;
                let next_val = apply_animator_op(op.op, cur_val, operand, weight)?;
                match op.channel.as_str() {
                    "look.offset" => look_offset = next_val.as_vec2()?,
                    "look.rotation" => look_rotation = next_val.as_number()?,
                    "look.scale" => look_scale = next_val.as_vec2()?,
                    "opacity" => opacity = next_val.as_number()?.clamp(0.0, 1.0),
                    "tint" => tint = next_val.as_color()?.clamped(),
                    _ => unreachable!(),
                }
            }
        }
        Ok((look_offset, look_rotation, look_scale, opacity, tint))
    }

    /// Evaluates a `Shape` by ID into an `EvalShape` at the current evaluation context.
    pub fn eval_shape_by_id(
        &self,
        shape_id: &str,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<Arc<EvalShape>, String> {
        let Some(cs) = self.compiled_shapes.get(shape_id) else {
            return Err(format!("unknown shape `{shape_id}`"));
        };
        if let Some(cached) = &cs.const_eval {
            return Ok(Arc::clone(cached));
        }
        let tf = cs.transform.eval(tctx, env)?;
        let kind = match &cs.kind {
            CompiledShapeKind::Empty => EvalShapeKind::Empty,
            CompiledShapeKind::Plane => EvalShapeKind::Plane,
            CompiledShapeKind::Strip {
                axis,
                half_width,
                edge,
            } => EvalShapeKind::Strip {
                axis: *axis,
                half_width: half_width.eval(tctx, env)?,
                edge: *edge,
            },
            CompiledShapeKind::HalfPlane {
                normal,
                offset,
                edge,
            } => {
                let n = normal.eval(tctx, env)?;
                let len = n[0].hypot(n[1]);
                if len <= 1e-12 {
                    return Err(format!("halfPlane `{shape_id}` has zero normal"));
                }
                EvalShapeKind::HalfPlane {
                    unit_normal: [n[0] / len, n[1] / len],
                    offset: offset.eval(tctx, env)?,
                    edge: *edge,
                }
            }
            CompiledShapeKind::Rect { size, edge } => {
                let sz = size.eval(tctx, env)?;
                EvalShapeKind::Rect {
                    half_size: [0.5 * sz[0], 0.5 * sz[1]],
                    edge: *edge,
                }
            }
            CompiledShapeKind::Circle { radius, edge } => EvalShapeKind::Circle {
                radius: radius.eval(tctx, env)?,
                edge: *edge,
            },
            CompiledShapeKind::Polygon {
                points,
                fill_rule,
                edge,
            } => {
                let mut pts = Vec::with_capacity(points.len());
                for p in points {
                    pts.push(p.eval(tctx, env)?);
                }
                EvalShapeKind::Polygon {
                    points: pts,
                    fill_rule: *fill_rule,
                    edge: *edge,
                }
            }
            CompiledShapeKind::Path {
                start,
                segments,
                closed,
                fill_rule,
                edge,
            } => {
                let st = start.eval(tctx, env)?;
                let mut raw = Vec::with_capacity(segments.len());
                for (ctrl_opt, to_c) in segments {
                    let to = to_c.eval(tctx, env)?;
                    let ctrl = match ctrl_opt {
                        Some([c1, c2]) => Some([c1.eval(tctx, env)?, c2.eval(tctx, env)?]),
                        None => None,
                    };
                    raw.push((ctrl, to));
                }
                EvalShapeKind::Path(Arc::new(EvalPath::build(
                    st, &raw, *closed, *fill_rule, *edge,
                )))
            }
            CompiledShapeKind::StrokePath { path, radius, edge } => {
                let ep = self.eval_path_by_id(path, tctx, env)?;
                EvalShapeKind::StrokePath {
                    path: ep,
                    radius: radius.eval(tctx, env)?,
                    edge: *edge,
                }
            }
            CompiledShapeKind::Use { source } => {
                EvalShapeKind::Use(self.eval_shape_by_id(source, tctx, env)?)
            }
            CompiledShapeKind::Union { inputs } => {
                let mut v = Vec::with_capacity(inputs.len());
                for id in inputs {
                    v.push(self.eval_shape_by_id(id, tctx, env)?);
                }
                EvalShapeKind::Union(v)
            }
            CompiledShapeKind::Intersect { inputs } => {
                let mut v = Vec::with_capacity(inputs.len());
                for id in inputs {
                    v.push(self.eval_shape_by_id(id, tctx, env)?);
                }
                EvalShapeKind::Intersect(v)
            }
            CompiledShapeKind::Subtract { inputs } => {
                let mut v = Vec::with_capacity(inputs.len());
                for id in inputs {
                    v.push(self.eval_shape_by_id(id, tctx, env)?);
                }
                EvalShapeKind::Subtract(v)
            }
            CompiledShapeKind::Xor { inputs } => {
                let mut v = Vec::with_capacity(inputs.len());
                for id in inputs {
                    v.push(self.eval_shape_by_id(id, tctx, env)?);
                }
                EvalShapeKind::Xor(v)
            }
        };
        Ok(Arc::new(EvalShape::new(tf.local, kind)))
    }

    /// Evaluates a `path` shape (following any `use` chain and applying shape transforms).
    pub fn eval_path_by_id(
        &self,
        shape_id: &str,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
    ) -> Result<Arc<EvalPath>, String> {
        let Some(cs) = self.compiled_shapes.get(shape_id) else {
            return Err(format!("unknown shape `{shape_id}`"));
        };
        let tf = cs.transform.eval(tctx, env)?;
        match &cs.kind {
            CompiledShapeKind::Path {
                start,
                segments,
                closed,
                fill_rule,
                edge,
            } => {
                let st = start.eval(tctx, env)?;
                let mut raw = Vec::with_capacity(segments.len());
                for (ctrl_opt, to_c) in segments {
                    let to = to_c.eval(tctx, env)?;
                    let ctrl = match ctrl_opt {
                        Some([c1, c2]) => Some([c1.eval(tctx, env)?, c2.eval(tctx, env)?]),
                        None => None,
                    };
                    raw.push((ctrl, to));
                }
                let p = EvalPath::build(st, &raw, *closed, *fill_rule, *edge);
                Ok(Arc::new(if tf.local == Mat2D::IDENTITY {
                    p
                } else {
                    p.transformed(tf.local)
                }))
            }
            CompiledShapeKind::Use { source } => {
                let inner = self.eval_path_by_id(source, tctx, env)?;
                Ok(if tf.local == Mat2D::IDENTITY {
                    inner
                } else {
                    Arc::new(inner.transformed(tf.local))
                })
            }
            _ => Err(format!("shape `{shape_id}` is not a path")),
        }
    }

    /// Evaluates a `CompiledSource<RegionLiteral>` with explicit default space matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_region_source(
        &self,
        src: &CompiledSource<RegionLiteral>,
        default_space: Mat2D,
        tctx: &TrackSampleCtx,
        stage: StageLayout,
        var_values: &BTreeMap<String, ExprValue>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        self_idx: Option<usize>,
        hit_space: Option<Mat2D>,
    ) -> Result<Arc<EvalRegion>, String> {
        self.eval_region_source_with_vars(
            src,
            default_space,
            tctx,
            stage,
            VarLookup::Map(var_values),
            node_poses,
            rule_snap,
            self_idx,
            hit_space,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_region_source_with_vars(
        &self,
        src: &CompiledSource<RegionLiteral>,
        default_space: Mat2D,
        tctx: &TrackSampleCtx,
        stage: StageLayout,
        var_values: VarLookup<'_>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        self_idx: Option<usize>,
        hit_space: Option<Mat2D>,
    ) -> Result<Arc<EvalRegion>, String> {
        let env = ProjectEvalEnv {
            compiled: self,
            tctx: *tctx,
            stage: Some(stage),
            viewport_aspect: stage.output_px[0] / stage.output_px[1],
            rule_snap,
            var_values,
            node_poses: PoseView::Ready(node_poses),
            self_idx,
            parent_idx: self_idx.and_then(|i| self.nodes[i].parent_idx),
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space,
        };
        eval_region_source_with_env(src, default_space, tctx, &env)
    }

    /// Creates an `ExprEnv` for evaluating arbitrary expressions (hooks, score, effects, text, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_expr_in_context(
        &self,
        expr: &ExprAst,
        tctx: TrackSampleCtx,
        stage: Option<StageLayout>,
        viewport_aspect: f64,
        var_values: &BTreeMap<String, ExprValue>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        self_idx: Option<usize>,
        auto_progress: Option<f64>,
    ) -> Result<ExprValue, String> {
        self.eval_expr_in_context_with_vars(
            expr,
            tctx,
            stage,
            viewport_aspect,
            VarLookup::Map(var_values),
            node_poses,
            rule_snap,
            self_idx,
            auto_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_expr_in_context_with_vars(
        &self,
        expr: &ExprAst,
        tctx: TrackSampleCtx,
        stage: Option<StageLayout>,
        viewport_aspect: f64,
        var_values: VarLookup<'_>,
        node_poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        self_idx: Option<usize>,
        auto_progress: Option<f64>,
    ) -> Result<ExprValue, String> {
        let env = ProjectEvalEnv {
            compiled: self,
            tctx,
            stage,
            viewport_aspect,
            rule_snap,
            var_values,
            node_poses: PoseView::Ready(node_poses),
            self_idx,
            parent_idx: self_idx.and_then(|i| self.nodes[i].parent_idx),
            base_pose: None,
            anim_value: None,
            auto_progress,
            hit_space: None,
        };
        eval_expr(expr, &env)
    }
}

/// Borrow either the partially evaluated graph or its completed pose buffer.
/// A path sample, hit or effect must never copy the entire scene.
#[derive(Clone, Copy)]
pub enum PoseView<'a> {
    Partial(&'a [Option<EvaluatedNodePose>]),
    Ready(&'a [EvaluatedNodePose]),
    ReadyFlagged(&'a [EvaluatedNodePose], &'a [bool]),
}

fn default_evaluated_pose() -> EvaluatedNodePose {
    EvaluatedNodePose {
        idx: 0,
        transform: EvaluatedTransform::default(),
        landing: Mat2D::IDENTITY,
        world: Mat2D::IDENTITY,
        world_pivot: [0.0, 0.0],
        world_rotation: 0.0,
        look_offset: [0.0, 0.0],
        look_rotation: 0.0,
        look_scale: [1.0, 1.0],
        z_index: 0.0,
        visible: true,
        opacity: 1.0,
        tint: LinearColor::WHITE,
        note_distance: 0.0,
        note_delta_beat: 0.0,
    }
}

fn resolve_text_style_paths(style: &mut CompiledTextStyle, var_index: &HashMap<String, usize>) {
    if let Some(f) = &mut style.font {
        f.resolve_paths(var_index);
    }
    if let Some(s) = &mut style.size {
        s.resolve_paths(var_index);
    }
    if let Some(t) = &mut style.tracking {
        t.resolve_paths(var_index);
    }
    if let Some(lh) = &mut style.line_height {
        lh.resolve_paths(var_index);
    }
    if let Some(a) = &mut style.anchor {
        a.resolve_paths(var_index);
    }
    for n in style.axes.values_mut() {
        n.resolve_paths(var_index);
    }
    if let Some(c) = &mut style.color {
        c.resolve_paths(var_index);
    }
    if let Some(st) = &mut style.stroke {
        st.color.resolve_paths(var_index);
        st.width.resolve_paths(var_index);
    }
}

fn resolve_compiled_node_paths(
    cn: &mut CompiledNode,
    var_index: &HashMap<String, usize>,
    scroll_index: &HashMap<String, usize>,
) {
    cn.transform.resolve_paths(var_index);
    if let Some(z) = &mut cn.z_index {
        z.resolve_paths(var_index);
    }
    if let Some(v) = &mut cn.visible {
        v.resolve_paths(var_index);
    }
    if let Some(o) = &mut cn.opacity {
        o.resolve_paths(var_index);
    }
    if let Some(c) = &mut cn.tint {
        c.resolve_paths(var_index);
    }
    if let Some(t) = &mut cn.text {
        t.resolve_paths(var_index);
    }
    if let Some(note) = &mut cn.note {
        note.scroll_idx = note
            .scroll_id
            .as_deref()
            .and_then(|sid| scroll_index.get(sid).copied());
        if let Some(m) = &mut note.multiplier {
            m.resolve_paths(var_index);
        }
        if let Some(o) = &mut note.offset {
            o.resolve_paths(var_index);
        }
        if let Some(ht) = &mut note.hit_transform {
            ht.resolve_paths(var_index);
        }
        if let Some(hr) = &mut note.hit_region {
            hr.resolve_paths(var_index);
        }
        for hp in note.hit_phases.values_mut() {
            hp.resolve_paths(var_index);
        }
        if let Some(fs) = &mut note.feedback_sound {
            fs.resolve_paths(var_index);
        }
        if let Some(fg) = &mut note.feedback_gain {
            fg.resolve_paths(var_index);
        }
        if let Some(fz) = &mut note.feedback_z_index {
            fz.resolve_paths(var_index);
        }
        if let Some(ft) = &mut note.feedback_tint {
            ft.resolve_paths(var_index);
        }
    }
    match &mut cn.kind {
        CompiledNodeKind::Shape {
            geometry,
            fill,
            stroke_color,
            stroke_width,
        } => {
            geometry.resolve_paths(var_index);
            if let Some(f) = fill {
                f.resolve_paths(var_index);
            }
            if let Some(sc) = stroke_color {
                sc.resolve_paths(var_index);
            }
            if let Some(sw) = stroke_width {
                sw.resolve_paths(var_index);
            }
        }
        CompiledNodeKind::Image { size, .. } => {
            size.resolve_paths(var_index);
        }
        CompiledNodeKind::Sprite { size, playback, .. }
        | CompiledNodeKind::Video { size, playback, .. } => {
            size.resolve_paths(var_index);
            if let Some(p) = &mut playback.progress {
                p.resolve_paths(var_index);
            }
        }
        CompiledNodeKind::Text {
            style,
            runs,
            box_size,
            path,
        } => {
            resolve_text_style_paths(style, var_index);
            for r in runs {
                resolve_text_style_paths(&mut r.style, var_index);
            }
            if let Some(b) = box_size {
                b.resolve_paths(var_index);
            }
            if let Some(pl) = path {
                if let Some(s) = &mut pl.start_offset {
                    s.resolve_paths(var_index);
                }
                if let Some(e) = &mut pl.end_offset {
                    e.resolve_paths(var_index);
                }
                if let Some(b) = &mut pl.baseline {
                    b.resolve_paths(var_index);
                }
                if let Some(r) = &mut pl.reverse {
                    r.resolve_paths(var_index);
                }
            }
        }
        CompiledNodeKind::Group
        | CompiledNodeKind::Hud { .. }
        | CompiledNodeKind::Note
        | CompiledNodeKind::Adjustment { .. } => {}
    }
    for m in &mut cn.masks {
        match m {
            CompiledMask::Clip { region, invert } => {
                region.resolve_paths(var_index);
                if let Some(inv) = invert {
                    inv.resolve_paths(var_index);
                }
            }
            CompiledMask::Mask {
                region,
                invert,
                feather,
                opacity,
            } => {
                region.resolve_paths(var_index);
                if let Some(inv) = invert {
                    inv.resolve_paths(var_index);
                }
                if let Some(f) = feather {
                    f.resolve_paths(var_index);
                }
                if let Some(o) = opacity {
                    o.resolve_paths(var_index);
                }
            }
            CompiledMask::Alpha { invert, .. } | CompiledMask::Luma { invert, .. } => {
                if let Some(inv) = invert {
                    inv.resolve_paths(var_index);
                }
            }
        }
    }
    for eff in &mut cn.effects {
        if let Some(en) = &mut eff.enabled {
            en.resolve_paths(var_index);
        }
        for p in eff.params.values_mut() {
            p.resolve_paths(var_index);
        }
    }
}

fn compile_shape_spec(spec: &ShapeSpec) -> Result<CompiledShape, String> {
    let transform = CompiledTransform::compile(&spec.transform, "/shape").map_err(|d| d.message)?;
    let kind = match &spec.kind {
        ShapeKindSpec::Empty => CompiledShapeKind::Empty,
        ShapeKindSpec::Plane => CompiledShapeKind::Plane,
        ShapeKindSpec::Strip {
            axis,
            half_width,
            edge,
        } => CompiledShapeKind::Strip {
            axis: *axis,
            half_width: CompiledNumber::compile(half_width)?,
            edge: *edge,
        },
        ShapeKindSpec::HalfPlane {
            normal,
            offset,
            edge,
        } => CompiledShapeKind::HalfPlane {
            normal: CompiledVec2::compile(normal)?,
            offset: CompiledNumber::compile(offset)?,
            edge: *edge,
        },
        ShapeKindSpec::Rect { size, edge } => CompiledShapeKind::Rect {
            size: CompiledVec2::compile(size)?,
            edge: *edge,
        },
        ShapeKindSpec::Circle { radius, edge } => CompiledShapeKind::Circle {
            radius: CompiledNumber::compile(radius)?,
            edge: *edge,
        },
        ShapeKindSpec::Polygon {
            points,
            fill_rule,
            edge,
        } => {
            let mut pts = Vec::with_capacity(points.len());
            for p in points {
                pts.push(CompiledVec2::compile(p)?);
            }
            CompiledShapeKind::Polygon {
                points: pts,
                fill_rule: *fill_rule,
                edge: *edge,
            }
        }
        ShapeKindSpec::Path {
            start,
            segments,
            closed,
            fill_rule,
            edge,
        } => {
            let st = CompiledVec2::compile(start)?;
            let mut segs = Vec::with_capacity(segments.len());
            for seg in segments {
                let to = CompiledVec2::compile(&seg.to)?;
                let ctrl = match &seg.controls {
                    Some([c1, c2]) => {
                        Some([CompiledVec2::compile(c1)?, CompiledVec2::compile(c2)?])
                    }
                    None => None,
                };
                segs.push((ctrl, to));
            }
            CompiledShapeKind::Path {
                start: st,
                segments: segs,
                closed: *closed,
                fill_rule: *fill_rule,
                edge: *edge,
            }
        }
        ShapeKindSpec::StrokePath { path, radius, edge } => CompiledShapeKind::StrokePath {
            path: path.clone(),
            radius: CompiledNumber::compile(radius)?,
            edge: *edge,
        },
        ShapeKindSpec::Use { source } => CompiledShapeKind::Use {
            source: source.clone(),
        },
        ShapeKindSpec::Union { inputs } => CompiledShapeKind::Union {
            inputs: inputs.clone(),
        },
        ShapeKindSpec::Intersect { inputs } => CompiledShapeKind::Intersect {
            inputs: inputs.clone(),
        },
        ShapeKindSpec::Subtract { inputs } => CompiledShapeKind::Subtract {
            inputs: inputs.clone(),
        },
        ShapeKindSpec::Xor { inputs } => CompiledShapeKind::Xor {
            inputs: inputs.clone(),
        },
    };
    Ok(CompiledShape {
        transform,
        kind,
        const_eval: None,
    })
}

fn resolve_shape_paths(cs: &mut CompiledShape, var_index: &HashMap<String, usize>) {
    cs.transform.resolve_paths(var_index);
    match &mut cs.kind {
        CompiledShapeKind::Empty
        | CompiledShapeKind::Plane
        | CompiledShapeKind::Use { .. }
        | CompiledShapeKind::Union { .. }
        | CompiledShapeKind::Intersect { .. }
        | CompiledShapeKind::Subtract { .. }
        | CompiledShapeKind::Xor { .. } => {}
        CompiledShapeKind::Strip { half_width, .. } => half_width.resolve_paths(var_index),
        CompiledShapeKind::HalfPlane { normal, offset, .. } => {
            normal.resolve_paths(var_index);
            offset.resolve_paths(var_index);
        }
        CompiledShapeKind::Rect { size, .. } => size.resolve_paths(var_index),
        CompiledShapeKind::Circle { radius, .. } => radius.resolve_paths(var_index),
        CompiledShapeKind::Polygon { points, .. } => {
            for p in points {
                p.resolve_paths(var_index);
            }
        }
        CompiledShapeKind::Path {
            start, segments, ..
        } => {
            start.resolve_paths(var_index);
            for (ctrl, to) in segments {
                if let Some([c1, c2]) = ctrl {
                    c1.resolve_paths(var_index);
                    c2.resolve_paths(var_index);
                }
                to.resolve_paths(var_index);
            }
        }
        CompiledShapeKind::StrokePath { radius, .. } => radius.resolve_paths(var_index),
    }
}

fn const_number(n: &CompiledNumber) -> Option<f64> {
    match n {
        CompiledNumber::Source(CompiledSource::Const(v)) => Some(*v),
        _ => None,
    }
}

fn const_vec2(v: &CompiledVec2) -> Option<[f64; 2]> {
    match v {
        CompiledVec2::Source(crate::channel::CompiledVec2Source::Const(p)) => Some(*p),
        CompiledVec2::Source(crate::channel::CompiledVec2Source::Split { x, y }) => {
            Some([const_number(x)?, const_number(y)?])
        }
        _ => None,
    }
}

fn try_eval_const_shape(
    shapes: &HashMap<String, CompiledShape>,
    sid: &str,
) -> Option<Arc<EvalShape>> {
    let cs = shapes.get(sid)?;
    if !cs.transform.is_const_identity() {
        return None;
    }
    let kind = match &cs.kind {
        CompiledShapeKind::Empty => EvalShapeKind::Empty,
        CompiledShapeKind::Plane => EvalShapeKind::Plane,
        CompiledShapeKind::Strip {
            axis,
            half_width,
            edge,
        } => EvalShapeKind::Strip {
            axis: *axis,
            half_width: const_number(half_width)?,
            edge: *edge,
        },
        CompiledShapeKind::HalfPlane {
            normal,
            offset,
            edge,
        } => {
            let n = const_vec2(normal)?;
            let len = n[0].hypot(n[1]);
            if len <= 1e-12 {
                return None;
            }
            EvalShapeKind::HalfPlane {
                unit_normal: [n[0] / len, n[1] / len],
                offset: const_number(offset)?,
                edge: *edge,
            }
        }
        CompiledShapeKind::Rect { size, edge } => {
            let sz = const_vec2(size)?;
            EvalShapeKind::Rect {
                half_size: [0.5 * sz[0], 0.5 * sz[1]],
                edge: *edge,
            }
        }
        CompiledShapeKind::Circle { radius, edge } => EvalShapeKind::Circle {
            radius: const_number(radius)?,
            edge: *edge,
        },
        CompiledShapeKind::Polygon {
            points,
            fill_rule,
            edge,
        } => {
            let mut pts = Vec::with_capacity(points.len());
            for p in points {
                pts.push(const_vec2(p)?);
            }
            EvalShapeKind::Polygon {
                points: pts,
                fill_rule: *fill_rule,
                edge: *edge,
            }
        }
        CompiledShapeKind::Use { source } => {
            EvalShapeKind::Use(Arc::clone(shapes.get(source)?.const_eval.as_ref()?))
        }
        _ => return None,
    };
    Some(Arc::new(EvalShape::new(Mat2D::IDENTITY, kind)))
}

fn collect_shape_spec_deps(spec: &ShapeSpec) -> ExprDeps {
    let mut deps = collect_transform_deps(&spec.transform, "").unwrap_or_default();
    match &spec.kind {
        ShapeKindSpec::Strip { half_width, .. } => {
            if let Ok(d) = collect_p_number_deps(half_width, "") {
                deps.merge(&d);
            }
        }
        ShapeKindSpec::HalfPlane { normal, offset, .. } => {
            if let Ok(d) = collect_p_vec2_deps(normal, "") {
                deps.merge(&d);
            }
            if let Ok(d) = collect_p_number_deps(offset, "") {
                deps.merge(&d);
            }
        }
        ShapeKindSpec::Rect { size, .. } => {
            if let Ok(d) = collect_p_vec2_deps(size, "") {
                deps.merge(&d);
            }
        }
        ShapeKindSpec::Circle { radius, .. } | ShapeKindSpec::StrokePath { radius, .. } => {
            if let Ok(d) = collect_p_number_deps(radius, "") {
                deps.merge(&d);
            }
        }
        ShapeKindSpec::Polygon { points, .. } => {
            for p in points {
                if let Ok(d) = collect_p_vec2_deps(p, "") {
                    deps.merge(&d);
                }
            }
        }
        ShapeKindSpec::Path {
            start, segments, ..
        } => {
            if let Ok(d) = collect_p_vec2_deps(start, "") {
                deps.merge(&d);
            }
            for seg in segments {
                if let Ok(d) = collect_p_vec2_deps(&seg.to, "") {
                    deps.merge(&d);
                }
                if let Some([c1, c2]) = &seg.controls {
                    if let Ok(d) = collect_p_vec2_deps(c1, "") {
                        deps.merge(&d);
                    }
                    if let Ok(d) = collect_p_vec2_deps(c2, "") {
                        deps.merge(&d);
                    }
                }
            }
        }
        _ => {}
    }
    deps
}

impl<'a> PoseView<'a> {
    pub fn get(self, idx: usize) -> Option<&'a EvaluatedNodePose> {
        match self {
            Self::Partial(nodes) => nodes.get(idx)?.as_ref(),
            Self::Ready(nodes) => nodes.get(idx),
            Self::ReadyFlagged(nodes, ready) => {
                if *ready.get(idx)? {
                    nodes.get(idx)
                } else {
                    None
                }
            }
        }
    }
}

/// Variable value lookup backed either by a legacy `BTreeMap` or a dense index slice.
#[derive(Clone, Copy)]
pub enum VarLookup<'a> {
    Map(&'a BTreeMap<String, ExprValue>),
    Dense(&'a [Option<ExprValue>]),
    DenseGen(&'a [Option<ExprValue>], &'a [u64], u64),
}

impl<'a> VarLookup<'a> {
    #[inline]
    pub fn get_by_idx(self, compiled: &CompiledProject, idx: usize) -> Option<&'a ExprValue> {
        match self {
            Self::Dense(slice) => slice.get(idx)?.as_ref(),
            Self::DenseGen(slice, gens, cur) => {
                if *gens.get(idx)? == cur {
                    slice.get(idx)?.as_ref()
                } else {
                    None
                }
            }
            Self::Map(map) => compiled.var_order.get(idx).and_then(|name| map.get(name)),
        }
    }

    #[inline]
    pub fn get_by_name(self, compiled: &CompiledProject, name: &str) -> Option<&'a ExprValue> {
        match self {
            Self::Map(map) => map.get(name),
            Self::Dense(_) | Self::DenseGen(_, _, _) => {
                let &idx = compiled.var_index.get(name)?;
                self.get_by_idx(compiled, idx)
            }
        }
    }
}

pub struct ProjectEvalEnv<'a> {
    pub compiled: &'a CompiledProject,
    pub tctx: TrackSampleCtx,
    pub stage: Option<StageLayout>,
    pub viewport_aspect: f64,
    pub rule_snap: &'a RuleEvalSnapshot,
    pub var_values: VarLookup<'a>,
    pub node_poses: PoseView<'a>,
    pub self_idx: Option<usize>,
    pub parent_idx: Option<usize>,
    pub base_pose: Option<&'a EvaluatedNodePose>,
    pub anim_value: Option<ExprValue>,
    pub auto_progress: Option<f64>,
    pub hit_space: Option<Mat2D>,
}

impl<'a> ProjectEvalEnv<'a> {
    fn resolve_space_matrix(
        &self,
        space: Option<&str>,
        default_space: Mat2D,
    ) -> Result<Mat2D, String> {
        match space {
            None => Ok(default_space),
            Some("stage") => Ok(Mat2D::IDENTITY),
            Some("self") => {
                let idx = self
                    .self_idx
                    .ok_or("`self` space unavailable in this context")?;
                let pose = self
                    .node_poses
                    .get(idx)
                    .ok_or("`self` pose not yet evaluated")?;
                Ok(pose.world)
            }
            Some("hit") => self
                .hit_space
                .ok_or_else(|| "`hit` space is only valid in hit context".to_string()),
            Some(nid) => {
                let &idx = self
                    .compiled
                    .node_index
                    .get(nid)
                    .ok_or_else(|| format!("unknown space node `{nid}`"))?;
                let pose = self
                    .node_poses
                    .get(idx)
                    .ok_or_else(|| format!("node `{nid}` pose not yet evaluated"))?;
                Ok(pose.world)
            }
        }
    }
}

impl<'a> ExprEnv for ProjectEvalEnv<'a> {
    fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String> {
        match segs[0].as_str() {
            "beat" => Ok(ExprValue::Number(self.tctx.beat)),
            "second" => Ok(ExprValue::Number(self.tctx.second)),
            "deltaBeat" => Ok(ExprValue::Number(self.tctx.delta_beat)),
            "distance" => Ok(ExprValue::Number(self.tctx.distance)),
            "index" => Ok(ExprValue::Number(self.tctx.index)),
            "progress" => Ok(ExprValue::Number(self.tctx.progress)),
            "baseScore" => Ok(ExprValue::Int(self.rule_snap.base_score)),
            "chartScore" => Ok(ExprValue::Int(self.rule_snap.chart_score)),
            "autoProgress" => {
                let p = self
                    .auto_progress
                    .ok_or("`autoProgress` is only available inside media playback.progress")?;
                Ok(ExprValue::Number(p))
            }
            "value" => {
                let v = self
                    .anim_value
                    .as_ref()
                    .ok_or("`value` is only available inside animator ops")?;
                apply_swizzle_val(v, &segs[1..])
            }
            "viewport" => Ok(ExprValue::Ratio(self.viewport_aspect)),
            "stage" => {
                let st = self
                    .stage
                    .ok_or("`stage` is not yet solved in this phase")?;
                match segs[1].as_str() {
                    "width" => Ok(ExprValue::Number(st.stage_du[0])),
                    "height" => Ok(ExprValue::Number(st.stage_du[1])),
                    other => Err(format!("unknown stage.{other}")),
                }
            }
            "mode" => {
                let name = segs[1].as_str();
                if self.rule_snap.rule_mode {
                    return Err(format!("`mode.{name}` cannot be read in rule context"));
                }
                if name == "comboTint" {
                    Ok(ExprValue::Color(self.rule_snap.combo_tint))
                } else if let Some(val) = self.rule_snap.mode_vars.get(name) {
                    Ok(val.clone())
                } else {
                    Err(format!("unknown mode property `mode.{name}`"))
                }
            }
            "event" => {
                let g = self
                    .rule_snap
                    .event_grade
                    .clone()
                    .ok_or("`event.grade` is only available inside `judged` hooks")?;
                Ok(ExprValue::Grade(g))
            }
            "state" => {
                let name = &segs[1];
                match self.rule_snap.state.get(name) {
                    Some(StateValue::Int(i)) => Ok(ExprValue::Int(*i)),
                    Some(StateValue::Bool(b)) => Ok(ExprValue::Bool(*b)),
                    None => Err(format!("unknown state `{name}`")),
                }
            }
            "signal" => {
                if self.rule_snap.rule_mode {
                    return Err("visual signals cannot be read in rule context".to_string());
                }
                let name = &segs[1];
                let snap = self
                    .rule_snap
                    .signals
                    .get(name)
                    .copied()
                    .unwrap_or_default();
                match segs[2].as_str() {
                    "seen" => Ok(ExprValue::Bool(snap.count > 0)),
                    "count" => Ok(ExprValue::Int(snap.count)),
                    "age" => {
                        let age = match snap.last_time_sec {
                            Some(t0) if snap.count > 0 => (self.tctx.second - t0).max(0.0),
                            _ => 0.0,
                        };
                        Ok(ExprValue::Number(age))
                    }
                    other => Err(format!("unknown signal property `{other}`")),
                }
            }
            "vars" => {
                let v = self
                    .var_values
                    .get_by_name(self.compiled, &segs[1])
                    .ok_or_else(|| format!("var `{}` is not available in this phase", segs[1]))?;
                apply_swizzle_val(v, &segs[2..])
            }
            "asset" => {
                let aid = &segs[1];
                if !self.compiled.project.assets.contains_key(aid) {
                    return Err(format!("unknown asset `{aid}`"));
                }
                Ok(ExprValue::Asset(aid.clone()))
            }
            "shapes" => {
                let s = self.compiled.eval_shape_by_id(&segs[1], &self.tctx, self)?;
                Ok(ExprValue::Shape(s))
            }
            "node" => {
                let nid = &segs[1];
                let &idx = self
                    .compiled
                    .node_index
                    .get(nid)
                    .ok_or_else(|| format!("unknown node `{nid}`"))?;
                let pose = self
                    .node_poses
                    .get(idx)
                    .ok_or_else(|| format!("node `{nid}` not yet evaluated"))?;
                read_pose_path(pose, &segs[2..])
            }
            "self" => {
                let idx = self.self_idx.ok_or("`self` unavailable in this context")?;
                let pose = self.node_poses.get(idx).ok_or("`self` not yet evaluated")?;
                read_pose_path(pose, &segs[1..])
            }
            "parent" => {
                if let Some(pidx) = self.parent_idx {
                    let pose = self
                        .node_poses
                        .get(pidx)
                        .ok_or("`parent` not yet evaluated")?;
                    read_pose_path(pose, &segs[1..])
                } else {
                    // Identity stage parent
                    let identity_pose = EvaluatedNodePose {
                        idx: usize::MAX,
                        transform: EvaluatedTransform::default(),
                        landing: Mat2D::IDENTITY,
                        world: Mat2D::IDENTITY,
                        world_pivot: [0.0, 0.0],
                        world_rotation: 0.0,
                        look_offset: [0.0, 0.0],
                        look_rotation: 0.0,
                        look_scale: [1.0, 1.0],
                        z_index: 0.0,
                        visible: true,
                        opacity: 1.0,
                        tint: LinearColor::WHITE,
                        note_distance: 0.0,
                        note_delta_beat: 0.0,
                    };
                    read_pose_path(&identity_pose, &segs[1..])
                }
            }
            "base" => {
                let pose = self
                    .base_pose
                    .ok_or("`base` is only available inside animator ops/selectors")?;
                read_pose_path(pose, &segs[1..])
            }
            other => Err(format!("unknown path root `{other}`")),
        }
    }

    #[inline]
    fn resolve_fast(&self, path: ResolvedPath) -> Result<ExprValue, String> {
        match path {
            ResolvedPath::Beat => Ok(ExprValue::Number(self.tctx.beat)),
            ResolvedPath::Second => Ok(ExprValue::Number(self.tctx.second)),
            ResolvedPath::DeltaBeat => Ok(ExprValue::Number(self.tctx.delta_beat)),
            ResolvedPath::Distance => Ok(ExprValue::Number(self.tctx.distance)),
            ResolvedPath::Index => Ok(ExprValue::Number(self.tctx.index)),
            ResolvedPath::Progress => Ok(ExprValue::Number(self.tctx.progress)),
            ResolvedPath::BaseScore => Ok(ExprValue::Int(self.rule_snap.base_score)),
            ResolvedPath::ChartScore => Ok(ExprValue::Int(self.rule_snap.chart_score)),
            ResolvedPath::AutoProgress => {
                let p = self
                    .auto_progress
                    .ok_or("`autoProgress` is only available inside media playback.progress")?;
                Ok(ExprValue::Number(p))
            }
            ResolvedPath::Viewport => Ok(ExprValue::Ratio(self.viewport_aspect)),
            ResolvedPath::StageWidth => {
                let st = self
                    .stage
                    .ok_or("`stage` is not yet solved in this phase")?;
                Ok(ExprValue::Number(st.stage_du[0]))
            }
            ResolvedPath::StageHeight => {
                let st = self
                    .stage
                    .ok_or("`stage` is not yet solved in this phase")?;
                Ok(ExprValue::Number(st.stage_du[1]))
            }
            ResolvedPath::ModeComboTint => {
                if self.rule_snap.rule_mode {
                    return Err("`mode.comboTint` cannot be read in rule context".to_string());
                }
                Ok(ExprValue::Color(self.rule_snap.combo_tint))
            }
            ResolvedPath::Var(idx) => {
                let v = self
                    .var_values
                    .get_by_idx(self.compiled, idx)
                    .ok_or_else(|| "var is not available in this phase".to_string())?;
                Ok(v.clone())
            }
            ResolvedPath::VarSwizzle(idx, sw) => {
                let v = self
                    .var_values
                    .get_by_idx(self.compiled, idx)
                    .ok_or_else(|| "var is not available in this phase".to_string())?;
                let vec = v.as_vec2()?;
                Ok(ExprValue::Number(if sw == 0 { vec[0] } else { vec[1] }))
            }
        }
    }

    #[inline]
    fn resolve_fast_f64(&self, path: ResolvedPath) -> Result<f64, String> {
        match path {
            ResolvedPath::Beat => Ok(self.tctx.beat),
            ResolvedPath::Second => Ok(self.tctx.second),
            ResolvedPath::DeltaBeat => Ok(self.tctx.delta_beat),
            ResolvedPath::Distance => Ok(self.tctx.distance),
            ResolvedPath::Index => Ok(self.tctx.index),
            ResolvedPath::Progress => Ok(self.tctx.progress),
            ResolvedPath::BaseScore => Ok(self.rule_snap.base_score as f64),
            ResolvedPath::ChartScore => Ok(self.rule_snap.chart_score as f64),
            ResolvedPath::AutoProgress => self.auto_progress.ok_or_else(|| {
                "`autoProgress` is only available inside media playback.progress".to_string()
            }),
            ResolvedPath::Viewport => Ok(self.viewport_aspect),
            ResolvedPath::StageWidth => Ok(self
                .stage
                .ok_or("`stage` is not yet solved in this phase")?
                .stage_du[0]),
            ResolvedPath::StageHeight => Ok(self
                .stage
                .ok_or("`stage` is not yet solved in this phase")?
                .stage_du[1]),
            ResolvedPath::Var(idx) => {
                let v = self
                    .var_values
                    .get_by_idx(self.compiled, idx)
                    .ok_or_else(|| "var is not available in this phase".to_string())?;
                v.as_number()
            }
            ResolvedPath::VarSwizzle(idx, sw) => {
                let v = self
                    .var_values
                    .get_by_idx(self.compiled, idx)
                    .ok_or_else(|| "var is not available in this phase".to_string())?;
                let vec = v.as_vec2()?;
                Ok(if sw == 0 { vec[0] } else { vec[1] })
            }
            ResolvedPath::ModeComboTint => self.resolve_fast(path)?.as_number(),
        }
    }

    fn resolve_path_shape(&self, shape_name: &str) -> Result<Arc<EvalPath>, String> {
        self.compiled.eval_path_by_id(shape_name, &self.tctx, self)
    }
}

fn apply_swizzle_val(val: &ExprValue, rest: &[String]) -> Result<ExprValue, String> {
    if rest.is_empty() {
        return Ok(val.clone());
    }
    if rest.len() == 1 {
        let v = val.as_vec2()?;
        return match rest[0].as_str() {
            "x" => Ok(ExprValue::Number(v[0])),
            "y" => Ok(ExprValue::Number(v[1])),
            other => Err(format!("unknown swizzle `.{other}`")),
        };
    }
    Err(format!("invalid swizzle `{}`", rest.join(".")))
}

fn read_pose_path(pose: &EvaluatedNodePose, segs: &[String]) -> Result<ExprValue, String> {
    let parts: Vec<&str> = segs.iter().map(String::as_str).collect();
    match parts.as_slice() {
        ["world"] => Ok(ExprValue::Mat2D(pose.world)),
        ["worldPivot"] => Ok(ExprValue::Vec2(pose.world_pivot)),
        ["worldPivot", "x"] => Ok(ExprValue::Number(pose.world_pivot[0])),
        ["worldPivot", "y"] => Ok(ExprValue::Number(pose.world_pivot[1])),
        ["worldRotation"] => Ok(ExprValue::Number(pose.world_rotation)),
        ["zIndex"] => Ok(ExprValue::Number(pose.z_index)),
        ["visible"] => Ok(ExprValue::Bool(pose.visible)),
        ["opacity"] => Ok(ExprValue::Number(pose.opacity)),
        ["tint"] => Ok(ExprValue::Color(pose.tint)),
        ["transform", "position"] => Ok(ExprValue::Vec2(pose.transform.position)),
        ["transform", "position", "x"] => Ok(ExprValue::Number(pose.transform.position[0])),
        ["transform", "position", "y"] => Ok(ExprValue::Number(pose.transform.position[1])),
        ["transform", "rotation"] => Ok(ExprValue::Number(pose.transform.rotation)),
        ["transform", "scale"] => Ok(ExprValue::Vec2(pose.transform.scale)),
        ["transform", "scale", "x"] => Ok(ExprValue::Number(pose.transform.scale[0])),
        ["transform", "scale", "y"] => Ok(ExprValue::Number(pose.transform.scale[1])),
        ["transform", "anchor"] => Ok(ExprValue::Vec2(pose.transform.anchor)),
        ["transform", "anchor", "x"] => Ok(ExprValue::Number(pose.transform.anchor[0])),
        ["transform", "anchor", "y"] => Ok(ExprValue::Number(pose.transform.anchor[1])),
        ["transform", "skewX"] => Ok(ExprValue::Number(pose.transform.skew_x)),
        ["look", "offset"] => Ok(ExprValue::Vec2(pose.look_offset)),
        ["look", "offset", "x"] => Ok(ExprValue::Number(pose.look_offset[0])),
        ["look", "offset", "y"] => Ok(ExprValue::Number(pose.look_offset[1])),
        ["look", "rotation"] => Ok(ExprValue::Number(pose.look_rotation)),
        ["look", "scale"] => Ok(ExprValue::Vec2(pose.look_scale)),
        ["look", "scale", "x"] => Ok(ExprValue::Number(pose.look_scale[0])),
        ["look", "scale", "y"] => Ok(ExprValue::Number(pose.look_scale[1])),
        _ => Err(format!("unknown node property `{}`", segs.join("."))),
    }
}

fn eval_bool_source(
    s: &CompiledSource<bool>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<bool, String> {
    match s {
        CompiledSource::Const(b) => Ok(*b),
        CompiledSource::Track(t) => Ok(t.eval_discrete(tctx.domain_value(t.over))),
        CompiledSource::Expr(e) => eval_expr_bool(e, env),
    }
}

pub fn eval_int_source(
    s: &CompiledSource<i64>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<i64, String> {
    match s {
        CompiledSource::Const(i) => Ok(*i),
        CompiledSource::Track(t) => Ok(t.eval_discrete(tctx.domain_value(t.over))),
        CompiledSource::Expr(e) => eval_expr(e, env)?.as_int(),
    }
}

pub fn eval_text_source(
    s: &CompiledSource<String>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<String, String> {
    match s {
        CompiledSource::Const(v) => Ok(v.clone()),
        CompiledSource::Track(t) => Ok(t.eval_discrete(tctx.domain_value(t.over))),
        CompiledSource::Expr(e) => eval_expr(e, env)?.as_text().map(ToString::to_string),
    }
}

pub fn eval_asset_source(
    s: &CompiledSource<String>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<String, String> {
    match s {
        CompiledSource::Const(v) => Ok(v.clone()),
        CompiledSource::Track(t) => Ok(t.eval_discrete(tctx.domain_value(t.over))),
        CompiledSource::Expr(e) => eval_expr(e, env)?.as_asset().map(ToString::to_string),
    }
}

pub fn eval_nullable_asset_source(
    s: &CompiledSource<Option<String>>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<Option<String>, String> {
    match s {
        CompiledSource::Const(v) => Ok(v.clone()),
        CompiledSource::Track(t) => Ok(t.eval_discrete(tctx.domain_value(t.over))),
        CompiledSource::Expr(e) => eval_expr(e, env)?
            .as_asset()
            .map(|id| Some(id.to_string())),
    }
}

fn eval_region_source_with_env(
    src: &CompiledSource<RegionLiteral>,
    default_space: Mat2D,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
) -> Result<Arc<EvalRegion>, String> {
    match src {
        CompiledSource::Const(lit) => {
            let shape = env.compiled.eval_shape_by_id(&lit.shape, tctx, env)?;
            let space_mat = env.resolve_space_matrix(lit.space.as_deref(), default_space)?;
            Ok(Arc::new(EvalRegion::place(shape, space_mat)))
        }
        CompiledSource::Track(t) => {
            let lit = t.eval_discrete(tctx.domain_value(t.over));
            let shape = env.compiled.eval_shape_by_id(&lit.shape, tctx, env)?;
            let space_mat = env.resolve_space_matrix(lit.space.as_deref(), default_space)?;
            Ok(Arc::new(EvalRegion::place(shape, space_mat)))
        }
        CompiledSource::Expr(e) => eval_expr(e, env)?.as_region(),
    }
}

fn eval_compiled_ratios(
    ratios: &CompiledRatios,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<Vec<f64>, String> {
    match ratios {
        CompiledRatios::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let r = eval_num_source(item, tctx, env, false)?;
                if !r.is_finite() || r <= 0.0 {
                    return Err(format!("invalid ratio {r}"));
                }
                out.push(r);
            }
            Ok(out)
        }
        CompiledRatios::Expr(e) => eval_expr(e, env)?.as_ratios(),
        CompiledRatios::Track(t) => Ok(eval_discrete_track(t, tctx.domain_value(t.over))),
    }
}

fn eval_typed_prop(
    prop: &CompiledTypedProperty,
    tctx: &TrackSampleCtx,
    env: &ProjectEvalEnv<'_>,
    default_region_space: Option<Mat2D>,
) -> Result<ExprValue, String> {
    match prop {
        CompiledTypedProperty::Number(p) => Ok(ExprValue::Number(p.eval(tctx, env)?)),
        CompiledTypedProperty::Vec2(p) => Ok(ExprValue::Vec2(p.eval(tctx, env)?)),
        CompiledTypedProperty::Vec3(_) | CompiledTypedProperty::Vec4(_) => {
            Err("vec3/vec4 properties are shader-only parameters".to_string())
        }
        CompiledTypedProperty::Color(p) => Ok(ExprValue::Color(p.eval(tctx, env)?)),
        CompiledTypedProperty::Int(p) => Ok(ExprValue::Int(eval_int_source(p, tctx, env)?)),
        CompiledTypedProperty::Bool(p) => Ok(ExprValue::Bool(eval_bool_source(p, tctx, env)?)),
        CompiledTypedProperty::Text(p) => Ok(ExprValue::Text(eval_text_source(p, tctx, env)?)),
        CompiledTypedProperty::Asset(p) => Ok(ExprValue::Asset(eval_asset_source(p, tctx, env)?)),
        CompiledTypedProperty::Region(p) => Ok(ExprValue::Region(eval_region_source_with_env(
            p,
            default_region_space.unwrap_or(Mat2D::IDENTITY),
            tctx,
            env,
        )?)),
        CompiledTypedProperty::Ratio(p) => {
            let r = eval_num_source(p, tctx, env, false)?;
            if !r.is_finite() || r <= 0.0 {
                return Err(format!("ratio must be positive, got {r}"));
            }
            Ok(ExprValue::Ratio(r))
        }
        CompiledTypedProperty::Ratios(p) => {
            Ok(ExprValue::Ratios(eval_compiled_ratios(p, tctx, env)?))
        }
    }
}

fn read_animator_channel(pose: &EvaluatedNodePose, ch: &str) -> Result<ExprValue, String> {
    match ch {
        "transform.position" => Ok(ExprValue::Vec2(pose.transform.position)),
        "transform.rotation" => Ok(ExprValue::Number(pose.transform.rotation)),
        "transform.scale" => Ok(ExprValue::Vec2(pose.transform.scale)),
        "transform.anchor" => Ok(ExprValue::Vec2(pose.transform.anchor)),
        "transform.skewX" => Ok(ExprValue::Number(pose.transform.skew_x)),
        "look.offset" => Ok(ExprValue::Vec2(pose.look_offset)),
        "look.rotation" => Ok(ExprValue::Number(pose.look_rotation)),
        "look.scale" => Ok(ExprValue::Vec2(pose.look_scale)),
        "zIndex" => Ok(ExprValue::Number(pose.z_index)),
        "visible" => Ok(ExprValue::Bool(pose.visible)),
        "opacity" => Ok(ExprValue::Number(pose.opacity)),
        "tint" => Ok(ExprValue::Color(pose.tint)),
        other => Err(format!("unsupported animator channel `{other}`")),
    }
}

fn write_animator_channel(
    pose: &mut EvaluatedNodePose,
    ch: &str,
    val: ExprValue,
) -> Result<(), String> {
    match ch {
        "transform.position" => pose.transform.position = val.as_vec2()?,
        "transform.rotation" => pose.transform.rotation = val.as_number()?,
        "transform.scale" => pose.transform.scale = val.as_vec2()?,
        "transform.anchor" => pose.transform.anchor = val.as_vec2()?,
        "transform.skewX" => pose.transform.skew_x = val.as_number()?,
        "look.offset" => pose.look_offset = val.as_vec2()?,
        "look.rotation" => pose.look_rotation = val.as_number()?,
        "look.scale" => pose.look_scale = val.as_vec2()?,
        "zIndex" => pose.z_index = val.as_number()?,
        "visible" => pose.visible = val.as_bool()?,
        "opacity" => pose.opacity = val.as_number()?.clamp(0.0, 1.0),
        "tint" => pose.tint = val.as_color()?.clamped(),
        other => return Err(format!("unsupported animator channel `{other}`")),
    }
    Ok(())
}

fn apply_animator_op(
    op: crate::ast::LayerOp,
    cur: ExprValue,
    operand: ExprValue,
    weight: f64,
) -> Result<ExprValue, String> {
    match (&cur, &operand) {
        (ExprValue::Number(v), ExprValue::Number(a)) => {
            Ok(ExprValue::Number(blend_scalar(op, *v, *a, weight)))
        }
        (ExprValue::Vec2(v), ExprValue::Vec2(a)) => {
            Ok(ExprValue::Vec2(blend_vec2(op, *v, *a, weight)))
        }
        (ExprValue::Color(v), ExprValue::Color(a)) => {
            Ok(ExprValue::Color(blend_color(op, *v, *a, weight)))
        }
        (ExprValue::Bool(_), ExprValue::Bool(_)) => {
            if op != crate::ast::LayerOp::Replace {
                return Err("discrete channel only supports `replace` op".to_string());
            }
            Ok(if weight >= 0.5 { operand } else { cur })
        }
        _ => Err(format!(
            "animator op type mismatch: channel is {}, operand is {}",
            cur.kind_name(),
            operand.kind_name()
        )),
    }
}

fn recompute_node_world(
    cn: &CompiledNode,
    pose: &mut EvaluatedNodePose,
    parent_world: Mat2D,
    parent_rot: f64,
) -> Result<(), String> {
    let tf = &mut pose.transform;
    tf.local = Mat2D::from_transform(tf.position, tf.rotation, tf.scale, tf.anchor, tf.skew_x)?;
    if cn.note.is_some() {
        let landing = parent_world.mul(Mat2D::translation(tf.position[0], tf.position[1]));
        let kx = Mat2D::skew_x_deg(tf.skew_x).ok_or("undefined tan(skewX)")?;
        pose.landing = landing;
        pose.world = landing
            .mul(Mat2D::translation(
                pose.look_offset[0],
                pose.look_offset[1] - pose.note_distance,
            ))
            .mul(Mat2D::rotation_deg(tf.rotation + pose.look_rotation))
            .mul(kx)
            .mul(Mat2D::scale(
                tf.scale[0] * pose.look_scale[0],
                tf.scale[1] * pose.look_scale[1],
            ))
            .mul(Mat2D::translation(-tf.anchor[0], -tf.anchor[1]));
    } else {
        pose.world = parent_world.mul(tf.local);
        pose.landing = pose.world;
    }
    pose.world_pivot = pose.world.transform_point(tf.anchor);
    pose.world_rotation = parent_rot + tf.rotation;
    Ok(())
}

// ============================================================================
// Validation & Pre-Integration Helpers
// ============================================================================

fn topo_sort_parents(
    nodes: &[NodeSpec],
    parents: &[Option<usize>],
) -> Result<Vec<usize>, Diagnostic> {
    let n = nodes.len();
    let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
    let mut order = Vec::with_capacity(n);

    fn dfs(
        u: usize,
        nodes: &[NodeSpec],
        parents: &[Option<usize>],
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), Diagnostic> {
        state[u] = 1;
        if let Some(p) = parents[u] {
            if state[p] == 1 {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/nodes/{u}/parent"),
                    format!("parent cycle detected involving node `{}`", nodes[u].id),
                )
                .with_id(&nodes[u].id));
            }
            if state[p] == 0 {
                dfs(p, nodes, parents, state, order)?;
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }

    for i in 0..n {
        if state[i] == 0 {
            dfs(i, nodes, parents, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn validate_shapes(shapes: &BTreeMap<String, ShapeSpec>) -> Result<(), Diagnostic> {
    let mut state: HashMap<&str, u8> = HashMap::new();

    fn visit<'a>(
        id: &'a str,
        shapes: &'a BTreeMap<String, ShapeSpec>,
        state: &mut HashMap<&'a str, u8>,
    ) -> Result<(), Diagnostic> {
        if let Some(&s) = state.get(id) {
            if s == 1 {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/shapes/{id}"),
                    format!("shape cycle detected involving `{id}`"),
                )
                .with_id(id));
            }
            return Ok(());
        }
        state.insert(id, 1);
        let spec = shapes.get(id).ok_or_else(|| {
            Diagnostic::error(
                DiagnosticStage::Semantic,
                format!("/shapes/{id}"),
                format!("unknown shape `{id}`"),
            )
        })?;
        match &spec.kind {
            ShapeKindSpec::Use { source } => {
                if !shapes.contains_key(source) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/shapes/{id}/source"),
                        format!("unknown shape `{source}`"),
                    ));
                }
                visit(source, shapes, state)?;
            }
            ShapeKindSpec::StrokePath { path, .. } => {
                if !resolves_to_path(path, shapes, &mut HashSet::new()) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/shapes/{id}/path"),
                        format!("strokePath target `{path}` must resolve to a `path` shape"),
                    ));
                }
                visit(path, shapes, state)?;
            }
            ShapeKindSpec::Union { inputs }
            | ShapeKindSpec::Intersect { inputs }
            | ShapeKindSpec::Subtract { inputs }
            | ShapeKindSpec::Xor { inputs } => {
                for inp in inputs {
                    if !shapes.contains_key(inp) {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/shapes/{id}/inputs"),
                            format!("unknown shape `{inp}`"),
                        ));
                    }
                    visit(inp, shapes, state)?;
                }
            }
            _ => {}
        }
        state.insert(id, 2);
        Ok(())
    }

    for id in shapes.keys() {
        visit(id, shapes, &mut state)?;
    }
    Ok(())
}

fn resolves_to_path<'a>(
    id: &'a str,
    shapes: &'a BTreeMap<String, ShapeSpec>,
    seen: &mut HashSet<&'a str>,
) -> bool {
    if !seen.insert(id) {
        return false;
    }
    match shapes.get(id).map(|s| &s.kind) {
        Some(ShapeKindSpec::Path { .. }) => true,
        Some(ShapeKindSpec::Use { source }) => resolves_to_path(source, shapes, seen),
        _ => false,
    }
}

fn validate_masks(
    nodes: &[NodeSpec],
    node_index: &HashMap<String, usize>,
) -> Result<(), Diagnostic> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for (mi, m) in n.masks.iter().enumerate() {
            if let MaskSpec::Alpha { source, .. } | MaskSpec::Luma { source, .. } = m {
                let Some(&src_idx) = node_index.get(source) else {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/masks/{mi}/source"),
                        format!("mask references unknown node `{source}`"),
                    ));
                };
                if matches!(nodes[src_idx].kind, NodeKindSpec::Group) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/masks/{mi}/source"),
                        format!("mask source `{source}` must be a drawable node, not `group`"),
                    ));
                }
                adj[i].push(src_idx);
            }
        }
    }
    let mut state = vec![0u8; nodes.len()];
    fn dfs(
        u: usize,
        adj: &[Vec<usize>],
        nodes: &[NodeSpec],
        state: &mut [u8],
    ) -> Result<(), Diagnostic> {
        state[u] = 1;
        for &v in &adj[u] {
            if state[v] == 1 {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/nodes/{u}/masks"),
                    format!("mask dependency cycle involving `{}`", nodes[u].id),
                ));
            }
            if state[v] == 0 {
                dfs(v, adj, nodes, state)?;
            }
        }
        state[u] = 2;
        Ok(())
    }
    for i in 0..nodes.len() {
        if state[i] == 0 {
            dfs(i, &adj, nodes, &mut state)?;
        }
    }
    Ok(())
}

fn topo_sort_vars(deps: &BTreeMap<String, ExprDeps>) -> Result<Vec<String>, Diagnostic> {
    let mut state: HashMap<&str, u8> = HashMap::new();
    let mut order = Vec::with_capacity(deps.len());

    fn dfs<'a>(
        u: &'a str,
        deps: &'a BTreeMap<String, ExprDeps>,
        state: &mut HashMap<&'a str, u8>,
        order: &mut Vec<String>,
    ) -> Result<(), Diagnostic> {
        state.insert(u, 1);
        if let Some(d) = deps.get(u) {
            for v in &d.vars {
                match state.get(v.as_str()).copied() {
                    Some(1) => {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/vars/{u}"),
                            format!("variable cycle detected involving `{u}` and `{v}`"),
                        ));
                    }
                    Some(2) => {}
                    _ => dfs(v, deps, state, order)?,
                }
            }
        }
        state.insert(u, 2);
        order.push(u.to_string());
        Ok(())
    }

    for k in deps.keys() {
        if !state.contains_key(k.as_str()) {
            dfs(k, deps, &mut state, &mut order)?;
        }
    }
    Ok(order)
}

fn validate_stage_deps(
    deps: &ExprDeps,
    var_tainted_by_signal: &HashSet<String>,
    ptr: &str,
) -> Result<(), Diagnostic> {
    if deps.uses_stage {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "stage aspect expressions cannot read `stage.width` or `stage.height`",
        ));
    }
    if !deps.nodes.is_empty() || !deps.self_props.is_empty() || !deps.parent_props.is_empty() {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "stage aspect expressions cannot read node transforms",
        ));
    }
    if !deps.signals.is_empty() || deps.vars.iter().any(|v| var_tainted_by_signal.contains(v)) {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "stage aspect expressions cannot depend on visual signals",
        ));
    }
    Ok(())
}

fn validate_node_kind_refs(
    n: &NodeSpec,
    i: usize,
    project: &PzcProject,
    schema: &dyn PzcModeSchema,
    node_index: &HashMap<String, usize>,
    signal_names: &BTreeSet<String>,
    _timeline: &PhizoneTimeline,
) -> Result<(), Diagnostic> {
    let ptr = format!("/nodes/{i}");
    match &n.kind {
        NodeKindSpec::Image { source, .. } => {
            match project.assets.get(source) {
                Some(a) if a.kind == AssetKind::Image => {}
                Some(_) => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("asset `{source}` must have kind `image`"),
                    ));
                }
                None => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("unknown image asset `{source}`"),
                    ));
                }
            }
        }
        NodeKindSpec::Sprite {
            source, playback, ..
        } => {
            match project.assets.get(source) {
                Some(a) if a.kind == AssetKind::Image => {}
                Some(_) => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("asset `{source}` must have kind `image`"),
                    ));
                }
                None => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("unknown image asset `{source}`"),
                    ));
                }
            }
            if let Some(p) = &playback.progress {
                let d = collect_p_number_deps(p, &format!("{ptr}/playback/progress"))?;
                validate_expr_refs(
                    &d,
                    project,
                    schema,
                    node_index,
                    signal_names,
                    &format!("{ptr}/playback/progress"),
                    false,
                    false,
                    true,
                )?;
            }
        }
        NodeKindSpec::Video {
            source, playback, ..
        } => {
            match project.assets.get(source) {
                Some(a) if a.kind == AssetKind::Video => {}
                Some(_) => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("asset `{source}` must have kind `video`"),
                    ));
                }
                None => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/source"),
                        format!("unknown video asset `{source}`"),
                    ));
                }
            }
            if let Some(p) = &playback.progress {
                let d = collect_p_number_deps(p, &format!("{ptr}/playback/progress"))?;
                validate_expr_refs(
                    &d,
                    project,
                schema,
                    node_index,
                    signal_names,
                    &format!("{ptr}/playback/progress"),
                    false,
                    false,
                    true,
                )?;
            }
        }
        NodeKindSpec::Text {
            style, runs, path, ..
        } => {
            if let Some(p) = path
                && !resolves_to_path(&p.shape, &project.shapes, &mut HashSet::new())
            {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/path/shape"),
                    format!("text.path `{}` must resolve to a `path` shape", p.shape),
                ));
            }
            validate_text_style_refs(
                style,
                &format!("{ptr}/style"),
                project,
                schema,
                node_index,
                signal_names,
            )?;
            for (ri, run) in runs.iter().enumerate() {
                validate_text_style_refs(
                    &run.style,
                    &format!("{ptr}/runs/{ri}/style"),
                    project,
                    schema,
                    node_index,
                    signal_names,
                )?;
            }
        }
        NodeKindSpec::Shape { geometry, .. } => {
            let d = collect_source_deps_region(geometry, &format!("{ptr}/geometry"))?;
            validate_expr_refs(
                &d,
                project,
                schema,
                node_index,
                signal_names,
                &format!("{ptr}/geometry"),
                false,
                false,
                false,
            )?;
            if let Source::Const(r) = geometry {
                if !project.shapes.contains_key(&r.shape) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/geometry/shape"),
                        format!("unknown shape `{}`", r.shape),
                    ));
                }
                if let Some(sp) = &r.space
                    && sp != "self"
                    && sp != "stage"
                    && !node_index.contains_key(sp)
                {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/geometry/space"),
                        format!("unknown space node `{sp}`"),
                    ));
                }
            }
        }
        _ => {}
    }

    if let NodeKindSpec::Sprite { playback, .. } = &n.kind
        && let Some(p) = &playback.progress
    {
        let d = collect_p_number_deps(p, &format!("{ptr}/playback/progress"))?;
        validate_expr_refs(
            &d,
            project,
                schema,
            node_index,
            signal_names,
            &format!("{ptr}/playback/progress"),
            false,
            false,
            true,
        )?;
    }
    Ok(())
}

fn validate_adjustment_ranges(
    nodes: &[NodeSpec],
    compiled: &[CompiledNode],
) -> Result<(), Diagnostic> {
    let mut adjs: Vec<(usize, [f64; 2], Option<i64>, Option<i64>)> = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if let NodeKindSpec::Adjustment { range: Some(r) } = n.kind {
            adjs.push((i, r, compiled[i].start_ns, compiled[i].end_ns));
        }
    }
    for a in 0..adjs.len() {
        for b in (a + 1)..adjs.len() {
            let (ia, [a0, a1], sa, ea) = adjs[a];
            let (ib, [b0, b1], sb, eb) = adjs[b];
            // Check if time intervals can overlap.
            let time_disjoint = match (ea, sb) {
                (Some(e), Some(s)) if e <= s => true,
                _ => match (eb, sa) {
                    (Some(e), Some(s)) if e <= s => true,
                    _ => false,
                },
            };
            if time_disjoint {
                continue;
            }
            // Partially crossing: overlap non-empty, neither equals nor nests inside the other.
            let disjoint = a1 <= b0 || b1 <= a0;
            let equal = a0 == b0 && a1 == b1;
            let a_in_b = a0 >= b0 && a1 <= b1;
            let b_in_a = b0 >= a0 && b1 <= a1;
            if !disjoint && !equal && !a_in_b && !b_in_a {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/nodes/{ib}/range"),
                    format!(
                        "adjustment `{}` range [{b0}, {b1}) partially crosses `{}` range [{a0}, {a1})",
                        nodes[ib].id, nodes[ia].id
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn resolve_animator_members(
    anim: &AnimatorSpec,
    nodes: &[NodeSpec],
    compiled: &[CompiledNode],
    node_index: &HashMap<String, usize>,
    ptr: &str,
) -> Result<Vec<(usize, usize)>, Diagnostic> {
    if let Some(ids) = &anim.target.ids {
        for id in ids {
            if !node_index.contains_key(id) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/target/ids"),
                    format!("animator targets unknown node `{id}`"),
                ));
            }
        }
    }

    let mut matched: Vec<usize> = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        if let Some(ids) = &anim.target.ids
            && !ids.iter().any(|id| id == &n.id)
        {
            continue;
        }
        if let Some(kind) = anim.target.kind
            && n.kind.tag() != kind
        {
            continue;
        }
        if let Some(tag) = &anim.target.tag
            && !n.tags.iter().any(|t| t == tag)
        {
            continue;
        }
        if let Some([b0, b1]) = anim.target.beats {
            let Some(note) = &compiled[i].note else {
                continue;
            };
            let in_range = match note.at_beat_exact {
                Some(b) => b >= b0 && b < b1,
                None => note.at_beat_f64 >= b0.as_f64() && note.at_beat_f64 < b1.as_f64(),
            };
            if !in_range {
                continue;
            }
        }
        matched.push(i);
    }

    // Sort by target time, target beat, stable ID (non-notes by declaration order).
    matched.sort_by(|&a, &b| match (&compiled[a].note, &compiled[b].note) {
        (Some(na), Some(nb)) => na
            .at_ns
            .cmp(&nb.at_ns)
            .then_with(|| na.at_beat_f64.total_cmp(&nb.at_beat_f64))
            .then_with(|| na.id.cmp(&nb.id)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.cmp(&b),
    });

    let mut out = Vec::with_capacity(matched.len());
    let mut cur_group = 0usize;
    for (pos, &idx) in matched.iter().enumerate() {
        if pos > 0 {
            let same_group = anim.group_by == AnimatorGroupBy::HitBeat
                && match (&compiled[matched[pos - 1]].note, &compiled[idx].note) {
                    (Some(pa), Some(pb)) => {
                        pa.at_ns == pb.at_ns && (pa.at_beat_f64 - pb.at_beat_f64).abs() <= 1e-12
                    }
                    _ => false,
                };
            if !same_group {
                cur_group += 1;
            }
        }
        out.push((idx, cur_group));
    }
    Ok(out)
}

fn preintegrate_scroll(
    sspec: &ScrollSpec,
    compiled_speed: &CompiledNumber,
    timeline: &PhizoneTimeline,
    compiled_vars: &BTreeMap<String, CompiledTypedProperty>,
    var_order: &[String],
    project: &PzcProject,
) -> Result<CompiledScroll, String> {
    let mut knots = Vec::new();
    collect_p_number_scroll_knots(&sspec.speed, sspec.unit, timeline, &mut knots);
    if knots.is_empty() {
        // Constant or expression without tracks: sample at 0 and 1 to check if constant, or across [0, 300] if expr.
        if matches!(sspec.speed, PNumber::Source(Source::Const(_))) {
            let v = match sspec.speed {
                PNumber::Source(Source::Const(c)) => c,
                _ => unreachable!(),
            };
            return Ok(CompiledScroll::constant(sspec.unit, v));
        }
        knots.push(0.0);
        knots.push(600.0);
    }

    let snap = RuleEvalSnapshot::initial_for(project);
    let empty_nodes: Vec<Option<EvaluatedNodePose>> = Vec::new();
    let _ = (compiled_vars, var_order);

    // Evaluate speed directly at u (in seconds or beats).
    CompiledScroll::compile_from_fn(sspec.unit, knots, |u, left_limit| {
        let (beat, second) = match sspec.unit {
            ScrollUnit::DuPerSecond => (
                timeline
                    .resolve_time_sec(
                        u,
                        if left_limit {
                            Continuity::Left
                        } else {
                            Continuity::Right
                        },
                    )
                    .beat,
                u,
            ),
            ScrollUnit::DuPerBeat => (u, timeline.beat_f64_to_sec(u)),
        };
        let tctx = TrackSampleCtx {
            beat,
            second,
            ..TrackSampleCtx::default()
        };
        let env = ScrollPureEnv {
            tctx,
            compiled_vars,
            var_order,
            snap: &snap,
            empty_nodes: &empty_nodes,
        };
        compiled_speed.eval_sided(&tctx, &env, left_limit)
    })
}

struct ScrollPureEnv<'a> {
    tctx: TrackSampleCtx,
    compiled_vars: &'a BTreeMap<String, CompiledTypedProperty>,
    var_order: &'a [String],
    snap: &'a RuleEvalSnapshot,
    empty_nodes: &'a [Option<EvaluatedNodePose>],
}

impl<'a> ExprEnv for ScrollPureEnv<'a> {
    fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String> {
        match segs[0].as_str() {
            "beat" => Ok(ExprValue::Number(self.tctx.beat)),
            "second" => Ok(ExprValue::Number(self.tctx.second)),
            "vars" => {
                let name = &segs[1];
                let Some(prop) = self.compiled_vars.get(name) else {
                    return Err(format!("unknown var `{name}`"));
                };
                let _ = (self.var_order, self.snap, self.empty_nodes);
                match prop {
                    CompiledTypedProperty::Number(n) => {
                        Ok(ExprValue::Number(n.eval(&self.tctx, self)?))
                    }
                    CompiledTypedProperty::Vec2(v) => {
                        let vec = v.eval(&self.tctx, self)?;
                        if segs.len() == 3 {
                            match segs[2].as_str() {
                                "x" => Ok(ExprValue::Number(vec[0])),
                                "y" => Ok(ExprValue::Number(vec[1])),
                                _ => Err("invalid swizzle".to_string()),
                            }
                        } else {
                            Ok(ExprValue::Vec2(vec))
                        }
                    }
                    _ => Err(format!("var `{name}` not usable in scroll speed")),
                }
            }
            other => Err(format!(
                "`{other}` not available during scroll pre-integration"
            )),
        }
    }

    fn resolve_path_shape(&self, _: &str) -> Result<Arc<EvalPath>, String> {
        Err("shapes not available in scroll speed".to_string())
    }
}

fn collect_p_number_scroll_knots(
    p: &PNumber,
    unit: ScrollUnit,
    timeline: &PhizoneTimeline,
    out: &mut Vec<f64>,
) {
    match p {
        PNumber::Source(Source::Track(t)) => {
            collect_track_knots_for_scroll(&t.keys, t.over, unit, timeline, out);
        }
        PNumber::Layered { base, layers } => {
            if let Source::Track(t) = base {
                collect_track_knots_for_scroll(&t.keys, t.over, unit, timeline, out);
            }
            for l in layers {
                if let Source::Track(t) = &l.value {
                    collect_track_knots_for_scroll(&t.keys, t.over, unit, timeline, out);
                }
                if let Some(Source::Track(t)) = &l.weight {
                    collect_track_knots_for_scroll(&t.keys, t.over, unit, timeline, out);
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_region_checked(
    r: &PRegion,
    ptr: &str,
    project: &PzcProject,
    schema: &dyn PzcModeSchema,
    node_index: &HashMap<String, usize>,
    signal_names: &BTreeSet<String>,
    var_tainted_by_signal: &HashSet<String>,
    forbid_signals: bool,
) -> Result<CompiledSource<RegionLiteral>, Diagnostic> {
    let d = collect_source_deps_region(r, ptr)?;
    if forbid_signals
        && (!d.signals.is_empty() || d.vars.iter().any(|v| var_tainted_by_signal.contains(v)))
    {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "rule/hit region cannot depend on visual signals",
        ));
    }
    validate_expr_refs(
        &d,
        project,
                schema,
        node_index,
        signal_names,
        ptr,
        false,
        false,
        false,
    )?;
    if let Source::Const(lit) = r {
        if !project.shapes.contains_key(&lit.shape) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                format!("{ptr}/shape"),
                format!("unknown shape `{}`", lit.shape),
            ));
        }
        if let Some(sp) = &lit.space
            && sp != "self"
            && sp != "stage"
            && sp != "hit"
            && !node_index.contains_key(sp)
        {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                format!("{ptr}/space"),
                format!("unknown space node `{sp}`"),
            ));
        }
    }
    CompiledSource::compile(r).map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, ptr, e))
}

#[allow(clippy::too_many_arguments)]
fn compile_command_val(
    v: &CommandValue,
    expect_int: bool,
    ptr: &str,
    project: &PzcProject,
    schema: &dyn PzcModeSchema,
    node_index: &HashMap<String, usize>,
    signal_names: &BTreeSet<String>,
    var_tainted_by_signal: &HashSet<String>,
    allow_event_grade: bool,
) -> Result<CompiledCommandValue, Diagnostic> {
    match v {
        CommandValue::Int(i) => {
            if !expect_int {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/value"),
                    "cannot assign int to boolean state",
                ));
            }
            Ok(CompiledCommandValue::Int(*i))
        }
        CommandValue::Bool(b) => {
            if expect_int {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/value"),
                    "cannot assign bool to integer state",
                ));
            }
            Ok(CompiledCommandValue::Bool(*b))
        }
        CommandValue::Expr(s) => {
            let vp = format!("{ptr}/value");
            let ast =
                parse_expr(s).map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &vp, e))?;
            let d = ExprDeps::collect(&ast)
                .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, &vp, e))?;
            if !d.signals.is_empty() || d.vars.iter().any(|v| var_tainted_by_signal.contains(v)) {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    &vp,
                    "hook command cannot read visual signals",
                ));
            }
            validate_expr_refs(
                &d,
                project,
                schema,
                node_index,
                signal_names,
                &vp,
                allow_event_grade,
                false,
                false,
            )?;
            Ok(CompiledCommandValue::Expr(ast))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_expr_refs(
    deps: &ExprDeps,
    project: &PzcProject,
    schema: &dyn PzcModeSchema,
    node_index: &HashMap<String, usize>,
    signal_names: &BTreeSet<String>,
    ptr: &str,
    allow_event_grade: bool,
    allow_animator: bool,
    allow_auto_progress: bool,
) -> Result<(), Diagnostic> {
    for mv in &deps.mode_vars {
        if schema.find_mode_var(mv).is_none() {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown mode variable `mode.{mv}` for mode `{}`", project.mode),
            ));
        }
    }
    for g in &deps.grades {
        if !schema.has_judge_grade(g) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown judgement grade `{g}` for mode `{}`", project.mode),
            ));
        }
    }
    if deps.uses_event_grade && !allow_event_grade {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "`event.grade` is only valid inside `judged` hooks",
        ));
    }
    if (deps.uses_value || !deps.base_props.is_empty()) && !allow_animator {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "`base`/`value` are only valid inside animators",
        ));
    }
    if deps.uses_auto_progress && !allow_auto_progress {
        return Err(Diagnostic::error(
            DiagnosticStage::Semantic,
            ptr,
            "`autoProgress` is only valid inside media playback.progress",
        ));
    }
    for v in &deps.vars {
        if !project.vars.contains_key(v) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown variable `vars.{v}`"),
            ));
        }
    }
    for a in &deps.assets {
        if !project.assets.contains_key(a) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown asset `asset.{a}`"),
            ));
        }
    }
    for s in &deps.shapes {
        if !project.shapes.contains_key(s) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown shape `shapes.{s}`"),
            ));
        }
    }
    for (nid, _) in &deps.nodes {
        if !node_index.contains_key(nid) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown node `node.{nid}`"),
            ));
        }
    }
    for st in &deps.states {
        if !project.rules.state.contains_key(st) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("unknown state `state.{st}`"),
            ));
        }
    }
    for sig in &deps.signals {
        if !signal_names.contains(sig) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                ptr,
                format!("signal `signal.{sig}` is never declared by any event or hook emit"),
            ));
        }
    }
    Ok(())
}

fn collect_expr_str_deps(s: &str, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let ast = parse_expr(s).map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, ptr, e))?;
    ExprDeps::collect(&ast).map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, ptr, e))
}

fn collect_source_deps_f64(s: &Source<f64>, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    match s {
        Source::Expr(e) => collect_expr_str_deps(e, ptr),
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_source_deps_bool(s: &Source<bool>, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    match s {
        Source::Expr(e) => collect_expr_str_deps(e, ptr),
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_source_deps_int(s: &Source<i64>, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    match s {
        Source::Expr(e) => collect_expr_str_deps(e, ptr),
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_source_deps_region(
    s: &Source<RegionLiteral>,
    ptr: &str,
) -> Result<ExprDeps, Diagnostic> {
    match s {
        Source::Expr(e) => collect_expr_str_deps(e, ptr),
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_p_number_deps(p: &PNumber, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let mut deps = ExprDeps::default();
    match p {
        PNumber::Source(s) => {
            let d = collect_source_deps_f64(s, ptr)?;
            if d.uses_prev || !d.layers.is_empty() {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    ptr,
                    "`prev`/`layer` only valid inside property layers",
                ));
            }
            deps.merge(&d);
        }
        PNumber::Layered { base, layers } => {
            let bd = collect_source_deps_f64(base, &format!("{ptr}/base"))?;
            if bd.uses_prev || !bd.layers.is_empty() {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/base"),
                    "`prev`/`layer` not allowed in base",
                ));
            }
            deps.merge(&bd);
            let mut seen = HashSet::new();
            for (i, l) in layers.iter().enumerate() {
                let lp = format!("{ptr}/layers/{i}");
                let vd = collect_source_deps_f64(&l.value, &format!("{lp}/value"))?;
                for lid in &vd.layers {
                    if !seen.contains(lid) {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("{lp}/value"),
                            format!("layer `{}` references non-preceding layer `{lid}`", l.id),
                        ));
                    }
                }
                deps.merge(&vd);
                if let Some(w) = &l.weight {
                    let wd = collect_source_deps_f64(w, &format!("{lp}/weight"))?;
                    for lid in &wd.layers {
                        if !seen.contains(lid) {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{lp}/weight"),
                                format!(
                                    "layer `{}` weight references non-preceding layer `{lid}`",
                                    l.id
                                ),
                            ));
                        }
                    }
                    deps.merge(&wd);
                }
                seen.insert(l.id.clone());
            }
        }
    }
    Ok(deps)
}

fn collect_vec2_src_deps(s: &Vec2Source, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    match s {
        Vec2Source::Expr(e) => collect_expr_str_deps(e, ptr),
        Vec2Source::Split { x, y } => {
            let mut d = collect_p_number_deps(x, &format!("{ptr}/x"))?;
            d.merge(&collect_p_number_deps(y, &format!("{ptr}/y"))?);
            Ok(d)
        }
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_p_vec2_deps(p: &PVec2, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let mut deps = ExprDeps::default();
    match p {
        PVec2::Source(s) => deps.merge(&collect_vec2_src_deps(s, ptr)?),
        PVec2::Layered { base, layers } => {
            deps.merge(&collect_vec2_src_deps(base, &format!("{ptr}/base"))?);
            let mut seen = HashSet::new();
            for (i, l) in layers.iter().enumerate() {
                let lp = format!("{ptr}/layers/{i}");
                let vd = match &l.value {
                    Vec2LayerValue::Vec2(vs) => collect_vec2_src_deps(vs, &format!("{lp}/value"))?,
                    Vec2LayerValue::Axis(_, ns) => {
                        collect_source_deps_f64(ns, &format!("{lp}/value"))?
                    }
                };
                for lid in &vd.layers {
                    if !seen.contains(lid) {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("{lp}/value"),
                            format!("layer `{}` references non-preceding layer `{lid}`", l.id),
                        ));
                    }
                }
                deps.merge(&vd);
                if let Some(w) = &l.weight {
                    let wd = collect_source_deps_f64(w, &format!("{lp}/weight"))?;
                    for lid in &wd.layers {
                        if !seen.contains(lid) {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{lp}/weight"),
                                format!(
                                    "layer `{}` weight references non-preceding layer `{lid}`",
                                    l.id
                                ),
                            ));
                        }
                    }
                    deps.merge(&wd);
                }
                seen.insert(l.id.clone());
            }
        }
    }
    Ok(deps)
}

fn collect_p_color_deps(p: &PColor, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let mut deps = ExprDeps::default();
    match p {
        PColor::Source(Source::Expr(e)) => deps.merge(&collect_expr_str_deps(e, ptr)?),
        PColor::Layered { base, layers } => {
            if let Source::Expr(e) = base {
                deps.merge(&collect_expr_str_deps(e, &format!("{ptr}/base"))?);
            }
            let mut seen = HashSet::new();
            for (i, l) in layers.iter().enumerate() {
                let lp = format!("{ptr}/layers/{i}");
                if let Source::Expr(e) = &l.value {
                    let vd = collect_expr_str_deps(e, &format!("{lp}/value"))?;
                    for lid in &vd.layers {
                        if !seen.contains(lid) {
                            return Err(Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("{lp}/value"),
                                format!("layer `{}` references non-preceding layer `{lid}`", l.id),
                            ));
                        }
                    }
                    deps.merge(&vd);
                }
                if let Some(w) = &l.weight {
                    let wd = collect_source_deps_f64(w, &format!("{lp}/weight"))?;
                    deps.merge(&wd);
                }
                seen.insert(l.id.clone());
            }
        }
        _ => {}
    }
    Ok(deps)
}

fn collect_ratios_deps(r: &PRatios, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let mut deps = ExprDeps::default();
    match r {
        PRatios::List(items) => {
            for (i, item) in items.iter().enumerate() {
                deps.merge(&collect_source_deps_f64(item, &format!("{ptr}/{i}"))?);
            }
        }
        PRatios::Expr(e) => deps.merge(&collect_expr_str_deps(e, ptr)?),
        PRatios::Track(_) => {}
    }
    Ok(deps)
}

fn collect_typed_prop_deps(prop: &TypedProperty, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    match prop {
        TypedProperty::Number(p) => collect_p_number_deps(p, ptr),
        TypedProperty::Vec2(p) => collect_p_vec2_deps(p, ptr),
        TypedProperty::Vec3(arr) => {
            let mut d = ExprDeps::default();
            for (i, item) in arr.iter().enumerate() {
                d.merge(&collect_p_number_deps(item, &format!("{ptr}/{i}"))?);
            }
            Ok(d)
        }
        TypedProperty::Vec4(arr) => {
            let mut d = ExprDeps::default();
            for (i, item) in arr.iter().enumerate() {
                d.merge(&collect_p_number_deps(item, &format!("{ptr}/{i}"))?);
            }
            Ok(d)
        }
        TypedProperty::Color(p) => collect_p_color_deps(p, ptr),
        TypedProperty::Int(p) => collect_source_deps_int(p, ptr),
        TypedProperty::Bool(p) => collect_source_deps_bool(p, ptr),
        TypedProperty::Text(Source::Expr(e)) | TypedProperty::Asset(Source::Expr(e)) => {
            collect_expr_str_deps(e, ptr)
        }
        TypedProperty::Region(p) => collect_source_deps_region(p, ptr),
        TypedProperty::Ratio(p) => collect_source_deps_f64(p, ptr),
        TypedProperty::Ratios(p) => collect_ratios_deps(p, ptr),
        _ => Ok(ExprDeps::default()),
    }
}

fn collect_transform_deps(t: &TransformSpec, ptr: &str) -> Result<ExprDeps, Diagnostic> {
    let mut d = ExprDeps::default();
    if let Some(p) = &t.position {
        d.merge(&collect_p_vec2_deps(p, &format!("{ptr}/position"))?);
    }
    if let Some(r) = &t.rotation {
        d.merge(&collect_p_number_deps(r, &format!("{ptr}/rotation"))?);
    }
    if let Some(s) = &t.scale {
        d.merge(&collect_p_vec2_deps(s, &format!("{ptr}/scale"))?);
    }
    if let Some(a) = &t.anchor {
        d.merge(&collect_p_vec2_deps(a, &format!("{ptr}/anchor"))?);
    }
    if let Some(k) = &t.skew_x {
        d.merge(&collect_p_number_deps(k, &format!("{ptr}/skewX"))?);
    }
    Ok(d)
}

fn validate_text_style_refs(
    style: &TextStyleSpec,
    ptr: &str,
    project: &PzcProject,
    schema: &dyn PzcModeSchema,
    node_index: &HashMap<String, usize>,
    signal_names: &BTreeSet<String>,
) -> Result<(), Diagnostic> {
    for fb in &style.fallback {
        match project.assets.get(fb) {
            Some(a) if a.kind == AssetKind::Font => {}
            _ => {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("{ptr}/fallback"),
                    format!("font fallback `{fb}` must be a declared `font` asset"),
                ));
            }
        }
    }
    if let Some(font) = &style.font {
        match font {
            Source::Const(Some(f)) => match project.assets.get(f) {
                Some(a) if a.kind == AssetKind::Font => {}
                _ => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("{ptr}/font"),
                        format!("font `{f}` must be a declared `font` asset"),
                    ));
                }
            },
            Source::Const(None) => {}
            Source::Track(tr) => {
                for (ki, key) in tr.keys.iter().enumerate() {
                    if let Some(f) = &key.value {
                        match project.assets.get(f) {
                            Some(a) if a.kind == AssetKind::Font => {}
                            _ => {
                                return Err(Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("{ptr}/font/keys/{ki}/value"),
                                    format!("font `{f}` must be a declared `font` asset"),
                                ));
                            }
                        }
                    }
                }
            }
            Source::Expr(expr) => {
                let d = collect_expr_str_deps(expr, &format!("{ptr}/font"))?;
                validate_expr_refs(
                    &d,
                    project,
                    schema,
                    node_index,
                    signal_names,
                    &format!("{ptr}/font"),
                    false,
                    false,
                    false,
                )?;
            }
        }
    }
    if let Some(a) = &style.anchor {
        let d = collect_p_vec2_deps(a, &format!("{ptr}/anchor"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/anchor"),
            false,
            false,
            false,
        )?;
    }
    if let Some(s) = &style.size {
        let d = collect_p_number_deps(s, &format!("{ptr}/size"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/size"),
            false,
            false,
            false,
        )?;
    }
    if let Some(tr) = &style.tracking {
        let d = collect_p_number_deps(tr, &format!("{ptr}/tracking"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/tracking"),
            false,
            false,
            false,
        )?;
    }
    if let Some(lh) = &style.line_height {
        let d = collect_p_number_deps(lh, &format!("{ptr}/lineHeight"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/lineHeight"),
            false,
            false,
            false,
        )?;
    }
    if let Some(c) = &style.color {
        let d = collect_p_color_deps(c, &format!("{ptr}/color"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/color"),
            false,
            false,
            false,
        )?;
    }
    for (tag, val) in &style.axes {
        if tag.len() != 4 || !tag.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                format!("{ptr}/axes/{tag}"),
                format!("OpenType variation axis tag `{tag}` must be exactly 4 ASCII characters"),
            ));
        }
        let d = collect_p_number_deps(val, &format!("{ptr}/axes/{tag}"))?;
        validate_expr_refs(
            &d,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/axes/{tag}"),
            false,
            false,
            false,
        )?;
    }
    for tag in style.features.keys() {
        if tag.len() != 4 || !tag.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
            return Err(Diagnostic::error(
                DiagnosticStage::Semantic,
                format!("{ptr}/features/{tag}"),
                format!("OpenType feature tag `{tag}` must be exactly 4 ASCII characters"),
            ));
        }
    }
    if let Some(st) = &style.stroke {
        let dc = collect_p_color_deps(&st.color, &format!("{ptr}/stroke/color"))?;
        validate_expr_refs(
            &dc,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/stroke/color"),
            false,
            false,
            false,
        )?;
        let dw = collect_p_number_deps(&st.width, &format!("{ptr}/stroke/width"))?;
        validate_expr_refs(
            &dw,
            project,
            schema,
            node_index,
            signal_names,
            &format!("{ptr}/stroke/width"),
            false,
            false,
            false,
        )?;
    }
    Ok(())
}

fn compile_text_style(
    style: &TextStyleSpec,
    ptr: &str,
) -> Result<CompiledTextStyle, Diagnostic> {
    let err = |field: &str, e: String| {
        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/{field}"), e)
    };
    let mut axes = BTreeMap::new();
    for (tag, val) in &style.axes {
        let compiled = CompiledNumber::compile(val).map_err(|e| err(&format!("axes/{tag}"), e))?;
        axes.insert(tag.clone(), compiled);
    }
    let stroke = style
        .stroke
        .as_ref()
        .map(|st| {
            Ok(CompiledStroke {
                color: CompiledColor::compile(&st.color).map_err(|e| err("stroke/color", e))?,
                width: CompiledNumber::compile(&st.width).map_err(|e| err("stroke/width", e))?,
            })
        })
        .transpose()?;
    Ok(CompiledTextStyle {
        font: style
            .font
            .as_ref()
            .map(|f| CompiledSource::compile(f).map_err(|e| err("font", e)))
            .transpose()?,
        fallback: style.fallback.clone(),
        size: style
            .size
            .as_ref()
            .map(|s| CompiledNumber::compile(s).map_err(|e| err("size", e)))
            .transpose()?,
        tracking: style
            .tracking
            .as_ref()
            .map(|t| CompiledNumber::compile(t).map_err(|e| err("tracking", e)))
            .transpose()?,
        line_height: style
            .line_height
            .as_ref()
            .map(|lh| CompiledNumber::compile(lh).map_err(|e| err("lineHeight", e)))
            .transpose()?,
        language: style.language.clone(),
        direction: style.direction,
        writing_mode: style.writing_mode,
        orientation: style.orientation,
        align: style.align,
        anchor: style
            .anchor
            .as_ref()
            .map(|a| CompiledVec2::compile(a).map_err(|e| err("anchor", e)))
            .transpose()?,
        wrap: style.wrap,
        overflow: style.overflow,
        axes,
        features: style.features.clone(),
        color: style
            .color
            .as_ref()
            .map(|c| CompiledColor::compile(c).map_err(|e| err("color", e)))
            .transpose()?,
        stroke,
    })
}

fn compile_playback(
    pb: &PlaybackSpec,
    ptr: &str,
    timeline: &PhizoneTimeline,
    compiled_vars: &BTreeMap<String, CompiledTypedProperty>,
    var_order: &[String],
    project: &PzcProject,
) -> Result<CompiledPlayback, Diagnostic> {
    let speed_spec = pb
        .speed
        .clone()
        .unwrap_or(PNumber::Source(Source::Const(1.0)));
    let compiled_speed = CompiledNumber::compile(&speed_spec).map_err(|e| {
        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/speed"), e)
    })?;
    let sspec = ScrollSpec {
        unit: ScrollUnit::DuPerSecond,
        speed: speed_spec,
    };
    let speed_integral = preintegrate_scroll(
        &sspec,
        &compiled_speed,
        timeline,
        compiled_vars,
        var_order,
        project,
    )
    .map_err(|e| Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/speed"), e))?;
    let progress = pb
        .progress
        .as_ref()
        .map(|p| {
            CompiledNumber::compile(p).map_err(|e| {
                Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/progress"), e)
            })
        })
        .transpose()?;
    Ok(CompiledPlayback {
        speed_integral,
        progress,
        loop_playback: pb.loop_playback,
        offset_ns: pb.offset_ns,
    })
}

fn compile_mask(
    mask: &MaskSpec,
    ptr: &str,
    node_index: &HashMap<String, usize>,
) -> Result<CompiledMask, Diagnostic> {
    let err = |field: &str, e: String| {
        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/{field}"), e)
    };
    Ok(match mask {
        MaskSpec::Clip { region, invert } => CompiledMask::Clip {
            region: CompiledSource::compile(region).map_err(|e| err("region", e))?,
            invert: invert
                .as_ref()
                .map(|inv| CompiledSource::compile(inv).map_err(|e| err("invert", e)))
                .transpose()?,
        },
        MaskSpec::Mask {
            region,
            invert,
            feather,
            opacity,
        } => CompiledMask::Mask {
            region: CompiledSource::compile(region).map_err(|e| err("region", e))?,
            invert: invert
                .as_ref()
                .map(|inv| CompiledSource::compile(inv).map_err(|e| err("invert", e)))
                .transpose()?,
            feather: feather
                .as_ref()
                .map(|f| CompiledNumber::compile(f).map_err(|e| err("feather", e)))
                .transpose()?,
            opacity: opacity
                .as_ref()
                .map(|o| CompiledNumber::compile(o).map_err(|e| err("opacity", e)))
                .transpose()?,
        },
        MaskSpec::Alpha {
            source,
            invert,
            stage,
        } => CompiledMask::Alpha {
            source_idx: *node_index
                .get(source)
                .ok_or_else(|| err("source", format!("unknown mask source node `{source}`")))?,
            invert: invert
                .as_ref()
                .map(|inv| CompiledSource::compile(inv).map_err(|e| err("invert", e)))
                .transpose()?,
            stage: *stage,
        },
        MaskSpec::Luma {
            source,
            invert,
            stage,
        } => CompiledMask::Luma {
            source_idx: *node_index
                .get(source)
                .ok_or_else(|| err("source", format!("unknown mask source node `{source}`")))?,
            invert: invert
                .as_ref()
                .map(|inv| CompiledSource::compile(inv).map_err(|e| err("invert", e)))
                .transpose()?,
            stage: *stage,
        },
    })
}

fn compile_node_kind(
    kind: &NodeKindSpec,
    ptr: &str,
    timeline: &PhizoneTimeline,
    compiled_vars: &BTreeMap<String, CompiledTypedProperty>,
    var_order: &[String],
    project: &PzcProject,
) -> Result<CompiledNodeKind, Diagnostic> {
    let err = |field: &str, e: String| {
        Diagnostic::error(DiagnosticStage::Semantic, format!("{ptr}/{field}"), e)
    };
    Ok(match kind {
        NodeKindSpec::Group => CompiledNodeKind::Group,
        NodeKindSpec::Shape {
            geometry,
            fill,
            stroke,
        } => CompiledNodeKind::Shape {
            geometry: CompiledSource::compile(geometry).map_err(|e| err("geometry", e))?,
            fill: fill
                .as_ref()
                .map(|f| CompiledColor::compile(f).map_err(|e| err("fill", e)))
                .transpose()?,
            stroke_color: stroke
                .as_ref()
                .map(|s| CompiledColor::compile(&s.color).map_err(|e| err("stroke/color", e)))
                .transpose()?,
            stroke_width: stroke
                .as_ref()
                .map(|s| CompiledNumber::compile(&s.width).map_err(|e| err("stroke/width", e)))
                .transpose()?,
        },
        NodeKindSpec::Image { source, size, fit } => CompiledNodeKind::Image {
            source: source.clone(),
            size: CompiledVec2::compile(size).map_err(|e| err("size", e))?,
            fit: *fit,
        },
        NodeKindSpec::Sprite {
            source,
            size,
            fit,
            playback,
            ..
        } => CompiledNodeKind::Sprite {
            source: source.clone(),
            size: CompiledVec2::compile(size).map_err(|e| err("size", e))?,
            fit: *fit,
            playback: compile_playback(
                playback,
                &format!("{ptr}/playback"),
                timeline,
                compiled_vars,
                var_order,
                project,
            )?,
        },
        NodeKindSpec::Video {
            source,
            size,
            fit,
            playback,
        } => CompiledNodeKind::Video {
            source: source.clone(),
            size: CompiledVec2::compile(size).map_err(|e| err("size", e))?,
            fit: *fit,
            playback: compile_playback(
                playback,
                &format!("{ptr}/playback"),
                timeline,
                compiled_vars,
                var_order,
                project,
            )?,
        },
        NodeKindSpec::Text {
            style,
            runs,
            box_size,
            path,
            ..
        } => {
            let compiled_style = compile_text_style(style, &format!("{ptr}/style"))?;
            let mut compiled_runs = Vec::with_capacity(runs.len());
            for (ri, r) in runs.iter().enumerate() {
                compiled_runs.push(CompiledTextRun {
                    range: [r.range[0] as usize, r.range[1] as usize],
                    style: compile_text_style(&r.style, &format!("{ptr}/runs/{ri}/style"))?,
                });
            }
            let compiled_box = box_size
                .as_ref()
                .map(|b| CompiledVec2::compile(b).map_err(|e| err("box", e)))
                .transpose()?;
            let compiled_path = path
                .as_ref()
                .map(|pl| {
                    let pp = format!("{ptr}/path");
                    Ok::<CompiledPathLayout, Diagnostic>(CompiledPathLayout {
                        shape: pl.shape.clone(),
                        start_offset: pl
                            .start_offset
                            .as_ref()
                            .map(|s| {
                                CompiledNumber::compile(s).map_err(|e| {
                                    Diagnostic::error(
                                        DiagnosticStage::Semantic,
                                        format!("{pp}/startOffset"),
                                        e,
                                    )
                                })
                            })
                            .transpose()?,
                        end_offset: pl
                            .end_offset
                            .as_ref()
                            .map(|s| {
                                CompiledNumber::compile(s).map_err(|e| {
                                    Diagnostic::error(
                                        DiagnosticStage::Semantic,
                                        format!("{pp}/endOffset"),
                                        e,
                                    )
                                })
                            })
                            .transpose()?,
                        baseline: pl
                            .baseline
                            .as_ref()
                            .map(|s| {
                                CompiledNumber::compile(s).map_err(|e| {
                                    Diagnostic::error(
                                        DiagnosticStage::Semantic,
                                        format!("{pp}/baseline"),
                                        e,
                                    )
                                })
                            })
                            .transpose()?,
                        reverse: pl
                            .reverse
                            .as_ref()
                            .map(|r| {
                                CompiledSource::compile(r).map_err(|e| {
                                    Diagnostic::error(
                                        DiagnosticStage::Semantic,
                                        format!("{pp}/reverse"),
                                        e,
                                    )
                                })
                            })
                            .transpose()?,
                        orient: pl.orient,
                        overflow: pl.overflow,
                    })
                })
                .transpose()?;
            CompiledNodeKind::Text {
                style: compiled_style,
                runs: compiled_runs,
                box_size: compiled_box,
                path: compiled_path,
            }
        }
        NodeKindSpec::Hud { slot } => CompiledNodeKind::Hud { slot: slot.clone() },
        NodeKindSpec::Note { .. } => CompiledNodeKind::Note,
        NodeKindSpec::Adjustment { range } => CompiledNodeKind::Adjustment { range: *range },
    })
}

fn shape_is_straight_convex_clip(
    shape_id: &str,
    shapes: &BTreeMap<String, ShapeSpec>,
    visiting: &mut HashSet<String>,
) -> bool {
    if !visiting.insert(shape_id.to_string()) {
        return false;
    }
    let ok = match shapes.get(shape_id).map(|s| &s.kind) {
        Some(
            ShapeKindSpec::Empty
            | ShapeKindSpec::Plane
            | ShapeKindSpec::Rect { .. }
            | ShapeKindSpec::HalfPlane { .. }
            | ShapeKindSpec::Strip { .. },
        ) => true,
        Some(ShapeKindSpec::Use { source }) => {
            shape_is_straight_convex_clip(source, shapes, visiting)
        }
        Some(ShapeKindSpec::Intersect { inputs }) => inputs
            .iter()
            .all(|inp| shape_is_straight_convex_clip(inp, shapes, visiting)),
        _ => false,
    };
    visiting.remove(shape_id);
    ok
}

fn shape_expr_is_straight_convex_clip(
    expr: &ExprAst,
    project: &PzcProject,
    visiting_shapes: &mut HashSet<String>,
) -> bool {
    match expr {
        ExprAst::Path(segs) if segs.len() == 2 && segs[0] == "shapes" => {
            shape_is_straight_convex_clip(&segs[1], &project.shapes, visiting_shapes)
        }
        ExprAst::Call { name, args } if name == "if" && args.len() == 3 => {
            shape_expr_is_straight_convex_clip(&args[1], project, visiting_shapes)
                && shape_expr_is_straight_convex_clip(&args[2], project, visiting_shapes)
        }
        _ => false,
    }
}

fn region_expr_is_straight_convex_clip(
    expr: &ExprAst,
    project: &PzcProject,
    visiting_vars: &mut HashSet<String>,
) -> bool {
    match expr {
        ExprAst::Call { name, args } if name == "place" && args.len() == 2 => {
            let mut visiting_shapes = HashSet::new();
            shape_expr_is_straight_convex_clip(&args[0], project, &mut visiting_shapes)
        }
        ExprAst::Call { name, args } if name == "intersect" && args.len() == 2 => {
            region_expr_is_straight_convex_clip(&args[0], project, visiting_vars)
                && region_expr_is_straight_convex_clip(&args[1], project, visiting_vars)
        }
        ExprAst::Call { name, args } if name == "if" && args.len() == 3 => {
            region_expr_is_straight_convex_clip(&args[1], project, visiting_vars)
                && region_expr_is_straight_convex_clip(&args[2], project, visiting_vars)
        }
        ExprAst::Path(segs) if segs.len() == 2 && segs[0] == "vars" => {
            let var_name = &segs[1];
            if !visiting_vars.insert(var_name.clone()) {
                return false;
            }
            let ok = match project.vars.get(var_name) {
                Some(TypedProperty::Region(reg_src)) => {
                    region_source_is_straight_convex_clip(reg_src, project, visiting_vars)
                }
                _ => false,
            };
            visiting_vars.remove(var_name);
            ok
        }
        _ => false,
    }
}

fn region_source_is_straight_convex_clip(
    region: &PRegion,
    project: &PzcProject,
    visiting_vars: &mut HashSet<String>,
) -> bool {
    match region {
        Source::Const(lit) => {
            let mut visiting_shapes = HashSet::new();
            shape_is_straight_convex_clip(&lit.shape, &project.shapes, &mut visiting_shapes)
        }
        Source::Track(track) => track.keys.iter().all(|k| {
            let mut visiting_shapes = HashSet::new();
            shape_is_straight_convex_clip(&k.value.shape, &project.shapes, &mut visiting_shapes)
                && k.incoming.as_ref().is_none_or(|inc| {
                    shape_is_straight_convex_clip(&inc.shape, &project.shapes, &mut visiting_shapes)
                })
        }),
        Source::Expr(src) => parse_expr(src).is_ok_and(|ast| {
            region_expr_is_straight_convex_clip(&ast, project, visiting_vars)
        }),
    }
}

// Keep unused imports clean if needed.
const _: Option<(
    &PBool,
    &PInt,
    &PText,
    &PRatio,
    &GateSpec,
    &HookSpec,
    &NodeKindTag,
    TrackOver,
)> = None;
#[allow(dead_code)]
fn _keep_imports() {
    let _ = eval_continuous_track::<f64>;
    let _ = eval_continuous_track_sided::<f64>;
}

#[cfg(test)]
mod clip_warning_tests {
    use crate::ast::parse_project_str;
    use crate::compiler::CompiledProject;

    fn validate_warnings(json: &str) -> Vec<String> {
        let project = parse_project_str(json).expect("valid PZC JSON");
        let compiled = CompiledProject::compile(project).expect("compiles cleanly");
        compiled.diagnostics.into_iter().map(|d| d.message).collect()
    }

    #[test]
    fn dynamic_straight_clip_expressions_tracks_and_vars_emit_no_warning() {
        let json = r#"{
            "format": "pzc/1",
            "mode": "generic/1",
            "music": "bgm",
            "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
            "timing": { "tempo": 120 },
            "shapes": {
                "s_plane": { "kind": "plane" },
                "s_half": { "kind": "halfPlane", "normal": [0, 1], "offset": 0 },
                "s_rect": { "kind": "rect", "size": [400, 200] },
                "s_strip": { "kind": "strip", "axis": "x", "halfWidth": 100 },
                "s_use": { "kind": "use", "source": "s_half" },
                "s_inter": { "kind": "intersect", "inputs": ["s_rect", "s_strip"] },
                "s_circle": { "kind": "circle", "radius": 80 }
            },
            "vars": {
                "safe_clip": {
                    "type": "region",
                    "value": { "expr": "if(beat >= 0, place(shapes.s_plane, node.rail.world), place(shapes.s_use, node.rail.world))" }
                }
            },
            "nodes": [
                { "id": "rail", "kind": "group" },
                {
                    "id": "n_ok_if",
                    "kind": "note",
                    "parent": "rail",
                    "type": "hold",
                    "at": { "beat": 4 },
                    "until": { "beat": 8 },
                    "masks": [
                        {
                            "kind": "clip",
                            "region": { "expr": "if(distance >= 0, place(shapes.s_plane, node.rail.world), place(shapes.s_half, node.rail.world))" }
                        },
                        {
                            "kind": "clip",
                            "region": { "expr": "intersect(place(shapes.s_rect, node.rail.world), place(shapes.s_strip, node.rail.world))" }
                        },
                        {
                            "kind": "clip",
                            "region": { "expr": "vars.safe_clip" }
                        },
                        {
                            "kind": "clip",
                            "region": {
                                "over": "beat",
                                "keys": [
                                    { "at": 0, "value": { "shape": "s_plane" } },
                                    { "at": 4, "value": { "shape": "s_inter", "space": "rail" } }
                                ]
                            }
                        }
                    ]
                }
            ]
        }"#;
        let warnings = validate_warnings(json);
        assert!(
            warnings.is_empty(),
            "expected zero warnings for statically safe straight clips, got: {warnings:?}"
        );
    }

    #[test]
    fn mixed_circle_branch_still_emits_clip_warning() {
        let json = r##"{
            "format": "pzc/1",
            "mode": "generic/1",
            "music": "bgm",
            "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
            "timing": { "tempo": 120 },
            "shapes": {
                "s_plane": { "kind": "plane" },
                "s_circle": { "kind": "circle", "radius": 80 }
            },
            "nodes": [
                { "id": "rail", "kind": "group" },
                {
                    "id": "n_mixed",
                    "kind": "shape",
                    "geometry": { "shape": "s_plane" },
                    "fill": "#ffffffff",
                    "masks": [
                        {
                            "kind": "clip",
                            "region": { "expr": "if(beat >= 2, place(shapes.s_plane, node.rail.world), place(shapes.s_circle, node.rail.world))" }
                        }
                    ]
                }
            ]
        }"##;
        let warnings = validate_warnings(json);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("straight-sided strips"));
    }
}
