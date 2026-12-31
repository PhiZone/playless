//! PhiZone 0.1.0 expression lexer, parser, AST, dependency analyzer, and evaluator.

use std::sync::Arc;

use crate::ast::LinearColor;
use crate::geometry::{EvalPath, EvalRegion, EvalShape, Mat2D};
use crate::json_strict::{SAFE_INT_MAX, SAFE_INT_MIN};

/// Mode-registered judgement grade identifier used in PZC expressions (e.g. `Perfect`, `Good`, `Bad`, `Miss`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JudgeGrade(pub String);

impl JudgeGrade {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl From<&str> for JudgeGrade {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl From<String> for JudgeGrade {
    fn from(value: String) -> Self {
        Self(value)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprValue {
    Number(f64),
    Int(i64),
    Bool(bool),
    Text(String),
    Vec2([f64; 2]),
    Color(LinearColor),
    Asset(String),
    Region(Arc<EvalRegion>),
    Ratio(f64),
    Ratios(Vec<f64>),
    Grade(JudgeGrade),
    Mat2D(Mat2D),
    Shape(Arc<EvalShape>),
}

impl ExprValue {
    pub fn as_number(&self) -> Result<f64, String> {
        match *self {
            Self::Number(n) | Self::Ratio(n) => Ok(n),
            Self::Int(i) => Ok(i as f64),
            _ => Err(format!("expected number, got {}", self.kind_name())),
        }
    }

    pub fn as_int(&self) -> Result<i64, String> {
        match *self {
            Self::Int(i) => Ok(i),
            _ => Err(format!("expected int, got {}", self.kind_name())),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match *self {
            Self::Bool(b) => Ok(b),
            _ => Err(format!("expected bool, got {}", self.kind_name())),
        }
    }

    pub fn as_vec2(&self) -> Result<[f64; 2], String> {
        match *self {
            Self::Vec2(v) => Ok(v),
            _ => Err(format!("expected vec2, got {}", self.kind_name())),
        }
    }

    pub fn as_color(&self) -> Result<LinearColor, String> {
        match *self {
            Self::Color(c) => Ok(c),
            _ => Err(format!("expected color, got {}", self.kind_name())),
        }
    }

    pub fn as_text(&self) -> Result<&str, String> {
        match self {
            Self::Text(s) => Ok(s.as_str()),
            _ => Err(format!("expected text, got {}", self.kind_name())),
        }
    }

    pub fn as_asset(&self) -> Result<&str, String> {
        match self {
            Self::Asset(s) => Ok(s.as_str()),
            _ => Err(format!("expected asset, got {}", self.kind_name())),
        }
    }

    pub fn as_region(&self) -> Result<Arc<EvalRegion>, String> {
        match self {
            Self::Region(r) => Ok(Arc::clone(r)),
            _ => Err(format!("expected region, got {}", self.kind_name())),
        }
    }

    pub fn as_ratio(&self) -> Result<f64, String> {
        let v = self.as_number()?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!("ratio must be finite and positive, got {v}"));
        }
        Ok(v)
    }

    pub fn as_ratios(&self) -> Result<Vec<f64>, String> {
        match self {
            Self::Ratios(v) => Ok(v.clone()),
            _ => Err(format!("expected ratios, got {}", self.kind_name())),
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Number(_) => "number",
            Self::Int(_) => "int",
            Self::Bool(_) => "bool",
            Self::Text(_) => "text",
            Self::Vec2(_) => "vec2",
            Self::Color(_) => "color",
            Self::Asset(_) => "asset",
            Self::Region(_) => "region",
            Self::Ratio(_) => "ratio",
            Self::Ratios(_) => "ratios",
            Self::Grade(_) => "grade",
            Self::Mat2D(_) => "mat2d",
            Self::Shape(_) => "shape",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Mul,
    Div,
    Add,
    Sub,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResolvedPath {
    Beat,
    Second,
    DeltaBeat,
    Distance,
    Index,
    Progress,
    BaseScore,
    ChartScore,
    AutoProgress,
    Viewport,
    StageWidth,
    StageHeight,
    ModeComboTint,
    Var(usize),
    VarSwizzle(usize, u8), // 0 = x, 1 = y
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprAst {
    Int(i64),
    Number(f64),
    Bool(bool),
    Text(String),
    Grade(JudgeGrade),
    Path(Vec<String>),
    Resolved(ResolvedPath),
    FieldAccess {
        base: Box<ExprAst>,
        field: String,
    },
    Call {
        name: String,
        args: Vec<ExprAst>,
    },
    Unary {
        op: UnaryOp,
        rhs: Box<ExprAst>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<ExprAst>,
        rhs: Box<ExprAst>,
    },
}

impl ExprAst {
    /// Rewrites statically known path roots and `vars.<id>` lookups into integer-indexed
    /// [`ExprAst::Resolved`] nodes to eliminate per-frame string comparisons and map lookups.
    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        match self {
            Self::Path(segs) => {
                if let Some(rp) = try_resolve_path_segs(segs, var_index) {
                    *self = Self::Resolved(rp);
                }
            }
            Self::FieldAccess { base, .. } => base.resolve_paths(var_index),
            Self::Call { args, .. } => {
                for a in args {
                    a.resolve_paths(var_index);
                }
            }
            Self::Unary { rhs, .. } => rhs.resolve_paths(var_index),
            Self::Binary { lhs, rhs, .. } => {
                lhs.resolve_paths(var_index);
                rhs.resolve_paths(var_index);
            }
            Self::Int(_)
            | Self::Number(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::Grade(_)
            | Self::Resolved(_) => {}
        }
    }
}

fn try_resolve_path_segs(
    segs: &[String],
    var_index: &std::collections::HashMap<String, usize>,
) -> Option<ResolvedPath> {
    match segs {
        [s] => match s.as_str() {
            "beat" => Some(ResolvedPath::Beat),
            "second" => Some(ResolvedPath::Second),
            "deltaBeat" => Some(ResolvedPath::DeltaBeat),
            "distance" => Some(ResolvedPath::Distance),
            "index" => Some(ResolvedPath::Index),
            "progress" => Some(ResolvedPath::Progress),
            "baseScore" => Some(ResolvedPath::BaseScore),
            "chartScore" => Some(ResolvedPath::ChartScore),
            "autoProgress" => Some(ResolvedPath::AutoProgress),
            "viewport" => Some(ResolvedPath::Viewport),
            _ => None,
        },
        [a, b] => match (a.as_str(), b.as_str()) {
            ("stage", "width") => Some(ResolvedPath::StageWidth),
            ("stage", "height") => Some(ResolvedPath::StageHeight),
            ("mode", "comboTint") => Some(ResolvedPath::ModeComboTint),
            ("vars", name) => var_index.get(name).copied().map(ResolvedPath::Var),
            _ => None,
        },
        [a, b, c] if a == "vars" => {
            let sw = match c.as_str() {
                "x" => 0u8,
                "y" => 1u8,
                _ => return None,
            };
            var_index
                .get(b)
                .copied()
                .map(|idx| ResolvedPath::VarSwizzle(idx, sw))
        }
        _ => None,
    }
}

/// Static dependency summary collected from a parsed expression.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExprDeps {
    pub vars: Vec<String>,
    pub assets: Vec<String>,
    pub shapes: Vec<String>,
    pub nodes: Vec<(String, String)>,
    pub self_props: Vec<String>,
    pub parent_props: Vec<String>,
    pub base_props: Vec<String>,
    pub layers: Vec<String>,
    pub states: Vec<String>,
    pub signals: Vec<String>,
    pub mode_vars: Vec<String>,
    pub grades: Vec<String>,
    pub uses_stage: bool,
    pub uses_viewport: bool,
    pub uses_event_grade: bool,
    pub uses_base_score: bool,
    pub uses_chart_score: bool,
    pub uses_prev: bool,
    pub uses_value: bool,
    pub uses_auto_progress: bool,
    pub uses_combo_tint: bool,
    pub uses_target_vars: bool, // deltaBeat, distance, index, progress
}

impl ExprDeps {
    pub fn collect(expr: &ExprAst) -> Result<Self, String> {
        let mut deps = Self::default();
        deps.visit(expr)?;
        Ok(deps)
    }

    pub fn merge(&mut self, other: &Self) {
        for v in &other.vars {
            push_uniq(&mut self.vars, v.clone());
        }
        for a in &other.assets {
            push_uniq(&mut self.assets, a.clone());
        }
        for s in &other.shapes {
            push_uniq(&mut self.shapes, s.clone());
        }
        for n in &other.nodes {
            if !self.nodes.contains(n) {
                self.nodes.push(n.clone());
            }
        }
        for p in &other.self_props {
            push_uniq(&mut self.self_props, p.clone());
        }
        for p in &other.parent_props {
            push_uniq(&mut self.parent_props, p.clone());
        }
        for p in &other.base_props {
            push_uniq(&mut self.base_props, p.clone());
        }
        for l in &other.layers {
            push_uniq(&mut self.layers, l.clone());
        }
        for s in &other.states {
            push_uniq(&mut self.states, s.clone());
        }
        for s in &other.signals {
            push_uniq(&mut self.signals, s.clone());
        }
        for mv in &other.mode_vars {
            push_uniq(&mut self.mode_vars, mv.clone());
        }
        for g in &other.grades {
            push_uniq(&mut self.grades, g.clone());
        }
        self.uses_stage |= other.uses_stage;
        self.uses_viewport |= other.uses_viewport;
        self.uses_event_grade |= other.uses_event_grade;
        self.uses_base_score |= other.uses_base_score;
        self.uses_chart_score |= other.uses_chart_score;
        self.uses_prev |= other.uses_prev;
        self.uses_value |= other.uses_value;
        self.uses_auto_progress |= other.uses_auto_progress;
        self.uses_combo_tint |= other.uses_combo_tint;
        self.uses_target_vars |= other.uses_target_vars;
    }

    fn visit(&mut self, expr: &ExprAst) -> Result<(), String> {
        match expr {
            ExprAst::Int(_)
            | ExprAst::Number(_)
            | ExprAst::Bool(_)
            | ExprAst::Text(_) => Ok(()),
            ExprAst::Grade(g) => {
                push_uniq(&mut self.grades, g.0.clone());
                Ok(())
            }
            ExprAst::Path(segs) => self.visit_path(segs),
            ExprAst::Resolved(rp) => {
                match rp {
                    ResolvedPath::StageWidth | ResolvedPath::StageHeight => self.uses_stage = true,
                    ResolvedPath::Viewport => self.uses_viewport = true,
                    ResolvedPath::BaseScore => self.uses_base_score = true,
                    ResolvedPath::ChartScore => self.uses_chart_score = true,
                    ResolvedPath::AutoProgress => self.uses_auto_progress = true,
                    ResolvedPath::ModeComboTint => self.uses_combo_tint = true,
                    ResolvedPath::DeltaBeat
                    | ResolvedPath::Distance
                    | ResolvedPath::Index
                    | ResolvedPath::Progress => self.uses_target_vars = true,
                    _ => {}
                }
                Ok(())
            }
            ExprAst::FieldAccess { base, field } => {
                if field != "x" && field != "y" {
                    return Err(format!("unknown member `.{field}` on expression result"));
                }
                self.visit(base)
            }
            ExprAst::Call { name, args } => {
                validate_builtin_call_signature(name, args.len())?;
                for a in args {
                    self.visit(a)?;
                }
                Ok(())
            }
            ExprAst::Unary { rhs, .. } => self.visit(rhs),
            ExprAst::Binary { lhs, rhs, .. } => {
                self.visit(lhs)?;
                self.visit(rhs)
            }
        }
    }

    fn visit_path(&mut self, segs: &[String]) -> Result<(), String> {
        let first = segs[0].as_str();
        // Strip optional trailing `.x` or `.y` swizzle when classifying path roots.
        match first {
            "beat" | "second" => {
                if segs.len() != 1 {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
            }
            "deltaBeat" | "distance" | "index" | "progress" => {
                if segs.len() != 1 {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_target_vars = true;
            }
            "prev" => {
                if segs.len() > 2 || (segs.len() == 2 && !matches!(segs[1].as_str(), "x" | "y")) {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_prev = true;
            }
            "value" => {
                if segs.len() > 2 || (segs.len() == 2 && !matches!(segs[1].as_str(), "x" | "y")) {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_value = true;
            }
            "baseScore" => {
                if segs.len() != 1 {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_base_score = true;
            }
            "chartScore" => {
                if segs.len() != 1 {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_chart_score = true;
            }
            "autoProgress" => {
                if segs.len() != 1 {
                    return Err(format!("invalid path `{}`", segs.join(".")));
                }
                self.uses_auto_progress = true;
            }
            "stage" => {
                if segs.len() != 2 || !matches!(segs[1].as_str(), "width" | "height") {
                    return Err(format!("unknown stage property `{}`", segs.join(".")));
                }
                self.uses_stage = true;
            }
            "viewport" => {
                if segs.len() != 2 || segs[1] != "aspect" {
                    return Err(format!("unknown viewport property `{}`", segs.join(".")));
                }
                self.uses_viewport = true;
            }
            "mode" => {
                if segs.len() != 2 {
                    return Err(format!("invalid mode property `{}`", segs.join(".")));
                }
                push_uniq(&mut self.mode_vars, segs[1].clone());
                if segs[1] == "comboTint" {
                    self.uses_combo_tint = true;
                }
            }
            "event" => {
                if segs.len() != 2 || segs[1] != "grade" {
                    return Err(format!("unknown event property `{}`", segs.join(".")));
                }
                self.uses_event_grade = true;
            }
            "vars" => {
                if segs.len() < 2
                    || segs.len() > 3
                    || (segs.len() == 3 && !matches!(segs[2].as_str(), "x" | "y"))
                {
                    return Err(format!("invalid vars path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.vars, segs[1].clone());
            }
            "asset" => {
                if segs.len() != 2 {
                    return Err(format!("invalid asset path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.assets, segs[1].clone());
            }
            "shapes" => {
                if segs.len() != 2 {
                    return Err(format!("invalid shapes path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.shapes, segs[1].clone());
            }
            "state" => {
                if segs.len() != 2 {
                    return Err(format!("invalid state path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.states, segs[1].clone());
            }
            "signal" => {
                if segs.len() != 3 || !matches!(segs[2].as_str(), "seen" | "age" | "count") {
                    return Err(format!("invalid signal path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.signals, segs[1].clone());
            }
            "layer" => {
                if segs.len() < 3
                    || segs[2] != "result"
                    || segs.len() > 4
                    || (segs.len() == 4 && !matches!(segs[3].as_str(), "x" | "y"))
                {
                    return Err(format!("invalid layer path `{}`", segs.join(".")));
                }
                push_uniq(&mut self.layers, segs[1].clone());
            }
            "node" => {
                if segs.len() < 3 {
                    return Err(format!("invalid node path `{}`", segs.join(".")));
                }
                let prop = validate_node_prop_path(&segs[2..])?;
                let pair = (segs[1].clone(), prop);
                if !self.nodes.contains(&pair) {
                    self.nodes.push(pair);
                }
            }
            "self" => {
                if segs.len() < 2 {
                    return Err("bare `self` is not a valid expression".to_string());
                }
                let prop = validate_node_prop_path(&segs[1..])?;
                push_uniq(&mut self.self_props, prop);
            }
            "parent" => {
                if segs.len() < 2 {
                    return Err("bare `parent` is not a valid expression".to_string());
                }
                let prop = validate_node_prop_path(&segs[1..])?;
                push_uniq(&mut self.parent_props, prop);
            }
            "base" => {
                if segs.len() < 2 {
                    return Err("bare `base` is not a valid expression".to_string());
                }
                let prop = validate_node_prop_path(&segs[1..])?;
                push_uniq(&mut self.base_props, prop);
            }
            other => {
                return Err(format!("unknown identifier `{other}` in expression"));
            }
        }
        Ok(())
    }
}

/// Metadata for a node property addressable from `node.<id>.*`, `self.*`, `parent.*`, or `base.*`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NodeExprPropDoc {
    pub path: &'static str,
    pub allow_xy_swizzle: bool,
}

/// Authoritative table of node properties addressable in PZC expressions.
/// Directly drives [`validate_node_prop_path`] and documentation generation.
pub const NODE_EXPR_PROPERTIES: &[NodeExprPropDoc] = &[
    NodeExprPropDoc { path: "world", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "worldPivot", allow_xy_swizzle: true },
    NodeExprPropDoc { path: "worldRotation", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "zIndex", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "visible", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "opacity", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "tint", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "transform.position", allow_xy_swizzle: true },
    NodeExprPropDoc { path: "transform.rotation", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "transform.scale", allow_xy_swizzle: true },
    NodeExprPropDoc { path: "transform.anchor", allow_xy_swizzle: true },
    NodeExprPropDoc { path: "transform.skewX", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "look.offset", allow_xy_swizzle: true },
    NodeExprPropDoc { path: "look.rotation", allow_xy_swizzle: false },
    NodeExprPropDoc { path: "look.scale", allow_xy_swizzle: true },
];

/// Metadata for a built-in expression namespace / root identifier.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExprNamespaceDoc {
    pub roots: &'static [&'static str],
    pub display_path: &'static str,
    pub scope: &'static str,
    pub description: &'static str,
}

/// Authoritative list of built-in PZC expression namespaces.
pub const EXPR_BUILTIN_NAMESPACES: &[ExprNamespaceDoc] = &[
    ExprNamespaceDoc {
        roots: &["beat", "second"],
        display_path: "`beat`, `second`",
        scope: "Global",
        description: "Current musical beat (float view) and song time in seconds",
    },
    ExprNamespaceDoc {
        roots: &["deltaBeat", "distance", "index", "progress"],
        display_path: "`deltaBeat`, `distance`, `index`, `progress`",
        scope: "Target / Animator",
        description: "Target-bound note or cluster sampling variables",
    },
    ExprNamespaceDoc {
        roots: &["vars"],
        display_path: "`vars.<id>`",
        scope: "Global",
        description: "Named reusable typed variable declared in root `vars`",
    },
    ExprNamespaceDoc {
        roots: &["asset"],
        display_path: "`asset.<id>`",
        scope: "Global",
        description: "Declared package asset handle",
    },
    ExprNamespaceDoc {
        roots: &["shapes"],
        display_path: "`shapes.<id>`",
        scope: "Global",
        description: "Declared local-space shape definition",
    },
    ExprNamespaceDoc {
        roots: &["node"],
        display_path: "`node.<id>.<prop>`",
        scope: "Global",
        description: "Public or derived transform/channel property of another node",
    },
    ExprNamespaceDoc {
        roots: &["self", "parent"],
        display_path: "`self.<prop>`, `parent.<prop>`",
        scope: "Node",
        description: "Current node and direct parent coordinate space",
    },
    ExprNamespaceDoc {
        roots: &["base", "value"],
        display_path: "`base.<prop>`, `value`",
        scope: "Animator",
        description: "Pre-animator member snapshot and pre-op channel value",
    },
    ExprNamespaceDoc {
        roots: &["prev", "layer"],
        display_path: "`prev`, `layer.<id>.result`",
        scope: "Property Layer",
        description: "Value entering current layer and result of an earlier layer",
    },
    ExprNamespaceDoc {
        roots: &["stage"],
        display_path: "`stage.width`, `stage.height`",
        scope: "Post-Stage",
        description: "Resolved logical stage dimensions in design units (`du`)",
    },
    ExprNamespaceDoc {
        roots: &["viewport"],
        display_path: "`viewport.aspect`",
        scope: "Global",
        description: "Frozen physical output aspect ratio (`Wo / Ho`)",
    },
    ExprNamespaceDoc {
        roots: &["state", "baseScore", "chartScore"],
        display_path: "`state.<id>`, `baseScore`, `chartScore`",
        scope: "Rules / Visual",
        description: "Rule state snapshot and scoring metrics",
    },
    ExprNamespaceDoc {
        roots: &["event"],
        display_path: "`event.grade`",
        scope: "Hook (`judged`)",
        description: "Final judgement grade enum of the triggering note",
    },
    ExprNamespaceDoc {
        roots: &["signal"],
        display_path: "`signal.<name>.seen / age / count`",
        scope: "Visual Only",
        description: "Read-only visual signal snapshot (forbidden in rule closure)",
    },
    ExprNamespaceDoc {
        roots: &["mode"],
        display_path: "`mode.<var>`",
        scope: "Mode-Defined",
        description: "Read-only variables registered by the active `PzcModeSchema`",
    },
    ExprNamespaceDoc {
        roots: &["autoProgress"],
        display_path: "`autoProgress`",
        scope: "Media Playback",
        description: "Pre-integrated normalized playback progress in `[0, 1]`",
    },
];

/// Metadata for a built-in expression function.
/// Directly drives [`validate_builtin_call_signature`] and documentation generation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExprBuiltinFnDoc {
    pub name: &'static str,
    pub min_args: usize,
    pub max_args: usize,
    pub signature: &'static str,
    pub notes: &'static str,
}

/// Authoritative table of built-in PZC expression functions.
pub const EXPR_BUILTIN_FUNCTIONS: &[ExprBuiltinFnDoc] = &[
    ExprBuiltinFnDoc {
        name: "if",
        min_args: 3,
        max_args: 3,
        signature: "if(cond: bool, a: T, b: T) -> T",
        notes: "Short-circuiting conditional; both branches type- and dependency-checked",
    },
    ExprBuiltinFnDoc {
        name: "vec2",
        min_args: 2,
        max_args: 2,
        signature: "vec2(x: number, y: number) -> vec2",
        notes: "Constructs a 2D vector",
    },
    ExprBuiltinFnDoc {
        name: "ratio",
        min_args: 2,
        max_args: 2,
        signature: "ratio(w: number, h: number) -> ratio",
        notes: "Constructs a positive aspect ratio `w / h`",
    },
    ExprBuiltinFnDoc {
        name: "ratios",
        min_args: 0,
        max_args: 64,
        signature: "ratios(r1, r2, ...) -> ratios",
        notes: "Constructs a discrete strict aspect list (up to 64 entries)",
    },
    ExprBuiltinFnDoc {
        name: "abs",
        min_args: 1,
        max_args: 1,
        signature: "abs(x: number | int) -> number | int",
        notes: "Absolute value",
    },
    ExprBuiltinFnDoc {
        name: "min",
        min_args: 2,
        max_args: 2,
        signature: "min(a, b) -> number | int",
        notes: "Minimum of two numeric values",
    },
    ExprBuiltinFnDoc {
        name: "max",
        min_args: 2,
        max_args: 2,
        signature: "max(a, b) -> number | int",
        notes: "Maximum of two numeric values",
    },
    ExprBuiltinFnDoc {
        name: "clamp",
        min_args: 3,
        max_args: 3,
        signature: "clamp(x: number, lo: number, hi: number) -> number",
        notes: "Requires `lo <= hi`",
    },
    ExprBuiltinFnDoc {
        name: "lerp",
        min_args: 3,
        max_args: 3,
        signature: "lerp(a: T, b: T, u: number) -> T",
        notes: "Linear interpolation (extrapolation permitted)",
    },
    ExprBuiltinFnDoc {
        name: "smoothstep",
        min_args: 3,
        max_args: 3,
        signature: "smoothstep(lo: number, hi: number, x: number) -> number",
        notes: "Requires `lo < hi`; Hermite `u^2(3 - 2u)`",
    },
    ExprBuiltinFnDoc {
        name: "sinTurns",
        min_args: 1,
        max_args: 1,
        signature: "sinTurns(turns: number) -> number",
        notes: "Sine in full turns (`1.0 = 360 deg`)",
    },
    ExprBuiltinFnDoc {
        name: "cosTurns",
        min_args: 1,
        max_args: 1,
        signature: "cosTurns(turns: number) -> number",
        notes: "Cosine in full turns (`1.0 = 360 deg`)",
    },
    ExprBuiltinFnDoc {
        name: "tanTurns",
        min_args: 1,
        max_args: 1,
        signature: "tanTurns(turns: number) -> number",
        notes: "Tangent in full turns (`1.0 = 360 deg`; rejects odd quarter-turns)",
    },
    ExprBuiltinFnDoc {
        name: "formatInt",
        min_args: 1,
        max_args: 1,
        signature: "formatInt(n: int) -> text",
        notes: "Decimal integer string without grouping separators",
    },
    ExprBuiltinFnDoc {
        name: "formatFixed",
        min_args: 2,
        max_args: 2,
        signature: "formatFixed(x: number, digits: int) -> text",
        notes: "Fixed-precision decimal formatting (`digits` in `[0, 6]`)",
    },
    ExprBuiltinFnDoc {
        name: "sliceChars",
        min_args: 3,
        max_args: 3,
        signature: "sliceChars(s: text, start: int, end: int) -> text",
        notes: "Unicode scalar slice",
    },
    ExprBuiltinFnDoc {
        name: "place",
        min_args: 2,
        max_args: 2,
        signature: "place(shape, mat2d) -> region",
        notes: "Places a local shape into stage space",
    },
    ExprBuiltinFnDoc {
        name: "contains",
        min_args: 2,
        max_args: 2,
        signature: "contains(region, pt: vec2) -> bool",
        notes: "Point-in-region query",
    },
    ExprBuiltinFnDoc {
        name: "union",
        min_args: 2,
        max_args: 2,
        signature: "union(a: region, b: region) -> region",
        notes: "Boolean union of two stage-space regions",
    },
    ExprBuiltinFnDoc {
        name: "intersect",
        min_args: 2,
        max_args: 2,
        signature: "intersect(a: region, b: region) -> region",
        notes: "Boolean intersection of two stage-space regions",
    },
    ExprBuiltinFnDoc {
        name: "subtract",
        min_args: 2,
        max_args: 2,
        signature: "subtract(a: region, b: region) -> region",
        notes: "Boolean difference `a \\ b` of two stage-space regions",
    },
    ExprBuiltinFnDoc {
        name: "xor",
        min_args: 2,
        max_args: 2,
        signature: "xor(a: region, b: region) -> region",
        notes: "Boolean symmetric difference of two stage-space regions",
    },
    ExprBuiltinFnDoc {
        name: "pointAt",
        min_args: 2,
        max_args: 2,
        signature: "pointAt(path, u: number) -> vec2",
        notes: "Parametric point query on `shapes.<id>` path",
    },
    ExprBuiltinFnDoc {
        name: "pointAtLength",
        min_args: 2,
        max_args: 2,
        signature: "pointAtLength(path, s: number) -> vec2",
        notes: "Arc-length point query on `shapes.<id>` path",
    },
    ExprBuiltinFnDoc {
        name: "tangentAtLength",
        min_args: 2,
        max_args: 2,
        signature: "tangentAtLength(path, s: number) -> vec2",
        notes: "Arc-length unit tangent query on `shapes.<id>` path",
    },
    ExprBuiltinFnDoc {
        name: "length",
        min_args: 1,
        max_args: 1,
        signature: "length(path) -> number",
        notes: "Total arc length of `shapes.<id>` path",
    },
];

fn validate_node_prop_path(segs: &[String]) -> Result<String, String> {
    let mut parts: Vec<&str> = segs.iter().map(String::as_str).collect();
    let has_swizzle = parts.len() >= 2 && matches!(parts.last(), Some(&"x" | &"y"));
    if has_swizzle {
        let prefix = parts[..parts.len() - 1].join(".");
        let allowed = NODE_EXPR_PROPERTIES
            .iter()
            .any(|p| p.path == prefix && p.allow_xy_swizzle);
        if !allowed {
            return Err(format!(
                "invalid swizzle on node property `{}`",
                segs.join(".")
            ));
        }
        parts.pop();
    }
    let joined = parts.join(".");
    if NODE_EXPR_PROPERTIES.iter().any(|p| p.path == joined) {
        Ok(joined)
    } else {
        Err(format!("unknown node property `{}`", segs.join(".")))
    }
}

fn validate_builtin_call_signature(name: &str, argc: usize) -> Result<(), String> {
    let Some(spec) = EXPR_BUILTIN_FUNCTIONS.iter().find(|f| f.name == name) else {
        return Err(format!("unknown function `{name}`"));
    };
    if argc < spec.min_args || argc > spec.max_args {
        return Err(format!("wrong number of arguments ({argc}) for `{name}`"));
    }
    Ok(())
}

fn push_uniq(vec: &mut Vec<String>, item: String) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

// ============================================================================
// Lexer & Recursive Descent Parser
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Int(i64),
    Number(f64),
    Str(String),
    Ident(String),
    LParen,
    RParen,
    Comma,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Bang,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
    AndAnd,
    OrOr,
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b'.' => {
                tokens.push(Token::Dot);
                i += 1;
            }
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b'!' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Token::BangEq);
                    i += 2;
                } else {
                    tokens.push(Token::Bang);
                    i += 1;
                }
            }
            b'<' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Token::Le);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Token::Ge);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
            }
            b'=' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    tokens.push(Token::EqEq);
                    i += 2;
                } else {
                    return Err("assignment `=` is not allowed in expressions".to_string());
                }
            }
            b'&' => {
                if bytes.get(i + 1) == Some(&b'&') {
                    tokens.push(Token::AndAnd);
                    i += 2;
                } else {
                    return Err("expected `&&`".to_string());
                }
            }
            b'|' => {
                if bytes.get(i + 1) == Some(&b'|') {
                    tokens.push(Token::OrOr);
                    i += 2;
                } else {
                    return Err("expected `||`".to_string());
                }
            }
            b'"' => {
                let start = i;
                i += 1;
                let mut escaped = false;
                while i < bytes.len() {
                    let c = bytes[i];
                    if escaped {
                        escaped = false;
                        i += 1;
                    } else if c == b'\\' {
                        escaped = true;
                        i += 1;
                    } else if c == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                let raw = &src[start..i];
                let parsed: String = serde_json::from_str(raw)
                    .map_err(|e| format!("invalid string literal in expression: {e}"))?;
                tokens.push(Token::Str(parsed));
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0' && matches!(bytes.get(i + 1), Some(b'0'..=b'9')) {
                    return Err("leading zero not allowed in number literal".to_string());
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let mut is_float = false;
                if bytes.get(i) == Some(&b'.') {
                    is_float = true;
                    i += 1;
                    if !matches!(bytes.get(i), Some(b'0'..=b'9')) {
                        return Err("expected digit after decimal point".to_string());
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    is_float = true;
                    i += 1;
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    if !matches!(bytes.get(i), Some(b'0'..=b'9')) {
                        return Err("expected digit in exponent".to_string());
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let slice = &src[start..i];
                if !is_float {
                    if let Ok(v) = slice.parse::<i64>() {
                        tokens.push(Token::Int(v));
                        continue;
                    }
                }
                let f = slice
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number `{slice}`"))?;
                if !f.is_finite() {
                    return Err(format!("non-finite number `{slice}`"));
                }
                tokens.push(Token::Number(f));
            }
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token::Ident(src[start..i].to_string()));
            }
            other => {
                return Err(format!(
                    "unexpected character `{}` in expression",
                    other as char
                ));
            }
        }
    }
    Ok(tokens)
}

pub fn parse_expr(src: &str) -> Result<ExprAst, String> {
    let tokens = tokenize(src)?;
    if tokens.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut p = ExprParser { tokens, pos: 0 };
    let ast = p.parse_or()?;
    if p.pos != p.tokens.len() {
        return Err(format!("unexpected token `{:?}`", p.tokens[p.pos]));
    }
    Ok(ast)
}

struct ExprParser {
    tokens: Vec<Token>,
    pos: usize,
}

impl ExprParser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_or(&mut self) -> Result<ExprAst, String> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(&Token::OrOr) {
            self.pos += 1;
            let rhs = self.parse_and()?;
            lhs = ExprAst::Binary {
                op: BinaryOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<ExprAst, String> {
        let mut lhs = self.parse_equality()?;
        while self.peek() == Some(&Token::AndAnd) {
            self.pos += 1;
            let rhs = self.parse_equality()?;
            lhs = ExprAst::Binary {
                op: BinaryOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<ExprAst, String> {
        let lhs = self.parse_comparison()?;
        if let Some(op) = match self.peek() {
            Some(Token::EqEq) => Some(BinaryOp::Eq),
            Some(Token::BangEq) => Some(BinaryOp::Ne),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_comparison()?;
            if matches!(self.peek(), Some(Token::EqEq | Token::BangEq)) {
                return Err("chained equality comparisons are not allowed".to_string());
            }
            return Ok(ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self) -> Result<ExprAst, String> {
        let lhs = self.parse_add()?;
        if let Some(op) = match self.peek() {
            Some(Token::Lt) => Some(BinaryOp::Lt),
            Some(Token::Le) => Some(BinaryOp::Le),
            Some(Token::Gt) => Some(BinaryOp::Gt),
            Some(Token::Ge) => Some(BinaryOp::Ge),
            _ => None,
        } {
            self.pos += 1;
            let rhs = self.parse_add()?;
            if matches!(
                self.peek(),
                Some(Token::Lt | Token::Le | Token::Gt | Token::Ge)
            ) {
                return Err("chained relational comparisons are not allowed".to_string());
            }
            return Ok(ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<ExprAst, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_mul()?;
            lhs = ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<ExprAst, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinaryOp::Mul,
                Some(Token::Slash) => BinaryOp::Div,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<ExprAst, String> {
        match self.peek() {
            Some(Token::Minus) => {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                Ok(ExprAst::Unary {
                    op: UnaryOp::Neg,
                    rhs: Box::new(rhs),
                })
            }
            Some(Token::Bang) => {
                self.pos += 1;
                let rhs = self.parse_unary()?;
                Ok(ExprAst::Unary {
                    op: UnaryOp::Not,
                    rhs: Box::new(rhs),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<ExprAst, String> {
        let mut expr = self.parse_primary()?;
        while self.peek() == Some(&Token::Dot) {
            self.pos += 1;
            let Some(Token::Ident(field)) = self.next() else {
                return Err("expected identifier after `.`".to_string());
            };
            if let ExprAst::Path(ref mut segs) = expr {
                segs.push(field);
            } else {
                expr = ExprAst::FieldAccess {
                    base: Box::new(expr),
                    field,
                };
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<ExprAst, String> {
        match self.next() {
            Some(Token::Int(n)) => Ok(ExprAst::Int(n)),
            Some(Token::Number(f)) => Ok(ExprAst::Number(f)),
            Some(Token::Str(s)) => Ok(ExprAst::Text(s)),
            Some(Token::LParen) => {
                let inner = self.parse_or()?;
                if self.next() != Some(Token::RParen) {
                    return Err("expected `)`".to_string());
                }
                Ok(inner)
            }
            Some(Token::Ident(ident)) => {
                if self.peek() == Some(&Token::LParen) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(&Token::RParen) {
                        loop {
                            args.push(self.parse_or()?);
                            if self.peek() == Some(&Token::Comma) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if self.next() != Some(Token::RParen) {
                        return Err(format!("expected `)` closing call to `{ident}`"));
                    }
                    return Ok(ExprAst::Call { name: ident, args });
                }
                match ident.as_str() {
                    "true" => Ok(ExprAst::Bool(true)),
                    "false" => Ok(ExprAst::Bool(false)),
                    s if s.as_bytes().first().is_some_and(|b| b.is_ascii_uppercase()) => {
                        Ok(ExprAst::Grade(JudgeGrade(ident)))
                    }
                    _ => Ok(ExprAst::Path(vec![ident])),
                }
            }
            other => Err(format!("unexpected token `{other:?}` in expression")),
        }
    }
}

// ============================================================================
// Runtime Evaluation Provider
// ============================================================================

/// Callback trait allowing expression evaluation against compiled project state.
pub trait ExprEnv {
    fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String>;
    fn resolve_fast(&self, path: ResolvedPath) -> Result<ExprValue, String> {
        let _ = path;
        Err("fast path resolution unsupported in this context".to_string())
    }
    fn resolve_fast_f64(&self, path: ResolvedPath) -> Result<f64, String> {
        self.resolve_fast(path)?.as_number()
    }
    fn resolve_path_shape(&self, shape_name: &str) -> Result<Arc<EvalPath>, String>;
}

pub fn eval_expr(expr: &ExprAst, env: &dyn ExprEnv) -> Result<ExprValue, String> {
    eval_expr_inner(expr, env, 0)
}

/// Fast scalar evaluator for expressions expected to yield a numeric (`f64`) value.
/// Avoids constructing 56-byte [`ExprValue`]s and heap allocations for common arithmetic,
/// variable lookups, and math builtins while preserving exact validation semantics.
pub fn eval_expr_f64(expr: &ExprAst, env: &dyn ExprEnv) -> Result<f64, String> {
    eval_expr_f64_inner(expr, env, 0)
}

/// Fast boolean evaluator for expressions expected to yield a `bool` value.
/// Short-circuits `&&`/`||` and evaluates scalar comparisons directly on `f64` values.
pub fn eval_expr_bool(expr: &ExprAst, env: &dyn ExprEnv) -> Result<bool, String> {
    eval_expr_bool_inner(expr, env, 0)
}

fn eval_expr_f64_inner(expr: &ExprAst, env: &dyn ExprEnv, depth: usize) -> Result<f64, String> {
    if depth > MAX_EVAL_DEPTH {
        return Err("expression evaluation depth limit exceeded".to_string());
    }
    match expr {
        ExprAst::Number(f) => {
            if !f.is_finite() {
                return Err("non-finite number".to_string());
            }
            Ok(*f)
        }
        ExprAst::Int(n) => {
            if *n < SAFE_INT_MIN || *n > SAFE_INT_MAX {
                return Err(format!("integer {n} out of safe range"));
            }
            Ok(*n as f64)
        }
        ExprAst::Resolved(rp) => env.resolve_fast_f64(*rp),
        ExprAst::Unary {
            op: UnaryOp::Neg,
            rhs,
        } => {
            let v = eval_expr_f64_inner(rhs, env, depth + 1)?;
            Ok(-v)
        }
        ExprAst::Binary { op, lhs, rhs } => match op {
            BinaryOp::Add => {
                let a = eval_expr_f64_inner(lhs, env, depth + 1)?;
                let b = eval_expr_f64_inner(rhs, env, depth + 1)?;
                check_finite(a + b)
            }
            BinaryOp::Sub => {
                let a = eval_expr_f64_inner(lhs, env, depth + 1)?;
                let b = eval_expr_f64_inner(rhs, env, depth + 1)?;
                check_finite(a - b)
            }
            BinaryOp::Mul => {
                let a = eval_expr_f64_inner(lhs, env, depth + 1)?;
                let b = eval_expr_f64_inner(rhs, env, depth + 1)?;
                check_finite(a * b)
            }
            BinaryOp::Div => {
                let a = eval_expr_f64_inner(lhs, env, depth + 1)?;
                let b = eval_expr_f64_inner(rhs, env, depth + 1)?;
                if b == 0.0 {
                    return Err("division by zero".to_string());
                }
                check_finite(a / b)
            }
            _ => eval_expr_inner(expr, env, depth)?.as_number(),
        },
        ExprAst::Call { name, args } => match name.as_str() {
            "if" if args.len() == 3 => {
                if eval_expr_bool_inner(&args[0], env, depth + 1)? {
                    eval_expr_f64_inner(&args[1], env, depth + 1)
                } else {
                    eval_expr_f64_inner(&args[2], env, depth + 1)
                }
            }
            "clamp" if args.len() == 3 => {
                let x = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let lo = eval_expr_f64_inner(&args[1], env, depth + 1)?;
                let hi = eval_expr_f64_inner(&args[2], env, depth + 1)?;
                if lo > hi {
                    return Err(format!("clamp requires lo <= hi, got [{lo}, {hi}]"));
                }
                Ok(x.clamp(lo, hi))
            }
            "abs" if args.len() == 1 => Ok(eval_expr_f64_inner(&args[0], env, depth + 1)?.abs()),
            "min" if args.len() == 2 => {
                let a = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let b = eval_expr_f64_inner(&args[1], env, depth + 1)?;
                Ok(a.min(b))
            }
            "max" if args.len() == 2 => {
                let a = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let b = eval_expr_f64_inner(&args[1], env, depth + 1)?;
                Ok(a.max(b))
            }
            "lerp" if args.len() == 3 => {
                let a = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let b = eval_expr_f64_inner(&args[1], env, depth + 1)?;
                let u = eval_expr_f64_inner(&args[2], env, depth + 1)?;
                check_finite(a + (b - a) * u)
            }
            "smoothstep" if args.len() == 3 => {
                let lo = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let hi = eval_expr_f64_inner(&args[1], env, depth + 1)?;
                let x = eval_expr_f64_inner(&args[2], env, depth + 1)?;
                if lo >= hi {
                    return Err(format!("smoothstep requires lo < hi, got [{lo}, {hi}]"));
                }
                let u = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
                Ok(u * u * (3.0 - 2.0 * u))
            }
            "sinTurns" if args.len() == 1 => {
                let t = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                Ok((t * std::f64::consts::TAU).sin())
            }
            "cosTurns" if args.len() == 1 => {
                let t = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                Ok((t * std::f64::consts::TAU).cos())
            }
            "tanTurns" if args.len() == 1 => {
                let t = eval_expr_f64_inner(&args[0], env, depth + 1)?;
                let rad = t * std::f64::consts::TAU;
                let c = rad.cos();
                if c.abs() < 1e-12 {
                    return Err(format!("tanTurns({t}) undefined at odd quarter-turn"));
                }
                check_finite(rad.sin() / c)
            }
            _ => eval_expr_inner(expr, env, depth)?.as_number(),
        },
        _ => eval_expr_inner(expr, env, depth)?.as_number(),
    }
}

fn eval_expr_bool_inner(expr: &ExprAst, env: &dyn ExprEnv, depth: usize) -> Result<bool, String> {
    if depth > MAX_EVAL_DEPTH {
        return Err("expression evaluation depth limit exceeded".to_string());
    }
    match expr {
        ExprAst::Bool(b) => Ok(*b),
        ExprAst::Unary {
            op: UnaryOp::Not,
            rhs,
        } => Ok(!eval_expr_bool_inner(rhs, env, depth + 1)?),
        ExprAst::Binary { op, lhs, rhs } => match op {
            BinaryOp::And => {
                if !eval_expr_bool_inner(lhs, env, depth + 1)? {
                    return Ok(false);
                }
                eval_expr_bool_inner(rhs, env, depth + 1)
            }
            BinaryOp::Or => {
                if eval_expr_bool_inner(lhs, env, depth + 1)? {
                    return Ok(true);
                }
                eval_expr_bool_inner(rhs, env, depth + 1)
            }
            BinaryOp::Lt => Ok(
                eval_expr_f64_inner(lhs, env, depth + 1)?
                    < eval_expr_f64_inner(rhs, env, depth + 1)?,
            ),
            BinaryOp::Le => Ok(
                eval_expr_f64_inner(lhs, env, depth + 1)?
                    <= eval_expr_f64_inner(rhs, env, depth + 1)?,
            ),
            BinaryOp::Gt => Ok(
                eval_expr_f64_inner(lhs, env, depth + 1)?
                    > eval_expr_f64_inner(rhs, env, depth + 1)?,
            ),
            BinaryOp::Ge => Ok(
                eval_expr_f64_inner(lhs, env, depth + 1)?
                    >= eval_expr_f64_inner(rhs, env, depth + 1)?,
            ),
            _ => eval_expr_inner(expr, env, depth)?.as_bool(),
        },
        ExprAst::Call { name, args } if name == "if" && args.len() == 3 => {
            if eval_expr_bool_inner(&args[0], env, depth + 1)? {
                eval_expr_bool_inner(&args[1], env, depth + 1)
            } else {
                eval_expr_bool_inner(&args[2], env, depth + 1)
            }
        }
        _ => eval_expr_inner(expr, env, depth)?.as_bool(),
    }
}

const MAX_EVAL_DEPTH: usize = 128;

fn eval_expr_inner(expr: &ExprAst, env: &dyn ExprEnv, depth: usize) -> Result<ExprValue, String> {
    if depth > MAX_EVAL_DEPTH {
        return Err("expression evaluation depth limit exceeded".to_string());
    }
    match expr {
        ExprAst::Int(n) => {
            if *n < SAFE_INT_MIN || *n > SAFE_INT_MAX {
                return Err(format!("integer {n} out of safe range"));
            }
            Ok(ExprValue::Int(*n))
        }
        ExprAst::Number(f) => {
            if !f.is_finite() {
                return Err("non-finite number".to_string());
            }
            Ok(ExprValue::Number(*f))
        }
        ExprAst::Bool(b) => Ok(ExprValue::Bool(*b)),
        ExprAst::Text(s) => Ok(ExprValue::Text(s.clone())),
        ExprAst::Grade(g) => Ok(ExprValue::Grade(g.clone())),
        ExprAst::Path(segs) => env.resolve_path(segs),
        ExprAst::Resolved(rp) => env.resolve_fast(*rp),
        ExprAst::FieldAccess { base, field } => {
            let v = eval_expr_inner(base, env, depth + 1)?;
            let vec = v.as_vec2()?;
            match field.as_str() {
                "x" => Ok(ExprValue::Number(vec[0])),
                "y" => Ok(ExprValue::Number(vec[1])),
                _ => Err(format!("unknown field `.{field}`")),
            }
        }
        ExprAst::Unary { op, rhs } => {
            let v = eval_expr_inner(rhs, env, depth + 1)?;
            match op {
                UnaryOp::Not => Ok(ExprValue::Bool(!v.as_bool()?)),
                UnaryOp::Neg => match v {
                    ExprValue::Int(i) => {
                        let neg = i.checked_neg().ok_or("integer overflow")?;
                        check_safe_int(neg)?;
                        Ok(ExprValue::Int(neg))
                    }
                    ExprValue::Number(f) | ExprValue::Ratio(f) => Ok(ExprValue::Number(-f)),
                    ExprValue::Vec2([x, y]) => Ok(ExprValue::Vec2([-x, -y])),
                    _ => Err(format!("cannot negate {}", v.kind_name())),
                },
            }
        }
        ExprAst::Binary { op, lhs, rhs } => match op {
            BinaryOp::And => {
                let a = eval_expr_inner(lhs, env, depth + 1)?.as_bool()?;
                if !a {
                    return Ok(ExprValue::Bool(false));
                }
                let b = eval_expr_inner(rhs, env, depth + 1)?.as_bool()?;
                Ok(ExprValue::Bool(b))
            }
            BinaryOp::Or => {
                let a = eval_expr_inner(lhs, env, depth + 1)?.as_bool()?;
                if a {
                    return Ok(ExprValue::Bool(true));
                }
                let b = eval_expr_inner(rhs, env, depth + 1)?.as_bool()?;
                Ok(ExprValue::Bool(b))
            }
            _ => {
                let a = eval_expr_inner(lhs, env, depth + 1)?;
                let b = eval_expr_inner(rhs, env, depth + 1)?;
                eval_binary(*op, a, b)
            }
        },
        ExprAst::Call { name, args } => eval_call(name, args, env, depth + 1),
    }
}

fn check_safe_int(n: i64) -> Result<i64, String> {
    if !(SAFE_INT_MIN..=SAFE_INT_MAX).contains(&n) {
        return Err(format!("integer {n} out of safe range"));
    }
    Ok(n)
}

fn check_finite(x: f64) -> Result<f64, String> {
    if !x.is_finite() {
        return Err("non-finite floating-point result".to_string());
    }
    Ok(x)
}

fn eval_binary(op: BinaryOp, a: ExprValue, b: ExprValue) -> Result<ExprValue, String> {
    match op {
        BinaryOp::Add => match (a, b) {
            (ExprValue::Int(x), ExprValue::Int(y)) => {
                let s = x.checked_add(y).ok_or("integer overflow")?;
                Ok(ExprValue::Int(check_safe_int(s)?))
            }
            (ExprValue::Vec2(u), ExprValue::Vec2(v)) => Ok(ExprValue::Vec2([
                check_finite(u[0] + v[0])?,
                check_finite(u[1] + v[1])?,
            ])),
            (ExprValue::Color(u), ExprValue::Color(v)) => Ok(ExprValue::Color(LinearColor {
                r: check_finite(u.r + v.r)?,
                g: check_finite(u.g + v.g)?,
                b: check_finite(u.b + v.b)?,
                a: check_finite(u.a + v.a)?,
            })),
            (x, y) => Ok(ExprValue::Number(check_finite(
                x.as_number()? + y.as_number()?,
            )?)),
        },
        BinaryOp::Sub => match (a, b) {
            (ExprValue::Int(x), ExprValue::Int(y)) => {
                let d = x.checked_sub(y).ok_or("integer overflow")?;
                Ok(ExprValue::Int(check_safe_int(d)?))
            }
            (ExprValue::Vec2(u), ExprValue::Vec2(v)) => Ok(ExprValue::Vec2([
                check_finite(u[0] - v[0])?,
                check_finite(u[1] - v[1])?,
            ])),
            (ExprValue::Color(u), ExprValue::Color(v)) => Ok(ExprValue::Color(LinearColor {
                r: check_finite(u.r - v.r)?,
                g: check_finite(u.g - v.g)?,
                b: check_finite(u.b - v.b)?,
                a: check_finite(u.a - v.a)?,
            })),
            (x, y) => Ok(ExprValue::Number(check_finite(
                x.as_number()? - y.as_number()?,
            )?)),
        },
        BinaryOp::Mul => match (a, b) {
            (ExprValue::Int(x), ExprValue::Int(y)) => {
                let p = (x as i128) * (y as i128);
                let p64 = i64::try_from(p).map_err(|_| "integer overflow")?;
                Ok(ExprValue::Int(check_safe_int(p64)?))
            }
            (ExprValue::Vec2(u), ExprValue::Vec2(v)) => Ok(ExprValue::Vec2([
                check_finite(u[0] * v[0])?,
                check_finite(u[1] * v[1])?,
            ])),
            (ExprValue::Vec2(u), s) | (s, ExprValue::Vec2(u)) => {
                let k = s.as_number()?;
                Ok(ExprValue::Vec2([
                    check_finite(u[0] * k)?,
                    check_finite(u[1] * k)?,
                ]))
            }
            (ExprValue::Color(u), ExprValue::Color(v)) => Ok(ExprValue::Color(LinearColor {
                r: check_finite(u.r * v.r)?,
                g: check_finite(u.g * v.g)?,
                b: check_finite(u.b * v.b)?,
                a: check_finite(u.a * v.a)?,
            })),
            (ExprValue::Color(u), s) | (s, ExprValue::Color(u)) => {
                let k = s.as_number()?;
                Ok(ExprValue::Color(LinearColor {
                    r: check_finite(u.r * k)?,
                    g: check_finite(u.g * k)?,
                    b: check_finite(u.b * k)?,
                    a: check_finite(u.a * k)?,
                }))
            }
            (x, y) => Ok(ExprValue::Number(check_finite(
                x.as_number()? * y.as_number()?,
            )?)),
        },
        BinaryOp::Div => match (a, b) {
            (ExprValue::Vec2(u), ExprValue::Vec2(v)) => {
                if v[0] == 0.0 || v[1] == 0.0 {
                    return Err("division by zero".to_string());
                }
                Ok(ExprValue::Vec2([
                    check_finite(u[0] / v[0])?,
                    check_finite(u[1] / v[1])?,
                ]))
            }
            (ExprValue::Vec2(u), s) => {
                let k = s.as_number()?;
                if k == 0.0 {
                    return Err("division by zero".to_string());
                }
                Ok(ExprValue::Vec2([
                    check_finite(u[0] / k)?,
                    check_finite(u[1] / k)?,
                ]))
            }
            (x, y) => {
                let denom = y.as_number()?;
                if denom == 0.0 {
                    return Err("division by zero".to_string());
                }
                Ok(ExprValue::Number(check_finite(x.as_number()? / denom)?))
            }
        },
        BinaryOp::Lt => Ok(ExprValue::Bool(a.as_number()? < b.as_number()?)),
        BinaryOp::Le => Ok(ExprValue::Bool(a.as_number()? <= b.as_number()?)),
        BinaryOp::Gt => Ok(ExprValue::Bool(a.as_number()? > b.as_number()?)),
        BinaryOp::Ge => Ok(ExprValue::Bool(a.as_number()? >= b.as_number()?)),
        BinaryOp::Eq | BinaryOp::Ne => {
            let eq = match (&a, &b) {
                (ExprValue::Int(x), ExprValue::Int(y)) => x == y,
                (
                    ExprValue::Number(_) | ExprValue::Int(_) | ExprValue::Ratio(_),
                    ExprValue::Number(_) | ExprValue::Int(_) | ExprValue::Ratio(_),
                ) => a.as_number()? == b.as_number()?,
                (ExprValue::Bool(x), ExprValue::Bool(y)) => x == y,
                (ExprValue::Text(x), ExprValue::Text(y)) => x == y,
                (ExprValue::Grade(x), ExprValue::Grade(y)) => x == y,
                (ExprValue::Asset(x), ExprValue::Asset(y)) => x == y,
                _ => {
                    return Err(format!(
                        "cannot compare `{}` and `{}` for equality",
                        a.kind_name(),
                        b.kind_name()
                    ));
                }
            };
            Ok(ExprValue::Bool(if op == BinaryOp::Eq { eq } else { !eq }))
        }
        BinaryOp::And | BinaryOp::Or => unreachable!(),
    }
}

fn eval_call(
    name: &str,
    args: &[ExprAst],
    env: &dyn ExprEnv,
    depth: usize,
) -> Result<ExprValue, String> {
    if name == "if" {
        if args.len() != 3 {
            return Err("`if` expects 3 arguments".to_string());
        }
        let cond = eval_expr_inner(&args[0], env, depth)?.as_bool()?;
        return if cond {
            eval_expr_inner(&args[1], env, depth)
        } else {
            eval_expr_inner(&args[2], env, depth)
        };
    }

    // Path query functions take `shapes.<id>` directly so they can inspect the underlying EvalPath.
    if matches!(
        name,
        "pointAt" | "pointAtLength" | "tangentAtLength" | "length"
    ) {
        let shape_name = match &args[0] {
            ExprAst::Path(segs) if segs.len() == 2 && segs[0] == "shapes" => &segs[1],
            _ => {
                return Err(format!(
                    "`{name}` first argument must be a static `shapes.<id>` reference"
                ));
            }
        };
        let path = env.resolve_path_shape(shape_name)?;
        return match name {
            "length" => Ok(ExprValue::Number(path.total_length)),
            "pointAt" => {
                let u = eval_expr_inner(&args[1], env, depth)?.as_number()?;
                Ok(ExprValue::Vec2(path.point_at_param(u)))
            }
            "pointAtLength" => {
                let s = eval_expr_inner(&args[1], env, depth)?.as_number()?;
                let (pt, _) = path.sample_at_length(s, false, false);
                Ok(ExprValue::Vec2(pt))
            }
            "tangentAtLength" => {
                let s = eval_expr_inner(&args[1], env, depth)?.as_number()?;
                let (_, tan) = path.sample_at_length(s, false, false);
                Ok(ExprValue::Vec2(tan))
            }
            _ => unreachable!(),
        };
    }

    // Evaluate fixed-arity builtins on the stack without allocating a `Vec<ExprValue>`.
    match name {
        "vec2" => {
            let x = eval_expr_f64_inner(&args[0], env, depth)?;
            let y = eval_expr_f64_inner(&args[1], env, depth)?;
            return Ok(ExprValue::Vec2([check_finite(x)?, check_finite(y)?]));
        }
        "abs" => {
            let v = eval_expr_inner(&args[0], env, depth)?;
            return match v {
                ExprValue::Int(i) => Ok(ExprValue::Int(check_safe_int(i.abs())?)),
                _ => Ok(ExprValue::Number(v.as_number()?.abs())),
            };
        }
        "min" => {
            let a = eval_expr_inner(&args[0], env, depth)?;
            let b = eval_expr_inner(&args[1], env, depth)?;
            return match (&a, &b) {
                (ExprValue::Int(x), ExprValue::Int(y)) => Ok(ExprValue::Int((*x).min(*y))),
                _ => Ok(ExprValue::Number(a.as_number()?.min(b.as_number()?))),
            };
        }
        "max" => {
            let a = eval_expr_inner(&args[0], env, depth)?;
            let b = eval_expr_inner(&args[1], env, depth)?;
            return match (&a, &b) {
                (ExprValue::Int(x), ExprValue::Int(y)) => Ok(ExprValue::Int((*x).max(*y))),
                _ => Ok(ExprValue::Number(a.as_number()?.max(b.as_number()?))),
            };
        }
        "clamp" => {
            let x = eval_expr_f64_inner(&args[0], env, depth)?;
            let lo = eval_expr_f64_inner(&args[1], env, depth)?;
            let hi = eval_expr_f64_inner(&args[2], env, depth)?;
            if lo > hi {
                return Err(format!("clamp requires lo <= hi, got [{lo}, {hi}]"));
            }
            return Ok(ExprValue::Number(x.clamp(lo, hi)));
        }
        "lerp" => {
            let a = eval_expr_inner(&args[0], env, depth)?;
            let b = eval_expr_inner(&args[1], env, depth)?;
            let u = eval_expr_f64_inner(&args[2], env, depth)?;
            return match (&a, &b) {
                (ExprValue::Vec2(av), ExprValue::Vec2(bv)) => Ok(ExprValue::Vec2([
                    check_finite(av[0] + (bv[0] - av[0]) * u)?,
                    check_finite(av[1] + (bv[1] - av[1]) * u)?,
                ])),
                (ExprValue::Color(ac), ExprValue::Color(bc)) => Ok(ExprValue::Color(LinearColor {
                    r: check_finite(ac.r + (bc.r - ac.r) * u)?,
                    g: check_finite(ac.g + (bc.g - ac.g) * u)?,
                    b: check_finite(ac.b + (bc.b - ac.b) * u)?,
                    a: check_finite(ac.a + (bc.a - ac.a) * u)?,
                })),
                _ => {
                    let av = a.as_number()?;
                    let bv = b.as_number()?;
                    Ok(ExprValue::Number(check_finite(av + (bv - av) * u)?))
                }
            };
        }
        "smoothstep" => {
            let lo = eval_expr_f64_inner(&args[0], env, depth)?;
            let hi = eval_expr_f64_inner(&args[1], env, depth)?;
            let x = eval_expr_f64_inner(&args[2], env, depth)?;
            if lo >= hi {
                return Err(format!("smoothstep requires lo < hi, got [{lo}, {hi}]"));
            }
            let u = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
            return Ok(ExprValue::Number(u * u * (3.0 - 2.0 * u)));
        }
        "sinTurns" => {
            let t = eval_expr_f64_inner(&args[0], env, depth)?;
            return Ok(ExprValue::Number((t * std::f64::consts::TAU).sin()));
        }
        "cosTurns" => {
            let t = eval_expr_f64_inner(&args[0], env, depth)?;
            return Ok(ExprValue::Number((t * std::f64::consts::TAU).cos()));
        }
        "tanTurns" => {
            let t = eval_expr_f64_inner(&args[0], env, depth)?;
            let rad = t * std::f64::consts::TAU;
            let c = rad.cos();
            if c.abs() < 1e-12 {
                return Err(format!("tanTurns({t}) undefined at odd quarter-turn"));
            }
            return Ok(ExprValue::Number(check_finite(rad.sin() / c)?));
        }
        "formatInt" => {
            let n = eval_expr_inner(&args[0], env, depth)?.as_int()?;
            return Ok(ExprValue::Text(n.to_string()));
        }
        "formatFixed" => {
            let x = eval_expr_f64_inner(&args[0], env, depth)?;
            let d = eval_expr_inner(&args[1], env, depth)?.as_int()?;
            if !(0..=6).contains(&d) {
                return Err(format!(
                    "formatFixed(x, digits) requires digits in [0, 6], got {d}"
                ));
            }
            let prec = d as usize;
            return Ok(ExprValue::Text(format!("{x:.prec$}")));
        }
        "sliceChars" => {
            let v0 = eval_expr_inner(&args[0], env, depth)?;
            let s = v0.as_text()?;
            let start = eval_expr_inner(&args[1], env, depth)?.as_int()?;
            let end = eval_expr_inner(&args[2], env, depth)?.as_int()?;
            let total = s.chars().count() as i64;
            let lo = start.clamp(0, total) as usize;
            let hi = end.clamp(lo as i64, total) as usize;
            let out: String = s.chars().skip(lo).take(hi - lo).collect();
            return Ok(ExprValue::Text(out));
        }
        "ratio" => {
            let w = eval_expr_f64_inner(&args[0], env, depth)?;
            let h = eval_expr_f64_inner(&args[1], env, depth)?;
            if w <= 0.0 || h <= 0.0 {
                return Err(format!(
                    "ratio(w, h) requires positive arguments, got ({w}, {h})"
                ));
            }
            return Ok(ExprValue::Ratio(check_finite(w / h)?));
        }
        "ratios" => {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                out.push(eval_expr_inner(a, env, depth)?.as_ratio()?);
            }
            return Ok(ExprValue::Ratios(out));
        }
        "place" => {
            let v0 = eval_expr_inner(&args[0], env, depth)?;
            let v1 = eval_expr_inner(&args[1], env, depth)?;
            let shape = match &v0 {
                ExprValue::Shape(s) => Arc::clone(s),
                other => {
                    return Err(format!(
                        "place() arg 1 expected shape, got {}",
                        other.kind_name()
                    ));
                }
            };
            let mat = match v1 {
                ExprValue::Mat2D(m) => m,
                ref other => {
                    return Err(format!(
                        "place() arg 2 expected world matrix, got {}",
                        other.kind_name()
                    ));
                }
            };
            return Ok(ExprValue::Region(Arc::new(EvalRegion::place(shape, mat))));
        }
        "contains" => {
            let region = eval_expr_inner(&args[0], env, depth)?.as_region()?;
            let pt = eval_expr_inner(&args[1], env, depth)?.as_vec2()?;
            return Ok(ExprValue::Bool(region.contains(pt)));
        }
        "union" => {
            let r0 = eval_expr_inner(&args[0], env, depth)?.as_region()?;
            let r1 = eval_expr_inner(&args[1], env, depth)?.as_region()?;
            return Ok(ExprValue::Region(Arc::new(EvalRegion::Union(r0, r1))));
        }
        "intersect" => {
            let r0 = eval_expr_inner(&args[0], env, depth)?.as_region()?;
            let r1 = eval_expr_inner(&args[1], env, depth)?.as_region()?;
            return Ok(ExprValue::Region(Arc::new(EvalRegion::Intersect(r0, r1))));
        }
        "subtract" => {
            let r0 = eval_expr_inner(&args[0], env, depth)?.as_region()?;
            let r1 = eval_expr_inner(&args[1], env, depth)?.as_region()?;
            return Ok(ExprValue::Region(Arc::new(EvalRegion::Subtract(r0, r1))));
        }
        "xor" => {
            let r0 = eval_expr_inner(&args[0], env, depth)?.as_region()?;
            let r1 = eval_expr_inner(&args[1], env, depth)?.as_region()?;
            return Ok(ExprValue::Region(Arc::new(EvalRegion::Xor(r0, r1))));
        }
        _ => Err(format!("unknown function `{name}`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyEnv;
    impl ExprEnv for DummyEnv {
        fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String> {
            match segs
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .as_slice()
            {
                ["baseScore"] => Ok(ExprValue::Int(1_000_000)),
                ["state", "bonus"] => Ok(ExprValue::Int(5_000)),
                ["event", "grade"] => Ok(ExprValue::Grade(JudgeGrade::new("Perfect"))),
                ["signal", "flash", "seen"] => Ok(ExprValue::Bool(true)),
                ["signal", "flash", "age"] => Ok(ExprValue::Number(0.125)),
                _ => Err(format!("unhandled path {}", segs.join("."))),
            }
        }
        fn resolve_path_shape(&self, _: &str) -> Result<Arc<EvalPath>, String> {
            Err("no shapes".to_string())
        }
    }

    #[test]
    fn parses_and_evaluates_spec_expressions() {
        let env = DummyEnv;
        let e1 = parse_expr("baseScore + state.bonus").unwrap();
        assert_eq!(eval_expr(&e1, &env).unwrap(), ExprValue::Int(1_005_000));

        let e2 = parse_expr("event.grade == Perfect").unwrap();
        assert_eq!(eval_expr(&e2, &env).unwrap(), ExprValue::Bool(true));

        let e3 = parse_expr("signal.flash.seen && signal.flash.age < 0.25").unwrap();
        assert_eq!(eval_expr(&e3, &env).unwrap(), ExprValue::Bool(true));

        let e4 = parse_expr("clamp(1 - 4 * signal.flash.age, 0, 1)").unwrap();
        assert_eq!(eval_expr(&e4, &env).unwrap(), ExprValue::Number(0.5));

        let e5 = parse_expr("if(false, 1 / 0, formatInt(baseScore + state.bonus))").unwrap();
        assert_eq!(
            eval_expr(&e5, &env).unwrap(),
            ExprValue::Text("1005000".to_string())
        );

        // Chained comparisons must be rejected.
        assert!(parse_expr("1 < 2 < 3").is_err());
    }

    #[test]
    fn expr_metadata_tables_stay_aligned_with_validator() {
        use crate::ast::{Ease, ValueType};

        // Every named easing round-trips between ALL_NAMED, as_name(), and from_name().
        for ease in Ease::ALL_NAMED {
            let name = ease.as_name().expect("named ease must have a name");
            assert_eq!(Ease::from_name(name), Some(*ease));
        }

        // Every ValueType has a unique non-empty name.
        let mut seen_types = std::collections::BTreeSet::new();
        for vt in ValueType::ALL {
            assert!(seen_types.insert(vt.as_name()));
        }

        // Every built-in function entry is accepted at its min/max arity.
        for f in EXPR_BUILTIN_FUNCTIONS {
            validate_builtin_call_signature(f.name, f.min_args)
                .unwrap_or_else(|e| panic!("{} min_args failed: {e}", f.name));
            validate_builtin_call_signature(f.name, f.max_args)
                .unwrap_or_else(|e| panic!("{} max_args failed: {e}", f.name));
        }

        // Every node property entry passes validation (plus `.x`/`.y` when swizzle is allowed).
        for prop in NODE_EXPR_PROPERTIES {
            let segs: Vec<String> = prop.path.split('.').map(String::from).collect();
            assert_eq!(validate_node_prop_path(&segs).unwrap(), prop.path);
            let mut with_x = segs.clone();
            with_x.push("x".to_string());
            assert_eq!(
                validate_node_prop_path(&with_x).is_ok(),
                prop.allow_xy_swizzle,
                "swizzle mismatch for {}",
                prop.path
            );
        }
    }
}
