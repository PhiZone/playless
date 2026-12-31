//! Read-only scene state snapshot and property channel sampling queries for [`CompiledProject`].

use serde::{Deserialize, Serialize};

use crate::ast::{Axis, LinearColor, NodeKindTag};
use crate::channel::{
    CompiledColor, CompiledNumber, CompiledSource, CompiledVec2, CompiledVec2LayerValue,
    CompiledVec2Source, LayerOverlayEnv, TrackSampleCtx, blend_color, blend_scalar, blend_vec2,
    eval_color_source, eval_discrete_track, eval_num_source,
};
use crate::compiler::{
    CompiledProject, CompiledTypedProperty, PoseView, ProjectEvalEnv, RuleEvalSnapshot,
};
use crate::expr::{ExprValue, eval_expr};
use crate::geometry::{Mat2D, StageLayout};

/// Serializable evaluated stage geometry at a query timestamp.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneStageSnapshot {
    pub design_du: [f64; 2],
    pub aspect: f64,
    pub rect_px: [f64; 4],
    pub width_du: f64,
    pub height_du: f64,
    pub px_per_du: f64,
}

impl From<StageLayout> for SceneStageSnapshot {
    fn from(s: StageLayout) -> Self {
        Self {
            design_du: s.design_du,
            aspect: s.aspect,
            rect_px: s.rect_px,
            width_du: s.stage_du[0],
            height_du: s.stage_du[1],
            px_per_du: s.px_per_du,
        }
    }
}

/// Serializable evaluated local transform and world affine matrix for a single node.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneTransformSnapshot {
    pub position: [f64; 2],
    pub rotation: f64,
    pub scale: [f64; 2],
    pub anchor: [f64; 2],
    pub skew_x: f64,
    /// Affine 2D world matrix `[a, b, c, d, tx, ty]` in design units.
    pub world_matrix: [f64; 6],
    pub world_pivot: [f64; 2],
    pub world_rotation: f64,
}

fn mat_to_array(m: Mat2D) -> [f64; 6] {
    [m.a, m.b, m.c, m.d, m.tx, m.ty]
}

fn kind_tag_str(tag: NodeKindTag) -> &'static str {
    match tag {
        NodeKindTag::Group => "group",
        NodeKindTag::Shape => "shape",
        NodeKindTag::Image => "image",
        NodeKindTag::Sprite => "sprite",
        NodeKindTag::Video => "video",
        NodeKindTag::Text => "text",
        NodeKindTag::Hud => "hud",
        NodeKindTag::Note => "note",
        NodeKindTag::Adjustment => "adjustment",
    }
}

/// Serializable evaluated state of one scene node at a query timestamp.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneNodeSnapshot {
    pub id: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub active: bool,
    pub visible: bool,
    pub z_index: f64,
    pub opacity: f64,
    pub tint_srgb: [f32; 4],
    pub transform: SceneTransformSnapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note_distance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note_delta_beat: Option<f64>,
}

/// Complete read-only scene snapshot evaluated at a timestamp and viewport size.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneSnapshot {
    pub time_ns: i64,
    pub beat: f64,
    pub stage: SceneStageSnapshot,
    pub nodes: Vec<SceneNodeSnapshot>,
}

/// Target property addressed by [`ChannelSampleRequest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ChannelTarget {
    /// A node channel such as `"transform.position"`, `"transform.rotation"`, `"transform.scale"`,
    /// `"transform.anchor"`, `"transform.skewX"`, `"opacity"`, `"zIndex"`, or `"tint"`.
    NodeProperty { node_id: String, property: String },
    /// A root typed variable in `vars.<name>`.
    Var { name: String },
}

/// Sampling axis for [`ChannelSampleRequest`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SampleDomain {
    Beat,
    Second,
}

/// Request to evaluate a property channel across a uniform sample grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelSampleRequest {
    pub target: ChannelTarget,
    pub domain: SampleDomain,
    pub start: f64,
    pub end: f64,
    /// Number of samples in `[1, 4096]`.
    pub samples: usize,
    #[serde(default)]
    pub include_layers: bool,
    #[serde(default = "default_viewport_px")]
    pub viewport_px: [f64; 2],
}

fn default_viewport_px() -> [f64; 2] {
    [1920.0, 1080.0]
}

/// Sampled value at a single coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "camelCase")]
pub enum ChannelSampleValue {
    Number(f64),
    Vec2([f64; 2]),
    Color([f32; 4]),
    Bool(bool),
    Int(i64),
}

/// Cumulative output of one property layer across the sample grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelLayerSamples {
    pub id: String,
    pub values: Vec<ChannelSampleValue>,
}

/// Uniformly sampled property curve over a beat or second interval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelSamples {
    pub domain: SampleDomain,
    pub coords: Vec<f64>,
    pub values: Vec<ChannelSampleValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base: Option<Vec<ChannelSampleValue>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<ChannelLayerSamples>,
}

enum SampleableRef<'a> {
    Number(&'a CompiledNumber),
    Vec2(&'a CompiledVec2),
    Color(&'a CompiledColor),
    Bool(&'a CompiledSource<bool>),
    Int(&'a CompiledSource<i64>),
    DefaultNumber(f64),
    DefaultVec2([f64; 2]),
    DefaultColor(LinearColor),
    DefaultBool(bool),
}

impl CompiledProject {
    /// Evaluates and returns a serializable [`SceneSnapshot`] at `time_ns` and `viewport_px`.
    pub fn query_scene(
        &self,
        time_ns: i64,
        viewport_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<SceneSnapshot, String> {
        let (stage, _vars, poses) = self.eval_scene_at(time_ns, viewport_px, rule_snap)?;
        let beat = self.timeline.beat_at_ns(time_ns);
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (idx, spec) in self.project.nodes.iter().enumerate() {
            let cn = &self.nodes[idx];
            let pose = &poses[idx];
            let active = cn.start_ns.is_none_or(|s| time_ns >= s)
                && cn.end_ns.is_none_or(|e| time_ns < e);
            let is_note = cn.note.is_some();
            nodes.push(SceneNodeSnapshot {
                id: spec.id.clone(),
                kind: kind_tag_str(spec.kind.tag()).to_string(),
                parent: spec.parent.clone(),
                active,
                visible: pose.visible,
                z_index: pose.z_index,
                opacity: pose.opacity,
                tint_srgb: pose.tint.to_srgb_f32(),
                transform: SceneTransformSnapshot {
                    position: pose.transform.position,
                    rotation: pose.transform.rotation,
                    scale: pose.transform.scale,
                    anchor: pose.transform.anchor,
                    skew_x: pose.transform.skew_x,
                    world_matrix: mat_to_array(pose.world),
                    world_pivot: pose.world_pivot,
                    world_rotation: pose.world_rotation,
                },
                note_distance: is_note.then_some(pose.note_distance),
                note_delta_beat: is_note.then_some(pose.note_delta_beat),
            });
        }
        Ok(SceneSnapshot {
            time_ns,
            beat,
            stage: stage.into(),
            nodes,
        })
    }

    /// Samples a node property channel or root `vars.<name>` uniformly across `[start, end]`.
    pub fn sample_channel(
        &self,
        req: &ChannelSampleRequest,
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<ChannelSamples, String> {
        if !req.start.is_finite() || !req.end.is_finite() {
            return Err("sample range must be finite".to_string());
        }
        let count = req.samples.clamp(1, 4096);
        let vp = [req.viewport_px[0].max(1.0), req.viewport_px[1].max(1.0)];
        let vp_aspect = vp[0] / vp[1];

        let (self_idx, parent_idx, sampleable) = match &req.target {
            ChannelTarget::NodeProperty { node_id, property } => {
                let &idx = self
                    .node_index
                    .get(node_id)
                    .ok_or_else(|| format!("unknown node `{node_id}`"))?;
                let cn = &self.nodes[idx];
                let target = match property.as_str() {
                    "transform.position" => match &cn.transform.position {
                        Some(p) => SampleableRef::Vec2(p),
                        None => SampleableRef::DefaultVec2([0.0, 0.0]),
                    },
                    "transform.rotation" => match &cn.transform.rotation {
                        Some(p) => SampleableRef::Number(p),
                        None => SampleableRef::DefaultNumber(0.0),
                    },
                    "transform.scale" => match &cn.transform.scale {
                        Some(p) => SampleableRef::Vec2(p),
                        None => SampleableRef::DefaultVec2([1.0, 1.0]),
                    },
                    "transform.anchor" => match &cn.transform.anchor {
                        Some(p) => SampleableRef::Vec2(p),
                        None => SampleableRef::DefaultVec2([0.0, 0.0]),
                    },
                    "transform.skewX" => match &cn.transform.skew_x {
                        Some(p) => SampleableRef::Number(p),
                        None => SampleableRef::DefaultNumber(0.0),
                    },
                    "opacity" => match &cn.opacity {
                        Some(p) => SampleableRef::Number(p),
                        None => SampleableRef::DefaultNumber(1.0),
                    },
                    "zIndex" => match &cn.z_index {
                        Some(p) => SampleableRef::Number(p),
                        None => SampleableRef::DefaultNumber(0.0),
                    },
                    "tint" => match &cn.tint {
                        Some(p) => SampleableRef::Color(p),
                        None => SampleableRef::DefaultColor(LinearColor::WHITE),
                    },
                    "visible" => match &cn.visible {
                        Some(p) => SampleableRef::Bool(p),
                        None => SampleableRef::DefaultBool(true),
                    },
                    other => {
                        return Err(format!(
                            "unsupported node channel `{other}` on node `{node_id}`"
                        ));
                    }
                };
                (Some(idx), cn.parent_idx, target)
            }
            ChannelTarget::Var { name } => {
                let prop = self
                    .vars
                    .get(name)
                    .ok_or_else(|| format!("unknown variable `{name}`"))?;
                let target = match prop {
                    CompiledTypedProperty::Number(p) => SampleableRef::Number(p),
                    CompiledTypedProperty::Vec2(p) => SampleableRef::Vec2(p),
                    CompiledTypedProperty::Color(p) => SampleableRef::Color(p),
                    CompiledTypedProperty::Bool(p) => SampleableRef::Bool(p),
                    CompiledTypedProperty::Int(p) => SampleableRef::Int(p),
                    other => {
                        return Err(format!(
                            "variable `{name}` of type `{}` is not numeric/color/bool sampleable",
                            other.value_type().as_name()
                        ));
                    }
                };
                (None, None, target)
            }
        };

        let mut coords = Vec::with_capacity(count);
        let mut values = Vec::with_capacity(count);
        let mut base_vals = if req.include_layers {
            Some(Vec::with_capacity(count))
        } else {
            None
        };
        let mut layer_vecs: Vec<ChannelLayerSamples> = if req.include_layers {
            match sampleable {
                SampleableRef::Number(CompiledNumber::Layered { layers, .. }) => layers
                    .iter()
                    .map(|l| ChannelLayerSamples {
                        id: l.id.clone(),
                        values: Vec::with_capacity(count),
                    })
                    .collect(),
                SampleableRef::Vec2(CompiledVec2::Layered { layers, .. }) => layers
                    .iter()
                    .map(|l| ChannelLayerSamples {
                        id: l.id.clone(),
                        values: Vec::with_capacity(count),
                    })
                    .collect(),
                SampleableRef::Color(CompiledColor::Layered { layers, .. }) => layers
                    .iter()
                    .map(|l| ChannelLayerSamples {
                        id: l.id.clone(),
                        values: Vec::with_capacity(count),
                    })
                    .collect(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };

        for i in 0..count {
            let u = if count == 1 {
                0.0
            } else {
                i as f64 / (count - 1) as f64
            };
            let coord = req.start + (req.end - req.start) * u;
            let (time_sec, beat) = match req.domain {
                SampleDomain::Beat => (self.timeline.beat_f64_to_sec(coord), coord),
                SampleDomain::Second => (coord, self.timeline.beat_at_sec(coord)),
            };
            let time_ns = (time_sec * 1e9).round() as i64;
            let (stage, vars, poses) = self.eval_scene_at(time_ns, vp, rule_snap)?;
            let (note_delta_beat, note_distance) = self_idx
                .map(|idx| (poses[idx].note_delta_beat, poses[idx].note_distance))
                .unwrap_or((0.0, 0.0));
            let tctx = TrackSampleCtx {
                beat,
                second: time_sec,
                delta_beat: note_delta_beat,
                distance: note_distance,
                index: 0.0,
                progress: 0.0,
            };
            let env = ProjectEvalEnv {
                compiled: self,
                tctx,
                stage: Some(stage),
                viewport_aspect: vp_aspect,
                rule_snap,
                var_values: crate::compiler::VarLookup::Map(&vars),
                node_poses: PoseView::Ready(&poses),
                self_idx,
                parent_idx,
                base_pose: None,
                anim_value: None,
                auto_progress: None,
                hit_space: None,
            };

            coords.push(coord);
            match sampleable {
                SampleableRef::DefaultNumber(v) => {
                    let sv = ChannelSampleValue::Number(v);
                    if let Some(b) = &mut base_vals {
                        b.push(sv.clone());
                    }
                    values.push(sv);
                }
                SampleableRef::DefaultVec2(v) => {
                    let sv = ChannelSampleValue::Vec2(v);
                    if let Some(b) = &mut base_vals {
                        b.push(sv.clone());
                    }
                    values.push(sv);
                }
                SampleableRef::DefaultColor(c) => {
                    let sv = ChannelSampleValue::Color(c.to_srgb_f32());
                    if let Some(b) = &mut base_vals {
                        b.push(sv.clone());
                    }
                    values.push(sv);
                }
                SampleableRef::DefaultBool(v) => {
                    let sv = ChannelSampleValue::Bool(v);
                    if let Some(b) = &mut base_vals {
                        b.push(sv.clone());
                    }
                    values.push(sv);
                }
                SampleableRef::Number(p) => {
                    let final_v = p.eval(&tctx, &env)?;
                    if req.include_layers {
                        match p {
                            CompiledNumber::Source(_) => {
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Number(final_v));
                                }
                            }
                            CompiledNumber::Layered { base, layers } => {
                                let mut cur = eval_num_source(base, &tctx, &env, false)?;
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Number(cur));
                                }
                                let mut results: Vec<(&str, ExprValue)> =
                                    Vec::with_capacity(layers.len());
                                for (li, l) in layers.iter().enumerate() {
                                    let layer_env = LayerOverlayEnv {
                                        inner: &env,
                                        prev: ExprValue::Number(cur),
                                        results: &results,
                                    };
                                    let w = match &l.weight {
                                        Some(ws) => eval_num_source(ws, &tctx, &layer_env, false)?,
                                        None => 1.0,
                                    };
                                    let a = eval_num_source(&l.value, &tctx, &layer_env, false)?;
                                    cur = blend_scalar(l.op, cur, a, w);
                                    results.push((l.id.as_str(), ExprValue::Number(cur)));
                                    if let Some(dst) = layer_vecs.get_mut(li) {
                                        dst.values.push(ChannelSampleValue::Number(cur));
                                    }
                                }
                            }
                        }
                    }
                    values.push(ChannelSampleValue::Number(final_v));
                }
                SampleableRef::Vec2(p) => {
                    let final_v = p.eval(&tctx, &env)?;
                    if req.include_layers {
                        match p {
                            CompiledVec2::Source(_) => {
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Vec2(final_v));
                                }
                            }
                            CompiledVec2::Layered { base, layers } => {
                                let mut cur = base.eval_sided(&tctx, &env, false)?;
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Vec2(cur));
                                }
                                let mut results: Vec<(&str, ExprValue)> =
                                    Vec::with_capacity(layers.len());
                                for (li, l) in layers.iter().enumerate() {
                                    match &l.value {
                                        CompiledVec2LayerValue::Vec2(v) => {
                                            let layer_env = LayerOverlayEnv {
                                                inner: &env,
                                                prev: ExprValue::Vec2(cur),
                                                results: &results,
                                            };
                                            let w = match &l.weight {
                                                Some(ws) => {
                                                    eval_num_source(ws, &tctx, &layer_env, false)?
                                                }
                                                None => 1.0,
                                            };
                                            let a = v.eval_sided(&tctx, &layer_env, false)?;
                                            cur = blend_vec2(l.op, cur, a, w);
                                        }
                                        CompiledVec2LayerValue::Axis(axis, s) => {
                                            let comp = match axis {
                                                Axis::X => cur[0],
                                                Axis::Y => cur[1],
                                            };
                                            let layer_env = LayerOverlayEnv {
                                                inner: &env,
                                                prev: ExprValue::Number(comp),
                                                results: &results,
                                            };
                                            let w = match &l.weight {
                                                Some(ws) => {
                                                    eval_num_source(ws, &tctx, &layer_env, false)?
                                                }
                                                None => 1.0,
                                            };
                                            let a = eval_num_source(s, &tctx, &layer_env, false)?;
                                            let updated = blend_scalar(l.op, comp, a, w);
                                            match axis {
                                                Axis::X => cur[0] = updated,
                                                Axis::Y => cur[1] = updated,
                                            }
                                        }
                                    }
                                    results.push((l.id.as_str(), ExprValue::Vec2(cur)));
                                    if let Some(dst) = layer_vecs.get_mut(li) {
                                        dst.values.push(ChannelSampleValue::Vec2(cur));
                                    }
                                }
                            }
                        }
                    }
                    values.push(ChannelSampleValue::Vec2(final_v));
                }
                SampleableRef::Color(p) => {
                    let final_c = p.eval(&tctx, &env)?;
                    if req.include_layers {
                        match p {
                            CompiledColor::Source(_) => {
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Color(final_c.to_srgb_f32()));
                                }
                            }
                            CompiledColor::Layered { base, layers } => {
                                let mut cur = eval_color_source(base, &tctx, &env)?;
                                if let Some(b) = &mut base_vals {
                                    b.push(ChannelSampleValue::Color(cur.to_srgb_f32()));
                                }
                                let mut results: Vec<(&str, ExprValue)> =
                                    Vec::with_capacity(layers.len());
                                for (li, l) in layers.iter().enumerate() {
                                    let layer_env = LayerOverlayEnv {
                                        inner: &env,
                                        prev: ExprValue::Color(cur),
                                        results: &results,
                                    };
                                    let w = match &l.weight {
                                        Some(ws) => eval_num_source(ws, &tctx, &layer_env, false)?,
                                        None => 1.0,
                                    };
                                    let a = eval_color_source(&l.value, &tctx, &layer_env)?;
                                    cur = blend_color(l.op, cur, a, w);
                                    results.push((l.id.as_str(), ExprValue::Color(cur)));
                                    if let Some(dst) = layer_vecs.get_mut(li) {
                                        dst.values
                                            .push(ChannelSampleValue::Color(cur.to_srgb_f32()));
                                    }
                                }
                            }
                        }
                    }
                    values.push(ChannelSampleValue::Color(final_c.to_srgb_f32()));
                }
                SampleableRef::Bool(src) => {
                    let b = match src {
                        CompiledSource::Const(v) => *v,
                        CompiledSource::Track(tr) => {
                            eval_discrete_track(tr, tctx.domain_value(tr.over))
                        }
                        CompiledSource::Expr(ast) => match eval_expr(ast, &env)? {
                            ExprValue::Bool(v) => v,
                            other => {
                                return Err(format!("expected bool expression, got {other:?}"));
                            }
                        },
                    };
                    let sv = ChannelSampleValue::Bool(b);
                    if let Some(bv) = &mut base_vals {
                        bv.push(sv.clone());
                    }
                    values.push(sv);
                }
                SampleableRef::Int(src) => {
                    let n = match src {
                        CompiledSource::Const(v) => *v,
                        CompiledSource::Track(tr) => {
                            eval_discrete_track(tr, tctx.domain_value(tr.over))
                        }
                        CompiledSource::Expr(ast) => match eval_expr(ast, &env)? {
                            ExprValue::Int(v) => v,
                            other => {
                                return Err(format!("expected int expression, got {other:?}"));
                            }
                        },
                    };
                    let sv = ChannelSampleValue::Int(n);
                    if let Some(bv) = &mut base_vals {
                        bv.push(sv.clone());
                    }
                    values.push(sv);
                }
            }
        }

        // Suppress unused import warning on CompiledVec2Source while keeping it clear for readability.
        let _ = std::marker::PhantomData::<CompiledVec2Source>;

        Ok(ChannelSamples {
            domain: req.domain,
            coords,
            values,
            base: base_vals,
            layers: layer_vecs,
        })
    }
}
