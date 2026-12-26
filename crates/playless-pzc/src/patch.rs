//! Structured incremental mutation (`PzcPatch`) and atomic recompilation for [`CompiledProject`].
//!
//! Mutations are applied atomically against a staged copy of [`PzcProject`]: if validation or
//! semantic compilation fails, the previous [`CompiledProject`] remains untouched. When a patch
//! updates existing nodes without changing scene topology, tags, masks, effects, hit regions, or
//! animator/hook bindings, only the affected [`CompiledNode`] entries are recompiled in place.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ast::{
    Diagnostic, DiagnosticStage, NodeKindSpec, NodeSpec, PzcProject, is_valid_id, parse_animator,
    parse_event, parse_meta, parse_node, parse_project_value_with_schema, parse_rules,
    parse_scroll, parse_shape, parse_single_asset, parse_stage, parse_timing, parse_variable,
};
use crate::channel::{CompiledColor, CompiledNumber, CompiledSource};
use crate::compiler::{CompiledNoteInfo, CompiledProject, CompiledTransform};
use crate::json_strict::JsonValue;
use crate::mode_schema::{PzcModeSchema, is_valid_capability_id};
use crate::timing::TimeSpec;

/// Structured mutation applied to a [`CompiledProject`].
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase")]
pub enum PzcPatch {
    /// Replaces the existing node matching `node.id`, or appends a new node if absent.
    UpsertNode { node: Value },
    /// Removes the node matching `id`.
    RemoveNode { id: String },
    /// Inserts or replaces a root `shapes.<id>` definition.
    UpsertShape { id: String, shape: Value },
    /// Removes a root `shapes.<id>` definition.
    RemoveShape { id: String },
    /// Inserts or replaces a root `scrolls.<id>` definition.
    UpsertScroll { id: String, scroll: Value },
    /// Removes a root `scrolls.<id>` definition.
    RemoveScroll { id: String },
    /// Inserts or replaces a root `vars.<id>` typed property.
    UpsertVar { id: String, value: Value },
    /// Removes a root `vars.<id>` typed property.
    RemoveVar { id: String },
    /// Inserts or replaces a root `assets.<id>` declaration.
    UpsertAsset { id: String, asset: Value },
    /// Removes a root `assets.<id>` declaration.
    RemoveAsset { id: String },
    /// Replaces an existing static event matching `event.id`, or appends a new one.
    UpsertEvent { event: Value },
    /// Removes the static event matching `id`.
    RemoveEvent { id: String },
    /// Replaces an existing animator matching `animator.id`, or appends a new one.
    UpsertAnimator { animator: Value },
    /// Removes the animator matching `id`.
    RemoveAnimator { id: String },
    /// Replaces root `timing`.
    SetTiming { timing: Value },
    /// Replaces root `stage`.
    SetStage { stage: Value },
    /// Replaces root `meta`.
    SetMeta { meta: Value },
    /// Replaces root `rules`.
    SetRules { rules: Value },
    /// Replaces root `requires`.
    SetRequires { requires: Vec<String> },
    /// Replaces the entire `pzc/1` document.
    ReplaceProject { project: Value },
    /// Applies a sequence of patches as one atomic transaction.
    Batch { patches: Vec<PzcPatch> },
}

/// Summary returned after successfully applying a [`PzcPatch`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatchReport {
    /// `true` when the entire [`CompiledProject`] was rebuilt; `false` on the in-place fast path.
    pub full_rebuild: bool,
    /// Node identifiers inserted, modified, or removed by this patch.
    pub touched_nodes: Vec<String>,
    /// `true` when root `assets` declarations changed.
    pub assets_changed: bool,
    /// `true` when root `timing` changed.
    pub timing_changed: bool,
    /// Non-fatal diagnostics produced by the resulting compiled project.
    pub diagnostics: Vec<Diagnostic>,
}

fn to_strict(val: &Value, pointer: &str) -> Result<JsonValue, Diagnostic> {
    JsonValue::from_serde_value(val).map_err(|msg| {
        Diagnostic::error(
            DiagnosticStage::Structure,
            pointer,
            format!("invalid JSON value: {msg}"),
        )
    })
}

fn validate_key_id(id: &str, pointer: &str) -> Result<(), Diagnostic> {
    if !is_valid_id(id) {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            pointer,
            format!("invalid identifier `{id}`"),
        ));
    }
    Ok(())
}

#[derive(Default)]
struct PatchMeta {
    touched_nodes: Vec<String>,
    assets_changed: bool,
    timing_changed: bool,
    /// Candidate node indices eligible for in-place node recompilation if every sub-patch qualifies.
    fast_node_updates: Vec<(usize, NodeSpec)>,
    force_full_rebuild: bool,
}

impl PatchMeta {
    fn record_node(&mut self, id: &str) {
        if !self.touched_nodes.iter().any(|existing| existing == id) {
            self.touched_nodes.push(id.to_string());
        }
    }
}

fn can_fast_update_node(old: &NodeSpec, new: &NodeSpec, compiled: &CompiledProject) -> bool {
    // Topology, tags, masks, effects, or kind-tag changes require full validation/topological rebuild.
    if old.id != new.id
        || old.parent != new.parent
        || old.tags != new.tags
        || old.kind.tag() != new.kind.tag()
        || !old.masks.is_empty()
        || !new.masks.is_empty()
        || !old.effects.is_empty()
        || !new.effects.is_empty()
    {
        return false;
    }
    // If any animator or hook exists, note beat/member changes may alter animator membership or hook purity.
    if !compiled.animators.is_empty() || !compiled.hooks.is_empty() {
        return false;
    }
    // Fast path covers Group and Note nodes with straightforward property/timing updates (no custom hit regions/expressions).
    match (&old.kind, &new.kind) {
        (NodeKindSpec::Group, NodeKindSpec::Group) => true,
        (
            NodeKindSpec::Note {
                playable: old_p,
                hit: old_h,
                feedback: old_fb,
                ..
            },
            NodeKindSpec::Note {
                playable: new_p,
                hit: new_h,
                feedback: new_fb,
                scroll: new_scroll,
                ..
            },
        ) => {
            if old_p != new_p || old_h.is_some() || new_h.is_some() {
                return false;
            }
            if old_fb.sound != new_fb.sound
                || old_fb.gain != new_fb.gain
                || old_fb.visual != new_fb.visual
                || old_fb.z_index != new_fb.z_index
                || old_fb.tint != new_fb.tint
            {
                return false;
            }
            if let Some(sid) = new_scroll
                && !compiled.scrolls.contains_key(sid)
            {
                return false;
            }
            true
        }
        _ => false,
    }
}

fn apply_ast_patch(
    project: &mut PzcProject,
    patch: &PzcPatch,
    schema: &dyn PzcModeSchema,
    compiled: &CompiledProject,
    meta: &mut PatchMeta,
) -> Result<(), Diagnostic> {
    match patch {
        PzcPatch::UpsertNode { node } => {
            let strict = to_strict(node, "/nodes")?;
            let parsed = parse_node(&strict, "/nodes", schema)?;
            meta.record_node(&parsed.id);
            if let Some(idx) = project.nodes.iter().position(|n| n.id == parsed.id) {
                if !meta.force_full_rebuild && can_fast_update_node(&project.nodes[idx], &parsed, compiled)
                {
                    meta.fast_node_updates.push((idx, parsed.clone()));
                } else {
                    meta.force_full_rebuild = true;
                }
                project.nodes[idx] = parsed;
            } else {
                meta.force_full_rebuild = true;
                project.nodes.push(parsed);
            }
        }
        PzcPatch::RemoveNode { id } => {
            meta.force_full_rebuild = true;
            meta.record_node(id);
            let Some(pos) = project.nodes.iter().position(|n| n.id == *id) else {
                return Err(Diagnostic::error(
                    DiagnosticStage::Semantic,
                    "/nodes",
                    format!("cannot remove unknown node `{id}`"),
                )
                .with_id(id));
            };
            project.nodes.remove(pos);
        }
        PzcPatch::UpsertShape { id, shape } => {
            meta.force_full_rebuild = true;
            let ptr = format!("/shapes/{id}");
            validate_key_id(id, &ptr)?;
            let strict = to_strict(shape, &ptr)?;
            let parsed = parse_shape(&strict, &ptr)?;
            project.shapes.insert(id.clone(), parsed);
        }
        PzcPatch::RemoveShape { id } => {
            meta.force_full_rebuild = true;
            project.shapes.remove(id);
        }
        PzcPatch::UpsertScroll { id, scroll } => {
            meta.force_full_rebuild = true;
            let ptr = format!("/scrolls/{id}");
            validate_key_id(id, &ptr)?;
            let strict = to_strict(scroll, &ptr)?;
            let parsed = parse_scroll(&strict, &ptr)?;
            project.scrolls.insert(id.clone(), parsed);
        }
        PzcPatch::RemoveScroll { id } => {
            meta.force_full_rebuild = true;
            project.scrolls.remove(id);
        }
        PzcPatch::UpsertVar { id, value } => {
            meta.force_full_rebuild = true;
            let ptr = format!("/vars/{id}");
            validate_key_id(id, &ptr)?;
            let strict = to_strict(value, &ptr)?;
            let parsed = parse_variable(&strict, &ptr)?;
            project.vars.insert(id.clone(), parsed);
        }
        PzcPatch::RemoveVar { id } => {
            meta.force_full_rebuild = true;
            project.vars.remove(id);
        }
        PzcPatch::UpsertAsset { id, asset } => {
            meta.force_full_rebuild = true;
            meta.assets_changed = true;
            let ptr = format!("/assets/{id}");
            validate_key_id(id, &ptr)?;
            let strict = to_strict(asset, &ptr)?;
            let parsed = parse_single_asset(&strict, &ptr)?;
            project.assets.insert(id.clone(), parsed);
        }
        PzcPatch::RemoveAsset { id } => {
            meta.force_full_rebuild = true;
            meta.assets_changed = true;
            project.assets.remove(id);
        }
        PzcPatch::UpsertEvent { event } => {
            meta.force_full_rebuild = true;
            let strict = to_strict(event, "/events")?;
            let parsed = parse_event(&strict, "/events")?;
            if let Some(slot) = project.events.iter_mut().find(|e| e.id == parsed.id) {
                *slot = parsed;
            } else {
                project.events.push(parsed);
            }
        }
        PzcPatch::RemoveEvent { id } => {
            meta.force_full_rebuild = true;
            project.events.retain(|e| e.id != *id);
        }
        PzcPatch::UpsertAnimator { animator } => {
            meta.force_full_rebuild = true;
            let strict = to_strict(animator, "/animators")?;
            let parsed = parse_animator(&strict, "/animators")?;
            if let Some(slot) = project.animators.iter_mut().find(|a| a.id == parsed.id) {
                *slot = parsed;
            } else {
                project.animators.push(parsed);
            }
        }
        PzcPatch::RemoveAnimator { id } => {
            meta.force_full_rebuild = true;
            project.animators.retain(|a| a.id != *id);
        }
        PzcPatch::SetTiming { timing } => {
            meta.force_full_rebuild = true;
            meta.timing_changed = true;
            let strict = to_strict(timing, "/timing")?;
            project.timing = parse_timing(&strict, "/timing")?;
        }
        PzcPatch::SetStage { stage } => {
            meta.force_full_rebuild = true;
            let strict = to_strict(stage, "/stage")?;
            project.stage = parse_stage(&strict, "/stage")?;
        }
        PzcPatch::SetMeta { meta: meta_val } => {
            meta.force_full_rebuild = true;
            let strict = to_strict(meta_val, "/meta")?;
            project.meta = parse_meta(&strict, "/meta")?;
        }
        PzcPatch::SetRules { rules } => {
            meta.force_full_rebuild = true;
            let strict = to_strict(rules, "/rules")?;
            project.rules = parse_rules(&strict, "/rules", schema)?;
        }
        PzcPatch::SetRequires { requires } => {
            meta.force_full_rebuild = true;
            for (i, cap) in requires.iter().enumerate() {
                if !is_valid_capability_id(cap) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Structure,
                        format!("/requires/{i}"),
                        format!("invalid capability id `{cap}`"),
                    ));
                }
                if !schema.supports_capability(cap) {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Structure,
                        format!("/requires/{i}"),
                        format!("unsupported capability `{cap}` for mode `{}`", project.mode),
                    ));
                }
            }
            project.requires = requires.clone();
        }
        PzcPatch::ReplaceProject { project: raw } => {
            meta.force_full_rebuild = true;
            meta.assets_changed = true;
            meta.timing_changed = true;
            let strict = to_strict(raw, "")?;
            *project = parse_project_value_with_schema(&strict, schema)?;
        }
        PzcPatch::Batch { patches } => {
            for sub in patches {
                apply_ast_patch(project, sub, schema, compiled, meta)?;
            }
        }
    }
    Ok(())
}

impl CompiledProject {
    /// Applies a [`PzcPatch`] atomically against `schema`.
    ///
    /// On error, `self` is left completely unchanged.
    pub fn apply_patch(
        &mut self,
        patch: &PzcPatch,
        schema: &dyn PzcModeSchema,
    ) -> Result<PatchReport, Diagnostic> {
        let mut staged = self.project.clone();
        let mut meta = PatchMeta::default();
        apply_ast_patch(&mut staged, patch, schema, self, &mut meta)?;

        // Fast path: recompile only touched nodes in place when no topology or global dependencies changed.
        if !meta.force_full_rebuild && !meta.fast_node_updates.is_empty() {
            if let Ok(()) = self.try_fast_recompile_nodes(&meta.fast_node_updates) {
                self.project = staged;
                return Ok(PatchReport {
                    full_rebuild: false,
                    touched_nodes: meta.touched_nodes,
                    assets_changed: false,
                    timing_changed: false,
                    diagnostics: self.diagnostics.clone(),
                });
            }
        }

        // Atomic fallback: full semantic compile on staged project.
        let rebuilt = Self::compile_with_schema(staged, schema)?;
        let diagnostics = rebuilt.diagnostics.clone();
        *self = rebuilt;
        Ok(PatchReport {
            full_rebuild: true,
            touched_nodes: meta.touched_nodes,
            assets_changed: meta.assets_changed,
            timing_changed: meta.timing_changed,
            diagnostics,
        })
    }

    fn try_fast_recompile_nodes(&mut self, updates: &[(usize, NodeSpec)]) -> Result<(), ()> {
        let mut recompiled: Vec<(usize, crate::compiler::CompiledNode)> =
            Vec::with_capacity(updates.len());
        for (idx, spec) in updates {
            let ptr = format!("/nodes/{idx}");
            let transform = CompiledTransform::compile(&spec.transform, &ptr).map_err(|_| ())?;
            let z_index = spec
                .z_index
                .as_ref()
                .map(CompiledNumber::compile)
                .transpose()
                .map_err(|_| ())?;
            let visible = spec
                .visible
                .as_ref()
                .map(CompiledSource::compile)
                .transpose()
                .map_err(|_| ())?;
            let opacity = spec
                .opacity
                .as_ref()
                .map(CompiledNumber::compile)
                .transpose()
                .map_err(|_| ())?;
            let tint = spec
                .tint
                .as_ref()
                .map(CompiledColor::compile)
                .transpose()
                .map_err(|_| ())?;

            // Abort fast path if any expression was introduced (defer to full semantic dependency/cycle check).
            if has_any_expr_in_node_spec(spec) {
                return Err(());
            }

            let start_ns = match spec.start {
                Some(t) => Some(self.timeline.resolve_time_spec(t, &ptr).map_err(|_| ())?),
                None => None,
            };
            let end_ns = match spec.end {
                Some(t) => Some(self.timeline.resolve_time_spec(t, &ptr).map_err(|_| ())?),
                None => None,
            };
            if let (Some(s), Some(e)) = (start_ns, end_ns)
                && e <= s
            {
                return Err(());
            }

            let mut cn = self.nodes[*idx].clone();
            cn.transform = transform;
            cn.z_index = z_index;
            cn.visible = visible;
            cn.opacity = opacity;
            cn.tint = tint;
            cn.start_ns = start_ns;
            cn.end_ns = end_ns;

            if let NodeKindSpec::Note {
                note_type,
                at,
                until,
                scroll,
                multiplier,
                offset,
                playable,
                ..
            } = &spec.kind
            {
                let at_ns = self.timeline.resolve_time_spec(*at, &ptr).map_err(|_| ())?;
                let (at_beat_exact, at_beat_f64) = match *at {
                    TimeSpec::Beat(b) => (Some(b), b.as_f64()),
                    _ => (None, self.timeline.beat_at_ns(at_ns)),
                };
                let (until_ns, until_beat_f64) = match *until {
                    Some(u) => {
                        let uns = self.timeline.resolve_time_spec(u, &ptr).map_err(|_| ())?;
                        if uns <= at_ns {
                            return Err(());
                        }
                        let ub = match u {
                            TimeSpec::Beat(b) => b.as_f64(),
                            _ => self.timeline.beat_at_ns(uns),
                        };
                        (Some(uns), Some(ub))
                    }
                    None => (None, None),
                };
                let scroll_track = scroll
                    .as_deref()
                    .and_then(|sid| self.scrolls.get(sid))
                    .unwrap_or(&self.default_scroll);
                let at_scroll_pos = scroll_track.integral_at(at_ns as f64 * 1e-9);
                let until_scroll_pos =
                    until_ns.map(|uns| scroll_track.integral_at(uns as f64 * 1e-9));
                let mult = multiplier
                    .as_ref()
                    .map(CompiledNumber::compile)
                    .transpose()
                    .map_err(|_| ())?;
                let off = offset
                    .as_ref()
                    .map(CompiledNumber::compile)
                    .transpose()
                    .map_err(|_| ())?;

                let prev_note = cn.note.as_ref().ok_or(())?;
                cn.note = Some(CompiledNoteInfo {
                    node_idx: *idx,
                    id: spec.id.clone(),
                    note_type: note_type.clone(),
                    at_ns,
                    at_beat_f64,
                    at_beat_exact,
                    until_ns,
                    until_beat_f64,
                    scroll_id: scroll.clone(),
                    at_scroll_pos,
                    until_scroll_pos,
                    playable: *playable,
                    multiplier: mult,
                    offset: off,
                    hit_transform: prev_note.hit_transform.clone(),
                    hit_at: prev_note.hit_at,
                    hit_region: prev_note.hit_region.clone(),
                    hit_phases: prev_note.hit_phases.clone(),
                    feedback_sound: prev_note.feedback_sound.clone(),
                    feedback_gain: prev_note.feedback_gain.clone(),
                    feedback_z_index: prev_note.feedback_z_index.clone(),
                    feedback_tint: prev_note.feedback_tint.clone(),
                });
            }

            recompiled.push((*idx, cn));
        }

        for (idx, cn) in recompiled {
            self.nodes[idx] = cn;
        }
        Ok(())
    }
}

fn has_expr_num(p: &crate::ast::PNumber) -> bool {
    match p {
        crate::ast::PNumber::Source(s) => matches!(s, crate::ast::Source::Expr(_)),
        crate::ast::PNumber::Layered { base, layers } => {
            matches!(base, crate::ast::Source::Expr(_))
                || layers.iter().any(|l| {
                    matches!(l.value, crate::ast::Source::Expr(_))
                        || matches!(l.weight, Some(crate::ast::Source::Expr(_)))
                })
        }
    }
}

fn has_expr_vec2_source(s: &crate::ast::Vec2Source) -> bool {
    match s {
        crate::ast::Vec2Source::Expr(_) => true,
        crate::ast::Vec2Source::Split { x, y } => has_expr_num(x) || has_expr_num(y),
        _ => false,
    }
}

fn has_expr_vec2(p: &crate::ast::PVec2) -> bool {
    match p {
        crate::ast::PVec2::Source(s) => has_expr_vec2_source(s),
        crate::ast::PVec2::Layered { base, layers } => {
            has_expr_vec2_source(base)
                || layers.iter().any(|l| {
                    matches!(l.weight, Some(crate::ast::Source::Expr(_)))
                        || match &l.value {
                            crate::ast::Vec2LayerValue::Vec2(v) => has_expr_vec2_source(v),
                            crate::ast::Vec2LayerValue::Axis(_, s) => {
                                matches!(s, crate::ast::Source::Expr(_))
                            }
                        }
                })
        }
    }
}

fn has_expr_color(p: &crate::ast::PColor) -> bool {
    match p {
        crate::ast::PColor::Source(s) => matches!(s, crate::ast::Source::Expr(_)),
        crate::ast::PColor::Layered { base, layers } => {
            matches!(base, crate::ast::Source::Expr(_))
                || layers.iter().any(|l| {
                    matches!(l.value, crate::ast::Source::Expr(_))
                        || matches!(l.weight, Some(crate::ast::Source::Expr(_)))
                })
        }
    }
}

fn has_any_expr_in_node_spec(spec: &NodeSpec) -> bool {
    let t = &spec.transform;
    if t.position.as_ref().is_some_and(has_expr_vec2)
        || t.rotation.as_ref().is_some_and(has_expr_num)
        || t.scale.as_ref().is_some_and(has_expr_vec2)
        || t.anchor.as_ref().is_some_and(has_expr_vec2)
        || t.skew_x.as_ref().is_some_and(has_expr_num)
    {
        return true;
    }
    if spec.z_index.as_ref().is_some_and(has_expr_num)
        || matches!(spec.visible, Some(crate::ast::Source::Expr(_)))
        || spec.opacity.as_ref().is_some_and(has_expr_num)
        || spec.tint.as_ref().is_some_and(has_expr_color)
    {
        return true;
    }
    if let NodeKindSpec::Note {
        multiplier, offset, ..
    } = &spec.kind
        && (multiplier.as_ref().is_some_and(has_expr_num)
            || offset.as_ref().is_some_and(has_expr_num))
    {
        return true;
    }
    false
}
