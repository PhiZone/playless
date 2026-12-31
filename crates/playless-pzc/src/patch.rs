//! Structured incremental mutation (`PzcPatch`) and atomic recompilation for [`CompiledProject`].
//!
//! Mutations are applied atomically against a staged copy of [`PzcProject`]: if validation or
//! semantic compilation fails, the previous [`CompiledProject`] remains untouched. When a patch
//! updates existing nodes without changing scene topology, tags, masks, effects, hit regions, or
//! animator/hook bindings, only the affected [`CompiledNode`] entries are recompiled in place.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ast::{
    AssetKind, Diagnostic, DiagnosticStage, NodeKindSpec, NodeSpec, PRatios, PzcProject, Source,
    StageAspectSpec, is_valid_id, parse_animator, parse_event, parse_meta, parse_node,
    parse_project_value_with_schema, parse_rules, parse_scroll, parse_shape, parse_single_asset,
    parse_stage, parse_timing, parse_variable,
};
use crate::channel::{CompiledColor, CompiledNumber, CompiledSource};
use crate::compiler::{
    CompiledNoteInfo, CompiledProject, CompiledRatios, CompiledStageAspect, CompiledTransform,
};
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
    // Unchanged masks/effects (the common case when dragging RPE notes or editing transforms) stay fast!
    if old.id != new.id
        || old.parent != new.parent
        || old.tags != new.tags
        || old.kind.tag() != new.kind.tag()
        || old.masks != new.masks
        || old.effects != new.effects
    {
        return false;
    }
    // If any animator or hook exists, note beat/member changes may alter animator membership or hook purity.
    if !compiled.animators.is_empty() || !compiled.hooks.is_empty() {
        return false;
    }
    // Only allow fast path if no new expression string was introduced in any field
    // (preserving existing already-validated expressions such as RPE `vars.rpe_x_scale`!).
    if !node_exprs_subset_of(new, old) {
        return false;
    }
    match (&old.kind, &new.kind) {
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
            if old_p != new_p || old_h != new_h {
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
        // Any non-Note node whose kind payload is unchanged (transform / opacity / zIndex / tint / lifespan edits).
        (a, b) if a == b => true,
        _ => false,
    }
}

/// Inspects `patch` without cloning `project` to collect candidate in-place node updates.
/// Returns `Ok(Some(updates))` when every sub-patch is an in-place-eligible `UpsertNode`,
/// `Ok(None)` when a full rebuild is required, or `Err(diag)` on parse/schema error.
fn try_collect_fast_updates(
    patch: &PzcPatch,
    schema: &dyn PzcModeSchema,
    compiled: &CompiledProject,
    out: &mut Vec<(usize, NodeSpec)>,
    touched: &mut Vec<String>,
) -> Result<bool, Diagnostic> {
    match patch {
        PzcPatch::UpsertNode { node } => {
            let strict = to_strict(node, "/nodes")?;
            let parsed = parse_node(&strict, "/nodes", schema)?;
            if !touched.iter().any(|existing| existing == &parsed.id) {
                touched.push(parsed.id.clone());
            }
            let Some(&idx) = compiled.node_index.get(&parsed.id) else {
                return Ok(false);
            };
            // Compare against the latest staged spec for this node (handles multiple patches to the same node in one batch).
            let prev_spec = out
                .iter()
                .rev()
                .find(|(i, _)| *i == idx)
                .map(|(_, s)| s)
                .unwrap_or(&compiled.project.nodes[idx]);
            if !can_fast_update_node(prev_spec, &parsed, compiled) {
                return Ok(false);
            }
            if let Some(existing) = out.iter_mut().find(|(i, _)| *i == idx) {
                existing.1 = parsed;
            } else {
                out.push((idx, parsed));
            }
            Ok(true)
        }
        PzcPatch::Batch { patches } => {
            if patches.is_empty() {
                return Ok(false);
            }
            for sub in patches {
                if !try_collect_fast_updates(sub, schema, compiled, out, touched)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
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
        // Zero-clone O(1) fast path for pure metadata updates (`SetMeta`).
        if let PzcPatch::SetMeta { meta: meta_val } = patch {
            let strict = to_strict(meta_val, "/meta")?;
            let parsed = parse_meta(&strict, "/meta")?;
            if let Some(ref cover_id) = parsed.cover {
                match self.project.assets.get(cover_id) {
                    Some(asset) if asset.kind == AssetKind::Image => {}
                    Some(_) => {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            "/meta/cover",
                            format!("cover asset `{cover_id}` must have kind `image`"),
                        )
                        .with_id(cover_id));
                    }
                    None => {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Semantic,
                            "/meta/cover",
                            format!("unknown cover asset `{cover_id}`"),
                        )
                        .with_id(cover_id));
                    }
                }
            }
            self.project.meta = parsed;
            return Ok(PatchReport {
                full_rebuild: false,
                touched_nodes: Vec::new(),
                assets_changed: false,
                timing_changed: false,
                diagnostics: self.diagnostics.clone(),
            });
        }

        // Zero-clone O(1) fast path for constant/track `SetStage` updates (no new expressions).
        if let PzcPatch::SetStage { stage: stage_val } = patch {
            let strict = to_strict(stage_val, "/stage")?;
            let parsed = parse_stage(&strict, "/stage")?;
            if let Some(compiled_aspect) = try_fast_compile_stage_aspect(&parsed.aspect)? {
                self.project.stage = parsed;
                self.stage_aspect = compiled_aspect;
                return Ok(PatchReport {
                    full_rebuild: false,
                    touched_nodes: Vec::new(),
                    assets_changed: false,
                    timing_changed: false,
                    diagnostics: self.diagnostics.clone(),
                });
            }
        }

        // Zero-clone O(K) fast path: check if every sub-patch is an in-place node update
        // without cloning the entire project AST.
        let mut fast_updates = Vec::new();
        let mut fast_touched = Vec::new();
        if try_collect_fast_updates(patch, schema, self, &mut fast_updates, &mut fast_touched)?
            && !fast_updates.is_empty()
            && self.try_fast_recompile_nodes(&fast_updates).is_ok()
        {
            for (idx, spec) in fast_updates {
                self.project.nodes[idx] = spec;
            }
            return Ok(PatchReport {
                full_rebuild: false,
                touched_nodes: fast_touched,
                assets_changed: false,
                timing_changed: false,
                diagnostics: self.diagnostics.clone(),
            });
        }

        // Atomic fallback: stage a cloned AST and perform full semantic compile.
        let mut staged = self.project.clone();
        let mut meta = PatchMeta::default();
        apply_ast_patch(&mut staged, patch, schema, self, &mut meta)?;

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
                    scroll_idx: scroll
                        .as_deref()
                        .and_then(|sid| self.scroll_index.get(sid).copied()),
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
            self.resolve_fast_patched_node(idx);
        }
        Ok(())
    }
}

fn try_fast_compile_stage_aspect(
    aspect: &StageAspectSpec,
) -> Result<Option<CompiledStageAspect>, Diagnostic> {
    match aspect {
        StageAspectSpec::DefaultRange => Ok(Some(CompiledStageAspect::DefaultRange)),
        StageAspectSpec::Continuous { min, max } => {
            if matches!(min, Source::Expr(_)) || matches!(max, Source::Expr(_)) {
                return Ok(None);
            }
            let c_min = CompiledSource::compile(min).map_err(|e| {
                Diagnostic::error(DiagnosticStage::Semantic, "/stage/minAspect", e)
            })?;
            let c_max = CompiledSource::compile(max).map_err(|e| {
                Diagnostic::error(DiagnosticStage::Semantic, "/stage/maxAspect", e)
            })?;
            Ok(Some(CompiledStageAspect::Continuous {
                min: c_min,
                max: c_max,
            }))
        }
        StageAspectSpec::StrictList(ratios) => match ratios {
            PRatios::Expr(_) => Ok(None),
            PRatios::Track(t) => Ok(Some(CompiledStageAspect::StrictList(
                CompiledRatios::Track(t.clone()),
            ))),
            PRatios::List(items) => {
                if items.iter().any(|s| matches!(s, Source::Expr(_))) {
                    return Ok(None);
                }
                let mut compiled = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    compiled.push(CompiledSource::compile(item).map_err(|e| {
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/stage/aspects/{i}"),
                            e,
                        )
                    })?);
                }
                Ok(Some(CompiledStageAspect::StrictList(CompiledRatios::List(
                    compiled,
                ))))
            }
        },
    }
}

fn collect_expr_num<'a>(p: &'a crate::ast::PNumber, out: &mut HashSet<&'a str>) {
    match p {
        crate::ast::PNumber::Source(crate::ast::Source::Expr(s)) => {
            out.insert(s.as_str());
        }
        crate::ast::PNumber::Source(_) => {}
        crate::ast::PNumber::Layered { base, layers } => {
            if let crate::ast::Source::Expr(s) = base {
                out.insert(s.as_str());
            }
            for l in layers {
                if let crate::ast::Source::Expr(s) = &l.value {
                    out.insert(s.as_str());
                }
                if let Some(crate::ast::Source::Expr(s)) = &l.weight {
                    out.insert(s.as_str());
                }
            }
        }
    }
}

fn collect_expr_vec2_source<'a>(s: &'a crate::ast::Vec2Source, out: &mut HashSet<&'a str>) {
    match s {
        crate::ast::Vec2Source::Expr(e) => {
            out.insert(e.as_str());
        }
        crate::ast::Vec2Source::Split { x, y } => {
            collect_expr_num(x, out);
            collect_expr_num(y, out);
        }
        _ => {}
    }
}

fn collect_expr_vec2<'a>(p: &'a crate::ast::PVec2, out: &mut HashSet<&'a str>) {
    match p {
        crate::ast::PVec2::Source(s) => collect_expr_vec2_source(s, out),
        crate::ast::PVec2::Layered { base, layers } => {
            collect_expr_vec2_source(base, out);
            for l in layers {
                if let Some(crate::ast::Source::Expr(s)) = &l.weight {
                    out.insert(s.as_str());
                }
                match &l.value {
                    crate::ast::Vec2LayerValue::Vec2(v) => collect_expr_vec2_source(v, out),
                    crate::ast::Vec2LayerValue::Axis(_, crate::ast::Source::Expr(s)) => {
                        out.insert(s.as_str());
                    }
                    crate::ast::Vec2LayerValue::Axis(_, _) => {}
                }
            }
        }
    }
}

fn collect_expr_color<'a>(p: &'a crate::ast::PColor, out: &mut HashSet<&'a str>) {
    match p {
        crate::ast::PColor::Source(crate::ast::Source::Expr(s)) => {
            out.insert(s.as_str());
        }
        crate::ast::PColor::Source(_) => {}
        crate::ast::PColor::Layered { base, layers } => {
            if let crate::ast::Source::Expr(s) = base {
                out.insert(s.as_str());
            }
            for l in layers {
                if let crate::ast::Source::Expr(s) = &l.value {
                    out.insert(s.as_str());
                }
                if let Some(crate::ast::Source::Expr(s)) = &l.weight {
                    out.insert(s.as_str());
                }
            }
        }
    }
}

fn expr_opt_num_subset(
    new: Option<&crate::ast::PNumber>,
    old: Option<&crate::ast::PNumber>,
) -> bool {
    let Some(n) = new else { return true };
    let mut new_set = HashSet::new();
    collect_expr_num(n, &mut new_set);
    if new_set.is_empty() {
        return true;
    }
    let mut old_set = HashSet::new();
    if let Some(o) = old {
        collect_expr_num(o, &mut old_set);
    }
    new_set.is_subset(&old_set)
}

fn expr_opt_vec2_subset(
    new: Option<&crate::ast::PVec2>,
    old: Option<&crate::ast::PVec2>,
) -> bool {
    let Some(n) = new else { return true };
    let mut new_set = HashSet::new();
    collect_expr_vec2(n, &mut new_set);
    if new_set.is_empty() {
        return true;
    }
    let mut old_set = HashSet::new();
    if let Some(o) = old {
        collect_expr_vec2(o, &mut old_set);
    }
    new_set.is_subset(&old_set)
}

fn expr_opt_color_subset(
    new: Option<&crate::ast::PColor>,
    old: Option<&crate::ast::PColor>,
) -> bool {
    let Some(n) = new else { return true };
    let mut new_set = HashSet::new();
    collect_expr_color(n, &mut new_set);
    if new_set.is_empty() {
        return true;
    }
    let mut old_set = HashSet::new();
    if let Some(o) = old {
        collect_expr_color(o, &mut old_set);
    }
    new_set.is_subset(&old_set)
}

fn node_exprs_subset_of(new: &NodeSpec, old: &NodeSpec) -> bool {
    let nt = &new.transform;
    let ot = &old.transform;
    if !expr_opt_vec2_subset(nt.position.as_ref(), ot.position.as_ref())
        || !expr_opt_num_subset(nt.rotation.as_ref(), ot.rotation.as_ref())
        || !expr_opt_vec2_subset(nt.scale.as_ref(), ot.scale.as_ref())
        || !expr_opt_vec2_subset(nt.anchor.as_ref(), ot.anchor.as_ref())
        || !expr_opt_num_subset(nt.skew_x.as_ref(), ot.skew_x.as_ref())
        || !expr_opt_num_subset(new.z_index.as_ref(), old.z_index.as_ref())
        || !expr_opt_num_subset(new.opacity.as_ref(), old.opacity.as_ref())
        || !expr_opt_color_subset(new.tint.as_ref(), old.tint.as_ref())
    {
        return false;
    }
    if let Some(crate::ast::Source::Expr(ns)) = &new.visible {
        match &old.visible {
            Some(crate::ast::Source::Expr(os)) if os == ns => {}
            _ => return false,
        }
    }
    if let (
        NodeKindSpec::Note {
            multiplier: nm,
            offset: no,
            ..
        },
        NodeKindSpec::Note {
            multiplier: om,
            offset: oo,
            ..
        },
    ) = (&new.kind, &old.kind)
        && (!expr_opt_num_subset(nm.as_ref(), om.as_ref())
            || !expr_opt_num_subset(no.as_ref(), oo.as_ref()))
    {
        return false;
    }
    true
}

#[cfg(test)]
mod fast_patch_expr_tests {
    use serde_json::json;

    use crate::ast::parse_project_str;
    use crate::compiler::CompiledProject;
    use crate::mode_schema::PermissiveModeSchema;
    use crate::patch::PzcPatch;

    #[test]
    fn rpe_style_expr_and_unchanged_mask_take_fast_path() {
        let src = r#"{
            "format": "pzc/1",
            "mode": "generic/1",
            "music": "bgm",
            "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
            "timing": { "tempo": 120 },
            "vars": { "rpe_x_scale": { "type": "number", "value": 1.0 } },
            "shapes": {
                "rpe_plane": { "kind": "plane" },
                "rpe_cover": { "kind": "halfPlane", "normal": [0, 1], "offset": 0 }
            },
            "nodes": [
                { "id": "line_0", "kind": "group" },
                {
                    "id": "n0",
                    "kind": "note",
                    "parent": "line_0",
                    "type": "tap",
                    "at": { "beat": 4 },
                    "transform": {
                        "position": { "x": { "expr": "112.5 * vars.rpe_x_scale" }, "y": 0 }
                    },
                    "masks": [
                        {
                            "kind": "clip",
                            "region": { "expr": "if(distance >= 0, place(shapes.rpe_plane, node.line_0.world), place(shapes.rpe_cover, node.line_0.world))" }
                        }
                    ]
                }
            ]
        }"#;
        let project = parse_project_str(src).expect("valid");
        let mut compiled = CompiledProject::compile(project).expect("compiles");

        // Dragging X wraps existing expr in layered add -> must take O(K) fast path!
        let moved = json!({
            "id": "n0",
            "kind": "note",
            "parent": "line_0",
            "type": "tap",
            "at": { "beat": 5 },
            "transform": {
                "position": {
                    "x": {
                        "base": { "expr": "112.5 * vars.rpe_x_scale" },
                        "layers": [{ "id": "edit_1", "op": "add", "value": 40 }]
                    },
                    "y": 0
                }
            },
            "masks": [
                {
                    "kind": "clip",
                    "region": { "expr": "if(distance >= 0, place(shapes.rpe_plane, node.line_0.world), place(shapes.rpe_cover, node.line_0.world))" }
                }
            ]
        });
        let report = compiled
            .apply_patch(&PzcPatch::UpsertNode { node: moved }, &PermissiveModeSchema)
            .expect("fast patch ok");
        assert!(!report.full_rebuild, "expected zero-clone fast path");
        assert_eq!(report.touched_nodes, vec!["n0"]);

        // Introducing a brand new expression string must safely fall back to full semantic compile.
        let new_expr = json!({
            "id": "n0",
            "kind": "note",
            "parent": "line_0",
            "type": "tap",
            "at": { "beat": 5 },
            "transform": {
                "position": { "x": { "expr": "200 * vars.rpe_x_scale" }, "y": 0 }
            },
            "masks": [
                {
                    "kind": "clip",
                    "region": { "expr": "if(distance >= 0, place(shapes.rpe_plane, node.line_0.world), place(shapes.rpe_cover, node.line_0.world))" }
                }
            ]
        });
        let report2 = compiled
            .apply_patch(&PzcPatch::UpsertNode { node: new_expr }, &PermissiveModeSchema)
            .expect("fallback compile ok");
        assert!(report2.full_rebuild, "new expression text should validate via full rebuild");
    }
}
