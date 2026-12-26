//! Non-short-circuiting PZC/1 validation collecting all independent diagnostics in one pass.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    AssetKind, Diagnostic, DiagnosticStage, NodeKindSpec, PzcProject,
    parse_project_str_with_schema,
};
use crate::compiler::CompiledProject;
use crate::mode_schema::PzcModeSchema;
use crate::timing::PhizoneTimeline;

/// Parses and validates a `pzc/1` JSON string against `schema`, returning all collected
/// diagnostics (empty when valid with no warnings).
pub fn validate_project_str(src: &str, schema: &dyn PzcModeSchema) -> Vec<Diagnostic> {
    match parse_project_str_with_schema(src, schema) {
        Ok(project) => validate_project(&project, schema),
        Err(diag) => vec![diag],
    }
}

/// Validates a parsed [`PzcProject`] against `schema`, accumulating all independent semantic
/// diagnostics rather than failing on the first error.
pub fn validate_project(project: &PzcProject, schema: &dyn PzcModeSchema) -> Vec<Diagnostic> {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let push_unique = |list: &mut Vec<Diagnostic>, d: Diagnostic| {
        if !list.contains(&d) {
            list.push(d);
        }
    };

    // 1. Mode & capabilities
    if !schema.supports_mode(&project.mode) {
        push_unique(
            &mut diags,
            Diagnostic::error(
                DiagnosticStage::Semantic,
                "/mode",
                format!(
                    "unsupported mode `{}` for schema `{}`",
                    project.mode,
                    schema.mode_id()
                ),
            ),
        );
    }
    for (i, cap) in project.requires.iter().enumerate() {
        if !schema.supports_capability(cap) {
            push_unique(
                &mut diags,
                Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/requires/{i}"),
                    format!("mode `{}` does not support capability `{cap}`", project.mode),
                ),
            );
        }
    }
    if let Some(cfg) = &project.mode_config
        && let Err(e) = schema.validate_mode_config(cfg, "/modeConfig")
    {
        push_unique(&mut diags, e);
    }

    // 2. Root assets
    match project.assets.get(&project.music) {
        Some(a) if a.kind == AssetKind::Audio => {}
        Some(_) => push_unique(
            &mut diags,
            Diagnostic::error(
                DiagnosticStage::Semantic,
                "/music",
                format!("music asset `{}` must have kind `audio`", project.music),
            ),
        ),
        None => push_unique(
            &mut diags,
            Diagnostic::error(
                DiagnosticStage::Semantic,
                "/music",
                format!("music asset `{}` is not declared in `assets`", project.music),
            ),
        ),
    }
    if let Some(cover) = &project.meta.cover {
        match project.assets.get(cover) {
            Some(a) if a.kind == AssetKind::Image => {}
            Some(_) => push_unique(
                &mut diags,
                Diagnostic::error(
                    DiagnosticStage::Semantic,
                    "/meta/cover",
                    format!("cover asset `{cover}` must have kind `image`"),
                ),
            ),
            None => push_unique(
                &mut diags,
                Diagnostic::error(
                    DiagnosticStage::Semantic,
                    "/meta/cover",
                    format!("cover asset `{cover}` is not declared in `assets`"),
                ),
            ),
        }
    }

    // 3. Timing
    let timeline = match PhizoneTimeline::compile(&project.timing) {
        Ok(tl) => Some(tl),
        Err(e) => {
            push_unique(
                &mut diags,
                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message),
            );
            None
        }
    };

    // 4. Nodes: unique IDs, parent references, parent cycles, mode slots/notes, scroll/asset refs
    let mut node_index: HashMap<&str, usize> = HashMap::with_capacity(project.nodes.len());
    let mut used_hud_slots: HashSet<&str> = HashSet::new();
    for (i, n) in project.nodes.iter().enumerate() {
        if node_index.insert(n.id.as_str(), i).is_some() {
            push_unique(
                &mut diags,
                Diagnostic::error(
                    DiagnosticStage::Semantic,
                    format!("/nodes/{i}/id"),
                    format!("duplicate node id `{}`", n.id),
                )
                .with_id(&n.id),
            );
        }
        match &n.kind {
            NodeKindSpec::Hud { slot } => {
                if !schema.has_hud_slot(slot) {
                    push_unique(
                        &mut diags,
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/slot"),
                            format!("unsupported hud slot `{slot}` for mode `{}`", schema.mode_id()),
                        )
                        .with_id(&n.id),
                    );
                } else if !used_hud_slots.insert(slot.as_str()) {
                    push_unique(
                        &mut diags,
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/slot"),
                            format!("duplicate hud slot `{slot}`"),
                        )
                        .with_id(&n.id),
                    );
                }
            }
            NodeKindSpec::Note {
                note_type,
                scroll,
                at,
                until,
                ..
            } => {
                if let Some(nt) = schema.find_note_type(note_type) {
                    if nt.requires_until && until.is_none() {
                        push_unique(
                            &mut diags,
                            Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("/nodes/{i}/until"),
                                format!("note type `{note_type}` requires `until`"),
                            )
                            .with_id(&n.id),
                        );
                    }
                } else {
                    push_unique(
                        &mut diags,
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/type"),
                            format!("unsupported note type `{note_type}`"),
                        )
                        .with_id(&n.id),
                    );
                }
                if let Some(sid) = scroll
                    && !project.scrolls.contains_key(sid)
                {
                    push_unique(
                        &mut diags,
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/scroll"),
                            format!("unknown scroll track `{sid}`"),
                        )
                        .with_id(&n.id),
                    );
                }
                if let Some(tl) = &timeline {
                    let at_res = tl.resolve_time_spec(*at, &format!("/nodes/{i}/at"));
                    if let Err(e) = &at_res {
                        push_unique(
                            &mut diags,
                            Diagnostic::error(DiagnosticStage::Semantic, &e.pointer, &e.message)
                                .with_id(&n.id),
                        );
                    }
                    if let Some(u) = until {
                        let until_res = tl.resolve_time_spec(*u, &format!("/nodes/{i}/until"));
                        match (at_res, until_res) {
                            (Ok(a), Ok(b)) if b <= a => push_unique(
                                &mut diags,
                                Diagnostic::error(
                                    DiagnosticStage::Semantic,
                                    format!("/nodes/{i}/until"),
                                    "Hold `until` must be strictly later than `at`",
                                )
                                .with_id(&n.id),
                            ),
                            (_, Err(e)) => push_unique(
                                &mut diags,
                                Diagnostic::error(DiagnosticStage::Semantic, e.pointer, e.message)
                                    .with_id(&n.id),
                            ),
                            _ => {}
                        }
                    }
                }
            }
            NodeKindSpec::Image { source, .. } | NodeKindSpec::Sprite { source, .. } => {
                match project.assets.get(source) {
                    Some(a) if a.kind == AssetKind::Image => {}
                    _ => push_unique(
                        &mut diags,
                        Diagnostic::error(
                            DiagnosticStage::Semantic,
                            format!("/nodes/{i}/source"),
                            format!("missing or non-image asset `{source}`"),
                        )
                        .with_id(&n.id),
                    ),
                }
            }
            NodeKindSpec::Video { source, .. } => match project.assets.get(source) {
                Some(a) if a.kind == AssetKind::Video => {}
                _ => push_unique(
                    &mut diags,
                    Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/source"),
                        format!("missing or non-video asset `{source}`"),
                    )
                    .with_id(&n.id),
                ),
            },
            _ => {}
        }

        for (ei, eff) in n.effects.iter().enumerate() {
            match project.assets.get(&eff.shader) {
                Some(a) if a.kind == AssetKind::Shader => {}
                _ => push_unique(
                    &mut diags,
                    Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/effects/{ei}/shader"),
                        format!("missing or non-shader asset `{}`", eff.shader),
                    )
                    .with_id(&n.id),
                ),
            }
        }
    }

    // Parent existence & cycle check
    for (i, n) in project.nodes.iter().enumerate() {
        if let Some(pid) = &n.parent {
            if !node_index.contains_key(pid.as_str()) {
                push_unique(
                    &mut diags,
                    Diagnostic::error(
                        DiagnosticStage::Semantic,
                        format!("/nodes/{i}/parent"),
                        format!("unknown parent node `{pid}`"),
                    )
                    .with_id(&n.id),
                );
            } else {
                let mut visited = HashSet::new();
                let mut cur = Some(i);
                while let Some(ci) = cur {
                    if !visited.insert(ci) {
                        push_unique(
                            &mut diags,
                            Diagnostic::error(
                                DiagnosticStage::Semantic,
                                format!("/nodes/{i}/parent"),
                                format!("parent cycle involving node `{}`", n.id),
                            )
                            .with_id(&n.id),
                        );
                        break;
                    }
                    cur = project.nodes[ci]
                        .parent
                        .as_deref()
                        .and_then(|p| node_index.get(p).copied());
                }
            }
        }
    }

    // 5. Full semantic compilation (captures expression types, cycles, signal purity, warnings)
    match CompiledProject::compile_with_schema(project.clone(), schema) {
        Ok(compiled) => {
            for d in compiled.diagnostics {
                push_unique(&mut diags, d);
            }
        }
        Err(err) => {
            push_unique(&mut diags, err);
        }
    }

    diags
}
