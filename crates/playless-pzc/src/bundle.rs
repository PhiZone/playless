//! PZC v1 chart bundle loader backed by mode-agnostic `playless-package` (`.pzp`),
//! standalone `.pzc.json` dev loader, and deterministic `capabilities` + `budgets` analyzer.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use playless_assets::{ShaderBudget, validate_shader_wgsl};
use playless_package::{
    DetectedInput, PackageLimits, PzpChartBudgets, PzpPackage,
    compute_chart_content_hash, inspect_image_header,
};

#[cfg(not(target_arch = "wasm32"))]
use crate::ast::is_valid_asset_path;
use crate::ast::{
    AnimatorSample, AssetKind, Diagnostic, DiagnosticStage, MaskSpec, NodeKindSpec, PzcProject,
    Source, StageAspectSpec, parse_project_str_with_schema,
};
use crate::compiler::CompiledProject;
use crate::mode_schema::{PermissiveModeSchema, PzcModeSchema};
use crate::timing::TimingModeSpec;

pub type BundleLimits = PackageLimits;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DetectedFormat {
    PzpPackage,
    PzcChartJson,
    Other,
}

impl From<DetectedInput> for DetectedFormat {
    fn from(v: DetectedInput) -> Self {
        match v {
            DetectedInput::PzpPackage => Self::PzpPackage,
            DetectedInput::PzcChartJson => Self::PzcChartJson,
            DetectedInput::Other => Self::Other,
        }
    }
}

/// Loaded PZC v1 chart (from either a `.pzp` package or standalone `.pzc.json` file)
/// with exact package-root-relative asset bytes and deterministic per-chart content hash.
#[derive(Clone, Debug)]
pub struct PzcBundle {
    pub source_label: String,
    pub chart_id: Option<String>,
    pub entry_json: String,
    pub project: PzcProject,
    /// Exact package-root relative path -> raw bytes (populated for referenced non-missing files).
    pub files: BTreeMap<String, Vec<u8>>,
    /// Deterministic BLAKE3 content hash over this chart's canonical JSON + referenced assets.
    pub content_hash: [u8; 32],
}

impl PzcBundle {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn detect_path(path: &Path) -> Result<DetectedFormat, Diagnostic> {
        PzpPackage::detect_path(path)
            .map(Into::into)
            .map_err(|e| Diagnostic::error(DiagnosticStage::Structure, "", e.0))
    }

    pub fn detect_zip_bytes(bytes: &[u8]) -> Result<DetectedFormat, Diagnostic> {
        PzpPackage::detect_zip_bytes(bytes)
            .map(Into::into)
            .map_err(|e| Diagnostic::error(DiagnosticStage::Structure, "", e.0))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(
        path: &Path,
        limits: BundleLimits,
        require_assets: bool,
    ) -> Result<Self, Diagnostic> {
        Self::from_path_with_schema(path, None, limits, require_assets, &PermissiveModeSchema)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path_with_chart_id(
        path: &Path,
        chart_id: Option<&str>,
        limits: BundleLimits,
        require_assets: bool,
    ) -> Result<Self, Diagnostic> {
        Self::from_path_with_schema(path, chart_id, limits, require_assets, &PermissiveModeSchema)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path_with_schema(
        path: &Path,
        chart_id: Option<&str>,
        limits: BundleLimits,
        require_assets: bool,
        schema: &dyn PzcModeSchema,
    ) -> Result<Self, Diagnostic> {
        if path.is_dir() {
            let pkg = PzpPackage::from_directory(path, limits).map_err(|e| {
                Diagnostic::error(DiagnosticStage::Structure, "", e.0)
                    .with_source(path.display().to_string())
            })?;
            return Self::from_pzp_package_with_schema(&pkg, chart_id, require_assets, schema);
        }
        let lower = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".json") {
            return Self::from_json_file_with_schema(path, limits, require_assets, schema);
        }
        let pkg = PzpPackage::from_path(path, limits).map_err(|e| {
            Diagnostic::error(DiagnosticStage::Structure, "", e.0)
                .with_source(path.display().to_string())
        })?;
        Self::from_pzp_package_with_schema(&pkg, chart_id, require_assets, schema)
    }

    pub fn from_zip_bytes(
        bytes: &[u8],
        source_label: impl Into<String>,
        limits: BundleLimits,
        require_assets: bool,
    ) -> Result<Self, Diagnostic> {
        Self::from_zip_bytes_with_schema(
            bytes,
            source_label,
            limits,
            require_assets,
            &PermissiveModeSchema,
        )
    }

    pub fn from_zip_bytes_with_schema(
        bytes: &[u8],
        source_label: impl Into<String>,
        limits: BundleLimits,
        require_assets: bool,
        schema: &dyn PzcModeSchema,
    ) -> Result<Self, Diagnostic> {
        let label = source_label.into();
        let pkg = PzpPackage::from_zip_bytes(bytes, label.clone(), limits).map_err(|e| {
            Diagnostic::error(DiagnosticStage::Structure, "", e.0).with_source(label)
        })?;
        Self::from_pzp_package_with_schema(&pkg, None, require_assets, schema)
    }

    pub fn from_pzp_package(
        pkg: &PzpPackage,
        chart_id: Option<&str>,
        require_assets: bool,
    ) -> Result<Self, Diagnostic> {
        Self::from_pzp_package_with_schema(pkg, chart_id, require_assets, &PermissiveModeSchema)
    }

    pub fn from_pzp_package_with_schema(
        pkg: &PzpPackage,
        chart_id: Option<&str>,
        require_assets: bool,
        schema: &dyn PzcModeSchema,
    ) -> Result<Self, Diagnostic> {
        let (entry, entry_json) = pkg.chart_json(chart_id).map_err(|e| {
            Diagnostic::error(DiagnosticStage::Structure, "", e.0)
                .with_source(pkg.source_label.clone())
        })?;
        let project = parse_project_str_with_schema(entry_json, schema)
            .map_err(|d| d.with_source(format!("{}:{}", pkg.source_label, entry.entry)))?;
        let mut files = BTreeMap::new();
        for (asset_id, spec) in &project.assets {
            let rel = &spec.path;
            if files.contains_key(rel) {
                continue;
            }
            match pkg.files.get(rel) {
                Some(data) => {
                    files.insert(rel.clone(), data.clone());
                }
                None if !require_assets => {}
                None => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Asset,
                        format!("/assets/{asset_id}/path"),
                        format!("referenced asset `{rel}` missing from `.pzp` package"),
                    )
                    .with_id(asset_id)
                    .with_source(pkg.source_label.clone()));
                }
            }
        }
        let content_hash = compute_bundle_hash(entry_json, &project, &files);
        Ok(Self {
            source_label: pkg.source_label.clone(),
            chart_id: Some(entry.id.clone()),
            entry_json: entry_json.to_string(),
            project,
            files,
            content_hash,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_json_file(
        json_path: &Path,
        limits: BundleLimits,
        require_assets: bool,
    ) -> Result<Self, Diagnostic> {
        Self::from_json_file_with_schema(json_path, limits, require_assets, &PermissiveModeSchema)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_json_file_with_schema(
        json_path: &Path,
        limits: BundleLimits,
        require_assets: bool,
        schema: &dyn PzcModeSchema,
    ) -> Result<Self, Diagnostic> {
        let label = json_path.display().to_string();
        let bytes = read_file_limited(json_path, limits.max_json_bytes, &label)?;
        let entry_json = String::from_utf8(bytes).map_err(|e| {
            Diagnostic::error(
                DiagnosticStage::Structure,
                "",
                format!("entry JSON is not valid UTF-8: {e}"),
            )
            .with_source(label.clone())
        })?;
        let project = parse_project_str_with_schema(&entry_json, schema)
            .map_err(|d| d.with_source(label.clone()))?;
        let root_dir = json_path.parent().unwrap_or_else(|| Path::new("."));
        let mut files = BTreeMap::new();
        let mut total: u64 = entry_json.len() as u64;
        for (asset_id, spec) in &project.assets {
            let rel = &spec.path;
            if files.contains_key(rel) {
                continue;
            }
            let full = join_safe_fs_path(root_dir, rel, asset_id, &label)?;
            let max_bytes = if spec.kind == AssetKind::Shader {
                limits.max_shader_bytes.min(limits.max_entry_bytes)
            } else {
                limits.max_entry_bytes
            };
            match std::fs::symlink_metadata(&full) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Asset,
                            format!("/assets/{asset_id}/path"),
                            format!("symlinks are forbidden for asset `{rel}`"),
                        )
                        .with_id(asset_id)
                        .with_source(label));
                    }
                    if !meta.is_file() {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Asset,
                            format!("/assets/{asset_id}/path"),
                            format!("asset `{rel}` is not a regular file"),
                        )
                        .with_id(asset_id)
                        .with_source(label));
                    }
                    let data = read_file_limited(&full, max_bytes, &label).map_err(|mut d| {
                        d.stage = DiagnosticStage::Asset;
                        d.pointer = format!("/assets/{asset_id}/path");
                        d.object_id = Some(asset_id.clone());
                        d
                    })?;
                    total = total.saturating_add(data.len() as u64);
                    if total > limits.max_total_bytes {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Asset,
                            format!("/assets/{asset_id}/path"),
                            format!("bundle exceeds total byte limit ({})", limits.max_total_bytes),
                        )
                        .with_id(asset_id)
                        .with_source(label));
                    }
                    files.insert(rel.clone(), data);
                }
                Err(_) if !require_assets => {}
                Err(e) => {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Asset,
                        format!("/assets/{asset_id}/path"),
                        format!("missing asset file `{rel}`: {e}"),
                    )
                    .with_id(asset_id)
                    .with_source(label));
                }
            }
        }
        let content_hash = compute_bundle_hash(&entry_json, &project, &files);
        Ok(Self {
            source_label: label,
            chart_id: None,
            entry_json,
            project,
            files,
            content_hash,
        })
    }
}

pub fn detect_json_text(text: &str) -> DetectedFormat {
    playless_package::detect_json_text(text).into()
}

pub fn compute_bundle_hash(
    entry_json: &str,
    project: &PzcProject,
    files: &BTreeMap<String, Vec<u8>>,
) -> [u8; 32] {
    let ordered = project.assets.iter().map(|(id, spec)| {
        let bytes = files
            .get(&spec.path)
            .map(Vec::as_slice)
            .unwrap_or_default();
        (id.as_str(), spec.path.as_str(), bytes)
    });
    compute_chart_content_hash(entry_json, ordered)
}

/// Deterministically derives `capabilities` and `budgets` for a single compiled PZC chart
/// and its referenced package files.
pub fn analyze_chart_capabilities_and_budgets(
    compiled: &CompiledProject,
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<(Vec<String>, PzpChartBudgets), Diagnostic> {
    let p = &compiled.project;
    let mut caps: BTreeSet<&'static str> = BTreeSet::new();

    // 1. Capabilities
    match &p.stage.aspect {
        StageAspectSpec::Continuous { min, max } => {
            if !matches!(min, Source::Const(_)) || !matches!(max, Source::Const(_)) {
                caps.insert("dynamic-aspect");
            }
        }
        StageAspectSpec::StrictList(ratios) => {
            let is_dynamic = match ratios {
                crate::ast::PRatios::List(items) => {
                    items.iter().any(|r| !matches!(r, Source::Const(_)))
                }
                _ => true,
            };
            if is_dynamic {
                caps.insert("dynamic-aspect");
            }
        }
        StageAspectSpec::DefaultRange => {}
    }

    match &p.timing.mode {
        TimingModeSpec::Anchors { .. } => {
            caps.insert("timing-advanced");
        }
        TimingModeSpec::Tempo {
            points,
            pauses,
            warps,
            ..
        } => {
            if points.iter().any(|pt| pt.to_next.is_some())
                || !pauses.is_empty()
                || !warps.is_empty()
            {
                caps.insert("timing-advanced");
            }
        }
    }

    if !p.rules.gates.is_empty() {
        caps.insert("input-gates");
    }
    if !p.rules.hooks.is_empty() || !p.events.is_empty() {
        caps.insert("rules-hooks");
    }
    if p.rules.score.is_some() {
        caps.insert("custom-score");
    }

    let mut playable_note_count = 0usize;
    let mut referenced_assets: BTreeSet<&str> = BTreeSet::new();
    referenced_assets.insert(p.music.as_str());
    if let Some(ref c) = p.meta.cover {
        referenced_assets.insert(c.as_str());
    }

    // Collect shader static texture sample counts for sweep-line calculation.
    let mut shader_samples: BTreeMap<String, usize> = BTreeMap::new();
    for (aid, aspec) in &p.assets {
        if aspec.kind == AssetKind::Shader {
            if let Some(bytes) = files.get(&aspec.path) {
                let src = std::str::from_utf8(bytes).map_err(|e| {
                    Diagnostic::error(
                        DiagnosticStage::Asset,
                        format!("/assets/{aid}/path"),
                        format!("shader `{}` invalid UTF-8: {e}", aspec.path),
                    )
                })?;
                let rep = validate_shader_wgsl(src, ShaderBudget::default()).map_err(|e| {
                    Diagnostic::error(
                        DiagnosticStage::Asset,
                        format!("/assets/{aid}/path"),
                        e.0,
                    )
                })?;
                shader_samples.insert(aid.clone(), rep.texture_sample_count);
            } else {
                shader_samples.insert(aid.clone(), 1);
            }
        }
    }

    let mut fx_intervals: Vec<(i64, i64, usize)> = Vec::new();
    let mut adj_ranges: Vec<(i64, i64, f64, f64)> = Vec::new();

    for (ni, n) in p.nodes.iter().enumerate() {
        let cn = &compiled.nodes[ni];
        for m in &n.masks {
            match m {
                MaskSpec::Clip { invert, .. } => {
                    if !matches!(invert, None | Some(Source::Const(false))) {
                        caps.insert("offscreen-masks");
                    }
                }
                MaskSpec::Mask { .. } | MaskSpec::Alpha { .. } | MaskSpec::Luma { .. } => {
                    caps.insert("offscreen-masks");
                }
            }
        }
        if !n.effects.is_empty() {
            caps.insert("shaders");
        }
        for (ei, eff) in n.effects.iter().enumerate() {
            referenced_assets.insert(eff.shader.as_str());
            let ce = &cn.effects[ei];
            let s = cn.start_ns.unwrap_or(i64::MIN).max(ce.start_ns.unwrap_or(i64::MIN));
            let e = cn.end_ns.unwrap_or(i64::MAX).min(ce.end_ns.unwrap_or(i64::MAX));
            if e > s {
                let taps = shader_samples.get(&eff.shader).copied().unwrap_or(1);
                fx_intervals.push((s, e, taps));
            }
        }

        match &n.kind {
            NodeKindSpec::Image { source, .. } => {
                referenced_assets.insert(source.as_str());
            }
            NodeKindSpec::Sprite { source, .. } => {
                caps.insert("sprite-sheet");
                referenced_assets.insert(source.as_str());
            }
            NodeKindSpec::Video { source, .. } => {
                caps.insert("video");
                referenced_assets.insert(source.as_str());
            }
            NodeKindSpec::Text {
                style, runs, path, ..
            } => {
                if path.is_some()
                    || !runs.is_empty()
                    || !style.axes.is_empty()
                    || !style.features.is_empty()
                    || style.writing_mode.is_some()
                    || style.orientation.is_some()
                    || style.direction.is_some()
                    || style.stroke.is_some()
                {
                    caps.insert("rich-text");
                }
                for s in std::iter::once(style).chain(runs.iter().map(|r| &r.style)) {
                    if let Some(font) = &s.font {
                        match font {
                            Source::Const(Some(fid)) => {
                                referenced_assets.insert(fid.as_str());
                            }
                            Source::Track(tr) => {
                                for k in &tr.keys {
                                    if let Some(fid) = &k.value {
                                        referenced_assets.insert(fid.as_str());
                                    }
                                }
                            }
                            Source::Const(None) | Source::Expr(_) => {}
                        }
                    }
                    for fb in &s.fallback {
                        referenced_assets.insert(fb.as_str());
                    }
                }
            }
            NodeKindSpec::Note {
                playable,
                hit,
                feedback,
                ..
            } => {
                if *playable {
                    playable_note_count += 1;
                    if let Some(h) = hit
                        && (h.region.is_some() || !h.phases.is_empty())
                    {
                        caps.insert("custom-hit-region");
                    }
                }
                if let Some(snd) = &feedback.sound {
                    caps.insert("custom-hitsounds");
                    match snd {
                        Source::Const(aid) => {
                            referenced_assets.insert(aid.as_str());
                        }
                        Source::Track(tr) => {
                            for k in &tr.keys {
                                referenced_assets.insert(k.value.as_str());
                            }
                        }
                        Source::Expr(_) => {}
                    }
                }
            }
            NodeKindSpec::Adjustment { range } => {
                if n.opacity.is_some() || n.tint.is_some() || !n.masks.is_empty() {
                    caps.insert("offscreen-masks");
                }
                let (lo, hi) = match *range {
                    Some([a, b]) => (a, b),
                    None => (f64::NEG_INFINITY, f64::INFINITY),
                };
                let s = cn.start_ns.unwrap_or(i64::MIN / 2);
                let e = cn.end_ns.unwrap_or(i64::MAX / 2);
                if e > s {
                    adj_ranges.push((s, e, lo, hi));
                }
            }
            _ => {}
        }
    }

    if p.animators
        .iter()
        .any(|a| a.sample == AnimatorSample::Cluster)
    {
        caps.insert("rich-text");
    }

    // Also mark all declared assets (expressions may select any declared asset dynamically).
    for aid in p.assets.keys() {
        referenced_assets.insert(aid.as_str());
    }

    // 2. Asset disk & decoded memory budgets (deduplicated by path).
    let mut seen_paths: BTreeSet<&str> = BTreeSet::new();
    let mut asset_file_count = 0usize;
    let mut total_asset_disk_bytes = 0u64;
    let mut max_texture_dimension_px = 0u32;
    let mut decoded_texture_bytes = 0u64;
    let mut decoded_hitsound_bytes = 0u64;
    let mut video_count = 0usize;

    for aid in &referenced_assets {
        let Some(aspec) = p.assets.get(*aid) else {
            continue;
        };
        if !seen_paths.insert(aspec.path.as_str()) {
            continue;
        }
        asset_file_count += 1;
        let Some(bytes) = files.get(&aspec.path) else {
            continue;
        };
        total_asset_disk_bytes = total_asset_disk_bytes.saturating_add(bytes.len() as u64);
        match aspec.kind {
            AssetKind::Image => {
                if let Ok([w, h]) = inspect_image_header(&aspec.path, bytes) {
                    max_texture_dimension_px = max_texture_dimension_px.max(w).max(h);
                    decoded_texture_bytes =
                        decoded_texture_bytes.saturating_add((w as u64) * (h as u64) * 4);
                } else if let Ok(tex) = playless_assets::TextureData::from_image_bytes(bytes) {
                    let (w, h) = (tex.width, tex.height);
                    max_texture_dimension_px = max_texture_dimension_px.max(w).max(h);
                    decoded_texture_bytes =
                        decoded_texture_bytes.saturating_add((w as u64) * (h as u64) * 4);
                }
            }
            AssetKind::Audio if *aid != p.music => {
                // Conservative upper bound estimate if WAV/PCM, or decoded bytes if known.
                decoded_hitsound_bytes = decoded_hitsound_bytes.saturating_add(bytes.len() as u64);
            }
            AssetKind::Video => {
                video_count += 1;
            }
            _ => {}
        }
    }

    // 3. Sweep-line worst-case concurrent PostFX passes and texture samples per frame.
    let mut events: Vec<(i64, i32, i64)> = Vec::with_capacity(fx_intervals.len() * 2);
    for &(s, e, taps) in &fx_intervals {
        // End events (-1) sort before start events (+1) at identical timestamps for [start, end).
        events.push((s, 1, taps as i64));
        events.push((e, -1, -(taps as i64)));
    }
    events.sort_by_key(|&(t, kind, _)| (t, kind));
    let mut cur_passes = 0i64;
    let mut max_passes = 0i64;
    let mut cur_taps = 0i64;
    let mut max_taps = 0i64;
    for (_, dp, dt) in events {
        cur_passes += dp as i64;
        cur_taps += dt;
        max_passes = max_passes.max(cur_passes);
        max_taps = max_taps.max(cur_taps);
    }

    // 4. Max simultaneous adjustment range nesting depth (only counting time-overlapping ranges).
    let mut max_nesting = 0usize;
    for (i, &(sa, ea, a, b)) in adj_ranges.iter().enumerate() {
        let mut depth = 1usize;
        for (j, &(sb, eb, c, d)) in adj_ranges.iter().enumerate() {
            let time_overlap = !(ea <= sb || eb <= sa);
            if i != j && time_overlap && c <= a && b <= d && (c < a || b < d) {
                depth += 1;
            }
        }
        max_nesting = max_nesting.max(depth);
    }

    let budgets = PzpChartBudgets {
        node_count: p.nodes.len(),
        playable_note_count,
        asset_file_count,
        total_asset_disk_bytes,
        max_texture_dimension_px,
        decoded_texture_bytes,
        decoded_hitsound_bytes,
        video_count,
        max_video_resolution_px: None,
        max_concurrent_post_fx_passes: max_passes.max(0) as usize,
        max_post_fx_texture_samples: max_taps.max(0) as usize,
        max_post_fx_nesting_depth: max_nesting,
    };

    let mut all_caps: BTreeSet<String> = caps.into_iter().map(String::from).collect();
    for req in &p.requires {
        all_caps.insert(req.clone());
    }
    Ok((all_caps.into_iter().collect(), budgets))
}

#[cfg(not(target_arch = "wasm32"))]
fn join_safe_fs_path(
    root_dir: &Path,
    rel: &str,
    asset_id: &str,
    source_label: &str,
) -> Result<std::path::PathBuf, Diagnostic> {
    if !is_valid_asset_path(rel) {
        return Err(Diagnostic::error(
            DiagnosticStage::Asset,
            format!("/assets/{asset_id}/path"),
            format!("invalid relative asset path `{rel}`"),
        )
        .with_id(asset_id)
        .with_source(source_label.to_string()));
    }
    let mut out = root_dir.to_path_buf();
    for seg in rel.split('/') {
        out.push(seg);
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_file_limited(path: &Path, max_bytes: u64, source_label: &str) -> Result<Vec<u8>, Diagnostic> {
    let file = std::fs::File::open(path).map_err(|e| {
        Diagnostic::error(
            DiagnosticStage::Structure,
            "",
            format!("failed to open `{}`: {e}", path.display()),
        )
        .with_source(source_label.to_string())
    })?;
    let meta = file.metadata().map_err(|e| {
        Diagnostic::error(
            DiagnosticStage::Structure,
            "",
            format!("failed to stat `{}`: {e}", path.display()),
        )
        .with_source(source_label.to_string())
    })?;
    if meta.len() > max_bytes {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            "",
            format!(
                "file `{}` size ({}) exceeds limit ({max_bytes})",
                path.display(),
                meta.len()
            ),
        )
        .with_source(source_label.to_string()));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| {
            Diagnostic::error(
                DiagnosticStage::Structure,
                "",
                format!("failed to read `{}`: {e}", path.display()),
            )
            .with_source(source_label.to_string())
        })?;
    if buf.len() as u64 > max_bytes {
        return Err(Diagnostic::error(
            DiagnosticStage::Structure,
            "",
            format!(
                "file `{}` actual byte count exceeds limit ({max_bytes})",
                path.display()
            ),
        )
        .with_source(source_label.to_string()));
    }
    Ok(buf)
}
