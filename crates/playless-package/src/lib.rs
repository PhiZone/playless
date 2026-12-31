//! Mode-agnostic PhiZone `.pzp` (`pzp/1`) package container.
//!
//! Layout:
//! ```text
//! song.pzp (ZIP64)
//! ├── manifest.json         (entry #0, STORE/Deflate, millisecond song-list scanning)
//! ├── charts/
//! │   └── in.pzc.json       (one or more charts across one or more game modes)
//! ├── assets/
//! │   ├── audio/...         (pre-compressed media stored with STORE for zero-copy streaming)
//! │   ├── video/...
//! │   ├── images/...
//! │   ├── fonts/...
//! │   └── shaders/...
//! └── integrity.json        (optional in dev; required for release/ranked verification)
//! ```
//!
//! All `assets.*.path` inside any chart in a `.pzp` resolve strictly relative to the package root
//! (`manifest.json` directory). Outer directories are never stripped and path traversal (`..`, `\`,
//! `:`, control chars, duplicate ZIP entries) is strictly rejected.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Cursor, Read, Seek, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const PZP_FORMAT_V1: &str = "pzp/1";
pub const PZC_FORMAT_V1: &str = "pzc/1";
pub const DEFAULT_MAX_FILE_COUNT: usize = 4096;
pub const DEFAULT_MAX_ENTRY_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 1024 * 1024 * 1024;
pub const DEFAULT_MAX_JSON_BYTES: u64 = 128 * 1024 * 1024;
pub const DEFAULT_MAX_SHADER_BYTES: u64 = 256 * 1024;

#[derive(Copy, Clone, Debug)]
pub struct PackageLimits {
    pub max_file_count: usize,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
    pub max_json_bytes: u64,
    pub max_shader_bytes: u64,
}

impl Default for PackageLimits {
    fn default() -> Self {
        Self {
            max_file_count: DEFAULT_MAX_FILE_COUNT,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_json_bytes: DEFAULT_MAX_JSON_BYTES,
            max_shader_bytes: DEFAULT_MAX_SHADER_BYTES,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageError(pub String);

impl std::fmt::Display for PackageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PackageError {}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PzpManifest {
    pub format: String,
    pub id: String,
    #[serde(default = "default_revision")]
    pub revision: u32,
    pub song: PzpSongMeta,
    pub charts: Vec<PzpChartEntry>,
}

fn default_revision() -> u32 {
    1
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PzpSongMeta {
    pub title: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_audio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_range_ns: Option<[i64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PzpChartEntry {
    pub id: String,
    pub mode: String,
    pub format: String,
    pub entry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difficulty: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_audio: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_range_ns: Option<[i64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_meta: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<PzpChartBudgets>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PzpChartBudgets {
    pub node_count: usize,
    pub playable_note_count: usize,
    pub asset_file_count: usize,
    pub total_asset_disk_bytes: u64,
    pub max_texture_dimension_px: u32,
    pub decoded_texture_bytes: u64,
    pub decoded_hitsound_bytes: u64,
    pub video_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_video_resolution_px: Option<[u32; 2]>,
    pub max_concurrent_post_fx_passes: usize,
    pub max_post_fx_texture_samples: usize,
    pub max_post_fx_nesting_depth: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PzpIntegrity {
    pub algorithm: String,
    pub files: BTreeMap<String, String>,
    pub charts: BTreeMap<String, String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DetectedInput {
    PzpPackage,
    PzcChartJson,
    Other,
}

/// Validates a strict package-relative UTF-8 `/` path.
pub fn is_valid_package_path(path: &str) -> bool {
    if path.is_empty()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains(':')
        || path.contains("//")
    {
        return false;
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return false;
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

/// Returns `true` for pre-compressed media formats that must be stored uncompressed (`STORE`)
/// inside `.pzp` archives for zero-copy streaming and fast seek.
pub fn should_store_uncompressed(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    const STORE_EXTS: &[&str] = &[
        ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".ogv", ".ogg", ".opus", ".mp3", ".m4a", ".aac",
        ".flac", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".woff2",
    ];
    STORE_EXTS.iter().any(|ext| lower.ends_with(ext))
}

/// Validates that an image file's actual magic bytes match its filename extension (when known)
/// and returns its decoded pixel dimensions `[width, height]`.
pub fn inspect_image_header(path: &str, bytes: &[u8]) -> Result<[u32; 2], PackageError> {
    let guessed = image::guess_format(bytes)
        .map_err(|e| PackageError(format!("unrecognized image format for `{path}`: {e}")))?;
    let ext = path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let expected = match ext.as_str() {
        "png" => Some(image::ImageFormat::Png),
        "jpg" | "jpeg" => Some(image::ImageFormat::Jpeg),
        "webp" => Some(image::ImageFormat::WebP),
        "gif" => Some(image::ImageFormat::Gif),
        _ => None,
    };
    if let Some(exp) = expected
        && exp != guessed
    {
        return Err(PackageError(format!(
            "image `{path}` extension implies {exp:?} but actual file magic is {guessed:?}"
        )));
    }
    let reader = image::ImageReader::with_format(Cursor::new(bytes), guessed);
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| PackageError(format!("failed to read dimensions of `{path}`: {e}")))?;
    Ok([w, h])
}

/// Computes canonical JSON BLAKE3 digest for a chart entry plus its referenced assets in order.
pub fn compute_chart_content_hash<'a>(
    entry_json: &str,
    ordered_assets: impl IntoIterator<Item = (&'a str, &'a str, &'a [u8])>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pzp-chart-hash/1\0");
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(
        entry_json.trim_start_matches('\u{FEFF}'),
    ) {
        hash_canonical_json(&val, &mut hasher);
    } else {
        hasher.update(entry_json.as_bytes());
    }
    hasher.update(b"\0");
    for (asset_id, rel_path, bytes) in ordered_assets {
        hasher.update(asset_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(rel_path.as_bytes());
        hasher.update(b"\0");
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    *hasher.finalize().as_bytes()
}

pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub fn hash_to_hex(hash: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in hash {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hash_canonical_json(value: &serde_json::Value, hasher: &mut blake3::Hasher) {
    use serde_json::Value;
    match value {
        Value::Null => {
            hasher.update(b"null");
        }
        Value::Bool(true) => {
            hasher.update(b"true");
        }
        Value::Bool(false) => {
            hasher.update(b"false");
        }
        Value::Number(n) => {
            if n.as_f64() == Some(0.0) && n.is_f64() {
                hasher.update(b"0.0");
            } else {
                hasher.update(n.to_string().as_bytes());
            }
        }
        Value::String(s) => {
            let enc = serde_json::to_string(s).expect("json string serialize");
            hasher.update(enc.as_bytes());
        }
        Value::Array(items) => {
            hasher.update(b"[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    hasher.update(b",");
                }
                hash_canonical_json(item, hasher);
            }
            hasher.update(b"]");
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            hasher.update(b"{");
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    hasher.update(b",");
                }
                let enc = serde_json::to_string(k).expect("json key serialize");
                hasher.update(enc.as_bytes());
                hasher.update(b":");
                hash_canonical_json(v, hasher);
            }
            hasher.update(b"}");
        }
    }
}

/// Loaded `.pzp` package archive (or directory) with validated manifest and exact path lookup.
#[derive(Clone, Debug)]
pub struct PzpPackage {
    pub source_label: String,
    pub manifest: PzpManifest,
    pub integrity: Option<PzpIntegrity>,
    pub files: BTreeMap<String, Vec<u8>>,
}

impl PzpPackage {
    /// Detects whether a local path is a `.pzp` package, standalone `.pzc.json`, or another format.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn detect_path(path: &Path) -> Result<DetectedInput, PackageError> {
        if path.is_dir() {
            return Ok(if path.join("manifest.json").is_file() {
                DetectedInput::PzpPackage
            } else {
                DetectedInput::Other
            });
        }
        let name_lower = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name_lower.ends_with(".json") {
            let text = std::fs::read_to_string(path)
                .map_err(|e| PackageError(format!("failed to read `{}`: {e}", path.display())))?;
            return Ok(detect_json_text(&text));
        }
        if name_lower.ends_with(".pzp") || name_lower.ends_with(".zip") {
            let file = std::fs::File::open(path)
                .map_err(|e| PackageError(format!("failed to open `{}`: {e}", path.display())))?;
            return detect_zip_reader(std::io::BufReader::new(file));
        }
        Ok(DetectedInput::Other)
    }

    pub fn detect_zip_bytes(bytes: &[u8]) -> Result<DetectedInput, PackageError> {
        detect_zip_reader(Cursor::new(bytes))
    }

    /// Reads ONLY `manifest.json` from a `.pzp` archive for fast song-list indexing.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_manifest_only(path: &Path) -> Result<PzpManifest, PackageError> {
        if path.is_dir() {
            let bytes = std::fs::read(path.join("manifest.json")).map_err(|e| {
                PackageError(format!("missing `manifest.json` in `{}`: {e}", path.display()))
            })?;
            return parse_manifest_bytes(&bytes);
        }
        let file = std::fs::File::open(path)
            .map_err(|e| PackageError(format!("failed to open `{}`: {e}", path.display())))?;
        let mut archive = ZipArchive::new(std::io::BufReader::new(file))
            .map_err(|e| PackageError(format!("invalid ZIP `{}`: {e}", path.display())))?;
        let mut entry = archive
            .by_name("manifest.json")
            .map_err(|_| PackageError("package does not contain root `manifest.json`".to_string()))?;
        let mut buf = Vec::new();
        entry
            .by_ref()
            .take(DEFAULT_MAX_JSON_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| PackageError(format!("failed reading `manifest.json`: {e}")))?;
        if buf.len() as u64 > DEFAULT_MAX_JSON_BYTES {
            return Err(PackageError("`manifest.json` exceeds size limit".to_string()));
        }
        parse_manifest_bytes(&buf)
    }

    /// Loads a `.pzp` archive or directory from disk.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(path: &Path, limits: PackageLimits) -> Result<Self, PackageError> {
        if path.is_dir() {
            return Self::from_directory(path, limits);
        }
        let file = std::fs::File::open(path)
            .map_err(|e| PackageError(format!("failed to open `{}`: {e}", path.display())))?;
        Self::from_zip_reader(std::io::BufReader::new(file), path.display().to_string(), limits)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_directory(dir: &Path, limits: PackageLimits) -> Result<Self, PackageError> {
        let mut files = BTreeMap::new();
        let mut total = 0u64;
        collect_dir_strict(dir, dir, limits, &mut total, &mut files)?;
        Self::from_file_map(dir.display().to_string(), files)
    }

    pub fn from_zip_bytes(
        bytes: &[u8],
        source_label: impl Into<String>,
        limits: PackageLimits,
    ) -> Result<Self, PackageError> {
        Self::from_zip_reader(Cursor::new(bytes), source_label.into(), limits)
    }

    pub fn from_zip_reader<R: Read + Seek>(
        reader: R,
        source_label: String,
        limits: PackageLimits,
    ) -> Result<Self, PackageError> {
        let mut archive = ZipArchive::new(reader)
            .map_err(|e| PackageError(format!("invalid `.pzp` ZIP archive `{source_label}`: {e}")))?;
        if archive.len() > limits.max_file_count {
            return Err(PackageError(format!(
                "package contains {} entries, exceeding limit {}",
                archive.len(),
                limits.max_file_count
            )));
        }

        let mut files = BTreeMap::new();
        let mut seen = HashSet::with_capacity(archive.len());
        let mut total = 0u64;

        for i in 0..archive.len() {
            let mut file = archive
                .by_index(i)
                .map_err(|e| PackageError(format!("failed to read ZIP entry {i}: {e}")))?;
            if file.is_dir() {
                continue;
            }
            let raw_name = file
                .name()
                .map_err(|e| PackageError(format!("non-UTF-8 ZIP entry at index {i}: {e}")))?
                .into_owned();
            if !is_valid_package_path(&raw_name) {
                return Err(PackageError(format!("invalid package entry path `{raw_name}`")));
            }
            if !seen.insert(raw_name.clone()) {
                return Err(PackageError(format!("duplicate package entry `{raw_name}`")));
            }
            let limit = if raw_name == "manifest.json" || raw_name == "integrity.json" {
                limits.max_json_bytes.min(limits.max_entry_bytes)
            } else {
                limits.max_entry_bytes
            };
            if file.size() > limit {
                return Err(PackageError(format!(
                    "entry `{raw_name}` declared size {} exceeds limit {limit}",
                    file.size()
                )));
            }
            let mut buf = Vec::with_capacity((file.size() as usize).min(1024 * 1024));
            (&mut file)
                .take(limit.saturating_add(1))
                .read_to_end(&mut buf)
                .map_err(|e| PackageError(format!("failed reading `{raw_name}`: {e}")))?;
            if buf.len() as u64 > limit {
                return Err(PackageError(format!(
                    "entry `{raw_name}` actual size exceeds limit {limit}"
                )));
            }
            total = total.saturating_add(buf.len() as u64);
            if total > limits.max_total_bytes {
                return Err(PackageError(format!(
                    "package total uncompressed size exceeds limit {}",
                    limits.max_total_bytes
                )));
            }
            files.insert(raw_name, buf);
        }

        Self::from_file_map(source_label, files)
    }

    pub fn from_file_map(
        source_label: String,
        files: BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, PackageError> {
        let Some(manifest_bytes) = files.get("manifest.json") else {
            return Err(PackageError(format!(
                "`{source_label}` does not contain root `manifest.json`"
            )));
        };
        let manifest = parse_manifest_bytes(manifest_bytes)?;
        let integrity = match files.get("integrity.json") {
            Some(bytes) => {
                let text = std::str::from_utf8(bytes)
                    .map_err(|e| PackageError(format!("`integrity.json` invalid UTF-8: {e}")))?;
                let int: PzpIntegrity = serde_json::from_str(text)
                    .map_err(|e| PackageError(format!("invalid `integrity.json`: {e}")))?;
                if int.algorithm != "blake3" {
                    return Err(PackageError(format!(
                        "unsupported integrity algorithm `{}` (expected `blake3`)",
                        int.algorithm
                    )));
                }
                Some(int)
            }
            None => None,
        };
        Ok(Self {
            source_label,
            manifest,
            integrity,
            files,
        })
    }

    pub fn chart_entry(&self, chart_id: Option<&str>) -> Result<&PzpChartEntry, PackageError> {
        match chart_id {
            Some(id) => self
                .manifest
                .charts
                .iter()
                .find(|c| c.id == id)
                .ok_or_else(|| PackageError(format!("chart id `{id}` not found in manifest"))),
            None => self
                .manifest
                .charts
                .first()
                .ok_or_else(|| PackageError("manifest contains no charts".to_string())),
        }
    }

    pub fn chart_json(&self, chart_id: Option<&str>) -> Result<(&PzpChartEntry, &str), PackageError> {
        let entry = self.chart_entry(chart_id)?;
        let bytes = self
            .files
            .get(&entry.entry)
            .ok_or_else(|| PackageError(format!("chart entry `{}` missing from package", entry.entry)))?;
        let text = std::str::from_utf8(bytes)
            .map_err(|e| PackageError(format!("chart `{}` is not valid UTF-8: {e}", entry.entry)))?;
        Ok((entry, text))
    }

    /// Verifies every file listed in `integrity.json` against actual package bytes.
    pub fn verify_integrity(&self) -> Result<(), PackageError> {
        let Some(ref int) = self.integrity else {
            return Err(PackageError("package has no `integrity.json`".to_string()));
        };
        for (path, expected) in &int.files {
            let Some(bytes) = self.files.get(path) else {
                return Err(PackageError(format!(
                    "integrity mismatch: missing file `{path}`"
                )));
            };
            let actual = blake3_hex(bytes);
            if &actual != expected {
                return Err(PackageError(format!(
                    "integrity mismatch for `{path}`: expected {expected}, got {actual}"
                )));
            }
        }
        Ok(())
    }

    /// Writes this `.pzp` package to a ZIP writer with `manifest.json` as entry #0,
    /// `STORE` for pre-compressed media, and Deflate for JSON/WGSL/uncompressed files.
    pub fn write_zip<W: Write + Seek>(&self, writer: W) -> Result<(), PackageError> {
        let mut zip = ZipWriter::new(writer);
        let manifest_bytes = serde_json::to_vec_pretty(&self.manifest)
            .map_err(|e| PackageError(format!("failed serializing manifest.json: {e}")))?;
        zip.start_file(
            "manifest.json",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .map_err(|e| PackageError(format!("zip write manifest.json failed: {e}")))?;
        zip.write_all(&manifest_bytes)
            .map_err(|e| PackageError(format!("zip write manifest.json body failed: {e}")))?;

        for (path, data) in &self.files {
            if path == "manifest.json" || path == "integrity.json" {
                continue;
            }
            if !is_valid_package_path(path) {
                return Err(PackageError(format!("refusing to pack invalid path `{path}`")));
            }
            let method = if should_store_uncompressed(path) {
                CompressionMethod::Stored
            } else {
                CompressionMethod::Deflated
            };
            let opts = SimpleFileOptions::default()
                .compression_method(method)
                .large_file(data.len() as u64 >= 0xFFFF_FFFF);
            zip.start_file(path, opts)
                .map_err(|e| PackageError(format!("zip start `{path}` failed: {e}")))?;
            zip.write_all(data)
                .map_err(|e| PackageError(format!("zip write `{path}` failed: {e}")))?;
        }

        if let Some(ref integrity) = self.integrity {
            let int_bytes = serde_json::to_vec_pretty(integrity)
                .map_err(|e| PackageError(format!("failed serializing integrity.json: {e}")))?;
            zip.start_file(
                "integrity.json",
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .map_err(|e| PackageError(format!("zip write integrity.json failed: {e}")))?;
            zip.write_all(&int_bytes)
                .map_err(|e| PackageError(format!("zip write integrity.json body failed: {e}")))?;
        }

        zip.finish()
            .map_err(|e| PackageError(format!("zip finish failed: {e}")))?;
        Ok(())
    }

    pub fn to_zip_bytes(&self) -> Result<Vec<u8>, PackageError> {
        let mut cursor = Cursor::new(Vec::new());
        self.write_zip(&mut cursor)?;
        Ok(cursor.into_inner())
    }
}

/// Builder for creating canonical `.pzp` packages with `manifest.json` + `integrity.json`.
#[derive(Clone, Debug)]
pub struct PzpBuilder {
    pub manifest: PzpManifest,
    pub files: BTreeMap<String, Vec<u8>>,
    pub chart_hashes: BTreeMap<String, [u8; 32]>,
}

impl PzpBuilder {
    pub fn new(id: impl Into<String>, song: PzpSongMeta) -> Self {
        Self {
            manifest: PzpManifest {
                format: PZP_FORMAT_V1.to_string(),
                id: id.into(),
                revision: 1,
                song,
                charts: Vec::new(),
            },
            files: BTreeMap::new(),
            chart_hashes: BTreeMap::new(),
        }
    }

    pub fn add_file(&mut self, rel_path: impl Into<String>, bytes: Vec<u8>) -> Result<(), PackageError> {
        let rel = rel_path.into();
        if !is_valid_package_path(&rel) {
            return Err(PackageError(format!("invalid package path `{rel}`")));
        }
        self.files.insert(rel, bytes);
        Ok(())
    }

    pub fn add_chart(
        &mut self,
        entry: PzpChartEntry,
        chart_json: String,
        chart_content_hash: [u8; 32],
    ) -> Result<(), PackageError> {
        if !is_valid_package_path(&entry.entry) {
            return Err(PackageError(format!(
                "invalid chart entry path `{}`",
                entry.entry
            )));
        }
        if self.manifest.charts.iter().any(|c| c.id == entry.id) {
            return Err(PackageError(format!("duplicate chart id `{}`", entry.id)));
        }
        self.files
            .insert(entry.entry.clone(), chart_json.into_bytes());
        self.chart_hashes
            .insert(entry.id.clone(), chart_content_hash);
        self.manifest.charts.push(entry);
        Ok(())
    }

    pub fn build(self) -> Result<PzpPackage, PackageError> {
        validate_manifest(&self.manifest)?;
        let mut file_hashes = BTreeMap::new();
        for (path, bytes) in &self.files {
            if path != "manifest.json" && path != "integrity.json" {
                file_hashes.insert(path.clone(), blake3_hex(bytes));
            }
        }
        let mut chart_hex = BTreeMap::new();
        for (cid, hash) in &self.chart_hashes {
            chart_hex.insert(cid.clone(), hash_to_hex(hash));
        }
        let integrity = PzpIntegrity {
            algorithm: "blake3".to_string(),
            files: file_hashes,
            charts: chart_hex,
        };
        let mut files = self.files;
        files.insert(
            "manifest.json".to_string(),
            serde_json::to_vec_pretty(&self.manifest)
                .map_err(|e| PackageError(format!("manifest serialize error: {e}")))?,
        );
        files.insert(
            "integrity.json".to_string(),
            serde_json::to_vec_pretty(&integrity)
                .map_err(|e| PackageError(format!("integrity serialize error: {e}")))?,
        );
        Ok(PzpPackage {
            source_label: format!("{}.pzp", self.manifest.id),
            manifest: self.manifest,
            integrity: Some(integrity),
            files,
        })
    }
}

fn parse_manifest_bytes(bytes: &[u8]) -> Result<PzpManifest, PackageError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| PackageError(format!("`manifest.json` invalid UTF-8: {e}")))?;
    let manifest: PzpManifest = serde_json::from_str(text.trim_start_matches('\u{FEFF}'))
        .map_err(|e| PackageError(format!("invalid `manifest.json`: {e}")))?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_manifest(m: &PzpManifest) -> Result<(), PackageError> {
    if m.format != PZP_FORMAT_V1 {
        return Err(PackageError(format!(
            "unsupported package format `{}` (expected `{PZP_FORMAT_V1}`)",
            m.format
        )));
    }
    if m.id.trim().is_empty() {
        return Err(PackageError("`manifest.id` must be non-empty".to_string()));
    }
    if m.charts.is_empty() {
        return Err(PackageError("`manifest.charts` must contain at least one chart".to_string()));
    }
    if let Some(ref c) = m.song.cover
        && !is_valid_package_path(c)
    {
        return Err(PackageError(format!("invalid `song.cover` path `{c}`")));
    }
    if let Some(ref a) = m.song.preview_audio
        && !is_valid_package_path(a)
    {
        return Err(PackageError(format!("invalid `song.previewAudio` path `{a}`")));
    }
    let mut seen_ids: HashMap<&str, ()> = HashMap::new();
    for ch in &m.charts {
        if ch.id.trim().is_empty() {
            return Err(PackageError("chart entry `id` must be non-empty".to_string()));
        }
        if seen_ids.insert(&ch.id, ()).is_some() {
            return Err(PackageError(format!("duplicate chart id `{}`", ch.id)));
        }
        if !is_valid_package_path(&ch.entry) {
            return Err(PackageError(format!(
                "invalid chart `{}` entry path `{}`",
                ch.id, ch.entry
            )));
        }
        if let Some(ref c) = ch.cover
            && !is_valid_package_path(c)
        {
            return Err(PackageError(format!(
                "invalid chart `{}` cover path `{c}`",
                ch.id
            )));
        }
        if let Some(ref a) = ch.preview_audio
            && !is_valid_package_path(a)
        {
            return Err(PackageError(format!(
                "invalid chart `{}` previewAudio path `{a}`",
                ch.id
            )));
        }
    }
    Ok(())
}

pub fn detect_json_text(text: &str) -> DetectedInput {
    let trimmed = text.trim_start_matches('\u{FEFF}');
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(serde_json::Value::String(fmt)) = map.get("format")
    {
        if fmt == PZC_FORMAT_V1 || fmt.starts_with("pzc/") {
            return DetectedInput::PzcChartJson;
        }
        if fmt == PZP_FORMAT_V1 || fmt.starts_with("pzp/") {
            return DetectedInput::PzpPackage;
        }
    }
    DetectedInput::Other
}

fn detect_zip_reader<R: Read + Seek>(reader: R) -> Result<DetectedInput, PackageError> {
    let mut archive = ZipArchive::new(reader)
        .map_err(|e| PackageError(format!("invalid ZIP archive: {e}")))?;
    for i in 0..archive.len() {
        let file = archive
            .by_index(i)
            .map_err(|e| PackageError(format!("failed to inspect ZIP entry {i}: {e}")))?;
        if file.is_dir() {
            continue;
        }
        if let Ok(name) = file.name()
            && name == "manifest.json"
        {
            return Ok(DetectedInput::PzpPackage);
        }
    }
    Ok(DetectedInput::Other)
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_dir_strict(
    root: &Path,
    cur: &Path,
    limits: PackageLimits,
    total: &mut u64,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), PackageError> {
    let entries = std::fs::read_dir(cur)
        .map_err(|e| PackageError(format!("failed reading dir `{}`: {e}", cur.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| PackageError(format!("dir entry error: {e}")))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| PackageError(format!("stat `{}` failed: {e}", path.display())))?;
        if meta.file_type().is_symlink() {
            return Err(PackageError(format!(
                "symlinks are forbidden in package: `{}`",
                path.display()
            )));
        }
        if meta.is_dir() {
            collect_dir_strict(root, &path, limits, total, out)?;
        } else if meta.is_file() {
            if out.len() >= limits.max_file_count {
                return Err(PackageError(format!(
                    "package exceeds max file count {}",
                    limits.max_file_count
                )));
            }
            let rel = path
                .strip_prefix(root)
                .map_err(|e| PackageError(format!("strip_prefix failed: {e}")))?
                .to_string_lossy()
                .replace('\\', "/");
            if !is_valid_package_path(&rel) {
                return Err(PackageError(format!("invalid package path `{rel}`")));
            }
            let data = std::fs::read(&path)
                .map_err(|e| PackageError(format!("read `{}` failed: {e}", path.display())))?;
            if data.len() as u64 > limits.max_entry_bytes {
                return Err(PackageError(format!(
                    "file `{rel}` exceeds entry limit {}",
                    limits.max_entry_bytes
                )));
            }
            *total = total.saturating_add(data.len() as u64);
            if *total > limits.max_total_bytes {
                return Err(PackageError(format!(
                    "package exceeds total byte limit {}",
                    limits.max_total_bytes
                )));
            }
            out.insert(rel, data);
        }
    }
    Ok(())
}

/// Generates the authoritative JSON Schema (Draft 2020-12) for `.pzp` `manifest.json` (`pzp/1`).
#[cfg(feature = "schema")]
pub fn pzp_manifest_v1_schema() -> serde_json::Value {
    let mut root = serde_json::to_value(schemars::schema_for!(PzpManifest))
        .expect("schemars PzpManifest schema serializes");
    if let Some(obj) = root.as_object_mut() {
        obj.insert(
            "title".into(),
            serde_json::json!("PhiZone Package Manifest (pzp/1)"),
        );
        obj.insert(
            "description".into(),
            serde_json::json!(
                "Auto-generated Draft 2020-12 JSON Schema for `.pzp` package `manifest.json`."
            ),
        );
        if let Some(props) = obj.get_mut("properties").and_then(|v| v.as_object_mut()) {
            if let Some(fmt) = props.get_mut("format").and_then(|v| v.as_object_mut()) {
                fmt.insert("const".into(), serde_json::json!(PZP_FORMAT_V1));
            }
            if let Some(id) = props.get_mut("id").and_then(|v| v.as_object_mut()) {
                id.insert("minLength".into(), serde_json::json!(1));
            }
            if let Some(charts) = props.get_mut("charts").and_then(|v| v.as_object_mut()) {
                charts.insert("minItems".into(), serde_json::json!(1));
            }
        }
    }
    root
}

/// Generates the authoritative JSON Schema (Draft 2020-12) for `.pzp` `integrity.json` (`blake3`).
#[cfg(feature = "schema")]
pub fn pzp_integrity_v1_schema() -> serde_json::Value {
    let mut root = serde_json::to_value(schemars::schema_for!(PzpIntegrity))
        .expect("schemars PzpIntegrity schema serializes");
    if let Some(obj) = root.as_object_mut() {
        obj.insert(
            "title".into(),
            serde_json::json!("PhiZone Package Integrity Manifest (pzp/1)"),
        );
        obj.insert(
            "description".into(),
            serde_json::json!(
                "Auto-generated Draft 2020-12 JSON Schema for `.pzp` package `integrity.json` (BLAKE3 digests)."
            ),
        );
        if let Some(props) = obj.get_mut("properties").and_then(|v| v.as_object_mut()) {
            if let Some(alg) = props.get_mut("algorithm").and_then(|v| v.as_object_mut()) {
                alg.insert("const".into(), serde_json::json!("blake3"));
            }
            for map_key in ["files", "charts"] {
                if let Some(ap) = props
                    .get_mut(map_key)
                    .and_then(|v| v.get_mut("additionalProperties"))
                    .and_then(|v| v.as_object_mut())
                {
                    ap.insert("pattern".into(), serde_json::json!("^[0-9a-f]{64}$"));
                }
            }
        }
    }
    root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_mode_pzp_roundtrip_and_independent_chart_hashes() {
        let mut b = PzpBuilder::new(
            "demo.song",
            PzpSongMeta {
                title: "Multi Mode".to_string(),
                artist: "PhiZone".to_string(),
                cover: Some("assets/images/cover.png".to_string()),
                preview_audio: Some("assets/audio/song.ogg".to_string()),
                preview_range_ns: Some([10_000_000_000, 25_000_000_000]),
            },
        );
        let audio = b"fake-ogg-stream".to_vec();
        b.add_file("assets/audio/song.ogg", audio.clone()).unwrap();
        let phi_json = r#"{"format":"pzc/1","mode":"phigros"}"#.to_string();
        let phi_hash = compute_chart_content_hash(
            &phi_json,
            [("music", "assets/audio/song.ogg", audio.as_slice())],
        );
        b.add_chart(
            PzpChartEntry {
                id: "phi_in".to_string(),
                mode: "phigros".to_string(),
                format: PZC_FORMAT_V1.to_string(),
                entry: "charts/phi_in.pzc.json".to_string(),
                level: Some("IN Lv.15".to_string()),
                difficulty: Some(15.2),
                authors: vec!["CharterA".to_string()],
                cover: None,
                preview_audio: None,
                preview_range_ns: None,
                mode_meta: None,
                capabilities: vec!["shaders".to_string()],
                budgets: Some(PzpChartBudgets::default()),
            },
            phi_json.clone(),
            phi_hash,
        )
        .unwrap();

        // Adding a second mode chart to the same package must NOT alter `phi_in`'s chart hash!
        let k4_json = r#"{"format":"pzc/1","mode":"mania-4k"}"#.to_string();
        let k4_hash = compute_chart_content_hash(
            &k4_json,
            [("music", "assets/audio/song.ogg", audio.as_slice())],
        );
        b.add_chart(
            PzpChartEntry {
                id: "k4_hd".to_string(),
                mode: "mania-4k".to_string(),
                format: PZC_FORMAT_V1.to_string(),
                entry: "charts/k4_hd.pzc.json".to_string(),
                level: Some("HD Lv.10".to_string()),
                difficulty: Some(10.0),
                authors: vec!["CharterB".to_string()],
                cover: None,
                preview_audio: None,
                preview_range_ns: None,
                mode_meta: Some(serde_json::json!({"keys": 4})),
                capabilities: vec![],
                budgets: None,
            },
            k4_json,
            k4_hash,
        )
        .unwrap();

        let pkg = b.build().unwrap();
        let zip_bytes = pkg.to_zip_bytes().unwrap();

        // Verify manifest.json is ZIP entry #0 and audio is Stored!
        let mut zr = ZipArchive::new(Cursor::new(&zip_bytes)).unwrap();
        assert_eq!(zr.by_index(0).unwrap().name().unwrap(), "manifest.json");
        assert_eq!(
            zr.by_name("assets/audio/song.ogg").unwrap().compression(),
            CompressionMethod::Stored
        );

        let loaded = PzpPackage::from_zip_bytes(&zip_bytes, "demo.pzp", PackageLimits::default()).unwrap();
        loaded.verify_integrity().unwrap();
        assert_eq!(loaded.manifest.charts.len(), 2);
        assert_eq!(
            loaded.integrity.as_ref().unwrap().charts["phi_in"],
            hash_to_hex(&phi_hash)
        );
        assert_ne!(phi_hash, k4_hash);
    }

    #[test]
    fn inspect_image_header_rejects_mismatched_extension() {
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([255, 0, 0, 255]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        assert_eq!(inspect_image_header("ok.png", &png_bytes).unwrap(), [4, 4]);
        assert!(inspect_image_header("fake.JPG", &png_bytes).is_err());
    }

    #[cfg(feature = "schema")]
    #[test]
    fn pzp_manifest_and_integrity_schemas_validate_packages_and_reject_invalid() {
        let manifest_schema_val = pzp_manifest_v1_schema();
        let integrity_schema_val = pzp_integrity_v1_schema();

        jsonschema::meta::validate(&manifest_schema_val)
            .expect("manifest schema must conform to Draft 2020-12 meta-schema");
        jsonschema::meta::validate(&integrity_schema_val)
            .expect("integrity schema must conform to Draft 2020-12 meta-schema");

        let manifest_validator = jsonschema::draft202012::new(&manifest_schema_val)
            .expect("compile manifest validator");
        let integrity_validator = jsonschema::draft202012::new(&integrity_schema_val)
            .expect("compile integrity validator");

        let mut b = PzpBuilder::new(
            "schema.test",
            PzpSongMeta {
                title: "Schema Test".into(),
                artist: "PhiZone".into(),
                cover: None,
                preview_audio: None,
                preview_range_ns: None,
            },
        );
        let audio = b"audio".to_vec();
        b.add_file("assets/bgm.ogg", audio.clone()).unwrap();
        let chart_json = r#"{"format":"pzc/1","mode":"phigros/1"}"#.to_string();
        let hash = compute_chart_content_hash(&chart_json, [("bgm", "assets/bgm.ogg", audio.as_slice())]);
        b.add_chart(
            PzpChartEntry {
                id: "in".into(),
                mode: "phigros/1".into(),
                format: PZC_FORMAT_V1.into(),
                entry: "charts/in.pzc.json".into(),
                level: Some("IN Lv.15".into()),
                difficulty: Some(15.0),
                authors: vec!["Author".into()],
                cover: None,
                preview_audio: None,
                preview_range_ns: None,
                mode_meta: None,
                capabilities: vec![],
                budgets: Some(PzpChartBudgets::default()),
            },
            chart_json,
            hash,
        )
        .unwrap();
        let pkg = b.build().unwrap();

        let manifest_json = serde_json::to_value(&pkg.manifest).unwrap();
        let integrity_json = serde_json::to_value(pkg.integrity.as_ref().unwrap()).unwrap();
        assert!(
            manifest_validator.is_valid(&manifest_json),
            "valid manifest rejected: {:?}",
            manifest_validator.validate(&manifest_json)
        );
        assert!(
            integrity_validator.is_valid(&integrity_json),
            "valid integrity rejected: {:?}",
            integrity_validator.validate(&integrity_json)
        );

        // Negative cases
        let bad_manifest = serde_json::json!({
            "format": "pzp/99",
            "id": "x",
            "song": { "title": "T" },
            "charts": []
        });
        assert!(!manifest_validator.is_valid(&bad_manifest));

        let bad_integrity = serde_json::json!({
            "algorithm": "sha256",
            "files": { "a": "not-a-64-hex-hash" },
            "charts": {}
        });
        assert!(!integrity_validator.is_valid(&bad_integrity));
    }
}
