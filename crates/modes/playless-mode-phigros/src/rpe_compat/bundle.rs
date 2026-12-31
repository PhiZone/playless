use std::collections::BTreeMap;

use playless_assets::{AssetArchive, is_video_extension};
use playless_mode_api::ModeError;

/// Validates and normalizes a chart-relative video path, rejecting absolute paths,
/// Windows drive prefixes, UNC paths, and `..` traversal components.
pub fn normalize_video_rel_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    if trimmed.starts_with('\\') || normalized.starts_with("//") {
        return None;
    }
    let rel = normalized.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return None;
    }
    let mut parts = Vec::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

const MAX_CHART_BYTES: usize = 128 * 1024 * 1024;
const MAX_EXTRA_BYTES: usize = 32 * 1024 * 1024;
const MAX_AUDIO_BYTES: usize = 512 * 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_VIDEO_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Handle to a temporary file extracted from a ZIP/PEZ archive; removed automatically on drop.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct TempVideoFile {
    path: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl TempVideoFile {
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Source reference for a chart video referenced by `extra.json`, avoiding loading
/// large media files into RAM or WASM linear memory.
#[derive(Clone, Debug)]
pub enum VideoSource {
    #[cfg(not(target_arch = "wasm32"))]
    Path(std::path::PathBuf),
    #[cfg(not(target_arch = "wasm32"))]
    TempFile(std::sync::Arc<TempVideoFile>),
    /// Relative asset path to be resolved externally (e.g. browser Blob URL on `wasm32`).
    ExternalRef(String),
}

impl VideoSource {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn local_path(&self) -> Option<&std::path::Path> {
        match self {
            Self::Path(p) => Some(p.as_path()),
            Self::TempFile(tf) => Some(tf.path()),
            Self::ExternalRef(_) => None,
        }
    }
}

/// Options controlling chart/asset extraction from an RPE bundle.
#[derive(Clone, Debug, Default)]
pub struct BundleLoadOptions {
    /// Explicit chart entry inside the archive (overrides `info.txt` / auto-discovery).
    pub chart_entry: Option<String>,
    /// Whether to read the bundled BGM audio bytes.
    pub include_audio: bool,
}

/// Extracted RPE chart bundle, shared by native CLI and Web/WASM hosts.
#[derive(Clone, Debug, Default)]
pub struct RpeBundle {
    pub chart_json: String,
    pub extra_json: Option<String>,
    pub audio: Option<(String, Vec<u8>)>,
    pub illustration: Option<(String, Vec<u8>)>,
    pub line_textures: BTreeMap<String, Vec<u8>>,
    pub custom_hitsounds: BTreeMap<String, Vec<u8>>,
    pub custom_fonts: BTreeMap<String, Vec<u8>>,
    pub custom_shaders: BTreeMap<String, String>,
    pub video_sources: BTreeMap<String, VideoSource>,
    pub title_override: Option<String>,
    pub level_override: Option<String>,
}

impl RpeBundle {
    pub fn from_zip_bytes(bytes: &[u8], opts: &BundleLoadOptions) -> Result<Self, ModeError> {
        Self::from_zip_bytes_with_extra(bytes, None, opts)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_zip_bytes_in_temp_dir(
        bytes: &[u8],
        opts: &BundleLoadOptions,
        temp_root: Option<&std::path::Path>,
    ) -> Result<Self, ModeError> {
        Self::from_zip_bytes_with_extra_and_temp_dir(bytes, None, opts, temp_root)
    }

    pub fn from_zip_bytes_with_extra(
        bytes: &[u8],
        extra_override: Option<String>,
        opts: &BundleLoadOptions,
    ) -> Result<Self, ModeError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::from_zip_bytes_with_extra_and_temp_dir(bytes, extra_override, opts, None)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let archive = AssetArchive::from_zip_bytes_excluding(
                bytes,
                playless_assets::ArchiveLimits::default(),
                is_video_extension,
            )
            .map_err(|e| ModeError(e.0))?;
            let mut bundle = Self::from_archive(&archive, extra_override, opts)?;
            let _ = bytes;
            for req_path in extract_extra_video_paths(bundle.extra_json.as_deref()) {
                bundle
                    .video_sources
                    .insert(req_path.clone(), VideoSource::ExternalRef(req_path));
            }
            Ok(bundle)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_zip_bytes_with_extra_and_temp_dir(
        bytes: &[u8],
        extra_override: Option<String>,
        opts: &BundleLoadOptions,
        temp_root: Option<&std::path::Path>,
    ) -> Result<Self, ModeError> {
        let archive = AssetArchive::from_zip_bytes_excluding(
            bytes,
            playless_assets::ArchiveLimits::default(),
            is_video_extension,
        )
        .map_err(|e| ModeError(e.0))?;
        let mut bundle = Self::from_archive(&archive, extra_override, opts)?;
        populate_zip_video_sources(|| std::io::Cursor::new(bytes), &mut bundle, temp_root);
        Ok(bundle)
    }

    pub fn from_archive(
        archive: &AssetArchive,
        extra_override: Option<String>,
        opts: &BundleLoadOptions,
    ) -> Result<Self, ModeError> {
        parse_archive_bundle(archive, extra_override, opts)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(
        chart_path: &std::path::Path,
        extra_path: Option<&std::path::Path>,
        opts: &BundleLoadOptions,
    ) -> Result<Self, ModeError> {
        load_from_path(chart_path, extra_path, opts)
    }
}

/// Resolves an asset name against a bundle map with case/path/base-name normalization.
pub fn lookup_bundle_asset<'a, V>(map: &'a BTreeMap<String, V>, requested: &str) -> Option<&'a V> {
    let trimmed = requested.trim();
    if let Some(v) = map.get(trimmed) {
        return Some(v);
    }
    let stripped = trimmed.trim_start_matches('/');
    if let Some(v) = map.get(stripped) {
        return Some(v);
    }
    let lower = stripped.replace('\\', "/").to_ascii_lowercase();
    map.iter()
        .find(|(k, _)| {
            k.trim()
                .trim_start_matches('/')
                .replace('\\', "/")
                .to_ascii_lowercase()
                == lower
        })
        .map(|(_, v)| v)
}

fn read_entry(archive: &AssetArchive, name: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let bytes = archive
        .read_bytes(name)
        .ok_or_else(|| format!("archive entry `{name}` was not found"))?;
    if bytes.len() > max_bytes {
        return Err(format!(
            "archive entry `{name}` is too large ({} bytes, limit {max_bytes})",
            bytes.len()
        ));
    }
    Ok(bytes.to_vec())
}

fn find_archive_entry(
    archive: &AssetArchive,
    requested: &str,
    required_extension: Option<&str>,
) -> Result<Option<String>, String> {
    archive
        .find_entry(requested, required_extension)
        .map_err(|e| e.0)
}

fn parse_info(bytes: &[u8]) -> BTreeMap<String, String> {
    let text = String::from_utf8_lossy(bytes);
    text.lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            let key = key.trim().to_ascii_lowercase();
            let val = value
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
            matches!(
                key.as_str(),
                "chart" | "song" | "music" | "picture" | "illustration" | "name" | "level"
            )
            .then_some((key, val))
        })
        .collect()
}

fn parse_archive_bundle(
    archive: &AssetArchive,
    extra_override: Option<String>,
    opts: &BundleLoadOptions,
) -> Result<RpeBundle, ModeError> {
    let names = archive.list_paths();
    let info = match find_archive_entry(archive, "info.txt", None)? {
        Some(name) => parse_info(&read_entry(archive, &name, MAX_EXTRA_BYTES)?),
        None => BTreeMap::new(),
    };
    let info = if info.is_empty() {
        match find_archive_entry(archive, "info.yml", None)? {
            Some(name) => parse_info(&read_entry(archive, &name, MAX_EXTRA_BYTES)?),
            None => info,
        }
    } else {
        info
    };

    let requested_chart = opts
        .chart_entry
        .as_deref()
        .or_else(|| info.get("chart").map(String::as_str));
    let chart_name = if let Some(requested) = requested_chart {
        find_archive_entry(archive, requested, Some(".json"))?
            .ok_or_else(|| format!("chart entry `{requested}` was not found in the archive"))?
    } else {
        find_rpe_chart(archive, names)?
    };

    let chart_bytes = read_entry(archive, &chart_name, MAX_CHART_BYTES)?;
    let chart_json = String::from_utf8(chart_bytes)
        .map_err(|e| format!("chart entry `{chart_name}` is not UTF-8: {e}"))?;
    if !is_rpe_chart(&chart_json) {
        return Err(ModeError(format!(
            "archive entry `{chart_name}` is not an RPE JSON chart"
        )));
    }

    let extra_json = match extra_override {
        Some(extra) => Some(extra),
        None => match find_extra_entry(archive, &chart_name)? {
            Some(name) => {
                let bytes = read_entry(archive, &name, MAX_EXTRA_BYTES)?;
                Some(
                    String::from_utf8(bytes)
                        .map_err(|e| format!("extra.json entry `{name}` is not UTF-8: {e}"))?,
                )
            }
            None => None,
        },
    };

    let audio = if opts.include_audio {
        match find_audio_entry(
            archive,
            names,
            info.get("song")
                .or_else(|| info.get("music"))
                .map(String::as_str),
            &chart_name,
        )? {
            Some(name) => Some((name.clone(), read_entry(archive, &name, MAX_AUDIO_BYTES)?)),
            None => None,
        }
    } else {
        None
    };

    let chart_meta = extract_chart_meta_strings(&chart_json);
    let pic_hint = info
        .get("picture")
        .or_else(|| info.get("illustration"))
        .map(String::as_str)
        .or(chart_meta.illustration.as_deref());
    let illustration = match find_image_entry(
        archive,
        names,
        pic_hint,
        &chart_name,
        &chart_meta.line_textures,
    )? {
        Some(name) => Some((name.clone(), read_entry(archive, &name, MAX_IMAGE_BYTES)?)),
        None => None,
    };

    let mut line_textures = BTreeMap::new();
    for tex_name in &chart_meta.line_textures {
        if let Some(entry_name) = find_archive_entry(archive, tex_name, None)?
            && let Ok(bytes) = read_entry(archive, &entry_name, MAX_IMAGE_BYTES)
        {
            line_textures.insert(tex_name.clone(), bytes);
        }
    }

    let mut custom_hitsounds = BTreeMap::new();
    for hs_name in &chart_meta.hitsounds {
        if let Some(entry_name) = find_archive_entry(archive, hs_name, None)?
            && let Ok(bytes) = read_entry(archive, &entry_name, MAX_IMAGE_BYTES)
        {
            custom_hitsounds.insert(hs_name.clone(), bytes);
        }
    }

    let mut custom_fonts = BTreeMap::new();
    for font_name in &chart_meta.fonts {
        if let Some(entry_name) = find_archive_entry(archive, font_name, None)?
            && let Ok(bytes) = read_entry(archive, &entry_name, MAX_IMAGE_BYTES)
        {
            custom_fonts.insert(font_name.clone(), bytes);
        }
    }

    let mut custom_shaders = BTreeMap::new();
    for shader_name in extract_extra_shader_names(extra_json.as_deref()) {
        if let Some(entry_name) = find_archive_entry(archive, &shader_name, None)?
            && let Ok(bytes) = read_entry(archive, &entry_name, MAX_EXTRA_BYTES)
            && let Ok(src) = String::from_utf8(bytes)
        {
            custom_shaders.insert(shader_name, src);
        }
    }

    let mut video_sources = BTreeMap::new();
    for video_path in extract_extra_video_paths(extra_json.as_deref()) {
        video_sources.insert(video_path.clone(), VideoSource::ExternalRef(video_path));
    }

    Ok(RpeBundle {
        chart_json,
        extra_json,
        audio,
        illustration,
        line_textures,
        custom_hitsounds,
        custom_fonts,
        custom_shaders,
        video_sources,
        title_override: info.get("name").cloned(),
        level_override: info.get("level").cloned(),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_path(
    chart_path: &std::path::Path,
    extra_path: Option<&std::path::Path>,
    opts: &BundleLoadOptions,
) -> Result<RpeBundle, ModeError> {
    use std::fs;

    if !is_archive_path(chart_path) {
        if opts.chart_entry.is_some() {
            return Err(ModeError(
                "chart_entry can only be used with a .pez or .zip archive".to_string(),
            ));
        }
        let chart_json = fs::read_to_string(chart_path)
            .map_err(|e| format!("failed to read {}: {e}", chart_path.display()))?;
        let extra_json = extra_path
            .map(|path| {
                fs::read_to_string(path)
                    .map_err(|e| format!("failed to read {}: {e}", path.display()))
            })
            .transpose()?;

        let parent = chart_path.parent();
        let meta = extract_chart_meta_strings(&chart_json);
        let illustration = parent.and_then(|dir| {
            meta.illustration
                .as_deref()
                .filter(|s| !s.is_empty())
                .and_then(|name| {
                    let p = dir.join(name);
                    fs::read(&p).ok().map(|b| (name.to_string(), b))
                })
        });
        let mut line_textures = BTreeMap::new();
        let mut custom_hitsounds = BTreeMap::new();
        let mut custom_fonts = BTreeMap::new();
        let mut custom_shaders = BTreeMap::new();
        let mut video_sources = BTreeMap::new();
        if let Some(dir) = parent {
            for tex_name in &meta.line_textures {
                let p = dir.join(tex_name.trim_start_matches('/'));
                if let Ok(bytes) = fs::read(&p) {
                    line_textures.insert(tex_name.clone(), bytes);
                }
            }
            for hs_name in &meta.hitsounds {
                let p = dir.join(hs_name.trim_start_matches('/'));
                if let Ok(bytes) = fs::read(&p) {
                    custom_hitsounds.insert(hs_name.clone(), bytes);
                }
            }
            for font_name in &meta.fonts {
                let p = dir.join(font_name.trim_start_matches('/'));
                if let Ok(bytes) = fs::read(&p) {
                    custom_fonts.insert(font_name.clone(), bytes);
                }
            }
            for shader_name in extract_extra_shader_names(extra_json.as_deref()) {
                let p = dir.join(shader_name.trim_start_matches('/'));
                if let Ok(src) = fs::read_to_string(&p) {
                    custom_shaders.insert(shader_name, src);
                }
            }
            for video_name in extract_extra_video_paths(extra_json.as_deref()) {
                let p = dir.join(&video_name);
                if p.is_file() {
                    video_sources.insert(video_name, VideoSource::Path(p));
                }
            }
        }

        return Ok(RpeBundle {
            chart_json,
            extra_json,
            audio: None,
            illustration,
            line_textures,
            custom_hitsounds,
            custom_fonts,
            custom_shaders,
            video_sources,
            title_override: None,
            level_override: None,
        });
    }

    let archive = {
        let file = fs::File::open(chart_path)
            .map_err(|e| format!("failed to open {}: {e}", chart_path.display()))?;
        AssetArchive::from_zip_reader_excluding(
            std::io::BufReader::new(file),
            playless_assets::ArchiveLimits::default(),
            is_video_extension,
        )
        .map_err(|e| ModeError(e.0))?
    };
    let extra_override = extra_path
        .map(|path| {
            fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))
        })
        .transpose()?;
    let mut bundle = RpeBundle::from_archive(&archive, extra_override, opts)?;
    populate_zip_video_sources(
        || {
            fs::File::open(chart_path)
                .map(std::io::BufReader::new)
                .expect("archive already opened")
        },
        &mut bundle,
        None,
    );
    Ok(bundle)
}

#[cfg(not(target_arch = "wasm32"))]
fn populate_zip_video_sources<R, F>(
    open_reader: F,
    bundle: &mut RpeBundle,
    temp_root: Option<&std::path::Path>,
) where
    R: std::io::Read + std::io::Seek,
    F: Fn() -> R,
{
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let video_paths = extract_extra_video_paths(bundle.extra_json.as_deref());
    if video_paths.is_empty() {
        return;
    }
    let cache_dir = temp_root
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir)
        .join("playless-videos");
    if std::fs::create_dir_all(&cache_dir).is_err() {
        return;
    }
    for req_path in video_paths {
        let ext = req_path
            .rsplit('.')
            .next()
            .filter(|e| e.len() <= 8 && e.bytes().all(|b| b.is_ascii_alphanumeric()))
            .unwrap_or("mp4");
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let out_path = cache_dir.join(format!("vid_{pid}_{nanos}_{seq}.{ext}"));
        let Ok(file) = std::fs::File::create(&out_path) else {
            continue;
        };
        let mut writer = std::io::BufWriter::new(file);
        let matched = AssetArchive::stream_zip_entry_to(
            open_reader(),
            &req_path,
            MAX_VIDEO_BYTES,
            &mut writer,
            |_| {},
        );
        drop(writer);
        if matches!(matched, Ok(true)) {
            bundle.video_sources.insert(
                req_path,
                VideoSource::TempFile(std::sync::Arc::new(TempVideoFile { path: out_path })),
            );
        } else {
            let _ = std::fs::remove_file(&out_path);
        }
    }
}

struct ExtractedChartMeta {
    illustration: Option<String>,
    line_textures: Vec<String>,
    hitsounds: Vec<String>,
    fonts: Vec<String>,
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    let trimmed = item.trim();
    if !trimmed.is_empty() && !list.iter().any(|existing| existing == trimmed) {
        list.push(trimmed.to_string());
    }
}

fn extract_chart_meta_strings(chart_json: &str) -> ExtractedChartMeta {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(chart_json) else {
        return ExtractedChartMeta {
            illustration: None,
            line_textures: Vec::new(),
            hitsounds: Vec::new(),
            fonts: Vec::new(),
        };
    };
    let illustration = val
        .get("META")
        .and_then(|m| m.get("background"))
        .or_else(|| val.get("META").and_then(|m| m.get("illustration")))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let mut line_textures = Vec::new();
    let mut hitsounds = Vec::new();
    let mut fonts = Vec::new();
    if let Some(lines) = val
        .get("judgeLineList")
        .and_then(serde_json::Value::as_array)
    {
        for line in lines {
            if let Some(tex) = line.get("Texture").and_then(serde_json::Value::as_str) {
                let t = tex.trim();
                if !t.eq_ignore_ascii_case("line.png") {
                    push_unique(&mut line_textures, t);
                }
            }
            if let Some(notes) = line.get("notes").and_then(serde_json::Value::as_array) {
                for note in notes {
                    if let Some(hs) = note.get("hitsound").and_then(serde_json::Value::as_str) {
                        push_unique(&mut hitsounds, hs);
                    }
                }
            }
            if let Some(events) = line
                .get("extended")
                .and_then(|e| e.get("textEvents"))
                .and_then(serde_json::Value::as_array)
            {
                for ev in events {
                    if let Some(font) = ev.get("font").and_then(serde_json::Value::as_str) {
                        push_unique(&mut fonts, font);
                    }
                }
            }
        }
    }
    ExtractedChartMeta {
        illustration,
        line_textures,
        hitsounds,
        fonts,
    }
}

fn extract_extra_shader_names(extra_json: Option<&str>) -> Vec<String> {
    let Some(raw) = extra_json else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let mut shaders = Vec::new();
    if let Some(effects) = val.get("effects").and_then(serde_json::Value::as_array) {
        for effect in effects {
            if let Some(shader) = effect.get("shader").and_then(serde_json::Value::as_str) {
                push_unique(&mut shaders, shader);
            }
        }
    }
    shaders
}

/// Extracts sanitized unique video relative paths declared in `extra.json` `videos[].path`.
pub fn extract_extra_video_paths(extra_json: Option<&str>) -> Vec<String> {
    let Some(raw) = extra_json else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    if let Some(videos) = val.get("videos").and_then(serde_json::Value::as_array) {
        for video in videos {
            if let Some(path) = video.get("path").and_then(serde_json::Value::as_str)
                && let Some(clean) = normalize_video_rel_path(path)
            {
                push_unique(&mut paths, &clean);
            }
        }
    }
    paths
}

fn find_image_entry(
    archive: &AssetArchive,
    names: &[String],
    pic_hint: Option<&str>,
    chart_name: &str,
    line_textures: &[String],
) -> Result<Option<String>, String> {
    const IMG_EXTENSIONS: [&str; 4] = [".png", ".jpg", ".jpeg", ".webp"];
    if let Some(hint) = pic_hint
        && let Some(name) = find_archive_entry(archive, hint, None)?
    {
        return Ok(Some(name));
    }

    let chart_stem = chart_name
        .rsplit_once('/')
        .map(|(_, name)| name)
        .unwrap_or(chart_name)
        .rsplit_once('.')
        .map(|(stem, _)| stem)
        .unwrap_or(chart_name);
    let is_line_tex = |name: &str| {
        let base = name.rsplit('/').next().unwrap_or(name);
        base.eq_ignore_ascii_case("line.png")
            || line_textures.iter().any(|lt| {
                lt.rsplit('/')
                    .next()
                    .unwrap_or(lt)
                    .eq_ignore_ascii_case(base)
            })
    };

    let same_stem: Vec<String> = names
        .iter()
        .filter(|name| {
            if is_line_tex(name) {
                return false;
            }
            let basename = name.rsplit('/').next().unwrap_or(name);
            let stem = basename
                .rsplit_once('.')
                .map(|(stem, _)| stem)
                .unwrap_or(basename);
            stem.eq_ignore_ascii_case(chart_stem)
                && IMG_EXTENSIONS
                    .iter()
                    .any(|ext| basename.to_ascii_lowercase().ends_with(ext))
        })
        .cloned()
        .collect();
    if same_stem.len() == 1 {
        return Ok(same_stem.into_iter().next());
    }

    let candidates: Vec<String> = names
        .iter()
        .filter(|name| {
            !is_line_tex(name)
                && IMG_EXTENSIONS
                    .iter()
                    .any(|ext| name.to_ascii_lowercase().ends_with(ext))
        })
        .cloned()
        .collect();
    if candidates.len() == 1 {
        Ok(candidates.into_iter().next())
    } else {
        Ok(None)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn is_archive_path(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("pez") || extension.eq_ignore_ascii_case("zip")
        })
}

fn find_rpe_chart(archive: &AssetArchive, names: &[String]) -> Result<String, String> {
    let mut candidates = Vec::new();
    for name in names.iter().filter(|name| {
        name.rsplit('.')
            .next()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    }) {
        let bytes = match read_entry(archive, name, MAX_CHART_BYTES) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        if String::from_utf8(bytes)
            .ok()
            .is_some_and(|text| is_rpe_chart(&text))
        {
            candidates.push(name.clone());
        }
    }
    match candidates.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err("archive contains no RPE JSON chart".to_string()),
        _ => Err(format!(
            "archive contains multiple RPE charts. Pass --chart-entry with one of: {}",
            candidates.join(", ")
        )),
    }
}

fn is_rpe_chart(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .is_some_and(|value| {
            value.get("META").is_some()
                && value
                    .get("judgeLineList")
                    .and_then(serde_json::Value::as_array)
                    .is_some()
        })
}

fn find_extra_entry(archive: &AssetArchive, chart_name: &str) -> Result<Option<String>, String> {
    let folder = chart_name.rsplit_once('/').map(|(folder, _)| folder);
    if let Some(folder) = folder
        && let Some(name) = find_archive_entry(archive, &format!("{folder}/extra.json"), None)?
    {
        return Ok(Some(name));
    }
    find_archive_entry(archive, "extra.json", None)
}

fn find_audio_entry(
    archive: &AssetArchive,
    names: &[String],
    song_name: Option<&str>,
    chart_name: &str,
) -> Result<Option<String>, String> {
    const AUDIO_EXTENSIONS: [&str; 7] = [".ogg", ".opus", ".wav", ".mp3", ".flac", ".m4a", ".aac"];
    if let Some(song_name) = song_name
        && let Some(name) = find_archive_entry(archive, song_name, None)?
    {
        return Ok(Some(name));
    }

    let chart_stem = chart_name
        .rsplit_once('/')
        .map(|(_, name)| name)
        .unwrap_or(chart_name)
        .rsplit_once('.')
        .map(|(stem, _)| stem)
        .unwrap_or(chart_name);
    let same_stem = names
        .iter()
        .filter(|name| {
            let basename = name.rsplit('/').next().unwrap_or(name);
            let stem = basename
                .rsplit_once('.')
                .map(|(stem, _)| stem)
                .unwrap_or(basename);
            stem.eq_ignore_ascii_case(chart_stem)
                && AUDIO_EXTENSIONS
                    .iter()
                    .any(|extension| basename.to_ascii_lowercase().ends_with(extension))
        })
        .cloned()
        .collect::<Vec<_>>();
    if same_stem.len() == 1 {
        return Ok(same_stem.into_iter().next());
    }

    let audio_files = names
        .iter()
        .filter(|name| {
            AUDIO_EXTENSIONS
                .iter()
                .any(|extension| name.to_ascii_lowercase().ends_with(extension))
        })
        .cloned()
        .collect::<Vec<_>>();
    if audio_files.len() == 1 {
        Ok(audio_files.into_iter().next())
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    fn fixture_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, contents) in entries {
            writer.start_file(name, options).unwrap();
            writer.write_all(contents).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn reads_chart_extra_and_audio_from_pez_using_info_txt() {
        let chart = br#"{"META":{"name":"bundle"},"judgeLineList":[]}"#;
        let bytes = fixture_zip(&[
            (
                "info.txt",
                b"#\nName: Bundle\nSong: audio/song.ogg\nPicture: cover.png\nChart: charts/hard.json\n",
            ),
            ("charts/hard.json", chart),
            ("charts/extra.json", b"{}"),
            ("audio/song.ogg", b"fake audio"),
            ("cover.png", b"fake png"),
        ]);
        let input = RpeBundle::from_zip_bytes(
            &bytes,
            &BundleLoadOptions {
                include_audio: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(input.chart_json, String::from_utf8(chart.to_vec()).unwrap());
        assert_eq!(input.extra_json.as_deref(), Some("{}"));
        assert_eq!(input.audio.as_ref().unwrap().0, "audio/song.ogg");
        assert_eq!(input.audio.unwrap().1, b"fake audio");
        assert_eq!(input.illustration.as_ref().unwrap().0, "cover.png");
        assert_eq!(input.illustration.unwrap().1, b"fake png");
        assert_eq!(input.title_override.as_deref(), Some("Bundle"));
    }

    #[test]
    fn reads_chart_audio_and_illustration_from_phira_info_yml() {
        let chart = br#"{"META":{"name":"phira"},"judgeLineList":[]}"#;
        let bytes = fixture_zip(&[
            (
                "info.yml",
                b"name: Phira Bundle\nlevel: IN Lv.14\nchart: charts/hard.json\nmusic: audio/song.ogg\nillustration: cover.png\n",
            ),
            ("charts/hard.json", chart),
            ("audio/song.ogg", b"fake audio"),
            ("cover.png", b"fake png"),
        ]);
        let input = RpeBundle::from_zip_bytes(
            &bytes,
            &BundleLoadOptions {
                include_audio: true,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(input.chart_json, String::from_utf8(chart.to_vec()).unwrap());
        assert_eq!(input.audio.as_ref().unwrap().0, "audio/song.ogg");
        assert_eq!(input.audio.unwrap().1, b"fake audio");
        assert_eq!(input.illustration.as_ref().unwrap().0, "cover.png");
        assert_eq!(input.illustration.unwrap().1, b"fake png");
        assert_eq!(input.title_override.as_deref(), Some("Phira Bundle"));
        assert_eq!(input.level_override.as_deref(), Some("IN Lv.14"));
    }

    #[test]
    fn chart_entry_selects_from_multi_chart_archives() {
        let first = br#"{"META":{"name":"one"},"judgeLineList":[]}"#;
        let second = br#"{"META":{"name":"two"},"judgeLineList":[]}"#;
        let bytes = fixture_zip(&[("one.json", first), ("two.json", second)]);
        let input = RpeBundle::from_zip_bytes(
            &bytes,
            &BundleLoadOptions {
                chart_entry: Some("two.json".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            input.chart_json,
            String::from_utf8(second.to_vec()).unwrap()
        );
    }

    #[test]
    fn extracts_custom_assets_in_deterministic_maps() {
        let chart = br#"{"META":{"background":"bg.png"},"judgeLineList":[{"Texture":"line_custom.png","notes":[{"hitsound":"hit.ogg"}],"extended":{"textEvents":[{"font":"font.ttf"}]}}]}"#;
        let extra = br#"{"effects":[{"shader":"fx.glsl"}]}"#;
        let bytes = fixture_zip(&[
            ("chart.json", chart),
            ("extra.json", extra),
            ("bg.png", b"bg"),
            ("line_custom.png", b"line"),
            ("hit.ogg", b"hit"),
            ("font.ttf", b"font"),
            ("fx.glsl", b"void main() {}"),
        ]);
        let input = RpeBundle::from_zip_bytes(&bytes, &BundleLoadOptions::default()).unwrap();
        assert_eq!(input.illustration.as_ref().unwrap().1, b"bg");
        assert_eq!(input.line_textures.get("line_custom.png").unwrap(), b"line");
        assert_eq!(input.custom_hitsounds.get("hit.ogg").unwrap(), b"hit");
        assert_eq!(input.custom_fonts.get("font.ttf").unwrap(), b"font");
        assert_eq!(
            input.custom_shaders.get("fx.glsl").unwrap(),
            "void main() {}"
        );
    }
}
