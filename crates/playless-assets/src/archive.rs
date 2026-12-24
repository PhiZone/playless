use std::collections::HashMap;
use std::io::{Cursor, Read};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use zip::ZipArchive;

use crate::error::AssetError;

const MAX_ARCHIVE_ENTRY_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ARCHIVE_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

/// Common video container extensions skipped during in-memory archive loading so
/// large media files can be streamed directly from disk or browser Blob URLs.
pub fn is_video_extension(path: &str) -> bool {
    const VIDEO_EXTS: [&str; 9] = [
        ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".ogv", ".flv", ".wmv",
    ];
    let lower = path.to_ascii_lowercase();
    VIDEO_EXTS.iter().any(|ext| lower.ends_with(ext))
}

/// Optional overrides for archive size limits. `None` keeps the default limits.
#[derive(Copy, Clone, Debug, Default)]
pub struct ArchiveLimits {
    pub max_entry_bytes: Option<u64>,
    pub max_total_bytes: Option<u64>,
}

/// In-memory virtual filesystem loaded from a `.zip` archive or local directory.
///
/// Paths are normalized with `/` separators. If all non-directory entries inside a
/// `.zip` archive share a single top-level directory, that wrapper directory is
/// stripped automatically.
#[derive(Clone, Debug, Default)]
pub struct AssetArchive {
    entries: HashMap<String, Vec<u8>>,
    ordered_paths: Vec<String>,
}

impl AssetArchive {
    pub fn from_zip_bytes(bytes: &[u8]) -> Result<Self, AssetError> {
        Self::from_zip_bytes_with_limits(bytes, ArchiveLimits::default())
    }

    pub fn from_zip_bytes_with_limits(
        bytes: &[u8],
        limits: ArchiveLimits,
    ) -> Result<Self, AssetError> {
        Self::from_zip_reader_excluding(Cursor::new(bytes), limits, |_| false)
    }

    pub fn from_zip_bytes_excluding<F: Fn(&str) -> bool>(
        bytes: &[u8],
        limits: ArchiveLimits,
        exclude: F,
    ) -> Result<Self, AssetError> {
        Self::from_zip_reader_excluding(Cursor::new(bytes), limits, exclude)
    }

    pub fn from_zip_reader_excluding<R: Read + std::io::Seek, F: Fn(&str) -> bool>(
        reader: R,
        limits: ArchiveLimits,
        exclude: F,
    ) -> Result<Self, AssetError> {
        let max_entry_bytes = limits.max_entry_bytes.unwrap_or(MAX_ARCHIVE_ENTRY_BYTES);
        let max_total_bytes = limits.max_total_bytes.unwrap_or(MAX_ARCHIVE_TOTAL_BYTES);
        let mut archive =
            ZipArchive::new(reader).map_err(|e| AssetError(format!("invalid ZIP archive: {e}")))?;

        let mut all_paths: Vec<(String, ())> = Vec::with_capacity(archive.len());
        let mut raw_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(archive.len());
        let mut total_bytes: u64 = 0;

        for idx in 0..archive.len() {
            let mut file = archive
                .by_index(idx)
                .map_err(|e| AssetError(format!("failed to read ZIP entry {idx}: {e}")))?;
            if file.is_dir() {
                continue;
            }
            let raw_name = file
                .name()
                .map_err(|e| AssetError(format!("invalid ZIP entry name at {idx}: {e}")))?
                .into_owned();
            let norm = normalize_rel_path(&raw_name);
            if norm.is_empty() {
                continue;
            }
            all_paths.push((norm.clone(), ()));
            if exclude(&norm) {
                continue;
            }
            let size = file.size();
            if size > max_entry_bytes {
                return Err(AssetError(format!(
                    "ZIP entry `{raw_name}` exceeds max size ({size} bytes)",
                )));
            }
            total_bytes = total_bytes.saturating_add(size);
            if total_bytes > max_total_bytes {
                return Err(AssetError(
                    "ZIP archive total uncompressed size exceeds limit".to_string(),
                ));
            }

            let mut buf = Vec::with_capacity(size as usize);
            file.read_to_end(&mut buf)
                .map_err(|e| AssetError(format!("failed to decompress `{norm}`: {e}")))?;
            raw_entries.push((norm, buf));
        }

        let strip_prefix = detect_common_root(&all_paths);
        Ok(Self::from_raw_entries_with_prefix(raw_entries, strip_prefix))
    }

    /// Streams a single ZIP entry matching `requested` (exact -> case-insensitive path ->
    /// case-insensitive basename, respecting the archive's common root prefix) to `writer`
    /// without buffering the entire file in memory.
    pub fn stream_zip_entry_to<R, W, F>(
        reader: R,
        requested: &str,
        max_bytes: u64,
        mut writer: W,
        mut on_matched: F,
    ) -> Result<bool, AssetError>
    where
        R: Read + std::io::Seek,
        W: std::io::Write,
        F: FnMut(&str),
    {
        let req = normalize_rel_path(requested.trim());
        let req = req.trim_start_matches("./");
        if req.is_empty() {
            return Ok(false);
        }
        let mut archive =
            ZipArchive::new(reader).map_err(|e| AssetError(format!("invalid ZIP archive: {e}")))?;

        let mut all_paths: Vec<(String, usize)> = Vec::with_capacity(archive.len());
        for idx in 0..archive.len() {
            let file = archive
                .by_index(idx)
                .map_err(|e| AssetError(format!("failed to read ZIP entry {idx}: {e}")))?;
            if file.is_dir() {
                continue;
            }
            let norm = normalize_rel_path(&file.name().map_err(|e| {
                AssetError(format!("invalid ZIP entry name at {idx}: {e}"))
            })?);
            if !norm.is_empty() {
                all_paths.push((norm, idx));
            }
        }
        let strip_prefix = detect_common_root(&all_paths);
        let stripped: Vec<(String, usize)> = all_paths
            .into_iter()
            .filter_map(|(p, idx)| {
                let final_p = strip_prefix
                    .as_deref()
                    .and_then(|pfx| p.strip_prefix(pfx))
                    .unwrap_or(&p)
                    .to_string();
                (!final_p.is_empty()).then_some((final_p, idx))
            })
            .collect();

        let req_lower = req.to_lowercase();
        let req_base = req_lower.rsplit('/').next().unwrap_or(&req_lower);
        let matched = stripped
            .iter()
            .find(|(p, _)| p == req)
            .or_else(|| stripped.iter().find(|(p, _)| p.to_lowercase() == req_lower))
            .or_else(|| {
                let hits: Vec<_> = stripped
                    .iter()
                    .filter(|(p, _)| p.to_lowercase().rsplit('/').next() == Some(req_base))
                    .collect();
                (hits.len() == 1).then_some(hits[0])
            });
        let Some((matched_path, idx)) = matched else {
            return Ok(false);
        };
        let mut file = archive
            .by_index(*idx)
            .map_err(|e| AssetError(format!("failed to open ZIP entry `{matched_path}`: {e}")))?;
        let declared = file.size();
        if declared > max_bytes {
            return Err(AssetError(format!(
                "ZIP entry `{matched_path}` exceeds max size ({declared} bytes, limit {max_bytes})"
            )));
        }
        let mut limited = (&mut file).take(max_bytes.saturating_add(1));
        let copied = std::io::copy(&mut limited, &mut writer)
            .map_err(|e| AssetError(format!("failed to stream `{matched_path}`: {e}")))?;
        if copied > max_bytes {
            return Err(AssetError(format!(
                "ZIP entry `{matched_path}` exceeded max size limit ({max_bytes} bytes)"
            )));
        }
        on_matched(matched_path);
        Ok(true)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_directory(dir: &Path) -> Result<Self, AssetError> {
        if !dir.is_dir() {
            return Err(AssetError(format!("not a directory: {}", dir.display())));
        }
        let mut raw_entries = Vec::new();
        collect_dir_recursive(dir, dir, &mut raw_entries)?;
        Ok(Self::from_raw_entries(raw_entries))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(path: &Path) -> Result<Self, AssetError> {
        if path.is_dir() {
            Self::from_directory(path)
        } else {
            let bytes = std::fs::read(path)
                .map_err(|e| AssetError(format!("failed to read {}: {e}", path.display())))?;
            Self::from_zip_bytes(&bytes)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_raw_entries(raw: Vec<(String, Vec<u8>)>) -> Self {
        let strip_prefix = detect_common_root(&raw);
        Self::from_raw_entries_with_prefix(raw, strip_prefix)
    }

    fn from_raw_entries_with_prefix(
        raw: Vec<(String, Vec<u8>)>,
        strip_prefix: Option<String>,
    ) -> Self {
        let mut entries = HashMap::with_capacity(raw.len());
        let mut ordered_paths = Vec::with_capacity(raw.len());

        for (path, data) in raw {
            let final_path = if let Some(prefix) = &strip_prefix {
                path.strip_prefix(prefix).unwrap_or(&path).to_string()
            } else {
                path
            };
            if final_path.is_empty() {
                continue;
            }
            if !entries.contains_key(&final_path) {
                ordered_paths.push(final_path.clone());
            }
            entries.insert(final_path, data);
        }
        ordered_paths.sort();

        Self {
            entries,
            ordered_paths,
        }
    }

    #[inline]
    pub fn list_paths(&self) -> &[String] {
        &self.ordered_paths
    }

    /// Reads an entry by path: exact match -> case-insensitive path -> case-insensitive basename.
    pub fn read_bytes(&self, path: &str) -> Option<&[u8]> {
        let norm = normalize_rel_path(path);
        if norm.is_empty() {
            return None;
        }
        if let Some(b) = self.entries.get(&norm) {
            return Some(b.as_slice());
        }
        for key in &self.ordered_paths {
            if key.eq_ignore_ascii_case(&norm) {
                return self.entries.get(key).map(Vec::as_slice);
            }
        }
        let target_base = norm.rsplit('/').next().unwrap_or(&norm);
        for key in &self.ordered_paths {
            let base = key.rsplit('/').next().unwrap_or(key);
            if base.eq_ignore_ascii_case(target_base) {
                return self.entries.get(key).map(Vec::as_slice);
            }
        }
        None
    }

    /// Resolves a path to a canonical archive entry, returning an error when multiple
    /// entries match a basename request ambiguously.
    pub fn find_entry(
        &self,
        requested: &str,
        required_extension: Option<&str>,
    ) -> Result<Option<String>, AssetError> {
        let requested = normalize_rel_path(requested.trim());
        let requested = requested.trim_start_matches("./");
        if requested.is_empty() {
            return Ok(None);
        }
        let requested_lower = requested.to_lowercase();
        let basename = requested_lower
            .rsplit('/')
            .next()
            .unwrap_or(&requested_lower);
        let required_ext = required_extension.map(|ext| ext.to_ascii_lowercase());
        let matches_ext = |name: &str| {
            required_ext
                .as_deref()
                .is_none_or(|ext| name.to_ascii_lowercase().ends_with(ext))
        };
        // Match read_bytes: an explicit case-sensitive path wins over fallbacks.
        if matches_ext(requested) && self.entries.contains_key(requested) {
            return Ok(Some(requested.to_owned()));
        }
        let mut exact = Vec::new();
        let mut by_basename = Vec::new();
        for path in &self.ordered_paths {
            let normalized = normalize_rel_path(path);
            if !matches_ext(&normalized) {
                continue;
            }
            let lower = normalized.to_lowercase();
            if lower == requested_lower {
                exact.push(path.clone());
            } else if lower.rsplit('/').next() == Some(basename) {
                by_basename.push(path.clone());
            }
        }
        let matches = if exact.is_empty() { by_basename } else { exact };
        match matches.as_slice() {
            [] => Ok(None),
            [only] => Ok(Some(only.clone())),
            _ => Err(AssetError(format!(
                "archive entry `{requested}` is ambiguous. Matching entries: {}",
                matches.join(", ")
            ))),
        }
    }

    /// Reads an entry alongside its matched canonical path in the archive.
    pub fn read_bytes_with_path(&self, path: &str) -> Option<(&str, &[u8])> {
        let norm = normalize_rel_path(path);
        if norm.is_empty() {
            return None;
        }
        if let Some((k, v)) = self.entries.get_key_value(&norm) {
            return Some((k.as_str(), v.as_slice()));
        }
        for key in &self.ordered_paths {
            if key.eq_ignore_ascii_case(&norm) {
                return self
                    .entries
                    .get_key_value(key)
                    .map(|(k, v)| (k.as_str(), v.as_slice()));
            }
        }
        let target_base = norm.rsplit('/').next().unwrap_or(&norm);
        for key in &self.ordered_paths {
            let base = key.rsplit('/').next().unwrap_or(key);
            if base.eq_ignore_ascii_case(target_base) {
                return self
                    .entries
                    .get_key_value(key)
                    .map(|(k, v)| (k.as_str(), v.as_slice()));
            }
        }
        None
    }

    pub fn read_string(&self, path: &str) -> Option<Result<String, AssetError>> {
        self.read_bytes(path).map(|bytes| {
            let text = String::from_utf8(bytes.to_vec())
                .map_err(|e| AssetError(format!("UTF-8 decode error for `{path}`: {e}")))?;
            Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_string())
        })
    }

    pub fn find_by_ext(&self, ext: &str) -> Vec<&str> {
        let suffix = if ext.starts_with('.') {
            ext.to_ascii_lowercase()
        } else {
            format!(".{}", ext.to_ascii_lowercase())
        };
        self.ordered_paths
            .iter()
            .filter(|p| p.to_ascii_lowercase().ends_with(&suffix))
            .map(String::as_str)
            .collect()
    }
}

fn normalize_rel_path(raw: &str) -> String {
    let mut s = raw.replace('\\', "/");
    while s.starts_with("./") {
        s = s[2..].to_string();
    }
    s.trim_start_matches('/').to_string()
}

fn detect_common_root<T>(raw: &[(String, T)]) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let first_seg = raw[0].0.split('/').next()?;
    if first_seg.is_empty() || !raw[0].0.contains('/') {
        return None;
    }
    let prefix = format!("{first_seg}/");
    if raw.iter().all(|(p, _)| p.starts_with(&prefix)) {
        Some(prefix)
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_dir_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, Vec<u8>)>,
) -> Result<(), AssetError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| AssetError(format!("failed to list {}: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| AssetError(format!("dir entry error: {e}")))?;
        let path = entry.path();
        if path.is_dir() {
            collect_dir_recursive(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| AssetError(format!("strip_prefix failed: {e}")))?;
            let norm = normalize_rel_path(&rel.to_string_lossy());
            let bytes = std::fs::read(&path)
                .map_err(|e| AssetError(format!("failed to read {}: {e}", path.display())))?;
            out.push((norm, bytes));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use zip::write::SimpleFileOptions;

    use super::*;

    #[test]
    fn explicit_archive_path_disambiguates_case_variants() {
        let archive = AssetArchive::from_raw_entries(vec![
            ("music/Beat.ogg".into(), vec![1]),
            ("music/beat.ogg".into(), vec![2]),
            ("chart.json".into(), vec![]),
        ]);
        let entry = archive.find_entry("music/Beat.ogg", Some(".ogg")).unwrap();
        assert_eq!(entry.as_deref(), Some("music/Beat.ogg"));
        assert!(archive.find_entry("music/BEAT.ogg", None).is_err());
        assert!(archive.find_entry("Beat.ogg", None).is_err());
        assert!(
            archive
                .find_entry("music/Beat.ogg", Some(".wav"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn zip_archive_strips_single_root_and_resolves_case_insensitively() {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default();
            zw.start_file("MyPack/info.yml", opts).unwrap();
            zw.write_all(b"name: test").unwrap();
            zw.start_file("MyPack/Sub/Click.PNG", opts).unwrap();
            zw.write_all(b"pngbytes").unwrap();
            zw.finish().unwrap();
        }

        let archive = AssetArchive::from_zip_bytes(&buf.into_inner()).expect("load zip");
        assert_eq!(archive.list_paths(), &["Sub/Click.PNG", "info.yml"]);
        assert_eq!(
            archive.read_string("INFO.YML").unwrap().unwrap(),
            "name: test"
        );
        assert_eq!(archive.read_bytes("click.png").unwrap(), b"pngbytes");
    }
}
