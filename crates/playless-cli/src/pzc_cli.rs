use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use image::RgbaImage;
use playless_assets::{ShaderBudget, TextureData, validate_shader_wgsl};
use playless_audio::anchor::ClockAnchorSlot;
use playless_audio::mixer::{AudioCommand, AudioMixer, HitsoundBank};
use playless_audio::{
    NativeAudioEngine, PcmBuffer, decode_bytes, default_output_sample_rate,
    generate_click_hitsound, generate_metronome_track,
};
use playless_core::{
    AudioPllClock, CalibrationConfig, HostTime, ManualClock, MusicTime, RealDuration,
};
use playless_draw::{
    FontId as DrawFontId, FramePacket, ShaderId as DrawShaderId, TextureId as DrawTextureId,
};
use playless_gameplay::ReplayFile;
use playless_input::{
    InputDeviceId, KeyCode as InputKeyCode, PointerId, PointerPhase, RawInputEvent, RawInputKind,
};
use playless_mode_api::{EvalContext, GameMode, StepContext, ViewportMetrics};
use playless_mode_phigros::pzc::bundle::analyze_chart_capabilities_and_budgets;
use playless_mode_phigros::pzc::{
    AssetKind, BundleLimits, CompiledProject, DetectedFormat, NoteType, PZC_FORMAT_VERSION,
    PhizoneBundle,
};
use playless_mode_phigros::{
    CUSTOM_HITSOUND_BASE, ChartFlip, PhigrosConfig, PhigrosMode, PhigrosResourcePack,
    PhigrosTextureSlots, PzcAssetSink, apply_pzc_bundle_assets,
};
use playless_package::{
    PzpBuilder, PzpChartEntry, PzpPackage, PzpSongMeta, compute_chart_content_hash,
    inspect_image_header,
};
use playless_platform_headless::HeadlessRenderer;
use playless_render::RenderScene;
use playless_runtime::{HitsoundMode, Session, SessionAction, SessionPhase};
use playless_video::{VideoFrameData, VideoFrameSource};
use playless_video::backend_ffmpeg_cli::FfmpegCliDecoder;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::{
    FfmpegExporter, HeadlessAssetSink, WindowGpu, apply_pack_to_sink, host_now_since, load_respack,
    next_arg,
};

impl PzcAssetSink for HeadlessAssetSink<'_> {
    fn register_texture(&mut self, id: DrawTextureId, data: &TextureData) {
        self.0
            .register_texture(playless_render::TextureId(id.0), data);
    }

    fn register_truetype_font(
        &mut self,
        id: DrawFontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String> {
        self.0
            .register_truetype_font(playless_render::FontId(id.0), font_files)
    }

    fn register_shader(&mut self, id: DrawShaderId, fragment_wgsl: &str) -> Result<(), String> {
        self.0
            .register_shader(playless_render::ShaderId(id.0), fragment_wgsl)
            .map(|_| ())
    }
}

impl PzcAssetSink for WindowGpu {
    fn register_texture(&mut self, id: DrawTextureId, data: &TextureData) {
        self.frame_renderer.register_texture(
            &self.device,
            &self.queue,
            playless_render::TextureId(id.0),
            data,
        );
    }

    fn register_truetype_font(
        &mut self,
        id: DrawFontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String> {
        self.frame_renderer.register_truetype_font(
            &self.device,
            &self.queue,
            playless_render::FontId(id.0),
            font_files,
        )
    }

    fn register_shader(&mut self, id: DrawShaderId, fragment_wgsl: &str) -> Result<(), String> {
        self.frame_renderer
            .register_shader(&self.device, playless_render::ShaderId(id.0), fragment_wgsl)
            .map(|_| ())
    }
}

struct TempVideoFile {
    path: PathBuf,
}

impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct PzcVideoEntry {
    tid: DrawTextureId,
    decoder: FfmpegCliDecoder,
    last_pts: Option<f64>,
    _temp: TempVideoFile,
}

/// Manages FFmpeg-backed video decoders for `pzc/1` `Video` nodes during offline rendering/export.
struct PzcVideoHost {
    entries: HashMap<String, PzcVideoEntry>,
    durations: HashMap<String, f64>,
}

impl PzcVideoHost {
    fn open_from_bundle(
        bundle: &PhizoneBundle,
        video_assets: &[(String, String)],
        mode: &mut PhigrosMode,
        export_fps: Option<f64>,
    ) -> Self {
        let mut entries = HashMap::new();
        let mut durations = HashMap::new();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();

        for (idx, (asset_id, rel_path)) in video_assets.iter().enumerate() {
            let Some(bytes) = bundle.files.get(rel_path) else {
                eprintln!("Warning: video `{asset_id}` (`{rel_path}`) missing from bundle files");
                continue;
            };
            let ext = Path::new(rel_path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("mp4");
            let temp_path = std::env::temp_dir()
                .join(format!("playless_pzc_vid_{pid}_{nonce}_{idx}.{ext}"));
            if let Err(e) = fs::write(&temp_path, bytes) {
                eprintln!("Warning: failed staging temp video `{rel_path}`: {e}");
                continue;
            }
            match FfmpegCliDecoder::open_for_export(&temp_path, export_fps) {
                Ok(decoder) => {
                    let meta = decoder.metadata();
                    let tid = DrawTextureId(PhigrosTextureSlots::VIDEO_BASE + idx as u32);
                    mode.asset_bindings_mut()
                        .videos
                        .insert(asset_id.clone(), (tid, [meta.width, meta.height]));
                    if let Some(dur) = meta.duration_sec {
                        durations.insert(asset_id.clone(), dur);
                    }
                    entries.insert(
                        asset_id.clone(),
                        PzcVideoEntry {
                            tid,
                            decoder,
                            last_pts: None,
                            _temp: TempVideoFile { path: temp_path },
                        },
                    );
                }
                Err(e) => {
                    let _ = fs::remove_file(&temp_path);
                    eprintln!("Warning: video `{asset_id}` (`{rel_path}`) skipped: {e}");
                }
            }
        }
        Self { entries, durations }
    }

    fn update_for_frame(
        &mut self,
        mode: &PhigrosMode,
        renderer: &mut HeadlessRenderer,
        music_time_ns: i64,
    ) {
        if self.entries.is_empty() {
            return;
        }
        let active = mode.active_video_timestamps(music_time_ns, &self.durations);
        for (asset_id, media_sec) in active {
            let Some(entry) = self.entries.get_mut(&asset_id) else {
                continue;
            };
            if let Ok(Some(frame)) = entry.decoder.wait_frame_at(media_sec) {
                let is_new = entry
                    .last_pts
                    .is_none_or(|prev| (prev - frame.pts_sec).abs() > 1e-6);
                if !is_new {
                    continue;
                }
                entry.last_pts = Some(frame.pts_sec);
                let color = playless_render::VideoColorParams {
                    matrix: frame.color_space.matrix.to_u32(),
                    range: frame.color_space.range.to_u32(),
                };
                match &frame.data {
                    VideoFrameData::I420 {
                        y,
                        u,
                        v,
                        y_stride,
                        u_stride,
                        v_stride,
                    } => {
                        renderer.update_video_i420(
                            playless_render::TextureId(entry.tid.0),
                            frame.width,
                            frame.height,
                            color,
                            y,
                            *y_stride as u32,
                            u,
                            *u_stride as u32,
                            v,
                            *v_stride as u32,
                        );
                    }
                    VideoFrameData::Nv12 {
                        y,
                        uv,
                        y_stride,
                        uv_stride,
                    } => {
                        renderer.update_video_nv12(
                            playless_render::TextureId(entry.tid.0),
                            frame.width,
                            frame.height,
                            color,
                            y,
                            *y_stride as u32,
                            uv,
                            *uv_stride as u32,
                        );
                    }
                    VideoFrameData::Rgba { rgba, stride } => {
                        let row_bytes = (frame.width as usize) * 4;
                        let packed = if *stride == row_bytes {
                            rgba.clone()
                        } else {
                            let mut buf = Vec::with_capacity(row_bytes * frame.height as usize);
                            for row in 0..frame.height as usize {
                                let start = row * *stride;
                                buf.extend_from_slice(&rgba[start..start + row_bytes]);
                            }
                            buf
                        };
                        let tex = TextureData {
                            width: frame.width,
                            height: frame.height,
                            rgba: packed,
                        };
                        renderer.register_texture(playless_render::TextureId(entry.tid.0), &tex);
                    }
                }
            }
        }
    }
}

fn load_pzc_bundle(
    path: &Path,
    chart_id: Option<&str>,
    require_assets: bool,
) -> Result<PhizoneBundle, String> {
    playless_mode_phigros::pzc::load_bundle_from_path(
        path,
        chart_id,
        BundleLimits::default(),
        require_assets,
    )
    .map_err(|d| format!("failed to load PhiZone chart `{}`: {d}", path.display()))
}

fn decode_pzc_music(
    bundle: &PhizoneBundle,
    mode: &PhigrosMode,
    sr: u32,
) -> Result<(PcmBuffer, f64), String> {
    let music_id = bundle.project.music.as_str();
    if let Some(asset) = bundle.project.assets.get(music_id)
        && let Some(bytes) = bundle.files.get(&asset.path)
    {
        let ext = Path::new(&asset.path).extension().and_then(|e| e.to_str());
        let buf = decode_bytes(bytes.clone(), ext, Some(sr))
            .map_err(|e| format!("failed to decode PhiZone music `{}`: {e}", asset.path))?;
        let dur = buf.duration().as_secs_f64();
        return Ok((buf, dur));
    }
    let dur = mode.duration_sec;
    let buf = generate_metronome_track(mode.timeline(), RealDuration::from_secs_f64(dur + 2.0), sr);
    Ok((buf, dur))
}

fn build_pzc_hitsounds(
    pack: &PhigrosResourcePack,
    audio_assets: &[(String, String, Vec<u8>)],
    music_id: &str,
    mode: &mut PhigrosMode,
    sr: u32,
) -> Result<Vec<PcmBuffer>, String> {
    let default_clips = [
        (&pack.hitsounds.tap.0, &pack.hitsounds.tap.1),
        (&pack.hitsounds.drag.0, &pack.hitsounds.drag.1),
        (&pack.hitsounds.flick.0, &pack.hitsounds.flick.1),
    ];
    let mut buffers = Vec::with_capacity(default_clips.len() + audio_assets.len());
    for (name, bytes) in default_clips {
        let ext = Path::new(name).extension().and_then(|e| e.to_str());
        let pcm = decode_bytes(bytes.clone(), ext, Some(sr))
            .unwrap_or_else(|_| generate_click_hitsound(sr));
        buffers.push(pcm);
    }

    let mut custom_slots = HashMap::new();
    let mut next_slot = CUSTOM_HITSOUND_BASE.max(buffers.len() as u32);
    for (asset_id, rel_path, bytes) in audio_assets {
        if music_id == asset_id.as_str() {
            continue;
        }
        let ext = Path::new(rel_path).extension().and_then(|e| e.to_str());
        if let Ok(pcm) = decode_bytes(bytes.clone(), ext, Some(sr)) {
            let slot = next_slot;
            next_slot += 1;
            if buffers.len() <= slot as usize {
                buffers.resize_with(slot as usize + 1, || PcmBuffer::empty_stereo(sr));
            }
            buffers[slot as usize] = pcm;
            custom_slots.insert(asset_id.clone(), slot);
        }
    }
    mode.set_custom_hitsound_slots(custom_slots);
    Ok(buffers)
}

fn hex_hash(h: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in h {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// `playless-cli inspect-package <path.pzp>`
pub fn cmd_inspect_package(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| "inspect-package requires a `.pzp` path".to_string())?;
    let manifest = PzpPackage::read_manifest_only(&path).map_err(|e| e.0)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// `playless-cli verify-package <path.pzp>`
pub fn cmd_verify_package(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| "verify-package requires a `.pzp` path".to_string())?;
    let pkg = PzpPackage::from_path(&path, BundleLimits::default()).map_err(|e| e.0)?;
    pkg.verify_integrity()
        .map_err(|e| format!("integrity verification failed: {e}"))?;

    let mut chart_reports = Vec::new();
    for entry in &pkg.manifest.charts {
        if entry.mode == "phigros/1" || entry.mode.starts_with("phigros/") {
            let bundle =
                playless_mode_phigros::pzc::load_bundle_from_pzp(&pkg, Some(&entry.id), true)
                    .map_err(|d| format!("chart `{}` failed load: {d}", entry.id))?;
            let compiled = playless_mode_phigros::pzc::compile_project(bundle.project.clone())
                .map_err(|d| format!("chart `{}` failed compile: {d}", entry.id))?;
            let (caps, budgets) = analyze_chart_capabilities_and_budgets(&compiled, &pkg.files)
                .map_err(|d| format!("chart `{}` analysis failed: {d}", entry.id))?;
            if caps != entry.capabilities {
                return Err(format!(
                    "chart `{}` manifest capabilities {:?} do not match recomputed {:?}",
                    entry.id, entry.capabilities, caps
                ));
            }
            if entry.budgets.as_ref() != Some(&budgets) {
                return Err(format!(
                    "chart `{}` manifest budgets {:?} do not match recomputed {:?}",
                    entry.id, entry.budgets, budgets
                ));
            }
            chart_reports.push(serde_json::json!({
                "id": entry.id,
                "mode": entry.mode,
                "format": entry.format,
                "content_hash": hex_hash(&bundle.content_hash),
                "capabilities": caps,
                "budgets": budgets,
            }));
        }
    }

    let summary = serde_json::json!({
        "status": "ok",
        "format": pkg.manifest.format,
        "id": pkg.manifest.id,
        "integrity_verified": true,
        "files": pkg.files.len(),
        "charts": chart_reports,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// `playless-cli pack --chart <in.pzc.json> --out <out.pzp> [--id <pkg_id>] [--chart-id <id>] [--resize-max-texture <px>]`
pub fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut pkg_id: Option<String> = None;
    let mut chart_id = "main".to_string();
    let mut max_texture_dim: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--out" => out = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--id" => pkg_id = Some(next_arg(args, &mut i, "--id")?),
            "--chart-id" => chart_id = next_arg(args, &mut i, "--chart-id")?,
            "--resize-max-texture" => {
                max_texture_dim = Some(
                    next_arg(args, &mut i, "--resize-max-texture")?
                        .parse::<u32>()
                        .map_err(|e| format!("invalid --resize-max-texture: {e}"))?,
                );
            }
            other if !other.starts_with('-') && chart.is_none() => chart = Some(PathBuf::from(other)),
            other => return Err(format!("unknown argument for pack: {other}")),
        }
        i += 1;
    }

    let chart_path = chart.ok_or_else(|| "pack requires --chart <in.pzc.json>".to_string())?;
    let out_path = out.ok_or_else(|| "pack requires --out <out.pzp>".to_string())?;
    let mut bundle = load_pzc_bundle(&chart_path, None, true)?;
    let mut files = bundle.files.clone();

    if let Some(max_dim) = max_texture_dim {
        for asset in bundle.project.assets.values_mut() {
            if asset.kind == AssetKind::Image
                && let Some(raw) = files.get(&asset.path)
                && let Ok(tex) = TextureData::from_image_bytes(raw)
                && let Some(resized) = tex.downscaled_to_max_dim(max_dim)
            {
                let png = resized.encode_png().map_err(|e| e.0)?;
                let new_path = if let Some((stem, _)) = asset.path.rsplit_once('.') {
                    format!("{stem}.png")
                } else {
                    format!("{}.png", asset.path)
                };
                files.remove(&asset.path);
                asset.path = new_path.clone();
                files.insert(new_path, png);
            }
        }
    }

    // Verify all images match their extensions.
    for (aid, asset) in &bundle.project.assets {
        if asset.kind == AssetKind::Image
            && let Some(raw) = files.get(&asset.path)
        {
            inspect_image_header(&asset.path, raw)
                .map_err(|e| format!("image asset `{aid}` failed header check: {e}"))?;
        }
    }

    let compiled = playless_mode_phigros::pzc::compile_project(bundle.project.clone())
        .map_err(|d| format!("semantic compile failed: {d}"))?;
    let (capabilities, budgets) = analyze_chart_capabilities_and_budgets(&compiled, &files)
        .map_err(|d| format!("analysis failed: {d}"))?;
    let chart_json = bundle
        .project
        .to_json_pretty()
        .map_err(|d| format!("serialize failed: {d}"))?;
    let ordered_assets: Vec<(&str, &str, &[u8])> = bundle
        .project
        .assets
        .iter()
        .filter_map(|(aid, spec)| {
            files
                .get(&spec.path)
                .map(|b| (aid.as_str(), spec.path.as_str(), b.as_slice()))
        })
        .collect();
    let content_hash = compute_chart_content_hash(&chart_json, ordered_assets);

    let title = bundle
        .project
        .meta
        .title
        .clone()
        .unwrap_or_else(|| "Untitled".to_string());
    let id = pkg_id.unwrap_or_else(|| {
        let mut s = String::from("pkg_");
        for ch in title.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                s.push(ch.to_ascii_lowercase());
            } else {
                s.push('_');
            }
        }
        s
    });
    let song = PzpSongMeta {
        title,
        artist: bundle.project.meta.artist.clone().unwrap_or_default(),
        cover: bundle
            .project
            .meta
            .cover
            .as_deref()
            .and_then(|cid| bundle.project.assets.get(cid))
            .map(|a| a.path.clone()),
        preview_audio: bundle
            .project
            .assets
            .get(&bundle.project.music)
            .map(|a| a.path.clone()),
        preview_range_ns: None,
    };
    let chart_entry_path = format!("charts/{chart_id}.pzc.json");
    let entry = PzpChartEntry {
        id: chart_id,
        mode: bundle.project.mode.as_spec_string(),
        format: PZC_FORMAT_VERSION.to_string(),
        entry: chart_entry_path,
        level: bundle.project.meta.level.clone(),
        difficulty: None,
        authors: bundle.project.meta.authors.clone(),
        cover: None,
        preview_audio: None,
        preview_range_ns: None,
        mode_meta: None,
        capabilities: capabilities.clone(),
        budgets: Some(budgets.clone()),
    };

    let mut builder = PzpBuilder::new(id, song);
    builder
        .add_chart(entry, chart_json, content_hash)
        .map_err(|e| e.0)?;
    for (rel, data) in files {
        builder.add_file(rel, data).map_err(|e| e.0)?;
    }
    let pkg = builder.build().map_err(|e| e.0)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let zip_bytes = pkg.to_zip_bytes().map_err(|e| e.0)?;
    fs::write(&out_path, &zip_bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    let summary = serde_json::json!({
        "out": out_path.display().to_string(),
        "bytes": zip_bytes.len(),
        "content_hash": hex_hash(&content_hash),
        "capabilities": capabilities,
        "budgets": budgets,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// `playless-cli check-chart <path> [--chart-id <id>] [--require-assets]`
pub fn cmd_check_chart(args: &[String]) -> Result<(), String> {
    let mut path: Option<PathBuf> = None;
    let mut chart_id: Option<String> = None;
    let mut require_assets = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => path = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--chart-id" => chart_id = Some(next_arg(args, &mut i, "--chart-id")?),
            "--require-assets" => require_assets = true,
            other if !other.starts_with('-') && path.is_none() => path = Some(PathBuf::from(other)),
            other => return Err(format!("unknown argument for check-chart: {other}")),
        }
        i += 1;
    }
    let path = path.ok_or_else(|| "check-chart requires a chart path".to_string())?;
    let detected = PhizoneBundle::detect_path(&path)
        .map_err(|d| format!("format detection failed for `{}`: {d}", path.display()))?;

    match detected {
        DetectedFormat::PzpPackage | DetectedFormat::PzcChartJson => {
            if detected == DetectedFormat::PzpPackage {
                let pkg = PzpPackage::from_path(&path, BundleLimits::default()).map_err(|e| e.0)?;
                if pkg.integrity.is_some() {
                    pkg.verify_integrity()
                        .map_err(|e| format!("`.pzp` integrity check failed: {e}"))?;
                }
            }
            let bundle = load_pzc_bundle(&path, chart_id.as_deref(), require_assets)?;
            let compiled = CompiledProject::compile(bundle.project.clone())
                .map_err(|d| format!("semantic compile failed: {d}"))?;
            let (capabilities, budgets) =
                analyze_chart_capabilities_and_budgets(&compiled, &bundle.files)
                    .map_err(|d| format!("capability/budget analysis failed: {d}"))?;
            let mut shader_reports = Vec::new();
            for (id, asset) in &bundle.project.assets {
                if asset.kind == AssetKind::Shader
                    && let Some(bytes) = bundle.files.get(&asset.path)
                {
                    let src = std::str::from_utf8(bytes)
                        .map_err(|e| format!("shader `{id}` invalid UTF-8: {e}"))?;
                    let rep = validate_shader_wgsl(src, ShaderBudget::default())
                        .map_err(|e| format!("shader `{id}` failed WGSL reflection: {e}"))?;
                    shader_reports.push(serde_json::json!({
                        "id": id,
                        "path": asset.path,
                        "expressions": rep.expression_count,
                        "texture_samples": rep.texture_sample_count,
                        "has_bounded_loops": rep.has_bounded_loops,
                    }));
                }
            }
            let playable_notes = bundle
                .project
                .nodes
                .iter()
                .filter(|n| {
                    matches!(
                        n.kind,
                        playless_mode_phigros::pzc::ast::NodeKindSpec::Note {
                            playable: true,
                            ..
                        }
                    )
                })
                .count();
            let summary = serde_json::json!({
                "detected_format": if detected == DetectedFormat::PzpPackage { "pzp/1" } else { PZC_FORMAT_VERSION },
                "chart_format": bundle.project.format,
                "mode": bundle.project.mode,
                "title": bundle.project.meta.title,
                "level": bundle.project.meta.level,
                "content_hash": hex_hash(&bundle.content_hash),
                "nodes": compiled.nodes.len(),
                "playable_notes": playable_notes,
                "assets": bundle.project.assets.len(),
                "files_loaded": bundle.files.len(),
                "capabilities": capabilities,
                "budgets": budgets,
                "shaders_validated": shader_reports,
                "warnings": compiled.diagnostics.iter().map(ToString::to_string).collect::<Vec<_>>(),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        DetectedFormat::Other => {
            let (chart_json, extra_json) = load_raw_rpe_pair(&path, None)?;
            let chart = playless_mode_phigros::rpe_compat::parse_rpe_chart(
                &chart_json,
                extra_json.as_deref(),
            )
            .map_err(|e| e.0)?;
            let summary = serde_json::json!({
                "detected_format": "rpe-legacy",
                "name": chart.meta.name,
                "level": chart.meta.level,
                "lines": chart.lines.len(),
                "notes": chart.notes.len(),
                "playable_notes": chart.hittable_count,
                "effects": chart.effects.len(),
                "videos": chart.videos.len(),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
            Ok(())
        }
    }
}

/// `playless-cli render-chart --chart <path> [--chart-id <id>] --time-ms <f64> --width <u32> --height <u32> --out <png> ...`
pub fn cmd_render_chart(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut chart_id: Option<String> = None;
    let mut respack: Option<PathBuf> = None;
    let mut time_ms = 1000.0_f64;
    let mut width = 1280_u32;
    let mut height = 720_u32;
    let mut out: Option<PathBuf> = None;
    let mut autoplay = true;
    let mut challenge = false;
    let mut disable_custom_shaders = false;
    let mut transparent_bg = false;
    let mut hide_hud = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--chart-id" => chart_id = Some(next_arg(args, &mut i, "--chart-id")?),
            "--respack" => respack = Some(PathBuf::from(next_arg(args, &mut i, "--respack")?)),
            "--time-ms" => {
                time_ms = next_arg(args, &mut i, "--time-ms")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --time-ms: {e}"))?;
            }
            "--width" => {
                width = next_arg(args, &mut i, "--width")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --width: {e}"))?;
            }
            "--height" => {
                height = next_arg(args, &mut i, "--height")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --height: {e}"))?;
            }
            "--out" => out = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--autoplay" => autoplay = true,
            "--no-autoplay" => autoplay = false,
            "--challenge" => challenge = true,
            "--disable-custom-shaders" => disable_custom_shaders = true,
            "--transparent-bg" => transparent_bg = true,
            "--no-hud" => hide_hud = true,
            other => return Err(format!("unknown flag for render-chart: {other}")),
        }
        i += 1;
    }

    let chart_path = chart.ok_or_else(|| "--chart <path> is required".to_string())?;
    let out_path = out.ok_or_else(|| "--out <path> is required".to_string())?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create output dir: {e}"))?;
    }

    let bundle = load_pzc_bundle(&chart_path, chart_id.as_deref(), false)?;
    let pack = load_respack(respack.as_deref())?;
    let mut renderer = HeadlessRenderer::new()?;
    {
        let mut sink = HeadlessAssetSink(&mut renderer);
        let _ = apply_pack_to_sink(&pack, &mut sink)?;
    }

    let mut cfg = PhigrosConfig {
        autoplay,
        challenge_mode: challenge,
        ..Default::default()
    };
    cfg.render.skin = pack.skin_metrics();
    cfg.render.disable_custom_shaders = disable_custom_shaders;
    cfg.render.hide_default_hud = hide_hud;
    if transparent_bg {
        cfg.render.clear_color = [0.0, 0.0, 0.0, 0.0];
    }

    let mut mode = PhigrosMode::from_bundle(&bundle, cfg).map_err(|e| e.0)?;
    let asset_rep = {
        let mut sink = HeadlessAssetSink(&mut renderer);
        apply_pzc_bundle_assets(&bundle, &mut mode, &mut sink)
    };
    let mut video_host =
        PzcVideoHost::open_from_bundle(&bundle, &asset_rep.video_assets, &mut mode, None);
    for w in &asset_rep.warnings {
        if !w.contains("awaiting host video texture binding") {
            eprintln!("Warning: {w}");
        }
    }

    let vp = ViewportMetrics::from_physical(width, height);
    let target_ns = (time_ms * 1e6).round() as i64;
    if autoplay && target_ns > 0 {
        let step_ns = 16_666_667_i64;
        let mut cur = 0_i64;
        while cur < target_ns {
            cur = (cur + step_ns).min(target_ns);
            let t = MusicTime::from_nanos(cur);
            mode.step(
                &StepContext {
                    music_time: t,
                    judge_time: t,
                    playback_rate: 1.0,
                    viewport: vp,
                },
                &[],
            );
        }
    } else {
        let t = MusicTime::from_nanos(target_ns);
        mode.step(
            &StepContext {
                music_time: t,
                judge_time: t,
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
    }

    video_host.update_for_frame(&mode, &mut renderer, target_ns);
    let mut packet = FramePacket::default();
    let stats = mode.build_frame_with_stats(
        &EvalContext {
            music_time: MusicTime::from_nanos(target_ns),
            viewport: vp,
        },
        &mut packet,
    )?;
    let scene = RenderScene::from_frame_packet(&packet);
    let rgba = renderer.render_scene_rgba(&scene, width, height)?;
    let img = RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| "pixel buffer size mismatch".to_string())?;
    img.save(&out_path)
        .map_err(|e| format!("failed to save PNG {}: {e}", out_path.display()))?;

    println!(
        "Rendered pzc/1 chart {}x{} at {:.2}ms -> {} (quads={}, meshes={}, texts={}, fx={})",
        width,
        height,
        time_ms,
        out_path.display(),
        stats.quad_count,
        stats.mesh_count,
        stats.text_count,
        stats.active_effect_passes
    );
    Ok(())
}

/// `playless-cli export-chart-video --chart <path> [--chart-id <id>] --out <mp4> ...`
pub fn cmd_export_chart_video(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut chart_id: Option<String> = None;
    let mut respack: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut fps = 60_u32;
    let mut duration_secs: Option<f64> = None;
    let mut width = 1280_u32;
    let mut height = 720_u32;
    let mut disable_custom_shaders = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--chart-id" => chart_id = Some(next_arg(args, &mut i, "--chart-id")?),
            "--respack" => respack = Some(PathBuf::from(next_arg(args, &mut i, "--respack")?)),
            "--out" => out = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--fps" => {
                fps = next_arg(args, &mut i, "--fps")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --fps: {e}"))?;
            }
            "--duration-secs" => {
                duration_secs = Some(
                    next_arg(args, &mut i, "--duration-secs")?
                        .parse::<f64>()
                        .map_err(|e| format!("invalid --duration-secs: {e}"))?,
                );
            }
            "--width" => {
                width = next_arg(args, &mut i, "--width")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --width: {e}"))?;
            }
            "--height" => {
                height = next_arg(args, &mut i, "--height")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --height: {e}"))?;
            }
            "--disable-custom-shaders" => disable_custom_shaders = true,
            other => return Err(format!("unknown flag for export-chart-video: {other}")),
        }
        i += 1;
    }

    let chart_path = chart.ok_or_else(|| "--chart <path> is required".to_string())?;
    let out_path = out.ok_or_else(|| "--out <path.mp4> is required".to_string())?;
    let bundle = load_pzc_bundle(&chart_path, chart_id.as_deref(), false)?;
    let pack = load_respack(respack.as_deref())?;
    let mut renderer = HeadlessRenderer::new()?;
    {
        let mut sink = HeadlessAssetSink(&mut renderer);
        let _ = apply_pack_to_sink(&pack, &mut sink)?;
    }

    let mut cfg = PhigrosConfig {
        autoplay: true,
        ..Default::default()
    };
    cfg.render.skin = pack.skin_metrics();
    cfg.render.disable_custom_shaders = disable_custom_shaders;
    let mut mode = PhigrosMode::from_bundle(&bundle, cfg).map_err(|e| e.0)?;
    let asset_rep = {
        let mut sink = HeadlessAssetSink(&mut renderer);
        apply_pzc_bundle_assets(&bundle, &mut mode, &mut sink)
    };
    let mut video_host = PzcVideoHost::open_from_bundle(
        &bundle,
        &asset_rep.video_assets,
        &mut mode,
        Some(fps as f64),
    );
    let sr = 48_000_u32;
    for warning in &asset_rep.warnings {
        if !warning.contains("awaiting host video texture binding") {
            eprintln!("Warning: {warning}");
        }
    }
    let (bgm_buf, audio_dur) = decode_pzc_music(&bundle, &mode, sr)?;
    let dur = duration_secs.unwrap_or(audio_dur).max(0.5);
    mode.set_duration_sec(dur);

    let hs = build_pzc_hitsounds(
        &pack,
        &asset_rep.audio_assets,
        bundle.project.music.as_str(),
        &mut mode,
        sr,
    )?;
    let mut bank = HitsoundBank::default();
    let hs_ids: Vec<u32> = hs.into_iter().map(|b| bank.push(Arc::new(b))).collect();
    let (mut cmd_tx, cmd_rx) = rtrb::RingBuffer::new(16384);
    let slot = Arc::new(ClockAnchorSlot::new());
    let mut mixer = AudioMixer::new(sr, Arc::new(bgm_buf), bank, cmd_rx, slot);

    for note in &mode.judge.playable_notes {
        let hit_sec = note.info.at_ns as f64 * 1e-9;
        if (0.0..=dur).contains(&hit_sec) {
            let default_idx = match note.note_type {
                NoteType::Tap | NoteType::Hold => 0usize,
                NoteType::Drag => 1usize,
                NoteType::Flick => 2usize,
            };
            let idx = match &note.info.feedback_sound {
                Some(playless_mode_phigros::pzc::CompiledSource::Const(aid)) => mode
                    .judge
                    .custom_hitsound_slots
                    .get(aid)
                    .map(|&s| s as usize)
                    .unwrap_or(default_idx),
                _ => default_idx,
            };
            let sid = hs_ids.get(idx).copied().unwrap_or_else(|| hs_ids[0]);
            let _ = cmd_tx.push(AudioCommand::ScheduleHitsound {
                id: sid,
                music_time: MusicTime::from_secs_f64(hit_sec),
                gain: 0.75,
            });
        }
    }
    let _ = cmd_tx.push(AudioCommand::Play);
    let total_audio_frames = ((dur * sr as f64).ceil() as usize).max(1);
    let mut audio_f32 = vec![0.0_f32; total_audio_frames * 2];
    mixer.render_frames(&mut audio_f32, 2, HostTime::ZERO);

    let mut exporter = FfmpegExporter::spawn(
        &out_path,
        width,
        height,
        fps,
        sr,
        &audio_f32,
        "playless_pzc_export",
    )?;
    let total_frames = (dur * fps as f64).ceil() as u64;
    let step_ns = 1_000_000_000_i64 / fps.max(1) as i64;
    let vp = ViewportMetrics::from_physical(width, height);
    let mut packet = FramePacket::default();

    for f in 0..total_frames {
        let t = MusicTime::from_nanos(f as i64 * step_ns);
        mode.step(
            &StepContext {
                music_time: t,
                judge_time: t,
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        video_host.update_for_frame(&mode, &mut renderer, t.as_nanos());
        mode.build_frame(
            &EvalContext {
                music_time: t,
                viewport: vp,
            },
            &mut packet,
        );
        let scene = RenderScene::from_frame_packet(&packet);
        let rgba = renderer.render_scene_rgba(&scene, width, height)?;
        exporter.write_frame(f as u32, &rgba)?;
    }
    exporter.finish()?;
    println!(
        "Exported pzc/1 video {}x{} @ {}fps ({:.2}s) -> {}",
        width,
        height,
        fps,
        dur,
        out_path.display()
    );
    Ok(())
}

struct PlayChartState {
    gpu: WindowGpu,
    _audio: Option<NativeAudioEngine>,
    session: Session<PhigrosMode, AudioPllClock>,
    start_instant: Instant,
    mouse_down: bool,
    pending_inputs: Vec<RawInputEvent>,
    cursor_pos: [f32; 2],
}

fn configure_replay(cfg: &mut PhigrosConfig, replay: &ReplayFile) {
    cfg.autoplay = false;
    cfg.challenge_mode = replay.header.challenge_mode;
    cfg.flip = ChartFlip::from_mask(replay.header.flip_mask);
    if let Some(dpi) = replay.header.dpi {
        cfg.dpi = f64::from(dpi);
    }
}

struct PlayChartApp {
    chart: PathBuf,
    chart_id: Option<String>,
    respack: Option<PathBuf>,
    autoplay: bool,
    challenge: bool,
    rate: f64,
    input_offset_ms: f32,
    visual_offset_ms: f32,
    disable_custom_shaders: bool,
    replay: Option<ReplayFile>,
    state: Option<PlayChartState>,
}

impl ApplicationHandler for PlayChartApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("playless — pzc/1 (Phigros)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create play-chart window"),
        );
        let mut gpu = WindowGpu::new(window).expect("init window gpu");
        let pack = load_respack(self.respack.as_deref()).expect("load respack");
        let _ = apply_pack_to_sink(&pack, &mut gpu);
        let bundle =
            load_pzc_bundle(&self.chart, self.chart_id.as_deref(), false).expect("load pzc bundle");
        let mut cfg = PhigrosConfig {
            autoplay: self.autoplay,
            challenge_mode: self.challenge,
            ..Default::default()
        };
        if let Some(rep) = &self.replay {
            configure_replay(&mut cfg, rep);
        }
        cfg.render.skin = pack.skin_metrics();
        cfg.render.disable_custom_shaders = self.disable_custom_shaders;
        let mut mode = PhigrosMode::from_bundle(&bundle, cfg).expect("compile pzc/1 mode");
        let asset_rep = apply_pzc_bundle_assets(&bundle, &mut mode, &mut gpu);
        for w in &asset_rep.warnings {
            eprintln!("Warning: {w}");
        }

        let sr = default_output_sample_rate().unwrap_or(48_000);
        let (bgm, audio_dur) = decode_pzc_music(&bundle, &mode, sr).expect("decode music");
        mode.set_duration_sec(audio_dur);
        let hitsounds = build_pzc_hitsounds(
            &pack,
            &asset_rep.audio_assets,
            bundle.project.music.as_str(),
            &mut mode,
            sr,
        )
        .expect("load hitsounds");

        let start_instant = Instant::now();
        let input_offset = RealDuration::from_secs_f64(self.input_offset_ms as f64 / 1000.0);
        let visual_offset = RealDuration::from_secs_f64(self.visual_offset_ms as f64 / 1000.0);
        let (audio, cal, audio_handle) =
            match NativeAudioEngine::start(bgm, hitsounds, start_instant) {
                Ok((engine, handle)) => {
                    let cal = CalibrationConfig {
                        audio_latency: handle.estimated_latency,
                        input_offset,
                        visual_offset,
                        ..Default::default()
                    };
                    (Some(engine), cal, Some(handle))
                }
                Err(e) => {
                    eprintln!("Warning: audio unavailable ({e}); continuing silent.");
                    let cal = CalibrationConfig {
                        input_offset,
                        visual_offset,
                        ..Default::default()
                    };
                    (None, cal, None)
                }
            };

        let mut session = Session::new(mode, AudioPllClock::new(MusicTime::ZERO), cal);
        if let Some(handle) = audio_handle {
            session.attach_audio(handle.command_tx, handle.anchor_slot);
        }
        session.set_hitsound_mode(HitsoundMode::On);
        if let Some(rep) = self.replay.take() {
            if let Err(e) = session.load_replay(rep) {
                eprintln!("Cannot play replay: {e}");
                event_loop.exit();
                return;
            }
        } else {
            session.set_rate(self.rate);
        }
        session.play();
        println!(
            "pzc/1 Controls: Click/Drag or [D F J K] = hit | [Space] = Play/Pause | \
             [Left/Right] = Seek ±500ms | [A] = Autoplay | [R] = Retry | [Esc] = Quit"
        );
        self.state = Some(PlayChartState {
            gpu,
            _audio: audio,
            session,
            start_instant,
            mouse_down: false,
            pending_inputs: Vec::new(),
            cursor_pos: [0.0, 0.0],
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        let host_now = host_now_since(&state.start_instant);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.gpu.resize(size.width, size.height),
            WindowEvent::CursorMoved { position, .. } => {
                state.cursor_pos = [position.x as f32, position.y as f32];
                if state.mouse_down {
                    let w = state.gpu.config.width.max(1) as f32;
                    let h = state.gpu.config.height.max(1) as f32;
                    state.pending_inputs.push(RawInputEvent {
                        device: InputDeviceId(0),
                        host_time: host_now,
                        kind: RawInputKind::Pointer {
                            id: PointerId(1),
                            phase: PointerPhase::Move,
                            pos_px: state.cursor_pos,
                            pos_norm: [state.cursor_pos[0] / w, state.cursor_pos[1] / h],
                        },
                    });
                }
            }
            WindowEvent::MouseInput {
                state: btn_state,
                button: MouseButton::Left,
                ..
            } => {
                let down = btn_state == ElementState::Pressed;
                state.mouse_down = down;
                let w = state.gpu.config.width.max(1) as f32;
                let h = state.gpu.config.height.max(1) as f32;
                state.pending_inputs.push(RawInputEvent {
                    device: InputDeviceId(0),
                    host_time: host_now,
                    kind: RawInputKind::Pointer {
                        id: PointerId(1),
                        phase: if down {
                            PointerPhase::Down
                        } else {
                            PointerPhase::Up
                        },
                        pos_px: state.cursor_pos,
                        pos_norm: [state.cursor_pos[0] / w, state.cursor_pos[1] / h],
                    },
                });
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    if pressed && !event.repeat {
                        match code {
                            KeyCode::Escape => {
                                event_loop.exit();
                                return;
                            }
                            KeyCode::Space => {
                                if state.session.phase() == SessionPhase::Paused {
                                    state.session.dispatch(SessionAction::Resume, host_now);
                                } else {
                                    state.session.dispatch(SessionAction::Pause, host_now);
                                }
                                return;
                            }
                            KeyCode::ArrowLeft => {
                                let t =
                                    state.session.render_time() - RealDuration::from_millis(500);
                                state.session.seek(t);
                                return;
                            }
                            KeyCode::ArrowRight => {
                                let t =
                                    state.session.render_time() + RealDuration::from_millis(500);
                                state.session.seek(t);
                                return;
                            }
                            KeyCode::KeyA => {
                                let next = !state.session.mode().config.autoplay;
                                state.session.mode_mut().set_autoplay(next);
                                return;
                            }
                            KeyCode::KeyR => {
                                state.session.dispatch(SessionAction::Retry, host_now);
                                return;
                            }
                            _ => {}
                        }
                    }
                    let mapped = match code {
                        KeyCode::KeyD => Some(InputKeyCode::KeyD),
                        KeyCode::KeyF => Some(InputKeyCode::KeyF),
                        KeyCode::KeyJ => Some(InputKeyCode::KeyJ),
                        KeyCode::KeyK => Some(InputKeyCode::KeyK),
                        _ => None,
                    };
                    if let Some(k) = mapped {
                        state.pending_inputs.push(RawInputEvent {
                            device: InputDeviceId(1),
                            host_time: host_now,
                            kind: RawInputKind::Key { code: k, pressed },
                        });
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let vp = ViewportMetrics::from_physical(
                    state.gpu.config.width.max(1),
                    state.gpu.config.height.max(1),
                );
                let inputs = std::mem::take(&mut state.pending_inputs);
                let _ = state.session.tick(host_now, &inputs, vp);
                let scene = RenderScene::from_frame_packet(state.session.frame_packet());
                state.gpu.present_scene(&scene);
                state.gpu.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// `playless-cli play-chart --chart <path> [--chart-id <id>] [--autoplay] [--challenge] [--rate <f64>] [--replay <path.pzr>] [--headless] ...`
pub fn cmd_play_chart(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut chart_id: Option<String> = None;
    let mut respack: Option<PathBuf> = None;
    let mut replay: Option<ReplayFile> = None;
    let mut autoplay = false;
    let mut challenge = false;
    let mut headless = false;
    let mut disable_custom_shaders = false;
    let mut rate = 1.0_f64;
    let mut input_offset_ms = 0.0_f32;
    let mut visual_offset_ms = 0.0_f32;
    let mut flip = ChartFlip::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--chart-id" => chart_id = Some(next_arg(args, &mut i, "--chart-id")?),
            "--respack" => respack = Some(PathBuf::from(next_arg(args, &mut i, "--respack")?)),
            "--replay" => {
                let p = next_arg(args, &mut i, "--replay")?;
                let bytes = fs::read(&p).map_err(|e| format!("failed to read replay {p}: {e}"))?;
                replay = Some(ReplayFile::decode_bytes(&bytes).map_err(|e| e.0)?);
            }
            "--autoplay" => autoplay = true,
            "--challenge" => challenge = true,
            "--headless" => headless = true,
            "--disable-custom-shaders" => disable_custom_shaders = true,
            "--flip" => flip = ChartFlip::parse(&next_arg(args, &mut i, "--flip")?)?,
            "--rate" => {
                rate = next_arg(args, &mut i, "--rate")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --rate: {e}"))?
                    .clamp(0.25, 4.0);
            }
            "--input-offset-ms" => {
                input_offset_ms = next_arg(args, &mut i, "--input-offset-ms")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --input-offset-ms: {e}"))?;
            }
            "--visual-offset-ms" => {
                visual_offset_ms = next_arg(args, &mut i, "--visual-offset-ms")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --visual-offset-ms: {e}"))?;
            }
            other => return Err(format!("unknown flag for play-chart: {other}")),
        }
        i += 1;
    }

    let chart_path = chart.ok_or_else(|| "--chart <path> is required".to_string())?;
    if headless {
        let bundle = load_pzc_bundle(&chart_path, chart_id.as_deref(), false)?;
        let mut cfg = PhigrosConfig {
            autoplay: autoplay && replay.is_none(),
            challenge_mode: challenge,
            flip,
            ..Default::default()
        };
        if let Some(rep) = &replay {
            configure_replay(&mut cfg, rep);
        }
        let mut mode = PhigrosMode::from_bundle(&bundle, cfg).map_err(|e| e.0)?;
        let (_bgm, audio_dur) = decode_pzc_music(&bundle, &mode, 48_000)?;
        mode.set_duration_sec(audio_dur);
        let end_sec = mode.finish_sec();
        let mut session = Session::new(
            mode,
            ManualClock::new(MusicTime::ZERO),
            CalibrationConfig::default(),
        );
        let [vp_w, vp_h] = replay
            .as_ref()
            .and_then(|r| r.header.viewport_px)
            .unwrap_or([1600, 900]);
        if let Some(rep) = replay {
            session.load_replay(rep).map_err(|e| e.0)?;
        } else {
            session.set_rate(rate);
        }
        session.play();
        let vp = ViewportMetrics::from_physical(vp_w.max(1), vp_h.max(1));
        let step = session.rate() / 120.0;
        let frames = ((end_sec / step).ceil() as u64) + 2;
        for f in 0..=frames {
            let t = MusicTime::from_secs_f64(f as f64 * step);
            session.clock_mut().set_time(t);
            let tick = session.tick(HostTime::from_secs_f64(f as f64 / 120.0), &[], vp);
            if tick.finished {
                break;
            }
        }
        let m = session.mode();
        if let Some(abort) = &m.judge.aborted {
            return Err(format!(
                "native judgement aborted at {} ns: {}",
                abort.time_ns, abort.reason
            ));
        }
        let res = m.judge.play_result();
        let out = serde_json::json!({
            "format": PZC_FORMAT_VERSION,
            "mode": m.info().id,
            "rule_revision": m.rule_revision(),
            "content_hash": hex_hash(&bundle.content_hash),
            "audio_duration_sec": audio_dur,
            "base_score": m.base_score(),
            "chart_score": m.chart_score(),
            "accuracy": res.accuracy,
            "max_combo": res.max_combo,
            "perfect": res.perfect,
            "good": res.good,
            "bad": res.bad,
            "miss": res.miss,
            "rank": res.rank.as_str(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
        return Ok(());
    }

    let event_loop = EventLoop::new().map_err(|e| format!("event loop error: {e}"))?;
    let mut app = PlayChartApp {
        chart: chart_path,
        chart_id,
        respack,
        autoplay,
        challenge,
        rate,
        input_offset_ms,
        visual_offset_ms,
        disable_custom_shaders,
        replay,
        state: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("play-chart run error: {e}"))
}

fn load_raw_rpe_pair(
    chart_path: &Path,
    extra_override: Option<&Path>,
) -> Result<(String, Option<String>), String> {
    let bundle = playless_mode_phigros::rpe_compat::RpeBundle::from_path(
        chart_path,
        extra_override,
        &Default::default(),
    )
    .map_err(|e| e.0)?;
    Ok((bundle.chart_json, bundle.extra_json))
}

/// `playless-cli migrate-rpe --chart <path> [--extra <path>] [--out <chart.pzc.json>] [--pzp <out.pzp>] [--resize-max-texture <px>] [--compact] [--report <path.json>]`
pub fn cmd_migrate_rpe(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut extra: Option<PathBuf> = None;
    let mut chart_out: Option<PathBuf> = None;
    let mut pzp_out: Option<PathBuf> = None;
    let mut max_texture_dim: Option<u32> = None;
    let mut compact = false;
    let mut report_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--extra" => extra = Some(PathBuf::from(next_arg(args, &mut i, "--extra")?)),
            "--out" => chart_out = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--pzp" => pzp_out = Some(PathBuf::from(next_arg(args, &mut i, "--pzp")?)),
            "--resize-max-texture" => {
                max_texture_dim = Some(
                    next_arg(args, &mut i, "--resize-max-texture")?
                        .parse::<u32>()
                        .map_err(|e| format!("invalid --resize-max-texture: {e}"))?,
                );
            }
            "--compact" => compact = true,
            "--report" => report_out = Some(PathBuf::from(next_arg(args, &mut i, "--report")?)),
            other if !other.starts_with('-') && chart.is_none() => {
                chart = Some(PathBuf::from(other))
            }
            other => return Err(format!("unknown argument for migrate-rpe: {other}")),
        }
        i += 1;
    }
    let chart_path = chart.ok_or_else(|| "migrate-rpe requires --chart <path>".to_string())?;
    let opts = playless_mode_phigros::rpe_compat::RpeMigrateOptions::default();

    let t0 = Instant::now();
    let (migrated, pzp_size_bytes) = if let Some(ref po) = pzp_out {
        let rpe_bundle = playless_mode_phigros::rpe_compat::RpeBundle::from_path(
            &chart_path,
            extra.as_deref(),
            &playless_mode_phigros::rpe_compat::BundleLoadOptions {
                chart_entry: None,
                include_audio: true,
            },
        )
        .map_err(|e| e.0)?;
        let (pzp_bytes, mig) = playless_mode_phigros::rpe_compat::pack_rpe_bundle_to_pzp(
            &rpe_bundle,
            &opts,
            max_texture_dim,
        )
        .map_err(|e| e.0)?;
        if let Some(parent) = po.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        let sz = pzp_bytes.len();
        fs::write(po, &pzp_bytes)
            .map_err(|e| format!("failed to write `.pzp` {}: {e}", po.display()))?;
        (mig, Some(sz))
    } else {
        let (chart_json, extra_json) = load_raw_rpe_pair(&chart_path, extra.as_deref())?;
        let mig = playless_mode_phigros::rpe_compat::migrate_rpe_to_pzc(
            &chart_json,
            extra_json.as_deref(),
            &opts,
        )
        .map_err(|e| e.0)?;
        (mig, None)
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if let Some(co) = &chart_out {
        if let Some(parent) = co.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        let exported = if compact {
            migrated.project.to_json_compact()
        } else {
            migrated.project.to_json_pretty()
        }
        .map_err(|e| format!("failed to serialize migrated pzc/1 JSON: {e}"))?;
        fs::write(co, exported)
            .map_err(|e| format!("failed to write exported chart {}: {e}", co.display()))?;
    }

    let out = serde_json::json!({
        "chart_path": chart_path.display().to_string(),
        "exported_chart": chart_out.as_ref().map(|p| p.display().to_string()),
        "exported_pzp": pzp_out.as_ref().map(|p| p.display().to_string()),
        "pzp_bytes": pzp_size_bytes,
        "migrate_and_compile_ms": elapsed_ms,
        "native_nodes": migrated.compiled.nodes.len(),
        "native_scrolls": migrated.compiled.scrolls.len(),
        "generated_assets": migrated.generated_assets.keys().collect::<Vec<_>>(),
        "report": migrated.report,
    });
    let json_text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
    if let Some(rp) = report_out {
        if let Some(parent) = rp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        fs::write(&rp, &json_text)
            .map_err(|e| format!("failed to write report {}: {e}", rp.display()))?;
    }
    println!("{json_text}");
    Ok(())
}

/// `playless-cli diff-rpe --chart <path> [--extra <path>] [--frames <u32>]`
/// Runs differential comparison between legacy `rpe_compat::PhigrosMode` and migrated `pzc/1` `PhigrosMode`.
pub fn cmd_diff_rpe(args: &[String]) -> Result<(), String> {
    let mut chart: Option<PathBuf> = None;
    let mut extra: Option<PathBuf> = None;
    let mut frames = 240_u32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chart" => chart = Some(PathBuf::from(next_arg(args, &mut i, "--chart")?)),
            "--extra" => extra = Some(PathBuf::from(next_arg(args, &mut i, "--extra")?)),
            "--frames" => {
                frames = next_arg(args, &mut i, "--frames")?
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --frames: {e}"))?;
            }
            other if !other.starts_with('-') && chart.is_none() => {
                chart = Some(PathBuf::from(other))
            }
            other => return Err(format!("unknown argument for diff-rpe: {other}")),
        }
        i += 1;
    }
    let chart_path = chart.ok_or_else(|| "diff-rpe requires --chart <path>".to_string())?;
    let (chart_json, extra_json) = load_raw_rpe_pair(&chart_path, extra.as_deref())?;

    let t_leg0 = Instant::now();
    let mut leg_mode = playless_mode_phigros::rpe_compat::PhigrosMode::from_rpe_json(
        &chart_json,
        extra_json.as_deref(),
        playless_mode_phigros::rpe_compat::PhigrosConfig {
            autoplay: true,
            ..Default::default()
        },
    )
    .map_err(|e| e.0)?;
    let leg_load_ms = t_leg0.elapsed().as_secs_f64() * 1000.0;

    let t_nat0 = Instant::now();
    let migrated = playless_mode_phigros::rpe_compat::migrate_rpe_to_pzc(
        &chart_json,
        extra_json.as_deref(),
        &playless_mode_phigros::rpe_compat::RpeMigrateOptions::default(),
    )
    .map_err(|e| e.0)?;
    let mut nat_mode = PhigrosMode::from_compiled(
        migrated.compiled,
        PhigrosConfig {
            autoplay: true,
            ..Default::default()
        },
    );
    let nat_load_ms = t_nat0.elapsed().as_secs_f64() * 1000.0;

    let offset_sec = leg_mode.chart.meta.offset_ms / 1000.0;
    let mut leg_playable_times: Vec<f64> = leg_mode
        .chart
        .notes
        .iter()
        .filter(|n| !n.is_fake)
        .map(|n| n.hit_time_sec + offset_sec)
        .collect();
    let mut nat_playable_times: Vec<f64> = nat_mode
        .judge
        .playable_notes
        .iter()
        .map(|n| n.info.at_ns as f64 * 1e-9)
        .collect();
    leg_playable_times.sort_by(f64::total_cmp);
    nat_playable_times.sort_by(f64::total_cmp);

    let mut max_time_diff_ms = 0.0_f64;
    for (a, b) in leg_playable_times.iter().zip(nat_playable_times.iter()) {
        max_time_diff_ms = max_time_diff_ms.max((a - b).abs() * 1000.0);
    }

    let dur_sec = leg_mode.duration_sec().max(4.0);
    nat_mode.set_duration_sec(dur_sec + offset_sec.max(0.0));
    let vp = ViewportMetrics::from_physical(1920, 1080);
    let n_frames = frames.max(30);

    let mut leg_packet = FramePacket::default();
    let mut nat_packet = FramePacket::default();
    let mut leg_step_ms_sum = 0.0;
    let mut nat_step_ms_sum = 0.0;
    let mut leg_frame_ms_sum = 0.0_f64;
    let mut nat_frame_ms_sum = 0.0_f64;
    let mut nat_frame_ms_max = 0.0_f64;
    let mut unsupported_clips = 0;
    let mut nat_peak_quads = 0_usize;
    let mut nat_peak_meshes = 0_usize;
    let mut leg_peak_quads = 0_usize;

    let end_sec = dur_sec + 1.5;
    for f in 0..=n_frames {
        let chart_t = (f as f64 / n_frames as f64) * end_sec;
        let t_leg = MusicTime::from_secs_f64(chart_t);
        let t_nat = MusicTime::from_secs_f64(chart_t + offset_sec);

        let step_start = Instant::now();
        leg_mode.step(
            &StepContext {
                music_time: t_leg,
                judge_time: t_leg,
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        leg_step_ms_sum += step_start.elapsed().as_secs_f64() * 1000.0;
        let tl0 = Instant::now();
        leg_mode.build_frame(
            &EvalContext {
                music_time: t_leg,
                viewport: vp,
            },
            &mut leg_packet,
        );
        leg_frame_ms_sum += tl0.elapsed().as_secs_f64() * 1000.0;
        let lq: usize = leg_packet.layers.iter().map(|l| l.quads.len()).sum();
        leg_peak_quads = leg_peak_quads.max(lq);

        let step_start = Instant::now();
        nat_mode.step(
            &StepContext {
                music_time: t_nat,
                judge_time: t_nat,
                playback_rate: 1.0,
                viewport: vp,
            },
            &[],
        );
        nat_step_ms_sum += step_start.elapsed().as_secs_f64() * 1000.0;
        let tn0 = Instant::now();
        let st = nat_mode.build_frame_with_stats(
            &EvalContext {
                music_time: t_nat,
                viewport: vp,
            },
            &mut nat_packet,
        )?;
        let nms = tn0.elapsed().as_secs_f64() * 1000.0;
        nat_frame_ms_sum += nms;
        nat_frame_ms_max = nat_frame_ms_max.max(nms);
        unsupported_clips += st.unsupported_clips;
        nat_peak_quads = nat_peak_quads.max(st.quad_count);
        nat_peak_meshes = nat_peak_meshes.max(st.mesh_count);
    }

    if let Some(abort) = &nat_mode.judge.aborted {
        return Err(format!(
            "native judgement aborted at {} ns: {}",
            abort.time_ns, abort.reason
        ));
    }
    let native_total = nat_mode
        .compiled
        .nodes
        .iter()
        .filter(|n| n.note.is_some())
        .count();
    let native_playable = nat_mode.judge.playable_notes.len();
    let leg_res = leg_mode.play_result();
    let nat_res = nat_mode.judge.play_result();

    let mut diag_counts: BTreeMap<String, usize> = BTreeMap::new();
    for d in &migrated.report.diagnostics {
        *diag_counts.entry(d.category.clone()).or_insert(0) += 1;
    }

    let summary = serde_json::json!({
        "chart_path": chart_path.display().to_string(),
        "legacy": {
            "load_ms": leg_load_ms,
            "lines": leg_mode.chart.lines.len(),
            "notes_total": leg_mode.chart.notes.len(),
            "notes_playable": leg_mode.chart.hittable_count,
            "effects": leg_mode.chart.effects.len(),
            "videos": leg_mode.chart.videos.len(),
            "autoplay_score": leg_res.score,
            "perfect": leg_res.perfect,
            "miss": leg_res.miss,
            "avg_step_ms": leg_step_ms_sum / (n_frames + 1) as f64,
            "avg_frame_build_ms": leg_frame_ms_sum / (n_frames + 1) as f64,
            "peak_quads": leg_peak_quads,
        },
        "migrated_pzc": {
            "load_and_compile_ms": nat_load_ms,
            "source_bpm_count": migrated.report.source_bpm_count,
            "notes_total": native_total,
            "notes_playable": native_playable,
            "notes_fake": native_total - native_playable,
            "effects_total": migrated.report.source_effect_count,
            "effects_builtin": migrated.report.source_builtin_effect_count,
            "effects_custom_glsl": migrated.report.source_custom_glsl_count,
            "videos": migrated.report.source_video_count,
            "autoplay_base_score": nat_mode.base_score(),
            "perfect": nat_res.perfect,
            "miss": nat_res.miss,
            "avg_step_ms": nat_step_ms_sum / (n_frames + 1) as f64,
            "avg_frame_build_ms": nat_frame_ms_sum / (n_frames + 1) as f64,
            "max_frame_build_ms": nat_frame_ms_max,
            "peak_quads": nat_peak_quads,
            "peak_meshes": nat_peak_meshes,
            "skipped_clip_samples": unsupported_clips,
        },
        "parity": {
            "total_notes_equal": leg_mode.chart.notes.len() == native_total,
            "playable_notes_equal": leg_mode.chart.hittable_count as usize == native_playable,
            "max_hit_time_diff_ms": max_time_diff_ms,
            "autoplay_score_equal": leg_res.score as i64 == nat_mode.base_score(),
            "diagnostic_categories": diag_counts,
        }
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}
