use std::collections::HashMap;
use std::env;

mod pzc_cli;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use image::RgbaImage;
use playless_assets::TextureData;
use playless_audio::anchor::ClockAnchorSlot;
use playless_audio::mixer::{AudioCommand, AudioMixer, HitsoundBank};
use playless_audio::{
    NativeAudioEngine, PcmBuffer, decode_bytes, decode_file, default_output_sample_rate,
    generate_metronome_track,
};
use playless_core::{
    AudioPllClock, CalibrationConfig, ClockProvider, HostTime, ManualClock, MusicTime, RealDuration,
};
use playless_draw::{FontId as DrawFontId, ShaderId as DrawShaderId, TextureId as DrawTextureId};
use playless_gameplay::{ReplayFile, ReplayHeader, compute_chart_hash};
use playless_input::{
    InputDeviceId, KeyCode as InputKeyCode, PointerId, PointerPhase, RawInputEvent, RawInputKind,
};
use playless_mode_api::{AspectPolicy, GameMode, ViewportMetrics};
use playless_mode_phigros::rpe_compat::{
    BackgroundStyle, BundleLoadOptions, PhigrosConfig, PhigrosMode, RpeBundle, apply_bundle_assets,
    hitsound_clip_specs,
};
use playless_mode_phigros::{
    CUSTOM_HITSOUND_BASE, ChartFlip, PhigrosAssetSink, PhigrosResourcePack, apply_resource_pack,
};
use playless_platform_headless::HeadlessRenderer;
use playless_render::wgpu;
use playless_render::{
    FontId, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, ShaderId, TextureId,
    webgpu_safe_limits,
};
use playless_runtime::{HitsoundMode, Session, SessionAction, SessionPhase};
use playless_ui::{Overlay, OverlayHit, UiThemeId};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

fn print_usage() {
    eprintln!(
        "playless-cli {}\nUsage:\n  \
         playless-cli --version | -V\n  \
         playless-cli check-chart <path> [--chart-id <id>] [--require-assets]\n  \
         playless-cli inspect-package <path.pzp>\n  \
         playless-cli verify-package <path.pzp>\n  \
         playless-cli pack --chart <in.pzc.json> --out <out.pzp> [--id <pkg_id>] [--chart-id <id>] [--resize-max-texture <px>]\n  \
         playless-cli play-chart --chart <path> [--chart-id <id>] [--autoplay] [--challenge] [--rate <f64>] [--replay <path.pzr>] [--headless] [--disable-custom-shaders] [--respack <path>]\n  \
         playless-cli render-chart --chart <path> [--chart-id <id>] --time-ms <f64> --width <u32> --height <u32> --out <path.png> [--no-autoplay] [--challenge] [--disable-custom-shaders] [--transparent-bg] [--no-hud] [--respack <path>]\n  \
         playless-cli export-chart-video --chart <path> [--chart-id <id>] --out <path.mp4> [--fps <u32>] [--duration-secs <f64>] [--width <u32>] [--height <u32>] [--disable-custom-shaders] [--respack <path>]\n  \
         playless-cli migrate-rpe --chart <path> [--extra <path>] [--out <chart.pzc.json>] [--pzp <out.pzp>] [--resize-max-texture <px>] [--compact] [--report <path.json>]\n  \
         playless-cli diff-rpe --chart <path> [--extra <path>] [--frames <u32>]\n  \
         playless-cli play-rpe [--replay <path.pzr> [--headless]] [--practice] [--no-overlay] [--ui-theme <nocturne|protocol>] [--dpi <f32>] [--input-offset-ms <f32>] [--visual-offset-ms <f32>] [--hitsounds <off|autoplay|on>] [--hitsound-volume <f32>] [--music-volume <f32>] [--chart <path.pez|chart.json>] [--chart-entry <archive-entry>] [--extra <path>] [--audio <path>] [--respack <path>] [--aspect <auto|fill|16:9|3:2|4:3|1:1>] [--bg-blur <f32>] [--bg-luminance <f32>] [--line-thickness <f32>] [--note-scale <f32>] [--flip <none|x|y|xy>] [--no-fc-ap] [--no-hl] [--hide-subline] [--autoplay] [--challenge] [--rate <f64>]\n  \
         playless-cli render-rpe [--screen <chart|pause|scrub|countdown|result>] [--ui-theme <nocturne|protocol>] [--show-build-stamp] [--animation-ms <ms>] [--frames <count>] [--dpi <f32>] [--chart <path>] [--chart-entry <entry>] [--extra <path>] [--respack <path>] [--aspect <auto|fill|16:9|...>] [--bg-blur <f32>] [--bg-luminance <f32>] [--flip <none|x|y|xy>] [--combo-label <str>] [--hide-subline] [--no-autoplay] --time-ms <f64> --width <u32> --height <u32> --out <path>\n  \
         playless-cli benchmark-rpe-offline [--chart <path>] [--extra <path>] [--frames <u32>]\n  \
         playless-cli export-rpe-video [--chart <path>] [--chart-entry <entry>] [--extra <path>] [--respack <path>] [--aspect <auto|fill|16:9|...>] [--flip <none|x|y|xy>] --out <path.mp4> [--fps <u32>] [--duration-secs <f64>] [--width <u32>] [--height <u32>]\n  \
         playless-cli compare --a <png1> --b <png2> [--max-rmse <f64>]",
        playless_build_info::BUILD_STAMP,
    );
}

fn host_now_since(start: &Instant) -> HostTime {
    HostTime::from_nanos(start.elapsed().as_nanos().min(i64::MAX as u128) as i64)
}

fn map_winit_key(code: KeyCode) -> Option<InputKeyCode> {
    match code {
        KeyCode::KeyD => Some(InputKeyCode::KeyD),
        KeyCode::KeyF => Some(InputKeyCode::KeyF),
        KeyCode::KeyJ => Some(InputKeyCode::KeyJ),
        KeyCode::KeyK => Some(InputKeyCode::KeyK),
        _ => None,
    }
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn cmd_compare(args: &[String]) -> Result<(), String> {
    let mut path_a: Option<PathBuf> = None;
    let mut path_b: Option<PathBuf> = None;
    let mut max_rmse = 2.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--a" => path_a = Some(PathBuf::from(next_arg(args, &mut i, "--a")?)),
            "--b" => path_b = Some(PathBuf::from(next_arg(args, &mut i, "--b")?)),
            "--max-rmse" => {
                max_rmse = next_arg(args, &mut i, "--max-rmse")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --max-rmse: {e}"))?;
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    let path_a = path_a.ok_or_else(|| "--a <png1> is required".to_string())?;
    let path_b = path_b.ok_or_else(|| "--b <png2> is required".to_string())?;

    let img_a = load_rgba(&path_a)?;
    let img_b = load_rgba(&path_b)?;

    if img_a.dimensions() != img_b.dimensions() {
        return Err(format!(
            "image dimensions mismatch: {:?} vs {:?}",
            img_a.dimensions(),
            img_b.dimensions()
        ));
    }

    let (w, h) = img_a.dimensions();
    let total_pixels = (w as usize) * (h as usize);
    let raw_a = img_a.as_raw();
    let raw_b = img_b.as_raw();

    let mut sq_err_sum = 0.0_f64;
    let mut max_channel_diff = 0_u8;
    let mut diff_pixels = 0_usize;

    for (pa, pb) in raw_a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(raw_b.as_chunks::<4>().0.iter())
    {
        let mut px_diff = false;
        for c in 0..4 {
            let d = pa[c].abs_diff(pb[c]);
            if d > 0 {
                px_diff = true;
                max_channel_diff = max_channel_diff.max(d);
                sq_err_sum += (d as f64) * (d as f64);
            }
        }
        if px_diff {
            diff_pixels += 1;
        }
    }

    let total_channels = (total_pixels * 4) as f64;
    let rmse = (sq_err_sum / total_channels).sqrt();
    let diff_pct = (diff_pixels as f64 / total_pixels.max(1) as f64) * 100.0;

    println!(
        "Golden Compare ({}x{}): RMSE={:.6}, max_channel_diff={}, differing_pixels={}/{} ({:.4}%)",
        w, h, rmse, max_channel_diff, diff_pixels, total_pixels, diff_pct
    );

    if rmse > max_rmse {
        return Err(format!(
            "RMSE {:.6} exceeds allowed threshold {:.6}",
            rmse, max_rmse
        ));
    }
    Ok(())
}

fn load_rgba(path: &Path) -> Result<RgbaImage, String> {
    image::open(path)
        .map(|img| img.to_rgba8())
        .map_err(|e| format!("failed to open {}: {e}", path.display()))
}

struct WindowGpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    frame_renderer: FrameRenderer,
}

impl WindowGpu {
    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::from(window.clone()))
            .map_err(|e| format!("create_surface failed: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("request_adapter failed: {e:?}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                *f == wgpu::TextureFormat::Rgba8Unorm || *f == wgpu::TextureFormat::Bgra8Unorm
            })
            .unwrap_or(caps.formats[0]);

        let limits = webgpu_safe_limits(&adapter);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("playless_window_device"),
            required_features: REQUIRED_FEATURES,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        }))
        .map_err(|e| format!("request_device failed: {e:?}"))?;

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let frame_renderer = FrameRenderer::new(&device, &queue, format);
        Ok(Self {
            window,
            surface,
            device,
            queue,
            config,
            frame_renderer,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn present_scene(&mut self, scene: &RenderScene) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("window_scene_encoder"),
            });
        self.frame_renderer.render_scene(
            &self.device,
            &self.queue,
            &mut encoder,
            RenderTarget {
                view: &view,
                width: self.config.width,
                height: self.config.height,
            },
            scene,
        );
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
    }

    #[cfg(feature = "desktop-libav")]
    fn upload_decoded_video_frame(
        &mut self,
        id: playless_render::TextureId,
        frame: &playless_video::DecodedVideoFrame,
    ) {
        let color = playless_render::VideoColorParams {
            matrix: frame.color_space.matrix.to_u32(),
            range: frame.color_space.range.to_u32(),
        };
        match &frame.data {
            playless_video::VideoFrameData::I420 {
                y,
                u,
                v,
                y_stride,
                u_stride,
                v_stride,
            } => self.frame_renderer.update_video_i420(
                &self.device,
                &self.queue,
                id,
                frame.width,
                frame.height,
                color,
                y,
                *y_stride as u32,
                u,
                *u_stride as u32,
                v,
                *v_stride as u32,
            ),
            playless_video::VideoFrameData::Nv12 {
                y,
                uv,
                y_stride,
                uv_stride,
            } => self.frame_renderer.update_video_nv12(
                &self.device,
                &self.queue,
                id,
                frame.width,
                frame.height,
                color,
                y,
                *y_stride as u32,
                uv,
                *uv_stride as u32,
            ),
            playless_video::VideoFrameData::Rgba { rgba, stride } => {
                self.frame_renderer.update_video_rgba(
                    &self.device,
                    &self.queue,
                    id,
                    frame.width,
                    frame.height,
                    *stride as u32,
                    rgba,
                )
            }
        }
    }
}

struct FfmpegExporter {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    temp_wav: PathBuf,
}

impl FfmpegExporter {
    fn spawn(
        out_path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        sample_rate: u32,
        audio_f32: &[f32],
        temp_prefix: &str,
    ) -> Result<Self, String> {
        let temp_wav = env::temp_dir().join(format!("{temp_prefix}_{}.wav", process::id()));
        write_wav_i16(&temp_wav, sample_rate, audio_f32)?;
        let size_arg = format!("{width}x{height}");
        let fps_arg = fps.to_string();
        let mut child = Command::new("ffmpeg")
            .args([
                "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &size_arg, "-r", &fps_arg, "-i",
                "-", "-i",
            ])
            .arg(&temp_wav)
            .args([
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                "-movflags",
                "+faststart",
            ])
            .arg(out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open ffmpeg stdin".to_string())?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            temp_wav,
        })
    }

    fn write_frame(&mut self, f: u32, rgba: &[u8]) -> Result<(), String> {
        self.stdin
            .as_mut()
            .ok_or_else(|| "ffmpeg stdin is closed".to_string())?
            .write_all(rgba)
            .map_err(|e| format!("failed writing frame {f} to ffmpeg: {e}"))
    }

    fn finish(mut self) -> Result<(), String> {
        drop(self.stdin.take());
        let output = self
            .child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on ffmpeg: {e}"))?;
        let _ = fs::remove_file(&self.temp_wav);
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ffmpeg exited with {}: {stderr}", output.status));
        }
        Ok(())
    }
}

fn write_wav_i16(path: &Path, sample_rate: u32, stereo_f32: &[f32]) -> Result<(), String> {
    let data_size = (stereo_f32.len() * 2) as u32;
    let riff_size = 36 + data_size;
    let byte_rate = sample_rate * 4;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());

    for &s in stereo_f32 {
        let i = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&i.to_le_bytes());
    }
    fs::write(path, &buf).map_err(|e| format!("failed to write WAV {}: {e}", path.display()))
}

fn load_respack(path: Option<&Path>) -> Result<PhigrosResourcePack, String> {
    match path {
        Some(p) => PhigrosResourcePack::from_path(p).map_err(|e| e.0),
        None => PhigrosResourcePack::default_pack().map_err(|e| e.0),
    }
}

struct HeadlessAssetSink<'a>(&'a mut HeadlessRenderer);

impl PhigrosAssetSink for HeadlessAssetSink<'_> {
    fn register_texture(&mut self, id: DrawTextureId, tex: &TextureData) {
        self.0.register_texture(TextureId(id.0), tex);
    }

    fn register_font(&mut self, id: DrawFontId, files: Vec<Vec<u8>>) -> Result<(), String> {
        self.0.register_truetype_font(FontId(id.0), files)
    }

    fn register_shader(&mut self, id: DrawShaderId, wgsl: &str) -> Result<(), String> {
        self.0.register_post_fx_shader(ShaderId(id.0), wgsl)
    }
}

impl PhigrosAssetSink for WindowGpu {
    fn register_texture(&mut self, id: DrawTextureId, tex: &TextureData) {
        self.frame_renderer
            .register_texture(&self.device, &self.queue, TextureId(id.0), tex);
    }

    fn register_font(&mut self, id: DrawFontId, files: Vec<Vec<u8>>) -> Result<(), String> {
        self.frame_renderer
            .register_truetype_font(&self.device, &self.queue, FontId(id.0), files)
    }

    fn register_shader(&mut self, id: DrawShaderId, wgsl: &str) -> Result<(), String> {
        self.frame_renderer
            .register_post_fx_shader(&self.device, ShaderId(id.0), wgsl)
    }
}

fn apply_pack_to_sink<S: PhigrosAssetSink>(
    pack: &PhigrosResourcePack,
    sink: &mut S,
) -> Result<HashMap<String, DrawFontId>, String> {
    let report = apply_resource_pack(pack, sink)?;
    for warning in &report.warnings {
        eprintln!("Warning: {warning}");
    }
    Ok(report.named_fonts)
}

fn phigros_hitsounds_from_pack_and_bundle(
    pack: &PhigrosResourcePack,
    input: Option<&RpeBundle>,
    mode: &mut PhigrosMode,
    sr: u32,
) -> Result<Vec<PcmBuffer>, String> {
    let specs = hitsound_clip_specs(
        &pack.hitsounds,
        input.map(|bundle| &bundle.custom_hitsounds),
        &mode.chart,
    );
    mode.config.loaded_custom_hitsounds.clear();
    let max_id = specs.iter().map(|spec| spec.id).max().unwrap_or(2) as usize;
    let mut buffers = vec![PcmBuffer::empty_stereo(sr); max_id + 1];
    for spec in specs {
        let Some(bytes) = spec.bytes else {
            eprintln!(
                "Warning: custom hitsound `{}` not found in bundle; using default",
                spec.name
            );
            continue;
        };
        let ext = Path::new(&spec.name).extension().and_then(|e| e.to_str());
        match decode_bytes(bytes, ext, Some(sr)) {
            Ok(buf) => {
                if spec.id >= CUSTOM_HITSOUND_BASE {
                    mode.config.loaded_custom_hitsounds.insert(spec.id);
                }
                buffers[spec.id as usize] = buf;
            }
            Err(e) => {
                let message = format!("failed to decode hitsound `{}`: {e}", spec.name);
                if spec.id < CUSTOM_HITSOUND_BASE {
                    return Err(message);
                }
                eprintln!("Warning: {message}; using default");
            }
        }
    }
    Ok(buffers)
}

fn apply_bundle_visuals<S: PhigrosAssetSink>(
    input: &RpeBundle,
    mode: &mut PhigrosMode,
    bg_blur: f32,
    bg_luminance: f32,
    sink: &mut S,
) {
    let report = apply_bundle_assets(
        input,
        mode,
        sink,
        BackgroundStyle {
            blur: bg_blur,
            luminance: bg_luminance,
        },
    );
    for warning in report.warnings {
        eprintln!("Warning: {warning}");
    }
}

fn load_rpe_mode_and_bundle(
    chart_path: Option<&Path>,
    extra_path: Option<&Path>,
    chart_entry: Option<&str>,
    include_audio: bool,
    config: PhigrosConfig,
) -> Result<(PhigrosMode, Option<RpeBundle>), String> {
    match chart_path {
        Some(p) => {
            let input = RpeBundle::from_path(
                p,
                extra_path,
                &BundleLoadOptions {
                    chart_entry: chart_entry.map(ToString::to_string),
                    include_audio,
                },
            )
            .map_err(|e| e.0)?;
            let mode =
                PhigrosMode::from_rpe_json(&input.chart_json, input.extra_json.as_deref(), config)
                    .map_err(|e| e.0)?;
            Ok((mode, Some(input)))
        }
        None if chart_entry.is_some() => {
            Err("--chart-entry requires --chart to point to a .pez or .zip archive".to_string())
        }
        None => Ok((PhigrosMode::new_sample(config), None)),
    }
}

#[derive(Clone)]
struct RpeOptions {
    chart: Option<PathBuf>,
    chart_entry: Option<String>,
    extra: Option<PathBuf>,
    respack: Option<PathBuf>,
    aspect: AspectPolicy,
    bg_blur: f32,
    bg_luminance: f32,
    line_thickness: f32,
    note_scale: f32,
    combo_label: String,
    hide_score_subline: bool,
    fc_ap_indicator: bool,
    simultaneous_note_hint: bool,
    chart_flip: ChartFlip,
    autoplay: bool,
    challenge_mode: bool,
    rate: f64,
    ui_theme: UiThemeId,
    dpi: Option<f32>,
    input_offset_ms: f32,
    visual_offset_ms: f32,
    hitsound_mode: HitsoundMode,
    hitsound_volume: f32,
    music_volume: f32,
}

impl RpeOptions {
    fn new(autoplay: bool) -> Self {
        Self {
            chart: None,
            chart_entry: None,
            extra: None,
            respack: None,
            aspect: AspectPolicy::Fill,
            bg_blur: 1.0,
            bg_luminance: 0.3,
            line_thickness: 1.0,
            note_scale: 1.0,
            combo_label: "COMBO".to_string(),
            hide_score_subline: false,
            fc_ap_indicator: true,
            simultaneous_note_hint: true,
            chart_flip: ChartFlip::default(),
            autoplay,
            challenge_mode: false,
            rate: 1.0,
            ui_theme: UiThemeId::Nocturne,
            dpi: None,
            input_offset_ms: 0.0,
            visual_offset_ms: 0.0,
            hitsound_mode: HitsoundMode::On,
            hitsound_volume: 1.0,
            music_volume: 1.0,
        }
    }

    fn try_parse(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        let flag = args[*i].clone();
        match flag.as_str() {
            "--chart" => self.chart = Some(PathBuf::from(next_arg(args, i, "--chart")?)),
            "--chart-entry" => self.chart_entry = Some(next_arg(args, i, "--chart-entry")?),
            "--extra" => self.extra = Some(PathBuf::from(next_arg(args, i, "--extra")?)),
            "--respack" => self.respack = Some(PathBuf::from(next_arg(args, i, "--respack")?)),
            "--aspect" => self.aspect = AspectPolicy::parse(&next_arg(args, i, "--aspect")?)?,
            "--bg-blur" => {
                self.bg_blur = next_arg(args, i, "--bg-blur")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --bg-blur: {e}"))?;
            }
            "--bg-luminance" => {
                self.bg_luminance = next_arg(args, i, "--bg-luminance")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --bg-luminance: {e}"))?;
            }
            "--line-thickness" => {
                self.line_thickness = next_arg(args, i, "--line-thickness")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --line-thickness: {e}"))?;
            }
            "--note-scale" => {
                self.note_scale = next_arg(args, i, "--note-scale")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --note-scale: {e}"))?;
            }
            "--combo-label" => self.combo_label = next_arg(args, i, "--combo-label")?,
            "--hide-subline" => self.hide_score_subline = true,
            "--show-subline" => self.hide_score_subline = false,
            "--no-fc-ap" => self.fc_ap_indicator = false,
            "--no-hl" => self.simultaneous_note_hint = false,
            "--flip" => self.chart_flip = ChartFlip::parse(&next_arg(args, i, "--flip")?)?,
            "--autoplay" => self.autoplay = true,
            "--no-autoplay" => self.autoplay = false,
            "--challenge" => self.challenge_mode = true,
            "--rate" => {
                self.rate = next_arg(args, i, "--rate")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --rate: {e}"))?
                    .clamp(0.25, 4.0);
            }
            "--ui-theme" => {
                self.ui_theme = next_arg(args, i, "--ui-theme")?.parse::<UiThemeId>()?;
            }
            "--dpi" => {
                self.dpi = Some(
                    next_arg(args, i, "--dpi")?
                        .parse::<f32>()
                        .map_err(|e| format!("invalid --dpi: {e}"))?
                        .clamp(72.0, 640.0),
                );
            }
            "--input-offset-ms" => {
                self.input_offset_ms = next_arg(args, i, "--input-offset-ms")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --input-offset-ms: {e}"))?
                    .clamp(-500.0, 500.0);
            }
            "--visual-offset-ms" => {
                self.visual_offset_ms = next_arg(args, i, "--visual-offset-ms")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --visual-offset-ms: {e}"))?
                    .clamp(-500.0, 500.0);
            }
            "--hitsounds" => {
                self.hitsound_mode = next_arg(args, i, "--hitsounds")?.parse::<HitsoundMode>()?;
            }
            "--hitsound-volume" => {
                self.hitsound_volume = next_arg(args, i, "--hitsound-volume")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --hitsound-volume: {e}"))?
                    .clamp(0.0, 2.0);
            }
            "--music-volume" => {
                self.music_volume = next_arg(args, i, "--music-volume")?
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --music-volume: {e}"))?
                    .clamp(0.0, 2.0);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn to_config(&self, named_fonts: HashMap<String, DrawFontId>) -> PhigrosConfig {
        let mut cfg = PhigrosConfig {
            autoplay: self.autoplay,
            challenge_mode: self.challenge_mode,
            aspect_policy: self.aspect,
            note_scale: self.note_scale,
            combo_label: self.combo_label.clone(),
            hide_score_subline: self.hide_score_subline,
            line_thickness: self.line_thickness,
            fc_ap_indicator: self.fc_ap_indicator,
            simultaneous_note_hint: self.simultaneous_note_hint,
            chart_flip: self.chart_flip,
            named_fonts,
            ..Default::default()
        };
        if let Some(dpi) = self.dpi {
            cfg.dpi = dpi;
        }
        cfg
    }
}

fn parse_rpe_args<F>(
    args: &[String],
    opts: &mut RpeOptions,
    mut parse_extra: F,
) -> Result<(), String>
where
    F: FnMut(&[String], &mut usize) -> Result<bool, String>,
{
    let mut i = 0;
    while i < args.len() {
        if opts.try_parse(args, &mut i)? {
            i += 1;
            continue;
        }
        if parse_extra(args, &mut i)? {
            i += 1;
            continue;
        }
        return Err(format!("unknown flag: {}", args[i]));
    }
    Ok(())
}

fn cmd_render_rpe_test(args: &[String]) -> Result<(), String> {
    let mut opts = RpeOptions::new(true);
    let mut screen = "chart".to_string();
    let mut animation_ms = None;
    let mut animation_frames = 1u32;
    let mut practice = false;
    let mut show_build_stamp = false;
    let mut time_ms = 1250.0_f64;
    let mut width = 640_u32;
    let mut height = 360_u32;
    let mut out: Option<PathBuf> = None;

    parse_rpe_args(args, &mut opts, |args, i| match args[*i].as_str() {
        "--animation-ms" => {
            animation_ms = Some(
                next_arg(args, i, "--animation-ms")?
                    .parse::<u32>()
                    .map_err(|e| e.to_string())?,
            );
            Ok(true)
        }
        "--frames" => {
            animation_frames = next_arg(args, i, "--frames")?
                .parse::<u32>()
                .map_err(|e| e.to_string())?
                .max(1);
            Ok(true)
        }
        "--practice" => {
            practice = true;
            Ok(true)
        }
        "--show-build-stamp" => {
            show_build_stamp = true;
            Ok(true)
        }
        "--screen" => {
            screen = next_arg(args, i, "--screen")?;
            if !matches!(
                screen.as_str(),
                "chart" | "pause" | "scrub" | "countdown" | "result"
            ) {
                return Err("expected chart, pause, scrub, countdown or result".into());
            }
            Ok(true)
        }
        "--time-ms" => {
            time_ms = next_arg(args, i, "--time-ms")?
                .parse::<f64>()
                .map_err(|e| format!("invalid --time-ms: {e}"))?;
            Ok(true)
        }
        "--width" => {
            width = next_arg(args, i, "--width")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --width: {e}"))?;
            Ok(true)
        }
        "--height" => {
            height = next_arg(args, i, "--height")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --height: {e}"))?;
            Ok(true)
        }
        "--out" => {
            out = Some(PathBuf::from(next_arg(args, i, "--out")?));
            Ok(true)
        }
        _ => Ok(false),
    })?;

    let out_path = out.ok_or_else(|| "--out <path> is required".to_string())?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create output dir: {e}"))?;
    }

    let pack = load_respack(opts.respack.as_deref())?;
    let mut renderer = HeadlessRenderer::new()?;
    let pack_named_fonts = apply_pack_to_sink(&pack, &mut HeadlessAssetSink(&mut renderer))?;
    let mut cfg = opts.to_config(pack_named_fonts);
    cfg.skin = pack.skin_metrics();
    let (mut mode, bundle) = load_rpe_mode_and_bundle(
        opts.chart.as_deref(),
        opts.extra.as_deref(),
        opts.chart_entry.as_deref(),
        matches!(screen.as_str(), "pause" | "scrub"),
        cfg,
    )?;
    if let Some(input) = &bundle {
        apply_bundle_visuals(
            input,
            &mut mode,
            opts.bg_blur,
            opts.bg_luminance,
            &mut HeadlessAssetSink(&mut renderer),
        );
    }

    let mut overlay = Overlay::default();
    overlay.set_theme(opts.ui_theme);
    if show_build_stamp {
        overlay.set_build_stamp(playless_build_info::overlay_stamp().map(str::to_owned));
    }
    if let Some((name, bytes)) = bundle.and_then(|b| b.audio)
        && let Ok(pcm) = decode_bytes(
            bytes,
            Path::new(&name).extension().and_then(|ext| ext.to_str()),
            None,
        )
    {
        overlay.set_song(&pcm.samples, pcm.channels as usize);
    }
    if screen == "result" {
        let clips = playless_mode_phigros::rpe_compat::apply_ending_assets(
            &pack,
            &mut HeadlessAssetSink(&mut renderer),
            &mut mode,
        );
        for clip in clips {
            if Some(clip.id) == mode.config.ending.music
                && let Ok(pcm) = decode_bytes(
                    clip.bytes.unwrap_or_default(),
                    Path::new(&clip.name)
                        .extension()
                        .and_then(|ext| ext.to_str()),
                    None,
                )
            {
                overlay.set_ending(&pcm.samples, pcm.channels as usize, pcm.sample_rate);
            }
        }
    }
    let vp = ViewportMetrics::from_physical(width, height);
    let mut session = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    session.set_practice(practice);
    if screen == "chart" {
        session.evaluate_offline(MusicTime::from_millis_f64(time_ms), vp);
    } else {
        if screen == "result" {
            time_ms = session.mode().finish_sec() * 1000. + 1.;
        } else {
            session.set_stop_on_finish(false);
        }
        session.play();
        session
            .clock_mut()
            .set_time(MusicTime::from_millis_f64(time_ms));
        session.tick(HostTime::ZERO, &[], vp);
        if screen != "result" {
            session.pause();
            if screen == "countdown" {
                // Carry the actual settled pause menu into the first frames of resume.
                overlay.present(&session, vp);
                session.dispatch(SessionAction::Resume, HostTime::ZERO);
            }
        }
        overlay.present_at(&session, vp, HostTime::ZERO);
        if screen == "scrub" {
            overlay.present_at(&session, vp, HostTime::from_millis(1800));
            if !overlay.begin_at_progress(&session, 0) {
                return Err("Scrubbing requires autoplay or --practice".into());
            }
        }
    }
    let score = session.mode().score();
    let combo = session.mode().combo();

    let base_ms = if screen == "scrub" { 1800 } else { 0 };
    let start = base_ms
        + animation_ms.unwrap_or(if animation_frames > 1 || screen == "countdown" {
            0
        } else {
            1800
        });
    for index in 0..animation_frames {
        let now =
            HostTime::from_nanos(start as i64 * 1_000_000 + index as i64 * 1_000_000_000 / 60);
        if screen == "countdown" {
            session.tick(now, &[], vp);
        }
        let scene = RenderScene::from_frame_packet(overlay.present_at(&session, vp, now));
        let rgba = renderer.render_scene_rgba(&scene, width, height)?;
        let img = RgbaImage::from_raw(width, height, rgba)
            .ok_or_else(|| "pixel buffer size mismatch".to_string())?;
        let path = if animation_frames == 1 {
            out_path.clone()
        } else {
            let stem = out_path.file_stem().unwrap_or_default().to_string_lossy();
            out_path.with_file_name(format!("{stem}-{index:04}.png"))
        };
        img.save(&path)
            .map_err(|e| format!("failed to save PNG {}: {e}", path.display()))?;
    }
    println!(
        "Rendered Phigros RPE {}x{} at {:.2}ms (score={}, combo={}) -> {}",
        width,
        height,
        time_ms,
        score,
        combo,
        out_path.display()
    );
    Ok(())
}

fn cmd_benchmark_rpe_offline(args: &[String]) -> Result<(), String> {
    let mut opts = RpeOptions::new(true);
    let mut frames = 60_u32;
    parse_rpe_args(args, &mut opts, |args, i| match args[*i].as_str() {
        "--frames" => {
            frames = next_arg(args, i, "--frames")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --frames: {e}"))?
                .max(4);
            Ok(true)
        }
        _ => Ok(false),
    })?;

    let pack = load_respack(opts.respack.as_deref())?;
    let mut renderer = HeadlessRenderer::new()?;
    let pack_named_fonts = apply_pack_to_sink(&pack, &mut HeadlessAssetSink(&mut renderer))?;

    let (width, height) = (640_u32, 360_u32);
    let vp = ViewportMetrics::from_physical(width, height);
    let mut cfg = opts.to_config(pack_named_fonts);
    cfg.skin = pack.skin_metrics();
    let (mut seq_mode, bundle) = load_rpe_mode_and_bundle(
        opts.chart.as_deref(),
        opts.extra.as_deref(),
        opts.chart_entry.as_deref(),
        false,
        cfg.clone(),
    )?;
    let (mut seek_mode, _) = load_rpe_mode_and_bundle(
        opts.chart.as_deref(),
        opts.extra.as_deref(),
        opts.chart_entry.as_deref(),
        false,
        cfg,
    )?;
    if let Some(input) = &bundle {
        apply_bundle_visuals(
            input,
            &mut seq_mode,
            opts.bg_blur,
            opts.bg_luminance,
            &mut HeadlessAssetSink(&mut renderer),
        );
        seek_mode.config = seq_mode.config.clone();
    }
    let mut seq_session = Session::new(
        seq_mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    let mut seek_session = Session::new(
        seek_mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );

    let step_ms = 50.0_f64;
    let t0 = Instant::now();
    let mut sequential_frames = Vec::with_capacity(frames as usize);

    for f in 0..frames {
        let t = MusicTime::from_millis_f64(f as f64 * step_ms);
        let scene = {
            let pkt = seq_session.evaluate_offline(t, vp);
            RenderScene::from_frame_packet(pkt)
        };
        sequential_frames.push(renderer.render_scene_rgba(&scene, width, height)?);
    }
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);

    let mut mismatches = 0_usize;
    // Visit every sample exactly once, jumping between non-adjacent positions.
    let mut order: Vec<_> = (0..frames).collect();
    let mut seed = 0x31a7_u32;
    for i in (1..order.len()).rev() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        order.swap(i, seed as usize % (i + 1));
    }
    for f in order {
        let t = MusicTime::from_millis_f64(f as f64 * step_ms);
        let scene = {
            let pkt = seek_session.evaluate_offline(t, vp);
            RenderScene::from_frame_packet(pkt)
        };
        let rgba = renderer.render_scene_rgba(&scene, width, height)?;
        if rgba != sequential_frames[f as usize] {
            mismatches += 1;
        }
    }

    println!(
        "RPE Offline Seek Equivalence: {frames}/{frames} frames ({:.1} fps), mismatches={mismatches}",
        frames as f64 / elapsed
    );
    if mismatches > 0 {
        return Err(format!(
            "RPE offline seek mismatch: {mismatches} frame(s) differed"
        ));
    }
    println!("BIT-FOR-BIT RPE OFFLINE DETERMINISM PASSED.");
    Ok(())
}

fn cmd_export_rpe_video(args: &[String]) -> Result<(), String> {
    let mut opts = RpeOptions::new(true);
    let mut out: Option<PathBuf> = None;
    let mut fps = 30_u32;
    let mut duration_secs = 3.0_f64;
    let mut width = 640_u32;
    let mut height = 360_u32;

    parse_rpe_args(args, &mut opts, |args, i| match args[*i].as_str() {
        "--out" => {
            out = Some(PathBuf::from(next_arg(args, i, "--out")?));
            Ok(true)
        }
        "--fps" => {
            fps = next_arg(args, i, "--fps")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --fps: {e}"))?;
            Ok(true)
        }
        "--duration-secs" => {
            duration_secs = next_arg(args, i, "--duration-secs")?
                .parse::<f64>()
                .map_err(|e| format!("invalid --duration-secs: {e}"))?;
            Ok(true)
        }
        "--width" => {
            width = next_arg(args, i, "--width")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --width: {e}"))?;
            Ok(true)
        }
        "--height" => {
            height = next_arg(args, i, "--height")?
                .parse::<u32>()
                .map_err(|e| format!("invalid --height: {e}"))?;
            Ok(true)
        }
        _ => Ok(false),
    })?;
    opts.autoplay = true;
    opts.hide_score_subline = true;

    let out_path = out.ok_or_else(|| "--out <path.mp4> is required".to_string())?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create output dir: {e}"))?;
    }

    let pack = load_respack(opts.respack.as_deref())?;
    let mut renderer = HeadlessRenderer::new()?;
    let pack_named_fonts = apply_pack_to_sink(&pack, &mut HeadlessAssetSink(&mut renderer))?;

    let total_frames = (duration_secs * fps as f64).round().max(1.0) as u32;
    let sr = 48_000_u32;
    let mut cfg = opts.to_config(pack_named_fonts);
    cfg.skin = pack.skin_metrics();
    let (mut mode, bundle) = load_rpe_mode_and_bundle(
        opts.chart.as_deref(),
        opts.extra.as_deref(),
        opts.chart_entry.as_deref(),
        true,
        cfg,
    )?;
    if let Some(input) = &bundle {
        apply_bundle_visuals(
            input,
            &mut mode,
            opts.bg_blur,
            opts.bg_luminance,
            &mut HeadlessAssetSink(&mut renderer),
        );
    }
    let vp = ViewportMetrics::from_physical(width, height);

    // Open deterministic FFmpeg CLI decoders deduplicated by normalized video path.
    use playless_video::VideoFrameSource;
    struct ExportVideoTrack {
        decoder_idx: usize,
        start_sec: f64,
        duration_sec: Option<f64>,
    }
    let mut export_decoders: Vec<(playless_draw::TextureId, playless_video::backend_ffmpeg_cli::FfmpegCliDecoder)> = Vec::new();
    let mut decoder_by_path: HashMap<String, usize> = HashMap::new();
    let mut export_tracks: Vec<Option<ExportVideoTrack>> = Vec::with_capacity(mode.chart.videos.len());
    mode.config.video_states.clear();
    if let Some(input) = &bundle {
        for v in &mode.chart.videos {
            let key = v.path.to_ascii_lowercase();
            let d_idx = if let Some(&existing) = decoder_by_path.get(&key) {
                Some(existing)
            } else if let Some(src) = input.video_sources.get(&v.path)
                && let Some(local_path) = src.local_path()
            {
                match playless_video::backend_ffmpeg_cli::FfmpegCliDecoder::open_for_export(
                    local_path,
                    Some(fps as f64),
                ) {
                    Ok(dec) => {
                        let slot = playless_draw::TextureId(
                            playless_mode_phigros::PhigrosTextureSlots::VIDEO_BASE
                                + export_decoders.len() as u32,
                        );
                        let idx = export_decoders.len();
                        export_decoders.push((slot, dec));
                        decoder_by_path.insert(key, idx);
                        Some(idx)
                    }
                    Err(e) => {
                        eprintln!("Warning: video `{}` skipped in export: {e}", v.path);
                        None
                    }
                }
            } else {
                eprintln!("Warning: video `{}` not found in bundle", v.path);
                None
            };
            if let Some(idx) = d_idx {
                let (tid, ref dec) = export_decoders[idx];
                let m = dec.metadata();
                mode.config.video_states.push(
                    playless_mode_phigros::rpe_compat::VideoRuntimeMeta {
                        texture_id: tid,
                        source_size: [m.width, m.height],
                        duration_sec: m.duration_sec,
                        ready: true,
                    },
                );
                export_tracks.push(Some(ExportVideoTrack {
                    decoder_idx: idx,
                    start_sec: v.start_sec,
                    duration_sec: m.duration_sec,
                }));
            } else {
                mode.config
                    .video_states
                    .push(playless_mode_phigros::rpe_compat::VideoRuntimeMeta::default());
                export_tracks.push(None);
            }
        }
    }

    let bgm = Arc::new(match bundle.as_ref().and_then(|b| b.audio.as_ref()) {
        Some((name, bytes)) => {
            let ext = Path::new(name).extension().and_then(|e| e.to_str());
            decode_bytes(bytes.clone(), ext, Some(sr))
                .map_err(|e| format!("failed to decode bundled audio `{name}`: {e}"))?
        }
        None => generate_metronome_track(
            mode.timeline(),
            RealDuration::from_secs_f64(duration_secs + 1.0),
            sr,
        ),
    });
    let hs = phigros_hitsounds_from_pack_and_bundle(&pack, bundle.as_ref(), &mut mode, sr)?;
    let mut bank = HitsoundBank::default();
    let hs_ids: Vec<u32> = hs.into_iter().map(|b| bank.push(Arc::new(b))).collect();
    let (mut cmd_tx, cmd_rx) = rtrb::RingBuffer::new(4096);
    let slot = Arc::new(ClockAnchorSlot::new());
    let mut mixer = AudioMixer::new(sr, bgm, bank, cmd_rx, slot);

    let offset_sec = mode.chart.meta.offset_ms / 1000.0;
    let offset_ns = (mode.chart.meta.offset_ms * 1_000_000.0).round() as i64;

    for n in &mode.chart.notes {
        let hit_audio_sec = n.hit_time_sec + offset_sec;
        if !n.is_fake && (0.0..=duration_secs).contains(&hit_audio_sec) {
            let hs_idx = playless_mode_phigros::rpe_compat::judge::hitsound_id_for_note(
                &mode.chart,
                n,
                &mode.config.loaded_custom_hitsounds,
            ) as usize;
            let sid = hs_ids.get(hs_idx).copied().unwrap_or(hs_ids[0]);
            let _ = cmd_tx.push(AudioCommand::ScheduleHitsound {
                id: sid,
                music_time: MusicTime::from_secs_f64(hit_audio_sec),
                gain: 0.75,
            });
        }
    }
    let _ = cmd_tx.push(AudioCommand::Play);

    let total_audio_frames = ((duration_secs * sr as f64).ceil() as usize).max(1);
    let mut audio_f32 = vec![0.0_f32; total_audio_frames * 2];
    mixer.render_frames(&mut audio_f32, 2, HostTime::ZERO);

    let mut exporter = FfmpegExporter::spawn(
        &out_path,
        width,
        height,
        fps,
        sr,
        &audio_f32,
        "playless_rpe_export",
    )?;

    let mut session = Session::new(
        mode,
        ManualClock::new(MusicTime::ZERO),
        CalibrationConfig::default(),
    );
    session.set_stop_on_finish(false);
    session.play();
    let step_ns = 1_000_000_000_i64 / fps.max(1) as i64;

    let mut decoder_last_pts: Vec<Option<f64>> = vec![None; export_decoders.len()];
    for f in 0..total_frames {
        let t = MusicTime::from_nanos(f as i64 * step_ns - offset_ns);
        let chart_sec = t.as_secs_f64();
        let mut decoded_this_frame = vec![false; export_decoders.len()];
        for track in export_tracks.iter().flatten() {
            if decoded_this_frame[track.decoder_idx] {
                continue;
            }
            if chart_sec < 0.0
                || chart_sec < track.start_sec
                || track
                    .duration_sec
                    .is_some_and(|d| chart_sec >= track.start_sec + d)
            {
                continue;
            }
            decoded_this_frame[track.decoder_idx] = true;
            let (tid, ref mut dec) = export_decoders[track.decoder_idx];
            if let Ok(Some(frame)) = dec.wait_frame_at(chart_sec - track.start_sec) {
                let is_new = decoder_last_pts[track.decoder_idx]
                    .is_none_or(|prev| (prev - frame.pts_sec).abs() > 1e-6);
                if is_new {
                    decoder_last_pts[track.decoder_idx] = Some(frame.pts_sec);
                    let color = playless_render::VideoColorParams {
                        matrix: frame.color_space.matrix.to_u32(),
                        range: frame.color_space.range.to_u32(),
                    };
                    match &frame.data {
                        playless_video::VideoFrameData::I420 {
                            y,
                            u,
                            v,
                            y_stride,
                            u_stride,
                            v_stride,
                        } => {
                            renderer.update_video_i420(
                                playless_render::TextureId(tid.0),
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
                        playless_video::VideoFrameData::Nv12 {
                            y,
                            uv,
                            y_stride,
                            uv_stride,
                        } => {
                            renderer.update_video_nv12(
                                playless_render::TextureId(tid.0),
                                frame.width,
                                frame.height,
                                color,
                                y,
                                *y_stride as u32,
                                uv,
                                *uv_stride as u32,
                            );
                        }
                        playless_video::VideoFrameData::Rgba { rgba, stride } => {
                            renderer.update_video_rgba(
                                playless_render::TextureId(tid.0),
                                frame.width,
                                frame.height,
                                *stride as u32,
                                rgba,
                            );
                        }
                    }
                }
            }
        }
        session.clock_mut().set_time(t);
        session.tick(HostTime::ZERO, &[], vp);
        let scene = RenderScene::from_frame_packet(session.frame_packet());
        let rgba = renderer.render_scene_rgba(&scene, width, height)?;
        exporter.write_frame(f, &rgba)?;
    }
    exporter.finish()?;
    drop(export_decoders);
    drop(bundle);

    let meta = fs::metadata(&out_path).map_err(|e| format!("stat failed: {e}"))?;
    println!(
        "Exported RPE {} frames ({}x{} @ {}fps, {} bytes) -> {}",
        total_frames,
        width,
        height,
        fps,
        meta.len(),
        out_path.display()
    );
    Ok(())
}

struct DesktopVideoPlayer {
    #[cfg(feature = "desktop-libav")]
    decoders: Vec<(
        playless_draw::TextureId,
        playless_video::backend_libav::LibavDecoder,
    )>,
    #[cfg(feature = "desktop-libav")]
    tracks: Vec<Option<DesktopVideoTrack>>,
    _bundle_keepalive: Option<RpeBundle>,
}

#[cfg(feature = "desktop-libav")]
struct DesktopVideoTrack {
    decoder_idx: usize,
    start_sec: f64,
    duration_sec: Option<f64>,
}

impl DesktopVideoPlayer {
    fn from_bundle(mode: &mut PhigrosMode, bundle: Option<RpeBundle>) -> Self {
        mode.config.video_states.clear();
        #[cfg(feature = "desktop-libav")]
        {
            use playless_video::VideoFrameSource;
            let mut decoders: Vec<(
                playless_draw::TextureId,
                playless_video::backend_libav::LibavDecoder,
            )> = Vec::new();
            let mut by_path: HashMap<String, usize> = HashMap::new();
            let mut tracks = Vec::with_capacity(mode.chart.videos.len());
            if let Some(input) = &bundle {
                for v in &mode.chart.videos {
                    let key = v.path.to_ascii_lowercase();
                    let d_idx = if let Some(&existing) = by_path.get(&key) {
                        Some(existing)
                    } else if let Some(src) = input.video_sources.get(&v.path)
                        && let Some(local_path) = src.local_path()
                    {
                        match playless_video::backend_libav::LibavDecoder::open(local_path) {
                            Ok(dec) => {
                                let tid = playless_draw::TextureId(
                                    playless_mode_phigros::PhigrosTextureSlots::VIDEO_BASE
                                        + decoders.len() as u32,
                                );
                                let idx = decoders.len();
                                decoders.push((tid, dec));
                                by_path.insert(key, idx);
                                Some(idx)
                            }
                            Err(e) => {
                                eprintln!(
                                    "Warning: video `{}` disabled on desktop (libav unavailable): {e}",
                                    v.path
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };
                    if let Some(idx) = d_idx {
                        let (tid, ref dec) = decoders[idx];
                        let m = dec.metadata();
                        mode.config.video_states.push(
                            playless_mode_phigros::rpe_compat::VideoRuntimeMeta {
                                texture_id: tid,
                                source_size: [m.width, m.height],
                                duration_sec: m.duration_sec,
                                ready: true,
                            });
                        tracks.push(Some(DesktopVideoTrack {
                            decoder_idx: idx,
                            start_sec: v.start_sec,
                            duration_sec: m.duration_sec,
                        }));
                    } else {
                        mode.config
                            .video_states
                            .push(playless_mode_phigros::rpe_compat::VideoRuntimeMeta::default());
                        tracks.push(None);
                    }
                }
            }
            Self {
                decoders,
                tracks,
                _bundle_keepalive: bundle,
            }
        }
        #[cfg(not(feature = "desktop-libav"))]
        {
            if !mode.chart.videos.is_empty() {
                eprintln!(
                    "Warning: {} chart video(s) skipped; rebuild playless-cli with `--features desktop-libav` and deploy the LGPL playless_video_libav shim for live desktop video.",
                    mode.chart.videos.len()
                );
            }
            Self {
                _bundle_keepalive: bundle,
            }
        }
    }

    fn reset(&mut self) {
        #[cfg(feature = "desktop-libav")]
        {
            use playless_video::VideoFrameSource;
            for (_, dec) in &mut self.decoders {
                dec.reset();
            }
        }
    }

    fn sync_and_upload(&mut self, chart_sec: f64, rate: f64, playing: bool, gpu: &mut WindowGpu) {
        #[cfg(feature = "desktop-libav")]
        {
            use playless_video::VideoFrameSource;
            let mut touched = vec![false; self.decoders.len()];
            for track in self.tracks.iter().flatten() {
                if touched[track.decoder_idx] {
                    continue;
                }
                let in_window = chart_sec >= 0.0
                    && chart_sec >= track.start_sec
                    && track
                        .duration_sec
                        .is_none_or(|d| chart_sec < track.start_sec + d);
                let rel = if in_window {
                    chart_sec - track.start_sec
                } else if chart_sec < track.start_sec {
                    -1.0 // pre-start standby
                } else {
                    continue;
                };
                touched[track.decoder_idx] = true;
                let (tid, ref mut dec) = self.decoders[track.decoder_idx];
                dec.request_time(rel, rate, playing);
                if let Some(frame) = dec.poll_frame() {
                    gpu.upload_decoded_video_frame(playless_render::TextureId(tid.0), &frame);
                }
            }
        }
        #[cfg(not(feature = "desktop-libav"))]
        {
            let _ = (chart_sec, rate, playing, gpu);
        }
    }
}

struct PlayRpeState {
    gpu: WindowGpu,
    _audio: Option<NativeAudioEngine>,
    session: Session<PhigrosMode, AudioPllClock>,
    videos: DesktopVideoPlayer,
    start_instant: Instant,
    mouse_down: bool,
    pending_inputs: Vec<RawInputEvent>,
    cursor_pos: [f32; 2],
    last_score: u32,
    overlay: Overlay,
    exiting: Option<HostTime>,
}

impl PlayRpeState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        window: Arc<Window>,
        chart: Option<&Path>,
        chart_entry: Option<&str>,
        extra: Option<&Path>,
        audio_path: Option<&Path>,
        replay: Option<ReplayFile>,
        respack: Option<&Path>,
        mut cfg: PhigrosConfig,
        rate: f64,
        bg_blur: f32,
        bg_luminance: f32,
        overlay_enabled: bool,
        practice: bool,
        ui_theme: UiThemeId,
        dpi_override: Option<f32>,
        input_offset_ms: f32,
        visual_offset_ms: f32,
        hitsound_mode: HitsoundMode,
        hitsound_volume: f32,
        music_volume: f32,
    ) -> Result<Self, String> {
        let mut gpu = WindowGpu::new(window)?;
        let pack = load_respack(respack)?;
        let pack_named_fonts = apply_pack_to_sink(&pack, &mut gpu)?;
        let window_scale = gpu.window.scale_factor() as f32;
        cfg.dpi = dpi_override.unwrap_or_else(|| (96.0 * window_scale).clamp(72.0, 640.0));
        cfg.skin = pack.skin_metrics();
        cfg.named_fonts = pack_named_fonts;

        let start_instant = Instant::now();
        let (mut mode, mut bundle) =
            load_rpe_mode_and_bundle(chart, extra, chart_entry, audio_path.is_none(), cfg)?;
        if let Some(file) = &replay {
            validate_replay(&mode, bundle.as_ref(), file)?;
        }
        if let Some(input) = &bundle {
            apply_bundle_visuals(input, &mut mode, bg_blur, bg_luminance, &mut gpu);
        }
        let bundled_audio = bundle.as_mut().and_then(|b| b.audio.take());
        let videos = DesktopVideoPlayer::from_bundle(&mut mode, bundle);
        let sr = default_output_sample_rate().unwrap_or(48_000);
        let mut hitsounds =
            phigros_hitsounds_from_pack_and_bundle(&pack, videos._bundle_keepalive.as_ref(), &mut mode, sr)?;
        let mut overlay = Overlay::default();
        overlay.enabled = overlay_enabled;
        overlay.set_theme(ui_theme);
        overlay.set_build_stamp(playless_build_info::overlay_stamp().map(str::to_owned));
        if overlay_enabled {
            for clip in
                playless_mode_phigros::rpe_compat::apply_ending_assets(&pack, &mut gpu, &mut mode)
            {
                let ext = Path::new(&clip.name).extension().and_then(|e| e.to_str());
                let buffer = decode_bytes(clip.bytes.unwrap_or_default(), ext, Some(sr))
                    .unwrap_or_else(|e| {
                        eprintln!("Warning: cannot decode ending music: {e}");
                        PcmBuffer::empty_stereo(sr)
                    });
                if mode.config.ending.music == Some(clip.id) {
                    overlay.set_ending(
                        &buffer.samples,
                        buffer.channels as usize,
                        buffer.sample_rate,
                    );
                }
                let slot = clip.id as usize;
                if hitsounds.len() <= slot {
                    hitsounds.resize_with(slot + 1, || PcmBuffer::empty_stereo(sr));
                }
                hitsounds[slot] = buffer;
            }
        }

        let bgm = match audio_path {
            Some(p) => decode_file(p, Some(sr)).map_err(|e| e.0)?,
            None => match bundled_audio {
                Some((name, bytes)) => {
                    let extension = Path::new(&name).extension().and_then(|ext| ext.to_str());
                    decode_bytes(bytes, extension, Some(sr))
                        .map_err(|e| format!("failed to decode bundled audio `{name}`: {e}"))?
                }
                None => generate_metronome_track(
                    mode.timeline(),
                    RealDuration::from_secs_f64(mode.duration_sec() + 2.0),
                    sr,
                ),
            },
        };

        if overlay.enabled {
            overlay.set_song(&bgm.samples, bgm.channels as usize);
        }
        let chart_offset = RealDuration::from_secs_f64(-mode.chart.meta.offset_ms / 1000.0);
        let input_offset = RealDuration::from_secs_f64(input_offset_ms as f64 / 1000.0);
        let visual_offset = RealDuration::from_secs_f64(visual_offset_ms as f64 / 1000.0);
        let (audio, cal, audio_handle) =
            match NativeAudioEngine::start(bgm, hitsounds, start_instant) {
                Ok((engine, handle)) => {
                    let cal = CalibrationConfig {
                        chart_offset,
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
                        chart_offset,
                        input_offset,
                        visual_offset,
                        ..Default::default()
                    };
                    (None, cal, None)
                }
            };

        let initial_latency = cal.audio_latency;
        let mut session = Session::new(mode, AudioPllClock::new(MusicTime::ZERO), cal);
        session.set_clock_snap_threshold(AudioPllClock::adaptive_snap_threshold(initial_latency));
        if let Some(handle) = audio_handle {
            session.attach_audio(handle.command_tx, handle.anchor_slot);
        }
        session.set_hitsound_mode(hitsound_mode);
        session.set_hitsound_volume(hitsound_volume);
        session.set_music_volume(music_volume);
        if let Some(file) = replay {
            apply_replay_header_to_mode(session.mode_mut(), &file.header, dpi_override.is_some());
            session.load_replay(file).map_err(|e| e.0)?;
        } else {
            session.set_rate(rate);
        }
        let resume_countdown = !session.mode().config.autoplay && overlay_enabled;
        session.set_resume_countdown(resume_countdown);
        session.set_practice(practice);
        session.play();

        println!(
            "Phigros RPE Controls: Click/Swipe or [D F J K] = hit | [Space] = Play/Pause | \
             [Left/Right] = Seek ±500ms | [A] = Toggle Autoplay | [R] = Retry | [Esc] = Quit"
        );

        Ok(Self {
            gpu,
            _audio: audio,
            session,
            videos,
            start_instant,
            mouse_down: false,
            pending_inputs: Vec::new(),
            cursor_pos: [0.0, 0.0],
            last_score: 0,
            overlay,
            exiting: None,
        })
    }

    fn action(&mut self, action: SessionAction, event_loop: &ActiveEventLoop) {
        self.pending_inputs.clear();
        self.mouse_down = false;
        self.overlay.cancel_drag();
        let fade_exit = self.overlay.enabled
            && matches!(
                self.session.phase(),
                SessionPhase::Paused | SessionPhase::Finished
            );
        self.session.dispatch(action, self.host_now());
        if action == SessionAction::Retry {
            self.videos.reset();
        }
        if action == SessionAction::Exit {
            if fade_exit {
                self.exiting = Some(self.host_now() + RealDuration::from_millis(210));
            } else {
                event_loop.exit();
            }
        }
    }

    fn host_now(&self) -> HostTime {
        host_now_since(&self.start_instant)
    }
}

struct PlayRpeApp {
    chart: Option<PathBuf>,
    chart_entry: Option<String>,
    extra: Option<PathBuf>,
    audio: Option<PathBuf>,
    replay: Option<ReplayFile>,
    respack: Option<PathBuf>,
    cfg: PhigrosConfig,
    rate: f64,
    bg_blur: f32,
    bg_luminance: f32,
    state: Option<PlayRpeState>,
    overlay_enabled: bool,
    practice: bool,
    ui_theme: UiThemeId,
    dpi_override: Option<f32>,
    input_offset_ms: f32,
    visual_offset_ms: f32,
    hitsound_mode: HitsoundMode,
    hitsound_volume: f32,
    music_volume: f32,
}

impl ApplicationHandler for PlayRpeApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("playless — Phigros RPE Player")
                .with_inner_size(LogicalSize::new(960, 540));
            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .expect("failed to create play-rpe window"),
            );
            self.state = Some(
                PlayRpeState::new(
                    window,
                    self.chart.as_deref(),
                    self.chart_entry.as_deref(),
                    self.extra.as_deref(),
                    self.audio.as_deref(),
                    self.replay.take(),
                    self.respack.as_deref(),
                    self.cfg.clone(),
                    self.rate,
                    self.bg_blur,
                    self.bg_luminance,
                    self.overlay_enabled,
                    self.practice,
                    self.ui_theme,
                    self.dpi_override,
                    self.input_offset_ms,
                    self.visual_offset_ms,
                    self.hitsound_mode,
                    self.hitsound_volume,
                    self.music_volume,
                )
                .expect("failed to initialize play-rpe"),
            );
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if let Some(until) = state.exiting {
            if state.host_now() >= until {
                event_loop.exit();
                return;
            }
            if !matches!(
                event,
                WindowEvent::RedrawRequested | WindowEvent::CloseRequested
            ) {
                return;
            }
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.gpu.resize(size.width, size.height),
            WindowEvent::Focused(false) if state.overlay.dragging() => state.overlay.cancel_drag(),
            WindowEvent::Focused(false)
                if state.session.is_playing()
                    || state.session.phase() == SessionPhase::Countdown =>
            {
                state.action(SessionAction::Pause, event_loop);
            }
            WindowEvent::Touch(touch) => {
                let pos = [touch.location.x as f32, touch.location.y as f32];
                use winit::event::TouchPhase;
                let phase = match touch.phase {
                    TouchPhase::Started => PointerPhase::Down,
                    TouchPhase::Moved => PointerPhase::Move,
                    TouchPhase::Ended => PointerPhase::Up,
                    TouchPhase::Cancelled => PointerPhase::Cancel,
                };
                if state.overlay.dragging() {
                    if phase == PointerPhase::Move {
                        state.overlay.move_drag(touch.id, pos);
                    }
                    if matches!(phase, PointerPhase::Up | PointerPhase::Cancel) {
                        state.overlay.end_drag(
                            &mut state.session,
                            touch.id,
                            phase == PointerPhase::Cancel,
                        );
                    }
                    return;
                }
                if phase == PointerPhase::Down
                    && state.overlay.begin_drag(&state.session, touch.id, pos)
                {
                    return;
                }
                if phase == PointerPhase::Down
                    && let Some(hit) = state.overlay.press_at(&state.session, pos)
                {
                    if let OverlayHit::Action(action) = hit {
                        state.action(action, event_loop);
                    }
                    return;
                }
                if state.session.is_playing() {
                    state.pending_inputs.push(RawInputEvent {
                        device: InputDeviceId(1),
                        host_time: state.host_now(),
                        kind: RawInputKind::Pointer {
                            id: PointerId(touch.id + 2),
                            phase,
                            pos_px: pos,
                            pos_norm: [
                                pos[0] / state.gpu.config.width.max(1) as f32,
                                pos[1] / state.gpu.config.height.max(1) as f32,
                            ],
                        },
                    });
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.cursor_pos = [position.x as f32, position.y as f32];
                if state.overlay.move_drag(u64::MAX, state.cursor_pos) {
                    return;
                }
                if !state.session.is_playing() || !state.mouse_down {
                    return;
                }
                let now = state.host_now();
                let w = state.gpu.config.width.max(1) as f32;
                let h = state.gpu.config.height.max(1) as f32;
                state.pending_inputs.push(RawInputEvent {
                    device: InputDeviceId(0),
                    host_time: now,
                    kind: RawInputKind::Pointer {
                        id: PointerId(1),
                        phase: PointerPhase::Move,
                        pos_px: state.cursor_pos,
                        pos_norm: [state.cursor_pos[0] / w, state.cursor_pos[1] / h],
                    },
                });
            }
            WindowEvent::MouseInput {
                state: btn_state,
                button: MouseButton::Left,
                ..
            } => {
                state.mouse_down = btn_state == ElementState::Pressed;
                if !state.mouse_down && state.overlay.end_drag(&mut state.session, u64::MAX, false)
                {
                    return;
                }
                if state.mouse_down
                    && state
                        .overlay
                        .begin_drag(&state.session, u64::MAX, state.cursor_pos)
                {
                    return;
                }
                if state.mouse_down
                    && let Some(hit) = state.overlay.press_at(&state.session, state.cursor_pos)
                {
                    if let OverlayHit::Action(action) = hit {
                        state.action(action, event_loop);
                    }
                    return;
                }
                if !state.session.is_playing() {
                    return;
                }
                let now = state.host_now();
                let w = state.gpu.config.width.max(1) as f32;
                let h = state.gpu.config.height.max(1) as f32;
                let phase = match btn_state {
                    ElementState::Pressed => PointerPhase::Down,
                    ElementState::Released => PointerPhase::Up,
                };
                state.pending_inputs.push(RawInputEvent {
                    device: InputDeviceId(0),
                    host_time: now,
                    kind: RawInputKind::Pointer {
                        id: PointerId(1),
                        phase,
                        pos_px: state.cursor_pos,
                        pos_norm: [state.cursor_pos[0] / w, state.cursor_pos[1] / h],
                    },
                });
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let now = state.host_now();
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if let Some(mapped) = map_winit_key(code) {
                        if !event.repeat && state.session.is_playing() {
                            state.pending_inputs.push(RawInputEvent {
                                device: InputDeviceId(0),
                                host_time: now,
                                kind: RawInputKind::Key {
                                    code: mapped,
                                    pressed,
                                },
                            });
                        }
                        return;
                    }
                    if !pressed || event.repeat {
                        return;
                    }
                    match code {
                        KeyCode::Escape if state.overlay.dragging() => state.overlay.cancel_drag(),
                        KeyCode::Escape if state.overlay.scrub_previewing() => {
                            state.overlay.show_menu();
                        }
                        KeyCode::Escape => state.action(SessionAction::Exit, event_loop),
                        KeyCode::Space | KeyCode::Enter => {
                            state.action(state.session.toggle_action(), event_loop)
                        }
                        KeyCode::KeyR => state.action(SessionAction::Retry, event_loop),
                        KeyCode::ArrowLeft | KeyCode::ArrowRight
                            if state.session.can_seek() && !state.overlay.dragging() =>
                        {
                            let cur = state.session.clock().clone().sample(now).audio_time;
                            let delta = RealDuration::from_millis(500);
                            let target = (if code == KeyCode::ArrowLeft {
                                cur - delta
                            } else {
                                cur + delta
                            })
                            .max(MusicTime::ZERO);
                            state.pending_inputs.clear();
                            state.mouse_down = false;
                            let vp = ViewportMetrics::from_physical(
                                state.gpu.config.width,
                                state.gpu.config.height,
                            )
                            .with_scale_factor(state.gpu.window.scale_factor() as f32);
                            state.session.seek_with_viewport(target, vp);
                        }
                        KeyCode::KeyA
                            if !state.session.is_finished()
                                && !state.session.is_replay_active() =>
                        {
                            let next = !state.session.mode().config.autoplay;
                            state.session.mode_mut().set_autoplay(next);
                            let resume_countdown = !next && state.overlay.enabled;
                            state.session.set_resume_countdown(resume_countdown);
                            println!("Autoplay: {next}");
                        }
                        KeyCode::BracketLeft | KeyCode::BracketRight => {
                            let delta = if code == KeyCode::BracketLeft {
                                -0.25
                            } else {
                                0.25
                            };
                            let next_rate = (state.session.rate() + delta).clamp(0.25, 4.0);
                            state.session.set_rate(next_rate);
                            println!("Playback rate: {:.2}x", next_rate);
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(audio) = &state._audio {
                    let measured = audio.estimated_latency();
                    let mut cal = state.session.calibration();
                    if (cal.audio_latency.as_nanos() - measured.as_nanos()).abs() > 500_000 {
                        cal.audio_latency = measured;
                        state.session.set_calibration(cal);
                        state.session.set_clock_snap_threshold(
                            AudioPllClock::adaptive_snap_threshold(measured),
                        );
                    }
                }
                let now = state.host_now();
                let vp =
                    ViewportMetrics::from_physical(state.gpu.config.width, state.gpu.config.height)
                        .with_scale_factor(state.gpu.window.scale_factor() as f32);
                let inputs = std::mem::take(&mut state.pending_inputs);
                let tick = state.session.tick(now, &inputs, vp);
                state.videos.sync_and_upload(
                    state.session.render_time().as_secs_f64(),
                    state.session.rate(),
                    state.session.is_playing(),
                    &mut state.gpu,
                );
                if tick.finished
                    && let Some(result) = state.session.result()
                {
                    println!(
                        "{} | {} | {:.2}% | Max combo {}",
                        result.grade,
                        result.score,
                        result.accuracy * 100.,
                        result.max_combo
                    );
                }

                let score = state.session.mode().score();
                if score != state.last_score {
                    state.last_score = score;
                    let (p, g, b, m) = state.session.mode().counts();
                    println!(
                        "Score {:07} | Acc {:.2}% | Combo {} | P/G/B/M {}/{}/{}/{}",
                        score,
                        state.session.mode().accuracy() * 100.0,
                        state.session.mode().combo(),
                        p,
                        g,
                        b,
                        m
                    );
                }

                let scene = RenderScene::from_frame_packet(state.overlay.present_at(
                    &state.session,
                    vp,
                    now,
                ));
                state.gpu.present_scene(&scene);
                state.gpu.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.gpu.window.request_redraw();
        }
    }
}

fn aspect_policy_from_code(code: u32) -> AspectPolicy {
    match code {
        1 => AspectPolicy::FixedAspect(16.0 / 9.0),
        2 => AspectPolicy::FixedAspect(3.0 / 2.0),
        3 => AspectPolicy::FixedAspect(4.0 / 3.0),
        4 => AspectPolicy::FixedAspect(1.0),
        _ => AspectPolicy::Fill,
    }
}

fn apply_replay_header_to_mode(
    mode: &mut PhigrosMode,
    header: &ReplayHeader,
    dpi_overridden: bool,
) {
    if !dpi_overridden && let Some(replay_dpi) = header.dpi {
        let clamped = replay_dpi.clamp(72.0, 640.0);
        mode.config.dpi = clamped;
        mode.judge.dpi = clamped;
    }
    mode.set_challenge_mode(header.challenge_mode);
    mode.config.chart_flip = ChartFlip::from_mask(header.flip_mask);
    mode.set_aspect_policy(aspect_policy_from_code(header.aspect_mode));
}

fn validate_replay(
    mode: &PhigrosMode,
    bundle: Option<&RpeBundle>,
    file: &ReplayFile,
) -> Result<(), String> {
    let input = bundle.ok_or("--replay requires --chart")?;
    file.validate_for(mode, compute_chart_hash(input.chart_json.as_bytes()))
        .map_err(|e| e.0)?;
    Ok(())
}

/// Run the normal desktop session, including chart offset, replay projection,
/// the frame builder and result transition, without opening a window or audio.
fn check_rpe_replay(opts: &RpeOptions, file: ReplayFile) -> Result<(), String> {
    let (mode, bundle) = load_rpe_mode_and_bundle(
        opts.chart.as_deref(),
        opts.extra.as_deref(),
        opts.chart_entry.as_deref(),
        false,
        opts.to_config(HashMap::new()),
    )?;
    validate_replay(&mode, bundle.as_ref(), &file)?;
    let calibration = CalibrationConfig {
        chart_offset: RealDuration::from_secs_f64(-mode.chart.meta.offset_ms / 1000.0),
        ..Default::default()
    };
    let end = mode.finish_sec() + mode.chart.meta.offset_ms / 1000.0;
    let mut session = Session::new(mode, ManualClock::new(MusicTime::ZERO), calibration);
    apply_replay_header_to_mode(session.mode_mut(), &file.header, opts.dpi.is_some());
    let [vp_w, vp_h] = file.header.viewport_px.unwrap_or([960, 540]);
    session.load_replay(file).map_err(|e| e.0)?;
    session.play();
    let viewport = ViewportMetrics::from_physical(vp_w.max(1), vp_h.max(1));
    let step = session.rate() / 60.0;
    for frame in 0..=((end / step).ceil() as u64 + 1) {
        session
            .clock_mut()
            .set_time(MusicTime::from_secs_f64(frame as f64 * step));
        let tick = session.tick(HostTime::from_secs_f64(frame as f64 / 60.0), &[], viewport);
        if tick.finished {
            let result = session.mode().play_result();
            println!(
                "{}",
                serde_json::to_string(&result).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
    }
    Err("Replay ended before results were available".into())
}

fn cmd_play_rpe(args: &[String]) -> Result<(), String> {
    let mut opts = RpeOptions::new(false);
    let mut audio: Option<PathBuf> = None;
    let mut replay = None;
    let mut headless = false;
    let mut overlay_enabled = true;
    let mut practice = false;
    parse_rpe_args(args, &mut opts, |args, i| match args[*i].as_str() {
        "--headless" => {
            headless = true;
            Ok(true)
        }
        "--replay" => {
            let path = next_arg(args, i, "--replay")?;
            let data =
                std::fs::read(&path).map_err(|e| format!("Cannot read replay {path}: {e}"))?;
            replay = Some(ReplayFile::decode_bytes(&data).map_err(|e| e.0)?);
            Ok(true)
        }
        "--practice" => {
            practice = true;
            Ok(true)
        }
        "--no-overlay" => {
            overlay_enabled = false;
            Ok(true)
        }
        "--audio" => {
            audio = Some(PathBuf::from(next_arg(args, i, "--audio")?));
            Ok(true)
        }
        _ => Ok(false),
    })?;

    if replay.is_some() && (opts.chart.is_none() || opts.autoplay) {
        return Err("--replay requires --chart and manual judgement".into());
    }
    if headless {
        return check_rpe_replay(&opts, replay.ok_or("--headless requires --replay")?);
    }
    let event_loop = EventLoop::new().map_err(|e| format!("event loop error: {e}"))?;
    let mut app = PlayRpeApp {
        chart: opts.chart.clone(),
        chart_entry: opts.chart_entry.clone(),
        extra: opts.extra.clone(),
        audio,
        replay,
        respack: opts.respack.clone(),
        cfg: opts.to_config(HashMap::new()),
        rate: opts.rate,
        bg_blur: opts.bg_blur,
        bg_luminance: opts.bg_luminance,
        state: None,
        overlay_enabled,
        practice,
        ui_theme: opts.ui_theme,
        dpi_override: opts.dpi,
        input_offset_ms: opts.input_offset_ms,
        visual_offset_ms: opts.visual_offset_ms,
        hitsound_mode: opts.hitsound_mode,
        hitsound_volume: opts.hitsound_volume,
        music_volume: opts.music_volume,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("play-rpe run error: {e}"))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let res = match args[0].as_str() {
        "compare" => cmd_compare(&args[1..]),
        "play-rpe" => cmd_play_rpe(&args[1..]),
        "render-rpe" | "render-rpe-test" => cmd_render_rpe_test(&args[1..]),
        "benchmark-rpe-offline" => cmd_benchmark_rpe_offline(&args[1..]),
        "export-rpe-video" => cmd_export_rpe_video(&args[1..]),
        "check-chart" => pzc_cli::cmd_check_chart(&args[1..]),
        "inspect-package" => pzc_cli::cmd_inspect_package(&args[1..]),
        "verify-package" => pzc_cli::cmd_verify_package(&args[1..]),
        "pack" => pzc_cli::cmd_pack(&args[1..]),
        "play-chart" => pzc_cli::cmd_play_chart(&args[1..]),
        "render-chart" => pzc_cli::cmd_render_chart(&args[1..]),
        "export-chart-video" => pzc_cli::cmd_export_chart_video(&args[1..]),
        "migrate-rpe" => pzc_cli::cmd_migrate_rpe(&args[1..]),
        "diff-rpe" => pzc_cli::cmd_diff_rpe(&args[1..]),
        "-V" | "--version" | "version" => {
            println!("playless-cli {}", playless_build_info::BUILD_STAMP);
            Ok(())
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}")),
    };

    if let Err(err) = res {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
