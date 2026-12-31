use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

mod pzc_cli;

use image::RgbaImage;
use playless_assets::TextureData;
use playless_core::HostTime;
use playless_draw::{FontId as DrawFontId, ShaderId as DrawShaderId, TextureId as DrawTextureId};
use playless_mode_phigros::{PhigrosAssetSink, PhigrosResourcePack, apply_resource_pack};
use playless_platform_headless::HeadlessRenderer;
use playless_render::wgpu;
use playless_render::{
    FontId, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, ShaderId, TextureId,
    webgpu_safe_limits,
};
use winit::window::Window;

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
         playless-cli bench-chart --chart <path> [--chart-id <id>] [--mode cpu|gpu|readback] [--start-secs <f64>] [--duration-secs <f64>] [--fps <u32>] [--width <u32>] [--height <u32>] [--disable-custom-shaders] [--respack <path>] [--dump-dir <dir>] [--dump-every <u32>]\n  \
         playless-cli migrate-rpe --chart <path> [--extra <path>] [--out <chart.pzc.json>] [--pzp <out.pzp>] [--resize-max-texture <px>] [--compact] [--report <path.json>]\n  \
         playless-cli compare --a <png1> --b <png2> [--max-rmse <f64>]",
        playless_build_info::BUILD_STAMP,
    );
}

fn host_now_since(start: &Instant) -> HostTime {
    HostTime::from_nanos(start.elapsed().as_nanos().min(i64::MAX as u128) as i64)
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
}

struct FfmpegExporter {
    child: std::process::Child,
    frame_tx: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    recycle_rx: std::sync::mpsc::Receiver<Vec<u8>>,
    writer_thread: Option<std::thread::JoinHandle<Result<(), String>>>,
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
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open ffmpeg stdin".to_string())?;
        let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4);
        let (recycle_tx, recycle_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(6);
        let writer_thread = std::thread::Builder::new()
            .name("playless-ffmpeg-writer".to_string())
            .spawn(move || -> Result<(), String> {
                let mut frame_idx = 0u64;
                while let Ok(buf) = frame_rx.recv() {
                    stdin
                        .write_all(&buf)
                        .map_err(|e| format!("failed writing frame {frame_idx} to ffmpeg: {e}"))?;
                    frame_idx += 1;
                    let _ = recycle_tx.try_send(buf);
                }
                Ok(())
            })
            .map_err(|e| format!("failed to spawn ffmpeg writer thread: {e}"))?;
        Ok(Self {
            child,
            frame_tx: Some(frame_tx),
            recycle_rx,
            writer_thread: Some(writer_thread),
            temp_wav,
        })
    }

    fn take_recycled_buf(&self) -> Option<Vec<u8>> {
        self.recycle_rx.try_recv().ok()
    }

    fn write_frame_owned(&mut self, f: u32, rgba: Vec<u8>) -> Result<(), String> {
        self.frame_tx
            .as_ref()
            .ok_or_else(|| "ffmpeg writer channel is closed".to_string())?
            .send(rgba)
            .map_err(|e| format!("failed queuing frame {f} to ffmpeg writer: {e}"))
    }

    fn finish(mut self) -> Result<(), String> {
        drop(self.frame_tx.take());
        let writer_res = if let Some(handle) = self.writer_thread.take() {
            handle
                .join()
                .map_err(|_| "ffmpeg writer thread panicked".to_string())?
        } else {
            Ok(())
        };
        let output = self
            .child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on ffmpeg: {e}"))?;
        let _ = fs::remove_file(&self.temp_wav);
        writer_res?;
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

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let res = match args[0].as_str() {
        "compare" => cmd_compare(&args[1..]),
        "check-chart" => pzc_cli::cmd_check_chart(&args[1..]),
        "inspect-package" => pzc_cli::cmd_inspect_package(&args[1..]),
        "verify-package" => pzc_cli::cmd_verify_package(&args[1..]),
        "pack" => pzc_cli::cmd_pack(&args[1..]),
        "play-chart" => pzc_cli::cmd_play_chart(&args[1..]),
        "render-chart" => pzc_cli::cmd_render_chart(&args[1..]),
        "export-chart-video" => pzc_cli::cmd_export_chart_video(&args[1..]),
        "bench-chart" => pzc_cli::cmd_bench_chart(&args[1..]),
        "migrate-rpe" => pzc_cli::cmd_migrate_rpe(&args[1..]),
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
