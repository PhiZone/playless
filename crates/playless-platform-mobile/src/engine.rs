use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
#[cfg(target_os = "android")]
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

use playless_assets::TextureData;
use playless_audio::decode_bytes;
use playless_audio::pcm::{PcmBuffer, generate_metronome_track};
use playless_audio::{AudioError, NativeAudioEngine, default_output_sample_rate};
use playless_core::{
    AudioPllClock, CalibrationConfig, Continuity, HostTime, MusicTime, RealDuration,
};
use playless_draw::{FontId as DrawFontId, ShaderId as DrawShaderId, TextureId as DrawTextureId};
use playless_gameplay::compute_chart_hash;
use playless_input::{InputDeviceId, PointerId, PointerPhase, RawInputEvent, RawInputKind};
use playless_mode_api::{AspectPolicy, GameMode, ViewportMetrics};
use playless_mode_phigros::rpe_compat::{
    BackgroundStyle, BundleLoadOptions, HitsoundClipSpec, PhigrosConfig, PhigrosMode, RpeBundle,
    VideoRuntimeMeta, apply_background_texture, apply_bundle_assets, apply_ending_assets,
    hitsound_clip_specs,
};
use playless_mode_phigros::{
    CUSTOM_HITSOUND_BASE, ChartFlip, PhigrosAssetSink, PhigrosResourcePack, PhigrosTextureSlots,
    apply_resource_pack,
};
use playless_render::wgpu;
use playless_render::{
    FontId, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, ShaderId, TextureId,
    VideoColorParams, webgpu_safe_limits,
};
use playless_runtime::{HitsoundMode, Session, SessionAction, SessionPhase};
use playless_ui::{Overlay, OverlayHit, UiThemeId};
#[cfg(target_os = "android")]
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

const FALLBACK_SAMPLE_RATE: u32 = 48_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MobileTouchEvent {
    pub pointer_id: u64,
    pub phase: u32,
    pub x_px: f32,
    pub y_px: f32,
    pub event_time_ns: i64,
    pub now_ns: i64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MobileConfig {
    pub autoplay: bool,
    pub practice: bool,
    pub challenge_mode: bool,
    pub overlay_enabled: bool,
    pub fc_ap_indicator: bool,
    pub simultaneous_note_hint: bool,
    pub hide_score_subline: bool,
    pub flip_mask: u8,
    pub aspect_mode: u32,
    pub ui_theme: u32,
    pub rate: f64,
    pub bg_blur: f32,
    pub bg_luminance: f32,
    pub note_scale: f32,
    pub line_thickness: f32,
    pub input_offset_ms: f32,
    pub visual_offset_ms: f32,
    pub dpi: f32,
    pub hitsound_mode: u32,
    pub hitsound_volume: f32,
    pub music_volume: f32,
}

impl Default for MobileConfig {
    fn default() -> Self {
        Self {
            autoplay: false,
            practice: false,
            challenge_mode: false,
            overlay_enabled: true,
            fc_ap_indicator: true,
            simultaneous_note_hint: true,
            hide_score_subline: false,
            flip_mask: 0,
            aspect_mode: 0,
            ui_theme: UiThemeId::Nocturne.to_u32(),
            rate: 1.0,
            bg_blur: 1.0,
            bg_luminance: 0.3,
            note_scale: 1.0,
            line_thickness: 1.0,
            input_offset_ms: 0.0,
            visual_offset_ms: 0.0,
            dpi: 96.0,
            hitsound_mode: HitsoundMode::On.to_u32(),
            hitsound_volume: 1.0,
            music_volume: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MobileTelemetry {
    pub phase: u32,
    pub score: u32,
    pub display_score: u32,
    pub combo: u32,
    pub max_combo: u32,
    pub perfect: u32,
    pub good: u32,
    pub bad: u32,
    pub miss: u32,
    pub media_ms: f64,
    pub transport_ms: f64,
    pub duration_ms: f64,
    pub beat: f64,
    pub bpm: f64,
    pub accuracy: f64,
    pub std_dev_ms: f64,
    pub rate: f64,
    pub playing: bool,
    pub can_seek: bool,
    pub is_dragging: bool,
    pub finished: bool,
    pub exit_requested: bool,
}

struct GpuAssetSink<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    renderer: &'a mut FrameRenderer,
}

impl PhigrosAssetSink for GpuAssetSink<'_> {
    fn register_texture(&mut self, id: DrawTextureId, tex: &TextureData) {
        self.renderer
            .register_texture(self.device, self.queue, TextureId(id.0), tex);
    }

    fn register_font(&mut self, id: FontIdAlias, files: Vec<Vec<u8>>) -> Result<(), String> {
        self.renderer
            .register_truetype_font(self.device, self.queue, FontId(id.0), files)
    }

    fn register_shader(&mut self, id: ShaderIdAlias, wgsl: &str) -> Result<(), String> {
        self.renderer
            .register_post_fx_shader(self.device, ShaderId(id.0), wgsl)
    }
}

type FontIdAlias = DrawFontId;
type ShaderIdAlias = DrawShaderId;

struct NoopAssetSink;

impl PhigrosAssetSink for NoopAssetSink {
    fn register_texture(&mut self, _id: DrawTextureId, _tex: &TextureData) {}

    fn register_font(&mut self, _id: DrawFontId, _files: Vec<Vec<u8>>) -> Result<(), String> {
        Ok(())
    }

    fn register_shader(&mut self, _id: DrawShaderId, _wgsl: &str) -> Result<(), String> {
        Ok(())
    }
}

/// Optional platform window guard held on Android to match `ANativeWindow_acquire/release`.
#[cfg(target_os = "android")]
struct OwnedSurfaceHandle {
    _window: ndk::native_window::NativeWindow,
}

#[cfg(not(target_os = "android"))]
struct OwnedSurfaceHandle;

#[cfg_attr(
    not(any(target_os = "ios", target_os = "macos", target_os = "android")),
    allow(dead_code)
)]
struct ActiveGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: FrameRenderer,
    format: wgpu::TextureFormat,
}

#[cfg_attr(
    not(any(target_os = "ios", target_os = "macos", target_os = "android")),
    allow(dead_code)
)]
struct AttachedSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    _owner: Option<OwnedSurfaceHandle>,
}

#[cfg_attr(
    not(any(target_os = "ios", target_os = "macos", target_os = "android")),
    allow(dead_code)
)]
struct MobileGpu {
    instance: wgpu::Instance,
    active: Option<ActiveGpu>,
    surface: Option<AttachedSurface>,
    width: u32,
    height: u32,
    scale_factor: f32,
    safe_area: [f32; 4],
}

impl MobileGpu {
    fn new() -> Self {
        Self {
            instance: wgpu::Instance::new(
                wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            ),
            active: None,
            surface: None,
            width: 1280,
            height: 720,
            scale_factor: 1.0,
            safe_area: [0.0; 4],
        }
    }

    fn detach_surface(&mut self) {
        self.surface = None;
    }

    /// Attaches a raw surface target, creating the GPU device & `FrameRenderer`
    /// if needed or reusing them if compatible. Returns `Ok(true)` when a new
    /// `FrameRenderer` was constructed and needs pack/bundle GPU assets uploaded.
    #[cfg_attr(
        not(any(target_os = "ios", target_os = "macos", target_os = "android")),
        allow(dead_code)
    )]
    fn attach_surface_target(
        &mut self,
        target: wgpu::SurfaceTargetUnsafe,
        owner: Option<OwnedSurfaceHandle>,
        width: u32,
        height: u32,
        scale_factor: f32,
    ) -> Result<bool, String> {
        self.detach_surface();
        self.width = width.max(1);
        self.height = height.max(1);
        self.scale_factor = scale_factor.max(0.1);

        let surface = unsafe { self.instance.create_surface_unsafe(target) }
            .map_err(|e| format!("create_surface_unsafe failed: {e}"))?;

        let adapter =
            pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|e| format!("request_adapter failed: {e:?}"))?;

        let caps = surface.get_capabilities(&adapter);
        if caps.formats.is_empty() {
            return Err("surface reported zero supported formats".to_string());
        }
        let preferred_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                *f == wgpu::TextureFormat::Bgra8Unorm || *f == wgpu::TextureFormat::Rgba8Unorm
            })
            .unwrap_or(caps.formats[0]);

        let needs_new_device = match &self.active {
            Some(gpu) => !caps.formats.contains(&gpu.format),
            None => true,
        };

        let (format, created_renderer) = if needs_new_device {
            let limits = webgpu_safe_limits(&adapter);
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("playless_mobile_device"),
                    required_features: REQUIRED_FEATURES,
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    ..Default::default()
                }))
                .map_err(|e| format!("request_device failed: {e:?}"))?;

            let renderer = FrameRenderer::new(&device, &queue, preferred_format);
            self.active = Some(ActiveGpu {
                device,
                queue,
                renderer,
                format: preferred_format,
            });
            (preferred_format, true)
        } else {
            let fmt = self.active.as_ref().expect("checked above").format;
            (fmt, false)
        };

        let gpu = self.active.as_ref().expect("active gpu initialized");
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
            .unwrap_or(caps.alpha_modes[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: self.width,
            height: self.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);
        self.surface = Some(AttachedSurface {
            surface,
            config,
            _owner: owner,
        });

        Ok(created_renderer)
    }

    fn resize(&mut self, width: u32, height: u32, scale_factor: f32, safe_area: [f32; 4]) {
        self.scale_factor = scale_factor.max(0.1);
        self.safe_area = safe_area;
        if width > 0 && height > 0 {
            self.width = width;
            self.height = height;
            if let (Some(gpu), Some(surf)) = (self.active.as_ref(), self.surface.as_mut())
                && (surf.config.width != width || surf.config.height != height)
            {
                surf.config.width = width;
                surf.config.height = height;
                surf.surface.configure(&gpu.device, &surf.config);
            }
        }
    }

    fn viewport(&self) -> ViewportMetrics {
        let mut vp = ViewportMetrics::from_physical(self.width, self.height)
            .with_scale_factor(self.scale_factor);
        vp.safe_area_px = self.safe_area;
        vp
    }

    fn present_scene(&mut self, scene: &RenderScene) {
        let (Some(gpu), Some(surf)) = (self.active.as_mut(), self.surface.as_mut()) else {
            return;
        };
        let frame = match surf.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surf.surface.configure(&gpu.device, &surf.config);
                match surf.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    _ => return,
                }
            }
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("playless_mobile_scene_encoder"),
            });
        gpu.renderer.render_scene(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            RenderTarget {
                view: &view,
                width: surf.config.width,
                height: surf.config.height,
            },
            scene,
        );
        gpu.queue.submit(Some(encoder.finish()));
        gpu.queue.present(frame);
    }
}

struct MobileVideoSlot {
    texture_id: u32,
    path: String,
    local_path: String,
    meta: VideoRuntimeMeta,
    track_indices: Vec<usize>,
}

pub struct MobileEngine {
    gpu: MobileGpu,
    audio: Option<NativeAudioEngine>,
    sample_rate: u32,
    audio_latency_override_ms: Option<f32>,
    display_latency_ms: f32,
    session: Session<PhigrosMode, AudioPllClock>,
    overlay: Overlay,
    start_instant: Instant,
    platform_clock_offset_ns: Option<i64>,
    pending_inputs: Vec<RawInputEvent>,
    config: MobileConfig,
    pack: PhigrosResourcePack,
    pack_named_fonts: HashMap<String, DrawFontId>,
    bundle: Option<RpeBundle>,
    raw_bg: Option<TextureData>,
    bgm_pcm: Option<Arc<PcmBuffer>>,
    video_cache_dir: Option<PathBuf>,
    video_generation: u64,
    video_seek_seq: u64,
    video_slots: Vec<MobileVideoSlot>,
    exit_requested: bool,
    last_error: String,
}

impl MobileEngine {
    pub fn new() -> Result<Self, String> {
        let pack =
            PhigrosResourcePack::default_pack().map_err(|e| format!("default pack failed: {e}"))?;
        let config = MobileConfig::default();
        let start_instant = Instant::now();
        let gpu = MobileGpu::new();
        let sample_rate = default_output_sample_rate().unwrap_or(FALLBACK_SAMPLE_RATE);

        let mut engine = Self {
            gpu,
            audio: None,
            sample_rate,
            audio_latency_override_ms: None,
            display_latency_ms: 0.0,
            session: Session::new(
                PhigrosMode::new_sample(PhigrosConfig {
                    skin: pack.skin_metrics(),
                    ..Default::default()
                }),
                AudioPllClock::new(MusicTime::ZERO),
                CalibrationConfig::default(),
            ),
            overlay: Overlay::default(),
            start_instant,
            platform_clock_offset_ns: None,
            pending_inputs: Vec::new(),
            config,
            pack,
            pack_named_fonts: HashMap::new(),
            bundle: None,
            raw_bg: None,
            bgm_pcm: None,
            video_cache_dir: None,
            video_generation: 0,
            video_seek_seq: 0,
            video_slots: Vec::new(),
            exit_requested: false,
            last_error: String::new(),
        };
        engine.install_mode(None)?;
        Ok(engine)
    }

    pub fn last_error(&self) -> &str {
        &self.last_error
    }

    pub fn set_last_error(&mut self, err: impl Into<String>) {
        self.last_error = err.into();
    }

    pub fn clear_last_error(&mut self) {
        self.last_error.clear();
    }

    pub fn chart_meta_json(&self) -> String {
        let meta = self.session.mode().chart_meta();
        serde_json::json!({
            "title": meta.name,
            "composer": meta.composer,
            "charter": meta.charter,
            "level": meta.level,
            "pack_name": self.pack.meta.name,
            "diagnostics": self.session.mode().chart.diagnostics,
        })
        .to_string()
    }

    #[cfg(any(target_os = "ios", target_os = "macos"))]
    pub fn attach_metal_layer(
        &mut self,
        ca_metal_layer: *mut c_void,
        width: u32,
        height: u32,
        scale_factor: f32,
    ) -> Result<(), String> {
        if ca_metal_layer.is_null() {
            return Err("ca_metal_layer pointer is null".to_string());
        }
        let target = wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(ca_metal_layer);
        let recreated =
            self.gpu
                .attach_surface_target(target, None, width, height, scale_factor)?;
        if recreated {
            self.upload_all_gpu_assets()?;
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "ios", target_os = "macos")))]
    pub fn attach_metal_layer(
        &mut self,
        _ca_metal_layer: *mut c_void,
        _width: u32,
        _height: u32,
        _scale_factor: f32,
    ) -> Result<(), String> {
        Err("CoreAnimationLayer is only supported on Apple platforms".to_string())
    }

    #[cfg(target_os = "android")]
    pub fn attach_android_window(
        &mut self,
        a_native_window: *mut c_void,
        width: u32,
        height: u32,
        scale_factor: f32,
    ) -> Result<(), String> {
        let ptr = NonNull::new(a_native_window)
            .ok_or_else(|| "ANativeWindow pointer is null".to_string())?;
        // Acquire a reference so the window outlives the wgpu::Surface reliably.
        let owned_window = unsafe { ndk::native_window::NativeWindow::clone_from_ptr(ptr.cast()) };
        let handle = RawWindowHandle::AndroidNdk(raw_window_handle::AndroidNdkWindowHandle::new(
            owned_window.ptr().cast(),
        ));
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::Android(
                raw_window_handle::AndroidDisplayHandle::new(),
            )),
            raw_window_handle: handle,
        };
        let recreated = self.gpu.attach_surface_target(
            target,
            Some(OwnedSurfaceHandle {
                _window: owned_window,
            }),
            width,
            height,
            scale_factor,
        )?;
        if recreated {
            self.upload_all_gpu_assets()?;
        }
        Ok(())
    }

    #[cfg(not(target_os = "android"))]
    pub fn attach_android_window(
        &mut self,
        _a_native_window: *mut c_void,
        _width: u32,
        _height: u32,
        _scale_factor: f32,
    ) -> Result<(), String> {
        Err("ANativeWindow surface is only supported on Android".to_string())
    }

    pub fn detach_surface(&mut self) {
        self.gpu.detach_surface();
    }

    pub fn resize(&mut self, width: u32, height: u32, scale_factor: f32, safe_area: [f32; 4]) {
        self.gpu.resize(width, height, scale_factor, safe_area);
    }

    pub fn load_sample_chart(&mut self) -> Result<(), String> {
        self.bundle = None;
        self.raw_bg = None;
        self.bgm_pcm = None;
        self.install_mode(None)
    }

    pub fn set_video_cache_dir(&mut self, dir: impl Into<PathBuf>) {
        let path = dir.into();
        if !path.as_os_str().is_empty() {
            self.video_cache_dir = Some(path);
        }
    }

    pub fn video_manifest_json(&self) -> String {
        let videos: Vec<serde_json::Value> = self
            .video_slots
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                let first_start = slot
                    .track_indices
                    .first()
                    .and_then(|&ti| self.session.mode().chart.videos.get(ti))
                    .map(|v| v.start_sec)
                    .unwrap_or(0.0);
                serde_json::json!({
                    "index": i,
                    "texture_id": slot.texture_id,
                    "path": slot.path,
                    "local_path": slot.local_path,
                    "start_sec": first_start,
                })
            })
            .collect();
        serde_json::json!({
            "generation": self.video_generation,
            "videos": videos,
        })
        .to_string()
    }

    pub fn video_sync_state_json(&self) -> String {
        let chart_sec = self.session.render_time().as_secs_f64();
        let mode = self.session.mode();
        let videos: Vec<serde_json::Value> = self
            .video_slots
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                let mut active = false;
                let mut target_ms = 0.0_f64;
                let mut found_upcoming = false;
                for &ti in &slot.track_indices {
                    let Some(v) = mode.chart.videos.get(ti) else {
                        continue;
                    };
                    let in_window = chart_sec >= 0.0
                        && chart_sec >= v.start_sec
                        && slot
                            .meta
                            .duration_sec
                            .is_none_or(|d| chart_sec < v.start_sec + d);
                    if in_window {
                        active = true;
                        target_ms = (chart_sec - v.start_sec) * 1000.0;
                        break;
                    }
                    if chart_sec < v.start_sec {
                        found_upcoming = true;
                    }
                }
                if !active && !found_upcoming && chart_sec >= 0.0 {
                    target_ms = slot.meta.duration_sec.unwrap_or(0.0) * 1000.0;
                }
                serde_json::json!({
                    "index": i,
                    "target_ms": target_ms.max(0.0),
                    "active": active,
                })
            })
            .collect();
        serde_json::json!({
            "generation": self.video_generation,
            "playing": self.session.is_playing(),
            "rate": self.session.rate(),
            "seek_seq": self.video_seek_seq,
            "videos": videos,
        })
        .to_string()
    }

    pub fn set_video_metadata(
        &mut self,
        generation: u64,
        index: u32,
        width: u32,
        height: u32,
        duration_ms: f64,
        ready: bool,
    ) {
        if generation != self.video_generation {
            return;
        }
        let Some(slot) = self.video_slots.get_mut(index as usize) else {
            return;
        };
        let dur_sec = (duration_ms.is_finite() && duration_ms > 0.0).then_some(duration_ms / 1000.0);
        slot.meta.source_size = [width, height];
        slot.meta.duration_sec = dur_sec;
        slot.meta.ready = ready && width > 0 && height > 0;
        let meta = slot.meta;
        let indices = slot.track_indices.clone();
        let states = &mut self.session.mode_mut().config.video_states;
        for ti in indices {
            if let Some(dst) = states.get_mut(ti) {
                *dst = meta;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_video_nv12(
        &mut self,
        generation: u64,
        index: u32,
        width: u32,
        height: u32,
        color_matrix: u32,
        color_range: u32,
        y: &[u8],
        y_stride: u32,
        uv: &[u8],
        uv_stride: u32,
    ) {
        if generation != self.video_generation || width == 0 || height == 0 {
            return;
        }
        let Some(slot_tex_id) = self.video_slots.get(index as usize).map(|s| s.texture_id) else {
            return;
        };
        if let Some(gpu) = self.gpu.active.as_mut() {
            gpu.renderer.update_video_nv12(
                &gpu.device,
                &gpu.queue,
                TextureId(slot_tex_id),
                width,
                height,
                VideoColorParams {
                    matrix: color_matrix.min(2),
                    range: color_range.min(1),
                },
                y,
                y_stride,
                uv,
                uv_stride,
            );
        }
        self.mark_video_slot_frame_ready(index as usize, width, height);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_video_i420(
        &mut self,
        generation: u64,
        index: u32,
        width: u32,
        height: u32,
        color_matrix: u32,
        color_range: u32,
        y: &[u8],
        y_stride: u32,
        u: &[u8],
        u_stride: u32,
        v: &[u8],
        v_stride: u32,
    ) {
        if generation != self.video_generation || width == 0 || height == 0 {
            return;
        }
        let Some(slot_tex_id) = self.video_slots.get(index as usize).map(|s| s.texture_id) else {
            return;
        };
        if let Some(gpu) = self.gpu.active.as_mut() {
            gpu.renderer.update_video_i420(
                &gpu.device,
                &gpu.queue,
                TextureId(slot_tex_id),
                width,
                height,
                VideoColorParams {
                    matrix: color_matrix.min(2),
                    range: color_range.min(1),
                },
                y,
                y_stride,
                u,
                u_stride,
                v,
                v_stride,
            );
        }
        self.mark_video_slot_frame_ready(index as usize, width, height);
    }

    pub fn push_video_rgba(
        &mut self,
        generation: u64,
        index: u32,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        rgba: &[u8],
    ) {
        if generation != self.video_generation || width == 0 || height == 0 {
            return;
        }
        let Some(slot_tex_id) = self.video_slots.get(index as usize).map(|s| s.texture_id) else {
            return;
        };
        if let Some(gpu) = self.gpu.active.as_mut() {
            gpu.renderer.update_video_rgba(
                &gpu.device,
                &gpu.queue,
                TextureId(slot_tex_id),
                width,
                height,
                bytes_per_row,
                rgba,
            );
        }
        self.mark_video_slot_frame_ready(index as usize, width, height);
    }

    fn mark_video_slot_frame_ready(&mut self, slot_idx: usize, width: u32, height: u32) {
        let Some(slot) = self.video_slots.get_mut(slot_idx) else {
            return;
        };
        if slot.meta.ready && slot.meta.source_size == [width, height] {
            return;
        }
        slot.meta.source_size = [width, height];
        slot.meta.ready = true;
        let meta = slot.meta;
        let indices = slot.track_indices.clone();
        let states = &mut self.session.mode_mut().config.video_states;
        for ti in indices {
            if let Some(dst) = states.get_mut(ti) {
                *dst = meta;
            }
        }
    }

    fn rebuild_video_slots(&mut self, bundle: Option<&RpeBundle>, mode: &mut PhigrosMode) {
        if let Some(gpu) = self.gpu.active.as_mut() {
            for old in &self.video_slots {
                gpu.renderer.remove_video_texture(TextureId(old.texture_id));
            }
        }
        self.video_slots.clear();
        self.video_generation = self.video_generation.wrapping_add(1);
        self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
        mode.config.video_states.clear();
        mode.config
            .video_states
            .resize(mode.chart.videos.len(), VideoRuntimeMeta::default());

        let Some(input) = bundle else {
            return;
        };
        let mut by_path: HashMap<String, usize> = HashMap::new();
        for (ti, v) in mode.chart.videos.iter().enumerate() {
            let key = v.path.to_ascii_lowercase();
            let slot_idx = if let Some(&existing) = by_path.get(&key) {
                Some(existing)
            } else if let Some(src) = input.video_sources.get(&v.path)
                && let Some(local) = src.local_path()
            {
                let idx = self.video_slots.len();
                let tid = PhigrosTextureSlots::VIDEO_BASE + idx as u32;
                self.video_slots.push(MobileVideoSlot {
                    texture_id: tid,
                    path: v.path.clone(),
                    local_path: local.to_string_lossy().into_owned(),
                    meta: VideoRuntimeMeta {
                        texture_id: DrawTextureId(tid),
                        source_size: [0, 0],
                        duration_sec: None,
                        ready: false,
                    },
                    track_indices: Vec::new(),
                });
                by_path.insert(key, idx);
                Some(idx)
            } else {
                None
            };
            if let Some(idx) = slot_idx {
                self.video_slots[idx].track_indices.push(ti);
                mode.config.video_states[ti] = self.video_slots[idx].meta;
            }
        }
    }

    pub fn load_pez_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut bundle = RpeBundle::from_zip_bytes_in_temp_dir(
            bytes,
            &BundleLoadOptions {
                chart_entry: None,
                include_audio: true,
            },
            self.video_cache_dir.as_deref(),
        )
        .map_err(|e| e.0)?;

        let decoded_bgm = match bundle.audio.take() {
            Some((name, audio_bytes)) => {
                let ext = Path::new(&name).extension().and_then(|e| e.to_str());
                Some(Arc::new(
                    decode_bytes(audio_bytes, ext, Some(self.sample_rate))
                        .map_err(|e| format!("failed to decode bundled audio `{name}`: {e}"))?,
                ))
            }
            None => None,
        };
        self.raw_bg = bundle
            .illustration
            .as_ref()
            .and_then(|(_, img)| TextureData::from_image_bytes(img).ok());
        self.bgm_pcm = decoded_bgm;
        self.bundle = Some(bundle);
        self.install_mode(self.bundle.clone())
    }

    pub fn load_respack_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.pack = PhigrosResourcePack::from_zip_bytes(bytes).map_err(|e| e.0)?;
        self.reapply_pack_preserving_chart()
    }

    pub fn reset_respack(&mut self) -> Result<(), String> {
        self.pack =
            PhigrosResourcePack::default_pack().map_err(|e| format!("default pack failed: {e}"))?;
        self.reapply_pack_preserving_chart()
    }

    pub fn set_config(&mut self, next: MobileConfig) -> Result<(), String> {
        let bg_changed = (self.config.bg_blur - next.bg_blur).abs() > 1e-4
            || (self.config.bg_luminance - next.bg_luminance).abs() > 1e-4;
        self.config = next;

        if next.autoplay != self.session.mode().config.autoplay && self.session.is_finished() {
            self.dispatch_action(SessionAction::Exit, self.host_now());
        }
        if next.challenge_mode != self.session.mode().config.challenge_mode
            && self.session.is_finished()
        {
            self.dispatch_action(SessionAction::Exit, self.host_now());
        }

        self.overlay.enabled = next.overlay_enabled;
        self.overlay.set_theme(UiThemeId::from_u32(next.ui_theme));
        if !next.overlay_enabled {
            self.overlay.cancel_drag();
        }
        self.session.set_practice(next.practice);

        let aspect = aspect_from_u32(next.aspect_mode);
        let dpi = next.dpi.max(72.0);
        let mode = self.session.mode_mut();
        mode.set_autoplay(next.autoplay);
        mode.set_challenge_mode(next.challenge_mode);
        mode.set_aspect_policy(aspect);
        mode.config.chart_flip = ChartFlip::from_mask(next.flip_mask);
        mode.config.note_scale = next.note_scale.clamp(0.25, 2.5);
        mode.config.line_thickness = next.line_thickness.clamp(0.1, 4.0);
        mode.config.fc_ap_indicator = next.fc_ap_indicator;
        mode.config.simultaneous_note_hint = next.simultaneous_note_hint;
        mode.config.hide_score_subline = next.hide_score_subline;
        mode.config.dpi = dpi;
        mode.judge.dpi = dpi;

        let rate = if next.rate.is_finite() && next.rate > 0.05 {
            next.rate.clamp(0.25, 4.0)
        } else {
            1.0
        };
        self.session.set_rate(rate);

        let mut cal = self.session.calibration();
        cal.input_offset = RealDuration::from_secs_f64(next.input_offset_ms as f64 / 1000.0);
        cal.visual_offset = RealDuration::from_secs_f64(next.visual_offset_ms as f64 / 1000.0);
        self.session.set_calibration(cal);

        let resume_countdown = !next.autoplay && next.overlay_enabled;
        self.session.set_resume_countdown(resume_countdown);
        self.session
            .set_hitsound_mode(HitsoundMode::from_u32(next.hitsound_mode));
        self.session.set_hitsound_volume(next.hitsound_volume);
        self.session.set_music_volume(next.music_volume);

        if bg_changed && let Some(raw_bg) = &self.raw_bg {
            let style = BackgroundStyle {
                blur: next.bg_blur.clamp(0.0, 2.0),
                luminance: next.bg_luminance.clamp(0.0, 1.0),
            };
            if let Some(gpu) = self.gpu.active.as_mut() {
                let mut sink = GpuAssetSink {
                    device: &gpu.device,
                    queue: &gpu.queue,
                    renderer: &mut gpu.renderer,
                };
                apply_background_texture(raw_bg, self.session.mode_mut(), &mut sink, style);
            } else {
                apply_background_texture(
                    raw_bg,
                    self.session.mode_mut(),
                    &mut NoopAssetSink,
                    style,
                );
            }
        }
        Ok(())
    }

    pub fn command(&mut self, action_code: u32) {
        let action = match action_code {
            0 => self.session.toggle_action(),
            1 => {
                self.pending_inputs.clear();
                self.overlay.cancel_drag();
                self.session.play();
                return;
            }
            2 => {
                if !matches!(
                    self.session.phase(),
                    SessionPhase::Playing | SessionPhase::Countdown
                ) {
                    return;
                }
                SessionAction::Pause
            }
            3 => SessionAction::Resume,
            4 => SessionAction::Retry,
            5 => SessionAction::Exit,
            _ => return,
        };
        let now = self.host_now();
        self.dispatch_action(action, now);
    }

    pub fn seek_ms(&mut self, time_ms: f64) {
        let max_ms = (self.session.mode().duration_sec() * 1000.0
            + self.session.mode().chart.meta.offset_ms)
            .max(0.0);
        let clamped = time_ms.clamp(0.0, max_ms);
        self.pending_inputs.clear();
        self.overlay.cancel_drag();
        let vp = self.gpu.viewport();
        self.session
            .seek_with_viewport(MusicTime::from_millis_f64(clamped), vp);
        self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
    }

    pub fn set_audio_latency_ms(&mut self, latency_ms: f32) {
        if !latency_ms.is_finite() {
            return;
        }
        let clamped_ms = latency_ms.clamp(0.0, 1000.0);
        self.audio_latency_override_ms = Some(clamped_ms);
        let mut cal = self.session.calibration();
        cal.audio_latency = RealDuration::from_secs_f64(clamped_ms as f64 / 1000.0);
        self.session.set_calibration(cal);
    }

    pub fn set_display_latency_ms(&mut self, latency_ms: f32) {
        if !latency_ms.is_finite() {
            return;
        }
        let clamped_ms = latency_ms.clamp(0.0, 150.0);
        self.display_latency_ms = clamped_ms;
        let mut cal = self.session.calibration();
        cal.display_latency = RealDuration::from_secs_f64(clamped_ms as f64 / 1000.0);
        self.session.set_calibration(cal);
    }

    pub fn on_background(&mut self) {
        self.overlay.cancel_drag();
        self.pending_inputs.clear();
        self.session.suspend();
    }

    pub fn on_foreground(&mut self) {
        // Re-anchor platform-to-engine monotonic clock offset after backgrounding/sleep.
        self.platform_clock_offset_ns = None;
    }

    pub fn push_touches(&mut self, events: &[MobileTouchEvent]) {
        if events.is_empty() {
            return;
        }
        let now_engine = self.host_now();
        let vp = self.gpu.viewport();
        let w = vp.physical_px[0].max(1) as f32;
        let h = vp.physical_px[1].max(1) as f32;

        for ev in events {
            let phase = match ev.phase {
                0 => PointerPhase::Down,
                1 => PointerPhase::Move,
                2 => PointerPhase::Up,
                _ => PointerPhase::Cancel,
            };
            let pos = [ev.x_px, ev.y_px];
            let event_host_time = resolve_event_host_time_anchored(
                now_engine,
                ev.event_time_ns,
                ev.now_ns,
                &mut self.platform_clock_offset_ns,
            );

            if self.overlay.dragging() {
                if phase == PointerPhase::Move {
                    self.overlay.move_drag(ev.pointer_id, pos);
                }
                if matches!(phase, PointerPhase::Up | PointerPhase::Cancel) {
                    self.overlay.end_drag(
                        &mut self.session,
                        ev.pointer_id,
                        phase == PointerPhase::Cancel,
                    );
                }
                continue;
            }
            if phase == PointerPhase::Down
                && self.overlay.begin_drag(&self.session, ev.pointer_id, pos)
            {
                continue;
            }
            if phase == PointerPhase::Down
                && let Some(hit) = self.overlay.press_at(&self.session, pos)
            {
                if let OverlayHit::Action(action) = hit {
                    self.dispatch_action(action, event_host_time);
                }
                continue;
            }
            if self.session.is_playing() {
                self.pending_inputs.push(RawInputEvent {
                    device: InputDeviceId(1),
                    host_time: event_host_time,
                    kind: RawInputKind::Pointer {
                        id: PointerId(ev.pointer_id.wrapping_add(2)),
                        phase,
                        pos_px: pos,
                        pos_norm: [pos[0] / w, pos[1] / h],
                    },
                });
            }
        }
    }

    pub fn tick_and_render(&mut self) -> MobileTelemetry {
        let now = self.host_now();
        let vp = self.gpu.viewport();
        if self.audio_latency_override_ms.is_none()
            && let Some(audio) = &self.audio
        {
            let measured = audio.estimated_latency();
            let mut cal = self.session.calibration();
            if (cal.audio_latency.as_nanos() - measured.as_nanos()).abs() > 500_000 {
                cal.audio_latency = measured;
                self.session.set_calibration(cal);
                self.session
                    .set_clock_snap_threshold(AudioPllClock::adaptive_snap_threshold(measured));
            }
        }
        if self.pending_inputs.len() > 1 {
            self.pending_inputs.sort_by_key(|ev| ev.host_time);
        }
        let inputs = std::mem::take(&mut self.pending_inputs);
        let _tick = self.session.tick(now, &inputs, vp);

        let scene = RenderScene::from_frame_packet(self.overlay.present_at(&self.session, vp, now));
        self.gpu.present_scene(&scene);

        self.snapshot_telemetry()
    }

    pub fn telemetry(&self) -> MobileTelemetry {
        self.snapshot_telemetry()
    }

    pub fn pending_inputs_len(&self) -> usize {
        self.pending_inputs.len()
    }

    pub fn recorded_event_count(&self) -> usize {
        self.session.recorded_event_count()
    }

    pub fn export_replay_bytes(&self) -> Result<Vec<u8>, String> {
        if self.session.recorded_event_count() == 0 {
            return Err("no recorded inputs in current attempt".to_string());
        }
        let chart_hash = self
            .bundle
            .as_ref()
            .map(|b| compute_chart_hash(b.chart_json.as_bytes()))
            .unwrap_or_else(|| {
                compute_chart_hash(
                    playless_mode_phigros::rpe_compat::sample_rpe_chart_json().as_bytes(),
                )
            });
        let mode = self.session.mode();
        let replay = self.session.build_replay(
            chart_hash,
            Some(mode.judge.dpi),
            mode.config.challenge_mode,
            mode.config.chart_flip.to_mask(),
            self.config.aspect_mode,
        );
        replay.encode_bytes().map_err(|e| e.0)
    }

    pub fn take_exit_requested(&mut self) -> bool {
        let flag = self.exit_requested;
        self.exit_requested = false;
        flag
    }

    fn host_now(&self) -> HostTime {
        let ns = self
            .start_instant
            .elapsed()
            .as_nanos()
            .min(i64::MAX as u128) as i64;
        HostTime::from_nanos(ns)
    }

    fn dispatch_action(&mut self, action: SessionAction, now: HostTime) {
        self.pending_inputs.clear();
        self.overlay.cancel_drag();
        if action == SessionAction::Exit {
            self.exit_requested = true;
        }
        if matches!(action, SessionAction::Retry | SessionAction::Exit) {
            self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
        }
        self.session.dispatch(action, now);
    }

    fn build_phigros_config(&self, named_fonts: HashMap<String, DrawFontId>) -> PhigrosConfig {
        PhigrosConfig {
            autoplay: self.config.autoplay,
            challenge_mode: self.config.challenge_mode,
            aspect_policy: aspect_from_u32(self.config.aspect_mode),
            note_scale: self.config.note_scale.clamp(0.25, 2.5),
            line_thickness: self.config.line_thickness.clamp(0.1, 4.0),
            fc_ap_indicator: self.config.fc_ap_indicator,
            simultaneous_note_hint: self.config.simultaneous_note_hint,
            hide_score_subline: self.config.hide_score_subline,
            chart_flip: ChartFlip::from_mask(self.config.flip_mask),
            named_fonts,
            skin: self.pack.skin_metrics(),
            dpi: self.config.dpi.max(72.0),
            ..Default::default()
        }
    }

    fn upload_pack_to_gpu(
        &mut self,
    ) -> Result<(HashMap<String, DrawFontId>, Vec<HitsoundClipSpec>), String> {
        let mut named_fonts = HashMap::new();
        let report = if let Some(gpu) = self.gpu.active.as_mut() {
            let mut sink = GpuAssetSink {
                device: &gpu.device,
                queue: &gpu.queue,
                renderer: &mut gpu.renderer,
            };
            apply_resource_pack(&self.pack, &mut sink)?
        } else {
            apply_resource_pack(&self.pack, &mut NoopAssetSink)?
        };
        for w in report.warnings {
            eprintln!("Warning: {w}");
        }
        named_fonts.extend(report.named_fonts);
        Ok((named_fonts, Vec::new()))
    }

    fn install_mode(&mut self, bundle: Option<RpeBundle>) -> Result<(), String> {
        self.audio = None;
        let (named_fonts, _) = self.upload_pack_to_gpu()?;
        self.pack_named_fonts = named_fonts.clone();
        let cfg = self.build_phigros_config(named_fonts);

        let mut mode = match &bundle {
            Some(b) => PhigrosMode::from_rpe_json(&b.chart_json, b.extra_json.as_deref(), cfg)
                .map_err(|e| e.0)?,
            None => PhigrosMode::new_sample(cfg),
        };
        self.rebuild_video_slots(bundle.as_ref(), &mut mode);

        let bg_style = BackgroundStyle {
            blur: self.config.bg_blur.clamp(0.0, 2.0),
            luminance: self.config.bg_luminance.clamp(0.0, 1.0),
        };
        if let Some(b) = &bundle {
            if let Some(gpu) = self.gpu.active.as_mut() {
                let mut sink = GpuAssetSink {
                    device: &gpu.device,
                    queue: &gpu.queue,
                    renderer: &mut gpu.renderer,
                };
                let report = apply_bundle_assets(b, &mut mode, &mut sink, bg_style);
                for w in report.warnings {
                    eprintln!("Warning: {w}");
                }
            } else {
                let _ = apply_bundle_assets(b, &mut mode, &mut NoopAssetSink, bg_style);
            }
        }

        let mut hitsounds =
            decode_hitsounds_for_mode(&self.pack, bundle.as_ref(), &mut mode, self.sample_rate)?;

        let ending_clips = if let Some(gpu) = self.gpu.active.as_mut() {
            let mut sink = GpuAssetSink {
                device: &gpu.device,
                queue: &gpu.queue,
                renderer: &mut gpu.renderer,
            };
            apply_ending_assets(&self.pack, &mut sink, &mut mode)
        } else {
            apply_ending_assets(&self.pack, &mut NoopAssetSink, &mut mode)
        };

        let mut overlay = Overlay::default();
        overlay.enabled = self.config.overlay_enabled;
        overlay.set_theme(UiThemeId::from_u32(self.config.ui_theme));
        overlay.set_build_stamp(playless_build_info::overlay_stamp().map(str::to_string));
        for clip in ending_clips {
            let ext = Path::new(&clip.name).extension().and_then(|e| e.to_str());
            let buffer = decode_bytes(clip.bytes.unwrap_or_default(), ext, Some(self.sample_rate))
                .unwrap_or_else(|e| {
                    eprintln!("Warning: cannot decode ending music: {e}");
                    PcmBuffer::empty_stereo(self.sample_rate)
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
                hitsounds.resize_with(slot + 1, || PcmBuffer::empty_stereo(self.sample_rate));
            }
            hitsounds[slot] = buffer;
        }

        let bgm = match &self.bgm_pcm {
            Some(buf) => (**buf).clone(),
            None => generate_metronome_track(
                mode.timeline(),
                RealDuration::from_secs_f64(mode.duration_sec() + 2.0),
                self.sample_rate,
            ),
        };
        overlay.set_song(&bgm.samples, bgm.channels as usize);

        let chart_offset = RealDuration::from_secs_f64(-mode.chart.meta.offset_ms / 1000.0);
        let input_offset = RealDuration::from_secs_f64(self.config.input_offset_ms as f64 / 1000.0);
        let visual_offset =
            RealDuration::from_secs_f64(self.config.visual_offset_ms as f64 / 1000.0);

        let (audio, audio_handle, detected_latency) =
            match NativeAudioEngine::start(bgm, hitsounds, self.start_instant) {
                Ok((engine, handle)) => {
                    let est = handle.estimated_latency;
                    (Some(engine), Some(handle), est)
                }
                Err(AudioError(e)) => {
                    eprintln!("Warning: mobile audio unavailable ({e}); continuing silent.");
                    (None, None, RealDuration::ZERO)
                }
            };
        let audio_latency = self
            .audio_latency_override_ms
            .map(|ms| RealDuration::from_secs_f64(ms.clamp(0.0, 1000.0) as f64 / 1000.0))
            .unwrap_or(detected_latency);

        let cal = CalibrationConfig {
            chart_offset,
            audio_latency,
            display_latency: RealDuration::from_secs_f64(
                self.display_latency_ms.clamp(0.0, 150.0) as f64 / 1000.0,
            ),
            input_offset,
            visual_offset,
        };
        let mut session = Session::new(mode, AudioPllClock::new(MusicTime::ZERO), cal);
        session.set_hitsound_mode(HitsoundMode::from_u32(self.config.hitsound_mode));
        session.set_hitsound_volume(self.config.hitsound_volume);
        session.set_music_volume(self.config.music_volume);
        session.set_clock_snap_threshold(AudioPllClock::adaptive_snap_threshold(detected_latency));
        if let Some(handle) = audio_handle {
            session.attach_audio(handle.command_tx, handle.anchor_slot);
        }
        let rate = if self.config.rate.is_finite() && self.config.rate > 0.05 {
            self.config.rate.clamp(0.25, 4.0)
        } else {
            1.0
        };
        session.set_rate(rate);
        session.set_practice(self.config.practice);
        session.set_resume_countdown(!self.config.autoplay && self.config.overlay_enabled);

        self.audio = audio;
        self.session = session;
        self.overlay = overlay;
        self.pending_inputs.clear();
        self.exit_requested = false;
        Ok(())
    }

    fn reapply_pack_preserving_chart(&mut self) -> Result<(), String> {
        // Re-upload pack visuals, ending clips, and bundle visuals; also rebuild hitsounds + ending audio.
        let bundle = self.bundle.clone();
        self.install_mode(bundle)
    }

    #[cfg_attr(
        not(any(target_os = "ios", target_os = "macos", target_os = "android")),
        allow(dead_code)
    )]
    fn upload_all_gpu_assets(&mut self) -> Result<(), String> {
        let Some(gpu) = self.gpu.active.as_mut() else {
            return Ok(());
        };
        let mut sink = GpuAssetSink {
            device: &gpu.device,
            queue: &gpu.queue,
            renderer: &mut gpu.renderer,
        };
        let report = apply_resource_pack(&self.pack, &mut sink)?;
        for w in report.warnings {
            eprintln!("Warning: {w}");
        }
        self.pack_named_fonts = report.named_fonts.clone();
        let mode = self.session.mode_mut();
        mode.config.reset_loaded_assets(report.named_fonts);
        mode.config.skin = self.pack.skin_metrics();
        let _ = apply_ending_assets(&self.pack, &mut sink, mode);
        if let Some(b) = &self.bundle {
            let style = BackgroundStyle {
                blur: self.config.bg_blur.clamp(0.0, 2.0),
                luminance: self.config.bg_luminance.clamp(0.0, 1.0),
            };
            let b_report = apply_bundle_assets(b, mode, &mut sink, style);
            for w in b_report.warnings {
                eprintln!("Warning: {w}");
            }
        }
        self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
        Ok(())
    }

    fn snapshot_telemetry(&self) -> MobileTelemetry {
        let m_time = self.session.render_time();
        let mode = self.session.mode();
        let meta = mode.chart_meta();
        let beat = mode.timeline().beat_at(m_time, Continuity::Right).as_f64();
        let bpm = mode.timeline().tempo_map().bpm_at_time(m_time);
        let (p, g, b, m) = mode.counts();
        let phase_code = match self.session.phase() {
            SessionPhase::Ready => 0,
            SessionPhase::Playing => 1,
            SessionPhase::Paused => 2,
            SessionPhase::Countdown => 3,
            SessionPhase::Finished => 4,
        };
        MobileTelemetry {
            phase: phase_code,
            score: mode.score(),
            display_score: self
                .session
                .result()
                .map_or_else(|| mode.judge.display_score_u32(), |r| r.score),
            combo: mode.combo(),
            max_combo: mode.max_combo(),
            perfect: p,
            good: g,
            bad: b,
            miss: m,
            media_ms: self.session.media_time().as_millis_f64(),
            transport_ms: self.session.raw_media_time().as_millis_f64(),
            duration_ms: (mode.duration_sec() * 1000.0 + meta.offset_ms).max(0.0),
            beat,
            bpm,
            accuracy: mode.accuracy(),
            std_dev_ms: mode.judge.display_std_dev_ms(),
            rate: self.session.rate(),
            playing: self.session.is_playing(),
            can_seek: self.session.can_seek(),
            is_dragging: self.overlay.dragging(),
            finished: self.session.is_finished(),
            exit_requested: self.exit_requested,
        }
    }
}

pub fn resolve_event_host_time(now_engine: HostTime, event_time_ns: i64, now_ns: i64) -> HostTime {
    let mut anchor = None;
    resolve_event_host_time_anchored(now_engine, event_time_ns, now_ns, &mut anchor)
}

/// Maps a platform monotonic timestamp (`event_time_ns`) onto `HostTime` using a
/// stable clock offset (`now_engine - now_ns`), re-anchoring only if the offset
/// drifts by more than 5 ms (e.g. across device sleep). Keeping the offset fixed
/// across consecutive touch callbacks eliminates microsecond FFI-jitter inversions
/// between same-scan `Up` and `Down` events.
pub fn resolve_event_host_time_anchored(
    now_engine: HostTime,
    event_time_ns: i64,
    now_ns: i64,
    anchor_offset_ns: &mut Option<i64>,
) -> HostTime {
    if now_ns <= 0 || event_time_ns <= 0 {
        return now_engine;
    }
    const REANCHOR_THRESHOLD_NS: i64 = 5_000_000;
    let measured_offset = now_engine.as_nanos().saturating_sub(now_ns);
    let offset = match *anchor_offset_ns {
        Some(prev) if (measured_offset - prev).abs() <= REANCHOR_THRESHOLD_NS => prev,
        _ => {
            *anchor_offset_ns = Some(measured_offset);
            measured_offset
        }
    };
    let delta_ns = event_time_ns
        .saturating_add(offset)
        .saturating_sub(now_engine.as_nanos())
        .clamp(-250_000_000, 50_000_000);
    HostTime::from_nanos((now_engine.as_nanos() + delta_ns).max(0))
}

fn aspect_from_u32(code: u32) -> AspectPolicy {
    match code {
        1 => AspectPolicy::FixedAspect(16.0 / 9.0),
        2 => AspectPolicy::FixedAspect(3.0 / 2.0),
        3 => AspectPolicy::FixedAspect(4.0 / 3.0),
        4 => AspectPolicy::FixedAspect(1.0),
        _ => AspectPolicy::Fill,
    }
}

fn decode_hitsounds_for_mode(
    pack: &PhigrosResourcePack,
    bundle: Option<&RpeBundle>,
    mode: &mut PhigrosMode,
    sr: u32,
) -> Result<Vec<PcmBuffer>, String> {
    let specs = hitsound_clip_specs(
        &pack.hitsounds,
        bundle.map(|b| &b.custom_hitsounds),
        &mode.chart,
    );
    mode.config.loaded_custom_hitsounds.clear();
    let max_id = specs.iter().map(|s| s.id).max().unwrap_or(2) as usize;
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
