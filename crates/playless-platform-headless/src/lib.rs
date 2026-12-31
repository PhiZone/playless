use std::sync::mpsc;
use std::time::Instant;

use playless_assets::TextureData;
use playless_render::wgpu;
use playless_render::{
    AdapterReport, FontId, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, ShaderId,
    TextureId, webgpu_safe_limits,
};

pub const HEADLESS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Offscreen GPU renderer for deterministic frame rendering, video export, and headless tests.
pub struct HeadlessRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    frame_renderer: FrameRenderer,
    report: AdapterReport,
    cached_target: Option<CachedTarget>,
    readback_ring: Option<ReadbackRing>,
}

struct CachedTarget {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    staging: Option<(u32, wgpu::Buffer)>,
}

struct ReadbackSlot {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    staging: wgpu::Buffer,
    in_flight: Option<(
        Option<wgpu::SubmissionIndex>,
        mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    )>,
}

struct ReadbackRing {
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    slots: Vec<ReadbackSlot>,
    cursor: usize,
}

impl HeadlessRenderer {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter = pollster::block_on(async {
            let primary = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await;
            match primary {
                Ok(a) => Ok(a),
                Err(_) => {
                    instance
                        .request_adapter(&wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::LowPower,
                            compatible_surface: None,
                            force_fallback_adapter: true,
                            ..Default::default()
                        })
                        .await
                }
            }
        })
        .map_err(|e| format!("failed to acquire headless wgpu adapter: {e:?}"))?;

        let report = AdapterReport::from_adapter(&adapter, HEADLESS_FORMAT);
        let limits = webgpu_safe_limits(&adapter);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("playless_headless_device"),
            required_features: REQUIRED_FEATURES,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create headless wgpu device: {e:?}"))?;

        let frame_renderer = FrameRenderer::new(&device, &queue, HEADLESS_FORMAT);

        Ok(Self {
            device,
            queue,
            frame_renderer,
            report,
            cached_target: None,
            readback_ring: None,
        })
    }

    pub fn adapter_report(&self) -> &AdapterReport {
        &self.report
    }

    pub fn register_texture(&mut self, id: TextureId, data: &TextureData) {
        self.frame_renderer
            .register_texture(&self.device, &self.queue, id, data);
        if (data.width as u64) * (data.height as u64) >= 262_144 {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    pub fn update_video_rgba(
        &mut self,
        id: TextureId,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        rgba: &[u8],
    ) {
        self.frame_renderer.update_video_rgba(
            &self.device,
            &self.queue,
            id,
            width,
            height,
            bytes_per_row,
            rgba,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_video_i420(
        &mut self,
        id: TextureId,
        width: u32,
        height: u32,
        color: playless_render::VideoColorParams,
        y: &[u8],
        y_stride: u32,
        u: &[u8],
        u_stride: u32,
        v: &[u8],
        v_stride: u32,
    ) {
        self.frame_renderer.update_video_i420(
            &self.device,
            &self.queue,
            id,
            width,
            height,
            color,
            y,
            y_stride,
            u,
            u_stride,
            v,
            v_stride,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_video_nv12(
        &mut self,
        id: TextureId,
        width: u32,
        height: u32,
        color: playless_render::VideoColorParams,
        y: &[u8],
        y_stride: u32,
        uv: &[u8],
        uv_stride: u32,
    ) {
        self.frame_renderer.update_video_nv12(
            &self.device,
            &self.queue,
            id,
            width,
            height,
            color,
            y,
            y_stride,
            uv,
            uv_stride,
        );
    }

    pub fn remove_video_texture(&mut self, id: TextureId) {
        self.frame_renderer.remove_video_texture(id);
    }

    pub fn register_truetype_font(
        &mut self,
        id: FontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String> {
        self.frame_renderer
            .register_truetype_font(&self.device, &self.queue, id, font_files)
    }

    pub fn reset_fonts_to_default(&mut self) {
        self.frame_renderer
            .reset_fonts_to_default(&self.device, &self.queue);
    }

    pub fn register_post_fx_shader(
        &mut self,
        id: ShaderId,
        fragment_wgsl: &str,
    ) -> Result<(), String> {
        self.frame_renderer
            .register_post_fx_shader(&self.device, id, fragment_wgsl)
    }

    pub fn set_max_texture_dim(&mut self, max_dim: u32) {
        self.frame_renderer.set_max_texture_dim(max_dim);
    }

    pub fn register_shader(
        &mut self,
        id: ShaderId,
        fragment_wgsl: &str,
    ) -> Result<playless_assets::ShaderReport, String> {
        self.frame_renderer
            .register_shader(&self.device, id, fragment_wgsl)
    }

    /// Renders a `RenderScene` (sprites, blends, meshes, text, Post-FX) to tightly packed RGBA8.
    pub fn render_scene_rgba(
        &mut self,
        scene: &RenderScene,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let mut rgba = Vec::new();
        self.render_scene_rgba_into(scene, width, height, &mut rgba)?;
        Ok(rgba)
    }

    /// Renders a `RenderScene` into a caller-provided RGBA8 buffer, reusing persistent GPU
    /// target and staging buffers across calls with matching dimensions.
    pub fn render_scene_rgba_into(
        &mut self,
        scene: &RenderScene,
        width: u32,
        height: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("width and height must be positive".to_string());
        }

        let target = ensure_cached_target(&self.device, &mut self.cached_target, width, height);
        let (padded_bytes_per_row, staging) =
            ensure_cached_staging(&self.device, &mut target.staging, width, height);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless_scene_encoder"),
            });

        self.frame_renderer.render_scene(
            &self.device,
            &self.queue,
            &mut encoder,
            RenderTarget {
                view: &target.view,
                width,
                height,
            },
            scene,
        );

        encode_texture_readback(
            &mut encoder,
            &target.texture,
            staging,
            width,
            height,
            padded_bytes_per_row,
        );

        let sub_idx = self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: sub_idx,
                timeout: None,
            })
            .map_err(|e| format!("device poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map_async channel error: {e}"))?
            .map_err(|e| format!("map_async failed: {e:?}"))?;

        copy_mapped_rgba(staging, width, height, padded_bytes_per_row, out)?;
        staging.unmap();
        Ok(())
    }

    /// Initializes a multi-buffered asynchronous GPU readback ring for high-throughput
    /// sequential frame rendering (e.g., offline video export).
    pub fn begin_pipelined_readback(
        &mut self,
        width: u32,
        height: u32,
        depth: usize,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("width and height must be positive".to_string());
        }
        let depth = depth.clamp(1, 4);
        let reusable = self.readback_ring.as_ref().is_some_and(|r| {
            r.width == width
                && r.height == height
                && r.slots.len() == depth
                && r.slots.iter().all(|s| s.in_flight.is_none())
        });
        if reusable {
            if let Some(r) = self.readback_ring.as_mut() {
                r.cursor = 0;
            }
            return Ok(());
        }

        let padded_bytes_per_row = padded_row_bytes(width);
        let staging_size = (padded_bytes_per_row as u64) * (height as u64);
        let mut slots = Vec::with_capacity(depth);
        for _ in 0..depth {
            let (texture, view) =
                create_target_texture_on(&self.device, width, height, "headless_ring_target");
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_ring_staging"),
                size: staging_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            slots.push(ReadbackSlot {
                texture,
                view,
                staging,
                in_flight: None,
            });
        }
        self.readback_ring = Some(ReadbackRing {
            width,
            height,
            padded_bytes_per_row,
            slots,
            cursor: 0,
        });
        Ok(())
    }

    /// Submits `scene` to the next slot in the pipelined readback ring. When the ring is full,
    /// waits only for the oldest in-flight slot and returns its tightly packed RGBA8 pixels
    /// (reusing `reuse_rgba` when supplied).
    pub fn submit_pipelined_frame(
        &mut self,
        scene: &RenderScene,
        reuse_rgba: Option<Vec<u8>>,
    ) -> Result<Option<Vec<u8>>, String> {
        let ring = self
            .readback_ring
            .as_mut()
            .ok_or_else(|| "begin_pipelined_readback must be called first".to_string())?;
        let idx = ring.cursor;
        let width = ring.width;
        let height = ring.height;
        let padded = ring.padded_bytes_per_row;
        let slot = &mut ring.slots[idx];

        let mut completed = None;
        if let Some((sub_idx, rx)) = slot.in_flight.take() {
            let mut buf = reuse_rgba.unwrap_or_default();
            wait_and_copy_slot(&self.device, &slot.staging, sub_idx, rx, width, height, padded, &mut buf)?;
            completed = Some(buf);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless_ring_encoder"),
            });
        self.frame_renderer.render_scene(
            &self.device,
            &self.queue,
            &mut encoder,
            RenderTarget {
                view: &slot.view,
                width,
                height,
            },
            scene,
        );
        encode_texture_readback(
            &mut encoder,
            &slot.texture,
            &slot.staging,
            width,
            height,
            padded,
        );
        let sub_idx = self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        slot.staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        slot.in_flight = Some((sub_idx, rx));
        // Kick driver progress without blocking so GPU starts immediately.
        let _ = self.device.poll(wgpu::PollType::Poll);
        ring.cursor = (idx + 1) % ring.slots.len();
        Ok(completed)
    }

    /// Drains the next oldest in-flight frame in FIFO submission order, returning `Ok(None)`
    /// once all submitted frames have been retrieved.
    pub fn pop_pipelined_frame(
        &mut self,
        reuse_rgba: Option<Vec<u8>>,
    ) -> Result<Option<Vec<u8>>, String> {
        let Some(ring) = self.readback_ring.as_mut() else {
            return Ok(None);
        };
        let n = ring.slots.len();
        let width = ring.width;
        let height = ring.height;
        let padded = ring.padded_bytes_per_row;
        for step in 0..n {
            let idx = (ring.cursor + step) % n;
            let slot = &mut ring.slots[idx];
            if let Some((sub_idx, rx)) = slot.in_flight.take() {
                let mut buf = reuse_rgba.unwrap_or_default();
                wait_and_copy_slot(
                    &self.device,
                    &slot.staging,
                    sub_idx,
                    rx,
                    width,
                    height,
                    padded,
                    &mut buf,
                )?;
                ring.cursor = (idx + 1) % n;
                return Ok(Some(buf));
            }
        }
        ring.cursor = 0;
        Ok(None)
    }

    /// Measures average GPU frame duration in milliseconds without CPU pixel readback.
    pub fn benchmark_scene_gpu_ms(
        &mut self,
        scene: &RenderScene,
        width: u32,
        height: u32,
        warmup: u32,
        iters: u32,
    ) -> Result<f64, String> {
        let (texture, view) = self.create_target_texture(width, height, "headless_bench_target");
        let _keep_alive = &texture;

        for _ in 0..warmup {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench_warmup"),
                });
            self.frame_renderer.render_scene(
                &self.device,
                &self.queue,
                &mut encoder,
                RenderTarget {
                    view: &view,
                    width,
                    height,
                },
                scene,
            );
            self.queue.submit(Some(encoder.finish()));
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| format!("warmup poll failed: {e:?}"))?;
        }

        let t0 = Instant::now();
        for _ in 0..iters.max(1) {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench_iter"),
                });
            self.frame_renderer.render_scene(
                &self.device,
                &self.queue,
                &mut encoder,
                RenderTarget {
                    view: &view,
                    width,
                    height,
                },
                scene,
            );
            self.queue.submit(Some(encoder.finish()));
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| format!("bench poll failed: {e:?}"))?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(elapsed_ms / iters.max(1) as f64)
    }

    /// Renders a single `RenderScene` offscreen and waits for GPU completion without CPU readback.
    pub fn render_scene_offscreen(
        &mut self,
        scene: &RenderScene,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("width and height must be positive".to_string());
        }
        let target = ensure_cached_target(&self.device, &mut self.cached_target, width, height);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless_offscreen_encoder"),
            });
        self.frame_renderer.render_scene(
            &self.device,
            &self.queue,
            &mut encoder,
            RenderTarget {
                view: &target.view,
                width,
                height,
            },
            scene,
        );
        let sub_idx = self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: sub_idx,
                timeout: None,
            })
            .map_err(|e| format!("offscreen poll failed: {e:?}"))?;
        Ok(())
    }

    fn create_target_texture(
        &self,
        width: u32,
        height: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        create_target_texture_on(&self.device, width, height, label)
    }
}

fn padded_row_bytes(width: u32) -> u32 {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

fn create_target_texture_on(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HEADLESS_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn ensure_cached_target<'a>(
    device: &wgpu::Device,
    slot: &'a mut Option<CachedTarget>,
    width: u32,
    height: u32,
) -> &'a mut CachedTarget {
    let needs_new = slot
        .as_ref()
        .is_none_or(|t| t.width != width || t.height != height);
    if needs_new {
        let (texture, view) =
            create_target_texture_on(device, width, height, "headless_cached_target");
        *slot = Some(CachedTarget {
            width,
            height,
            texture,
            view,
            staging: None,
        });
    }
    slot.as_mut().expect("cached target initialized")
}

fn ensure_cached_staging<'a>(
    device: &wgpu::Device,
    staging: &'a mut Option<(u32, wgpu::Buffer)>,
    width: u32,
    height: u32,
) -> (u32, &'a wgpu::Buffer) {
    let padded = padded_row_bytes(width);
    if staging.is_none() {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless_cached_readback"),
            size: (padded as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        *staging = Some((padded, buf));
    }
    let (p, b) = staging.as_ref().expect("cached staging initialized");
    (*p, b)
}

fn encode_texture_readback(
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    staging: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn wait_and_copy_slot(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    sub_idx: Option<wgpu::SubmissionIndex>,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if rx.try_recv().is_err() {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: sub_idx,
                timeout: None,
            })
            .map_err(|e| format!("device poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map_async channel error: {e}"))?
            .map_err(|e| format!("map_async failed: {e:?}"))?;
    }
    copy_mapped_rgba(staging, width, height, padded_bytes_per_row, out)?;
    staging.unmap();
    Ok(())
}

fn copy_mapped_rgba(
    staging: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let unpadded = (width as usize) * 4;
    let total = unpadded * (height as usize);
    out.resize(total, 0);
    let slice = staging.slice(..);
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range failed: {e}"))?;
    if padded_bytes_per_row as usize == unpadded {
        out.copy_from_slice(&mapped[..total]);
    } else {
        let padded = padded_bytes_per_row as usize;
        for row in 0..height as usize {
            let src_start = row * padded;
            let dst_start = row * unpadded;
            out[dst_start..dst_start + unpadded]
                .copy_from_slice(&mapped[src_start..src_start + unpadded]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_render_is_deterministic_and_non_blank() {
        use playless_render::{
            BlendMode, PostFxPass, RenderScene, SceneLayer, SpriteBatch, SpriteInstance,
            TextAlign, TextRun, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let mut vignette_params = [0.0_f32; 64];
        vignette_params[0] = 0.5;
        vignette_params[1] = 15.0;
        vignette_params[2] = 0.25;
        vignette_params[7] = 1.0;

        let scene = RenderScene {
            clear_color: [0.05, 0.07, 0.11, 1.0],
            resolution: [320.0, 180.0],
            music_time_secs: 1.25,
            beat: 2.5,
            layers: vec![
                SceneLayer {
                    layer_id: 0,
                    sort_key: 0,
                    clip_rect: None,
                    sprites: vec![SpriteBatch {
                        texture: TextureId::WHITE,
                        blend: BlendMode::Alpha,
                        instances: vec![SpriteInstance {
                            pos: [160.0, 90.0],
                            size: [220.0, 6.0],
                            rotation: 0.25,
                            uv_rect: [0.0, 0.0, 1.0, 1.0],
                            color: [0.92, 0.95, 1.0, 0.9],
                        }],
                    }],
                    meshes: vec![],
                    texts: vec![],
                },
                SceneLayer {
                    layer_id: 1,
                    sort_key: 100,
                    clip_rect: None,
                    sprites: vec![],
                    meshes: vec![],
                    texts: vec![TextRun::new(
                        [160.0, 32.0],
                        24.0,
                        [0.95, 0.98, 1.0, 1.0],
                        TextAlign::Center,
                        "PLAYLESS",
                    )],
                },
            ],
            effects: vec![PostFxPass {
                sort_key: 50,
                shader: ShaderId::VIGNETTE,
                params: vignette_params,
                target_range: (i32::MIN, 51),
                exclusive: false,
            }],
            layer_masks: vec![],
            effect_blends: vec![],
        };

        let frame_a = renderer.render_scene_rgba(&scene, 320, 180).expect("render a");
        let frame_b = renderer.render_scene_rgba(&scene, 320, 180).expect("render b");

        assert_eq!(frame_a.len(), 320 * 180 * 4);
        assert_eq!(
            frame_a, frame_b,
            "renders at identical timestamp must be deterministic"
        );

        let first: [u8; 4] = frame_a[0..4].try_into().unwrap();
        let has_variation = frame_a.as_chunks::<4>().0.iter().any(|px| px != &first);
        assert!(
            has_variation,
            "rendered frame must contain visible geometry"
        );
    }

    #[test]
    fn target_range_effect_only_alters_matching_depth_band() {
        use playless_render::{
            BlendMode, PostFxPass, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let red_layer = SceneLayer {
            layer_id: 0,
            sort_key: 100,
            clip_rect: None,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![SpriteInstance {
                    pos: [12.0, 32.0],
                    size: [16.0, 56.0],
                    rotation: 0.0,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    color: [1.0, 0.0, 0.0, 1.0],
                }],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let green_layer = SceneLayer {
            layer_id: 0,
            sort_key: 200,
            clip_rect: None,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![SpriteInstance {
                    pos: [44.0, 32.0],
                    size: [16.0, 56.0],
                    rotation: 0.0,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    color: [0.0, 1.0, 0.0, 1.0],
                }],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let mut params = [0.0_f32; 64];
        params[0] = 1.0;
        let scene = RenderScene {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            resolution: [64.0, 64.0],
            music_time_secs: 0.0,
            beat: 0.0,
            layers: vec![red_layer, green_layer],
            effects: vec![PostFxPass {
                sort_key: 7_999,
                shader: ShaderId::GRAYSCALE,
                params,
                target_range: (150, 250),
                exclusive: false,
            }],
            layer_masks: vec![],
            effect_blends: vec![],
        };
        let frame = renderer.render_scene_rgba(&scene, 64, 64).expect("render");
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };
        // Left layer (sort_key 100) is outside [150, 250): stays red.
        assert_eq!(px(12, 32), [255, 0, 0, 255]);
        // Right layer (sort_key 200) is inside: grayscaled (~150 gray).
        let right = px(44, 32);
        assert!(
            right[0] == right[1] && right[1] == right[2],
            "right={right:?}"
        );
        assert!((right[0] as i32 - 150).abs() <= 2, "right={right:?}");
        // Clear background between objects remains clear color.
        assert_eq!(px(30, 32), [0, 0, 0, 255]);
    }

    #[test]
    fn nested_target_ranges_compose_inner_then_outer() {
        use playless_render::{
            BlendMode, PostFxPass, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let make_blue_wgsl = r#"
            struct Globals {
                resolution: vec2<f32>,
                music_time_secs: f32,
                beat: f32,
            }
            struct EffectParams {
                params: array<vec4<f32>, 16>,
            }
            @group(0) @binding(0) var<uniform> globals: Globals;
            @group(1) @binding(0) var src_tex: texture_2d<f32>;
            @group(1) @binding(1) var src_sampler: sampler;
            @group(2) @binding(0) var<uniform> fx: EffectParams;
            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                let c = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
                return vec4<f32>(0.0, 0.0, c.a, c.a);
            }
        "#;
        renderer
            .register_post_fx_shader(ShaderId(200), make_blue_wgsl)
            .expect("register shader");
        let layer = |sort_key: i32, x: f32, color: [f32; 4]| SceneLayer {
            layer_id: 0,
            sort_key,
            clip_rect: None,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![SpriteInstance {
                    pos: [x, 32.0],
                    size: [16.0, 56.0],
                    rotation: 0.0,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    color,
                }],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let mut gray = [0.0_f32; 64];
        gray[0] = 1.0;
        let scene = RenderScene {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            resolution: [64.0, 64.0],
            music_time_secs: 0.0,
            beat: 0.0,
            layers: vec![
                layer(100, 12.0, [1.0, 0.0, 0.0, 1.0]),
                layer(500, 44.0, [0.0, 1.0, 0.0, 1.0]),
            ],
            effects: vec![
                PostFxPass {
                    sort_key: 7_999,
                    shader: ShaderId::GRAYSCALE,
                    params: gray,
                    target_range: (0, 600),
                    exclusive: false,
                },
                PostFxPass {
                    sort_key: 7_999,
                    shader: ShaderId(200),
                    params: [0.0; 64],
                    target_range: (400, 600),
                    exclusive: false,
                },
            ],
            layer_masks: vec![],
            effect_blends: vec![],
        };
        let frame = renderer.render_scene_rgba(&scene, 64, 64).expect("render");
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };
        let left = px(12, 32);
        assert!(left[0] == left[1] && left[1] == left[2], "left={left:?}");
        assert!((left[0] as i32 - 76).abs() <= 2, "left={left:?}");
        // Inner effect turns the right layer blue, then outer grayscale applies to it:
        // blue luma = 0.114 * 255 ~= 29, not blue.
        let right = px(44, 32);
        assert!(
            right[0] == right[1] && right[1] == right[2],
            "right={right:?}"
        );
        assert!((right[0] as i32 - 29).abs() <= 2, "right={right:?}");
    }

    #[test]
    fn custom_glsl_uses_bottom_left_effect_uv_and_keeps_scene_upright() {
        use playless_mode_phigros::rpe_compat::compile_rpe_glsl_shader;
        use playless_render::{
            BlendMode, PostFxPass, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
        };

        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let top_only = compile_rpe_glsl_shader(
            r#"
            #version 100
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            void main() { gl_FragColor = vec4(uv.y, 0.0, 0.0, 1.0); }
            "#,
        )
        .expect("compile uv probe");
        let passthrough = compile_rpe_glsl_shader(
            r#"
            #version 100
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            void main() { gl_FragColor = texture2D(screenTexture, uv); }
            "#,
        )
        .expect("compile passthrough");
        let frag_coord = compile_rpe_glsl_shader(
            r#"
            #version 100
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            void main() {
                gl_FragColor = vec4(gl_FragCoord.y / screenSize.y, 0.0, 0.0, 1.0);
            }
            "#,
        )
        .expect("compile gl_FragCoord probe");
        renderer
            .register_post_fx_shader(ShaderId(201), &top_only.wgsl)
            .expect("register uv probe");
        renderer
            .register_post_fx_shader(ShaderId(202), &passthrough.wgsl)
            .expect("register passthrough");
        renderer
            .register_post_fx_shader(ShaderId(203), &frag_coord.wgsl)
            .expect("register fragcoord");

        let sprite_layer = SceneLayer {
            layer_id: 0,
            sort_key: 100,
            clip_rect: None,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![
                    SpriteInstance {
                        pos: [32.0, 16.0],
                        size: [64.0, 32.0],
                        rotation: 0.0,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        color: [1.0, 0.0, 0.0, 1.0],
                    },
                    SpriteInstance {
                        pos: [32.0, 48.0],
                        size: [64.0, 32.0],
                        rotation: 0.0,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        color: [0.0, 0.0, 1.0, 1.0],
                    },
                ],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let render_with = |renderer: &mut HeadlessRenderer, shader: ShaderId| -> Vec<u8> {
            let scene = RenderScene {
                clear_color: [0.0, 0.0, 0.0, 1.0],
                resolution: [64.0, 64.0],
                music_time_secs: 0.0,
                beat: 0.0,
                layers: vec![sprite_layer.clone()],
                effects: vec![PostFxPass {
                    sort_key: 7_999,
                    shader,
                    params: [0.0; 64],
                    target_range: (i32::MIN, i32::MAX),
                    exclusive: false,
                }],
                layer_masks: vec![],
                effect_blends: vec![],
            };
            renderer
                .render_scene_rgba(&scene, 64, 64)
                .expect("render custom glsl scene")
        };
        let px = |frame: &[u8], x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };

        // Bottom-left effect UV: screen top has uv.y ~ 1, screen bottom ~ 0.
        let uv_frame = render_with(&mut renderer, ShaderId(201));
        assert!(
            px(&uv_frame, 12, 4)[0] > 230,
            "top={:?}",
            px(&uv_frame, 12, 4)
        );
        assert!(
            px(&uv_frame, 12, 60)[0] < 25,
            "bottom={:?}",
            px(&uv_frame, 12, 60)
        );

        // Texture sampling adapts effect UV back to the top-left render target, so the
        // scene stays upright (red top half, blue bottom half).
        let pass_frame = render_with(&mut renderer, ShaderId(202));
        assert_eq!(px(&pass_frame, 12, 8), [255, 0, 0, 255]);
        assert_eq!(px(&pass_frame, 12, 56), [0, 0, 255, 255]);

        // gl_FragCoord shares the bottom-left effect coordinate system.
        let coord_frame = render_with(&mut renderer, ShaderId(203));
        assert!(px(&coord_frame, 12, 4)[0] > 230);
        assert!(px(&coord_frame, 12, 60)[0] < 25);
    }

    #[test]
    fn builtin_glitch_shift_uses_continuous_time() {
        use playless_render::{
            BlendMode, PostFxPass, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let layer = SceneLayer {
            layer_id: 0,
            sort_key: 100,
            clip_rect: None,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![
                    SpriteInstance {
                        pos: [16.0, 32.0],
                        size: [32.0, 64.0],
                        rotation: 0.0,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        color: [1.0, 0.0, 0.0, 1.0],
                    },
                    SpriteInstance {
                        pos: [48.0, 32.0],
                        size: [32.0, 64.0],
                        rotation: 0.0,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        color: [0.0, 1.0, 0.0, 1.0],
                    },
                ],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let mut params = [0.0_f32; 64];
        params[0] = 0.5; // power
        params[1] = 2.0; // rate: always enabled
        params[2] = 5.0; // speed
        params[3] = 1.0; // blockCount: single band
        params[4] = 0.0; // colorRate
        let render_at = |renderer: &mut HeadlessRenderer, secs: f32| -> Vec<u8> {
            let scene = RenderScene {
                clear_color: [0.0, 0.0, 0.0, 1.0],
                resolution: [64.0, 64.0],
                music_time_secs: secs,
                beat: 0.0,
                layers: vec![layer.clone()],
                effects: vec![PostFxPass {
                    sort_key: 7_999,
                    shader: ShaderId::GLITCH,
                    params,
                    target_range: (i32::MIN, i32::MAX),
                    exclusive: false,
                }],
                layer_masks: vec![],
                effect_blends: vec![],
            };
            renderer
                .render_scene_rgba(&scene, 64, 64)
                .expect("render glitch")
        };
        // All three times share the same trunc(time * speed) bucket (5), so only a
        // continuous-time shift can change the frame between them.
        let a = render_at(&mut renderer, 1.0);
        let b = render_at(&mut renderer, 1.01);
        let c = render_at(&mut renderer, 1.02);
        assert_ne!(a, b, "glitch shift must change within one speed bucket");
        assert_ne!(b, c, "glitch shift must change within one speed bucket");
    }

    #[test]
    fn video_yuv_i420_and_nv12_color_matrices_and_stride_match_reference() {
        use playless_render::{
            BlendMode, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
            VideoColorParams,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let vid_id = TextureId(10_000);
        let render_solid = |renderer: &mut HeadlessRenderer| -> [u8; 4] {
            let scene = RenderScene {
                clear_color: [0.0, 0.0, 0.0, 1.0],
                resolution: [16.0, 16.0],
                music_time_secs: 0.0,
                beat: 0.0,
                layers: vec![SceneLayer {
                    layer_id: 0,
                    sort_key: 100,
                    clip_rect: None,
                    sprites: vec![SpriteBatch {
                        texture: vid_id,
                        blend: BlendMode::Alpha,
                        instances: vec![SpriteInstance {
                            pos: [8.0, 8.0],
                            size: [16.0, 16.0],
                            rotation: 0.0,
                            uv_rect: [0.0, 0.0, 1.0, 1.0],
                            color: [1.0, 1.0, 1.0, 1.0],
                        }],
                    }],
                    meshes: vec![],
                    texts: vec![],
                }],
                effects: vec![],
                layer_masks: vec![],
                effect_blends: vec![],
            };
            let px = renderer
                .render_scene_rgba(&scene, 16, 16)
                .expect("render yuv quad");
            let i = (8 * 16 + 8) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        let assert_close = |got: [u8; 4], exp: [u8; 3], label: &str| {
            assert_eq!(got[3], 255, "{label} alpha");
            for c in 0..3 {
                let d = (got[c] as i32 - exp[c] as i32).abs();
                assert!(d <= 2, "{label} ch{c}: got={got:?} exp={exp:?}");
            }
        };

        // BT.601 limited neutral pure red-ish test sample: Y=81, U=90, V=240 -> ~(255, 0, 0)
        // Use strided Y (stride=8 for width=4) to verify row stride handling.
        let y_strided: Vec<u8> = (0..4).flat_map(|_| [81, 81, 81, 81, 0, 0, 0, 0]).collect();
        let u = vec![90u8; 4];
        let v = vec![240u8; 4];
        renderer.update_video_i420(
            vid_id,
            4,
            4,
            VideoColorParams {
                matrix: 0,
                range: 0,
            },
            &y_strided,
            8,
            &u,
            2,
            &v,
            2,
        );
        assert_close(render_solid(&mut renderer), [255, 0, 0], "BT.601 limited I420");

        // BT.709 limited sample: Y=63, U=102, V=240 -> ~(255, 0, 0)
        let y709 = vec![63u8; 16];
        let u709 = vec![102u8; 4];
        let v709 = vec![240u8; 4];
        renderer.update_video_i420(
            vid_id,
            4,
            4,
            VideoColorParams {
                matrix: 1,
                range: 0,
            },
            &y709,
            4,
            &u709,
            2,
            &v709,
            2,
        );
        assert_close(render_solid(&mut renderer), [255, 0, 0], "BT.709 limited I420");

        // BT.601 full-range mid-gray: Y=128, U=128, V=128 -> ~(128, 128, 128) via NV12 strided UV.
        let y_full = vec![128u8; 16];
        let uv_strided: Vec<u8> = (0..2).flat_map(|_| [128, 128, 128, 128, 0, 0, 0, 0]).collect();
        renderer.update_video_nv12(
            vid_id,
            4,
            4,
            VideoColorParams {
                matrix: 0,
                range: 1,
            },
            &y_full,
            4,
            &uv_strided,
            8,
        );
        assert_close(render_solid(&mut renderer), [128, 128, 128], "BT.601 full NV12");
    }

    #[test]
    fn oversized_texture_downscales_safely_without_gpu_panic() {
        use playless_assets::TextureData;
        use playless_render::{
            BlendMode, RenderScene, SceneLayer, SpriteBatch, SpriteInstance, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let w = 16u32;
        let h = 9449u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            rgba.extend_from_slice(&[200, 80, 40, 255]);
        }
        let oversized = TextureData { width: w, height: h, rgba };
        renderer.register_texture(TextureId(99_001), &oversized);
        let scene = RenderScene {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            resolution: [32.0, 32.0],
            music_time_secs: 0.0,
            beat: 0.0,
            layers: vec![SceneLayer {
                layer_id: 0,
                sort_key: 10,
                clip_rect: None,
                sprites: vec![SpriteBatch {
                    texture: TextureId(99_001),
                    blend: BlendMode::Alpha,
                    instances: vec![SpriteInstance {
                        pos: [16.0, 16.0],
                        size: [32.0, 32.0],
                        rotation: 0.0,
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        color: [1.0, 1.0, 1.0, 1.0],
                    }],
                }],
                meshes: vec![],
                texts: vec![],
            }],
            ..Default::default()
        };
        let frame = renderer.render_scene_rgba(&scene, 32, 32).expect("render oversized");
        let mid = (16 * 32 + 16) * 4;
        assert!((frame[mid] as i32 - 200).abs() <= 3);
        assert!((frame[mid + 1] as i32 - 80).abs() <= 3);
        assert!((frame[mid + 2] as i32 - 40).abs() <= 3);
    }

    #[test]
    fn offscreen_inverted_mask_and_adjustment_blend_work_on_gpu() {
        use playless_render::{
            BlendMode, MaskMode, PostFxPass, RenderScene, SceneEffectBlend, SceneLayer,
            SceneLayerMask, SpriteBatch, SpriteInstance, TextureId,
        };
        let mut renderer = HeadlessRenderer::new().expect("headless renderer");
        let full_red = SpriteBatch {
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
            instances: vec![SpriteInstance {
                pos: [32.0, 32.0],
                size: [64.0, 64.0],
                rotation: 0.0,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                color: [1.0, 0.0, 0.0, 1.0],
            }],
        };
        let center_hole = SceneLayerMask {
            mode: MaskMode::Clip,
            invert: true,
            feather_px: 0.0,
            opacity: 1.0,
            sprites: vec![SpriteBatch {
                texture: TextureId::WHITE,
                blend: BlendMode::Alpha,
                instances: vec![SpriteInstance {
                    pos: [32.0, 32.0],
                    size: [24.0, 24.0],
                    rotation: 0.0,
                    uv_rect: [0.0, 0.0, 1.0, 1.0],
                    color: [1.0, 1.0, 1.0, 1.0],
                }],
            }],
            meshes: vec![],
            texts: vec![],
        };
        let scene = RenderScene {
            clear_color: [0.0, 0.0, 0.0, 1.0],
            resolution: [64.0, 64.0],
            music_time_secs: 0.0,
            beat: 0.0,
            layers: vec![SceneLayer {
                layer_id: 0,
                sort_key: 100,
                clip_rect: None,
                sprites: vec![full_red],
                meshes: vec![],
                texts: vec![],
            }],
            effects: vec![PostFxPass {
                sort_key: 500,
                shader: ShaderId::GRAYSCALE,
                params: {
                    let mut p = [0.0; 64];
                    p[0] = 1.0;
                    p
                },
                target_range: (50, 200),
                exclusive: false,
            }],
            layer_masks: vec![((0, 100), vec![center_hole])],
            effect_blends: vec![SceneEffectBlend {
                effect_sort_key: 500,
                opacity: 0.5,
                tint: [1.0, 1.0, 1.0, 1.0],
                masks: vec![],
            }],
        };
        let frame = renderer.render_scene_rgba(&scene, 64, 64).expect("render masked");
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 64 + x) * 4;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };
        // Center is inverted-clipped away -> background black.
        assert_eq!(px(32, 32), [0, 0, 0, 255]);
        // Corner is red (255,0,0) blended 50% with grayscale (76,76,76) -> ~(165, 38, 38).
        let corner = px(4, 4);
        assert!((corner[0] as i32 - 165).abs() <= 4, "corner={corner:?}");
        assert!((corner[1] as i32 - 38).abs() <= 4, "corner={corner:?}");
        assert!((corner[2] as i32 - 38).abs() <= 4, "corner={corner:?}");
    }
}
