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
        if width == 0 || height == 0 {
            return Err("width and height must be positive".to_string());
        }

        let (texture, view) = self.create_target_texture(width, height, "headless_scene_target");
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
                view: &view,
                width,
                height,
            },
            scene,
        );

        self.submit_and_readback(encoder, &texture, width, height)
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

    fn create_target_texture(
        &self,
        width: u32,
        height: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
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

    fn submit_and_readback(
        &self,
        mut encoder: wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless_readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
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

        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| format!("device poll failed: {e:?}"))?;
        rx.recv()
            .map_err(|e| format!("map_async channel error: {e}"))?
            .map_err(|e| format!("map_async failed: {e:?}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e}"))?;
        let mut rgba = vec![0u8; (unpadded_bytes_per_row as usize) * (height as usize)];
        for row in 0..height as usize {
            let src_start = row * padded_bytes_per_row as usize;
            let dst_start = row * unpadded_bytes_per_row as usize;
            rgba[dst_start..dst_start + unpadded_bytes_per_row as usize]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_bytes_per_row as usize]);
        }
        drop(mapped);
        staging.unmap();

        Ok(rgba)
    }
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
