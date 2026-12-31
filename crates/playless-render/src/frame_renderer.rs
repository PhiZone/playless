use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use playless_assets::font::{DynamicAlphaFontAtlas, default_font_stack};
use playless_assets::text_layout::{
    FontFaceData, FontStackLookup, ShapedTextLayout, TextAlignMode, TextClusterTransform,
    TextDirection, TextLayoutStyle, TextOrientation, TextOverflowMode, TextStrokeStyle,
    TextStyleSpan, TextWrapMode, TextWritingMode, layout_rich_text,
};
use playless_assets::shader::{all_builtin_shaders, validate_post_fx_wgsl};
use playless_assets::texture::TextureData;

use crate::scene::{
    BlendMode, FontId, MaskMode, MeshBatch, MeshVertex, PostFxPass, RenderScene, SceneEffectBlend,
    SceneLayer, SceneLayerMask, ShaderId, SpriteBatch, SpriteInstance, TextAlign, TextRun,
    TextureId,
};
use crate::{Globals, create_buffer_with_data};

const UNIT_QUAD_VERTICES: [[f32; 2]; 4] = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
const UNIT_QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

const VERTEX_ATTRS_POS2: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
const SPRITE_INSTANCE_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    1 => Float32x2,
    2 => Float32x2,
    3 => Float32,
    4 => Float32x4,
    5 => Float32x4,
];
const MESH_VERTEX_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32x2,
    2 => Float32x4,
];

const FX_SLOT_STRIDE: u64 = 256;
const MAX_FX_SLOTS: usize = 64;
const AUX_UBO_SLOTS: usize = 128;
const TEXT_LAYOUT_CACHE_MAX: usize = 512;
/// Multisample count used by the direct non-PostFX scene pass (4x is guaranteed by WebGPU).
const MSAA_SAMPLES: u32 = 4;

const MASK_BLUR_WGSL: &str = r#"
struct Globals {
    resolution: vec2<f32>,
    music_time_secs: f32,
    beat: f32,
}
struct AuxParams {
    p0: vec4<f32>,
    p1: vec4<f32>,
}
@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;
@group(2) @binding(0) var<uniform> aux: AuxParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let dir = aux.p0.xy;
    let radius = max(aux.p0.z, 0.5);
    let inv_res = 1.0 / max(globals.resolution, vec2<f32>(1.0, 1.0));
    let step_uv = dir * inv_res * (radius / 4.0);
    let w0 = 0.22702703;
    let w1 = 0.19459459;
    let w2 = 0.12162162;
    let w3 = 0.05405405;
    let w4 = 0.01621622;
    var acc = textureSampleLevel(src_tex, src_sampler, uv, 0.0) * w0;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv + step_uv * 1.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w1;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv - step_uv * 1.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w1;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv + step_uv * 2.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w2;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv - step_uv * 2.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w2;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv + step_uv * 3.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w3;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv - step_uv * 3.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w3;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv + step_uv * 4.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w4;
    acc = acc + textureSampleLevel(src_tex, src_sampler, clamp(uv - step_uv * 4.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * w4;
    return acc;
}
"#;

const MASK_BLEND_WGSL: &str = r#"
struct AuxParams {
    p0: vec4<f32>,
    p1: vec4<f32>,
}
@group(0) @binding(0) var primary_tex: texture_2d<f32>;
@group(0) @binding(1) var primary_sampler: sampler;
@group(1) @binding(0) var secondary_tex: texture_2d<f32>;
@group(1) @binding(1) var secondary_sampler: sampler;
@group(2) @binding(0) var mask_tex: texture_2d<f32>;
@group(2) @binding(1) var mask_sampler: sampler;
@group(3) @binding(0) var<uniform> aux: AuxParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let primary = textureSampleLevel(primary_tex, primary_sampler, uv, 0.0);
    let mask_s = textureSampleLevel(mask_tex, mask_sampler, uv, 0.0);
    let op_kind = aux.p0.x;
    let mask_mode = aux.p0.y;
    let invert = aux.p0.z;
    let opacity = clamp(aux.p0.w, 0.0, 1.0);

    var cov = mask_s.a;
    if mask_mode > 1.5 {
        let luma = dot(mask_s.rgb, vec3<f32>(0.299, 0.587, 0.114));
        cov = clamp(luma, 0.0, 1.0);
    }
    if invert > 0.5 {
        cov = 1.0 - cov;
    }
    cov = clamp(cov, 0.0, 1.0);

    if op_kind < 0.5 {
        let factor = mix(1.0, cov, opacity);
        return primary * factor;
    }
    let secondary = textureSampleLevel(secondary_tex, secondary_sampler, uv, 0.0);
    let tint = aux.p1;
    let tinted = vec4<f32>(secondary.rgb * tint.rgb * tint.a, secondary.a * tint.a);
    let w = clamp(opacity * cov, 0.0, 1.0);
    return mix(primary, tinted, w);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct AuxUniform {
    p0: [f32; 4],
    p1: [f32; 4],
    _pad: [f32; 56],
}

const _: () = assert!(size_of::<AuxUniform>() as u64 == FX_SLOT_STRIDE);

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct EffectUniform {
    params: [f32; playless_draw::FX_PARAM_COUNT],
}

const _: () = assert!(size_of::<EffectUniform>() as u64 == FX_SLOT_STRIDE);

/// Color conversion parameters passed to `yuv_convert.wgsl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VideoColorParams {
    /// `0` = BT.601, `1` = BT.709, `2` = BT.2020.
    pub matrix: u32,
    /// `0` = Limited/TV range, `1` = Full/PC range.
    pub range: u32,
}

impl Default for VideoColorParams {
    fn default() -> Self {
        Self {
            matrix: 0,
            range: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct YuvUniform {
    config: [u32; 4],
    uv_scale: [f32; 4],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VideoPlaneFormat {
    I420,
    Nv12,
}

struct VideoPlaneState {
    format: VideoPlaneFormat,
    width: u32,
    height: u32,
    chroma_w: u32,
    chroma_h: u32,
    tex_y: wgpu::Texture,
    tex_u_or_uv: wgpu::Texture,
    tex_v: wgpu::Texture,
    ubo: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct VideoGpuSlot {
    width: u32,
    height: u32,
    rgba_texture: wgpu::Texture,
    rgba_view: wgpu::TextureView,
    planes: Option<VideoPlaneState>,
    dirty: bool,
}

struct GpuTexture {
    texture: wgpu::Texture,
    _view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

struct CachedTextLayout {
    font: FontId,
    size_px_bits: u32,
    color_bits: [u32; 4],
    align: TextAlign,
    anchor_bits: [u32; 2],
    rotation_bits: u32,
    scale_bits: [u32; 2],
    max_width_bits: Option<u32>,
    text: String,
    typography: Option<Box<playless_draw::TextTypography>>,
    layout: Arc<(ShapedTextLayout, [f32; 2])>,
    last_used_frame: u64,
}

impl CachedTextLayout {
    fn from_run(
        run: &TextRun,
        layout: Arc<(ShapedTextLayout, [f32; 2])>,
        frame: u64,
    ) -> Self {
        Self {
            font: run.font,
            size_px_bits: run.size_px.to_bits(),
            color_bits: [
                run.color[0].to_bits(),
                run.color[1].to_bits(),
                run.color[2].to_bits(),
                run.color[3].to_bits(),
            ],
            align: run.align,
            anchor_bits: [run.anchor[0].to_bits(), run.anchor[1].to_bits()],
            rotation_bits: run.rotation.to_bits(),
            scale_bits: [run.scale[0].to_bits(), run.scale[1].to_bits()],
            max_width_bits: run.max_width.map(f32::to_bits),
            text: run.text.clone(),
            typography: run.typography.clone(),
            layout,
            last_used_frame: frame,
        }
    }

    #[inline]
    fn matches(&self, run: &TextRun) -> bool {
        self.font == run.font
            && self.size_px_bits == run.size_px.to_bits()
            && self.color_bits
                == [
                    run.color[0].to_bits(),
                    run.color[1].to_bits(),
                    run.color[2].to_bits(),
                    run.color[3].to_bits(),
                ]
            && self.align == run.align
            && self.anchor_bits == [run.anchor[0].to_bits(), run.anchor[1].to_bits()]
            && self.rotation_bits == run.rotation.to_bits()
            && self.scale_bits == [run.scale[0].to_bits(), run.scale[1].to_bits()]
            && self.max_width_bits == run.max_width.map(f32::to_bits)
            && self.text == run.text
            && self.typography == run.typography
    }
}

fn hash_text_run_layout_key(run: &TextRun) -> u64 {
    let mut h = DefaultHasher::new();
    run.font.hash(&mut h);
    run.size_px.to_bits().hash(&mut h);
    for c in run.color {
        c.to_bits().hash(&mut h);
    }
    run.align.hash(&mut h);
    run.anchor[0].to_bits().hash(&mut h);
    run.anchor[1].to_bits().hash(&mut h);
    run.rotation.to_bits().hash(&mut h);
    run.scale[0].to_bits().hash(&mut h);
    run.scale[1].to_bits().hash(&mut h);
    run.max_width.map(f32::to_bits).hash(&mut h);
    run.text.hash(&mut h);
    if let Some(typo) = &run.typography {
        1u8.hash(&mut h);
        for f in &typo.fallback_fonts {
            f.0.hash(&mut h);
        }
        typo.line_height.map(f32::to_bits).hash(&mut h);
        typo.tracking_px.to_bits().hash(&mut h);
        typo.direction.hash(&mut h);
        typo.writing_mode.hash(&mut h);
        typo.orientation.hash(&mut h);
        typo.align_mode.hash(&mut h);
        typo.language.hash(&mut h);
        typo.box_size
            .map(|b| [b[0].to_bits(), b[1].to_bits()])
            .hash(&mut h);
        typo.wrap.hash(&mut h);
        typo.overflow.hash(&mut h);
        for (tag, v) in &typo.axes {
            tag.hash(&mut h);
            v.to_bits().hash(&mut h);
        }
        typo.features.hash(&mut h);
        if let Some(st) = &typo.stroke {
            1u8.hash(&mut h);
            for c in st.color {
                c.to_bits().hash(&mut h);
            }
            st.width_px.to_bits().hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        typo.spans.len().hash(&mut h);
        for sp in &typo.spans {
            sp.range.hash(&mut h);
            sp.font.map(|f| f.0).hash(&mut h);
            sp.size_px.map(f32::to_bits).hash(&mut h);
            sp.tracking_px.map(f32::to_bits).hash(&mut h);
            sp.color
                .map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits()])
                .hash(&mut h);
            sp.language.hash(&mut h);
        }
        typo.cluster_transforms.len().hash(&mut h);
        for ct in &typo.cluster_transforms {
            ct.offset[0].to_bits().hash(&mut h);
            ct.offset[1].to_bits().hash(&mut h);
            ct.rotation.to_bits().hash(&mut h);
            ct.scale[0].to_bits().hash(&mut h);
            ct.scale[1].to_bits().hash(&mut h);
            for c in ct.color_mul {
                c.to_bits().hash(&mut h);
            }
        }
    } else {
        0u8.hash(&mut h);
    }
    h.finish()
}

pub struct RenderTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone)]
enum DrawOp {
    Sprite {
        blend: BlendMode,
        texture: TextureId,
        instance_start: u32,
        instance_end: u32,
    },
    Mesh {
        blend: BlendMode,
        texture: TextureId,
        index_start: u32,
        index_end: u32,
        base_vertex: i32,
    },
    Text {
        font: FontId,
        instance_start: u32,
        instance_end: u32,
    },
}

struct GpuFont {
    atlas: DynamicAlphaFontAtlas,
    tex: GpuTexture,
}

struct StagedMask {
    mode: MaskMode,
    invert: bool,
    feather_px: f32,
    opacity: f32,
    ops: Vec<DrawOp>,
}

struct StagedEffectBlend {
    opacity: f32,
    tint: [f32; 4],
    masks: Vec<StagedMask>,
}

struct LayerOps {
    layer_id: u32,
    sort_key: i32,
    clip_rect: Option<[u32; 4]>,
    ops: Vec<DrawOp>,
    masks: Vec<StagedMask>,
}

#[derive(Clone)]
struct EffectItem {
    slot: usize,
    sort_key: i32,
    shader: ShaderId,
}

#[derive(Clone)]
struct RangeNode {
    lo: i32,
    hi: i32,
    exclusive: bool,
    priority: usize,
    chain: Vec<EffectItem>,
    children: Vec<RangeNode>,
}

struct ScratchSlot {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    bg: wgpu::BindGroup,
}

struct MainMsaaTarget {
    width: u32,
    height: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct ScratchPool {
    width: u32,
    height: u32,
    slots: Vec<ScratchSlot>,
}

struct RangePlan {
    roots: Vec<RangeNode>,
    max_depth: usize,
}

/// Multi-layer renderer supporting textured sprites, alpha & additive blends,
/// dynamic indexed meshes/ribbons, dynamic TrueType/OpenType text, and depth-ranged Post-FX
/// under `PlaylessShaderABI`.
pub struct FrameRenderer {
    target_format: wgpu::TextureFormat,
    max_texture_dim: u32,
    globals_buffer: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    post_fx_pipeline_layout: wgpu::PipelineLayout,
    sampler_linear: wgpu::Sampler,

    sprite_alpha: wgpu::RenderPipeline,
    sprite_add: wgpu::RenderPipeline,
    mesh_alpha: wgpu::RenderPipeline,
    mesh_add: wgpu::RenderPipeline,
    sprite_alpha_1x: wgpu::RenderPipeline,
    sprite_add_1x: wgpu::RenderPipeline,
    mesh_alpha_1x: wgpu::RenderPipeline,
    mesh_add_1x: wgpu::RenderPipeline,
    post_fx_pipelines: HashMap<ShaderId, wgpu::RenderPipeline>,
    composite_pipeline: wgpu::RenderPipeline,
    mask_blur_pipeline: wgpu::RenderPipeline,
    mask_blend_pipeline: wgpu::RenderPipeline,
    yuv_bgl: wgpu::BindGroupLayout,
    yuv_pipeline: wgpu::RenderPipeline,
    video_slots: HashMap<TextureId, VideoGpuSlot>,

    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,
    sprite_inst_vb: wgpu::Buffer,
    sprite_inst_cap: usize,
    text_inst_vb: wgpu::Buffer,
    text_inst_cap: usize,
    mesh_vb: wgpu::Buffer,
    mesh_v_cap: usize,
    mesh_ib: wgpu::Buffer,
    mesh_i_cap: usize,

    fx_ubo: wgpu::Buffer,
    fx_bg: wgpu::BindGroup,
    aux_ubo: wgpu::Buffer,
    aux_bg: wgpu::BindGroup,

    textures: HashMap<TextureId, GpuTexture>,
    fonts: HashMap<FontId, GpuFont>,
    scratch_pool: Option<ScratchPool>,
    main_msaa: Option<MainMsaaTarget>,

    // Reusable CPU staging buffers to eliminate per-frame allocations after warm-up.
    cpu_sprites: Vec<SpriteInstance>,
    cpu_texts: Vec<SpriteInstance>,
    cpu_mesh_verts: Vec<MeshVertex>,
    cpu_mesh_indices: Vec<u32>,
    cpu_fx_ubo: Vec<u8>,

    // Bounded text shaping/layout cache (invalidated whenever fonts change).
    text_layout_cache: HashMap<u64, Vec<CachedTextLayout>>,
    text_layout_cache_count: usize,
    frame_counter: u64,
}

pub const MAX_POST_FX_SLOTS: usize = MAX_FX_SLOTS;

impl FrameRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_globals_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<Globals>() as u64),
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let fx_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame_fx_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(size_of::<EffectUniform>() as u64),
                },
                count: None,
            }],
        });

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_globals_ubo"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_globals_bg"),
            layout: &globals_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buffer.as_entire_binding(),
            }],
        });

        let fx_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_fx_ubo"),
            size: FX_SLOT_STRIDE * MAX_FX_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fx_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_fx_bg"),
            layout: &fx_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &fx_ubo,
                    offset: 0,
                    size: NonZeroU64::new(size_of::<EffectUniform>() as u64),
                }),
            }],
        });

        let aux_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_aux_ubo"),
            size: FX_SLOT_STRIDE * AUX_UBO_SLOTS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let aux_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame_aux_bg"),
            layout: &fx_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &aux_ubo,
                    offset: 0,
                    size: NonZeroU64::new(size_of::<AuxUniform>() as u64),
                }),
            }],
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("frame_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame_draw_layout"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });

        let post_fx_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("frame_post_fx_layout"),
                bind_group_layouts: &[Some(&globals_bgl), Some(&tex_bgl), Some(&fx_bgl)],
                immediate_size: 0,
            });

        let composite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("frame_composite_layout"),
            bind_group_layouts: &[Some(&tex_bgl)],
            immediate_size: 0,
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}
{}",
                    include_str!("post_fx_vs.wgsl"),
                    include_str!("composite_fs.wgsl")
                )
                .into(),
            ),
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("frame_composite_pipeline"),
            layout: Some(&composite_layout),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let yuv_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("video_yuv_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<YuvUniform>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let yuv_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("video_yuv_layout"),
            bind_group_layouts: &[Some(&yuv_bgl)],
            immediate_size: 0,
        });
        let yuv_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("video_yuv_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}",
                    include_str!("post_fx_vs.wgsl"),
                    include_str!("yuv_convert.wgsl")
                )
                .into(),
            ),
        });
        let yuv_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("video_yuv_pipeline"),
            layout: Some(&yuv_layout),
            vertex: wgpu::VertexState {
                module: &yuv_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &yuv_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sprite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sprite.wgsl").into()),
        });
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("mesh.wgsl").into()),
        });

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };

        let sprite_alpha = create_sprite_pipeline(
            device,
            &draw_layout,
            &sprite_shader,
            target_format,
            wgpu::BlendState::ALPHA_BLENDING,
            MSAA_SAMPLES,
            "sprite_alpha",
        );
        let sprite_add = create_sprite_pipeline(
            device,
            &draw_layout,
            &sprite_shader,
            target_format,
            additive_blend,
            MSAA_SAMPLES,
            "sprite_add",
        );

        let mesh_alpha = create_mesh_pipeline(
            device,
            &draw_layout,
            &mesh_shader,
            target_format,
            wgpu::BlendState::ALPHA_BLENDING,
            MSAA_SAMPLES,
            "mesh_alpha",
        );
        let mesh_add = create_mesh_pipeline(
            device,
            &draw_layout,
            &mesh_shader,
            target_format,
            additive_blend,
            MSAA_SAMPLES,
            "mesh_add",
        );

        let sprite_alpha_1x = create_sprite_pipeline(
            device,
            &draw_layout,
            &sprite_shader,
            target_format,
            wgpu::BlendState::ALPHA_BLENDING,
            1,
            "sprite_alpha_1x",
        );
        let sprite_add_1x = create_sprite_pipeline(
            device,
            &draw_layout,
            &sprite_shader,
            target_format,
            additive_blend,
            1,
            "sprite_add_1x",
        );

        let mesh_alpha_1x = create_mesh_pipeline(
            device,
            &draw_layout,
            &mesh_shader,
            target_format,
            wgpu::BlendState::ALPHA_BLENDING,
            1,
            "mesh_alpha_1x",
        );
        let mesh_add_1x = create_mesh_pipeline(
            device,
            &draw_layout,
            &mesh_shader,
            target_format,
            additive_blend,
            1,
            "mesh_add_1x",
        );

        let quad_vb = create_buffer_with_data(
            device,
            "frame_quad_vb",
            wgpu::BufferUsages::VERTEX,
            bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
        );
        let quad_ib = create_buffer_with_data(
            device,
            "frame_quad_ib",
            wgpu::BufferUsages::INDEX,
            bytemuck::cast_slice(&UNIT_QUAD_INDICES),
        );

        let sprite_inst_cap = 1024;
        let sprite_inst_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_sprite_inst_vb"),
            size: (sprite_inst_cap * size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let text_inst_cap = 512;
        let text_inst_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_text_inst_vb"),
            size: (text_inst_cap * size_of::<SpriteInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mesh_v_cap = 1024;
        let mesh_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_mesh_vb"),
            size: (mesh_v_cap * size_of::<MeshVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mesh_i_cap = 2048;
        let mesh_ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_mesh_ib"),
            size: (mesh_i_cap * size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mask_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mask_blur_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{}", include_str!("post_fx_vs.wgsl"), MASK_BLUR_WGSL).into(),
            ),
        });
        let mask_blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mask_blur_pipeline"),
            layout: Some(&post_fx_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mask_blur_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mask_blur_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let mask_blend_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mask_blend_layout"),
            bind_group_layouts: &[
                Some(&tex_bgl),
                Some(&tex_bgl),
                Some(&tex_bgl),
                Some(&fx_bgl),
            ],
            immediate_size: 0,
        });
        let mask_blend_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mask_blend_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{}", include_str!("post_fx_vs.wgsl"), MASK_BLEND_WGSL).into(),
            ),
        });
        let mask_blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mask_blend_pipeline"),
            layout: Some(&mask_blend_layout),
            vertex: wgpu::VertexState {
                module: &mask_blend_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mask_blend_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let max_texture_dim = device.limits().max_texture_dimension_2d.max(1);
        let white = upload_texture(
            device,
            queue,
            &tex_bgl,
            &sampler_linear,
            &TextureData::solid_white(),
            "white_tex",
            false,
            max_texture_dim,
        );
        let mut textures = HashMap::new();
        textures.insert(TextureId::WHITE, white);

        let mut fonts = HashMap::new();
        fonts.insert(
            FontId::DEFAULT,
            create_default_gpu_font(device, queue, &tex_bgl, &sampler_linear, max_texture_dim),
        );

        let mut renderer = Self {
            target_format,
            max_texture_dim,
            globals_buffer,
            globals_bg,
            tex_bgl,
            post_fx_pipeline_layout,
            sampler_linear,
            sprite_alpha,
            sprite_add,
            mesh_alpha,
            mesh_add,
            sprite_alpha_1x,
            sprite_add_1x,
            mesh_alpha_1x,
            mesh_add_1x,
            post_fx_pipelines: HashMap::new(),
            composite_pipeline,
            mask_blur_pipeline,
            mask_blend_pipeline,
            yuv_bgl,
            yuv_pipeline,
            video_slots: HashMap::new(),
            quad_vb,
            quad_ib,
            sprite_inst_vb,
            sprite_inst_cap,
            text_inst_vb,
            text_inst_cap,
            mesh_vb,
            mesh_v_cap,
            mesh_ib,
            mesh_i_cap,
            fx_ubo,
            fx_bg,
            aux_ubo,
            aux_bg,
            textures,
            fonts,
            scratch_pool: None,
            main_msaa: None,
            cpu_sprites: Vec::with_capacity(1024),
            cpu_texts: Vec::with_capacity(256),
            cpu_mesh_verts: Vec::with_capacity(512),
            cpu_mesh_indices: Vec::with_capacity(1024),
            cpu_fx_ubo: Vec::new(),
            text_layout_cache: HashMap::with_capacity(64),
            text_layout_cache_count: 0,
            frame_counter: 0,
        };

        for (id, wgsl) in all_builtin_shaders() {
            renderer
                .register_post_fx_shader(device, ShaderId(id), wgsl)
                .unwrap_or_else(|e| panic!("valid builtin shader {id}: {e}"));
        }

        renderer
    }

    /// Registers a dynamic TrueType/OpenType font stack under `id` (with ordered fallback faces).
    pub fn register_truetype_font(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: FontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String> {
        let weighted: Vec<(Vec<u8>, f32)> = font_files.into_iter().map(|b| (b, 1.0)).collect();
        self.register_font_faces(device, queue, id, &weighted)
    }

    /// Registers a dynamic font stack with per-face scale calibration under `id`.
    pub fn register_font_faces(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: FontId,
        font_faces: &[(Vec<u8>, f32)],
    ) -> Result<(), String> {
        let atlas = DynamicAlphaFontAtlas::from_font_faces(font_faces).map_err(|e| e.0)?;
        let tex = upload_texture(
            device,
            queue,
            &self.tex_bgl,
            &self.sampler_linear,
            &TextureData {
                width: atlas.width,
                height: atlas.height,
                rgba: atlas.rgba.clone(),
            },
            "dynamic_font_atlas",
            false,
            self.max_texture_dim,
        );
        self.fonts.insert(id, GpuFont { atlas, tex });
        self.invalidate_text_layout_cache();
        Ok(())
    }

    /// Removes a previously registered font stack under `id` (preserving `FontId::DEFAULT`).
    pub fn unregister_font(&mut self, id: FontId) -> bool {
        if id == FontId::DEFAULT {
            return false;
        }
        let removed = self.fonts.remove(&id).is_some();
        if removed {
            self.invalidate_text_layout_cache();
        }
        removed
    }

    /// Resets `FontId::DEFAULT` back to the embedded default TrueType font and removes custom fonts.
    pub fn reset_fonts_to_default(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let default_font = create_default_gpu_font(
            device,
            queue,
            &self.tex_bgl,
            &self.sampler_linear,
            self.max_texture_dim,
        );
        self.fonts.retain(|id, _| {
            *id == FontId::DEFAULT
                || id.0 == playless_draw::FontId::PROTOCOL_DISPLAY.0
                || id.0 == playless_draw::FontId::PROTOCOL_BODY.0
                || id.0 == playless_draw::FontId::NOCTURNE_UI.0
        });
        self.fonts.insert(FontId::DEFAULT, default_font);
        self.invalidate_text_layout_cache();
    }

    fn invalidate_text_layout_cache(&mut self) {
        self.text_layout_cache.clear();
        self.text_layout_cache_count = 0;
    }

    fn get_or_layout_text_run(&mut self, run: &TextRun) -> Arc<(ShapedTextLayout, [f32; 2])> {
        let hash = hash_text_run_layout_key(run);
        let frame = self.frame_counter;
        if let Some(bucket) = self.text_layout_cache.get_mut(&hash) {
            for entry in bucket.iter_mut() {
                if entry.matches(run) {
                    entry.last_used_frame = frame;
                    return Arc::clone(&entry.layout);
                }
            }
        }
        if self.text_layout_cache_count >= TEXT_LAYOUT_CACHE_MAX {
            let cutoff = frame.saturating_sub(2);
            let mut remaining = 0usize;
            self.text_layout_cache.retain(|_, bucket| {
                bucket.retain(|e| e.last_used_frame >= cutoff);
                remaining += bucket.len();
                !bucket.is_empty()
            });
            if remaining >= TEXT_LAYOUT_CACHE_MAX {
                self.text_layout_cache.clear();
                remaining = 0;
            }
            self.text_layout_cache_count = remaining;
        }
        let layout = Arc::new(layout_text_run(&self.fonts, run));
        self.text_layout_cache
            .entry(hash)
            .or_default()
            .push(CachedTextLayout::from_run(run, Arc::clone(&layout), frame));
        self.text_layout_cache_count += 1;
        layout
    }

    /// Configures a stricter maximum 2D texture dimension cap (always clamped to the device limit).
    pub fn set_max_texture_dim(&mut self, max_dim: u32) {
        self.max_texture_dim = max_dim.max(1).min(self.max_texture_dim);
    }

    #[inline]
    pub fn max_texture_dim(&self) -> u32 {
        self.max_texture_dim
    }

    pub fn register_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: TextureId,
        data: &TextureData,
    ) {
        let limit = self
            .max_texture_dim
            .min(device.limits().max_texture_dimension_2d.max(1));
        let tex = upload_texture(
            device,
            queue,
            &self.tex_bgl,
            &self.sampler_linear,
            data,
            "user_tex",
            true,
            limit,
        );
        self.textures.insert(id, tex);
    }

    /// Removes a previously registered texture under `id`, releasing its GPU resources.
    /// Protects `TextureId::WHITE` (`TextureId(0)`) and cleans up any matching video slot.
    pub fn unregister_texture(&mut self, id: TextureId) -> bool {
        if id == TextureId::WHITE {
            return false;
        }
        self.video_slots.remove(&id);
        self.textures.remove(&id).is_some()
    }

    /// Ensures a persistent, non-mipmapped `Rgba8Unorm` video target texture exists under `id`.
    /// Recreates only when dimensions change so steady-state video playback allocates nothing.
    pub fn ensure_video_rgba_texture(
        &mut self,
        device: &wgpu::Device,
        id: TextureId,
        width: u32,
        height: u32,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        if self
            .video_slots
            .get(&id)
            .is_some_and(|s| s.width == w && s.height == h)
        {
            return;
        }
        let rgba_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("video_rgba_tex"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let rgba_view = rgba_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("video_rgba_bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&rgba_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler_linear),
                },
            ],
        });
        self.textures.insert(
            id,
            GpuTexture {
                texture: rgba_texture.clone(),
                _view: rgba_view.clone(),
                bind_group,
                width: w,
                height: h,
            },
        );
        self.video_slots.insert(
            id,
            VideoGpuSlot {
                width: w,
                height: h,
                rgba_texture,
                rgba_view,
                planes: None,
                dirty: false,
            },
        );
    }

    /// Uploads tightly packed or strided RGBA8 pixels directly into the persistent video target.
    pub fn update_video_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: TextureId,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        rgba: &[u8],
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let min_stride = w.saturating_mul(4);
        let stride = bytes_per_row.max(min_stride);
        if rgba.len() < (stride as usize).saturating_mul((h - 1) as usize) + min_stride as usize {
            return;
        }
        self.ensure_video_rgba_texture(device, id, w, h);
        let slot = self.video_slots.get_mut(&id).expect("video slot created");
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &slot.rgba_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        slot.dirty = false;
    }

    /// Uploads planar I420 (`Y`, `U`, `V`) data and schedules a GPU conversion blit before draw.
    #[allow(clippy::too_many_arguments)]
    pub fn update_video_i420(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: TextureId,
        width: u32,
        height: u32,
        color: VideoColorParams,
        y: &[u8],
        y_stride: u32,
        u: &[u8],
        u_stride: u32,
        v: &[u8],
        v_stride: u32,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        if !plane_slice_valid(y, w, h, y_stride, 1)
            || !plane_slice_valid(u, cw, ch, u_stride, 1)
            || !plane_slice_valid(v, cw, ch, v_stride, 1)
        {
            return;
        }
        self.ensure_video_rgba_texture(device, id, w, h);
        let slot = self.video_slots.get_mut(&id).expect("video slot created");
        ensure_video_planes(
            device,
            &self.yuv_bgl,
            &self.sampler_linear,
            slot,
            VideoPlaneFormat::I420,
            w,
            h,
            cw,
            ch,
        );
        let planes = slot.planes.as_ref().expect("planes initialized");
        write_plane(queue, &planes.tex_y, w, h, y_stride, y);
        write_plane(queue, &planes.tex_u_or_uv, cw, ch, u_stride, u);
        write_plane(queue, &planes.tex_v, cw, ch, v_stride, v);
        let ubo = YuvUniform {
            config: [color.matrix, color.range, 0, 0],
            uv_scale: [1.0, 1.0, 0.0, 0.0],
        };
        queue.write_buffer(&planes.ubo, 0, bytemuck::bytes_of(&ubo));
        slot.dirty = true;
    }

    /// Uploads semi-planar NV12 (`Y`, interleaved `UV`) data and schedules a GPU conversion blit.
    #[allow(clippy::too_many_arguments)]
    pub fn update_video_nv12(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: TextureId,
        width: u32,
        height: u32,
        color: VideoColorParams,
        y: &[u8],
        y_stride: u32,
        uv: &[u8],
        uv_stride: u32,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        if !plane_slice_valid(y, w, h, y_stride, 1)
            || !plane_slice_valid(uv, cw, ch, uv_stride, 2)
        {
            return;
        }
        self.ensure_video_rgba_texture(device, id, w, h);
        let slot = self.video_slots.get_mut(&id).expect("video slot created");
        ensure_video_planes(
            device,
            &self.yuv_bgl,
            &self.sampler_linear,
            slot,
            VideoPlaneFormat::Nv12,
            w,
            h,
            cw,
            ch,
        );
        let planes = slot.planes.as_ref().expect("planes initialized");
        write_plane(queue, &planes.tex_y, w, h, y_stride, y);
        write_plane(queue, &planes.tex_u_or_uv, cw, ch, uv_stride, uv);
        let ubo = YuvUniform {
            config: [color.matrix, color.range, 1, 0],
            uv_scale: [1.0, 1.0, 0.0, 0.0],
        };
        queue.write_buffer(&planes.ubo, 0, bytemuck::bytes_of(&ubo));
        slot.dirty = true;
    }

    /// Removes a dynamic video slot and its backing GPU textures.
    pub fn remove_video_texture(&mut self, id: TextureId) {
        if self.video_slots.remove(&id).is_some() {
            self.textures.remove(&id);
        }
    }

    /// Exposes the persistent RGBA video texture (e.g. for WebGPU `copyExternalImageToTexture`).
    pub fn video_rgba_texture(&self, id: TextureId) -> Option<&wgpu::Texture> {
        self.video_slots.get(&id).map(|s| &s.rgba_texture)
    }

    fn flush_dirty_videos(&mut self, encoder: &mut wgpu::CommandEncoder) {
        for slot in self.video_slots.values_mut() {
            if !slot.dirty {
                continue;
            }
            slot.dirty = false;
            let Some(planes) = &slot.planes else {
                continue;
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("video_yuv_to_rgba_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.rgba_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.yuv_pipeline);
            pass.set_bind_group(0, &planes.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub fn register_post_fx_shader(
        &mut self,
        device: &wgpu::Device,
        id: ShaderId,
        fragment_wgsl: &str,
    ) -> Result<(), String> {
        validate_post_fx_wgsl(fragment_wgsl).map_err(|e| e.0)?;
        self.compile_post_fx_pipeline(device, id, fragment_wgsl)
    }

    /// Registers a PZC v1 WGSL fragment shader with strict reflection & static budget validation.
    pub fn register_shader(
        &mut self,
        device: &wgpu::Device,
        id: ShaderId,
        fragment_wgsl: &str,
    ) -> Result<playless_assets::ShaderReport, String> {
        let report = playless_assets::validate_shader_wgsl(
            fragment_wgsl,
            playless_assets::ShaderBudget::default(),
        )
        .map_err(|e| e.0)?;
        self.compile_post_fx_pipeline(device, id, fragment_wgsl)?;
        Ok(report)
    }

    /// Removes a previously registered custom post-processing shader pipeline under `id`.
    /// Built-in post-processing shaders remain protected.
    pub fn unregister_shader(&mut self, id: ShaderId) -> bool {
        if all_builtin_shaders().iter().any(|(b, _)| *b == id.0) {
            return false;
        }
        self.post_fx_pipelines.remove(&id).is_some()
    }

    /// Checks whether `scene.effects` fits within `MAX_POST_FX_SLOTS` (including host passes)
    /// without silent truncation.
    pub fn check_effect_budget(scene: &RenderScene, host_reserved_slots: usize) -> Result<(), String> {
        let limit = MAX_FX_SLOTS.saturating_sub(host_reserved_slots);
        if scene.effects.len() > limit {
            return Err(format!(
                "active effect pass count ({}) exceeds frame budget ({limit} available of {MAX_FX_SLOTS})",
                scene.effects.len()
            ));
        }
        Ok(())
    }

    fn compile_post_fx_pipeline(
        &mut self,
        device: &wgpu::Device,
        id: ShaderId,
        fragment_wgsl: &str,
    ) -> Result<(), String> {
        let combined = format!("{}\n{}", include_str!("post_fx_vs.wgsl"), fragment_wgsl);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("playless_post_fx_wgsl"),
            source: wgpu::ShaderSource::Wgsl(combined.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post_fx_pipeline"),
            layout: Some(&self.post_fx_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.post_fx_pipelines.insert(id, pipeline);
        Ok(())
    }

    pub fn render_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: RenderTarget<'_>,
        scene: &RenderScene,
    ) {
        let RenderTarget {
            view: target_view,
            width,
            height,
        } = target;
        let globals = Globals {
            resolution: scene.resolution,
            music_time_secs: scene.music_time_secs,
            beat: scene.beat,
        };
        queue.write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));

        // Convert any updated YUV video planes into their persistent RGBA target before draw.
        self.flush_dirty_videos(encoder);

        // Flatten all scene layers + offscreen masks into disjoint GPU buffer slices first.
        let (layer_ops, staged_blends) = self.stage_scene_buffers(
            device,
            queue,
            &scene.layers,
            &scene.layer_masks,
            &scene.effect_blends,
        );

        let clear = wgpu::Color {
            r: scene.clear_color[0] as f64,
            g: scene.clear_color[1] as f64,
            b: scene.clear_color[2] as f64,
            a: scene.clear_color[3] as f64,
        };

        let any_layer_masks = layer_ops.iter().any(|l| !l.masks.is_empty());

        // Fast path: zero Post-FX passes and zero offscreen layer masks -> single 4x MSAA render
        // pass resolving directly to `target_view` with `StoreOp::Discard`.
        let target_w = width.max(1);
        let target_h = height.max(1);
        if scene.effects.is_empty() && !any_layer_masks {
            let main_msaa_view = self.ensure_main_msaa(device, target_w, target_h);
            self.execute_layer_pass(
                encoder,
                &main_msaa_view,
                Some(target_view),
                target_w,
                target_h,
                wgpu::LoadOp::Clear(clear),
                wgpu::StoreOp::Discard,
                true,
                &layer_ops,
            );
            return;
        }

        let fx_count = scene.effects.len().min(MAX_FX_SLOTS);
        if fx_count > 0 {
            let stride = FX_SLOT_STRIDE as usize;
            let total_bytes = fx_count * stride;
            if self.cpu_fx_ubo.len() < total_bytes {
                self.cpu_fx_ubo.resize(total_bytes, 0);
            }
            for (k, fx) in scene.effects[..fx_count].iter().enumerate() {
                let ubo = EffectUniform { params: fx.params };
                let bytes = bytemuck::bytes_of(&ubo);
                let off = k * stride;
                self.cpu_fx_ubo[off..off + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.fx_ubo, 0, &self.cpu_fx_ubo[..total_bytes]);
        }

        let mut effects: Vec<(usize, PostFxPass)> = scene.effects[..fx_count]
            .iter()
            .copied()
            .enumerate()
            .collect();
        effects.sort_by_key(|(_, e)| e.sort_key);

        let plan = build_range_plan(&effects, &layer_ops);
        if plan.roots.is_empty() && !any_layer_masks {
            let main_msaa_view = self.ensure_main_msaa(device, target_w, target_h);
            self.execute_layer_pass(
                encoder,
                &main_msaa_view,
                Some(target_view),
                target_w,
                target_h,
                wgpu::LoadOp::Clear(clear),
                wgpu::StoreOp::Discard,
                true,
                &layer_ops,
            );
            return;
        }

        self.render_scene_with_ranges(
            device,
            queue,
            encoder,
            target_view,
            target_w,
            target_h,
            clear,
            scene.clear_color,
            &layer_ops,
            &plan,
            &staged_blends,
        );
    }

    fn ensure_main_msaa(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> wgpu::TextureView {
        let width = width.max(1);
        let height = height.max(1);
        let needs_new = self
            .main_msaa
            .as_ref()
            .is_none_or(|m| m.width != width || m.height != height);
        if needs_new {
            let (texture, view) =
                create_msaa_target(device, self.target_format, width, height, "main_msaa_tex");
            self.main_msaa = Some(MainMsaaTarget {
                width,
                height,
                _texture: texture,
                view,
            });
        }
        self.main_msaa
            .as_ref()
            .expect("main msaa target initialized")
            .view
            .clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scene_with_ranges(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_w: u32,
        target_h: u32,
        clear: wgpu::Color,
        scene_clear: [f32; 4],
        layer_ops: &[LayerOps],
        plan: &RangePlan,
        effect_blends: &HashMap<i32, StagedEffectBlend>,
    ) {
        // Reserve `plan.max_depth` nested slots + 5 auxiliary scratch slots:
        // shared_fx, mask_content, mask_a, mask_b, adjust_before.
        let base_aux = plan.max_depth;
        self.ensure_scratch_pool(device, target_w, target_h, base_aux + 5);
        let scratch = self
            .scratch_pool
            .as_ref()
            .expect("scratch pool initialized");
        let shared_idx = base_aux;
        let mut aux_slot = 0usize;
        let mut cursor = 0usize;
        let mut pending_clear = Some(clear);
        self.execute_range_scope(
            queue,
            encoder,
            target_view,
            &mut pending_clear,
            target_w,
            target_h,
            layer_ops,
            &mut cursor,
            i32::MAX,
            &plan.roots,
            scratch,
            shared_idx,
            0,
            scene_clear,
            effect_blends,
            &mut aux_slot,
        );
        if cursor < layer_ops.len() {
            self.execute_layers_with_masks(
                queue,
                encoder,
                target_view,
                &mut pending_clear,
                target_w,
                target_h,
                &layer_ops[cursor..],
                scratch,
                shared_idx,
                &mut aux_slot,
            );
        } else if let Some(c) = pending_clear.take() {
            self.execute_layer_pass(
                encoder,
                target_view,
                None,
                target_w,
                target_h,
                wgpu::LoadOp::Clear(c),
                wgpu::StoreOp::Store,
                false,
                &[],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_aux_slot(&self, queue: &wgpu::Queue, aux_slot: &mut usize, p0: [f32; 4], p1: [f32; 4]) -> u32 {
        let idx = (*aux_slot).min(AUX_UBO_SLOTS - 1);
        *aux_slot = (*aux_slot + 1).min(AUX_UBO_SLOTS - 1);
        let ubo = AuxUniform {
            p0,
            p1,
            _pad: [0.0; 56],
        };
        queue.write_buffer(
            &self.aux_ubo,
            (idx as u64) * FX_SLOT_STRIDE,
            bytemuck::bytes_of(&ubo),
        );
        (idx as u32) * FX_SLOT_STRIDE as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_layers_with_masks(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        output_pending_clear: &mut Option<wgpu::Color>,
        target_w: u32,
        target_h: u32,
        layers: &[LayerOps],
        scratch: &ScratchPool,
        shared_idx: usize,
        aux_slot: &mut usize,
    ) {
        let mut run_start = 0usize;
        for (idx, layer) in layers.iter().enumerate() {
            if layer.masks.is_empty() {
                continue;
            }
            if idx > run_start {
                let load = output_pending_clear
                    .take()
                    .map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear);
                self.execute_layer_pass(
                    encoder,
                    output_view,
                    None,
                    target_w,
                    target_h,
                    load,
                    wgpu::StoreOp::Store,
                    false,
                    &layers[run_start..idx],
                );
            }
            let content_idx = shared_idx + 1;
            let mask_a_idx = shared_idx + 2;
            let mask_b_idx = shared_idx + 3;
            let swap_idx = shared_idx + 4;
            self.execute_layer_pass(
                encoder,
                &scratch.slots[content_idx].view,
                None,
                target_w,
                target_h,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                wgpu::StoreOp::Store,
                false,
                &layers[idx..=idx],
            );
            let mut cur_content = content_idx;
            for mask in &layer.masks {
                let mask_layer = LayerOps {
                    layer_id: layer.layer_id,
                    sort_key: layer.sort_key,
                    clip_rect: layer.clip_rect,
                    ops: mask.ops.clone(),
                    masks: Vec::new(),
                };
                self.execute_layer_pass(
                    encoder,
                    &scratch.slots[mask_a_idx].view,
                    None,
                    target_w,
                    target_h,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    wgpu::StoreOp::Store,
                    false,
                    std::slice::from_ref(&mask_layer),
                );
                let mut cur_mask = mask_a_idx;
                if mask.feather_px > 0.5 {
                    let off_h =
                        self.write_aux_slot(queue, aux_slot, [1.0, 0.0, mask.feather_px, 0.0], [0.0; 4]);
                    self.execute_mask_blur_pass(
                        encoder,
                        &scratch.slots[mask_b_idx].view,
                        &scratch.slots[cur_mask].bg,
                        off_h,
                    );
                    let off_v =
                        self.write_aux_slot(queue, aux_slot, [0.0, 1.0, mask.feather_px, 0.0], [0.0; 4]);
                    self.execute_mask_blur_pass(
                        encoder,
                        &scratch.slots[mask_a_idx].view,
                        &scratch.slots[mask_b_idx].bg,
                        off_v,
                    );
                    cur_mask = mask_a_idx;
                }
                let dst_content = if cur_content == content_idx {
                    swap_idx
                } else {
                    content_idx
                };
                let mode_f = match mask.mode {
                    MaskMode::Clip => 0.0,
                    MaskMode::Alpha => 1.0,
                    MaskMode::Luma => 2.0,
                };
                let off_blend = self.write_aux_slot(
                    queue,
                    aux_slot,
                    [
                        0.0,
                        mode_f,
                        if mask.invert { 1.0 } else { 0.0 },
                        mask.opacity,
                    ],
                    [1.0, 1.0, 1.0, 1.0],
                );
                self.execute_mask_blend_pass(
                    encoder,
                    &scratch.slots[dst_content].view,
                    &scratch.slots[cur_content].bg,
                    &scratch.slots[cur_content].bg,
                    &scratch.slots[cur_mask].bg,
                    off_blend,
                );
                cur_content = dst_content;
            }
            let load = output_pending_clear
                .take()
                .map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear);
            self.execute_composite_pass(encoder, output_view, &scratch.slots[cur_content].bg, load);
            run_start = idx + 1;
        }
        if run_start < layers.len() {
            let load = output_pending_clear
                .take()
                .map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear);
            self.execute_layer_pass(
                encoder,
                output_view,
                None,
                target_w,
                target_h,
                load,
                wgpu::StoreOp::Store,
                false,
                &layers[run_start..],
            );
        }
    }

    fn execute_mask_blur_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        src_bg: &wgpu::BindGroup,
        aux_offset: u32,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mask_blur_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.mask_blur_pipeline);
        pass.set_bind_group(0, &self.globals_bg, &[]);
        pass.set_bind_group(1, src_bg, &[]);
        pass.set_bind_group(2, &self.aux_bg, &[aux_offset]);
        pass.draw(0..3, 0..1);
    }

    fn execute_mask_blend_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        primary_bg: &wgpu::BindGroup,
        secondary_bg: &wgpu::BindGroup,
        mask_bg: &wgpu::BindGroup,
        aux_offset: u32,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mask_blend_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.mask_blend_pipeline);
        pass.set_bind_group(0, primary_bg, &[]);
        pass.set_bind_group(1, secondary_bg, &[]);
        pass.set_bind_group(2, mask_bg, &[]);
        pass.set_bind_group(3, &self.aux_bg, &[aux_offset]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_range_scope(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        output_pending_clear: &mut Option<wgpu::Color>,
        target_w: u32,
        target_h: u32,
        layers: &[LayerOps],
        cursor: &mut usize,
        scope_hi: i32,
        children: &[RangeNode],
        scratch: &ScratchPool,
        shared_idx: usize,
        depth: usize,
        scene_clear: [f32; 4],
        effect_blends: &HashMap<i32, StagedEffectBlend>,
        aux_slot: &mut usize,
    ) {
        for child in children {
            let start = *cursor;
            while *cursor < layers.len()
                && layers[*cursor].sort_key < child.lo
                && layers[*cursor].sort_key < scope_hi
            {
                *cursor += 1;
            }
            if *cursor > start {
                self.execute_layers_with_masks(
                    queue,
                    encoder,
                    output_view,
                    output_pending_clear,
                    target_w,
                    target_h,
                    &layers[start..*cursor],
                    scratch,
                    shared_idx,
                    aux_slot,
                );
            }
            self.execute_range_node(
                queue,
                encoder,
                output_view,
                output_pending_clear,
                target_w,
                target_h,
                layers,
                cursor,
                child,
                scratch,
                shared_idx,
                depth,
                scene_clear,
                effect_blends,
                aux_slot,
            );
        }
        let start = *cursor;
        while *cursor < layers.len() && layers[*cursor].sort_key < scope_hi {
            *cursor += 1;
        }
        if *cursor > start {
            self.execute_layers_with_masks(
                queue,
                encoder,
                output_view,
                output_pending_clear,
                target_w,
                target_h,
                &layers[start..*cursor],
                scratch,
                shared_idx,
                aux_slot,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_range_node(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        parent_output_view: &wgpu::TextureView,
        parent_pending_clear: &mut Option<wgpu::Color>,
        target_w: u32,
        target_h: u32,
        layers: &[LayerOps],
        cursor: &mut usize,
        node: &RangeNode,
        scratch: &ScratchPool,
        shared_idx: usize,
        depth: usize,
        scene_clear: [f32; 4],
        effect_blends: &HashMap<i32, StagedEffectBlend>,
        aux_slot: &mut usize,
    ) {
        let node_slot = &scratch.slots[depth];
        let node_view = &node_slot.view;
        let clear = if node.lo == i32::MIN {
            wgpu::Color {
                r: scene_clear[0] as f64,
                g: scene_clear[1] as f64,
                b: scene_clear[2] as f64,
                a: scene_clear[3] as f64,
            }
        } else {
            wgpu::Color::TRANSPARENT
        };
        let mut node_pending_clear = Some(clear);
        self.execute_range_scope(
            queue,
            encoder,
            node_view,
            &mut node_pending_clear,
            target_w,
            target_h,
            layers,
            cursor,
            node.hi,
            &node.children,
            scratch,
            shared_idx,
            depth + 1,
            scene_clear,
            effect_blends,
            aux_slot,
        );
        if let Some(c) = node_pending_clear.take() {
            self.execute_layer_pass(
                encoder,
                node_view,
                None,
                target_w,
                target_h,
                wgpu::LoadOp::Clear(c),
                wgpu::StoreOp::Store,
                false,
                &[],
            );
        }

        let mut cur_slot = depth;
        for item in &node.chain {
            let blend = effect_blends.get(&item.sort_key);
            let before_slot = if blend.is_some() {
                let b_idx = shared_idx + 4;
                self.execute_composite_pass(
                    encoder,
                    &scratch.slots[b_idx].view,
                    &scratch.slots[cur_slot].bg,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                );
                Some(b_idx)
            } else {
                None
            };
            let dst_slot = if cur_slot == depth { shared_idx } else { depth };
            let src_bg = &scratch.slots[cur_slot].bg;
            let dst_slot_ref = &scratch.slots[dst_slot];
            if self.execute_post_fx_pass(
                encoder,
                &dst_slot_ref.view,
                src_bg,
                item.shader,
                item.slot,
            ) {
                cur_slot = dst_slot;
                if let (Some(b_idx), Some(bl)) = (before_slot, blend) {
                    let mask_a_idx = shared_idx + 2;
                    let mask_b_idx = shared_idx + 3;
                    let white_bg = &self.textures[&TextureId::WHITE].bind_group;
                    let mut final_mask_bg = white_bg;
                    let mut mask_mode_f = 0.0_f32;
                    let mut mask_inv_f = 0.0_f32;
                    if let Some(first_mask) = bl.masks.first() {
                        let mask_layer = LayerOps {
                            layer_id: 0,
                            sort_key: item.sort_key,
                            clip_rect: None,
                            ops: first_mask.ops.clone(),
                            masks: Vec::new(),
                        };
                        self.execute_layer_pass(
                            encoder,
                            &scratch.slots[mask_a_idx].view,
                            None,
                            target_w,
                            target_h,
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            wgpu::StoreOp::Store,
                            false,
                            std::slice::from_ref(&mask_layer),
                        );
                        if first_mask.feather_px > 0.5 {
                            let off_h = self.write_aux_slot(
                                queue,
                                aux_slot,
                                [1.0, 0.0, first_mask.feather_px, 0.0],
                                [0.0; 4],
                            );
                            self.execute_mask_blur_pass(
                                encoder,
                                &scratch.slots[mask_b_idx].view,
                                &scratch.slots[mask_a_idx].bg,
                                off_h,
                            );
                            let off_v = self.write_aux_slot(
                                queue,
                                aux_slot,
                                [0.0, 1.0, first_mask.feather_px, 0.0],
                                [0.0; 4],
                            );
                            self.execute_mask_blur_pass(
                                encoder,
                                &scratch.slots[mask_a_idx].view,
                                &scratch.slots[mask_b_idx].bg,
                                off_v,
                            );
                        }
                        final_mask_bg = &scratch.slots[mask_a_idx].bg;
                        mask_mode_f = match first_mask.mode {
                            MaskMode::Clip => 0.0,
                            MaskMode::Alpha => 1.0,
                            MaskMode::Luma => 2.0,
                        };
                        mask_inv_f = if first_mask.invert { 1.0 } else { 0.0 };
                    }
                    let out_slot = if cur_slot == depth { shared_idx } else { depth };
                    let off_adj = self.write_aux_slot(
                        queue,
                        aux_slot,
                        [1.0, mask_mode_f, mask_inv_f, bl.opacity],
                        bl.tint,
                    );
                    self.execute_mask_blend_pass(
                        encoder,
                        &scratch.slots[out_slot].view,
                        &scratch.slots[b_idx].bg,
                        &scratch.slots[cur_slot].bg,
                        final_mask_bg,
                        off_adj,
                    );
                    cur_slot = out_slot;
                }
            }
        }
        let load = parent_pending_clear
            .take()
            .map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear);
        self.execute_composite_pass(
            encoder,
            parent_output_view,
            &scratch.slots[cur_slot].bg,
            load,
        );
    }

    fn execute_post_fx_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        src_bg: &wgpu::BindGroup,
        shader: ShaderId,
        slot: usize,
    ) -> bool {
        let Some(pipeline) = self.post_fx_pipelines.get(&shader) else {
            return false;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post_fx_range_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.globals_bg, &[]);
        pass.set_bind_group(1, src_bg, &[]);
        pass.set_bind_group(2, &self.fx_bg, &[(slot as u32) * FX_SLOT_STRIDE as u32]);
        pass.draw(0..3, 0..1);
        true
    }

    fn execute_composite_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        src_bg: &wgpu::BindGroup,
        load: wgpu::LoadOp<wgpu::Color>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("range_composite_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, src_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn ensure_scratch_pool(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        needed: usize,
    ) {
        if self
            .scratch_pool
            .as_ref()
            .is_some_and(|p| p.width == width && p.height == height && p.slots.len() >= needed)
        {
            return;
        }
        let mut slots = Vec::with_capacity(needed);
        for _ in 0..needed {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("range_scratch_tex"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("range_scratch_bg"),
                layout: &self.tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler_linear),
                    },
                ],
            });
            slots.push(ScratchSlot {
                _texture: texture,
                view,
                bg,
            });
        }
        self.scratch_pool = Some(ScratchPool {
            width,
            height,
            slots,
        });
    }

    fn stage_draw_batch(
        &mut self,
        sprites: &[SpriteBatch],
        meshes: &[MeshBatch],
        texts: &[TextRun],
        staged_layouts: &HashMap<usize, Arc<(ShapedTextLayout, [f32; 2])>>,
    ) -> Vec<DrawOp> {
        if sprites.is_empty() && meshes.is_empty() && texts.is_empty() {
            return Vec::new();
        }
        let mut ops = Vec::with_capacity(sprites.len() + meshes.len().min(4) + usize::from(!texts.is_empty()));

        for batch in sprites {
            if batch.instances.is_empty() {
                continue;
            }
            let start = self.cpu_sprites.len() as u32;
            self.cpu_sprites.extend_from_slice(&batch.instances);
            let end = self.cpu_sprites.len() as u32;
            if let Some(DrawOp::Sprite {
                blend,
                texture,
                instance_end,
                ..
            }) = ops.last_mut()
                && *blend == batch.blend
                && *texture == batch.texture
                && *instance_end == start
            {
                *instance_end = end;
            } else {
                ops.push(DrawOp::Sprite {
                    blend: batch.blend,
                    texture: batch.texture,
                    instance_start: start,
                    instance_end: end,
                });
            }
        }

        for mesh in meshes {
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let vert_offset = self.cpu_mesh_verts.len() as u32;
            let index_start = self.cpu_mesh_indices.len() as u32;
            self.cpu_mesh_verts.extend_from_slice(&mesh.vertices);
            self.cpu_mesh_indices
                .extend(mesh.indices.iter().map(|&idx| idx + vert_offset));
            let index_end = self.cpu_mesh_indices.len() as u32;
            if let Some(DrawOp::Mesh {
                blend,
                texture,
                index_end: prev_end,
                base_vertex: 0,
                ..
            }) = ops.last_mut()
                && *blend == mesh.blend
                && *texture == mesh.texture
                && *prev_end == index_start
            {
                *prev_end = index_end;
            } else {
                ops.push(DrawOp::Mesh {
                    blend: mesh.blend,
                    texture: mesh.texture,
                    index_start,
                    index_end,
                    base_vertex: 0,
                });
            }
        }

        if !texts.is_empty() {
            let mut active_batch: Option<(FontId, u32)> = None;
            let flush_or_switch = |active: &mut Option<(FontId, u32)>,
                                   target_font: FontId,
                                   cpu_len: u32,
                                   ops: &mut Vec<DrawOp>| {
                match *active {
                    Some((bf, _)) if bf == target_font => {}
                    Some((bf, start)) => {
                        if cpu_len > start {
                            ops.push(DrawOp::Text {
                                font: bf,
                                instance_start: start,
                                instance_end: cpu_len,
                            });
                        }
                        *active = Some((target_font, cpu_len));
                    }
                    None => {
                        *active = Some((target_font, cpu_len));
                    }
                }
            };

            for run in texts {
                let key = std::ptr::from_ref(run) as usize;
                let Some(entry) = staged_layouts.get(&key) else {
                    continue;
                };
                let (shaped, eff_scale) = entry.as_ref();
                if shaped.glyphs.is_empty() {
                    continue;
                }
                // Stroke pass first so strokes never occlude neighboring fill glyphs.
                for g in &shaped.glyphs {
                    let Some(st) = g.stroke else {
                        continue;
                    };
                    if st.width_px <= 1e-3 || st.color[3] <= 1e-4 {
                        continue;
                    }
                    let fid = if self.fonts.contains_key(&FontId(g.font_id)) {
                        FontId(g.font_id)
                    } else {
                        FontId::DEFAULT
                    };
                    let Some(gpu_font) = self.fonts.get(&fid) else {
                        continue;
                    };
                    let Some(q) = gpu_font.atlas.emit_positioned_glyph(
                        g,
                        st.width_px,
                        run.pos,
                        *eff_scale,
                        run.rotation,
                    ) else {
                        continue;
                    };
                    flush_or_switch(
                        &mut active_batch,
                        fid,
                        self.cpu_texts.len() as u32,
                        &mut ops,
                    );
                    self.cpu_texts.push(SpriteInstance {
                        pos: q.pos,
                        size: q.size,
                        rotation: q.rotation,
                        uv_rect: q.uv_rect,
                        color: st.color,
                    });
                }
                // Fill pass.
                for g in &shaped.glyphs {
                    if g.color[3] <= 1e-4 {
                        continue;
                    }
                    let fid = if self.fonts.contains_key(&FontId(g.font_id)) {
                        FontId(g.font_id)
                    } else {
                        FontId::DEFAULT
                    };
                    let Some(gpu_font) = self.fonts.get(&fid) else {
                        continue;
                    };
                    let Some(q) = gpu_font.atlas.emit_positioned_glyph(
                        g,
                        0.0,
                        run.pos,
                        *eff_scale,
                        run.rotation,
                    ) else {
                        continue;
                    };
                    flush_or_switch(
                        &mut active_batch,
                        fid,
                        self.cpu_texts.len() as u32,
                        &mut ops,
                    );
                    self.cpu_texts.push(SpriteInstance {
                        pos: q.pos,
                        size: q.size,
                        rotation: q.rotation,
                        uv_rect: q.uv_rect,
                        color: g.color,
                    });
                }
            }
            if let Some((bf, start)) = active_batch {
                let end = self.cpu_texts.len() as u32;
                if end > start {
                    ops.push(DrawOp::Text {
                        font: bf,
                        instance_start: start,
                        instance_end: end,
                    });
                }
            }
        }

        ops
    }

    fn stage_scene_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &[SceneLayer],
        layer_masks: &[((u32, i32), Vec<SceneLayerMask>)],
        effect_blends: &[SceneEffectBlend],
    ) -> (Vec<LayerOps>, HashMap<i32, StagedEffectBlend>) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.cpu_sprites.clear();
        self.cpu_texts.clear();
        self.cpu_mesh_verts.clear();
        self.cpu_mesh_indices.clear();

        let already_sorted = layers
            .windows(2)
            .all(|w| (w[0].sort_key, w[0].layer_id) <= (w[1].sort_key, w[1].layer_id));
        let sorted_indices: Option<Vec<usize>> = if already_sorted {
            None
        } else {
            let mut idxs: Vec<usize> = (0..layers.len()).collect();
            idxs.sort_by_key(|&i| (layers[i].sort_key, layers[i].layer_id));
            Some(idxs)
        };

        // Grow atlases before computing any UVs. A later heading can resize the atlas
        // used by an earlier layer. Upload once per font, even for staggered menus.
        let builtin_ui_fonts = [
            (
                FontId(playless_draw::FontId::PROTOCOL_DISPLAY.0),
                playless_assets::font::protocol_display_font_faces as fn() -> Vec<(Vec<u8>, f32)>,
            ),
            (
                FontId(playless_draw::FontId::PROTOCOL_BODY.0),
                playless_assets::font::protocol_body_font_faces as fn() -> Vec<(Vec<u8>, f32)>,
            ),
            (
                FontId(playless_draw::FontId::NOCTURNE_UI.0),
                playless_assets::font::nocturne_ui_font_faces as fn() -> Vec<(Vec<u8>, f32)>,
            ),
        ];
        let all_texts: Vec<&TextRun> = layers
            .iter()
            .flat_map(|layer| layer.texts.iter())
            .chain(
                layer_masks
                    .iter()
                    .flat_map(|(_, ms)| ms.iter().flat_map(|m| m.texts.iter())),
            )
            .chain(
                effect_blends
                    .iter()
                    .flat_map(|b| b.masks.iter().flat_map(|m| m.texts.iter())),
            )
            .collect();

        // Register any lazily used built-in UI font stacks before shaping.
        for run in &all_texts {
            if !self.fonts.contains_key(&run.font)
                && let Some((_, builder)) = builtin_ui_fonts.iter().find(|(id, _)| *id == run.font)
            {
                let faces = builder();
                self.register_font_faces(device, queue, run.font, &faces)
                    .expect("embedded UI font stack must load");
            }
        }

        // Shape every text run once (using bounded layout cache), rasterize all referenced glyphs
        // across font atlases, and upload any dirty atlases before emitting UVs.
        let mut staged_layouts: HashMap<usize, Arc<(ShapedTextLayout, [f32; 2])>> =
            HashMap::with_capacity(all_texts.len());
        for run in &all_texts {
            let layout = self.get_or_layout_text_run(run);
            for g in &layout.0.glyphs {
                let fid = if self.fonts.contains_key(&FontId(g.font_id)) {
                    FontId(g.font_id)
                } else {
                    FontId::DEFAULT
                };
                if let Some(gpu_font) = self.fonts.get_mut(&fid) {
                    gpu_font.atlas.ensure_glyph(
                        g.face_index,
                        g.glyph_id,
                        g.size_px,
                        &g.normalized_coords,
                        0.0,
                    );
                    if let Some(st) = g.stroke
                        && st.width_px > 1e-3
                        && st.color[3] > 1e-4
                    {
                        gpu_font.atlas.ensure_glyph(
                            g.face_index,
                            g.glyph_id,
                            g.size_px,
                            &g.normalized_coords,
                            st.width_px,
                        );
                    }
                }
            }
            staged_layouts.insert(std::ptr::from_ref(*run) as usize, layout);
        }
        for font in self.fonts.values_mut().filter(|f| f.atlas.dirty) {
            font.atlas.dirty = false;
            if font.tex.width == font.atlas.width && font.tex.height == font.atlas.height {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &font.tex.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &font.atlas.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(font.atlas.width * 4),
                        rows_per_image: Some(font.atlas.height),
                    },
                    wgpu::Extent3d {
                        width: font.atlas.width,
                        height: font.atlas.height,
                        depth_or_array_layers: 1,
                    },
                );
            } else {
                let data = TextureData {
                    width: font.atlas.width,
                    height: font.atlas.height,
                    rgba: std::mem::take(&mut font.atlas.rgba),
                };
                font.tex = upload_texture(
                    device,
                    queue,
                    &self.tex_bgl,
                    &self.sampler_linear,
                    &data,
                    "dynamic_font_atlas",
                    false,
                    self.max_texture_dim,
                );
                font.atlas.rgba = data.rgba;
            }
        }

        let mut mask_map: HashMap<(u32, i32), Vec<StagedMask>> = HashMap::new();
        for (key, ms) in layer_masks {
            let entry = mask_map.entry(*key).or_default();
            for m in ms {
                let ops = self.stage_draw_batch(&m.sprites, &m.meshes, &m.texts, &staged_layouts);
                entry.push(StagedMask {
                    mode: m.mode,
                    invert: m.invert,
                    feather_px: m.feather_px,
                    opacity: m.opacity,
                    ops,
                });
            }
        }

        let mut staged_blends: HashMap<i32, StagedEffectBlend> = HashMap::new();
        for b in effect_blends {
            let mut masks = Vec::with_capacity(b.masks.len());
            for m in &b.masks {
                let ops = self.stage_draw_batch(&m.sprites, &m.meshes, &m.texts, &staged_layouts);
                masks.push(StagedMask {
                    mode: m.mode,
                    invert: m.invert,
                    feather_px: m.feather_px,
                    opacity: m.opacity,
                    ops,
                });
            }
            staged_blends.insert(
                b.effect_sort_key,
                StagedEffectBlend {
                    opacity: b.opacity,
                    tint: b.tint,
                    masks,
                },
            );
        }

        let mut out_layers = Vec::with_capacity(layers.len());
        let layer_count = layers.len();
        for pos in 0..layer_count {
            let idx = sorted_indices.as_ref().map_or(pos, |v| v[pos]);
            let layer = &layers[idx];
            let ops =
                self.stage_draw_batch(&layer.sprites, &layer.meshes, &layer.texts, &staged_layouts);
            let masks = mask_map
                .remove(&(layer.layer_id, layer.sort_key))
                .unwrap_or_default();
            out_layers.push(LayerOps {
                layer_id: layer.layer_id,
                sort_key: layer.sort_key,
                clip_rect: layer.clip_rect,
                ops,
                masks,
            });
        }

        if self.cpu_sprites.len() > self.sprite_inst_cap {
            self.sprite_inst_cap = self.cpu_sprites.len().next_power_of_two();
            self.sprite_inst_vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_sprite_inst_vb"),
                size: (self.sprite_inst_cap * size_of::<SpriteInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.cpu_sprites.is_empty() {
            queue.write_buffer(
                &self.sprite_inst_vb,
                0,
                bytemuck::cast_slice(&self.cpu_sprites),
            );
        }

        if self.cpu_texts.len() > self.text_inst_cap {
            self.text_inst_cap = self.cpu_texts.len().next_power_of_two();
            self.text_inst_vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_text_inst_vb"),
                size: (self.text_inst_cap * size_of::<SpriteInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.cpu_texts.is_empty() {
            queue.write_buffer(&self.text_inst_vb, 0, bytemuck::cast_slice(&self.cpu_texts));
        }

        if self.cpu_mesh_verts.len() > self.mesh_v_cap {
            self.mesh_v_cap = self.cpu_mesh_verts.len().next_power_of_two();
            self.mesh_vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_mesh_vb"),
                size: (self.mesh_v_cap * size_of::<MeshVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.cpu_mesh_verts.is_empty() {
            queue.write_buffer(&self.mesh_vb, 0, bytemuck::cast_slice(&self.cpu_mesh_verts));
        }

        if self.cpu_mesh_indices.len() > self.mesh_i_cap {
            self.mesh_i_cap = self.cpu_mesh_indices.len().next_power_of_two();
            self.mesh_ib = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_mesh_ib"),
                size: (self.mesh_i_cap * size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !self.cpu_mesh_indices.is_empty() {
            queue.write_buffer(
                &self.mesh_ib,
                0,
                bytemuck::cast_slice(&self.cpu_mesh_indices),
            );
        }

        (out_layers, staged_blends)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_layer_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        target_w: u32,
        target_h: u32,
        load: wgpu::LoadOp<wgpu::Color>,
        store: wgpu::StoreOp,
        use_msaa: bool,
        layers: &[LayerOps],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("frame_layer_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations { load, store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let white_bg = &self.textures[&TextureId::WHITE].bind_group;
        let tw = target_w.max(1);
        let th = target_h.max(1);
        let (sp_alpha, sp_add, ms_alpha, ms_add) = if use_msaa {
            (
                &self.sprite_alpha,
                &self.sprite_add,
                &self.mesh_alpha,
                &self.mesh_add,
            )
        } else {
            (
                &self.sprite_alpha_1x,
                &self.sprite_add_1x,
                &self.mesh_alpha_1x,
                &self.mesh_add_1x,
            )
        };

        // Bind global uniforms once for the entire render pass and deduplicate per-draw state.
        pass.set_bind_group(0, &self.globals_bg, &[]);
        let mut last_scissor: Option<[u32; 4]> = None;
        let mut last_pipeline: u8 = 0; // 1=sp_alpha, 2=sp_add, 3=ms_alpha, 4=ms_add
        let mut last_vb_kind: u8 = 0; // 1=sprite, 2=mesh, 3=text
        let mut last_tex_bg: *const wgpu::BindGroup = std::ptr::null();

        for layer in layers {
            if layer.ops.is_empty() {
                continue;
            }
            let scissor = if let Some([x, y, w, h]) = layer.clip_rect {
                let cx = x.min(tw.saturating_sub(1));
                let cy = y.min(th.saturating_sub(1));
                let cw = w.min(tw.saturating_sub(cx));
                let ch = h.min(th.saturating_sub(cy));
                if cw == 0 || ch == 0 {
                    continue;
                }
                [cx, cy, cw, ch]
            } else {
                [0, 0, tw, th]
            };
            if last_scissor != Some(scissor) {
                pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
                last_scissor = Some(scissor);
            }
            for op in &layer.ops {
                match *op {
                    DrawOp::Sprite {
                        blend,
                        texture,
                        instance_start,
                        instance_end,
                    } => {
                        let (pip_id, pipeline) = match blend {
                            BlendMode::Alpha => (1u8, sp_alpha),
                            BlendMode::Additive => (2u8, sp_add),
                        };
                        if last_pipeline != pip_id {
                            pass.set_pipeline(pipeline);
                            last_pipeline = pip_id;
                        }
                        let tex_bg = self
                            .textures
                            .get(&texture)
                            .map_or(white_bg, |t| &t.bind_group);
                        let tex_ptr = std::ptr::from_ref(tex_bg);
                        if last_tex_bg != tex_ptr {
                            pass.set_bind_group(1, tex_bg, &[]);
                            last_tex_bg = tex_ptr;
                        }
                        if last_vb_kind != 1 {
                            if last_vb_kind != 3 {
                                pass.set_vertex_buffer(0, self.quad_vb.slice(..));
                                pass.set_index_buffer(
                                    self.quad_ib.slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                            }
                            pass.set_vertex_buffer(1, self.sprite_inst_vb.slice(..));
                            last_vb_kind = 1;
                        }
                        pass.draw_indexed(0..6, 0, instance_start..instance_end);
                    }
                    DrawOp::Mesh {
                        blend,
                        texture,
                        index_start,
                        index_end,
                        base_vertex,
                    } => {
                        let (pip_id, pipeline) = match blend {
                            BlendMode::Alpha => (3u8, ms_alpha),
                            BlendMode::Additive => (4u8, ms_add),
                        };
                        if last_pipeline != pip_id {
                            pass.set_pipeline(pipeline);
                            last_pipeline = pip_id;
                        }
                        let tex_bg = self
                            .textures
                            .get(&texture)
                            .map_or(white_bg, |t| &t.bind_group);
                        let tex_ptr = std::ptr::from_ref(tex_bg);
                        if last_tex_bg != tex_ptr {
                            pass.set_bind_group(1, tex_bg, &[]);
                            last_tex_bg = tex_ptr;
                        }
                        if last_vb_kind != 2 {
                            pass.set_vertex_buffer(0, self.mesh_vb.slice(..));
                            pass.set_index_buffer(
                                self.mesh_ib.slice(..),
                                wgpu::IndexFormat::Uint32,
                            );
                            last_vb_kind = 2;
                        }
                        pass.draw_indexed(index_start..index_end, base_vertex, 0..1);
                    }
                    DrawOp::Text {
                        font,
                        instance_start,
                        instance_end,
                    } => {
                        if last_pipeline != 1 {
                            pass.set_pipeline(sp_alpha);
                            last_pipeline = 1;
                        }
                        let font_entry = self
                            .fonts
                            .get(&font)
                            .or_else(|| self.fonts.get(&FontId::DEFAULT));
                        let tex_bg = font_entry.map_or(white_bg, |f| &f.tex.bind_group);
                        let tex_ptr = std::ptr::from_ref(tex_bg);
                        if last_tex_bg != tex_ptr {
                            pass.set_bind_group(1, tex_bg, &[]);
                            last_tex_bg = tex_ptr;
                        }
                        if last_vb_kind != 3 {
                            if last_vb_kind != 1 {
                                pass.set_vertex_buffer(0, self.quad_vb.slice(..));
                                pass.set_index_buffer(
                                    self.quad_ib.slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                            }
                            pass.set_vertex_buffer(1, self.text_inst_vb.slice(..));
                            last_vb_kind = 3;
                        }
                        pass.draw_indexed(0..6, 0, instance_start..instance_end);
                    }
                }
            }
        }
    }
}

fn is_crossing(a_lo: i32, a_hi: i32, b_lo: i32, b_hi: i32) -> bool {
    let overlap_lo = a_lo.max(b_lo);
    let overlap_hi = a_hi.min(b_hi);
    if overlap_hi <= overlap_lo {
        return false;
    }
    let a_contains_b = a_lo <= b_lo && b_hi <= a_hi;
    let b_contains_a = b_lo <= a_lo && a_hi <= b_hi;
    !a_contains_b && !b_contains_a
}

fn find_crossing(nodes: &[RangeNode], lo: i32, hi: i32) -> Option<(i32, i32)> {
    for node in nodes {
        if is_crossing(lo, hi, node.lo, node.hi) {
            return Some((node.lo, node.hi));
        }
        if let Some(found) = find_crossing(&node.children, lo, hi) {
            return Some(found);
        }
    }
    None
}

fn insert_range_node(list: &mut Vec<RangeNode>, node: RangeNode) {
    let mut equal_idx = None;
    let mut contains_idx = None;
    for (i, existing) in list.iter().enumerate() {
        if existing.lo == node.lo && existing.hi == node.hi {
            equal_idx = Some(i);
            break;
        }
        if existing.lo <= node.lo && node.hi <= existing.hi {
            contains_idx = Some(i);
            break;
        }
    }
    if let Some(i) = equal_idx {
        let mut node = node;
        list[i].chain.append(&mut node.chain);
        list[i].exclusive |= node.exclusive;
        list[i].priority = list[i].priority.min(node.priority);
        return;
    }
    if let Some(i) = contains_idx {
        insert_range_node(&mut list[i].children, node);
        return;
    }
    let mut node = node;
    let mut remaining = Vec::with_capacity(list.len() + 1);
    for existing in list.drain(..) {
        if node.lo <= existing.lo && existing.hi <= node.hi {
            node.children.push(existing);
        } else {
            remaining.push(existing);
        }
    }
    remaining.push(node);
    *list = remaining;
}

fn insert_laminar(roots: &mut Vec<RangeNode>, node: RangeNode) {
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        if cur.lo >= cur.hi {
            continue;
        }
        if let Some((c_lo, c_hi)) = find_crossing(roots, cur.lo, cur.hi) {
            let inter_lo = cur.lo.max(c_lo);
            let inter_hi = cur.hi.min(c_hi);
            if cur.lo < inter_lo {
                let mut left = cur.clone();
                left.hi = inter_lo;
                left.children.clear();
                stack.push(left);
            }
            if inter_hi < cur.hi {
                let mut right = cur.clone();
                right.lo = inter_hi;
                right.children.clear();
                stack.push(right);
            }
            continue;
        }
        insert_range_node(roots, cur);
    }
}

fn range_has_layers(layers: &[LayerOps], lo: i32, hi: i32) -> bool {
    let idx = layers.partition_point(|layer| layer.sort_key < lo);
    idx < layers.len() && layers[idx].sort_key < hi
}

fn prune_range_nodes(nodes: &mut Vec<RangeNode>, layers: &[LayerOps]) {
    nodes.retain_mut(|node| {
        prune_range_nodes(&mut node.children, layers);
        range_has_layers(layers, node.lo, node.hi)
    });
}

fn sort_range_tree(nodes: &mut Vec<RangeNode>) {
    nodes.sort_by_key(|node| (node.lo, node.hi));
    for node in nodes {
        sort_range_tree(&mut node.children);
    }
}

fn range_tree_depth(nodes: &[RangeNode]) -> usize {
    nodes
        .iter()
        .map(|node| 1 + range_tree_depth(&node.children))
        .max()
        .unwrap_or(0)
}

fn build_range_plan(effects: &[(usize, PostFxPass)], layers: &[LayerOps]) -> RangePlan {
    let mut grouped: Vec<RangeNode> = Vec::new();
    let mut seen: HashMap<(i32, i32), usize> = HashMap::new();
    for (order, &(slot, fx)) in effects.iter().enumerate() {
        let (lo, hi) = fx.target_range;
        if hi <= lo {
            continue;
        }
        let exclusive = fx.exclusive;
        let key = (lo, hi);
        if let Some(&idx) = seen.get(&key) {
            grouped[idx].chain.push(EffectItem {
                slot,
                sort_key: fx.sort_key,
                shader: fx.shader,
            });
            grouped[idx].exclusive |= exclusive;
            grouped[idx].priority = grouped[idx].priority.min(order);
        } else {
            seen.insert(key, grouped.len());
            grouped.push(RangeNode {
                lo,
                hi,
                exclusive,
                priority: order,
                chain: vec![EffectItem {
                    slot,
                    sort_key: fx.sort_key,
                    shader: fx.shader,
                }],
                children: Vec::new(),
            });
        }
    }
    grouped.sort_by_key(|node| (!node.exclusive, node.priority));
    let mut roots = Vec::new();
    for node in grouped {
        insert_laminar(&mut roots, node);
    }
    prune_range_nodes(&mut roots, layers);
    sort_range_tree(&mut roots);
    let max_depth = range_tree_depth(&roots);
    RangePlan { roots, max_depth }
}

struct GpuFontLookup<'a>(&'a HashMap<FontId, GpuFont>);

impl FontStackLookup for GpuFontLookup<'_> {
    fn font_faces(&self, font_id: u32) -> Option<&[FontFaceData]> {
        self.0
            .get(&FontId(font_id))
            .or_else(|| self.0.get(&FontId::DEFAULT))
            .map(|g| g.atlas.faces())
    }

    fn default_font_id(&self) -> u32 {
        FontId::DEFAULT.0
    }
}

fn build_text_layout_inputs(
    run: &crate::scene::TextRun,
    size_px: f32,
) -> (TextLayoutStyle, Vec<TextStyleSpan>, Vec<TextClusterTransform>) {
    let default_align = match run.align {
        TextAlign::Left => TextAlignMode::Start,
        TextAlign::Center => TextAlignMode::Center,
        TextAlign::Right => TextAlignMode::End,
    };
    let Some(typo) = run.typography.as_deref() else {
        let style = TextLayoutStyle {
            font: run.font.0,
            size_px,
            color: run.color,
            align: default_align,
            anchor: run.anchor,
            ..Default::default()
        };
        return (style, Vec::new(), Vec::new());
    };

    let align = match typo.align_mode {
        Some(playless_draw::TextAlignMode::Start) => TextAlignMode::Start,
        Some(playless_draw::TextAlignMode::Center) => TextAlignMode::Center,
        Some(playless_draw::TextAlignMode::End) => TextAlignMode::End,
        Some(playless_draw::TextAlignMode::Justify) => TextAlignMode::Justify,
        None => default_align,
    };
    let direction = match typo.direction {
        playless_draw::TextDirection::Auto => TextDirection::Auto,
        playless_draw::TextDirection::Ltr => TextDirection::Ltr,
        playless_draw::TextDirection::Rtl => TextDirection::Rtl,
    };
    let writing_mode = match typo.writing_mode {
        playless_draw::TextWritingMode::Horizontal => TextWritingMode::Horizontal,
        playless_draw::TextWritingMode::VerticalRl => TextWritingMode::VerticalRl,
        playless_draw::TextWritingMode::VerticalLr => TextWritingMode::VerticalLr,
    };
    let orientation = match typo.orientation {
        playless_draw::TextOrientation::Mixed => TextOrientation::Mixed,
        playless_draw::TextOrientation::Upright => TextOrientation::Upright,
    };
    let wrap = match typo.wrap {
        playless_draw::TextWrap::Word => TextWrapMode::Word,
        playless_draw::TextWrap::Grapheme => TextWrapMode::Grapheme,
        playless_draw::TextWrap::None => TextWrapMode::None,
    };
    let overflow = match typo.overflow {
        playless_draw::TextOverflow::Clip => TextOverflowMode::Clip,
        playless_draw::TextOverflow::Ellipsis => TextOverflowMode::Ellipsis,
        playless_draw::TextOverflow::Visible => TextOverflowMode::Visible,
    };
    let stroke = typo.stroke.map(|s| TextStrokeStyle {
        color: s.color,
        width_px: s.width_px,
    });
    let style = TextLayoutStyle {
        font: run.font.0,
        fallback_fonts: typo.fallback_fonts.iter().map(|f| f.0).collect(),
        size_px,
        line_height: typo.line_height,
        tracking_px: typo.tracking_px,
        color: run.color,
        stroke,
        language: typo.language.clone(),
        direction,
        writing_mode,
        orientation,
        align,
        anchor: run.anchor,
        box_size: typo.box_size,
        wrap,
        overflow,
        axes: typo.axes.clone(),
        features: typo.features.clone(),
    };
    let spans: Vec<TextStyleSpan> = typo
        .spans
        .iter()
        .map(|sp| TextStyleSpan {
            range: sp.range,
            font: sp.font.map(|f| f.0),
            fallback_fonts: sp.fallback_fonts.iter().map(|f| f.0).collect(),
            size_px: sp.size_px,
            tracking_px: sp.tracking_px,
            color: sp.color,
            stroke: sp.stroke.map(|s| TextStrokeStyle {
                color: s.color,
                width_px: s.width_px,
            }),
            language: sp.language.clone(),
            axes: sp.axes.clone(),
            features: sp.features.clone(),
        })
        .collect();
    let cluster_transforms: Vec<TextClusterTransform> = typo
        .cluster_transforms
        .iter()
        .map(|ct| TextClusterTransform {
            offset: ct.offset,
            rotation: ct.rotation,
            scale: ct.scale,
            color_mul: ct.color_mul,
        })
        .collect();
    (style, spans, cluster_transforms)
}

fn layout_text_run(
    fonts: &HashMap<FontId, GpuFont>,
    run: &crate::scene::TextRun,
) -> (ShapedTextLayout, [f32; 2]) {
    let lookup = GpuFontLookup(fonts);
    let (style, spans, cluster_transforms) = build_text_layout_inputs(run, run.size_px);
    let shaped = layout_rich_text(&run.text, &style, &spans, &cluster_transforms, &lookup);
    let mut scale = run.scale;
    if let Some(limit) = run.max_width {
        let width = shaped.width * scale[0].abs();
        let fit = (limit / width.max(1.0)).min(1.0);
        let unscaled_axis_aligned = run.rotation.abs() < 1e-6
            && (scale[0] - 1.0).abs() < 1e-4
            && (scale[1] - 1.0).abs() < 1e-4;
        if unscaled_axis_aligned && fit < 0.999 {
            let fitted_size = (run.size_px * fit).max(1.0);
            let (fitted_style, fitted_spans, fitted_clusters) =
                build_text_layout_inputs(run, fitted_size);
            let fitted = layout_rich_text(
                &run.text,
                &fitted_style,
                &fitted_spans,
                &fitted_clusters,
                &lookup,
            );
            return (fitted, [1.0, 1.0]);
        }
        scale = [scale[0] * fit, scale[1] * fit];
    }
    (shaped, scale)
}

fn create_default_gpu_font(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    max_texture_dim: u32,
) -> GpuFont {
    let stack = default_font_stack();
    let atlas = DynamicAlphaFontAtlas::from_font_bytes(&stack)
        .expect("embedded default font stack must load");
    let tex = upload_texture(
        device,
        queue,
        tex_bgl,
        sampler,
        &TextureData {
            width: atlas.width,
            height: atlas.height,
            rgba: atlas.rgba.clone(),
        },
        "default_font_atlas",
        false,
        max_texture_dim,
    );
    GpuFont { atlas, tex }
}

fn create_msaa_target(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn plane_slice_valid(data: &[u8], width: u32, height: u32, stride: u32, bpp: u32) -> bool {
    let min_row = width.saturating_mul(bpp);
    if width == 0 || height == 0 || stride < min_row {
        return false;
    }
    let required = (stride as usize).saturating_mul((height - 1) as usize) + min_row as usize;
    data.len() >= required
}

fn write_plane(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    stride: u32,
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn create_plane_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn ensure_video_planes(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    slot: &mut VideoGpuSlot,
    format: VideoPlaneFormat,
    width: u32,
    height: u32,
    chroma_w: u32,
    chroma_h: u32,
) {
    if slot.planes.as_ref().is_some_and(|p| {
        p.format == format
            && p.width == width
            && p.height == height
            && p.chroma_w == chroma_w
            && p.chroma_h == chroma_h
    }) {
        return;
    }
    let tex_y = create_plane_tex(device, "video_y_tex", width, height, wgpu::TextureFormat::R8Unorm);
    let (tex_u_or_uv, tex_v) = match format {
        VideoPlaneFormat::I420 => (
            create_plane_tex(
                device,
                "video_u_tex",
                chroma_w,
                chroma_h,
                wgpu::TextureFormat::R8Unorm,
            ),
            create_plane_tex(
                device,
                "video_v_tex",
                chroma_w,
                chroma_h,
                wgpu::TextureFormat::R8Unorm,
            ),
        ),
        VideoPlaneFormat::Nv12 => (
            create_plane_tex(
                device,
                "video_uv_tex",
                chroma_w,
                chroma_h,
                wgpu::TextureFormat::Rg8Unorm,
            ),
            create_plane_tex(device, "video_v_dummy_tex", 1, 1, wgpu::TextureFormat::R8Unorm),
        ),
    };
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("video_yuv_ubo"),
        size: size_of::<YuvUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let y_view = tex_y.create_view(&wgpu::TextureViewDescriptor::default());
    let u_view = tex_u_or_uv.create_view(&wgpu::TextureViewDescriptor::default());
    let v_view = tex_v.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("video_yuv_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&y_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&u_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&v_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: ubo.as_entire_binding(),
            },
        ],
    });
    slot.planes = Some(VideoPlaneState {
        format,
        width,
        height,
        chroma_w,
        chroma_h,
        tex_y,
        tex_u_or_uv,
        tex_v,
        ubo,
        bind_group,
    });
}

fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    data: &TextureData,
    label: &str,
    generate_mips: bool,
    max_texture_dim: u32,
) -> GpuTexture {
    let limit = max_texture_dim
        .max(1)
        .min(device.limits().max_texture_dimension_2d.max(1));
    let resized = data.downscaled_to_max_dim(limit);
    let src = resized.as_ref().unwrap_or(data);
    let width = src.width.max(1);
    let height = src.height.max(1);
    let mip_level_count = if generate_mips {
        src.mip_level_count().max(1)
    } else {
        1
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    write_texture_mip(queue, &texture, 0, src);
    if mip_level_count > 1 {
        let mut level = src.downsample_mip();
        for mip in 1..mip_level_count {
            write_texture_mip(queue, &texture, mip, &level);
            if mip + 1 < mip_level_count {
                level = level.downsample_mip();
            }
        }
    }
    // Flush large texture uploads immediately so wgpu's staging belt does not accumulate
    // gigabytes of pending staging memory when loading charts with 100+ high-res assets.
    if (width as u64) * (height as u64) >= 262_144 {
        queue.submit([]);
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    GpuTexture {
        texture,
        _view: view,
        bind_group,
        width,
        height,
    }
}

fn write_texture_mip(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip_level: u32,
    data: &TextureData,
) {
    let width = data.width.max(1);
    let height = data.height.max(1);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data.rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn create_sprite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
    sample_count: u32,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<[f32; 2]>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRS_POS2,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<SpriteInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &SPRITE_INSTANCE_ATTRS,
                }),
            ],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}

fn create_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
    sample_count: u32,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<MeshVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &MESH_VERTEX_ATTRS,
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod range_plan_tests {
    use super::*;

    fn effect(sort_key: i32, target_range: (i32, i32), exclusive: bool) -> PostFxPass {
        PostFxPass {
            sort_key,
            shader: ShaderId::GRAYSCALE,
            params: [0.0; playless_draw::FX_PARAM_COUNT],
            target_range,
            exclusive,
        }
    }

    fn layer(sort_key: i32) -> LayerOps {
        LayerOps {
            layer_id: 0,
            sort_key,
            clip_rect: None,
            ops: Vec::new(),
            masks: Vec::new(),
        }
    }

    #[test]
    fn range_plan_groups_equal_ranges_nests_children_and_prunes_empty() {
        let effects = vec![
            (0usize, effect(7999, (5000, 6500), false)),
            (1usize, effect(7999, (3000, 4000), false)),
            (2usize, effect(7999, (3000, 6500), false)),
            (3usize, effect(7999, (9000, 9500), false)),
            (4usize, effect(7999, (3000, 4000), false)),
        ];
        let layers = vec![
            layer(2000),
            layer(3000),
            layer(3500),
            layer(5000),
            layer(7000),
        ];
        let plan = build_range_plan(&effects, &layers);
        assert_eq!(plan.roots.len(), 1, "empty 9.0..9.5 range must be pruned");
        let root = &plan.roots[0];
        assert_eq!((root.lo, root.hi), (3000, 6500));
        assert_eq!(root.chain.len(), 1);
        assert_eq!(root.chain[0].slot, 2);
        assert_eq!(root.children.len(), 2);
        // Children must be sorted by depth, regardless of declaration order.
        let child0 = &root.children[0];
        assert_eq!((child0.lo, child0.hi), (3000, 4000));
        assert_eq!(child0.chain.len(), 2);
        assert_eq!(child0.chain[0].slot, 1);
        assert_eq!(child0.chain[1].slot, 4);
        let child1 = &root.children[1];
        assert_eq!((child1.lo, child1.hi), (5000, 6500));
        assert_eq!(child1.chain[0].slot, 0);
        assert_eq!(plan.max_depth, 2);
    }

    #[test]
    fn range_plan_splits_crossing_ranges_with_exclusive_priority() {
        let effects = vec![
            (0usize, effect(7999, (200, 400), false)),
            (1usize, effect(7999, (100, 300), true)),
        ];
        let layers = vec![layer(150), layer(250), layer(350)];
        let plan = build_range_plan(&effects, &layers);
        assert_eq!(plan.roots.len(), 2);
        let exclusive = plan
            .roots
            .iter()
            .find(|n| n.lo == 100 && n.hi == 300)
            .expect("exclusive range kept intact");
        assert_eq!(exclusive.chain[0].slot, 1);
        let split = plan
            .roots
            .iter()
            .find(|n| n.lo == 300 && n.hi == 400)
            .expect("non-exclusive range trimmed around exclusive intersection");
        assert_eq!(split.chain[0].slot, 0);
        assert!(plan.roots.iter().all(|n| n.children.is_empty()));
    }

    #[test]
    fn range_plan_wraps_explicit_ranges_inside_global_effect() {
        let effects = vec![
            (0usize, effect(7999, (300, 400), false)),
            (1usize, effect(i32::MAX - 1, (i32::MIN, i32::MAX), false)),
        ];
        let layers = vec![layer(200), layer(350), layer(5000)];
        let plan = build_range_plan(&effects, &layers);
        assert_eq!(plan.roots.len(), 1);
        let root = &plan.roots[0];
        assert_eq!((root.lo, root.hi), (i32::MIN, i32::MAX));
        assert_eq!(root.chain[0].slot, 1);
        assert_eq!(root.children.len(), 1);
        assert_eq!((root.children[0].lo, root.children[0].hi), (300, 400));
        assert_eq!(root.children[0].chain[0].slot, 0);
    }

    #[test]
    fn range_plan_drops_empty_or_unmatched_ranges() {
        let empty = build_range_plan(&[(0usize, effect(7999, (500, 600), false))], &[layer(100)]);
        assert!(empty.roots.is_empty());
        assert_eq!(empty.max_depth, 0);

        let invalid = build_range_plan(&[(0usize, effect(7999, (600, 600), false))], &[layer(100)]);
        assert!(invalid.roots.is_empty());
    }
}
