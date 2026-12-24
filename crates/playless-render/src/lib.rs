pub mod frame_renderer;
pub mod scene;

use bytemuck::{Pod, Zeroable};

pub use frame_renderer::{FrameRenderer, RenderTarget, VideoColorParams};
pub use scene::{
    BlendMode, FontId, MaskMode, MeshBatch, MeshVertex, PostFxPass, RenderScene, SceneEffectBlend,
    SceneLayer, SceneLayerMask, ShaderId, SpriteBatch, SpriteInstance, TextAlign, TextRun,
    TextureId,
};
pub use wgpu;

/// Base feature set guaranteed across Native and WebGPU without native-only extensions.
pub const REQUIRED_FEATURES: wgpu::Features = wgpu::Features::empty();

/// Intersects `wgpu::Limits::default()` (the WebGPU baseline) with `adapter.limits()`
/// so device creation never fails on tighter browser or software adapters.
pub fn webgpu_safe_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let base = wgpu::Limits::default();
    let avail = adapter.limits();
    wgpu::Limits {
        max_texture_dimension_1d: base
            .max_texture_dimension_1d
            .min(avail.max_texture_dimension_1d),
        max_texture_dimension_2d: base
            .max_texture_dimension_2d
            .min(avail.max_texture_dimension_2d),
        max_texture_dimension_3d: base
            .max_texture_dimension_3d
            .min(avail.max_texture_dimension_3d),
        max_texture_array_layers: base
            .max_texture_array_layers
            .min(avail.max_texture_array_layers),
        max_bind_groups: base.max_bind_groups.min(avail.max_bind_groups),
        max_bindings_per_bind_group: base
            .max_bindings_per_bind_group
            .min(avail.max_bindings_per_bind_group),
        max_dynamic_uniform_buffers_per_pipeline_layout: base
            .max_dynamic_uniform_buffers_per_pipeline_layout
            .min(avail.max_dynamic_uniform_buffers_per_pipeline_layout),
        max_dynamic_storage_buffers_per_pipeline_layout: base
            .max_dynamic_storage_buffers_per_pipeline_layout
            .min(avail.max_dynamic_storage_buffers_per_pipeline_layout),
        max_sampled_textures_per_shader_stage: base
            .max_sampled_textures_per_shader_stage
            .min(avail.max_sampled_textures_per_shader_stage),
        max_samplers_per_shader_stage: base
            .max_samplers_per_shader_stage
            .min(avail.max_samplers_per_shader_stage),
        max_storage_buffers_per_shader_stage: base
            .max_storage_buffers_per_shader_stage
            .min(avail.max_storage_buffers_per_shader_stage),
        max_storage_textures_per_shader_stage: base
            .max_storage_textures_per_shader_stage
            .min(avail.max_storage_textures_per_shader_stage),
        max_uniform_buffers_per_shader_stage: base
            .max_uniform_buffers_per_shader_stage
            .min(avail.max_uniform_buffers_per_shader_stage),
        max_uniform_buffer_binding_size: base
            .max_uniform_buffer_binding_size
            .min(avail.max_uniform_buffer_binding_size),
        max_storage_buffer_binding_size: base
            .max_storage_buffer_binding_size
            .min(avail.max_storage_buffer_binding_size),
        min_uniform_buffer_offset_alignment: base
            .min_uniform_buffer_offset_alignment
            .max(avail.min_uniform_buffer_offset_alignment),
        min_storage_buffer_offset_alignment: base
            .min_storage_buffer_offset_alignment
            .max(avail.min_storage_buffer_offset_alignment),
        max_vertex_buffers: base.max_vertex_buffers.min(avail.max_vertex_buffers),
        max_buffer_size: base.max_buffer_size.min(avail.max_buffer_size),
        max_vertex_attributes: base.max_vertex_attributes.min(avail.max_vertex_attributes),
        max_vertex_buffer_array_stride: base
            .max_vertex_buffer_array_stride
            .min(avail.max_vertex_buffer_array_stride),
        max_inter_stage_shader_variables: base
            .max_inter_stage_shader_variables
            .min(avail.max_inter_stage_shader_variables),
        max_color_attachments: base.max_color_attachments.min(avail.max_color_attachments),
        max_color_attachment_bytes_per_sample: base
            .max_color_attachment_bytes_per_sample
            .min(avail.max_color_attachment_bytes_per_sample),
        max_compute_workgroup_storage_size: base
            .max_compute_workgroup_storage_size
            .min(avail.max_compute_workgroup_storage_size),
        max_compute_invocations_per_workgroup: base
            .max_compute_invocations_per_workgroup
            .min(avail.max_compute_invocations_per_workgroup),
        max_compute_workgroup_size_x: base
            .max_compute_workgroup_size_x
            .min(avail.max_compute_workgroup_size_x),
        max_compute_workgroup_size_y: base
            .max_compute_workgroup_size_y
            .min(avail.max_compute_workgroup_size_y),
        max_compute_workgroup_size_z: base
            .max_compute_workgroup_size_z
            .min(avail.max_compute_workgroup_size_z),
        max_compute_workgroups_per_dimension: base
            .max_compute_workgroups_per_dimension
            .min(avail.max_compute_workgroups_per_dimension),
        ..base
    }
}

#[derive(Clone, Debug)]
pub struct AdapterReport {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub surface_format: String,
    pub features_bits: String,
    pub feature_names: Vec<String>,
    pub max_texture_dimension_2d: u32,
    pub max_buffer_size: u64,
    pub max_immediate_size: u32,
    pub supports_timestamp_query: bool,
}

impl AdapterReport {
    pub fn from_adapter(adapter: &wgpu::Adapter, surface_format: wgpu::TextureFormat) -> Self {
        let info = adapter.get_info();
        let features = adapter.features();
        let limits = adapter.limits();
        let mut feature_names = Vec::new();
        for (name, flag) in features.iter_names() {
            let _ = flag;
            feature_names.push(name.to_string());
        }
        Self {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            surface_format: format!("{surface_format:?}"),
            features_bits: format!("{:?}", features.bits()),
            feature_names,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_buffer_size: limits.max_buffer_size,
            max_immediate_size: limits.max_immediate_size,
            supports_timestamp_query: features.contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }

    pub fn to_json_string(&self) -> String {
        let escaped_name = json_escape(&self.name);
        let features_json: Vec<String> = self
            .feature_names
            .iter()
            .map(|f| format!("\"{}\"", json_escape(f)))
            .collect();
        format!(
            concat!(
                "{{\n",
                "  \"name\": \"{}\",\n",
                "  \"backend\": \"{}\",\n",
                "  \"device_type\": \"{}\",\n",
                "  \"surface_format\": \"{}\",\n",
                "  \"features_bits\": \"{}\",\n",
                "  \"supports_timestamp_query\": {},\n",
                "  \"max_texture_dimension_2d\": {},\n",
                "  \"max_buffer_size\": {},\n",
                "  \"max_immediate_size\": {},\n",
                "  \"features\": [{}]\n",
                "}}"
            ),
            escaped_name,
            json_escape(&self.backend),
            json_escape(&self.device_type),
            json_escape(&self.surface_format),
            self.features_bits,
            self.supports_timestamp_query,
            self.max_texture_dimension_2d,
            self.max_buffer_size,
            self.max_immediate_size,
            features_json.join(", "),
        )
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// 16-byte aligned global uniform buffer (no `var<immediate>` / push constants).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Globals {
    pub resolution: [f32; 2],
    pub music_time_secs: f32,
    pub beat: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct QuadVertex {
    local_pos: [f32; 2],
}

/// Per-instance quad transform and color uploaded in a single vertex buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct QuadInstance {
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub color: [f32; 4],
}

const UNIT_QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex {
        local_pos: [-0.5, -0.5],
    },
    QuadVertex {
        local_pos: [0.5, -0.5],
    },
    QuadVertex {
        local_pos: [0.5, 0.5],
    },
    QuadVertex {
        local_pos: [-0.5, 0.5],
    },
];

const UNIT_QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

const VERTEX_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    1 => Float32x2,
    2 => Float32x2,
    3 => Float32,
    4 => Float32x4,
];

/// Parameters for a single instanced quad render pass.
pub struct QuadPassParams<'a> {
    pub clear_color: wgpu::Color,
    pub globals: Globals,
    pub instances: &'a [QuadInstance],
}

/// Minimal cross-platform instanced quad renderer shared by Native, Headless, and WebGPU.
pub struct QuadRenderer {
    pipeline: wgpu::RenderPipeline,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
}

impl QuadRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("playless_quad_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("quad.wgsl").into()),
        });

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let globals_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_ubo"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bg"),
            layout: &globals_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quad_pipeline_layout"),
            bind_group_layouts: &[Some(&globals_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quad_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<QuadVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &VERTEX_ATTRS,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<QuadInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &INSTANCE_ATTRS,
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let vertex_buffer = create_buffer_with_data(
            device,
            "quad_vb",
            wgpu::BufferUsages::VERTEX,
            bytemuck::cast_slice(&UNIT_QUAD_VERTICES),
        );
        let index_buffer = create_buffer_with_data(
            device,
            "quad_ib",
            wgpu::BufferUsages::INDEX,
            bytemuck::cast_slice(&UNIT_QUAD_INDICES),
        );

        let initial_capacity = 128;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quad_instance_vb"),
            size: (initial_capacity * size_of::<QuadInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            globals_buffer,
            globals_bind_group,
            vertex_buffer,
            index_buffer,
            instance_buffer,
            instance_capacity: initial_capacity,
        }
    }

    pub fn render_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        params: QuadPassParams<'_>,
    ) {
        let QuadPassParams {
            clear_color,
            globals,
            instances,
        } = params;
        queue.write_buffer(&self.globals_buffer, 0, bytemuck::bytes_of(&globals));

        if instances.len() > self.instance_capacity {
            self.instance_capacity = instances.len().next_power_of_two();
            self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quad_instance_vb"),
                size: (self.instance_capacity * size_of::<QuadInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("playless_quad_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        if !instances.is_empty() {
            pass.draw_indexed(0..6, 0, 0..instances.len() as u32);
        }
    }
}

pub(crate) fn create_buffer_with_data(
    device: &wgpu::Device,
    label: &str,
    usage: wgpu::BufferUsages,
    data: &[u8],
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: data.len() as u64,
        usage,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .expect("mapped_at_creation buffer range")
        .copy_from_slice(data);
    buffer.unmap();
    buffer
}
