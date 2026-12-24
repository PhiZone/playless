struct Globals {
    resolution: vec2<f32>,
    music_time_secs: f32,
    beat: f32,
}

@group(0) @binding(0)
var<uniform> globals: Globals;

@group(1) @binding(0)
var tex: texture_2d<f32>;

@group(1) @binding(1)
var samp: sampler;

struct VertexInput {
    @location(0) local_pos: vec2<f32>,
}

struct InstanceInput {
    @location(1) pos: vec2<f32>,
    @location(2) size: vec2<f32>,
    @location(3) rotation: f32,
    @location(4) uv_rect: vec4<f32>,
    @location(5) color: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs_main(vert: VertexInput, inst: InstanceInput) -> VertexOutput {
    let c = cos(inst.rotation);
    let s = sin(inst.rotation);
    let scaled = vert.local_pos * inst.size;
    let rotated = vec2<f32>(
        scaled.x * c - scaled.y * s,
        scaled.x * s + scaled.y * c,
    );
    let pixel = inst.pos + rotated;

    let ndc_x = (pixel.x / globals.resolution.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pixel.y / globals.resolution.y) * 2.0;

    let local_uv = vert.local_pos + vec2<f32>(0.5, 0.5);

    var out: VertexOutput;
    out.clip_position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, local_uv);
    out.color = inst.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv) * in.color;
}
