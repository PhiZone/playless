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

fn displace_hash(p: vec3<f32>) -> vec2<f32> {
    let q = vec2<f32>(
        dot(p, vec3<f32>(127.1, 311.7, 74.7)),
        dot(p, vec3<f32>(269.5, 183.3, 246.1)),
    );
    return fract(sin(q) * 43758.5453123);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let amount_du = max(fx.params[0].x, 0.0);
    if amount_du <= 1e-6 {
        return textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    }
    let hz = max(fx.params[0].y, 1e-4);
    let seed = fx.params[0].z;
    let res = max(globals.resolution, vec2<f32>(1.0, 1.0));
    let px_per_du = res.y / 1080.0;
    let du_pos = (uv * res) / px_per_du;
    let block = floor(du_pos / 32.0);
    let step_idx = floor(globals.music_time_secs * hz);
    let rnd = displace_hash(vec3<f32>(block.x, block.y, step_idx + seed * 17.0));
    let angle = rnd.x * 6.28318530718;
    let mag = rnd.y * amount_du;
    let offset_px = vec2<f32>(cos(angle), sin(angle)) * (mag * px_per_du);
    let sample_uv = clamp(uv + offset_px / res, vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(src_tex, src_sampler, sample_uv, 0.0);
}
