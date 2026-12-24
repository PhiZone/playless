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
    let col = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    let luma = dot(col.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let amount = clamp(fx.params[0].x, 0.0, 1.0);
    return vec4<f32>(mix(col.rgb, vec3<f32>(luma), amount), col.a);
}
