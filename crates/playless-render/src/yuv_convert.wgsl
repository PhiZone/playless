struct YuvParams {
    // x = matrix (0=BT.601, 1=BT.709, 2=BT.2020)
    // y = range  (0=Limited, 1=Full)
    // z = format (0=I420, 1=NV12)
    // w = reserved
    config: vec4<u32>,
    // xy = uv scale to skip decoder alignment padding (e.g. 1080/1088)
    uv_scale: vec4<f32>,
}

@group(0) @binding(0) var tex_y: texture_2d<f32>;
@group(0) @binding(1) var tex_u_or_uv: texture_2d<f32>;
@group(0) @binding(2) var tex_v: texture_2d<f32>;
@group(0) @binding(3) var yuv_sampler: sampler;
@group(0) @binding(4) var<uniform> params: YuvParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let suv = uv * params.uv_scale.xy;
    let raw_y = textureSampleLevel(tex_y, yuv_sampler, suv, 0.0).r;
    var raw_u: f32;
    var raw_v: f32;
    if (params.config.z == 1u) {
        let ch = textureSampleLevel(tex_u_or_uv, yuv_sampler, suv, 0.0).rg;
        raw_u = ch.x;
        raw_v = ch.y;
    } else {
        raw_u = textureSampleLevel(tex_u_or_uv, yuv_sampler, suv, 0.0).r;
        raw_v = textureSampleLevel(tex_v, yuv_sampler, suv, 0.0).r;
    }

    var y: f32;
    var u: f32;
    var v: f32;
    if (params.config.y == 1u) {
        // Full range [0..255]
        y = raw_y;
        u = raw_u - 0.5;
        v = raw_v - 0.5;
    } else {
        // Limited/TV range: Y [16..235], UV [16..240]
        y = (raw_y - (16.0 / 255.0)) * (255.0 / 219.0);
        u = (raw_u - (128.0 / 255.0)) * (255.0 / 224.0);
        v = (raw_v - (128.0 / 255.0)) * (255.0 / 224.0);
    }

    var rgb: vec3<f32>;
    if (params.config.x == 1u) {
        // BT.709
        rgb = vec3<f32>(
            y + 1.5748 * v,
            y - 0.187324 * u - 0.468124 * v,
            y + 1.8556 * u,
        );
    } else if (params.config.x == 2u) {
        // BT.2020 (non-constant luminance)
        rgb = vec3<f32>(
            y + 1.4746 * v,
            y - 0.164553 * u - 0.571353 * v,
            y + 1.8814 * u,
        );
    } else {
        // BT.601
        rgb = vec3<f32>(
            y + 1.402 * v,
            y - 0.344136 * u - 0.714136 * v,
            y + 1.772 * u,
        );
    }

    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
