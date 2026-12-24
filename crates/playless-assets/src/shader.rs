use naga::back::wgsl as wgsl_out;
use naga::front::glsl;
use naga::front::wgsl as wgsl_in;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{AddressSpace, ShaderStage};

use crate::error::AssetError;

const ABI_HEADER: &str = r#"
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
"#;

/// PlaylessShaderABI Post-FX fragment shader contract (WGSL):
/// - `@group(0) @binding(0) var<uniform> globals: Globals;` (`resolution: vec2<f32>, music_time_secs: f32, beat: f32`)
/// - `@group(1) @binding(0) var src_tex: texture_2d<f32>;`
/// - `@group(1) @binding(1) var src_sampler: sampler;`
/// - `@group(2) @binding(0) var<uniform> fx: EffectParams;` (`params: array<vec4<f32>, 16>`)
/// - Fragment entry point `fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32>`
///
/// ShaderId(1): Radial vignette (`fx.params[0] = [strength, radius, extend, _]`, `fx.params[1] = rgba_color`).
/// Uses the RPE/PhiZone vignette curve `pow(clamp(uv.x*(1-uv.x)*uv.y*(1-uv.y)*radius, 0, 1), extend)`.
pub const VIGNETTE_WGSL: &str = r#"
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
    let radius = max(fx.params[0].y, 0.001);
    let extend = max(fx.params[0].z, 1e-4);
    let prod = max(uv.x * (1.0 - uv.x) * uv.y * (1.0 - uv.y) * radius, 0.0);
    let vig = clamp(pow(prod, extend), 0.0, 1.0);
    let edge_col = fx.params[1];
    return vec4<f32>(mix(edge_col.rgb, col.rgb, vig), col.a);
}
"#;

/// ShaderId(2): Chromatic aberration using radial multi-sample spectral dispersion
/// (`power = params[0].y`, `sampleCount = params[0].z`).
pub const CHROMATIC_WGSL: &str = r#"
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
    let count = clamp(i32(fx.params[0].z + 0.5), 2, 32);
    let power = fx.params[0].y;
    let offset = (uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.0, -1.0);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var w_sum = vec3<f32>(0.0, 0.0, 0.0);
    var a_acc = 0.0;
    let denom = f32(count - 1);
    for (var i = 0; i < count; i = i + 1) {
        let t = 2.0 * f32(i) / denom;
        let w = max(vec3<f32>(1.0 - t, 1.0 - abs(t - 1.0), t - 1.0), vec3<f32>(0.0));
        let s_uv = clamp(uv + (t - 1.0) * power * offset, vec2<f32>(0.0), vec2<f32>(1.0));
        let s = textureSampleLevel(src_tex, src_sampler, s_uv, 0.0);
        acc = acc + w * s.rgb;
        w_sum = w_sum + w;
        a_acc = max(a_acc, s.a);
    }
    let rgb = acc / max(w_sum, vec3<f32>(1e-5));
    return vec4<f32>(rgb, a_acc);
}
"#;

/// ShaderId(3): Grayscale luminance mix (`fx.params[0].x = factor`).
pub const GRAYSCALE_WGSL: &str = r#"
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
"#;

/// ShaderId(4): Aspect-corrected barrel/pincushion fisheye (`fx.params[0].x = power`), NaN-guarded.
pub const FISHEYE_WGSL: &str = r#"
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
    let power = fx.params[0].x;
    if abs(power) < 1e-5 {
        return textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    }
    let res = max(globals.resolution, vec2<f32>(1.0, 1.0));
    let aspect = res.x / res.y;
    let p = vec2<f32>(uv.x, uv.y / aspect);
    let m = vec2<f32>(0.5, 0.5 / aspect);
    let d = p - m;
    let r = length(d);
    if r < 1e-5 {
        return textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    }
    let m_len = max(length(m), 1e-5);
    let np = (3.14159265 / m_len) * power;
    let bind = select(select(m.y, m.x, aspect < 1.0), m_len, np > 0.0);
    var sample_p: vec2<f32>;
    if np > 0.0 {
        sample_p = m + (d / r) * tan(r * np) * bind / max(abs(tan(bind * np)), 1e-5);
    } else {
        let k = max(-np * 10.0, 1e-5);
        sample_p = m + (d / r) * atan(r * k) * bind / max(abs(atan(bind * k)), 1e-5);
    }
    let out_uv = clamp(vec2<f32>(sample_p.x, sample_p.y * aspect), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(src_tex, src_sampler, out_uv, 0.0);
}
"#;

/// ShaderId(5): Temporal block glitch + RGB split (`params[0] = [power, rate, speed, block_count]`, `params[1].x = color_rate`).
pub const GLITCH_WGSL: &str = r#"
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

fn glitch_random(seed: f32) -> f32 {
    let q = dot(vec2<f32>(seed, seed), vec2<f32>(3525.46, -54.3415));
    return fract(543.2543 * sin(q));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let power = fx.params[0].x;
    let rate = fx.params[0].y;
    let speed = fx.params[0].z;
    let block_count = fx.params[0].w;
    let color_rate = fx.params[1].x;
    let time = globals.music_time_secs;

    // RPE/Phira effect UV is bottom-left; this ABI's `uv` is top-left.
    let effect_uv_y = 1.0 - uv.y;
    let enable_shift = select(0.0, 1.0, glitch_random(trunc(time * speed)) < rate);
    let safe_block_count = select(block_count, 1.0, abs(block_count) < 1e-6);
    let band = trunc(effect_uv_y * safe_block_count) / safe_block_count;
    let shift = (glitch_random(band + time) - 0.5) * power * enable_shift;

    let g_uv = clamp(vec2<f32>(uv.x + shift, uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let r_uv = clamp(vec2<f32>(g_uv.x + color_rate, g_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let b_uv = clamp(vec2<f32>(g_uv.x - color_rate, g_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));

    let c = textureSampleLevel(src_tex, src_sampler, g_uv, 0.0);
    let r = textureSampleLevel(src_tex, src_sampler, r_uv, 0.0).r;
    let b = textureSampleLevel(src_tex, src_sampler, b_uv, 0.0).b;
    return vec4<f32>(mix(c.r, r, enable_shift), c.g, mix(c.b, b, enable_shift), c.a);
}
"#;

/// ShaderId(6): Deterministic UV jitter film noise (`fx.params[0] = [seed, power, _, _]`).
pub const NOISE_WGSL: &str = r#"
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

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(
        dot(p, vec2<f32>(12.9898, 78.233)),
        dot(p, vec2<f32>(-148.998, -65.233)),
    );
    return fract(sin(q) * 43758.5453);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let seed = fx.params[0].x;
    let power = fx.params[0].y;
    let effect_uv = vec2<f32>(uv.x, 1.0 - uv.y);
    let new_effect_uv = effect_uv + (hash22(effect_uv + vec2<f32>(seed, 0.0)) - vec2<f32>(0.5, 0.5)) * power;
    let s_uv = clamp(vec2<f32>(new_effect_uv.x, 1.0 - new_effect_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(src_tex, src_sampler, s_uv, 0.0);
}
"#;

/// ShaderId(7): Quantized mosaic pixelation (`fx.params[0].x = size`).
pub const PIXEL_WGSL: &str = r#"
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
    let size = max(fx.params[0].x, 1.0);
    let factor = max(globals.resolution / size, vec2<f32>(1.0, 1.0));
    let effect_uv = vec2<f32>(uv.x, 1.0 - uv.y);
    let q_uv = floor(effect_uv * factor + vec2<f32>(0.5, 0.5)) / factor;
    let sample_uv = clamp(vec2<f32>(q_uv.x, 1.0 - q_uv.y), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(src_tex, src_sampler, sample_uv, 0.0);
}
"#;

/// ShaderId(8): Radial zoom blur (`fx.params[0] = [center_x, center_y, power, sample_count]`), explicit alpha output.
pub const RADIAL_BLUR_WGSL: &str = r#"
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
    let center = vec2<f32>(fx.params[0].x, fx.params[0].y);
    let power = fx.params[0].z;
    let count = clamp(i32(fx.params[0].w + 0.5), 1, 32);
    let dir = uv - center;
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var i = 0; i < count; i = i + 1) {
        let s_uv = clamp(uv - power * dir * f32(i), vec2<f32>(0.0), vec2<f32>(1.0));
        acc = acc + textureSampleLevel(src_tex, src_sampler, s_uv, 0.0);
    }
    return vec4<f32>(acc.rgb / f32(count), clamp(acc.a / f32(count), 0.0, 1.0));
}
"#;

/// ShaderId(9): Bounded circular max-luminance bokeh blur (`fx.params[0].x = size`).
/// Caps sample grid to radius <= 6 (at most 169 taps scaled by pixel stride) to avoid mobile/WebGPU TDR.
pub const CIRCLE_BLUR_WGSL: &str = r#"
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
    let radius_px = clamp(fx.params[0].x, 0.0, 64.0);
    if radius_px < 0.5 {
        return textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    }
    let step_grid = 6;
    let texel = (radius_px / f32(step_grid)) / max(globals.resolution, vec2<f32>(1.0, 1.0));
    var best = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    var best_score = dot(best.rgb, best.rgb);
    let r2 = f32(step_grid * step_grid);
    for (var y = -step_grid; y <= step_grid; y = y + 1) {
        for (var x = -step_grid; x <= step_grid; x = x + 1) {
            let fx_i = f32(x);
            let fy_i = f32(y);
            if fx_i * fx_i + fy_i * fy_i <= r2 {
                let s_uv = clamp(uv + vec2<f32>(fx_i, fy_i) * texel, vec2<f32>(0.0), vec2<f32>(1.0));
                let c = textureSampleLevel(src_tex, src_sampler, s_uv, 0.0);
                let sc = dot(c.rgb, c.rgb);
                if sc > best_score {
                    best_score = sc;
                    best = c;
                }
            }
        }
    }
    return best;
}
"#;

/// ShaderId(10): Expanding shockwave ring (`fx.params[0] = [progress, center_x, center_y, width]`, `fx.params[1] = [distortion, expand, _, _]`).
pub const SHOCKWAVE_WGSL: &str = r#"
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
    let progress = fx.params[0].x;
    let center = vec2<f32>(fx.params[0].y, fx.params[0].z);
    let width = max(fx.params[0].w, 1e-4);
    let distortion = fx.params[1].x;
    let expand = fx.params[1].y;

    let res = max(globals.resolution, vec2<f32>(1.0, 1.0));
    let aspect = res.y / res.x;
    let adj_uv = vec2<f32>(uv.x, (uv.y - 0.5) * aspect + 0.5);
    let adj_center = vec2<f32>(center.x, (center.y - 0.5) * aspect + 0.5);
    let d_vec = adj_uv - adj_center;
    let dist = length(d_vec);

    if progress < 1e-4 || dist < 1e-4 || abs(dist - progress) > width {
        return textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    }

    let diff = dist - progress;
    let pow_in = max(abs(diff * expand), 1e-4);
    let scale_diff = max(1.0 - pow(pow_in, distortion), 0.0);
    let denom = max(progress * dist * 40.0, 1e-4);
    let dir = d_vec / dist;
    let offset_uv = clamp(uv + dir * (diff * scale_diff / denom), vec2<f32>(0.0), vec2<f32>(1.0));
    let col = textureSampleLevel(src_tex, src_sampler, offset_uv, 0.0);
    let highlight = clamp(scale_diff / denom, 0.0, 1.5);
    return vec4<f32>(col.rgb + col.rgb * highlight, col.a);
}
"#;

/// ShaderId(11): Diagonal shutter wipe with integrated leading-edge stripe.
pub const SHUTTER_WGSL: &str = r#"
struct EffectParams {
    params: array<vec4<f32>, 16>,
}
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var src_sampler: sampler;
@group(2) @binding(0) var<uniform> fx: EffectParams;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let p = fx.params[0];
    let x = uv.x + (uv.y - 0.5) * p.y;
    let distance = abs(x - p.z);
    let extent = max(p.z, 1.0 - p.z) + 0.5 * abs(p.y);
    let edge = p.x * (extent + p.w) - distance;
    let aa = max(fwidth(x), 0.00001);
    let visible = smoothstep(0.0, aa, edge);
    let stripe = 1.0 - smoothstep(p.w - aa, p.w, edge);
    let src = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    return mix(src, fx.params[1], stripe) * visible;
}
"#;

/// ShaderId(12): PhiZone native stage-space block displacement.
/// `fx.params[0] = [amount_du, hz, seed, px_per_du]`.
pub const DISPLACE_WGSL: &str = r#"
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
    let px_per_du = max(fx.params[0].w, 1e-4);
    let res = max(globals.resolution, vec2<f32>(1.0, 1.0));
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
"#;

pub fn all_builtin_shaders() -> [(u32, &'static str); 12] {
    [
        (1, VIGNETTE_WGSL),
        (2, CHROMATIC_WGSL),
        (3, GRAYSCALE_WGSL),
        (4, FISHEYE_WGSL),
        (5, GLITCH_WGSL),
        (6, NOISE_WGSL),
        (7, PIXEL_WGSL),
        (8, RADIAL_BLUR_WGSL),
        (9, CIRCLE_BLUR_WGSL),
        (10, SHOCKWAVE_WGSL),
        (11, SHUTTER_WGSL),
        (12, DISPLACE_WGSL),
    ]
}

/// Documentation and validation descriptor for a required PZC WGSL post-FX binding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PostFxBindingDoc {
    pub group: u32,
    pub binding: u32,
    pub declaration: &'static str,
    pub layout: &'static str,
}

/// Authoritative binding contract enforced by [`validate_shader_wgsl`].
pub const POST_FX_BINDINGS: &[PostFxBindingDoc] = &[
    PostFxBindingDoc {
        group: 0,
        binding: 0,
        declaration: "var<uniform> globals: Globals",
        layout: "16 bytes: `resolution: vec2<f32>` (0), `music_time_secs: f32` (8), `beat: f32` (12)",
    },
    PostFxBindingDoc {
        group: 1,
        binding: 0,
        declaration: "src_tex: texture_2d<f32>",
        layout: "Previous stage linear premultiplied RGBA texture",
    },
    PostFxBindingDoc {
        group: 1,
        binding: 1,
        declaration: "src_sampler: sampler",
        layout: "Linear filter, `ClampToEdge`, LOD 0",
    },
    PostFxBindingDoc {
        group: 2,
        binding: 0,
        declaration: "var<uniform> fx: EffectParams",
        layout: "256 bytes: `params: array<vec4<f32>, 16>` (64 `f32` scalars)",
    },
];

/// Resource and static-analysis budget for untrusted WGSL fragment shaders.
#[derive(Copy, Clone, Debug)]
pub struct ShaderBudget {
    pub max_source_bytes: usize,
    pub max_expressions: usize,
    pub max_texture_samples: usize,
    pub max_call_depth: usize,
    pub max_loop_iterations: usize,
}

impl Default for ShaderBudget {
    fn default() -> Self {
        Self {
            max_source_bytes: 256 * 1024,
            max_expressions: 24576,
            max_texture_samples: 300,
            max_call_depth: 16,
            max_loop_iterations: 256,
        }
    }
}

/// Reflection summary returned when a fragment shader passes strict validation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ShaderReport {
    pub expression_count: usize,
    pub texture_sample_count: usize,
    pub has_bounded_loops: bool,
}

/// Strictly validates and reflects a PZC v1 WGSL fragment module:
/// - Single `@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32>` entry point.
/// - Exact 4 bindings: `(0,0)` 16-byte `Globals`, `(1,0)` `texture_2d<f32>`, `(1,1)` `sampler`, `(2,0)` 256-byte `EffectParams`.
/// - Rejects extra bindings, storage, immediate, writable globals, atomics, overrides, `discard`, unbounded loops, recursion, and budget overflows.
/// - Permits statically provable bounded counting loops, multiplying loop body expression & texture-sample cost by worst-case iteration count.
pub fn validate_shader_wgsl(
    wgsl_src: &str,
    budget: ShaderBudget,
) -> Result<ShaderReport, AssetError> {
    use naga::{
        ArraySize, Binding, Expression, ImageClass, ImageDimension, Scalar, Statement, TypeInner,
        VectorSize,
    };

    if wgsl_src.len() > budget.max_source_bytes {
        return Err(AssetError(format!(
            "WGSL shader source ({} bytes) exceeds limit ({} bytes)",
            wgsl_src.len(),
            budget.max_source_bytes
        )));
    }

    let module = wgsl_in::parse_str(wgsl_src)
        .map_err(|e| AssetError(format!("WGSL parse failed: {}", e.emit_to_string(wgsl_src))))?;

    if !module.overrides.is_empty() {
        return Err(AssetError(
            "WGSL shader forbids pipeline-overridable constants (`override`)".to_string(),
        ));
    }

    if module.entry_points.len() != 1 {
        return Err(AssetError(format!(
            "WGSL shader requires exactly 1 entry point, found {}",
            module.entry_points.len()
        )));
    }
    let ep = &module.entry_points[0];
    if ep.stage != ShaderStage::Fragment || ep.name != "fs_main" {
        return Err(AssetError(format!(
            "shader entry point must be `@fragment fn fs_main`, found `{:?} {}`",
            ep.stage, ep.name
        )));
    }

    // Verify exact entry signature: 1 argument `@location(0) vec2<f32>`, return `@location(0) vec4<f32>`
    // (either directly or wrapped in a single-member struct as emitted by naga GLSL->WGSL).
    if ep.function.arguments.len() != 1 {
        return Err(AssetError(format!(
            "shader `fs_main` must take exactly 1 parameter (`@location(0) uv: vec2<f32>`), found {}",
            ep.function.arguments.len()
        )));
    }
    let arg0 = &ep.function.arguments[0];
    if !matches!(
        arg0.binding,
        Some(Binding::Location { location: 0, .. })
    ) {
        return Err(AssetError(
            "shader `fs_main` parameter must be bound to `@location(0)`".to_string(),
        ));
    }
    let arg0_ty = &module.types[arg0.ty].inner;
    if !matches!(
        arg0_ty,
        TypeInner::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::F32
        }
    ) {
        return Err(AssetError(
            "shader `fs_main` parameter must have type `vec2<f32>`".to_string(),
        ));
    }
    let Some(ret) = &ep.function.result else {
        return Err(AssetError(
            "shader `fs_main` must return `@location(0) vec4<f32>`".to_string(),
        ));
    };
    let ret_ok = match (&ret.binding, &module.types[ret.ty].inner) {
        (
            Some(Binding::Location { location: 0, .. }),
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::F32,
            },
        ) => true,
        (None, TypeInner::Struct { members, .. }) if members.len() == 1 => {
            matches!(
                members[0].binding,
                Some(Binding::Location { location: 0, .. })
            ) && matches!(
                module.types[members[0].ty].inner,
                TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::F32,
                }
            )
        }
        _ => false,
    };
    if !ret_ok {
        return Err(AssetError(
            "shader `fs_main` must return `@location(0) vec4<f32>`".to_string(),
        ));
    }

    // Reject atomic types anywhere in module.
    for (_, ty) in module.types.iter() {
        if matches!(ty.inner, TypeInner::Atomic(_)) {
            return Err(AssetError("shader forbids atomic types".to_string()));
        }
    }

    // Verify exact bindings `(0,0)`, `(1,0)`, `(1,1)`, `(2,0)` and reject any forbidden globals
    // (per-invocation `var<private>` staging variables emitted by naga GLSL->WGSL are permitted).
    let mut saw_globals = false;
    let mut saw_tex = false;
    let mut saw_sampler = false;
    let mut saw_fx = false;

    for (_, gv) in module.global_variables.iter() {
        let Some(rb) = gv.binding else {
            if gv.space == AddressSpace::Private {
                continue;
            }
            return Err(AssetError(format!(
                "shader forbids unbound or writable module global `{:?}` ({:?})",
                gv.name, gv.space
            )));
        };
        match (rb.group, rb.binding) {
            (0, 0) => {
                if saw_globals || gv.space != AddressSpace::Uniform {
                    return Err(AssetError(
                        "shader `(0,0)` must be a single `var<uniform>` Globals struct".to_string(),
                    ));
                }
                match &module.types[gv.ty].inner {
                    TypeInner::Struct { members, span } if *span == 16 && members.len() == 3 => {
                        let m0_ok = members[0].offset == 0
                            && matches!(
                                module.types[members[0].ty].inner,
                                TypeInner::Vector {
                                    size: VectorSize::Bi,
                                    scalar: Scalar::F32
                                }
                            );
                        let m1_ok = members[1].offset == 8
                            && matches!(
                                module.types[members[1].ty].inner,
                                TypeInner::Scalar(Scalar::F32)
                            );
                        let m2_ok = members[2].offset == 12
                            && matches!(
                                module.types[members[2].ty].inner,
                                TypeInner::Scalar(Scalar::F32)
                            );
                        if !(m0_ok && m1_ok && m2_ok) {
                            return Err(AssetError(
                                "shader `(0,0)` Globals layout mismatch (expected vec2<f32>@0, f32@8, f32@12)".to_string(),
                            ));
                        }
                    }
                    _ => {
                        return Err(AssetError(
                            "shader `(0,0)` Globals must be a 16-byte struct".to_string(),
                        ))
                    }
                }
                saw_globals = true;
            }
            (1, 0) => {
                if saw_tex || gv.space != AddressSpace::Handle {
                    return Err(AssetError(
                        "shader `(1,0)` must be a single `texture_2d<f32>`".to_string(),
                    ));
                }
                if !matches!(
                    module.types[gv.ty].inner,
                    TypeInner::Image {
                        dim: ImageDimension::D2,
                        arrayed: false,
                        class: ImageClass::Sampled {
                            kind: naga::ScalarKind::Float,
                            multi: false
                        }
                    }
                ) {
                    return Err(AssetError(
                        "shader `(1,0)` must have type `texture_2d<f32>`".to_string(),
                    ));
                }
                saw_tex = true;
            }
            (1, 1) => {
                if saw_sampler || gv.space != AddressSpace::Handle {
                    return Err(AssetError(
                        "shader `(1,1)` must be a single `sampler`".to_string(),
                    ));
                }
                if !matches!(
                    module.types[gv.ty].inner,
                    TypeInner::Sampler { comparison: false }
                ) {
                    return Err(AssetError(
                        "shader `(1,1)` must have type `sampler` (non-comparison)".to_string(),
                    ));
                }
                saw_sampler = true;
            }
            (2, 0) => {
                if saw_fx || gv.space != AddressSpace::Uniform {
                    return Err(AssetError(
                        "shader `(2,0)` must be a single `var<uniform>` EffectParams struct"
                            .to_string(),
                    ));
                }
                match &module.types[gv.ty].inner {
                    TypeInner::Struct { members, span } if *span == 256 && members.len() == 1 => {
                        let m0 = &members[0];
                        let ok = m0.offset == 0
                            && matches!(
                                module.types[m0.ty].inner,
                                TypeInner::Array {
                                    base,
                                    size: ArraySize::Constant(n),
                                    stride: 16
                                } if n.get() == 16 && matches!(
                                    module.types[base].inner,
                                    TypeInner::Vector {
                                        size: VectorSize::Quad,
                                        scalar: Scalar::F32
                                    }
                                )
                            );
                        if !ok {
                            return Err(AssetError(
                                "shader `(2,0)` EffectParams must contain `array<vec4<f32>, 16>` at offset 0 stride 16".to_string(),
                            ));
                        }
                    }
                    _ => {
                        return Err(AssetError(
                            "shader `(2,0)` EffectParams must be a 256-byte struct".to_string(),
                        ))
                    }
                }
                saw_fx = true;
            }
            (g, b) => {
                return Err(AssetError(format!(
                    "shader forbids unexpected binding `@group({g}) @binding({b})`"
                )));
            }
        }
    }

    if !(saw_tex && saw_sampler) {
        return Err(AssetError(
            "shader requires source texture `(1,0)` and sampler `(1,1)` bindings".to_string(),
        ));
    }

    // Run standard Naga WebGPU validation.
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .map_err(|e| AssetError(format!("WGSL validation failed: {e}")))?;

    // Static budget & bounded-control-flow check starting from `fs_main` call graph.
    let mut report = ShaderReport {
        expression_count: 0,
        texture_sample_count: 0,
        has_bounded_loops: false,
    };

    #[derive(Copy, Clone, Debug)]
    struct IntRange {
        min: i64,
        max: i64,
    }

    impl IntRange {
        fn exact(v: i64) -> Self {
            Self { min: v, max: v }
        }
        fn clamp_to(self, lo: Self, hi: Self) -> Self {
            Self {
                min: self.min.max(lo.min),
                max: self.max.min(hi.max),
            }
        }
    }

    fn eval_int_range(
        module: &naga::Module,
        func: &naga::Function,
        handle: naga::Handle<Expression>,
        locals: &std::collections::HashMap<naga::Handle<naga::LocalVariable>, IntRange>,
        depth: usize,
    ) -> Option<IntRange> {
        if depth > 16 {
            return None;
        }
        match &func.expressions[handle] {
            Expression::Literal(lit) => match *lit {
                naga::Literal::I32(v) => Some(IntRange::exact(v as i64)),
                naga::Literal::U32(v) => Some(IntRange::exact(v as i64)),
                naga::Literal::AbstractInt(v) => Some(IntRange::exact(v)),
                _ => None,
            },
            Expression::ZeroValue(_) => Some(IntRange::exact(0)),
            Expression::Constant(c) => {
                let init = module.constants[*c].init;
                match &module.global_expressions[init] {
                    Expression::Literal(naga::Literal::I32(v)) => Some(IntRange::exact(*v as i64)),
                    Expression::Literal(naga::Literal::U32(v)) => Some(IntRange::exact(*v as i64)),
                    Expression::Literal(naga::Literal::AbstractInt(v)) => Some(IntRange::exact(*v)),
                    Expression::ZeroValue(_) => Some(IntRange::exact(0)),
                    _ => None,
                }
            }
            Expression::Load { pointer } => match &func.expressions[*pointer] {
                Expression::LocalVariable(lv) => locals.get(lv).copied(),
                _ => None,
            },
            Expression::Unary {
                op: naga::UnaryOperator::Negate,
                expr,
            } => {
                let r = eval_int_range(module, func, *expr, locals, depth + 1)?;
                Some(IntRange {
                    min: r.max.checked_neg()?,
                    max: r.min.checked_neg()?,
                })
            }
            Expression::Binary { op, left, right } => {
                let a = eval_int_range(module, func, *left, locals, depth + 1)?;
                let b = eval_int_range(module, func, *right, locals, depth + 1)?;
                match op {
                    naga::BinaryOperator::Add => Some(IntRange {
                        min: a.min.checked_add(b.min)?,
                        max: a.max.checked_add(b.max)?,
                    }),
                    naga::BinaryOperator::Subtract => Some(IntRange {
                        min: a.min.checked_sub(b.max)?,
                        max: a.max.checked_sub(b.min)?,
                    }),
                    naga::BinaryOperator::Multiply => {
                        let c1 = a.min.checked_mul(b.min)?;
                        let c2 = a.min.checked_mul(b.max)?;
                        let c3 = a.max.checked_mul(b.min)?;
                        let c4 = a.max.checked_mul(b.max)?;
                        Some(IntRange {
                            min: c1.min(c2).min(c3).min(c4),
                            max: c1.max(c2).max(c3).max(c4),
                        })
                    }
                    _ => None,
                }
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                ..
            } => match fun {
                naga::MathFunction::Clamp => {
                    let lo = eval_int_range(module, func, (*arg1)?, locals, depth + 1)?;
                    let hi = eval_int_range(module, func, (*arg2)?, locals, depth + 1)?;
                    if lo.min > hi.max {
                        return None;
                    }
                    if let Some(v) = eval_int_range(module, func, *arg, locals, depth + 1) {
                        Some(v.clamp_to(lo, hi))
                    } else {
                        Some(IntRange {
                            min: lo.min,
                            max: hi.max,
                        })
                    }
                }
                naga::MathFunction::Min => {
                    let a = eval_int_range(module, func, *arg, locals, depth + 1);
                    let b = eval_int_range(module, func, (*arg1)?, locals, depth + 1);
                    match (a, b) {
                        (Some(a), Some(b)) => Some(IntRange {
                            min: a.min.min(b.min),
                            max: a.max.min(b.max),
                        }),
                        _ => None,
                    }
                }
                naga::MathFunction::Max => {
                    let a = eval_int_range(module, func, *arg, locals, depth + 1);
                    let b = eval_int_range(module, func, (*arg1)?, locals, depth + 1);
                    match (a, b) {
                        (Some(a), Some(b)) => Some(IntRange {
                            min: a.min.max(b.min),
                            max: a.max.max(b.max),
                        }),
                        _ => None,
                    }
                }
                _ => None,
            },
            Expression::As { expr, .. } => eval_int_range(module, func, *expr, locals, depth + 1),
            _ => None,
        }
    }

    fn block_writes_local(block: &[Statement], func: &naga::Function, lv: naga::Handle<naga::LocalVariable>) -> bool {
        for stmt in block {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if matches!(func.expressions[*pointer], Expression::LocalVariable(v) if v == lv) {
                        return true;
                    }
                }
                Statement::Block(b) => {
                    if block_writes_local(b, func, lv) {
                        return true;
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if block_writes_local(accept, func, lv) || block_writes_local(reject, func, lv) {
                        return true;
                    }
                }
                Statement::Switch { cases, .. } => {
                    if cases.iter().any(|c| block_writes_local(&c.body, func, lv)) {
                        return true;
                    }
                }
                Statement::Loop { body, continuing, .. } => {
                    if block_writes_local(body, func, lv) || block_writes_local(continuing, func, lv) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn extract_step_from_block(
        module: &naga::Module,
        func: &naga::Function,
        block: &[Statement],
        locals: &std::collections::HashMap<naga::Handle<naga::LocalVariable>, IntRange>,
    ) -> Option<(naga::Handle<naga::LocalVariable>, i64)> {
        for stmt in block {
            if let Statement::Store { pointer, value } = stmt
                && let Expression::LocalVariable(lv) = func.expressions[*pointer]
                && let Expression::Binary { op, left, right } = func.expressions[*value]
            {
                let left_is_lv = matches!(
                    func.expressions[left],
                    Expression::Load { pointer: p }
                        if matches!(func.expressions[p], Expression::LocalVariable(v) if v == lv)
                );
                let right_is_lv = matches!(
                    func.expressions[right],
                    Expression::Load { pointer: p }
                        if matches!(func.expressions[p], Expression::LocalVariable(v) if v == lv)
                );
                match op {
                    naga::BinaryOperator::Add if left_is_lv => {
                        let r = eval_int_range(module, func, right, locals, 0)?;
                        if r.min == r.max && r.min != 0 {
                            return Some((lv, r.min));
                        }
                    }
                    naga::BinaryOperator::Add if right_is_lv => {
                        let r = eval_int_range(module, func, left, locals, 0)?;
                        if r.min == r.max && r.min != 0 {
                            return Some((lv, r.min));
                        }
                    }
                    naga::BinaryOperator::Subtract if left_is_lv => {
                        let r = eval_int_range(module, func, right, locals, 0)?;
                        if r.min == r.max && r.min != 0 {
                            return Some((lv, -r.min));
                        }
                    }
                    _ => {}
                }
            }
        }
        None
    }

    fn extract_loop_bound(
        module: &naga::Module,
        func: &naga::Function,
        body: &[Statement],
        continuing: &[Statement],
        break_if: Option<naga::Handle<Expression>>,
        locals: &std::collections::HashMap<naga::Handle<naga::LocalVariable>, IntRange>,
    ) -> Option<usize> {
        let (lv, step) = extract_step_from_block(module, func, continuing, locals)?;
        if block_writes_local(body, func, lv) {
            return None;
        }
        let init_range = locals.get(&lv).copied().or_else(|| {
            func.local_variables[lv]
                .init
                .and_then(|h| eval_int_range(module, func, h, locals, 0))
        })?;

        // Extract the "continue while" condition from either the leading `if` guard or `break_if`.
        let mut continue_cond: Option<(naga::Handle<Expression>, bool)> = None;
        for stmt in body {
            match stmt {
                Statement::Emit(_) => continue,
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let accept_breaks =
                        accept.len() == 1 && matches!(accept[0], Statement::Break) && reject.is_empty();
                    let reject_breaks =
                        reject.len() == 1 && matches!(reject[0], Statement::Break) && accept.is_empty();
                    if reject_breaks {
                        continue_cond = Some((*condition, false));
                    } else if accept_breaks {
                        continue_cond = Some((*condition, true));
                    }
                    break;
                }
                _ => break,
            }
        }
        if continue_cond.is_none()
            && let Some(bi) = break_if
        {
            continue_cond = Some((bi, true));
        }
        let (mut cond_expr, mut negated) = continue_cond?;
        while let Expression::Unary {
            op: naga::UnaryOperator::LogicalNot,
            expr,
        } = func.expressions[cond_expr]
        {
            cond_expr = expr;
            negated = !negated;
        }
        let Expression::Binary { op, left, right } = func.expressions[cond_expr] else {
            return None;
        };
        let is_lv = |h: naga::Handle<Expression>| -> bool {
            matches!(
                func.expressions[h],
                Expression::Load { pointer: p }
                    if matches!(func.expressions[p], Expression::LocalVariable(v) if v == lv)
            )
        };
        let (mut cmp_op, bound_expr) = if is_lv(left) {
            (op, right)
        } else if is_lv(right) {
            let flipped = match op {
                naga::BinaryOperator::Less => naga::BinaryOperator::Greater,
                naga::BinaryOperator::LessEqual => naga::BinaryOperator::GreaterEqual,
                naga::BinaryOperator::Greater => naga::BinaryOperator::Less,
                naga::BinaryOperator::GreaterEqual => naga::BinaryOperator::LessEqual,
                other => other,
            };
            (flipped, left)
        } else {
            return None;
        };
        if negated {
            cmp_op = match cmp_op {
                naga::BinaryOperator::Less => naga::BinaryOperator::GreaterEqual,
                naga::BinaryOperator::LessEqual => naga::BinaryOperator::Greater,
                naga::BinaryOperator::Greater => naga::BinaryOperator::LessEqual,
                naga::BinaryOperator::GreaterEqual => naga::BinaryOperator::Less,
                _ => return None,
            };
        }
        let bound_range = eval_int_range(module, func, bound_expr, locals, 0)?;
        let span = match (step > 0, cmp_op) {
            (true, naga::BinaryOperator::Less) => {
                if bound_range.max <= init_range.min {
                    0
                } else {
                    (bound_range.max - init_range.min + step - 1) / step
                }
            }
            (true, naga::BinaryOperator::LessEqual) => {
                if bound_range.max < init_range.min {
                    0
                } else {
                    (bound_range.max - init_range.min) / step + 1
                }
            }
            (false, naga::BinaryOperator::Greater) => {
                let s = -step;
                if init_range.max <= bound_range.min {
                    0
                } else {
                    (init_range.max - bound_range.min + s - 1) / s
                }
            }
            (false, naga::BinaryOperator::GreaterEqual) => {
                let s = -step;
                if init_range.max < bound_range.min {
                    0
                } else {
                    (init_range.max - bound_range.min) / s + 1
                }
            }
            _ => return None,
        };
        usize::try_from(span).ok()
    }

    fn count_emit_cost(func: &naga::Function, range: &naga::Range<Expression>) -> (usize, usize) {
        let mut exprs = 0usize;
        let mut samples = 0usize;
        for h in range.clone() {
            exprs += 1;
            if matches!(
                func.expressions[h],
                Expression::ImageSample { .. } | Expression::ImageLoad { .. }
            ) {
                samples += 1;
            }
        }
        (exprs, samples)
    }

    #[allow(clippy::too_many_arguments)]
    fn audit_block(
        module: &naga::Module,
        func: &naga::Function,
        block: &[Statement],
        budget: ShaderBudget,
        depth: usize,
        multiplier: usize,
        locals: &mut std::collections::HashMap<naga::Handle<naga::LocalVariable>, IntRange>,
        report: &mut ShaderReport,
    ) -> Result<(), AssetError> {
        if depth > budget.max_call_depth {
            return Err(AssetError(
                "shader call depth exceeds budget (or recursive call detected)".to_string(),
            ));
        }
        for stmt in block {
            match stmt {
                Statement::Emit(range) => {
                    let (e, s) = count_emit_cost(func, range);
                    report.expression_count = report
                        .expression_count
                        .saturating_add(e.saturating_mul(multiplier));
                    report.texture_sample_count = report
                        .texture_sample_count
                        .saturating_add(s.saturating_mul(multiplier));
                    if report.expression_count > budget.max_expressions {
                        return Err(AssetError(format!(
                            "shader expression count ({}) exceeds budget ({})",
                            report.expression_count, budget.max_expressions
                        )));
                    }
                    if report.texture_sample_count > budget.max_texture_samples {
                        return Err(AssetError(format!(
                            "shader texture sample count ({}) exceeds budget ({})",
                            report.texture_sample_count, budget.max_texture_samples
                        )));
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = func.expressions[*pointer] {
                        if let Some(r) = eval_int_range(module, func, *value, locals, 0) {
                            locals.insert(lv, r);
                        } else {
                            locals.remove(&lv);
                        }
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let Some(max_iters) =
                        extract_loop_bound(module, func, body, continuing, *break_if, locals)
                    else {
                        return Err(AssetError(
                            "shader forbids unbounded loops (must be a statically bounded counting loop)"
                                .to_string(),
                        ));
                    };
                    if max_iters > budget.max_loop_iterations {
                        return Err(AssetError(format!(
                            "shader loop max iterations ({max_iters}) exceeds budget ({})",
                            budget.max_loop_iterations
                        )));
                    }
                    let nested_mult = multiplier.saturating_mul(max_iters.max(1));
                    if nested_mult > budget.max_loop_iterations {
                        return Err(AssetError(format!(
                            "nested shader loop iterations ({nested_mult}) exceed budget ({})",
                            budget.max_loop_iterations
                        )));
                    }
                    report.has_bounded_loops = true;
                    let mut loop_locals = locals.clone();
                    audit_block(
                        module,
                        func,
                        body,
                        budget,
                        depth,
                        nested_mult,
                        &mut loop_locals,
                        report,
                    )?;
                    audit_block(
                        module,
                        func,
                        continuing,
                        budget,
                        depth,
                        nested_mult,
                        &mut loop_locals,
                        report,
                    )?;
                }
                Statement::Kill => {
                    return Err(AssetError("shader forbids `discard`".to_string()));
                }
                Statement::Atomic { .. }
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {
                    return Err(AssetError(
                        "shader forbids atomics and barriers".to_string(),
                    ));
                }
                Statement::Block(b) => {
                    audit_block(module, func, b, budget, depth, multiplier, locals, report)?
                }
                Statement::If { accept, reject, .. } => {
                    let mut a_locals = locals.clone();
                    let mut r_locals = locals.clone();
                    audit_block(
                        module,
                        func,
                        accept,
                        budget,
                        depth,
                        multiplier,
                        &mut a_locals,
                        report,
                    )?;
                    audit_block(
                        module,
                        func,
                        reject,
                        budget,
                        depth,
                        multiplier,
                        &mut r_locals,
                        report,
                    )?;
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        let mut c_locals = locals.clone();
                        audit_block(
                            module,
                            func,
                            &c.body,
                            budget,
                            depth,
                            multiplier,
                            &mut c_locals,
                            report,
                        )?;
                    }
                }
                Statement::Call { function, .. } => {
                    let callee = &module.functions[*function];
                    audit_func(module, callee, budget, depth + 1, multiplier, report)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn audit_func(
        module: &naga::Module,
        func: &naga::Function,
        budget: ShaderBudget,
        depth: usize,
        multiplier: usize,
        report: &mut ShaderReport,
    ) -> Result<(), AssetError> {
        let mut locals = std::collections::HashMap::new();
        for (lv_handle, lv) in func.local_variables.iter() {
            if let Some(init) = lv.init
                && let Some(r) = eval_int_range(module, func, init, &locals, 0)
            {
                locals.insert(lv_handle, r);
            }
        }
        audit_block(
            module,
            func,
            &func.body,
            budget,
            depth,
            multiplier,
            &mut locals,
            report,
        )
    }

    audit_func(&module, &ep.function, budget, 0, 1, &mut report)?;
    Ok(report)
}

/// Validates a WGSL fragment shader against WebGPU baseline capabilities and `PlaylessShaderABI`.
/// Explicitly rejects `var<immediate>` / push constants, which are unsupported on WebGPU.
pub fn validate_post_fx_wgsl(wgsl_src: &str) -> Result<(), AssetError> {
    let _ = ABI_HEADER;
    let module = wgsl_in::parse_str(wgsl_src)
        .map_err(|e| AssetError(format!("WGSL parse failed: {}", e.emit_to_string(wgsl_src))))?;

    for (_, gv) in module.global_variables.iter() {
        if gv.space == AddressSpace::Immediate {
            return Err(AssetError(
                "var<immediate> (push constants) is forbidden under PlaylessShaderABI / WebGPU"
                    .to_string(),
            ));
        }
    }

    let has_fs_main = module
        .entry_points
        .iter()
        .any(|ep| ep.stage == ShaderStage::Fragment && ep.name == "fs_main");
    if !has_fs_main {
        return Err(AssetError(
            "PlaylessShaderABI shader must define fragment entry point `fs_main`".to_string(),
        ));
    }

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .map_err(|e| AssetError(format!("WGSL validation failed: {e}")))?;

    Ok(())
}

/// Transpiles a GLSL 450 fragment shader into validated WebGPU-safe WGSL via `naga`.
pub fn transpile_glsl_fragment_to_wgsl(glsl_src: &str) -> Result<String, AssetError> {
    let mut frontend = glsl::Frontend::default();
    let options = glsl::Options::from(ShaderStage::Fragment);
    let module = frontend
        .parse(&options, glsl_src)
        .map_err(|e| AssetError(format!("GLSL parse failed: {e:?}")))?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| AssetError(format!("transpiled GLSL validation failed: {e}")))?;

    wgsl_out::write_string(&module, &info, wgsl_out::WriterFlags::empty())
        .map_err(|e| AssetError(format!("WGSL emission failed: {e}")))
}
