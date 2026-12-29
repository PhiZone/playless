pub mod archive;
pub mod error;
pub mod font;
pub mod shader;
pub mod text_layout;
pub mod texture;

pub use archive::{ArchiveLimits, AssetArchive, is_video_extension};
pub use error::AssetError;
pub use font::{
    DEFAULT_FONT_TTF, DynamicAlphaFontAtlas, FontMetrics, LayoutGlyphQuad, NOCTURNE_UI_FONT_TTF,
    PROTOCOL_BODY_FONT_TTF, PROTOCOL_DISPLAY_FONT_TTF, TextHorizontalAlign,
    clear_runtime_cjk_fallback_font, default_font_stack, nocturne_ui_font_faces,
    protocol_body_font_faces, protocol_display_font_faces, runtime_bold_cjk_fallback_font,
    runtime_cjk_fallback_font, runtime_protocol_cjk_display_font,
    set_runtime_bold_cjk_fallback_font, set_runtime_cjk_fallback_font,
    set_runtime_protocol_cjk_display_font, with_default_cjk_fallback,
};
pub use text_layout::{
    FontFaceData, FontStackLookup, PositionedGlyph, ScaledFontMetrics, ShapedPathCluster,
    ShapedPathGlyph, ShapedTextLayout, SingleFontLookup, TextAlignMode, TextClusterTransform,
    TextDirection, TextLayoutStyle, TextOrientation, TextOverflowMode, TextStrokeStyle,
    TextStyleSpan, TextWrapMode, TextWritingMode, grapheme_count, layout_rich_text,
    shape_clusters_for_path,
};
#[cfg(not(target_arch = "wasm32"))]
pub use font::load_runtime_cjk_fonts_from_dir;
pub use shader::{
    CHROMATIC_WGSL, CIRCLE_BLUR_WGSL, DISPLACE_WGSL, FISHEYE_WGSL, GLITCH_WGSL, GRAYSCALE_WGSL,
    NOISE_WGSL, PIXEL_WGSL, POST_FX_BINDINGS, PostFxBindingDoc, RADIAL_BLUR_WGSL, SHOCKWAVE_WGSL,
    SHUTTER_WGSL, ShaderBudget, ShaderReport, VIGNETTE_WGSL, all_builtin_shaders,
    transpile_glsl_fragment_to_wgsl, validate_post_fx_wgsl, validate_shader_wgsl,
};
pub use texture::{AnimatedTextureAtlas, TextureData, TextureHandle};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_post_fx_shaders_pass_abi_validation() {
        for (id, wgsl) in all_builtin_shaders() {
            validate_post_fx_wgsl(wgsl)
                .unwrap_or_else(|e| panic!("builtin shader {id} failed ABI validation: {e}"));
        }
    }

    #[test]
    fn immediate_push_constants_are_rejected() {
        let bad = r#"
            var<immediate> bad_push: vec4<f32>;
            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                return vec4<f32>(uv, 0.0, 1.0) + bad_push;
            }
        "#;
        assert!(validate_post_fx_wgsl(bad).is_err());
    }

    #[test]
    fn glsl_fragment_transpiles_to_valid_wgsl() {
        let glsl = r#"
            #version 450
            layout(location = 0) in vec2 v_uv;
            layout(location = 0) out vec4 o_color;
            void main() {
                o_color = vec4(v_uv.x, v_uv.y, 0.5, 1.0);
            }
        "#;
        let wgsl = transpile_glsl_fragment_to_wgsl(glsl).expect("glsl -> wgsl");
        assert!(wgsl.contains("@fragment"));
    }

    #[test]
    fn shader_validator_accepts_bounded_loops_and_rejects_unbounded_discard_and_bad_groups() {
        let flash = r#"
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
    let src = textureSampleLevel(src_tex, src_sampler, uv, 0.0);
    let tint = fx.params[1];
    let weight = clamp(fx.params[0].x * tint.a, 0.0, 1.0);
    return vec4<f32>(mix(src.rgb, tint.rgb * src.a, weight), src.a);
}
"#;
        let rep = validate_shader_wgsl(flash, ShaderBudget::default()).expect("flash.wgsl valid");
        assert_eq!(rep.texture_sample_count, 1);
        assert!(!rep.has_bounded_loops);

        // All 10 Phira shaders + DISPLACE_WGSL must pass strict validation (including bounded loops!).
        for (name, wgsl) in [
            ("vignette", VIGNETTE_WGSL),
            ("chromatic", CHROMATIC_WGSL),
            ("grayscale", GRAYSCALE_WGSL),
            ("fisheye", FISHEYE_WGSL),
            ("glitch", GLITCH_WGSL),
            ("noise", NOISE_WGSL),
            ("pixel", PIXEL_WGSL),
            ("radial_blur", RADIAL_BLUR_WGSL),
            ("circle_blur", CIRCLE_BLUR_WGSL),
            ("shockwave", SHOCKWAVE_WGSL),
            ("displace", DISPLACE_WGSL),
        ] {
            let r = validate_shader_wgsl(wgsl, ShaderBudget::default())
                .unwrap_or_else(|e| panic!("{name} failed strict shader validation: {e}"));
            assert!(r.texture_sample_count >= 1, "{name} should sample texture");
        }

        // Group 2 changed to group 3 must be rejected!
        let bad_group = flash.replace("@group(2) @binding(0)", "@group(3) @binding(0)");
        assert!(validate_shader_wgsl(&bad_group, ShaderBudget::default()).is_err());

        // Unbounded loop must be rejected!
        let unbounded_loop = flash.replace(
            "let weight =",
            "var k = 0;\n    loop { if (src.r > 0.5) { break; } k = k + 1; }\n    let weight =",
        );
        assert!(validate_shader_wgsl(&unbounded_loop, ShaderBudget::default()).is_err());

        // Excessively large bounded loop must be rejected!
        let huge_loop = flash.replace(
            "let weight =",
            "var acc = 0.0;\n    for (var i = 0; i < 1000; i = i + 1) { acc = acc + 0.001; }\n    let weight =",
        );
        assert!(validate_shader_wgsl(&huge_loop, ShaderBudget::default()).is_err());

        // Discard must be rejected!
        let with_discard =
            flash.replace("let weight =", "if (uv.x < 0.0) { discard; }\n    let weight =");
        assert!(validate_shader_wgsl(&with_discard, ShaderBudget::default()).is_err());
    }
}
