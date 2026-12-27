use playless_assets::{ShaderBudget, transpile_glsl_fragment_to_wgsl, validate_shader_wgsl};
use playless_mode_api::ModeError;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UniformKind {
    Float,
    Int,
    Vec2,
    Vec3,
    Vec4,
}

impl UniformKind {
    #[inline]
    pub const fn scalar_count(self) -> usize {
        match self {
            Self::Float | Self::Int => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UniformBinding {
    pub name: String,
    pub kind: UniformKind,
    pub slot: usize,
    pub default: [f32; 4],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CustomShaderLayout {
    pub bindings: Vec<UniformBinding>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompiledCustomShader {
    pub wgsl: String,
    pub layout: CustomShaderLayout,
}

/// Adapts an RPE / PhiZone GLSL fragment shader to `PlaylessShaderABI`, extracts
/// `uniform <type> <name>; // %default%` metadata, transpiles via `naga` GLSL 450 -> WGSL,
/// and validates strict WebGPU safety (`validate_shader_wgsl`).
pub fn compile_rpe_glsl_shader(glsl_src: &str) -> Result<CompiledCustomShader, ModeError> {
    let mut bindings = Vec::new();
    let mut next_slot = 0usize;
    let mut body_lines = Vec::new();
    let mut macros = Vec::new();
    let mut extra_frag_color_names: Vec<String> = Vec::new();

    let normalized_src = glsl_src.replace("\r\n", "\n");
    for raw_line in normalized_src.lines() {
        let trimmed = raw_line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("#version") || lower.starts_with("precision ") {
            continue;
        }
        if is_builtin_varying_decl(trimmed) {
            continue;
        }
        if let Some(out_name) = parse_frag_out_decl(trimmed) {
            if out_name != "playless_frag_color" {
                extra_frag_color_names.push(out_name);
            }
            continue;
        }

        if let Some((ty_str, name, default_raw)) = parse_uniform_line(trimmed)? {
            match name.as_str() {
                "screenTexture" | "uMainSampler" => continue,
                "time" | "screenSize" | "beat" | "uv" | "outTexCoord" => continue,
                _ => {}
            }
            let kind = match ty_str.as_str() {
                "float" => UniformKind::Float,
                "int" => UniformKind::Int,
                "vec2" => UniformKind::Vec2,
                "vec3" => UniformKind::Vec3,
                "vec4" => UniformKind::Vec4,
                "sampler2D" => {
                    return Err(ModeError(format!(
                        "custom shader uses extra sampler2D uniform `{name}` which is excluded"
                    )));
                }
                other => {
                    return Err(ModeError(format!(
                        "custom shader uniform `{name}` has unsupported type `{other}`"
                    )));
                }
            };
            let count = kind.scalar_count();
            if next_slot + count > playless_draw::FX_PARAM_COUNT {
                return Err(ModeError(format!(
                    "custom shader exceeds {} scalar uniform slots in PlaylessShaderABI",
                    playless_draw::FX_PARAM_COUNT
                )));
            }
            let default = parse_default_values(&name, kind, default_raw.as_deref())?;
            macros.push(format!(
                "#define {name} {}",
                glsl_param_expr(kind, next_slot)
            ));
            bindings.push(UniformBinding {
                name,
                kind,
                slot: next_slot,
                default,
            });
            next_slot += count;
            continue;
        }

        body_lines.push(raw_line);
    }

    let mut body = body_lines.join("\n");
    let mut macro_colliding_names: std::collections::HashSet<String> =
        bindings.iter().map(|b| b.name.clone()).collect();
    for builtin in ["uv", "outTexCoord", "vTexCoord", "v_uv"] {
        macro_colliding_names.insert(builtin.to_string());
    }
    body = crate::rpe_compat::rpe_glsl_rewrite::rewrite_glsl_identifiers(
        &body,
        &macro_colliding_names,
    );
    body = inject_default_frag_output(&body, &extra_frag_color_names);
    // Route every texture sample through the coordinate adapter: RPE/Phira effect UVs
    // are bottom-left while Playless post-fx textures are top-left.
    body = body
        .replace("texture2D(", "texture(")
        .replace("texture(", "_playless_texture(")
        .replace("gl_FragColor", "playless_frag_color");
    for out_name in extra_frag_color_names {
        body = replace_ident(&body, &out_name, "playless_frag_color");
    }

    let full_glsl = format!(
        r#"#version 450
layout(location = 0) in vec2 _playless_topdown_uv;
layout(location = 0) out vec4 playless_frag_color;
layout(std140, set = 0, binding = 0) uniform PlaylessGlobals {{
    vec2 screenSize;
    float time;
    float beat;
}};
layout(set = 1, binding = 0) uniform texture2D _playless_src_tex;
layout(set = 1, binding = 1) uniform sampler _playless_src_samp;
layout(std140, set = 2, binding = 0) uniform PlaylessFx {{
    vec4 _playless_params[{fx_vec4_count}];
}};
vec2 _playless_flip_y(vec2 p) {{
    return vec2(p.x, 1.0 - p.y);
}}
vec2 _playless_effect_uv() {{
    return _playless_flip_y(_playless_topdown_uv);
}}
vec4 _playless_frag_coord() {{
    return vec4(_playless_effect_uv() * screenSize, 0.0, 1.0);
}}
#define uv _playless_effect_uv()
#define outTexCoord _playless_effect_uv()
#define vTexCoord _playless_effect_uv()
#define v_uv _playless_effect_uv()
#define gl_FragCoord _playless_frag_coord()
#define screenTexture sampler2D(_playless_src_tex, _playless_src_samp)
#define uMainSampler sampler2D(_playless_src_tex, _playless_src_samp)
#define _playless_texture(tex, coord) texture((tex), _playless_flip_y(coord))
{macros}
{body}
"#,
        macros = macros.join("\n"),
        fx_vec4_count = playless_draw::FX_PARAM_VEC4_COUNT,
    );

    let wgsl_raw = transpile_glsl_fragment_to_wgsl(&full_glsl)
        .map_err(|e| ModeError(format!("custom GLSL transpilation failed: {e}")))?;
    let wgsl = normalize_naga_fragment_entry(&wgsl_raw);
    validate_shader_wgsl(&wgsl, ShaderBudget::default())
        .map_err(|e| ModeError(format!("custom WGSL validation failed: {e}")))?;

    Ok(CompiledCustomShader {
        wgsl,
        layout: CustomShaderLayout { bindings },
    })
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws_comments(src: &str, mut i: usize) -> usize {
    let bytes = src.as_bytes();
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        break;
    }
    i
}

fn read_ident(src: &str, i: usize) -> (usize, &str) {
    let bytes = src.as_bytes();
    let start = i;
    let mut end = i;
    while end < bytes.len() && is_ident_cont(bytes[end]) {
        end += 1;
    }
    (end, &src[start..end])
}

fn find_main_body_brace(src: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if is_ident_start(bytes[i]) {
            let (next, ident) = read_ident(src, i);
            i = next;
            if ident != "void" {
                continue;
            }
            i = skip_ws_comments(src, i);
            if i >= bytes.len() || !is_ident_start(bytes[i]) {
                continue;
            }
            let (next, name) = read_ident(src, i);
            i = next;
            if name != "main" {
                continue;
            }
            i = skip_ws_comments(src, i);
            if i >= bytes.len() || bytes[i] != b'(' {
                continue;
            }
            let mut depth = 0i32;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            i = skip_ws_comments(src, i);
            if i < bytes.len() && bytes[i] == b'{' {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

/// RPE shaders sometimes assign only `gl_FragColor.rgb = ...;`. GLSL leaves the alpha
/// channel undefined in that case (naga zero-initializes it), which would make the
/// post-processed layer invisible. Inject a baseline source sample only when `main()`
/// might partially write or conditionally leave the fragment output unassigned; skip it
/// when `main()` unconditionally overwrites the full `vec4` output at top level to avoid
/// a wasted full-screen texture fetch on heavy passes like bloom.
fn inject_default_frag_output(body: &str, extra_frag_color_names: &[String]) -> String {
    let Some(brace) = find_main_body_brace(body) else {
        return body.to_string();
    };
    if !needs_default_frag_output(body, brace, extra_frag_color_names) {
        return body.to_string();
    }
    let mut out = String::with_capacity(body.len() + 64);
    out.push_str(&body[..=brace]);
    out.push_str(
        "
    gl_FragColor = texture2D(screenTexture, uv);",
    );
    out.push_str(&body[brace + 1..]);
    out
}

fn needs_default_frag_output(body: &str, open_brace: usize, extra_names: &[String]) -> bool {
    let bytes = body.as_bytes();
    let mut i = open_brace + 1;
    let mut depth = 0i32;
    let mut has_unconditional_full_assign = false;
    let is_out_name = |name: &str| {
        name == "gl_FragColor"
            || name == "playless_frag_color"
            || extra_names.iter().any(|n| n == name)
    };
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'{' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            if depth == 0 {
                break;
            }
            depth -= 1;
            i += 1;
            continue;
        }
        if is_ident_start(b) {
            let (next, name) = read_ident(body, i);
            i = next;
            if is_out_name(&name) {
                let after = skip_ws_comments(body, i);
                if after < bytes.len() {
                    if bytes[after] == b'.' || bytes[after] == b'[' {
                        return true;
                    }
                    if bytes[after] == b'='
                        && !(after + 1 < bytes.len() && bytes[after + 1] == b'=')
                    {
                        if depth == 0 && !has_unconditional_full_assign {
                            let mut j = after + 1;
                            while j < bytes.len() && bytes[j] != b';' {
                                if is_ident_start(bytes[j]) {
                                    let (next_j, rhs_name) = read_ident(body, j);
                                    if is_out_name(&rhs_name) {
                                        return true;
                                    }
                                    j = next_j;
                                } else {
                                    j += 1;
                                }
                            }
                            has_unconditional_full_assign = true;
                        }
                    } else if matches!(bytes[after], b'+' | b'-' | b'*' | b'/')
                        && after + 1 < bytes.len()
                        && bytes[after + 1] == b'='
                    {
                        return true;
                    } else if !has_unconditional_full_assign {
                        return true;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    !has_unconditional_full_assign
}

fn glsl_param_expr(kind: UniformKind, slot: usize) -> String {
    const COMP: [char; 4] = ['x', 'y', 'z', 'w'];
    let field = |s: usize| format!("_playless_params[{}].{}", s / 4, COMP[s % 4]);
    match kind {
        UniformKind::Float => field(slot),
        UniformKind::Int => format!("int({})", field(slot)),
        UniformKind::Vec2 => format!("vec2({}, {})", field(slot), field(slot + 1)),
        UniformKind::Vec3 => format!(
            "vec3({}, {}, {})",
            field(slot),
            field(slot + 1),
            field(slot + 2)
        ),
        UniformKind::Vec4 => format!(
            "vec4({}, {}, {}, {})",
            field(slot),
            field(slot + 1),
            field(slot + 2),
            field(slot + 3)
        ),
    }
}

fn parse_uniform_line(
    trimmed: &str,
) -> Result<Option<(String, String, Option<String>)>, ModeError> {
    let Some(rest) = trimmed.strip_prefix("uniform ") else {
        return Ok(None);
    };
    let rest = rest.trim();
    let (decl, comment) = match rest.split_once(';') {
        Some((d, c)) => (d.trim(), c.trim()),
        None => return Ok(None),
    };
    let mut parts = decl.split_whitespace();
    let Some(ty) = parts.next() else {
        return Ok(None);
    };
    let Some(name) = parts.next() else {
        return Ok(None);
    };
    if parts.next().is_some() {
        return Ok(None);
    }
    let default = if let Some(after_slashes) = comment.strip_prefix("//").map(str::trim) {
        if let Some(after_pct) = after_slashes.strip_prefix('%') {
            let Some((val_str, _)) = after_pct.split_once('%') else {
                return Err(ModeError(format!(
                    "uniform `{name}` has malformed default comment `{comment}` (missing closing `%`)"
                )));
            };
            Some(val_str.trim().to_string())
        } else {
            None
        }
    } else {
        None
    };
    Ok(Some((ty.to_string(), name.to_string(), default)))
}

fn parse_default_values(
    name: &str,
    kind: UniformKind,
    raw: Option<&str>,
) -> Result<[f32; 4], ModeError> {
    let mut out = [0.0_f32; 4];
    let Some(raw) = raw else {
        return Ok(out);
    };
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    let expected = kind.scalar_count();
    if parts.len() != expected {
        return Err(ModeError(format!(
            "uniform `{name}` ({kind:?}) default `%{raw}%` has {} component(s), expected {expected}",
            parts.len()
        )));
    }
    for (idx, part) in parts.iter().enumerate() {
        let v = part.parse::<f32>().map_err(|_| {
            ModeError(format!(
                "uniform `{name}` default component `{part}` is not a valid number"
            ))
        })?;
        if !v.is_finite() {
            return Err(ModeError(format!(
                "uniform `{name}` default component `{part}` must be finite"
            )));
        }
        out[idx] = v;
    }
    Ok(out)
}

fn is_builtin_varying_decl(trimmed: &str) -> bool {
    let check_name = |decl: &str| {
        let before_semi = decl.split(';').next().unwrap_or(decl);
        matches!(
            before_semi.trim().split_whitespace().last(),
            Some("uv" | "outTexCoord" | "vTexCoord" | "v_uv")
        )
    };
    if let Some(rest) = trimmed.strip_prefix("varying ") {
        return check_name(rest);
    }
    if let Some(rest) = trimmed.strip_prefix("in ") {
        return check_name(rest);
    }
    false
}

fn parse_frag_out_decl(trimmed: &str) -> Option<String> {
    let rest = trimmed
        .strip_prefix("out vec4 ")
        .or_else(|| trimmed.strip_prefix("out mediump vec4 "))
        .or_else(|| trimmed.strip_prefix("out highp vec4 "))?;
    let name = rest.split(';').next().unwrap_or(rest).trim();
    if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Some(name.to_string())
    } else {
        None
    }
}

fn replace_ident(src: &str, ident: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut start = 0usize;
    let bytes = src.as_bytes();
    while let Some(pos) = src[start..].find(ident) {
        let abs = start + pos;
        let end = abs + ident.len();
        let prev_ok =
            abs == 0 || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let next_ok =
            end >= bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        out.push_str(&src[start..abs]);
        if prev_ok && next_ok {
            out.push_str(replacement);
        } else {
            out.push_str(ident);
        }
        start = end;
    }
    out.push_str(&src[start..]);
    out
}

fn normalize_naga_fragment_entry(wgsl: &str) -> String {
    if wgsl.contains("fn fs_main(") {
        return wgsl.to_string();
    }
    if let Some(frag_pos) = wgsl.find("@fragment")
        && let Some(rel_fn) = wgsl[frag_pos..].find("fn main(")
    {
        let abs = frag_pos + rel_fn;
        let mut out = String::with_capacity(wgsl.len() + 4);
        out.push_str(&wgsl[..abs]);
        out.push_str("fn fs_main(");
        out.push_str(&wgsl[abs + "fn main(".len()..]);
        return out;
    }
    wgsl.replace("fn main(", "fn fs_main(")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_rpe_glsl_with_vec2_defaults_and_passes_webgpu_validation() {
        let glsl = r#"
            #version 300 es
            precision highp float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            uniform float strength; // %0.5%
            uniform vec2 offset; // %0.01, -0.02%
            uniform vec4 tint; // %1.0, 0.5, 0.2, 1.0%
            uniform float time;

            void main() {
                vec4 c = texture2D(screenTexture, clamp(uv + offset * sin(time), vec2(0.0), vec2(1.0)));
                gl_FragColor = mix(c, c * tint, clamp(strength, 0.0, 1.0));
            }
        "#;

        let compiled = compile_rpe_glsl_shader(glsl).expect("compile custom shader");
        assert!(compiled.wgsl.contains("fn fs_main("));
        assert_eq!(compiled.layout.bindings.len(), 3);
        assert_eq!(compiled.layout.bindings[0].name, "strength");
        assert_eq!(compiled.layout.bindings[0].slot, 0);
        assert!((compiled.layout.bindings[0].default[0] - 0.5).abs() < 1e-6);

        assert_eq!(compiled.layout.bindings[1].name, "offset");
        assert_eq!(compiled.layout.bindings[1].kind, UniformKind::Vec2);
        assert_eq!(compiled.layout.bindings[1].slot, 1);
        assert!((compiled.layout.bindings[1].default[0] - 0.01).abs() < 1e-6);
        assert!((compiled.layout.bindings[1].default[1] - (-0.02)).abs() < 1e-6);

        assert_eq!(compiled.layout.bindings[2].name, "tint");
        assert_eq!(compiled.layout.bindings[2].kind, UniformKind::Vec4);
        assert_eq!(compiled.layout.bindings[2].slot, 3);
        assert!((compiled.layout.bindings[2].default[2] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn custom_shader_supports_up_to_64_scalar_uniforms_and_rejects_overflow() {
        let make_shader = |count: usize| -> String {
            let mut s = String::from("varying vec2 uv;\nuniform sampler2D screenTexture;\n");
            for i in 0..count {
                s.push_str(&format!("uniform float u{i}; // %0.0%\n"));
            }
            s.push_str("void main() {\n    float acc = 0.0;\n");
            for i in 0..count {
                s.push_str(&format!("    acc += u{i};\n"));
            }
            s.push_str("    gl_FragColor = texture2D(screenTexture, uv) + vec4(acc * 0.0);\n}\n");
            s
        };
        let ok = compile_rpe_glsl_shader(&make_shader(20)).expect("20 uniforms should compile");
        assert_eq!(ok.layout.bindings.len(), 20);
        assert_eq!(ok.layout.bindings[19].slot, 19);

        let full = compile_rpe_glsl_shader(&make_shader(64)).expect("64 uniforms should compile");
        assert_eq!(full.layout.bindings.len(), 64);
        assert_eq!(full.layout.bindings[63].slot, 63);

        let err = compile_rpe_glsl_shader(&make_shader(65))
            .expect_err("65 uniforms must exceed PlaylessShaderABI");
        assert!(err.0.contains("64"), "unexpected error: {}", err.0);
    }

    #[test]
    fn uniform_shadowing_parameters_and_reserved_identifiers_compile() {
        let glsl = r#"
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            uniform float intensity; // %1.0%

            vec3 shade(float intensity) {
                return vec3(intensity);
            }

            void main() {
                vec4 sample = texture2D(screenTexture, uv);
                gl_FragColor = vec4(sample.rgb * shade(intensity), sample.a);
            }
        "#;
        let compiled = compile_rpe_glsl_shader(glsl).expect("shadowed/reserved shader compiles");
        assert!(compiled.wgsl.contains("fs_main"));
    }

    #[test]
    fn partial_rgb_assignment_initializes_alpha_from_source() {
        let glsl = r#"
            #version 100
            precision mediump float;
            varying lowp vec2 uv;
            uniform sampler2D screenTexture;
            void main() {
                gl_FragColor.rgb = texture2D(screenTexture, uv).rgb * 0.5;
            }
        "#;
        let compiled = compile_rpe_glsl_shader(glsl).expect("compile partial shader");
        let init = compiled
            .wgsl
            .find("playless_frag_color = ")
            .expect("initial source assignment emitted");
        let partial = compiled
            .wgsl
            .find("playless_frag_color.x = ")
            .expect("partial rgb assignment emitted");
        assert!(
            init < partial,
            "source sample must initialize output before partial writes"
        );
        assert_eq!(compiled.wgsl.matches("playless_frag_color = ").count(), 1);
    }

    #[test]
    fn rejects_extra_sampler2d_uniform_cleanly() {
        let glsl = r#"
            uniform sampler2D screenTexture;
            uniform sampler2D lutTex;
            void main() { gl_FragColor = vec4(1.0); }
        "#;
        assert!(compile_rpe_glsl_shader(glsl).is_err());
    }

    #[test]
    fn bottom_left_effect_uv_gl_fragcoord_and_local_shadowing_compile() {
        let glsl = r#"
            #version 100
            precision mediump float;
            varying lowp vec2 uv;
            uniform sampler2D screenTexture;
            uniform vec2 screenSize;
            uniform float time;

            void main() {
                vec2 uv = gl_FragCoord.st / screenSize;
                vec4 a = texture2D(screenTexture, uv + vec2(uv.y, 0.0) * 0.0);
                vec4 b = texture(screenTexture, uv);
                gl_FragColor = vec4(a.rgb, b.a) * vec4(uv.y, 1.0, uv.x, 1.0);
            }
        "#;
        let compiled =
            compile_rpe_glsl_shader(glsl).expect("shadowed/gl_FragCoord shader compiles");
        assert!(compiled.wgsl.contains("fn fs_main("));
        // gl_FragCoord is derived from the bottom-left effect UV, not the top-left
        // WGSL fragment position builtin.
        assert!(!compiled.wgsl.contains("@builtin(position)"));
    }

    #[test]
    fn unconditional_full_assign_skips_redundant_default_sample() {
        let glsl = r#"
            #version 100
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            void main() {
                vec4 c = texture2D(screenTexture, uv);
                gl_FragColor = vec4(c.rgb * 0.5, c.a);
            }
        "#;
        let compiled = compile_rpe_glsl_shader(glsl).expect("full-assign shader compiles");
        assert_eq!(
            compiled.wgsl.matches("textureSample").count(),
            1,
            "must not inject redundant source fetch when main() unconditionally assigns gl_FragColor:\n{}",
            compiled.wgsl
        );

        let conditional = r#"
            #version 100
            precision mediump float;
            varying vec2 uv;
            uniform sampler2D screenTexture;
            uniform float gate;
            void main() {
                if (gate > 0.5) {
                    gl_FragColor = vec4(1.0);
                }
            }
        "#;
        let compiled_cond =
            compile_rpe_glsl_shader(conditional).expect("conditional shader compiles");
        assert!(
            compiled_cond.wgsl.matches("textureSample").count() >= 1,
            "conditional output write must keep default source sample:\n{}",
            compiled_cond.wgsl
        );
    }

    #[test]
    fn rejects_malformed_default_annotations_strictly() {
        let bad_unclosed = r#"
            uniform sampler2D screenTexture;
            uniform float strength; // %0.1$
            void main() { gl_FragColor = texture2D(screenTexture, uv) * strength; }
        "#;
        assert!(compile_rpe_glsl_shader(bad_unclosed).is_err());

        let bad_arity = r#"
            uniform sampler2D screenTexture;
            uniform vec3 col; // %0.0, 1.0, 0.0, 1.0%
            void main() { gl_FragColor = vec4(col, 1.0); }
        "#;
        assert!(compile_rpe_glsl_shader(bad_arity).is_err());
    }
}
