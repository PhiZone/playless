//! Workspace maintenance tasks (`cargo xtask ...`).
//!
//! Currently provides:
//! - `gen-pzc-docs [--out <dir>]`: Generates VitePress-ready Markdown reference pages and
//!   PZC/1 JSON Schema purely from authoritative metadata exported by `playless-pzc`,
//!   `playless-assets`, and registered [`PzcModeSchema`] implementations.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use playless_assets::{POST_FX_BINDINGS, ShaderBudget};
use playless_mode_phigros::pzc::PhigrosPzcSchema;
use playless_pzc::{
    EXPR_BUILTIN_FUNCTIONS, EXPR_BUILTIN_NAMESPACES, NODE_EXPR_PROPERTIES, PZC_FORMAT_VERSION,
    PzcModeSchema, ValueType, ast::Ease, eval_raw_ease,
};

const AUTO_HEADER: &str =
    "<!-- AUTO-GENERATED FROM PhiZone/playless via `cargo xtask gen-pzc-docs`. DO NOT EDIT. -->\n\n";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let result = match args[0].as_str() {
        "gen-pzc-docs" => cmd_gen_pzc_docs(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown xtask subcommand: `{other}`")),
    };

    if let Err(err) = result {
        eprintln!("xtask error: {err}");
        process::exit(1);
    }
}

fn print_usage() {
    println!(
        "Usage: cargo xtask <command>\n\nCommands:\n  gen-pzc-docs [--out <dir>]   Generate VitePress Markdown reference pages & JSON Schema"
    );
}

fn cmd_gen_pzc_docs(args: &[String]) -> Result<(), String> {
    let mut out_dir = PathBuf::from("target/pzc-docs-generated");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing value for `--out`".to_string())?;
                out_dir = PathBuf::from(val);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 1;
    }

    let schemas: [&dyn PzcModeSchema; 1] = [&PhigrosPzcSchema];

    write_file(&out_dir.join("reference/easings.md"), &render_easings_md())?;
    write_file(
        &out_dir.join("reference/expressions.md"),
        &render_expressions_md(),
    )?;
    write_file(
        &out_dir.join("reference/post-fx-abi.md"),
        &render_post_fx_abi_md(),
    )?;

    for schema in schemas {
        let mode_path = out_dir
            .join("reference/modes")
            .join(format!("{}.md", schema.mode_id()));
        write_file(&mode_path, &render_mode_schema_md(schema))?;
    }

    write_file(
        &out_dir.join("schema/pzc-v1.schema.json"),
        &render_pzc_envelope_schema(&schemas)?,
    )?;

    println!(
        "Generated PZC reference documentation & schema into {}",
        out_dir.display()
    );
    Ok(())
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir `{}`: {e}", parent.display()))?;
    }
    fs::write(path, content)
        .map_err(|e| format!("failed to write `{}`: {e}", path.display()))
}

fn render_ease_svg(ease: Ease) -> String {
    const W: f64 = 72.0;
    const H: f64 = 24.0;
    const STEPS: usize = 48;
    let mut pts = String::new();
    for i in 0..=STEPS {
        let u = i as f64 / STEPS as f64;
        let y_val = if matches!(ease, Ease::Step) && i < STEPS {
            0.0
        } else {
            eval_raw_ease(ease, u)
        };
        let x = u * W;
        let y = H - y_val * H;
        if !pts.is_empty() {
            pts.push(' ');
        }
        let _ = write!(pts, "{x:.1},{y:.1}");
    }
    if matches!(ease, Ease::Step) {
        // Explicit vertical jump at u = 1.0 so the step curve reads clearly.
        pts = format!("0.0,{H:.1} {W:.1},{H:.1} {W:.1},0.0");
    }
    format!(
        r#"<svg width="80" height="36" viewBox="-4 -10 80 44" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><line x1="0" y1="0" x2="72" y2="0" stroke="var(--vp-c-divider)" stroke-dasharray="2 2" stroke-width="1"/><line x1="0" y1="24" x2="72" y2="24" stroke="var(--vp-c-divider)" stroke-dasharray="2 2" stroke-width="1"/><polyline points="{pts}" stroke="var(--vp-c-brand-1)" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>"#
    )
}

fn analyze_ease(ease: Ease) -> (f64, f64, &'static str) {
    if matches!(ease, Ease::Step) {
        return (0.0, 1.0, "Discrete step");
    }
    const SAMPLES: usize = 1000;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut prev = eval_raw_ease(ease, 0.0);
    let mut monotonic = true;
    for i in 0..=SAMPLES {
        let u = i as f64 / SAMPLES as f64;
        let v = eval_raw_ease(ease, u);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        if v + 1e-9 < prev {
            monotonic = false;
        }
        prev = v;
    }
    let behavior = if min_v < -1e-4 || max_v > 1.0 + 1e-4 {
        "Overshoots `[0, 1]`"
    } else if !monotonic {
        "Non-monotonic"
    } else {
        "Monotonic"
    };
    (min_v, max_v, behavior)
}

fn render_easings_md() -> String {
    let mut out = String::new();
    out.push_str("---\ntitle: Easing Curves\n---\n\n");
    out.push_str(AUTO_HEADER);
    out.push_str("# Easing Curves Reference\n\n");
    out.push_str("Continuous keyframes (`number`, `vec2`, `color`, `ratio`) accept any named preset below or a cubic Bezier tuple `[x1, y1, x2, y2]` with `x1, x2 ∈ [0, 1]`.\n\n");
    out.push_str("## Named Presets\n\n");
    out.push_str("| Name | Curve | Output Range | Behavior | `easeRange` |\n| :--- | :---: | :---: | :--- | :---: |\n");
    for &ease in Ease::ALL_NAMED {
        let name = ease.as_name().unwrap_or("cubicBezier");
        let svg = render_ease_svg(ease);
        let (min_v, max_v, behavior) = analyze_ease(ease);
        let range = if min_v.abs() < 1e-4 && (max_v - 1.0).abs() < 1e-4 {
            "`[0, 1]`".to_string()
        } else {
            format!("`[{min_v:.3}, {max_v:.3}]`")
        };
        let supports_clip = if matches!(ease, Ease::Step) {
            "No"
        } else {
            "Yes"
        };
        let _ = writeln!(
            out,
            "| `{name}` | {svg} | {range} | {behavior} | {supports_clip} |"
        );
    }
    out.push_str("\n## Sub-Range Clipping (`easeRange`)\n\n");
    out.push_str("Any non-step easing may specify `easeRange: [l, r]` with `0 <= l < r <= 1`. The clipped value is evaluated as:\n\n");
    out.push_str("```text\nE_clip(u) = (E(l + (r - l) * u) - E(l)) / (E(r) - E(l))\n```\n\n");
    out.push_str("Segments where `E(r) - E(l) == 0` are rejected at compile time.\n");
    out
}

fn render_expressions_md() -> String {
    let mut out = String::new();
    out.push_str("---\ntitle: Expression Language\n---\n\n");
    out.push_str(AUTO_HEADER);
    out.push_str("# Expression Language Reference\n\n");
    out.push_str("PZC expressions are pure, statically typed, cycle-checked, loop-free expressions with no host I/O or mutation.\n\n");

    out.push_str("## Value Types\n\n");
    let mut type_items: Vec<String> = ValueType::ALL
        .iter()
        .map(|vt| {
            if vt.is_shader_only() {
                format!("`{}` *(shader only)*", vt.as_name())
            } else {
                format!("`{}`", vt.as_name())
            }
        })
        .collect();
    type_items.push("`grade` *(mode judgement enum)*".to_string());
    let _ = writeln!(out, "{}\n", type_items.join(" · "));

    out.push_str("## Built-in Namespaces\n\n");
    out.push_str("| Path | Scope | Description |\n| :--- | :--- | :--- |\n");
    for ns in EXPR_BUILTIN_NAMESPACES {
        let _ = writeln!(out, "| {} | {} | {} |", ns.display_path, ns.scope, ns.description);
    }

    out.push_str("\n## Addressable Node Properties\n\n");
    out.push_str("| Property Path | `.x` / `.y` Swizzle |\n| :--- | :---: |\n");
    for prop in NODE_EXPR_PROPERTIES {
        let swizzle = if prop.allow_xy_swizzle { "Yes" } else { "No" };
        let _ = writeln!(out, "| `{}` | {swizzle} |", prop.path);
    }

    out.push_str("\n## Built-in Functions\n\n");
    out.push_str("| Function | Arity | Signature | Notes |\n| :--- | :---: | :--- | :--- |\n");
    for func in EXPR_BUILTIN_FUNCTIONS {
        let arity = if func.min_args == func.max_args {
            func.min_args.to_string()
        } else {
            format!("{}..={}", func.min_args, func.max_args)
        };
        let sig = func.signature.replace('|', "\\|");
        let notes = func.notes.replace('|', "\\|");
        let _ = writeln!(out, "| `{}` | {arity} | `{sig}` | {notes} |", func.name);
    }
    out
}

fn render_post_fx_abi_md() -> String {
    let budget = ShaderBudget::default();
    let mut out = String::new();
    out.push_str("---\ntitle: WGSL Post-FX Interface\n---\n\n");
    out.push_str(AUTO_HEADER);
    out.push_str("# WGSL Post-FX Interface\n\n");
    out.push_str("All post-processing effects are provided as package-bundled `.wgsl` fragment modules. No implementation-defined built-in filters exist in PZC.\n\n");

    out.push_str("## Resource Bindings\n\n");
    out.push_str("| Group | Binding | Declaration | Layout |\n| ---: | ---: | :--- | :--- |\n");
    for b in POST_FX_BINDINGS {
        let _ = writeln!(
            out,
            "| {} | {} | `{}` | {} |",
            b.group, b.binding, b.declaration, b.layout
        );
    }

    out.push_str("\n## Uniform Parameter Scalar Packing\n\n");
    out.push_str("| Type | Scalar Width | Packing Convention |\n| :--- | ---: | :--- |\n");
    for vt in ValueType::ALL {
        if let (Some(width), Some(packing)) = (vt.shader_scalar_width(), vt.shader_packing_doc()) {
            let _ = writeln!(out, "| `{}` | {width} | {packing} |", vt.as_name());
        }
    }

    out.push_str("\n## Default Static Validation Budgets\n\n");
    out.push_str("| Limit | Default Value |\n| :--- | ---: |\n");
    let _ = writeln!(out, "| Max WGSL source size | {} bytes |", budget.max_source_bytes);
    let _ = writeln!(out, "| Max static expression cost | {} |", budget.max_expressions);
    let _ = writeln!(out, "| Max texture samples | {} |", budget.max_texture_samples);
    let _ = writeln!(out, "| Max helper call depth | {} |", budget.max_call_depth);
    let _ = writeln!(out, "| Max bounded loop iterations | {} |", budget.max_loop_iterations);
    out
}

fn render_mode_schema_md(schema: &dyn PzcModeSchema) -> String {
    let mut out = String::new();
    let mode_id = schema.mode_id();
    let _ = writeln!(out, "---\ntitle: Mode `{mode_id}`\n---\n");
    out.push_str(AUTO_HEADER);
    let _ = writeln!(out, "# Mode Specification: `{mode_id}`\n");
    let majors: Vec<String> = schema
        .supported_majors()
        .iter()
        .map(|m| format!("`{mode_id}/{m}`"))
        .collect();
    let _ = writeln!(out, "- **Supported `mode` specifiers**: {}", majors.join(", "));
    let _ = writeln!(out, "- **Base `format`**: `{PZC_FORMAT_VERSION}`\n");

    out.push_str("## Opt-In Capabilities (`requires`)\n\n");
    if schema.supported_capabilities().is_empty() {
        out.push_str("None.\n\n");
    } else {
        out.push_str("| Capability ID | Description |\n| :--- | :--- |\n");
        for cap in schema.supported_capabilities() {
            let _ = writeln!(out, "| `{}` | {} |", cap.id, cap.description);
        }
        out.push('\n');
    }

    out.push_str("## Note Types\n\n");
    out.push_str("| Type | Requires `until` | Description |\n| :--- | :---: | :--- |\n");
    for nt in schema.note_types() {
        let req = if nt.requires_until { "Yes" } else { "No" };
        let _ = writeln!(out, "| `{}` | {req} | {} |", nt.id, nt.description);
    }
    out.push('\n');

    out.push_str("## HUD Slots (`kind: \"hud\"`)\n\n");
    let slots: Vec<String> = schema.hud_slots().iter().map(|s| format!("`{s}`")).collect();
    let _ = writeln!(out, "{}\n", slots.join(" · "));

    out.push_str("## Hit Actions (`rules.gates[].deny`, `hit.phases`)\n\n");
    let actions: Vec<String> = schema
        .hit_actions()
        .iter()
        .map(|a| format!("`{a}`"))
        .collect();
    let _ = writeln!(out, "{}\n", actions.join(" · "));

    out.push_str("## Judgement Grades (`event.grade`)\n\n");
    let grades: Vec<String> = schema
        .judge_grades()
        .iter()
        .map(|g| format!("`{g}`"))
        .collect();
    let _ = writeln!(out, "{}\n", grades.join(" · "));

    out.push_str("## Read-Only Mode Variables (`mode.*`)\n\n");
    if schema.mode_readonly_vars().is_empty() {
        out.push_str("None.\n");
    } else {
        out.push_str("| Variable | Type | Visual Only | Description |\n| :--- | :--- | :---: | :--- |\n");
        for v in schema.mode_readonly_vars() {
            let vis = if v.visual_only { "Yes" } else { "No" };
            let _ = writeln!(
                out,
                "| `mode.{}` | `{}` | {vis} | {} |",
                v.name,
                v.value_type.as_name(),
                v.description
            );
        }
    }

    out
}

fn render_pzc_envelope_schema(schemas: &[&dyn PzcModeSchema]) -> Result<String, String> {
    let known_modes: Vec<String> = schemas
        .iter()
        .flat_map(|s| {
            s.supported_majors()
                .iter()
                .map(move |m| format!("{}/{m}", s.mode_id()))
        })
        .collect();
    let easings: Vec<&str> = Ease::ALL_NAMED
        .iter()
        .filter_map(|e| e.as_name())
        .collect();

    let schema = serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "PhiZone Chart Format (pzc/1) Envelope Schema",
        "description": "Auto-generated mode-extensible PZC/1 structural envelope. Mode-specific slots, actions, note types, and capabilities are validated against the active PzcModeSchema.",
        "type": "object",
        "required": ["format", "mode", "music", "assets", "timing", "nodes"],
        "additionalProperties": false,
        "properties": {
            "format": { "const": PZC_FORMAT_VERSION },
            "mode": {
                "type": "string",
                "pattern": "^[a-z][a-z0-9_-]*/[1-9][0-9]*$",
                "examples": known_modes
            },
            "requires": {
                "type": "array",
                "items": {
                    "type": "string",
                    "pattern": "^[A-Za-z][A-Za-z0-9_-]*(\\.[A-Za-z][A-Za-z0-9_-]*)*$"
                },
                "uniqueItems": true
            },
            "modeConfig": {
                "type": "object",
                "description": "Optional mode-defined configuration object validated by the target mode schema."
            },
            "meta": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "title": { "type": "string" },
                    "artist": { "type": "string" },
                    "authors": { "type": "array", "items": { "type": "string" } },
                    "level": { "type": "string" },
                    "cover": { "$ref": "#/$defs/id" }
                }
            },
            "stage": { "type": "object" },
            "music": { "$ref": "#/$defs/id" },
            "assets": { "type": "object" },
            "timing": { "type": "object" },
            "vars": { "type": "object" },
            "scrolls": { "type": "object" },
            "shapes": { "type": "object" },
            "nodes": { "type": "array", "minItems": 1 },
            "animators": { "type": "array" },
            "events": { "type": "array" },
            "rules": { "type": "object" }
        },
        "$defs": {
            "id": { "type": "string", "pattern": "^[A-Za-z_][A-Za-z0-9_]*$" },
            "ease": {
                "oneOf": [
                    { "enum": easings },
                    {
                        "type": "array",
                        "prefixItems": [
                            { "type": "number", "minimum": 0, "maximum": 1 },
                            { "type": "number" },
                            { "type": "number", "minimum": 0, "maximum": 1 },
                            { "type": "number" }
                        ],
                        "minItems": 4,
                        "maxItems": 4
                    }
                ]
            }
        }
    });

    serde_json::to_string_pretty(&schema).map_err(|e| e.to_string())
}
