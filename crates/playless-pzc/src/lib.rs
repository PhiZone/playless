//! Mode-agnostic PhiZone Chart (`pzc/1`) AST, strict JSON parser/serializer, timeline,
//! expression engine, 2D boolean geometry, bundle loader, and semantic compiler.
//!
//! Game modes (such as `playless-mode-phigros`) implement [`PzcModeSchema`] to register
//! their `<mode_id>/<major>` spec versions, opt-in capabilities (`requires`), HUD slots,
//! hit actions, judgement grades, note types, and read-only `mode.*` variables.

pub mod ast;
pub mod bundle;
pub mod channel;
pub mod compiler;
pub mod expr;
pub mod geometry;
pub mod json_strict;
pub mod mode_schema;
pub mod patch;
pub mod query;
#[cfg(feature = "schema")]
pub mod schema;
pub mod serialize;
pub mod timing;
pub mod validate;

pub use ast::{
    AssetKind, AssetSpec, Axis, Diagnostic, DiagnosticSeverity, DiagnosticStage, EdgeKind,
    EffectFallback, EffectSpec, FillRule, GateRelease, HitPhasesSpec, HitSampleAt, HookOnce,
    HookTrigger, LayerOp, LinearColor, MaskSpec, MaskStage, MediaFit, MetaSpec, NodeKindSpec,
    NodeKindTag, NodeSpec, PAsset, PNullableAsset, PathOrient, PathOverflow, PZC_FORMAT_VERSION,
    PzcProject, ScrollUnit, ShaderDefault, ShaderInputSpec, ShapeKindSpec, ShapeSpec, StateValue,
    StrokeSpec, TextAlignSpec, TextDirection, TextOrientation, TextOverflow, TextWrap, ValueType,
    WritingMode, parse_project_str, parse_project_str_with_schema,
    parse_project_value, parse_project_value_with_schema,
};
pub use bundle::{
    BundleLimits, DetectedFormat, PzcBundle,
    analyze_chart_capabilities_and_budgets, compute_bundle_hash, detect_json_text,
};
pub use channel::{
    CompiledColor, CompiledNumber, CompiledScroll, CompiledSource, CompiledVec2, TrackSampleCtx,
    clipped_ease_max_deviation, eval_clipped_ease, eval_cubic_bezier, eval_raw_ease,
    raw_ease_max_deviation,
};
pub use compiler::{
    CompiledAnimator, CompiledEffect, CompiledGate, CompiledHook, CompiledHookCommand,
    CompiledMask, CompiledNode, CompiledNodeKind, CompiledNoteInfo, CompiledPathLayout,
    CompiledPlayback, CompiledProject, CompiledStaticEvent, CompiledStroke, CompiledTextRun,
    CompiledTextStyle, CompiledTransform, CompiledTypedProperty, CompiledWhen, EvaluatedNodePose,
    EvaluatedTransform, RuleEvalSnapshot, SceneEvalScratch, SignalSnapshot, VarLookup,
};
pub use expr::{
    EXPR_BUILTIN_FUNCTIONS, EXPR_BUILTIN_NAMESPACES, ExprAst, ExprBuiltinFnDoc, ExprDeps, ExprEnv,
    ExprNamespaceDoc, ExprValue, JudgeGrade, NODE_EXPR_PROPERTIES, NodeExprPropDoc, ResolvedPath,
    eval_expr, parse_expr,
};
pub use geometry::{
    DEFAULT_MAX_ASPECT, DEFAULT_MIN_ASPECT, EvalPath, EvalPathSeg, EvalRegion, EvalShape,
    EvalShapeKind, Mat2D, StageLayout,
};
pub use json_strict::{SAFE_INT_MAX, SAFE_INT_MIN, parse_strict_json};
pub use mode_schema::{
    ModeCapabilityDescriptor, ModeCapabilityDoc, ModeFieldDescriptor, ModeFieldDoc,
    ModeNoteTypeDescriptor, ModeNoteTypeDoc, ModeSchemaDescriptor, ModeSpatialDomain, ModeSpecId,
    ModeVarDescriptor, ModeVarDoc, PermissiveModeSchema, PzcModeSchema, is_valid_capability_id,
    is_valid_mode_id,
};
pub use patch::{PatchReport, PzcPatch};
pub use query::{
    ChannelLayerSamples, ChannelSampleRequest, ChannelSampleValue, ChannelSamples, ChannelTarget,
    SampleDomain, SceneNodeSnapshot, SceneSnapshot, SceneStageSnapshot, SceneTransformSnapshot,
};
pub use timing::{
    BeatResolution, PhizoneTimeline, TimePhase, TimeResolution, TimeSpec, TimingError,
    round_ties_even_ns,
};
pub use validate::{validate_project, validate_project_str};

pub fn compile_project_str(src: &str) -> Result<CompiledProject, Diagnostic> {
    let project = parse_project_str(src)?;
    CompiledProject::compile(project)
}

pub fn compile_project_str_with_schema(
    src: &str,
    schema: &dyn PzcModeSchema,
) -> Result<CompiledProject, Diagnostic> {
    let project = parse_project_str_with_schema(src, schema)?;
    CompiledProject::compile_with_schema(project, schema)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_example(name: &str) -> CompiledProject {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join(name);
        let text = std::fs::read_to_string(&p).expect("read fixture json");
        compile_project_str(&text).unwrap_or_else(|e| panic!("failed to compile {name}: {e}"))
    }

    #[test]
    fn mode_spec_id_parsing_strictness() {
        assert_eq!(
            ModeSpecId::parse("phigros/1").unwrap(),
            ModeSpecId::new("phigros", 1)
        );
        assert_eq!(
            ModeSpecId::parse("mania_4k/2").unwrap(),
            ModeSpecId::new("mania_4k", 2)
        );
        assert!(ModeSpecId::parse("phigros").is_err());
        assert!(ModeSpecId::parse("phigros/0").is_err());
        assert!(ModeSpecId::parse("phigros/01").is_err());
        assert!(ModeSpecId::parse("phigros/1.0.0").is_err());
        assert!(ModeSpecId::parse("Phigros/1").is_err());
    }

    #[test]
    fn compiles_all_five_spec_examples() {
        for name in [
            "basic.json",
            "drag.json",
            "events.json",
            "motion.json",
            "shared.json",
        ] {
            let compiled = load_example(name);
            assert_eq!(compiled.project.format, PZC_FORMAT_VERSION);
            assert_eq!(compiled.project.mode, ModeSpecId::new("phigros", 1));
        }
    }

    #[test]
    fn basic_example_timing_checkpoints() {
        let c = load_example("basic.json");
        let a = c.nodes[c.node_index["a"]].note.as_ref().unwrap();
        let b = c.nodes[c.node_index["b"]].note.as_ref().unwrap();
        // 150 BPM: beat 4 = 1.6s, beat 6 = 2.4s.
        assert_eq!(a.at_ns, 1_600_000_000);
        assert_eq!(b.at_ns, 1_600_000_000);
        assert_eq!(b.until_ns, Some(2_400_000_000));
    }

    #[test]
    fn motion_example_beat2_position_and_beat4_aspect_margins() {
        let c = load_example("motion.json");
        let snap = RuleEvalSnapshot::initial_for(&c.project);

        // Beat 2 @ 120 BPM = 1.0s => rail position must be [40, 130].
        let (stage2, _vars2, poses2) = c
            .eval_scene_at(1_000_000_000, [1920.0, 1080.0], &snap)
            .unwrap();
        let rail = &poses2[c.node_index["rail"]];
        assert!(
            (rail.transform.position[0] - 40.0).abs() < 1e-6,
            "x={}",
            rail.transform.position[0]
        );
        assert!(
            (rail.transform.position[1] - 130.0).abs() < 1e-6,
            "y={}",
            rail.transform.position[1]
        );
        assert!((stage2.rect_px[0] - 0.0).abs() < 1e-6);

        // Beat 4 @ 120 BPM = 2.0s => on 1920x1080, canvas is 1440x1080 with 240px margins on left/right!
        let stage4 = c
            .eval_stage_layout(2_000_000_000, [1920.0, 1080.0], &snap)
            .unwrap();
        assert!(
            (stage4.rect_px[0] - 240.0).abs() < 1e-6,
            "margin={}",
            stage4.rect_px[0]
        );
        assert!((stage4.rect_px[2] - 1440.0).abs() < 1e-6);
        assert!((stage4.rect_px[3] - 1080.0).abs() < 1e-6);

        // Beat 4.5 (2.25s): left limit of X before clamping is 150 -> clamped to 140; right value is 0.
        let (_, _, poses45) = c
            .eval_scene_at(2_250_000_000, [1920.0, 1080.0], &snap)
            .unwrap();
        assert!((poses45[c.node_index["rail"]].transform.position[0] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn shared_example_scroll_hole_and_member_animator_checkpoints() {
        let c = load_example("shared.json");
        let snap = RuleEvalSnapshot::initial_for(&c.project);

        // Beat 5 (2.5s): note `a` deltaBeat = 1, self rotation = 45 deg, remaining scroll distance = 337.5 du.
        let (_, _, poses5) = c
            .eval_scene_at(2_500_000_000, [1920.0, 1080.0], &snap)
            .unwrap();
        let a5 = &poses5[c.node_index["a"]];
        assert!((a5.note_delta_beat - 1.0).abs() < 1e-9);
        assert!((a5.transform.rotation - 45.0).abs() < 1e-9);
        assert!(
            (a5.note_distance - 337.5).abs() < 1e-6,
            "dist={}",
            a5.note_distance
        );

        let (_, vars6, poses6) = c
            .eval_scene_at(3_000_000_000, [1920.0, 1080.0], &snap)
            .unwrap();
        let pivot6 = &poses6[c.node_index["pivot"]];
        assert!((pivot6.world_pivot[0] - 0.0).abs() < 1e-9);
        assert!((pivot6.world_pivot[1] - 120.0).abs() < 1e-9);
        assert!((pivot6.world_rotation - 0.0).abs() < 1e-9);

        let frame = vars6["frame"].as_region().unwrap();
        assert!(!frame.contains([0.0, 120.0]));
        assert!(!frame.contains([80.0, 120.0]));
        assert!(frame.contains([81.0, 120.0]));
        assert!(!frame.contains([281.0, 120.0]));

        let a6 = &poses6[c.node_index["a"]];
        let a6_landing_pt = a6.landing.transform_point([0.0, 0.0]);
        let a6_visual_pt = a6.world.transform_point([0.0, 0.0]);
        assert!((a6_landing_pt[0] - (-360.0)).abs() < 1e-6);
        assert!((a6_visual_pt[0] - (-450.0)).abs() < 1e-6);
    }

    #[test]
    fn custom_mode_schema_validates_multi_mode_charts_without_phigros_coupling() {
        struct MockManiaSchema;
        impl PzcModeSchema for MockManiaSchema {
            fn mode_id(&self) -> &'static str {
                "mania"
            }
            fn supported_majors(&self) -> &'static [u32] {
                &[1]
            }
            fn supported_capabilities(&self) -> &'static [ModeCapabilityDoc] {
                &[ModeCapabilityDoc {
                    id: "mania.sv",
                    description: "Scroll velocity changes",
                }]
            }
            fn hud_slots(&self) -> &'static [&'static str] {
                &["score", "combo", "judgement"]
            }
            fn hit_actions(&self) -> &'static [&'static str] {
                &["press", "release"]
            }
            fn judge_grades(&self) -> &'static [&'static str] {
                &["Marvelous", "Perfect", "Great", "Good", "Bad", "Miss"]
            }
            fn note_types(&self) -> &'static [ModeNoteTypeDoc] {
                &[
                    ModeNoteTypeDoc {
                        id: "tap",
                        requires_until: false,
                        description: "Tap note",
                    },
                    ModeNoteTypeDoc {
                        id: "ln",
                        requires_until: true,
                        description: "Long note",
                    },
                ]
            }
            fn mode_readonly_vars(&self) -> &'static [ModeVarDoc] {
                &[]
            }
            fn validate_mode_config(
                &self,
                config: &serde_json::Value,
                pointer: &str,
            ) -> Result<(), Diagnostic> {
                let keys = config
                    .get("keyCount")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                if keys < 1 || keys > 18 {
                    return Err(Diagnostic::error(
                        DiagnosticStage::Structure,
                        format!("{pointer}/keyCount"),
                        "keyCount must be in 1..=18",
                    ));
                }
                Ok(())
            }
            fn validate_note_extra(
                &self,
                extra: &std::collections::BTreeMap<String, serde_json::Value>,
                pointer: &str,
            ) -> Result<(), Diagnostic> {
                for (k, v) in extra {
                    if k != "lane" || v.as_u64().is_none() {
                        return Err(Diagnostic::error(
                            DiagnosticStage::Structure,
                            format!("{pointer}/{k}"),
                            "invalid mania note extra field",
                        ));
                    }
                }
                Ok(())
            }
        }

        let mania_json = r#"{
            "format": "pzc/1",
            "mode": "mania/1",
            "requires": ["mania.sv"],
            "modeConfig": { "keyCount": 4 },
            "music": "bgm",
            "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
            "timing": { "tempo": 160 },
            "nodes": [
                { "id": "n1", "kind": "note", "type": "tap", "at": { "beat": 1 }, "lane": 0 },
                { "id": "n2", "kind": "note", "type": "ln", "at": { "beat": 2 }, "until": { "beat": 4 }, "lane": 3 }
            ],
            "rules": {
                "state": { "m": 0 },
                "hooks": [
                    { "id": "h1", "on": "judged", "when": { "expr": "event.grade == Marvelous" }, "do": [{ "op": "add", "target": "m", "value": 1 }] }
                ]
            }
        }"#;
        let compiled = compile_project_str_with_schema(mania_json, &MockManiaSchema).unwrap();
        assert_eq!(compiled.project.mode, ModeSpecId::new("mania", 1));
        assert_eq!(compiled.project.requires, vec!["mania.sv"]);
        let roundtrip = compiled.project.to_json_pretty().unwrap();
        let reparsed = parse_project_str_with_schema(&roundtrip, &MockManiaSchema).unwrap();
        assert_eq!(reparsed, compiled.project);

        // Unknown capability rejected
        let bad_cap = mania_json.replace("mania.sv", "mania.unknown");
        assert!(compile_project_str_with_schema(&bad_cap, &MockManiaSchema).is_err());

        // Unsupported mode major rejected
        let bad_major = mania_json.replace("mania/1", "mania/2");
        assert!(compile_project_str_with_schema(&bad_major, &MockManiaSchema).is_err());
    }

    #[test]
    fn rejects_invalid_constructs_precisely() {
        // Unknown format version
        let bad_ver = r#"{"format":"pzc/9","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.wav"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}"#;
        assert!(compile_project_str(bad_ver).is_err());

        // Bare mode without /<major>
        let bare_mode = r#"{"format":"pzc/1","mode":"phigros","music":"s","assets":{"s":{"kind":"audio","path":"a.wav"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}"#;
        assert!(compile_project_str(bare_mode).is_err());

        // Duplicate JSON keys
        let dup_key = r#"{"format":"pzc/1","format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.wav"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}"#;
        assert!(compile_project_str(dup_key).is_err());

        // Signal feeding into hit region must be rejected!
        let sig_in_rule = r#"{
            "format":"pzc/1","mode":"phigros/1","music":"s",
            "assets":{"s":{"kind":"audio","path":"a.wav"}},
            "timing":{"tempo":120},
            "events":[{"id":"e","at":{"beat":1},"name":"flash"}],
            "shapes":{"r":{"kind":"rect","size":[100,100]}},
            "nodes":[{"id":"n","kind":"note","type":"tap","at":{"beat":2}}],
            "rules":{"gates":[{"id":"g","region":{"shape":"r"},"start":{"beat":0},"end":{"beat":4},"enabled":{"expr":"signal.flash.seen"},"deny":["press"]}]}
        }"#;
        assert!(compile_project_str(sig_in_rule).is_err());

        // Parent cycle rejected!
        let parent_cycle = r#"{
            "format":"pzc/1","mode":"phigros/1","music":"s",
            "assets":{"s":{"kind":"audio","path":"a.wav"}},
            "timing":{"tempo":120},
            "nodes":[
                {"id":"a","kind":"group","parent":"b"},
                {"id":"b","kind":"group","parent":"a"}
            ]
        }"#;
        assert!(compile_project_str(parent_cycle).is_err());
    }

    #[test]
    fn incremental_patch_fast_path_rollback_and_full_rebuild() {
        let mut compiled = load_example("basic.json");
        let original_a_ns = compiled.nodes[compiled.node_index["a"]]
            .note
            .as_ref()
            .unwrap()
            .at_ns;

        let a_parent = compiled.project.nodes[compiled.node_index["a"]]
            .parent
            .clone()
            .expect("fixture note `a` has parent");

        // Fast-path: move note `a` from beat 4 (1.6s) to beat 5 (2.0s @ 150 BPM).
        let patch = PzcPatch::UpsertNode {
            node: serde_json::json!({
                "id": "a",
                "kind": "note",
                "parent": a_parent,
                "type": "tap",
                "at": { "beat": 5 },
                "transform": { "position": [120, 0] }
            }),
        };
        let rep = compiled
            .apply_patch(&patch, &PermissiveModeSchema)
            .expect("fast patch succeeds");
        assert!(!rep.full_rebuild, "expected fast-path in-place update");
        assert_eq!(rep.touched_nodes, vec!["a"]);
        assert_eq!(
            compiled.nodes[compiled.node_index["a"]]
                .note
                .as_ref()
                .unwrap()
                .at_ns,
            2_000_000_000
        );
        assert_ne!(original_a_ns, 2_000_000_000);

        // Invalid patch rolls back atomically without mutating state.
        let bad = PzcPatch::UpsertNode {
            node: serde_json::json!({
                "id": "a",
                "kind": "note",
                "parent": "nonexistent_parent",
                "type": "tap",
                "at": { "beat": 6 }
            }),
        };
        assert!(compiled.apply_patch(&bad, &PermissiveModeSchema).is_err());
        assert_eq!(
            compiled.nodes[compiled.node_index["a"]]
                .note
                .as_ref()
                .unwrap()
                .at_ns,
            2_000_000_000
        );

        // Topology patch triggers full rebuild cleanly.
        let add_node = PzcPatch::UpsertNode {
            node: serde_json::json!({
                "id": "extra_note",
                "kind": "note",
                "parent": a_parent,
                "type": "drag",
                "at": { "beat": [5, 1, 2] }
            }),
        };
        let rep2 = compiled
            .apply_patch(&add_node, &PermissiveModeSchema)
            .expect("insert node");
        assert!(rep2.full_rebuild);
        assert!(compiled.node_index.contains_key("extra_note"));
    }

    #[test]
    fn non_short_circuiting_validator_collects_multiple_diagnostics() {
        let broken = r#"{
            "format": "pzc/1",
            "mode": "phigros/1",
            "music": "missing_bgm",
            "assets": { "ok": { "kind": "audio", "path": "a.ogg" } },
            "timing": { "tempo": 120 },
            "nodes": [
                { "id": "g1", "kind": "group", "parent": "missing_parent" },
                { "id": "n1", "kind": "note", "type": "tap", "at": { "beat": 1 }, "scroll": "missing_scroll" }
            ]
        }"#;
        let diags = validate_project_str(broken, &PermissiveModeSchema);
        assert!(
            diags.len() >= 3,
            "expected at least 3 distinct diagnostics, got {}: {:?}",
            diags.len(),
            diags
        );
        assert!(diags.iter().any(|d| d.pointer == "/music"));
        assert!(diags.iter().any(|d| d.pointer == "/nodes/0/parent"));
        assert!(diags.iter().any(|d| d.pointer == "/nodes/1/scroll"));
    }

    #[test]
    fn query_scene_and_sample_channel_match_evaluated_poses() {
        let c = load_example("motion.json");
        let snap = RuleEvalSnapshot::initial_for(&c.project);
        let scene = c.query_scene(1_000_000_000, [1920.0, 1080.0], &snap).unwrap();
        let rail = scene.nodes.iter().find(|n| n.id == "rail").unwrap();
        assert!((rail.transform.position[0] - 40.0).abs() < 1e-6);
        assert!((rail.transform.position[1] - 130.0).abs() < 1e-6);

        let samples = c
            .sample_channel(
                &ChannelSampleRequest {
                    target: ChannelTarget::NodeProperty {
                        node_id: "rail".into(),
                        property: "transform.position".into(),
                    },
                    domain: SampleDomain::Beat,
                    start: 0.0,
                    end: 2.0,
                    samples: 5,
                    include_layers: true,
                    viewport_px: [1920.0, 1080.0],
                },
                &snap,
            )
            .unwrap();
        assert_eq!(samples.coords.len(), 5);
        assert_eq!(samples.values.len(), 5);
        assert!(samples.base.is_some());
        match samples.values[4] {
            ChannelSampleValue::Vec2([x, y]) => {
                assert!((x - 40.0).abs() < 1e-6, "x={x}");
                assert!((y - 130.0).abs() < 1e-6, "y={y}");
            }
            ref other => panic!("expected Vec2, got {other:?}"),
        }
    }
}
