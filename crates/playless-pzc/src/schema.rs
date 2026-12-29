//! Authoritative JSON Schema (Draft 2020-12) generator for `pzc/1` charts and mode extensions.
//!
//! Because [`crate::ast`] uses a hand-written strict parser (catching duplicate JSON keys and
//! supporting compact polymorphic wire forms such as `P<T>`, rational `[whole, num, den]` beats,
//! `#RRGGBBAA` sRGB colors, and flattened `NodeKindSpec`), this module builds wire-accurate
//! Draft 2020-12 [`schemars::Schema`] documents directly from the same canonical constants
//! ([`PZC_FORMAT_VERSION`], [`Ease::ALL_NAMED`], [`SAFE_INT_MIN`], [`SAFE_INT_MAX`]) and
//! [`PzcModeSchema`] registrations.
//!
//! Bidirectional `jsonschema` tests validate every fixture, round-trip serialized project, and
//! negative structural case against both the strict parser and the generated schemas.

use schemars::Schema;
use serde_json::{Map, Value, json};

use crate::ast::{Ease, PZC_FORMAT_VERSION};
use crate::json_strict::{SAFE_INT_MAX, SAFE_INT_MIN};
use crate::mode_schema::PzcModeSchema;

const DRAFT_2020_12: &str = "https://json-schema.org/draft/2020-12/schema";

/// Pure ECMA-262 regex (zero lookarounds) matching [`crate::ast::is_valid_asset_path`]:
/// relative `/`-separated segments, no `.` or `..`, no leading/trailing/double `/`,
/// no `\`, `:`, or ASCII control characters (`0x00..=0x1F`, `0x7F`).
const ASSET_PATH_PATTERN: &str = r"^(?:[^/\\:\u0000-\u001f\u007f.][^/\\:\u0000-\u001f\u007f]*|\.[^/\\:\u0000-\u001f\u007f.][^/\\:\u0000-\u001f\u007f]*|\.\.[^/\\:\u0000-\u001f\u007f]+)(?:/(?:[^/\\:\u0000-\u001f\u007f.][^/\\:\u0000-\u001f\u007f]*|\.[^/\\:\u0000-\u001f\u007f.][^/\\:\u0000-\u001f\u007f]*|\.\.[^/\\:\u0000-\u001f\u007f]+))*$";

const ID_PATTERN: &str = "^[A-Za-z_][A-Za-z0-9_]*$";
const MODE_SPEC_PATTERN: &str = "^[a-z][a-z0-9_-]*/[1-9][0-9]*$";
const CAPABILITY_PATTERN: &str = "^[A-Za-z][A-Za-z0-9_-]*(\\.[A-Za-z][A-Za-z0-9_-]*)*$";
const COLOR_HEX_PATTERN: &str = "^#[0-9A-Fa-f]{8}$";

/// Base keys shared by every node kind (except `group` which forbids `effects`).
const NODE_BASE_KEYS: &[&str] = &[
    "id",
    "kind",
    "parent",
    "tags",
    "transform",
    "zIndex",
    "visible",
    "opacity",
    "tint",
    "masks",
    "effects",
    "start",
    "end",
];

/// Standard keys on `kind: "note"` nodes before any mode-specific extensions.
const NOTE_STANDARD_KEYS: &[&str] = &[
    "type",
    "at",
    "until",
    "scroll",
    "multiplier",
    "offset",
    "skin",
    "playable",
    "hit",
    "feedback",
];

fn r(name: &str) -> Value {
    json!({ "$ref": format!("#/$defs/{name}") })
}

fn id_map_of(value_schema: Value) -> Value {
    json!({
        "type": "object",
        "propertyNames": r("Id"),
        "additionalProperties": value_schema
    })
}

fn track_schema(value_schema: Value, continuous: bool, stage_only: bool) -> Value {
    let beat_overs: Value = if stage_only {
        json!({ "const": "beat" })
    } else {
        json!({ "enum": ["beat", "deltaBeat"] })
    };
    let num_overs: Value = if stage_only {
        json!({ "const": "second" })
    } else {
        json!({ "enum": ["second", "distance", "index", "progress"] })
    };

    let make_keyframe = |at_schema: Value| -> Value {
        if continuous {
            json!({
                "type": "object",
                "required": ["at", "value"],
                "additionalProperties": false,
                "properties": {
                    "at": at_schema,
                    "value": value_schema,
                    "incoming": value_schema,
                    "ease": r("Ease"),
                    "easeRange": r("EaseRange")
                },
                "if": {
                    "required": ["ease"],
                    "properties": { "ease": { "const": "step" } }
                },
                "then": {
                    "not": { "required": ["easeRange"] }
                }
            })
        } else {
            json!({
                "type": "object",
                "required": ["at", "value"],
                "additionalProperties": false,
                "properties": {
                    "at": at_schema,
                    "value": value_schema
                }
            })
        }
    };

    let beat_branch = json!({
        "type": "object",
        "required": ["over", "keys"],
        "additionalProperties": false,
        "properties": {
            "over": beat_overs,
            "keys": {
                "type": "array",
                "minItems": 1,
                "items": make_keyframe(r("Beat"))
            }
        }
    });

    let num_branch = json!({
        "type": "object",
        "required": ["over", "keys"],
        "additionalProperties": false,
        "properties": {
            "over": num_overs,
            "keys": {
                "type": "array",
                "minItems": 1,
                "items": make_keyframe(json!({ "type": "number" }))
            }
        }
    });

    json!({ "oneOf": [beat_branch, num_branch] })
}

fn source_schema(lit_schema: Value, track_ref: &str) -> Value {
    json!({
        "oneOf": [
            lit_schema,
            r("ExprObj"),
            r(track_ref)
        ]
    })
}

fn node_base_props(allow_effects: bool) -> Map<String, Value> {
    let mut props = Map::new();
    props.insert("id".into(), r("NodeId"));
    props.insert("parent".into(), r("NodeId"));
    props.insert(
        "tags".into(),
        json!({ "type": "array", "items": r("Id") }),
    );
    props.insert("transform".into(), r("Transform"));
    props.insert("zIndex".into(), r("PNumber"));
    props.insert("visible".into(), r("PBool"));
    props.insert("opacity".into(), r("PNumber"));
    props.insert("tint".into(), r("PColor"));
    props.insert(
        "masks".into(),
        json!({ "type": "array", "items": r("Mask") }),
    );
    if allow_effects {
        props.insert(
            "effects".into(),
            json!({ "type": "array", "items": r("Effect") }),
        );
    }
    props.insert("start".into(), r("TimeSpec"));
    props.insert("end".into(), r("TimeSpec"));
    props
}

/// Generates the full, mode-agnostic `pzc/1` JSON Schema (Draft 2020-12).
///
/// Pass any known [`PzcModeSchema`] registrations to populate `mode.examples` metadata while
/// keeping the schema itself completely mode-agnostic.
pub fn pzc_v1_schema(known_modes: &[&dyn PzcModeSchema]) -> Schema {
    let mode_examples: Vec<String> = known_modes
        .iter()
        .flat_map(|s| {
            s.supported_majors()
                .iter()
                .map(move |m| format!("{}/{m}", s.mode_id()))
        })
        .collect();
    let named_easings: Vec<&str> = Ease::ALL_NAMED
        .iter()
        .filter_map(|e| e.as_name())
        .collect();

    let mut defs = Map::new();

    // ------------------------------------------------------------------
    // 1. Primitive & Timing Types
    // ------------------------------------------------------------------
    defs.insert(
        "Id".into(),
        json!({
            "type": "string",
            "pattern": ID_PATTERN,
            "description": "PZC identifier matching `[A-Za-z_][A-Za-z0-9_]*`."
        }),
    );
    defs.insert(
        "NodeId".into(),
        json!({
            "allOf": [
                r("Id"),
                { "not": { "enum": ["self", "stage", "hit"] } }
            ],
            "description": "Node identifier (cannot be reserved names `self`, `stage`, or `hit`)."
        }),
    );
    defs.insert(
        "AssetPath".into(),
        json!({
            "type": "string",
            "minLength": 1,
            "pattern": ASSET_PATH_PATTERN,
            "description": "Package-root relative UTF-8 `/` path without traversal segments."
        }),
    );
    defs.insert(
        "SafeInt".into(),
        json!({
            "type": "integer",
            "minimum": SAFE_INT_MIN,
            "maximum": SAFE_INT_MAX
        }),
    );
    defs.insert(
        "PosInt".into(),
        json!({
            "type": "integer",
            "minimum": 1,
            "maximum": SAFE_INT_MAX
        }),
    );
    defs.insert(
        "U32PosInt".into(),
        json!({
            "type": "integer",
            "minimum": 1,
            "maximum": u32::MAX
        }),
    );
    defs.insert(
        "Beat".into(),
        json!({
            "description": "Exact rational beat: whole integer or floor-split `[whole, numerator, denominator]` with `0 <= numerator < denominator`.",
            "oneOf": [
                r("SafeInt"),
                {
                    "type": "array",
                    "prefixItems": [
                        r("SafeInt"),
                        { "type": "integer", "minimum": 0, "maximum": SAFE_INT_MAX },
                        r("PosInt")
                    ],
                    "items": false,
                    "minItems": 3,
                    "maxItems": 3
                }
            ]
        }),
    );
    defs.insert(
        "TimeSpec".into(),
        json!({
            "description": "Point in musical or audio time (`beat`, `audioNs`, or `sampleFrame`).",
            "oneOf": [
                {
                    "type": "object",
                    "required": ["beat"],
                    "additionalProperties": false,
                    "properties": { "beat": r("Beat") }
                },
                {
                    "type": "object",
                    "required": ["audioNs"],
                    "additionalProperties": false,
                    "properties": { "audioNs": r("SafeInt") }
                },
                {
                    "type": "object",
                    "required": ["sampleFrame"],
                    "additionalProperties": false,
                    "properties": { "sampleFrame": r("SafeInt") }
                }
            ]
        }),
    );
    defs.insert(
        "ColorHex".into(),
        json!({
            "type": "string",
            "pattern": COLOR_HEX_PATTERN,
            "description": "sRGB hex color string `#RRGGBBAA`."
        }),
    );
    defs.insert(
        "Vec2Lit".into(),
        json!({
            "type": "array",
            "prefixItems": [{ "type": "number" }, { "type": "number" }],
            "items": false,
            "minItems": 2,
            "maxItems": 2
        }),
    );
    defs.insert(
        "Vec3Lit".into(),
        json!({
            "type": "array",
            "prefixItems": [{ "type": "number" }, { "type": "number" }, { "type": "number" }],
            "items": false,
            "minItems": 3,
            "maxItems": 3
        }),
    );
    defs.insert(
        "Vec4Lit".into(),
        json!({
            "type": "array",
            "prefixItems": [
                { "type": "number" },
                { "type": "number" },
                { "type": "number" },
                { "type": "number" }
            ],
            "items": false,
            "minItems": 4,
            "maxItems": 4
        }),
    );
    defs.insert(
        "RatioLit".into(),
        json!({
            "description": "Positive aspect ratio number or integer pair `[width, height]`.",
            "oneOf": [
                { "type": "number", "exclusiveMinimum": 0 },
                {
                    "type": "array",
                    "prefixItems": [r("PosInt"), r("PosInt")],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                }
            ]
        }),
    );
    defs.insert(
        "RegionLit".into(),
        json!({
            "type": "object",
            "required": ["shape"],
            "additionalProperties": false,
            "properties": {
                "shape": r("Id"),
                "space": r("Id")
            }
        }),
    );
    defs.insert(
        "ExprObj".into(),
        json!({
            "type": "object",
            "required": ["expr"],
            "additionalProperties": false,
            "properties": {
                "expr": { "type": "string", "minLength": 1 }
            }
        }),
    );
    defs.insert(
        "Ease".into(),
        json!({
            "description": "Named easing curve preset or cubic Bezier `[x1, y1, x2, y2]` with `x1, x2` in `[0, 1]`.",
            "oneOf": [
                { "enum": named_easings },
                {
                    "type": "array",
                    "prefixItems": [
                        { "type": "number", "minimum": 0, "maximum": 1 },
                        { "type": "number" },
                        { "type": "number", "minimum": 0, "maximum": 1 },
                        { "type": "number" }
                    ],
                    "items": false,
                    "minItems": 4,
                    "maxItems": 4
                }
            ]
        }),
    );
    defs.insert(
        "EaseRange".into(),
        json!({
            "type": "array",
            "description": "Sub-range clipping interval `[l, r]` with `0 <= l < r <= 1`.",
            "prefixItems": [
                { "type": "number", "minimum": 0, "maximum": 1 },
                { "type": "number", "minimum": 0, "maximum": 1 }
            ],
            "items": false,
            "minItems": 2,
            "maxItems": 2
        }),
    );
    defs.insert(
        "LayerOp".into(),
        json!({ "enum": ["add", "multiply", "replace"] }),
    );
    defs.insert("Axis".into(), json!({ "enum": ["x", "y"] }));

    // ------------------------------------------------------------------
    // 2. Channels, Tracks, Sources & Layered Properties (`P<T>`)
    // ------------------------------------------------------------------
    defs.insert(
        "TrackNumber".into(),
        track_schema(json!({ "type": "number" }), true, false),
    );
    defs.insert(
        "TrackVec2".into(),
        track_schema(r("Vec2Lit"), true, false),
    );
    defs.insert(
        "TrackColor".into(),
        track_schema(r("ColorHex"), true, false),
    );
    defs.insert(
        "TrackBool".into(),
        track_schema(json!({ "type": "boolean" }), false, false),
    );
    defs.insert(
        "TrackInt".into(),
        track_schema(r("SafeInt"), false, false),
    );
    defs.insert(
        "TrackText".into(),
        track_schema(json!({ "type": "string" }), false, false),
    );
    defs.insert("TrackAsset".into(), track_schema(r("Id"), false, false));
    defs.insert(
        "NullableId".into(),
        json!({ "oneOf": [r("Id"), { "type": "null" }] }),
    );
    defs.insert(
        "TrackNullableAsset".into(),
        track_schema(r("NullableId"), false, false),
    );
    defs.insert(
        "TrackRegion".into(),
        track_schema(r("RegionLit"), false, false),
    );
    defs.insert(
        "TrackRatio".into(),
        track_schema(r("RatioLit"), true, true),
    );
    defs.insert(
        "TrackRatios".into(),
        track_schema(json!({ "type": "array", "items": r("RatioLit") }), false, true),
    );

    defs.insert(
        "SourceNumber".into(),
        source_schema(json!({ "type": "number" }), "TrackNumber"),
    );
    defs.insert(
        "SourceColor".into(),
        source_schema(r("ColorHex"), "TrackColor"),
    );

    defs.insert(
        "NumberLayer".into(),
        json!({
            "type": "object",
            "required": ["id", "op", "value"],
            "additionalProperties": false,
            "properties": {
                "id": r("Id"),
                "op": r("LayerOp"),
                "weight": r("SourceNumber"),
                "value": r("SourceNumber")
            }
        }),
    );
    defs.insert(
        "PNumber".into(),
        json!({
            "oneOf": [
                r("SourceNumber"),
                {
                    "type": "object",
                    "required": ["base", "layers"],
                    "additionalProperties": false,
                    "properties": {
                        "base": r("SourceNumber"),
                        "layers": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("NumberLayer")
                        }
                    }
                }
            ]
        }),
    );

    defs.insert(
        "Vec2Source".into(),
        json!({
            "oneOf": [
                r("Vec2Lit"),
                r("ExprObj"),
                r("TrackVec2"),
                {
                    "type": "object",
                    "required": ["x", "y"],
                    "additionalProperties": false,
                    "properties": {
                        "x": r("PNumber"),
                        "y": r("PNumber")
                    }
                }
            ]
        }),
    );
    defs.insert(
        "Vec2Layer".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["id", "op", "value"],
                    "additionalProperties": false,
                    "properties": {
                        "id": r("Id"),
                        "op": r("LayerOp"),
                        "weight": r("SourceNumber"),
                        "value": r("Vec2Source")
                    }
                },
                {
                    "type": "object",
                    "required": ["id", "axis", "op", "value"],
                    "additionalProperties": false,
                    "properties": {
                        "id": r("Id"),
                        "axis": r("Axis"),
                        "op": r("LayerOp"),
                        "weight": r("SourceNumber"),
                        "value": r("SourceNumber")
                    }
                }
            ]
        }),
    );
    defs.insert(
        "PVec2".into(),
        json!({
            "oneOf": [
                r("Vec2Source"),
                {
                    "type": "object",
                    "required": ["base", "layers"],
                    "additionalProperties": false,
                    "properties": {
                        "base": r("Vec2Source"),
                        "layers": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("Vec2Layer")
                        }
                    }
                }
            ]
        }),
    );

    defs.insert(
        "ColorLayer".into(),
        json!({
            "type": "object",
            "required": ["id", "op", "value"],
            "additionalProperties": false,
            "properties": {
                "id": r("Id"),
                "op": r("LayerOp"),
                "weight": r("SourceNumber"),
                "value": r("SourceColor")
            }
        }),
    );
    defs.insert(
        "PColor".into(),
        json!({
            "oneOf": [
                r("SourceColor"),
                {
                    "type": "object",
                    "required": ["base", "layers"],
                    "additionalProperties": false,
                    "properties": {
                        "base": r("SourceColor"),
                        "layers": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("ColorLayer")
                        }
                    }
                }
            ]
        }),
    );

    defs.insert(
        "PBool".into(),
        source_schema(json!({ "type": "boolean" }), "TrackBool"),
    );
    defs.insert("PInt".into(), source_schema(r("SafeInt"), "TrackInt"));
    defs.insert(
        "PText".into(),
        source_schema(json!({ "type": "string" }), "TrackText"),
    );
    defs.insert("PAsset".into(), source_schema(r("Id"), "TrackAsset"));
    defs.insert(
        "PNullableAsset".into(),
        source_schema(r("NullableId"), "TrackNullableAsset"),
    );
    defs.insert(
        "PRegion".into(),
        source_schema(r("RegionLit"), "TrackRegion"),
    );
    defs.insert(
        "PRatio".into(),
        source_schema(r("RatioLit"), "TrackRatio"),
    );
    defs.insert(
        "PRatios".into(),
        json!({
            "oneOf": [
                { "type": "array", "items": r("PRatio") },
                r("ExprObj"),
                r("TrackRatios")
            ]
        }),
    );

    let typed_entry = |ty: &str, val: Value| -> Value {
        json!({
            "type": "object",
            "required": ["type", "value"],
            "additionalProperties": false,
            "properties": {
                "type": { "const": ty },
                "value": val
            }
        })
    };

    defs.insert(
        "TypedVariable".into(),
        json!({
            "oneOf": [
                typed_entry("number", r("PNumber")),
                typed_entry("vec2", r("PVec2")),
                typed_entry("color", r("PColor")),
                typed_entry("int", r("PInt")),
                typed_entry("bool", r("PBool")),
                typed_entry("text", r("PText")),
                typed_entry("asset", r("PAsset")),
                typed_entry("region", r("PRegion")),
                typed_entry("ratio", r("PRatio")),
                typed_entry("ratios", r("PRatios"))
            ]
        }),
    );

    defs.insert(
        "TypedEffectParam".into(),
        json!({
            "oneOf": [
                typed_entry("number", r("PNumber")),
                typed_entry("vec2", r("PVec2")),
                typed_entry("vec3", json!({
                    "type": "array",
                    "prefixItems": [r("PNumber"), r("PNumber"), r("PNumber")],
                    "items": false,
                    "minItems": 3,
                    "maxItems": 3
                })),
                typed_entry("vec4", json!({
                    "type": "array",
                    "prefixItems": [r("PNumber"), r("PNumber"), r("PNumber"), r("PNumber")],
                    "items": false,
                    "minItems": 4,
                    "maxItems": 4
                })),
                typed_entry("color", r("PColor")),
                typed_entry("int", r("PInt")),
                typed_entry("bool", r("PBool"))
            ]
        }),
    );

    // ------------------------------------------------------------------
    // 3. Meta, Stage, Assets, Timing, Scrolls
    // ------------------------------------------------------------------
    defs.insert(
        "Meta".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "title": { "type": "string" },
                "artist": { "type": "string" },
                "authors": { "type": "array", "items": { "type": "string" } },
                "level": { "type": "string" },
                "cover": r("Id")
            }
        }),
    );

    let design_prop = json!({
        "type": "array",
        "prefixItems": [r("U32PosInt"), r("U32PosInt")],
        "items": false,
        "minItems": 2,
        "maxItems": 2
    });
    defs.insert(
        "Stage".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["design"],
                    "additionalProperties": false,
                    "properties": { "design": design_prop }
                },
                {
                    "type": "object",
                    "required": ["design", "minAspect", "maxAspect"],
                    "additionalProperties": false,
                    "properties": {
                        "design": design_prop,
                        "minAspect": r("PRatio"),
                        "maxAspect": r("PRatio")
                    }
                },
                {
                    "type": "object",
                    "required": ["design", "aspects"],
                    "additionalProperties": false,
                    "properties": {
                        "design": design_prop,
                        "aspects": r("PRatios")
                    }
                }
            ]
        }),
    );

    let shader_input = |ty: &str, max_slot: u32, default_schema: Value| -> Value {
        json!({
            "type": "object",
            "required": ["type", "slot", "default"],
            "additionalProperties": false,
            "properties": {
                "type": { "const": ty },
                "slot": { "type": "integer", "minimum": 0, "maximum": max_slot },
                "default": default_schema
            }
        })
    };
    defs.insert(
        "ShaderInput".into(),
        json!({
            "oneOf": [
                shader_input("number", 63, json!({ "type": "number" })),
                shader_input("vec2", 62, r("Vec2Lit")),
                shader_input("vec3", 61, r("Vec3Lit")),
                shader_input("vec4", 60, r("Vec4Lit")),
                shader_input("color", 60, r("ColorHex")),
                shader_input("int", 63, json!({
                    "type": "integer",
                    "minimum": -16_777_216,
                    "maximum": 16_777_216
                })),
                shader_input("bool", 63, json!({ "type": "boolean" }))
            ]
        }),
    );
    defs.insert(
        "Asset".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["kind", "path"],
                    "additionalProperties": false,
                    "properties": {
                        "kind": { "enum": ["audio", "image", "video", "font"] },
                        "path": r("AssetPath")
                    }
                },
                {
                    "type": "object",
                    "required": ["kind", "path", "inputs"],
                    "additionalProperties": false,
                    "properties": {
                        "kind": { "const": "shader" },
                        "path": r("AssetPath"),
                        "inputs": {
                            "type": "object",
                            "maxProperties": 64,
                            "propertyNames": r("Id"),
                            "additionalProperties": r("ShaderInput")
                        }
                    }
                }
            ]
        }),
    );

    defs.insert(
        "TempoToNext".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["curve", "over"],
                    "additionalProperties": false,
                    "properties": {
                        "curve": { "const": "linear" },
                        "over": { "const": "beat" },
                        "quantity": { "enum": ["bpm", "secondsPerBeat"] },
                        "endBpm": { "type": "number", "exclusiveMinimum": 0 }
                    }
                },
                {
                    "type": "object",
                    "required": ["curve", "over"],
                    "additionalProperties": false,
                    "properties": {
                        "curve": { "const": "linear" },
                        "over": { "const": "second" },
                        "quantity": { "const": "bpm" },
                        "endBpm": { "type": "number", "exclusiveMinimum": 0 }
                    }
                }
            ]
        }),
    );
    defs.insert(
        "TempoPoint".into(),
        json!({
            "type": "object",
            "required": ["beat", "bpm"],
            "additionalProperties": false,
            "properties": {
                "beat": r("Beat"),
                "bpm": { "type": "number", "exclusiveMinimum": 0 },
                "toNext": r("TempoToNext")
            }
        }),
    );
    defs.insert(
        "TimingOrigin".into(),
        json!({
            "type": "object",
            "required": ["beat", "audioNs"],
            "additionalProperties": false,
            "properties": {
                "beat": r("Beat"),
                "audioNs": r("SafeInt")
            }
        }),
    );
    defs.insert(
        "TimingAnchor".into(),
        json!({
            "type": "object",
            "required": ["beat", "sampleFrame"],
            "additionalProperties": false,
            "properties": {
                "beat": r("Beat"),
                "sampleFrame": r("SafeInt")
            }
        }),
    );
    defs.insert(
        "TimingPause".into(),
        json!({
            "type": "object",
            "required": ["beat"],
            "additionalProperties": false,
            "properties": {
                "beat": r("Beat"),
                "delayNs": { "type": "integer", "minimum": 0, "maximum": SAFE_INT_MAX },
                "stopNs": { "type": "integer", "minimum": 0, "maximum": SAFE_INT_MAX }
            },
            "anyOf": [
                {
                    "required": ["delayNs"],
                    "properties": { "delayNs": { "minimum": 1 } }
                },
                {
                    "required": ["stopNs"],
                    "properties": { "stopNs": { "minimum": 1 } }
                }
            ]
        }),
    );
    defs.insert(
        "TimingWarp".into(),
        json!({
            "type": "object",
            "required": ["from", "to"],
            "additionalProperties": false,
            "properties": {
                "from": r("Beat"),
                "to": r("Beat")
            }
        }),
    );
    defs.insert(
        "TimingMeter".into(),
        json!({
            "type": "object",
            "required": ["beat", "signature"],
            "additionalProperties": false,
            "properties": {
                "beat": r("Beat"),
                "signature": {
                    "type": "array",
                    "prefixItems": [r("U32PosInt"), r("U32PosInt")],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                },
                "groups": {
                    "type": "array",
                    "minItems": 1,
                    "items": r("U32PosInt")
                }
            }
        }),
    );
    defs.insert(
        "TimingGrid".into(),
        json!({
            "type": "object",
            "required": ["at", "until", "ratio"],
            "additionalProperties": false,
            "properties": {
                "at": r("Beat"),
                "until": r("Beat"),
                "ratio": {
                    "type": "array",
                    "prefixItems": [r("U32PosInt"), r("U32PosInt")],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                }
            }
        }),
    );
    defs.insert(
        "TimingDisplay".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "bpm": { "type": "string" },
                "referenceBpm": { "type": "number", "exclusiveMinimum": 0 }
            }
        }),
    );
    defs.insert(
        "Timing".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["tempo"],
                    "additionalProperties": false,
                    "properties": {
                        "origin": r("TimingOrigin"),
                        "tempo": {
                            "oneOf": [
                                { "type": "number", "exclusiveMinimum": 0 },
                                {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": r("TempoPoint")
                                }
                            ]
                        },
                        "sourceRate": r("PosInt"),
                        "pauses": { "type": "array", "items": r("TimingPause") },
                        "warps": { "type": "array", "items": r("TimingWarp") },
                        "meter": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("TimingMeter")
                        },
                        "grids": id_map_of(r("TimingGrid")),
                        "display": r("TimingDisplay")
                    }
                },
                {
                    "type": "object",
                    "required": ["sourceRate", "anchors"],
                    "additionalProperties": false,
                    "properties": {
                        "sourceRate": r("PosInt"),
                        "anchors": {
                            "type": "array",
                            "minItems": 2,
                            "items": r("TimingAnchor")
                        },
                        "meter": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("TimingMeter")
                        },
                        "grids": id_map_of(r("TimingGrid")),
                        "display": r("TimingDisplay")
                    }
                }
            ]
        }),
    );

    defs.insert(
        "Scroll".into(),
        json!({
            "type": "object",
            "required": ["unit", "speed"],
            "additionalProperties": false,
            "properties": {
                "unit": { "enum": ["duPerSecond", "duPerBeat"] },
                "speed": r("PNumber")
            }
        }),
    );

    // ------------------------------------------------------------------
    // 4. Transform, Shapes, Masks, Effects, Media & Text
    // ------------------------------------------------------------------
    defs.insert(
        "Transform".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "position": r("PVec2"),
                "rotation": r("PNumber"),
                "scale": r("PVec2"),
                "anchor": r("PVec2"),
                "skewX": r("PNumber")
            }
        }),
    );
    defs.insert("EdgeKind".into(), json!({ "enum": ["closed", "open"] }));
    defs.insert("FillRule".into(), json!({ "enum": ["nonZero", "evenOdd"] }));
    defs.insert(
        "PathSegment".into(),
        json!({
            "type": "object",
            "required": ["to"],
            "additionalProperties": false,
            "properties": {
                "to": r("PVec2"),
                "controls": {
                    "type": "array",
                    "prefixItems": [r("PVec2"), r("PVec2")],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                }
            }
        }),
    );

    let shape_variant = |kind: &str, required: &[&str], extra: Vec<(&str, Value)>| -> Value {
        let mut props = Map::new();
        props.insert("kind".into(), json!({ "const": kind }));
        props.insert("transform".into(), r("Transform"));
        for (k, v) in extra {
            props.insert(k.into(), v);
        }
        let mut req = vec!["kind"];
        req.extend_from_slice(required);
        json!({
            "type": "object",
            "required": req,
            "additionalProperties": false,
            "properties": props
        })
    };

    defs.insert(
        "Shape".into(),
        json!({
            "oneOf": [
                shape_variant("empty", &[], vec![]),
                shape_variant("plane", &[], vec![]),
                shape_variant("strip", &["axis", "halfWidth"], vec![
                    ("axis", r("Axis")),
                    ("halfWidth", r("PNumber")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("halfPlane", &["normal", "offset"], vec![
                    ("normal", r("PVec2")),
                    ("offset", r("PNumber")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("rect", &["size"], vec![
                    ("size", r("PVec2")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("circle", &["radius"], vec![
                    ("radius", r("PNumber")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("polygon", &["points"], vec![
                    ("points", json!({ "type": "array", "minItems": 3, "items": r("PVec2") })),
                    ("fillRule", r("FillRule")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("path", &["start", "segments", "closed"], vec![
                    ("start", r("PVec2")),
                    ("segments", json!({ "type": "array", "minItems": 1, "items": r("PathSegment") })),
                    ("closed", json!({ "type": "boolean" })),
                    ("fillRule", r("FillRule")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("strokePath", &["path", "radius"], vec![
                    ("path", r("Id")),
                    ("radius", r("PNumber")),
                    ("edge", r("EdgeKind"))
                ]),
                shape_variant("use", &["source"], vec![
                    ("source", r("Id"))
                ]),
                shape_variant("union", &["inputs"], vec![
                    ("inputs", json!({ "type": "array", "minItems": 2, "items": r("Id") }))
                ]),
                shape_variant("intersect", &["inputs"], vec![
                    ("inputs", json!({ "type": "array", "minItems": 2, "items": r("Id") }))
                ]),
                shape_variant("subtract", &["inputs"], vec![
                    ("inputs", json!({ "type": "array", "minItems": 2, "items": r("Id") }))
                ]),
                shape_variant("xor", &["inputs"], vec![
                    ("inputs", json!({ "type": "array", "minItems": 2, "items": r("Id") }))
                ])
            ]
        }),
    );

    defs.insert(
        "Mask".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["kind", "region"],
                    "additionalProperties": false,
                    "properties": {
                        "kind": { "const": "clip" },
                        "region": r("PRegion"),
                        "invert": r("PBool")
                    }
                },
                {
                    "type": "object",
                    "required": ["kind", "region"],
                    "additionalProperties": false,
                    "properties": {
                        "kind": { "const": "mask" },
                        "region": r("PRegion"),
                        "invert": r("PBool"),
                        "feather": r("PNumber"),
                        "opacity": r("PNumber")
                    }
                },
                {
                    "type": "object",
                    "required": ["kind", "source"],
                    "additionalProperties": false,
                    "properties": {
                        "kind": { "enum": ["alpha", "luma"] },
                        "source": r("Id"),
                        "invert": r("PBool"),
                        "stage": { "enum": ["beforeEffects", "afterEffects"] }
                    }
                }
            ]
        }),
    );

    defs.insert(
        "Effect".into(),
        json!({
            "type": "object",
            "required": ["shader"],
            "additionalProperties": false,
            "properties": {
                "shader": r("Id"),
                "start": r("TimeSpec"),
                "end": r("TimeSpec"),
                "enabled": r("PBool"),
                "fallback": { "enum": ["error", "bypass"] },
                "params": id_map_of(r("TypedEffectParam"))
            }
        }),
    );

    defs.insert(
        "Stroke".into(),
        json!({
            "type": "object",
            "required": ["color", "width"],
            "additionalProperties": false,
            "properties": {
                "color": r("PColor"),
                "width": r("PNumber")
            }
        }),
    );
    defs.insert(
        "MediaFit".into(),
        json!({ "enum": ["contain", "cover", "stretch"] }),
    );
    defs.insert(
        "Playback".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "speed": r("PNumber"),
                "progress": r("PNumber"),
                "loop": { "type": "boolean" },
                "offsetNs": r("SafeInt")
            }
        }),
    );
    defs.insert(
        "SpriteFrame".into(),
        json!({
            "type": "object",
            "required": ["rect", "durationNs"],
            "additionalProperties": false,
            "properties": {
                "rect": {
                    "type": "array",
                    "prefixItems": [
                        { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                        { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                        r("U32PosInt"),
                        r("U32PosInt")
                    ],
                    "items": false,
                    "minItems": 4,
                    "maxItems": 4
                },
                "durationNs": r("PosInt")
            }
        }),
    );
    defs.insert(
        "Sheet".into(),
        json!({
            "type": "object",
            "required": ["frames"],
            "additionalProperties": false,
            "properties": {
                "frames": {
                    "type": "array",
                    "minItems": 1,
                    "items": r("SpriteFrame")
                }
            }
        }),
    );
    defs.insert(
        "TextStyle".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "font": r("PNullableAsset"),
                "fallback": { "type": "array", "items": r("Id") },
                "size": r("PNumber"),
                "tracking": r("PNumber"),
                "lineHeight": r("PNumber"),
                "language": { "type": "string" },
                "direction": { "enum": ["auto", "ltr", "rtl"] },
                "writingMode": { "enum": ["horizontal", "verticalRL", "verticalLR"] },
                "orientation": { "enum": ["mixed", "upright"] },
                "align": { "enum": ["start", "center", "end", "justify"] },
                "anchor": r("PVec2"),
                "wrap": { "enum": ["word", "grapheme", "none"] },
                "overflow": { "enum": ["clip", "ellipsis", "visible"] },
                "axes": id_map_of(r("PNumber")),
                "features": id_map_of(r("SafeInt")),
                "color": r("PColor"),
                "stroke": r("Stroke")
            }
        }),
    );
    defs.insert(
        "TextRun".into(),
        json!({
            "type": "object",
            "required": ["range", "style"],
            "additionalProperties": false,
            "properties": {
                "range": {
                    "type": "array",
                    "prefixItems": [
                        { "type": "integer", "minimum": 0, "maximum": u32::MAX },
                        { "type": "integer", "minimum": 0, "maximum": u32::MAX }
                    ],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                },
                "style": r("TextStyle")
            }
        }),
    );
    defs.insert(
        "PathLayout".into(),
        json!({
            "type": "object",
            "required": ["shape"],
            "additionalProperties": false,
            "properties": {
                "shape": r("Id"),
                "startOffset": r("PNumber"),
                "endOffset": r("PNumber"),
                "baseline": r("PNumber"),
                "reverse": r("PBool"),
                "orient": { "enum": ["tangent", "upright"] },
                "overflow": { "enum": ["clip", "wrap", "visible"] }
            }
        }),
    );
    defs.insert(
        "HitSpec".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "transform": r("Transform"),
                "at": { "enum": ["inputTime", "hitTime"] },
                "region": r("PRegion"),
                "phases": {
                    "type": "object",
                    "propertyNames": { "type": "string", "minLength": 1 },
                    "additionalProperties": r("PRegion")
                }
            }
        }),
    );
    defs.insert(
        "FeedbackSpec".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "sound": r("PAsset"),
                "gain": r("PNumber"),
                "visual": r("Id"),
                "zIndex": r("PNumber"),
                "tint": r("PColor")
            }
        }),
    );

    // ------------------------------------------------------------------
    // 5. Scene Nodes (all 9 node kinds)
    // ------------------------------------------------------------------
    let node_variant = |kind: &str,
                        allow_effects: bool,
                        required: &[&str],
                        extra: Vec<(&str, Value)>,
                        additional_properties: bool|
     -> Value {
        let mut props = node_base_props(allow_effects);
        props.insert("kind".into(), json!({ "const": kind }));
        for (k, v) in extra {
            props.insert(k.into(), v);
        }
        let mut req = vec!["id", "kind"];
        req.extend_from_slice(required);
        json!({
            "type": "object",
            "required": req,
            "additionalProperties": additional_properties,
            "properties": props
        })
    };

    let mut text_node = node_variant(
        "text",
        true,
        &["content"],
        vec![
            ("content", r("PText")),
            ("style", r("TextStyle")),
            ("box", r("PVec2")),
            ("path", r("PathLayout")),
            ("runs", json!({ "type": "array", "items": r("TextRun") })),
        ],
        false,
    );
    text_node
        .as_object_mut()
        .unwrap()
        .insert("not".into(), json!({ "required": ["box", "path"] }));

    let mut adjustment_node = node_variant(
        "adjustment",
        true,
        &["effects"],
        vec![(
            "range",
            json!({
                "type": "array",
                "prefixItems": [{ "type": "number" }, { "type": "number" }],
                "items": false,
                "minItems": 2,
                "maxItems": 2
            }),
        )],
        false,
    );
    adjustment_node
        .as_object_mut()
        .unwrap()
        .get_mut("properties")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(
            "effects".into(),
            json!({ "type": "array", "minItems": 1, "items": r("Effect") }),
        );

    defs.insert(
        "NodeKindTag".into(),
        json!({
            "enum": [
                "group",
                "shape",
                "image",
                "sprite",
                "video",
                "text",
                "hud",
                "note",
                "adjustment"
            ]
        }),
    );

    defs.insert(
        "Node".into(),
        json!({
            "oneOf": [
                node_variant("group", false, &[], vec![], false),
                node_variant("shape", true, &["geometry"], vec![
                    ("geometry", r("PRegion")),
                    ("fill", r("PColor")),
                    ("stroke", r("Stroke"))
                ], false),
                node_variant("image", true, &["source", "size"], vec![
                    ("source", r("Id")),
                    ("size", r("PVec2")),
                    ("fit", r("MediaFit"))
                ], false),
                node_variant("sprite", true, &["source", "size", "sheet"], vec![
                    ("source", r("Id")),
                    ("size", r("PVec2")),
                    ("fit", r("MediaFit")),
                    ("sheet", r("Sheet")),
                    ("playback", r("Playback"))
                ], false),
                node_variant("video", true, &["source", "size"], vec![
                    ("source", r("Id")),
                    ("size", r("PVec2")),
                    ("fit", r("MediaFit")),
                    ("playback", r("Playback"))
                ], false),
                text_node,
                node_variant("hud", true, &["slot"], vec![
                    ("slot", json!({ "type": "string", "minLength": 1 }))
                ], false),
                // Base schema permits additional mode-defined note fields; mode schemas tighten this.
                node_variant("note", true, &["type", "at"], vec![
                    ("type", json!({ "type": "string", "minLength": 1 })),
                    ("at", r("TimeSpec")),
                    ("until", r("TimeSpec")),
                    ("scroll", r("Id")),
                    ("multiplier", r("PNumber")),
                    ("offset", r("PNumber")),
                    ("skin", r("Id")),
                    ("playable", json!({ "type": "boolean" })),
                    ("hit", r("HitSpec")),
                    ("feedback", r("FeedbackSpec"))
                ], true),
                adjustment_node
            ]
        }),
    );

    // ------------------------------------------------------------------
    // 6. Animators, Static Events & Rules Engine
    // ------------------------------------------------------------------
    defs.insert(
        "AnimatorTarget".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "ids": { "type": "array", "minItems": 1, "items": r("Id") },
                "kind": r("NodeKindTag"),
                "tag": r("Id"),
                "beats": {
                    "type": "array",
                    "prefixItems": [r("Beat"), r("Beat")],
                    "items": false,
                    "minItems": 2,
                    "maxItems": 2
                }
            }
        }),
    );
    defs.insert(
        "AnimatorSelector".into(),
        json!({
            "type": "object",
            "required": ["op", "weight"],
            "additionalProperties": false,
            "properties": {
                "op": { "enum": ["replace", "multiply", "max", "subtract"] },
                "weight": r("PNumber")
            }
        }),
    );
    defs.insert(
        "AnimatorOp".into(),
        json!({
            "type": "object",
            "required": ["channel", "op", "value"],
            "additionalProperties": false,
            "properties": {
                "channel": { "type": "string", "minLength": 1 },
                "op": r("LayerOp"),
                "value": r("TypedVariable")
            }
        }),
    );
    defs.insert(
        "Animator".into(),
        json!({
            "type": "object",
            "required": ["id", "target", "sample", "ops"],
            "additionalProperties": false,
            "properties": {
                "id": r("Id"),
                "target": r("AnimatorTarget"),
                "groupBy": { "enum": ["none", "hitBeat"] },
                "sample": { "enum": ["member", "pathPoint", "cluster"] },
                "selectors": { "type": "array", "items": r("AnimatorSelector") },
                "ops": { "type": "array", "minItems": 1, "items": r("AnimatorOp") }
            }
        }),
    );

    defs.insert(
        "Event".into(),
        json!({
            "type": "object",
            "required": ["id", "at", "name"],
            "additionalProperties": false,
            "properties": {
                "id": r("Id"),
                "at": r("TimeSpec"),
                "name": r("Id")
            }
        }),
    );

    defs.insert(
        "Gate".into(),
        json!({
            "type": "object",
            "required": ["id", "region", "start", "end", "deny"],
            "additionalProperties": false,
            "properties": {
                "id": r("Id"),
                "region": r("PRegion"),
                "start": r("TimeSpec"),
                "end": r("TimeSpec"),
                "enabled": r("PBool"),
                "deny": {
                    "type": "array",
                    "minItems": 1,
                    "uniqueItems": true,
                    "items": { "type": "string", "minLength": 1 }
                },
                "release": { "enum": ["onExit", "onLift", "onAbsent"] }
            }
        }),
    );
    defs.insert(
        "BoolOrExpr".into(),
        json!({
            "oneOf": [
                { "type": "boolean" },
                r("ExprObj")
            ]
        }),
    );
    defs.insert(
        "HookCommandEmit".into(),
        json!({
            "type": "object",
            "required": ["op", "name"],
            "additionalProperties": false,
            "properties": {
                "op": { "const": "emit" },
                "name": r("Id")
            }
        }),
    );
    defs.insert(
        "HookCommand".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["op", "target", "value"],
                    "additionalProperties": false,
                    "properties": {
                        "op": { "const": "set" },
                        "target": r("Id"),
                        "value": {
                            "oneOf": [r("SafeInt"), { "type": "boolean" }, r("ExprObj")]
                        }
                    }
                },
                {
                    "type": "object",
                    "required": ["op", "target", "value"],
                    "additionalProperties": false,
                    "properties": {
                        "op": { "const": "add" },
                        "target": r("Id"),
                        "value": {
                            "oneOf": [r("SafeInt"), r("ExprObj")]
                        }
                    }
                },
                r("HookCommandEmit")
            ]
        }),
    );
    defs.insert(
        "Hook".into(),
        json!({
            "oneOf": [
                {
                    "type": "object",
                    "required": ["id", "on", "do"],
                    "additionalProperties": false,
                    "properties": {
                        "id": r("Id"),
                        "on": { "const": "judged" },
                        "note": r("Id"),
                        "when": r("BoolOrExpr"),
                        "once": { "enum": ["event", "run"] },
                        "priority": r("SafeInt"),
                        "do": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("HookCommand")
                        }
                    }
                },
                {
                    "type": "object",
                    "required": ["id", "on", "threshold", "do"],
                    "additionalProperties": false,
                    "properties": {
                        "id": r("Id"),
                        "on": { "const": "scoreCrossedUp" },
                        "threshold": r("SafeInt"),
                        "when": r("BoolOrExpr"),
                        "once": { "enum": ["event", "run"] },
                        "priority": r("SafeInt"),
                        "do": {
                            "type": "array",
                            "minItems": 1,
                            "items": r("HookCommandEmit")
                        }
                    }
                }
            ]
        }),
    );
    defs.insert(
        "Rules".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "gates": { "type": "array", "items": r("Gate") },
                "state": id_map_of(json!({
                    "oneOf": [r("SafeInt"), { "type": "boolean" }]
                })),
                "hooks": { "type": "array", "items": r("Hook") },
                "score": r("PInt")
            }
        }),
    );

    // ------------------------------------------------------------------
    // Root `pzc/1` Schema Document
    // ------------------------------------------------------------------
    let mut mode_prop = json!({
        "type": "string",
        "pattern": MODE_SPEC_PATTERN,
        "description": "Target game mode specification identifier `<mode_id>/<major>` (e.g. `phigros/1`)."
    });
    if !mode_examples.is_empty() {
        mode_prop
            .as_object_mut()
            .unwrap()
            .insert("examples".into(), json!(mode_examples));
    }

    let root = json!({
        "$schema": DRAFT_2020_12,
        "title": "PhiZone Chart Format (pzc/1)",
        "description": "Authoritative Draft 2020-12 JSON Schema for mode-agnostic PZC/1 charts. Mode-specific note types, HUD slots, hit actions, capabilities, and extensions are tightened by per-mode overlay schemas (e.g. `modes/phigros-v1.schema.json`).",
        "type": "object",
        "required": ["format", "mode", "music", "assets", "timing", "nodes"],
        "additionalProperties": false,
        "properties": {
            "format": { "const": PZC_FORMAT_VERSION },
            "mode": mode_prop,
            "requires": {
                "type": "array",
                "uniqueItems": true,
                "items": {
                    "type": "string",
                    "pattern": CAPABILITY_PATTERN
                }
            },
            "modeConfig": {
                "type": "object",
                "description": "Optional mode-specific root configuration validated by the target mode schema."
            },
            "meta": r("Meta"),
            "stage": r("Stage"),
            "music": r("Id"),
            "assets": id_map_of(r("Asset")),
            "timing": r("Timing"),
            "vars": id_map_of(r("TypedVariable")),
            "scrolls": id_map_of(r("Scroll")),
            "shapes": id_map_of(r("Shape")),
            "nodes": {
                "type": "array",
                "minItems": 1,
                "items": r("Node")
            },
            "animators": {
                "type": "array",
                "items": r("Animator")
            },
            "events": {
                "type": "array",
                "items": r("Event")
            },
            "rules": r("Rules")
        },
        "$defs": defs
    });

    Schema::try_from(root).expect("valid Draft 2020-12 PZC/1 JSON Schema")
}

/// Generates a mode-specific Draft 2020-12 JSON Schema overlay referencing `base_schema_ref`
/// (typically `"../pzc-v1.schema.json"`), tightening `mode`, `requires`, `modeConfig`, HUD slots,
/// note types (including `until` requirements and extra field allow-lists), and hit actions.
pub fn pzc_mode_v1_schema(schema: &dyn PzcModeSchema, base_schema_ref: &str) -> Schema {
    let mode_id = schema.mode_id();
    let mode_specs: Vec<String> = schema
        .supported_majors()
        .iter()
        .map(|m| format!("{mode_id}/{m}"))
        .collect();
    let mode_constraint = if mode_specs.len() == 1 {
        json!({ "const": mode_specs[0] })
    } else {
        json!({ "enum": mode_specs })
    };

    let cap_ids: Vec<&str> = schema
        .supported_capabilities()
        .iter()
        .map(|c| c.id)
        .collect();
    let requires_constraint = if cap_ids.is_empty() {
        json!({ "type": "array", "maxItems": 0 })
    } else {
        json!({
            "type": "array",
            "uniqueItems": true,
            "items": { "enum": cap_ids }
        })
    };

    let hud_slots: Vec<&str> = schema.hud_slots().to_vec();
    let hit_actions: Vec<&str> = schema.hit_actions().to_vec();
    let note_type_ids: Vec<&str> = schema.note_types().iter().map(|n| n.id).collect();

    // Per-note-type `until` presence rules.
    let mut note_all_of: Vec<Value> = Vec::new();
    for nt in schema.note_types() {
        let then_clause = if nt.requires_until {
            json!({ "required": ["until"] })
        } else {
            json!({ "not": { "required": ["until"] } })
        };
        note_all_of.push(json!({
            "if": {
                "required": ["type"],
                "properties": { "type": { "const": nt.id } }
            },
            "then": then_clause
        }));
    }

    // Strict allow-list of properties on `kind: "note"` nodes for this mode.
    let mut allowed_note_props = Map::new();
    for &k in NODE_BASE_KEYS {
        allowed_note_props.insert(k.into(), json!(true));
    }
    for &k in NOTE_STANDARD_KEYS {
        allowed_note_props.insert(k.into(), json!(true));
    }
    allowed_note_props.insert("type".into(), json!({ "enum": note_type_ids }));
    if !hit_actions.is_empty() {
        allowed_note_props.insert(
            "hit".into(),
            json!({
                "type": "object",
                "properties": {
                    "phases": {
                        "type": "object",
                        "propertyNames": { "enum": hit_actions }
                    }
                }
            }),
        );
    }
    for extra in schema.note_extra_fields() {
        allowed_note_props.insert(
            extra.name.into(),
            json!({ "description": extra.description }),
        );
    }

    let mut note_then = json!({
        "properties": allowed_note_props,
        "additionalProperties": false
    });
    if !note_all_of.is_empty() {
        note_then
            .as_object_mut()
            .unwrap()
            .insert("allOf".into(), Value::Array(note_all_of));
    }

    let mut node_item_all_of = vec![json!({
        "if": {
            "required": ["kind"],
            "properties": { "kind": { "const": "note" } }
        },
        "then": note_then
    })];

    if !hud_slots.is_empty() {
        node_item_all_of.push(json!({
            "if": {
                "required": ["kind"],
                "properties": { "kind": { "const": "hud" } }
            },
            "then": {
                "properties": {
                    "slot": { "enum": hud_slots }
                }
            }
        }));
    }

    let mut overlay_props = Map::new();
    overlay_props.insert("mode".into(), mode_constraint);
    overlay_props.insert("requires".into(), requires_constraint);
    overlay_props.insert(
        "nodes".into(),
        json!({
            "type": "array",
            "items": { "allOf": node_item_all_of }
        }),
    );
    if !hit_actions.is_empty() {
        overlay_props.insert(
            "rules".into(),
            json!({
                "type": "object",
                "properties": {
                    "gates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "deny": {
                                    "type": "array",
                                    "items": { "enum": hit_actions }
                                }
                            }
                        }
                    }
                }
            }),
        );
    }

    let mut overlay = json!({
        "properties": overlay_props
    });
    if !schema.accepts_mode_config() {
        overlay
            .as_object_mut()
            .unwrap()
            .insert("not".into(), json!({ "required": ["modeConfig"] }));
    }

    let root = json!({
        "$schema": DRAFT_2020_12,
        "title": format!("PhiZone Chart Format (pzc/1 · mode: {mode_id})"),
        "description": format!(
            "Auto-generated Draft 2020-12 JSON Schema specializing `pzc/1` for `{mode_id}` mode."
        ),
        "allOf": [
            { "$ref": base_schema_ref },
            overlay
        ]
    });

    Schema::try_from(root).expect("valid Draft 2020-12 mode JSON Schema")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::{Value, json};

    use super::*;
    use crate::ast::parse_project_str_with_schema;
    use crate::mode_schema::{ModeCapabilityDoc, ModeNoteTypeDoc, ModeVarDoc, PermissiveModeSchema};

    struct TestPhigrosSchema;
    impl PzcModeSchema for TestPhigrosSchema {
        fn mode_id(&self) -> &'static str {
            "phigros"
        }
        fn supported_majors(&self) -> &'static [u32] {
            &[1]
        }
        fn supported_capabilities(&self) -> &'static [ModeCapabilityDoc] {
            &[
                ModeCapabilityDoc {
                    id: "phigros.customHitRegion",
                    description: "Custom hit regions",
                },
                ModeCapabilityDoc {
                    id: "phigros.customShader",
                    description: "Custom shaders",
                },
            ]
        }
        fn hud_slots(&self) -> &'static [&'static str] {
            &["pause", "combo", "comboNumber", "score", "accuracy", "bar", "name", "level"]
        }
        fn hit_actions(&self) -> &'static [&'static str] {
            &["press", "flick", "drag", "sustain", "release"]
        }
        fn judge_grades(&self) -> &'static [&'static str] {
            &["Perfect", "Good", "Bad", "Miss"]
        }
        fn note_types(&self) -> &'static [ModeNoteTypeDoc] {
            &[
                ModeNoteTypeDoc { id: "tap", requires_until: false, description: "" },
                ModeNoteTypeDoc { id: "hold", requires_until: true, description: "" },
                ModeNoteTypeDoc { id: "drag", requires_until: false, description: "" },
                ModeNoteTypeDoc { id: "flick", requires_until: false, description: "" },
            ]
        }
        fn mode_readonly_vars(&self) -> &'static [ModeVarDoc] {
            &[]
        }
    }

    fn build_validators() -> (jsonschema::Validator, jsonschema::Validator) {
        let base_val = serde_json::to_value(pzc_v1_schema(&[&TestPhigrosSchema])).unwrap();
        let mode_val = serde_json::to_value(pzc_mode_v1_schema(
            &TestPhigrosSchema,
            "../pzc-v1.schema.json",
        ))
        .unwrap();

        jsonschema::meta::validate(&base_val)
            .expect("base pzc-v1 schema must conform to Draft 2020-12 meta-schema");
        jsonschema::meta::validate(&mode_val)
            .expect("mode overlay schema must conform to Draft 2020-12 meta-schema");

        let base_validator =
            jsonschema::draft202012::new(&base_val).expect("compile base pzc-v1 validator");
        let registry = jsonschema::Registry::new()
            .add("https://phizone.test/schema/pzc-v1.schema.json", base_val)
            .expect("register base schema")
            .prepare()
            .expect("prepare schema registry");
        let mode_validator = jsonschema::draft202012::options()
            .with_base_uri("https://phizone.test/schema/modes/phigros-v1.schema.json")
            .with_registry(&registry)
            .build(&mode_val)
            .expect("compile mode overlay validator");

        (base_validator, mode_validator)
    }

    #[test]
    fn all_fixtures_and_roundtrips_pass_base_and_mode_schemas() {
        let (base_v, mode_v) = build_validators();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        for name in [
            "basic.json",
            "drag.json",
            "events.json",
            "motion.json",
            "shared.json",
        ] {
            let src = std::fs::read_to_string(fixtures.join(name)).expect("read fixture");
            let raw_val: Value = serde_json::from_str(&src).expect("parse json");
            if let Err(err) = base_v.validate(&raw_val) {
                panic!("base schema rejected fixture `{name}`: {err}");
            }
            if let Err(err) = mode_v.validate(&raw_val) {
                panic!("mode schema rejected fixture `{name}`: {err}");
            }

            let parsed = parse_project_str_with_schema(&src, &TestPhigrosSchema)
                .unwrap_or_else(|e| panic!("parser failed on `{name}`: {e}"));
            let canonical = parsed.to_json_value();
            if let Err(err) = base_v.validate(&canonical) {
                panic!("base schema rejected canonical round-trip `{name}`: {err}");
            }
            if let Err(err) = mode_v.validate(&canonical) {
                panic!("mode schema rejected canonical round-trip `{name}`: {err}");
            }
        }
    }

    #[test]
    fn comprehensive_ast_features_pass_parser_and_schema() {
        let (base_v, mode_v) = build_validators();
        let chart = json!({
            "format": "pzc/1",
            "mode": "phigros/1",
            "requires": ["phigros.customHitRegion", "phigros.customShader"],
            "meta": {
                "title": "Coverage",
                "artist": "PhiZone",
                "authors": ["A", "B"],
                "level": "IN Lv.15",
                "cover": "cov"
            },
            "stage": {
                "design": [1920, 1080],
                "minAspect": [4, 3],
                "maxAspect": 2.0
            },
            "music": "bgm",
            "assets": {
                "bgm": { "kind": "audio", "path": "assets/bgm.ogg" },
                "cov": { "kind": "image", "path": "assets/cover.png" },
                "sheet_img": { "kind": "image", "path": "assets/sheet.png" },
                "vid": { "kind": "video", "path": "assets/pv.mp4" },
                "fnt": { "kind": "font", "path": "assets/font.ttf" },
                "fx": {
                    "kind": "shader",
                    "path": "assets/fx.wgsl",
                    "inputs": {
                        "amount": { "type": "number", "slot": 0, "default": 0.5 },
                        "tint": { "type": "color", "slot": 4, "default": "#ff0088ff" },
                        "flag": { "type": "bool", "slot": 8, "default": true }
                    }
                }
            },
            "timing": {
                "origin": { "beat": [0, 1, 4], "audioNs": 1000000 },
                "tempo": [
                    { "beat": 0, "bpm": 120, "toNext": { "curve": "linear", "over": "beat", "quantity": "secondsPerBeat", "endBpm": 150 } },
                    { "beat": 4, "bpm": 160 }
                ],
                "pauses": [{ "beat": 2, "delayNs": 50000000, "stopNs": 25000000 }],
                "warps": [{ "from": 6, "to": 8 }],
                "meter": [{ "beat": 0, "signature": [4, 4], "groups": [2, 2] }],
                "grids": { "triplet": { "at": 0, "until": 4, "ratio": [3, 2] } },
                "display": { "bpm": "120-160", "referenceBpm": 140 }
            },
            "vars": {
                "amp": {
                    "type": "number",
                    "value": {
                        "base": {
                            "over": "beat",
                            "keys": [
                                { "at": 0, "value": 0, "ease": [0.25, 0.1, 0.25, 1.0], "easeRange": [0.1, 0.9] },
                                { "at": [2, 1, 2], "value": 1, "incoming": 0.5, "ease": "easeOutCubic" }
                            ]
                        },
                        "layers": [{ "id": "l1", "op": "add", "weight": 0.5, "value": { "expr": "sin(t)" } }]
                    }
                },
                "pos": {
                    "type": "vec2",
                    "value": {
                        "base": { "x": 0, "y": 100 },
                        "layers": [
                            { "id": "lx", "axis": "x", "op": "add", "value": 10 },
                            { "id": "lv", "op": "replace", "weight": 0.2, "value": [1, 2] }
                        ]
                    }
                }
            },
            "scrolls": {
                "s1": { "unit": "duPerSecond", "speed": 600 }
            },
            "shapes": {
                "outer": { "kind": "rect", "size": [400, 200], "edge": "closed" },
                "inner": { "kind": "circle", "radius": 50 },
                "ring": { "kind": "subtract", "inputs": ["outer", "inner"] },
                "curve": {
                    "kind": "path",
                    "start": [-100, 0],
                    "segments": [{ "to": [100, 0], "controls": [[-50, 80], [50, -80]] }],
                    "closed": false
                }
            },
            "nodes": [
                { "id": "root", "kind": "group", "tags": ["main"] },
                {
                    "id": "ring_node",
                    "kind": "shape",
                    "parent": "root",
                    "geometry": { "shape": "ring" },
                    "fill": "#ffffff80",
                    "stroke": { "color": "#ff0000ff", "width": 4 }
                },
                {
                    "id": "sp",
                    "kind": "sprite",
                    "source": "sheet_img",
                    "size": [128, 128],
                    "fit": "cover",
                    "sheet": { "frames": [{ "rect": [0, 0, 64, 64], "durationNs": 16666667 }] },
                    "playback": { "speed": 1, "loop": true, "offsetNs": 0 }
                },
                {
                    "id": "pv",
                    "kind": "video",
                    "source": "vid",
                    "size": [1920, 1080],
                    "masks": [{ "kind": "clip", "region": { "shape": "ring" }, "invert": false }]
                },
                {
                    "id": "title",
                    "kind": "text",
                    "content": "PhiZone",
                    "style": { "font": "fnt", "size": 48, "align": "center", "color": "#ffffffff" },
                    "path": { "shape": "curve", "orient": "tangent", "overflow": "visible" },
                    "runs": [{ "range": [0, 3], "style": { "color": "#00ffccff" } }]
                },
                { "id": "hud_score", "kind": "hud", "slot": "score" },
                {
                    "id": "n_hold",
                    "kind": "note",
                    "type": "hold",
                    "at": { "beat": 1 },
                    "until": { "beat": [3, 1, 2] },
                    "scroll": "s1",
                    "hit": { "at": "hitTime", "phases": { "press": { "shape": "ring" } } },
                    "feedback": { "gain": 0.8 }
                },
                {
                    "id": "adj",
                    "kind": "adjustment",
                    "range": [0, 10],
                    "effects": [{
                        "shader": "fx",
                        "fallback": "bypass",
                        "params": {
                            "amount": { "type": "number", "value": 0.75 },
                            "tint": { "type": "color", "value": "#ffffffff" }
                        }
                    }]
                }
            ],
            "animators": [{
                "id": "a1",
                "target": { "kind": "note", "beats": [0, 8] },
                "groupBy": "hitBeat",
                "sample": "member",
                "selectors": [{ "op": "replace", "weight": 1 }],
                "ops": [{ "channel": "opacity", "op": "multiply", "value": { "type": "number", "value": 0.5 } }]
            }],
            "events": [{ "id": "e1", "at": { "beat": 2 }, "name": "beat_drop" }],
            "rules": {
                "state": { "hits": 0, "armed": true },
                "gates": [{
                    "id": "g1",
                    "region": { "shape": "ring" },
                    "start": { "beat": 0 },
                    "end": { "beat": 4 },
                    "deny": ["press", "drag"],
                    "release": "onLift"
                }],
                "hooks": [
                    {
                        "id": "h1",
                        "on": "judged",
                        "when": { "expr": "event.grade == Perfect" },
                        "once": "event",
                        "priority": 10,
                        "do": [
                            { "op": "add", "target": "hits", "value": 1 },
                            { "op": "set", "target": "armed", "value": false },
                            { "op": "emit", "name": "perfect_hit" }
                        ]
                    },
                    {
                        "id": "h2",
                        "on": "scoreCrossedUp",
                        "threshold": 500000,
                        "once": "run",
                        "do": [{ "op": "emit", "name": "half_score" }]
                    }
                ],
                "score": { "expr": "baseScore + state.hits * 100" }
            }
        });

        let text = serde_json::to_string(&chart).unwrap();
        let parsed = parse_project_str_with_schema(&text, &TestPhigrosSchema)
            .expect("comprehensive chart must parse cleanly");
        if let Err(err) = base_v.validate(&chart) {
            panic!("base schema rejected comprehensive chart: {err}");
        }
        if let Err(err) = mode_v.validate(&chart) {
            panic!("mode schema rejected comprehensive chart: {err}");
        }
        let roundtrip = parsed.to_json_value();
        assert!(base_v.is_valid(&roundtrip));
        assert!(mode_v.is_valid(&roundtrip));

        // Anchors timing mode check
        let anchors_chart = json!({
            "format": "pzc/1",
            "mode": "phigros/1",
            "music": "bgm",
            "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
            "timing": {
                "sourceRate": 48000,
                "anchors": [
                    { "beat": 0, "sampleFrame": 0 },
                    { "beat": 4, "sampleFrame": 96000 }
                ]
            },
            "nodes": [{ "id": "g", "kind": "group" }]
        });
        let anchors_str = serde_json::to_string(&anchors_chart).unwrap();
        parse_project_str_with_schema(&anchors_str, &TestPhigrosSchema)
            .expect("anchors chart must parse");
        assert!(base_v.is_valid(&anchors_chart));
        assert!(mode_v.is_valid(&anchors_chart));

        // TextStyle.anchor and nullable TextStyle.font track check
        let rich_text_chart = json!({
            "format": "pzc/1",
            "mode": "phigros/1",
            "music": "bgm",
            "assets": {
                "bgm": { "kind": "audio", "path": "bgm.ogg" },
                "f_custom": { "kind": "font", "path": "custom.ttf" }
            },
            "timing": { "tempo": 120 },
            "nodes": [
                {
                    "id": "t_dyn",
                    "kind": "text",
                    "content": "line 1\nline 2",
                    "style": {
                        "font": {
                            "over": "beat",
                            "keys": [
                                { "at": 0, "value": null },
                                { "at": 2, "value": "f_custom" },
                                { "at": 4, "value": null }
                            ]
                        },
                        "align": "start",
                        "anchor": [1, 0],
                        "lineHeight": 1.25,
                        "tracking": 1.5,
                        "writingMode": "verticalRL",
                        "orientation": "upright",
                        "axes": { "wght": 700 },
                        "features": { "tnum": 1 },
                        "stroke": { "color": "#000000ff", "width": 2.5 }
                    }
                },
                {
                    "id": "t_default",
                    "kind": "text",
                    "content": "default font",
                    "style": {
                        "font": null,
                        "anchor": {
                            "over": "beat",
                            "keys": [
                                { "at": 0, "value": [0, 0.5], "ease": "linear" },
                                { "at": 4, "value": [1, 1] }
                            ]
                        }
                    }
                }
            ]
        });
        let rich_text_str = serde_json::to_string(&rich_text_chart).unwrap();
        let parsed_rt = parse_project_str_with_schema(&rich_text_str, &TestPhigrosSchema)
            .expect("rich text chart with anchor & nullable font must parse");
        crate::CompiledProject::compile_with_schema(parsed_rt.clone(), &TestPhigrosSchema)
            .expect("rich text chart must compile");
        assert!(base_v.is_valid(&rich_text_chart));
        assert!(mode_v.is_valid(&rich_text_chart));
        let rt_roundtrip = parsed_rt.to_json_value();
        assert!(base_v.is_valid(&rt_roundtrip));
        assert!(mode_v.is_valid(&rt_roundtrip));
    }

    #[test]
    fn negative_cases_rejected_by_both_parser_and_schema() {
        let (base_v, mode_v) = build_validators();

        let base_invalid: &[(&str, Value)] = &[
            (
                "wrong format",
                json!({"format":"pzc/2","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "bare mode without major",
                json!({"format":"pzc/1","mode":"phigros","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "unknown top-level field",
                json!({"format":"pzc/1","mode":"phigros/1","extra":1,"music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "reserved node id self",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"self","kind":"group"}]}),
            ),
            (
                "group with effects",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group","effects":[{"shader":"fx"}]}]}),
            ),
            (
                "text with both box and path",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"t","kind":"text","content":"hi","box":[100,50],"path":{"shape":"p"}}]}),
            ),
            (
                "adjustment with empty effects",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"a","kind":"adjustment","effects":[]}]}),
            ),
            (
                "asset path traversal",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"../a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "unknown easing name",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group","opacity":{"over":"beat","keys":[{"at":0,"value":0,"ease":"magicCurve"},{"at":1,"value":1}]}}]}),
            ),
            (
                "step ease with easeRange",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group","opacity":{"over":"beat","keys":[{"at":0,"value":0,"ease":"step","easeRange":[0.2,0.8]},{"at":1,"value":1}]}}]}),
            ),
            (
                "bezier x1 out of [0,1]",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group","opacity":{"over":"beat","keys":[{"at":0,"value":0,"ease":[1.5,0,0.5,1]},{"at":1,"value":1}]}}]}),
            ),
            (
                "bad color hex (6 digits)",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group","tint":"#ffffff"}]}),
            ),
            (
                "timing with both tempo and anchors",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120,"sourceRate":48000,"anchors":[{"beat":0,"sampleFrame":0},{"beat":1,"sampleFrame":24000}]},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "stage with only minAspect",
                json!({"format":"pzc/1","mode":"phigros/1","stage":{"design":[1920,1080],"minAspect":1.5},"music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "scoreCrossedUp hook with set command",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}],"rules":{"state":{"x":0},"hooks":[{"id":"h","on":"scoreCrossedUp","threshold":100,"do":[{"op":"set","target":"x","value":1}]}]}}),
            ),
            (
                "text style font empty string",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"t","kind":"text","content":"hi","style":{"font":""}}]}),
            ),
            (
                "text style font track empty string",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"t","kind":"text","content":"hi","style":{"font":{"over":"beat","keys":[{"at":0,"value":""}]}}}]}),
            ),
        ];

        for (label, doc) in base_invalid {
            let text = serde_json::to_string(doc).unwrap();
            assert!(
                parse_project_str_with_schema(&text, &PermissiveModeSchema).is_err(),
                "parser unexpectedly accepted invalid case `{label}`"
            );
            assert!(
                !base_v.is_valid(doc),
                "base schema unexpectedly accepted invalid case `{label}`"
            );
        }

        let mode_invalid: &[(&str, Value)] = &[
            (
                "unknown phigros note type",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"n","kind":"note","type":"slide","at":{"beat":1}}]}),
            ),
            (
                "hold missing until",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"n","kind":"note","type":"hold","at":{"beat":1}}]}),
            ),
            (
                "tap specifying until",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"n","kind":"note","type":"tap","at":{"beat":1},"until":{"beat":2}}]}),
            ),
            (
                "unknown phigros note extra field",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"n","kind":"note","type":"tap","at":{"beat":1},"lane":2}]}),
            ),
            (
                "unknown phigros hud slot",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"h","kind":"hud","slot":"nonexistent"}]}),
            ),
            (
                "unknown phigros capability",
                json!({"format":"pzc/1","mode":"phigros/1","requires":["phigros.unknownCap"],"music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "disallowed phigros modeConfig",
                json!({"format":"pzc/1","mode":"phigros/1","modeConfig":{"foo":1},"music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"nodes":[{"id":"g","kind":"group"}]}),
            ),
            (
                "unknown phigros gate deny action",
                json!({"format":"pzc/1","mode":"phigros/1","music":"s","assets":{"s":{"kind":"audio","path":"a.ogg"}},"timing":{"tempo":120},"shapes":{"r":{"kind":"rect","size":[100,100]}},"nodes":[{"id":"g","kind":"group"}],"rules":{"gates":[{"id":"g1","region":{"shape":"r"},"start":{"beat":0},"end":{"beat":2},"deny":["jump"]}]}}),
            ),
        ];

        for (label, doc) in mode_invalid {
            let text = serde_json::to_string(doc).unwrap();
            assert!(
                parse_project_str_with_schema(&text, &TestPhigrosSchema).is_err(),
                "phigros parser unexpectedly accepted invalid case `{label}`"
            );
            assert!(
                !mode_v.is_valid(doc),
                "phigros mode schema unexpectedly accepted invalid case `{label}`"
            );
        }
    }
}
