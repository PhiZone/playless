#![cfg(feature = "schema")]

use playless_mode_phigros::pzc::PhigrosPzcSchema;
use playless_pzc::schema::{pzc_mode_v1_schema, pzc_v1_schema};

fn build_phigros_validators() -> (jsonschema::Validator, jsonschema::Validator) {
    let base_val = serde_json::to_value(pzc_v1_schema(&[&PhigrosPzcSchema])).unwrap();
    let mode_val = serde_json::to_value(pzc_mode_v1_schema(
        &PhigrosPzcSchema,
        "../pzc-v1.schema.json",
    ))
    .unwrap();

    jsonschema::meta::validate(&base_val).expect("base schema meta-valid");
    jsonschema::meta::validate(&mode_val).expect("phigros mode schema meta-valid");

    let base_v = jsonschema::draft202012::new(&base_val).expect("compile base validator");
    let registry = jsonschema::Registry::new()
        .add("https://phizone.test/schema/pzc-v1.schema.json", base_val)
        .expect("register base schema")
        .prepare()
        .expect("prepare registry");
    let mode_v = jsonschema::draft202012::options()
        .with_base_uri("https://phizone.test/schema/modes/phigros-v1.schema.json")
        .with_registry(&registry)
        .build(&mode_val)
        .expect("compile phigros mode validator");
    (base_v, mode_v)
}

#[test]
fn real_phigros_mode_schema_validates_all_pzc_fixtures() {
    let (base_v, mode_v) = build_phigros_validators();
    let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../playless-pzc/fixtures");
    for name in [
        "basic.json",
        "drag.json",
        "events.json",
        "motion.json",
        "shared.json",
    ] {
        let src = std::fs::read_to_string(fixtures.join(name)).expect("read fixture");
        let val: serde_json::Value = serde_json::from_str(&src).expect("parse json");
        if let Err(err) = base_v.validate(&val) {
            panic!("base schema rejected `{name}`: {err}");
        }
        if let Err(err) = mode_v.validate(&val) {
            panic!("real Phigros mode schema rejected `{name}`: {err}");
        }
    }
}

#[cfg(feature = "rpe-compat")]
#[test]
fn rpe_migrated_pzc_chart_conforms_to_phigros_schema() {
    let (base_v, mode_v) = build_phigros_validators();
    let sample_rpe = r#"{
        "META": {
            "RPEVersion": 150,
            "name": "Schema Migration Test",
            "composer": "PhiZone",
            "charter": "Test",
            "level": "IN Lv.14",
            "offset": 0,
            "song": "song.ogg",
            "background": "bg.png"
        },
        "BPMList": [{ "bpm": 150.0, "startTime": [0, 0, 1] }],
        "judgeLineList": [
            {
                "Group": 0,
                "Name": "Line 0",
                "Texture": "line.png",
                "alphaControl": [],
                "bpmfactor": 1.0,
                "eventLayers": [{
                    "alphaEvents": [{ "easingType": 1, "end": 255, "endTime": [8, 0, 1], "start": 255, "startTime": [0, 0, 1] }],
                    "moveXEvents": [{ "easingType": 6, "easingLeft": 1.0, "easingRight": 0.5, "end": 100.0, "endTime": [4, 0, 1], "start": 0.0, "startTime": [0, 0, 1] }, { "easingType": 29, "end": 0.0, "endTime": [8, 0, 1], "start": 100.0, "startTime": [4, 0, 1] }],
                    "moveYEvents": [{ "easingType": 1, "end": -300.0, "endTime": [8, 0, 1], "start": -300.0, "startTime": [0, 0, 1] }],
                    "rotateEvents": [{ "easingType": 1, "end": 0.0, "endTime": [8, 0, 1], "start": 0.0, "startTime": [0, 0, 1] }],
                    "speedEvents": [{ "easingType": 1, "end": 10.0, "endTime": [8, 0, 1], "start": 10.0, "startTime": [0, 0, 1] }]
                }],
                "anchor": [1.0, 1.0],
                "extended": {
                    "textEvents": [
                        { "easingType": 1, "end": "a", "endTime": [2, 0, 1], "start": "a", "startTime": [1, 0, 1] },
                        { "easingType": 1, "end": "b", "endTime": [4, 0, 1], "font": "Custom.ttf", "start": "b", "startTime": [2, 0, 1] },
                        { "easingType": 1, "end": "c", "endTime": [6, 0, 1], "start": "c", "startTime": [4, 0, 1] }
                    ]
                },
                "father": -1,
                "isCover": 1,
                "notes": [
                    { "above": 1, "alpha": 255, "endTime": [1, 0, 1], "isFake": 0, "positionX": -100.0, "size": 1.0, "speed": 1.0, "startTime": [1, 0, 1], "type": 1, "visibleTime": 999999.0, "yOffset": 0.0 },
                    { "above": 1, "alpha": 255, "endTime": [3, 0, 1], "isFake": 0, "positionX": 100.0, "size": 1.0, "speed": 1.0, "startTime": [2, 0, 1], "type": 2, "visibleTime": 999999.0, "yOffset": 0.0 },
                    { "above": 1, "alpha": 255, "endTime": [4, 0, 1], "isFake": 0, "positionX": 0.0, "size": 1.0, "speed": 1.0, "startTime": [4, 0, 1], "type": 3, "visibleTime": 999999.0, "yOffset": 0.0 },
                    { "above": 1, "alpha": 255, "endTime": [5, 0, 1], "isFake": 0, "positionX": 50.0, "size": 1.0, "speed": 1.0, "startTime": [5, 0, 1], "type": 4, "visibleTime": 999999.0, "yOffset": 0.0 }
                ],
                "zOrder": 0
            }
        ]
    }"#;

    let migrated = playless_mode_phigros::rpe_compat::migrate_rpe_to_pzc(
        sample_rpe,
        None,
        &playless_mode_phigros::rpe_compat::RpeMigrateOptions::default(),
    )
    .expect("migrate RPE to PZC");
    let val = migrated.project.to_json_value();
    if let Err(err) = base_v.validate(&val) {
        panic!("base schema rejected RPE-migrated PZC chart: {err}");
    }
    if let Err(err) = mode_v.validate(&val) {
        panic!("Phigros mode schema rejected RPE-migrated PZC chart: {err}");
    }
}
