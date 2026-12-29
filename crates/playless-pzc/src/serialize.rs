//! Canonical `pzc/1` JSON serializer for [`PzcProject`].
//!
//! Emits strict `pzc/1` JSON conforming to the canonical chart specification:
//! - Whole beats serialize as integers; fractional beats serialize as floor-split `[whole, num, den]`
//! - Colors serialize as `#RRGGBBAA` sRGB hex strings
//! - Default/empty optional fields are omitted to keep exported projects clean and compact.

use std::collections::BTreeMap;

use playless_core::Beat;
use serde_json::{Map, Value, json};

use crate::ast::{
    AnimatorGroupBy, AnimatorOpSpec, AnimatorSample, AnimatorSelectorSpec, AnimatorSpec,
    AnimatorTargetSpec, AssetKind, AssetSpec, Axis, BoolOrExpr, ColorLayer, CommandValue, Ease,
    EdgeKind, EffectFallback, EffectSpec, EventSpec, FeedbackSpec, FillRule, GateRelease,
    GateSpec, HitPhasesSpec, HitSampleAt, HitSpec, HookCommandSpec, HookOnce, HookSpec,
    HookTrigger, KeyAt, Keyframe, LayerOp, LinearColor, MaskSpec, MaskStage, MediaFit, MetaSpec,
    NodeKindSpec, NodeKindTag, NodeSpec, NumberLayer, PColor, PNumber, PRatios, PVec2,
    PathLayoutSpec, PathOrient, PathOverflow, PathSegmentSpec, PlaybackSpec, PzcProject,
    RegionLiteral, RulesSpec, ScrollSpec, ScrollUnit, SelectorOp, ShaderDefault, ShaderInputSpec,
    ShapeKindSpec, ShapeSpec, SheetSpec, Source, StageAspectSpec, StageSpec, StateValue,
    StrokeSpec, TextAlignSpec, TextDirection, TextOrientation, TextOverflow, TextRunSpec,
    TextStyleSpec, TextWrap,
    Track, TrackOver, TransformSpec, TypedProperty, Vec2Layer, Vec2LayerValue, Vec2Source,
    WritingMode, linear_to_srgb,
};
use crate::timing::{
    AnchorSpec, DisplayTimingSpec, GridSpec, MeterSpec, OriginSpec, PauseSpec, TempoPointSpec,
    TempoRampOver, TempoRampQuantity, TempoToNext, TimeSpec, TimingModeSpec, TimingSpec, WarpSpec,
};

impl PzcProject {
    /// Serializes this project into a canonical `pzc/1` JSON [`Value`].
    pub fn to_json_value(&self) -> Value {
        project_to_json(self)
    }

    /// Serializes this project into pretty-printed canonical `pzc/1` JSON text.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.to_json_value())
    }

    /// Serializes this project into compact canonical `pzc/1` JSON text.
    pub fn to_json_compact(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(&self.to_json_value())
    }
}

pub fn project_to_json(p: &PzcProject) -> Value {
    let mut root = Map::new();
    root.insert("format".into(), json!(p.format));
    root.insert("mode".into(), json!(p.mode.as_spec_string()));
    if !p.requires.is_empty() {
        root.insert("requires".into(), json!(p.requires));
    }
    if let Some(cfg) = &p.mode_config {
        root.insert("modeConfig".into(), cfg.clone());
    }

    if let Some(meta) = meta_to_json(&p.meta) {
        root.insert("meta".into(), meta);
    }
    root.insert("stage".into(), stage_to_json(&p.stage));
    root.insert("music".into(), json!(p.music));

    let mut assets = Map::new();
    for (k, v) in &p.assets {
        assets.insert(k.clone(), asset_to_json(v));
    }
    root.insert("assets".into(), Value::Object(assets));

    root.insert("timing".into(), timing_to_json(&p.timing));

    if !p.vars.is_empty() {
        let mut vars = Map::new();
        for (k, v) in &p.vars {
            vars.insert(k.clone(), typed_prop_to_json(v));
        }
        root.insert("vars".into(), Value::Object(vars));
    }

    if !p.scrolls.is_empty() {
        let mut scrolls = Map::new();
        for (k, v) in &p.scrolls {
            scrolls.insert(k.clone(), scroll_to_json(v));
        }
        root.insert("scrolls".into(), Value::Object(scrolls));
    }

    if !p.shapes.is_empty() {
        let mut shapes = Map::new();
        for (k, v) in &p.shapes {
            shapes.insert(k.clone(), shape_to_json(v));
        }
        root.insert("shapes".into(), Value::Object(shapes));
    }

    root.insert(
        "nodes".into(),
        Value::Array(p.nodes.iter().map(node_to_json).collect()),
    );

    if !p.animators.is_empty() {
        root.insert(
            "animators".into(),
            Value::Array(p.animators.iter().map(animator_to_json).collect()),
        );
    }

    if !p.events.is_empty() {
        root.insert(
            "events".into(),
            Value::Array(p.events.iter().map(event_to_json).collect()),
        );
    }

    if let Some(rules) = rules_to_json(&p.rules) {
        root.insert("rules".into(), rules);
    }

    Value::Object(root)
}

fn num_json(v: f64) -> Value {
    if !v.is_finite() {
        return json!(0.0);
    }
    let v = if v == 0.0 { 0.0 } else { v };
    if v.fract() == 0.0 && v >= -9_007_199_254_740_991.0 && v <= 9_007_199_254_740_991.0 {
        json!(v as i64)
    } else {
        json!(v)
    }
}

fn beat_to_json(b: Beat) -> Value {
    if b.den == 1 {
        return json!(b.num);
    }
    let whole = b.num.div_euclid(b.den);
    let rem = b.num.rem_euclid(b.den);
    if rem == 0 {
        json!(whole)
    } else {
        json!([whole, rem, b.den])
    }
}

fn color_to_json(c: LinearColor) -> Value {
    let c = c.clamped();
    let r = (linear_to_srgb(c.r) * 255.0).round().clamp(0.0, 255.0) as u8;
    let g = (linear_to_srgb(c.g) * 255.0).round().clamp(0.0, 255.0) as u8;
    let b = (linear_to_srgb(c.b) * 255.0).round().clamp(0.0, 255.0) as u8;
    let a = (c.a * 255.0).round().clamp(0.0, 255.0) as u8;
    json!(format!("#{r:02x}{g:02x}{b:02x}{a:02x}"))
}

fn time_to_json(t: TimeSpec) -> Value {
    match t {
        TimeSpec::Beat(b) => json!({ "beat": beat_to_json(b) }),
        TimeSpec::AudioNs(ns) => json!({ "audioNs": ns }),
        TimeSpec::SampleFrame(sf) => json!({ "sampleFrame": sf }),
    }
}

fn meta_to_json(m: &MetaSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(t) = &m.title {
        obj.insert("title".into(), json!(t));
    }
    if let Some(a) = &m.artist {
        obj.insert("artist".into(), json!(a));
    }
    if !m.authors.is_empty() {
        obj.insert("authors".into(), json!(m.authors));
    }
    if let Some(l) = &m.level {
        obj.insert("level".into(), json!(l));
    }
    if let Some(c) = &m.cover {
        obj.insert("cover".into(), json!(c));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn stage_to_json(s: &StageSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("design".into(), json!(s.design));
    match &s.aspect {
        StageAspectSpec::DefaultRange => {}
        StageAspectSpec::Continuous { min, max } => {
            obj.insert(
                "minAspect".into(),
                source_to_json(min, &|v| num_json(*v), true),
            );
            obj.insert(
                "maxAspect".into(),
                source_to_json(max, &|v| num_json(*v), true),
            );
        }
        StageAspectSpec::StrictList(ratios) => {
            obj.insert("aspects".into(), pratios_to_json(ratios));
        }
    }
    Value::Object(obj)
}

fn asset_to_json(a: &AssetSpec) -> Value {
    let mut obj = Map::new();
    let kind = match a.kind {
        AssetKind::Audio => "audio",
        AssetKind::Image => "image",
        AssetKind::Video => "video",
        AssetKind::Font => "font",
        AssetKind::Shader => "shader",
    };
    obj.insert("kind".into(), json!(kind));
    obj.insert("path".into(), json!(a.path));
    if a.kind == AssetKind::Shader {
        let mut inputs = Map::new();
        for (k, inp) in &a.inputs {
            inputs.insert(k.clone(), shader_input_to_json(inp));
        }
        obj.insert("inputs".into(), Value::Object(inputs));
    }
    Value::Object(obj)
}

fn shader_input_to_json(inp: &ShaderInputSpec) -> Value {
    let (ty, def) = match inp.default {
        ShaderDefault::Number(n) => ("number", num_json(n)),
        ShaderDefault::Vec2([x, y]) => ("vec2", json!([num_json(x), num_json(y)])),
        ShaderDefault::Vec3([x, y, z]) => ("vec3", json!([num_json(x), num_json(y), num_json(z)])),
        ShaderDefault::Vec4([x, y, z, w]) => (
            "vec4",
            json!([num_json(x), num_json(y), num_json(z), num_json(w)]),
        ),
        ShaderDefault::Color(c) => ("color", color_to_json(c)),
        ShaderDefault::Int(i) => ("int", json!(i)),
        ShaderDefault::Bool(b) => ("bool", json!(b)),
    };
    json!({
        "type": ty,
        "slot": inp.slot,
        "default": def,
    })
}

fn timing_to_json(t: &TimingSpec) -> Value {
    let mut obj = Map::new();
    match &t.mode {
        TimingModeSpec::Tempo {
            origin,
            points,
            pauses,
            warps,
        } => {
            if origin.beat != Beat::ZERO || origin.audio_ns != 0 {
                obj.insert("origin".into(), origin_to_json(*origin));
            }
            if points.len() == 1 && points[0].beat == Beat::ZERO && points[0].to_next.is_none() {
                obj.insert("tempo".into(), num_json(points[0].bpm));
            } else {
                obj.insert(
                    "tempo".into(),
                    Value::Array(points.iter().map(tempo_point_to_json).collect()),
                );
            }
            if let Some(sr) = t.source_rate {
                obj.insert("sourceRate".into(), json!(sr));
            }
            if !pauses.is_empty() {
                obj.insert(
                    "pauses".into(),
                    Value::Array(pauses.iter().map(pause_to_json).collect()),
                );
            }
            if !warps.is_empty() {
                obj.insert(
                    "warps".into(),
                    Value::Array(warps.iter().map(warp_to_json).collect()),
                );
            }
        }
        TimingModeSpec::Anchors {
            source_rate,
            anchors,
        } => {
            obj.insert("sourceRate".into(), json!(source_rate));
            obj.insert(
                "anchors".into(),
                Value::Array(anchors.iter().map(anchor_to_json).collect()),
            );
        }
    }
    if !t.meter.is_empty() {
        obj.insert(
            "meter".into(),
            Value::Array(t.meter.iter().map(meter_to_json).collect()),
        );
    }
    if !t.grids.is_empty() {
        let mut grids = Map::new();
        for (k, g) in &t.grids {
            grids.insert(k.clone(), grid_to_json(g));
        }
        obj.insert("grids".into(), Value::Object(grids));
    }
    if let Some(d) = &t.display {
        if let Some(dj) = display_timing_to_json(d) {
            obj.insert("display".into(), dj);
        }
    }
    Value::Object(obj)
}

fn origin_to_json(o: OriginSpec) -> Value {
    json!({
        "beat": beat_to_json(o.beat),
        "audioNs": o.audio_ns,
    })
}

fn tempo_point_to_json(p: &TempoPointSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("beat".into(), beat_to_json(p.beat));
    obj.insert("bpm".into(), num_json(p.bpm));
    if let Some(tn) = p.to_next {
        obj.insert("toNext".into(), tempo_to_next_json(tn));
    }
    Value::Object(obj)
}

fn tempo_to_next_json(tn: TempoToNext) -> Value {
    let mut obj = Map::new();
    obj.insert("curve".into(), json!("linear"));
    obj.insert(
        "over".into(),
        json!(match tn.over {
            TempoRampOver::Beat => "beat",
            TempoRampOver::Second => "second",
        }),
    );
    if tn.quantity == TempoRampQuantity::SecondsPerBeat {
        obj.insert("quantity".into(), json!("secondsPerBeat"));
    }
    if let Some(eb) = tn.end_bpm {
        obj.insert("endBpm".into(), num_json(eb));
    }
    Value::Object(obj)
}

fn pause_to_json(p: &PauseSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("beat".into(), beat_to_json(p.beat));
    if p.delay_ns > 0 {
        obj.insert("delayNs".into(), json!(p.delay_ns));
    }
    if p.stop_ns > 0 {
        obj.insert("stopNs".into(), json!(p.stop_ns));
    }
    Value::Object(obj)
}

fn warp_to_json(w: &WarpSpec) -> Value {
    json!({
        "from": beat_to_json(w.from),
        "to": beat_to_json(w.to),
    })
}

fn anchor_to_json(a: &AnchorSpec) -> Value {
    json!({
        "beat": beat_to_json(a.beat),
        "sampleFrame": a.sample_frame,
    })
}

fn meter_to_json(m: &MeterSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("beat".into(), beat_to_json(m.beat));
    obj.insert("signature".into(), json!(m.signature));
    if let Some(g) = &m.groups {
        obj.insert("groups".into(), json!(g));
    }
    Value::Object(obj)
}

fn grid_to_json(g: &GridSpec) -> Value {
    json!({
        "at": beat_to_json(g.at),
        "until": beat_to_json(g.until),
        "ratio": g.ratio,
    })
}

fn display_timing_to_json(d: &DisplayTimingSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(b) = &d.bpm {
        obj.insert("bpm".into(), json!(b));
    }
    if let Some(r) = d.reference_bpm {
        obj.insert("referenceBpm".into(), num_json(r));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn track_over_str(o: TrackOver) -> &'static str {
    match o {
        TrackOver::Beat => "beat",
        TrackOver::Second => "second",
        TrackOver::DeltaBeat => "deltaBeat",
        TrackOver::Distance => "distance",
        TrackOver::Index => "index",
        TrackOver::Progress => "progress",
    }
}

fn key_at_to_json(k: KeyAt) -> Value {
    match k {
        KeyAt::Beat(b) => beat_to_json(b),
        KeyAt::Number(n) => num_json(n),
    }
}

fn ease_to_json(e: Ease) -> Value {
    match e {
        Ease::CubicBezier([x1, y1, x2, y2]) => {
            json!([num_json(x1), num_json(y1), num_json(x2), num_json(y2)])
        }
        other => json!(other.as_name().expect("named ease")),
    }
}

fn keyframe_to_json<T>(
    kf: &Keyframe<T>,
    to_val: &dyn Fn(&T) -> Value,
    continuous: bool,
) -> Value {
    let mut obj = Map::new();
    obj.insert("at".into(), key_at_to_json(kf.at));
    obj.insert("value".into(), to_val(&kf.value));
    if continuous {
        if let Some(inc) = &kf.incoming {
            obj.insert("incoming".into(), to_val(inc));
        }
        if let Some(e) = kf.ease {
            if e != Ease::Linear {
                obj.insert("ease".into(), ease_to_json(e));
            }
        }
        if let Some([l, r]) = kf.ease_range {
            obj.insert("easeRange".into(), json!([num_json(l), num_json(r)]));
        }
    }
    Value::Object(obj)
}

fn track_to_json<T>(tr: &Track<T>, to_val: &dyn Fn(&T) -> Value, continuous: bool) -> Value {
    json!({
        "over": track_over_str(tr.over),
        "keys": tr.keys.iter().map(|k| keyframe_to_json(k, to_val, continuous)).collect::<Vec<_>>(),
    })
}

fn source_to_json<T>(s: &Source<T>, to_val: &dyn Fn(&T) -> Value, continuous: bool) -> Value {
    match s {
        Source::Const(v) => to_val(v),
        Source::Track(tr) => track_to_json(tr, to_val, continuous),
        Source::Expr(e) => json!({ "expr": e }),
    }
}

fn layer_op_str(op: LayerOp) -> &'static str {
    match op {
        LayerOp::Add => "add",
        LayerOp::Multiply => "multiply",
        LayerOp::Replace => "replace",
    }
}

fn pnumber_to_json(p: &PNumber) -> Value {
    match p {
        PNumber::Source(s) => source_to_json(s, &|v| num_json(*v), true),
        PNumber::Layered { base, layers } => json!({
            "base": source_to_json(base, &|v| num_json(*v), true),
            "layers": layers.iter().map(number_layer_to_json).collect::<Vec<_>>(),
        }),
    }
}

fn number_layer_to_json(l: &NumberLayer) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(l.id));
    obj.insert("op".into(), json!(layer_op_str(l.op)));
    if let Some(w) = &l.weight {
        obj.insert("weight".into(), source_to_json(w, &|v| num_json(*v), true));
    }
    obj.insert(
        "value".into(),
        source_to_json(&l.value, &|v| num_json(*v), true),
    );
    Value::Object(obj)
}

fn vec2_val_json(v: &[f64; 2]) -> Value {
    json!([num_json(v[0]), num_json(v[1])])
}

fn vec2_source_to_json(s: &Vec2Source) -> Value {
    match s {
        Vec2Source::Const(v) => vec2_val_json(v),
        Vec2Source::Track(tr) => track_to_json(tr, &vec2_val_json, true),
        Vec2Source::Expr(e) => json!({ "expr": e }),
        Vec2Source::Split { x, y } => json!({
            "x": pnumber_to_json(x),
            "y": pnumber_to_json(y),
        }),
    }
}

fn pvec2_to_json(p: &PVec2) -> Value {
    match p {
        PVec2::Source(s) => vec2_source_to_json(s),
        PVec2::Layered { base, layers } => json!({
            "base": vec2_source_to_json(base),
            "layers": layers.iter().map(vec2_layer_to_json).collect::<Vec<_>>(),
        }),
    }
}

fn vec2_layer_to_json(l: &Vec2Layer) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(l.id));
    obj.insert("op".into(), json!(layer_op_str(l.op)));
    if let Some(w) = &l.weight {
        obj.insert("weight".into(), source_to_json(w, &|v| num_json(*v), true));
    }
    match &l.value {
        Vec2LayerValue::Vec2(v) => {
            obj.insert("value".into(), vec2_source_to_json(v));
        }
        Vec2LayerValue::Axis(ax, s) => {
            obj.insert(
                "axis".into(),
                json!(match ax {
                    Axis::X => "x",
                    Axis::Y => "y",
                }),
            );
            obj.insert("value".into(), source_to_json(s, &|v| num_json(*v), true));
        }
    }
    Value::Object(obj)
}

fn pcolor_to_json(p: &PColor) -> Value {
    match p {
        PColor::Source(s) => source_to_json(s, &|c| color_to_json(*c), true),
        PColor::Layered { base, layers } => json!({
            "base": source_to_json(base, &|c| color_to_json(*c), true),
            "layers": layers.iter().map(color_layer_to_json).collect::<Vec<_>>(),
        }),
    }
}

fn color_layer_to_json(l: &ColorLayer) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(l.id));
    obj.insert("op".into(), json!(layer_op_str(l.op)));
    if let Some(w) = &l.weight {
        obj.insert("weight".into(), source_to_json(w, &|v| num_json(*v), true));
    }
    obj.insert(
        "value".into(),
        source_to_json(&l.value, &|c| color_to_json(*c), true),
    );
    Value::Object(obj)
}

fn region_lit_to_json(r: &RegionLiteral) -> Value {
    let mut obj = Map::new();
    obj.insert("shape".into(), json!(r.shape));
    if let Some(sp) = &r.space {
        obj.insert("space".into(), json!(sp));
    }
    Value::Object(obj)
}

fn pratios_to_json(r: &PRatios) -> Value {
    match r {
        PRatios::List(items) => Value::Array(
            items
                .iter()
                .map(|x| source_to_json(x, &|v| num_json(*v), true))
                .collect(),
        ),
        PRatios::Expr(e) => json!({ "expr": e }),
        PRatios::Track(tr) => track_to_json(
            tr,
            &|list| Value::Array(list.iter().map(|v| num_json(*v)).collect()),
            false,
        ),
    }
}

fn typed_prop_to_json(tp: &TypedProperty) -> Value {
    match tp {
        TypedProperty::Number(v) => json!({ "type": "number", "value": pnumber_to_json(v) }),
        TypedProperty::Vec2(v) => json!({ "type": "vec2", "value": pvec2_to_json(v) }),
        TypedProperty::Vec3(v) => json!({
            "type": "vec3",
            "value": [pnumber_to_json(&v[0]), pnumber_to_json(&v[1]), pnumber_to_json(&v[2])]
        }),
        TypedProperty::Vec4(v) => json!({
            "type": "vec4",
            "value": [
                pnumber_to_json(&v[0]),
                pnumber_to_json(&v[1]),
                pnumber_to_json(&v[2]),
                pnumber_to_json(&v[3])
            ]
        }),
        TypedProperty::Color(v) => json!({ "type": "color", "value": pcolor_to_json(v) }),
        TypedProperty::Int(v) => {
            json!({ "type": "int", "value": source_to_json(v, &|x| json!(x), false) })
        }
        TypedProperty::Bool(v) => {
            json!({ "type": "bool", "value": source_to_json(v, &|x| json!(x), false) })
        }
        TypedProperty::Text(v) => {
            json!({ "type": "text", "value": source_to_json(v, &|x| json!(x), false) })
        }
        TypedProperty::Asset(v) => {
            json!({ "type": "asset", "value": source_to_json(v, &|x| json!(x), false) })
        }
        TypedProperty::Region(v) => {
            json!({ "type": "region", "value": source_to_json(v, &region_lit_to_json, false) })
        }
        TypedProperty::Ratio(v) => {
            json!({ "type": "ratio", "value": source_to_json(v, &|x| num_json(*x), true) })
        }
        TypedProperty::Ratios(v) => json!({ "type": "ratios", "value": pratios_to_json(v) }),
    }
}

fn scroll_to_json(s: &ScrollSpec) -> Value {
    json!({
        "unit": match s.unit {
            ScrollUnit::DuPerSecond => "duPerSecond",
            ScrollUnit::DuPerBeat => "duPerBeat",
        },
        "speed": pnumber_to_json(&s.speed),
    })
}

fn transform_to_json(t: &TransformSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(p) = &t.position {
        obj.insert("position".into(), pvec2_to_json(p));
    }
    if let Some(r) = &t.rotation {
        obj.insert("rotation".into(), pnumber_to_json(r));
    }
    if let Some(s) = &t.scale {
        obj.insert("scale".into(), pvec2_to_json(s));
    }
    if let Some(a) = &t.anchor {
        obj.insert("anchor".into(), pvec2_to_json(a));
    }
    if let Some(k) = &t.skew_x {
        obj.insert("skewX".into(), pnumber_to_json(k));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn push_edge(obj: &mut Map<String, Value>, edge: EdgeKind) {
    if edge == EdgeKind::Open {
        obj.insert("edge".into(), json!("open"));
    }
}

fn push_fill_rule(obj: &mut Map<String, Value>, fr: FillRule) {
    if fr == FillRule::EvenOdd {
        obj.insert("fillRule".into(), json!("evenOdd"));
    }
}

fn shape_to_json(s: &ShapeSpec) -> Value {
    let mut obj = Map::new();
    if let Some(tr) = transform_to_json(&s.transform) {
        obj.insert("transform".into(), tr);
    }
    match &s.kind {
        ShapeKindSpec::Empty => {
            obj.insert("kind".into(), json!("empty"));
        }
        ShapeKindSpec::Plane => {
            obj.insert("kind".into(), json!("plane"));
        }
        ShapeKindSpec::Strip {
            axis,
            half_width,
            edge,
        } => {
            obj.insert("kind".into(), json!("strip"));
            obj.insert(
                "axis".into(),
                json!(match axis {
                    Axis::X => "x",
                    Axis::Y => "y",
                }),
            );
            obj.insert("halfWidth".into(), pnumber_to_json(half_width));
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::HalfPlane {
            normal,
            offset,
            edge,
        } => {
            obj.insert("kind".into(), json!("halfPlane"));
            obj.insert("normal".into(), pvec2_to_json(normal));
            obj.insert("offset".into(), pnumber_to_json(offset));
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::Rect { size, edge } => {
            obj.insert("kind".into(), json!("rect"));
            obj.insert("size".into(), pvec2_to_json(size));
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::Circle { radius, edge } => {
            obj.insert("kind".into(), json!("circle"));
            obj.insert("radius".into(), pnumber_to_json(radius));
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::Polygon {
            points,
            fill_rule,
            edge,
        } => {
            obj.insert("kind".into(), json!("polygon"));
            obj.insert(
                "points".into(),
                Value::Array(points.iter().map(pvec2_to_json).collect()),
            );
            push_fill_rule(&mut obj, *fill_rule);
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::Path {
            start,
            segments,
            closed,
            fill_rule,
            edge,
        } => {
            obj.insert("kind".into(), json!("path"));
            obj.insert("start".into(), pvec2_to_json(start));
            obj.insert(
                "segments".into(),
                Value::Array(segments.iter().map(path_segment_to_json).collect()),
            );
            obj.insert("closed".into(), json!(closed));
            push_fill_rule(&mut obj, *fill_rule);
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::StrokePath { path, radius, edge } => {
            obj.insert("kind".into(), json!("strokePath"));
            obj.insert("path".into(), json!(path));
            obj.insert("radius".into(), pnumber_to_json(radius));
            push_edge(&mut obj, *edge);
        }
        ShapeKindSpec::Use { source } => {
            obj.insert("kind".into(), json!("use"));
            obj.insert("source".into(), json!(source));
        }
        ShapeKindSpec::Union { inputs } => {
            obj.insert("kind".into(), json!("union"));
            obj.insert("inputs".into(), json!(inputs));
        }
        ShapeKindSpec::Intersect { inputs } => {
            obj.insert("kind".into(), json!("intersect"));
            obj.insert("inputs".into(), json!(inputs));
        }
        ShapeKindSpec::Subtract { inputs } => {
            obj.insert("kind".into(), json!("subtract"));
            obj.insert("inputs".into(), json!(inputs));
        }
        ShapeKindSpec::Xor { inputs } => {
            obj.insert("kind".into(), json!("xor"));
            obj.insert("inputs".into(), json!(inputs));
        }
    }
    Value::Object(obj)
}

fn path_segment_to_json(seg: &PathSegmentSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("to".into(), pvec2_to_json(&seg.to));
    if let Some([c1, c2]) = &seg.controls {
        obj.insert(
            "controls".into(),
            Value::Array(vec![pvec2_to_json(c1), pvec2_to_json(c2)]),
        );
    }
    Value::Object(obj)
}

fn mask_to_json(m: &MaskSpec) -> Value {
    let mut obj = Map::new();
    match m {
        MaskSpec::Clip { region, invert } => {
            obj.insert("kind".into(), json!("clip"));
            obj.insert(
                "region".into(),
                source_to_json(region, &region_lit_to_json, false),
            );
            if let Some(inv) = invert {
                obj.insert("invert".into(), source_to_json(inv, &|b| json!(b), false));
            }
        }
        MaskSpec::Mask {
            region,
            invert,
            feather,
            opacity,
        } => {
            obj.insert("kind".into(), json!("mask"));
            obj.insert(
                "region".into(),
                source_to_json(region, &region_lit_to_json, false),
            );
            if let Some(inv) = invert {
                obj.insert("invert".into(), source_to_json(inv, &|b| json!(b), false));
            }
            if let Some(f) = feather {
                obj.insert("feather".into(), pnumber_to_json(f));
            }
            if let Some(o) = opacity {
                obj.insert("opacity".into(), pnumber_to_json(o));
            }
        }
        MaskSpec::Alpha {
            source,
            invert,
            stage,
        } => {
            obj.insert("kind".into(), json!("alpha"));
            obj.insert("source".into(), json!(source));
            if let Some(inv) = invert {
                obj.insert("invert".into(), source_to_json(inv, &|b| json!(b), false));
            }
            if *stage == MaskStage::BeforeEffects {
                obj.insert("stage".into(), json!("beforeEffects"));
            }
        }
        MaskSpec::Luma {
            source,
            invert,
            stage,
        } => {
            obj.insert("kind".into(), json!("luma"));
            obj.insert("source".into(), json!(source));
            if let Some(inv) = invert {
                obj.insert("invert".into(), source_to_json(inv, &|b| json!(b), false));
            }
            if *stage == MaskStage::BeforeEffects {
                obj.insert("stage".into(), json!("beforeEffects"));
            }
        }
    }
    Value::Object(obj)
}

fn effect_to_json(e: &EffectSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("shader".into(), json!(e.shader));
    if let Some(st) = e.start {
        obj.insert("start".into(), time_to_json(st));
    }
    if let Some(en) = e.end {
        obj.insert("end".into(), time_to_json(en));
    }
    if let Some(on) = &e.enabled {
        obj.insert("enabled".into(), source_to_json(on, &|b| json!(b), false));
    }
    if e.fallback == EffectFallback::Bypass {
        obj.insert("fallback".into(), json!("bypass"));
    }
    if !e.params.is_empty() {
        let mut params = Map::new();
        for (k, v) in &e.params {
            params.insert(k.clone(), typed_prop_to_json(v));
        }
        obj.insert("params".into(), Value::Object(params));
    }
    Value::Object(obj)
}

fn stroke_to_json(s: &StrokeSpec) -> Value {
    json!({
        "color": pcolor_to_json(&s.color),
        "width": pnumber_to_json(&s.width),
    })
}

fn media_fit_str(f: MediaFit) -> &'static str {
    match f {
        MediaFit::Contain => "contain",
        MediaFit::Cover => "cover",
        MediaFit::Stretch => "stretch",
    }
}

fn playback_to_json(p: &PlaybackSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(s) = &p.speed {
        obj.insert("speed".into(), pnumber_to_json(s));
    }
    if let Some(pr) = &p.progress {
        obj.insert("progress".into(), pnumber_to_json(pr));
    }
    if let Some(lp) = p.loop_playback {
        obj.insert("loop".into(), json!(lp));
    }
    if p.offset_ns != 0 {
        obj.insert("offsetNs".into(), json!(p.offset_ns));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn sheet_to_json(s: &SheetSpec) -> Value {
    json!({
        "frames": s.frames.iter().map(|f| json!({
            "rect": f.rect,
            "durationNs": f.duration_ns,
        })).collect::<Vec<_>>(),
    })
}

fn text_style_to_json(s: &TextStyleSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(f) = &s.font {
        obj.insert(
            "font".into(),
            source_to_json(
                f,
                &|x| match x {
                    Some(id) => json!(id),
                    None => Value::Null,
                },
                false,
            ),
        );
    }
    if !s.fallback.is_empty() {
        obj.insert("fallback".into(), json!(s.fallback));
    }
    if let Some(sz) = &s.size {
        obj.insert("size".into(), pnumber_to_json(sz));
    }
    if let Some(tr) = &s.tracking {
        obj.insert("tracking".into(), pnumber_to_json(tr));
    }
    if let Some(lh) = &s.line_height {
        obj.insert("lineHeight".into(), pnumber_to_json(lh));
    }
    if let Some(lang) = &s.language {
        obj.insert("language".into(), json!(lang));
    }
    if let Some(dir) = s.direction {
        obj.insert(
            "direction".into(),
            json!(match dir {
                TextDirection::Auto => "auto",
                TextDirection::Ltr => "ltr",
                TextDirection::Rtl => "rtl",
            }),
        );
    }
    if let Some(wm) = s.writing_mode {
        obj.insert(
            "writingMode".into(),
            json!(match wm {
                WritingMode::Horizontal => "horizontal",
                WritingMode::VerticalRl => "verticalRL",
                WritingMode::VerticalLr => "verticalLR",
            }),
        );
    }
    if let Some(or) = s.orientation {
        obj.insert(
            "orientation".into(),
            json!(match or {
                TextOrientation::Mixed => "mixed",
                TextOrientation::Upright => "upright",
            }),
        );
    }
    if let Some(al) = s.align {
        obj.insert(
            "align".into(),
            json!(match al {
                TextAlignSpec::Start => "start",
                TextAlignSpec::Center => "center",
                TextAlignSpec::End => "end",
                TextAlignSpec::Justify => "justify",
            }),
        );
    }
    if let Some(anc) = &s.anchor {
        obj.insert("anchor".into(), pvec2_to_json(anc));
    }
    if let Some(w) = s.wrap {
        obj.insert(
            "wrap".into(),
            json!(match w {
                TextWrap::Word => "word",
                TextWrap::Grapheme => "grapheme",
                TextWrap::None => "none",
            }),
        );
    }
    if let Some(ov) = s.overflow {
        obj.insert(
            "overflow".into(),
            json!(match ov {
                TextOverflow::Clip => "clip",
                TextOverflow::Ellipsis => "ellipsis",
                TextOverflow::Visible => "visible",
            }),
        );
    }
    if !s.axes.is_empty() {
        let mut axes = Map::new();
        for (k, v) in &s.axes {
            axes.insert(k.clone(), pnumber_to_json(v));
        }
        obj.insert("axes".into(), Value::Object(axes));
    }
    if !s.features.is_empty() {
        let mut feats = Map::new();
        for (k, v) in &s.features {
            feats.insert(k.clone(), json!(v));
        }
        obj.insert("features".into(), Value::Object(feats));
    }
    if let Some(c) = &s.color {
        obj.insert("color".into(), pcolor_to_json(c));
    }
    if let Some(st) = &s.stroke {
        obj.insert("stroke".into(), stroke_to_json(st));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn text_run_to_json(r: &TextRunSpec) -> Value {
    json!({
        "range": r.range,
        "style": text_style_to_json(&r.style).unwrap_or_else(|| json!({})),
    })
}

fn path_layout_to_json(p: &PathLayoutSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("shape".into(), json!(p.shape));
    if let Some(s) = &p.start_offset {
        obj.insert("startOffset".into(), pnumber_to_json(s));
    }
    if let Some(e) = &p.end_offset {
        obj.insert("endOffset".into(), pnumber_to_json(e));
    }
    if let Some(b) = &p.baseline {
        obj.insert("baseline".into(), pnumber_to_json(b));
    }
    if let Some(r) = &p.reverse {
        obj.insert("reverse".into(), source_to_json(r, &|b| json!(b), false));
    }
    if p.orient != PathOrient::Tangent {
        obj.insert("orient".into(), json!("upright"));
    }
    if p.overflow != PathOverflow::Clip {
        obj.insert(
            "overflow".into(),
            json!(match p.overflow {
                PathOverflow::Clip => "clip",
                PathOverflow::Wrap => "wrap",
                PathOverflow::Visible => "visible",
            }),
        );
    }
    Value::Object(obj)
}

fn hit_phases_to_json(p: &HitPhasesSpec) -> Option<Value> {
    if p.phases.is_empty() {
        return None;
    }
    let mut obj = Map::new();
    for (action, r) in &p.phases {
        obj.insert(action.clone(), source_to_json(r, &region_lit_to_json, false));
    }
    Some(Value::Object(obj))
}

fn hit_to_json(h: &HitSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(tr) = transform_to_json(&h.transform) {
        obj.insert("transform".into(), tr);
    }
    if h.at != HitSampleAt::InputTime {
        obj.insert("at".into(), json!("hitTime"));
    }
    if let Some(r) = &h.region {
        obj.insert(
            "region".into(),
            source_to_json(r, &region_lit_to_json, false),
        );
    }
    if let Some(ph) = hit_phases_to_json(&h.phases) {
        obj.insert("phases".into(), ph);
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn feedback_to_json(f: &FeedbackSpec) -> Option<Value> {
    let mut obj = Map::new();
    if let Some(s) = &f.sound {
        obj.insert("sound".into(), source_to_json(s, &|x| json!(x), false));
    }
    if let Some(g) = &f.gain {
        obj.insert("gain".into(), pnumber_to_json(g));
    }
    if let Some(v) = &f.visual {
        obj.insert("visual".into(), json!(v));
    }
    if let Some(z) = &f.z_index {
        obj.insert("zIndex".into(), pnumber_to_json(z));
    }
    if let Some(t) = &f.tint {
        obj.insert("tint".into(), pcolor_to_json(t));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

fn node_kind_tag_str(k: NodeKindTag) -> &'static str {
    match k {
        NodeKindTag::Group => "group",
        NodeKindTag::Shape => "shape",
        NodeKindTag::Image => "image",
        NodeKindTag::Sprite => "sprite",
        NodeKindTag::Video => "video",
        NodeKindTag::Text => "text",
        NodeKindTag::Hud => "hud",
        NodeKindTag::Note => "note",
        NodeKindTag::Adjustment => "adjustment",
    }
}

fn node_to_json(n: &NodeSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(n.id));
    obj.insert("kind".into(), json!(node_kind_tag_str(n.kind.tag())));
    if let Some(parent) = &n.parent {
        obj.insert("parent".into(), json!(parent));
    }
    if !n.tags.is_empty() {
        obj.insert("tags".into(), json!(n.tags));
    }
    if let Some(tr) = transform_to_json(&n.transform) {
        obj.insert("transform".into(), tr);
    }
    if let Some(z) = &n.z_index {
        obj.insert("zIndex".into(), pnumber_to_json(z));
    }
    if let Some(v) = &n.visible {
        obj.insert("visible".into(), source_to_json(v, &|b| json!(b), false));
    }
    if let Some(o) = &n.opacity {
        obj.insert("opacity".into(), pnumber_to_json(o));
    }
    if let Some(t) = &n.tint {
        obj.insert("tint".into(), pcolor_to_json(t));
    }
    if !n.masks.is_empty() {
        obj.insert(
            "masks".into(),
            Value::Array(n.masks.iter().map(mask_to_json).collect()),
        );
    }
    if !n.effects.is_empty() {
        obj.insert(
            "effects".into(),
            Value::Array(n.effects.iter().map(effect_to_json).collect()),
        );
    }
    if let Some(st) = n.start {
        obj.insert("start".into(), time_to_json(st));
    }
    if let Some(en) = n.end {
        obj.insert("end".into(), time_to_json(en));
    }

    match &n.kind {
        NodeKindSpec::Group => {}
        NodeKindSpec::Shape {
            geometry,
            fill,
            stroke,
        } => {
            obj.insert(
                "geometry".into(),
                source_to_json(geometry, &region_lit_to_json, false),
            );
            if let Some(f) = fill {
                obj.insert("fill".into(), pcolor_to_json(f));
            }
            if let Some(st) = stroke {
                obj.insert("stroke".into(), stroke_to_json(st));
            }
        }
        NodeKindSpec::Image { source, size, fit } => {
            obj.insert("source".into(), json!(source));
            obj.insert("size".into(), pvec2_to_json(size));
            if *fit != MediaFit::Contain {
                obj.insert("fit".into(), json!(media_fit_str(*fit)));
            }
        }
        NodeKindSpec::Sprite {
            source,
            size,
            fit,
            sheet,
            playback,
        } => {
            obj.insert("source".into(), json!(source));
            obj.insert("size".into(), pvec2_to_json(size));
            if *fit != MediaFit::Contain {
                obj.insert("fit".into(), json!(media_fit_str(*fit)));
            }
            obj.insert("sheet".into(), sheet_to_json(sheet));
            if let Some(pb) = playback_to_json(playback) {
                obj.insert("playback".into(), pb);
            }
        }
        NodeKindSpec::Video {
            source,
            size,
            fit,
            playback,
        } => {
            obj.insert("source".into(), json!(source));
            obj.insert("size".into(), pvec2_to_json(size));
            if *fit != MediaFit::Contain {
                obj.insert("fit".into(), json!(media_fit_str(*fit)));
            }
            if let Some(pb) = playback_to_json(playback) {
                obj.insert("playback".into(), pb);
            }
        }
        NodeKindSpec::Text {
            content,
            style,
            box_size,
            path,
            runs,
        } => {
            obj.insert(
                "content".into(),
                source_to_json(content, &|s| json!(s), false),
            );
            if let Some(st) = text_style_to_json(style) {
                obj.insert("style".into(), st);
            }
            if let Some(b) = box_size {
                obj.insert("box".into(), pvec2_to_json(b));
            }
            if let Some(p) = path {
                obj.insert("path".into(), path_layout_to_json(p));
            }
            if !runs.is_empty() {
                obj.insert(
                    "runs".into(),
                    Value::Array(runs.iter().map(text_run_to_json).collect()),
                );
            }
        }
        NodeKindSpec::Hud { slot } => {
            obj.insert("slot".into(), json!(slot));
        }
        NodeKindSpec::Note {
            note_type,
            at,
            until,
            scroll,
            multiplier,
            offset,
            skin,
            playable,
            hit,
            feedback,
            extra,
        } => {
            obj.insert("type".into(), json!(note_type));
            obj.insert("at".into(), time_to_json(*at));
            if let Some(u) = until {
                obj.insert("until".into(), time_to_json(*u));
            }
            if let Some(sc) = scroll {
                obj.insert("scroll".into(), json!(sc));
            }
            if let Some(m) = multiplier {
                obj.insert("multiplier".into(), pnumber_to_json(m));
            }
            if let Some(o) = offset {
                obj.insert("offset".into(), pnumber_to_json(o));
            }
            if let Some(sk) = skin {
                obj.insert("skin".into(), json!(sk));
            }
            if !*playable {
                obj.insert("playable".into(), json!(false));
            }
            if let Some(h) = hit {
                if let Some(hj) = hit_to_json(h) {
                    obj.insert("hit".into(), hj);
                }
            }
            if let Some(fb) = feedback_to_json(feedback) {
                obj.insert("feedback".into(), fb);
            }
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }
        NodeKindSpec::Adjustment { range } => {
            if let Some([lo, hi]) = range {
                obj.insert("range".into(), json!([num_json(*lo), num_json(*hi)]));
            }
        }
    }
    Value::Object(obj)
}

fn animator_target_to_json(t: &AnimatorTargetSpec) -> Value {
    let mut obj = Map::new();
    if let Some(ids) = &t.ids {
        obj.insert("ids".into(), json!(ids));
    }
    if let Some(k) = t.kind {
        obj.insert("kind".into(), json!(node_kind_tag_str(k)));
    }
    if let Some(tag) = &t.tag {
        obj.insert("tag".into(), json!(tag));
    }
    if let Some([a, b]) = t.beats {
        obj.insert("beats".into(), json!([beat_to_json(a), beat_to_json(b)]));
    }
    Value::Object(obj)
}

fn animator_selector_to_json(s: &AnimatorSelectorSpec) -> Value {
    json!({
        "op": match s.op {
            SelectorOp::Replace => "replace",
            SelectorOp::Multiply => "multiply",
            SelectorOp::Max => "max",
            SelectorOp::Subtract => "subtract",
        },
        "weight": pnumber_to_json(&s.weight),
    })
}

fn animator_op_to_json(op: &AnimatorOpSpec) -> Value {
    json!({
        "channel": op.channel,
        "op": layer_op_str(op.op),
        "value": typed_prop_to_json(&op.value),
    })
}

fn animator_to_json(a: &AnimatorSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(a.id));
    obj.insert("target".into(), animator_target_to_json(&a.target));
    if a.group_by != AnimatorGroupBy::None {
        obj.insert("groupBy".into(), json!("hitBeat"));
    }
    obj.insert(
        "sample".into(),
        json!(match a.sample {
            AnimatorSample::Member => "member",
            AnimatorSample::PathPoint => "pathPoint",
            AnimatorSample::Cluster => "cluster",
        }),
    );
    if !a.selectors.is_empty() {
        obj.insert(
            "selectors".into(),
            Value::Array(a.selectors.iter().map(animator_selector_to_json).collect()),
        );
    }
    obj.insert(
        "ops".into(),
        Value::Array(a.ops.iter().map(animator_op_to_json).collect()),
    );
    Value::Object(obj)
}

fn event_to_json(e: &EventSpec) -> Value {
    json!({
        "id": e.id,
        "at": time_to_json(e.at),
        "name": e.name,
    })
}

fn gate_to_json(g: &GateSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(g.id));
    obj.insert(
        "region".into(),
        source_to_json(&g.region, &region_lit_to_json, false),
    );
    obj.insert("start".into(), time_to_json(g.start));
    obj.insert("end".into(), time_to_json(g.end));
    if let Some(on) = &g.enabled {
        obj.insert("enabled".into(), source_to_json(on, &|b| json!(b), false));
    }
    obj.insert(
        "deny".into(),
        Value::Array(g.deny.iter().map(|a| json!(a)).collect()),
    );
    if g.release != GateRelease::OnExit {
        obj.insert(
            "release".into(),
            json!(match g.release {
                GateRelease::OnExit => "onExit",
                GateRelease::OnLift => "onLift",
                GateRelease::OnAbsent => "onAbsent",
            }),
        );
    }
    Value::Object(obj)
}

fn cmd_val_to_json(v: &CommandValue) -> Value {
    match v {
        CommandValue::Int(i) => json!(i),
        CommandValue::Bool(b) => json!(b),
        CommandValue::Expr(e) => json!({ "expr": e }),
    }
}

fn hook_cmd_to_json(c: &HookCommandSpec) -> Value {
    match c {
        HookCommandSpec::Set { target, value } => json!({
            "op": "set",
            "target": target,
            "value": cmd_val_to_json(value),
        }),
        HookCommandSpec::Add { target, value } => json!({
            "op": "add",
            "target": target,
            "value": cmd_val_to_json(value),
        }),
        HookCommandSpec::Emit { name } => json!({
            "op": "emit",
            "name": name,
        }),
    }
}

fn hook_to_json(h: &HookSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("id".into(), json!(h.id));
    obj.insert(
        "on".into(),
        json!(match h.on {
            HookTrigger::Judged => "judged",
            HookTrigger::ScoreCrossedUp => "scoreCrossedUp",
        }),
    );
    if let Some(n) = &h.note {
        obj.insert("note".into(), json!(n));
    }
    if let Some(th) = h.threshold {
        obj.insert("threshold".into(), json!(th));
    }
    if let Some(w) = &h.when {
        obj.insert(
            "when".into(),
            match w {
                BoolOrExpr::Bool(b) => json!(b),
                BoolOrExpr::Expr(e) => json!({ "expr": e }),
            },
        );
    }
    if h.once != HookOnce::Event {
        obj.insert("once".into(), json!("run"));
    }
    if h.priority != 0 {
        obj.insert("priority".into(), json!(h.priority));
    }
    obj.insert(
        "do".into(),
        Value::Array(h.commands.iter().map(hook_cmd_to_json).collect()),
    );
    Value::Object(obj)
}

fn rules_to_json(r: &RulesSpec) -> Option<Value> {
    let mut obj = Map::new();
    if !r.gates.is_empty() {
        obj.insert(
            "gates".into(),
            Value::Array(r.gates.iter().map(gate_to_json).collect()),
        );
    }
    if !r.state.is_empty() {
        let mut st: Map<String, Value> = Map::new();
        let sorted: BTreeMap<_, _> = r.state.iter().collect();
        for (k, v) in sorted {
            st.insert(
                k.clone(),
                match v {
                    StateValue::Int(i) => json!(i),
                    StateValue::Bool(b) => json!(b),
                },
            );
        }
        obj.insert("state".into(), Value::Object(st));
    }
    if !r.hooks.is_empty() {
        obj.insert(
            "hooks".into(),
            Value::Array(r.hooks.iter().map(hook_to_json).collect()),
        );
    }
    if let Some(sc) = &r.score {
        obj.insert("score".into(), source_to_json(sc, &|i| json!(i), false));
    }
    if obj.is_empty() {
        None
    } else {
        Some(Value::Object(obj))
    }
}

#[cfg(test)]
mod tests {
    use crate::{compile_project_str, parse_project_str};

    #[test]
    fn roundtrip_all_five_spec_examples() {
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        for name in [
            "basic.json",
            "drag.json",
            "events.json",
            "motion.json",
            "shared.json",
        ] {
            let p = fixtures.join(name);
            let src = std::fs::read_to_string(&p).expect("read fixture");
            let parsed = parse_project_str(&src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
            let serialized = parsed.to_json_pretty().expect("serialize");
            let reparsed = parse_project_str(&serialized)
                .unwrap_or_else(|e| panic!("reparse {name}: {e}\n{serialized}"));
            assert_eq!(parsed, reparsed, "AST mismatch on round-trip for {name}");
            compile_project_str(&serialized).unwrap_or_else(|e| panic!("recompile {name}: {e}"));
        }
    }
}
