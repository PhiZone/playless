//! Mode-extensible schema contract for PZC (`format: "pzc/1"`, `mode: "<id>/<major>"`).
//!
//! `playless-pzc` owns the mode-agnostic chart base (stage, timing, assets, `P<T>` channels,
//! expressions, shapes, scene nodes, animators, events, rules engine). Individual game modes
//! (e.g. `playless-mode-phigros`) implement [`PzcModeSchema`] to register their mode spec major
//! versions, supported capabilities (`requires`), HUD slots, hit actions, judge grades, note
//! types, read-only `mode.*` expression variables, and optional `modeConfig` / note extra validation.

use std::collections::BTreeMap;
use std::fmt;

use crate::ast::{Diagnostic, DiagnosticStage, ValueType};

/// Structured `<mode_id>/<major>` mode specification identifier (e.g. `phigros/1`).
///
/// Intentionally uses a single positive integer major revision rather than a crate SemVer or
/// version range: a chart declares the exact mode specification it conforms to, while each reader
/// declares the set of `(format, mode)` specifications it supports.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModeSpecId {
    pub id: String,
    pub major: u32,
}

impl ModeSpecId {
    pub fn new(id: impl Into<String>, major: u32) -> Self {
        Self {
            id: id.into(),
            major,
        }
    }

    /// Strictly parses `<id>/<major>` where `<id>` matches `[a-z][a-z0-9_-]*` and `<major>` is a
    /// positive base-10 integer without leading zeros.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let Some((id, major_str)) = raw.split_once('/') else {
            return Err(format!(
                "invalid mode specifier `{raw}`: expected `<mode_id>/<major>` (e.g. `phigros/1`)"
            ));
        };
        if !is_valid_mode_id(id) {
            return Err(format!(
                "invalid mode id `{id}` in `{raw}`: must match `[a-z][a-z0-9_-]*`"
            ));
        }
        if major_str.is_empty()
            || major_str.starts_with('0')
            || !major_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(format!(
                "invalid mode spec major `{major_str}` in `{raw}`: expected positive integer without leading zeros"
            ));
        }
        let major: u32 = major_str.parse().map_err(|_| {
            format!("mode spec major `{major_str}` in `{raw}` overflows u32")
        })?;
        if major == 0 {
            return Err(format!(
                "mode spec major in `{raw}` must be >= 1"
            ));
        }
        Ok(Self {
            id: id.to_string(),
            major,
        })
    }

    pub fn as_spec_string(&self) -> String {
        format!("{}/{}", self.id, self.major)
    }
}

impl fmt::Display for ModeSpecId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.id, self.major)
    }
}

impl serde::Serialize for ModeSpecId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.as_spec_string())
    }
}

impl<'de> serde::Deserialize<'de> for ModeSpecId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(serde::de::Error::custom)
    }
}

pub fn is_valid_mode_id(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validates a capability identifier inside root `requires[]` (e.g. `phigros.customHitRegion`).
pub fn is_valid_capability_id(s: &str) -> bool {
    if s.is_empty() || s.starts_with('.') || s.ends_with('.') || s.contains("..") {
        return false;
    }
    s.split('.').all(|seg| {
        let mut b = seg.bytes();
        let Some(first) = b.next() else {
            return false;
        };
        first.is_ascii_alphabetic()
            && b.all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModeNoteTypeDoc {
    pub id: &'static str,
    pub requires_until: bool,
    pub description: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModeCapabilityDoc {
    pub id: &'static str,
    pub description: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModeVarDoc {
    pub name: &'static str,
    pub value_type: ValueType,
    pub visual_only: bool,
    pub description: &'static str,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ModeFieldDoc {
    pub name: &'static str,
    pub value_type: &'static str,
    pub required: bool,
    pub default: Option<&'static str>,
    pub description: &'static str,
}

/// Spatial coordinate domain describing how a game mode arranges playable elements.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ModeSpatialDomain {
    /// Playable elements sit along a continuous 1D axis in design units (e.g. a judge line X axis).
    ContinuousAxis { min: f64, max: f64 },
    /// Playable elements occupy discrete indexed lanes (`0..count`).
    DiscreteLanes { count: u32 },
    /// Playable elements occupy an unconstrained 2D design-unit plane.
    Planar2D,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModeNoteTypeDescriptor {
    pub id: String,
    pub requires_until: bool,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModeCapabilityDescriptor {
    pub id: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModeVarDescriptor {
    pub name: String,
    pub value_type: String,
    pub visual_only: bool,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModeFieldDescriptor {
    pub name: String,
    pub value_type: String,
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    pub description: String,
}

/// Serializable domain descriptor exported from a [`PzcModeSchema`] implementation.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModeSchemaDescriptor {
    pub mode_id: String,
    pub supported_majors: Vec<u32>,
    pub spatial_domain: ModeSpatialDomain,
    pub capabilities: Vec<ModeCapabilityDescriptor>,
    pub hud_slots: Vec<String>,
    pub hit_actions: Vec<String>,
    pub judge_grades: Vec<String>,
    pub note_types: Vec<ModeNoteTypeDescriptor>,
    pub mode_readonly_vars: Vec<ModeVarDescriptor>,
    pub accepts_mode_config: bool,
    pub mode_config_fields: Vec<ModeFieldDescriptor>,
    pub note_extra_fields: Vec<ModeFieldDescriptor>,
}

/// Mode-specific schema and metadata contract registered into `playless-pzc`.
pub trait PzcModeSchema {
    /// Mode identifier prefix (e.g. `"phigros"`).
    fn mode_id(&self) -> &'static str;

    /// Supported major revisions for `<mode_id>/<major>` (e.g. `&[1]`).
    fn supported_majors(&self) -> &'static [u32];

    /// Supported opt-in capability gates declared in root `requires[]`.
    fn supported_capabilities(&self) -> &'static [ModeCapabilityDoc];

    /// Allowed `hud.slot` identifiers.
    fn hud_slots(&self) -> &'static [&'static str];

    /// Allowed hit action identifiers for `rules.gates[].deny` and `hit.phases`.
    fn hit_actions(&self) -> &'static [&'static str];

    /// Allowed judgement grade identifiers in expressions (e.g. `Perfect`, `Good`, `Bad`, `Miss`).
    fn judge_grades(&self) -> &'static [&'static str];

    /// Allowed `note.type` identifiers and whether each requires `until`.
    fn note_types(&self) -> &'static [ModeNoteTypeDoc];

    /// Read-only `mode.<name>` expression variables exposed by this mode.
    fn mode_readonly_vars(&self) -> &'static [ModeVarDoc];

    /// Optional documentation of mode-specific `modeConfig` fields (for auto docgen).
    fn mode_config_fields(&self) -> &'static [ModeFieldDoc] {
        &[]
    }

    /// Optional documentation of mode-specific extra fields on `kind: "note"`.
    fn note_extra_fields(&self) -> &'static [ModeFieldDoc] {
        &[]
    }

    /// Whether this mode accepts an optional root `modeConfig` object.
    fn accepts_mode_config(&self) -> bool {
        !self.mode_config_fields().is_empty()
    }

    /// Spatial coordinate domain of playable elements for this mode.
    fn spatial_domain(&self) -> ModeSpatialDomain {
        ModeSpatialDomain::Planar2D
    }

    /// Exports a serializable domain descriptor derived directly from this schema contract.
    fn descriptor(&self) -> ModeSchemaDescriptor {
        ModeSchemaDescriptor {
            mode_id: self.mode_id().to_string(),
            supported_majors: self.supported_majors().to_vec(),
            spatial_domain: self.spatial_domain(),
            capabilities: self
                .supported_capabilities()
                .iter()
                .map(|c| ModeCapabilityDescriptor {
                    id: c.id.to_string(),
                    description: c.description.to_string(),
                })
                .collect(),
            hud_slots: self.hud_slots().iter().map(|s| (*s).to_string()).collect(),
            hit_actions: self
                .hit_actions()
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            judge_grades: self
                .judge_grades()
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            note_types: self
                .note_types()
                .iter()
                .map(|n| ModeNoteTypeDescriptor {
                    id: n.id.to_string(),
                    requires_until: n.requires_until,
                    description: n.description.to_string(),
                })
                .collect(),
            mode_readonly_vars: self
                .mode_readonly_vars()
                .iter()
                .map(|v| ModeVarDescriptor {
                    name: v.name.to_string(),
                    value_type: v.value_type.as_name().to_string(),
                    visual_only: v.visual_only,
                    description: v.description.to_string(),
                })
                .collect(),
            accepts_mode_config: self.accepts_mode_config(),
            mode_config_fields: self
                .mode_config_fields()
                .iter()
                .map(|f| ModeFieldDescriptor {
                    name: f.name.to_string(),
                    value_type: f.value_type.to_string(),
                    required: f.required,
                    default: f.default.map(str::to_string),
                    description: f.description.to_string(),
                })
                .collect(),
            note_extra_fields: self
                .note_extra_fields()
                .iter()
                .map(|f| ModeFieldDescriptor {
                    name: f.name.to_string(),
                    value_type: f.value_type.to_string(),
                    required: f.required,
                    default: f.default.map(str::to_string),
                    description: f.description.to_string(),
                })
                .collect(),
        }
    }

    /// Validates an optional root `modeConfig` JSON value.
    fn validate_mode_config(
        &self,
        _config: &serde_json::Value,
        pointer: &str,
    ) -> Result<(), Diagnostic> {
        Err(Diagnostic::error(
            DiagnosticStage::Structure,
            pointer,
            format!("mode `{}` does not accept `modeConfig`", self.mode_id()),
        ))
    }

    /// Validates any extra mode-specific fields attached to a `kind: "note"` node.
    fn validate_note_extra(
        &self,
        extra: &BTreeMap<String, serde_json::Value>,
        pointer: &str,
    ) -> Result<(), Diagnostic> {
        if let Some((k, _)) = extra.iter().next() {
            return Err(Diagnostic::error(
                DiagnosticStage::Structure,
                format!("{pointer}/{k}"),
                format!(
                    "unknown field `{k}` on note for mode `{}`",
                    self.mode_id()
                ),
            ));
        }
        Ok(())
    }

    fn supports_mode(&self, mode: &ModeSpecId) -> bool {
        mode.id == self.mode_id() && self.supported_majors().contains(&mode.major)
    }

    fn supports_capability(&self, cap: &str) -> bool {
        self.supported_capabilities().iter().any(|c| c.id == cap)
    }

    fn find_note_type(&self, id: &str) -> Option<ModeNoteTypeDoc> {
        self.note_types().iter().copied().find(|n| n.id == id)
    }

    fn find_mode_var(&self, name: &str) -> Option<ModeVarDoc> {
        self.mode_readonly_vars().iter().copied().find(|v| v.name == name)
    }

    fn has_hud_slot(&self, slot: &str) -> bool {
        self.hud_slots().contains(&slot)
    }

    fn has_hit_action(&self, action: &str) -> bool {
        self.hit_actions().contains(&action)
    }

    fn has_judge_grade(&self, grade: &str) -> bool {
        self.judge_grades().contains(&grade)
    }
}

/// Permissive schema for mode-agnostic structural inspection (accepts any valid `<id>/<major>`,
/// non-empty slot/action/grade/note-type names, and arbitrary `modeConfig` / note extra fields).
#[derive(Copy, Clone, Debug, Default)]
pub struct PermissiveModeSchema;

impl PzcModeSchema for PermissiveModeSchema {
    fn mode_id(&self) -> &'static str {
        "*"
    }
    fn supported_majors(&self) -> &'static [u32] {
        &[]
    }
    fn supported_capabilities(&self) -> &'static [ModeCapabilityDoc] {
        &[]
    }
    fn hud_slots(&self) -> &'static [&'static str] {
        &[]
    }
    fn hit_actions(&self) -> &'static [&'static str] {
        &[]
    }
    fn judge_grades(&self) -> &'static [&'static str] {
        &[]
    }
    fn note_types(&self) -> &'static [ModeNoteTypeDoc] {
        &[]
    }
    fn mode_readonly_vars(&self) -> &'static [ModeVarDoc] {
        &[]
    }
    fn validate_mode_config(
        &self,
        _config: &serde_json::Value,
        _pointer: &str,
    ) -> Result<(), Diagnostic> {
        Ok(())
    }
    fn validate_note_extra(
        &self,
        _extra: &BTreeMap<String, serde_json::Value>,
        _pointer: &str,
    ) -> Result<(), Diagnostic> {
        Ok(())
    }
    fn supports_mode(&self, _mode: &ModeSpecId) -> bool {
        true
    }
    fn supports_capability(&self, _cap: &str) -> bool {
        true
    }
    fn find_note_type(&self, id: &str) -> Option<ModeNoteTypeDoc> {
        if id.is_empty() {
            return None;
        }
        // Only hold-like notes require until in permissive mode; otherwise allow optional until.
        Some(ModeNoteTypeDoc {
            id: "note",
            requires_until: false,
            description: "Generic mode note",
        })
    }
    fn find_mode_var(&self, _name: &str) -> Option<ModeVarDoc> {
        Some(ModeVarDoc {
            name: "*",
            value_type: ValueType::Color,
            visual_only: true,
            description: "Generic mode variable",
        })
    }
    fn has_hud_slot(&self, slot: &str) -> bool {
        !slot.is_empty()
    }
    fn has_hit_action(&self, action: &str) -> bool {
        !action.is_empty()
    }
    fn has_judge_grade(&self, grade: &str) -> bool {
        !grade.is_empty()
    }
}
