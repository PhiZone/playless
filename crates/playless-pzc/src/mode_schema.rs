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
