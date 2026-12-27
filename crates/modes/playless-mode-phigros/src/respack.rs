use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use playless_assets::{
    AssetArchive, AssetError, DEFAULT_FONT_TTF, TextureData, runtime_cjk_fallback_font,
    with_default_cjk_fallback,
};
use playless_draw::TextureId;
use playless_mode_api::ModeError;
use serde::Deserialize;

/// Phigros-specific texture slot assignments layered atop opaque `playless_draw::TextureId`.
pub struct PhigrosTextureSlots;

impl PhigrosTextureSlots {
    pub const LINE: TextureId = TextureId(1);
    pub const TAP: TextureId = TextureId(2);
    pub const TAP_HL: TextureId = TextureId(3);
    pub const DRAG: TextureId = TextureId(4);
    pub const DRAG_HL: TextureId = TextureId(5);
    pub const FLICK: TextureId = TextureId(6);
    pub const FLICK_HL: TextureId = TextureId(7);
    pub const HOLD_HEAD: TextureId = TextureId(8);
    pub const HOLD_HEAD_HL: TextureId = TextureId(9);
    pub const HOLD_BODY: TextureId = TextureId(10);
    pub const HOLD_BODY_HL: TextureId = TextureId(11);
    pub const HOLD_TAIL: TextureId = TextureId(12);
    pub const HOLD_TAIL_HL: TextureId = TextureId(13);
    pub const HIT_EFFECTS: TextureId = TextureId(14);
    pub const BACKGROUND: TextureId = TextureId(15);
    pub const BACKGROUND_OUTER: TextureId = TextureId(16);
    pub const ARTWORK: TextureId = TextureId(17);
    pub const CUSTOM_LINE_BASE: u32 = 100;
    pub const VIDEO_BASE: u32 = 10_000;
    pub const CUSTOM_FONT_BASE: u32 = 10;
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParticleStyle {
    Circle,
    Square,
    Polygon(Vec<[f32; 2]>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct HitEffectsConfig {
    pub sheet_w: u32,
    pub sheet_h: u32,
    pub frame_w: u32,
    pub frame_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub frame_count: u32,
    pub frame_rate: f32,
    pub color_perfect: [f32; 4],
    pub color_good: [f32; 4],
    pub scale: f32,
    pub rotate: bool,
    pub tinted: bool,
    pub particle_count: u32,
    pub particle_style: ParticleStyle,
}

impl Default for HitEffectsConfig {
    fn default() -> Self {
        Self {
            sheet_w: 3000,
            sheet_h: 3027,
            frame_w: 375,
            frame_h: 378,
            cols: 8,
            rows: 8,
            frame_count: 64,
            frame_rate: 128.0,
            color_perfect: [1.0, 236.0 / 255.0, 159.0 / 255.0, 225.0 / 255.0],
            color_good: [180.0 / 255.0, 225.0 / 255.0, 1.0, 235.0 / 255.0],
            scale: 1.0,
            rotate: false,
            tinted: true,
            particle_count: 5,
            particle_style: ParticleStyle::Circle,
        }
    }
}

impl HitEffectsConfig {
    #[inline]
    pub fn duration_sec(&self) -> f32 {
        (self.frame_count.max(1) as f32) / self.frame_rate.max(1.0)
    }

    #[inline]
    pub fn frame_uv(&self, frame_idx: u32) -> [f32; 4] {
        let total = self.frame_count.max(1);
        let idx = frame_idx.min(total - 1);
        let cols = self.cols.max(1);
        let col = idx % cols;
        let row = idx / cols;
        let sw = self.sheet_w.max(1) as f32;
        let sh = self.sheet_h.max(1) as f32;
        let fw = self.frame_w as f32;
        let fh = self.frame_h as f32;
        [
            (col as f32 * fw) / sw,
            (row as f32 * fh) / sh,
            ((col + 1) as f32 * fw) / sw,
            ((row + 1) as f32 * fh) / sh,
        ]
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HoldSkinOptions {
    pub body_repeat: bool,
    pub compact: bool,
    pub keep_head: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NoteTexDims {
    pub w: f32,
    pub h: f32,
}

impl NoteTexDims {
    #[inline]
    pub const fn new(w: f32, h: f32) -> Self {
        Self { w, h }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhigrosSkinMetrics {
    pub tap_w: f32,
    pub tap: NoteTexDims,
    pub tap_hl: NoteTexDims,
    pub drag: NoteTexDims,
    pub drag_hl: NoteTexDims,
    pub flick: NoteTexDims,
    pub flick_hl: NoteTexDims,
    pub hold_head: NoteTexDims,
    pub hold_head_hl: NoteTexDims,
    pub hold_body: NoteTexDims,
    pub hold_body_hl: NoteTexDims,
    pub hold_tail: NoteTexDims,
    pub hold_tail_hl: NoteTexDims,
    pub hit_effects: HitEffectsConfig,
    pub hold_options: HoldSkinOptions,
}

impl Default for PhigrosSkinMetrics {
    fn default() -> Self {
        Self {
            tap_w: 1000.0,
            tap: NoteTexDims::new(1000.0, 167.0),
            tap_hl: NoteTexDims::new(1300.0, 400.0),
            drag: NoteTexDims::new(1000.0, 117.0),
            drag_hl: NoteTexDims::new(1300.0, 350.0),
            flick: NoteTexDims::new(1000.0, 238.0),
            flick_hl: NoteTexDims::new(1300.0, 538.0),
            hold_head: NoteTexDims::new(1000.0, 50.0),
            hold_head_hl: NoteTexDims::new(1300.0, 200.0),
            hold_body: NoteTexDims::new(1000.0, 900.0),
            hold_body_hl: NoteTexDims::new(1300.0, 900.0),
            hold_tail: NoteTexDims::new(1000.0, 50.0),
            hold_tail_hl: NoteTexDims::new(1300.0, 200.0),
            hit_effects: HitEffectsConfig::default(),
            hold_options: HoldSkinOptions::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ResourcePackMeta {
    pub name: String,
    pub author: String,
    pub description: String,
    pub thumbnail: Option<TextureData>,
}

#[derive(Clone, Debug)]
pub struct EndingMusicAsset {
    pub level_type: u8,
    pub beats: f64,
    pub bpm: f64,
    pub filename: String,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct PhigrosFontAssets {
    pub ttf_faces: Vec<Vec<u8>>,
    pub named_ttf_fonts: Vec<(String, Vec<u8>)>,
}

#[derive(Clone, Debug)]
pub struct PhigrosHitsounds {
    pub tap: (String, Vec<u8>),
    pub drag: (String, Vec<u8>),
    pub flick: (String, Vec<u8>),
}

/// Complete Phigros resource pack supporting PhiZone (`_META.json`) and Phira (`info.yml`) packs,
/// with entry-by-entry fallback to the embedded `PhiZone/player` (`MPL-2.0`) default pack.
#[derive(Clone, Debug)]
pub struct PhigrosResourcePack {
    pub meta: ResourcePackMeta,
    pub textures: HashMap<TextureId, TextureData>,
    pub hitsounds: PhigrosHitsounds,
    pub hit_effects: HitEffectsConfig,
    pub hold_options: HoldSkinOptions,
    pub fonts: PhigrosFontAssets,
    pub ending_grades: HashMap<String, TextureData>,
    pub ending_music: Vec<EndingMusicAsset>,
}

fn solid_rgba(width: u32, height: u32, rgba: [u8; 4]) -> TextureData {
    let mut buf = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for _ in 0..(width * height) {
        buf.extend_from_slice(&rgba);
    }
    TextureData {
        width,
        height,
        rgba: buf,
    }
}

/// Generates a minimal valid 16-bit PCM mono WAV click (44.1 kHz, ~18 ms) for zero-asset fallback.
fn minimal_click_wav(freq_hz: f32) -> Vec<u8> {
    let sr = 44_100u32;
    let samples = (sr / 55) as usize;
    let data_bytes = (samples * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        let t = i as f32 / sr as f32;
        let env = (1.0 - i as f32 / samples as f32).powi(2);
        let s = ((t * freq_hz * core::f32::consts::TAU).sin() * env * 12_000.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

impl PhigrosResourcePack {
    pub const OUTFIT_TTF: &'static [u8] = DEFAULT_FONT_TTF;

    pub fn default_skin_metrics() -> PhigrosSkinMetrics {
        PhigrosSkinMetrics::default()
    }

    /// Zero-asset procedural fallback resource pack (no embedded PNG/WAV/CJK font binaries).
    ///
    /// Suitable for unit tests, headless validation, or hosts before an external resource pack
    /// is loaded via [`Self::from_path`], [`Self::from_zip_bytes`], or [`Self::from_default_pack_dir`].
    pub fn minimal_fallback() -> Self {
        let mut textures = HashMap::new();
        textures.insert(PhigrosTextureSlots::LINE, solid_rgba(64, 4, [255, 255, 255, 255]));
        textures.insert(PhigrosTextureSlots::TAP, solid_rgba(64, 10, [10, 195, 255, 255]));
        textures.insert(PhigrosTextureSlots::TAP_HL, solid_rgba(64, 10, [255, 232, 110, 255]));
        textures.insert(PhigrosTextureSlots::DRAG, solid_rgba(64, 10, [245, 215, 70, 255]));
        textures.insert(PhigrosTextureSlots::DRAG_HL, solid_rgba(64, 10, [255, 240, 150, 255]));
        textures.insert(PhigrosTextureSlots::FLICK, solid_rgba(64, 10, [255, 75, 115, 255]));
        textures.insert(PhigrosTextureSlots::FLICK_HL, solid_rgba(64, 10, [255, 195, 120, 255]));
        textures.insert(PhigrosTextureSlots::HOLD_HEAD, solid_rgba(64, 8, [10, 195, 255, 255]));
        textures.insert(PhigrosTextureSlots::HOLD_HEAD_HL, solid_rgba(64, 8, [255, 232, 110, 255]));
        textures.insert(PhigrosTextureSlots::HOLD_BODY, solid_rgba(64, 32, [10, 195, 255, 210]));
        textures.insert(PhigrosTextureSlots::HOLD_BODY_HL, solid_rgba(64, 32, [255, 232, 110, 210]));
        textures.insert(PhigrosTextureSlots::HOLD_TAIL, solid_rgba(64, 8, [10, 195, 255, 255]));
        textures.insert(PhigrosTextureSlots::HOLD_TAIL_HL, solid_rgba(64, 8, [255, 232, 110, 255]));
        textures.insert(PhigrosTextureSlots::HIT_EFFECTS, solid_rgba(64, 64, [255, 245, 190, 220]));

        let mut ttf_faces = vec![Self::OUTFIT_TTF.to_vec()];
        let mut named_ttf_fonts = vec![("Outfit".to_string(), Self::OUTFIT_TTF.to_vec())];
        if let Some(cjk) = runtime_cjk_fallback_font() {
            ttf_faces.push(cjk.clone());
            named_ttf_fonts.push(("NotoSansSC".to_string(), cjk));
        }

        Self {
            meta: ResourcePackMeta {
                name: "Minimal Fallback".to_string(),
                author: "PhiZone/playless".to_string(),
                description: "Procedural fallback resource pack (external skin not loaded)"
                    .to_string(),
                thumbnail: None,
            },
            textures,
            hitsounds: PhigrosHitsounds {
                tap: ("Tap.wav".to_string(), minimal_click_wav(1200.0)),
                drag: ("Drag.wav".to_string(), minimal_click_wav(1800.0)),
                flick: ("Flick.wav".to_string(), minimal_click_wav(2400.0)),
            },
            hit_effects: HitEffectsConfig {
                sheet_w: 64,
                sheet_h: 64,
                frame_w: 8,
                frame_h: 8,
                ..HitEffectsConfig::default()
            },
            hold_options: HoldSkinOptions::default(),
            fonts: PhigrosFontAssets {
                ttf_faces,
                named_ttf_fonts,
            },
            ending_grades: HashMap::new(),
            ending_music: Vec::new(),
        }
    }

    /// Loads an external default pack directory (matching `assets/respacks/phigros` layout) and
    /// registers any sibling or shared CJK fallback fonts into `playless-assets`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_default_pack_dir(dir: &Path) -> Result<Self, ModeError> {
        let read_tex = |rel: &str| -> Result<TextureData, ModeError> {
            let p = dir.join(rel);
            let bytes = std::fs::read(&p)
                .map_err(|e| ModeError(format!("failed to read `{}`: {e}", p.display())))?;
            TextureData::from_image_bytes(&bytes).map_err(|e| ModeError(e.0))
        };

        let mut textures = HashMap::new();
        for (slot, rel) in [
            (PhigrosTextureSlots::LINE, "line.png"),
            (PhigrosTextureSlots::TAP, "notes/Tap.png"),
            (PhigrosTextureSlots::TAP_HL, "notes/TapHL.png"),
            (PhigrosTextureSlots::DRAG, "notes/Drag.png"),
            (PhigrosTextureSlots::DRAG_HL, "notes/DragHL.png"),
            (PhigrosTextureSlots::FLICK, "notes/Flick.png"),
            (PhigrosTextureSlots::FLICK_HL, "notes/FlickHL.png"),
            (PhigrosTextureSlots::HOLD_HEAD, "notes/HoldHead.png"),
            (PhigrosTextureSlots::HOLD_HEAD_HL, "notes/HoldHeadHL.png"),
            (PhigrosTextureSlots::HOLD_BODY, "notes/HoldBody.png"),
            (PhigrosTextureSlots::HOLD_BODY_HL, "notes/HoldBodyHL.png"),
            (PhigrosTextureSlots::HOLD_TAIL, "notes/HoldTail.png"),
            (PhigrosTextureSlots::HOLD_TAIL_HL, "notes/HoldTailHL.png"),
            (PhigrosTextureSlots::HIT_EFFECTS, "HitEffects.png"),
        ] {
            textures.insert(slot, read_tex(rel)?);
        }

        let mut ending_grades = HashMap::new();
        for name in ["Phi", "V-FC", "V", "S", "A", "B", "C", "F"] {
            let p = dir.join("ending").join(format!("{name}.png"));
            if let Ok(bytes) = std::fs::read(&p)
                && let Ok(tex) = TextureData::from_image_bytes(&bytes)
            {
                ending_grades.insert(name.to_lowercase(), tex);
            }
        }

        let mut ending_music = Vec::new();
        for i in 0..5u8 {
            let filename = format!("LevelOver{i}.ogg");
            let p = dir.join("ending").join(&filename);
            if let Ok(bytes) = std::fs::read(&p) {
                ending_music.push(EndingMusicAsset {
                    level_type: i,
                    beats: 64.,
                    bpm: 140.,
                    filename,
                    bytes,
                });
            }
        }

        let read_sound = |rel: &str, freq: f32| -> Vec<u8> {
            std::fs::read(dir.join(rel)).unwrap_or_else(|_| minimal_click_wav(freq))
        };

        let mut font_dirs = vec![dir.join("fonts")];
        if let Some(shared_fonts) = dir.parent().and_then(|p| p.parent()).map(|p| p.join("fonts")) {
            font_dirs.push(shared_fonts);
        }
        if let Ok(env_fonts) = std::env::var("PLAYLESS_FONTS_DIR")
            && !env_fonts.trim().is_empty()
        {
            font_dirs.insert(0, std::path::PathBuf::from(env_fonts));
        }
        for fonts_dir in &font_dirs {
            if playless_assets::load_runtime_cjk_fonts_from_dir(fonts_dir) > 0 {
                break;
            }
        }

        let outfit = font_dirs
            .iter()
            .find_map(|d| std::fs::read(d.join("Outfit.ttf")).ok())
            .unwrap_or_else(|| Self::OUTFIT_TTF.to_vec());
        let mut ttf_faces = vec![outfit.clone()];
        let mut named_ttf_fonts = vec![("Outfit".to_string(), outfit)];
        if let Some(cjk) = runtime_cjk_fallback_font() {
            ttf_faces.push(cjk.clone());
            named_ttf_fonts.push(("NotoSansSC".to_string(), cjk));
        }

        Ok(Self {
            meta: ResourcePackMeta {
                name: "Default".to_string(),
                author: "PhiZone/player".to_string(),
                description: "Default PhiZone Player resource pack".to_string(),
                thumbnail: None,
            },
            textures,
            hitsounds: PhigrosHitsounds {
                tap: ("Tap.wav".to_string(), read_sound("hitsounds/Tap.wav", 1200.0)),
                drag: ("Drag.wav".to_string(), read_sound("hitsounds/Drag.wav", 1800.0)),
                flick: ("Flick.wav".to_string(), read_sound("hitsounds/Flick.wav", 2400.0)),
            },
            hit_effects: HitEffectsConfig::default(),
            hold_options: HoldSkinOptions::default(),
            fonts: PhigrosFontAssets {
                ttf_faces,
                named_ttf_fonts,
            },
            ending_grades,
            ending_music,
        })
    }

    /// Loads the default resource pack from `PLAYLESS_DEFAULT_PACK` (if set) or an external
    /// `assets/respacks/phigros` directory on native targets, falling back cleanly to
    /// [`Self::minimal_fallback`] when no external pack is present (and on `wasm32`).
    pub fn default_pack() -> Result<Self, ModeError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Ok(env_path) = std::env::var("PLAYLESS_DEFAULT_PACK") {
                let p = Path::new(&env_path);
                if p.is_file() {
                    return Self::from_path(p);
                }
                if p.is_dir() {
                    if p.join("_META.json").is_file() || p.join("info.yml").is_file() {
                        return Self::from_path(p);
                    }
                    return Self::from_default_pack_dir(p);
                }
            }
            let manifest_assets = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("..")
                .join("assets");
            for candidate in [
                std::path::PathBuf::from("assets/respacks/phigros"),
                manifest_assets.join("respacks").join("phigros"),
                std::path::PathBuf::from("assets/default_pack"),
            ] {
                if candidate.join("line.png").is_file() {
                    return Self::from_default_pack_dir(&candidate);
                }
            }
        }
        Ok(Self::minimal_fallback())
    }

    pub fn grade_texture(&self, rank: crate::rules::ResultRank) -> Option<&TextureData> {
        let candidates: &[&str] = match rank {
            crate::rules::ResultRank::Phi => &["phi", "ap"],
            crate::rules::ResultRank::Fc => &["v-fc", "fc"],
            crate::rules::ResultRank::V => &["v"],
            crate::rules::ResultRank::S => &["s"],
            crate::rules::ResultRank::A => &["a"],
            crate::rules::ResultRank::B => &["b"],
            crate::rules::ResultRank::C => &["c"],
            crate::rules::ResultRank::F => &["f"],
        };
        for cand in candidates {
            for (k, tex) in &self.ending_grades {
                if k.trim().eq_ignore_ascii_case(cand) {
                    return Some(tex);
                }
            }
        }
        None
    }

    pub fn ending_audio(&self, level: &str) -> Option<&EndingMusicAsset> {
        let prefix = level
            .trim_start()
            .split(|c: char| !c.is_ascii_alphabetic())
            .next()
            .unwrap_or_default();
        let difficulty = match prefix.to_ascii_lowercase().as_str() {
            "ez" | "easy" => 0,
            "hd" | "hard" => 1,
            "at" | "another" => 3,
            "sp" | "special" => 4,
            _ => 2,
        };
        self.ending_music
            .iter()
            .find(|m| m.level_type == difficulty)
            .or_else(|| self.ending_music.iter().find(|m| m.level_type == 2))
            .or_else(|| self.ending_music.first())
    }

    pub fn from_zip_bytes(bytes: &[u8]) -> Result<Self, ModeError> {
        let archive = AssetArchive::from_zip_bytes(bytes).map_err(|e| ModeError(e.0))?;
        Self::from_archive(&archive)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_path(path: &Path) -> Result<Self, ModeError> {
        let archive = AssetArchive::from_path(path).map_err(|e| ModeError(e.0))?;
        Self::from_archive(&archive)
    }

    pub fn from_archive(archive: &AssetArchive) -> Result<Self, ModeError> {
        if let Some(Ok(meta_str)) = archive.read_string("_META.json")
            && let Ok(meta) = serde_json::from_str::<PhiZoneMetaRaw>(&meta_str)
            && !meta.name.is_empty()
        {
            return Self::load_phizone_archive(archive, meta);
        }

        for json_path in archive.find_by_ext(".json") {
            if let Some(Ok(content)) = archive.read_string(json_path)
                && let Ok(meta) = serde_json::from_str::<PhiZoneMetaRaw>(&content)
                && !meta.name.is_empty()
                && (!meta.note_skins.is_empty() || !meta.fonts.is_empty())
            {
                return Self::load_phizone_archive(archive, meta);
            }
        }

        if let Some(Ok(yml_str)) = archive.read_string("info.yml") {
            return Self::load_phira_archive(archive, &yml_str);
        }
        for yml_path in archive.find_by_ext(".yml") {
            if let Some(Ok(yml_str)) = archive.read_string(yml_path)
                && yml_str.contains("holdAtlas")
            {
                return Self::load_phira_archive(archive, &yml_str);
            }
        }

        if archive.read_bytes("line.png").is_some()
            && archive.read_bytes("notes/Tap.png").is_some()
        {
            return Self::load_default_layout_archive(archive);
        }

        Err(ModeError(
            "resource pack archive does not contain a valid PhiZone `_META.json`, Phira `info.yml`, or default pack layout"
                .to_string(),
        ))
    }

    fn load_default_layout_archive(archive: &AssetArchive) -> Result<Self, ModeError> {
        let read_tex = |rel: &str| -> Result<TextureData, ModeError> {
            let bytes = archive
                .read_bytes(rel)
                .ok_or_else(|| ModeError(format!("missing default pack asset `{rel}`")))?;
            TextureData::from_image_bytes(bytes).map_err(|e| ModeError(e.0))
        };

        let mut textures = HashMap::new();
        for (slot, rel) in [
            (PhigrosTextureSlots::LINE, "line.png"),
            (PhigrosTextureSlots::TAP, "notes/Tap.png"),
            (PhigrosTextureSlots::TAP_HL, "notes/TapHL.png"),
            (PhigrosTextureSlots::DRAG, "notes/Drag.png"),
            (PhigrosTextureSlots::DRAG_HL, "notes/DragHL.png"),
            (PhigrosTextureSlots::FLICK, "notes/Flick.png"),
            (PhigrosTextureSlots::FLICK_HL, "notes/FlickHL.png"),
            (PhigrosTextureSlots::HOLD_HEAD, "notes/HoldHead.png"),
            (PhigrosTextureSlots::HOLD_HEAD_HL, "notes/HoldHeadHL.png"),
            (PhigrosTextureSlots::HOLD_BODY, "notes/HoldBody.png"),
            (PhigrosTextureSlots::HOLD_BODY_HL, "notes/HoldBodyHL.png"),
            (PhigrosTextureSlots::HOLD_TAIL, "notes/HoldTail.png"),
            (PhigrosTextureSlots::HOLD_TAIL_HL, "notes/HoldTailHL.png"),
            (PhigrosTextureSlots::HIT_EFFECTS, "HitEffects.png"),
        ] {
            textures.insert(slot, read_tex(rel)?);
        }

        let mut ending_grades = HashMap::new();
        for name in ["Phi", "V-FC", "V", "S", "A", "B", "C", "F"] {
            if let Some(bytes) = archive.read_bytes(&format!("ending/{name}.png"))
                && let Ok(tex) = TextureData::from_image_bytes(bytes)
            {
                ending_grades.insert(name.to_lowercase(), tex);
            }
        }

        let mut ending_music = Vec::new();
        for i in 0..5u8 {
            let filename = format!("LevelOver{i}.ogg");
            if let Some(bytes) = archive.read_bytes(&format!("ending/{filename}")) {
                ending_music.push(EndingMusicAsset {
                    level_type: i,
                    beats: 64.,
                    bpm: 140.,
                    filename,
                    bytes: bytes.to_vec(),
                });
            }
        }

        let read_sound = |rel: &str, freq: f32| -> Vec<u8> {
            archive
                .read_bytes(rel)
                .map(|b| b.to_vec())
                .unwrap_or_else(|| minimal_click_wav(freq))
        };

        let outfit = archive
            .read_bytes("fonts/Outfit.ttf")
            .map(|b| b.to_vec())
            .unwrap_or_else(|| Self::OUTFIT_TTF.to_vec());
        let mut ttf_faces = vec![outfit.clone()];
        let mut named_ttf_fonts = vec![("Outfit".to_string(), outfit)];
        if let Some(cjk) = runtime_cjk_fallback_font() {
            ttf_faces.push(cjk.clone());
            named_ttf_fonts.push(("NotoSansSC".to_string(), cjk));
        }

        Ok(Self {
            meta: ResourcePackMeta {
                name: "Default".to_string(),
                author: "PhiZone/player".to_string(),
                description: "Default PhiZone Player resource pack".to_string(),
                thumbnail: None,
            },
            textures,
            hitsounds: PhigrosHitsounds {
                tap: ("Tap.wav".to_string(), read_sound("hitsounds/Tap.wav", 1200.0)),
                drag: ("Drag.wav".to_string(), read_sound("hitsounds/Drag.wav", 1800.0)),
                flick: ("Flick.wav".to_string(), read_sound("hitsounds/Flick.wav", 2400.0)),
            },
            hit_effects: HitEffectsConfig::default(),
            hold_options: HoldSkinOptions::default(),
            fonts: PhigrosFontAssets {
                ttf_faces,
                named_ttf_fonts,
            },
            ending_grades,
            ending_music,
        })
    }

    pub fn skin_metrics(&self) -> PhigrosSkinMetrics {
        let dims = |id: TextureId, fallback: (f32, f32)| -> NoteTexDims {
            self.textures
                .get(&id)
                .map_or(NoteTexDims::new(fallback.0, fallback.1), |t| {
                    NoteTexDims::new(t.width as f32, t.height as f32)
                })
        };
        let tap = dims(PhigrosTextureSlots::TAP, (1000.0, 167.0));
        PhigrosSkinMetrics {
            tap_w: tap.w.max(1.0),
            tap,
            tap_hl: dims(PhigrosTextureSlots::TAP_HL, (1300.0, 400.0)),
            drag: dims(PhigrosTextureSlots::DRAG, (1000.0, 117.0)),
            drag_hl: dims(PhigrosTextureSlots::DRAG_HL, (1300.0, 350.0)),
            flick: dims(PhigrosTextureSlots::FLICK, (1000.0, 238.0)),
            flick_hl: dims(PhigrosTextureSlots::FLICK_HL, (1300.0, 538.0)),
            hold_head: dims(PhigrosTextureSlots::HOLD_HEAD, (1000.0, 50.0)),
            hold_head_hl: dims(PhigrosTextureSlots::HOLD_HEAD_HL, (1300.0, 200.0)),
            hold_body: dims(PhigrosTextureSlots::HOLD_BODY, (1000.0, 900.0)),
            hold_body_hl: dims(PhigrosTextureSlots::HOLD_BODY_HL, (1300.0, 900.0)),
            hold_tail: dims(PhigrosTextureSlots::HOLD_TAIL, (1000.0, 50.0)),
            hold_tail_hl: dims(PhigrosTextureSlots::HOLD_TAIL_HL, (1300.0, 200.0)),
            hit_effects: self.hit_effects.clone(),
            hold_options: self.hold_options,
        }
    }

    fn load_phizone_archive(
        archive: &AssetArchive,
        meta: PhiZoneMetaRaw,
    ) -> Result<Self, ModeError> {
        let mut pack = Self::default_pack()?;
        pack.meta.name = meta.name;
        pack.meta.author = meta.author;
        pack.meta.description = meta.description.unwrap_or_default();
        if let Some(thumb) = meta.thumbnail.as_deref()
            && let Some(bytes) = archive.read_bytes(thumb)
        {
            pack.meta.thumbnail = TextureData::from_image_bytes(bytes).ok();
        }

        for skin in &meta.note_skins {
            if let Some(slot) = map_phizone_skin_slot(&skin.name)
                && let Some(bytes) = archive.read_bytes(&skin.file)
            {
                let tex = TextureData::from_image_bytes(bytes).map_err(|e| {
                    ModeError(format!("failed to decode skin `{}`: {e}", skin.file))
                })?;
                pack.textures.insert(slot, tex);
            }
        }

        if let Some(line_bytes) = archive.read_bytes("line.png")
            && let Ok(tex) = TextureData::from_image_bytes(line_bytes)
        {
            pack.textures.insert(PhigrosTextureSlots::LINE, tex);
        }

        for hs in &meta.hit_sounds {
            if let Some((canonical, bytes)) = archive.read_bytes_with_path(&hs.file) {
                match hs.name.as_str() {
                    "Tap" => pack.hitsounds.tap = (canonical.to_string(), bytes.to_vec()),
                    "Drag" => pack.hitsounds.drag = (canonical.to_string(), bytes.to_vec()),
                    "Flick" => pack.hitsounds.flick = (canonical.to_string(), bytes.to_vec()),
                    _ => {}
                }
            }
        }

        if let Some(he) = &meta.hit_effects {
            let tex = if let Some(bytes) = archive.read_bytes(&he.sprite_sheet) {
                let decoded = TextureData::from_image_bytes(bytes).map_err(|e| {
                    ModeError(format!(
                        "failed to decode hitEffects `{}`: {e}",
                        he.sprite_sheet
                    ))
                })?;
                pack.textures
                    .insert(PhigrosTextureSlots::HIT_EFFECTS, decoded.clone());
                decoded
            } else {
                pack.textures[&PhigrosTextureSlots::HIT_EFFECTS].clone()
            };

            let fw = he.frame_width.max(1);
            let fh = he.frame_height.max(1);
            let cols = (tex.width / fw).max(1);
            let rows = (tex.height / fh).max(1);
            pack.hit_effects.sheet_w = tex.width;
            pack.hit_effects.sheet_h = tex.height;
            pack.hit_effects.frame_w = fw;
            pack.hit_effects.frame_h = fh;
            pack.hit_effects.cols = cols;
            pack.hit_effects.rows = rows;
            pack.hit_effects.frame_count = cols * rows;
            pack.hit_effects.frame_rate = he.frame_rate.max(1.0);
            if let Some(c) = he.color_perfect {
                pack.hit_effects.color_perfect = rgba_u8_to_f32(c);
            }
            if let Some(c) = he.color_good {
                pack.hit_effects.color_good = rgba_u8_to_f32(c);
            }
            if let Some(scale) = he.scale {
                pack.hit_effects.scale = scale.max(0.01);
            }
            if let Some(rotate) = he.rotate {
                pack.hit_effects.rotate = rotate;
            }
            if let Some(tinted) = he.tinted {
                pack.hit_effects.tinted = tinted;
            }
            if let Some(p) = &he.particle {
                pack.hit_effects.particle_count = p.count;
                pack.hit_effects.particle_style = match p.style.as_str() {
                    "square" => ParticleStyle::Square,
                    "polygon" => ParticleStyle::Polygon(p.points.clone().unwrap_or_default()),
                    _ => ParticleStyle::Circle,
                };
            }
        }

        if let Some(opts) = &meta.options {
            pack.hold_options = HoldSkinOptions {
                body_repeat: opts.hold_body_repeat.unwrap_or(false),
                compact: opts.hold_compact.unwrap_or(false),
                keep_head: opts.hold_keep_head.unwrap_or(false),
            };
        }

        if let Some(ending) = &meta.ending {
            for g in &ending.grades {
                if let Some(bytes) = archive.read_bytes(&g.file)
                    && let Ok(tex) = TextureData::from_image_bytes(bytes)
                {
                    let key = match g.name.trim().to_ascii_lowercase().as_str() {
                        "ap" => "phi".into(),
                        "fc" => "v-fc".into(),
                        other => other.to_string(),
                    };
                    pack.ending_grades.insert(key, tex);
                }
            }
            for m in &ending.music {
                if let Some((canonical, bytes)) = archive.read_bytes_with_path(&m.file) {
                    pack.ending_music
                        .retain(|clip| clip.level_type != m.level_type);
                    pack.ending_music.push(EndingMusicAsset {
                        level_type: m.level_type,
                        beats: m.beats,
                        bpm: m.bpm,
                        filename: canonical.to_string(),
                        bytes: bytes.to_vec(),
                    });
                }
            }
        }

        let mut ttf_faces = Vec::new();
        let mut named_ttf_fonts = Vec::new();
        for f in &meta.fonts {
            if let Some(file) = f.file.as_deref()
                && let Some(bytes) = archive.read_bytes(file)
            {
                let font_name = if !f.name.trim().is_empty() {
                    f.name.trim().to_string()
                } else {
                    file.rsplit('/').next().unwrap_or(file).to_string()
                };
                named_ttf_fonts.push((font_name, bytes.to_vec()));
                ttf_faces.push(bytes.to_vec());
            }
        }
        if !ttf_faces.is_empty() {
            pack.fonts.ttf_faces = with_default_cjk_fallback(ttf_faces);
            pack.fonts.named_ttf_fonts = named_ttf_fonts;
        }

        Ok(pack)
    }

    fn load_phira_archive(archive: &AssetArchive, yml_str: &str) -> Result<Self, ModeError> {
        let info: PhiraRespackRaw = serde_yml::from_str(yml_str)
            .map_err(|e| ModeError(format!("invalid Phira `info.yml`: {e}")))?;

        let mut pack = Self::default_pack()?;
        pack.meta.name = info.name;
        pack.meta.author = info.author;
        pack.meta.description = info.description;

        let plain_map = [
            ("click.png", PhigrosTextureSlots::TAP),
            ("click_mh.png", PhigrosTextureSlots::TAP_HL),
            ("drag.png", PhigrosTextureSlots::DRAG),
            ("drag_mh.png", PhigrosTextureSlots::DRAG_HL),
            ("flick.png", PhigrosTextureSlots::FLICK),
            ("flick_mh.png", PhigrosTextureSlots::FLICK_HL),
        ];
        for (file, slot) in plain_map {
            if let Some(bytes) = archive.read_bytes(file) {
                let tex = TextureData::from_image_bytes(bytes)
                    .map_err(|e| ModeError(format!("failed to decode Phira `{file}`: {e}")))?;
                pack.textures.insert(slot, tex);
            }
        }

        if let Some(hold_bytes) = archive.read_bytes("hold.png") {
            let hold_tex = TextureData::from_image_bytes(hold_bytes)
                .map_err(|e| ModeError(format!("failed to decode Phira `hold.png`: {e}")))?;
            slice_phira_hold(
                &hold_tex,
                info.hold_atlas,
                PhigrosTextureSlots::HOLD_TAIL,
                PhigrosTextureSlots::HOLD_BODY,
                PhigrosTextureSlots::HOLD_HEAD,
                &mut pack.textures,
            )?;
        }
        if let Some(hold_mh_bytes) = archive.read_bytes("hold_mh.png") {
            let hold_mh_tex = TextureData::from_image_bytes(hold_mh_bytes)
                .map_err(|e| ModeError(format!("failed to decode Phira `hold_mh.png`: {e}")))?;
            slice_phira_hold(
                &hold_mh_tex,
                info.hold_atlas_mh,
                PhigrosTextureSlots::HOLD_TAIL_HL,
                PhigrosTextureSlots::HOLD_BODY_HL,
                PhigrosTextureSlots::HOLD_HEAD_HL,
                &mut pack.textures,
            )?;
        }

        if let Some(fx_bytes) = archive.read_bytes("hit_fx.png") {
            let fx_tex = TextureData::from_image_bytes(fx_bytes)
                .map_err(|e| ModeError(format!("failed to decode Phira `hit_fx.png`: {e}")))?;
            let cols = info.hit_fx[0].max(1);
            let rows = info.hit_fx[1].max(1);
            let fw = (fx_tex.width / cols).max(1);
            let fh = (fx_tex.height / rows).max(1);
            let frame_count = cols * rows;
            let duration = info.hit_fx_duration.max(0.01);
            pack.textures
                .insert(PhigrosTextureSlots::HIT_EFFECTS, fx_tex.clone());
            pack.hit_effects = HitEffectsConfig {
                sheet_w: fx_tex.width,
                sheet_h: fx_tex.height,
                frame_w: fw,
                frame_h: fh,
                cols,
                rows,
                frame_count,
                frame_rate: (frame_count as f32) / duration,
                color_perfect: rgba_u8_to_f32(decode_phira_argb(info.color_perfect)),
                color_good: rgba_u8_to_f32(decode_phira_argb(info.color_good)),
                scale: info.hit_fx_scale.max(0.01),
                rotate: info.hit_fx_rotate,
                tinted: info.hit_fx_tinted,
                particle_count: if info.hide_particles { 0 } else { 4 },
                particle_style: ParticleStyle::Square,
            };
        }

        pack.hold_options = HoldSkinOptions {
            body_repeat: info.hold_repeat,
            compact: info.hold_compact,
            keep_head: info.hold_keep_head,
        };

        if let Some((path, bytes)) = probe_audio(archive, "click") {
            pack.hitsounds.tap = (path.to_string(), bytes.to_vec());
        }
        if let Some((path, bytes)) = probe_audio(archive, "drag") {
            pack.hitsounds.drag = (path.to_string(), bytes.to_vec());
        }
        if let Some((path, bytes)) = probe_audio(archive, "flick") {
            pack.hitsounds.flick = (path.to_string(), bytes.to_vec());
        }
        if let Some((path, bytes)) = probe_audio(archive, "ending") {
            pack.ending_music.clear();
            for level_type in 0..=4 {
                pack.ending_music.push(EndingMusicAsset {
                    level_type,
                    beats: 0.0,
                    bpm: 140.0,
                    filename: path.to_string(),
                    bytes: bytes.to_vec(),
                });
            }
        }

        Ok(pack)
    }
}

/// Phira `holdAtlas` order is strictly `[tail_px, head_px]`:
/// - `tail` = top `0..tail_px`
/// - `body` = middle `tail_px..(H - head_px)`
/// - `head` = bottom `(H - head_px)..H`
fn slice_phira_hold(
    tex: &TextureData,
    atlas: [u16; 2],
    tail_slot: TextureId,
    body_slot: TextureId,
    head_slot: TextureId,
    out: &mut HashMap<TextureId, TextureData>,
) -> Result<(), ModeError> {
    let tail_h = atlas[0] as u32;
    let head_h = atlas[1] as u32;
    if tail_h + head_h >= tex.height {
        return Err(ModeError(format!(
            "Phira holdAtlas {:?} exceeds hold texture height {}",
            atlas, tex.height
        )));
    }
    let body_h = tex.height - tail_h - head_h;
    let w = tex.width;

    if tail_h > 0 {
        let tail = tex.crop(0, 0, w, tail_h).map_err(asset_err)?;
        out.insert(tail_slot, tail);
    } else {
        out.insert(tail_slot, transparent_1x1());
    }
    let body = tex.crop(0, tail_h, w, body_h).map_err(asset_err)?;
    out.insert(body_slot, body);
    if head_h > 0 {
        let head = tex
            .crop(0, tex.height - head_h, w, head_h)
            .map_err(asset_err)?;
        out.insert(head_slot, head);
    } else {
        out.insert(head_slot, transparent_1x1());
    }
    Ok(())
}

fn asset_err(e: AssetError) -> ModeError {
    ModeError(e.0)
}

fn transparent_1x1() -> TextureData {
    TextureData {
        width: 1,
        height: 1,
        rgba: vec![0, 0, 0, 0],
    }
}

fn probe_audio<'a>(archive: &'a AssetArchive, stem: &str) -> Option<(&'a str, &'a [u8])> {
    for ext in ["ogg", "wav", "mp3", "flac", "m4a", "aac"] {
        let name = format!("{stem}.{ext}");
        if let Some(hit) = archive.read_bytes_with_path(&name) {
            return Some(hit);
        }
    }
    None
}

#[inline]
fn decode_phira_argb(c: u32) -> [u8; 4] {
    let r = ((c >> 16) & 0xff) as u8;
    let g = ((c >> 8) & 0xff) as u8;
    let b = (c & 0xff) as u8;
    let a = if c > 0x00ff_ffff {
        ((c >> 24) & 0xff) as u8
    } else {
        255
    };
    [r, g, b, a]
}

#[inline]
fn rgba_u8_to_f32(c: [u8; 4]) -> [f32; 4] {
    [
        c[0] as f32 / 255.0,
        c[1] as f32 / 255.0,
        c[2] as f32 / 255.0,
        c[3] as f32 / 255.0,
    ]
}

fn map_phizone_skin_slot(name: &str) -> Option<TextureId> {
    match name {
        "Tap" => Some(PhigrosTextureSlots::TAP),
        "TapHL" => Some(PhigrosTextureSlots::TAP_HL),
        "Drag" => Some(PhigrosTextureSlots::DRAG),
        "DragHL" => Some(PhigrosTextureSlots::DRAG_HL),
        "Flick" => Some(PhigrosTextureSlots::FLICK),
        "FlickHL" => Some(PhigrosTextureSlots::FLICK_HL),
        "HoldHead" => Some(PhigrosTextureSlots::HOLD_HEAD),
        "HoldHeadHL" => Some(PhigrosTextureSlots::HOLD_HEAD_HL),
        "HoldBody" => Some(PhigrosTextureSlots::HOLD_BODY),
        "HoldBodyHL" => Some(PhigrosTextureSlots::HOLD_BODY_HL),
        "HoldTail" => Some(PhigrosTextureSlots::HOLD_TAIL),
        "HoldTailHL" => Some(PhigrosTextureSlots::HOLD_TAIL_HL),
        _ => None,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhiZoneMetaRaw {
    name: String,
    #[serde(default)]
    author: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    thumbnail: Option<String>,
    #[serde(default)]
    note_skins: Vec<PhiZoneNamedFile>,
    #[serde(default)]
    hit_sounds: Vec<PhiZoneNamedFile>,
    #[serde(default)]
    hit_effects: Option<PhiZoneHitEffectsRaw>,
    #[serde(default)]
    ending: Option<PhiZoneEndingRaw>,
    #[serde(default)]
    fonts: Vec<PhiZoneFontRaw>,
    #[serde(default)]
    options: Option<PhiZoneOptionsRaw>,
}

#[derive(Deserialize)]
struct PhiZoneNamedFile {
    name: String,
    file: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhiZoneHitEffectsRaw {
    sprite_sheet: String,
    frame_width: u32,
    frame_height: u32,
    frame_rate: f32,
    #[serde(default)]
    color_perfect: Option<[u8; 4]>,
    #[serde(default)]
    color_good: Option<[u8; 4]>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    rotate: Option<bool>,
    #[serde(default)]
    tinted: Option<bool>,
    #[serde(default)]
    particle: Option<PhiZoneParticleRaw>,
}

#[derive(Deserialize)]
struct PhiZoneParticleRaw {
    count: u32,
    style: String,
    #[serde(default)]
    points: Option<Vec<[f32; 2]>>,
}

#[derive(Deserialize)]
struct PhiZoneEndingRaw {
    #[serde(default)]
    grades: Vec<PhiZoneNamedFile>,
    #[serde(default)]
    music: Vec<PhiZoneEndingMusicRaw>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhiZoneEndingMusicRaw {
    level_type: u8,
    beats: f64,
    bpm: f64,
    file: String,
}

#[derive(Deserialize)]
struct PhiZoneFontRaw {
    #[serde(default)]
    name: String,
    #[serde(default)]
    file: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhiZoneOptionsRaw {
    hold_body_repeat: Option<bool>,
    hold_compact: Option<bool>,
    hold_keep_head: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PhiraRespackRaw {
    name: String,
    author: String,
    #[serde(default)]
    description: String,
    hit_fx: [u32; 2],
    #[serde(default = "default_hit_fx_duration")]
    hit_fx_duration: f32,
    #[serde(default = "default_one")]
    hit_fx_scale: f32,
    #[serde(default)]
    hit_fx_rotate: bool,
    #[serde(default = "default_true")]
    hit_fx_tinted: bool,
    #[serde(default)]
    hide_particles: bool,
    hold_atlas: [u16; 2],
    #[serde(rename = "holdAtlasMH")]
    hold_atlas_mh: [u16; 2],
    #[serde(default)]
    hold_keep_head: bool,
    #[serde(default)]
    hold_repeat: bool,
    #[serde(default)]
    hold_compact: bool,
    #[serde(default = "default_color_perfect")]
    color_perfect: u32,
    #[serde(default = "default_color_good")]
    color_good: u32,
}

fn default_hit_fx_duration() -> f32 {
    0.5
}
fn default_one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_color_perfect() -> u32 {
    0xe1ff_ec9f
}
fn default_color_good() -> u32 {
    0xebb4_e1ff
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Write};

    use image::{ImageFormat, RgbaImage};
    use zip::write::SimpleFileOptions;

    use super::*;

    fn encode_solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut img = RgbaImage::new(w, h);
        for px in img.pixels_mut() {
            *px = image::Rgba(rgba);
        }
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn default_pack_loads_all_14_textures_hitsounds_and_fonts() {
        let pack = PhigrosResourcePack::default_pack().expect("default pack");
        assert_eq!(pack.textures.len(), 14);
        assert!(pack.textures[&PhigrosTextureSlots::LINE].width > 0);
        assert!(!pack.fonts.ttf_faces.is_empty());
        assert_eq!(
            pack.fonts.ttf_faces[0].as_slice(),
            PhigrosResourcePack::OUTFIT_TTF
        );
        assert_eq!(pack.fonts.named_ttf_fonts[0].0, "Outfit");
        if let Some(cjk) = runtime_cjk_fallback_font() {
            assert_eq!(pack.fonts.ttf_faces.len(), 2);
            assert_eq!(pack.fonts.ttf_faces[1], cjk);
            assert_eq!(pack.fonts.named_ttf_fonts[1].0, "NotoSansSC");
        }
        assert!(pack.hitsounds.tap.1.starts_with(b"RIFF"));
    }

    #[test]
    fn minimal_fallback_pack_has_all_14_textures_and_valid_wav_hitsounds() {
        let pack = PhigrosResourcePack::minimal_fallback();
        assert_eq!(pack.textures.len(), 14);
        assert!(pack.hitsounds.tap.1.starts_with(b"RIFF"));
        assert!(pack.hitsounds.drag.1.starts_with(b"RIFF"));
        assert!(pack.hitsounds.flick.1.starts_with(b"RIFF"));
        assert!(!pack.fonts.ttf_faces.is_empty());
    }

    #[test]
    fn default_layout_zip_archive_loads_via_from_zip_bytes() {
        let mut zip_buf = Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut zip_buf);
            let opts = SimpleFileOptions::default();
            let png = encode_solid_png(8, 8, [255, 255, 255, 255]);
            for rel in [
                "line.png",
                "notes/Tap.png",
                "notes/TapHL.png",
                "notes/Drag.png",
                "notes/DragHL.png",
                "notes/Flick.png",
                "notes/FlickHL.png",
                "notes/HoldHead.png",
                "notes/HoldHeadHL.png",
                "notes/HoldBody.png",
                "notes/HoldBodyHL.png",
                "notes/HoldTail.png",
                "notes/HoldTailHL.png",
                "HitEffects.png",
            ] {
                writer.start_file(rel, opts).unwrap();
                writer.write_all(&png).unwrap();
            }
            writer.finish().unwrap();
        }
        let pack = PhigrosResourcePack::from_zip_bytes(zip_buf.get_ref())
            .expect("default layout zip must load");
        assert_eq!(pack.textures.len(), 14);
        assert!(pack.hitsounds.tap.1.starts_with(b"RIFF"));
    }

    #[test]
    fn phizone_pack_with_latin_only_font_appends_cjk_fallback() {
        // Ensure workspace CJK font is loaded when available.
        let _ = PhigrosResourcePack::default_pack();
        let meta =
            br#"{"name":"Latin Only","fonts":[{"name":"LatinOnly","file":"fonts/LatinOnly.ttf"}]}"#;
        let mut zip_buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = SimpleFileOptions::default();
            zw.start_file("_META.json", opts).unwrap();
            zw.write_all(meta).unwrap();
            zw.start_file("fonts/LatinOnly.ttf", opts).unwrap();
            zw.write_all(PhigrosResourcePack::OUTFIT_TTF).unwrap();
            zw.finish().unwrap();
        }
        let pack = PhigrosResourcePack::from_zip_bytes(&zip_buf.into_inner()).expect("load pack");
        assert_eq!(
            pack.fonts.ttf_faces[0].as_slice(),
            PhigrosResourcePack::OUTFIT_TTF
        );
        if let Some(cjk) = runtime_cjk_fallback_font() {
            assert_eq!(pack.fonts.ttf_faces.len(), 2);
            assert_eq!(pack.fonts.ttf_faces[1], cjk);
        } else {
            assert_eq!(pack.fonts.ttf_faces.len(), 1);
        }
        assert_eq!(pack.fonts.named_ttf_fonts.len(), 1);
        assert_eq!(pack.fonts.named_ttf_fonts[0].0, "LatinOnly");
    }

    #[test]
    fn phira_pack_converts_hold_atlas_colors_fx_and_retains_ogg_audio() {
        // Hold atlas: 10px wide, 30px tall -> tail=4px (red), body=20px (green), head=6px (blue)
        let mut hold_img = RgbaImage::new(10, 30);
        for y in 0..30 {
            let color = if y < 4 {
                [255, 0, 0, 255]
            } else if y < 24 {
                [0, 255, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            for x in 0..10 {
                hold_img.put_pixel(x, y, image::Rgba(color));
            }
        }
        let mut hold_png = Cursor::new(Vec::new());
        hold_img.write_to(&mut hold_png, ImageFormat::Png).unwrap();
        let hold_png = hold_png.into_inner();

        let click_png = encode_solid_png(120, 20, [255, 255, 255, 255]);
        let fx_png = encode_solid_png(400, 300, [255, 200, 100, 255]);

        let info_yml = "\
name: Synthetic Phira
author: Test
description: unit test pack
hitFx: [4, 3]
hitFxDuration: 0.6
hitFxScale: 1.25
hitFxRotate: true
hitFxTinted: false
hideParticles: true
holdAtlas: [4, 6]
holdAtlasMH: [4, 6]
holdRepeat: true
holdCompact: true
holdKeepHead: true
colorPerfect: 0x80ff0080
colorGood: 0x00112233
";

        let mut zip_buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = SimpleFileOptions::default();
            zw.start_file("info.yml", opts).unwrap();
            zw.write_all(info_yml.as_bytes()).unwrap();
            for name in [
                "click.png",
                "click_mh.png",
                "drag.png",
                "drag_mh.png",
                "flick.png",
                "flick_mh.png",
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(&click_png).unwrap();
            }
            zw.start_file("hold.png", opts).unwrap();
            zw.write_all(&hold_png).unwrap();
            zw.start_file("hold_mh.png", opts).unwrap();
            zw.write_all(&hold_png).unwrap();
            zw.start_file("hit_fx.png", opts).unwrap();
            zw.write_all(&fx_png).unwrap();
            zw.start_file("click.ogg", opts).unwrap();
            zw.write_all(b"OggS-fake-payload").unwrap();
            zw.finish().unwrap();
        }

        let pack = PhigrosResourcePack::from_zip_bytes(&zip_buf.into_inner()).expect("load phira");
        assert_eq!(pack.meta.name, "Synthetic Phira");
        assert_eq!(
            (
                pack.textures[&PhigrosTextureSlots::HOLD_TAIL].height,
                pack.textures[&PhigrosTextureSlots::HOLD_BODY].height,
                pack.textures[&PhigrosTextureSlots::HOLD_HEAD].height
            ),
            (4, 20, 6)
        );
        assert_eq!(
            &pack.textures[&PhigrosTextureSlots::HOLD_TAIL].rgba[..4],
            &[255, 0, 0, 255]
        );
        assert_eq!(
            &pack.textures[&PhigrosTextureSlots::HOLD_BODY].rgba[..4],
            &[0, 255, 0, 255]
        );
        assert_eq!(
            &pack.textures[&PhigrosTextureSlots::HOLD_HEAD].rgba[..4],
            &[0, 0, 255, 255]
        );
        assert_eq!(pack.hit_effects.cols, 4);
        assert_eq!(pack.hit_effects.rows, 3);
        assert!((pack.hit_effects.frame_rate - 20.0).abs() < 1e-4);
        assert_eq!(pack.hit_effects.particle_count, 0);
        assert!(pack.hit_effects.rotate);
        assert!(!pack.hit_effects.tinted);
        assert!((pack.hit_effects.scale - 1.25).abs() < 1e-4);
        // ARGB 0x80ff0080 -> alpha 128/255; <=0xffffff 0x00112233 -> opaque RGB (alpha=1.0).
        assert!((pack.hit_effects.color_perfect[3] - 128.0 / 255.0).abs() < 1e-4);
        assert!((pack.hit_effects.color_good[3] - 1.0).abs() < 1e-4);
        assert!(pack.hold_options.body_repeat);
        assert!(pack.hold_options.compact);
        assert!(pack.hold_options.keep_head);
        assert_eq!(pack.hitsounds.tap.0, "click.ogg");
        assert_eq!(pack.hitsounds.tap.1, b"OggS-fake-payload");
    }
}
