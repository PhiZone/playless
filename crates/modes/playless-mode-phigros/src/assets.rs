//! Resource-pack, ending, background, and hitsound asset registration for native `PhigrosMode`.
use std::collections::HashMap;

use playless_assets::{TextureData, with_default_cjk_fallback};
use playless_draw::{FontId, ShaderId, TextureId};

use crate::mode::PhigrosMode;
use crate::pzc::PhizoneBundle;
use crate::respack::{PhigrosHitsounds, PhigrosResourcePack, PhigrosTextureSlots};
use crate::rules::ResultRank;

pub const CUSTOM_HITSOUND_BASE: u32 = 3;
pub const BACKGROUND_OUTER_SATURATION: f32 = 0.25;
pub const BACKGROUND_OUTER_DIM: f32 = 0.55;

/// GPU-agnostic asset registration boundary implemented by native/wasm renderer wrappers.
pub trait PhigrosAssetSink {
    fn register_texture(&mut self, id: TextureId, tex: &TextureData);
    fn register_font(&mut self, id: FontId, files: Vec<Vec<u8>>) -> Result<(), String>;
    fn register_shader(&mut self, id: ShaderId, wgsl: &str) -> Result<(), String>;
}

#[derive(Clone, Debug, Default)]
pub struct PackAssetReport {
    pub named_fonts: HashMap<String, FontId>,
    pub warnings: Vec<String>,
}

/// Reserve grade textures below the first chart slot. Audio IDs follow the
/// chart's own hit sounds, with one slot per distinct ending file.
#[derive(Clone, Debug, Default)]
pub struct EndingAssets {
    pub images: HashMap<&'static str, (TextureId, f32)>,
    pub music: Option<u32>,
    pub loop_sec: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackgroundStyle {
    pub blur: f32,
    pub luminance: f32,
}

impl Default for BackgroundStyle {
    fn default() -> Self {
        Self {
            blur: 1.0,
            luminance: 0.3,
        }
    }
}

/// One hitsound clip slot to decode and upload into a host audio backend.
#[derive(Clone, Debug)]
pub struct HitsoundClipSpec {
    pub id: u32,
    pub name: String,
    /// `None` when a custom hitsound referenced by the chart is missing from the bundle.
    pub bytes: Option<Vec<u8>>,
}

/// Applies a Phigros resource pack (PhiZone/Phira/default) to a renderer asset sink.
pub fn apply_resource_pack<S: PhigrosAssetSink>(
    pack: &PhigrosResourcePack,
    sink: &mut S,
) -> Result<PackAssetReport, String> {
    let mut report = PackAssetReport::default();

    for (id, tex) in &pack.textures {
        sink.register_texture(TextureId(id.0), tex);
    }
    if !pack.fonts.ttf_faces.is_empty() {
        sink.register_font(
            FontId::DEFAULT,
            with_default_cjk_fallback(pack.fonts.ttf_faces.clone()),
        )?;
    }

    for (idx, (name, bytes)) in pack.fonts.named_ttf_fonts.iter().enumerate() {
        let slot = PhigrosTextureSlots::CUSTOM_FONT_BASE + idx as u32;
        match sink.register_font(FontId(slot), with_default_cjk_fallback(vec![bytes.clone()])) {
            Ok(()) => {
                let key = normalize_asset_key(name);
                report.named_fonts.insert(key, FontId(slot));
            }
            Err(e) => report
                .warnings
                .push(format!("failed to register pack font `{name}`: {e}")),
        }
    }

    Ok(report)
}

/// Registers resource-pack grade badges and ending music onto a native [`PhigrosMode`].
pub fn apply_ending_assets<S: PhigrosAssetSink>(
    pack: &PhigrosResourcePack,
    sink: &mut S,
    mode: &mut PhigrosMode,
) -> Vec<HitsoundClipSpec> {
    let mut assets = EndingAssets::default();
    let mut clips = Vec::<HitsoundClipSpec>::new();
    let max_custom_slot = mode
        .judge
        .custom_hitsound_slots
        .values()
        .copied()
        .max()
        .map(|s| s + 1)
        .unwrap_or(CUSTOM_HITSOUND_BASE);
    use ResultRank::*;
    for (i, rank) in [Phi, Fc, V, S, A, B, C, F].into_iter().enumerate() {
        if let Some(texture) = pack.grade_texture(rank) {
            let id = TextureId(20 + i as u32);
            sink.register_texture(id, texture);
            assets.images.insert(
                rank.as_str(),
                (id, texture.width as f32 / texture.height.max(1) as f32),
            );
        }
    }
    let level = mode.compiled.project.meta.level.as_deref().unwrap_or("");
    if let Some(music) = pack.ending_audio(level) {
        assets.music = Some(max_custom_slot);
        if music.bpm > 0. && music.beats > 0. {
            assets.loop_sec = 60. * music.beats / music.bpm;
        }
        clips.push(HitsoundClipSpec {
            id: max_custom_slot,
            name: music.filename.clone(),
            bytes: Some(music.bytes.clone()),
        });
    }
    mode.config.ending = assets;
    clips
}

/// Applies blur/dimming to a raw cover texture and registers both the playfield
/// background and outer letterbox background textures on a native [`PhigrosMode`].
pub fn apply_background_texture<S: PhigrosAssetSink>(
    raw_bg: &TextureData,
    mode: &mut PhigrosMode,
    sink: &mut S,
    bg_style: BackgroundStyle,
) {
    let bg_tex = raw_bg.blurred_and_dimmed(bg_style.blur, bg_style.luminance);
    let outer_bg_tex =
        bg_tex.desaturated_and_dimmed(BACKGROUND_OUTER_SATURATION, BACKGROUND_OUTER_DIM);
    sink.register_texture(PhigrosTextureSlots::BACKGROUND, &bg_tex);
    sink.register_texture(PhigrosTextureSlots::BACKGROUND_OUTER, &outer_bg_tex);
    mode.config.render.bg_blur = bg_style.blur;
    mode.config.render.bg_luminance = bg_style.luminance;
    mode.config.render.has_background_texture = true;
    mode.config.render.has_outer_background_texture = true;
    mode.config.render.background_aspect =
        (raw_bg.width as f32 / raw_bg.height.max(1) as f32).max(0.1);
}

/// Resolves the default tap/drag/flick hitsounds plus any custom audio assets referenced
/// by `bundle`, populates `mode.set_custom_hitsound_slots(...)`, and returns deterministic
/// clip specs for host audio mixers.
pub fn pzc_hitsound_clip_specs(
    pack_hitsounds: &PhigrosHitsounds,
    bundle: Option<&PhizoneBundle>,
    mode: &mut PhigrosMode,
) -> Vec<HitsoundClipSpec> {
    let mut specs = vec![
        HitsoundClipSpec {
            id: 0,
            name: pack_hitsounds.tap.0.clone(),
            bytes: Some(pack_hitsounds.tap.1.clone()),
        },
        HitsoundClipSpec {
            id: 1,
            name: pack_hitsounds.drag.0.clone(),
            bytes: Some(pack_hitsounds.drag.1.clone()),
        },
        HitsoundClipSpec {
            id: 2,
            name: pack_hitsounds.flick.0.clone(),
            bytes: Some(pack_hitsounds.flick.1.clone()),
        },
    ];
    let Some(bundle) = bundle else {
        mode.set_custom_hitsound_slots(HashMap::new());
        return specs;
    };
    let music_id = bundle.project.music.as_str();
    let mut slots = HashMap::new();
    let mut next_slot = CUSTOM_HITSOUND_BASE;
    for (aid, spec) in &bundle.project.assets {
        if spec.kind != crate::pzc::AssetKind::Audio || aid == music_id {
            continue;
        }
        let slot = next_slot;
        next_slot += 1;
        slots.insert(aid.clone(), slot);
        specs.push(HitsoundClipSpec {
            id: slot,
            name: spec.path.clone(),
            bytes: bundle.files.get(&spec.path).cloned(),
        });
    }
    mode.set_custom_hitsound_slots(slots);
    specs
}

pub(crate) fn normalize_asset_key(name: &str) -> String {
    name.trim()
        .trim_start_matches('/')
        .replace('\\', "/")
        .to_ascii_lowercase()
}
