//! Resource-pack registration shared by native and imported charts.
use crate::respack::{PhigrosResourcePack, PhigrosTextureSlots};
use playless_assets::{TextureData, with_default_cjk_fallback};
use playless_draw::{FontId, ShaderId, TextureId};
use std::collections::HashMap;

pub const CUSTOM_HITSOUND_BASE: u32 = 3;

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

pub(crate) fn normalize_asset_key(name: &str) -> String {
    name.trim()
        .trim_start_matches('/')
        .replace('\\', "/")
        .to_ascii_lowercase()
}
