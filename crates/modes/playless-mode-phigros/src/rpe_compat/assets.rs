use crate::assets::normalize_asset_key;
pub use crate::assets::{PackAssetReport, PhigrosAssetSink, apply_resource_pack};
use std::collections::{BTreeMap, HashMap};

use playless_assets::{AnimatedTextureAtlas, TextureData, with_default_cjk_fallback};
use playless_draw::{FontId, ShaderId, TextureId};

use crate::respack::{PhigrosHitsounds, PhigrosResourcePack, PhigrosTextureSlots};
use crate::rpe_compat::bundle::{RpeBundle, lookup_bundle_asset};
use crate::rpe_compat::ir::CUSTOM_HITSOUND_BASE;
use crate::rpe_compat::render::AnimatedLineMeta;
use crate::rpe_compat::rpe_shader::compile_rpe_glsl_shader;
use crate::rpe_compat::{CustomLineTexture, PhigrosChart, PhigrosMode, ResultRank};

/// Reserve grade textures below the first chart slot. Audio IDs follow the
/// chart's own hit sounds, with one slot per distinct ending file.
#[derive(Clone, Debug, Default)]
pub struct EndingAssets {
    pub images: HashMap<&'static str, (TextureId, f32)>,
    pub music: Option<u32>,
    pub loop_sec: f64,
}

pub fn apply_ending_assets<S: PhigrosAssetSink>(
    pack: &PhigrosResourcePack,
    sink: &mut S,
    mode: &mut PhigrosMode,
) -> Vec<HitsoundClipSpec> {
    let mut assets = EndingAssets::default();
    let mut clips = Vec::<HitsoundClipSpec>::new();
    let base = CUSTOM_HITSOUND_BASE + mode.chart.custom_hitsounds.len() as u32;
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
    // Only one ending track is needed, irrespective of the eventual rank.
    if let Some(music) = pack.ending_audio(&mode.chart.meta.level) {
        assets.music = Some(base);
        if music.bpm > 0. && music.beats > 0. {
            assets.loop_sec = 60. * music.beats / music.bpm;
        }
        clips.push(HitsoundClipSpec {
            id: base,
            name: music.filename.clone(),
            bytes: Some(music.bytes.clone()),
        });
    }
    mode.config.ending = assets;
    clips
}

pub const BACKGROUND_OUTER_SATURATION: f32 = 0.25;
pub const BACKGROUND_OUTER_DIM: f32 = 0.55;
pub const CUSTOM_FONT_SLOT_OFFSET: u32 = 128;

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

#[derive(Clone, Debug, Default)]
pub struct BundleApplyReport {
    pub warnings: Vec<String>,
}

/// One hitsound clip slot to decode and upload into a host audio backend.
#[derive(Clone, Debug)]
pub struct HitsoundClipSpec {
    pub id: u32,
    pub name: String,
    /// `None` when a custom hitsound referenced by the chart is missing from the bundle.
    pub bytes: Option<Vec<u8>>,
}

/// Resolves the default tap/drag/flick clips and chart custom hitsounds into
/// deterministic clip slots shared by native and web hosts.
pub fn hitsound_clip_specs(
    pack_hitsounds: &PhigrosHitsounds,
    custom_hitsounds: Option<&BTreeMap<String, Vec<u8>>>,
    chart: &PhigrosChart,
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
    let Some(custom_hitsounds) = custom_hitsounds else {
        return specs;
    };
    for (idx, name) in chart.custom_hitsounds.iter().enumerate() {
        specs.push(HitsoundClipSpec {
            id: CUSTOM_HITSOUND_BASE + idx as u32,
            name: name.clone(),
            bytes: lookup_bundle_asset(custom_hitsounds, name).cloned(),
        });
    }
    specs
}

/// Applies RPE bundle visuals/assets (metadata override, background, line textures,
/// custom fonts, custom shaders) using one shared implementation for all hosts.
pub fn apply_bundle_assets<S: PhigrosAssetSink>(
    bundle: &RpeBundle,
    mode: &mut PhigrosMode,
    sink: &mut S,
    bg_style: BackgroundStyle,
) -> BundleApplyReport {
    let mut report = BundleApplyReport::default();

    if mode.chart.meta.name.trim().is_empty()
        && let Some(title) = &bundle.title_override
        && !title.is_empty()
    {
        mode.chart.meta.name = title.clone();
    }
    if mode.chart.meta.level.trim().is_empty()
        && let Some(level) = &bundle.level_override
        && !level.is_empty()
    {
        mode.chart.meta.level = level.clone();
    }

    if let Some((name, bytes)) = &bundle.illustration {
        match TextureData::from_image_bytes(bytes) {
            Ok(raw_bg) => {
                sink.register_texture(PhigrosTextureSlots::ARTWORK, &raw_bg);
                apply_background_texture(&raw_bg, mode, sink, bg_style);
            }
            Err(e) => report
                .warnings
                .push(format!("failed to decode illustration `{name}`: {e}")),
        }
    }

    let mut next_slot = PhigrosTextureSlots::CUSTOM_LINE_BASE;
    for (tex_name, bytes) in &bundle.line_textures {
        let decoded = match AnimatedTextureAtlas::try_from_bytes(bytes) {
            Ok(Some(atlas)) => Ok((
                atlas.sheet.clone(),
                atlas.frame_w as f32,
                atlas.frame_h as f32,
                Some(AnimatedLineMeta::from_atlas(&atlas)),
            )),
            Ok(None) | Err(_) => TextureData::from_image_bytes(bytes)
                .map(|tex| (tex.clone(), tex.width as f32, tex.height as f32, None)),
        };
        match decoded {
            Ok((tex, frame_w, frame_h, animated)) => {
                let slot = TextureId(next_slot);
                next_slot += 1;
                sink.register_texture(slot, &tex);
                let key = normalize_asset_key(tex_name);
                let entry = CustomLineTexture {
                    texture: slot,
                    width: frame_w,
                    height: frame_h,
                    animated,
                };
                mode.config
                    .custom_line_textures
                    .insert(key.clone(), entry.clone());
                insert_base_alias(&mut mode.config.custom_line_textures, &key, entry);
            }
            Err(e) => report
                .warnings
                .push(format!("failed to decode line texture `{tex_name}`: {e}")),
        }
    }

    for (idx, (font_name, bytes)) in bundle.custom_fonts.iter().enumerate() {
        let slot = PhigrosTextureSlots::CUSTOM_FONT_BASE + CUSTOM_FONT_SLOT_OFFSET + idx as u32;
        match sink.register_font(FontId(slot), with_default_cjk_fallback(vec![bytes.clone()])) {
            Ok(()) => {
                let key = normalize_asset_key(font_name);
                let fid = FontId(slot);
                mode.config.named_fonts.insert(key.clone(), fid);
                insert_base_alias(&mut mode.config.named_fonts, &key, fid);
            }
            Err(e) => report
                .warnings
                .push(format!("failed to load custom font `{font_name}`: {e}")),
        }
    }

    let mut shader_entries: Vec<(ShaderId, String)> = mode
        .chart
        .custom_shaders
        .iter()
        .map(|(id, name)| (*id, name.clone()))
        .collect();
    shader_entries.sort_by_key(|(id, _)| id.0);
    for (shader_id, shader_name) in shader_entries {
        let Some(glsl_src) = lookup_bundle_asset(&bundle.custom_shaders, &shader_name) else {
            report
                .warnings
                .push(format!("custom shader `{shader_name}` not found in bundle"));
            continue;
        };
        match compile_rpe_glsl_shader(glsl_src) {
            Ok(compiled) => {
                if let Err(e) = sink.register_shader(ShaderId(shader_id.0), &compiled.wgsl) {
                    report.warnings.push(format!(
                        "failed to register custom shader `{shader_name}`: {e}"
                    ));
                } else {
                    mode.config
                        .custom_shader_layouts
                        .insert(shader_id, compiled.layout);
                }
            }
            Err(e) => report.warnings.push(format!(
                "failed to compile custom shader `{shader_name}`: {}",
                e.0
            )),
        }
    }

    report
}

/// Uploads a pre-decoded illustration as the processed stage background and outer
/// letterbox background using the shared blur/dim/desaturation policy.
pub fn apply_background_texture<S: PhigrosAssetSink>(
    raw_bg: &TextureData,
    mode: &mut PhigrosMode,
    sink: &mut S,
    bg_style: BackgroundStyle,
) {
    let bg_aspect = raw_bg.width.max(1) as f32 / raw_bg.height.max(1) as f32;
    let processed = raw_bg.blurred_and_dimmed(bg_style.blur, bg_style.luminance);
    let outer = processed.desaturated_and_dimmed(BACKGROUND_OUTER_SATURATION, BACKGROUND_OUTER_DIM);
    sink.register_texture(TextureId(PhigrosTextureSlots::BACKGROUND.0), &processed);
    sink.register_texture(TextureId(PhigrosTextureSlots::BACKGROUND_OUTER.0), &outer);
    mode.config.has_background_texture = true;
    mode.config.has_outer_background_texture = true;
    mode.config.background_aspect = bg_aspect;
}

fn insert_base_alias<V: Clone>(map: &mut HashMap<String, V>, key: &str, value: V) {
    if let Some(base) = key.rsplit('/').next()
        && base != key
    {
        map.entry(base.to_string()).or_insert(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpe_compat::bundle::BundleLoadOptions;
    use crate::rpe_compat::{PhigrosConfig, PhigrosMode};

    #[derive(Default)]
    struct RecordingSink {
        textures: Vec<u32>,
        fonts: Vec<(u32, usize)>,
        shaders: Vec<u32>,
    }

    impl PhigrosAssetSink for RecordingSink {
        fn register_texture(&mut self, id: TextureId, _tex: &TextureData) {
            self.textures.push(id.0);
        }

        fn register_font(&mut self, id: FontId, files: Vec<Vec<u8>>) -> Result<(), String> {
            self.fonts.push((id.0, files.len()));
            Ok(())
        }

        fn register_shader(&mut self, id: ShaderId, _wgsl: &str) -> Result<(), String> {
            self.shaders.push(id.0);
            Ok(())
        }
    }

    #[test]
    fn grade_slots_and_shared_ending_music_stay_separate_from_chart_assets() {
        let mut pack = PhigrosResourcePack::default_pack().unwrap();
        let tex = pack.textures[&PhigrosTextureSlots::TAP].clone();
        pack.ending_grades.insert("ap".into(), tex);
        pack.ending_music = vec![crate::respack::EndingMusicAsset {
            level_type: 0,
            bpm: 120.,
            beats: 4.,
            filename: "ending.wav".into(),
            bytes: vec![0, 1],
        }];
        let mut mode = PhigrosMode::new_sample(PhigrosConfig::default());
        let mut sink = RecordingSink::default();
        let clips = apply_ending_assets(&pack, &mut sink, &mut mode);
        assert_eq!(clips.len(), 1);
        let id = clips[0].id;
        assert_eq!(
            id,
            CUSTOM_HITSOUND_BASE + mode.chart.custom_hitsounds.len() as u32
        );
        assert_eq!(mode.config.ending.music, Some(id));
        assert_eq!(mode.config.ending.loop_sec, 2.);
        let texture = mode.config.ending.images["PHI"].0.0;
        assert!(texture < PhigrosTextureSlots::CUSTOM_LINE_BASE);
        assert!(sink.textures.contains(&texture));
    }

    #[test]
    fn applies_bundle_assets_with_deterministic_slots_and_metadata() {
        let chart = br#"{"META":{"name":"","level":"","background":"bg.png"},"judgeLineList":[{"Texture":"custom/lines/line_a.png","extended":{"textEvents":[{"font":"fonts/MyFont.ttf"}]}}]}"#;
        let extra = br#"{"effects":[{"shader":"shaders/custom.glsl"}]}"#;
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            use std::io::Write;
            for (name, data) in [
                ("chart.json", chart.as_slice()),
                ("extra.json", extra.as_slice()),
                ("bg.png", b"not-an-image".as_slice()),
                ("custom/lines/line_a.png", b"not-an-image".as_slice()),
                ("fonts/MyFont.ttf", b"font".as_slice()),
                (
                    "shaders/custom.glsl",
                    b"#version 450\nvoid main() {}\n".as_slice(),
                ),
            ] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(data).unwrap();
            }
            zw.finish().unwrap();
        }
        let bundle =
            RpeBundle::from_zip_bytes(&buf.into_inner(), &BundleLoadOptions::default()).unwrap();
        let mut mode = PhigrosMode::from_rpe_json(
            &bundle.chart_json,
            bundle.extra_json.as_deref(),
            PhigrosConfig::default(),
        )
        .unwrap();
        let mut sink = RecordingSink::default();
        let report = apply_bundle_assets(&bundle, &mut mode, &mut sink, BackgroundStyle::default());
        assert!(report.warnings.iter().any(|w| w.contains("line texture")));
        assert_eq!(sink.fonts.len(), 1);
        assert_eq!(
            sink.fonts[0].0,
            PhigrosTextureSlots::CUSTOM_FONT_BASE + CUSTOM_FONT_SLOT_OFFSET
        );
        let expected_faces = if playless_assets::runtime_cjk_fallback_font().is_some() {
            2
        } else {
            1
        };
        assert_eq!(sink.fonts[0].1, expected_faces);
        assert!(mode.config.named_fonts.contains_key("fonts/myfont.ttf"));
        assert!(mode.config.named_fonts.contains_key("myfont.ttf"));
    }

    #[test]
    fn resource_pack_registers_fallback_stacks_for_default_and_named_fonts() {
        let pack = PhigrosResourcePack::default_pack().unwrap();
        let mut sink = RecordingSink::default();
        apply_resource_pack(&pack, &mut sink).unwrap();
        assert_eq!(
            sink.fonts,
            vec![
                (FontId::DEFAULT.0, 2),
                (PhigrosTextureSlots::CUSTOM_FONT_BASE, 2),
                (PhigrosTextureSlots::CUSTOM_FONT_BASE + 1, 1),
            ]
        );
    }

    #[test]
    fn hitsound_clip_specs_map_default_and_custom_slots_deterministically() {
        let chart = crate::rpe_compat::parse_rpe_chart(
            r#"{"META":{"name":"Hitsounds","offset":0},"judgeLineList":[{"notes":[
                {"type":1,"startTime":[1,0,1],"endTime":[1,0,1],"positionX":0,"above":1,"hitsound":"hit_a.ogg"},
                {"type":1,"startTime":[2,0,1],"endTime":[2,0,1],"positionX":0,"above":1,"hitsound":"missing.ogg"}
            ]}]}"#,
            None,
        )
        .unwrap();
        let pack = PhigrosResourcePack::default_pack().unwrap();
        let mut custom = BTreeMap::new();
        custom.insert("hit_a.ogg".to_string(), b"audio-a".to_vec());
        let specs = hitsound_clip_specs(&pack.hitsounds, Some(&custom), &chart);
        assert_eq!(specs.len(), 5);
        assert_eq!(
            specs.iter().map(|s| s.id).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(specs[3].bytes.as_deref(), Some(b"audio-a".as_slice()));
        assert!(specs[4].bytes.is_none());
        assert_eq!(specs[3].name, "hit_a.ogg");
    }
}
