use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use playless_draw as draw;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

impl TextureId {
    pub const WHITE: Self = Self(0);
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FontId(pub u32);

impl FontId {
    pub const DEFAULT: Self = Self(0);
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderId(pub u32);

impl ShaderId {
    pub const VIGNETTE: Self = Self(1);
    pub const CHROMATIC: Self = Self(2);
    pub const GRAYSCALE: Self = Self(3);
    pub const FISHEYE: Self = Self(4);
    pub const GLITCH: Self = Self(5);
    pub const NOISE: Self = Self(6);
    pub const PIXEL: Self = Self(7);
    pub const RADIAL_BLUR: Self = Self(8);
    pub const CIRCLE_BLUR: Self = Self(9);
    pub const SHOCKWAVE: Self = Self(10);
    pub const SHUTTER: Self = Self(11);
    pub const DISPLACE: Self = Self(12);
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
    #[default]
    Alpha,
    Additive,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SpriteInstance {
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct SpriteBatch {
    pub texture: TextureId,
    pub blend: BlendMode,
    pub instances: Vec<SpriteInstance>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct MeshBatch {
    pub texture: TextureId,
    pub blend: BlendMode,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct TextRun {
    pub pos: [f32; 2],
    pub size_px: f32,
    pub color: [f32; 4],
    pub align: TextAlign,
    pub anchor: [f32; 2],
    pub font: FontId,
    pub rotation: f32,
    pub scale: [f32; 2],
    pub max_width: Option<f32>,
    pub text: String,
}

impl TextRun {
    #[inline]
    pub const fn default_anchor_for_align(align: TextAlign) -> [f32; 2] {
        match align {
            TextAlign::Left => [0.0, 0.5],
            TextAlign::Center => [0.5, 0.5],
            TextAlign::Right => [1.0, 0.5],
        }
    }

    #[inline]
    pub fn new(
        pos: [f32; 2],
        size_px: f32,
        color: [f32; 4],
        align: TextAlign,
        text: impl Into<String>,
    ) -> Self {
        Self {
            pos,
            size_px,
            color,
            align,
            anchor: Self::default_anchor_for_align(align),
            font: FontId::DEFAULT,
            rotation: 0.0,
            scale: [1.0, 1.0],
            max_width: None,
            text: text.into(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct PostFxPass {
    pub sort_key: i32,
    pub shader: ShaderId,
    pub params: [f32; draw::FX_PARAM_COUNT],
    /// Half-open depth range `[min_sort_key, max_sort_key)` the shader applies to.
    pub target_range: (i32, i32),
    /// Priority when two non-nested ranges partially overlap.
    pub exclusive: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SceneLayer {
    pub layer_id: u32,
    pub sort_key: i32,
    pub clip_rect: Option<[u32; 4]>,
    pub sprites: Vec<SpriteBatch>,
    pub meshes: Vec<MeshBatch>,
    pub texts: Vec<TextRun>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskMode {
    Clip,
    Alpha,
    Luma,
}

#[derive(Clone, Debug)]
pub struct SceneLayerMask {
    pub mode: MaskMode,
    pub invert: bool,
    pub feather_px: f32,
    pub opacity: f32,
    pub sprites: Vec<SpriteBatch>,
    pub meshes: Vec<MeshBatch>,
    pub texts: Vec<TextRun>,
}

#[derive(Clone, Debug)]
pub struct SceneEffectBlend {
    pub effect_sort_key: i32,
    pub opacity: f32,
    pub tint: [f32; 4],
    pub masks: Vec<SceneLayerMask>,
}

#[derive(Clone, Debug)]
pub struct RenderScene {
    pub clear_color: [f32; 4],
    pub resolution: [f32; 2],
    pub music_time_secs: f32,
    pub beat: f32,
    pub layers: Vec<SceneLayer>,
    pub effects: Vec<PostFxPass>,
    pub layer_masks: Vec<((u32, i32), Vec<SceneLayerMask>)>,
    pub effect_blends: Vec<SceneEffectBlend>,
}

impl Default for RenderScene {
    fn default() -> Self {
        Self {
            clear_color: [0.05, 0.07, 0.10, 1.0],
            resolution: [640.0, 360.0],
            music_time_secs: 0.0,
            beat: 0.0,
            layers: Vec::new(),
            effects: Vec::new(),
            layer_masks: Vec::new(),
            effect_blends: Vec::new(),
        }
    }
}

fn convert_draw_batch(
    quads: &[draw::QuadDraw],
    meshes: &[draw::MeshDraw],
    texts: &[draw::TextDraw],
) -> (Vec<SpriteBatch>, Vec<MeshBatch>, Vec<TextRun>) {
    let mut sprites = Vec::new();
    let mut group_map: HashMap<(u32, u8), usize> = HashMap::new();
    for q in quads {
        let b_key = match q.blend {
            draw::BlendMode::Alpha => 0u8,
            draw::BlendMode::Additive => 1u8,
        };
        let key = (q.texture.0, b_key);
        let batch_idx = if let Some(&idx) = group_map.get(&key) {
            idx
        } else {
            let idx = sprites.len();
            group_map.insert(key, idx);
            sprites.push(SpriteBatch {
                texture: TextureId(q.texture.0),
                blend: if b_key == 0 {
                    BlendMode::Alpha
                } else {
                    BlendMode::Additive
                },
                instances: Vec::new(),
            });
            idx
        };
        sprites[batch_idx].instances.push(SpriteInstance {
            pos: q.pos,
            size: q.size,
            rotation: q.rotation,
            uv_rect: q.uv_rect,
            color: q.color,
        });
    }
    let out_meshes = meshes
        .iter()
        .map(|m| MeshBatch {
            texture: TextureId(m.texture.0),
            blend: match m.blend {
                draw::BlendMode::Alpha => BlendMode::Alpha,
                draw::BlendMode::Additive => BlendMode::Additive,
            },
            vertices: m
                .vertices
                .iter()
                .map(|v| MeshVertex {
                    pos: v.pos,
                    uv: v.uv,
                    color: v.color,
                })
                .collect(),
            indices: m.indices.clone(),
        })
        .collect();
    let out_texts = texts
        .iter()
        .map(|t| TextRun {
            pos: t.pos,
            size_px: t.size_px,
            color: t.color,
            align: match t.align {
                draw::TextAlign::Left => TextAlign::Left,
                draw::TextAlign::Center => TextAlign::Center,
                draw::TextAlign::Right => TextAlign::Right,
            },
            anchor: t.anchor,
            font: FontId(t.font.0),
            rotation: t.rotation,
            scale: t.scale,
            max_width: t.max_width,
            text: t.text.clone(),
        })
        .collect();
    (sprites, out_meshes, out_texts)
}

fn convert_layer_mask(m: &draw::LayerMask) -> SceneLayerMask {
    let (sprites, meshes, texts) = convert_draw_batch(&m.quads, &m.meshes, &m.texts);
    SceneLayerMask {
        mode: match m.mode {
            draw::MaskMode::Clip => MaskMode::Clip,
            draw::MaskMode::Alpha => MaskMode::Alpha,
            draw::MaskMode::Luma => MaskMode::Luma,
        },
        invert: m.invert,
        feather_px: m.feather_px,
        opacity: m.opacity,
        sprites,
        meshes,
        texts,
    }
}

impl RenderScene {
    /// Converts a GPU-agnostic `FramePacket` produced by a `GameMode` into a renderer scene,
    /// grouping sprite quads into stable instanced batches per `(texture, blend)`.
    pub fn from_frame_packet(packet: &draw::FramePacket) -> Self {
        let mut layers = Vec::with_capacity(packet.layers.len());
        for layer in &packet.layers {
            let mut sprites = Vec::new();
            let mut group_map: HashMap<(u32, u8), usize> = HashMap::new();
            for q in &layer.quads {
                let b_key = match q.blend {
                    draw::BlendMode::Alpha => 0u8,
                    draw::BlendMode::Additive => 1u8,
                };
                let key = (q.texture.0, b_key);
                let batch_idx = if let Some(&idx) = group_map.get(&key) {
                    idx
                } else {
                    let idx = sprites.len();
                    group_map.insert(key, idx);
                    sprites.push(SpriteBatch {
                        texture: TextureId(q.texture.0),
                        blend: if b_key == 0 {
                            BlendMode::Alpha
                        } else {
                            BlendMode::Additive
                        },
                        instances: Vec::new(),
                    });
                    idx
                };
                sprites[batch_idx].instances.push(SpriteInstance {
                    pos: q.pos,
                    size: q.size,
                    rotation: q.rotation,
                    uv_rect: q.uv_rect,
                    color: q.color,
                });
            }

            let meshes = layer
                .meshes
                .iter()
                .map(|m| MeshBatch {
                    texture: TextureId(m.texture.0),
                    blend: match m.blend {
                        draw::BlendMode::Alpha => BlendMode::Alpha,
                        draw::BlendMode::Additive => BlendMode::Additive,
                    },
                    vertices: m
                        .vertices
                        .iter()
                        .map(|v| MeshVertex {
                            pos: v.pos,
                            uv: v.uv,
                            color: v.color,
                        })
                        .collect(),
                    indices: m.indices.clone(),
                })
                .collect();

            let texts = layer
                .texts
                .iter()
                .map(|t| TextRun {
                    pos: t.pos,
                    size_px: t.size_px,
                    color: t.color,
                    align: match t.align {
                        draw::TextAlign::Left => TextAlign::Left,
                        draw::TextAlign::Center => TextAlign::Center,
                        draw::TextAlign::Right => TextAlign::Right,
                    },
                    anchor: t.anchor,
                    font: FontId(t.font.0),
                    rotation: t.rotation,
                    scale: t.scale,
                    max_width: t.max_width,
                    text: t.text.clone(),
                })
                .collect();

            layers.push(SceneLayer {
                layer_id: layer.layer_id,
                sort_key: layer.sort_key,
                clip_rect: layer.clip_rect,
                sprites,
                meshes,
                texts,
            });
        }

        let effects = packet
            .effects
            .iter()
            .map(|e| PostFxPass {
                sort_key: e.sort_key,
                shader: ShaderId(e.shader.0),
                params: e.params,
                target_range: e.target_range,
                exclusive: e.exclusive,
            })
            .collect();

        let layer_masks = packet
            .layer_masks
            .iter()
            .map(|(k, ms)| (*k, ms.iter().map(convert_layer_mask).collect()))
            .collect();
        let effect_blends = packet
            .effect_blends
            .iter()
            .map(|b| SceneEffectBlend {
                effect_sort_key: b.effect_sort_key,
                opacity: b.opacity,
                tint: b.tint,
                masks: b.masks.iter().map(convert_layer_mask).collect(),
            })
            .collect();

        RenderScene {
            clear_color: packet.clear_color,
            resolution: packet.resolution,
            music_time_secs: packet.music_time_secs,
            beat: packet.beat,
            layers,
            effects,
            layer_masks,
            effect_blends,
        }
    }
}
