use std::collections::HashMap;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

impl TextureId {
    pub const WHITE: Self = Self(0);
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FontId(pub u32);

impl FontId {
    pub const DEFAULT: Self = Self(0);
    /// Protocol theme heavy display face (`PlaylessProtocolDisplay` -> `UnboundedSans` -> `NotoSansSC-Bold`).
    pub const PROTOCOL_DISPLAY: Self = Self(u32::MAX);
    /// Protocol theme UI body/label face (`PlaylessProtocolBody` -> `NotoSansSC-Bold`).
    pub const PROTOCOL_BODY: Self = Self(u32::MAX - 1);
    /// Nocturne theme UI face (`PlusJakartaSans-Medium` -> `NotoSansSC`).
    pub const NOCTURNE_UI: Self = Self(u32::MAX - 2);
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
    /// Overlay wipe. Params: [open fraction, slope, axis, edge width], then RGBA.
    pub const SHUTTER: Self = Self(11);
    /// PhiZone native stage-space block displacement.
    /// Params: [amount_du, hz, seed, px_per_du], [stage_x, stage_y, stage_w, stage_h].
    pub const DISPLACE: Self = Self(12);

    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim().trim_start_matches('/');
        let base = trimmed.strip_suffix(".glsl").unwrap_or(trimmed);
        let base = base.strip_suffix("_2").unwrap_or(base);
        match base.to_ascii_lowercase().as_str() {
            "vignette" => Some(Self::VIGNETTE),
            "chromatic" => Some(Self::CHROMATIC),
            "grayscale" => Some(Self::GRAYSCALE),
            "fisheye" => Some(Self::FISHEYE),
            "glitch" => Some(Self::GLITCH),
            "noise" => Some(Self::NOISE),
            "pixel" => Some(Self::PIXEL),
            "radialblur" | "radial_blur" => Some(Self::RADIAL_BLUR),
            "circleblur" | "circle_blur" => Some(Self::CIRCLE_BLUR),
            "shockwave" => Some(Self::SHOCKWAVE),
            _ => None,
        }
    }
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

/// POD quad draw command shared cleanly across Rust modes and future WASM Component ABI.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadDraw {
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
    pub texture: TextureId,
    pub blend: BlendMode,
}

impl QuadDraw {
    #[inline]
    pub const fn solid(pos: [f32; 2], size: [f32; 2], rotation: f32, color: [f32; 4]) -> Self {
        Self {
            pos,
            size,
            rotation,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color,
            texture: TextureId::WHITE,
            blend: BlendMode::Alpha,
        }
    }

    #[inline]
    pub const fn solid_additive(
        pos: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        color: [f32; 4],
    ) -> Self {
        Self {
            pos,
            size,
            rotation,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color,
            texture: TextureId::WHITE,
            blend: BlendMode::Additive,
        }
    }

    #[inline]
    pub const fn textured(
        texture: TextureId,
        pos: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        uv_rect: [f32; 4],
        color: [f32; 4],
        blend: BlendMode,
    ) -> Self {
        Self {
            pos,
            size,
            rotation,
            uv_rect,
            color,
            texture,
            blend,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MeshVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshDraw {
    pub texture: TextureId,
    pub blend: BlendMode,
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextDirection {
    #[default]
    Auto,
    Ltr,
    Rtl,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextWritingMode {
    #[default]
    Horizontal,
    VerticalRl,
    VerticalLr,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextOrientation {
    #[default]
    Mixed,
    Upright,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlignMode {
    #[default]
    Start,
    Center,
    End,
    Justify,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextWrap {
    #[default]
    Word,
    Grapheme,
    None,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextOverflow {
    #[default]
    Clip,
    Ellipsis,
    Visible,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextStroke {
    pub color: [f32; 4],
    pub width_px: f32,
}

/// Inline styled span covering 0-based extended grapheme clusters `[range[0], range[1])`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextSpan {
    pub range: [usize; 2],
    pub font: Option<FontId>,
    pub fallback_fonts: Vec<FontId>,
    pub size_px: Option<f32>,
    pub tracking_px: Option<f32>,
    pub color: Option<[f32; 4]>,
    pub stroke: Option<TextStroke>,
    pub language: Option<String>,
    pub axes: Vec<([u8; 4], f32)>,
    pub features: Vec<([u8; 4], u32)>,
}

/// Per-grapheme-cluster transform and color multiplier applied after shaping and layout.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextClusterTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
    pub color_mul: [f32; 4],
}

impl Default for TextClusterTransform {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
            color_mul: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Optional rich typography configuration attached to [`TextDraw`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextTypography {
    pub fallback_fonts: Vec<FontId>,
    /// Unitless multiplier of `size_px` (`None` = font natural line metrics).
    pub line_height: Option<f32>,
    /// Extra inter-cluster advance in logical pixels (before `scale`).
    pub tracking_px: f32,
    pub direction: TextDirection,
    pub writing_mode: TextWritingMode,
    pub orientation: TextOrientation,
    /// Optional logical alignment override (`Start`/`Center`/`End`/`Justify`).
    pub align_mode: Option<TextAlignMode>,
    pub language: Option<String>,
    /// Optional layout box `[width_px, height_px]` for wrapping and overflow.
    pub box_size: Option<[f32; 2]>,
    pub wrap: TextWrap,
    pub overflow: TextOverflow,
    pub axes: Vec<([u8; 4], f32)>,
    pub features: Vec<([u8; 4], u32)>,
    pub stroke: Option<TextStroke>,
    pub spans: Vec<TextSpan>,
    pub cluster_transforms: Vec<TextClusterTransform>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextDraw {
    pub pos: [f32; 2],
    pub size_px: f32,
    pub color: [f32; 4],
    pub align: TextAlign,
    /// Normalized bounding-box anchor in Y-down coordinates (`[0, 0]` = top-left,
    /// `[0.5, 0.5]` = center, `[1, 1]` = bottom-right).
    pub anchor: [f32; 2],
    pub font: FontId,
    pub rotation: f32,
    pub scale: [f32; 2],
    /// Optional shrink-to-fit width limit (for HUD/UI labels; distinct from `typography.box_size`).
    pub max_width: Option<f32>,
    pub text: String,
    /// Optional rich typography layout, shaping, vertical mode, stroke, and cluster animation payload.
    pub typography: Option<Box<TextTypography>>,
}

impl TextDraw {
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
            typography: None,
        }
    }
}

/// Maximum scalar `f32` parameters per `EffectPass` (256 bytes = 16 `vec4<f32>` slots,
/// matching the WebGPU minimum dynamic uniform buffer offset alignment).
pub const FX_PARAM_COUNT: usize = 64;
pub const FX_PARAM_VEC4_COUNT: usize = FX_PARAM_COUNT / 4;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EffectPass {
    pub sort_key: i32,
    pub shader: ShaderId,
    pub params: [f32; FX_PARAM_COUNT],
    /// Half-open depth range `[min_sort_key, max_sort_key)` the shader applies to.
    pub target_range: (i32, i32),
    /// When two non-nested ranges partially overlap, `exclusive` gives this range priority.
    pub exclusive: bool,
}

#[derive(Clone, Debug, Default)]
pub struct RenderLayer {
    pub layer_id: u32,
    pub sort_key: i32,
    /// Optional scissor rectangle `[x, y, width, height]` in physical pixels.
    pub clip_rect: Option<[u32; 4]>,
    pub quads: Vec<QuadDraw>,
    pub meshes: Vec<MeshDraw>,
    pub texts: Vec<TextDraw>,
}

/// A semantic action area in the same physical pixel space as the drawing.
#[derive(Copy, Clone, Debug)]
pub struct ActionRegion {
    pub id: &'static str,
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
}

impl ActionRegion {
    pub fn contains(&self, pos: [f32; 2]) -> bool {
        let (s, c) = self.rotation.sin_cos();
        let dx = pos[0] - self.center[0];
        let dy = pos[1] - self.center[1];
        (dx * c + dy * s).abs() <= self.size[0] * 0.5
            && (dy * c - dx * s).abs() <= self.size[1] * 0.5
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskMode {
    Clip,
    Alpha,
    Luma,
}

/// Offscreen mask pass applied to a rendered layer or adjustment range.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMask {
    pub mode: MaskMode,
    pub invert: bool,
    pub feather_px: f32,
    pub opacity: f32,
    pub quads: Vec<QuadDraw>,
    pub meshes: Vec<MeshDraw>,
    pub texts: Vec<TextDraw>,
}

/// Optional opacity, tint, and mask modulation applied to an `EffectPass` range.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectBlend {
    pub effect_sort_key: i32,
    pub opacity: f32,
    pub tint: [f32; 4],
    pub masks: Vec<LayerMask>,
}

/// Layer-agnostic frame output submitted by a `GameMode` and consumed by any renderer backend.
#[derive(Clone, Debug)]
pub struct FramePacket {
    pub clear_color: [f32; 4],
    pub resolution: [f32; 2],
    pub music_time_secs: f32,
    pub beat: f32,
    pub layers: Vec<RenderLayer>,
    pub effects: Vec<EffectPass>,
    pub layer_masks: Vec<((u32, i32), Vec<LayerMask>)>,
    pub effect_blends: Vec<EffectBlend>,
    pub actions: Vec<ActionRegion>,
    layer_index: HashMap<(u32, i32), usize>,
}

impl Default for FramePacket {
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
            actions: Vec::new(),
            layer_index: HashMap::new(),
        }
    }
}

impl FramePacket {
    pub fn reset(&mut self, resolution: [f32; 2], music_time_secs: f32, beat: f32) {
        self.resolution = resolution;
        self.music_time_secs = music_time_secs;
        self.beat = beat;
        // Menu composition may append layers with identical keys while scrubbing.
        // Keep one reusable allocation per key, so repeated previews stay bounded.
        self.layer_index.clear();
        self.layers.retain_mut(|layer| {
            let idx = self.layer_index.len();
            let std::collections::hash_map::Entry::Vacant(slot) =
                self.layer_index.entry((layer.layer_id, layer.sort_key))
            else {
                return false;
            };
            slot.insert(idx);
            layer.clip_rect = None;
            layer.quads.clear();
            layer.meshes.clear();
            layer.texts.clear();
            true
        });
        self.effects.clear();
        self.layer_masks.clear();
        self.effect_blends.clear();
        self.actions.clear();
    }

    fn layer_mut(&mut self, layer_id: u32, sort_key: i32) -> &mut RenderLayer {
        if let Some(&pos) = self.layer_index.get(&(layer_id, sort_key)) {
            &mut self.layers[pos]
        } else {
            let pos = self.layers.len();
            self.layers.push(RenderLayer {
                layer_id,
                sort_key,
                clip_rect: None,
                quads: Vec::new(),
                meshes: Vec::new(),
                texts: Vec::new(),
            });
            self.layer_index.insert((layer_id, sort_key), pos);
            &mut self.layers[pos]
        }
    }

    pub fn push_quad(&mut self, layer_id: u32, sort_key: i32, quad: QuadDraw) {
        self.layer_mut(layer_id, sort_key).quads.push(quad);
    }

    pub fn push_mesh(&mut self, layer_id: u32, sort_key: i32, mesh: MeshDraw) {
        self.layer_mut(layer_id, sort_key).meshes.push(mesh);
    }

    pub fn push_text(&mut self, layer_id: u32, sort_key: i32, text: TextDraw) {
        self.layer_mut(layer_id, sort_key).texts.push(text);
    }

    pub fn push_effect(&mut self, effect: EffectPass) {
        self.effects.push(effect);
    }

    pub fn push_layer_masks(&mut self, layer_id: u32, sort_key: i32, masks: Vec<LayerMask>) {
        if !masks.is_empty() {
            self.layer_masks.push(((layer_id, sort_key), masks));
        }
    }

    pub fn push_effect_blend(&mut self, blend: EffectBlend) {
        self.effect_blends.push(blend);
    }

    pub fn set_clip_rect_except(&mut self, excluded_layer_id: u32, clip_rect: [u32; 4]) {
        for layer in &mut self.layers {
            if layer.layer_id != excluded_layer_id
                && (!layer.quads.is_empty() || !layer.meshes.is_empty() || !layer.texts.is_empty())
            {
                layer.clip_rect = Some(clip_rect);
            }
        }
    }

    pub fn sort_layers(&mut self) {
        self.layers.sort_by_key(|l| (l.sort_key, l.layer_id));
        self.effects.sort_by_key(|e| e.sort_key);
        self.layer_index.clear();
        for (idx, layer) in self.layers.iter().enumerate() {
            self.layer_index
                .insert((layer.layer_id, layer.sort_key), idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_preview_composition_keeps_one_empty_layer_per_key() {
        let mut frame = FramePacket::default();
        let quad = QuadDraw::solid([1.; 2], [2.; 2], 0., [1.; 4]);
        for _ in 0..100 {
            frame.push_quad(2, 9, quad);
            frame.layers.push(frame.layers[0].clone());
            frame.push_quad(2, 10, quad);
            frame.sort_layers();
            frame.reset([640., 360.], 0., 0.);
            assert_eq!(frame.layers.len(), 2);
            assert!(frame.layers.iter().all(|layer| layer.quads.is_empty()));
        }
        frame.push_quad(2, 10, quad);
        assert_eq!(frame.layers[1].quads, [quad]);
        assert!(frame.layers[0].quads.is_empty());
    }
}
