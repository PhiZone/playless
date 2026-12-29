use std::collections::HashMap;
use std::hash::{Hash, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::RwLock;

use swash::scale::{Render, ScaleContext, Source, StrikeWith};
use swash::zeno::{Cap, Fill, Format, Join, Stroke, Style};

use crate::error::AssetError;
use crate::text_layout::{
    FontFaceData, FontStackLookup, PositionedGlyph, ShapedPathCluster, ShapedTextLayout,
    SingleFontLookup, TextAlignMode, TextClusterTransform, TextLayoutStyle, TextStyleSpan,
    layout_rich_text, shape_clusters_for_path,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TextHorizontalAlign {
    Left,
    Center,
    Right,
}

/// Positioned textured quad emitted by any font backend for GPU rendering.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LayoutGlyphQuad {
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub uv_rect: [f32; 4],
}

/// Embedded lightweight Latin TrueType font (`Outfit`, ~54 KiB) used before a resource pack is applied.
pub const DEFAULT_FONT_TTF: &[u8] = include_bytes!("../assets/fonts/Outfit.ttf");

/// Embedded Nocturne UI Latin font (`Plus Jakarta Sans Medium`, ~94 KiB).
pub const NOCTURNE_UI_FONT_TTF: &[u8] =
    include_bytes!("../assets/fonts/PlusJakartaSans-Medium.ttf");

/// Embedded Protocol UI display Latin font (`Saira` wght=800 wdth=104, ~81 KiB).
pub const PROTOCOL_DISPLAY_FONT_TTF: &[u8] =
    include_bytes!("../assets/fonts/PlaylessProtocolDisplay.ttf");

/// Embedded Protocol UI body/label Latin font (`Saira` wght=600 wdth=104, ~81 KiB).
pub const PROTOCOL_BODY_FONT_TTF: &[u8] =
    include_bytes!("../assets/fonts/PlaylessProtocolBody.ttf");

static RUNTIME_CJK_FALLBACK: RwLock<Option<Vec<u8>>> = RwLock::new(None);
static RUNTIME_BOLD_CJK_FALLBACK: RwLock<Option<Vec<u8>>> = RwLock::new(None);
static RUNTIME_PROTOCOL_CJK_DISPLAY: RwLock<Option<Vec<u8>>> = RwLock::new(None);

/// Registers an external regular CJK fallback font (e.g. `NotoSansSC.ttf`) at runtime.
///
/// Following external-asset kernel conventions, multi-megabyte CJK fonts are never embedded
/// at compile time; host apps register them from an external asset pack or system font directory.
pub fn set_runtime_cjk_fallback_font(bytes: Vec<u8>) {
    if let Ok(mut guard) = RUNTIME_CJK_FALLBACK.write() {
        *guard = Some(bytes);
    }
}

/// Clears any registered runtime regular CJK fallback font.
pub fn clear_runtime_cjk_fallback_font() {
    if let Ok(mut guard) = RUNTIME_CJK_FALLBACK.write() {
        *guard = None;
    }
}

/// Returns a clone of the currently registered runtime regular CJK fallback font, if any.
pub fn runtime_cjk_fallback_font() -> Option<Vec<u8>> {
    RUNTIME_CJK_FALLBACK.read().ok().and_then(|g| g.clone())
}

/// Registers an external bold CJK fallback font (e.g. `NotoSansSC-Bold.ttf`) at runtime.
pub fn set_runtime_bold_cjk_fallback_font(bytes: Vec<u8>) {
    if let Ok(mut guard) = RUNTIME_BOLD_CJK_FALLBACK.write() {
        *guard = Some(bytes);
    }
}

/// Returns a clone of the currently registered runtime bold CJK fallback font, if any.
pub fn runtime_bold_cjk_fallback_font() -> Option<Vec<u8>> {
    RUNTIME_BOLD_CJK_FALLBACK
        .read()
        .ok()
        .and_then(|g| g.clone())
}

/// Registers an external Protocol display CJK font (e.g. `UnboundedSans-Regular.otf`) at runtime.
pub fn set_runtime_protocol_cjk_display_font(bytes: Vec<u8>) {
    if let Ok(mut guard) = RUNTIME_PROTOCOL_CJK_DISPLAY.write() {
        *guard = Some(bytes);
    }
}

/// Returns a clone of the currently registered runtime Protocol display CJK font, if any.
pub fn runtime_protocol_cjk_display_font() -> Option<Vec<u8>> {
    RUNTIME_PROTOCOL_CJK_DISPLAY
        .read()
        .ok()
        .and_then(|g| g.clone())
}

/// Convenience helper for native hosts to load external CJK fallback fonts from a directory
/// containing `NotoSansSC.ttf`, `NotoSansSC-Bold.ttf`, and/or `UnboundedSans-Regular.otf`.
/// Returns the number of font files successfully loaded.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_runtime_cjk_fonts_from_dir(fonts_dir: &Path) -> usize {
    let mut loaded = 0usize;
    if let Ok(bytes) = std::fs::read(fonts_dir.join("NotoSansSC.ttf")) {
        set_runtime_cjk_fallback_font(bytes);
        loaded += 1;
    }
    if let Ok(bytes) = std::fs::read(fonts_dir.join("NotoSansSC-Bold.ttf")) {
        set_runtime_bold_cjk_fallback_font(bytes);
        loaded += 1;
    }
    if let Ok(bytes) = std::fs::read(fonts_dir.join("UnboundedSans-Regular.otf")) {
        set_runtime_protocol_cjk_display_font(bytes);
        loaded += 1;
    }
    loaded
}

/// Converts a legacy height-normalized UI scale factor into an equivalent standard em-size
/// scale factor so UI themes maintain exact pixel sizing across embedded and runtime CJK fonts.
fn calibrate_ui_face_scale(bytes: &[u8], height_scale: f32) -> f32 {
    let Some(fref) = swash::FontRef::from_index(bytes, 0) else {
        return height_scale;
    };
    let m = fref.metrics(&[]);
    let upem = m.units_per_em.max(1) as f32;
    let ratio = ((m.ascent + m.descent.abs()) / upem).max(0.1);
    height_scale / ratio
}

/// Default font stack: embedded `Outfit` for Latin, plus any host-registered CJK fallback face.
pub fn default_font_stack() -> Vec<Vec<u8>> {
    let mut faces = vec![DEFAULT_FONT_TTF.to_vec()];
    if let Some(cjk) = runtime_cjk_fallback_font() {
        faces.push(cjk);
    }
    faces
}

/// Calibrated Nocturne UI font stack: `Plus Jakarta Sans Medium` + optional runtime CJK regular.
pub fn nocturne_ui_font_faces() -> Vec<(Vec<u8>, f32)> {
    let mut faces = vec![(
        NOCTURNE_UI_FONT_TTF.to_vec(),
        calibrate_ui_face_scale(NOCTURNE_UI_FONT_TTF, 1.0),
    )];
    if let Some(cjk) = runtime_cjk_fallback_font() {
        let s = calibrate_ui_face_scale(&cjk, 0.98);
        faces.push((cjk, s));
    }
    faces
}

/// Calibrated Protocol UI display font stack: `Saira 800` + optional runtime CJK display/bold faces.
pub fn protocol_display_font_faces() -> Vec<(Vec<u8>, f32)> {
    let mut faces = vec![(
        PROTOCOL_DISPLAY_FONT_TTF.to_vec(),
        calibrate_ui_face_scale(PROTOCOL_DISPLAY_FONT_TTF, 1.0),
    )];
    if let Some(cjk_display) = runtime_protocol_cjk_display_font() {
        let s = calibrate_ui_face_scale(&cjk_display, 0.87);
        faces.push((cjk_display, s));
    }
    if let Some(cjk_bold) = runtime_bold_cjk_fallback_font().or_else(runtime_cjk_fallback_font) {
        let s = calibrate_ui_face_scale(&cjk_bold, 0.73);
        faces.push((cjk_bold, s));
    }
    faces
}

/// Calibrated Protocol UI body/label font stack: `Saira 600` + optional runtime CJK bold/regular.
pub fn protocol_body_font_faces() -> Vec<(Vec<u8>, f32)> {
    let mut faces = vec![(
        PROTOCOL_BODY_FONT_TTF.to_vec(),
        calibrate_ui_face_scale(PROTOCOL_BODY_FONT_TTF, 1.0),
    )];
    if let Some(cjk_bold) = runtime_bold_cjk_fallback_font().or_else(runtime_cjk_fallback_font) {
        let s = calibrate_ui_face_scale(&cjk_bold, 0.73);
        faces.push((cjk_bold, s));
    }
    faces
}

fn font_has_cjk_glyph(font_bytes: &[u8]) -> bool {
    let Some(font) = swash::FontRef::from_index(font_bytes, 0) else {
        return false;
    };
    let cm = font.charmap();
    ['中', '文', '你', '体', 'あ', 'ア', '한']
        .into_iter()
        .any(|ch| cm.map(ch) != 0)
}

/// Appends the host-registered CJK fallback face (if present) unless one of `faces` already covers CJK.
pub fn with_default_cjk_fallback(mut faces: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let Some(cjk) = runtime_cjk_fallback_font() else {
        return faces;
    };
    let has_cjk = faces
        .iter()
        .any(|bytes| bytes.as_slice() == cjk.as_slice() || font_has_cjk_glyph(bytes));
    if !has_cjk {
        faces.push(cjk);
    }
    faces
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct GlyphCacheKey {
    face_idx: u16,
    glyph_id: u16,
    qpx: u16,
    var_hash: u64,
    /// Quantized stroke width in quarter-pixels (`0` = fill pass).
    stroke_qpx: u16,
}

#[derive(Copy, Clone, Debug)]
struct CachedGlyph {
    /// Pixel box inside atlas `[qx, qy, qw, qh]` (already includes 1px transparent quad margin).
    atlas_rect: [u32; 4],
    uv_rect: [f32; 4],
    /// Unpadded tight glyph `[left, top]` relative to baseline origin (`top` is Y-up in swash).
    placement_px: [f32; 2],
    /// Quad size in rasterized pixels (`[gw + 2, gh + 2]`, or `[0, 0]` for empty/whitespace).
    quad_px: [f32; 2],
}

/// Quantizes 2.14 normalized variation coordinates to 1/256 axis steps to avoid atlas churn
/// during continuous variable-font animations while keeping visual transitions smooth.
fn hash_quantized_coords(coords: &[i16]) -> (u64, Vec<i16>) {
    if coords.is_empty() || coords.iter().all(|&c| c == 0) {
        return (0, Vec::new());
    }
    let mut quantized = Vec::with_capacity(coords.len());
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for &c in coords {
        let q = ((c as i32 + 32) / 64 * 64).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        quantized.push(q);
        q.hash(&mut hasher);
    }
    (hasher.finish(), quantized)
}

/// Lightweight CPU-side font stack for accurate shaped path-text & metric queries
/// without allocating a GPU texture atlas.
#[derive(Clone, Debug)]
pub struct FontMetrics {
    faces: Vec<FontFaceData>,
}

impl FontMetrics {
    pub fn from_font_bytes(font_files: &[Vec<u8>]) -> Result<Self, AssetError> {
        let mut faces = Vec::with_capacity(font_files.len());
        for (idx, bytes) in font_files.iter().enumerate() {
            let face = FontFaceData::from_bytes(bytes.clone(), 1.0)
                .map_err(|e| AssetError(format!("invalid font face #{idx}: {e}")))?;
            faces.push(face);
        }
        if faces.is_empty() {
            return Err(AssetError("at least one font face is required".to_string()));
        }
        Ok(Self { faces })
    }

    pub fn default_stack() -> Self {
        let files = default_font_stack();
        Self::from_font_bytes(&files).expect("embedded default font stack must load")
    }

    #[inline]
    pub fn faces(&self) -> &[FontFaceData] {
        &self.faces
    }

    /// Returns shaped per-cluster horizontal advances (including kerning and `tracking`) at `size`.
    pub fn measure_char_advances(&self, text: &str, size: f32, tracking: f32) -> Vec<f32> {
        let style = TextLayoutStyle {
            size_px: size.max(1e-3),
            tracking_px: tracking,
            ..Default::default()
        };
        let lookup = SingleFontLookup {
            font_id: 0,
            faces: &self.faces,
        };
        shape_clusters_for_path(text, &style, &[], &lookup)
            .into_iter()
            .map(|c| c.advance)
            .collect()
    }

    /// Shapes `text` into grapheme clusters for path-following layout across `lookup`.
    pub fn shape_for_path(
        text: &str,
        style: &TextLayoutStyle,
        spans: &[TextStyleSpan],
        lookup: &dyn FontStackLookup,
    ) -> Vec<ShapedPathCluster> {
        shape_clusters_for_path(text, style, spans, lookup)
    }
}

/// On-demand TrueType/OpenType alpha-coverage glyph atlas backed by `swash` & `harfrust`,
/// with fallback font chain, variable font axes, vector stroke rasterization, shelf packing,
/// 2px transparent gutter (zero UV bleed), and automatic atlas growth.
pub struct DynamicAlphaFontAtlas {
    faces: Vec<FontFaceData>,
    scaler_ctx: ScaleContext,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    cache: HashMap<GlyphCacheKey, CachedGlyph>,
    pub dirty: bool,
}

impl std::fmt::Debug for DynamicAlphaFontAtlas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicAlphaFontAtlas")
            .field("faces", &self.faces.len())
            .field("width", &self.width)
            .field("height", &self.height)
            .field("cached_glyphs", &self.cache.len())
            .field("dirty", &self.dirty)
            .finish()
    }
}

impl DynamicAlphaFontAtlas {
    pub fn from_font_bytes(font_files: &[Vec<u8>]) -> Result<Self, AssetError> {
        let weighted: Vec<(Vec<u8>, f32)> = font_files
            .iter()
            .map(|bytes| (bytes.clone(), 1.0))
            .collect();
        Self::from_font_faces(&weighted)
    }

    pub fn from_font_faces(font_faces: &[(Vec<u8>, f32)]) -> Result<Self, AssetError> {
        let mut faces = Vec::with_capacity(font_faces.len());
        for (idx, (bytes, scale)) in font_faces.iter().enumerate() {
            let face = FontFaceData::from_bytes(bytes.clone(), *scale)
                .map_err(|e| AssetError(format!("invalid font face #{idx}: {e}")))?;
            faces.push(face);
        }
        if faces.is_empty() {
            return Err(AssetError(
                "at least one TrueType/OpenType font face is required".to_string(),
            ));
        }

        let width = 512_u32;
        let height = 512_u32;
        Ok(Self {
            faces,
            scaler_ctx: ScaleContext::new(),
            width,
            height,
            rgba: vec![0u8; (width * height * 4) as usize],
            shelf_x: 0,
            shelf_y: 0,
            shelf_h: 0,
            cache: HashMap::new(),
            dirty: true,
        })
    }

    #[inline]
    pub fn faces(&self) -> &[FontFaceData] {
        &self.faces
    }

    #[inline]
    pub fn quantize_px(size_px: f32) -> u16 {
        // High-DPI displays (e.g. iPad / 4K) draw countdown digits past 256px em-size;
        // 1024px keeps native 1:1 rasterization while staying safely inside the 4096px atlas cap.
        size_px.clamp(1.0, 1024.0).round() as u16
    }

    #[inline]
    fn quantize_stroke_qpx(stroke_px: f32) -> u16 {
        if stroke_px <= 1e-3 {
            0
        } else {
            (stroke_px.clamp(0.25, 256.0) * 4.0).round() as u16
        }
    }

    /// Ensures one specific shaped glyph (fill or stroke pass) is rasterized into the atlas.
    /// Returns `true` if the atlas texture contents or dimensions changed.
    pub fn ensure_glyph(
        &mut self,
        face_idx: u16,
        glyph_id: u16,
        size_px: f32,
        coords: &[i16],
        stroke_px: f32,
    ) -> bool {
        let qpx = Self::quantize_px(size_px);
        let stroke_qpx = Self::quantize_stroke_qpx(stroke_px);
        let (var_hash, qcoords) = hash_quantized_coords(coords);
        let key = GlyphCacheKey {
            face_idx,
            glyph_id,
            qpx,
            var_hash,
            stroke_qpx,
        };
        if self.cache.contains_key(&key) {
            return false;
        }
        let mutated = self.rasterize_glyph(key, &qcoords);
        if mutated {
            self.dirty = true;
        }
        mutated
    }

    /// Ensures all glyphs produced by a [`ShapedTextLayout`] belonging to `font_id` are cached.
    pub fn ensure_shaped_glyphs(&mut self, layout: &ShapedTextLayout, font_id: u32) -> bool {
        let mut mutated = false;
        for g in &layout.glyphs {
            if g.font_id != font_id {
                continue;
            }
            if self.ensure_glyph(g.face_index, g.glyph_id, g.size_px, &g.normalized_coords, 0.0) {
                mutated = true;
            }
            if let Some(st) = g.stroke
                && st.width_px > 1e-3
                && st.color[3] > 1e-4
                && self.ensure_glyph(
                    g.face_index,
                    g.glyph_id,
                    g.size_px,
                    &g.normalized_coords,
                    st.width_px,
                )
            {
                mutated = true;
            }
        }
        mutated
    }

    /// Convenience helper ensuring all shaped glyphs of plain `text` at `size_px` are rasterized.
    pub fn ensure_text(&mut self, text: &str, size_px: f32) -> bool {
        let style = TextLayoutStyle {
            size_px,
            ..Default::default()
        };
        let layout = {
            let lookup = SingleFontLookup {
                font_id: 0,
                faces: &self.faces,
            };
            layout_rich_text(text, &style, &[], &[], &lookup)
        };
        self.ensure_shaped_glyphs(&layout, 0)
    }

    fn rasterize_glyph(&mut self, key: GlyphCacheKey, qcoords: &[i16]) -> bool {
        let Some(face) = self.faces.get(key.face_idx as usize) else {
            return false;
        };
        let font_ref = face.swash_ref();
        let mut builder = self
            .scaler_ctx
            .builder(font_ref)
            .size(key.qpx as f32)
            .hint(false);
        if !qcoords.is_empty() {
            builder = builder.normalized_coords(qcoords);
        }
        let mut scaler = builder.build();

        let mut stroke_style = Stroke::new(key.stroke_qpx as f32 * 0.25);
        stroke_style.join(Join::Round).cap(Cap::Round);
        let render_style = if key.stroke_qpx > 0 {
            Style::Stroke(stroke_style)
        } else {
            Style::Fill(Fill::NonZero)
        };

        let Some(image) = Render::new(&[
            Source::Outline,
            Source::Bitmap(StrikeWith::BestFit),
        ])
        .format(Format::Alpha)
        .style(render_style)
        .render(&mut scaler, key.glyph_id) else {
            self.cache.insert(
                key,
                CachedGlyph {
                    atlas_rect: [0, 0, 0, 0],
                    uv_rect: [0.0; 4],
                    placement_px: [0.0, 0.0],
                    quad_px: [0.0, 0.0],
                },
            );
            return false;
        };

        let gw = image.placement.width;
        let gh = image.placement.height;
        if gw == 0 || gh == 0 {
            self.cache.insert(
                key,
                CachedGlyph {
                    atlas_rect: [0, 0, 0, 0],
                    uv_rect: [0.0; 4],
                    placement_px: [0.0, 0.0],
                    quad_px: [0.0, 0.0],
                },
            );
            return false;
        }

        // Glyph pixels sit at cell [2..gw+2); the quad covers cell [1..gw+3),
        // leaving a 1px transparent pad inside the quad and a 1px guard ring outside.
        let cell_w = gw + 4;
        let cell_h = gh + 4;
        let (ax, ay) = self.allocate_rect(cell_w, cell_h);

        {
            let w = self.width;
            let rgba = &mut self.rgba;
            match image.content {
                swash::scale::image::Content::Mask => {
                    for y in 0..gh {
                        let src_row = (y * gw) as usize;
                        for x in 0..gw {
                            let a = image.data[src_row + x as usize];
                            if a > 0 {
                                let dst = (((ay + 2 + y) * w + (ax + 2 + x)) * 4) as usize;
                                rgba[dst] = 255;
                                rgba[dst + 1] = 255;
                                rgba[dst + 2] = 255;
                                rgba[dst + 3] = rgba[dst + 3].max(a);
                            }
                        }
                    }
                }
                swash::scale::image::Content::Color
                | swash::scale::image::Content::SubpixelMask => {
                    for y in 0..gh {
                        for x in 0..gw {
                            let src = ((y * gw + x) * 4) as usize;
                            let a = image.data.get(src + 3).copied().unwrap_or(0);
                            if a > 0 {
                                let dst = (((ay + 2 + y) * w + (ax + 2 + x)) * 4) as usize;
                                rgba[dst] = 255;
                                rgba[dst + 1] = 255;
                                rgba[dst + 2] = 255;
                                rgba[dst + 3] = rgba[dst + 3].max(a);
                            }
                        }
                    }
                }
            }
        }

        let quad_x = ax + 1;
        let quad_y = ay + 1;
        let quad_w = gw + 2;
        let quad_h = gh + 2;
        let uv_rect = [
            quad_x as f32 / self.width as f32,
            quad_y as f32 / self.height as f32,
            (quad_x + quad_w) as f32 / self.width as f32,
            (quad_y + quad_h) as f32 / self.height as f32,
        ];

        self.cache.insert(
            key,
            CachedGlyph {
                atlas_rect: [quad_x, quad_y, quad_w, quad_h],
                uv_rect,
                placement_px: [image.placement.left as f32, image.placement.top as f32],
                quad_px: [quad_w as f32, quad_h as f32],
            },
        );
        true
    }

    fn allocate_rect(&mut self, w: u32, h: u32) -> (u32, u32) {
        if self.shelf_x + w > self.width {
            self.shelf_x = 0;
            self.shelf_y += self.shelf_h;
            self.shelf_h = 0;
        }
        while self.shelf_y + h > self.height || w > self.width {
            self.grow_atlas();
        }
        let pos = (self.shelf_x, self.shelf_y);
        self.shelf_x += w;
        self.shelf_h = self.shelf_h.max(h);
        pos
    }

    fn grow_atlas(&mut self) {
        let old_w = self.width;
        let old_h = self.height;
        let new_w = (old_w * 2).min(4096);
        let new_h = (old_h * 2).min(4096);
        if new_w == old_w && new_h == old_h {
            self.rgba.fill(0);
            self.cache.clear();
            self.shelf_x = 0;
            self.shelf_y = 0;
            self.shelf_h = 0;
            return;
        }

        let mut new_rgba = vec![0u8; (new_w * new_h * 4) as usize];
        let old_stride = (old_w * 4) as usize;
        let new_stride = (new_w * 4) as usize;
        for row in 0..old_h as usize {
            let s = row * old_stride;
            let d = row * new_stride;
            new_rgba[d..d + old_stride].copy_from_slice(&self.rgba[s..s + old_stride]);
        }
        self.rgba = new_rgba;
        self.width = new_w;
        self.height = new_h;

        for cached in self.cache.values_mut() {
            let [qx, qy, qw, qh] = cached.atlas_rect;
            if qw > 0 && qh > 0 {
                cached.uv_rect = [
                    qx as f32 / new_w as f32,
                    qy as f32 / new_h as f32,
                    (qx + qw) as f32 / new_w as f32,
                    (qy + qh) as f32 / new_h as f32,
                ];
            }
        }
    }

    /// Emits a GPU-ready [`LayoutGlyphQuad`] for one [`PositionedGlyph`] (either fill or stroke pass).
    pub fn emit_positioned_glyph(
        &self,
        glyph: &PositionedGlyph,
        stroke_px: f32,
        origin: [f32; 2],
        node_scale: [f32; 2],
        node_rotation: f32,
    ) -> Option<LayoutGlyphQuad> {
        let qpx = Self::quantize_px(glyph.size_px);
        let stroke_qpx = Self::quantize_stroke_qpx(stroke_px);
        let (var_hash, _) = hash_quantized_coords(&glyph.normalized_coords);
        let key = GlyphCacheKey {
            face_idx: glyph.face_index,
            glyph_id: glyph.glyph_id,
            qpx,
            var_hash,
            stroke_qpx,
        };
        let cached = self.cache.get(&key)?;
        if cached.quad_px[0] <= 0.0 || cached.quad_px[1] <= 0.0 {
            return None;
        }

        let pixel_aligned = !glyph.sideways
            && node_rotation.abs() < 1e-6
            && glyph.rotation.abs() < 1e-6
            && (node_scale[0] - 1.0).abs() < 1e-4
            && (node_scale[1] - 1.0).abs() < 1e-4
            && (glyph.scale[0] - 1.0).abs() < 1e-4
            && (glyph.scale[1] - 1.0).abs() < 1e-4;

        if pixel_aligned {
            let baseline_y = (origin[1] + glyph.pen_pos[1]).round();
            let glyph_left = (origin[0] + glyph.pen_pos[0] + cached.placement_px[0]).round();
            let quad_left = glyph_left - 1.0;
            let quad_top = baseline_y - cached.placement_px[1] - 1.0;
            let qw = cached.quad_px[0];
            let qh = cached.quad_px[1];
            return Some(LayoutGlyphQuad {
                pos: [quad_left + qw * 0.5, quad_top + qh * 0.5],
                size: [qw, qh],
                rotation: 0.0,
                uv_rect: cached.uv_rect,
            });
        }

        let ratio = glyph.size_px / qpx as f32;
        let qw = cached.quad_px[0] * ratio;
        let qh = cached.quad_px[1] * ratio;

        // Quad center relative to pen baseline origin in unrotated glyph coordinates.
        let rel_cx = (cached.placement_px[0] - 1.0) * ratio + qw * 0.5;
        let rel_cy = (-cached.placement_px[1] - 1.0) * ratio + qh * 0.5;

        // Step 1: Intrinsic sideways orientation (+90 deg CW around `pen_pos`) in vertical mixed mode.
        let (base_x, base_y, base_rot) = if glyph.sideways {
            (
                glyph.pen_pos[0] - rel_cy,
                glyph.pen_pos[1] + rel_cx,
                std::f32::consts::FRAC_PI_2,
            )
        } else {
            (glyph.pen_pos[0] + rel_cx, glyph.pen_pos[1] + rel_cy, 0.0)
        };

        // Step 2: Optional cluster-level scale & rotation around `local_pivot`.
        let has_cluster_xform = glyph.rotation.abs() > 1e-6
            || (glyph.scale[0] - 1.0).abs() > 1e-4
            || (glyph.scale[1] - 1.0).abs() > 1e-4;
        let (local_cx, local_cy) = if has_cluster_xform {
            let dx = (base_x - glyph.local_pivot[0]) * glyph.scale[0];
            let dy = (base_y - glyph.local_pivot[1]) * glyph.scale[1];
            let (gs, gc) = glyph.rotation.sin_cos();
            (
                glyph.local_pivot[0] + dx * gc - dy * gs,
                glyph.local_pivot[1] + dx * gs + dy * gc,
            )
        } else {
            (base_x, base_y)
        };

        let sx = local_cx * node_scale[0];
        let sy = local_cy * node_scale[1];
        let (ns, nc) = node_rotation.sin_cos();
        let rx = sx * nc - sy * ns;
        let ry = sx * ns + sy * nc;

        let (quad_sx, quad_sy) = if glyph.sideways {
            (
                (node_scale[1] * glyph.scale[1]).abs(),
                (node_scale[0] * glyph.scale[0]).abs(),
            )
        } else {
            (
                (node_scale[0] * glyph.scale[0]).abs(),
                (node_scale[1] * glyph.scale[1]).abs(),
            )
        };

        Some(LayoutGlyphQuad {
            pos: [origin[0] + rx, origin[1] + ry],
            size: [qw * quad_sx, qh * quad_sy],
            rotation: node_rotation + base_rot + glyph.rotation,
            uv_rect: cached.uv_rect,
        })
    }

    pub fn measure_width(&self, text: &str, size_px: f32) -> f32 {
        let style = TextLayoutStyle {
            size_px,
            ..Default::default()
        };
        let lookup = SingleFontLookup {
            font_id: 0,
            faces: &self.faces,
        };
        layout_rich_text(text, &style, &[], &[], &lookup).width
    }

    /// Convenience single-font layout wrapper (used by tests and simple callers).
    pub fn layout_text(
        &self,
        text: &str,
        pos: [f32; 2],
        size_px: f32,
        align: TextHorizontalAlign,
        anchor: [f32; 2],
        scale: [f32; 2],
        rotation: f32,
    ) -> Vec<LayoutGlyphQuad> {
        let style = TextLayoutStyle {
            size_px,
            align: match align {
                TextHorizontalAlign::Left => TextAlignMode::Start,
                TextHorizontalAlign::Center => TextAlignMode::Center,
                TextHorizontalAlign::Right => TextAlignMode::End,
            },
            anchor,
            ..Default::default()
        };
        let lookup = SingleFontLookup {
            font_id: 0,
            faces: &self.faces,
        };
        let shaped = layout_rich_text(text, &style, &[], &[], &lookup);
        let mut out = Vec::with_capacity(shaped.glyphs.len());
        for g in &shaped.glyphs {
            if let Some(q) = self.emit_positioned_glyph(g, 0.0, pos, scale, rotation) {
                out.push(q);
            }
        }
        out
    }

    /// Full rich single-font layout helper returning emitted quads (with optional stroke pass).
    pub fn layout_rich(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        spans: &[TextStyleSpan],
        cluster_transforms: &[TextClusterTransform],
        pos: [f32; 2],
        scale: [f32; 2],
        rotation: f32,
    ) -> Vec<(LayoutGlyphQuad, [f32; 4])> {
        let shaped = {
            let lookup = SingleFontLookup {
                font_id: style.font,
                faces: &self.faces,
            };
            layout_rich_text(text, style, spans, cluster_transforms, &lookup)
        };
        self.ensure_shaped_glyphs(&shaped, style.font);
        let mut out = Vec::with_capacity(shaped.glyphs.len() * 2);
        for g in &shaped.glyphs {
            if let Some(st) = g.stroke
                && st.width_px > 1e-3
                && st.color[3] > 1e-4
                && let Some(q) = self.emit_positioned_glyph(g, st.width_px, pos, scale, rotation)
            {
                out.push((q, st.color));
            }
        }
        for g in &shaped.glyphs {
            if let Some(q) = self.emit_positioned_glyph(g, 0.0, pos, scale, rotation) {
                out.push((q, g.color));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_layout::{
        TextDirection, TextOrientation, TextOverflowMode, TextStrokeStyle, TextWrapMode,
        TextWritingMode,
    };

    #[test]
    fn dynamic_alpha_atlas_caches_glyphs_without_bleeding() {
        let ttf = DEFAULT_FONT_TTF.to_vec();
        let mut atlas = DynamicAlphaFontAtlas::from_font_bytes(&[ttf]).expect("load Outfit.ttf");
        assert!(atlas.ensure_text("COMBO AUTOPLAY 0123456789", 34.0));
        assert!(!atlas.ensure_text("COMBO", 34.0));
        let quads = atlas.layout_text(
            "COMBO",
            [100.0, 50.0],
            34.0,
            TextHorizontalAlign::Center,
            [0.5, 0.5],
            [1.0, 1.0],
            0.0,
        );
        assert_eq!(quads.len(), 5);
    }

    #[test]
    fn dynamic_alpha_pixel_aligns_axis_aligned_text() {
        let ttf = DEFAULT_FONT_TTF.to_vec();
        let mut atlas = DynamicAlphaFontAtlas::from_font_bytes(&[ttf]).expect("load Outfit.ttf");
        assert!(atlas.ensure_text("123", 12.8));
        let quads = atlas.layout_text(
            "123",
            [10.3, 20.7],
            12.8,
            TextHorizontalAlign::Left,
            [0.0, 0.5],
            [1.0, 1.0],
            0.0,
        );
        assert_eq!(quads.len(), 3);
        for q in &quads {
            assert_eq!(q.size[0].fract(), 0.0);
            assert_eq!(q.size[1].fract(), 0.0);
            assert_eq!((q.pos[0] - q.size[0] * 0.5).fract(), 0.0);
            assert_eq!((q.pos[1] - q.size[1] * 0.5).fract(), 0.0);
        }
    }

    #[test]
    fn dynamic_alpha_multiline_left_aligns_lines_within_centered_box() {
        let ttf = DEFAULT_FONT_TTF.to_vec();
        let mut atlas = DynamicAlphaFontAtlas::from_font_bytes(&[ttf]).expect("load Outfit.ttf");
        let text = "AB\nABCDEFGH";
        assert!(atlas.ensure_text(text, 32.0));
        let single_w = atlas.measure_width("ABCDEFGH", 32.0);
        let multi_w = atlas.measure_width(text, 32.0);
        assert!(
            (multi_w - single_w).abs() < 1e-3,
            "multi_w={multi_w} single_w={single_w}"
        );
        let quads = atlas.layout_text(
            text,
            [200.0, 100.0],
            32.0,
            TextHorizontalAlign::Left,
            [0.5, 0.5],
            [1.0, 1.0],
            0.0,
        );
        assert_eq!(quads.len(), 10);
        let line0_first = quads[0];
        let line1_first = quads[2];
        assert!(
            line0_first.pos[1] < line1_first.pos[1] - 10.0,
            "second line must render below first line"
        );
        let l0_left = line0_first.pos[0] - line0_first.size[0] * 0.5;
        let l1_left = line1_first.pos[0] - line1_first.size[0] * 0.5;
        assert!(
            (l0_left - l1_left).abs() <= 1.5,
            "multiline centered block must left-align lines: l0_left={l0_left} l1_left={l1_left}"
        );
        let min_x = quads
            .iter()
            .map(|q| q.pos[0] - q.size[0] * 0.5)
            .fold(f32::INFINITY, f32::min);
        let max_x = quads
            .iter()
            .map(|q| q.pos[0] + q.size[0] * 0.5)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (0.5 * (min_x + max_x) - 200.0).abs() < 4.0,
            "overall bounding box must stay centered around pos.x=200: min={min_x} max={max_x}"
        );

        let tr_quads = atlas.layout_text(
            text,
            [300.0, 50.0],
            32.0,
            TextHorizontalAlign::Left,
            [1.0, 0.0],
            [1.0, 1.0],
            0.0,
        );
        let tr_min_y = tr_quads
            .iter()
            .map(|q| q.pos[1] - q.size[1] * 0.5)
            .fold(f32::INFINITY, f32::min);
        let tr_max_x = tr_quads
            .iter()
            .map(|q| q.pos[0] + q.size[0] * 0.5)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            tr_min_y >= 48.0,
            "top-anchored text must sit below pos.y=50: min_y={tr_min_y}"
        );
        assert!(
            (tr_max_x - 300.0).abs() < 4.0,
            "right-anchored text must end near pos.x=300: max_x={tr_max_x}"
        );

        let bc_quads = atlas.layout_text(
            text,
            [200.0, 300.0],
            32.0,
            TextHorizontalAlign::Center,
            [0.5, 1.0],
            [1.0, 1.0],
            0.0,
        );
        let bc_max_y = bc_quads
            .iter()
            .map(|q| q.pos[1] + q.size[1] * 0.5)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            bc_max_y <= 302.0,
            "bottom-anchored text must sit above pos.y=300: max_y={bc_max_y}"
        );
    }

    #[test]
    fn explicit_line_height_tracking_wrap_ellipsis_vertical_and_stroke() {
        let ttf = DEFAULT_FONT_TTF.to_vec();
        let mut atlas = DynamicAlphaFontAtlas::from_font_bytes(&[ttf]).expect("load Outfit.ttf");
        let lookup = SingleFontLookup {
            font_id: 0,
            faces: atlas.faces(),
        };

        // 1. Explicit lineHeight = 1.0 vs 2.0 controls exact baseline pitch.
        let s1 = TextLayoutStyle {
            size_px: 40.0,
            line_height: Some(1.0),
            ..Default::default()
        };
        let s2 = TextLayoutStyle {
            size_px: 40.0,
            line_height: Some(2.0),
            ..Default::default()
        };
        let l1 = layout_rich_text("AA\nBB", &s1, &[], &[], &lookup);
        let l2 = layout_rich_text("AA\nBB", &s2, &[], &[], &lookup);
        let pitch1 = l1.glyphs[2].pen_pos[1] - l1.glyphs[0].pen_pos[1];
        let pitch2 = l2.glyphs[2].pen_pos[1] - l2.glyphs[0].pen_pos[1];
        assert!((pitch1 - 40.0).abs() < 0.5, "pitch1={pitch1}");
        assert!((pitch2 - 80.0).abs() < 0.5, "pitch2={pitch2}");

        // 2. Tracking expands advance between clusters without adding trailing slack.
        let st0 = TextLayoutStyle {
            size_px: 32.0,
            tracking_px: 0.0,
            ..Default::default()
        };
        let st1 = TextLayoutStyle {
            size_px: 32.0,
            tracking_px: 10.0,
            ..Default::default()
        };
        let w0 = layout_rich_text("ABCD", &st0, &[], &[], &lookup).width;
        let w1 = layout_rich_text("ABCD", &st1, &[], &[], &lookup).width;
        assert!(
            ((w1 - w0) - 30.0).abs() < 0.5,
            "3 inter-cluster gaps * 10px expected, got {}",
            w1 - w0
        );

        // 3. Box wrapping + justify + ellipsis overflow.
        let swrap = TextLayoutStyle {
            size_px: 24.0,
            box_size: Some([120.0, 0.0]),
            wrap: TextWrapMode::Word,
            align: TextAlignMode::Justify,
            ..Default::default()
        };
        let lw = layout_rich_text("Hello world from playless typography", &swrap, &[], &[], &lookup);
        assert!(lw.line_count >= 3, "expected word wrap into >=3 lines, got {}", lw.line_count);

        let sell = TextLayoutStyle {
            size_px: 24.0,
            box_size: Some([90.0, 30.0]),
            wrap: TextWrapMode::None,
            overflow: TextOverflowMode::Ellipsis,
            ..Default::default()
        };
        let le = layout_rich_text("ABCDEFGHIJKLMNOP", &sell, &[], &[], &lookup);
        assert!(le.width <= 91.0, "ellipsis line must fit box: width={}", le.width);
        assert!(le.glyphs.len() < 16);

        // 4. Vertical RL + Mixed vs Upright orientation.
        let sv_mixed = TextLayoutStyle {
            size_px: 30.0,
            writing_mode: TextWritingMode::VerticalRl,
            orientation: TextOrientation::Mixed,
            ..Default::default()
        };
        let lv_mixed = layout_rich_text("AB\nCD", &sv_mixed, &[], &[], &lookup);
        assert_eq!(lv_mixed.line_count, 2);
        assert!(lv_mixed.glyphs[0].sideways);
        assert!(lv_mixed.glyphs[0].rotation.abs() < 1e-4);
        assert!(
            lv_mixed.glyphs[0].pen_pos[0] > lv_mixed.glyphs[2].pen_pos[0] + 10.0,
            "verticalRL column 0 must sit right of column 1"
        );
        assert!(
            lv_mixed.glyphs[1].pen_pos[1] > lv_mixed.glyphs[0].pen_pos[1] + 5.0,
            "vertical inline glyphs must advance downward"
        );

        let sv_up = TextLayoutStyle {
            orientation: TextOrientation::Upright,
            ..sv_mixed
        };
        let lv_up = layout_rich_text("AB", &sv_up, &[], &[], &lookup);
        assert!(!lv_up.glyphs[0].sideways);
        assert!(lv_up.glyphs[0].rotation.abs() < 1e-4);

        // 5. RTL BiDi base direction resolves `start` to right edge.
        let srtl = TextLayoutStyle {
            size_px: 24.0,
            direction: TextDirection::Rtl,
            align: TextAlignMode::Start,
            box_size: Some([200.0, 0.0]),
            anchor: [0.0, 0.0],
            ..Default::default()
        };
        let lrtl = layout_rich_text("AB", &srtl, &[], &[], &lookup);
        assert!(
            lrtl.glyphs[0].pen_pos[0] > 100.0,
            "RTL Start must align near right side of 200px box: x={}",
            lrtl.glyphs[0].pen_pos[0]
        );

        // 6. Vector stroke pass emits stroke quads strictly before fill quads.
        let sstroke = TextLayoutStyle {
            size_px: 36.0,
            color: [1.0, 1.0, 1.0, 1.0],
            stroke: Some(TextStrokeStyle {
                color: [0.0, 0.0, 0.0, 1.0],
                width_px: 4.0,
            }),
            ..Default::default()
        };
        let quads = atlas.layout_rich("HI", &sstroke, &[], &[], [100.0, 100.0], [1.0, 1.0], 0.0);
        assert_eq!(quads.len(), 4);
        assert_eq!(quads[0].1, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(quads[1].1, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(quads[2].1, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(quads[3].1, [1.0, 1.0, 1.0, 1.0]);
        assert!(
            quads[0].0.size[0] > quads[2].0.size[0],
            "stroked glyph quad must be wider than fill quad"
        );
    }

    fn try_load_workspace_cjk_fonts() -> bool {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("assets")
            .join("fonts");
        load_runtime_cjk_fonts_from_dir(&dir) >= 1
    }

    #[test]
    fn dynamic_alpha_atlas_falls_back_to_runtime_cjk_font_when_registered() {
        if !try_load_workspace_cjk_fonts() {
            return;
        }
        let stack = default_font_stack();
        let mut atlas = DynamicAlphaFontAtlas::from_font_bytes(&stack).expect("load default stack");
        assert!(atlas.ensure_text("中文测试", 34.0));
        let quads = atlas.layout_text(
            "中文测试",
            [100.0, 50.0],
            34.0,
            TextHorizontalAlign::Center,
            [0.5, 0.5],
            [1.0, 1.0],
            0.0,
        );
        assert_eq!(quads.len(), 4);
        assert!(
            quads
                .iter()
                .all(|q| q.size[0] > 0.0 && q.size[1] > 0.0 && q.uv_rect[2] > q.uv_rect[0])
        );
    }

    #[test]
    fn cjk_fallback_stack_is_appended_once_and_skips_cjk_capable_faces() {
        if !try_load_workspace_cjk_fonts() {
            return;
        }
        let cjk = runtime_cjk_fallback_font().expect("runtime cjk registered");
        let latin_only = with_default_cjk_fallback(vec![DEFAULT_FONT_TTF.to_vec()]);
        assert_eq!(latin_only.len(), 2);
        assert_eq!(latin_only[1], cjk);
        let again = with_default_cjk_fallback(latin_only);
        assert_eq!(again.len(), 2);

        let cjk_only = with_default_cjk_fallback(vec![cjk]);
        assert_eq!(cjk_only.len(), 1);
    }

    #[test]
    fn ui_font_stacks_rasterize_mixed_cjk_with_balanced_heights() {
        if !try_load_workspace_cjk_fonts() {
            return;
        }
        let sample = "Rrhar'il 望影の方舟Six 테스트 100%";
        for (name, faces) in [
            ("nocturne_ui", nocturne_ui_font_faces()),
            ("protocol_display", protocol_display_font_faces()),
            ("protocol_body", protocol_body_font_faces()),
        ] {
            let mut atlas = DynamicAlphaFontAtlas::from_font_faces(&faces)
                .unwrap_or_else(|e| panic!("{name} failed to load: {e}"));
            assert!(atlas.ensure_text(sample, 48.0), "{name} should rasterize glyphs");
            let quads = atlas.layout_text(
                sample,
                [100.0, 100.0],
                48.0,
                TextHorizontalAlign::Left,
                [0.0, 0.5],
                [1.0, 1.0],
                0.0,
            );
            let non_space = sample.chars().filter(|c| !c.is_whitespace()).count();
            assert_eq!(
                quads.len(),
                non_space,
                "{name} missed glyphs in mixed Latin/CJK/Kana/Hangul string"
            );
            assert!(
                quads
                    .iter()
                    .all(|q| q.size[0] > 2.0 && q.size[1] > 2.0 && q.uv_rect[2] > q.uv_rect[0]),
                "{name} emitted empty glyph quad"
            );

            atlas.ensure_text("A望", 64.0);
            let qa = atlas.layout_text(
                "A",
                [0.0, 0.0],
                64.0,
                TextHorizontalAlign::Left,
                [0.0, 0.5],
                [1.0, 1.0],
                0.0,
            )[0];
            let qc = atlas.layout_text(
                "望",
                [0.0, 0.0],
                64.0,
                TextHorizontalAlign::Left,
                [0.0, 0.5],
                [1.0, 1.0],
                0.0,
            )[0];
            let ratio = (qc.size[1] - 2.0) / (qa.size[1] - 2.0);
            assert!(
                (0.95..=1.18).contains(&ratio),
                "{name} CJK-to-Latin height ratio out of balance: {ratio:.3} (A={}, 望={})",
                qa.size[1] - 2.0,
                qc.size[1] - 2.0
            );
        }
    }

    #[test]
    fn large_countdown_glyphs_rasterize_at_native_resolution() {
        for (name, faces, size_px) in [
            ("protocol_display", protocol_display_font_faces(), 668.6_f32),
            ("nocturne_ui", nocturne_ui_font_faces(), 386.6_f32),
        ] {
            let mut atlas = DynamicAlphaFontAtlas::from_font_faces(&faces)
                .unwrap_or_else(|e| panic!("{name} failed to load: {e}"));
            assert!(atlas.ensure_text("321", size_px));
            let quads = atlas.layout_text(
                "3",
                [1000.0, 600.0],
                size_px,
                TextHorizontalAlign::Center,
                [0.5, 0.5],
                [1.0, 1.0],
                0.0,
            );
            assert_eq!(quads.len(), 1);
            let q = quads[0];
            assert_eq!(q.size[0].fract(), 0.0, "{name} width not pixel-aligned");
            assert_eq!(q.size[1].fract(), 0.0, "{name} height not pixel-aligned");
            assert!(
                q.size[1] > 200.0,
                "{name} glyph unexpectedly clamped/downsampled: {}px",
                q.size[1]
            );
        }
    }
}
