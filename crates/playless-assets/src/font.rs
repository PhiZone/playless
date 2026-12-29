use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::RwLock;

use ab_glyph::{Font, FontArc, FontRef, GlyphId, PxScale, ScaleFont, point};

use crate::error::AssetError;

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
    let mut faces = vec![(NOCTURNE_UI_FONT_TTF.to_vec(), 1.0)];
    if let Some(cjk) = runtime_cjk_fallback_font() {
        // PlusJakartaSans A/h = 745/1260 = 0.591; NotoSansSC CJK/h = 896/1448 = 0.619 -> 0.98 keeps optical parity.
        faces.push((cjk, 0.98));
    }
    faces
}

/// Calibrated Protocol UI display font stack: `Saira 800` + optional runtime CJK display/bold faces.
pub fn protocol_display_font_faces() -> Vec<(Vec<u8>, f32)> {
    let mut faces = vec![(PROTOCOL_DISPLAY_FONT_TTF.to_vec(), 1.0)];
    if let Some(cjk_display) = runtime_protocol_cjk_display_font() {
        // Saira A/h = 688/1574 = 0.437; UnboundedSans CJK/h = 762/1448 = 0.526 -> 0.87 matches cap-height.
        faces.push((cjk_display, 0.87));
    }
    if let Some(cjk_bold) = runtime_bold_cjk_fallback_font().or_else(runtime_cjk_fallback_font) {
        // NotoSansSC-Bold CJK/h = 925/1448 = 0.639 -> 0.73 matches Saira & UnboundedSans.
        faces.push((cjk_bold, 0.73));
    }
    faces
}

/// Calibrated Protocol UI body/label font stack: `Saira 600` + optional runtime CJK bold/regular.
pub fn protocol_body_font_faces() -> Vec<(Vec<u8>, f32)> {
    let mut faces = vec![(PROTOCOL_BODY_FONT_TTF.to_vec(), 1.0)];
    if let Some(cjk_bold) = runtime_bold_cjk_fallback_font().or_else(runtime_cjk_fallback_font) {
        faces.push((cjk_bold, 0.73));
    }
    faces
}

fn font_has_cjk_glyph(font_bytes: &[u8]) -> bool {
    let Ok(font) = FontRef::try_from_slice(font_bytes) else {
        return false;
    };
    ['中', '文', '你', '体', 'あ', 'ア', '한']
        .into_iter()
        .any(|ch| font.glyph_id(ch).0 != 0)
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

#[derive(Copy, Clone, Debug)]
struct CachedGlyph {
    /// Pixel box inside atlas `[ax, ay, pw, ph]` (already includes 1px transparent quad margin).
    atlas_rect: [u32; 4],
    uv_rect: [f32; 4],
    /// Bounds minimum relative to baseline origin in rasterized pixels (unpadded tight glyph min).
    min_px: [f32; 2],
    /// Quad size in rasterized pixels (`[gw + 2, gh + 2]`, or `[0, 0]` for whitespace).
    quad_px: [f32; 2],
}

/// Lightweight CPU-side glyph metrics helper for accurate path/cluster text layout
/// without allocating a GPU texture atlas.
#[derive(Clone)]
pub struct FontMetrics {
    faces: Vec<FontArc>,
}

impl std::fmt::Debug for FontMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontMetrics")
            .field("faces", &self.faces.len())
            .finish()
    }
}

impl FontMetrics {
    pub fn from_font_bytes(font_files: &[Vec<u8>]) -> Result<Self, AssetError> {
        let mut faces = Vec::with_capacity(font_files.len());
        for (idx, bytes) in font_files.iter().enumerate() {
            let font = FontArc::try_from_vec(bytes.clone())
                .map_err(|e| AssetError(format!("invalid font face #{idx}: {e}")))?;
            faces.push(font);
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

    /// Returns per-character horizontal advances (including kerning and `tracking`) at `size`.
    pub fn measure_char_advances(&self, text: &str, size: f32, tracking: f32) -> Vec<f32> {
        let scale = PxScale::from(size.max(1e-3));
        let mut out = Vec::with_capacity(text.chars().count());
        let mut prev: Option<(usize, GlyphId)> = None;
        for ch in text.chars() {
            let mut chosen = 0usize;
            let mut gid = self.faces[0].glyph_id(ch);
            if gid.0 == 0 {
                for (i, face) in self.faces.iter().enumerate().skip(1) {
                    let g = face.glyph_id(ch);
                    if g.0 != 0 {
                        chosen = i;
                        gid = g;
                        break;
                    }
                }
            }
            let scaled = self.faces[chosen].as_scaled(scale);
            let kern = match prev {
                Some((pf, pg)) if pf == chosen => scaled.kern(pg, gid),
                _ => 0.0,
            };
            let adv = (scaled.h_advance(gid) + kern + tracking).max(0.0);
            out.push(adv);
            prev = Some((chosen, gid));
        }
        out
    }
}

/// On-demand TrueType/OpenType alpha-coverage glyph atlas with fallback font chain,
/// shelf packing, 2px transparent gutter (zero UV bleed), and automatic atlas growth.
#[derive(Clone)]
pub struct DynamicAlphaFontAtlas {
    faces: Vec<FontArc>,
    face_scales: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    cache: HashMap<(char, u16), CachedGlyph>,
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
        let mut face_scales = Vec::with_capacity(font_faces.len());
        for (idx, (bytes, scale)) in font_faces.iter().enumerate() {
            let font = FontArc::try_from_vec(bytes.clone())
                .map_err(|e| AssetError(format!("invalid font face #{idx}: {e}")))?;
            faces.push(font);
            face_scales.push(if scale.is_finite() && *scale > 0.0 {
                *scale
            } else {
                1.0
            });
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
            face_scales,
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
    fn quantize_px(size_px: f32) -> u16 {
        // High-DPI displays (e.g. iPad / 4K) draw countdown digits past 256px em-size;
        // 1024px keeps native 1:1 rasterization while staying safely inside the 4096px atlas cap.
        size_px.clamp(1.0, 1024.0).round() as u16
    }

    fn resolve_face(&self, ch: char) -> (usize, GlyphId) {
        for (idx, face) in self.faces.iter().enumerate() {
            let gid = face.glyph_id(ch);
            if gid.0 != 0 {
                return (idx, gid);
            }
        }
        (0, self.faces[0].glyph_id(ch))
    }

    /// Ensures all glyphs in `text` at `size_px` are rasterized into the atlas.
    /// Returns `true` if the atlas texture contents or dimensions changed.
    pub fn ensure_text(&mut self, text: &str, size_px: f32) -> bool {
        let qpx = Self::quantize_px(size_px);
        let mut mutated = false;
        for ch in text.chars() {
            if self.cache.contains_key(&(ch, qpx)) {
                continue;
            }
            if self.rasterize_glyph(ch, qpx) {
                mutated = true;
            }
        }
        if mutated {
            self.dirty = true;
        }
        mutated
    }

    fn rasterize_glyph(&mut self, ch: char, qpx: u16) -> bool {
        let (face_idx, gid) = self.resolve_face(ch);
        let scale = PxScale::from(qpx as f32 * self.face_scales[face_idx]);
        let font = &self.faces[face_idx];
        let glyph = gid.with_scale_and_position(scale, point(0.0, 0.0));

        let Some(outlined) = font.outline_glyph(glyph) else {
            self.cache.insert(
                (ch, qpx),
                CachedGlyph {
                    atlas_rect: [0, 0, 0, 0],
                    uv_rect: [0.0; 4],
                    min_px: [0.0, 0.0],
                    quad_px: [0.0, 0.0],
                },
            );
            return false;
        };

        let bounds = outlined.px_bounds();
        let gw = bounds.width().max(1.0) as u32;
        let gh = bounds.height().max(1.0) as u32;
        // Glyph pixels sit at cell [2..gw+2); the quad covers cell [1..gw+3),
        // leaving a 1px transparent pad inside the quad and a 1px guard ring outside.
        let cell_w = gw + 4;
        let cell_h = gh + 4;

        let (ax, ay) = self.allocate_rect(cell_w, cell_h);

        {
            let w = self.width;
            let rgba = &mut self.rgba;
            outlined.draw(|x, y, cov| {
                if x < gw && y < gh {
                    let dst = (((ay + 2 + y) * w + (ax + 2 + x)) * 4) as usize;
                    let a = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                    rgba[dst] = 255;
                    rgba[dst + 1] = 255;
                    rgba[dst + 2] = 255;
                    rgba[dst + 3] = rgba[dst + 3].max(a);
                }
            });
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
            (ch, qpx),
            CachedGlyph {
                atlas_rect: [quad_x, quad_y, quad_w, quad_h],
                uv_rect,
                min_px: [bounds.min.x, bounds.min.y],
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
            // Reset cache in extreme overflow.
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

    fn measure_single_line_width_scaled(&self, text: &str, scale: PxScale) -> f32 {
        let mut width = 0.0_f32;
        let mut prev: Option<(usize, GlyphId)> = None;
        for ch in text.chars() {
            if ch == '\r' || ch == '\n' {
                continue;
            }
            let (face_idx, gid) = self.resolve_face(ch);
            let char_scale = PxScale::from(scale.x * self.face_scales[face_idx]);
            let scaled = self.faces[face_idx].as_scaled(char_scale);
            if let Some((prev_face, prev_gid)) = prev
                && prev_face == face_idx
            {
                width += scaled.kern(prev_gid, gid);
            }
            width += scaled.h_advance(gid);
            prev = Some((face_idx, gid));
        }
        width
    }

    fn measure_width_scaled(&self, text: &str, scale: PxScale) -> f32 {
        text.split('\n')
            .map(|line| self.measure_single_line_width_scaled(line, scale))
            .fold(0.0_f32, f32::max)
    }

    pub fn measure_width(&self, text: &str, size_px: f32) -> f32 {
        self.measure_width_scaled(text, PxScale::from(size_px))
    }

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
        let qpx = Self::quantize_px(size_px);
        let pixel_aligned =
            rotation.abs() < 1e-6 && (scale[0] - 1.0).abs() < 1e-4 && (scale[1] - 1.0).abs() < 1e-4;
        let ratio = if pixel_aligned {
            1.0
        } else {
            size_px / qpx as f32
        };
        let layout_scale = if pixel_aligned {
            PxScale::from(qpx as f32)
        } else {
            PxScale::from(size_px)
        };
        let primary_scaled = self.faces[0].as_scaled(PxScale::from(
            layout_scale.x * self.face_scales[0],
        ));
        let ascent = primary_scaled.ascent();
        let descent = primary_scaled.descent();
        let line_h = (ascent - descent + primary_scaled.line_gap()).max(layout_scale.x);

        let lines: Vec<&str> = text
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l))
            .collect();
        let line_widths: Vec<f32> = lines
            .iter()
            .map(|l| self.measure_single_line_width_scaled(l, layout_scale))
            .collect();
        let max_line_w = line_widths.iter().copied().fold(0.0_f32, f32::max);
        let block_h = (ascent - descent) + (lines.len().saturating_sub(1)) as f32 * line_h;
        let block_top = -anchor[1] * block_h;
        let block_left = -anchor[0] * max_line_w;

        let mut out = Vec::with_capacity(text.chars().count());
        for (line_idx, (line, &line_w)) in lines.iter().zip(&line_widths).enumerate() {
            let line_offset_x = match align {
                TextHorizontalAlign::Left => 0.0,
                TextHorizontalAlign::Center => (max_line_w - line_w) * 0.5,
                TextHorizontalAlign::Right => max_line_w - line_w,
            };
            let mut cursor_x = block_left + line_offset_x;
            let line_baseline = block_top + ascent + line_idx as f32 * line_h;

            let mut prev: Option<(usize, GlyphId)> = None;
            for ch in line.chars() {
                let (face_idx, gid) = self.resolve_face(ch);
                let char_scale = PxScale::from(layout_scale.x * self.face_scales[face_idx]);
                let scaled = self.faces[face_idx].as_scaled(char_scale);
                if let Some((prev_face, prev_gid)) = prev
                    && prev_face == face_idx
                {
                    cursor_x += scaled.kern(prev_gid, gid);
                }
                if let Some(g) = self.cache.get(&(ch, qpx))
                    && g.quad_px[0] > 0.0
                    && g.quad_px[1] > 0.0
                {
                    if pixel_aligned {
                        let baseline_y = (pos[1] + line_baseline).round();
                        let glyph_left = (pos[0] + cursor_x + g.min_px[0]).round();
                        let quad_left = glyph_left - 1.0;
                        let quad_top = baseline_y + g.min_px[1] - 1.0;
                        let qw = g.quad_px[0];
                        let qh = g.quad_px[1];
                        out.push(LayoutGlyphQuad {
                            pos: [quad_left + qw * 0.5, quad_top + qh * 0.5],
                            size: [qw, qh],
                            rotation: 0.0,
                            uv_rect: g.uv_rect,
                        });
                    } else {
                        let qw = g.quad_px[0] * ratio;
                        let qh = g.quad_px[1] * ratio;
                        // `g.min_px` is the tight unpadded top-left; quad has 1px padding on every side.
                        let cx = cursor_x + (g.min_px[0] - 1.0) * ratio + qw * 0.5;
                        let cy = line_baseline + (g.min_px[1] - 1.0) * ratio + qh * 0.5;
                        out.push(transform_quad(
                            pos,
                            [cx, cy],
                            [qw, qh],
                            scale,
                            rotation,
                            g.uv_rect,
                        ));
                    }
                }
                cursor_x += scaled.h_advance(gid);
                prev = Some((face_idx, gid));
            }
        }
        out
    }
}

#[inline]
fn transform_quad(
    origin: [f32; 2],
    local_center: [f32; 2],
    size: [f32; 2],
    scale: [f32; 2],
    rotation: f32,
    uv_rect: [f32; 4],
) -> LayoutGlyphQuad {
    let sx = local_center[0] * scale[0];
    let sy = local_center[1] * scale[1];
    let (s, c) = rotation.sin_cos();
    let rx = sx * c - sy * s;
    let ry = sx * s + sy * c;
    LayoutGlyphQuad {
        pos: [origin[0] + rx, origin[1] + ry],
        size: [size[0] * scale[0].abs(), size[1] * scale[1].abs()],
        rotation,
        uv_rect,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            (l0_left - l1_left).abs() <= 1.0,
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

        // Top-right box anchor [1.0, 0.0] with left-aligned lines: hangs below pos.y and ends at pos.x.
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
        let tr_l0_left = tr_quads[0].pos[0] - tr_quads[0].size[0] * 0.5;
        let tr_l1_left = tr_quads[2].pos[0] - tr_quads[2].size[0] * 0.5;
        assert!(
            (tr_l0_left - tr_l1_left).abs() <= 1.0,
            "top-right anchored block with Left align must keep lines left-aligned"
        );

        // Bottom-center box anchor [0.5, 1.0] with centered lines: sits above pos.y and centers each line.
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
        let bc_l0_mid = 0.5
            * ((bc_quads[0].pos[0] - bc_quads[0].size[0] * 0.5)
                + (bc_quads[1].pos[0] + bc_quads[1].size[0] * 0.5));
        assert!(
            (bc_l0_mid - 200.0).abs() < 4.0,
            "centered short line must center around pos.x=200: mid={bc_l0_mid}"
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

            // Check that 'A' and '望' stay within balanced optical height ratio.
            atlas.ensure_text("A望", 64.0);
            let qa = atlas.layout_text("A", [0.0, 0.0], 64.0, TextHorizontalAlign::Left, [0.0, 0.5], [1.0, 1.0], 0.0)[0];
            let qc = atlas.layout_text("望", [0.0, 0.0], 64.0, TextHorizontalAlign::Left, [0.0, 0.5], [1.0, 1.0], 0.0)[0];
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
