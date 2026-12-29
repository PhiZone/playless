//! Unified pure-Rust typography shaping and layout engine powered by `harfrust`,
//! `swash`, `unicode-bidi`, `unicode-linebreak`, and `unicode-segmentation`.
//!
//! Supports horizontal (LTR/RTL BiDi) and vertical (`verticalRL`/`verticalLR`) layout,
//! explicit `lineHeight`, inter-cluster `tracking`, area `box` wrapping (`word`/`grapheme`/`none`),
//! overflow (`visible`/`clip`/`ellipsis`), `justify`, multi-font `fallback`, rich inline `spans`,
//! OpenType variable `axes` & `features`, BCP-47 `language`, vector `stroke`, per-cluster
//! animation transforms, and shaped path-text cluster measurement.

use std::collections::HashMap;
use std::sync::Arc;

use harfrust::{
    Buffer, Direction as HbDirection, Feature, Font as HbFont, Language, ShapeOptions, ShaperFont,
    Tag, font::Variation,
};
use swash::{CacheKey, FontRef};
use unicode_bidi::{Level, ParagraphBidiInfo};
use unicode_linebreak::{BreakOpportunity, linebreaks};
use unicode_segmentation::UnicodeSegmentation;

use crate::error::AssetError;

/// Base text direction (`pzc/1` `TextStyle.direction`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextDirection {
    #[default]
    Auto,
    Ltr,
    Rtl,
}

/// Block and inline progression mode (`pzc/1` `TextStyle.writingMode`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextWritingMode {
    #[default]
    Horizontal,
    VerticalRl,
    VerticalLr,
}

/// Glyph orientation for non-CJK scripts under vertical writing modes (`pzc/1` `TextStyle.orientation`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextOrientation {
    #[default]
    Mixed,
    Upright,
}

/// Logical inline alignment (`pzc/1` `TextStyle.align`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAlignMode {
    #[default]
    Start,
    Center,
    End,
    Justify,
}

/// Line wrapping strategy when `box_size` constrains the inline axis (`pzc/1` `TextStyle.wrap`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextWrapMode {
    #[default]
    Word,
    Grapheme,
    None,
}

/// Box overflow strategy (`pzc/1` `TextStyle.overflow`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextOverflowMode {
    #[default]
    Clip,
    Ellipsis,
    Visible,
}

/// Vector outline stroke styling for glyphs (`pzc/1` `TextStyle.stroke`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextStrokeStyle {
    pub color: [f32; 4],
    pub width_px: f32,
}

/// Rich inline style override covering 0-based extended grapheme clusters `[range[0], range[1])`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextStyleSpan {
    pub range: [usize; 2],
    pub font: Option<u32>,
    pub fallback_fonts: Vec<u32>,
    pub size_px: Option<f32>,
    pub tracking_px: Option<f32>,
    pub color: Option<[f32; 4]>,
    pub stroke: Option<TextStrokeStyle>,
    pub language: Option<String>,
    pub axes: Vec<([u8; 4], f32)>,
    pub features: Vec<([u8; 4], u32)>,
}

/// Per-grapheme-cluster transform and color multiplier (for cluster animators).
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

/// Full block-level styling parameters passed to [`layout_rich_text`].
#[derive(Clone, Debug, PartialEq)]
pub struct TextLayoutStyle {
    pub font: u32,
    pub fallback_fonts: Vec<u32>,
    pub size_px: f32,
    /// Unitless multiplier of `size_px` (`None` = font natural vertical metrics).
    pub line_height: Option<f32>,
    /// Extra advance in logical pixels between consecutive grapheme clusters.
    pub tracking_px: f32,
    pub color: [f32; 4],
    pub stroke: Option<TextStrokeStyle>,
    pub language: Option<String>,
    pub direction: TextDirection,
    pub writing_mode: TextWritingMode,
    pub orientation: TextOrientation,
    pub align: TextAlignMode,
    /// Normalized box anchor in Y-down coordinates (`[0,0]`=top-left .. `[1,1]`=bottom-right).
    pub anchor: [f32; 2],
    /// Optional layout box `[width_px, height_px]`. Non-positive block-axis extent means auto-grow.
    pub box_size: Option<[f32; 2]>,
    pub wrap: TextWrapMode,
    pub overflow: TextOverflowMode,
    pub axes: Vec<([u8; 4], f32)>,
    pub features: Vec<([u8; 4], u32)>,
}

impl Default for TextLayoutStyle {
    fn default() -> Self {
        Self {
            font: 0,
            fallback_fonts: Vec::new(),
            size_px: 32.0,
            line_height: None,
            tracking_px: 0.0,
            color: [1.0, 1.0, 1.0, 1.0],
            stroke: None,
            language: None,
            direction: TextDirection::Auto,
            writing_mode: TextWritingMode::Horizontal,
            orientation: TextOrientation::Mixed,
            align: TextAlignMode::Start,
            anchor: [0.0, 0.5],
            box_size: None,
            wrap: TextWrapMode::Word,
            overflow: TextOverflowMode::Visible,
            axes: Vec::new(),
            features: Vec::new(),
        }
    }
}

/// Scaled vertical & horizontal font metrics in logical pixels.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ScaledFontMetrics {
    pub ascent: f32,
    pub descent: f32,
    pub leading: f32,
    pub has_vertical_metrics: bool,
    pub vertical_ascent: f32,
    pub vertical_descent: f32,
    pub vertical_leading: f32,
}

impl ScaledFontMetrics {
    #[inline]
    pub fn line_box(&self) -> f32 {
        (self.ascent + self.descent).max(1.0)
    }

    #[inline]
    pub fn natural_line_advance(&self, em_px: f32) -> f32 {
        (self.ascent + self.descent + self.leading).max(em_px.max(1.0))
    }

    #[inline]
    pub fn natural_col_advance(&self, em_px: f32) -> f32 {
        if self.has_vertical_metrics {
            (self.vertical_ascent + self.vertical_descent + self.vertical_leading)
                .max(em_px.max(1.0))
        } else {
            em_px.max(1.0)
        }
    }
}

/// Pre-parsed TrueType/OpenType face shared between shaping (`harfrust`) and rasterization (`swash`).
#[derive(Clone)]
pub struct FontFaceData {
    bytes: Arc<[u8]>,
    swash_offset: u32,
    swash_key: CacheKey,
    harf_font: HbFont,
    pub face_scale: f32,
    pub upem: u16,
}

impl std::fmt::Debug for FontFaceData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FontFaceData")
            .field("upem", &self.upem)
            .field("face_scale", &self.face_scale)
            .field("bytes_len", &self.bytes.len())
            .finish()
    }
}

impl FontFaceData {
    pub fn from_bytes(bytes: Vec<u8>, face_scale: f32) -> Result<Self, AssetError> {
        let swash_ref = FontRef::from_index(&bytes, 0)
            .ok_or_else(|| AssetError("invalid TrueType/OpenType font data".to_string()))?;
        let swash_offset = swash_ref.offset;
        let swash_key = swash_ref.key;
        let upem = swash_ref.metrics(&[]).units_per_em.max(1);
        let harf_font = HbFont::new(bytes.clone(), 0)
            .ok_or_else(|| AssetError("harfrust failed to parse font data".to_string()))?;
        let bytes: Arc<[u8]> = Arc::from(bytes);
        let face_scale = if face_scale.is_finite() && face_scale > 0.0 {
            face_scale
        } else {
            1.0
        };
        Ok(Self {
            bytes,
            swash_offset,
            swash_key,
            harf_font,
            face_scale,
            upem,
        })
    }

    #[inline]
    pub fn swash_ref(&self) -> FontRef<'_> {
        FontRef {
            data: &self.bytes,
            offset: self.swash_offset,
            key: self.swash_key,
        }
    }

    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns `(ascent + descent) / upem` (used to calibrate optical UI font scales).
    pub fn height_to_em_ratio(&self) -> f32 {
        let m = self.swash_ref().metrics(&[]);
        ((m.ascent + m.descent.abs()) / self.upem as f32).max(0.1)
    }

    #[inline]
    pub fn maps_char(&self, ch: char) -> bool {
        self.harf_font
            .charmap()
            .map_unicode(ch)
            .is_some_and(|gid| gid.to_u32() != 0)
    }

    /// Creates a varied `harfrust::Font` instance and returns its quantized 2.14 normalized coords
    /// (empty when `axes` is empty or the font has no variation axes).
    pub fn varied_instance(&self, axes: &[([u8; 4], f32)]) -> (HbFont, Vec<i16>) {
        if axes.is_empty() || self.harf_font.axes().is_empty() {
            return (self.harf_font.clone(), Vec::new());
        }
        let vars: Vec<Variation> = axes
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(tag, v)| Variation::new(Tag::new(tag), *v))
            .collect();
        if vars.is_empty() {
            return (self.harf_font.clone(), Vec::new());
        }
        let varied = self.harf_font.instance_builder().variations(vars).build();
        let coords: Vec<i16> = varied
            .normalized_coords()
            .iter()
            .map(|c| c.to_bits())
            .collect();
        if coords.iter().all(|&c| c == 0) {
            (varied, Vec::new())
        } else {
            (varied, coords)
        }
    }

    /// Returns scaled font metrics at logical `size_px` (incorporating `self.face_scale`).
    pub fn scaled_metrics(&self, size_px: f32, coords: &[i16]) -> ScaledFontMetrics {
        let em_px = (size_px * self.face_scale).max(1e-3);
        let m = self.swash_ref().metrics(coords).scale(em_px);
        ScaledFontMetrics {
            ascent: m.ascent.max(0.0),
            descent: m.descent.abs(),
            leading: m.leading.max(0.0),
            has_vertical_metrics: m.has_vertical_metrics,
            vertical_ascent: m.vertical_ascent.abs(),
            vertical_descent: m.vertical_descent.abs(),
            vertical_leading: m.vertical_leading.max(0.0),
        }
    }
}

/// Resolves registered font stacks by numeric `FontId`.
pub trait FontStackLookup {
    fn font_faces(&self, font_id: u32) -> Option<&[FontFaceData]>;
    fn default_font_id(&self) -> u32 {
        0
    }
}

/// Single-font adapter for standalone `DynamicAlphaFontAtlas` or `FontMetrics` calls.
pub struct SingleFontLookup<'a> {
    pub font_id: u32,
    pub faces: &'a [FontFaceData],
}

impl FontStackLookup for SingleFontLookup<'_> {
    fn font_faces(&self, _font_id: u32) -> Option<&[FontFaceData]> {
        Some(self.faces)
    }

    fn default_font_id(&self) -> u32 {
        self.font_id
    }
}

/// A laid-out glyph ready for atlas rasterization and quad emission.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionedGlyph {
    pub font_id: u32,
    pub face_index: u16,
    pub glyph_id: u16,
    pub cluster_index: usize,
    /// Baseline origin in local Y-down layout coordinates (before node `pos`/`scale`/`rotation`).
    pub pen_pos: [f32; 2],
    /// Rasterization em-size in pixels (already includes `face_scale`).
    pub size_px: f32,
    /// Whether this glyph is laid out sideways (+90 deg CW around `pen_pos`) in vertical mixed mode.
    pub sideways: bool,
    /// Additional cluster-level rotation in radians around `local_pivot`.
    pub rotation: f32,
    /// Additional glyph-local scale (from cluster transforms).
    pub scale: [f32; 2],
    /// Pivot in local layout coords for glyph-local rotation/scale (cluster center when animated).
    pub local_pivot: [f32; 2],
    pub color: [f32; 4],
    pub stroke: Option<TextStrokeStyle>,
    pub normalized_coords: Vec<i16>,
}

/// Complete shaped and laid-out text block output.
#[derive(Clone, Debug, Default)]
pub struct ShapedTextLayout {
    pub glyphs: Vec<PositionedGlyph>,
    pub width: f32,
    pub height: f32,
    pub line_count: usize,
}

/// One shaped glyph within a path-text grapheme cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapedPathGlyph {
    pub font_id: u32,
    pub face_index: u16,
    pub glyph_id: u16,
    /// Offset from the cluster's local center in logical design units (Y-down).
    pub offset: [f32; 2],
    pub size: f32,
    pub color: [f32; 4],
    pub stroke: Option<TextStrokeStyle>,
    pub normalized_coords: Vec<i16>,
}

/// One grapheme cluster measured for arc-length path placement.
#[derive(Clone, Debug)]
pub struct ShapedPathCluster {
    pub cluster_index: usize,
    pub text: String,
    pub advance: f32,
    pub glyphs: Vec<ShapedPathGlyph>,
}

// ============================================================================
// Internal Style Resolution & Shaping Helpers
// ============================================================================

#[derive(Clone, Debug)]
struct ResolvedStyle {
    font: u32,
    fallback_fonts: Vec<u32>,
    size_px: f32,
    tracking_px: f32,
    color: [f32; 4],
    stroke: Option<TextStrokeStyle>,
    language: Option<String>,
    axes: Vec<([u8; 4], f32)>,
    features: Vec<([u8; 4], u32)>,
}

impl ResolvedStyle {
    fn from_base(base: &TextLayoutStyle) -> Self {
        Self {
            font: base.font,
            fallback_fonts: base.fallback_fonts.clone(),
            size_px: base.size_px.max(1e-3),
            tracking_px: base.tracking_px,
            color: base.color,
            stroke: base.stroke,
            language: base.language.clone(),
            axes: base.axes.clone(),
            features: base.features.clone(),
        }
    }

    fn apply_span(&mut self, span: &TextStyleSpan) {
        if let Some(f) = span.font {
            self.font = f;
        }
        if !span.fallback_fonts.is_empty() {
            self.fallback_fonts = span.fallback_fonts.clone();
        }
        if let Some(sz) = span.size_px {
            self.size_px = sz.max(1e-3);
        }
        if let Some(tr) = span.tracking_px {
            self.tracking_px = tr;
        }
        if let Some(c) = span.color {
            self.color = c;
        }
        if let Some(st) = span.stroke {
            self.stroke = Some(st);
        }
        if let Some(ref lang) = span.language {
            self.language = Some(lang.clone());
        }
        for &(tag, val) in &span.axes {
            if let Some(existing) = self.axes.iter_mut().find(|(t, _)| *t == tag) {
                existing.1 = val;
            } else {
                self.axes.push((tag, val));
            }
        }
        for &(tag, val) in &span.features {
            if let Some(existing) = self.features.iter_mut().find(|(t, _)| *t == tag) {
                existing.1 = val;
            } else {
                self.features.push((tag, val));
            }
        }
    }
}

fn resolve_style_for_cluster(
    base: &TextLayoutStyle,
    spans: &[TextStyleSpan],
    cluster_idx: usize,
) -> ResolvedStyle {
    let mut s = ResolvedStyle::from_base(base);
    for sp in spans {
        if cluster_idx >= sp.range[0] && cluster_idx < sp.range[1] {
            s.apply_span(sp);
        }
    }
    s
}

#[derive(Clone, Debug)]
struct ClusterMeta {
    byte_start: usize,
    byte_end: usize,
    cluster_index: usize,
    style: ResolvedStyle,
    font_id: u32,
    face_idx: u16,
    is_whitespace: bool,
    upright: bool,
}

fn first_base_char(grapheme: &str) -> Option<char> {
    grapheme
        .chars()
        .find(|&c| !c.is_control() && !matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{200D}'))
        .or_else(|| grapheme.chars().next())
}

fn is_upright_in_vertical(ch: char, orientation: TextOrientation) -> bool {
    if orientation == TextOrientation::Upright {
        return true;
    }
    let cp = ch as u32;
    matches!(
        cp,
        0x2E80..=0x303F // CJK Radicals, Kangxi, Ideographic Symbols & Punctuation
        | 0x3040..=0x30FF // Hiragana & Katakana
        | 0x3100..=0x31FF // Bopomofo, Hangul Compat, Kana Ext
        | 0x3200..=0x4DBF // Enclosed CJK, CJK Ext A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xA000..=0xA4CF // Yi
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFE10..=0xFE1F // Vertical Forms
        | 0xFE30..=0xFE6F // CJK Compatibility Forms
        | 0xFF00..=0xFFEF // Halfwidth & Fullwidth Forms
        | 0x1F000..=0x1FAFF // Emoji & Pictographs
        | 0x20000..=0x323AF // CJK Extensions B..H
    )
}

fn resolve_font_face(
    lookup: &dyn FontStackLookup,
    style: &ResolvedStyle,
    grapheme: &str,
) -> (u32, u16) {
    let default_id = lookup.default_font_id();
    let primary_id = if lookup.font_faces(style.font).is_some_and(|f| !f.is_empty()) {
        style.font
    } else {
        default_id
    };
    let Some(ch) = first_base_char(grapheme) else {
        return (primary_id, 0);
    };
    if ch.is_whitespace() {
        return (primary_id, 0);
    }

    let mut candidates = Vec::with_capacity(style.fallback_fonts.len() + 2);
    candidates.push(primary_id);
    for &fb in &style.fallback_fonts {
        if !candidates.contains(&fb) {
            candidates.push(fb);
        }
    }
    if !candidates.contains(&default_id) {
        candidates.push(default_id);
    }

    for fid in candidates {
        if let Some(faces) = lookup.font_faces(fid) {
            for (fi, face) in faces.iter().enumerate() {
                if face.maps_char(ch) {
                    return (fid, fi as u16);
                }
            }
        }
    }
    (primary_id, 0)
}

fn styles_shape_compatible(a: &ClusterMeta, b: &ClusterMeta) -> bool {
    a.font_id == b.font_id
        && a.face_idx == b.face_idx
        && a.upright == b.upright
        && (a.style.size_px - b.style.size_px).abs() < 1e-4
        && (a.style.tracking_px - b.style.tracking_px).abs() < 1e-4
        && a.style.language == b.style.language
        && a.style.axes == b.style.axes
        && a.style.features == b.style.features
}

#[derive(Clone, Debug)]
struct ShapedGlyphItem {
    font_id: u32,
    face_index: u16,
    glyph_id: u16,
    cluster_index: usize,
    x_advance: f32,
    y_advance: f32,
    x_offset: f32,
    y_offset: f32,
    size_px: f32,
    color: [f32; 4],
    stroke: Option<TextStrokeStyle>,
    normalized_coords: Vec<i16>,
    sideways: bool,
    ascent: f32,
    descent: f32,
}

#[derive(Clone, Debug)]
struct ShapedClusterGroup {
    cluster_index: usize,
    byte_start: usize,
    byte_end: usize,
    is_whitespace: bool,
    inline_advance: f32,
    tracking_px: f32,
    em_px: f32,
    metrics: ScaledFontMetrics,
    glyphs: Vec<ShapedGlyphItem>,
}

/// Shapes a contiguous run of clusters sharing identical shaping parameters with `harfrust`.
fn shape_uniform_run(
    para_text: &str,
    metas: &[ClusterMeta],
    direction: HbDirection,
    sideways: bool,
    lookup: &dyn FontStackLookup,
) -> Vec<ShapedClusterGroup> {
    if metas.is_empty() {
        return Vec::new();
    }
    let first = &metas[0];
    let Some(faces) = lookup.font_faces(first.font_id) else {
        return Vec::new();
    };
    let Some(face) = faces.get(first.face_idx as usize) else {
        return Vec::new();
    };

    let (varied_font, norm_coords) = face.varied_instance(&first.style.axes);
    let shaper_font = ShaperFont::new(&varied_font);
    let em_px = (first.style.size_px * face.face_scale).max(1e-3);
    let scale = em_px / face.upem as f32;
    let metrics = face.scaled_metrics(first.style.size_px, &norm_coords);

    let mut buf = Buffer::new();
    for m in metas {
        let slice = &para_text[m.byte_start..m.byte_end];
        for ch in slice.chars() {
            buf.push(ch as u32, m.cluster_index as u32);
        }
    }
    buf.set_direction(direction);
    if let Some(ref lang_str) = first.style.language
        && let Some(lang) = Language::new(lang_str.as_bytes())
    {
        buf.set_language(Some(lang));
    }
    buf.guess_segment_properties();

    let features: Vec<Feature> = first
        .style
        .features
        .iter()
        .map(|(tag, val)| Feature::new(Tag::new(tag), *val, ..))
        .collect();

    if harfrust::shape(&shaper_font, &mut buf, ShapeOptions::new().features(&features)).is_err() {
        return Vec::new();
    }

    let infos = buf.glyph_infos();
    let positions = buf.glyph_positions();

    // Map cluster_index -> ClusterMeta (also handling multi-cluster ligatures cleanly).
    let mut meta_by_cluster: HashMap<usize, &ClusterMeta> = HashMap::with_capacity(metas.len());
    for m in metas {
        meta_by_cluster.insert(m.cluster_index, m);
    }

    let is_vertical = direction == HbDirection::TopToBottom;
    let mut groups: Vec<ShapedClusterGroup> = Vec::with_capacity(metas.len());

    for (info, pos) in infos.iter().zip(positions.iter()) {
        let cidx = info.cluster as usize;
        let meta = meta_by_cluster.get(&cidx).copied().unwrap_or(first);
        let x_adv = pos.x_advance as f32 * scale;
        let y_adv = pos.y_advance as f32 * scale;
        let x_off = pos.x_offset as f32 * scale;
        let y_off = pos.y_offset as f32 * scale;

        let inline_adv = if is_vertical {
            (-y_adv).max(0.0)
        } else {
            x_adv.max(0.0)
        };

        let item = ShapedGlyphItem {
            font_id: first.font_id,
            face_index: first.face_idx,
            glyph_id: info.glyph_id as u16,
            cluster_index: cidx,
            x_advance: x_adv,
            y_advance: y_adv,
            x_offset: x_off,
            y_offset: y_off,
            size_px: em_px,
            color: meta.style.color,
            stroke: meta.style.stroke,
            normalized_coords: norm_coords.clone(),
            sideways,
            ascent: metrics.ascent,
            descent: metrics.descent,
        };

        if let Some(last) = groups.last_mut()
            && last.cluster_index == cidx
        {
            last.inline_advance += inline_adv;
            last.glyphs.push(item);
        } else {
            groups.push(ShapedClusterGroup {
                cluster_index: cidx,
                byte_start: meta.byte_start,
                byte_end: meta.byte_end,
                is_whitespace: meta.is_whitespace,
                inline_advance: inline_adv,
                tracking_px: meta.style.tracking_px,
                em_px: first.style.size_px,
                metrics,
                glyphs: vec![item],
            });
        }
    }

    groups
}

/// Shapes a slice of clusters in logical order (used for width measurement and breaking).
fn shape_logical_clusters(
    para_text: &str,
    metas: &[ClusterMeta],
    is_vertical: bool,
    lookup: &dyn FontStackLookup,
) -> Vec<ShapedClusterGroup> {
    let mut out = Vec::with_capacity(metas.len());
    let mut i = 0;
    while i < metas.len() {
        let mut j = i + 1;
        while j < metas.len() && styles_shape_compatible(&metas[i], &metas[j]) {
            j += 1;
        }
        let (dir, sideways) = if is_vertical {
            if metas[i].upright {
                (HbDirection::TopToBottom, false)
            } else {
                (HbDirection::LeftToRight, true)
            }
        } else {
            (HbDirection::LeftToRight, false)
        };
        out.extend(shape_uniform_run(para_text, &metas[i..j], dir, sideways, lookup));
        i = j;
    }
    out
}

/// Shapes a single wrapped horizontal line in visual BiDi order via `ParagraphBidiInfo::visual_runs`.
fn shape_visual_horizontal_line(
    para_text: &str,
    bidi: &ParagraphBidiInfo<'_>,
    line_metas: &[ClusterMeta],
    lookup: &dyn FontStackLookup,
) -> Vec<ShapedClusterGroup> {
    if line_metas.is_empty() {
        return Vec::new();
    }
    let byte_start = line_metas.first().unwrap().byte_start;
    let byte_end = line_metas.last().unwrap().byte_end;
    let (levels, runs) = bidi.visual_runs(byte_start..byte_end);

    let mut out = Vec::with_capacity(line_metas.len());
    for run_range in runs {
        let is_rtl = levels
            .get(run_range.start)
            .is_some_and(|lvl| lvl.is_rtl());
        let dir = if is_rtl {
            HbDirection::RightToLeft
        } else {
            HbDirection::LeftToRight
        };
        // Collect clusters overlapping this visual BiDi byte range (in logical order).
        let run_metas: Vec<ClusterMeta> = line_metas
            .iter()
            .filter(|m| m.byte_start >= run_range.start && m.byte_end <= run_range.end)
            .cloned()
            .collect();
        if run_metas.is_empty() {
            continue;
        }
        // Split by uniform style/font runs; under RTL visual order, later logical style runs
        // appear to the left of earlier ones!
        let mut sub_slices: Vec<&[ClusterMeta]> = Vec::new();
        let mut i = 0;
        while i < run_metas.len() {
            let mut j = i + 1;
            while j < run_metas.len() && styles_shape_compatible(&run_metas[i], &run_metas[j]) {
                j += 1;
            }
            sub_slices.push(&run_metas[i..j]);
            i = j;
        }
        if is_rtl {
            sub_slices.reverse();
        }
        for sub in sub_slices {
            out.extend(shape_uniform_run(para_text, sub, dir, false, lookup));
        }
    }
    out
}

/// Shapes `"…"` using the base style for `overflow: ellipsis`.
fn shape_ellipsis(style: &TextLayoutStyle, is_vertical: bool, lookup: &dyn FontStackLookup) -> Vec<ShapedClusterGroup> {
    let resolved = ResolvedStyle::from_base(style);
    let (font_id, face_idx) = resolve_font_face(lookup, &resolved, "…");
    let upright = is_upright_in_vertical('…', style.orientation);
    let meta = ClusterMeta {
        byte_start: 0,
        byte_end: "…".len(),
        cluster_index: usize::MAX,
        style: resolved,
        font_id,
        face_idx,
        is_whitespace: false,
        upright,
    };
    let (dir, sideways) = if is_vertical {
        if upright {
            (HbDirection::TopToBottom, false)
        } else {
            (HbDirection::LeftToRight, true)
        }
    } else {
        (HbDirection::LeftToRight, false)
    };
    shape_uniform_run("…", &[meta], dir, sideways, lookup)
}

fn measure_groups_inline(groups: &[ShapedClusterGroup]) -> f32 {
    if groups.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f32;
    for (i, g) in groups.iter().enumerate() {
        sum += g.inline_advance;
        if i + 1 < groups.len() {
            sum += g.tracking_px;
        }
    }
    sum
}

struct WrappedLine {
    groups: Vec<ShapedClusterGroup>,
    hard_break: bool,
    is_rtl: bool,
    inline_extent: f32,
    ascent: f32,
    descent: f32,
    em_px: f32,
    natural_block_advance: f32,
}

fn compute_line_metrics(
    groups: &[ShapedClusterGroup],
    base_metrics: ScaledFontMetrics,
    base_em_px: f32,
    is_vertical: bool,
) -> (f32, f32, f32, f32) {
    if groups.is_empty() {
        let nat = if is_vertical {
            base_metrics.natural_col_advance(base_em_px)
        } else {
            base_metrics.natural_line_advance(base_em_px)
        };
        return (base_metrics.ascent, base_metrics.descent, base_em_px, nat);
    }
    let mut ascent = 0.0_f32;
    let mut descent = 0.0_f32;
    let mut em_px = 0.0_f32;
    let mut nat = 0.0_f32;
    for g in groups {
        ascent = ascent.max(g.metrics.ascent);
        descent = descent.max(g.metrics.descent);
        em_px = em_px.max(g.em_px);
        let g_nat = if is_vertical {
            g.metrics.natural_col_advance(g.em_px)
        } else {
            g.metrics.natural_line_advance(g.em_px)
        };
        nat = nat.max(g_nat);
    }
    (ascent, descent, em_px.max(1.0), nat.max(1.0))
}

fn trim_trailing_whitespace(groups: &mut Vec<ShapedClusterGroup>) {
    while groups.last().is_some_and(|g| g.is_whitespace) {
        groups.pop();
    }
}

/// Truncates a line's shaped cluster groups to fit `max_inline` (with optional `"…"` suffix).
fn apply_inline_overflow(
    groups: &mut Vec<ShapedClusterGroup>,
    max_inline: f32,
    overflow: TextOverflowMode,
    style: &TextLayoutStyle,
    is_vertical: bool,
    lookup: &dyn FontStackLookup,
) -> f32 {
    let cur = measure_groups_inline(groups);
    if cur <= max_inline + 1e-3 || overflow == TextOverflowMode::Visible {
        return cur;
    }
    if overflow == TextOverflowMode::Clip {
        let mut kept = 0usize;
        let mut w = 0.0_f32;
        for (i, g) in groups.iter().enumerate() {
            let next_w = w + g.inline_advance + if i > 0 { groups[i - 1].tracking_px } else { 0.0 };
            if next_w <= max_inline + 1e-3 {
                w = next_w;
                kept = i + 1;
            } else {
                break;
            }
        }
        groups.truncate(kept);
        return measure_groups_inline(groups);
    }
    // Ellipsis
    let ellipsis = shape_ellipsis(style, is_vertical, lookup);
    let ell_w = measure_groups_inline(&ellipsis);
    let budget = (max_inline - ell_w).max(0.0);
    let mut kept = 0usize;
    let mut w = 0.0_f32;
    for (i, g) in groups.iter().enumerate() {
        let next_w = w + g.inline_advance + if i > 0 { groups[i - 1].tracking_px } else { 0.0 };
        if next_w <= budget + 1e-3 {
            w = next_w;
            kept = i + 1;
        } else {
            break;
        }
    }
    groups.truncate(kept);
    trim_trailing_whitespace(groups);
    groups.extend(ellipsis);
    measure_groups_inline(groups)
}

/// Performs complete rich text shaping, BiDi reordering, wrapping, overflow, alignment,
/// anchoring, and optional per-cluster animation transforms.
pub fn layout_rich_text(
    text: &str,
    style: &TextLayoutStyle,
    spans: &[TextStyleSpan],
    cluster_transforms: &[TextClusterTransform],
    lookup: &dyn FontStackLookup,
) -> ShapedTextLayout {
    if text.is_empty() {
        return ShapedTextLayout::default();
    }

    let is_vertical = matches!(
        style.writing_mode,
        TextWritingMode::VerticalRl | TextWritingMode::VerticalLr
    );
    let default_id = lookup.default_font_id();
    let base_font_id = if lookup.font_faces(style.font).is_some_and(|f| !f.is_empty()) {
        style.font
    } else {
        default_id
    };
    let Some(base_faces) = lookup.font_faces(base_font_id) else {
        return ShapedTextLayout::default();
    };
    let Some(base_face) = base_faces.first() else {
        return ShapedTextLayout::default();
    };
    let (_, base_coords) = base_face.varied_instance(&style.axes);
    let base_metrics = base_face.scaled_metrics(style.size_px.max(1e-3), &base_coords);
    let base_em_px = (style.size_px * base_face.face_scale).max(1e-3);

    // Inline and block constraints from optional `box_size`.
    let (inline_limit, block_limit) = match style.box_size {
        Some([bw, bh]) => {
            if is_vertical {
                (
                    (bh > 0.0).then_some(bh),
                    (bw > 0.0).then_some(bw),
                )
            } else {
                (
                    (bw > 0.0).then_some(bw),
                    (bh > 0.0).then_some(bh),
                )
            }
        }
        None => (None, None),
    };

    // Build global grapheme cluster index table across the whole string so `runs[]` and
    // `cluster_transforms[]` stay exact across `\n` paragraphs.
    let mut wrapped_lines: Vec<WrappedLine> = Vec::new();
    let mut global_cluster_idx = 0usize;

    let raw_paragraphs: Vec<&str> = text.split('\n').collect();
    for (p_idx, raw_para) in raw_paragraphs.iter().enumerate() {
        let para = raw_para.strip_suffix('\r').unwrap_or(raw_para);
        let graphemes: Vec<(usize, &str)> = para.grapheme_indices(true).collect();

        if graphemes.is_empty() {
            let (asc, desc, em, nat) =
                compute_line_metrics(&[], base_metrics, base_em_px, is_vertical);
            let is_rtl = style.direction == TextDirection::Rtl;
            wrapped_lines.push(WrappedLine {
                groups: Vec::new(),
                hard_break: true,
                is_rtl,
                inline_extent: 0.0,
                ascent: asc,
                descent: desc,
                em_px: em,
                natural_block_advance: nat,
            });
            // Advance global cluster counter for the '\n' delimiter itself (matches `text.graphemes(true)`).
            if p_idx + 1 < raw_paragraphs.len() {
                global_cluster_idx += 1;
            }
            continue;
        }

        let mut metas = Vec::with_capacity(graphemes.len());
        for &(b_start, g) in &graphemes {
            let cidx = global_cluster_idx;
            global_cluster_idx += 1;
            let resolved = resolve_style_for_cluster(style, spans, cidx);
            let (font_id, face_idx) = resolve_font_face(lookup, &resolved, g);
            let is_ws = g.chars().all(char::is_whitespace);
            let upright = first_base_char(g)
                .map(|c| is_upright_in_vertical(c, style.orientation))
                .unwrap_or(true);
            metas.push(ClusterMeta {
                byte_start: b_start,
                byte_end: b_start + g.len(),
                cluster_index: cidx,
                style: resolved,
                font_id,
                face_idx,
                is_whitespace: is_ws,
                upright,
            });
        }
        // Account for the `\n` grapheme (or `\r\n` as a single extended grapheme cluster).
        if p_idx + 1 < raw_paragraphs.len() {
            global_cluster_idx += 1;
        }

        let default_bidi_level = match style.direction {
            TextDirection::Auto => None,
            TextDirection::Ltr => Some(Level::ltr()),
            TextDirection::Rtl => Some(Level::rtl()),
        };
        let bidi = ParagraphBidiInfo::new(para, default_bidi_level);
        let para_is_rtl = !is_vertical && bidi.paragraph_level.is_rtl();

        // Determine line slices (ranges of indices into `metas`).
        let line_ranges: Vec<(usize, usize, bool)> = if let (Some(max_in), true) =
            (inline_limit, style.wrap != TextWrapMode::None)
        {
            // Shape logical clusters once to measure break widths accurately.
            let shaped_all = shape_logical_clusters(para, &metas, is_vertical, lookup);
            // Map each meta index -> measured advance & tracking.
            let mut adv_by_meta = vec![0.0_f32; metas.len()];
            let mut trk_by_meta = vec![0.0_f32; metas.len()];
            let mut meta_idx_by_cidx: HashMap<usize, usize> =
                HashMap::with_capacity(metas.len());
            for (mi, m) in metas.iter().enumerate() {
                meta_idx_by_cidx.insert(m.cluster_index, mi);
            }
            for grp in &shaped_all {
                if let Some(&mi) = meta_idx_by_cidx.get(&grp.cluster_index) {
                    adv_by_meta[mi] += grp.inline_advance;
                    trk_by_meta[mi] = grp.tracking_px;
                }
            }

            // Build allowed break-after flags for each meta index.
            let mut can_break_after = vec![false; metas.len()];
            match style.wrap {
                TextWrapMode::Grapheme => {
                    can_break_after.fill(true);
                }
                TextWrapMode::Word => {
                    for (break_byte, opp) in linebreaks(para) {
                        if matches!(opp, BreakOpportunity::Allowed | BreakOpportunity::Mandatory) {
                            if let Some(pos) =
                                metas.iter().position(|m| m.byte_end == break_byte)
                            {
                                can_break_after[pos] = true;
                            }
                        }
                    }
                    if let Some(last) = can_break_after.last_mut() {
                        *last = true;
                    }
                }
                TextWrapMode::None => {}
            }

            let mut ranges = Vec::new();
            let mut start = 0usize;
            while start < metas.len() {
                let mut cur_w = 0.0_f32;
                let mut last_allowed_end: Option<usize> = None;
                let mut fit_end = start + 1;
                let mut i = start;
                while i < metas.len() {
                    let add_trk = if i > start { trk_by_meta[i - 1] } else { 0.0 };
                    let next_w = cur_w + add_trk + adv_by_meta[i];
                    let is_ws = metas[i].is_whitespace;
                    // Whitespace at end of a wrapped line does not trigger overflow by itself.
                    if next_w <= max_in + 1e-3 || is_ws {
                        cur_w = next_w;
                        fit_end = i + 1;
                        if can_break_after[i] {
                            last_allowed_end = Some(i + 1);
                        }
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i == metas.len() {
                    ranges.push((start, metas.len(), true));
                    break;
                }
                let end = last_allowed_end.unwrap_or(fit_end).max(start + 1);
                ranges.push((start, end, false));
                start = end;
                // Skip leading ASCII spaces after a soft wrap (preserving intentional indentation on hard lines).
                while start < metas.len() && metas[start].is_whitespace {
                    start += 1;
                }
            }
            ranges
        } else {
            vec![(0, metas.len(), true)]
        };

        for (lo, hi, hard_break) in line_ranges {
            let slice = &metas[lo..hi];
            let mut groups = if is_vertical {
                shape_logical_clusters(para, slice, true, lookup)
            } else {
                shape_visual_horizontal_line(para, &bidi, slice, lookup)
            };
            if !hard_break {
                trim_trailing_whitespace(&mut groups);
            }
            let inline_extent = if let Some(max_in) = inline_limit {
                if style.wrap == TextWrapMode::None {
                    apply_inline_overflow(
                        &mut groups,
                        max_in,
                        style.overflow,
                        style,
                        is_vertical,
                        lookup,
                    )
                } else {
                    measure_groups_inline(&groups)
                }
            } else {
                measure_groups_inline(&groups)
            };
            let (asc, desc, em, nat) =
                compute_line_metrics(&groups, base_metrics, base_em_px, is_vertical);
            wrapped_lines.push(WrappedLine {
                groups,
                hard_break,
                is_rtl: para_is_rtl,
                inline_extent,
                ascent: asc,
                descent: desc,
                em_px: em,
                natural_block_advance: nat,
            });
        }
    }

    // Apply block-axis overflow (`Clip` / `Ellipsis`) when `block_limit` is active.
    if let Some(max_block) = block_limit
        && style.overflow != TextOverflowMode::Visible
        && !wrapped_lines.is_empty()
    {
        let mut acc = 0.0_f32;
        let mut keep_count = 0usize;
        for (i, line) in wrapped_lines.iter().enumerate() {
            let line_h = match style.line_height {
                Some(lh) => (line.em_px * lh).max(1.0),
                None => {
                    if is_vertical {
                        line.natural_block_advance
                    } else if i == 0 {
                        (line.ascent + line.descent).max(1.0)
                    } else {
                        wrapped_lines[i - 1].natural_block_advance
                    }
                }
            };
            if i == 0 {
                if line_h <= max_block + 1e-3 || line_h * 0.5 <= max_block {
                    acc = line_h;
                    keep_count = 1;
                } else {
                    break;
                }
            } else if acc + line_h <= max_block + 1e-3 {
                acc += line_h;
                keep_count = i + 1;
            } else {
                break;
            }
        }
        if keep_count < wrapped_lines.len() {
            wrapped_lines.truncate(keep_count);
            if style.overflow == TextOverflowMode::Ellipsis
                && let Some(last_line) = wrapped_lines.last_mut()
            {
                let ell_limit = inline_limit.unwrap_or(last_line.inline_extent);
                let ellipsis = shape_ellipsis(style, is_vertical, lookup);
                let ell_w = measure_groups_inline(&ellipsis);
                let budget = (ell_limit - ell_w).max(0.0);
                let mut kept = 0usize;
                let mut w = 0.0_f32;
                for (i, g) in last_line.groups.iter().enumerate() {
                    let nw = w
                        + g.inline_advance
                        + if i > 0 {
                            last_line.groups[i - 1].tracking_px
                        } else {
                            0.0
                        };
                    if nw <= budget + 1e-3 {
                        w = nw;
                        kept = i + 1;
                    } else {
                        break;
                    }
                }
                last_line.groups.truncate(kept);
                trim_trailing_whitespace(&mut last_line.groups);
                last_line.groups.extend(ellipsis);
                last_line.inline_extent = measure_groups_inline(&last_line.groups);
                last_line.hard_break = true;
            }
        }
    }

    if wrapped_lines.is_empty() {
        return ShapedTextLayout::default();
    }

    // Compute total block extent & max inline extent.
    let max_inline = wrapped_lines
        .iter()
        .map(|l| l.inline_extent)
        .fold(0.0_f32, f32::max);

    let line_advances: Vec<f32> = wrapped_lines
        .iter()
        .map(|l| match style.line_height {
            Some(lh) => (l.em_px * lh).max(1.0),
            None => l.natural_block_advance,
        })
        .collect();

    let content_block = if is_vertical {
        line_advances.iter().sum::<f32>()
    } else if style.line_height.is_some() {
        line_advances.iter().sum::<f32>()
    } else {
        let mut h = 0.0_f32;
        for (i, l) in wrapped_lines.iter().enumerate() {
            if i + 1 < wrapped_lines.len() {
                h += line_advances[i];
            } else {
                h += (l.ascent + l.descent).max(1.0);
            }
        }
        h
    };

    let (content_w, content_h) = if is_vertical {
        (content_block, max_inline)
    } else {
        (max_inline, content_block)
    };

    let ref_w = match style.box_size {
        Some([bw, _]) if bw > 0.0 => bw,
        _ => content_w,
    };
    let ref_h = match style.box_size {
        Some([_, bh]) if bh > 0.0 => bh,
        _ => content_h,
    };
    let ref_inline = if is_vertical { ref_h } else { ref_w };

    let block_left = -style.anchor[0] * ref_w;
    let block_top = -style.anchor[1] * ref_h;

    let mut out_glyphs = Vec::with_capacity(text.chars().count());
    let mut block_cursor = 0.0_f32;

    for (line_idx, line) in wrapped_lines.iter().enumerate() {
        let line_adv = line_advances[line_idx];
        let slack = (ref_inline - line.inline_extent).max(0.0);

        // Compute inline start offset & optional justify extra spacing.
        let use_justify = style.align == TextAlignMode::Justify
            && !line.hard_break
            && line.groups.len() > 1
            && slack > 1e-3;

        let (inline_offset, justify_ws_gap, justify_all_gap) = if use_justify {
            let ws_count = line
                .groups
                .iter()
                .enumerate()
                .filter(|&(i, g)| i > 0 && i + 1 < line.groups.len() && g.is_whitespace)
                .count();
            if ws_count > 0 {
                (0.0, slack / ws_count as f32, 0.0)
            } else {
                (0.0, 0.0, slack / (line.groups.len() - 1) as f32)
            }
        } else {
            let off = match (style.align, line.is_rtl) {
                (TextAlignMode::Start | TextAlignMode::Justify, false) => 0.0,
                (TextAlignMode::Start | TextAlignMode::Justify, true) => slack,
                (TextAlignMode::Center, _) => slack * 0.5,
                (TextAlignMode::End, false) => slack,
                (TextAlignMode::End, true) => 0.0,
            };
            (off, 0.0, 0.0)
        };

        if !is_vertical {
            let baseline_y = if style.line_height.is_some() {
                let half_lead = 0.5 * (line_adv - (line.ascent + line.descent));
                block_top + block_cursor + half_lead + line.ascent
            } else {
                block_top + block_cursor + line.ascent
            };
            let mut cursor_x = block_left + inline_offset;
            for (gi, grp) in line.groups.iter().enumerate() {
                let cluster_x = cursor_x;
                let mut g_cursor = cursor_x;
                for g in &grp.glyphs {
                    let pen_x = g_cursor + g.x_offset;
                    let pen_y = baseline_y - g.y_offset;
                    out_glyphs.push(PositionedGlyph {
                        font_id: g.font_id,
                        face_index: g.face_index,
                        glyph_id: g.glyph_id,
                        cluster_index: g.cluster_index,
                        pen_pos: [pen_x, pen_y],
                        size_px: g.size_px,
                        sideways: false,
                        rotation: 0.0,
                        scale: [1.0, 1.0],
                        local_pivot: [cluster_x + grp.inline_advance * 0.5, baseline_y - g.ascent * 0.4],
                        color: g.color,
                        stroke: g.stroke,
                        normalized_coords: g.normalized_coords.clone(),
                    });
                    g_cursor += g.x_advance;
                }
                cursor_x += grp.inline_advance;
                if gi + 1 < line.groups.len() {
                    cursor_x += grp.tracking_px + justify_all_gap;
                    if gi > 0 && grp.is_whitespace {
                        cursor_x += justify_ws_gap;
                    }
                }
            }
        } else {
            let col_cx = match style.writing_mode {
                TextWritingMode::VerticalRl => block_left + ref_w - block_cursor - line_adv * 0.5,
                TextWritingMode::VerticalLr | TextWritingMode::Horizontal => {
                    block_left + block_cursor + line_adv * 0.5
                }
            };
            let mut cursor_y = block_top + inline_offset;
            for (gi, grp) in line.groups.iter().enumerate() {
                let cluster_y = cursor_y;
                let mut g_cursor = cursor_y;
                for g in &grp.glyphs {
                    if g.sideways {
                        // Rotate horizontal glyph +90 deg CW around the vertical column centerline.
                        let mid_y = 0.5 * (g.ascent - g.descent);
                        let pen_x = col_cx - mid_y + g.y_offset;
                        let pen_y = g_cursor + g.x_offset;
                        out_glyphs.push(PositionedGlyph {
                            font_id: g.font_id,
                            face_index: g.face_index,
                            glyph_id: g.glyph_id,
                            cluster_index: g.cluster_index,
                            pen_pos: [pen_x, pen_y],
                            size_px: g.size_px,
                            sideways: true,
                            rotation: 0.0,
                            scale: [1.0, 1.0],
                            local_pivot: [col_cx, cluster_y + grp.inline_advance * 0.5],
                            color: g.color,
                            stroke: g.stroke,
                            normalized_coords: g.normalized_coords.clone(),
                        });
                        g_cursor += g.x_advance.max(0.0);
                    } else {
                        // HarfBuzz TopToBottom already embeds `-v_origin` in `(x_offset, y_offset)`.
                        let pen_x = col_cx + g.x_offset;
                        let pen_y = g_cursor - g.y_offset;
                        out_glyphs.push(PositionedGlyph {
                            font_id: g.font_id,
                            face_index: g.face_index,
                            glyph_id: g.glyph_id,
                            cluster_index: g.cluster_index,
                            pen_pos: [pen_x, pen_y],
                            size_px: g.size_px,
                            sideways: false,
                            rotation: 0.0,
                            scale: [1.0, 1.0],
                            local_pivot: [col_cx, cluster_y + grp.inline_advance * 0.5],
                            color: g.color,
                            stroke: g.stroke,
                            normalized_coords: g.normalized_coords.clone(),
                        });
                        g_cursor += (-g.y_advance).max(0.0);
                    }
                }
                cursor_y += grp.inline_advance;
                if gi + 1 < line.groups.len() {
                    cursor_y += grp.tracking_px + justify_all_gap;
                    if gi > 0 && grp.is_whitespace {
                        cursor_y += justify_ws_gap;
                    }
                }
            }
        }

        block_cursor += line_adv;
    }

    // Apply per-cluster animator transforms if provided.
    if !cluster_transforms.is_empty() {
        for g in &mut out_glyphs {
            if let Some(tr) = cluster_transforms.get(g.cluster_index) {
                g.pen_pos[0] += tr.offset[0];
                g.pen_pos[1] += tr.offset[1];
                g.local_pivot[0] += tr.offset[0];
                g.local_pivot[1] += tr.offset[1];
                g.rotation += tr.rotation;
                g.scale[0] *= tr.scale[0];
                g.scale[1] *= tr.scale[1];
                for c in 0..4 {
                    g.color[c] *= tr.color_mul[c];
                }
                if let Some(ref mut st) = g.stroke {
                    for c in 0..4 {
                        st.color[c] *= tr.color_mul[c];
                    }
                }
            }
        }
    }

    ShapedTextLayout {
        glyphs: out_glyphs,
        width: content_w,
        height: content_h,
        line_count: wrapped_lines.len(),
    }
}

/// Counts extended Unicode grapheme clusters (matching `runs[]` and cluster animator indices).
#[inline]
pub fn grapheme_count(text: &str) -> usize {
    text.graphemes(true).count()
}

/// Shapes a single-line string into grapheme clusters with exact `harfrust` advances
/// for arc-length path placement (`NodeKind::Text` with `path`).
pub fn shape_clusters_for_path(
    text: &str,
    style: &TextLayoutStyle,
    spans: &[TextStyleSpan],
    lookup: &dyn FontStackLookup,
) -> Vec<ShapedPathCluster> {
    if text.is_empty() {
        return Vec::new();
    }
    let graphemes: Vec<(usize, &str)> = text.grapheme_indices(true).collect();
    if graphemes.is_empty() {
        return Vec::new();
    }
    let mut metas = Vec::with_capacity(graphemes.len());
    for (cidx, &(b_start, g)) in graphemes.iter().enumerate() {
        let resolved = resolve_style_for_cluster(style, spans, cidx);
        let (font_id, face_idx) = resolve_font_face(lookup, &resolved, g);
        metas.push(ClusterMeta {
            byte_start: b_start,
            byte_end: b_start + g.len(),
            cluster_index: cidx,
            style: resolved,
            font_id,
            face_idx,
            is_whitespace: g.chars().all(char::is_whitespace),
            upright: true,
        });
    }

    let default_bidi = match style.direction {
        TextDirection::Auto => None,
        TextDirection::Ltr => Some(Level::ltr()),
        TextDirection::Rtl => Some(Level::rtl()),
    };
    let bidi = ParagraphBidiInfo::new(text, default_bidi);
    let groups = shape_visual_horizontal_line(text, &bidi, &metas, lookup);

    let mut out = Vec::with_capacity(groups.len());
    for (gi, grp) in groups.iter().enumerate() {
        let adv = grp.inline_advance
            + if gi + 1 < groups.len() {
                grp.tracking_px
            } else {
                0.0
            };
        let slice = text.get(grp.byte_start..grp.byte_end).unwrap_or("");
        let mut cursor = -0.5 * grp.inline_advance;
        let mut glyphs = Vec::with_capacity(grp.glyphs.len());
        for g in &grp.glyphs {
            glyphs.push(ShapedPathGlyph {
                font_id: g.font_id,
                face_index: g.face_index,
                glyph_id: g.glyph_id,
                offset: [cursor + g.x_offset, -g.y_offset],
                size: g.size_px,
                color: g.color,
                stroke: g.stroke,
                normalized_coords: g.normalized_coords.clone(),
            });
            cursor += g.x_advance;
        }
        out.push(ShapedPathCluster {
            cluster_index: grp.cluster_index,
            text: slice.to_string(),
            advance: adv.max(0.0),
            glyphs,
        });
    }
    out
}
