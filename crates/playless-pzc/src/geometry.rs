//! 2D affine transforms, dynamic stage layout, path arc-length parameterization,
//! and deterministic shape/region containment queries for PhiZone 0.1.0.

use std::sync::Arc;

use crate::ast::{Axis, EdgeKind, FillRule};

/// Default continuous stage aspect range `[4/3, 21/9]` when `stage` omits aspect constraints.
pub const DEFAULT_MIN_ASPECT: f64 = 4.0 / 3.0;
pub const DEFAULT_MAX_ASPECT: f64 = 21.0 / 9.0;

/// Column-vector 2D affine transform matrix:
/// ```text
/// [ a  c  tx ] [ x ]   [ a*x + c*y + tx ]
/// [ b  d  ty ] [ y ] = [ b*x + d*y + ty ]
/// [ 0  0   1 ] [ 1 ]   [        1       ]
/// ```
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Mat2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Default for Mat2D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat2D {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    #[inline]
    pub fn translation(x: f64, y: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: x,
            ty: y,
        }
    }

    /// Clockwise rotation in degrees (stage coordinates: +X right, +Y down).
    #[inline]
    pub fn rotation_deg(deg: f64) -> Self {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Horizontal skew: `x' = x + y * tan(skew_x_deg)`.
    /// Returns `None` if `tan(skew_x_deg)` is non-finite or singular (`cos(rad) ~ 0`).
    #[inline]
    pub fn skew_x_deg(deg: f64) -> Option<Self> {
        let rad = deg.to_radians();
        if rad.cos().abs() < 1e-12 {
            return None;
        }
        let t = rad.tan();
        if !t.is_finite() {
            return None;
        }
        Some(Self {
            a: 1.0,
            b: 0.0,
            c: t,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        })
    }

    #[inline]
    pub fn scale(sx: f64, sy: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Builds `T(position) * R(rotation) * Kx(skew_x) * Scale(scale) * T(-anchor)`.
    pub fn from_transform(
        position: [f64; 2],
        rotation_deg: f64,
        scale: [f64; 2],
        anchor: [f64; 2],
        skew_x_deg: f64,
    ) -> Result<Self, String> {
        let kx = Self::skew_x_deg(skew_x_deg)
            .ok_or_else(|| format!("undefined tan(skewX) for angle {skew_x_deg} deg"))?;
        Ok(Self::translation(position[0], position[1])
            .mul(Self::rotation_deg(rotation_deg))
            .mul(kx)
            .mul(Self::scale(scale[0], scale[1]))
            .mul(Self::translation(-anchor[0], -anchor[1])))
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            tx: self.a * rhs.tx + self.c * rhs.ty + self.tx,
            ty: self.b * rhs.tx + self.d * rhs.ty + self.ty,
        }
    }

    #[inline]
    pub fn transform_point(self, p: [f64; 2]) -> [f64; 2] {
        [
            self.a * p[0] + self.c * p[1] + self.tx,
            self.b * p[0] + self.d * p[1] + self.ty,
        ]
    }

    #[inline]
    pub fn transform_vector(self, v: [f64; 2]) -> [f64; 2] {
        [self.a * v[0] + self.c * v[1], self.b * v[0] + self.d * v[1]]
    }

    #[inline]
    pub fn determinant(self) -> f64 {
        self.a * self.d - self.b * self.c
    }

    #[inline]
    pub fn inverse(self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() <= 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let a = self.d * inv_det;
        let b = -self.b * inv_det;
        let c = -self.c * inv_det;
        let d = self.a * inv_det;
        let tx = -(a * self.tx + c * self.ty);
        let ty = -(b * self.tx + d * self.ty);
        Some(Self { a, b, c, d, tx, ty })
    }
}

// ============================================================================
// Dynamic Stage Layout
// ============================================================================

/// Evaluated logical stage and output viewport mapping at a specific instant.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StageLayout {
    pub output_px: [f64; 2],
    pub design_du: [f64; 2],
    pub aspect: f64,
    /// Stage logical dimensions in design units: `[H * r, H]`.
    pub stage_du: [f64; 2],
    /// Single uniform scale `k = min(Wo / (H * r), Ho / H)` (pixels per du).
    pub px_per_du: f64,
    /// Centered logical output rectangle `[x, y, width, height]` in physical pixels.
    pub rect_px: [f64; 4],
}

impl StageLayout {
    pub fn solve_continuous(
        output_px: [f64; 2],
        design: [u32; 2],
        min_aspect: f64,
        max_aspect: f64,
    ) -> Result<Self, String> {
        if !min_aspect.is_finite()
            || !max_aspect.is_finite()
            || min_aspect <= 0.0
            || max_aspect < min_aspect
        {
            return Err(format!(
                "invalid stage aspect range [{min_aspect}, {max_aspect}]"
            ));
        }
        let wo = output_px[0].max(1.0);
        let ho = output_px[1].max(1.0);
        let device_ratio = wo / ho;
        let r = device_ratio.clamp(min_aspect, max_aspect);
        Ok(Self::from_aspect([wo, ho], design, r))
    }

    pub fn solve_strict_list(
        output_px: [f64; 2],
        design: [u32; 2],
        candidates: &[f64],
    ) -> Result<Self, String> {
        if candidates.is_empty() {
            return Self::solve_continuous(
                output_px,
                design,
                DEFAULT_MIN_ASPECT,
                DEFAULT_MAX_ASPECT,
            );
        }
        let wo = output_px[0].max(1.0);
        let ho = output_px[1].max(1.0);
        let device_ratio = wo / ho;
        let mut best_r = None;
        let mut best_diff = f64::INFINITY;
        for &cand in candidates {
            if !cand.is_finite() || cand <= 0.0 {
                return Err(format!("invalid candidate aspect ratio {cand}"));
            }
            let diff = (cand - device_ratio).abs();
            // Strictly smaller so ties preserve first appearance in author order.
            if diff < best_diff - 1e-15 {
                best_diff = diff;
                best_r = Some(cand);
            }
        }
        Ok(Self::from_aspect([wo, ho], design, best_r.unwrap()))
    }

    pub fn from_aspect(output_px: [f64; 2], design: [u32; 2], aspect: f64) -> Self {
        let wo = output_px[0].max(1.0);
        let ho = output_px[1].max(1.0);
        let h = design[1] as f64;
        let w = h * aspect;
        let k = (wo / w).min(ho / h);
        let rw = w * k;
        let rh = h * k;
        let rx = 0.5 * (wo - rw);
        let ry = 0.5 * (ho - rh);
        Self {
            output_px: [wo, ho],
            design_du: [design[0] as f64, h],
            aspect,
            stage_du: [w, h],
            px_per_du: k,
            rect_px: [rx, ry, rw, rh],
        }
    }

    /// 1 world unit (wu) = playfield height / 10 in design units.
    #[inline]
    pub fn wu_du(&self) -> f64 {
        self.stage_du[1] / 10.0
    }

    /// 1 world unit in physical pixels.
    #[inline]
    pub fn wu_px(&self) -> f64 {
        self.rect_px[3] / 10.0
    }

    /// Converts stage coordinates (origin at stage center, +X right, +Y down) to output pixels.
    #[inline]
    pub fn stage_to_px(&self, p: [f64; 2]) -> [f64; 2] {
        let cx = self.rect_px[0] + 0.5 * self.rect_px[2];
        let cy = self.rect_px[1] + 0.5 * self.rect_px[3];
        [cx + p[0] * self.px_per_du, cy + p[1] * self.px_per_du]
    }

    /// Converts output physical pixels to stage coordinates.
    #[inline]
    pub fn px_to_stage(&self, p: [f64; 2]) -> [f64; 2] {
        let cx = self.rect_px[0] + 0.5 * self.rect_px[2];
        let cy = self.rect_px[1] + 0.5 * self.rect_px[3];
        [(p[0] - cx) / self.px_per_du, (p[1] - cy) / self.px_per_du]
    }

    /// Returns whether an output pixel lies inside the active logical stage rectangle.
    #[inline]
    pub fn contains_px(&self, p: [f64; 2]) -> bool {
        p[0] >= self.rect_px[0]
            && p[0] <= self.rect_px[0] + self.rect_px[2]
            && p[1] >= self.rect_px[1]
            && p[1] <= self.rect_px[1] + self.rect_px[3]
    }

    /// Pixel-center-rounded scissor rect `[x, y, width, height]` clamped to output bounds.
    pub fn scissor_rect_u32(&self) -> [u32; 4] {
        let max_w = self.output_px[0].round().max(1.0) as i64;
        let max_h = self.output_px[1].round().max(1.0) as i64;
        let x0 = (self.rect_px[0] - 0.5).ceil().max(0.0).min(max_w as f64) as u32;
        let y0 = (self.rect_px[1] - 0.5).ceil().max(0.0).min(max_h as f64) as u32;
        let x1 = (self.rect_px[0] + self.rect_px[2] + 0.5)
            .floor()
            .max(x0 as f64)
            .min(max_w as f64) as u32;
        let y1 = (self.rect_px[1] + self.rect_px[3] + 0.5)
            .floor()
            .max(y0 as f64)
            .min(max_h as f64) as u32;
        [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
    }
}

// ============================================================================
// Evaluated Path & Arc-Length Parameterization
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum EvalPathSeg {
    Line {
        p0: [f64; 2],
        p1: [f64; 2],
    },
    Cubic {
        p0: [f64; 2],
        c1: [f64; 2],
        c2: [f64; 2],
        p1: [f64; 2],
    },
}

impl EvalPathSeg {
    pub fn eval(&self, t: f64) -> [f64; 2] {
        let t = t.clamp(0.0, 1.0);
        match *self {
            Self::Line { p0, p1 } => [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t],
            Self::Cubic { p0, c1, c2, p1 } => {
                let mt = 1.0 - t;
                let mt2 = mt * mt;
                let t2 = t * t;
                let b0 = mt2 * mt;
                let b1 = 3.0 * mt2 * t;
                let b2 = 3.0 * mt * t2;
                let b3 = t2 * t;
                [
                    b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p1[0],
                    b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p1[1],
                ]
            }
        }
    }

    pub fn derivative(&self, t: f64) -> [f64; 2] {
        let t = t.clamp(0.0, 1.0);
        match *self {
            Self::Line { p0, p1 } => [p1[0] - p0[0], p1[1] - p0[1]],
            Self::Cubic { p0, c1, c2, p1 } => {
                let mt = 1.0 - t;
                let dx = 3.0 * mt * mt * (c1[0] - p0[0])
                    + 6.0 * mt * t * (c2[0] - c1[0])
                    + 3.0 * t * t * (p1[0] - c2[0]);
                let dy = 3.0 * mt * mt * (c1[1] - p0[1])
                    + 6.0 * mt * t * (c2[1] - c1[1])
                    + 3.0 * t * t * (p1[1] - c2[1]);
                [dx, dy]
            }
        }
    }

    pub fn transformed(&self, m: Mat2D) -> Self {
        match *self {
            Self::Line { p0, p1 } => Self::Line {
                p0: m.transform_point(p0),
                p1: m.transform_point(p1),
            },
            Self::Cubic { p0, c1, c2, p1 } => Self::Cubic {
                p0: m.transform_point(p0),
                c1: m.transform_point(c1),
                c2: m.transform_point(c2),
                p1: m.transform_point(p1),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvalPath {
    pub segments: Vec<EvalPathSeg>,
    pub closed: bool,
    pub fill_rule: FillRule,
    pub edge: EdgeKind,
    /// Flattened polyline vertices `(point, cumulative_arc_len)` for fast arc-length & distance queries.
    pub polyline: Vec<([f64; 2], f64)>,
    pub total_length: f64,
}

const CUBIC_SUBDIVS: usize = 64;

impl EvalPath {
    pub fn build(
        start: [f64; 2],
        raw_segs: &[(Option<[[f64; 2]; 2]>, [f64; 2])],
        closed: bool,
        fill_rule: FillRule,
        edge: EdgeKind,
    ) -> Self {
        let mut segments = Vec::with_capacity(raw_segs.len() + usize::from(closed));
        let mut cur = start;
        for &(controls, to) in raw_segs {
            match controls {
                Some([c1, c2]) => segments.push(EvalPathSeg::Cubic {
                    p0: cur,
                    c1,
                    c2,
                    p1: to,
                }),
                None => segments.push(EvalPathSeg::Line { p0: cur, p1: to }),
            }
            cur = to;
        }
        if closed && (hypot2(cur, start) > 1e-12 || segments.is_empty()) {
            segments.push(EvalPathSeg::Line { p0: cur, p1: start });
        }
        Self::from_segments(segments, closed, fill_rule, edge)
    }

    pub fn from_segments(
        segments: Vec<EvalPathSeg>,
        closed: bool,
        fill_rule: FillRule,
        edge: EdgeKind,
    ) -> Self {
        let mut polyline = Vec::new();
        let mut total_length = 0.0;

        for seg in &segments {
            match *seg {
                EvalPathSeg::Line { p0, p1 } => {
                    if polyline.is_empty() {
                        polyline.push((p0, 0.0));
                    }
                    let d = hypot2(p0, p1);
                    total_length += d;
                    polyline.push((p1, total_length));
                }
                EvalPathSeg::Cubic { p0, .. } => {
                    if polyline.is_empty() {
                        polyline.push((p0, 0.0));
                    }
                    let mut prev = p0;
                    for i in 1..=CUBIC_SUBDIVS {
                        let t = i as f64 / CUBIC_SUBDIVS as f64;
                        let pt = seg.eval(t);
                        total_length += hypot2(prev, pt);
                        polyline.push((pt, total_length));
                        prev = pt;
                    }
                }
            }
        }
        Self {
            segments,
            closed,
            fill_rule,
            edge,
            polyline,
            total_length,
        }
    }

    pub fn transformed(&self, m: Mat2D) -> Self {
        let segs: Vec<EvalPathSeg> = self.segments.iter().map(|s| s.transformed(m)).collect();
        Self::from_segments(segs, self.closed, self.fill_rule, self.edge)
    }

    /// Parametric query `pointAt(path, u)`: `u` clamped to `[0, 1]`, split evenly across segments.
    pub fn point_at_param(&self, u: f64) -> [f64; 2] {
        if self.segments.is_empty() {
            return [0.0, 0.0];
        }
        let u = u.clamp(0.0, 1.0);
        let n = self.segments.len();
        let scaled = u * n as f64;
        let idx = (scaled.floor() as usize).min(n - 1);
        let local_u = (scaled - idx as f64).clamp(0.0, 1.0);
        self.segments[idx].eval(local_u)
    }

    /// Queries `(point, unit_tangent)` at arc length `s`.
    /// For `s` outside `[0, total_length]`:
    /// - if `wrap_closed && self.closed`, wraps modulo `total_length`.
    /// - otherwise extends along endpoint tangents if `extend`, or clamps to `[0, total_length]`.
    pub fn sample_at_length(
        &self,
        s: f64,
        wrap_closed: bool,
        extend: bool,
    ) -> ([f64; 2], [f64; 2]) {
        if self.polyline.len() < 2 || self.total_length <= 1e-12 {
            let p = self.polyline.first().map(|v| v.0).unwrap_or([0.0, 0.0]);
            return (p, [1.0, 0.0]);
        }

        let s_eff = if wrap_closed && self.closed {
            s.rem_euclid(self.total_length)
        } else if !extend {
            s.clamp(0.0, self.total_length)
        } else {
            s
        };

        if s_eff < 0.0 {
            let t = self.first_nonzero_tangent();
            let p0 = self.polyline[0].0;
            return ([p0[0] + t[0] * s_eff, p0[1] + t[1] * s_eff], t);
        }
        if s_eff > self.total_length {
            let t = self.last_nonzero_tangent();
            let pn = self.polyline.last().unwrap().0;
            let extra = s_eff - self.total_length;
            return ([pn[0] + t[0] * extra, pn[1] + t[1] * extra], t);
        }

        // Binary search in polyline cumulative lengths.
        let idx = self
            .polyline
            .partition_point(|&(_, len)| len <= s_eff)
            .saturating_sub(1)
            .min(self.polyline.len() - 2);
        let (p0, l0) = self.polyline[idx];
        let (p1, l1) = self.polyline[idx + 1];
        let seg_len = l1 - l0;
        let pt = if seg_len > 1e-12 {
            let f = ((s_eff - l0) / seg_len).clamp(0.0, 1.0);
            [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f]
        } else {
            p0
        };

        // At corners take next non-zero tangent in travel direction; at very end take previous.
        let tangent = if (s_eff - self.total_length).abs() <= 1e-12 {
            self.last_nonzero_tangent()
        } else {
            self.tangent_from(idx)
        };
        (pt, tangent)
    }

    fn tangent_from(&self, start_idx: usize) -> [f64; 2] {
        for i in start_idx..self.polyline.len() - 1 {
            let dx = self.polyline[i + 1].0[0] - self.polyline[i].0[0];
            let dy = self.polyline[i + 1].0[1] - self.polyline[i].0[1];
            let l = dx.hypot(dy);
            if l > 1e-12 {
                return [dx / l, dy / l];
            }
        }
        self.last_nonzero_tangent()
    }

    fn first_nonzero_tangent(&self) -> [f64; 2] {
        self.tangent_from(0)
    }

    fn last_nonzero_tangent(&self) -> [f64; 2] {
        for i in (0..self.polyline.len() - 1).rev() {
            let dx = self.polyline[i + 1].0[0] - self.polyline[i].0[0];
            let dy = self.polyline[i + 1].0[1] - self.polyline[i].0[1];
            let l = dx.hypot(dy);
            if l > 1e-12 {
                return [dx / l, dy / l];
            }
        }
        [1.0, 0.0]
    }

    pub fn min_distance_to_point(&self, p: [f64; 2]) -> f64 {
        if self.polyline.is_empty() {
            return f64::INFINITY;
        }
        if self.polyline.len() == 1 {
            return hypot2(p, self.polyline[0].0);
        }
        let mut best_sq = f64::INFINITY;
        for w in self.polyline.windows(2) {
            let d2 = point_to_segment_dist_sq(p, w[0].0, w[1].0);
            if d2 < best_sq {
                best_sq = d2;
            }
        }
        best_sq.sqrt()
    }

    pub fn contains_closed(&self, p: [f64; 2]) -> bool {
        if !self.closed || self.polyline.len() < 3 {
            return false;
        }
        let pts: Vec<[f64; 2]> = self.polyline.iter().map(|v| v.0).collect();
        polygon_contains(&pts, p, self.fill_rule, self.edge)
    }
}

// ============================================================================
// Evaluated Shapes & Regions
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum EvalShapeKind {
    Empty,
    Plane,
    Strip {
        axis: Axis,
        half_width: f64,
        edge: EdgeKind,
    },
    HalfPlane {
        unit_normal: [f64; 2],
        offset: f64,
        edge: EdgeKind,
    },
    Rect {
        half_size: [f64; 2],
        edge: EdgeKind,
    },
    Circle {
        radius: f64,
        edge: EdgeKind,
    },
    Polygon {
        points: Vec<[f64; 2]>,
        fill_rule: FillRule,
        edge: EdgeKind,
    },
    Path(Arc<EvalPath>),
    StrokePath {
        path: Arc<EvalPath>,
        radius: f64,
        edge: EdgeKind,
    },
    Use(Arc<EvalShape>),
    Union(Vec<Arc<EvalShape>>),
    Intersect(Vec<Arc<EvalShape>>),
    Subtract(Vec<Arc<EvalShape>>),
    Xor(Vec<Arc<EvalShape>>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvalShape {
    pub transform: Mat2D,
    pub inv_transform: Option<Mat2D>,
    pub kind: EvalShapeKind,
}

impl EvalShape {
    pub fn new(transform: Mat2D, kind: EvalShapeKind) -> Self {
        Self {
            transform,
            inv_transform: transform.inverse(),
            kind,
        }
    }

    pub fn contains_local(&self, p: [f64; 2]) -> bool {
        let Some(inv) = self.inv_transform else {
            return false;
        };
        let lp = inv.transform_point(p);
        match &self.kind {
            EvalShapeKind::Empty => false,
            EvalShapeKind::Plane => true,
            EvalShapeKind::Strip {
                axis,
                half_width,
                edge,
            } => {
                if *half_width < 0.0 || !half_width.is_finite() {
                    return false;
                }
                let coord = match axis {
                    Axis::X => lp[0].abs(),
                    Axis::Y => lp[1].abs(),
                };
                match edge {
                    EdgeKind::Closed => coord <= *half_width,
                    EdgeKind::Open => coord < *half_width,
                }
            }
            EvalShapeKind::HalfPlane {
                unit_normal,
                offset,
                edge,
            } => {
                let d = lp[0] * unit_normal[0] + lp[1] * unit_normal[1];
                match edge {
                    EdgeKind::Closed => d <= *offset,
                    EdgeKind::Open => d < *offset,
                }
            }
            EvalShapeKind::Rect { half_size, edge } => {
                if half_size[0] < 0.0 || half_size[1] < 0.0 {
                    return false;
                }
                let ax = lp[0].abs();
                let ay = lp[1].abs();
                match edge {
                    EdgeKind::Closed => ax <= half_size[0] && ay <= half_size[1],
                    EdgeKind::Open => ax < half_size[0] && ay < half_size[1],
                }
            }
            EvalShapeKind::Circle { radius, edge } => {
                if *radius < 0.0 || !radius.is_finite() {
                    return false;
                }
                let r2 = lp[0] * lp[0] + lp[1] * lp[1];
                let rad2 = (*radius) * (*radius);
                match edge {
                    EdgeKind::Closed => r2 <= rad2,
                    EdgeKind::Open => r2 < rad2,
                }
            }
            EvalShapeKind::Polygon {
                points,
                fill_rule,
                edge,
            } => polygon_contains(points, lp, *fill_rule, *edge),
            EvalShapeKind::Path(path) => path.contains_closed(lp),
            EvalShapeKind::StrokePath { path, radius, edge } => {
                if *radius < 0.0 || !radius.is_finite() {
                    return false;
                }
                let d = path.min_distance_to_point(lp);
                match edge {
                    EdgeKind::Closed => d <= *radius,
                    EdgeKind::Open => d < *radius,
                }
            }
            EvalShapeKind::Use(inner) => inner.contains_local(lp),
            EvalShapeKind::Union(inputs) => inputs.iter().any(|s| s.contains_local(lp)),
            EvalShapeKind::Intersect(inputs) => inputs.iter().all(|s| s.contains_local(lp)),
            EvalShapeKind::Subtract(inputs) => {
                if inputs.is_empty() {
                    return false;
                }
                if !inputs[0].contains_local(lp) {
                    return false;
                }
                !inputs[1..].iter().any(|s| s.contains_local(lp))
            }
            EvalShapeKind::Xor(inputs) => {
                let mut inside = false;
                for s in inputs {
                    if s.contains_local(lp) {
                        inside = !inside;
                    }
                }
                inside
            }
        }
    }
}

/// A shape placed in stage coordinates (or composed via boolean ops over placed regions).
#[derive(Clone, Debug, PartialEq)]
pub enum EvalRegion {
    Placed {
        shape: Arc<EvalShape>,
        space_world: Mat2D,
        space_inv: Option<Mat2D>,
    },
    Union(Arc<EvalRegion>, Arc<EvalRegion>),
    Intersect(Arc<EvalRegion>, Arc<EvalRegion>),
    Subtract(Arc<EvalRegion>, Arc<EvalRegion>),
    Xor(Arc<EvalRegion>, Arc<EvalRegion>),
}

impl EvalRegion {
    pub fn place(shape: Arc<EvalShape>, space_world: Mat2D) -> Self {
        Self::Placed {
            shape,
            space_world,
            space_inv: space_world.inverse(),
        }
    }

    pub fn contains(&self, stage_pt: [f64; 2]) -> bool {
        match self {
            Self::Placed {
                shape, space_inv, ..
            } => match space_inv {
                Some(inv) => shape.contains_local(inv.transform_point(stage_pt)),
                None => false,
            },
            Self::Union(a, b) => a.contains(stage_pt) || b.contains(stage_pt),
            Self::Intersect(a, b) => a.contains(stage_pt) && b.contains(stage_pt),
            Self::Subtract(a, b) => a.contains(stage_pt) && !b.contains(stage_pt),
            Self::Xor(a, b) => a.contains(stage_pt) ^ b.contains(stage_pt),
        }
    }
}

#[inline]
fn hypot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn point_to_segment_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-24 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let cx = a[0] + abx * t;
    let cy = a[1] + aby * t;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    dx * dx + dy * dy
}

fn polygon_contains(pts: &[[f64; 2]], p: [f64; 2], fill_rule: FillRule, edge: EdgeKind) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    const EDGE_EPS_SQ: f64 = 1e-18;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        if point_to_segment_dist_sq(p, a, b) <= EDGE_EPS_SQ {
            return edge == EdgeKind::Closed;
        }
    }

    match fill_rule {
        FillRule::EvenOdd => {
            let mut inside = false;
            let mut j = n - 1;
            for i in 0..n {
                let pi = pts[i];
                let pj = pts[j];
                if ((pi[1] > p[1]) != (pj[1] > p[1]))
                    && (p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0])
                {
                    inside = !inside;
                }
                j = i;
            }
            inside
        }
        FillRule::NonZero => {
            let mut winding = 0_i32;
            for i in 0..n {
                let a = pts[i];
                let b = pts[(i + 1) % n];
                if a[1] <= p[1] {
                    if b[1] > p[1] && cross2(a, b, p) > 0.0 {
                        winding += 1;
                    }
                } else if b[1] <= p[1] && cross2(a, b, p) < 0.0 {
                    winding -= 1;
                }
            }
            winding != 0
        }
    }
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_layout_motion_example_checkpoints() {
        // 1920x1080 output, beat 4 maxAspect = 4/3 => canvas 1440x1080, margins 240px each side.
        let layout =
            StageLayout::solve_continuous([1920.0, 1080.0], [1920, 1080], 4.0 / 3.0, 4.0 / 3.0)
                .unwrap();
        assert!((layout.rect_px[0] - 240.0).abs() < 1e-9);
        assert!((layout.rect_px[2] - 1440.0).abs() < 1e-9);
        assert!((layout.rect_px[3] - 1080.0).abs() < 1e-9);

        // 1600x1000 output with strict list [4/3, 16/9, 21/9] selects 16/9 => 1600x900, 50px top/bottom.
        let strict = StageLayout::solve_strict_list(
            [1600.0, 1000.0],
            [1920, 1080],
            &[4.0 / 3.0, 16.0 / 9.0, 21.0 / 9.0],
        )
        .unwrap();
        assert!((strict.rect_px[1] - 50.0).abs() < 1e-9);
        assert!((strict.rect_px[2] - 1600.0).abs() < 1e-9);
        assert!((strict.rect_px[3] - 900.0).abs() < 1e-9);
    }

    #[test]
    fn shared_ring_subtract_hole_closed_edge() {
        let outer = Arc::new(EvalShape::new(
            Mat2D::IDENTITY,
            EvalShapeKind::Rect {
                half_size: [280.0, 130.0],
                edge: EdgeKind::Closed,
            },
        ));
        let hole = Arc::new(EvalShape::new(
            Mat2D::IDENTITY,
            EvalShapeKind::Circle {
                radius: 80.0,
                edge: EdgeKind::Closed,
            },
        ));
        let ring = Arc::new(EvalShape::new(
            Mat2D::IDENTITY,
            EvalShapeKind::Subtract(vec![outer, hole]),
        ));
        let region = EvalRegion::place(ring, Mat2D::translation(0.0, 120.0));
        assert!(!region.contains([0.0, 120.0]));
        assert!(!region.contains([80.0, 120.0])); // closed hole excludes edge
        assert!(region.contains([81.0, 120.0]));
        assert!(!region.contains([281.0, 120.0]));
    }
}
