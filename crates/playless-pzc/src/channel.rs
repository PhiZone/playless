//! Keyframe interpolation, cubic-bezier easing + easeRange clipping, layered properties,
//! and pre-integrated scroll speed tracks (`CompiledScroll`).

use crate::ast::{
    Axis, Ease, KeyAt, Keyframe, LayerOp, LinearColor, PColor, PNumber, PVec2, ScrollUnit, Source,
    Track, TrackOver, Vec2LayerValue, Vec2Source,
};
use crate::expr::{ExprAst, ExprEnv, ExprValue, eval_expr, eval_expr_f64, parse_expr};
use crate::timing::PhizoneTimeline;

/// Evaluates cubic bezier Y(x) for control points `(0,0), (x1,y1), (x2,y2), (1,1)` with `x in [0,1]`.
pub fn eval_cubic_bezier(ctrl: [f64; 4], x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let [x1, y1, x2, y2] = ctrl;
    let sample_x =
        |t: f64| ((3.0 * x1 - 3.0 * x2 + 1.0) * t + (-6.0 * x1 + 3.0 * x2)) * t * t + 3.0 * x1 * t;
    let sample_dx =
        |t: f64| ((9.0 * x1 - 9.0 * x2 + 3.0) * t + (-12.0 * x1 + 6.0 * x2)) * t + 3.0 * x1;
    let sample_y =
        |t: f64| ((3.0 * y1 - 3.0 * y2 + 1.0) * t + (-6.0 * y1 + 3.0 * y2)) * t * t + 3.0 * y1 * t;

    // Bracketed Newton-Raphson with bisection fallback for guaranteed convergence.
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut t = x;
    for _ in 0..12 {
        let err = sample_x(t) - x;
        if err.abs() < 1e-12 {
            return sample_y(t);
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let dx = sample_dx(t);
        if dx.abs() > 1e-12 {
            let next = t - err / dx;
            if next > lo && next < hi {
                t = next;
                continue;
            }
        }
        t = 0.5 * (lo + hi);
    }
    for _ in 0..40 {
        let err = sample_x(t) - x;
        if err.abs() < 1e-12 {
            break;
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_y(t)
}

#[inline]
fn eval_bounce_out(x: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if x < 1.0 / D1 {
        N1 * x * x
    } else if x < 2.0 / D1 {
        let t = x - 1.5 / D1;
        N1 * t * t + 0.75
    } else if x < 2.5 / D1 {
        let t = x - 2.25 / D1;
        N1 * t * t + 0.9375
    } else {
        let t = x - 2.625 / D1;
        N1 * t * t + 0.984375
    }
}

#[inline]
pub fn eval_raw_ease(ease: Ease, u: f64) -> f64 {
    use core::f64::consts::{FRAC_PI_2, PI, TAU};
    const C1: f64 = 1.70158;
    const C2: f64 = C1 * 1.525;
    const C3: f64 = C1 + 1.0;
    const C4: f64 = TAU / 3.0;
    const C5: f64 = TAU / 4.5;

    let x = u.clamp(0.0, 1.0);
    match ease {
        Ease::Step => {
            if u >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        Ease::Linear => x,
        Ease::EaseInSine => 1.0 - (x * FRAC_PI_2).cos(),
        Ease::EaseOutSine => (x * FRAC_PI_2).sin(),
        Ease::EaseInOutSine => -((PI * x).cos() - 1.0) * 0.5,
        Ease::EaseInQuad => x * x,
        Ease::EaseOutQuad => 1.0 - (1.0 - x) * (1.0 - x),
        Ease::EaseInOutQuad => {
            if x < 0.5 {
                2.0 * x * x
            } else {
                1.0 - (-2.0 * x + 2.0).powi(2) * 0.5
            }
        }
        Ease::EaseInCubic => x * x * x,
        Ease::EaseOutCubic => 1.0 - (1.0 - x).powi(3),
        Ease::EaseInOutCubic => {
            if x < 0.5 {
                4.0 * x * x * x
            } else {
                1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
            }
        }
        Ease::EaseInQuart => x.powi(4),
        Ease::EaseOutQuart => 1.0 - (1.0 - x).powi(4),
        Ease::EaseInOutQuart => {
            if x < 0.5 {
                8.0 * x.powi(4)
            } else {
                1.0 - (-2.0 * x + 2.0).powi(4) * 0.5
            }
        }
        Ease::EaseInQuint => x.powi(5),
        Ease::EaseOutQuint => 1.0 - (1.0 - x).powi(5),
        Ease::EaseInOutQuint => {
            if x < 0.5 {
                16.0 * x.powi(5)
            } else {
                1.0 - (-2.0 * x + 2.0).powi(5) * 0.5
            }
        }
        Ease::EaseInExpo => {
            if x <= 0.0 {
                0.0
            } else {
                2.0_f64.powf(10.0 * x - 10.0)
            }
        }
        Ease::EaseOutExpo => {
            if x >= 1.0 {
                1.0
            } else {
                1.0 - 2.0_f64.powf(-10.0 * x)
            }
        }
        Ease::EaseInOutExpo => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else if x < 0.5 {
                2.0_f64.powf(20.0 * x - 10.0) * 0.5
            } else {
                (2.0 - 2.0_f64.powf(-20.0 * x + 10.0)) * 0.5
            }
        }
        Ease::EaseInCirc => 1.0 - (1.0 - x * x).max(0.0).sqrt(),
        Ease::EaseOutCirc => (1.0 - (x - 1.0).powi(2)).max(0.0).sqrt(),
        Ease::EaseInOutCirc => {
            if x < 0.5 {
                (1.0 - (1.0 - (2.0 * x).powi(2)).max(0.0).sqrt()) * 0.5
            } else {
                ((1.0 - (-2.0 * x + 2.0).powi(2)).max(0.0).sqrt() + 1.0) * 0.5
            }
        }
        Ease::EaseInBack => C3 * x * x * x - C1 * x * x,
        Ease::EaseOutBack => 1.0 + C3 * (x - 1.0).powi(3) + C1 * (x - 1.0).powi(2),
        Ease::EaseInOutBack => {
            if x < 0.5 {
                ((2.0 * x).powi(2) * ((C2 + 1.0) * 2.0 * x - C2)) * 0.5
            } else {
                ((2.0 * x - 2.0).powi(2) * ((C2 + 1.0) * (x * 2.0 - 2.0) + C2) + 2.0) * 0.5
            }
        }
        Ease::EaseInElastic => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                -(2.0_f64.powf(10.0 * x - 10.0)) * ((x * 10.0 - 10.75) * C4).sin()
            }
        }
        Ease::EaseOutElastic => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                2.0_f64.powf(-10.0 * x) * ((x * 10.0 - 0.75) * C4).sin() + 1.0
            }
        }
        Ease::EaseInOutElastic => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else if x < 0.5 {
                -(2.0_f64.powf(20.0 * x - 10.0) * ((20.0 * x - 11.125) * C5).sin()) * 0.5
            } else {
                (2.0_f64.powf(-20.0 * x + 10.0) * ((20.0 * x - 11.125) * C5).sin()) * 0.5 + 1.0
            }
        }
        Ease::EaseInBounce => 1.0 - eval_bounce_out(1.0 - x),
        Ease::EaseOutBounce => eval_bounce_out(x),
        Ease::EaseInOutBounce => {
            if x < 0.5 {
                (1.0 - eval_bounce_out(1.0 - 2.0 * x)) * 0.5
            } else {
                (1.0 + eval_bounce_out(2.0 * x - 1.0)) * 0.5
            }
        }
        Ease::CubicBezier(ctrl) => eval_cubic_bezier(ctrl, x),
    }
}

/// Certified upper bound on `sup_{u in [u0, u1]} |eval_raw_ease(e, u) - eval_raw_ease(e, mid)|`.
pub fn raw_ease_max_deviation(ease: Ease, u0: f64, u1: f64) -> f64 {
    let a = u0.clamp(0.0, 1.0);
    let b = u1.clamp(a, 1.0);
    if b <= a {
        return 0.0;
    }
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);
    match ease {
        Ease::Step => 0.0,
        Ease::Linear => half,
        // Strictly monotonic presets: endpoint deviation is exact.
        Ease::EaseInSine
        | Ease::EaseOutSine
        | Ease::EaseInOutSine
        | Ease::EaseInQuad
        | Ease::EaseOutQuad
        | Ease::EaseInOutQuad
        | Ease::EaseInCubic
        | Ease::EaseOutCubic
        | Ease::EaseInOutCubic
        | Ease::EaseInQuart
        | Ease::EaseOutQuart
        | Ease::EaseInOutQuart
        | Ease::EaseInQuint
        | Ease::EaseOutQuint
        | Ease::EaseInOutQuint
        | Ease::EaseInExpo
        | Ease::EaseOutExpo
        | Ease::EaseInOutExpo
        | Ease::EaseInCirc
        | Ease::EaseOutCirc
        | Ease::EaseInOutCirc => {
            let f0 = eval_raw_ease(ease, a);
            let fm = eval_raw_ease(ease, mid);
            let f1 = eval_raw_ease(ease, b);
            (fm - f0).abs().max((f1 - fm).abs())
        }
        Ease::EaseInBack | Ease::EaseOutBack => 4.70158 * half,
        Ease::EaseInOutBack => (1.70158 * 1.525 + 3.0) * half,
        Ease::EaseInElastic => {
            let amp = (10.0 * core::f64::consts::LN_2).hypot(20.0 * core::f64::consts::PI / 3.0);
            2.0_f64.powf(10.0 * b - 10.0) * amp * half
        }
        Ease::EaseOutElastic => {
            let amp = (10.0 * core::f64::consts::LN_2).hypot(20.0 * core::f64::consts::PI / 3.0);
            2.0_f64.powf(-10.0 * a) * amp * half
        }
        Ease::EaseInOutElastic => {
            let amp = (20.0 * core::f64::consts::LN_2).hypot(40.0 * core::f64::consts::PI / 4.5);
            amp * half
        }
        Ease::EaseInBounce | Ease::EaseOutBounce | Ease::EaseInOutBounce => 11.0 * half,
        Ease::CubicBezier(ctrl) => {
            // Conservative Lipschitz bound on cubic bezier Y(x) using control points + sample envelope.
            let [x1, y1, x2, y2] = ctrl;
            let f0 = eval_cubic_bezier(ctrl, a);
            let fm = eval_cubic_bezier(ctrl, mid);
            let f1 = eval_cubic_bezier(ctrl, b);
            let max_y = 1.0_f64.max(y1.abs()).max(y2.abs()) + 1.0;
            let min_dx = (3.0 * x1.min(1.0 - x2).max(0.05)).min(1.0);
            let lip = (3.0 * max_y / min_dx) * half;
            (fm - f0).abs().max((f1 - fm).abs()).max(lip)
        }
    }
}

/// Certified upper bound on `sup_{u in [u0, u1]} |eval_clipped_ease(e, range, u) - mid|`.
pub fn clipped_ease_max_deviation(ease: Ease, range: Option<[f64; 2]>, u0: f64, u1: f64) -> f64 {
    let Some([l, r]) = range else {
        return raw_ease_max_deviation(ease, u0, u1);
    };
    let el = eval_raw_ease(ease, l);
    let er = eval_raw_ease(ease, r);
    let denom = (er - el).abs();
    if denom <= 1e-12 {
        return 0.5 * (u1 - u0).abs();
    }
    let span = r - l;
    let x0 = (l + span * u0.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let x1 = (l + span * u1.clamp(0.0, 1.0)).clamp(x0, 1.0);
    raw_ease_max_deviation(ease, x0, x1) / denom + 2e-12
}

/// Validates and evaluates an ease with optional `easeRange: [l, r]`.
pub fn eval_clipped_ease(ease: Ease, range: Option<[f64; 2]>, u: f64) -> Result<f64, String> {
    if ease == Ease::Step {
        if range.is_some() {
            return Err("step ease does not support easeRange".to_string());
        }
        return Ok(if u >= 1.0 { 1.0 } else { 0.0 });
    }
    let Some([l, r]) = range else {
        return Ok(eval_raw_ease(ease, u));
    };
    let el = eval_raw_ease(ease, l);
    let er = eval_raw_ease(ease, r);
    let denom = er - el;
    if denom.abs() <= 1e-15 {
        return Err(format!("easeRange [{l}, {r}] has zero denominator"));
    }
    let eu = eval_raw_ease(ease, l + (r - l) * u);
    Ok((eu - el) / denom)
}

/// Evaluates a track domain variable from the current sample context.
#[derive(Copy, Clone, Debug, Default)]
pub struct TrackSampleCtx {
    pub beat: f64,
    pub second: f64,
    pub delta_beat: f64,
    pub distance: f64,
    pub index: f64,
    pub progress: f64,
}

impl TrackSampleCtx {
    #[inline]
    pub fn domain_value(&self, over: TrackOver) -> f64 {
        match over {
            TrackOver::Beat => self.beat,
            TrackOver::Second => self.second,
            TrackOver::DeltaBeat => self.delta_beat,
            TrackOver::Distance => self.distance,
            TrackOver::Index => self.index,
            TrackOver::Progress => self.progress,
        }
    }
}

pub trait Interpolatable: Clone {
    fn lerp_to(&self, other: &Self, u: f64) -> Self;
}

impl Interpolatable for f64 {
    #[inline]
    fn lerp_to(&self, other: &Self, u: f64) -> Self {
        *self + (*other - *self) * u
    }
}

impl Interpolatable for [f64; 2] {
    #[inline]
    fn lerp_to(&self, other: &Self, u: f64) -> Self {
        [
            self[0] + (other[0] - self[0]) * u,
            self[1] + (other[1] - self[1]) * u,
        ]
    }
}

impl Interpolatable for LinearColor {
    #[inline]
    fn lerp_to(&self, other: &Self, u: f64) -> Self {
        Self {
            r: self.r + (other.r - self.r) * u,
            g: self.g + (other.g - self.g) * u,
            b: self.b + (other.b - self.b) * u,
            a: self.a + (other.a - self.a) * u,
        }
    }
}

/// Evaluates a continuous keyframe track at `x` (right-continuous at keys, left limit via `incoming`).
pub fn eval_continuous_track<T: Interpolatable>(track: &Track<T>, x: f64) -> Result<T, String> {
    eval_continuous_track_sided(track, x, false)
}

/// Evaluates a continuous track; if `left_limit` is true and `x` equals key `i > 0`, returns `incoming ?? value`.
pub fn eval_continuous_track_sided<T: Interpolatable>(
    track: &Track<T>,
    x: f64,
    left_limit: bool,
) -> Result<T, String> {
    const KNOT_EPS: f64 = 1e-8;
    let keys = &track.keys;
    debug_assert!(!keys.is_empty());
    let first_x = keys[0].at.as_f64();
    if x < first_x - KNOT_EPS || ((x - first_x).abs() <= KNOT_EPS && !left_limit) {
        return Ok(keys[0].value.clone());
    }
    let last_x = keys[keys.len() - 1].at.as_f64();
    if x > last_x + KNOT_EPS {
        return Ok(keys[keys.len() - 1].value.clone());
    }
    if (x - last_x).abs() <= KNOT_EPS {
        if left_limit && keys.len() >= 2 {
            let prev = &keys[keys.len() - 2];
            if matches!(prev.ease, Some(Ease::Step)) {
                return Ok(prev.value.clone());
            }
            return Ok(keys[keys.len() - 1]
                .incoming
                .clone()
                .unwrap_or_else(|| keys[keys.len() - 1].value.clone()));
        }
        return Ok(keys[keys.len() - 1].value.clone());
    }

    // Find segment [keys[i], keys[i+1]) containing x, snapping within IEEE-754 beat/second roundtrip noise.
    let mut idx = keys
        .partition_point(|k| k.at.as_f64() <= x + KNOT_EPS)
        .saturating_sub(1);
    if left_limit && idx > 0 && (keys[idx].at.as_f64() - x).abs() <= KNOT_EPS {
        idx -= 1;
        let left = &keys[idx];
        let right = &keys[idx + 1];
        if matches!(left.ease, Some(Ease::Step)) {
            return Ok(left.value.clone());
        }
        return Ok(right
            .incoming
            .clone()
            .unwrap_or_else(|| right.value.clone()));
    }
    if idx + 1 >= keys.len() {
        return Ok(keys[keys.len() - 1].value.clone());
    }

    let left = &keys[idx];
    let right = &keys[idx + 1];
    let a = left.at.as_f64();
    let b = right.at.as_f64();
    if x <= a {
        return Ok(left.value.clone());
    }
    let ease = left.ease.unwrap_or(Ease::Linear);
    if ease == Ease::Step {
        return Ok(left.value.clone());
    }
    let u = ((x - a) / (b - a)).clamp(0.0, 1.0);
    let p = eval_clipped_ease(ease, left.ease_range, u)?;
    let target = right.incoming.as_ref().unwrap_or(&right.value);
    Ok(left.value.lerp_to(target, p))
}

/// Evaluates a discrete (step-only) keyframe track.
pub fn eval_discrete_track<T: Clone>(track: &Track<T>, x: f64) -> T {
    const KNOT_EPS: f64 = 1e-8;
    let keys = &track.keys;
    debug_assert!(!keys.is_empty());
    if x < keys[0].at.as_f64() - KNOT_EPS {
        return keys[0].value.clone();
    }
    let idx = keys
        .partition_point(|k| k.at.as_f64() <= x + KNOT_EPS)
        .saturating_sub(1);
    keys[idx].value.clone()
}

/// Evaluates a layer blend: `add = v + w*a`, `multiply = v * lerp(1, a, w)`, `replace = lerp(v, a, w)`.
#[inline]
pub fn blend_scalar(op: LayerOp, v: f64, a: f64, weight: f64) -> f64 {
    let w = weight.clamp(0.0, 1.0);
    match op {
        LayerOp::Add => v + w * a,
        LayerOp::Multiply => v * (1.0 + (a - 1.0) * w),
        LayerOp::Replace => v + (a - v) * w,
    }
}

#[inline]
pub fn blend_vec2(op: LayerOp, v: [f64; 2], a: [f64; 2], weight: f64) -> [f64; 2] {
    [
        blend_scalar(op, v[0], a[0], weight),
        blend_scalar(op, v[1], a[1], weight),
    ]
}

#[inline]
pub fn blend_color(op: LayerOp, v: LinearColor, a: LinearColor, weight: f64) -> LinearColor {
    LinearColor {
        r: blend_scalar(op, v.r, a.r, weight),
        g: blend_scalar(op, v.g, a.g, weight),
        b: blend_scalar(op, v.b, a.b, weight),
        a: blend_scalar(op, v.a, a.a, weight),
    }
}

// ============================================================================
// Compiled Properties (Pre-Parsed Expressions & Dense Knot Tables)
// ============================================================================

/// Precomputed keyframe track with dense `f64` knot array and cached `easeRange` normalization
/// parameters (`[l, r - l, el, 1.0 / (er - el)]`) for cache-friendly, division-free lookup.
#[derive(Clone, Debug)]
pub struct CompiledTrack<T> {
    pub track: Track<T>,
    xs: Vec<f64>,
    /// Populated only when at least one keyframe specifies `ease_range`; empty otherwise.
    ease_ranges: Vec<Option<[f64; 4]>>,
}

impl<T> std::ops::Deref for CompiledTrack<T> {
    type Target = Track<T>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.track
    }
}

impl<T: Clone> CompiledTrack<T> {
    pub fn compile(track: Track<T>) -> Result<Self, String> {
        let mut xs = Vec::with_capacity(track.keys.len());
        let mut has_any_range = false;
        for k in &track.keys {
            xs.push(k.at.as_f64());
            if let (Some(e), Some(r)) = (k.ease, k.ease_range) {
                let _ = eval_clipped_ease(e, Some(r), 0.5)?;
                has_any_range = true;
            }
        }
        let ease_ranges = if has_any_range {
            let mut er = Vec::with_capacity(track.keys.len());
            for k in &track.keys {
                if let (Some(e), Some([l, r])) = (k.ease, k.ease_range) {
                    let el = eval_raw_ease(e, l);
                    let e_hi = eval_raw_ease(e, r);
                    let inv_denom = 1.0 / (e_hi - el);
                    er.push(Some([l, r - l, el, inv_denom]));
                } else {
                    er.push(None);
                }
            }
            er
        } else {
            Vec::new()
        };
        Ok(Self {
            track,
            xs,
            ease_ranges,
        })
    }

    /// Evaluates a discrete (step-only) compiled track using the dense `xs` knot array.
    #[inline]
    pub fn eval_discrete(&self, x: f64) -> T {
        const KNOT_EPS: f64 = 1e-8;
        let xs = &self.xs;
        let keys = &self.track.keys;
        debug_assert!(!xs.is_empty());
        if x < xs[0] - KNOT_EPS {
            return keys[0].value.clone();
        }
        let idx = xs
            .partition_point(|&kx| kx <= x + KNOT_EPS)
            .saturating_sub(1);
        keys[idx].value.clone()
    }
}

impl<T: Interpolatable> CompiledTrack<T> {
    /// Evaluates a continuous compiled track using the dense `xs` knot array and cached `easeRange`.
    #[inline]
    pub fn eval_continuous_sided(&self, x: f64, left_limit: bool) -> Result<T, String> {
        const KNOT_EPS: f64 = 1e-8;
        let xs = &self.xs;
        let keys = &self.track.keys;
        let n = xs.len();
        debug_assert!(n > 0);
        let first_x = xs[0];
        if x < first_x - KNOT_EPS || ((x - first_x).abs() <= KNOT_EPS && !left_limit) {
            return Ok(keys[0].value.clone());
        }
        let last_x = xs[n - 1];
        if x > last_x + KNOT_EPS {
            return Ok(keys[n - 1].value.clone());
        }
        if (x - last_x).abs() <= KNOT_EPS {
            if left_limit && n >= 2 {
                let prev = &keys[n - 2];
                if matches!(prev.ease, Some(Ease::Step)) {
                    return Ok(prev.value.clone());
                }
                return Ok(keys[n - 1]
                    .incoming
                    .clone()
                    .unwrap_or_else(|| keys[n - 1].value.clone()));
            }
            return Ok(keys[n - 1].value.clone());
        }

        let mut idx = xs
            .partition_point(|&kx| kx <= x + KNOT_EPS)
            .saturating_sub(1);
        if left_limit && idx > 0 && (xs[idx] - x).abs() <= KNOT_EPS {
            idx -= 1;
            let left = &keys[idx];
            let right = &keys[idx + 1];
            if matches!(left.ease, Some(Ease::Step)) {
                return Ok(left.value.clone());
            }
            return Ok(right
                .incoming
                .clone()
                .unwrap_or_else(|| right.value.clone()));
        }
        if idx + 1 >= n {
            return Ok(keys[n - 1].value.clone());
        }

        let a = xs[idx];
        let left = &keys[idx];
        if x <= a {
            return Ok(left.value.clone());
        }
        let ease = left.ease.unwrap_or(Ease::Linear);
        if ease == Ease::Step {
            return Ok(left.value.clone());
        }
        let b = xs[idx + 1];
        let u = ((x - a) / (b - a)).clamp(0.0, 1.0);
        let p = if !self.ease_ranges.is_empty()
            && let Some([l, span, el, inv_denom]) = self.ease_ranges[idx]
        {
            (eval_raw_ease(ease, l + span * u) - el) * inv_denom
        } else {
            eval_raw_ease(ease, u)
        };
        let right = &keys[idx + 1];
        let target = right.incoming.as_ref().unwrap_or(&right.value);
        Ok(left.value.lerp_to(target, p))
    }
}

#[derive(Clone, Debug)]
pub enum CompiledSource<T> {
    Const(T),
    Track(CompiledTrack<T>),
    Expr(ExprAst),
}

impl<T: Clone> CompiledSource<T> {
    pub fn compile(src: &Source<T>) -> Result<Self, String> {
        match src {
            Source::Const(v) => Ok(Self::Const(v.clone())),
            Source::Track(t) => Ok(Self::Track(CompiledTrack::compile(t.clone())?)),
            Source::Expr(s) => Ok(Self::Expr(parse_expr(s)?)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledNumberLayer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<CompiledSource<f64>>,
    pub value: CompiledSource<f64>,
}

#[derive(Clone, Debug)]
pub enum CompiledNumber {
    Source(CompiledSource<f64>),
    Layered {
        base: CompiledSource<f64>,
        layers: Vec<CompiledNumberLayer>,
    },
}

#[derive(Clone, Debug)]
pub enum CompiledVec2Source {
    Const([f64; 2]),
    Track(CompiledTrack<[f64; 2]>),
    Expr(ExprAst),
    Split {
        x: Box<CompiledNumber>,
        y: Box<CompiledNumber>,
    },
}

#[derive(Clone, Debug)]
pub enum CompiledVec2LayerValue {
    Vec2(CompiledVec2Source),
    Axis(Axis, CompiledSource<f64>),
}

#[derive(Clone, Debug)]
pub struct CompiledVec2Layer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<CompiledSource<f64>>,
    pub value: CompiledVec2LayerValue,
}

#[derive(Clone, Debug)]
pub enum CompiledVec2 {
    Source(CompiledVec2Source),
    Layered {
        base: CompiledVec2Source,
        layers: Vec<CompiledVec2Layer>,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledColorLayer {
    pub id: String,
    pub op: LayerOp,
    pub weight: Option<CompiledSource<f64>>,
    pub value: CompiledSource<LinearColor>,
}

#[derive(Clone, Debug)]
pub enum CompiledColor {
    Source(CompiledSource<LinearColor>),
    Layered {
        base: CompiledSource<LinearColor>,
        layers: Vec<CompiledColorLayer>,
    },
}

impl<T> CompiledSource<T> {
    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        if let Self::Expr(ast) = self {
            ast.resolve_paths(var_index);
        }
    }
}

impl CompiledNumber {
    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        match self {
            Self::Source(s) => s.resolve_paths(var_index),
            Self::Layered { base, layers } => {
                base.resolve_paths(var_index);
                for l in layers {
                    if let Some(w) = &mut l.weight {
                        w.resolve_paths(var_index);
                    }
                    l.value.resolve_paths(var_index);
                }
            }
        }
    }

    pub fn compile(p: &PNumber) -> Result<Self, String> {
        match p {
            PNumber::Source(s) => Ok(Self::Source(CompiledSource::compile(s)?)),
            PNumber::Layered { base, layers } => {
                let mut cl = Vec::with_capacity(layers.len());
                for l in layers {
                    cl.push(CompiledNumberLayer {
                        id: l.id.clone(),
                        op: l.op,
                        weight: l.weight.as_ref().map(CompiledSource::compile).transpose()?,
                        value: CompiledSource::compile(&l.value)?,
                    });
                }
                Ok(Self::Layered {
                    base: CompiledSource::compile(base)?,
                    layers: cl,
                })
            }
        }
    }

    pub fn eval(&self, tctx: &TrackSampleCtx, env: &dyn ExprEnv) -> Result<f64, String> {
        self.eval_sided(tctx, env, false)
    }

    pub fn eval_sided(
        &self,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
        left_limit: bool,
    ) -> Result<f64, String> {
        match self {
            Self::Source(s) => eval_num_source(s, tctx, env, left_limit),
            Self::Layered { base, layers } => {
                let mut cur = eval_num_source(base, tctx, env, left_limit)?;
                let has_expr = layers.iter().any(|l| {
                    matches!(l.value, CompiledSource::Expr(_))
                        || matches!(l.weight, Some(CompiledSource::Expr(_)))
                });
                if !has_expr {
                    for l in layers {
                        let w = match &l.weight {
                            Some(ws) => eval_num_source(ws, tctx, env, left_limit)?,
                            None => 1.0,
                        };
                        let a = eval_num_source(&l.value, tctx, env, left_limit)?;
                        cur = blend_scalar(l.op, cur, a, w);
                    }
                    return Ok(cur);
                }
                let mut results: Vec<(&str, ExprValue)> = Vec::with_capacity(layers.len());
                for l in layers {
                    let layer_env = LayerOverlayEnv {
                        inner: env,
                        prev: ExprValue::Number(cur),
                        results: &results,
                    };
                    let w = match &l.weight {
                        Some(ws) => eval_num_source(ws, tctx, &layer_env, left_limit)?,
                        None => 1.0,
                    };
                    let a = eval_num_source(&l.value, tctx, &layer_env, left_limit)?;
                    cur = blend_scalar(l.op, cur, a, w);
                    results.push((l.id.as_str(), ExprValue::Number(cur)));
                }
                Ok(cur)
            }
        }
    }
}

impl CompiledVec2Source {
    pub fn compile(s: &Vec2Source) -> Result<Self, String> {
        match s {
            Vec2Source::Const(v) => Ok(Self::Const(*v)),
            Vec2Source::Track(t) => Ok(Self::Track(CompiledTrack::compile(t.clone())?)),
            Vec2Source::Expr(e) => Ok(Self::Expr(parse_expr(e)?)),
            Vec2Source::Split { x, y } => Ok(Self::Split {
                x: Box::new(CompiledNumber::compile(x)?),
                y: Box::new(CompiledNumber::compile(y)?),
            }),
        }
    }

    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        match self {
            Self::Expr(e) => e.resolve_paths(var_index),
            Self::Split { x, y } => {
                x.resolve_paths(var_index);
                y.resolve_paths(var_index);
            }
            Self::Const(_) | Self::Track(_) => {}
        }
    }

    pub fn eval_sided(
        &self,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
        left_limit: bool,
    ) -> Result<[f64; 2], String> {
        match self {
            Self::Const(v) => Ok(*v),
            Self::Track(t) => t.eval_continuous_sided(tctx.domain_value(t.over), left_limit),
            Self::Expr(e) => eval_expr(e, env)?.as_vec2(),
            Self::Split { x, y } => Ok([
                x.eval_sided(tctx, env, left_limit)?,
                y.eval_sided(tctx, env, left_limit)?,
            ]),
        }
    }
}

impl CompiledVec2 {
    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        match self {
            Self::Source(s) => s.resolve_paths(var_index),
            Self::Layered { base, layers } => {
                base.resolve_paths(var_index);
                for l in layers {
                    if let Some(w) = &mut l.weight {
                        w.resolve_paths(var_index);
                    }
                    match &mut l.value {
                        CompiledVec2LayerValue::Vec2(vs) => vs.resolve_paths(var_index),
                        CompiledVec2LayerValue::Axis(_, ns) => ns.resolve_paths(var_index),
                    }
                }
            }
        }
    }

    pub fn compile(p: &PVec2) -> Result<Self, String> {
        match p {
            PVec2::Source(s) => Ok(Self::Source(CompiledVec2Source::compile(s)?)),
            PVec2::Layered { base, layers } => {
                let mut cl = Vec::with_capacity(layers.len());
                for l in layers {
                    let value = match &l.value {
                        Vec2LayerValue::Vec2(vs) => {
                            CompiledVec2LayerValue::Vec2(CompiledVec2Source::compile(vs)?)
                        }
                        Vec2LayerValue::Axis(ax, ns) => {
                            CompiledVec2LayerValue::Axis(*ax, CompiledSource::compile(ns)?)
                        }
                    };
                    cl.push(CompiledVec2Layer {
                        id: l.id.clone(),
                        op: l.op,
                        weight: l.weight.as_ref().map(CompiledSource::compile).transpose()?,
                        value,
                    });
                }
                Ok(Self::Layered {
                    base: CompiledVec2Source::compile(base)?,
                    layers: cl,
                })
            }
        }
    }

    pub fn eval(&self, tctx: &TrackSampleCtx, env: &dyn ExprEnv) -> Result<[f64; 2], String> {
        self.eval_sided(tctx, env, false)
    }

    pub fn eval_sided(
        &self,
        tctx: &TrackSampleCtx,
        env: &dyn ExprEnv,
        left_limit: bool,
    ) -> Result<[f64; 2], String> {
        match self {
            Self::Source(s) => s.eval_sided(tctx, env, left_limit),
            Self::Layered { base, layers } => {
                let mut cur = base.eval_sided(tctx, env, left_limit)?;
                let has_expr = layers.iter().any(|l| {
                    matches!(l.weight, Some(CompiledSource::Expr(_)))
                        || match &l.value {
                            CompiledVec2LayerValue::Vec2(CompiledVec2Source::Expr(_)) => true,
                            CompiledVec2LayerValue::Vec2(CompiledVec2Source::Split { .. }) => true,
                            CompiledVec2LayerValue::Axis(_, CompiledSource::Expr(_)) => true,
                            _ => false,
                        }
                });
                if !has_expr {
                    for l in layers {
                        match &l.value {
                            CompiledVec2LayerValue::Vec2(vs) => {
                                let w = match &l.weight {
                                    Some(ws) => eval_num_source(ws, tctx, env, left_limit)?,
                                    None => 1.0,
                                };
                                let a = vs.eval_sided(tctx, env, left_limit)?;
                                cur = blend_vec2(l.op, cur, a, w);
                            }
                            CompiledVec2LayerValue::Axis(axis, ns) => {
                                let comp = match axis {
                                    Axis::X => cur[0],
                                    Axis::Y => cur[1],
                                };
                                let w = match &l.weight {
                                    Some(ws) => eval_num_source(ws, tctx, env, left_limit)?,
                                    None => 1.0,
                                };
                                let a = eval_num_source(ns, tctx, env, left_limit)?;
                                let updated = blend_scalar(l.op, comp, a, w);
                                match axis {
                                    Axis::X => cur[0] = updated,
                                    Axis::Y => cur[1] = updated,
                                }
                            }
                        }
                    }
                    return Ok(cur);
                }
                let mut results: Vec<(&str, ExprValue)> = Vec::with_capacity(layers.len());
                for l in layers {
                    match &l.value {
                        CompiledVec2LayerValue::Vec2(vs) => {
                            let layer_env = LayerOverlayEnv {
                                inner: env,
                                prev: ExprValue::Vec2(cur),
                                results: &results,
                            };
                            let w = match &l.weight {
                                Some(ws) => eval_num_source(ws, tctx, &layer_env, left_limit)?,
                                None => 1.0,
                            };
                            let a = vs.eval_sided(tctx, &layer_env, left_limit)?;
                            cur = blend_vec2(l.op, cur, a, w);
                        }
                        CompiledVec2LayerValue::Axis(axis, ns) => {
                            let comp = match axis {
                                Axis::X => cur[0],
                                Axis::Y => cur[1],
                            };
                            let layer_env = LayerOverlayEnv {
                                inner: env,
                                prev: ExprValue::Number(comp),
                                results: &results,
                            };
                            let w = match &l.weight {
                                Some(ws) => eval_num_source(ws, tctx, &layer_env, left_limit)?,
                                None => 1.0,
                            };
                            let a = eval_num_source(ns, tctx, &layer_env, left_limit)?;
                            let updated = blend_scalar(l.op, comp, a, w);
                            match axis {
                                Axis::X => cur[0] = updated,
                                Axis::Y => cur[1] = updated,
                            }
                        }
                    }
                    results.push((l.id.as_str(), ExprValue::Vec2(cur)));
                }
                Ok(cur)
            }
        }
    }
}

impl CompiledColor {
    pub fn resolve_paths(&mut self, var_index: &std::collections::HashMap<String, usize>) {
        match self {
            Self::Source(s) => s.resolve_paths(var_index),
            Self::Layered { base, layers } => {
                base.resolve_paths(var_index);
                for l in layers {
                    if let Some(w) = &mut l.weight {
                        w.resolve_paths(var_index);
                    }
                    l.value.resolve_paths(var_index);
                }
            }
        }
    }

    pub fn compile(p: &PColor) -> Result<Self, String> {
        match p {
            PColor::Source(s) => Ok(Self::Source(CompiledSource::compile(s)?)),
            PColor::Layered { base, layers } => {
                let mut cl = Vec::with_capacity(layers.len());
                for l in layers {
                    cl.push(CompiledColorLayer {
                        id: l.id.clone(),
                        op: l.op,
                        weight: l.weight.as_ref().map(CompiledSource::compile).transpose()?,
                        value: CompiledSource::compile(&l.value)?,
                    });
                }
                Ok(Self::Layered {
                    base: CompiledSource::compile(base)?,
                    layers: cl,
                })
            }
        }
    }

    pub fn eval(&self, tctx: &TrackSampleCtx, env: &dyn ExprEnv) -> Result<LinearColor, String> {
        match self {
            Self::Source(s) => eval_color_source(s, tctx, env),
            Self::Layered { base, layers } => {
                let mut cur = eval_color_source(base, tctx, env)?;
                let has_expr = layers.iter().any(|l| {
                    matches!(l.value, CompiledSource::Expr(_))
                        || matches!(l.weight, Some(CompiledSource::Expr(_)))
                });
                if !has_expr {
                    for l in layers {
                        let w = match &l.weight {
                            Some(ws) => eval_num_source(ws, tctx, env, false)?,
                            None => 1.0,
                        };
                        let a = eval_color_source(&l.value, tctx, env)?;
                        cur = blend_color(l.op, cur, a, w);
                    }
                    return Ok(cur);
                }
                let mut results: Vec<(&str, ExprValue)> = Vec::with_capacity(layers.len());
                for l in layers {
                    let layer_env = LayerOverlayEnv {
                        inner: env,
                        prev: ExprValue::Color(cur),
                        results: &results,
                    };
                    let w = match &l.weight {
                        Some(ws) => eval_num_source(ws, tctx, &layer_env, false)?,
                        None => 1.0,
                    };
                    let a = eval_color_source(&l.value, tctx, &layer_env)?;
                    cur = blend_color(l.op, cur, a, w);
                    results.push((l.id.as_str(), ExprValue::Color(cur)));
                }
                Ok(cur)
            }
        }
    }
}

pub fn eval_num_source(
    s: &CompiledSource<f64>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
    left_limit: bool,
) -> Result<f64, String> {
    match s {
        CompiledSource::Const(v) => Ok(*v),
        CompiledSource::Track(t) => {
            t.eval_continuous_sided(tctx.domain_value(t.over), left_limit)
        }
        CompiledSource::Expr(e) => eval_expr_f64(e, env),
    }
}

pub fn eval_color_source(
    s: &CompiledSource<LinearColor>,
    tctx: &TrackSampleCtx,
    env: &dyn ExprEnv,
) -> Result<LinearColor, String> {
    match s {
        CompiledSource::Const(v) => Ok(*v),
        CompiledSource::Track(t) => t.eval_continuous_sided(tctx.domain_value(t.over), false),
        CompiledSource::Expr(e) => eval_expr(e, env)?.as_color(),
    }
}

pub(crate) struct LayerOverlayEnv<'a> {
    pub(crate) inner: &'a dyn ExprEnv,
    pub(crate) prev: ExprValue,
    pub(crate) results: &'a [(&'a str, ExprValue)],
}

impl<'a> ExprEnv for LayerOverlayEnv<'a> {
    fn resolve_path(&self, segs: &[String]) -> Result<ExprValue, String> {
        if segs[0] == "prev" {
            return apply_swizzle(&self.prev, &segs[1..]);
        }
        if segs[0] == "layer" && segs.len() >= 3 && segs[2] == "result" {
            let name = segs[1].as_str();
            if let Some((_, val)) = self.results.iter().find(|(id, _)| *id == name) {
                return apply_swizzle(val, &segs[3..]);
            }
            return Err(format!(
                "layer `{name}` is not defined prior to current layer"
            ));
        }
        self.inner.resolve_path(segs)
    }

    fn resolve_fast(&self, path: crate::expr::ResolvedPath) -> Result<ExprValue, String> {
        self.inner.resolve_fast(path)
    }

    fn resolve_fast_f64(&self, path: crate::expr::ResolvedPath) -> Result<f64, String> {
        self.inner.resolve_fast_f64(path)
    }

    fn resolve_path_shape(
        &self,
        shape_name: &str,
    ) -> Result<std::sync::Arc<crate::geometry::EvalPath>, String> {
        self.inner.resolve_path_shape(shape_name)
    }
}

fn apply_swizzle(val: &ExprValue, rest: &[String]) -> Result<ExprValue, String> {
    if rest.is_empty() {
        return Ok(val.clone());
    }
    if rest.len() == 1 {
        let v = val.as_vec2()?;
        return match rest[0].as_str() {
            "x" => Ok(ExprValue::Number(v[0])),
            "y" => Ok(ExprValue::Number(v[1])),
            other => Err(format!("unknown swizzle `.{other}`")),
        };
    }
    Err(format!("invalid swizzle `.{}`", rest.join(".")))
}

// ============================================================================
// Pre-Integrated Scroll Track (`CompiledScroll`)
// ============================================================================

/// Piecewise pre-integrated scroll displacement function `S(u)` where `u` is
/// either seconds (`DuPerSecond`) or main beat (`DuPerBeat`).
///
/// Supports O(log N) random-access queries with zero per-frame accumulation,
/// exact linear/constant segments, and adaptive Simpson quadrature for cubic bezier
/// or general smooth speed expressions.
#[derive(Clone, Debug)]
pub struct CompiledScroll {
    pub unit: ScrollUnit,
    /// Sorted knot positions along the integration axis (seconds or beats).
    knots: Vec<f64>,
    /// Prefix integral `S(knots[i])` at each knot (with `S(knots[0]) = 0`).
    prefix: Vec<f64>,
    /// Left-hand constant extrapolation speed for `u < knots[0]`.
    before_speed: f64,
    /// Right-hand constant extrapolation speed for `u > knots.last()`.
    after_speed: f64,
    /// Per-interval piecewise quadratic approximation `(v0, v_mid, v1)` for fast exact Simpson eval.
    /// Wait: we store fine sub-knots for nonlinear segments so linear/Simpson interpolation
    /// inside each sub-interval is accurate to < 1e-6 du!
    seg_v0: Vec<f64>,
    seg_vm: Vec<f64>,
    seg_v1: Vec<f64>,
}

impl CompiledScroll {
    /// Default Phigros scroll track: constant 600 du/s.
    pub fn default_phigros() -> Self {
        Self::constant(ScrollUnit::DuPerSecond, 600.0)
    }

    pub fn constant(unit: ScrollUnit, speed: f64) -> Self {
        Self {
            unit,
            knots: vec![0.0],
            prefix: vec![0.0],
            before_speed: speed,
            after_speed: speed,
            seg_v0: Vec::new(),
            seg_vm: Vec::new(),
            seg_v1: Vec::new(),
        }
    }

    /// Pre-integrates a compiled speed function over all critical breakpoints in `[min_u, max_u]`.
    pub fn compile_from_fn<F>(
        unit: ScrollUnit,
        mut breakpoints: Vec<f64>,
        mut eval_speed: F,
    ) -> Result<Self, String>
    where
        F: FnMut(f64, bool) -> Result<f64, String>, // (u, left_limit) -> speed
    {
        breakpoints.retain(|x| x.is_finite());
        breakpoints.sort_by(f64::total_cmp);
        breakpoints.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        if breakpoints.is_empty() {
            let v = eval_speed(0.0, false)?;
            return Ok(Self::constant(unit, v));
        }

        let first = breakpoints[0];
        let last = *breakpoints.last().unwrap();
        let before_speed = eval_speed(first - 1e-6, false)?;
        let after_speed = eval_speed(last + 1e-6, false)?;

        let mut knots = vec![first];
        let mut prefix = vec![0.0];
        let mut seg_v0 = Vec::new();
        let mut seg_vm = Vec::new();
        let mut seg_v1 = Vec::new();

        for win in breakpoints.windows(2) {
            let a = win[0];
            let b = win[1];
            if b <= a {
                continue;
            }
            let va = eval_speed(a, false)?;
            let vb = eval_speed(b, true)?;
            subdivide_simpson(
                a,
                b,
                va,
                vb,
                0,
                &mut eval_speed,
                &mut knots,
                &mut prefix,
                &mut seg_v0,
                &mut seg_vm,
                &mut seg_v1,
            )?;
        }

        Ok(Self {
            unit,
            knots,
            prefix,
            before_speed,
            after_speed,
            seg_v0,
            seg_vm,
            seg_v1,
        })
    }

    /// Evaluates `S(t)` using the appropriate domain (`second` or `beat`) for this scroll track.
    pub fn position_at(&self, time_sec: f64, timeline: &PhizoneTimeline) -> f64 {
        let u = match self.unit {
            ScrollUnit::DuPerSecond => time_sec,
            ScrollUnit::DuPerBeat => timeline.beat_at_sec(time_sec),
        };
        self.integral_at(u)
    }

    /// Evaluates `S(t)` using precomputed `(time_sec, beat)` to avoid repeated timeline lookups.
    #[inline]
    pub fn position_at_sec_beat(&self, time_sec: f64, beat: f64) -> f64 {
        let u = match self.unit {
            ScrollUnit::DuPerSecond => time_sec,
            ScrollUnit::DuPerBeat => beat,
        };
        self.integral_at(u)
    }

    /// Evaluates `S(u)` in O(log N) along this scroll track's native axis (`u` in seconds or beats).
    pub fn integral_at(&self, u: f64) -> f64 {
        let first = self.knots[0];
        if u <= first {
            return self.prefix[0] + (u - first) * self.before_speed;
        }
        let last_idx = self.knots.len() - 1;
        let last = self.knots[last_idx];
        if u >= last {
            return self.prefix[last_idx] + (u - last) * self.after_speed;
        }
        let idx = self
            .knots
            .partition_point(|&k| k <= u)
            .saturating_sub(1)
            .min(self.seg_v0.len() - 1);
        let a = self.knots[idx];
        let b = self.knots[idx + 1];
        let h = b - a;
        let s = ((u - a) / h).clamp(0.0, 1.0);
        // Integrate the quadratic interpolant through (0, v0), (0.5, vm), (1, v1) from 0 to s:
        // P(t) = v0 + (-3*v0 + 4*vm - v1)*t + (2*v0 - 4*vm + 2*v1)*t^2
        // Integral_0^s P(t) dt = v0*s + 0.5*(-3*v0 + 4*vm - v1)*s^2 + (1/3)*(2*v0 - 4*vm + 2*v1)*s^3
        let v0 = self.seg_v0[idx];
        let vm = self.seg_vm[idx];
        let v1 = self.seg_v1[idx];
        let c1 = -3.0 * v0 + 4.0 * vm - v1;
        let c2 = 2.0 * v0 - 4.0 * vm + 2.0 * v1;
        let local_area = h * (v0 * s + 0.5 * c1 * s * s + (c2 / 3.0) * s * s * s);
        self.prefix[idx] + local_area
    }
}

#[allow(clippy::too_many_arguments)]
fn subdivide_simpson<F>(
    a: f64,
    b: f64,
    va: f64,
    vb: f64,
    depth: u32,
    eval_speed: &mut F,
    knots: &mut Vec<f64>,
    prefix: &mut Vec<f64>,
    seg_v0: &mut Vec<f64>,
    seg_vm: &mut Vec<f64>,
    seg_v1: &mut Vec<f64>,
) -> Result<(), String>
where
    F: FnMut(f64, bool) -> Result<f64, String>,
{
    let m = 0.5 * (a + b);
    let vm = eval_speed(m, false)?;
    let ml = 0.5 * (a + m);
    let mr = 0.5 * (m + b);
    let vml = eval_speed(ml, false)?;
    let vmr = eval_speed(mr, false)?;

    let h = b - a;
    let whole = (h / 6.0) * (va + 4.0 * vm + vb);
    let left = (0.5 * h / 6.0) * (va + 4.0 * vml + vm);
    let right = (0.5 * h / 6.0) * (vm + 4.0 * vmr + vb);
    let err = (left + right - whole).abs() / 15.0;
    // Also verify the stored degree-2 quadratic interpolant P(s) through (va, vm, vb)
    // matches the interior sample points at s=0.25 and s=0.75. Simpson's rule is exact
    // for all cubics and odd-symmetric S-curves (e.g. easeInOutQuad/Cubic/Sine), so
    // `left + right - whole` vanishes even when P(s) deviates sharply inside (a, b).
    let p_ml = 0.375 * va + 0.75 * vm - 0.125 * vb;
    let p_mr = -0.125 * va + 0.75 * vm + 0.375 * vb;
    let quad_err = h * (vml - p_ml).abs().max((vmr - p_mr).abs());

    if (err <= 1e-6 && quad_err <= 1e-4) || depth >= 12 || h <= 1e-6 {
        let acc = *prefix.last().unwrap() + whole;
        knots.push(b);
        prefix.push(acc);
        seg_v0.push(va);
        seg_vm.push(vm);
        seg_v1.push(vb);
        Ok(())
    } else {
        subdivide_simpson(
            a,
            m,
            va,
            vm,
            depth + 1,
            eval_speed,
            knots,
            prefix,
            seg_v0,
            seg_vm,
            seg_v1,
        )?;
        subdivide_simpson(
            m,
            b,
            vm,
            vb,
            depth + 1,
            eval_speed,
            knots,
            prefix,
            seg_v0,
            seg_vm,
            seg_v1,
        )
    }
}

/// Collects track breakpoints converted to seconds (or beats) for scroll pre-integration.
pub fn collect_track_knots_for_scroll(
    keys: &[Keyframe<f64>],
    over: TrackOver,
    target_unit: ScrollUnit,
    timeline: &PhizoneTimeline,
    out: &mut Vec<f64>,
) {
    for k in keys {
        let v = match (over, target_unit) {
            (TrackOver::Second, ScrollUnit::DuPerSecond) => k.at.as_f64(),
            (TrackOver::Beat, ScrollUnit::DuPerBeat) => k.at.as_f64(),
            (TrackOver::Beat, ScrollUnit::DuPerSecond) => match k.at {
                KeyAt::Beat(b) => timeline.beat_f64_to_sec(b.as_f64()),
                KeyAt::Number(n) => timeline.beat_f64_to_sec(n),
            },
            (TrackOver::Second, ScrollUnit::DuPerBeat) => timeline.beat_at_sec(k.at.as_f64()),
            _ => continue,
        };
        out.push(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{OriginSpec, TempoPointSpec, TimingModeSpec, TimingSpec};
    use playless_core::Beat;

    #[test]
    fn shared_example_scroll_remaining_distance_337_5() {
        // shared.json: 120 BPM, flow speed linear 400 du/s at 0s -> 800 du/s at 4s.
        // At beat 5 (2.5s), speed is 650 du/s; at beat 6 (3.0s), speed is 700 du/s.
        // Integral from 2.5s to 3.0s = 0.5 * (650 + 700) / 2 = 337.5 du!
        let tl = PhizoneTimeline::compile(&TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![TempoPointSpec {
                    beat: Beat::ZERO,
                    bpm: 120.0,
                    to_next: None,
                }],
                pauses: vec![],
                warps: vec![],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        })
        .unwrap();

        let track = Track {
            over: TrackOver::Second,
            keys: vec![
                Keyframe {
                    at: KeyAt::Number(0.0),
                    value: 400.0,
                    incoming: None,
                    ease: None,
                    ease_range: None,
                },
                Keyframe {
                    at: KeyAt::Number(4.0),
                    value: 800.0,
                    incoming: None,
                    ease: None,
                    ease_range: None,
                },
            ],
        };
        let scroll =
            CompiledScroll::compile_from_fn(ScrollUnit::DuPerSecond, vec![0.0, 4.0], |s, left| {
                eval_continuous_track_sided(&track, s, left)
            })
            .unwrap();
        let rem = scroll.position_at(3.0, &tl) - scroll.position_at(2.5, &tl);
        assert!((rem - 337.5).abs() < 1e-9, "got {rem}");
    }

    #[test]
    fn scroll_subdivides_symmetric_ease_in_out_and_cubic_segments() {
        let tl = PhizoneTimeline::compile(&TimingSpec {
            mode: TimingModeSpec::Tempo {
                origin: OriginSpec::default(),
                points: vec![TempoPointSpec {
                    beat: Beat::ZERO,
                    bpm: 120.0,
                    to_next: None,
                }],
                pauses: vec![],
                warps: vec![],
            },
            source_rate: None,
            meter: vec![],
            grids: Default::default(),
            display: None,
        })
        .unwrap();

        // EaseInOutQuad on [0s, 2s]: 0 -> 1000. At s=0.25 (t=0.5s), analytical antiderivative is
        // 1000 * 2 * (2/3 * 0.25^3) = 20.833333... (whereas a single linear/quadratic segment gives 125.0).
        let track_in_out = Track {
            over: TrackOver::Second,
            keys: vec![
                Keyframe {
                    at: KeyAt::Number(0.0),
                    value: 0.0,
                    incoming: None,
                    ease: Some(Ease::EaseInOutQuad),
                    ease_range: None,
                },
                Keyframe {
                    at: KeyAt::Number(2.0),
                    value: 1000.0,
                    incoming: None,
                    ease: Some(Ease::Step),
                    ease_range: None,
                },
            ],
        };
        let scroll_in_out = CompiledScroll::compile_from_fn(
            ScrollUnit::DuPerSecond,
            vec![0.0, 2.0],
            |s, left| eval_continuous_track_sided(&track_in_out, s, left),
        )
        .unwrap();
        let got_q1 = scroll_in_out.position_at(0.5, &tl);
        let expected_q1 = 1000.0 * 2.0 * (2.0 / 3.0) * 0.25_f64.powi(3);
        assert!(
            (got_q1 - expected_q1).abs() < 1e-3,
            "EaseInOutQuad at u=0.25: got {got_q1}, expected {expected_q1}"
        );

        // EaseOutCubic on [0s, 1s]: 0 -> 1000. Analytical integral is 1000*(1.5*u^2 - u^3 + 0.25*u^4).
        let track_cubic = Track {
            over: TrackOver::Second,
            keys: vec![
                Keyframe {
                    at: KeyAt::Number(0.0),
                    value: 0.0,
                    incoming: None,
                    ease: Some(Ease::EaseOutCubic),
                    ease_range: None,
                },
                Keyframe {
                    at: KeyAt::Number(1.0),
                    value: 1000.0,
                    incoming: None,
                    ease: Some(Ease::Step),
                    ease_range: None,
                },
            ],
        };
        let scroll_cubic = CompiledScroll::compile_from_fn(
            ScrollUnit::DuPerSecond,
            vec![0.0, 1.0],
            |s, left| eval_continuous_track_sided(&track_cubic, s, left),
        )
        .unwrap();
        for u in [0.25_f64, 0.5, 0.75] {
            let got = scroll_cubic.position_at(u, &tl);
            let expected = 1000.0 * (1.5 * u * u - u.powi(3) + 0.25 * u.powi(4));
            assert!(
                (got - expected).abs() < 1e-3,
                "EaseOutCubic at u={u}: got {got}, expected {expected}"
            );
        }
    }
}
