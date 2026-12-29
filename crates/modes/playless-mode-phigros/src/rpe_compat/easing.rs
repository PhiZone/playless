use core::f64::consts::{FRAC_PI_2, PI};

/// Normalized easing specification supporting RPE presets `1..=29`, `[left, right]` clipping
/// (including reversed `left > right` ranges canonicalized via exact preset duality),
/// and cubic Bezier (`[x1, y1, x2, y2]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct EasingSpec {
    pub kind: u8,
    pub left: f64,
    pub right: f64,
    pub bezier: bool,
    pub bezier_points: [f64; 4],
}

impl Default for EasingSpec {
    fn default() -> Self {
        Self {
            kind: 1,
            left: 0.0,
            right: 1.0,
            bezier: false,
            bezier_points: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

/// Returns the exact dual RPE easing `E_dual(u) = 1 - E(1 - u)` for `kind in 1..=29`.
///
/// For any reversed clip `[l, r]` with `0 <= r < l <= 1`, evaluating `E` on `[l, r]` is
/// algebraically identical to evaluating `E_dual` on `[1 - l, 1 - r]` (`0 <= 1 - l < 1 - r <= 1`).
#[inline]
pub const fn dual_rpe_easing(kind: u8) -> u8 {
    match kind {
        2 => 3,
        3 => 2,
        4 => 5,
        5 => 4,
        8 => 9,
        9 => 8,
        10 => 11,
        11 => 10,
        14 => 15,
        15 => 14,
        16 => 17,
        17 => 16,
        18 => 19,
        19 => 18,
        20 => 21,
        21 => 20,
        24 => 25,
        25 => 24,
        26 => 27,
        27 => 26,
        other => other,
    }
}

impl EasingSpec {
    pub fn sanitized(mut self) -> Self {
        if !self.left.is_finite() {
            self.left = 0.0;
        }
        if !self.right.is_finite() {
            self.right = 1.0;
        }
        self.left = self.left.clamp(0.0, 1.0);
        self.right = self.right.clamp(0.0, 1.0);
        if !self.bezier && self.left > self.right + 1e-12 {
            self.kind = dual_rpe_easing(self.kind);
            let new_l = (1.0 - self.left).clamp(0.0, 1.0);
            let new_r = (1.0 - self.right).clamp(0.0, 1.0);
            self.left = new_l;
            self.right = new_r;
        } else if self.left + 1e-12 >= self.right {
            self.left = 0.0;
            self.right = 1.0;
        }
        if self.bezier {
            for p in &mut self.bezier_points {
                if !p.is_finite() {
                    *p = 0.0;
                }
            }
            self.bezier_points[0] = self.bezier_points[0].clamp(0.0, 1.0);
            self.bezier_points[2] = self.bezier_points[2].clamp(0.0, 1.0);
        }
        self
    }

    #[inline]
    pub fn evaluate(&self, t: f64) -> f64 {
        let u = t.clamp(0.0, 1.0);
        if self.bezier {
            return eval_bezier(self.bezier_points, u);
        }
        if self.kind == 0 {
            return u;
        }
        eval_clipped_easing(self.kind, self.left, self.right, u)
    }

    /// Certified upper bound on `sup_{u in (u0, u1)} |evaluate(u) - evaluate((u0 + u1) / 2)|`
    /// for `0.0 <= u0 <= u1 <= 1.0` (used by Drag Lipschitz branch-and-bound).
    pub fn max_deviation_bound(&self, u0: f64, u1: f64) -> f64 {
        let a = u0.clamp(0.0, 1.0);
        let b = u1.clamp(a, 1.0);
        if b <= a {
            return 0.0;
        }
        if self.bezier {
            return bezier_max_deviation(self.bezier_points, a, b);
        }
        let half = 0.5 * (b - a);
        if self.kind <= 1 {
            return half;
        }
        let l = self.left.clamp(0.0, 1.0);
        let r = self.right.clamp(0.0, 1.0);
        if l >= r || (l <= 1e-12 && r >= 1.0 - 1e-12) {
            return raw_easing_max_deviation(self.kind, a, b);
        }
        let fl = eval_easing(self.kind, l);
        let fr = eval_easing(self.kind, r);
        let denom = fr - fl;
        if !denom.is_finite() || denom.abs() < 1e-12 {
            return half;
        }
        let span = r - l;
        let x0 = (l + span * a).clamp(0.0, 1.0);
        let x1 = (l + span * b).clamp(x0, 1.0);
        raw_easing_max_deviation(self.kind, x0, x1) / denom.abs() + 2e-12
    }
}

/// Certified upper bound on `sup_{x in (x0, x1)} |eval_easing(kind, x) - eval_easing(kind, mid)|`.
fn raw_easing_max_deviation(kind: u8, x0: f64, x1: f64) -> f64 {
    let half = 0.5 * (x1 - x0);
    let mid = 0.5 * (x0 + x1);
    match kind {
        0 | 1 => half,
        // Strictly monotonic presets (including Circ with vertical tangents at 0 / 0.5 / 1):
        // endpoint deviation is exact and never blows up to infinity.
        2..=19 | 22 => {
            let f0 = eval_easing(kind, x0);
            let fm = eval_easing(kind, mid);
            let f1 = eval_easing(kind, x1);
            (fm - f0).abs().max((f1 - fm).abs())
        }
        // OutBack / InBack: exact global max |E'(x)| = 3*(C1+1) - 2*C1 = C1 + 3 = 4.70158.
        20 | 21 => 4.70158 * half,
        // InOutBack: exact global max |E'(x)| = C1 * 1.525 + 3 = 5.5949095.
        23 => (1.70158 * 1.525 + 3.0) * half,
        // OutElastic on (0, 1): |E'(x)| <= 2^(-10*x) * hypot(10*ln2, 20*pi/3).
        24 => {
            let amp = (10.0 * core::f64::consts::LN_2).hypot(20.0 * PI / 3.0);
            2.0_f64.powf(-10.0 * x0) * amp * half
        }
        // InElastic on (0, 1): |E'(x)| <= 2^(10*x - 10) * hypot(10*ln2, 20*pi/3).
        25 => {
            let amp = (10.0 * core::f64::consts::LN_2).hypot(20.0 * PI / 3.0);
            2.0_f64.powf(10.0 * x1 - 10.0) * amp * half
        }
        // OutBounce / InBounce / InOutBounce: exact global max |E'(x)| = 2 * 7.5625 / 2.75 = 5.5.
        26..=28 => 5.5 * half,
        // InOutElastic on (0, 1): |E'(x)| <= 0.5 * 2^(-20*|x - 0.5|) * hypot(20*ln2, 80*pi/9).
        29 => {
            let amp = 0.5 * (20.0 * core::f64::consts::LN_2).hypot(80.0 * PI / 9.0);
            let env = if x1 <= 0.5 {
                2.0_f64.powf(20.0 * x1 - 10.0)
            } else if x0 >= 0.5 {
                2.0_f64.powf(-20.0 * x0 + 10.0)
            } else {
                1.0
            };
            env * amp * half
        }
        _ => half,
    }
}

/// Certified upper bound on `sup_{x in [u0, u1]} |eval_bezier(pts, x) - eval_bezier(pts, mid)|`.
fn bezier_max_deviation(points: [f64; 4], u0: f64, u1: f64) -> f64 {
    let [x1, y1, x2, y2] = points;
    if (x1 - y1).abs() < 1e-12 && (x2 - y2).abs() < 1e-12 {
        return 0.5 * (u1 - u0);
    }
    let sample_x = |t: f64| -> f64 {
        ((3.0 * x1 - 3.0 * x2 + 1.0) * t + (3.0 * x2 - 6.0 * x1)) * t * t + 3.0 * x1 * t
    };
    let sample_y = |t: f64| -> f64 {
        ((3.0 * y1 - 3.0 * y2 + 1.0) * t + (3.0 * y2 - 6.0 * y1)) * t * t + 3.0 * y1 * t
    };

    // Since x1, x2 in [0, 1], cubic Bezier x(t) is non-decreasing on [0, 1].
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    if u0 > 0.0 {
        let mut a = 0.0_f64;
        let mut b = 1.0_f64;
        for _ in 0..28 {
            let m = 0.5 * (a + b);
            if sample_x(m) < u0 {
                a = m;
            } else {
                b = m;
            }
        }
        lo = a;
    }
    if u1 < 1.0 {
        let mut a = lo;
        let mut b = 1.0_f64;
        for _ in 0..28 {
            let m = 0.5 * (a + b);
            if sample_x(m) <= u1 {
                a = m;
            } else {
                b = m;
            }
        }
        hi = b;
    }
    // Widen slightly to enclose the fast Newton/bisection estimate used in `eval_bezier`.
    let t0 = (lo - 1e-4).clamp(0.0, 1.0);
    let t1 = (hi + 1e-4).clamp(t0, 1.0);

    // Exact extrema of cubic y(t) on [t0, t1].
    let mut y_min = sample_y(t0).min(sample_y(t1));
    let mut y_max = sample_y(t0).max(sample_y(t1));
    let a = 3.0 * (3.0 * y1 - 3.0 * y2 + 1.0);
    let b = 2.0 * (3.0 * y2 - 6.0 * y1);
    let c = 3.0 * y1;
    let mut check = |t: f64| {
        if t > t0 && t < t1 {
            let y = sample_y(t);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    };
    if a.abs() < 1e-12 {
        if b.abs() >= 1e-12 {
            check(-c / b);
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            check((-b - sq) / (2.0 * a));
            check((-b + sq) / (2.0 * a));
        }
    }
    (y_max - y_min).max(0.0)
}

/// Evaluates RPE easing `1..=29` (or `0`/unknown as Linear) at `x in [0.0, 1.0]`.
pub fn eval_easing(kind: u8, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    match kind {
        0 | 1 => x,
        2 => (x * FRAC_PI_2).sin(),         // OutSine
        3 => 1.0 - (x * FRAC_PI_2).cos(),   // InSine
        4 => 1.0 - (1.0 - x) * (1.0 - x),   // OutQuad
        5 => x * x,                         // InQuad
        6 => -((PI * x).cos() - 1.0) * 0.5, // InOutSine
        7 => {
            // InOutQuad
            if x < 0.5 {
                2.0 * x * x
            } else {
                let s = -2.0 * x + 2.0;
                1.0 - s * s * 0.5
            }
        }
        8 => 1.0 - (1.0 - x).powi(3),  // OutCubic
        9 => x.powi(3),                // InCubic
        10 => 1.0 - (1.0 - x).powi(4), // OutQuart
        11 => x.powi(4),               // InQuart
        12 => {
            // InOutCubic
            if x < 0.5 {
                4.0 * x.powi(3)
            } else {
                1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
            }
        }
        13 => {
            // InOutQuart
            if x < 0.5 {
                8.0 * x.powi(4)
            } else {
                1.0 - (-2.0 * x + 2.0).powi(4) * 0.5
            }
        }
        14 => 1.0 - (1.0 - x).powi(5), // OutQuint
        15 => x.powi(5),               // InQuint
        16 => {
            // OutExpo
            if x >= 1.0 {
                1.0
            } else {
                1.0 - 2.0_f64.powf(-10.0 * x)
            }
        }
        17 => {
            // InExpo
            if x <= 0.0 {
                0.0
            } else {
                2.0_f64.powf(10.0 * x - 10.0)
            }
        }
        18 => (1.0 - (x - 1.0).powi(2)).max(0.0).sqrt(), // OutCirc
        19 => 1.0 - (1.0 - x * x).max(0.0).sqrt(),       // InCirc
        20 => {
            // OutBack
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            let u = x - 1.0;
            1.0 + C3 * u.powi(3) + C1 * u.powi(2)
        }
        21 => {
            // InBack
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            C3 * x.powi(3) - C1 * x.powi(2)
        }
        22 => {
            // InOutCirc
            if x < 0.5 {
                (1.0 - (1.0 - (2.0 * x).powi(2)).max(0.0).sqrt()) * 0.5
            } else {
                ((-2.0 * x + 2.0).powi(2).mul_add(-1.0, 1.0).max(0.0).sqrt() + 1.0) * 0.5
            }
        }
        23 => {
            // InOutBack
            const C1: f64 = 1.70158;
            const C2: f64 = C1 * 1.525;
            if x < 0.5 {
                ((2.0 * x).powi(2) * ((C2 + 1.0) * 2.0 * x - C2)) * 0.5
            } else {
                let u = 2.0 * x - 2.0;
                (u * u * ((C2 + 1.0) * u + C2) + 2.0) * 0.5
            }
        }
        24 => {
            // OutElastic
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                let c4 = 2.0 * PI / 3.0;
                2.0_f64.powf(-10.0 * x) * ((x * 10.0 - 0.75) * c4).sin() + 1.0
            }
        }
        25 => {
            // InElastic
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                let c4 = 2.0 * PI / 3.0;
                -(2.0_f64.powf(10.0 * x - 10.0)) * ((x * 10.0 - 10.75) * c4).sin()
            }
        }
        26 => out_bounce(x),             // OutBounce
        27 => 1.0 - out_bounce(1.0 - x), // InBounce
        28 => {
            // InOutBounce
            if x < 0.5 {
                (1.0 - out_bounce(1.0 - 2.0 * x)) * 0.5
            } else {
                (1.0 + out_bounce(2.0 * x - 1.0)) * 0.5
            }
        }
        29 => {
            // InOutElastic
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                let c5 = 2.0 * PI / 4.5;
                if x < 0.5 {
                    -(2.0_f64.powf(20.0 * x - 10.0) * ((20.0 * x - 11.125) * c5).sin()) * 0.5
                } else {
                    (2.0_f64.powf(-20.0 * x + 10.0) * ((20.0 * x - 11.125) * c5).sin()) * 0.5 + 1.0
                }
            }
        }
        _ => x,
    }
}

#[inline]
fn out_bounce(mut x: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if x < 1.0 / D1 {
        N1 * x * x
    } else if x < 2.0 / D1 {
        x -= 1.5 / D1;
        N1 * x * x + 0.75
    } else if x < 2.5 / D1 {
        x -= 2.25 / D1;
        N1 * x * x + 0.9375
    } else {
        x -= 2.625 / D1;
        N1 * x * x + 0.984375
    }
}

/// Evaluates the exact antiderivative `∫_0^x eval_easing(kind, u) du` for `x in [0.0, 1.0]`.
pub fn eval_easing_integral(kind: u8, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    match kind {
        0 | 1 => 0.5 * x * x,
        2 => (1.0 - (x * FRAC_PI_2).cos()) / FRAC_PI_2,
        3 => x - (x * FRAC_PI_2).sin() / FRAC_PI_2,
        4 => x * x - x.powi(3) / 3.0,
        5 => x.powi(3) / 3.0,
        6 => 0.5 * x - (PI * x).sin() / (2.0 * PI),
        7 => {
            if x < 0.5 {
                (2.0 / 3.0) * x.powi(3)
            } else {
                2.0 * x * x - (2.0 / 3.0) * x.powi(3) - x + 1.0 / 6.0
            }
        }
        8 => 1.5 * x * x - x.powi(3) + 0.25 * x.powi(4),
        9 => 0.25 * x.powi(4),
        10 => 2.0 * x * x - 2.0 * x.powi(3) + x.powi(4) - 0.2 * x.powi(5),
        11 => 0.2 * x.powi(5),
        12 => {
            if x < 0.5 {
                x.powi(4)
            } else {
                -3.0 * x + 6.0 * x * x - 4.0 * x.powi(3) + x.powi(4) + 0.5
            }
        }
        13 => {
            if x < 0.5 {
                1.6 * x.powi(5)
            } else {
                -7.0 * x + 16.0 * x * x - 16.0 * x.powi(3) + 8.0 * x.powi(4) - 1.6 * x.powi(5) + 1.1
            }
        }
        14 => {
            2.5 * x * x - (10.0 / 3.0) * x.powi(3) + 2.5 * x.powi(4) - x.powi(5) + x.powi(6) / 6.0
        }
        15 => x.powi(6) / 6.0,
        16 => {
            let k = 10.0 * core::f64::consts::LN_2;
            x - (1.0 - 2.0_f64.powf(-10.0 * x)) / k
        }
        17 => {
            let k = 10.0 * core::f64::consts::LN_2;
            (2.0_f64.powf(10.0 * x - 10.0) - 2.0_f64.powi(-10)) / k
        }
        18 => {
            let u = (x - 1.0).clamp(-1.0, 1.0);
            0.5 * (u * (1.0 - u * u).max(0.0).sqrt() + u.asin()) + PI * 0.25
        }
        19 => {
            let xc = x.clamp(-1.0, 1.0);
            x - 0.5 * (xc * (1.0 - xc * xc).max(0.0).sqrt() + xc.asin())
        }
        20 => {
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            // ∫ (1 + C3(u-1)^3 + C1(u-1)^2) du = (1 - C3 + C1)x + (3*C3 - 2*C1)/2 x^2 + (-3*C3 + C1)/3 x^3 + C3/4 x^4
            (1.0 - C3 + C1) * x
                + (3.0 * C3 - 2.0 * C1) * 0.5 * x * x
                + (-3.0 * C3 + C1) / 3.0 * x.powi(3)
                + C3 * 0.25 * x.powi(4)
        }
        21 => {
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            C3 * 0.25 * x.powi(4) - C1 / 3.0 * x.powi(3)
        }
        22 => {
            // InOutCirc exact piecewise antiderivative
            if x < 0.5 {
                let s = (2.0 * x).clamp(-1.0, 1.0);
                0.5 * x - 0.25 * s * (1.0 - s * s).max(0.0).sqrt() * 0.5 - 0.125 * s.asin()
            } else {
                let i_half = 0.25 - PI * 0.0625;
                let u = (-2.0 * x + 2.0).clamp(-1.0, 1.0);
                // On [0.5, 1]: ∫(0.5 + 0.5 * sqrt(1 - u^2)) where u = 2 - 2t, dt = -0.5 du
                let t_term = 0.5 * (x - 0.5);
                let circ_at_u = 0.5 * (u * (1.0 - u * u).max(0.0).sqrt() + u.asin());
                let circ_at_1 = PI * 0.25;
                i_half + t_term + 0.25 * (circ_at_1 - circ_at_u)
            }
        }
        23 => {
            // InOutBack exact piecewise antiderivative
            const C1: f64 = 1.70158;
            const S: f64 = C1 * 1.525;
            if x <= 0.5 {
                (S + 1.0) * x.powi(4) - (2.0 * S / 3.0) * x.powi(3)
            } else {
                let i_half = (S + 1.0) * 0.5_f64.powi(4) - (2.0 * S / 3.0) * 0.5_f64.powi(3);
                // Second half: f(t) = 0.5 * ((2t-2)^2 * ((S+1)(2t-2) + S) + 2)
                let antideriv_upper = |t: f64| -> f64 {
                    let w = 2.0 * t - 2.0;
                    0.25 * ((S + 1.0) * 0.25 * w.powi(4) + (S / 3.0) * w.powi(3)) + t
                };
                i_half + antideriv_upper(x) - antideriv_upper(0.5)
            }
        }
        24 => {
            // OutElastic: ∫ (2^(-10t) sin(20π/3 * t - π/2) + 1) dt
            let k = 10.0 * core::f64::consts::LN_2;
            let a = 20.0 * PI / 3.0;
            let b = -FRAC_PI_2;
            let h = |t: f64| -> f64 {
                let phase = a * t + b;
                (-k * t).exp() * (-k * phase.sin() - a * phase.cos()) / (a * a + k * k)
            };
            x + h(x) - h(0.0)
        }
        25 => {
            // InElastic: ∫ (-2^(10t-10) sin((10t-10.75)*2π/3)) dt
            let k = 10.0 * core::f64::consts::LN_2;
            let a = 20.0 * PI / 3.0;
            let b = -21.5 * PI / 3.0;
            let c = 2.0_f64.powi(-10);
            let g = |t: f64| -> f64 {
                let phase = a * t + b;
                -c * (k * t).exp() * (k * phase.sin() - a * phase.cos()) / (a * a + k * k)
            };
            g(x) - g(0.0)
        }
        26 => out_bounce_integral(x),
        27 => x - (out_bounce_integral(1.0) - out_bounce_integral(1.0 - x)),
        28 => {
            // Exact InOutBounce antiderivative (fixes PhiZone/player sign-flip bug!)
            let i1 = out_bounce_integral(1.0);
            if x <= 0.5 {
                0.5 * x - (i1 - out_bounce_integral(1.0 - 2.0 * x)) * 0.25
            } else {
                0.5 * x + (out_bounce_integral(2.0 * x - 1.0) - i1) * 0.25
            }
        }
        29 => {
            // Exact InOutElastic antiderivative matching `eval_easing(29, t)`.
            let k = 20.0 * core::f64::consts::LN_2;
            let a = 80.0 * PI / 9.0;
            let b = -44.5 * PI / 9.0;
            let denom = a * a + k * k;
            let c_lo = -0.5 * 2.0_f64.powi(-10);
            let g1 = |t: f64| -> f64 {
                let phase = a * t + b;
                c_lo * (k * t).exp() * (k * phase.sin() - a * phase.cos()) / denom
            };
            if x <= 0.5 {
                g1(x) - g1(0.0)
            } else {
                let i_half = g1(0.5) - g1(0.0);
                let g2 = |t: f64| -> f64 {
                    let phase = a * t + b;
                    t + 0.5 * (-k * (t - 0.5)).exp() * (-k * phase.sin() - a * phase.cos()) / denom
                };
                i_half + g2(x) - g2(0.5)
            }
        }
        _ => 0.5 * x * x,
    }
}

#[inline]
fn out_bounce_integral(x: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    let b1 = 1.0 / D1;
    let b2 = 2.0 / D1;
    let b3 = 2.5 / D1;
    let c1 = 1.5 / D1;
    let c2 = 2.25 / D1;
    let c3 = 2.625 / D1;

    if x <= b1 {
        N1 * x.powi(3) / 3.0
    } else if x <= b2 {
        let i1 = N1 * b1.powi(3) / 3.0;
        let p = |t: f64| N1 * (t - c1).powi(3) / 3.0 + 0.75 * t;
        i1 + p(x) - p(b1)
    } else if x <= b3 {
        let i1 = N1 * b1.powi(3) / 3.0;
        let p1 = |t: f64| N1 * (t - c1).powi(3) / 3.0 + 0.75 * t;
        let i2 = i1 + p1(b2) - p1(b1);
        let p2 = |t: f64| N1 * (t - c2).powi(3) / 3.0 + 0.9375 * t;
        i2 + p2(x) - p2(b2)
    } else {
        let i1 = N1 * b1.powi(3) / 3.0;
        let p1 = |t: f64| N1 * (t - c1).powi(3) / 3.0 + 0.75 * t;
        let i2 = i1 + p1(b2) - p1(b1);
        let p2 = |t: f64| N1 * (t - c2).powi(3) / 3.0 + 0.9375 * t;
        let i3 = i2 + p2(b3) - p2(b2);
        let p3 = |t: f64| N1 * (t - c3).powi(3) / 3.0 + 0.984375 * t;
        i3 + p3(x) - p3(b3)
    }
}

/// Evaluates `[left, right]` sub-range clipped easing (including reversed `left > right`)
/// while preserving Back/Elastic overshoot.
pub fn eval_clipped_easing(kind: u8, left: f64, right: f64, x: f64) -> f64 {
    let u = x.clamp(0.0, 1.0);
    if kind <= 1 {
        return u;
    }
    let mut k = kind;
    let mut l = left.clamp(0.0, 1.0);
    let mut r = right.clamp(0.0, 1.0);
    if l > r + 1e-12 {
        k = dual_rpe_easing(k);
        let new_l = (1.0 - l).clamp(0.0, 1.0);
        let new_r = (1.0 - r).clamp(0.0, 1.0);
        l = new_l;
        r = new_r;
    }
    if l + 1e-12 >= r || (l <= 1e-12 && r >= 1.0 - 1e-12) {
        return eval_easing(k, u);
    }
    let fl = eval_easing(k, l);
    let fr = eval_easing(k, r);
    let denom = fr - fl;
    if !denom.is_finite() || denom.abs() < 1e-12 {
        return u;
    }
    let mapped = (eval_easing(k, l + (r - l) * u) - fl) / denom;
    if !mapped.is_finite() {
        return u;
    }
    if mapped.abs() < 1e-12 {
        0.0
    } else if (mapped - 1.0).abs() < 1e-12 {
        1.0
    } else {
        mapped
    }
}

/// Evaluates normalized analytical antiderivative `∫_0^u E_{left,right}(s) ds` for `u in [0.0, 1.0]`.
pub fn eval_clipped_integral(kind: u8, left: f64, right: f64, u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if kind <= 1 {
        return 0.5 * u * u;
    }
    let mut k = kind;
    let mut l = left.clamp(0.0, 1.0);
    let mut r = right.clamp(0.0, 1.0);
    if l > r + 1e-12 {
        k = dual_rpe_easing(k);
        let new_l = (1.0 - l).clamp(0.0, 1.0);
        let new_r = (1.0 - r).clamp(0.0, 1.0);
        l = new_l;
        r = new_r;
    }
    if l + 1e-12 >= r || (l <= 1e-12 && r >= 1.0 - 1e-12) {
        return eval_easing_integral(k, u);
    }
    let span = r - l;
    let fl = eval_easing(k, l);
    let fr = eval_easing(k, r);
    let denom = span * (fr - fl);
    if !denom.is_finite() || denom.abs() < 1e-15 {
        return 0.5 * u * u;
    }
    let p_x = eval_easing_integral(k, l + span * u);
    let p_l = eval_easing_integral(k, l);
    let out = (p_x - p_l - fl * (span * u)) / denom;
    if out.is_finite() { out } else { 0.5 * u * u }
}

/// Evaluates cubic Bezier `(0,0) -> (p0,p1) -> (p2,p3) -> (1,1)` for horizontal `x`.
/// Explicit endpoint fast-path prevents bisection saturation when `x2 == 1.0`.
pub fn eval_bezier(points: [f64; 4], x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let [x1, y1, x2, y2] = points;
    if (x1 - y1).abs() < 1e-12 && (x2 - y2).abs() < 1e-12 {
        return x;
    }

    let sample_x = |t: f64| -> f64 {
        ((3.0 * x1 - 3.0 * x2 + 1.0) * t + (3.0 * x2 - 6.0 * x1)) * t * t + 3.0 * x1 * t
    };
    let sample_dx = |t: f64| -> f64 {
        3.0 * (3.0 * x1 - 3.0 * x2 + 1.0) * t * t + 2.0 * (3.0 * x2 - 6.0 * x1) * t + 3.0 * x1
    };
    let sample_y = |t: f64| -> f64 {
        ((3.0 * y1 - 3.0 * y2 + 1.0) * t + (3.0 * y2 - 6.0 * y1)) * t * t + 3.0 * y1 * t
    };

    // 11-sample initial guess table
    let mut table = [0.0_f64; 11];
    for (i, slot) in table.iter_mut().enumerate() {
        *slot = sample_x(i as f64 * 0.1);
    }

    let mut interval_idx = 0usize;
    while interval_idx < 9 && table[interval_idx + 1] <= x {
        interval_idx += 1;
    }
    let denom = (table[interval_idx + 1] - table[interval_idx]).max(1e-15);
    let dist = ((x - table[interval_idx]) / denom).clamp(0.0, 1.0);
    let mut t = (interval_idx as f64 + dist) * 0.1;

    let slope = sample_dx(t);
    if slope >= 1e-3 {
        for _ in 0..4 {
            let dx = sample_dx(t);
            if dx.abs() < 1e-12 {
                break;
            }
            let err = sample_x(t) - x;
            t = (t - err / dx).clamp(0.0, 1.0);
        }
    } else if slope > 0.0 {
        let mut lo = interval_idx as f64 * 0.1;
        let mut hi = (interval_idx as f64 + 1.0) * 0.1;
        t = 0.5 * (lo + hi);
        for _ in 0..16 {
            let err = sample_x(t) - x;
            if err.abs() < 1e-9 {
                break;
            }
            if err < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            t = 0.5 * (lo + hi);
        }
    }

    sample_y(t)
}

/// Evaluates Legacy (RPE < 170) derivative-matched speed displacement in `f64`.
/// Fits `k * E(u) + b * u` so endpoint speed matches `start_v -> end_v`.
pub fn eval_legacy_speed_integral(
    start_v: f64,
    end_v: f64,
    duration_sec: f64,
    beat_span: f64,
    u: f64,
    easing: &EasingSpec,
) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if easing.kind <= 1 {
        let v = start_v + (end_v - start_v) * u;
        return 0.5 * (start_v + v) * (duration_sec * u);
    }
    let eps = 1e-12;
    let deriv = |p: f64| -> f64 {
        let a = (p - eps).clamp(1e-16, 1.0 - 1e-16);
        let b = (p + eps).clamp(1e-16, 1.0 - 1e-16);
        let span = b - a;
        if span <= 0.0 {
            return 1.0;
        }
        (eval_clipped_easing(easing.kind, easing.left, easing.right, b)
            - eval_clipped_easing(easing.kind, easing.left, easing.right, a))
            / span
    };
    let df0 = deriv(0.0);
    let df1 = deriv(1.0);
    let (k, b) = if (df1 - df0).abs() > 1e-12 {
        let k = (end_v - start_v) / (df1 - df0);
        (k, start_v - k * df0)
    } else {
        (0.0, 0.5 * (start_v + end_v))
    };
    let eu = eval_clipped_easing(easing.kind, easing.left, easing.right, u);
    let denom = beat_span.max(1e-9);
    ((k * eu + b * u) * duration_sec) / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_28_easings_hit_endpoints() {
        for kind in 1..=28 {
            let f0 = eval_easing(kind, 0.0);
            let f1 = eval_easing(kind, 1.0);
            assert!(f0.abs() < 1e-9, "easing {kind} at 0 = {f0}");
            assert!((f1 - 1.0).abs() < 1e-9, "easing {kind} at 1 = {f1}");
        }
    }

    #[test]
    fn all_28_analytical_integrals_match_quadrature() {
        let steps = 4096usize;
        for kind in 1..=28 {
            for &x in &[0.13, 0.25, 0.5, 0.73, 1.0] {
                let dx = x / steps as f64;
                let mut quad = 0.0;
                for i in 0..steps {
                    let mid = (i as f64 + 0.5) * dx;
                    quad += eval_easing(kind, mid) * dx;
                }
                let exact = eval_easing_integral(kind, x);
                assert!(
                    (exact - quad).abs() < 1e-4,
                    "easing {kind} at {x}: exact={exact}, quad={quad}"
                );
            }
        }
    }

    #[test]
    fn bezier_x2_one_endpoint_does_not_saturate() {
        let pts = [0.18, 4.49, 1.0, 4.6];
        assert_eq!(eval_bezier(pts, 0.0), 0.0);
        assert_eq!(eval_bezier(pts, 1.0), 1.0);
        let mid = eval_bezier(pts, 0.5);
        assert!(mid.is_finite() && mid > 1.0, "overshoot bezier mid={mid}");
    }

    #[test]
    fn all_28_easings_clipped_and_bezier_max_deviation_bounds_are_sound() {
        let subintervals = [(0.0, 0.15), (0.0, 1.0), (0.2, 0.5), (0.45, 0.55), (0.7, 1.0)];
        let samples = 64usize;

        for kind in 1..=29 {
            for &(left, right) in &[(0.0, 1.0), (0.15, 0.85), (0.0, 0.6), (1.0, 0.5)] {
                let spec = EasingSpec {
                    kind,
                    left,
                    right,
                    bezier: false,
                    bezier_points: [0.0, 0.0, 1.0, 1.0],
                }
                .sanitized();
                assert!(spec.left < spec.right);
                for &(u0, u1) in &subintervals {
                    let bound = spec.max_deviation_bound(u0, u1);
                    let mid = 0.5 * (u0 + u1);
                    let fm = spec.evaluate(mid);
                    // Sample strictly inside (u0, u1) to avoid Elastic's endpoint step.
                    let eps = 1e-6 * (u1 - u0);
                    for i in 0..=samples {
                        let u = (u0 + eps) + (u1 - u0 - 2.0 * eps) * (i as f64 / samples as f64);
                        let dev = (spec.evaluate(u) - fm).abs();
                        assert!(
                            dev <= bound + 1e-9,
                            "easing {kind} [{left},{right}] on ({u0},{u1}) at {u}: dev={dev} > bound={bound}"
                        );
                    }
                }
            }
        }

        // Verify exact reversed-range duality and easing 29 analytical antiderivative.
        for kind in 2..=29 {
            let (l, r) = (0.95, 0.35);
            let fl = eval_easing(kind, l);
            let fr = eval_easing(kind, r);
            if (fr - fl).abs() < 1e-6 {
                continue;
            }
            let spec = EasingSpec {
                kind,
                left: l,
                right: r,
                bezier: false,
                bezier_points: [0.0, 0.0, 1.0, 1.0],
            }
            .sanitized();
            for i in 0..=20 {
                let u = i as f64 / 20.0;
                let direct = (eval_easing(kind, l + (r - l) * u) - fl) / (fr - fl);
                let via_dual = spec.evaluate(u);
                assert!(
                    (direct - via_dual).abs() < 1e-11,
                    "reversed clip mismatch for kind={kind} u={u}: direct={direct} dual={via_dual}"
                );
            }
        }
        // Numerical quadrature check for easing 29 (InOutElastic) antiderivative.
        let n = 4000usize;
        let mut num_int = 0.0;
        let dx = 1.0 / n as f64;
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            num_int += eval_easing(29, x) * dx;
            if i == n / 4 || i == n / 2 || i == (3 * n) / 4 || i + 1 == n {
                let end_x = (i + 1) as f64 * dx;
                let ana = eval_easing_integral(29, end_x);
                assert!(
                    (ana - num_int).abs() < 1e-4,
                    "easing 29 integral mismatch at x={end_x}: ana={ana} num={num_int}"
                );
            }
        }

        for pts in [
            [0.25, 0.1, 0.25, 1.0],
            [0.18, 4.49, 1.0, 4.6],
            [0.0, 1.5, 1.0, -0.5],
            [0.9, 0.0, 0.1, 1.0],
        ] {
            let spec = EasingSpec {
                kind: 1,
                left: 0.0,
                right: 1.0,
                bezier: true,
                bezier_points: pts,
            };
            for &(u0, u1) in &subintervals {
                let bound = spec.max_deviation_bound(u0, u1);
                let mid = 0.5 * (u0 + u1);
                let fm = spec.evaluate(mid);
                for i in 0..=samples {
                    let u = u0 + (u1 - u0) * (i as f64 / samples as f64);
                    let dev = (spec.evaluate(u) - fm).abs();
                    assert!(
                        dev <= bound + 1e-6,
                        "bezier {pts:?} on [{u0},{u1}] at {u}: dev={dev} > bound={bound}"
                    );
                }
            }
        }
    }
}
