use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, AddAssign, Neg, Sub, SubAssign};

pub const NANOS_PER_MICRO: i64 = 1_000;
pub const NANOS_PER_MILLI: i64 = 1_000_000;
pub const NANOS_PER_SEC: i64 = 1_000_000_000;

/// Position along the logical chart music timeline, in signed nanoseconds.
/// Negative values represent lead-in / pre-roll time before audio frame 0.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MusicTime(pub i64);

impl MusicTime {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    #[inline]
    pub const fn from_micros(micros: i64) -> Self {
        Self(micros.saturating_mul(NANOS_PER_MICRO))
    }

    #[inline]
    pub const fn from_millis(millis: i64) -> Self {
        Self(millis.saturating_mul(NANOS_PER_MILLI))
    }

    #[inline]
    pub fn from_millis_f64(millis: f64) -> Self {
        Self((millis * NANOS_PER_MILLI as f64).round() as i64)
    }

    #[inline]
    pub fn from_secs_f64(secs: f64) -> Self {
        Self((secs * NANOS_PER_SEC as f64).round() as i64)
    }

    #[inline]
    pub const fn as_nanos(self) -> i64 {
        self.0
    }

    #[inline]
    pub fn as_millis_f64(self) -> f64 {
        self.0 as f64 / NANOS_PER_MILLI as f64
    }

    #[inline]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 / NANOS_PER_SEC as f64
    }

    #[inline]
    pub const fn saturating_add(self, rhs: RealDuration) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    #[inline]
    pub const fn saturating_sub(self, rhs: RealDuration) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl Add<RealDuration> for MusicTime {
    type Output = Self;

    #[inline]
    fn add(self, rhs: RealDuration) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign<RealDuration> for MusicTime {
    #[inline]
    fn add_assign(&mut self, rhs: RealDuration) {
        self.0 += rhs.0;
    }
}

impl Sub<RealDuration> for MusicTime {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: RealDuration) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl SubAssign<RealDuration> for MusicTime {
    #[inline]
    fn sub_assign(&mut self, rhs: RealDuration) {
        self.0 -= rhs.0;
    }
}

impl Sub<MusicTime> for MusicTime {
    type Output = RealDuration;

    #[inline]
    fn sub(self, rhs: MusicTime) -> Self::Output {
        RealDuration(self.0 - rhs.0)
    }
}

impl fmt::Display for MusicTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3}ms", self.as_millis_f64())
    }
}

/// Signed physical time delta (latencies, offsets, hit windows, frame intervals) in nanoseconds.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RealDuration(pub i64);

impl RealDuration {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    #[inline]
    pub const fn from_micros(micros: i64) -> Self {
        Self(micros.saturating_mul(NANOS_PER_MICRO))
    }

    #[inline]
    pub const fn from_millis(millis: i64) -> Self {
        Self(millis.saturating_mul(NANOS_PER_MILLI))
    }

    #[inline]
    pub fn from_millis_f64(millis: f64) -> Self {
        Self((millis * NANOS_PER_MILLI as f64).round() as i64)
    }

    #[inline]
    pub fn from_secs_f64(secs: f64) -> Self {
        Self((secs * NANOS_PER_SEC as f64).round() as i64)
    }

    #[inline]
    pub const fn as_nanos(self) -> i64 {
        self.0
    }

    #[inline]
    pub fn as_millis_f64(self) -> f64 {
        self.0 as f64 / NANOS_PER_MILLI as f64
    }

    #[inline]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 / NANOS_PER_SEC as f64
    }

    #[inline]
    pub const fn abs(self) -> Self {
        Self(self.0.abs())
    }

    /// Scales this duration by `rate` using `f64` rounding to the nearest nanosecond.
    #[inline]
    pub fn scale_f64(self, rate: f64) -> Self {
        Self((self.0 as f64 * rate).round() as i64)
    }
}

impl Add for RealDuration {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign for RealDuration {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl Sub for RealDuration {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl SubAssign for RealDuration {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl Neg for RealDuration {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl fmt::Display for RealDuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3}ms", self.as_millis_f64())
    }
}

/// Monotonic host clock timestamp in nanoseconds (e.g. `Instant`, `CLOCK_MONOTONIC`, `performance.now()`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostTime(pub i64);

impl HostTime {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self(nanos)
    }

    #[inline]
    pub const fn from_millis(millis: i64) -> Self {
        Self(millis.saturating_mul(NANOS_PER_MILLI))
    }

    #[inline]
    pub fn from_secs_f64(secs: f64) -> Self {
        Self((secs * NANOS_PER_SEC as f64).round() as i64)
    }

    #[inline]
    pub const fn as_nanos(self) -> i64 {
        self.0
    }

    #[inline]
    pub const fn duration_since(self, earlier: Self) -> RealDuration {
        RealDuration(self.0.saturating_sub(earlier.0))
    }
}

impl Add<RealDuration> for HostTime {
    type Output = Self;

    #[inline]
    fn add(self, rhs: RealDuration) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl Sub<HostTime> for HostTime {
    type Output = RealDuration;

    #[inline]
    fn sub(self, rhs: HostTime) -> Self::Output {
        RealDuration(self.0 - rhs.0)
    }
}

/// Exact rational musical beat position (`num / den`), always reduced with `den > 0`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Beat {
    pub num: i64,
    pub den: i64,
}

impl Default for Beat {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Beat {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Creates a reduced `Beat`, returning `None` if `den == 0`.
    pub fn try_new(num: i64, den: i64) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let mut n = num as i128;
        let mut d = den as i128;
        if d < 0 {
            n = -n;
            d = -d;
        }
        let g = gcd_i128(n.unsigned_abs(), d.unsigned_abs()) as i128;
        let n_red = n / g;
        let d_red = d / g;
        let num = i64::try_from(n_red).ok()?;
        let den = i64::try_from(d_red).ok()?;
        Some(Self { num, den })
    }

    /// Creates a reduced `Beat`. Panics if `den == 0`.
    pub fn new(num: i64, den: i64) -> Self {
        Self::try_new(num, den).expect("Beat denominator must be non-zero")
    }

    /// Converts an RPE-style `[whole, num, den]` triple into an exact `Beat`.
    /// Supports negative `whole` (e.g., `(-1, 1, 4)` == `-3/4` when `whole + num/den`, wait:
    /// standard RPE uses `whole + num / den`; both positive and negative values add `whole + num/den`).
    pub fn from_triple(whole: i64, num: i64, den: i64) -> Self {
        assert!(den != 0, "Beat triple denominator must be non-zero");
        let combined_num = (whole as i128) * (den as i128) + (num as i128);
        let d = den as i128;
        let (n, d) = if d < 0 {
            (-combined_num, -d)
        } else {
            (combined_num, d)
        };
        let g = gcd_i128(n.unsigned_abs(), d.unsigned_abs()) as i128;
        Self {
            num: i64::try_from(n / g).expect("Beat numerator overflow"),
            den: i64::try_from(d / g).expect("Beat denominator overflow"),
        }
    }

    #[inline]
    pub const fn from_whole(whole: i64) -> Self {
        Self { num: whole, den: 1 }
    }

    #[inline]
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    #[inline]
    pub fn floor_whole(self) -> i64 {
        self.num.div_euclid(self.den)
    }
}

impl Ord for Beat {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = (self.num as i128) * (other.den as i128);
        let rhs = (other.num as i128) * (self.den as i128);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Beat {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Add for Beat {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let g = gcd_i128(self.den as u128, rhs.den as u128) as i128;
        let lcm_den = (self.den as i128 / g) * (rhs.den as i128);
        let num =
            (self.num as i128) * (rhs.den as i128 / g) + (rhs.num as i128) * (self.den as i128 / g);
        reduce_i128(num, lcm_den)
    }
}

impl AddAssign for Beat {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Beat {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + (-rhs)
    }
}

impl SubAssign for Beat {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Beat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl fmt::Display for Beat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

#[inline]
pub(crate) fn gcd_i128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 { 1 } else { a }
}

#[inline]
fn reduce_i128(num: i128, den: i128) -> Beat {
    let (n, d) = if den < 0 { (-num, -den) } else { (num, den) };
    let g = gcd_i128(n.unsigned_abs(), d.unsigned_abs()) as i128;
    Beat {
        num: i64::try_from(n / g).expect("Beat numerator overflow"),
        den: i64::try_from(d / g).expect("Beat denominator overflow"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beat_rational_normalization_and_triples() {
        let a = Beat::from_triple(1, 1, 3);
        let b = Beat::from_triple(0, 2, 3);
        assert_eq!(a + b, Beat::from_whole(2));

        let c = Beat::new(6, -8);
        assert_eq!(c, Beat::new(-3, 4));
        assert!(Beat::new(-1, 2) < Beat::ZERO);
        assert!(Beat::new(1, 3) < Beat::new(1, 2));
    }

    #[test]
    fn negative_music_time_and_duration_arithmetic() {
        let pre = MusicTime::from_millis(-1500);
        let dur = RealDuration::from_millis(2000);
        assert_eq!(pre + dur, MusicTime::from_millis(500));
        assert_eq!(MusicTime::from_millis(500) - pre, dur);
    }
}
