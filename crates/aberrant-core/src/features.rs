//! Operations on numeric and timestamp features.

/// Signed log compression including the sign of negative zero.
#[must_use]
pub fn signed_log(x: f64) -> f64 {
    x.abs().ln_1p().copysign(x)
}

/// Mean of the observed values of a sparse feature. Divide each term before
/// subtracting so the difference of two extreme observations never appears.
#[must_use]
pub fn imputed_mean(old: f64, value: f64, next_count: u64) -> f64 {
    let n = next_count as f64;
    old + value / n - old / n
}

/// Fractional day, week and year from an already localized civil time.
/// Weekdays start at Monday zero. Gregorian day-of-year is zero based.
#[must_use]
pub fn phases(year: i32, month: usize, day: u32, weekday: u32, seconds: f64) -> Option<[f64; 3]> {
    const START: [u32; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    if !(1..=12).contains(&month) || weekday >= 7 || !(0.0..86400.0).contains(&seconds) {
        return None;
    }
    let start = START[month - 1];
    let days = START[month] - start + u32::from(leap && month == 2);
    if !(1..=days).contains(&day) {
        return None;
    }
    let yday = start + day - 1 + u32::from(leap && month > 2);
    let time = seconds / 86400.;
    Some([
        time,
        (f64::from(weekday) + time) / 7.,
        (f64::from(yday) + time) / if leap { 366. } else { 365. },
    ])
}

/// Angles use the same operation order as Python's `math` functions.
#[must_use]
pub fn cycle(phase: f64) -> (f64, f64) {
    let angle = std::f64::consts::TAU * phase;
    (angle.sin(), angle.cos())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn leap_centuries() {
        let phases_for = |year| phases(year, 3, 1, 1, 43200.).unwrap()[2];
        assert_eq!(phases_for(1900).to_bits(), (59.5_f64 / 365.).to_bits());
        assert_eq!(phases_for(2000).to_bits(), (60.5_f64 / 366.).to_bits());
        assert!(phases(1900, 13, 1, 0, 0.).is_none());
        assert!(phases(1900, 2, 29, 0, 0.).is_none());
        assert!(phases(2000, 2, 29, 0, 0.).is_some());
        assert!(phases(2000, 2, 30, 0, 0.).is_none());
        assert!(phases(2000, 4, 31, 0, 0.).is_none());
        assert!(phases(2000, 12, 31, 0, 0.).is_some());
    }
    #[test]
    fn log_and_mean() {
        assert_eq!(signed_log(-0.).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            imputed_mean(f64::MAX, -f64::MAX, 2).to_bits(),
            0.0_f64.to_bits()
        );
    }
}
