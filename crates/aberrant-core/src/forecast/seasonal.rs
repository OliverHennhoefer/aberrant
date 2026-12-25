//! Seasonal-naive rotation and additive Holt-Winters corrections.

use super::add;

/// Additive level, trend and seasonal state at a single seasonal phase.
#[derive(Clone, Copy, Debug)]
pub struct Components {
    /// Level at this origin.
    pub level: f64,
    /// Trend per step.
    pub trend: f64,
    /// Seasonal component at the observed phase.
    pub season: f64,
}

impl Components {
    /// Preview a step without changing the last issued forecast. When
    /// observations are missing only the level advances.
    ///
    /// # Errors
    /// Reject overflow before publishing any component.
    pub fn updated(self, value: Option<f64>, rates: (f64, f64, f64)) -> Result<Self, &'static str> {
        let base = add(self.level, self.trend)?;
        let Some(y) = value else {
            return Ok(Self {
                level: base,
                ..self
            });
        };
        let residual = add(y, -add(base, self.season)?)?;
        let correction = rates.0 * residual;
        Ok(Self {
            level: add(base, correction)?,
            trend: add(self.trend, rates.1 * correction)?,
            season: add(self.season, rates.2 * residual)?,
        })
    }
}

/// Convert the next seasonal offsets into the forecast after a step. An
/// empty trend parameter selects the seasonal-naive model.
///
/// # Errors
/// Reject non-finite intermediate or final forecast means.
pub fn project(offsets: &mut [f64], components: Option<(f64, f64)>) -> Result<(), &'static str> {
    if let Some((level, trend)) = components {
        for (i, season) in offsets.iter_mut().enumerate() {
            *season = add(add(level, (i + 1) as f64 * trend)?, *season)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_step_advances_level_without_learning() {
        let input = Components {
            level: 1.,
            trend: 0.5,
            season: 0.25,
        };
        let next = input.updated(None, (0.2, 0.1, 0.3)).unwrap();
        let mut offsets = [next.season, 0.];
        project(&mut offsets, Some((next.level, next.trend))).unwrap();
        assert_eq!(offsets, [2.25, 2.5]);
    }
}
