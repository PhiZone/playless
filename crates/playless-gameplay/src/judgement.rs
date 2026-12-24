#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HitGrade {
    Perfect,
    Good,
    Miss,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct JudgementWindows {
    pub perfect_ms: f64,
    pub good_ms: f64,
    pub miss_ms: f64,
}

impl Default for JudgementWindows {
    fn default() -> Self {
        Self {
            perfect_ms: 45.0,
            good_ms: 90.0,
            miss_ms: 135.0,
        }
    }
}

impl JudgementWindows {
    #[inline]
    pub fn classify(&self, abs_error_ms: f64) -> Option<HitGrade> {
        if abs_error_ms <= self.perfect_ms {
            Some(HitGrade::Perfect)
        } else if abs_error_ms <= self.good_ms {
            Some(HitGrade::Good)
        } else if abs_error_ms <= self.miss_ms {
            Some(HitGrade::Miss)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScoreTracker {
    pub total_notes: u32,
    pub perfect: u32,
    pub good: u32,
    pub miss: u32,
    pub combo: u32,
    pub max_combo: u32,
}

impl ScoreTracker {
    pub fn new(total_notes: u32) -> Self {
        Self {
            total_notes,
            ..Default::default()
        }
    }

    pub fn record(&mut self, grade: HitGrade) {
        match grade {
            HitGrade::Perfect => {
                self.perfect += 1;
                self.combo += 1;
            }
            HitGrade::Good => {
                self.good += 1;
                self.combo += 1;
            }
            HitGrade::Miss => {
                self.miss += 1;
                self.combo = 0;
            }
        }
        self.max_combo = self.max_combo.max(self.combo);
    }

    pub fn accuracy(&self) -> f64 {
        let judged = self.perfect + self.good + self.miss;
        if judged == 0 {
            return 1.0;
        }
        (self.perfect as f64 + 0.65 * self.good as f64) / judged as f64
    }

    pub fn score_1m(&self) -> u32 {
        let total = self.total_notes.max(1) as f64;
        let acc_part = 900_000.0 * ((self.perfect as f64 + 0.65 * self.good as f64) / total);
        let combo_part = 100_000.0 * (self.max_combo as f64 / total);
        (acc_part + combo_part).round() as u32
    }
}
