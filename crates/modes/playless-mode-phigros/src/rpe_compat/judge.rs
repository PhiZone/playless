use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

use playless_core::{Beat, Continuity, MusicTime};
use playless_gameplay::{SmoothedValue, TimingStats};
use playless_input::{KeyCode, PointerPhase, RawInputKind, TimestampedInput};
use playless_mode_api::{AudioTrigger, ViewportMetrics};
use serde::{Deserialize, Serialize};

use crate::rpe_compat::ir::{ChartNote, NoteKind, PhigrosChart};
use crate::rpe_compat::render::{
    LineWorldPose, PlayfieldLayout, evaluate_line_poses, evaluate_pose_chain,
};

pub use crate::rules::*;

/// Input timestamps have nanosecond resolution. Avoid rounding a boundary such
/// as 1.000 - 0.920 to the wrong side of an open window.
fn note_delta(hit: f64, sample: f64) -> f64 {
    ((hit - sample) * 1e9).round() / 1e9
}
fn default_rate() -> f64 {
    1.0
}

const DRAG_BISECT_MAX_PROBES: usize = 2048;
const DRAG_BISECT_MIN_DT: f64 = 1e-7;
pub const FAST_FORWARD_MUTE_REAL_LAG_SEC: f64 = 0.1;
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct NoteRuntimeState {
    pub phase: NotePhase,
    pub click_matched: bool,
    pub drag_marked: bool,
    pub flick_matched: bool,
    pub bad_at_sec: Option<f64>,
    pub hold_head_grade: Option<PhigrosGrade>,
    pub hold_head_delta_sec: f64,
    pub hold_last_inside_sec: f64,
    pub hold_outside_since: Option<f64>,
    pub hold_last_tick_beat: Option<f64>,
}

impl Default for NoteRuntimeState {
    fn default() -> Self {
        Self {
            phase: NotePhase::Pending,
            click_matched: false,
            drag_marked: false,
            flick_matched: false,
            bad_at_sec: None,
            hold_head_grade: None,
            hold_head_delta_sec: 0.0,
            hold_last_inside_sec: 0.0,
            hold_outside_since: None,
            hold_last_tick_beat: None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct AutoplayFxGuard {
    prev_sec: f64,
    playback_rate: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct FingerState {
    pos_px: [f32; 2],
    d1_wu: [f32; 2],
    last_time_sec: f64,
    host_ns: Option<i64>,
    stopped: bool,
    is_new_flick: bool,
}

impl FingerState {
    fn down(pos_px: [f32; 2], ev: &TimestampedInput) -> Self {
        Self {
            pos_px,
            d1_wu: [0.0; 2],
            last_time_sec: ev.music_time.as_secs_f64(),
            host_ns: Some(ev.host_time.as_nanos()),
            stopped: true,
            is_new_flick: false,
        }
    }

    /// Official Phigros (`cv51580017`) flick kinematics:
    /// - A stroke starting from `stopped` or turning (`projected < u`) sets `is_new_flick`
    ///   when `v >= 5u`, otherwise resets `is_new_flick = false` and `stopped = true`.
    /// - Continuing the same stroke (`!stopped && projected >= u`) preserves `is_new_flick`
    ///   so an unconsumed swipe can still match once it enters a Flick's time/space window,
    ///   while a consumed swipe (`is_new_flick == false`) cannot match a second Flick.
    fn motion(
        &mut self,
        pos: [f32; 2],
        ev: &TimestampedInput,
        rate: f64,
        wu: f32,
        dpi: f32,
    ) -> bool {
        let t = ev.music_time.as_secs_f64();
        let host = ev.host_time.as_nanos();
        let mut dt = self
            .host_ns
            .filter(|&prev| host > prev)
            .map(|prev| host.saturating_sub(prev) as f64 * 1e-9)
            .unwrap_or_else(|| (t - self.last_time_sec) / rate);
        let d0 = self.d1_wu;
        let d1 = [
            (pos[0] - self.pos_px[0]) / wu,
            (pos[1] - self.pos_px[1]) / wu,
        ];
        self.last_time_sec = t;
        self.host_ns = Some(host);
        self.pos_px = pos;
        if dt <= 0.0 {
            return self.is_new_flick;
        }
        // OSes usually omit stationary samples. After two silent 60 Hz samples
        // the previous stroke is over. Do not average the next move over the dwell.
        if dt > 2.0 / 60.0 + 1e-6 {
            self.stopped = true;
            self.is_new_flick = false;
            dt = 1.0 / 60.0;
        }
        self.d1_wu = d1;
        let len = d0[0].hypot(d0[1]);
        let u = 0.06 * dpi as f64 / 380.0;
        let projected = if len > 0.1 {
            ((d0[0] * d1[0] + d0[1] * d1[1]) / len) as f64 / (60.0 * dt)
        } else {
            0.0
        };
        if self.stopped || projected < u {
            if (d1[0].hypot(d1[1]) as f64) >= 5.0 * u * 60.0 * dt {
                self.is_new_flick = true;
                self.stopped = false;
            } else {
                self.is_new_flick = false;
                self.stopped = true;
            }
        }
        self.is_new_flick
    }

    fn expire_if_stationary(&mut self, now_sec: f64, rate: f64) {
        if (now_sec - self.last_time_sec) / rate > 2.0 / 60.0 + 1e-6 {
            self.stopped = true;
            self.is_new_flick = false;
            self.d1_wu = [0.0; 2];
        }
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct JudgementRecord {
    pub note_idx: usize,
    pub judged_at_sec: f64,
    pub grade: PhigrosGrade,
    pub delta_ms: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JudgeEngine {
    pub autoplay: bool,
    pub emit_autoplay_hitsounds: bool,
    pub profile: JudgementProfile,
    pub dpi: f32,
    pub states: Vec<NoteRuntimeState>,
    pub perfect: u32,
    pub good: u32,
    pub bad: u32,
    pub miss: u32,
    pub early_good: u32,
    pub late_good: u32,
    pub combo: u32,
    pub max_combo: u32,
    pub display_score: SmoothedValue,
    pub display_std_dev_ms: SmoothedValue,
    pub last_now_sec: f64,
    /// Judgement-domain clock (same domain as input timestamps) reached by the previous step.
    #[serde(default)]
    pub last_judge_sec: f64,
    /// Playback rate of the latest step; hit windows are real-time and scale with it.
    #[serde(default = "default_rate")]
    pub rate: f64,
    /// Previous sample/tick time while at least one contact was active (for Drag sweeping).
    #[serde(default)]
    last_contact_sec: Option<f64>,
    suppress_hit_effects_through_sec: Option<f64>,
    pub hit_effects: Vec<ActiveHitEffect>,
    fingers: BTreeMap<u64, FingerState>,
    blocked_fingers: BTreeSet<u64>,
    down_keys: BTreeSet<KeyCode>,
    timing_stats: TimingStats,
    judgement_log: Vec<JudgementRecord>,
    #[serde(skip)]
    first_unresolved: usize,
}

impl JudgeEngine {
    pub fn new(chart: &PhigrosChart, autoplay: bool, profile: JudgementProfile, dpi: f32) -> Self {
        let initial_score = if chart.hittable_count == 0 {
            1_000_000.0
        } else {
            0.0
        };
        Self {
            autoplay,
            emit_autoplay_hitsounds: true,
            profile,
            dpi: dpi.max(72.0),
            states: vec![NoteRuntimeState::default(); chart.notes.len()],
            perfect: 0,
            good: 0,
            bad: 0,
            miss: 0,
            early_good: 0,
            late_good: 0,
            combo: 0,
            max_combo: 0,
            display_score: SmoothedValue::new(initial_score, 50.0),
            display_std_dev_ms: SmoothedValue::new(0.0, 50.0),
            last_now_sec: 0.0,
            last_judge_sec: 0.0,
            rate: 1.0,
            last_contact_sec: None,
            suppress_hit_effects_through_sec: None,
            hit_effects: Vec::new(),
            fingers: BTreeMap::new(),
            blocked_fingers: BTreeSet::new(),
            down_keys: BTreeSet::new(),
            timing_stats: TimingStats::new(),
            judgement_log: Vec::new(),
            first_unresolved: 0,
        }
    }

    /// Converts a real-time duration (what the player experiences) into chart seconds at the
    /// current playback rate, so hit windows stay constant in real time under speed changes.
    #[inline]
    fn real_to_chart(&self, real_sec: f64) -> f64 {
        real_sec * self.rate
    }

    /// `(perfect, good, bad, drag, flick)` half-windows in **chart** seconds at the current rate.
    pub fn windows(&self) -> (f64, f64, f64, f64, f64) {
        let (p, g, b, d, f) = self.profile.windows();
        let r = self.rate;
        (p * r, g * r, b * r, d * r, f * r)
    }

    pub fn score(&self, total_hittable: u32) -> u32 {
        if total_hittable == 0 {
            return 1_000_000;
        }
        let n = total_hittable as f64;
        let raw = (900_000.0 * self.perfect as f64
            + 585_000.0 * self.good as f64
            + 100_000.0 * self.max_combo as f64)
            / n;
        raw.round().clamp(0.0, 1_000_000.0) as u32
    }

    pub fn accuracy(&self) -> f64 {
        let judged = self.perfect + self.good + self.bad + self.miss;
        if judged == 0 {
            1.0
        } else {
            (self.perfect as f64 + 0.65 * self.good as f64) / judged as f64
        }
    }

    pub fn fc_ap_status(&self) -> FcApStatus {
        if self.bad + self.miss > 0 {
            FcApStatus::None
        } else if self.good > 0 {
            FcApStatus::FullCombo
        } else {
            FcApStatus::AllPerfect
        }
    }

    pub fn result_rank(&self, total_hittable: u32) -> ResultRank {
        let score = self.score(total_hittable);
        if score == 1_000_000 {
            return ResultRank::Phi;
        }
        if self.fc_ap_status() == FcApStatus::FullCombo {
            return ResultRank::Fc;
        }
        match score {
            960_000..=u32::MAX => ResultRank::V,
            920_000..=959_999 => ResultRank::S,
            880_000..=919_999 => ResultRank::A,
            820_000..=879_999 => ResultRank::B,
            700_000..=819_999 => ResultRank::C,
            _ => ResultRank::F,
        }
    }

    pub fn play_result(&self, chart: &PhigrosChart) -> PhigrosPlayResult {
        PhigrosPlayResult {
            rank: self.result_rank(chart.hittable_count),
            score: self.score(chart.hittable_count),
            accuracy: self.accuracy(),
            std_dev_ms: self.std_dev_ms(),
            combo: self.combo,
            max_combo: self.max_combo,
            perfect: self.perfect,
            good: self.good,
            early_good: self.early_good,
            late_good: self.late_good,
            bad: self.bad,
            miss: self.miss,
            fc_ap_status: self.fc_ap_status(),
            autoplay: self.autoplay,
            challenge_mode: self.profile.kind == JudgementProfileKind::Challenge,
        }
    }

    #[inline]
    pub fn std_dev_ms(&self) -> f64 {
        self.timing_stats.std_dev_ms()
    }

    #[inline]
    pub fn display_score(&self) -> f64 {
        self.display_score.value()
    }

    pub fn display_score_u32(&self) -> u32 {
        (self.display_score().round() as u32).min(1_000_000)
    }

    #[inline]
    pub fn display_std_dev_ms(&self) -> f64 {
        self.display_std_dev_ms.value()
    }

    /// Stateless deterministic evaluation at `now_sec` (used for scrubbing & offline rendering).
    /// Produces bit-identical scores, states, and hit effects regardless of seek order.
    pub fn evaluate_autoplay_at(
        &mut self,
        chart: &PhigrosChart,
        now_sec: f64,
        _viewport: ViewportMetrics,
        layout: &PlayfieldLayout,
        flip: ChartFlip,
    ) {
        self.evaluate_autoplay_state_at(chart, now_sec, layout, flip, None);
        self.display_score
            .snap(self.score(chart.hittable_count) as f64);
        self.display_std_dev_ms.snap(0.0);
    }

    fn evaluate_autoplay_state_at(
        &mut self,
        chart: &PhigrosChart,
        now_sec: f64,
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        guard: Option<AutoplayFxGuard>,
    ) {
        self.reset_counters(chart.notes.len());
        self.last_now_sec = now_sec;
        self.hit_effects.clear();

        // The offline/scrubbing path (`guard == None`) intentionally ignores all streaming
        // state so `evaluate_autoplay_at` stays a pure function of `now_sec`.
        let mute_floor = self.suppress_hit_effects_through_sec;
        let allow_fx = |spawn_sec: f64| -> bool {
            let Some(g) = guard else {
                return true;
            };
            if mute_floor.is_some_and(|floor| spawn_sec <= floor) {
                return false;
            }
            if spawn_sec > g.prev_sec
                && spawn_sec <= now_sec
                && (now_sec - spawn_sec) / g.playback_rate.max(0.05)
                    >= FAST_FORWARD_MUTE_REAL_LAG_SEC
            {
                return false;
            }
            true
        };

        let poses = evaluate_line_poses(chart, now_sec, layout, flip);
        let mut hold_ranges: Vec<(usize, f64)> = Vec::new();

        for (i, note) in chart.notes.iter().enumerate() {
            if note.is_fake {
                continue;
            }
            if note.kind == NoteKind::Hold {
                if now_sec >= note.hit_time_sec && note.end_time_sec > now_sec - HIT_EFFECT_LIFETIME
                {
                    hold_ranges.push((i, note.hit_time_sec));
                }
                if now_sec >= note.end_time_sec {
                    self.states[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                    self.perfect += 1;
                    self.combo += 1;
                    self.max_combo = self.max_combo.max(self.combo);
                } else if now_sec >= note.hit_time_sec {
                    self.states[i].phase = NotePhase::Holding;
                    self.states[i].hold_head_grade = Some(PhigrosGrade::Perfect);
                }
            } else if now_sec >= note.hit_time_sec {
                self.states[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                self.perfect += 1;
                self.combo += 1;
                self.max_combo = self.max_combo.max(self.combo);

                let age = now_sec - note.hit_time_sec;
                if (0.0..=HIT_EFFECT_LIFETIME).contains(&age) && allow_fx(note.hit_time_sec) {
                    let note_poses = if (now_sec - note.hit_time_sec).abs() < 1e-4 {
                        None
                    } else {
                        Some(evaluate_line_poses(chart, note.hit_time_sec, layout, flip))
                    };
                    let line_pose =
                        &note_poses.as_deref().unwrap_or(&poses)[note.line_index as usize];
                    let world_pos_px = compute_note_hit_pos(chart, note, line_pose, layout, flip);
                    self.hit_effects.push(ActiveHitEffect {
                        note_id: note.id,
                        spawn_sec: note.hit_time_sec,
                        world_pos_px,
                        rot_rad: line_pose.rot_rad,
                        is_good: false,
                        tint_override: chart.extras.hit_effect_tint_of(note.id),
                        seed: fx_seed(note.id, 0),
                        z_index: chart.extras.z_index_hit_effects_of(note.id).unwrap_or(7.0),
                    });
                }
            }
        }

        // Deterministic head + half-beat tick hit effects for Holds that overlap the recent window.
        for (idx, start_sec) in hold_ranges {
            let note = &chart.notes[idx];
            let fx_z = chart.extras.z_index_hit_effects_of(note.id).unwrap_or(7.0);
            let head_age = now_sec - start_sec;
            if head_age <= HIT_EFFECT_LIFETIME && allow_fx(start_sec) {
                let head_poses = evaluate_line_poses(chart, start_sec, layout, flip);
                let head_pose = &head_poses[note.line_index as usize];
                let pos = compute_note_hit_pos(chart, note, head_pose, layout, flip);
                self.hit_effects.push(ActiveHitEffect {
                    note_id: note.id,
                    spawn_sec: start_sec,
                    world_pos_px: pos,
                    rot_rad: head_pose.rot_rad,
                    is_good: false,
                    tint_override: chart.extras.hit_effect_tint_of(note.id),
                    seed: fx_seed(note.id, 0),
                    z_index: fx_z,
                });
            }

            let line = &chart.lines[note.line_index as usize];
            let timeline = &line.line_timeline;
            let start_beat =
                timeline.beat_at(MusicTime::from_secs_f64(start_sec), Continuity::Right);
            let recent_beat = timeline.beat_at(
                MusicTime::from_secs_f64(now_sec - HIT_EFFECT_LIFETIME),
                Continuity::Left,
            );
            let first_k =
                (((recent_beat.as_f64() - start_beat.as_f64()) * 2.0).floor() as i64 - 1).max(1);
            let mut k = first_k;
            let mut emitted_ticks = 0_u32;
            loop {
                let tick_beat = start_beat + Beat::new(k, 2);
                let tick_sec = timeline.beat_to_time(tick_beat).as_secs_f64();
                if tick_sec > now_sec || tick_sec >= note.end_time_sec {
                    break;
                }
                let tick_age = now_sec - tick_sec;
                if (0.0..=HIT_EFFECT_LIFETIME).contains(&tick_age) && allow_fx(tick_sec) {
                    let tick_poses = evaluate_line_poses(chart, tick_sec, layout, flip);
                    let tick_pose = &tick_poses[note.line_index as usize];
                    let pos = compute_note_hit_pos(chart, note, tick_pose, layout, flip);
                    self.hit_effects.push(ActiveHitEffect {
                        note_id: note.id,
                        spawn_sec: tick_sec,
                        world_pos_px: pos,
                        rot_rad: tick_pose.rot_rad,
                        is_good: false,
                        tint_override: chart.extras.hit_effect_tint_of(note.id),
                        seed: fx_seed(note.id, k as u32),
                        z_index: fx_z,
                    });
                    emitted_ticks += 1;
                }
                k += 1;
                if emitted_ticks >= 2048 {
                    break;
                }
            }
        }
    }

    pub fn suppress_hit_effects_through(&mut self, sec: f64) {
        self.suppress_hit_effects_through_sec = Some(sec);
    }

    pub fn clear_active_inputs(&mut self) {
        self.fingers.clear();
        self.blocked_fingers.clear();
        self.down_keys.clear();
        self.last_contact_sec = None;
    }

    /// Finalizes all live holds and unjudged notes with `hit_time_sec <= end_sec` at audio end,
    /// mirroring PhiZone Player's `JudgmentHandler.flush(song.duration)`.
    pub fn flush_at_end(&mut self, chart: &PhigrosChart, end_sec: f64) {
        self.clear_active_inputs();
        for (idx, note) in chart.notes.iter().enumerate() {
            if note.is_fake {
                continue;
            }
            match self.states[idx].phase {
                NotePhase::Holding => {
                    let grade = self.states[idx]
                        .hold_head_grade
                        .unwrap_or(PhigrosGrade::Perfect);
                    let head_dt = -self.states[idx].hold_head_delta_sec;
                    let delta_ms = self.states[idx].hold_head_delta_sec * 1000.0;
                    self.timing_stats.record_ms(delta_ms);
                    self.states[idx].phase = NotePhase::Completed(grade);
                    self.judgement_log.push(JudgementRecord {
                        note_idx: idx,
                        judged_at_sec: end_sec,
                        grade,
                        delta_ms: Some(delta_ms),
                    });
                    match grade {
                        PhigrosGrade::Perfect => {
                            self.perfect += 1;
                            self.combo += 1;
                        }
                        PhigrosGrade::Good => {
                            self.good += 1;
                            if head_dt > 0.0 {
                                self.early_good += 1;
                            } else {
                                self.late_good += 1;
                            }
                            self.combo += 1;
                        }
                        _ => {}
                    }
                    self.max_combo = self.max_combo.max(self.combo);
                }
                NotePhase::Pending if note.hit_time_sec <= end_sec => {
                    self.commit_miss(idx, end_sec);
                }
                _ => {}
            }
        }
        self.display_score
            .set_target(self.score(chart.hittable_count) as f64);
        self.display_std_dev_ms
            .set_target(self.timing_stats.std_dev_ms());
    }

    /// Advances hit effect decay and HUD score/std-dev smoothing during the 1-second outro.
    pub fn tick_outro(
        &mut self,
        now_sec: f64,
        frame_dt: f64,
        playback_rate: f64,
        total_hittable: u32,
    ) {
        self.last_now_sec = now_sec;
        self.hit_effects.retain(|fx| {
            let age = now_sec - fx.spawn_sec;
            (0.0..=HIT_EFFECT_LIFETIME + 0.05).contains(&age)
        });
        self.display_score
            .set_target(self.score(total_hittable) as f64);
        self.display_score.advance(frame_dt, playback_rate);
        self.display_std_dev_ms
            .set_target(self.timing_stats.std_dev_ms());
        self.display_std_dev_ms.advance(frame_dt, playback_rate);
    }

    /// Rewinds or fast-forwards judgement state cleanly on timeline seek while
    /// preserving earlier manual hits before `target_sec`.
    pub fn on_seek(&mut self, chart: &PhigrosChart, target_sec: f64) {
        self.on_seek_at(chart, target_sec, target_sec);
    }

    /// Seek with separate render (`target_sec`) and judgement (`judge_target_sec`) clocks.
    /// Effects and autoplay state are chart/render domain; the manual judgement history is
    /// in the input domain.
    pub fn on_seek_at(&mut self, chart: &PhigrosChart, target_sec: f64, judge_target_sec: f64) {
        self.suppress_hit_effects_through_sec = Some(target_sec);
        self.clear_active_inputs();
        self.hit_effects.clear();
        self.last_now_sec = target_sec;
        self.last_judge_sec = judge_target_sec;
        self.first_unresolved = 0;

        if self.autoplay {
            self.reset_counters(chart.notes.len());
            self.last_now_sec = target_sec;
            for (i, note) in chart.notes.iter().enumerate() {
                if note.is_fake {
                    continue;
                }
                if note.kind == NoteKind::Hold {
                    if target_sec >= note.end_time_sec {
                        self.states[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                        self.perfect += 1;
                        self.combo += 1;
                        self.max_combo = self.max_combo.max(self.combo);
                    } else if target_sec >= note.hit_time_sec {
                        self.states[i].phase = NotePhase::Holding;
                        self.states[i].hold_head_grade = Some(PhigrosGrade::Perfect);
                    }
                } else if target_sec >= note.hit_time_sec {
                    self.states[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                    self.perfect += 1;
                    self.combo += 1;
                    self.max_combo = self.max_combo.max(self.combo);
                }
            }
            self.display_score
                .snap(self.score(chart.hittable_count) as f64);
            self.display_std_dev_ms.snap(0.0);
            return;
        }

        // 1. Keep only judgements completed at or before `target_sec`.
        self.judgement_log
            .retain(|rec| rec.judged_at_sec <= judge_target_sec && rec.note_idx < chart.notes.len());

        // 2. Rebuild note states cleanly from retained history (unjudging future notes & holds).
        if self.states.len() != chart.notes.len() {
            self.states = vec![NoteRuntimeState::default(); chart.notes.len()];
        } else {
            self.states.fill(NoteRuntimeState::default());
        }
        for rec in &self.judgement_log {
            self.states[rec.note_idx].phase = NotePhase::Completed(rec.grade);
            if rec.grade == PhigrosGrade::Bad {
                self.states[rec.note_idx].bad_at_sec = Some(rec.judged_at_sec);
            }
        }

        // 3. When seeking forward past untouched notes, mark them Missed silently.
        let (_, g_win, _, drag_win, f_win) = self.windows();
        for (idx, note) in chart.notes.iter().enumerate() {
            if note.is_fake || self.states[idx].phase != NotePhase::Pending {
                continue;
            }
            let miss_win = match note.kind {
                NoteKind::Tap | NoteKind::Hold => g_win,
                NoteKind::Drag => drag_win,
                NoteKind::Flick => f_win,
            };
            let miss_at = note.hit_time_sec + miss_win;
            if miss_at < judge_target_sec {
                self.states[idx].phase = NotePhase::Completed(PhigrosGrade::Miss);
                self.judgement_log.push(JudgementRecord {
                    note_idx: idx,
                    judged_at_sec: miss_at,
                    grade: PhigrosGrade::Miss,
                    delta_ms: None,
                });
            }
        }

        self.judgement_log
            .sort_by(|a, b| a.judged_at_sec.total_cmp(&b.judged_at_sec));

        // 4. Recompute counters, combo, max_combo, and timing statistics from the log.
        self.perfect = 0;
        self.good = 0;
        self.bad = 0;
        self.miss = 0;
        self.early_good = 0;
        self.late_good = 0;
        self.combo = 0;
        self.max_combo = 0;
        self.timing_stats.reset();

        for rec in &self.judgement_log {
            match rec.grade {
                PhigrosGrade::Perfect => {
                    self.perfect += 1;
                    self.combo += 1;
                }
                PhigrosGrade::Good => {
                    self.good += 1;
                    if rec.delta_ms.is_some_and(|d| d < 0.0) {
                        self.early_good += 1;
                    } else {
                        self.late_good += 1;
                    }
                    self.combo += 1;
                }
                PhigrosGrade::Bad => {
                    self.bad += 1;
                    self.combo = 0;
                }
                PhigrosGrade::Miss => {
                    self.miss += 1;
                    self.combo = 0;
                }
            }
            self.max_combo = self.max_combo.max(self.combo);
            if let Some(d_ms) = rec.delta_ms {
                self.timing_stats.record_ms(d_ms);
            }
        }

        self.display_score
            .snap(self.score(chart.hittable_count) as f64);
        self.display_std_dev_ms.snap(self.timing_stats.std_dev_ms());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        chart: &PhigrosChart,
        now_sec: f64,
        judge_sec: f64,
        playback_rate: f64,
        inputs: &[TimestampedInput],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        loaded_custom_hitsounds: &HashSet<u32>,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        let prev_sec = self.last_now_sec;
        let prev_judge_sec = self.last_judge_sec;
        self.last_judge_sec = judge_sec;
        self.rate = playback_rate.max(0.05);
        let frame_dt = (now_sec - prev_sec).max(0.0);
        self.profile
            .record_frame_dt(frame_dt / playback_rate.max(0.05));

        if self.autoplay {
            if now_sec < prev_sec {
                // Direct backward step without `on_seek`: do not resurrect trailing effects.
                self.suppress_hit_effects_through_sec = Some(now_sec);
            }
            // Emit sample-accurate scheduled hitsounds for notes crossed in (prev_sec, now_sec],
            // muting any notes more than 100ms behind in real time (e.g. fast-forward jumps).
            // Disabled when the host/session drives lookahead scheduling directly on raw audio time.
            if self.emit_autoplay_hitsounds && now_sec >= prev_sec {
                let rate = playback_rate.max(0.05);
                let range_start = if prev_sec == 0.0 && now_sec == 0.0 {
                    -1e-6
                } else {
                    prev_sec
                };
                for note in &chart.notes {
                    if !note.is_fake
                        && note.hit_time_sec > range_start
                        && note.hit_time_sec <= now_sec
                    {
                        let real_lag_sec = (now_sec - note.hit_time_sec) / rate;
                        if (0.0..FAST_FORWARD_MUTE_REAL_LAG_SEC).contains(&real_lag_sec) {
                            audio_out.push(AudioTrigger::PlayHitsound {
                                id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
                                gain: 0.75,
                                at_music_time: Some(MusicTime::from_secs_f64(note.hit_time_sec)),
                            });
                        }
                    }
                }
            }
            self.evaluate_autoplay_state_at(
                chart,
                now_sec,
                layout,
                flip,
                Some(AutoplayFxGuard {
                    prev_sec,
                    playback_rate,
                }),
            );
            let target_score = self.score(chart.hittable_count) as f64;
            self.display_score.set_target(target_score);
            self.display_score.advance(frame_dt, playback_rate);
            self.display_std_dev_ms.set_target(0.0);
            self.display_std_dev_ms.advance(frame_dt, playback_rate);
            return;
        }

        if now_sec < prev_sec {
            self.hit_effects.clear();
        }
        if judge_sec < prev_judge_sec {
            self.clear_active_inputs();
        }
        self.last_now_sec = now_sec;
        // InputPipeline and PLRP both preserve hardware order within a timestamp.
        // Resolve each sample before a later move or lift can overwrite it.
        // Manual judgement advances on the input-domain clock only: every sample is
        // `<= judge_sec`, so no tick can run ahead of an input that is still in flight.
        let mut cursor = prev_judge_sec.min(judge_sec);
        let rate = playback_rate.max(0.05);
        for sample in
            inputs.chunk_by(|a, b| a.music_time == b.music_time && a.host_time == b.host_time)
        {
            let t = sample[0].music_time.as_secs_f64();
            self.advance_contacts(
                chart,
                cursor,
                // Inputs take priority over the stationary tick at the same instant.
                t - 1e-9,
                rate,
                layout,
                flip,
                loaded_custom_hitsounds,
                audio_out,
            );
            self.judge_sample(
                chart,
                t,
                rate,
                sample,
                layout,
                flip,
                loaded_custom_hitsounds,
                audio_out,
            );
            cursor = cursor.max(t);
        }
        self.advance_contacts(
            chart,
            cursor,
            judge_sec,
            rate,
            layout,
            flip,
            loaded_custom_hitsounds,
            audio_out,
        );
        self.hit_effects
            .retain(|fx| now_sec - fx.spawn_sec <= HIT_EFFECT_LIFETIME + 0.05);

        let target_score = self.score(chart.hittable_count) as f64;
        self.display_score.set_target(target_score);
        self.display_score.advance(frame_dt, playback_rate);
        self.display_std_dev_ms
            .set_target(self.timing_stats.std_dev_ms());
        self.display_std_dev_ms.advance(frame_dt, playback_rate);
    }

    fn reset_counters(&mut self, note_count: usize) {
        self.first_unresolved = 0;
        if self.states.len() != note_count {
            self.states = vec![NoteRuntimeState::default(); note_count];
        } else {
            self.states.fill(NoteRuntimeState::default());
        }
        self.perfect = 0;
        self.good = 0;
        self.bad = 0;
        self.miss = 0;
        self.early_good = 0;
        self.late_good = 0;
        self.combo = 0;
        self.max_combo = 0;
        self.timing_stats.reset();
        self.judgement_log.clear();
        // Callers handle display snapping (`evaluate_autoplay_at` / `on_seek`) or smoothing
        // (`step` autoplay); resetting display values here would erase per-frame smoothing progress.
    }

    /// Keep following moving lines even when the platform sends no stationary
    /// events. Use the same chart-time grid in live play, replay and seek.
    #[allow(clippy::too_many_arguments)]
    fn advance_contacts(
        &mut self,
        chart: &PhigrosChart,
        from: f64,
        to: f64,
        rate: f64,
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        loaded: &HashSet<u32>,
        audio: &mut Vec<AudioTrigger>,
    ) {
        // Use absolute ticks so frame boundaries never add samples. Idle gaps
        // with no active notes can be skipped, including the song intro.
        const HZ: f64 = 120.0;
        // Count ticks rounded to the same nanosecond clock as MusicTime.
        let tick_at = |time: f64| ((time + 0.5e-9) * HZ).floor() as i64;
        let mut first = tick_at(from) + 1;
        let end = tick_at(to.min(chart.duration_sec));
        if first > end {
            return;
        }
        if self.fingers.is_empty() && self.down_keys.is_empty() {
            let Some(note) = chart.notes.get(self.first_unresolved) else {
                return;
            };
            first = first.max(((note.hit_time_sec - 0.3) * HZ).floor() as i64);
        }
        for i in first..=end {
            let t = MusicTime::from_secs_f64(i as f64 / HZ).as_secs_f64();
            self.judge_sample(chart, t, rate, &[], layout, flip, loaded, audio);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn judge_sample(
        &mut self,
        chart: &PhigrosChart,
        t: f64,
        rate: f64,
        sample: &[TimestampedInput],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        loaded: &HashSet<u32>,
        audio: &mut Vec<AudioTrigger>,
    ) {
        // Sweep pending Drags over `(prev_t, t)` using the contacts that remained active
        // between the previous sample/tick and this one (before applying events at `t`).
        if let Some(prev_t) = self.last_contact_sec
            && t > prev_t
            && !self.fingers.is_empty()
            && self.down_keys.is_empty()
        {
            self.sweep_drags_in_interval(chart, prev_t, t, layout, flip);
        }
        if sample.is_empty() {
            for st in self.fingers.values_mut() {
                st.expire_if_stationary(t, rate);
            }
        }
        let mut clicks = Vec::new();
        let mut flicks = Vec::new();
        let mut lifts = Vec::new();
        let wu = layout.world_unit_px.max(1.0);
        for (i, ev) in sample.iter().enumerate() {
            match ev.kind {
                RawInputKind::Pointer {
                    id, phase, pos_px, ..
                } => match phase {
                    PointerPhase::Down => {
                        self.blocked_fingers.remove(&id.0);
                        self.fingers.insert(id.0, FingerState::down(pos_px, ev));
                        clicks.push(Some((id.0, pos_px)));
                    }
                    PointerPhase::Move => {
                        // A coalesced report with duplicate timestamps has one endpoint.
                        if sample[i + 1..].iter().any(|later| {
                            matches!(
                                later.kind,
                                RawInputKind::Pointer {
                                    id: next,
                                    phase: PointerPhase::Move | PointerPhase::Up,
                                    ..
                                } if next == id
                            )
                        }) {
                            continue;
                        }
                        if let Some(st) = self.fingers.get_mut(&id.0)
                            && st.motion(pos_px, ev, rate, wu, self.dpi)
                        {
                            flicks.push(Some((id.0, pos_px)));
                        }
                    }
                    PointerPhase::Up => {
                        if let Some(st) = self.fingers.get_mut(&id.0)
                            && (pos_px[0] != st.pos_px[0] || pos_px[1] != st.pos_px[1])
                            && st.motion(pos_px, ev, rate, wu, self.dpi)
                        {
                            flicks.push(Some((id.0, pos_px)));
                        }
                        lifts.push(id.0);
                    }
                    PointerPhase::Cancel => {
                        self.fingers.remove(&id.0);
                        self.blocked_fingers.remove(&id.0);
                    }
                },
                RawInputKind::Key { code, pressed } => {
                    if pressed {
                        if self.down_keys.insert(code) {
                            clicks.push(None);
                            flicks.push(None);
                        }
                    } else {
                        self.down_keys.remove(&code);
                    }
                }
            }
        }
        self.update_noise_blocks(chart, t, layout);
        let poses = evaluate_line_poses(chart, t, layout, flip);
        let (p, g, b, _, f) = self.windows();
        for click in clicks {
            if click.is_none_or(|(id, _)| {
                self.fingers.contains_key(&id) && !self.blocked_fingers.contains(&id)
            }) {
                self.check_note(
                    chart,
                    &poses,
                    layout,
                    flip,
                    t,
                    click.map(|(_, pos)| pos),
                    (p, g, b),
                );
            }
        }
        for flick in flicks {
            if flick.is_none_or(|(id, _)| {
                self.fingers.contains_key(&id) && !self.blocked_fingers.contains(&id)
            }) && self.check_flick(chart, &poses, layout, flip, t, flick.map(|(_, pos)| pos), f)
                && let Some((id, _)) = flick
                && let Some(st) = self.fingers.get_mut(&id)
            {
                st.is_new_flick = false;
            }
        }
        for id in lifts {
            self.fingers.remove(&id);
            self.blocked_fingers.remove(&id);
        }
        let contacts: Vec<_> = self
            .fingers
            .iter()
            .filter(|(id, _)| !self.blocked_fingers.contains(id))
            .map(|(_, st)| st.pos_px)
            .collect();
        self.resolve_notes(
            chart,
            &poses,
            layout,
            flip,
            t,
            &contacts,
            !self.down_keys.is_empty(),
            loaded,
            audio,
        );
        self.last_contact_sec = if !self.fingers.is_empty() || !self.down_keys.is_empty() {
            Some(t)
        } else {
            None
        };
    }

    /// Lipschitz upper-bound branch-and-bound sweep for active Drags over `(prev_t, cur_t)`.
    fn sweep_drags_in_interval(
        &mut self,
        chart: &PhigrosChart,
        prev_t: f64,
        cur_t: f64,
        layout: &PlayfieldLayout,
        flip: ChartFlip,
    ) {
        let (_, _, _, drag_win, _) = self.windows();
        let wu = layout.world_unit_px.max(1.0);
        let mut contacts: Option<Vec<[f32; 2]>> = None;
        let mut chain_buf: Vec<usize> = Vec::new();
        let mut bps_buf: Vec<f64> = Vec::new();
        let mut queue: VecDeque<(f64, f64)> = VecDeque::new();

        for idx in self.first_unresolved..chart.notes.len() {
            let note = &chart.notes[idx];
            if note.hit_time_sec - drag_win > cur_t + 1e-9 {
                break;
            }
            if note.is_fake
                || note.kind != NoteKind::Drag
                || self.states[idx].drag_marked
                || self.states[idx].phase != NotePhase::Pending
            {
                continue;
            }
            let lo = prev_t.max(note.hit_time_sec - drag_win);
            let hi = cur_t.min(note.hit_time_sec + drag_win);
            if hi <= lo {
                continue;
            }
            let fingers = contacts.get_or_insert_with(|| {
                self.fingers
                    .iter()
                    .filter(|(id, _)| !self.blocked_fingers.contains(id))
                    .map(|(_, st)| st.pos_px)
                    .collect()
            });
            if fingers.is_empty() {
                return;
            }
            if drag_sweeps_hit(
                chart,
                note,
                prev_t,
                cur_t,
                lo,
                hi,
                drag_win,
                fingers,
                layout,
                wu,
                flip,
                &mut chain_buf,
                &mut bps_buf,
                &mut queue,
            ) {
                self.states[idx].drag_marked = true;
            }
        }
    }

    /// Official v4.0.1.2 `CheckBlocks()` noise block shielding (`cv51580017`).
    fn update_noise_blocks(
        &mut self,
        chart: &PhigrosChart,
        now_sec: f64,
        layout: &PlayfieldLayout,
    ) {
        if chart.noise_blocks.is_empty() {
            self.blocked_fingers.clear();
            return;
        }
        let h_wu = (layout.pf_h / layout.world_unit_px.max(1.0)) as f64;
        self.blocked_fingers
            .retain(|id| self.fingers.contains_key(id));

        for (&fid, st) in &self.fingers {
            if self.blocked_fingers.contains(&fid) {
                continue;
            }
            let fx = (st.pos_px[0] - layout.pf_center_x) / layout.world_unit_px.max(1.0);
            let fy = (st.pos_px[1] - layout.pf_center_y) / layout.world_unit_px.max(1.0);

            let mut norm_hit = false;
            let mut sub_count = 0_u32;
            let mut norm_adj = false;
            let mut sub_adj = 0_u32;

            for blk in &chart.noise_blocks {
                if now_sec < blk.enable_sec
                    || now_sec >= blk.disable_sec
                    || blk.size_wu[0] < 0.0001
                    || blk.size_wu[1] < 0.0001
                {
                    continue;
                }
                let rx = fx - blk.center_wu[0];
                let ry = fy - blk.center_wu[1];
                let (s, c) = blk.rot_rad.sin_cos();
                let lx = ((rx * c + ry * s) / blk.size_wu[0]).abs() as f64;
                let ly = ((-rx * s + ry * c) / blk.size_wu[1]).abs() as f64;

                if lx <= 0.5 && ly <= 0.5 {
                    if blk.is_subtract {
                        sub_count += 1;
                    } else {
                        norm_hit = true;
                    }
                }
                let dx_adj = (0.05 * h_wu) / blk.size_wu[0] as f64;
                let dy_adj = (0.05 * h_wu) / blk.size_wu[1] as f64;
                let (hx, hy) = if blk.is_subtract {
                    ((0.5 + dx_adj).max(0.0), (0.5 + dy_adj).max(0.0))
                } else {
                    ((0.5 - dx_adj).max(0.0), (0.5 - dy_adj).max(0.0))
                };
                if lx <= hx && ly <= hy {
                    if blk.is_subtract {
                        sub_adj += 1;
                    } else {
                        norm_adj = true;
                    }
                }
            }

            let m = norm_hit ^ (sub_count % 2 == 1);
            let m_adj = norm_adj ^ (sub_adj % 2 == 1);
            if m && m_adj {
                self.blocked_fingers.insert(fid);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_note(
        &mut self,
        chart: &PhigrosChart,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        pointer_px: Option<[f32; 2]>,
        windows: (f64, f64, f64),
    ) {
        let (p_win, g_win, b_win) = windows;
        let wu = layout.world_unit_px.max(1.0);

        let mut best_idx: Option<usize> = None;
        let mut best_abs_dt = 10_000.0_f64;
        let mut best_metric = f32::MAX;

        // Notes are sorted ascending by `hit_time_sec`.
        let start = chart
            .notes
            .partition_point(|n| note_delta(n.hit_time_sec, now_sec) <= -g_win);
        let end = chart
            .notes
            .partition_point(|n| note_delta(n.hit_time_sec, now_sec) < b_win);

        for idx in start..end {
            let note = &chart.notes[idx];
            if note.is_fake
                || self.states[idx].click_matched
                || (!matches!(note.kind, NoteKind::Drag | NoteKind::Flick)
                    && self.states[idx].phase != NotePhase::Pending)
            {
                continue;
            }
            let dt = note_delta(note.hit_time_sec, now_sec);
            if note_delta(dt, best_abs_dt) >= MATCH_TIME_EPS {
                break;
            }

            let (dx_wu, metric) = if let Some(px) = pointer_px {
                let pose = &poses[note.line_index as usize];
                let (dx, ry) = line_relative_wu(note, pose, px, layout, wu, flip);
                let area = chart.extras.judge_area_of(note.id).unwrap_or(1.0).max(0.01);
                let dx_scaled = dx / area;
                if let Some(js) = chart.extras.judge_size_of(note.id) {
                    if js > 0.0 && dx_scaled > TAP_HOLD_X_RANGE * js {
                        continue;
                    }
                } else if dx_scaled >= TAP_HOLD_X_RANGE {
                    continue;
                }
                (dx_scaled, dx_scaled + (ry.abs() / 2.2))
            } else {
                (0.0, 0.0)
            };

            // Bad window shrinkage (`0.9 < |dx| < 1.9`, disabled when explicit judge_size override set).
            let bad_limit = if chart.extras.judge_size_of(note.id).is_none() && dx_wu > BAD_SHRINK_X
            {
                b_win - (dx_wu - BAD_SHRINK_X) as f64 * p_win * 0.5
            } else {
                b_win
            };
            if dt > bad_limit {
                continue;
            }

            let replace = match best_idx {
                None => true,
                Some(b_i) => {
                    let best_note = &chart.notes[b_i];
                    if matches!(best_note.kind, NoteKind::Drag | NoteKind::Flick) {
                        true
                    } else if matches!(note.kind, NoteKind::Drag | NoteKind::Flick)
                        || note_delta(best_note.hit_time_sec, note.hit_time_sec).abs()
                            > MATCH_TIME_EPS
                    {
                        false
                    } else {
                        metric < best_metric
                    }
                }
            };

            if replace {
                best_idx = Some(idx);
                best_abs_dt = dt.abs();
                best_metric = metric;
            }
        }

        if let Some(idx) = best_idx {
            // Red Note Protection: Flick wins matching to protect early Tap without consuming `click_matched`.
            if chart.notes[idx].kind != NoteKind::Flick {
                self.states[idx].click_matched = true;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_flick(
        &mut self,
        chart: &PhigrosChart,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        pointer_px: Option<[f32; 2]>,
        f_win: f64,
    ) -> bool {
        let wu = layout.world_unit_px.max(1.0);
        let mut best_idx: Option<usize> = None;
        let mut best_abs_dt = 10_000.0_f64;
        let mut best_metric = f32::MAX;

        let start = chart
            .notes
            .partition_point(|n| note_delta(n.hit_time_sec, now_sec) <= -f_win);
        let end = chart
            .notes
            .partition_point(|n| note_delta(n.hit_time_sec, now_sec) < f_win);

        for idx in start..end {
            let note = &chart.notes[idx];
            if note.is_fake
                || note.kind != NoteKind::Flick
                || self.states[idx].flick_matched
                || self.states[idx].phase != NotePhase::Pending
            {
                continue;
            }
            let dt = note_delta(note.hit_time_sec, now_sec);
            if note_delta(dt, best_abs_dt) >= MATCH_TIME_EPS {
                break;
            }

            let metric = if let Some(px) = pointer_px {
                let pose = &poses[note.line_index as usize];
                let (dx, ry) = line_relative_wu(note, pose, px, layout, wu, flip);
                let area = chart.extras.judge_area_of(note.id).unwrap_or(1.0).max(0.01);
                let dx_scaled = dx / area;
                if let Some(js) = chart.extras.judge_size_of(note.id) {
                    if js > 0.0 && dx_scaled > WIDE_X_RANGE * js {
                        continue;
                    }
                } else if dx_scaled >= WIDE_X_RANGE {
                    continue;
                }
                dx_scaled + (ry.abs() / 2.2)
            } else {
                0.0
            };

            let replace = match best_idx {
                None => true,
                Some(b_i) => {
                    let best_note = &chart.notes[b_i];
                    if note_delta(best_note.hit_time_sec, note.hit_time_sec).abs() > MATCH_TIME_EPS
                    {
                        false
                    } else {
                        metric < best_metric
                    }
                }
            };
            if replace {
                best_idx = Some(idx);
                best_abs_dt = dt.abs();
                best_metric = metric;
            }
        }

        if let Some(idx) = best_idx {
            self.states[idx].flick_matched = true;
            true
        } else {
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_notes(
        &mut self,
        chart: &PhigrosChart,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        unblocked_fingers: &[[f32; 2]],
        any_key_held: bool,
        loaded_custom_hitsounds: &HashSet<u32>,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        let (p_win, g_win, b_win, drag_win, f_win) = self.windows();
        let score_eps = self.real_to_chart(SCORE_DT_EPS);
        let activate_margin = b_win.max(f_win) + self.real_to_chart(0.05);
        let wu = layout.world_unit_px.max(1.0);

        for idx in self.first_unresolved..chart.notes.len() {
            let note = &chart.notes[idx];
            if note.is_fake || matches!(self.states[idx].phase, NotePhase::Completed(_)) {
                if self.first_unresolved == idx {
                    self.first_unresolved += 1;
                }
                continue;
            }
            let dt = note_delta(note.hit_time_sec, now_sec);
            if dt > activate_margin {
                break;
            }

            match note.kind {
                NoteKind::Tap => {
                    if self.states[idx].click_matched {
                        let grade = if dt.abs() < p_win {
                            PhigrosGrade::Perfect
                        } else if dt.abs() < g_win {
                            PhigrosGrade::Good
                        } else {
                            PhigrosGrade::Bad
                        };
                        self.commit_tap(
                            chart,
                            note,
                            poses,
                            layout,
                            flip,
                            now_sec,
                            dt,
                            grade,
                            loaded_custom_hitsounds,
                            audio_out,
                        );
                    } else if dt < -g_win {
                        self.commit_miss(idx, now_sec);
                    }
                }
                NoteKind::Hold => {
                    self.resolve_hold(
                        chart,
                        idx,
                        note,
                        poses,
                        layout,
                        flip,
                        now_sec,
                        dt,
                        (p_win, g_win),
                        unblocked_fingers,
                        any_key_held,
                        loaded_custom_hitsounds,
                        audio_out,
                    );
                }
                NoteKind::Drag => {
                    if !self.states[idx].drag_marked && dt.abs() <= drag_win {
                        let hit = any_key_held
                            || any_finger_in_range(
                                note,
                                &poses[note.line_index as usize],
                                layout,
                                wu,
                                chart,
                                flip,
                                unblocked_fingers,
                                WIDE_X_RANGE,
                            );
                        if hit {
                            self.states[idx].drag_marked = true;
                        }
                    }
                    if self.states[idx].drag_marked {
                        if dt < score_eps {
                            self.commit_drag_or_flick(
                                chart,
                                idx,
                                note,
                                poses,
                                layout,
                                flip,
                                now_sec,
                                loaded_custom_hitsounds,
                                audio_out,
                            );
                        }
                    } else if dt < -drag_win {
                        self.commit_miss(idx, now_sec);
                    }
                }
                NoteKind::Flick => {
                    if self.states[idx].flick_matched {
                        if dt < score_eps {
                            self.commit_drag_or_flick(
                                chart,
                                idx,
                                note,
                                poses,
                                layout,
                                flip,
                                now_sec,
                                loaded_custom_hitsounds,
                                audio_out,
                            );
                        }
                    } else if dt < -f_win {
                        self.commit_miss(idx, now_sec);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_tap(
        &mut self,
        chart: &PhigrosChart,
        note: &ChartNote,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        dt: f64,
        grade: PhigrosGrade,
        loaded_custom_hitsounds: &HashSet<u32>,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        let idx = note.id as usize;
        self.states[idx].phase = NotePhase::Completed(grade);
        let delta_ms = -dt * 1000.0;
        self.timing_stats.record_ms(delta_ms);
        self.judgement_log.push(JudgementRecord {
            note_idx: idx,
            judged_at_sec: now_sec,
            grade,
            delta_ms: Some(delta_ms),
        });

        match grade {
            PhigrosGrade::Perfect => {
                self.perfect += 1;
                self.combo += 1;
                self.max_combo = self.max_combo.max(self.combo);
                self.spawn_hit_fx(chart, note, poses, layout, flip, now_sec, false, 0);
                audio_out.push(AudioTrigger::PlayHitsound {
                    id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
                    gain: 0.75,
                    at_music_time: None,
                });
            }
            PhigrosGrade::Good => {
                self.good += 1;
                if dt > 0.0 {
                    self.early_good += 1;
                } else {
                    self.late_good += 1;
                }
                self.combo += 1;
                self.max_combo = self.max_combo.max(self.combo);
                self.spawn_hit_fx(chart, note, poses, layout, flip, now_sec, true, 0);
                audio_out.push(AudioTrigger::PlayHitsound {
                    id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
                    gain: 0.75,
                    at_music_time: None,
                });
            }
            PhigrosGrade::Bad => {
                self.bad += 1;
                self.combo = 0;
                self.states[idx].bad_at_sec = Some(now_sec);
            }
            PhigrosGrade::Miss => {
                self.miss += 1;
                self.combo = 0;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_hold(
        &mut self,
        chart: &PhigrosChart,
        idx: usize,
        note: &ChartNote,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        dt: f64,
        windows: (f64, f64),
        unblocked_fingers: &[[f32; 2]],
        any_key_held: bool,
        loaded_custom_hitsounds: &HashSet<u32>,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        let (p_win, g_win) = windows;
        let wu = layout.world_unit_px.max(1.0);

        if self.states[idx].phase == NotePhase::Pending {
            if self.states[idx].click_matched {
                if dt.abs() < p_win {
                    self.states[idx].phase = NotePhase::Holding;
                    self.states[idx].hold_head_grade = Some(PhigrosGrade::Perfect);
                    self.states[idx].hold_head_delta_sec = -dt;
                    self.states[idx].hold_last_inside_sec = now_sec;
                    self.states[idx].hold_last_tick_beat = Some(note.start_beat);
                    self.spawn_hit_fx(chart, note, poses, layout, flip, now_sec, false, 0);
                    audio_out.push(AudioTrigger::PlayHitsound {
                        id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
                        gain: 0.75,
                        at_music_time: None,
                    });
                } else if dt.abs() < g_win {
                    self.states[idx].phase = NotePhase::Holding;
                    self.states[idx].hold_head_grade = Some(PhigrosGrade::Good);
                    self.states[idx].hold_head_delta_sec = -dt;
                    self.states[idx].hold_last_inside_sec = now_sec;
                    self.states[idx].hold_last_tick_beat = Some(note.start_beat);
                    self.spawn_hit_fx(chart, note, poses, layout, flip, now_sec, true, 0);
                    audio_out.push(AudioTrigger::PlayHitsound {
                        id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
                        gain: 0.75,
                        at_music_time: None,
                    });
                } else if now_sec > note.end_time_sec + self.real_to_chart(HOLD_DELAYED_MISS) {
                    // Delayed Miss fallback if stuck in early Bad / invalid match.
                    self.commit_miss(idx, now_sec);
                }
            } else if dt < -g_win {
                self.commit_miss(idx, now_sec);
            }
            return;
        }

        if self.states[idx].phase == NotePhase::Holding {
            // Check 50ms lift protection BEFORE 220ms early tail settle (`cv51580017`).
            let still_held = any_key_held
                || any_finger_in_range(
                    note,
                    &poses[note.line_index as usize],
                    layout,
                    wu,
                    chart,
                    flip,
                    unblocked_fingers,
                    TAP_HOLD_X_RANGE,
                );
            let state = &mut self.states[idx];
            if state
                .hold_outside_since
                .is_some_and(|since| note_delta(now_sec, since) > self.rate * HOLD_LIFT_GRACE_SEC)
            {
                self.commit_miss(idx, now_sec);
                return;
            }
            if still_held {
                state.hold_last_inside_sec = now_sec;
                state.hold_outside_since = None;
            } else {
                state.hold_outside_since.get_or_insert(now_sec);
            }

            // Half-beat tick visual effect while held.
            let line = &chart.lines[note.line_index as usize];
            let cur_beat = line
                .line_timeline
                .tempo_map()
                .time_to_beat(MusicTime::from_secs_f64(now_sec))
                .as_f64();
            let last_tick = self.states[idx]
                .hold_last_tick_beat
                .unwrap_or(note.start_beat);
            if cur_beat - last_tick >= 0.5 && now_sec < note.end_time_sec {
                let tick_idx = ((cur_beat - note.start_beat) * 2.0).max(1.0) as u32;
                let is_good = self.states[idx].hold_head_grade == Some(PhigrosGrade::Good);
                self.states[idx].hold_last_tick_beat = Some(cur_beat);
                self.spawn_hit_fx(chart, note, poses, layout, flip, now_sec, is_good, tick_idx);
            }

            // Tail settle 220ms before `end_time_sec` (unaffected by Challenge Mode).
            if now_sec > note.end_time_sec - self.real_to_chart(HOLD_TAIL_SETTLE) {
                let grade = self.states[idx]
                    .hold_head_grade
                    .unwrap_or(PhigrosGrade::Perfect);
                let head_dt = -self.states[idx].hold_head_delta_sec;
                let delta_ms = self.states[idx].hold_head_delta_sec * 1000.0;
                self.timing_stats.record_ms(delta_ms);
                self.states[idx].phase = NotePhase::Completed(grade);
                self.judgement_log.push(JudgementRecord {
                    note_idx: idx,
                    judged_at_sec: now_sec,
                    grade,
                    delta_ms: Some(delta_ms),
                });
                match grade {
                    PhigrosGrade::Perfect => {
                        self.perfect += 1;
                        self.combo += 1;
                    }
                    PhigrosGrade::Good => {
                        self.good += 1;
                        if head_dt > 0.0 {
                            self.early_good += 1;
                        } else {
                            self.late_good += 1;
                        }
                        self.combo += 1;
                    }
                    _ => {}
                }
                self.max_combo = self.max_combo.max(self.combo);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_drag_or_flick(
        &mut self,
        chart: &PhigrosChart,
        idx: usize,
        note: &ChartNote,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        now_sec: f64,
        loaded_custom_hitsounds: &HashSet<u32>,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        self.states[idx].phase = NotePhase::Completed(PhigrosGrade::Perfect);
        self.judgement_log.push(JudgementRecord {
            note_idx: idx,
            judged_at_sec: now_sec,
            grade: PhigrosGrade::Perfect,
            delta_ms: None,
        });
        self.perfect += 1;
        self.combo += 1;
        self.max_combo = self.max_combo.max(self.combo);
        let fx_sec = now_sec.max(note.hit_time_sec);
        let fx_poses = if (fx_sec - now_sec).abs() < 1e-4 {
            None
        } else {
            Some(evaluate_line_poses(chart, fx_sec, layout, flip))
        };
        let used = fx_poses.as_deref().unwrap_or(poses);
        self.spawn_hit_fx(chart, note, used, layout, flip, fx_sec, false, 0);
        audio_out.push(AudioTrigger::PlayHitsound {
            id: hitsound_id_for_note(chart, note, loaded_custom_hitsounds),
            gain: 0.75,
            at_music_time: None,
        });
    }

    fn commit_miss(&mut self, idx: usize, now_sec: f64) {
        self.states[idx].phase = NotePhase::Completed(PhigrosGrade::Miss);
        self.judgement_log.push(JudgementRecord {
            note_idx: idx,
            judged_at_sec: now_sec,
            grade: PhigrosGrade::Miss,
            delta_ms: None,
        });
        self.miss += 1;
        self.combo = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_hit_fx(
        &mut self,
        chart: &PhigrosChart,
        note: &ChartNote,
        poses: &[LineWorldPose],
        layout: &PlayfieldLayout,
        flip: ChartFlip,
        spawn_sec: f64,
        is_good: bool,
        tick_idx: u32,
    ) {
        let line_pose = &poses[note.line_index as usize];
        let pos = compute_note_hit_pos(chart, note, line_pose, layout, flip);
        self.hit_effects.push(ActiveHitEffect {
            note_id: note.id,
            spawn_sec,
            world_pos_px: pos,
            rot_rad: line_pose.rot_rad,
            is_good,
            tint_override: chart.extras.hit_effect_tint_of(note.id),
            seed: fx_seed(note.id, tick_idx),
            z_index: chart.extras.z_index_hit_effects_of(note.id).unwrap_or(7.0),
        });
    }
}

#[inline]
pub fn hitsound_id_for_note(
    chart: &PhigrosChart,
    note: &ChartNote,
    loaded_custom_hitsounds: &HashSet<u32>,
) -> u32 {
    if let Some(cid) = chart.extras.hitsound_of(note.id)
        && loaded_custom_hitsounds.contains(&cid)
    {
        return cid;
    }
    hitsound_id_for_kind(note.kind)
}

#[inline]
pub fn hitsound_id_for_kind(kind: NoteKind) -> u32 {
    match kind {
        NoteKind::Tap | NoteKind::Hold => 0,
        NoteKind::Drag => 1,
        NoteKind::Flick => 2,
    }
}

#[inline]
pub fn fx_seed(note_id: u32, tick_idx: u32) -> u64 {
    let mut z = ((note_id as u64) << 32) | (tick_idx as u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn line_relative_wu(
    note: &ChartNote,
    pose: &LineWorldPose,
    finger_px: [f32; 2],
    layout: &PlayfieldLayout,
    wu: f32,
    flip: ChartFlip,
) -> (f32, f32) {
    let rx_px = finger_px[0] - pose.center_px[0];
    let ry_px = finger_px[1] - pose.center_px[1];
    let (s, c) = pose.rot_rad.sin_cos();
    let rax = (rx_px * c + ry_px * s) / wu;
    let ray = (-rx_px * s + ry_px * c) / wu;
    let note_x_wu = (note.position_x * flip.note_x_mod() * layout.ppu_x) / wu;
    ((note_x_wu - rax).abs(), ray)
}

#[allow(clippy::too_many_arguments)]
fn any_finger_in_range(
    note: &ChartNote,
    pose: &LineWorldPose,
    layout: &PlayfieldLayout,
    wu: f32,
    chart: &PhigrosChart,
    flip: ChartFlip,
    fingers: &[[f32; 2]],
    base_range: f32,
) -> bool {
    let area = chart.extras.judge_area_of(note.id).unwrap_or(1.0).max(0.01);
    let js = chart.extras.judge_size_of(note.id);
    for &px in fingers {
        let (dx, _) = line_relative_wu(note, pose, px, layout, wu, flip);
        let dx_scaled = dx / area;
        if let Some(size) = js {
            if size <= 0.0 || dx_scaled <= base_range * size {
                return true;
            }
        } else if dx_scaled < base_range {
            return true;
        }
    }
    false
}

fn collect_line_chain(chart: &PhigrosChart, target_line: usize, out: &mut Vec<usize>) {
    out.clear();
    let max_depth = chart.lines.len();
    let mut cur = Some(target_line);
    while let Some(idx) = cur {
        if out.len() >= max_depth || out.contains(&idx) {
            break;
        }
        out.push(idx);
        cur = chart.lines[idx].father;
    }
    out.reverse();
}

/// Certified upper bound on `(|c(t) - c(mid)|, |rot(t) - rot(mid)|, max |rot|)` across
/// an open subinterval `(a, b)` free of event breakpoints along `chain`.
fn pose_chain_deviation_bounds(
    chart: &PhigrosChart,
    chain: &[usize],
    locals_mid: &[[f32; 2]],
    a: f64,
    b: f64,
    layout: &PlayfieldLayout,
    flip: ChartFlip,
) -> (f64, f64, f64) {
    let mid = 0.5 * (a + b);
    let rot_off_rad = flip.rot_offset_deg().to_radians() as f64;
    let mut dc_px = 0.0_f64;
    let mut dtheta_rad = 0.0_f64;
    let mut total_max_rot_rad = rot_off_rad.abs();

    for (depth, &idx) in chain.iter().enumerate() {
        let line = &chart.lines[idx];
        let t_a = line.to_line_sec(a);
        let t_b = line.to_line_sec(b);
        let t_m = line.to_line_sec(mid);

        let mut dmx = 0.0_f64;
        let mut dmy = 0.0_f64;
        let mut drot_deg = 0.0_f64;
        let mut rot_mid_sum_deg = 0.0_f64;

        for layer in &line.event_layers {
            dmx += layer.move_x.max_deviation_on_smooth(t_a, t_b);
            dmy += layer.move_y.max_deviation_on_smooth(t_a, t_b);
            drot_deg += layer.rotate.max_deviation_on_smooth(t_a, t_b);
            rot_mid_sum_deg += layer.rotate.eval_at(t_m);
        }

        let dl_px = (dmx * layout.ppu_x as f64).hypot(dmy * layout.ppu_y as f64);
        let dlocal_rad = drot_deg.to_radians();
        let local_max_rad = (rot_mid_sum_deg.abs() + drot_deg).to_radians() + rot_off_rad.abs();

        if depth == 0 && line.father.is_none() {
            dc_px = dl_px;
            dtheta_rad = dlocal_rad;
            total_max_rot_rad = local_max_rad;
        } else {
            let lm = locals_mid[depth];
            let l_norm = (lm[0] as f64).hypot(lm[1] as f64);
            dc_px += l_norm * dtheta_rad + dl_px;
            if line.rotate_with_father {
                dtheta_rad += dlocal_rad;
                total_max_rot_rad += local_max_rad;
            } else {
                dtheta_rad = dlocal_rad;
                total_max_rot_rad = local_max_rad;
            }
        }
    }

    (dc_px, dtheta_rad, total_max_rot_rad)
}

#[allow(clippy::too_many_arguments)]
fn drag_sweeps_hit(
    chart: &PhigrosChart,
    note: &ChartNote,
    prev_t: f64,
    cur_t: f64,
    lo: f64,
    hi: f64,
    drag_win: f64,
    fingers: &[[f32; 2]],
    layout: &PlayfieldLayout,
    wu: f32,
    flip: ChartFlip,
    chain: &mut Vec<usize>,
    bps: &mut Vec<f64>,
    queue: &mut VecDeque<(f64, f64)>,
) -> bool {
    let area = chart.extras.judge_area_of(note.id).unwrap_or(1.0).max(0.01) as f64;
    let js = chart.extras.judge_size_of(note.id);
    let (threshold_px, closed) = if let Some(size) = js {
        if size <= 0.0 {
            return true;
        }
        (WIDE_X_RANGE as f64 * size as f64 * area * wu as f64, true)
    } else {
        (WIDE_X_RANGE as f64 * area * wu as f64, false)
    };
    let note_x_px = (note.position_x * flip.note_x_mod() * layout.ppu_x) as f64;

    collect_line_chain(chart, note.line_index as usize, chain);

    // Split [lo, hi] at all transform event breakpoints strictly inside (lo, hi).
    bps.clear();
    bps.push(lo);
    for &lidx in chain.iter() {
        let line = &chart.lines[lidx];
        let t_lo = line.to_line_sec(lo);
        let t_hi = line.to_line_sec(hi);
        for layer in &line.event_layers {
            layer.move_x.collect_breakpoints_in(t_lo, t_hi, bps);
            layer.move_y.collect_breakpoints_in(t_lo, t_hi, bps);
            layer.rotate.collect_breakpoints_in(t_lo, t_hi, bps);
        }
    }
    bps.push(hi);
    bps.sort_by(f64::total_cmp);
    bps.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    let hit_at = |t_sec: f64| -> bool {
        if note_delta(note.hit_time_sec, t_sec).abs() > drag_win {
            return false;
        }
        let (center, rot_rad, _) = evaluate_pose_chain(chart, chain, t_sec, layout, flip);
        let (s, c) = rot_rad.sin_cos();
        for &px in fingers {
            let rx = (px[0] - center[0]) as f64;
            let ry = (px[1] - center[1]) as f64;
            let rax = rx * (c as f64) + ry * (s as f64);
            let dx_px = (note_x_px - rax).abs();
            if if closed {
                dx_px <= threshold_px
            } else {
                dx_px < threshold_px
            } {
                return true;
            }
        }
        false
    };

    // Check internal discontinuity breakpoints and any clamped window endpoints not visited
    // by the surrounding discrete samples.
    for (i, &bp) in bps.iter().enumerate() {
        let is_start = i == 0;
        let is_end = i + 1 == bps.len();
        if (is_start && lo <= prev_t) || (is_end && hi >= cur_t) {
            continue;
        }
        if hit_at(bp) {
            return true;
        }
    }

    // BFS dyadic Lipschitz branch-and-bound on each smooth open subinterval (seg_a, seg_b).
    queue.clear();
    for seg in bps.windows(2) {
        if seg[1] > seg[0] {
            queue.push_back((seg[0], seg[1]));
        }
    }

    let mut probes = 0usize;
    while let Some((a, b)) = queue.pop_front() {
        if probes >= DRAG_BISECT_MAX_PROBES {
            break;
        }
        probes += 1;

        let mid = 0.5 * (a + b);
        let (center_m, rot_m, locals_m) = evaluate_pose_chain(chart, chain, mid, layout, flip);
        let (s, c) = rot_m.sin_cos();
        let in_window = note_delta(note.hit_time_sec, mid).abs() <= drag_win;

        let (dc_px, dtheta_rad, max_abs_rot_rad) =
            pose_chain_deviation_bounds(chart, chain, &locals_m, a, b, layout, flip);
        let du = if dtheta_rad >= core::f64::consts::PI {
            2.0
        } else {
            2.0 * (0.5 * dtheta_rad).sin()
        };

        let mut pruned = true;
        for &px in fingers {
            let rx = (px[0] - center_m[0]) as f64;
            let ry = (px[1] - center_m[1]) as f64;
            let rax = rx * (c as f64) + ry * (s as f64);
            let dx_px = (note_x_px - rax).abs();
            if in_window
                && if closed {
                    dx_px <= threshold_px
                } else {
                    dx_px < threshold_px
                }
            {
                return true;
            }
            let r_dist = rx.hypot(ry);
            let fp_slack = 5e-7 * r_dist * (1.0 + max_abs_rot_rad) + 1e-4 * wu as f64;
            let max_change = dc_px + r_dist * du + fp_slack;
            if dx_px - max_change <= threshold_px {
                pruned = false;
            }
        }

        if !pruned && b - a > DRAG_BISECT_MIN_DT {
            queue.push_back((a, mid));
            queue.push_back((mid, b));
        }
    }

    false
}

fn compute_note_hit_pos(
    chart: &PhigrosChart,
    note: &ChartNote,
    pose: &LineWorldPose,
    layout: &PlayfieldLayout,
    flip: ChartFlip,
) -> [f32; 2] {
    let line = &chart.lines[note.line_index as usize];
    let dist_rpe = note.y_offset_scaled as f64;
    let pos_x = note.position_x * flip.note_x_mod();
    let lx = if note.kind == NoteKind::Hold {
        pos_x * layout.ppu_x
    } else {
        let pos_ctrl = line.pos_ctrl.eval_at(dist_rpe) as f32;
        let incline_deg = pose.incline_deg;
        let incline_off = if incline_deg.abs() > 1e-4 {
            ((pos_x / 675.0) * (-incline_deg)).to_radians().tan() * (dist_rpe as f32)
        } else {
            0.0
        };
        (pos_x * pos_ctrl + incline_off) * layout.ppu_x
    };
    let y_mod = if note.above { -1.0_f32 } else { 1.0_f32 };
    let ly = y_mod * note.y_offset_scaled * layout.ppu_y;
    let (s, c) = pose.rot_rad.sin_cos();
    [
        pose.center_px[0] + lx * c - ly * s,
        pose.center_px[1] + lx * s + ly * c,
    ]
}

#[cfg(test)]
mod input_tests;
