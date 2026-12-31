//! Headless PhiZone 0.1.0 native Phigros judgement, continuous Drag sweep, input gates,
//! atomic Hook/State/Score/Signal transactions, and snapshot/seek reconstruction.
//!
//! Zero GPU dependencies: runs identically headless or with any renderer backend.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::pzc::{
    CompiledGate, CompiledHookCommand, CompiledNoteInfo, CompiledProject, CompiledSource,
    CompiledWhen, EvalRegion, EvalShape, EvalShapeKind, EvaluatedNodePose, ExprValue, GateRelease,
    HitAction, HitSampleAt, HookOnce, HookTrigger, JudgeGrade, LinearColor, Mat2D, NoteType,
    RuleEvalSnapshot, SAFE_INT_MAX, SAFE_INT_MIN, SignalSnapshot, StageLayout, StateValue,
    TrackSampleCtx,
};
use playless_core::MusicTime;
use playless_gameplay::{SmoothedValue, TimingStats};
use playless_input::{KeyCode, PointerPhase, RawInputKind, TimestampedInput};
use playless_mode_api::AudioTrigger;
use serde::{Deserialize, Serialize};

use crate::rules::{
    ActiveHitEffect, ChartFlip, DRAG_WINDOW, FcApStatus, HOLD_DELAYED_MISS, HOLD_LIFT_GRACE_SEC,
    HOLD_TAIL_SETTLE, JudgementProfile, MATCH_TIME_EPS, NotePhase, PhigrosGrade, PhigrosPlayResult,
    ResultRank, SCORE_DT_EPS,
};

pub const RULE_REVISION: &str = "phigros/1";
/// Real-time lag threshold beyond which autoplay hitsounds are muted during fast-forward catch-up.
pub const FAST_FORWARD_MUTE_REAL_LAG_SEC: f64 = 0.1;

const NATIVE_TAP_HOLD_X_RANGE: f64 = 1.9;
const NATIVE_WIDE_X_RANGE: f64 = 2.1;
const NATIVE_BAD_SHRINK_X: f64 = 0.9;
/// Maximum deterministic probes per Drag sweep interval before returning `Undecided`.
const SWEEP_MAX_PROBES: usize = 4096;
/// Minimum interval width (ns) for continuous sweep subdivision.
const SWEEP_MIN_DT_NS: i64 = 10_000; // 10 us

pub use playless_mode_api::RawContactSnapshot;

/// Emitted visual signal from a committed Hook batch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedSignalRecord {
    pub name: String,
    /// Presentation `music_time` when the signal becomes visible.
    pub music_time_ns: i64,
    /// Rule `judge_time` for auditability.
    pub judge_time_ns: i64,
    pub seq: u64,
}

/// Detailed judgement event log entry for deterministic diffing & replay verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JudgementEvent {
    pub seq: u64,
    pub note_id: String,
    pub note_idx: usize,
    pub judge_time_ns: i64,
    pub music_time_ns: i64,
    pub delta_sec: f64,
    pub grade: PhigrosGrade,
}

/// Runtime error aborting a submittable run (undecided sweep, expression error, integer overflow).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleAbort {
    pub time_ns: i64,
    pub reason: String,
}

fn default_hold_next_tick_k() -> u32 {
    1
}

#[inline]
fn native_fx_seed(note_ordinal: u32, tick_idx: u32) -> u64 {
    let mut z = ((note_ordinal as u64) << 32) | (tick_idx as u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct NativeNoteState {
    pub phase: NotePhase,
    pub click_matched: bool,
    pub drag_marked: bool,
    pub flick_matched: bool,
    pub bad_at_ns: Option<i64>,
    pub hold_head_grade: Option<PhigrosGrade>,
    pub hold_head_delta_sec: f64,
    pub hold_outside_since_ns: Option<i64>,
    pub hold_sound_played: bool,
    #[serde(default = "default_hold_next_tick_k")]
    pub hold_next_tick_k: u32,
}

impl Default for NativeNoteState {
    fn default() -> Self {
        Self {
            phase: NotePhase::Pending,
            click_matched: false,
            drag_marked: false,
            flick_matched: false,
            bad_at_ns: None,
            hold_head_grade: None,
            hold_head_delta_sec: 0.0,
            hold_outside_since_ns: None,
            hold_sound_played: false,
            hold_next_tick_k: 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeFingerState {
    pos_px: [f64; 2],
    /// Previous displacement in wu (converted at previous sample's stage scale).
    d1_wu: [f64; 2],
    last_time_ns: i64,
    host_ns: Option<i64>,
    stopped: bool,
    is_new_flick: bool,
    down_time_ns: i64,
}

impl NativeFingerState {
    fn down(pos_px: [f64; 2], time_ns: i64, host_ns: i64) -> Self {
        Self {
            pos_px,
            d1_wu: [0.0, 0.0],
            last_time_ns: time_ns,
            host_ns: Some(host_ns),
            stopped: true,
            is_new_flick: false,
            down_time_ns: time_ns,
        }
    }

    /// Official Phigros Flick kinematics using a SINGLE `wu_px` scale at the current sample instant
    /// so stage aspect changes never fabricate false Flicks on stationary fingers.
    fn motion(
        &mut self,
        new_pos_px: [f64; 2],
        time_ns: i64,
        host_ns: i64,
        rate: f64,
        wu_px: f64,
        dpi: f64,
    ) -> bool {
        let mut dt = self
            .host_ns
            .filter(|&prev| host_ns > prev)
            .map(|prev| (host_ns - prev) as f64 * 1e-9)
            .unwrap_or_else(|| ((time_ns - self.last_time_ns) as f64 * 1e-9) / rate.max(1e-6));
        let d0 = self.d1_wu;
        let inv_wu = 1.0 / wu_px.max(1e-6);
        let d1 = [
            (new_pos_px[0] - self.pos_px[0]) * inv_wu,
            (new_pos_px[1] - self.pos_px[1]) * inv_wu,
        ];
        self.last_time_ns = time_ns;
        self.host_ns = Some(host_ns);
        self.pos_px = new_pos_px;
        if dt <= 0.0 {
            return self.is_new_flick;
        }
        if dt > 2.0 / 60.0 + 1e-6 {
            self.stopped = true;
            self.is_new_flick = false;
            dt = 1.0 / 60.0;
        }
        let d0_len = d0[0].hypot(d0[1]);
        let d1_len = d1[0].hypot(d1[1]);
        let u = 0.06 * dpi / 380.0;
        let v_rel = if d0_len > 0.1 {
            ((d0[0] * d1[0] + d0[1] * d1[1]) / d0_len) / (60.0 * dt)
        } else {
            0.0
        };
        let v = d1_len / (60.0 * dt);
        if v_rel < u || self.stopped {
            if v >= 5.0 * u {
                self.is_new_flick = true;
                self.stopped = false;
            } else {
                self.is_new_flick = false;
                self.stopped = true;
            }
        }
        self.d1_wu = d1;
        self.is_new_flick
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GateLockEntry {
    gate_idx: usize,
    release_code: u8, // 0=OnExit, 1=OnLift, 2=OnAbsent
    deny: Vec<u8>,
}

impl GateLockEntry {
    fn release(&self) -> GateRelease {
        match self.release_code {
            1 => GateRelease::OnLift,
            2 => GateRelease::OnAbsent,
            _ => GateRelease::OnExit,
        }
    }

    fn release_to_u8(r: GateRelease) -> u8 {
        match r {
            GateRelease::OnExit => 0,
            GateRelease::OnLift => 1,
            GateRelease::OnAbsent => 2,
        }
    }
}

/// Complete serializable snapshot of the native rule engine for checkpoints & silent seek.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleSnapshot {
    pub notes: Vec<NativeNoteState>,
    pub fingers: Vec<((u32, u64), NativeFingerState)>,
    pub held_keys: Vec<KeyCode>,
    pub gate_locks: Vec<((u32, u64), Vec<GateLockEntry>)>,
    pub state: BTreeMap<String, (u8, i64)>, // (0=int, 1=bool)
    pub hook_once_run: Vec<bool>,
    pub emitted_signals: Vec<EmittedSignalRecord>,
    pub judgement_log: Vec<JudgementEvent>,
    pub active_effects: Vec<ActiveHitEffect>,
    pub perfect: u32,
    pub good: u32,
    pub early_good: u32,
    pub late_good: u32,
    pub bad: u32,
    pub miss: u32,
    pub combo: u32,
    pub max_combo: u32,
    pub base_score: i64,
    pub chart_score: i64,
    pub profile: JudgementProfile,
    pub last_judge_ns: i64,
    pub last_music_ns: i64,
    pub next_event_seq: u64,
    pub next_signal_seq: u64,
    pub display_score: SmoothedValue,
    pub display_std_dev_ms: SmoothedValue,
    pub timing_stats: TimingStats,
    pub generation: u64,
    pub emitted_audio_keys: Vec<(u64, usize, u8)>,
}

/// Playable note table entry sorted in deterministic native order:
/// `(at_ns, at_beat_f64, id)`.
#[derive(Clone, Debug)]
pub struct PlayableNoteEntry {
    pub playable_idx: usize,
    pub node_idx: usize,
    /// Declaration-order 0-based ordinal across all Note nodes in the project (deterministic particle seed).
    pub note_ordinal: u32,
    pub note_type: NoteType,
    pub info: CompiledNoteInfo,
}

/// Headless PhiZone 0.1.0 native Phigros rule & judgement engine.
#[derive(Clone, Debug)]
pub struct JudgeEngine {
    pub playable_notes: Vec<PlayableNoteEntry>,
    pub node_to_playable: Vec<Option<usize>>,
    pub simultaneous: Vec<bool>,
    pub notes: Vec<NativeNoteState>,
    pub autoplay: bool,
    pub emit_autoplay_hitsounds: bool,
    pub profile: JudgementProfile,
    pub dpi: f64,
    pub flip: ChartFlip,

    fingers: BTreeMap<(u32, u64), NativeFingerState>,
    held_keys: HashSet<KeyCode>,
    gate_locks: BTreeMap<(u32, u64), Vec<GateLockEntry>>,
    /// True if the host supplies raw contact snapshots (required if any gate uses `onAbsent`).
    pub supports_raw_snapshots: bool,

    pub state: BTreeMap<String, StateValue>,
    pub hook_once_run: Vec<bool>,
    pub emitted_signals: Vec<EmittedSignalRecord>,
    pub judgement_log: Vec<JudgementEvent>,
    pub active_effects: Vec<ActiveHitEffect>,

    pub perfect: u32,
    pub good: u32,
    pub early_good: u32,
    pub late_good: u32,
    pub bad: u32,
    pub miss: u32,
    pub combo: u32,
    pub max_combo: u32,
    pub base_score: i64,
    pub chart_score: i64,

    pub timing_stats: TimingStats,
    pub display_score: SmoothedValue,
    pub display_std_dev_ms: SmoothedValue,

    pub last_judge_ns: i64,
    pub last_music_ns: i64,
    pub next_event_seq: u64,
    pub next_signal_seq: u64,
    pub generation: u64,
    pub aborted: Option<RuleAbort>,

    /// Deduplication set for audio triggers `(generation, playable_idx, kind)`.
    emitted_audio_keys: HashSet<(u64, usize, u8)>,
    /// Mapping from asset ID -> hitsound audio slot ID.
    pub custom_hitsound_slots: HashMap<String, u32>,
    pub suppress_sound_and_fx_until_ns: Option<i64>,
    /// Reusable scratch buffer for targeted hit-effect pose evaluation.
    hit_eval_scratch: crate::pzc::SceneEvalScratch,
    /// Prefix index of contiguous completed playable notes for O(1) autoplay stepping.
    autoplay_cursor: usize,
    /// Indices into `playable_notes` of Hold notes (sorted by `at_ns`).
    hold_playable_indices: Vec<usize>,
    /// Prefix index into `hold_playable_indices` of holds whose ticks have all been emitted.
    hold_tick_cursor: usize,
}

impl JudgeEngine {
    pub fn new(
        compiled: &CompiledProject,
        autoplay: bool,
        profile: JudgementProfile,
        dpi: f64,
    ) -> Self {
        // Assign deterministic time-sorted note ordinals across all Note nodes (playable and fake)
        // so hit-effect burst seeds are invariant to node declaration order and match RPE note IDs.
        let mut all_notes: Vec<(usize, i64)> = compiled
            .nodes
            .iter()
            .filter_map(|cn| cn.note.as_ref().map(|info| (cn.idx, info.at_ns)))
            .collect();
        all_notes.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let mut node_ordinal = vec![0_u32; compiled.nodes.len()];
        for (ord, &(node_idx, _)) in all_notes.iter().enumerate() {
            node_ordinal[node_idx] = ord as u32;
        }

        let mut playable_notes: Vec<PlayableNoteEntry> = compiled
            .nodes
            .iter()
            .filter_map(|cn| {
                let info = cn.note.as_ref()?;
                if !info.playable {
                    return None;
                }
                Some(PlayableNoteEntry {
                    playable_idx: 0,
                    node_idx: cn.idx,
                    note_ordinal: node_ordinal[cn.idx],
                    note_type: NoteType::parse(&info.note_type).unwrap_or(NoteType::Tap),
                    info: info.clone(),
                })
            })
            .collect();

        playable_notes.sort_by(|a, b| {
            a.info
                .at_ns
                .cmp(&b.info.at_ns)
                .then_with(|| a.info.at_beat_f64.total_cmp(&b.info.at_beat_f64))
                .then_with(|| a.info.id.cmp(&b.info.id))
        });

        let mut node_to_playable = vec![None; compiled.nodes.len()];
        for (i, entry) in playable_notes.iter_mut().enumerate() {
            entry.playable_idx = i;
            node_to_playable[entry.node_idx] = Some(i);
        }

        let mut simultaneous = vec![false; compiled.nodes.len()];
        for pair in all_notes.windows(2) {
            if pair[0].1 == pair[1].1 {
                simultaneous[pair[0].0] = true;
                simultaneous[pair[1].0] = true;
            }
        }
        let n = playable_notes.len();
        let initial_base = if n == 0 { 1_000_000 } else { 0 };
        let initial_state = compiled.project.rules.state.clone();
        let hook_once_run = vec![false; compiled.hooks.len()];

        let hold_playable_indices: Vec<usize> = playable_notes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.note_type == NoteType::Hold).then_some(i))
            .collect();

        Self {
            playable_notes,
            node_to_playable,
            simultaneous,
            notes: vec![NativeNoteState::default(); n],
            autoplay,
            emit_autoplay_hitsounds: true,
            profile,
            dpi: dpi.max(1.0),
            flip: ChartFlip::default(),
            fingers: BTreeMap::new(),
            held_keys: HashSet::new(),
            gate_locks: BTreeMap::new(),
            supports_raw_snapshots: true,
            state: initial_state,
            hook_once_run,
            emitted_signals: Vec::new(),
            judgement_log: Vec::new(),
            active_effects: Vec::new(),
            perfect: 0,
            good: 0,
            early_good: 0,
            late_good: 0,
            bad: 0,
            miss: 0,
            combo: 0,
            max_combo: 0,
            base_score: initial_base,
            chart_score: initial_base,
            timing_stats: TimingStats::default(),
            display_score: SmoothedValue::new(initial_base as f64, 50.0),
            display_std_dev_ms: SmoothedValue::new(0.0, 50.0),
            last_judge_ns: i64::MIN / 4,
            last_music_ns: i64::MIN / 4,
            next_event_seq: 0,
            next_signal_seq: 0,
            generation: 1,
            aborted: None,
            emitted_audio_keys: HashSet::new(),
            custom_hitsound_slots: HashMap::new(),
            suppress_sound_and_fx_until_ns: None,
            hit_eval_scratch: crate::pzc::SceneEvalScratch::default(),
            autoplay_cursor: 0,
            hold_playable_indices,
            hold_tick_cursor: 0,
        }
    }

    pub fn hittable_count(&self) -> u32 {
        self.playable_notes.len() as u32
    }

    pub fn fc_ap_status(&self) -> FcApStatus {
        if self.bad > 0 || self.miss > 0 {
            FcApStatus::None
        } else if self.good > 0 {
            FcApStatus::FullCombo
        } else {
            FcApStatus::AllPerfect
        }
    }

    pub fn combo_tint(&self) -> LinearColor {
        match self.fc_ap_status() {
            FcApStatus::AllPerfect => LinearColor::from_srgb_hex("#FEFFA9FF").unwrap(),
            FcApStatus::FullCombo => LinearColor::from_srgb_hex("#A2EEFFFF").unwrap(),
            FcApStatus::None => LinearColor::WHITE,
        }
    }

    pub fn accuracy(&self) -> f64 {
        let judged = self.perfect + self.good + self.bad + self.miss;
        if judged == 0 {
            1.0
        } else {
            (self.perfect as f64 + 0.65 * self.good as f64) / judged as f64
        }
    }

    pub fn compute_base_score(&self) -> i64 {
        let n = self.playable_notes.len() as i128;
        if n == 0 {
            return 1_000_000;
        }
        let num = 900_000_i128 * (self.perfect as i128)
            + 585_000_i128 * (self.good as i128)
            + 100_000_i128 * (self.max_combo as i128);
        // Half-up rounding with exact wide integer arithmetic: (2*num + n) / (2*n).
        ((2 * num + n) / (2 * n)) as i64
    }

    pub fn rank(&self) -> ResultRank {
        let n = self.playable_notes.len() as u32;
        if n == 0 || (self.perfect == n && self.good == 0 && self.bad == 0 && self.miss == 0) {
            return ResultRank::Phi;
        }
        if self.bad == 0 && self.miss == 0 && self.perfect + self.good == n {
            return ResultRank::Fc;
        }
        let s = self.base_score;
        if s >= 960_000 {
            ResultRank::V
        } else if s >= 920_000 {
            ResultRank::S
        } else if s >= 880_000 {
            ResultRank::A
        } else if s >= 820_000 {
            ResultRank::B
        } else if s >= 700_000 {
            ResultRank::C
        } else {
            ResultRank::F
        }
    }

    pub fn play_result(&self) -> PhigrosPlayResult {
        PhigrosPlayResult {
            rank: self.rank(),
            score: self.base_score.clamp(0, u32::MAX as i64) as u32,
            accuracy: self.accuracy(),
            std_dev_ms: self.timing_stats.std_dev_ms(),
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
            challenge_mode: self.profile.kind == crate::rules::JudgementProfileKind::Challenge,
        }
    }

    /// Builds a read-only `RuleEvalSnapshot` for visual evaluation at `music_time_ns`.
    pub fn visual_snapshot(
        &self,
        compiled: &CompiledProject,
        music_time_ns: i64,
    ) -> RuleEvalSnapshot {
        let mut signals: BTreeMap<String, SignalSnapshot> = BTreeMap::new();
        for name in &compiled.signal_names {
            signals.insert(name.clone(), SignalSnapshot::default());
        }
        // Static events with time_ns <= music_time_ns.
        for ev in &compiled.static_events {
            if ev.time_ns > music_time_ns {
                break;
            }
            let entry = signals.entry(ev.name.clone()).or_default();
            entry.count += 1;
            let t_sec = ev.time_ns as f64 * 1e-9;
            entry.last_time_sec = Some(match entry.last_time_sec {
                Some(prev) => prev.max(t_sec),
                None => t_sec,
            });
        }
        // Committed hook signals with music_time_ns <= target.
        for sig in &self.emitted_signals {
            if sig.music_time_ns > music_time_ns {
                continue;
            }
            let entry = signals.entry(sig.name.clone()).or_default();
            entry.count += 1;
            let t_sec = sig.music_time_ns as f64 * 1e-9;
            entry.last_time_sec = Some(match entry.last_time_sec {
                Some(prev) => prev.max(t_sec),
                None => t_sec,
            });
        }

        RuleEvalSnapshot {
            state: self.state.clone(),
            base_score: self.base_score,
            chart_score: self.chart_score,
            event_grade: None,
            signals,
            combo_tint: self.combo_tint(),
            mode_vars: BTreeMap::new(),
            rule_mode: false,
        }
    }

    fn rule_snapshot(&self) -> RuleEvalSnapshot {
        RuleEvalSnapshot {
            state: self.state.clone(),
            base_score: self.base_score,
            chart_score: self.chart_score,
            event_grade: None,
            signals: BTreeMap::new(),
            combo_tint: LinearColor::WHITE,
            mode_vars: BTreeMap::new(),
            rule_mode: true,
        }
    }

    pub fn clear_active_inputs(&mut self) {
        self.fingers.clear();
        self.held_keys.clear();
        // Cancel clears `onLift` and `onExit` locks; `onAbsent` waits for next snapshot.
        for locks in self.gate_locks.values_mut() {
            locks.retain(|l| l.release() == GateRelease::OnAbsent);
        }
        self.gate_locks.retain(|_, v| !v.is_empty());
    }

    pub fn reset(&mut self, compiled: &CompiledProject, start_ns: i64) {
        let next_gen = self.generation.wrapping_add(1);
        if self.node_to_playable.len() == compiled.nodes.len()
            && self.hook_once_run.len() == compiled.hooks.len()
        {
            // In-place O(N) reset reusing pre-sorted `playable_notes`, `node_to_playable`,
            // and `simultaneous` without reallocating or re-sorting note tables.
            let initial_base = if self.playable_notes.is_empty() {
                1_000_000
            } else {
                0
            };
            self.notes.fill(NativeNoteState::default());
            self.profile = match self.profile.kind {
                crate::rules::JudgementProfileKind::Challenge => JudgementProfile::challenge(),
                crate::rules::JudgementProfileKind::Standard => JudgementProfile::standard(),
            };
            self.fingers.clear();
            self.held_keys.clear();
            self.gate_locks.clear();
            self.state = compiled.project.rules.state.clone();
            self.hook_once_run.fill(false);
            self.emitted_signals.clear();
            self.judgement_log.clear();
            self.active_effects.clear();
            self.perfect = 0;
            self.good = 0;
            self.early_good = 0;
            self.late_good = 0;
            self.bad = 0;
            self.miss = 0;
            self.combo = 0;
            self.max_combo = 0;
            self.base_score = initial_base;
            self.chart_score = initial_base;
            self.timing_stats = TimingStats::default();
            self.display_score = SmoothedValue::new(initial_base as f64, 50.0);
            self.display_std_dev_ms = SmoothedValue::new(0.0, 50.0);
            self.last_judge_ns = start_ns;
            self.last_music_ns = start_ns;
            self.next_event_seq = 0;
            self.next_signal_seq = 0;
            self.generation = next_gen;
            self.aborted = None;
            self.emitted_audio_keys.clear();
            self.autoplay_cursor = 0;
            self.hold_tick_cursor = 0;
            return;
        }
        let autoplay = self.autoplay;
        let emit_auto = self.emit_autoplay_hitsounds;
        let profile = match self.profile.kind {
            crate::rules::JudgementProfileKind::Challenge => JudgementProfile::challenge(),
            crate::rules::JudgementProfileKind::Standard => JudgementProfile::standard(),
        };
        let dpi = self.dpi;
        let flip = self.flip;
        let custom_hs = self.custom_hitsound_slots.clone();
        let supports_raw = self.supports_raw_snapshots;
        *self = Self::new(compiled, autoplay, profile, dpi);
        self.generation = next_gen;
        self.emit_autoplay_hitsounds = emit_auto;
        self.flip = flip;
        self.custom_hitsound_slots = custom_hs;
        self.supports_raw_snapshots = supports_raw;
        self.last_judge_ns = start_ns;
        self.last_music_ns = start_ns;
    }

    /// Incrementally synchronizes `JudgeEngine` metadata after an in-place fast patch on
    /// `touched_nodes`. Returns `true` if any note timing/type changed (requiring judge resync),
    /// or `false` if only spatial/visual attributes changed (e.g. X position, rotation, opacity).
    pub fn sync_fast_patched_notes(
        &mut self,
        compiled: &CompiledProject,
        touched_nodes: &[String],
    ) -> bool {
        let mut timing_changed = false;
        let mut any_note_at_changed = false;

        for id in touched_nodes {
            let Some(&node_idx) = compiled.node_index.get(id) else {
                continue;
            };
            let Some(new_info) = compiled.nodes[node_idx].note.as_ref() else {
                continue;
            };
            if let Some(pidx) = self.node_to_playable.get(node_idx).copied().flatten() {
                let entry = &mut self.playable_notes[pidx];
                let new_type = NoteType::parse(&new_info.note_type).unwrap_or(NoteType::Tap);
                if entry.info.at_ns != new_info.at_ns {
                    any_note_at_changed = true;
                    timing_changed = true;
                }
                if entry.info.until_ns != new_info.until_ns || entry.note_type != new_type {
                    timing_changed = true;
                }
                entry.note_type = new_type;
                entry.info = new_info.clone();
            } else {
                // Non-playable (fake) note timing change can affect simultaneous chord highlights.
                any_note_at_changed = true;
            }
        }

        if any_note_at_changed {
            self.playable_notes.sort_by(|a, b| {
                a.info
                    .at_ns
                    .cmp(&b.info.at_ns)
                    .then_with(|| a.info.at_beat_f64.total_cmp(&b.info.at_beat_f64))
                    .then_with(|| a.info.id.cmp(&b.info.id))
            });
            self.node_to_playable.fill(None);
            for (i, entry) in self.playable_notes.iter_mut().enumerate() {
                entry.playable_idx = i;
                self.node_to_playable[entry.node_idx] = Some(i);
            }

            let mut all_notes: Vec<(usize, i64)> = compiled
                .nodes
                .iter()
                .filter_map(|cn| cn.note.as_ref().map(|info| (cn.idx, info.at_ns)))
                .collect();
            all_notes.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            self.simultaneous.fill(false);
            for pair in all_notes.windows(2) {
                if pair[0].1 == pair[1].1 {
                    self.simultaneous[pair[0].0] = true;
                    self.simultaneous[pair[1].0] = true;
                }
            }
            for (ord, &(node_idx, _)) in all_notes.iter().enumerate() {
                if let Some(pidx) = self.node_to_playable[node_idx] {
                    self.playable_notes[pidx].note_ordinal = ord as u32;
                }
            }
        }

        timing_changed
    }

    /// Processes a complete OS raw contact snapshot (releases `onAbsent` gate locks for absent pointers).
    pub fn apply_raw_contact_snapshot(&mut self, snapshot: &RawContactSnapshot) {
        let present_set: HashSet<(u32, u64)> = snapshot.present.iter().copied().collect();
        for (ptr_key, locks) in self.gate_locks.iter_mut() {
            if !present_set.contains(ptr_key) {
                locks.retain(|l| l.release() != GateRelease::OnAbsent);
            }
        }
        self.gate_locks.retain(|_, v| !v.is_empty());
    }

    /// Advances the rule engine to `(music_time_ns, judge_time_ns)` with timestamped inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        compiled: &CompiledProject,
        music_time_ns: i64,
        judge_time_ns: i64,
        playback_rate: f64,
        output_px: [f64; 2],
        inputs: &[TimestampedInput],
        raw_snapshots: &[RawContactSnapshot],
        audio_out: &mut Vec<AudioTrigger>,
    ) -> Result<(), RuleAbort> {
        if let Some(err) = &self.aborted {
            return Err(err.clone());
        }

        // Verify `onAbsent` capability upfront if any gate uses it.
        if !self.supports_raw_snapshots
            && compiled
                .gates
                .iter()
                .any(|g| g.release == GateRelease::OnAbsent)
        {
            let err = RuleAbort {
                time_ns: judge_time_ns,
                reason: "chart uses `gate.release = onAbsent` but host does not provide raw input contact snapshots".to_string(),
            };
            self.aborted = Some(err.clone());
            return Err(err);
        }

        let rate = playback_rate.max(0.05);
        let prev_music_ns = if self.last_music_ns <= i64::MIN / 8 {
            music_time_ns
        } else {
            self.last_music_ns
        };
        let frame_dt_sec = ((music_time_ns - prev_music_ns) as f64 * 1e-9).max(0.0);
        if frame_dt_sec > 0.0 {
            self.profile.record_frame_dt(frame_dt_sec / rate);
        }

        // Autoplay path: deterministic head hitsound + valid settle commit + Hooks!
        if self.autoplay {
            self.step_autoplay(compiled, music_time_ns, output_px, audio_out)?;
            self.emit_hold_effect_ticks(compiled, music_time_ns, output_px);
            let now_sec = music_time_ns as f64 * 1e-9;
            self.active_effects
                .retain(|fx| now_sec >= fx.spawn_sec - 0.05 && now_sec - fx.spawn_sec <= 2.0);
            self.last_music_ns = music_time_ns;
            self.last_judge_ns = judge_time_ns;
            self.display_score.set_target(self.chart_score as f64);
            self.display_score.advance(frame_dt_sec, 1.0);
            self.display_std_dev_ms
                .set_target(self.timing_stats.std_dev_ms());
            self.display_std_dev_ms.advance(frame_dt_sec, 1.0);
            return Ok(());
        }

        let start_judge_ns = if self.last_judge_ns <= i64::MIN / 8 {
            judge_time_ns
        } else {
            self.last_judge_ns
        };
        let music_offset_ns = music_time_ns.saturating_sub(judge_time_ns);

        // Build ordered unique rule timestamps in `(start_judge_ns, judge_time_ns]`:
        // 1. Absolute 120 Hz ticks: `round_ties_even(n / 120.0 * 1e9)`
        // 2. All input timestamps
        // 3. All raw contact snapshot timestamps
        // 4. `judge_time_ns` itself.
        let mut rule_times: Vec<i64> = Vec::new();
        if judge_time_ns > start_judge_ns {
            let n_start = ((start_judge_ns as f64 * 120.0) / 1e9).floor() as i64;
            let n_end = ((judge_time_ns as f64 * 120.0) / 1e9).ceil() as i64;
            // Guard against huge seek jumps generating millions of ticks.
            let span = (n_end - n_start).clamp(0, 120 * 600);
            for k in 0..=span {
                let tick_ns = (((n_start + k) as f64 / 120.0) * 1e9).round_ties_even() as i64;
                if tick_ns > start_judge_ns && tick_ns <= judge_time_ns {
                    rule_times.push(tick_ns);
                }
            }
        }
        for ev in inputs {
            let t = ev.music_time.as_nanos();
            if t >= start_judge_ns && t <= judge_time_ns {
                rule_times.push(t);
            }
        }
        for snap in raw_snapshots {
            if snap.time_ns >= start_judge_ns && snap.time_ns <= judge_time_ns {
                rule_times.push(snap.time_ns);
            }
        }
        rule_times.push(judge_time_ns);
        rule_times.sort_unstable();
        rule_times.dedup();

        // Keep input capture order within identical timestamps!
        let mut inputs_by_time: BTreeMap<i64, Vec<&TimestampedInput>> = BTreeMap::new();
        for ev in inputs {
            let t = ev.music_time.as_nanos();
            if t >= start_judge_ns && t <= judge_time_ns {
                inputs_by_time.entry(t).or_default().push(ev);
            }
        }
        let mut snaps_by_time: BTreeMap<i64, Vec<&RawContactSnapshot>> = BTreeMap::new();
        for snap in raw_snapshots {
            if snap.time_ns >= start_judge_ns && snap.time_ns <= judge_time_ns {
                snaps_by_time.entry(snap.time_ns).or_default().push(snap);
            }
        }

        let mut prev_t = start_judge_ns;
        for &t in &rule_times {
            let batch_music_ns = t.saturating_add(music_offset_ns);
            // 1. Continuous Drag sweep over open interval `(prev_t, t)` using committed state
            //    and fingers held continuously from `prev_t`.
            if t > prev_t && !self.fingers.is_empty() {
                self.sweep_drag_open_interval(compiled, prev_t, t, rate, output_px)?;
            }

            // 2. Apply raw snapshots at `t` (unlocking `onAbsent` gates if absent).
            if let Some(snaps) = snaps_by_time.get(&t) {
                for s in snaps {
                    self.apply_raw_contact_snapshot(s);
                }
            }

            // 3. Process inputs at `t` in acquisition order + Drag/Hold/Flick/Timeouts at `t`.
            let batch_inputs = inputs_by_time.get(&t).map(Vec::as_slice).unwrap_or(&[]);
            self.process_rule_batch(
                compiled,
                t,
                batch_music_ns,
                rate,
                output_px,
                batch_inputs,
                audio_out,
            )?;

            prev_t = t;
        }

        self.emit_hold_effect_ticks(compiled, music_time_ns, output_px);
        let now_sec = music_time_ns as f64 * 1e-9;
        self.active_effects
            .retain(|fx| now_sec >= fx.spawn_sec - 0.05 && now_sec - fx.spawn_sec <= 2.0);

        self.last_music_ns = music_time_ns;
        self.last_judge_ns = judge_time_ns;
        self.display_score.set_target(self.chart_score as f64);
        self.display_score.advance(frame_dt_sec, 1.0);
        self.display_std_dev_ms
            .set_target(self.timing_stats.std_dev_ms());
        self.display_std_dev_ms.advance(frame_dt_sec, 1.0);
        Ok(())
    }

    /// Finalizes all remaining unjudged notes as Miss at end-of-chart (single final batch + Hooks!).
    pub fn flush_at_end(
        &mut self,
        compiled: &CompiledProject,
        end_music_ns: i64,
        end_judge_ns: i64,
        output_px: [f64; 2],
    ) -> Result<(), RuleAbort> {
        if let Some(err) = &self.aborted {
            return Err(err.clone());
        }
        let mut batch_finals: Vec<(usize, PhigrosGrade, f64)> = Vec::new();
        for i in 0..self.playable_notes.len() {
            match self.notes[i].phase {
                NotePhase::Completed(_) => {}
                NotePhase::Holding => {
                    let g = self.notes[i].hold_head_grade.unwrap_or(PhigrosGrade::Good);
                    let dt = self.notes[i].hold_head_delta_sec;
                    self.notes[i].phase = NotePhase::Completed(g);
                    batch_finals.push((i, g, dt));
                }
                NotePhase::Pending => {
                    self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                    batch_finals.push((i, PhigrosGrade::Miss, -1.0));
                }
            }
        }
        if !batch_finals.is_empty() {
            self.commit_judgement_batch(
                compiled,
                end_judge_ns,
                end_music_ns,
                output_px,
                &mut batch_finals,
            )?;
        }
        Ok(())
    }

    fn step_autoplay(
        &mut self,
        compiled: &CompiledProject,
        music_time_ns: i64,
        output_px: [f64; 2],
        audio_out: &mut Vec<AudioTrigger>,
    ) -> Result<(), RuleAbort> {
        // No judgement or feedback is due between a head and the next
        // head/settlement. The renderer samples its own scene independently.
        let due = self
            .playable_notes
            .partition_point(|n| n.info.at_ns <= music_time_ns);
        while self.autoplay_cursor < due
            && matches!(
                self.notes[self.autoplay_cursor].phase,
                NotePhase::Completed(_)
            )
        {
            self.autoplay_cursor += 1;
        }
        let scan_start = self.autoplay_cursor;
        let mut any_due = false;
        let mut needs_scene_for_audio = false;
        for i in scan_start..due {
            let state = self.notes[i];
            let entry = &self.playable_notes[i];
            match state.phase {
                NotePhase::Completed(_) => {}
                NotePhase::Pending => {
                    any_due = true;
                    let emit_snd = self.emit_autoplay_hitsounds
                        && self
                            .suppress_sound_and_fx_until_ns
                            .is_none_or(|s| entry.info.at_ns > s);
                    if emit_snd && note_audio_needs_scene(&entry.info) {
                        needs_scene_for_audio = true;
                    }
                }
                NotePhase::Holding => {
                    if music_time_ns >= entry.info.until_ns.unwrap_or(entry.info.at_ns) {
                        any_due = true;
                    }
                }
            }
        }
        if !any_due {
            return Ok(());
        }
        let mut batch_finals: Vec<(usize, PhigrosGrade, f64)> = Vec::new();
        let scene_for_audio = if needs_scene_for_audio {
            let snap = self.rule_snapshot();
            let (stage, vars, poses) = compiled
                .eval_scene_at(music_time_ns, output_px, &snap)
                .map_err(|reason| {
                    let err = RuleAbort {
                        time_ns: music_time_ns,
                        reason,
                    };
                    self.aborted = Some(err.clone());
                    err
                })?;
            Some((snap, stage, vars, poses))
        } else {
            None
        };

        for i in scan_start..due {
            let note_type = self.playable_notes[i].note_type;
            let at_ns = self.playable_notes[i].info.at_ns;
            let until_ns = self.playable_notes[i].info.until_ns.unwrap_or(at_ns);
            if matches!(self.notes[i].phase, NotePhase::Completed(_)) {
                continue;
            }
            if music_time_ns < at_ns {
                continue;
            }
            match note_type {
                NoteType::Hold => {
                    if !self.notes[i].hold_sound_played {
                        self.notes[i].hold_sound_played = true;
                        self.notes[i].phase = NotePhase::Holding;
                        self.notes[i].hold_head_grade = Some(PhigrosGrade::Perfect);
                        self.notes[i].hold_head_delta_sec = 0.0;
                        let emit_snd = self.emit_autoplay_hitsounds
                            && self
                                .suppress_sound_and_fx_until_ns
                                .is_none_or(|s| at_ns > s);
                        if emit_snd {
                            if let Some((snap, stage, vars, poses)) = &scene_for_audio {
                                self.emit_hitsound(
                                    compiled, i, at_ns, stage, vars, poses, snap, false, audio_out,
                                );
                            } else {
                                self.emit_hitsound_const(i, at_ns, false, audio_out);
                            }
                        }
                        self.spawn_hit_effect_at(
                            compiled, i, at_ns, output_px, false, 0,
                        );
                    }
                    if music_time_ns >= until_ns {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                        batch_finals.push((i, PhigrosGrade::Perfect, 0.0));
                    }
                }
                _ => {
                    self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                    let emit_snd = self.emit_autoplay_hitsounds
                        && self
                            .suppress_sound_and_fx_until_ns
                            .is_none_or(|s| at_ns > s);
                    if emit_snd {
                        if let Some((snap, stage, vars, poses)) = &scene_for_audio {
                            self.emit_hitsound(
                                compiled, i, at_ns, stage, vars, poses, snap, false, audio_out,
                            );
                        } else {
                            self.emit_hitsound_const(i, at_ns, false, audio_out);
                        }
                    }
                    self.spawn_hit_effect_at(compiled, i, at_ns, output_px, false, 0);
                    batch_finals.push((i, PhigrosGrade::Perfect, 0.0));
                }
            }
        }

        if !batch_finals.is_empty() {
            self.commit_judgement_batch(
                compiled,
                music_time_ns,
                music_time_ns,
                output_px,
                &mut batch_finals,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn process_rule_batch(
        &mut self,
        compiled: &CompiledProject,
        t_ns: i64,
        music_t_ns: i64,
        rate: f64,
        output_px: [f64; 2],
        inputs: &[&TimestampedInput],
        audio_out: &mut Vec<AudioTrigger>,
    ) -> Result<(), RuleAbort> {
        let rule_snap = self.rule_snapshot();
        let (stage, vars, poses) = compiled
            .eval_scene_at(t_ns, output_px, &rule_snap)
            .map_err(|reason| {
                let err = RuleAbort {
                    time_ns: t_ns,
                    reason,
                };
                self.aborted = Some(err.clone());
                err
            })?;

        let wu_du = stage.wu_du();
        let wu_px = stage.wu_px();
        let (win_p, win_g, win_b, win_d, win_f) = self.profile.windows();
        let win_p = win_p * rate;
        let win_g = win_g * rate;
        let win_b = win_b * rate;
        let win_d = win_d * rate;
        let win_f = win_f * rate;

        // Evaluate active gates at `t_ns`.
        let active_gates = eval_active_gates(compiled, t_ns, stage, &vars, &poses, &rule_snap)
            .map_err(|reason| {
                let err = RuleAbort {
                    time_ns: t_ns,
                    reason,
                };
                self.aborted = Some(err.clone());
                err
            })?;

        let mut new_presses: Vec<PressInput> = Vec::new();
        let mut flick_endpoints: Vec<FlickInput> = Vec::new();

        // 1. Apply all inputs at `t_ns` in exact acquisition order.
        for ev in inputs {
            match ev.kind {
                RawInputKind::Pointer {
                    id, phase, pos_px, ..
                } => {
                    let key = (ev.device.0, id.0);
                    let pos = [pos_px[0] as f64, pos_px[1] as f64];
                    match phase {
                        PointerPhase::Down => {
                            if !stage.contains_px(pos) {
                                // Outside canvas: cannot start new gameplay input.
                                continue;
                            }
                            let stage_pt = stage.px_to_stage(pos);
                            let f = NativeFingerState::down(pos, t_ns, ev.host_time.as_nanos());
                            self.fingers.insert(key, f);
                            self.update_pointer_gates(key, stage_pt, &active_gates);
                            if !self.is_pointer_denied(key, HitAction::Press) {
                                new_presses.push(PressInput::Pointer { stage_pt });
                            }
                        }
                        PointerPhase::Move => {
                            let stage_pt = stage.px_to_stage(pos);
                            let in_canvas = stage.contains_px(pos);
                            if let Some(f) = self.fingers.get_mut(&key) {
                                let flick_ready = f.motion(
                                    pos,
                                    t_ns,
                                    ev.host_time.as_nanos(),
                                    rate,
                                    wu_px,
                                    self.dpi,
                                );
                                self.update_pointer_gates(key, stage_pt, &active_gates);
                                if flick_ready
                                    && in_canvas
                                    && !self.is_pointer_denied(key, HitAction::Flick)
                                {
                                    flick_endpoints.push(FlickInput::Pointer { key, stage_pt });
                                }
                            }
                        }
                        PointerPhase::Up | PointerPhase::Cancel => {
                            self.fingers.remove(&key);
                            // Clear OnExit and OnLift locks; OnAbsent waits for raw snapshot.
                            if let Some(locks) = self.gate_locks.get_mut(&key) {
                                locks.retain(|l| l.release() == GateRelease::OnAbsent);
                                if locks.is_empty() {
                                    self.gate_locks.remove(&key);
                                }
                            }
                        }
                    }
                }
                RawInputKind::Key { code, pressed } => {
                    if pressed {
                        if self.held_keys.insert(code) {
                            new_presses.push(PressInput::Key);
                            flick_endpoints.push(FlickInput::Key);
                        }
                    } else {
                        self.held_keys.remove(&code);
                    }
                }
            }
        }

        // Update gate states for stationary held fingers at `t_ns` (handles moving gates & dynamic aspect!).
        let finger_keys: Vec<((u32, u64), [f64; 2])> =
            self.fingers.iter().map(|(&k, f)| (k, f.pos_px)).collect();
        for (key, pos_px) in &finger_keys {
            let stage_pt = stage.px_to_stage(*pos_px);
            self.update_pointer_gates(*key, stage_pt, &active_gates);
        }

        let mut batch_finals: Vec<(usize, PhigrosGrade, f64)> = Vec::new();

        // 2. Press matching (`CheckNote` + protection).
        for press in &new_presses {
            if let Some((best_idx, dt, _bad_bound)) = self.find_press_candidate(
                compiled, t_ns, stage, &vars, &poses, &rule_snap, wu_du, win_p, win_g, win_b,
                *press,
            )? {
                let note_type = self.playable_notes[best_idx].note_type;
                match note_type {
                    NoteType::Tap => {
                        self.notes[best_idx].click_matched = true;
                        let abs_dt = dt.abs();
                        let grade = if abs_dt < win_p {
                            PhigrosGrade::Perfect
                        } else if abs_dt < win_g {
                            PhigrosGrade::Good
                        } else {
                            PhigrosGrade::Bad
                        };
                        self.notes[best_idx].phase = NotePhase::Completed(grade);
                        if grade == PhigrosGrade::Bad {
                            self.notes[best_idx].bad_at_ns = Some(t_ns);
                        } else {
                            self.emit_hitsound(
                                compiled, best_idx, music_t_ns, &stage, &vars, &poses, &rule_snap,
                                true, audio_out,
                            );
                            self.spawn_hit_effect(
                                compiled,
                                best_idx,
                                music_t_ns,
                                &stage,
                                &vars,
                                &poses,
                                &rule_snap,
                                grade == PhigrosGrade::Good,
                                0,
                            );
                        }
                        batch_finals.push((best_idx, grade, dt));
                    }
                    NoteType::Hold => {
                        self.notes[best_idx].click_matched = true;
                        let abs_dt = dt.abs();
                        if abs_dt < win_g {
                            let head_grade = if abs_dt < win_p {
                                PhigrosGrade::Perfect
                            } else {
                                PhigrosGrade::Good
                            };
                            self.notes[best_idx].phase = NotePhase::Holding;
                            self.notes[best_idx].hold_head_grade = Some(head_grade);
                            self.notes[best_idx].hold_head_delta_sec = dt;
                            self.notes[best_idx].hold_outside_since_ns = None;
                            if !self.notes[best_idx].hold_sound_played {
                                self.notes[best_idx].hold_sound_played = true;
                                self.emit_hitsound(
                                    compiled, best_idx, music_t_ns, &stage, &vars, &poses,
                                    &rule_snap, true, audio_out,
                                );
                                self.spawn_hit_effect(
                                    compiled,
                                    best_idx,
                                    music_t_ns,
                                    &stage,
                                    &vars,
                                    &poses,
                                    &rule_snap,
                                    head_grade == PhigrosGrade::Good,
                                    0,
                                );
                            }
                        } else {
                            // Matched in early-Bad: marked matched, awaits entering Good/Perfect window.
                            self.notes[best_idx].hold_head_delta_sec = dt;
                        }
                    }
                    NoteType::Drag => {
                        // Yellow note protection: sets click_matched without marking drag_marked.
                        self.notes[best_idx].click_matched = true;
                    }
                    NoteType::Flick => {
                        // Red note protection: protects later Tap without setting click_matched or consuming flick!
                    }
                }
            }
        }

        // 3. Flick matching (checks gesture endpoints; consumes `is_new_flick` on hit).
        for flick in &flick_endpoints {
            if let Some((best_idx, _dt)) = self.find_flick_candidate(
                compiled, t_ns, stage, &vars, &poses, &rule_snap, wu_du, win_f, *flick,
            )? {
                self.notes[best_idx].flick_matched = true;
                if let FlickInput::Pointer { key, .. } = *flick
                    && let Some(f) = self.fingers.get_mut(&key)
                {
                    f.is_new_flick = false;
                }
            }
        }

        // 4. Current-instant Drag contact check (closed window `|dt| <= win_d`).
        let has_key = !self.held_keys.is_empty();
        for i in 0..self.playable_notes.len() {
            let entry = &self.playable_notes[i];
            if entry.note_type != NoteType::Drag {
                continue;
            }
            if matches!(self.notes[i].phase, NotePhase::Completed(_)) || self.notes[i].drag_marked {
                continue;
            }
            let dt = delta_sec_ns(entry.info.at_ns, t_ns);
            if dt.abs() > win_d {
                continue;
            }
            let mut hit = has_key;
            if !hit {
                for &(key, pos_px) in &finger_keys {
                    if !stage.contains_px(pos_px) || self.is_pointer_denied(key, HitAction::Drag) {
                        continue;
                    }
                    let stage_pt = stage.px_to_stage(pos_px);
                    if self.test_note_spatial(
                        compiled,
                        i,
                        HitAction::Drag,
                        stage_pt,
                        t_ns,
                        stage,
                        &vars,
                        &poses,
                        &rule_snap,
                        wu_du,
                    )? {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                self.notes[i].drag_marked = true;
            }
        }

        // 5. Hold promotion, sustain, 50ms grace, early tail settle, delayed miss; Drag & Flick settle; Miss timeouts.
        let grace_ns = (HOLD_LIFT_GRACE_SEC * rate * 1e9).round() as i64;
        let tail_settle_sec = HOLD_TAIL_SETTLE * rate;
        let delayed_miss_sec = HOLD_DELAYED_MISS * rate;
        let score_eps = SCORE_DT_EPS * rate;

        for i in 0..self.playable_notes.len() {
            if matches!(self.notes[i].phase, NotePhase::Completed(_)) {
                continue;
            }
            let entry = &self.playable_notes[i];
            let dt = delta_sec_ns(entry.info.at_ns, t_ns);
            match entry.note_type {
                NoteType::Tap => {
                    if dt <= -win_g {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                        batch_finals.push((i, PhigrosGrade::Miss, dt));
                    }
                }
                NoteType::Drag => {
                    if self.notes[i].drag_marked && dt < score_eps {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                        self.emit_hitsound(
                            compiled, i, music_t_ns, &stage, &vars, &poses, &rule_snap, true,
                            audio_out,
                        );
                        self.spawn_hit_effect(
                            compiled, i, music_t_ns, &stage, &vars, &poses, &rule_snap, false, 0,
                        );
                        batch_finals.push((i, PhigrosGrade::Perfect, dt));
                    } else if !self.notes[i].drag_marked && dt < -win_d {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                        batch_finals.push((i, PhigrosGrade::Miss, dt));
                    }
                }
                NoteType::Flick => {
                    if self.notes[i].flick_matched && dt < score_eps {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Perfect);
                        self.emit_hitsound(
                            compiled, i, music_t_ns, &stage, &vars, &poses, &rule_snap, true,
                            audio_out,
                        );
                        self.spawn_hit_effect(
                            compiled, i, music_t_ns, &stage, &vars, &poses, &rule_snap, false, 0,
                        );
                        batch_finals.push((i, PhigrosGrade::Perfect, dt));
                    } else if !self.notes[i].flick_matched && dt <= -win_f {
                        self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                        batch_finals.push((i, PhigrosGrade::Miss, dt));
                    }
                }
                NoteType::Hold => {
                    let until_ns = entry.info.until_ns.unwrap_or(entry.info.at_ns);
                    let now_sec = t_ns as f64 * 1e-9;
                    let tail_sec = until_ns as f64 * 1e-9;

                    if self.notes[i].phase == NotePhase::Pending {
                        if self.notes[i].click_matched {
                            // Matched in early-Bad: promote when entering Good/Perfect window.
                            if dt.abs() < win_g {
                                let head_grade = if dt.abs() < win_p {
                                    PhigrosGrade::Perfect
                                } else {
                                    PhigrosGrade::Good
                                };
                                self.notes[i].phase = NotePhase::Holding;
                                self.notes[i].hold_head_grade = Some(head_grade);
                                self.notes[i].hold_head_delta_sec = dt;
                                self.notes[i].hold_outside_since_ns = None;
                                if !self.notes[i].hold_sound_played {
                                    self.notes[i].hold_sound_played = true;
                                    self.emit_hitsound(
                                        compiled, i, music_t_ns, &stage, &vars, &poses, &rule_snap,
                                        true, audio_out,
                                    );
                                    self.spawn_hit_effect(
                                        compiled,
                                        i,
                                        music_t_ns,
                                        &stage,
                                        &vars,
                                        &poses,
                                        &rule_snap,
                                        head_grade == PhigrosGrade::Good,
                                        0,
                                    );
                                }
                            } else if now_sec > tail_sec + delayed_miss_sec {
                                self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                                batch_finals.push((i, PhigrosGrade::Miss, dt));
                            }
                        } else if dt <= -win_g {
                            self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                            batch_finals.push((i, PhigrosGrade::Miss, dt));
                        }
                    }

                    if self.notes[i].phase == NotePhase::Holding {
                        let mut sustained = has_key;
                        if !sustained {
                            for &(key, pos_px) in &finger_keys {
                                if !stage.contains_px(pos_px)
                                    || self.is_pointer_denied(key, HitAction::Sustain)
                                {
                                    continue;
                                }
                                let stage_pt = stage.px_to_stage(pos_px);
                                if self.test_note_spatial(
                                    compiled,
                                    i,
                                    HitAction::Sustain,
                                    stage_pt,
                                    t_ns,
                                    stage,
                                    &vars,
                                    &poses,
                                    &rule_snap,
                                    wu_du,
                                )? {
                                    sustained = true;
                                    break;
                                }
                            }
                        }

                        // Check 50ms lift grace BEFORE recovery & tail settle!
                        let mut missed = false;
                        if let Some(since_ns) = self.notes[i].hold_outside_since_ns
                            && t_ns - since_ns > grace_ns
                        {
                            missed = true;
                        }
                        if missed {
                            self.notes[i].phase = NotePhase::Completed(PhigrosGrade::Miss);
                            batch_finals.push((
                                i,
                                PhigrosGrade::Miss,
                                self.notes[i].hold_head_delta_sec,
                            ));
                        } else {
                            if sustained {
                                self.notes[i].hold_outside_since_ns = None;
                            } else if self.notes[i].hold_outside_since_ns.is_none() {
                                self.notes[i].hold_outside_since_ns = Some(t_ns);
                            }
                            if now_sec > tail_sec - tail_settle_sec {
                                let g = self.notes[i].hold_head_grade.unwrap_or(PhigrosGrade::Good);
                                let hdt = self.notes[i].hold_head_delta_sec;
                                self.notes[i].phase = NotePhase::Completed(g);
                                batch_finals.push((i, g, hdt));
                            }
                        }
                    }
                }
            }
        }

        // 6. Atomic commit of all final judgements in this rule batch + Hooks + Score + Signals!
        if !batch_finals.is_empty() {
            self.commit_judgement_batch(compiled, t_ns, music_t_ns, output_px, &mut batch_finals)?;
        }

        Ok(())
    }

    /// Continuous Drag sweep over open interval `(a_ns, b_ns)` for all stationary held fingers.
    fn sweep_drag_open_interval(
        &mut self,
        compiled: &CompiledProject,
        a_ns: i64,
        b_ns: i64,
        rate: f64,
        output_px: [f64; 2],
    ) -> Result<(), RuleAbort> {
        let win_d_ns = (DRAG_WINDOW * rate * 1e9).round() as i64;
        let rule_snap = self.rule_snapshot();

        // Collect all Drag notes whose closed window `[at - D, at + D]` intersects `(a_ns, b_ns)`.
        let mut candidates = Vec::new();
        for (i, entry) in self.playable_notes.iter().enumerate() {
            if entry.note_type != NoteType::Drag {
                continue;
            }
            if matches!(self.notes[i].phase, NotePhase::Completed(_)) || self.notes[i].drag_marked {
                continue;
            }
            let lo = (entry.info.at_ns - win_d_ns).max(a_ns);
            let hi = (entry.info.at_ns + win_d_ns).min(b_ns);
            if lo < hi || (lo == hi && lo > a_ns && lo < b_ns) {
                candidates.push((i, lo, hi));
            }
        }
        if candidates.is_empty() {
            return Ok(());
        }

        // Collect all discontinuity breakpoints inside `(a_ns, b_ns)`.
        let mut bp: Vec<i64> = Vec::new();
        compiled
            .timeline
            .collect_discontinuity_ns(a_ns, b_ns, &mut bp);
        for g in &compiled.gates {
            if g.start_ns > a_ns && g.start_ns < b_ns {
                bp.push(g.start_ns);
            }
            if g.end_ns > a_ns && g.end_ns < b_ns {
                bp.push(g.end_ns);
            }
        }
        for &(_, lo, hi) in &candidates {
            if lo > a_ns && lo < b_ns {
                bp.push(lo);
            }
            if hi > a_ns && hi < b_ns {
                bp.push(hi);
            }
        }
        collect_project_keyframe_breakpoints(compiled, a_ns, b_ns, &mut bp);
        bp.sort_unstable();
        bp.dedup();

        let fingers: Vec<((u32, u64), [f64; 2])> =
            self.fingers.iter().map(|(&k, f)| (k, f.pos_px)).collect();

        for (note_idx, w_lo, w_hi) in candidates {
            if self.notes[note_idx].drag_marked {
                continue;
            }
            let mut seg_pts = Vec::with_capacity(bp.len() + 2);
            seg_pts.push(w_lo);
            for &t in &bp {
                if t > w_lo && t < w_hi {
                    seg_pts.push(t);
                }
            }
            seg_pts.push(w_hi);

            'finger_loop: for &(ptr_key, pos_px) in &fingers {
                // Skip if pointer is already permanently locked against Drag before `a_ns`.
                if self.is_pointer_locked_for_action(ptr_key, HitAction::Drag) {
                    continue;
                }

                // Track whether a locking gate (`onLift`/`onAbsent`) captures this finger during the sweep.
                let mut locked_during_sweep = false;

                for win in seg_pts.windows(2) {
                    if locked_during_sweep {
                        break;
                    }
                    let t0 = win[0];
                    let t1 = win[1];
                    if t1 <= t0 {
                        continue;
                    }
                    // Check exact interior endpoint `t0` if `t0 > a_ns`.
                    if t0 > a_ns {
                        let (blocked, captured_lock) = self.eval_drag_gate_at(
                            compiled, ptr_key, pos_px, t0, output_px, &rule_snap,
                        )?;
                        if captured_lock {
                            break;
                        }
                        if !blocked
                            && self.eval_drag_hit_at(
                                compiled, note_idx, pos_px, t0, output_px, &rule_snap,
                            )?
                        {
                            self.notes[note_idx].drag_marked = true;
                            break 'finger_loop;
                        }
                    }

                    // Smooth open sub-interval `(t0, t1)`: solve continuous intersection!
                    let outcome = self.sweep_smooth_subinterval(
                        compiled, note_idx, ptr_key, pos_px, t0, t1, output_px, &rule_snap,
                    )?;
                    match outcome {
                        SweepOutcome::Hit => {
                            self.notes[note_idx].drag_marked = true;
                            break 'finger_loop;
                        }
                        SweepOutcome::BlockedAndLocked => {
                            locked_during_sweep = true;
                        }
                        SweepOutcome::Miss => {}
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluates whether a finger at physical `pos_px` hits Drag `note_idx` at exact `t_ns`.
    fn eval_drag_hit_at(
        &self,
        compiled: &CompiledProject,
        note_idx: usize,
        pos_px: [f64; 2],
        t_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<bool, RuleAbort> {
        let (stage, vars, poses) =
            compiled
                .eval_scene_at(t_ns, output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: t_ns,
                    reason,
                })?;
        if !stage.contains_px(pos_px) {
            return Ok(false);
        }
        let stage_pt = stage.px_to_stage(pos_px);
        self.test_note_spatial(
            compiled,
            note_idx,
            HitAction::Drag,
            stage_pt,
            t_ns,
            stage,
            &vars,
            &poses,
            rule_snap,
            stage.wu_du(),
        )
    }

    /// Evaluates gate blocking at `t_ns` for `HitAction::Drag`, returning `(is_blocked, triggered_lock)`.
    fn eval_drag_gate_at(
        &self,
        compiled: &CompiledProject,
        ptr_key: (u32, u64),
        pos_px: [f64; 2],
        t_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<(bool, bool), RuleAbort> {
        if self.is_pointer_locked_for_action(ptr_key, HitAction::Drag) {
            return Ok((true, true));
        }
        if compiled.gates.is_empty() {
            return Ok((false, false));
        }
        let (stage, vars, poses) =
            compiled
                .eval_scene_at(t_ns, output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: t_ns,
                    reason,
                })?;
        let stage_pt = stage.px_to_stage(pos_px);
        let gates = eval_active_gates(compiled, t_ns, stage, &vars, &poses, rule_snap).map_err(
            |reason| RuleAbort {
                time_ns: t_ns,
                reason,
            },
        )?;
        let mut blocked = false;
        let mut locked = false;
        for g in &gates {
            if g.deny.contains(&HitAction::Drag) && g.region.contains(stage_pt) {
                blocked = true;
                if g.release != GateRelease::OnExit {
                    locked = true;
                }
            }
        }
        Ok((blocked, locked))
    }

    /// Solves continuous Drag intersection on a smooth sub-interval `(t0, t1)` with:
    /// - Exact analytic root solving for linear circle/strip/rect trajectories
    /// - Certified adaptive interval subdivision with Lipschitz clearance bounds & probe budget
    /// - Simultaneous gate-blocking verification (blocking wins on ties; locking gates cut off later times)
    #[allow(clippy::too_many_arguments)]
    fn sweep_smooth_subinterval(
        &self,
        compiled: &CompiledProject,
        note_idx: usize,
        ptr_key: (u32, u64),
        pos_px: [f64; 2],
        t0: i64,
        t1: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<SweepOutcome, RuleAbort> {
        // Recursive signed-distance / clearance-pruned subdivision with deterministic probe counter.
        // We compute a conservative clearance distance (in du) from the finger to the Drag region
        // and compare it to `max_speed * half_dt`. If clearance > bound, the sub-interval is
        // certified empty; if clearance <= 0 at any probed point (and not blocked by gate), we hit!
        let mut probes = 0usize;
        let mut stack: Vec<(i64, i64)> = vec![(t0, t1)];

        // Process chronologically (earliest sub-interval first!) so locking gates take effect before later hits.
        while let Some((lo, hi)) = stack.pop() {
            if hi <= lo {
                continue;
            }
            probes += 1;
            if probes > SWEEP_MAX_PROBES {
                return Err(RuleAbort {
                    time_ns: lo,
                    reason: format!(
                        "continuous Drag sweep probe budget ({SWEEP_MAX_PROBES}) exhausted on note `{}` in ({lo}, {hi}) without decision",
                        self.playable_notes[note_idx].info.id
                    ),
                });
            }

            let mid = lo + (hi - lo) / 2;
            let (blocked_mid, locked_mid) =
                self.eval_drag_gate_at(compiled, ptr_key, pos_px, mid, output_px, rule_snap)?;

            // Check analytic / exact hit at `mid` (strictly inside (t0, t1)).
            if mid > t0 && mid < t1 && !blocked_mid {
                if self.eval_drag_hit_at(compiled, note_idx, pos_px, mid, output_px, rule_snap)? {
                    // Check if any locking gate captured earlier in (lo, mid).
                    if self.any_locking_gate_in(
                        compiled, ptr_key, pos_px, lo, mid, output_px, rule_snap,
                    )? {
                        return Ok(SweepOutcome::BlockedAndLocked);
                    }
                    return Ok(SweepOutcome::Hit);
                }
            }

            if hi - lo <= SWEEP_MIN_DT_NS {
                if locked_mid {
                    return Ok(SweepOutcome::BlockedAndLocked);
                }
                continue;
            }

            // Compute conservative signed clearance at `lo`, `mid`, `hi` (in du).
            let c_lo =
                self.drag_clearance_du(compiled, note_idx, pos_px, lo, output_px, rule_snap)?;
            let c_mid =
                self.drag_clearance_du(compiled, note_idx, pos_px, mid, output_px, rule_snap)?;
            let c_hi =
                self.drag_clearance_du(compiled, note_idx, pos_px, hi, output_px, rule_snap)?;

            // Check analytic quadratic minimum for smooth motion (catches 2ms sweeps between 120Hz ticks immediately!).
            // Fit parabola through (0, c_lo), (0.5, c_mid), (1, c_hi):
            let a_q = 2.0 * (c_lo - 2.0 * c_mid + c_hi);
            let b_q = -3.0 * c_lo + 4.0 * c_mid - c_hi;
            if a_q > 1e-9 {
                let u_min = (-b_q / (2.0 * a_q)).clamp(0.0, 1.0);
                if u_min > 0.01 && u_min < 0.99 {
                    let t_cand = lo + ((hi - lo) as f64 * u_min).round() as i64;
                    if t_cand > t0 && t_cand < t1 {
                        let (blk_c, _) = self.eval_drag_gate_at(
                            compiled, ptr_key, pos_px, t_cand, output_px, rule_snap,
                        )?;
                        if !blk_c
                            && self.eval_drag_hit_at(
                                compiled, note_idx, pos_px, t_cand, output_px, rule_snap,
                            )?
                        {
                            if self.any_locking_gate_in(
                                compiled, ptr_key, pos_px, lo, t_cand, output_px, rule_snap,
                            )? {
                                return Ok(SweepOutcome::BlockedAndLocked);
                            }
                            return Ok(SweepOutcome::Hit);
                        }
                    }
                }
            }

            // Strict conservative pruning: 5-point interior verification + safe clearance
            // margin over both first and second variations (never pruning > 4ms intervals).
            let dt_sec = (hi - lo) as f64 * 1e-9;
            let q1 = lo + (hi - lo) / 4;
            let q3 = lo + 3 * (hi - lo) / 4;
            let c_q1 =
                self.drag_clearance_du(compiled, note_idx, pos_px, q1, output_px, rule_snap)?;
            let c_q3 =
                self.drag_clearance_du(compiled, note_idx, pos_px, q3, output_px, rule_snap)?;
            if c_q1 <= 0.0 || c_q3 <= 0.0 {
                let t_hit = if c_q1 <= 0.0 { q1 } else { q3 };
                let (blk_q, _) =
                    self.eval_drag_gate_at(compiled, ptr_key, pos_px, t_hit, output_px, rule_snap)?;
                if !blk_q
                    && self.eval_drag_hit_at(compiled, note_idx, pos_px, t_hit, output_px, rule_snap)?
                {
                    if self.any_locking_gate_in(
                        compiled, ptr_key, pos_px, lo, t_hit, output_px, rule_snap,
                    )? {
                        return Ok(SweepOutcome::BlockedAndLocked);
                    }
                    return Ok(SweepOutcome::Hit);
                }
            }
            let max_step_diff = (c_q1 - c_lo)
                .abs()
                .max((c_mid - c_q1).abs())
                .max((c_q3 - c_mid).abs())
                .max((c_hi - c_q3).abs());
            let max_second_diff = (c_lo - 2.0 * c_q1 + c_mid)
                .abs()
                .max((c_q1 - 2.0 * c_mid + c_q3).abs())
                .max((c_mid - 2.0 * c_q3 + c_hi).abs());
            let min_c = c_lo.min(c_q1).min(c_mid).min(c_q3).min(c_hi);
            let max_drop = 4.0 * max_step_diff + 8.0 * max_second_diff + 1e-3;
            let can_prune = min_c.is_finite() && min_c > 0.0 && min_c > max_drop && dt_sec <= 0.004;

            if !can_prune {
                // Push right half first so left half pops first (chronological!).
                stack.push((mid, hi));
                stack.push((lo, mid));
            } else if locked_mid {
                return Ok(SweepOutcome::BlockedAndLocked);
            }
        }

        Ok(SweepOutcome::Miss)
    }

    fn any_locking_gate_in(
        &self,
        compiled: &CompiledProject,
        ptr_key: (u32, u64),
        pos_px: [f64; 2],
        lo: i64,
        hi: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<bool, RuleAbort> {
        if compiled
            .gates
            .iter()
            .all(|g| {
                g.release == GateRelease::OnExit
                    || !g.deny.iter().any(|a| a == HitAction::Drag.as_str())
            })
        {
            return Ok(false);
        }
        // Recursive adaptive subdivision to avoid missing short locking-gate sweeps.
        let mut stack: Vec<(i64, i64, u8)> = vec![(lo, hi, 0)];
        while let Some((a, b, depth)) = stack.pop() {
            let mid = a + (b - a) / 2;
            for &t in &[a, mid, b] {
                let (_, locked) =
                    self.eval_drag_gate_at(compiled, ptr_key, pos_px, t, output_px, rule_snap)?;
                if locked {
                    return Ok(true);
                }
            }
            if depth < 5 && b - a > SWEEP_MIN_DT_NS {
                stack.push((mid, b, depth + 1));
                stack.push((a, mid, depth + 1));
            }
        }
        Ok(false)
    }

    /// Returns a conservative lower bound on distance (in du) from `pos_px` to the Drag hit region at `t_ns`
    /// (`<= 0` if inside, `f64::NAN` if no analytic bound is available and subdivision is required).
    fn drag_clearance_du(
        &self,
        compiled: &CompiledProject,
        note_idx: usize,
        pos_px: [f64; 2],
        t_ns: i64,
        output_px: [f64; 2],
        rule_snap: &RuleEvalSnapshot,
    ) -> Result<f64, RuleAbort> {
        let entry = &self.playable_notes[note_idx];
        let sample_ns = match entry.info.hit_at {
            HitSampleAt::InputTime => t_ns,
            HitSampleAt::HitTime => entry.info.at_ns,
        };
        let (stage_now, _, _) =
            compiled
                .eval_scene_at(t_ns, output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: t_ns,
                    reason,
                })?;
        let stage_pt = stage_now.px_to_stage(pos_px);

        let (stage_geo, vars_geo, poses_geo) = if sample_ns == t_ns {
            compiled
                .eval_scene_at(t_ns, output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: t_ns,
                    reason,
                })?
        } else {
            compiled
                .eval_scene_at(sample_ns, output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: sample_ns,
                    reason,
                })?
        };
        let pose = &poses_geo[entry.node_idx];
        let hit_space = compute_hit_space(
            compiled, entry, pose, sample_ns, stage_geo, &vars_geo, &poses_geo, rule_snap,
        )
        .map_err(|reason| RuleAbort {
            time_ns: sample_ns,
            reason,
        })?;

        let custom_src = entry
            .info
            .hit_phase("drag")
            .or(entry.info.hit_region.as_ref());

        match custom_src {
            None => {
                // Default infinite strip: |x_hit| < 2.1 * wu.
                let Some(inv) = hit_space.inverse() else {
                    return Ok(f64::INFINITY);
                };
                let lp = inv.transform_point(stage_pt);
                let hw = NATIVE_WIDE_X_RANGE * stage_geo.wu_du();
                Ok(lp[0].abs() - hw)
            }
            Some(src) => {
                let tctx = make_note_tctx(compiled, entry, pose, sample_ns);
                let region = compiled
                    .eval_region_source(
                        src,
                        hit_space,
                        &tctx,
                        stage_geo,
                        &vars_geo,
                        &poses_geo,
                        rule_snap,
                        Some(entry.node_idx),
                        Some(hit_space),
                    )
                    .map_err(|reason| RuleAbort {
                        time_ns: sample_ns,
                        reason,
                    })?;
                Ok(region_clearance_du(&region, stage_pt))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_press_candidate(
        &self,
        compiled: &CompiledProject,
        t_ns: i64,
        stage: StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        wu_du: f64,
        win_p: f64,
        win_g: f64,
        win_b: f64,
        input: PressInput,
    ) -> Result<Option<(usize, f64, f64)>, RuleAbort> {
        let mut best: Option<(usize, f64, f64, f64)> = None; // (idx, dt, bad_bound, metric)
        let match_eps = MATCH_TIME_EPS;

        for (i, entry) in self.playable_notes.iter().enumerate() {
            let st = &self.notes[i];
            if matches!(st.phase, NotePhase::Completed(_)) || st.click_matched {
                continue;
            }
            let dt = delta_sec_ns(entry.info.at_ns, t_ns);
            if dt <= -win_g {
                continue;
            }
            if dt >= win_b {
                break; // sorted ascending by at_ns!
            }
            if let Some((_, best_dt, _, _)) = best
                && dt >= best_dt.abs() + match_eps
            {
                break;
            }

            let (spatial_ok, bad_bound, metric) = match input {
                PressInput::Key => (true, win_b, 0.0),
                PressInput::Pointer { stage_pt, .. } => self.eval_press_spatial(
                    compiled, i, stage_pt, t_ns, stage, vars, poses, rule_snap, wu_du, win_p, win_b,
                )?,
            };
            if !spatial_ok {
                continue;
            }
            // Early Bad upper bound check: nominal B is open (already checked `dt < win_b`),
            // narrowed B' is closed (`dt <= bad_bound`).
            if dt > bad_bound {
                continue;
            }

            let replace = match best {
                None => true,
                Some((best_idx, _, _, best_m)) => {
                    let best_kind = self.playable_notes[best_idx].note_type;
                    let cur_kind = entry.note_type;
                    match best_kind {
                        NoteType::Drag | NoteType::Flick => true,
                        NoteType::Tap | NoteType::Hold => {
                            let target_diff = (entry.info.at_ns
                                - self.playable_notes[best_idx].info.at_ns)
                                .abs() as f64
                                * 1e-9;
                            matches!(cur_kind, NoteType::Tap | NoteType::Hold)
                                && target_diff <= match_eps + 1e-12
                                && metric < best_m
                        }
                    }
                }
            };
            if replace {
                best = Some((i, dt, bad_bound, metric));
            }
        }

        Ok(best.map(|(i, dt, b, _)| (i, dt, b)))
    }

    #[allow(clippy::too_many_arguments)]
    fn find_flick_candidate(
        &self,
        compiled: &CompiledProject,
        t_ns: i64,
        stage: StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        wu_du: f64,
        win_f: f64,
        input: FlickInput,
    ) -> Result<Option<(usize, f64)>, RuleAbort> {
        let mut best: Option<(usize, f64, f64)> = None; // (idx, dt, metric)
        let match_eps = MATCH_TIME_EPS;

        for (i, entry) in self.playable_notes.iter().enumerate() {
            if entry.note_type != NoteType::Flick {
                continue;
            }
            let st = &self.notes[i];
            if matches!(st.phase, NotePhase::Completed(_)) || st.flick_matched {
                continue;
            }
            let dt = delta_sec_ns(entry.info.at_ns, t_ns);
            if dt <= -win_f {
                continue;
            }
            if dt >= win_f {
                break;
            }
            if let Some((_, best_dt, _)) = best
                && dt >= best_dt.abs() + match_eps
            {
                break;
            }

            let (ok, metric) = match input {
                FlickInput::Key => (true, 0.0),
                FlickInput::Pointer { stage_pt, .. } => {
                    let ok = self.test_note_spatial(
                        compiled,
                        i,
                        HitAction::Flick,
                        stage_pt,
                        t_ns,
                        stage,
                        vars,
                        poses,
                        rule_snap,
                        wu_du,
                    )?;
                    let m =
                        self.landing_metric(compiled, i, stage_pt, t_ns, stage, poses, wu_du)?;
                    (ok, m)
                }
            };
            if !ok {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_idx, _, best_m)) => {
                    let target_diff = (entry.info.at_ns - self.playable_notes[best_idx].info.at_ns)
                        .abs() as f64
                        * 1e-9;
                    target_diff <= match_eps + 1e-12 && metric < best_m
                }
            };
            if replace {
                best = Some((i, dt, metric));
            }
        }
        Ok(best.map(|(i, dt, _)| (i, dt)))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_press_spatial(
        &self,
        compiled: &CompiledProject,
        playable_idx: usize,
        stage_pt: [f64; 2],
        t_ns: i64,
        stage: StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        wu_du: f64,
        win_p: f64,
        win_b: f64,
    ) -> Result<(bool, f64, f64), RuleAbort> {
        let entry = &self.playable_notes[playable_idx];
        let sample_ns = match entry.info.hit_at {
            HitSampleAt::InputTime => t_ns,
            HitSampleAt::HitTime => entry.info.at_ns,
        };
        let (st_g, vars_g, poses_g_owned);
        let (stage_g, vars_ref, poses_ref) = if sample_ns == t_ns {
            (stage, vars, poses)
        } else {
            let res = compiled
                .eval_scene_at(sample_ns, stage.output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: sample_ns,
                    reason,
                })?;
            st_g = res.0;
            vars_g = res.1;
            poses_g_owned = res.2;
            (st_g, &vars_g, poses_g_owned.as_slice())
        };
        let pose = &poses_ref[entry.node_idx];
        let metric = landing_manhattan_wu(pose.landing, stage_pt, stage_g.wu_du());
        let hit_space = compute_hit_space(
            compiled, entry, pose, sample_ns, stage_g, vars_ref, poses_ref, rule_snap,
        )
        .map_err(|reason| RuleAbort {
            time_ns: sample_ns,
            reason,
        })?;

        let custom_src = entry
            .info
            .hit_phase("press")
            .or(entry.info.hit_region.as_ref());

        match custom_src {
            None => {
                // Default band with `hit.transform.scale` width extension and early Bad shrinkage!
                let Some(inv) = hit_space.inverse() else {
                    return Ok((false, win_b, metric));
                };
                let lp = inv.transform_point(stage_pt);
                let d_wu = lp[0].abs() / wu_du.max(1e-6);
                if d_wu >= NATIVE_TAP_HOLD_X_RANGE {
                    return Ok((false, win_b, metric));
                }
                let bad_bound = if d_wu > NATIVE_BAD_SHRINK_X {
                    win_b - (d_wu - NATIVE_BAD_SHRINK_X) * win_p * 0.5
                } else {
                    win_b
                };
                Ok((true, bad_bound, metric))
            }
            Some(src) => {
                let tctx = make_note_tctx(compiled, entry, pose, sample_ns);
                let region = compiled
                    .eval_region_source(
                        src,
                        hit_space,
                        &tctx,
                        stage_g,
                        vars_ref,
                        poses_ref,
                        rule_snap,
                        Some(entry.node_idx),
                        Some(hit_space),
                    )
                    .map_err(|reason| RuleAbort {
                        time_ns: sample_ns,
                        reason,
                    })?;
                // Custom region uses flat base time windows (no early Bad shrinkage).
                Ok((region.contains(stage_pt), win_b, metric))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn test_note_spatial(
        &self,
        compiled: &CompiledProject,
        playable_idx: usize,
        action: HitAction,
        stage_pt: [f64; 2],
        t_ns: i64,
        stage: StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        rule_snap: &RuleEvalSnapshot,
        wu_du: f64,
    ) -> Result<bool, RuleAbort> {
        let entry = &self.playable_notes[playable_idx];
        let sample_ns = match entry.info.hit_at {
            HitSampleAt::InputTime => t_ns,
            HitSampleAt::HitTime => entry.info.at_ns,
        };
        let (st_g, vars_g, poses_g_owned);
        let (stage_g, vars_ref, poses_ref) = if sample_ns == t_ns {
            (stage, vars, poses)
        } else {
            let res = compiled
                .eval_scene_at(sample_ns, stage.output_px, rule_snap)
                .map_err(|reason| RuleAbort {
                    time_ns: sample_ns,
                    reason,
                })?;
            st_g = res.0;
            vars_g = res.1;
            poses_g_owned = res.2;
            (st_g, &vars_g, poses_g_owned.as_slice())
        };
        let pose = &poses_ref[entry.node_idx];
        let hit_space = compute_hit_space(
            compiled, entry, pose, sample_ns, stage_g, vars_ref, poses_ref, rule_snap,
        )
        .map_err(|reason| RuleAbort {
            time_ns: sample_ns,
            reason,
        })?;

        let phase_src = entry.info.hit_phase(action.as_str());
        let custom_src = phase_src.or(entry.info.hit_region.as_ref());

        match custom_src {
            None => {
                let Some(inv) = hit_space.inverse() else {
                    return Ok(false);
                };
                let lp = inv.transform_point(stage_pt);
                let d_wu = lp[0].abs() / wu_du.max(1e-6);
                let limit = match action {
                    HitAction::Press | HitAction::Sustain => NATIVE_TAP_HOLD_X_RANGE,
                    HitAction::Drag | HitAction::Flick | HitAction::Release => NATIVE_WIDE_X_RANGE,
                };
                Ok(d_wu < limit)
            }
            Some(src) => {
                let tctx = make_note_tctx(compiled, entry, pose, sample_ns);
                let region = compiled
                    .eval_region_source(
                        src,
                        hit_space,
                        &tctx,
                        stage_g,
                        vars_ref,
                        poses_ref,
                        rule_snap,
                        Some(entry.node_idx),
                        Some(hit_space),
                    )
                    .map_err(|reason| RuleAbort {
                        time_ns: sample_ns,
                        reason,
                    })?;
                Ok(region.contains(stage_pt))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn landing_metric(
        &self,
        compiled: &CompiledProject,
        playable_idx: usize,
        stage_pt: [f64; 2],
        t_ns: i64,
        stage: StageLayout,
        poses: &[EvaluatedNodePose],
        wu_du: f64,
    ) -> Result<f64, RuleAbort> {
        let entry = &self.playable_notes[playable_idx];
        let pose = if entry.info.hit_at == HitSampleAt::HitTime && entry.info.at_ns != t_ns {
            let snap = self.rule_snapshot();
            let (_, _, p) = compiled
                .eval_scene_at(entry.info.at_ns, stage.output_px, &snap)
                .map_err(|reason| RuleAbort {
                    time_ns: entry.info.at_ns,
                    reason,
                })?;
            p[entry.node_idx].landing
        } else {
            poses[entry.node_idx].landing
        };
        Ok(landing_manhattan_wu(pose, stage_pt, wu_du))
    }

    fn update_pointer_gates(
        &mut self,
        key: (u32, u64),
        stage_pt: [f64; 2],
        active_gates: &[ActiveGate],
    ) {
        let locks = self.gate_locks.entry(key).or_default();
        // Remove all transient OnExit entries; re-evaluate active gates now.
        locks.retain(|l| l.release() != GateRelease::OnExit);
        for ag in active_gates {
            if ag.region.contains(stage_pt) {
                let already = locks.iter().any(|l| l.gate_idx == ag.gate_idx);
                if !already {
                    locks.push(GateLockEntry {
                        gate_idx: ag.gate_idx,
                        release_code: GateLockEntry::release_to_u8(ag.release),
                        deny: ag.deny.iter().map(|a| action_to_u8(*a)).collect(),
                    });
                }
            }
        }
        if locks.is_empty() {
            self.gate_locks.remove(&key);
        }
    }

    fn is_pointer_denied(&self, key: (u32, u64), action: HitAction) -> bool {
        let code = action_to_u8(action);
        self.gate_locks
            .get(&key)
            .is_some_and(|locks| locks.iter().any(|l| l.deny.contains(&code)))
    }

    fn is_pointer_locked_for_action(&self, key: (u32, u64), action: HitAction) -> bool {
        let code = action_to_u8(action);
        self.gate_locks.get(&key).is_some_and(|locks| {
            locks
                .iter()
                .any(|l| l.release() != GateRelease::OnExit && l.deny.contains(&code))
        })
    }

    /// Exact 5-step atomic judgement batch transaction (events-and-effects.zh-CN.md Section 1).
    fn commit_judgement_batch(
        &mut self,
        compiled: &CompiledProject,
        judge_t_ns: i64,
        music_t_ns: i64,
        output_px: [f64; 2],
        batch_finals: &mut [(usize, PhigrosGrade, f64)],
    ) -> Result<(), RuleAbort> {
        // Step 1: sort final judgements by `(at_ns, at_beat_f64, id)` and assign event sequence numbers.
        batch_finals.sort_by(|a, b| {
            let na = &self.playable_notes[a.0].info;
            let nb = &self.playable_notes[b.0].info;
            na.at_ns
                .cmp(&nb.at_ns)
                .then_with(|| na.at_beat_f64.total_cmp(&nb.at_beat_f64))
                .then_with(|| na.id.cmp(&nb.id))
        });

        let mut new_events: Vec<JudgementEvent> = Vec::with_capacity(batch_finals.len());
        let mut next_perfect = self.perfect;
        let mut next_good = self.good;
        let mut next_early_good = self.early_good;
        let mut next_late_good = self.late_good;
        let mut next_bad = self.bad;
        let mut next_miss = self.miss;
        let mut next_combo = self.combo;
        let mut next_max_combo = self.max_combo;
        let mut next_timing_stats = self.timing_stats.clone();
        let mut seq_cursor = self.next_event_seq;

        for &(p_idx, grade, dt) in batch_finals.iter() {
            match grade {
                PhigrosGrade::Perfect => {
                    next_perfect += 1;
                    next_combo += 1;
                    next_max_combo = next_max_combo.max(next_combo);
                    if dt.is_finite() && dt.abs() < 1.0 {
                        next_timing_stats.record_ms(-dt * 1000.0);
                    }
                }
                PhigrosGrade::Good => {
                    next_good += 1;
                    if dt >= 0.0 {
                        next_early_good += 1;
                    } else {
                        next_late_good += 1;
                    }
                    next_combo += 1;
                    next_max_combo = next_max_combo.max(next_combo);
                    if dt.is_finite() && dt.abs() < 1.0 {
                        next_timing_stats.record_ms(-dt * 1000.0);
                    }
                }
                PhigrosGrade::Bad => {
                    next_bad += 1;
                    next_combo = 0;
                }
                PhigrosGrade::Miss => {
                    next_miss += 1;
                    next_combo = 0;
                }
            }
            new_events.push(JudgementEvent {
                seq: seq_cursor,
                note_id: self.playable_notes[p_idx].info.id.clone(),
                note_idx: p_idx,
                judge_time_ns: judge_t_ns,
                music_time_ns: music_t_ns,
                delta_sec: dt,
                grade,
            });
            seq_cursor += 1;
        }

        let n = self.playable_notes.len() as i128;
        let next_base_score = if n == 0 {
            1_000_000
        } else {
            let num = 900_000_i128 * (next_perfect as i128)
                + 585_000_i128 * (next_good as i128)
                + 100_000_i128 * (next_max_combo as i128);
            ((2 * num + n) / (2 * n)) as i64
        };

        // Step 2: clone working state, once-run bits, and old chartScore; execute `judged` hooks.
        let mut work_state = self.state.clone();
        let mut work_once = self.hook_once_run.clone();
        let old_chart_score = self.chart_score;
        let mut staged_emits: Vec<String> = Vec::new();

        let t_sec = judge_t_ns as f64 * 1e-9;
        let beat = compiled.timeline.beat_at_ns(judge_t_ns);
        let tctx = TrackSampleCtx {
            beat,
            second: t_sec,
            ..TrackSampleCtx::default()
        };
        let vp_aspect = output_px[0].max(1.0) / output_px[1].max(1.0);

        // Pre-evaluate scene once with committed state for hook/score expressions if needed.
        let committed_snap = self.rule_snapshot();
        let (stage_opt, vars_map, poses_vec) =
            if compiled.hooks.is_empty() && compiled.score_expr.is_none() {
                (None, BTreeMap::new(), Vec::new())
            } else {
                match compiled.eval_scene_at(judge_t_ns, output_px, &committed_snap) {
                    Ok((st, vm, pv)) => (Some(st), vm, pv),
                    Err(_) => (None, BTreeMap::new(), Vec::new()),
                }
            };

        let mut judged_hooks: Vec<usize> = compiled
            .hooks
            .iter()
            .enumerate()
            .filter(|(_, h)| h.on == HookTrigger::Judged)
            .map(|(i, _)| i)
            .collect();
        judged_hooks
            .sort_by_key(|&hi| (compiled.hooks[hi].priority, compiled.hooks[hi].decl_index));

        for hi in judged_hooks {
            let hk = &compiled.hooks[hi];
            for ev in &new_events {
                if hk.once == HookOnce::Run && work_once[hi] {
                    break;
                }
                if let Some(ref target_note) = hk.note
                    && target_note != &ev.note_id
                {
                    continue;
                }
                let work_snap = RuleEvalSnapshot {
                    state: work_state.clone(),
                    base_score: next_base_score,
                    chart_score: old_chart_score,
                    event_grade: Some(to_expr_grade(ev.grade)),
                    signals: BTreeMap::new(),
                    combo_tint: LinearColor::WHITE,
            mode_vars: BTreeMap::new(),
            rule_mode: true,
                };
                let cond = match &hk.when {
                    None => true,
                    Some(CompiledWhen::Bool(b)) => *b,
                    Some(CompiledWhen::Expr(ast)) => compiled
                        .eval_expr_in_context(
                            ast, tctx, stage_opt, vp_aspect, &vars_map, &poses_vec, &work_snap,
                            None, None,
                        )
                        .and_then(|v| v.as_bool())
                        .map_err(|reason| {
                            let err = RuleAbort {
                                time_ns: judge_t_ns,
                                reason: format!("hook `{}` when failed: {reason}", hk.id),
                            };
                            self.aborted = Some(err.clone());
                            err
                        })?,
                };
                if !cond {
                    continue;
                }
                if hk.once == HookOnce::Run {
                    work_once[hi] = true;
                }
                for cmd in &hk.commands {
                    let cmd_snap = RuleEvalSnapshot {
                        state: work_state.clone(),
                        base_score: next_base_score,
                        chart_score: old_chart_score,
                        event_grade: Some(to_expr_grade(ev.grade)),
                        signals: BTreeMap::new(),
                        combo_tint: LinearColor::WHITE,
                        mode_vars: BTreeMap::new(),
                        rule_mode: true,
                    };
                    match cmd {
                        CompiledHookCommand::Set { target, value } => {
                            let next_val = eval_cmd_val(
                                compiled, value, tctx, stage_opt, vp_aspect, &vars_map, &poses_vec,
                                &cmd_snap,
                            )
                            .map_err(|reason| {
                                let err = RuleAbort {
                                    time_ns: judge_t_ns,
                                    reason: format!(
                                        "hook `{}` set `{target}` failed: {reason}",
                                        hk.id
                                    ),
                                };
                                self.aborted = Some(err.clone());
                                err
                            })?;
                            work_state.insert(target.clone(), next_val);
                        }
                        CompiledHookCommand::Add { target, value } => {
                            let delta = eval_cmd_val(
                                compiled, value, tctx, stage_opt, vp_aspect, &vars_map, &poses_vec,
                                &cmd_snap,
                            )
                            .and_then(|sv| match sv {
                                StateValue::Int(i) => Ok(i),
                                _ => Err("add requires integer".to_string()),
                            })
                            .map_err(|reason| {
                                let err = RuleAbort {
                                    time_ns: judge_t_ns,
                                    reason: format!(
                                        "hook `{}` add `{target}` failed: {reason}",
                                        hk.id
                                    ),
                                };
                                self.aborted = Some(err.clone());
                                err
                            })?;
                            let cur = match work_state.get(target) {
                                Some(StateValue::Int(i)) => *i,
                                _ => {
                                    let err = RuleAbort {
                                        time_ns: judge_t_ns,
                                        reason: format!("state `{target}` is not an integer"),
                                    };
                                    self.aborted = Some(err.clone());
                                    return Err(err);
                                }
                            };
                            let sum = cur.checked_add(delta).ok_or_else(|| {
                                let err = RuleAbort {
                                    time_ns: judge_t_ns,
                                    reason: format!("state `{target}` integer overflow"),
                                };
                                self.aborted = Some(err.clone());
                                err
                            })?;
                            if !(SAFE_INT_MIN..=SAFE_INT_MAX).contains(&sum) {
                                let err = RuleAbort {
                                    time_ns: judge_t_ns,
                                    reason: format!(
                                        "state `{target}` value {sum} out of safe range"
                                    ),
                                };
                                self.aborted = Some(err.clone());
                                return Err(err);
                            }
                            work_state.insert(target.clone(), StateValue::Int(sum));
                        }
                        CompiledHookCommand::Emit { name } => {
                            staged_emits.push(name.clone());
                        }
                    }
                }
            }
        }

        // Step 3: evaluate `rules.score` ONCE for this batch!
        let score_snap = RuleEvalSnapshot {
            state: work_state.clone(),
            base_score: next_base_score,
            chart_score: old_chart_score,
            event_grade: None,
            signals: BTreeMap::new(),
            combo_tint: LinearColor::WHITE,
            mode_vars: BTreeMap::new(),
            rule_mode: true,
        };
        let new_chart_score = match &compiled.score_expr {
            None => next_base_score,
            Some(CompiledSource::Const(c)) => *c,
            Some(CompiledSource::Track(t)) => {
                crate::pzc::channel::eval_discrete_track(t, tctx.domain_value(t.over))
            }
            Some(CompiledSource::Expr(ast)) => compiled
                .eval_expr_in_context(
                    ast,
                    tctx,
                    stage_opt,
                    vp_aspect,
                    &vars_map,
                    &poses_vec,
                    &score_snap,
                    None,
                    None,
                )
                .and_then(|v| v.as_int())
                .map_err(|reason| {
                    let err = RuleAbort {
                        time_ns: judge_t_ns,
                        reason: format!("rules.score evaluation failed: {reason}"),
                    };
                    self.aborted = Some(err.clone());
                    err
                })?,
        };
        if !(SAFE_INT_MIN..=SAFE_INT_MAX).contains(&new_chart_score) {
            let err = RuleAbort {
                time_ns: judge_t_ns,
                reason: format!("chartScore {new_chart_score} out of safe integer range"),
            };
            self.aborted = Some(err.clone());
            return Err(err);
        }

        // Step 4: execute `scoreCrossedUp` hooks where `old < threshold <= new` (emit-only).
        let mut crossed_hooks: Vec<usize> = compiled
            .hooks
            .iter()
            .enumerate()
            .filter(|(_, h)| h.on == HookTrigger::ScoreCrossedUp)
            .map(|(i, _)| i)
            .collect();
        crossed_hooks
            .sort_by_key(|&hi| (compiled.hooks[hi].priority, compiled.hooks[hi].decl_index));

        for hi in crossed_hooks {
            let hk = &compiled.hooks[hi];
            if hk.once == HookOnce::Run && work_once[hi] {
                continue;
            }
            let thresh = hk.threshold.unwrap_or(i64::MAX);
            if !(old_chart_score < thresh && thresh <= new_chart_score) {
                continue;
            }
            let cross_snap = RuleEvalSnapshot {
                state: work_state.clone(),
                base_score: next_base_score,
                chart_score: new_chart_score,
                event_grade: None,
                signals: BTreeMap::new(),
                combo_tint: LinearColor::WHITE,
                mode_vars: BTreeMap::new(),
                rule_mode: true,
            };
            let cond = match &hk.when {
                None => true,
                Some(CompiledWhen::Bool(b)) => *b,
                Some(CompiledWhen::Expr(ast)) => compiled
                    .eval_expr_in_context(
                        ast,
                        tctx,
                        stage_opt,
                        vp_aspect,
                        &vars_map,
                        &poses_vec,
                        &cross_snap,
                        None,
                        None,
                    )
                    .and_then(|v| v.as_bool())
                    .map_err(|reason| {
                        let err = RuleAbort {
                            time_ns: judge_t_ns,
                            reason: format!("scoreCrossedUp `{}` when failed: {reason}", hk.id),
                        };
                        self.aborted = Some(err.clone());
                        err
                    })?,
            };
            if !cond {
                continue;
            }
            if hk.once == HookOnce::Run {
                work_once[hi] = true;
            }
            for cmd in &hk.commands {
                if let CompiledHookCommand::Emit { name } = cmd {
                    staged_emits.push(name.clone());
                }
            }
        }

        // Step 5: atomic commit!
        self.perfect = next_perfect;
        self.good = next_good;
        self.early_good = next_early_good;
        self.late_good = next_late_good;
        self.bad = next_bad;
        self.miss = next_miss;
        self.combo = next_combo;
        self.max_combo = next_max_combo;
        self.timing_stats = next_timing_stats;
        self.base_score = next_base_score;
        self.chart_score = new_chart_score;
        self.state = work_state;
        self.hook_once_run = work_once;
        self.next_event_seq = seq_cursor;
        self.judgement_log.extend(new_events);

        for name in staged_emits {
            self.emitted_signals.push(EmittedSignalRecord {
                name,
                music_time_ns: music_t_ns,
                judge_time_ns: judge_t_ns,
                seq: self.next_signal_seq,
            });
            self.next_signal_seq += 1;
        }
        Ok(())
    }

    fn emit_hitsound_const(
        &mut self,
        playable_idx: usize,
        music_t_ns: i64,
        immediate: bool,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        if self
            .suppress_sound_and_fx_until_ns
            .is_some_and(|s| music_t_ns <= s)
        {
            return;
        }
        let key = (self.generation, playable_idx, 0u8);
        if !self.emitted_audio_keys.insert(key) {
            return;
        }
        let entry = &self.playable_notes[playable_idx];
        let default_slot = match entry.note_type {
            NoteType::Tap | NoteType::Hold => 0u32,
            NoteType::Drag => 1u32,
            NoteType::Flick => 2u32,
        };
        let sound_slot = match &entry.info.feedback_sound {
            Some(CompiledSource::Const(aid)) => self
                .custom_hitsound_slots
                .get(aid)
                .copied()
                .unwrap_or(default_slot),
            _ => default_slot,
        };
        let gain = match &entry.info.feedback_gain {
            Some(crate::pzc::CompiledNumber::Source(CompiledSource::Const(v))) => *v,
            _ => 1.0,
        }
        .clamp(0.0, 2.0) as f32;
        audio_out.push(AudioTrigger::PlayHitsound {
            id: sound_slot,
            gain,
            at_music_time: if immediate {
                None
            } else {
                Some(MusicTime::from_nanos(music_t_ns))
            },
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_hitsound(
        &mut self,
        compiled: &CompiledProject,
        playable_idx: usize,
        music_t_ns: i64,
        stage: &StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        snap: &RuleEvalSnapshot,
        immediate: bool,
        audio_out: &mut Vec<AudioTrigger>,
    ) {
        if self
            .suppress_sound_and_fx_until_ns
            .is_some_and(|s| music_t_ns <= s)
        {
            return;
        }
        let key = (self.generation, playable_idx, 0u8);
        if !self.emitted_audio_keys.insert(key) {
            return;
        }
        let entry = &self.playable_notes[playable_idx];
        let default_slot = match entry.note_type {
            NoteType::Tap | NoteType::Hold => 0u32,
            NoteType::Drag => 1u32,
            NoteType::Flick => 2u32,
        };
        let tctx = make_note_tctx(compiled, entry, &poses[entry.node_idx], music_t_ns);
        let vp_aspect = stage.output_px[0] / stage.output_px[1];
        let sound_slot = entry
            .info
            .feedback_sound
            .as_ref()
            .and_then(|src| match src {
                CompiledSource::Const(aid) => self.custom_hitsound_slots.get(aid).copied(),
                CompiledSource::Track(t) => {
                    let aid =
                        crate::pzc::channel::eval_discrete_track(t, tctx.domain_value(t.over));
                    self.custom_hitsound_slots.get(&aid).copied()
                }
                CompiledSource::Expr(ast) => compiled
                    .eval_expr_in_context(
                        ast,
                        tctx,
                        Some(*stage),
                        vp_aspect,
                        vars,
                        poses,
                        snap,
                        Some(entry.node_idx),
                        None,
                    )
                    .ok()
                    .and_then(|v| v.as_asset().ok().map(ToString::to_string))
                    .and_then(|aid| self.custom_hitsound_slots.get(&aid).copied()),
            })
            .unwrap_or(default_slot);

        let gain = entry
            .info
            .feedback_gain
            .as_ref()
            .and_then(|g| {
                let env = crate::pzc::compiler::ProjectEvalEnv {
                    compiled,
                    tctx,
                    stage: Some(*stage),
                    viewport_aspect: vp_aspect,
                    rule_snap: snap,
                    var_values: crate::pzc::VarLookup::Map(vars),
                    node_poses: crate::pzc::compiler::PoseView::Ready(poses),
                    self_idx: Some(entry.node_idx),
                    parent_idx: compiled.nodes[entry.node_idx].parent_idx,
                    base_pose: None,
                    anim_value: None,
                    auto_progress: None,
                    hit_space: None,
                };
                g.eval(&tctx, &env).ok()
            })
            .unwrap_or(1.0)
            .clamp(0.0, 2.0) as f32;

        audio_out.push(AudioTrigger::PlayHitsound {
            id: sound_slot,
            gain,
            at_music_time: if immediate {
                None
            } else {
                Some(MusicTime::from_nanos(music_t_ns))
            },
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_hit_effect(
        &mut self,
        compiled: &CompiledProject,
        playable_idx: usize,
        music_t_ns: i64,
        stage: &StageLayout,
        vars: &BTreeMap<String, ExprValue>,
        poses: &[EvaluatedNodePose],
        snap: &RuleEvalSnapshot,
        is_good: bool,
        tick_idx: u32,
    ) {
        self.spawn_hit_effect_with_vars(
            compiled,
            playable_idx,
            music_t_ns,
            stage,
            crate::pzc::VarLookup::Map(vars),
            poses,
            snap,
            is_good,
            tick_idx,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_hit_effect_with_vars(
        &mut self,
        compiled: &CompiledProject,
        playable_idx: usize,
        music_t_ns: i64,
        stage: &StageLayout,
        vars: crate::pzc::VarLookup<'_>,
        poses: &[EvaluatedNodePose],
        snap: &RuleEvalSnapshot,
        is_good: bool,
        tick_idx: u32,
    ) {
        if self
            .suppress_sound_and_fx_until_ns
            .is_some_and(|s| music_t_ns <= s)
        {
            return;
        }
        let entry = &self.playable_notes[playable_idx];
        let pose = &poses[entry.node_idx];
        let land_stage = pose.landing.transform_point([0.0, 0.0]);
        let px = stage.stage_to_px(land_stage);
        let tctx = make_note_tctx(compiled, entry, pose, music_t_ns);
        let vp_aspect = stage.output_px[0] / stage.output_px[1];
        let env = crate::pzc::compiler::ProjectEvalEnv {
            compiled,
            tctx,
            stage: Some(*stage),
            viewport_aspect: vp_aspect,
            rule_snap: snap,
            var_values: vars,
            node_poses: crate::pzc::compiler::PoseView::Ready(poses),
            self_idx: Some(entry.node_idx),
            parent_idx: compiled.nodes[entry.node_idx].parent_idx,
            base_pose: None,
            anim_value: None,
            auto_progress: None,
            hit_space: None,
        };
        let z_index = entry
            .info
            .feedback_z_index
            .as_ref()
            .and_then(|z| z.eval(&tctx, &env).ok())
            .unwrap_or(7.0) as f32;
        let tint_override = entry
            .info
            .feedback_tint
            .as_ref()
            .and_then(|c| c.eval(&tctx, &env).ok())
            .map(|c| {
                let s = c.to_srgb_f32();
                [s[0], s[1], s[2]]
            });

        self.active_effects.push(ActiveHitEffect {
            note_id: entry.note_ordinal,
            spawn_sec: music_t_ns as f64 * 1e-9,
            world_pos_px: [px[0] as f32, px[1] as f32],
            rot_rad: pose.world_rotation.to_radians() as f32,
            is_good,
            tint_override,
            seed: native_fx_seed(entry.note_ordinal, tick_idx),
            z_index,
        });
    }

    /// Evaluates the scene at exact `effect_t_ns` so hit-effect landing positions on moving
    /// judge lines stay accurate across arbitrary frame cadences.
    fn spawn_hit_effect_at(
        &mut self,
        compiled: &CompiledProject,
        playable_idx: usize,
        effect_t_ns: i64,
        output_px: [f64; 2],
        is_good: bool,
        tick_idx: u32,
    ) {
        if self
            .suppress_sound_and_fx_until_ns
            .is_some_and(|s| effect_t_ns <= s)
        {
            return;
        }
        let node_idx = self.playable_notes[playable_idx].node_idx;
        let snap = self.visual_snapshot(compiled, effect_t_ns);
        let mut scratch = std::mem::take(&mut self.hit_eval_scratch);
        let eval_res = compiled.eval_single_node_pose_at(
            node_idx,
            effect_t_ns,
            output_px,
            &snap,
            &mut scratch,
        );
        if eval_res.is_ok() {
            let vars = if scratch.single_gen > 0
                && !compiled.has_member_animators
                && !compiled.any_var_needs_nodes
                && !compiled.stage_aspect.uses_expr()
            {
                crate::pzc::VarLookup::DenseGen(
                    &scratch.var_values,
                    &scratch.var_gen,
                    scratch.single_gen,
                )
            } else {
                crate::pzc::VarLookup::Dense(&scratch.var_values)
            };
            self.spawn_hit_effect_with_vars(
                compiled,
                playable_idx,
                effect_t_ns,
                &scratch.stage,
                vars,
                &scratch.poses,
                &snap,
                is_good,
                tick_idx,
            );
        }
        self.hit_eval_scratch = scratch;
    }

    /// Emits periodic half-beat Hold hit-effect ticks (`at_beat + k / 2`) while a Hold is active
    /// or settled cleanly until its tail time.
    fn emit_hold_effect_ticks(
        &mut self,
        compiled: &CompiledProject,
        music_time_ns: i64,
        output_px: [f64; 2],
    ) {
        let horizon_ns = music_time_ns.saturating_sub(1_600_000_000);
        while self.hold_tick_cursor < self.hold_playable_indices.len() {
            let hi = self.hold_playable_indices[self.hold_tick_cursor];
            let entry = &self.playable_notes[hi];
            let until_ns = entry.info.until_ns.unwrap_or(entry.info.at_ns);
            if until_ns > music_time_ns {
                break;
            }
            let st = self.notes[hi];
            let done = match st.phase {
                NotePhase::Completed(PhigrosGrade::Miss | PhigrosGrade::Bad) => true,
                NotePhase::Completed(_) => {
                    let next_beat =
                        entry.info.at_beat_f64 + (st.hold_next_tick_k.max(1) as f64) * 0.5;
                    let next_ns =
                        (compiled.timeline.beat_f64_to_sec(next_beat) * 1e9).round() as i64;
                    next_ns >= until_ns
                }
                _ => false,
            };
            if done {
                self.hold_tick_cursor += 1;
            } else {
                break;
            }
        }
        for idx_pos in self.hold_tick_cursor..self.hold_playable_indices.len() {
            let i = self.hold_playable_indices[idx_pos];
            let at_ns = self.playable_notes[i].info.at_ns;
            if music_time_ns < at_ns {
                break;
            }
            let st = self.notes[i];
            if !st.hold_sound_played {
                continue;
            }
            let is_good = match st.phase {
                NotePhase::Holding => st.hold_head_grade == Some(PhigrosGrade::Good),
                NotePhase::Completed(PhigrosGrade::Perfect) => false,
                NotePhase::Completed(PhigrosGrade::Good) => true,
                _ => continue,
            };
            let until_ns = self.playable_notes[i].info.until_ns.unwrap_or(at_ns);
            if until_ns <= at_ns {
                continue;
            }
            let start_beat = self.playable_notes[i].info.at_beat_f64;
            let mut k = st.hold_next_tick_k.max(1);
            let mut emitted = 0u32;
            while emitted < 256 {
                let tick_beat = start_beat + (k as f64) * 0.5;
                let tick_sec = compiled.timeline.beat_f64_to_sec(tick_beat);
                let tick_ns = (tick_sec * 1e9).round() as i64;
                if tick_ns > music_time_ns || tick_ns >= until_ns {
                    break;
                }
                if tick_ns >= horizon_ns {
                    self.spawn_hit_effect_at(compiled, i, tick_ns, output_px, is_good, k);
                }
                k = k.saturating_add(1);
                emitted += 1;
            }
            self.notes[i].hold_next_tick_k = k;
        }
    }

    pub fn snapshot(&self) -> RuleSnapshot {
        let mut st_enc = BTreeMap::new();
        for (k, v) in &self.state {
            match *v {
                StateValue::Int(i) => {
                    st_enc.insert(k.clone(), (0u8, i));
                }
                StateValue::Bool(b) => {
                    st_enc.insert(k.clone(), (1u8, i64::from(b)));
                }
            }
        }
        let mut held_keys: Vec<_> = self.held_keys.iter().copied().collect();
        held_keys.sort_unstable();
        let mut emitted_audio_keys: Vec<_> = self.emitted_audio_keys.iter().copied().collect();
        emitted_audio_keys.sort_unstable();
        RuleSnapshot {
            emitted_audio_keys,
            notes: self.notes.clone(),
            // JSON object keys cannot encode (device, pointer) pairs. Ordered
            // entries also make checkpoints deterministic across hash seeds.
            fingers: self.fingers.iter().map(|(&k, v)| (k, v.clone())).collect(),
            held_keys,
            gate_locks: self
                .gate_locks
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            state: st_enc,
            hook_once_run: self.hook_once_run.clone(),
            emitted_signals: self.emitted_signals.clone(),
            judgement_log: self.judgement_log.clone(),
            active_effects: self.active_effects.clone(),
            perfect: self.perfect,
            good: self.good,
            early_good: self.early_good,
            late_good: self.late_good,
            bad: self.bad,
            miss: self.miss,
            combo: self.combo,
            max_combo: self.max_combo,
            base_score: self.base_score,
            chart_score: self.chart_score,
            profile: self.profile.clone(),
            last_judge_ns: self.last_judge_ns,
            last_music_ns: self.last_music_ns,
            next_event_seq: self.next_event_seq,
            next_signal_seq: self.next_signal_seq,
            display_score: self.display_score.clone(),
            display_std_dev_ms: self.display_std_dev_ms.clone(),
            timing_stats: self.timing_stats.clone(),
            generation: self.generation,
        }
    }

    pub fn restore(&mut self, snap: RuleSnapshot) {
        self.notes = snap.notes;
        self.fingers = snap.fingers.into_iter().collect();
        self.held_keys = snap.held_keys.into_iter().collect();
        self.gate_locks = snap.gate_locks.into_iter().collect();
        self.state = snap
            .state
            .into_iter()
            .map(|(k, (ty, v))| {
                (
                    k,
                    if ty == 0 {
                        StateValue::Int(v)
                    } else {
                        StateValue::Bool(v != 0)
                    },
                )
            })
            .collect();
        self.hook_once_run = snap.hook_once_run;
        self.emitted_signals = snap.emitted_signals;
        self.judgement_log = snap.judgement_log;
        self.active_effects = snap.active_effects;
        self.perfect = snap.perfect;
        self.good = snap.good;
        self.early_good = snap.early_good;
        self.late_good = snap.late_good;
        self.bad = snap.bad;
        self.miss = snap.miss;
        self.combo = snap.combo;
        self.max_combo = snap.max_combo;
        self.base_score = snap.base_score;
        self.chart_score = snap.chart_score;
        self.profile = snap.profile;
        self.last_judge_ns = snap.last_judge_ns;
        self.last_music_ns = snap.last_music_ns;
        self.next_event_seq = snap.next_event_seq;
        self.next_signal_seq = snap.next_signal_seq;
        self.display_score = snap.display_score;
        self.display_std_dev_ms = snap.display_std_dev_ms;
        self.timing_stats = snap.timing_stats;
        self.generation = snap.generation;
        self.aborted = None;
        self.emitted_audio_keys = snap.emitted_audio_keys.into_iter().collect();
        self.autoplay_cursor = 0;
        self.hold_tick_cursor = 0;
    }
}

#[inline]
fn note_audio_needs_scene(info: &CompiledNoteInfo) -> bool {
    let sound_dynamic = matches!(
        &info.feedback_sound,
        Some(CompiledSource::Track(_) | CompiledSource::Expr(_))
    );
    let gain_dynamic = match &info.feedback_gain {
        None | Some(crate::pzc::CompiledNumber::Source(CompiledSource::Const(_))) => false,
        Some(_) => true,
    };
    sound_dynamic || gain_dynamic
}

#[derive(Copy, Clone, Debug)]
enum PressInput {
    Pointer { stage_pt: [f64; 2] },
    Key,
}

#[derive(Copy, Clone, Debug)]
enum FlickInput {
    Pointer { key: (u32, u64), stage_pt: [f64; 2] },
    Key,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SweepOutcome {
    Hit,
    Miss,
    BlockedAndLocked,
}

struct ActiveGate {
    gate_idx: usize,
    region: Arc<EvalRegion>,
    deny: Vec<HitAction>,
    release: GateRelease,
}

fn eval_active_gates(
    compiled: &CompiledProject,
    t_ns: i64,
    stage: StageLayout,
    vars: &BTreeMap<String, ExprValue>,
    poses: &[EvaluatedNodePose],
    rule_snap: &RuleEvalSnapshot,
) -> Result<Vec<ActiveGate>, String> {
    let mut out = Vec::new();
    let t_sec = t_ns as f64 * 1e-9;
    let beat = compiled.timeline.beat_at_ns(t_ns);
    let tctx = TrackSampleCtx {
        beat,
        second: t_sec,
        ..TrackSampleCtx::default()
    };
    let vp_aspect = stage.output_px[0] / stage.output_px[1];

    for (gi, g) in compiled.gates.iter().enumerate() {
        if t_ns < g.start_ns || t_ns >= g.end_ns {
            continue;
        }
        let enabled = match &g.enabled {
            None => true,
            Some(CompiledSource::Const(b)) => *b,
            Some(CompiledSource::Track(tr)) => {
                crate::pzc::channel::eval_discrete_track(tr, tctx.domain_value(tr.over))
            }
            Some(CompiledSource::Expr(ast)) => compiled
                .eval_expr_in_context(
                    ast,
                    tctx,
                    Some(stage),
                    vp_aspect,
                    vars,
                    poses,
                    rule_snap,
                    None,
                    None,
                )?
                .as_bool()?,
        };
        if !enabled {
            continue;
        }
        let region = compiled.eval_region_source(
            &g.region,
            Mat2D::IDENTITY,
            &tctx,
            stage,
            vars,
            poses,
            rule_snap,
            None,
            None,
        )?;
        out.push(ActiveGate {
            gate_idx: gi,
            region,
            deny: g.deny.iter().filter_map(|a| HitAction::parse(a)).collect(),
            release: g.release,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn compute_hit_space(
    compiled: &CompiledProject,
    entry: &PlayableNoteEntry,
    pose: &EvaluatedNodePose,
    t_ns: i64,
    stage: StageLayout,
    vars: &BTreeMap<String, ExprValue>,
    poses: &[EvaluatedNodePose],
    rule_snap: &RuleEvalSnapshot,
) -> Result<Mat2D, String> {
    let Some(ht) = &entry.info.hit_transform else {
        return Ok(pose.landing);
    };
    let tctx = make_note_tctx(compiled, entry, pose, t_ns);
    let env = crate::pzc::compiler::ProjectEvalEnv {
        compiled,
        tctx,
        stage: Some(stage),
        viewport_aspect: stage.output_px[0] / stage.output_px[1],
        rule_snap,
        var_values: crate::pzc::VarLookup::Map(vars),
        node_poses: crate::pzc::compiler::PoseView::Ready(poses),
        self_idx: Some(entry.node_idx),
        parent_idx: compiled.nodes[entry.node_idx].parent_idx,
        base_pose: None,
        anim_value: None,
        auto_progress: None,
        hit_space: Some(pose.landing),
    };
    let tf = ht.eval(&tctx, &env)?;
    Ok(pose.landing.mul(tf.local))
}

fn make_note_tctx(
    compiled: &CompiledProject,
    entry: &PlayableNoteEntry,
    pose: &EvaluatedNodePose,
    t_ns: i64,
) -> TrackSampleCtx {
    let beat = compiled.timeline.beat_at_ns(t_ns);
    TrackSampleCtx {
        beat,
        second: t_ns as f64 * 1e-9,
        delta_beat: entry.info.at_beat_f64 - beat,
        distance: pose.note_distance,
        index: 0.0,
        progress: 0.0,
    }
}

#[inline]
fn landing_manhattan_wu(landing: Mat2D, stage_pt: [f64; 2], wu_du: f64) -> f64 {
    let Some(inv) = landing.inverse() else {
        return f64::INFINITY;
    };
    let lp = inv.transform_point(stage_pt);
    let inv_wu = 1.0 / wu_du.max(1e-6);
    lp[0].abs() * inv_wu + (lp[1].abs() * inv_wu) / 2.2
}

#[inline]
fn delta_sec_ns(target_ns: i64, sample_ns: i64) -> f64 {
    (target_ns - sample_ns) as f64 * 1e-9
}

#[inline]
fn action_to_u8(a: HitAction) -> u8 {
    match a {
        HitAction::Press => 0,
        HitAction::Drag => 1,
        HitAction::Flick => 2,
        HitAction::Sustain => 3,
        HitAction::Release => 4,
    }
}

#[inline]
fn to_expr_grade(g: PhigrosGrade) -> JudgeGrade {
    match g {
        PhigrosGrade::Perfect => JudgeGrade::new("Perfect"),
        PhigrosGrade::Good => JudgeGrade::new("Good"),
        PhigrosGrade::Bad => JudgeGrade::new("Bad"),
        PhigrosGrade::Miss => JudgeGrade::new("Miss"),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_cmd_val(
    compiled: &CompiledProject,
    val: &crate::pzc::compiler::CompiledCommandValue,
    tctx: TrackSampleCtx,
    stage: Option<StageLayout>,
    vp_aspect: f64,
    vars: &BTreeMap<String, ExprValue>,
    poses: &[EvaluatedNodePose],
    snap: &RuleEvalSnapshot,
) -> Result<StateValue, String> {
    match val {
        crate::pzc::compiler::CompiledCommandValue::Int(i) => Ok(StateValue::Int(*i)),
        crate::pzc::compiler::CompiledCommandValue::Bool(b) => Ok(StateValue::Bool(*b)),
        crate::pzc::compiler::CompiledCommandValue::Expr(ast) => {
            match compiled
                .eval_expr_in_context(ast, tctx, stage, vp_aspect, vars, poses, snap, None, None)?
            {
                ExprValue::Int(i) => Ok(StateValue::Int(i)),
                ExprValue::Bool(b) => Ok(StateValue::Bool(b)),
                other => Err(format!("expected int or bool, got {}", other.kind_name())),
            }
        }
    }
}

/// Conservative signed clearance distance (in du) from `stage_pt` to `region`.
/// Returns `<= 0` when inside, `> 0` when outside with certified distance, or `f64::NAN` if unknown.
fn region_clearance_du(region: &EvalRegion, stage_pt: [f64; 2]) -> f64 {
    if region.contains(stage_pt) {
        return -1.0;
    }
    match region {
        EvalRegion::Placed {
            shape,
            space_inv,
            space_world,
        } => {
            let Some(inv) = space_inv else {
                return f64::INFINITY;
            };
            let lp = inv.transform_point(stage_pt);
            // Conservative scale factor for converting local distance to stage du.
            let sx = space_world.a.hypot(space_world.b);
            let sy = space_world.c.hypot(space_world.d);
            let min_scale = sx.min(sy).max(1e-6);
            shape_clearance_local(shape, lp) * min_scale
        }
        EvalRegion::Union(a, b) => {
            region_clearance_du(a, stage_pt).min(region_clearance_du(b, stage_pt))
        }
        EvalRegion::Intersect(a, b) => {
            region_clearance_du(a, stage_pt).max(region_clearance_du(b, stage_pt))
        }
        EvalRegion::Subtract(a, _b) => {
            let ca = region_clearance_du(a, stage_pt);
            if ca > 0.0 { ca } else { f64::NAN }
        }
        EvalRegion::Xor(_, _) => f64::NAN,
    }
}

fn shape_clearance_local(shape: &EvalShape, p: [f64; 2]) -> f64 {
    let Some(inv) = shape.inv_transform else {
        return f64::INFINITY;
    };
    let lp = inv.transform_point(p);
    let sx = shape.transform.a.hypot(shape.transform.b);
    let sy = shape.transform.c.hypot(shape.transform.d);
    let min_scale = sx.min(sy).max(1e-6);
    let d = match &shape.kind {
        EvalShapeKind::Empty => f64::INFINITY,
        EvalShapeKind::Plane => -1.0,
        EvalShapeKind::Circle { radius, .. } => lp[0].hypot(lp[1]) - *radius,
        EvalShapeKind::Rect { half_size, .. } => {
            let dx = (lp[0].abs() - half_size[0]).max(0.0);
            let dy = (lp[1].abs() - half_size[1]).max(0.0);
            dx.hypot(dy)
        }
        EvalShapeKind::Strip {
            axis, half_width, ..
        } => match axis {
            crate::pzc::Axis::X => lp[0].abs() - *half_width,
            crate::pzc::Axis::Y => lp[1].abs() - *half_width,
        },
        EvalShapeKind::HalfPlane {
            unit_normal,
            offset,
            ..
        } => (lp[0] * unit_normal[0] + lp[1] * unit_normal[1]) - *offset,
        EvalShapeKind::StrokePath { path, radius, .. } => path.min_distance_to_point(lp) - *radius,
        EvalShapeKind::Use(inner) => shape_clearance_local(inner, lp),
        EvalShapeKind::Union(inputs) => inputs
            .iter()
            .map(|s| shape_clearance_local(s, lp))
            .fold(f64::INFINITY, f64::min),
        EvalShapeKind::Intersect(inputs) => inputs
            .iter()
            .map(|s| shape_clearance_local(s, lp))
            .fold(f64::NEG_INFINITY, f64::max),
        _ => f64::NAN,
    };
    d * min_scale
}

/// Collects keyframe transition timestamps (in ns) inside `(a_ns, b_ns)` for stage aspect and node transforms
/// so discontinuous step jumps or piecewise-linear kinks are split cleanly during continuous Drag sweep.
fn collect_project_keyframe_breakpoints(
    compiled: &CompiledProject,
    a_ns: i64,
    b_ns: i64,
    out: &mut Vec<i64>,
) {
    let push_key = |over: crate::pzc::ast::TrackOver,
                    at: crate::pzc::ast::KeyAt,
                    out: &mut Vec<i64>| {
        let t_ns = match over {
            crate::pzc::ast::TrackOver::Second => (at.as_f64() * 1e9).round_ties_even() as i64,
            crate::pzc::ast::TrackOver::Beat => match at {
                crate::pzc::ast::KeyAt::Beat(b) => match compiled.timeline.resolve_beat(b) {
                    crate::pzc::BeatResolution::Normal(ns) => ns,
                    crate::pzc::BeatResolution::Pause { hit_ns, .. } => hit_ns,
                    crate::pzc::BeatResolution::Skipped => return,
                },
                crate::pzc::ast::KeyAt::Number(bf) => {
                    (compiled.timeline.beat_f64_to_sec(bf) * 1e9).round_ties_even() as i64
                }
            },
            _ => return,
        };
        if t_ns > a_ns && t_ns < b_ns {
            out.push(t_ns);
        }
    };

    // Stage aspect keyframes.
    match &compiled.stage_aspect {
        crate::pzc::compiler::CompiledStageAspect::Continuous { min, max } => {
            if let CompiledSource::Track(t) = min {
                for k in &t.keys {
                    push_key(t.over, k.at, out);
                }
            }
            if let CompiledSource::Track(t) = max {
                for k in &t.keys {
                    push_key(t.over, k.at, out);
                }
            }
        }
        crate::pzc::compiler::CompiledStageAspect::StrictList(ratios) => match ratios {
            crate::pzc::compiler::CompiledRatios::Track(t) => {
                for k in &t.keys {
                    push_key(t.over, k.at, out);
                }
            }
            crate::pzc::compiler::CompiledRatios::List(items) => {
                for item in items {
                    if let CompiledSource::Track(t) = item {
                        for k in &t.keys {
                            push_key(t.over, k.at, out);
                        }
                    }
                }
            }
            _ => {}
        },
        _ => {}
    }

    // Node transform keyframes (position/rotation/scale/anchor/skewX).
    for cn in &compiled.nodes {
        collect_vec2_bp(cn.transform.position.as_ref(), &push_key, out);
        collect_num_bp(cn.transform.rotation.as_ref(), &push_key, out);
        collect_vec2_bp(cn.transform.scale.as_ref(), &push_key, out);
        collect_vec2_bp(cn.transform.anchor.as_ref(), &push_key, out);
        collect_num_bp(cn.transform.skew_x.as_ref(), &push_key, out);
        if let Some(note) = &cn.note
            && let Some(ht) = &note.hit_transform
        {
            collect_vec2_bp(ht.position.as_ref(), &push_key, out);
            collect_num_bp(ht.rotation.as_ref(), &push_key, out);
            collect_vec2_bp(ht.scale.as_ref(), &push_key, out);
        }
    }
}

fn collect_num_bp<F>(opt: Option<&crate::pzc::CompiledNumber>, push_key: &F, out: &mut Vec<i64>)
where
    F: Fn(crate::pzc::ast::TrackOver, crate::pzc::ast::KeyAt, &mut Vec<i64>),
{
    let Some(p) = opt else { return };
    match p {
        crate::pzc::CompiledNumber::Source(CompiledSource::Track(t)) => {
            for k in &t.keys {
                push_key(t.over, k.at, out);
            }
        }
        crate::pzc::CompiledNumber::Layered { base, layers } => {
            if let CompiledSource::Track(t) = base {
                for k in &t.keys {
                    push_key(t.over, k.at, out);
                }
            }
            for l in layers {
                if let CompiledSource::Track(t) = &l.value {
                    for k in &t.keys {
                        push_key(t.over, k.at, out);
                    }
                }
            }
        }
        _ => {}
    }
}

fn collect_vec2_src_bp<F>(
    src: &crate::pzc::channel::CompiledVec2Source,
    push_key: &F,
    out: &mut Vec<i64>,
) where
    F: Fn(crate::pzc::ast::TrackOver, crate::pzc::ast::KeyAt, &mut Vec<i64>),
{
    match src {
        crate::pzc::channel::CompiledVec2Source::Track(t) => {
            for k in &t.keys {
                push_key(t.over, k.at, out);
            }
        }
        crate::pzc::channel::CompiledVec2Source::Split { x, y } => {
            collect_num_bp(Some(x), push_key, out);
            collect_num_bp(Some(y), push_key, out);
        }
        _ => {}
    }
}

fn collect_vec2_bp<F>(opt: Option<&crate::pzc::CompiledVec2>, push_key: &F, out: &mut Vec<i64>)
where
    F: Fn(crate::pzc::ast::TrackOver, crate::pzc::ast::KeyAt, &mut Vec<i64>),
{
    let Some(p) = opt else { return };
    match p {
        crate::pzc::CompiledVec2::Source(s) => collect_vec2_src_bp(s, push_key, out),
        crate::pzc::CompiledVec2::Layered { base, layers } => {
            collect_vec2_src_bp(base, push_key, out);
            for l in layers {
                match &l.value {
                    crate::pzc::channel::CompiledVec2LayerValue::Vec2(vs) => {
                        collect_vec2_src_bp(vs, push_key, out)
                    }
                    crate::pzc::channel::CompiledVec2LayerValue::Axis(
                        _,
                        CompiledSource::Track(t),
                    ) => {
                        for k in &t.keys {
                            push_key(t.over, k.at, out);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Silence unused import warning for `CompiledGate`.
const _: Option<&CompiledGate> = None;
