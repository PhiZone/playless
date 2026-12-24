use playless_core::{MusicTime, RealDuration};
use playless_mode_api::{GameMode, ModeError, StepContext, ViewportMetrics};

use crate::judgement::HitGrade;
use crate::replay::{ReplayCursor, ReplayFile};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedOutcome {
    pub note_id: u64,
    pub judged_time: MusicTime,
    pub grade: HitGrade,
    pub error_ms: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateCheckpoint {
    pub time: MusicTime,
    pub state_bytes: Vec<u8>,
    pub replay_frame: usize,
}

/// Output of the deterministic headless pre-pass enabling parallel multi-worker
/// segmented Replay rendering and instant arbitrary seeking.
#[derive(Clone, Debug)]
pub struct OutcomeLog {
    pub checkpoints: Vec<StateCheckpoint>,
    pub final_snapshot_hash: [u8; 32],
    pub total_steps: u64,
}

/// Executes a fast headless pre-pass over `replay` from `start_time` to `end_time`,
/// recording periodic `GameMode::snapshot()` checkpoints for parallel GPU workers.
pub fn run_replay_prepass<M: GameMode>(
    mode: &mut M,
    replay: &ReplayFile,
    viewport: ViewportMetrics,
    start_time: MusicTime,
    end_time: MusicTime,
    step_dt: RealDuration,
    checkpoint_interval: RealDuration,
) -> OutcomeLog {
    let mut cursor = ReplayCursor::default();

    let mut checkpoints = Vec::new();
    let step_ns = step_dt.as_nanos().max(1);
    let interval_ns = checkpoint_interval.as_nanos().max(step_ns);
    let mut next_cp_ns = start_time.as_nanos();
    let mut t_ns = start_time.as_nanos();
    let end_ns = end_time.as_nanos();
    let mut total_steps = 0_u64;

    if let Some(bytes) = mode.snapshot() {
        checkpoints.push(StateCheckpoint {
            time: start_time,
            state_bytes: bytes,
            replay_frame: cursor.frame,
        });
        next_cp_ns += interval_ns;
    }

    while t_ns < end_ns {
        let next_t_ns = (t_ns + step_ns).min(end_ns);
        let t = MusicTime::from_nanos(next_t_ns);

        let ctx = StepContext {
            music_time: t,
            judge_time: t,
            playback_rate: replay.header.playback_rate,
            viewport,
        };
        let _ = cursor.advance(mode, replay, &ctx);
        total_steps += 1;
        t_ns = next_t_ns;

        if t_ns >= next_cp_ns
            && let Some(bytes) = mode.snapshot()
        {
            checkpoints.push(StateCheckpoint {
                time: t,
                state_bytes: bytes,
                replay_frame: cursor.frame,
            });
            next_cp_ns += interval_ns;
        }
    }

    let final_snapshot = mode.snapshot().unwrap_or_default();
    let final_snapshot_hash = *blake3::hash(&final_snapshot).as_bytes();

    OutcomeLog {
        checkpoints,
        final_snapshot_hash,
        total_steps,
    }
}

/// Restores `mode` from the nearest checkpoint at or before `target_time`, then
/// deterministically steps to `target_time` using `replay.events`.
pub fn restore_and_seek<M: GameMode>(
    mode: &mut M,
    log: &OutcomeLog,
    replay: &ReplayFile,
    viewport: ViewportMetrics,
    target_time: MusicTime,
    step_dt: RealDuration,
) -> Result<(), ModeError> {
    let idx = log
        .checkpoints
        .partition_point(|cp| cp.time <= target_time)
        .saturating_sub(1);
    let cp = log
        .checkpoints
        .get(idx)
        .ok_or_else(|| ModeError("OutcomeLog has no checkpoints".to_string()))?;

    mode.restore(&cp.state_bytes)?;

    let mut t_ns = cp.time.as_nanos();
    let target_ns = target_time.as_nanos();
    let step_ns = step_dt.as_nanos().max(1);
    let mut cursor = ReplayCursor {
        frame: cp.replay_frame,
    };

    while t_ns < target_ns {
        let next_t_ns = (t_ns + step_ns).min(target_ns);
        let t = MusicTime::from_nanos(next_t_ns);

        let ctx = StepContext {
            music_time: t,
            judge_time: t,
            playback_rate: replay.header.playback_rate,
            viewport,
        };
        let _ = cursor.advance(mode, replay, &ctx);
        t_ns = next_t_ns;
    }

    Ok(())
}
