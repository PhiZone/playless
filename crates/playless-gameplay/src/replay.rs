use core::fmt;
use playless_mode_api::{GameMode, RawContactSnapshot, StepContext, StepOutput, ViewportMetrics};
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use playless_core::{HostTime, MusicTime};
use playless_input::{
    InputDeviceId, KeyCode, PointerId, PointerPhase, RawInputKind, TimestampedInput,
};

pub const REPLAY_MAGIC: [u8; 4] = *b"PZRP";
pub const REPLAY_VERSION: u16 = 1;
const MAX_PAYLOAD: usize = 128 * 1024 * 1024;

/// The exact inputs to a simulation step. Consecutive music times and the rate
/// determine the same frame interval that the live judgement engine consumes.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayFrame {
    pub judge_ns: i64,
    pub music_ns: i64,
    pub playback_rate: f64,
    pub viewport_px: [u32; 2],
    /// Exclusive end in the flat input array. Preserve batch and tie order.
    pub event_end: usize,
    pub contacts: Vec<RawContactSnapshot>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayMetadata {
    pub format_id: String,
    pub rule_revision: String,
    pub frames: Vec<ReplayFrame>,
    /// Informational only. Recompute the result from inputs on playback.
    pub final_chart_score: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayError(pub String);

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ReplayError {}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayHeader {
    pub mode_id: String,
    pub mode_semver: String,
    pub chart_hash: [u8; 32],
    pub playback_rate: f64,
    pub rng_seed: u64,
    pub calibration_input_offset_ns: i64,
    pub dpi: Option<f32>,
    pub viewport_px: Option<[u32; 2]>,
    pub challenge_mode: bool,
    pub flip_mask: u8,
    pub aspect_mode: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReplayFile {
    pub header: ReplayHeader,
    pub events: Vec<TimestampedInput>,
    pub outcome_hash: Option<[u8; 32]>,
    pub metadata: ReplayMetadata,
}

/// Computes the BLAKE3 hash of chart content.
///
/// When `chart_bytes` is valid JSON (optionally preceded by a UTF-8 BOM), it is
/// canonicalized before hashing so insignificant whitespace, line endings
/// (CRLF/LF), object key ordering, and `-0.0` vs `0.0` do not invalidate a
/// replay. Non-JSON inputs fall back to hashing the raw bytes directly.
pub fn compute_chart_hash(chart_bytes: &[u8]) -> [u8; 32] {
    let trimmed = chart_bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .unwrap_or(chart_bytes);
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(trimmed) {
        let mut hasher = blake3::Hasher::new();
        hash_canonical_json(&value, &mut hasher);
        return *hasher.finalize().as_bytes();
    }
    *blake3::hash(chart_bytes).as_bytes()
}

/// Streams a `serde_json::Value` directly into `hasher` in canonical form
/// (no insignificant whitespace, object keys sorted in UTF-8 byte order even
/// if `serde_json/preserve_order` is enabled elsewhere in the workspace).
fn hash_canonical_json(value: &serde_json::Value, hasher: &mut blake3::Hasher) {
    use serde_json::Value;
    match value {
        Value::Null => {
            hasher.update(b"null");
        }
        Value::Bool(true) => {
            hasher.update(b"true");
        }
        Value::Bool(false) => {
            hasher.update(b"false");
        }
        Value::Number(n) => {
            if n.as_f64() == Some(0.0) && n.is_f64() {
                hasher.update(b"0.0");
            } else {
                let s = n.to_string();
                hasher.update(s.as_bytes());
            }
        }
        Value::String(s) => {
            let encoded = serde_json::to_string(s).expect("serializing JSON string cannot fail");
            hasher.update(encoded.as_bytes());
        }
        Value::Array(items) => {
            hasher.update(b"[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    hasher.update(b",");
                }
                hash_canonical_json(item, hasher);
            }
            hasher.update(b"]");
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            hasher.update(b"{");
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    hasher.update(b",");
                }
                let encoded = serde_json::to_string(k).expect("serializing JSON key cannot fail");
                hasher.update(encoded.as_bytes());
                hasher.update(b":");
                hash_canonical_json(v, hasher);
            }
            hasher.update(b"}");
        }
    }
}

/// Shared by live playback, seeks and offline checkpoint workers.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayCursor {
    pub frame: usize,
}

impl ReplayCursor {
    pub fn advance(
        &mut self,
        mode: &mut impl GameMode,
        replay: &ReplayFile,
        target: &StepContext,
    ) -> StepOutput {
        let frames = &replay.metadata.frames;
        let mut out = StepOutput::default();
        while let Some(f) = frames.get(self.frame) {
            if f.judge_ns > target.judge_time.as_nanos() {
                return out;
            }
            let start = if self.frame == 0 {
                0
            } else {
                frames[self.frame - 1].event_end
            };
            mode.queue_replay_contacts(&f.contacts);
            let ctx = StepContext {
                judge_time: MusicTime::from_nanos(f.judge_ns),
                music_time: MusicTime::from_nanos(f.music_ns),
                playback_rate: f.playback_rate,
                viewport: ViewportMetrics::from_physical(f.viewport_px[0], f.viewport_px[1]),
            };
            let step = mode.step(&ctx, &replay.events[start..f.event_end]);
            self.frame += 1;
            out.audio_triggers.extend(step.audio_triggers);
            if step.finished {
                out.finished = true;
                return out;
            }
        }
        // An unfinished recording or a synthetic input trace can end before the song.
        if frames
            .last()
            .is_none_or(|f| f.judge_ns < target.judge_time.as_nanos())
        {
            let mut ctx = *target;
            if let Some(f) = frames.last() {
                ctx.viewport = ViewportMetrics::from_physical(f.viewport_px[0], f.viewport_px[1]);
            }
            let step = mode.step(&ctx, &[]);
            out.audio_triggers.extend(step.audio_triggers);
            out.finished = step.finished;
        }
        out
    }
}

impl ReplayFile {
    /// Construct a synthetic trace with one step per distinct input time.
    pub fn from_inputs(
        mut header: ReplayHeader,
        mut events: Vec<TimestampedInput>,
        viewport_px: [u32; 2],
    ) -> Self {
        header.viewport_px = Some(viewport_px);
        events.sort_by_key(|e| e.music_time);
        let mut event_end = 0;
        let frames = events
            .chunk_by(|a, b| a.music_time == b.music_time)
            .map(|group| {
                event_end += group.len();
                let ns = group[0].music_time.as_nanos();
                ReplayFrame {
                    judge_ns: ns,
                    music_ns: ns,
                    playback_rate: header.playback_rate,
                    viewport_px,
                    event_end,
                    contacts: Vec::new(),
                }
            })
            .collect();
        let metadata = ReplayMetadata {
            format_id: header.mode_id.clone(),
            rule_revision: header.mode_semver.clone(),
            frames,
            final_chart_score: None,
        };
        Self {
            header,
            events,
            outcome_hash: None,
            metadata,
        }
    }

    pub fn validate(&self) -> Result<(), ReplayError> {
        let valid_rate = |rate: f64| rate.is_finite() && rate > 0.0;
        if self.metadata.format_id.is_empty()
            || self.metadata.rule_revision.is_empty()
            || self.header.mode_id.is_empty()
            || !valid_rate(self.header.playback_rate)
            || self
                .header
                .dpi
                .is_some_and(|dpi| !dpi.is_finite() || dpi <= 0.)
            || self.header.viewport_px.is_some_and(|v| v.contains(&0))
        {
            return Err(ReplayError(
                "invalid replay identity, rate or display metrics".into(),
            ));
        }
        if self.events.iter().any(|ev| {
            matches!(ev.kind,
            RawInputKind::Pointer {pos_px, pos_norm, ..}
                if !pos_px.into_iter().chain(pos_norm).all(f32::is_finite))
        }) {
            return Err(ReplayError("non-finite replay input".into()));
        }
        let mut offset = 0;
        for frame in &self.metadata.frames {
            if frame.event_end < offset
                || frame.event_end > self.events.len()
                || frame.viewport_px.contains(&0)
                || !valid_rate(frame.playback_rate)
            {
                return Err(ReplayError("invalid replay frame".into()));
            }
            if self.events[offset..frame.event_end]
                .iter()
                .any(|e| e.music_time.as_nanos() > frame.judge_ns)
            {
                return Err(ReplayError("input exceeds replay judgement clock".into()));
            }
            offset = frame.event_end;
        }
        if offset != self.events.len() {
            return Err(ReplayError("replay contains unassigned inputs".into()));
        }
        Ok(())
    }

    pub fn validate_for(&self, mode: &impl GameMode, hash: [u8; 32]) -> Result<(), ReplayError> {
        self.validate()?;
        if self.header.mode_id != mode.info().id
            || self.header.chart_hash != hash
            || self.metadata.format_id != mode.replay_format()
            || self.metadata.rule_revision != mode.rule_revision()
        {
            return Err(ReplayError(
                "replay chart, format, mode or judgement revision mismatch".into(),
            ));
        }
        Ok(())
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, ReplayError> {
        let mut out = Vec::new();
        out.extend_from_slice(&REPLAY_MAGIC);
        self.validate()?;
        out.extend_from_slice(&REPLAY_VERSION.to_le_bytes());

        write_str(&mut out, &self.header.mode_id)?;
        write_str(&mut out, &self.header.mode_semver)?;
        out.extend_from_slice(&self.header.chart_hash);
        out.extend_from_slice(&self.header.playback_rate.to_le_bytes());
        out.extend_from_slice(&self.header.rng_seed.to_le_bytes());
        out.extend_from_slice(&self.header.calibration_input_offset_ns.to_le_bytes());

        match self.header.dpi {
            Some(dpi) => {
                out.push(1);
                out.extend_from_slice(&dpi.to_le_bytes());
            }
            None => out.push(0),
        }
        match self.header.viewport_px {
            Some([vw, vh]) => {
                out.push(1);
                out.extend_from_slice(&vw.to_le_bytes());
                out.extend_from_slice(&vh.to_le_bytes());
            }
            None => out.push(0),
        }
        out.push(u8::from(self.header.challenge_mode));
        out.push(self.header.flip_mask);
        out.extend_from_slice(&self.header.aspect_mode.to_le_bytes());

        match self.outcome_hash {
            Some(hash) => {
                out.push(1);
                out.extend_from_slice(&hash);
            }
            None => out.push(0),
        }

        // Compress event payload with delta-encoded timestamps.
        let mut raw_payload = Vec::with_capacity(self.events.len() * 24 + 8);
        raw_payload.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        let mut prev_music = 0_i64;
        let mut prev_host = 0_i64;
        for ev in &self.events {
            let d_music = ev.music_time.as_nanos().wrapping_sub(prev_music);
            let d_host = ev.host_time.as_nanos().wrapping_sub(prev_host);
            prev_music = ev.music_time.as_nanos();
            prev_host = ev.host_time.as_nanos();

            raw_payload.extend_from_slice(&ev.device.0.to_le_bytes());
            raw_payload.extend_from_slice(&d_music.to_le_bytes());
            raw_payload.extend_from_slice(&d_host.to_le_bytes());
            match ev.kind {
                RawInputKind::Pointer {
                    id,
                    phase,
                    pos_px,
                    pos_norm,
                } => {
                    raw_payload.push(0);
                    raw_payload.extend_from_slice(&id.0.to_le_bytes());
                    raw_payload.push(encode_phase(phase));
                    raw_payload.extend_from_slice(&pos_px[0].to_le_bytes());
                    raw_payload.extend_from_slice(&pos_px[1].to_le_bytes());
                    raw_payload.extend_from_slice(&pos_norm[0].to_le_bytes());
                    raw_payload.extend_from_slice(&pos_norm[1].to_le_bytes());
                }
                RawInputKind::Key { code, pressed } => {
                    raw_payload.push(1);
                    write_key(&mut raw_payload, code)?;
                    raw_payload.push(u8::from(pressed));
                }
            }
        }

        // The metadata is part of the only compressed payload and is mandatory.
        serde_json::to_writer(&mut raw_payload, &self.metadata)
            .map_err(|e| ReplayError(format!("encoding replay metadata: {e}")))?;
        if raw_payload.len() > MAX_PAYLOAD {
            return Err(ReplayError("replay payload exceeds size limit".into()));
        }
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder
            .write_all(&raw_payload)
            .map_err(|e| ReplayError(format!("replay zlib write failed: {e}")))?;
        let compressed = encoder
            .finish()
            .map_err(|e| ReplayError(format!("replay zlib finish failed: {e}")))?;

        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&compressed);

        Ok(out)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, ReplayError> {
        let mut r = Reader::new(bytes);
        let magic = r.read_bytes::<4>()?;
        if magic != REPLAY_MAGIC {
            return Err(ReplayError("invalid replay magic".to_string()));
        }
        let version = r.read_u16()?;
        if version != REPLAY_VERSION {
            return Err(ReplayError(format!("unsupported replay version {version}")));
        }

        let mode_id = r.read_str()?;
        let mode_semver = r.read_str()?;
        let chart_hash = r.read_bytes::<32>()?;
        let playback_rate = f64::from_le_bytes(r.read_bytes::<8>()?);
        let rng_seed = u64::from_le_bytes(r.read_bytes::<8>()?);
        let calibration_input_offset_ns = i64::from_le_bytes(r.read_bytes::<8>()?);
        let dpi = if r.read_bool()? {
            Some(f32::from_le_bytes(r.read_bytes::<4>()?))
        } else {
            None
        };
        let viewport_px = if r.read_bool()? {
            Some([r.read_u32()?, r.read_u32()?])
        } else {
            None
        };
        let challenge_mode = r.read_bool()?;
        let flip_mask = r.read_u8()?;
        let aspect_mode = r.read_u32()?;

        let outcome_hash = if r.read_bool()? {
            Some(r.read_bytes::<32>()?)
        } else {
            None
        };

        let comp_len = r.read_u32()? as usize;
        let compressed = r.read_slice(comp_len)?;
        if r.pos != bytes.len() {
            return Err(ReplayError("trailing bytes after replay payload".into()));
        }
        let mut decoder = ZlibDecoder::new(compressed);
        let mut payload = Vec::new();
        decoder
            .by_ref()
            .take(MAX_PAYLOAD as u64 + 1)
            .read_to_end(&mut payload)
            .map_err(|e| ReplayError(format!("replay zlib decode failed: {e}")))?;

        if payload.len() > MAX_PAYLOAD || decoder.total_in() as usize != comp_len {
            return Err(ReplayError("invalid replay payload length".into()));
        }
        let mut pr = Reader::new(&payload);
        let count = pr.read_u32()? as usize;
        let mut events = Vec::with_capacity(count.min(65536));
        let mut prev_music = 0_i64;
        let mut prev_host = 0_i64;

        for _ in 0..count {
            let device = InputDeviceId(pr.read_u32()?);
            let d_music = i64::from_le_bytes(pr.read_bytes::<8>()?);
            let d_host = i64::from_le_bytes(pr.read_bytes::<8>()?);
            prev_music = prev_music.wrapping_add(d_music);
            prev_host = prev_host.wrapping_add(d_host);

            let tag = pr.read_u8()?;
            let kind = match tag {
                0 => {
                    let id = PointerId(u64::from_le_bytes(pr.read_bytes::<8>()?));
                    let phase = decode_phase(pr.read_u8()?)?;
                    let px_x = f32::from_le_bytes(pr.read_bytes::<4>()?);
                    let px_y = f32::from_le_bytes(pr.read_bytes::<4>()?);
                    let n_x = f32::from_le_bytes(pr.read_bytes::<4>()?);
                    let n_y = f32::from_le_bytes(pr.read_bytes::<4>()?);
                    RawInputKind::Pointer {
                        id,
                        phase,
                        pos_px: [px_x, px_y],
                        pos_norm: [n_x, n_y],
                    }
                }
                1 => {
                    let code = pr.read_key()?;
                    let pressed = pr.read_bool()?;
                    RawInputKind::Key { code, pressed }
                }
                other => return Err(ReplayError(format!("unknown input tag {other}"))),
            };

            events.push(TimestampedInput {
                device,
                host_time: HostTime::from_nanos(prev_host),
                music_time: MusicTime::from_nanos(prev_music),
                kind,
            });
        }

        let metadata = serde_json::from_slice(&payload[pr.pos..])
            .map_err(|e| ReplayError(format!("invalid replay metadata: {e}")))?;
        let replay = Self {
            header: ReplayHeader {
                mode_id,
                mode_semver,
                chart_hash,
                playback_rate,
                rng_seed,
                calibration_input_offset_ns,
                dpi,
                viewport_px,
                challenge_mode,
                flip_mask,
                aspect_mode,
            },
            events,
            outcome_hash,
            metadata,
        };
        replay.validate()?;
        Ok(replay)
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), ReplayError> {
    let len = u16::try_from(s.len())
        .map_err(|_| ReplayError("string exceeds 65535 bytes".to_string()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], ReplayError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| ReplayError("replay read overflow".to_string()))?;
        if end > self.buf.len() {
            return Err(ReplayError("unexpected end of replay buffer".to_string()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], ReplayError> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, ReplayError> {
        Ok(self.read_bytes::<1>()?[0])
    }

    fn read_bool(&mut self) -> Result<bool, ReplayError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(ReplayError(format!("invalid replay boolean {v}"))),
        }
    }

    fn read_key(&mut self) -> Result<KeyCode, ReplayError> {
        match self.read_u8()? {
            0 => Ok(KeyCode::Unknown(self.read_u32()?)),
            id => KEY_CODES
                .get(usize::from(id - 1))
                .copied()
                .ok_or_else(|| ReplayError(format!("unknown replay key id {id}"))),
        }
    }

    fn read_u16(&mut self) -> Result<u16, ReplayError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, ReplayError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_str(&mut self) -> Result<String, ReplayError> {
        let len = self.read_u16()? as usize;
        let bytes = self.read_slice(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| ReplayError(format!("invalid UTF-8 in replay: {e}")))
    }
}

fn encode_phase(p: PointerPhase) -> u8 {
    match p {
        PointerPhase::Down => 0,
        PointerPhase::Move => 1,
        PointerPhase::Up => 2,
        PointerPhase::Cancel => 3,
    }
}

fn decode_phase(b: u8) -> Result<PointerPhase, ReplayError> {
    match b {
        0 => Ok(PointerPhase::Down),
        1 => Ok(PointerPhase::Move),
        2 => Ok(PointerPhase::Up),
        3 => Ok(PointerPhase::Cancel),
        _ => Err(ReplayError(format!("invalid pointer phase {b}"))),
    }
}

// PLRP v1 wire order, independent of the Rust enum discriminants. IDs start at
// one. ID zero carries a raw platform u32, including values near u32::MAX.
const KEY_CODES: &[KeyCode] = &[
    KeyCode::KeyA,
    KeyCode::KeyB,
    KeyCode::KeyC,
    KeyCode::KeyD,
    KeyCode::KeyE,
    KeyCode::KeyF,
    KeyCode::KeyG,
    KeyCode::KeyH,
    KeyCode::KeyI,
    KeyCode::KeyJ,
    KeyCode::KeyK,
    KeyCode::KeyL,
    KeyCode::KeyM,
    KeyCode::KeyN,
    KeyCode::KeyO,
    KeyCode::KeyP,
    KeyCode::KeyQ,
    KeyCode::KeyR,
    KeyCode::KeyS,
    KeyCode::KeyT,
    KeyCode::KeyU,
    KeyCode::KeyV,
    KeyCode::KeyW,
    KeyCode::KeyX,
    KeyCode::KeyY,
    KeyCode::KeyZ,
    KeyCode::Digit0,
    KeyCode::Digit1,
    KeyCode::Digit2,
    KeyCode::Digit3,
    KeyCode::Digit4,
    KeyCode::Digit5,
    KeyCode::Digit6,
    KeyCode::Digit7,
    KeyCode::Digit8,
    KeyCode::Digit9,
    KeyCode::Space,
    KeyCode::Escape,
    KeyCode::Enter,
    KeyCode::ArrowLeft,
    KeyCode::ArrowRight,
    KeyCode::ArrowUp,
    KeyCode::ArrowDown,
    KeyCode::BracketLeft,
    KeyCode::BracketRight,
    KeyCode::Minus,
    KeyCode::Equal,
    KeyCode::Comma,
    KeyCode::Period,
];

fn write_key(out: &mut Vec<u8>, code: KeyCode) -> Result<(), ReplayError> {
    if let KeyCode::Unknown(raw) = code {
        out.push(0);
        out.extend_from_slice(&raw.to_le_bytes());
    } else {
        let id = KEY_CODES
            .iter()
            .position(|&k| k == code)
            .and_then(|i| u8::try_from(i + 1).ok())
            .ok_or_else(|| ReplayError(format!("unassigned replay key {code:?}")))?;
        out.push(id);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_chart_hash_ignores_formatting_key_order_bom_and_neg_zero() {
        let compact =
            br#"{"META":{"offset":0,"version":170},"BPMList":[{"bpm":120.0,"zero":0.0}]}"#;
        let pretty = "{\r\n  \"BPMList\": [\r\n    {\r\n      \"zero\": -0.0,\r\n      \"bpm\": 120.0\r\n    }\r\n  ],\r\n  \"META\": {\r\n    \"version\": 170,\r\n    \"offset\": 0\r\n  }\r\n}\r\n";
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(compact);

        let h_compact = compute_chart_hash(compact);
        assert_eq!(h_compact, compute_chart_hash(pretty.as_bytes()));
        assert_eq!(h_compact, compute_chart_hash(&with_bom));
    }

    #[test]
    fn canonical_chart_hash_detects_content_and_array_order_changes() {
        let a = br#"{"META":{"offset":0},"notes":[1,2]}"#;
        let b = br#"{"META":{"offset":10},"notes":[1,2]}"#;
        let c = br#"{"META":{"offset":0},"notes":[2,1]}"#;

        let ha = compute_chart_hash(a);
        assert_ne!(ha, compute_chart_hash(b));
        assert_ne!(ha, compute_chart_hash(c));
    }

    #[test]
    fn canonical_chart_hash_falls_back_to_raw_blake3_for_non_json() {
        let raw = b"dummy-4k-v0.1";
        assert_eq!(compute_chart_hash(raw), *blake3::hash(raw).as_bytes());
    }

    #[test]
    fn keys_round_trip_without_aliases_or_integer_overflow() {
        let keys = KEY_CODES
            .iter()
            .copied()
            .chain([
                KeyCode::Unknown(0),
                KeyCode::Unknown(1),
                KeyCode::Unknown(u32::MAX),
            ])
            .collect::<Vec<_>>();
        let mut buf = Vec::new();
        for &key in &keys {
            write_key(&mut buf, key).unwrap();
        }
        let mut reader = Reader::new(&buf);
        for key in keys {
            assert_eq!(reader.read_key().unwrap(), key);
        }
        assert_eq!(reader.pos, buf.len());
        assert!(Reader::new(&[255]).read_key().is_err());
        assert!(Reader::new(&[0, 1]).read_key().is_err());
        assert!(Reader::new(&[2]).read_bool().is_err());
    }

    #[test]
    fn only_complete_plrp_version_one_is_accepted() {
        let base_header = ReplayHeader {
            mode_id: "phigros".to_string(),
            mode_semver: "0.1.0".to_string(),
            chart_hash: [0xAB; 32],
            playback_rate: 1.0,
            rng_seed: 7,
            calibration_input_offset_ns: -12_000_000,
            dpi: Some(96.0),
            viewport_px: Some([1920, 1080]),
            challenge_mode: true,
            flip_mask: 0,
            aspect_mode: 0,
        };
        let replay = ReplayFile {
            header: base_header,
            events: vec![TimestampedInput {
                device: InputDeviceId(1),
                host_time: HostTime::from_millis(500),
                music_time: MusicTime::from_millis(500),
                kind: RawInputKind::Pointer {
                    id: PointerId(9),
                    phase: PointerPhase::Down,
                    pos_px: [960.0, 540.0],
                    pos_norm: [0.5, 0.5],
                },
            }],
            outcome_hash: Some([0xCD; 32]),
            metadata: ReplayMetadata {
                format_id: "phizone/0.1.0".to_string(),
                rule_revision: "phigros/0.1.0".to_string(),
                frames: vec![ReplayFrame {
                    judge_ns: 500_000_000,
                    music_ns: 511_000_000,
                    playback_rate: 1.0,
                    viewport_px: [1920, 1080],
                    event_end: 1,
                    contacts: vec![RawContactSnapshot {
                        time_ns: 500_000_000,
                        present: vec![(1, 9)],
                    }],
                }],
                final_chart_score: Some(1_005_000),
            },
        };
        let bytes = replay.encode_bytes().unwrap();
        assert_eq!(&bytes[..6], b"PZRP\x01\x00");
        assert_eq!(ReplayFile::decode_bytes(&bytes).unwrap(), replay);
        for version in [0u16, 2, u16::MAX] {
            let mut bad = bytes.clone();
            bad[4..6].copy_from_slice(&version.to_le_bytes());
            assert!(ReplayFile::decode_bytes(&bad).is_err());
        }
        assert!(ReplayFile::decode_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut garbage = bytes;
        garbage.push(0);
        assert!(ReplayFile::decode_bytes(&garbage).is_err());
        let mut invalid = replay;
        invalid.metadata.frames[0].event_end = 2;
        assert!(invalid.encode_bytes().is_err());
    }

    #[test]
    fn rejects_an_event_only_payload_even_when_version_is_one() {
        let mut bytes = b"PZRP\x01\x00".to_vec();
        write_str(&mut bytes, "test").unwrap();
        write_str(&mut bytes, "1").unwrap();
        bytes.extend([0; 32]);
        bytes.extend(1.0_f64.to_le_bytes());
        bytes.extend([0; 16 + 2 + 2 + 4 + 1]);
        let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
        z.write_all(&0u32.to_le_bytes()).unwrap();
        let payload = z.finish().unwrap();
        let length_offset = bytes.len();
        bytes.extend((payload.len() as u32).to_le_bytes());
        bytes.extend(&payload);
        assert!(
            ReplayFile::decode_bytes(&bytes)
                .unwrap_err()
                .0
                .contains("metadata")
        );
        // Even if the outer length is changed to match, the zlib stream
        // must have a complete trailer before any metadata can be read.
        bytes.pop();
        bytes[length_offset..length_offset + 4]
            .copy_from_slice(&((payload.len() - 1) as u32).to_le_bytes());
        assert!(
            ReplayFile::decode_bytes(&bytes)
                .unwrap_err()
                .0
                .contains("zlib")
        );
    }
}
