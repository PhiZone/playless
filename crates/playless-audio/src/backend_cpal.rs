use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, FromSample, OutputCallbackInfo, SampleFormat, SizedSample, Stream, StreamConfig,
};
use playless_core::{HostTime, RealDuration};
use rtrb::{Producer, RingBuffer};

use crate::anchor::ClockAnchorSlot;
use crate::decode::AudioError;
use crate::latency::LatencyFilter;
use crate::mixer::{AudioCommand, AudioMixer, HitsoundBank};
use crate::pcm::PcmBuffer;

/// Queries the hardware default output sample rate if an audio device is available.
pub fn default_output_sample_rate() -> Option<u32> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let supported = device.default_output_config().ok()?;
    Some(supported.sample_rate())
}

pub struct AudioHandle {
    pub command_tx: Producer<AudioCommand>,
    pub anchor_slot: Arc<ClockAnchorSlot>,
    pub sample_rate: u32,
    pub estimated_latency: RealDuration,
}

/// Owns the active `cpal` output stream on Native platforms (desktop & mobile).
pub struct NativeAudioEngine {
    _stream: Stream,
    measured_latency_ns: Arc<AtomicI64>,
}

impl NativeAudioEngine {
    pub fn start(
        bgm: PcmBuffer,
        hitsounds: Vec<PcmBuffer>,
        start_instant: Instant,
    ) -> Result<(Self, AudioHandle), AudioError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AudioError("no default audio output device".to_string()))?;
        let supported = device
            .default_output_config()
            .map_err(|e| AudioError(format!("default_output_config failed: {e}")))?;

        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let sample_rate = config.sample_rate;
        let channels = config.channels as usize;
        let estimated_latency = match config.buffer_size {
            BufferSize::Fixed(frames) => {
                let nanos = (frames as i128 * 1_000_000_000) / sample_rate.max(1) as i128;
                RealDuration::from_nanos(nanos as i64)
            }
            BufferSize::Default => RealDuration::from_millis(10),
        };
        let measured_latency_ns = Arc::new(AtomicI64::new(estimated_latency.as_nanos()));

        let bgm_prepared = Arc::new(bgm.to_stereo().resample_linear(sample_rate));
        let bank = HitsoundBank::new(
            hitsounds
                .into_iter()
                .map(|c| Arc::new(c.to_stereo().resample_linear(sample_rate)))
                .collect(),
        );

        let (cmd_tx, cmd_rx) = RingBuffer::new(1024);
        let anchor_slot = Arc::new(ClockAnchorSlot::new());
        let mixer = AudioMixer::new(sample_rate, bgm_prepared, bank, cmd_rx, anchor_slot.clone());

        let stream = match sample_format {
            SampleFormat::F32 => build_typed_stream::<f32>(
                &device,
                &config,
                channels,
                mixer,
                start_instant,
                measured_latency_ns.clone(),
            )?,
            SampleFormat::I16 => build_typed_stream::<i16>(
                &device,
                &config,
                channels,
                mixer,
                start_instant,
                measured_latency_ns.clone(),
            )?,
            SampleFormat::I32 => build_typed_stream::<i32>(
                &device,
                &config,
                channels,
                mixer,
                start_instant,
                measured_latency_ns.clone(),
            )?,
            SampleFormat::U16 => build_typed_stream::<u16>(
                &device,
                &config,
                channels,
                mixer,
                start_instant,
                measured_latency_ns.clone(),
            )?,
            SampleFormat::F64 => build_typed_stream::<f64>(
                &device,
                &config,
                channels,
                mixer,
                start_instant,
                measured_latency_ns.clone(),
            )?,
            other => {
                return Err(AudioError(format!(
                    "unsupported cpal sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| AudioError(format!("cpal stream.play failed: {e}")))?;

        Ok((
            Self {
                _stream: stream,
                measured_latency_ns,
            },
            AudioHandle {
                command_tx: cmd_tx,
                anchor_slot,
                sample_rate,
                estimated_latency,
            },
        ))
    }

    /// Returns the latest hardware-measured output latency (falling back to buffer estimate).
    pub fn estimated_latency(&self) -> RealDuration {
        RealDuration::from_nanos(self.measured_latency_ns.load(Ordering::Relaxed))
    }
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    channels: usize,
    mut mixer: AudioMixer,
    start_instant: Instant,
    measured_latency_ns: Arc<AtomicI64>,
) -> Result<Stream, AudioError>
where
    T: SizedSample + FromSample<f32>,
{
    let mut latency_filter = LatencyFilter::new();
    device
        .build_output_stream(
            *config,
            move |output: &mut [T], info: &OutputCallbackInfo| {
                let ns = start_instant.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                let host_time = HostTime::from_nanos(ns);
                let ts = info.timestamp();
                let lat_ns = ts
                    .playback
                    .duration_since(ts.callback)
                    .as_nanos()
                    .min(i64::MAX as u128) as i64;
                if let Some(smoothed) = latency_filter.update(lat_ns) {
                    measured_latency_ns.store(smoothed, Ordering::Relaxed);
                }
                mixer.render_samples(output, channels, host_time, T::from_sample);
            },
            |err| {
                eprintln!("playless audio stream error: {err}");
            },
            None,
        )
        .map_err(|e| AudioError(format!("build_output_stream failed: {e}")))
}
