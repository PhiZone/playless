use core::fmt;
use std::io::Cursor;

use symphonia::core::audio::sample::Sample;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::pcm::PcmBuffer;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioError(pub String);

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AudioError {}

/// Decodes an in-memory audio container (`ogg`, `mp3`, `flac`, `wav`, `aac`, `m4a`/`mp4`, `aiff`) into interleaved stereo `f32` PCM.
pub fn decode_bytes(
    bytes: Vec<u8>,
    hint_ext: Option<&str>,
    target_sample_rate: Option<u32>,
) -> Result<PcmBuffer, AudioError> {
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = hint_ext {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| AudioError(format!("audio probe failed: {e}")))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioError("no audio track found".to_string()))?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| AudioError("missing audio codec parameters".to_string()))?;

    let mut sample_rate = audio_params.sample_rate.unwrap_or(44_100);
    let mut channels = audio_params
        .channels
        .as_ref()
        .map(|c| c.count() as u16)
        .unwrap_or(2);

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .map_err(|e| AudioError(format!("failed to create audio decoder: {e}")))?;

    let mut out_samples = Vec::new();
    let mut scratch = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) => break,
            Err(Error::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(AudioError(format!("audio demux error: {e}"))),
        };
        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = audio_buf.spec();
                sample_rate = spec.rate();
                channels = spec.channels().count() as u16;
                scratch.resize(audio_buf.samples_interleaved(), f32::MID);
                audio_buf.copy_to_slice_interleaved(&mut scratch);
                out_samples.extend_from_slice(&scratch);
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(AudioError(format!("audio decode error: {e}"))),
        }
    }

    let pcm = PcmBuffer {
        sample_rate,
        channels,
        samples: out_samples,
    }
    .to_stereo();

    Ok(match target_sample_rate {
        Some(target) => pcm.resample_linear(target),
        None => pcm,
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn decode_file(
    path: &std::path::Path,
    target_sample_rate: Option<u32>,
) -> Result<PcmBuffer, AudioError> {
    let bytes = std::fs::read(path)
        .map_err(|e| AudioError(format!("failed to read {}: {e}", path.display())))?;
    let ext = path.extension().and_then(|e| e.to_str());
    decode_bytes(bytes, ext, target_sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_wav_i16(sample_rate: u32, frames: usize) -> Vec<u8> {
        let num_channels: u16 = 2;
        let bits_per_sample: u16 = 16;
        let block_align = num_channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * block_align as u32;
        let data_size = (frames * block_align as usize) as u32;
        let riff_size = 36 + data_size;

        let mut buf = Vec::with_capacity(44 + data_size as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&num_channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());

        for i in 0..frames {
            let phase = (i as f32 / sample_rate as f32) * 440.0 * core::f32::consts::TAU;
            let sample = (phase.sin() * 16000.0) as i16;
            buf.extend_from_slice(&sample.to_le_bytes());
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        buf
    }

    #[test]
    fn decode_in_memory_wav_and_extract_peaks() {
        let wav = build_test_wav_i16(44_100, 4_410);
        let pcm = decode_bytes(wav, Some("wav"), None).expect("decode wav");
        assert_eq!(pcm.sample_rate, 44_100);
        assert_eq!(pcm.channels, 2);
        assert_eq!(pcm.frame_count(), 4_410);
        assert!((pcm.duration().as_millis_f64() - 100.0).abs() < 0.1);

        let peaks = pcm.extract_waveform_peaks(16);
        assert_eq!(peaks.len(), 16);
        assert!(
            peaks
                .iter()
                .any(|&(min_v, max_v)| max_v > 0.2 && min_v < -0.2)
        );
    }
}
