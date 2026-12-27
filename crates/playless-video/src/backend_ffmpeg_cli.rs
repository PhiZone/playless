use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use crate::{
    DecodedVideoFrame, VideoColorMatrix, VideoColorRange, VideoColorSpace, VideoFrameData,
    VideoFrameSource, VideoMetadata,
};

/// Deterministic FFmpeg CLI subprocess decoder emitting raw `yuv420p` planes (or `rgba` when
/// the input video stream carries an alpha channel, e.g. VP8/VP9 WebM with `alpha_mode=1`).
/// Intended primarily for headless/offline rendering, where process isolation, frame-exact `-ss`
/// seeking, and zero native build deps shine.
pub struct FfmpegCliDecoder {
    path: PathBuf,
    ffmpeg_bin: String,
    meta: VideoMetadata,
    has_alpha: bool,
    input_decoder: Option<&'static str>,
    stream_fps: f64,
    pipe: Option<ActivePipe>,
    last_frame: Option<DecodedVideoFrame>,
    pending_request: Option<f64>,
    eof: bool,
}

struct ActivePipe {
    child: Child,
    stdout: ChildStdout,
    anchor_sec: f64,
    next_local_frame: u64,
    last_emitted_idx: Option<i64>,
}

impl ActivePipe {
    fn stop(mut self) {
        drop(self.stdout);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl FfmpegCliDecoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_bins(path, "ffmpeg", "ffprobe", None)
    }

    pub fn open_for_export(path: &Path, target_fps: Option<f64>) -> Result<Self, String> {
        Self::open_with_bins(path, "ffmpeg", "ffprobe", target_fps)
    }

    pub fn open_with_bins(
        path: &Path,
        ffmpeg_bin: &str,
        ffprobe_bin: &str,
        target_fps: Option<f64>,
    ) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("video file not found: {}", path.display()));
        }
        let probed = probe_video_metadata(path, ffprobe_bin, ffmpeg_bin)?;
        let meta = probed.meta;
        if meta.width == 0 || meta.height == 0 {
            return Err(format!("video has invalid dimensions: {}", path.display()));
        }
        let stream_fps = target_fps
            .filter(|f| f.is_finite() && *f > 0.0)
            .or(meta.fps.filter(|f| f.is_finite() && *f > 0.0))
            .unwrap_or(30.0);

        Ok(Self {
            path: path.to_path_buf(),
            ffmpeg_bin: ffmpeg_bin.to_string(),
            meta,
            has_alpha: probed.has_alpha,
            input_decoder: probed.input_decoder,
            stream_fps,
            pipe: None,
            last_frame: None,
            pending_request: None,
            eof: false,
        })
    }

    /// Blocking, frame-exact decode for offline rendering and random-seek segmented exports.
    /// Returns the frame covering `video_time_sec` (retaining the final frame past EOF).
    pub fn wait_frame_at(&mut self, video_time_sec: f64) -> Result<Option<&DecodedVideoFrame>, String> {
        let mut t = video_time_sec.max(0.0);
        if let Some(dur) = self.meta.duration_sec {
            let last_slot = (dur - 1.0 / self.stream_fps).max(0.0);
            if t >= last_slot {
                if self.eof && self.last_frame.is_some() {
                    return Ok(self.last_frame.as_ref());
                }
                t = last_slot;
            }
        }
        let needs_restart = match &self.pipe {
            None => !self.eof || self.last_frame.as_ref().is_some_and(|f| t + 1e-6 < f.pts_sec),
            Some(p) => {
                if t + 1e-6 < p.anchor_sec {
                    true
                } else {
                    let cur_sec = p.last_emitted_idx.map_or(p.anchor_sec, |i| {
                        p.anchor_sec + i as f64 / self.stream_fps
                    });
                    // Backward jump or large forward jump (> 0.5s): respawn accurately at `-ss t`.
                    (t + 1e-6 < cur_sec) || (t - cur_sec > 0.5)
                }
            }
        };

        if needs_restart {
            self.restart_pipe_at(t)?;
        }

        let target_local_idx = {
            let Some(p) = &self.pipe else {
                return Ok(self.last_frame.as_ref());
            };
            ((t - p.anchor_sec).max(0.0) * self.stream_fps + 1e-6).floor() as u64
        };

        if self
            .pipe
            .as_ref()
            .and_then(|p| p.last_emitted_idx)
            .is_some_and(|emitted| emitted as u64 >= target_local_idx)
        {
            return Ok(self.last_frame.as_ref());
        }

        let w = self.meta.width as usize;
        let h = self.meta.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let y_len = w * h;
        let uv_len = cw * ch;

        while let Some(mut pipe) = self.pipe.take() {
            let read_res: std::io::Result<Option<VideoFrameData>> = if self.has_alpha {
                let mut rgba = vec![0u8; w * h * 4];
                read_exact_or_eof(&mut pipe.stdout, &mut rgba).map(|ok| {
                    ok.then_some(VideoFrameData::Rgba {
                        rgba,
                        stride: w * 4,
                    })
                })
            } else {
                let mut y = vec![0u8; y_len];
                let mut u = vec![0u8; uv_len];
                let mut v = vec![0u8; uv_len];
                read_exact_or_eof(&mut pipe.stdout, &mut y)
                    .and_then(|ok| {
                        if ok {
                            read_exact_or_eof(&mut pipe.stdout, &mut u)
                        } else {
                            Ok(false)
                        }
                    })
                    .and_then(|ok| {
                        if ok {
                            read_exact_or_eof(&mut pipe.stdout, &mut v)
                        } else {
                            Ok(false)
                        }
                    })
                    .map(|ok| {
                        ok.then_some(VideoFrameData::I420 {
                            y,
                            u,
                            v,
                            y_stride: w,
                            u_stride: cw,
                            v_stride: cw,
                        })
                    })
            };
            match read_res {
                Ok(Some(data)) => {
                    let frame_idx = pipe.next_local_frame;
                    pipe.next_local_frame += 1;
                    pipe.last_emitted_idx = Some(frame_idx as i64);
                    let pts_sec = pipe.anchor_sec + frame_idx as f64 / self.stream_fps;
                    let frame = DecodedVideoFrame {
                        width: self.meta.width,
                        height: self.meta.height,
                        pts_sec,
                        color_space: self.meta.color_space,
                        data,
                    };
                    self.last_frame = Some(frame);
                    self.pipe = Some(pipe);
                    if frame_idx >= target_local_idx {
                        break;
                    }
                }
                Ok(None) => {
                    pipe.stop();
                    self.eof = true;
                    break;
                }
                Err(e) => {
                    pipe.stop();
                    self.eof = true;
                    return Err(format!("ffmpeg read error: {e}"));
                }
            }
        }

        Ok(self.last_frame.as_ref())
    }

    fn restart_pipe_at(&mut self, anchor_sec: f64) -> Result<(), String> {
        if let Some(old) = self.pipe.take() {
            old.stop();
        }
        self.eof = false;
        let ss_arg = format!("{anchor_sec:.6}");
        let fps_arg = format!("{:.6}", self.stream_fps);
        let mut cmd = Command::new(&self.ffmpeg_bin);
        cmd.args(["-nostdin", "-v", "error"]);
        if anchor_sec > 0.0 {
            cmd.args(["-ss", &ss_arg]);
        }
        if let Some(dec) = self.input_decoder {
            cmd.args(["-c:v", dec]);
        }
        let pix_fmt = if self.has_alpha { "rgba" } else { "yuv420p" };
        cmd.arg("-i")
            .arg(&self.path)
            .args([
                "-an",
                "-sn",
                "-dn",
                "-fps_mode",
                "cfr",
                "-r",
                &fps_arg,
                "-f",
                "rawvideo",
                "-pix_fmt",
                pix_fmt,
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn `{}`: {e}", self.ffmpeg_bin))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "ffmpeg stdout pipe unavailable".to_string())?;
        self.pipe = Some(ActivePipe {
            child,
            stdout,
            anchor_sec,
            next_local_frame: 0,
            last_emitted_idx: None,
        });
        Ok(())
    }
}

impl Drop for FfmpegCliDecoder {
    fn drop(&mut self) {
        if let Some(pipe) = self.pipe.take() {
            pipe.stop();
        }
    }
}

impl VideoFrameSource for FfmpegCliDecoder {
    fn metadata(&self) -> &VideoMetadata {
        &self.meta
    }

    fn request_time(&mut self, video_time_sec: f64, _playback_rate: f64, _playing: bool) {
        self.pending_request = Some(video_time_sec.max(0.0));
    }

    fn poll_frame(&mut self) -> Option<DecodedVideoFrame> {
        let t = self.pending_request.take()?;
        self.wait_frame_at(t).ok().flatten().cloned()
    }

    fn reset(&mut self) {
        if let Some(pipe) = self.pipe.take() {
            pipe.stop();
        }
        self.last_frame = None;
        self.pending_request = None;
        self.eof = false;
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

struct ProbedVideo {
    meta: VideoMetadata,
    has_alpha: bool,
    input_decoder: Option<&'static str>,
}

fn probe_video_metadata(
    path: &Path,
    ffprobe_bin: &str,
    _ffmpeg_bin: &str,
) -> Result<ProbedVideo, String> {
    let output = Command::new(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration,color_space,color_range,codec_name,pix_fmt:stream_tags=alpha_mode",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("failed to run `{ffprobe_bin}`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffprobe failed for {}: {}", path.display(), stderr.trim()));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut duration_sec: Option<f64> = None;
    let mut avg_fps: Option<f64> = None;
    let mut r_fps: Option<f64> = None;
    let mut matrix = VideoColorMatrix::Bt601;
    let mut range = VideoColorRange::Limited;
    let mut codec_name = String::new();
    let mut pix_fmt = String::new();
    let mut alpha_mode = false;

    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim();
        if v.is_empty() || v.eq_ignore_ascii_case("N/A") || v.eq_ignore_ascii_case("unknown") {
            continue;
        }
        match k.trim() {
            "width" => width = v.parse().unwrap_or(width),
            "height" => height = v.parse().unwrap_or(height),
            "avg_frame_rate" => avg_fps = parse_rational(v),
            "r_frame_rate" => r_fps = parse_rational(v),
            "duration" => {
                if let Ok(d) = v.parse::<f64>()
                    && d.is_finite()
                    && d > 0.0
                {
                    duration_sec = Some(duration_sec.map_or(d, |prev| prev.max(d)));
                }
            }
            "color_space" => matrix = VideoColorMatrix::from_metadata_str(v),
            "color_range" => range = VideoColorRange::from_metadata_str(v),
            "codec_name" => codec_name = v.to_ascii_lowercase(),
            "pix_fmt" => pix_fmt = v.to_ascii_lowercase(),
            "TAG:alpha_mode" => alpha_mode = v == "1" || v.eq_ignore_ascii_case("true"),
            _ => {}
        }
    }

    let pix_has_alpha = pix_fmt.starts_with("yuva")
        || pix_fmt.contains("rgba")
        || pix_fmt.contains("bgra")
        || pix_fmt.contains("argb")
        || pix_fmt.contains("abgr")
        || pix_fmt.starts_with("gbrap")
        || pix_fmt.starts_with("ya");
    let has_alpha = alpha_mode || pix_has_alpha;
    let input_decoder = if has_alpha {
        match codec_name.as_str() {
            "vp9" => Some("libvpx-vp9"),
            "vp8" => Some("libvpx"),
            _ => None,
        }
    } else {
        None
    };

    Ok(ProbedVideo {
        meta: VideoMetadata {
            width,
            height,
            duration_sec,
            fps: avg_fps.or(r_fps),
            color_space: VideoColorSpace { matrix, range },
        },
        has_alpha,
        input_decoder,
    })
}

fn parse_rational(s: &str) -> Option<f64> {
    let (num, den) = s.split_once('/')?;
    let n = num.parse::<f64>().ok()?;
    let d = den.parse::<f64>().ok()?;
    (d > 0.0 && n > 0.0).then_some(n / d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_cli_decodes_sequential_and_random_seek_identically() {
        let Ok(probe) = Command::new("ffmpeg").arg("-version").output() else {
            eprintln!("skipping ffmpeg cli test: ffmpeg not installed");
            return;
        };
        if !probe.status.success() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("playless_vid_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let vid_path = dir.join("bars_10fps.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x64:rate=10:duration=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-g",
                "5",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
            ])
            .arg(&vid_path)
            .status()
            .expect("spawn ffmpeg testsrc");
        assert!(status.success());

        let mut seq = FfmpegCliDecoder::open_for_export(&vid_path, Some(10.0)).unwrap();
        assert_eq!(seq.metadata().width, 64);
        assert_eq!(seq.metadata().height, 64);
        assert_eq!(seq.metadata().color_space.matrix, VideoColorMatrix::Bt709);

        let mut expected = Vec::new();
        for idx in [0usize, 5, 12, 19] {
            let f = seq.wait_frame_at(idx as f64 / 10.0).unwrap().unwrap().clone();
            expected.push((idx, f));
        }

        let mut rnd = FfmpegCliDecoder::open_for_export(&vid_path, Some(10.0)).unwrap();
        for (idx, exp) in expected.iter().rev() {
            let got = rnd.wait_frame_at(*idx as f64 / 10.0).unwrap().unwrap();
            match (&got.data, &exp.data) {
                (
                    VideoFrameData::I420 { y: gy, u: gu, v: gv, .. },
                    VideoFrameData::I420 { y: ey, u: eu, v: ev, .. },
                ) => {
                    assert_eq!(gy, ey, "Y mismatch at frame {idx}");
                    assert_eq!(gu, eu, "U mismatch at frame {idx}");
                    assert_eq!(gv, ev, "V mismatch at frame {idx}");
                }
                _ => panic!("expected I420"),
            }
        }

        let eof_frame = rnd.wait_frame_at(5.0).unwrap().unwrap();
        assert!(eof_frame.pts_sec >= 1.8, "EOF should retain final frame");

        drop(seq);
        drop(rnd);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
