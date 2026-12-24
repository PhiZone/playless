use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use libloading::Library;

use crate::{
    DecodedVideoFrame, SeekDecision, VideoColorMatrix, VideoColorRange, VideoColorSpace,
    VideoFrameData, VideoFrameSource, VideoMetadata, VideoSeekController,
};

const EXPECTED_ABI_VERSION: u32 = 1;

#[cfg(target_os = "windows")]
const SHIM_LIB_NAME: &str = "playless_video_libav.dll";
#[cfg(target_os = "macos")]
const SHIM_LIB_NAME: &str = "libplayless_video_libav.dylib";
#[cfg(all(unix, not(target_os = "macos")))]
const SHIM_LIB_NAME: &str = "libplayless_video_libav.so";

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct PlvMeta {
    width: u32,
    height: u32,
    color_matrix: u32,
    color_range: u32,
    duration_sec: f64,
    fps: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct PlvFrame {
    width: u32,
    height: u32,
    pix_fmt: u32,
    color_matrix: u32,
    color_range: u32,
    _pad: u32,
    pts_sec: f64,
    plane0: *const u8,
    plane1: *const u8,
    plane2: *const u8,
    stride0: u32,
    stride1: u32,
    stride2: u32,
}

impl Default for PlvFrame {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            pix_fmt: 0,
            color_matrix: 0,
            color_range: 0,
            _pad: 0,
            pts_sec: 0.0,
            plane0: std::ptr::null(),
            plane1: std::ptr::null(),
            plane2: std::ptr::null(),
            stride0: 0,
            stride1: 0,
            stride2: 0,
        }
    }
}

struct ShimApi {
    _lib: Library,
    open: unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut PlvMeta, *mut c_char, usize) -> i32,
    seek: unsafe extern "C" fn(*mut c_void, f64) -> i32,
    read_frame: unsafe extern "C" fn(*mut c_void, *mut PlvFrame) -> i32,
    close: unsafe extern "C" fn(*mut c_void),
    ffmpeg_versions: unsafe extern "C" fn(*mut u32, *mut u32, *mut u32),
}

// Function pointers into an immutable loaded dynamic library are safe to share across threads.
unsafe impl Send for ShimApi {}
unsafe impl Sync for ShimApi {}

static SHIM: OnceLock<Result<Arc<ShimApi>, String>> = OnceLock::new();

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(dir) = std::env::var("PLAYLESS_FFMPEG_DIR")
        && !dir.trim().is_empty()
    {
        out.push(PathBuf::from(dir).join(SHIM_LIB_NAME));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        out.push(dir.join("lib").join(SHIM_LIB_NAME));
        out.push(dir.join(SHIM_LIB_NAME));
    }
    out.push(PathBuf::from(SHIM_LIB_NAME));
    out
}

fn open_library(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(target_os = "windows")]
    {
        use libloading::os::windows::{
            LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
            Library as WinLibrary,
        };
        if path.is_absolute() {
            // SAFETY: loading documented playless_video_libav shim; flags resolve sibling av*.dlls from its directory.
            return unsafe {
                WinLibrary::load_with_flags(
                    path,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            }
            .map(Into::into);
        }
    }
    // SAFETY: loading the documented playless_video_libav shim library; ABI version checked below.
    unsafe { Library::new(path) }
}

fn load_shim() -> Result<Arc<ShimApi>, String> {
    SHIM.get_or_init(|| {
        let mut last_err = String::new();
        for path in candidate_paths() {
            match open_library(&path) {
                Ok(lib) => {
                    let api = unsafe {
                        let abi_fn: libloading::Symbol<unsafe extern "C" fn() -> u32> = lib
                            .get(b"plv_abi_version\0")
                            .map_err(|e| format!("{}: missing plv_abi_version: {e}", path.display()))?;
                        let abi = abi_fn();
                        if abi != EXPECTED_ABI_VERSION {
                            return Err(format!(
                                "{}: ABI mismatch (got {abi}, expected {EXPECTED_ABI_VERSION})",
                                path.display()
                            ));
                        }
                        let open = *lib
                            .get::<unsafe extern "C" fn(
                                *const c_char,
                                *mut *mut c_void,
                                *mut PlvMeta,
                                *mut c_char,
                                usize,
                            ) -> i32>(b"plv_open\0")
                            .map_err(|e| e.to_string())?;
                        let seek = *lib
                            .get::<unsafe extern "C" fn(*mut c_void, f64) -> i32>(b"plv_seek\0")
                            .map_err(|e| e.to_string())?;
                        let read_frame = *lib
                            .get::<unsafe extern "C" fn(*mut c_void, *mut PlvFrame) -> i32>(
                                b"plv_read_frame\0",
                            )
                            .map_err(|e| e.to_string())?;
                        let close = *lib
                            .get::<unsafe extern "C" fn(*mut c_void)>(b"plv_close\0")
                            .map_err(|e| e.to_string())?;
                        let ffmpeg_versions = *lib
                            .get::<unsafe extern "C" fn(*mut u32, *mut u32, *mut u32)>(
                                b"plv_ffmpeg_versions\0",
                            )
                            .map_err(|e| e.to_string())?;
                        ShimApi {
                            _lib: lib,
                            open,
                            seek,
                            read_frame,
                            close,
                            ffmpeg_versions,
                        }
                    };
                    let (mut vu, mut vc, mut vf) = (0u32, 0u32, 0u32);
                    unsafe { (api.ffmpeg_versions)(&mut vu, &mut vc, &mut vf) };
                    let _ = (vu, vc, vf);
                    return Ok(Arc::new(api));
                }
                Err(e) => last_err = format!("{}: {e}", path.display()),
            }
        }
        Err(format!(
            "LGPL libav shim `{SHIM_LIB_NAME}` unavailable (last error: {last_err}); see crates/playless-video/native/README.md"
        ))
    })
    .clone()
}

/// Checks whether the dynamic LGPL `libav*` shim can be loaded in this environment.
pub fn probe_libav_available() -> Result<(), String> {
    load_shim().map(|_| ())
}

struct SendHandle {
    api: Arc<ShimApi>,
    ptr: *mut c_void,
}

// Each `PlvHandle` is owned exclusively by a single background decode thread.
unsafe impl Send for SendHandle {}

impl Drop for SendHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.close)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[derive(Default)]
struct SharedRequest {
    /// `None` = pre-start standby, `Some(t)` = target video time in seconds.
    target_sec: Option<f64>,
    has_request: bool,
    exit: bool,
}

struct SharedState {
    req: Mutex<SharedRequest>,
    cv: Condvar,
    latest_frame: Mutex<Option<DecodedVideoFrame>>,
}

/// Desktop A2 real-time video decoder backed by a dynamically-loaded LGPL `libav*` shim,
/// running on a dedicated background thread with single-slot frame delivery and shared seek policy.
pub struct LibavDecoder {
    meta: VideoMetadata,
    shared: Arc<SharedState>,
    handle: Option<JoinHandle<()>>,
}

impl LibavDecoder {
    pub fn open(path: &Path) -> Result<Self, String> {
        let api = load_shim()?;
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "video path contains interior NUL byte".to_string())?;
        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        let mut raw_meta = PlvMeta::default();
        let mut err_buf = [0u8; 256];
        let rc = unsafe {
            (api.open)(
                c_path.as_ptr(),
                &mut raw_ptr,
                &mut raw_meta,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc < 0 || raw_ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("libav open failed for {}: {msg}", path.display()));
        }

        let meta = VideoMetadata {
            width: raw_meta.width,
            height: raw_meta.height,
            duration_sec: (raw_meta.duration_sec >= 0.0).then_some(raw_meta.duration_sec),
            fps: (raw_meta.fps > 0.0).then_some(raw_meta.fps),
            color_space: VideoColorSpace {
                matrix: match raw_meta.color_matrix {
                    1 => VideoColorMatrix::Bt709,
                    2 => VideoColorMatrix::Bt2020,
                    _ => VideoColorMatrix::Bt601,
                },
                range: if raw_meta.color_range == 1 {
                    VideoColorRange::Full
                } else {
                    VideoColorRange::Limited
                },
            },
        };

        let shared = Arc::new(SharedState {
            req: Mutex::new(SharedRequest {
                target_sec: None,
                has_request: true,
                exit: false,
            }),
            cv: Condvar::new(),
            latest_frame: Mutex::new(None),
        });
        let thread_shared = Arc::clone(&shared);
        let send_handle = SendHandle { api, ptr: raw_ptr };
        let join = std::thread::Builder::new()
            .name("playless-libav-decode".to_string())
            .spawn(move || decode_loop(send_handle, thread_shared))
            .map_err(|e| format!("failed to spawn libav decode thread: {e}"))?;

        Ok(Self {
            meta,
            shared,
            handle: Some(join),
        })
    }
}

impl Drop for LibavDecoder {
    fn drop(&mut self) {
        if let Ok(mut g) = self.shared.req.lock() {
            g.exit = true;
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl VideoFrameSource for LibavDecoder {
    fn metadata(&self) -> &VideoMetadata {
        &self.meta
    }

    fn request_time(&mut self, video_time_sec: f64, _playback_rate: f64, _playing: bool) {
        let req_opt = if video_time_sec < 0.0 {
            None
        } else {
            Some(video_time_sec)
        };
        if let Ok(mut g) = self.shared.req.lock() {
            g.target_sec = req_opt;
            g.has_request = true;
            self.shared.cv.notify_one();
        }
    }

    fn poll_frame(&mut self) -> Option<DecodedVideoFrame> {
        self.shared.latest_frame.lock().ok()?.take()
    }

    fn reset(&mut self) {
        if let Ok(mut g) = self.shared.req.lock() {
            g.target_sec = None;
            g.has_request = true;
            self.shared.cv.notify_one();
        }
        if let Ok(mut slot) = self.shared.latest_frame.lock() {
            *slot = None;
        }
    }
}

fn copy_frame(f: &PlvFrame) -> Option<DecodedVideoFrame> {
    if f.width == 0 || f.height == 0 || f.plane0.is_null() || f.plane1.is_null() {
        return None;
    }
    let h = f.height as usize;
    let ch = h.div_ceil(2);
    let color_space = VideoColorSpace {
        matrix: match f.color_matrix {
            1 => VideoColorMatrix::Bt709,
            2 => VideoColorMatrix::Bt2020,
            _ => VideoColorMatrix::Bt601,
        },
        range: if f.color_range == 1 {
            VideoColorRange::Full
        } else {
            VideoColorRange::Limited
        },
    };
    let data = if f.pix_fmt == 1 {
        let y_len = (f.stride0 as usize).checked_mul(h)?;
        let uv_len = (f.stride1 as usize).checked_mul(ch)?;
        unsafe {
            VideoFrameData::Nv12 {
                y: std::slice::from_raw_parts(f.plane0, y_len).to_vec(),
                uv: std::slice::from_raw_parts(f.plane1, uv_len).to_vec(),
                y_stride: f.stride0 as usize,
                uv_stride: f.stride1 as usize,
            }
        }
    } else {
        if f.plane2.is_null() {
            return None;
        }
        let y_len = (f.stride0 as usize).checked_mul(h)?;
        let u_len = (f.stride1 as usize).checked_mul(ch)?;
        let v_len = (f.stride2 as usize).checked_mul(ch)?;
        unsafe {
            VideoFrameData::I420 {
                y: std::slice::from_raw_parts(f.plane0, y_len).to_vec(),
                u: std::slice::from_raw_parts(f.plane1, u_len).to_vec(),
                v: std::slice::from_raw_parts(f.plane2, v_len).to_vec(),
                y_stride: f.stride0 as usize,
                u_stride: f.stride1 as usize,
                v_stride: f.stride2 as usize,
            }
        }
    };
    Some(DecodedVideoFrame {
        width: f.width,
        height: f.height,
        pts_sec: f.pts_sec,
        color_space,
        data,
    })
}

fn decode_loop(handle: SendHandle, shared: Arc<SharedState>) {
    let mut ctrl = VideoSeekController::default();
    let mut last_decoded: Option<DecodedVideoFrame> = None;
    let mut raw_frame = PlvFrame::default();

    loop {
        let req_opt = {
            let mut g = shared.req.lock().unwrap();
            loop {
                if g.exit {
                    return;
                }
                if g.has_request {
                    g.has_request = false;
                    break g.target_sec;
                }
                g = shared.cv.wait(g).unwrap();
            }
        };

        let mut decision = ctrl.plan(req_opt);
        if let SeekDecision::Seek { anchor_sec } = decision {
            let rc = unsafe { (handle.api.seek)(handle.ptr, anchor_sec) };
            if rc < 0 {
                std::thread::sleep(std::time::Duration::from_millis(16));
                continue;
            }
            last_decoded = None;
            decision = SeekDecision::Decode {
                target_sec: anchor_sec,
            };
        }

        if !matches!(decision, SeekDecision::Decode { .. }) {
            continue;
        }

        loop {
            if shared.req.lock().is_ok_and(|g| g.exit) {
                return;
            }
            let rc = unsafe { (handle.api.read_frame)(handle.ptr, &mut raw_frame) };
            if rc == 1 {
                let publish = ctrl.observe_frame(raw_frame.pts_sec);
                if let Some(frame) = copy_frame(&raw_frame) {
                    if !publish {
                        last_decoded = Some(frame);
                        continue;
                    }
                    let pts = frame.pts_sec;
                    if let Ok(mut slot) = shared.latest_frame.lock() {
                        *slot = Some(frame);
                    }
                    last_decoded = None;
                    if req_opt.is_none_or(|t| pts + 1e-4 >= t) {
                        break;
                    }
                }
            } else if rc == 0 {
                ctrl.observe_eof();
                if let Some(last) = last_decoded.take()
                    && let Ok(mut slot) = shared.latest_frame.lock()
                {
                    *slot = Some(last);
                }
                break;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(16));
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_libav_shim_degrades_gracefully_with_clear_error() {
        // When the optional LGPL shim DLL is not deployed on PATH, open/probe must return Err, never panic.
        let res = probe_libav_available();
        if let Err(msg) = res {
            assert!(msg.contains(SHIM_LIB_NAME), "unexpected error: {msg}");
        }
    }

    #[test]
    fn libav_shim_decodes_seeks_and_retains_eof_when_available() {
        let env_configured = std::env::var_os("PLAYLESS_FFMPEG_DIR").is_some_and(|v| !v.is_empty());
        if let Err(err) = probe_libav_available() {
            assert!(
                !env_configured,
                "PLAYLESS_FFMPEG_DIR is set, but shim failed to load: {err}"
            );
            return;
        }

        let tmp = std::env::temp_dir().join(format!("playless_libav_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mp4 = tmp.join("red_blue.mp4");

        // 0..1s solid red, 1..2s solid blue, 30 fps, yuv420p.
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=0xff2020:s=160x120:d=1:r=30",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x2020ff:s=160x120:d=1:r=30",
                "-filter_complex",
                "[0:v][1:v]concat=n=2:v=1:a=0",
                "-c:v",
                "libx264",
                "-g",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(&mp4)
            .status()
            .expect("ffmpeg command should run");
        assert!(status.success(), "ffmpeg test fixture generation failed");

        let mut dec = LibavDecoder::open(&mp4).expect("libav open should succeed");
        let meta = dec.metadata().clone();
        assert_eq!(meta.width, 160);
        assert_eq!(meta.height, 120);
        let dur = meta.duration_sec.expect("duration should be populated");
        assert!((dur - 2.0).abs() < 0.2, "unexpected duration {dur}");
        let fps = meta.fps.expect("fps should be populated");
        assert!((fps - 30.0).abs() < 1.0, "unexpected fps {fps}");

        let wait_frame = |dec: &mut LibavDecoder, t: f64, expect_min_pts: f64| -> DecodedVideoFrame {
            dec.request_time(t, 1.0, true);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut last = None;
            while std::time::Instant::now() < deadline {
                if let Some(f) = dec.poll_frame() {
                    if f.pts_sec + 0.05 >= expect_min_pts {
                        return f;
                    }
                    last = Some(f);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            last.expect("expected decoded frame before timeout")
        };

        let sample_uv = |f: &DecodedVideoFrame| -> (u8, u8) {
            match &f.data {
                VideoFrameData::I420 {
                    u,
                    v,
                    u_stride,
                    v_stride,
                    ..
                } => (u[30 * u_stride + 40], v[30 * v_stride + 40]),
                VideoFrameData::Nv12 { uv, uv_stride, .. } => {
                    let row = 30 * uv_stride + 80;
                    (uv[row], uv[row + 1])
                }
                VideoFrameData::Rgba { .. } => panic!("expected planar YUV from libav shim"),
            }
        };

        // Sequential start: red segment (U low, V high).
        let f_red = wait_frame(&mut dec, 0.2, 0.15);
        let (u0, v0) = sample_uv(&f_red);
        assert!(
            u0 < 120 && v0 > 180,
            "expected red at t=0.2 (pts={}), got U={u0}, V={v0}",
            f_red.pts_sec
        );

        // Forward jump (> 0.5s): blue segment (U high, V low).
        let f_blue = wait_frame(&mut dec, 1.4, 1.35);
        let (u1, v1) = sample_uv(&f_blue);
        assert!(
            u1 > 180 && v1 < 120,
            "expected blue at t=1.4 (pts={}), got U={u1}, V={v1}",
            f_blue.pts_sec
        );

        // Backward seek: back to red segment.
        let f_back = wait_frame(&mut dec, 0.3, 0.25);
        let (u2, v2) = sample_uv(&f_back);
        assert!(
            u2 < 120 && v2 > 180,
            "expected red after backward seek to t=0.3 (pts={}), got U={u2}, V={v2}",
            f_back.pts_sec
        );

        // Past EOF: must finish cleanly without panic.
        dec.request_time(5.0, 1.0, true);
        std::thread::sleep(std::time::Duration::from_millis(200));
        let _ = dec.poll_frame();
        dec.reset();

        drop(dec);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
