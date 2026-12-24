#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

use crate::engine::{MobileConfig, MobileEngine, MobileTelemetry, MobileTouchEvent};

pub struct PlaylessMobileEngine(pub(crate) MobileEngine);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaylessTouchEvent {
    pub pointer_id: u64,
    pub phase: u32,
    pub x_px: f32,
    pub y_px: f32,
    pub event_time_ns: i64,
    pub now_ns: i64,
}

impl From<PlaylessTouchEvent> for MobileTouchEvent {
    fn from(value: PlaylessTouchEvent) -> Self {
        Self {
            pointer_id: value.pointer_id,
            phase: value.phase,
            x_px: value.x_px,
            y_px: value.y_px,
            event_time_ns: value.event_time_ns,
            now_ns: value.now_ns,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaylessConfig {
    pub autoplay: bool,
    pub practice: bool,
    pub challenge_mode: bool,
    pub overlay_enabled: bool,
    pub fc_ap_indicator: bool,
    pub simultaneous_note_hint: bool,
    pub hide_score_subline: bool,
    pub flip_mask: u8,
    pub aspect_mode: u32,
    pub ui_theme: u32,
    pub rate: f64,
    pub bg_blur: f32,
    pub bg_luminance: f32,
    pub note_scale: f32,
    pub line_thickness: f32,
    pub input_offset_ms: f32,
    pub visual_offset_ms: f32,
    pub dpi: f32,
    pub hitsound_mode: u32,
    pub hitsound_volume: f32,
    pub music_volume: f32,
}

impl Default for PlaylessConfig {
    fn default() -> Self {
        Self::from(MobileConfig::default())
    }
}

impl From<MobileConfig> for PlaylessConfig {
    fn from(c: MobileConfig) -> Self {
        Self {
            autoplay: c.autoplay,
            practice: c.practice,
            challenge_mode: c.challenge_mode,
            overlay_enabled: c.overlay_enabled,
            fc_ap_indicator: c.fc_ap_indicator,
            simultaneous_note_hint: c.simultaneous_note_hint,
            hide_score_subline: c.hide_score_subline,
            flip_mask: c.flip_mask,
            aspect_mode: c.aspect_mode,
            ui_theme: c.ui_theme,
            rate: c.rate,
            bg_blur: c.bg_blur,
            bg_luminance: c.bg_luminance,
            note_scale: c.note_scale,
            line_thickness: c.line_thickness,
            input_offset_ms: c.input_offset_ms,
            visual_offset_ms: c.visual_offset_ms,
            dpi: c.dpi,
            hitsound_mode: c.hitsound_mode,
            hitsound_volume: c.hitsound_volume,
            music_volume: c.music_volume,
        }
    }
}

impl From<PlaylessConfig> for MobileConfig {
    fn from(c: PlaylessConfig) -> Self {
        Self {
            autoplay: c.autoplay,
            practice: c.practice,
            challenge_mode: c.challenge_mode,
            overlay_enabled: c.overlay_enabled,
            fc_ap_indicator: c.fc_ap_indicator,
            simultaneous_note_hint: c.simultaneous_note_hint,
            hide_score_subline: c.hide_score_subline,
            flip_mask: c.flip_mask,
            aspect_mode: c.aspect_mode,
            ui_theme: c.ui_theme,
            rate: c.rate,
            bg_blur: c.bg_blur,
            bg_luminance: c.bg_luminance,
            note_scale: c.note_scale,
            line_thickness: c.line_thickness,
            input_offset_ms: c.input_offset_ms,
            visual_offset_ms: c.visual_offset_ms,
            dpi: c.dpi,
            hitsound_mode: c.hitsound_mode,
            hitsound_volume: c.hitsound_volume,
            music_volume: c.music_volume,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaylessTelemetry {
    pub phase: u32,
    pub score: u32,
    pub display_score: u32,
    pub combo: u32,
    pub max_combo: u32,
    pub perfect: u32,
    pub good: u32,
    pub bad: u32,
    pub miss: u32,
    pub media_ms: f64,
    pub transport_ms: f64,
    pub duration_ms: f64,
    pub beat: f64,
    pub bpm: f64,
    pub accuracy: f64,
    pub std_dev_ms: f64,
    pub rate: f64,
    pub playing: bool,
    pub can_seek: bool,
    pub is_dragging: bool,
    pub finished: bool,
    pub exit_requested: bool,
}

impl From<MobileTelemetry> for PlaylessTelemetry {
    fn from(t: MobileTelemetry) -> Self {
        Self {
            phase: t.phase,
            score: t.score,
            display_score: t.display_score,
            combo: t.combo,
            max_combo: t.max_combo,
            perfect: t.perfect,
            good: t.good,
            bad: t.bad,
            miss: t.miss,
            media_ms: t.media_ms,
            transport_ms: t.transport_ms,
            duration_ms: t.duration_ms,
            beat: t.beat,
            bpm: t.bpm,
            accuracy: t.accuracy,
            std_dev_ms: t.std_dev_ms,
            rate: t.rate,
            playing: t.playing,
            can_seek: t.can_seek,
            is_dragging: t.is_dragging,
            finished: t.finished,
            exit_requested: t.exit_requested,
        }
    }
}

fn with_engine<F>(engine: *mut PlaylessMobileEngine, f: F) -> i32
where
    F: FnOnce(&mut MobileEngine) -> Result<(), String>,
{
    let Some(wrapper) = (unsafe { engine.as_mut() }) else {
        return -1;
    };
    let res = catch_unwind(AssertUnwindSafe(|| f(&mut wrapper.0)));
    match res {
        Ok(Ok(())) => {
            wrapper.0.clear_last_error();
            0
        }
        Ok(Err(msg)) => {
            wrapper.0.set_last_error(msg);
            -2
        }
        Err(_) => {
            wrapper
                .0
                .set_last_error("rust panic in playless mobile runtime");
            -3
        }
    }
}

fn copy_str_to_c(text: &str, out_buf: *mut u8, buf_len: usize) -> usize {
    let bytes = text.as_bytes();
    if out_buf.is_null() || buf_len == 0 {
        return bytes.len();
    }
    let copy_len = bytes.len().min(buf_len.saturating_sub(1));
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, copy_len);
        *out_buf.add(copy_len) = 0;
    }
    bytes.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_default_config() -> PlaylessConfig {
    PlaylessConfig::default()
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_create() -> *mut PlaylessMobileEngine {
    let res = catch_unwind(|| MobileEngine::new().ok().map(PlaylessMobileEngine));
    match res {
        Ok(Some(engine)) => Box::into_raw(Box::new(engine)),
        _ => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_destroy(engine: *mut PlaylessMobileEngine) {
    if !engine.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(engine));
        }));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_attach_metal_layer(
    engine: *mut PlaylessMobileEngine,
    ca_metal_layer: *mut c_void,
    width: u32,
    height: u32,
    scale_factor: f32,
) -> i32 {
    with_engine(engine, |e| {
        e.attach_metal_layer(ca_metal_layer, width, height, scale_factor)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_attach_android_window(
    engine: *mut PlaylessMobileEngine,
    a_native_window: *mut c_void,
    width: u32,
    height: u32,
    scale_factor: f32,
) -> i32 {
    with_engine(engine, |e| {
        e.attach_android_window(a_native_window, width, height, scale_factor)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_detach_surface(engine: *mut PlaylessMobileEngine) -> i32 {
    with_engine(engine, |e| {
        e.detach_surface();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_resize(
    engine: *mut PlaylessMobileEngine,
    width: u32,
    height: u32,
    scale_factor: f32,
    safe_top: f32,
    safe_right: f32,
    safe_bottom: f32,
    safe_left: f32,
) -> i32 {
    with_engine(engine, |e| {
        e.resize(
            width,
            height,
            scale_factor,
            [safe_top, safe_right, safe_bottom, safe_left],
        );
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_load_sample_chart(engine: *mut PlaylessMobileEngine) -> i32 {
    with_engine(engine, |e| e.load_sample_chart())
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_load_pez_bytes(
    engine: *mut PlaylessMobileEngine,
    data: *const u8,
    len: usize,
) -> i32 {
    if data.is_null() {
        return with_engine(engine, |_| Err("pez bytes pointer is null".to_string()));
    }
    let slice = unsafe { slice::from_raw_parts(data, len) };
    with_engine(engine, |e| e.load_pez_bytes(slice))
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_load_respack_bytes(
    engine: *mut PlaylessMobileEngine,
    data: *const u8,
    len: usize,
) -> i32 {
    if data.is_null() {
        return with_engine(engine, |_| Err("respack bytes pointer is null".to_string()));
    }
    let slice = unsafe { slice::from_raw_parts(data, len) };
    with_engine(engine, |e| e.load_respack_bytes(slice))
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_reset_respack(engine: *mut PlaylessMobileEngine) -> i32 {
    with_engine(engine, |e| e.reset_respack())
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_set_config(
    engine: *mut PlaylessMobileEngine,
    config: *const PlaylessConfig,
) -> i32 {
    let Some(cfg) = (unsafe { config.as_ref() }) else {
        return with_engine(engine, |_| Err("config pointer is null".to_string()));
    };
    let mobile_cfg = MobileConfig::from(*cfg);
    with_engine(engine, |e| e.set_config(mobile_cfg))
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_command(engine: *mut PlaylessMobileEngine, action: u32) -> i32 {
    with_engine(engine, |e| {
        e.command(action);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_seek_ms(engine: *mut PlaylessMobileEngine, time_ms: f64) -> i32 {
    with_engine(engine, |e| {
        e.seek_ms(time_ms);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_on_background(engine: *mut PlaylessMobileEngine) -> i32 {
    with_engine(engine, |e| {
        e.on_background();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_on_foreground(engine: *mut PlaylessMobileEngine) -> i32 {
    with_engine(engine, |e| {
        e.on_foreground();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_push_touches(
    engine: *mut PlaylessMobileEngine,
    events: *const PlaylessTouchEvent,
    count: usize,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if events.is_null() {
        return with_engine(engine, |_| Err("touch events pointer is null".to_string()));
    }
    let slice = unsafe { slice::from_raw_parts(events, count) };
    let converted: Vec<MobileTouchEvent> =
        slice.iter().copied().map(MobileTouchEvent::from).collect();
    with_engine(engine, |e| {
        e.push_touches(&converted);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_tick_and_render(
    engine: *mut PlaylessMobileEngine,
    out_telemetry: *mut PlaylessTelemetry,
) -> i32 {
    with_engine(engine, |e| {
        let tel = e.tick_and_render();
        if let Some(out) = unsafe { out_telemetry.as_mut() } {
            *out = PlaylessTelemetry::from(tel);
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_last_error(
    engine: *const PlaylessMobileEngine,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return copy_str_to_c("null engine", out_buf, buf_len);
    };
    copy_str_to_c(wrapper.0.last_error(), out_buf, buf_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_chart_meta_json(
    engine: *const PlaylessMobileEngine,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return copy_str_to_c("{}", out_buf, buf_len);
    };
    let json = wrapper.0.chart_meta_json();
    copy_str_to_c(&json, out_buf, buf_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_set_video_cache_dir(
    engine: *mut PlaylessMobileEngine,
    path_utf8: *const c_char,
) -> i32 {
    if path_utf8.is_null() {
        return with_engine(engine, |_| Err("cache dir pointer is null".to_string()));
    }
    let Ok(text) = (unsafe { CStr::from_ptr(path_utf8) }).to_str() else {
        return with_engine(engine, |_| Err("cache dir is not valid UTF-8".to_string()));
    };
    with_engine(engine, |e| {
        e.set_video_cache_dir(text);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_video_manifest_json(
    engine: *const PlaylessMobileEngine,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return copy_str_to_c("{\"generation\":0,\"videos\":[]}", out_buf, buf_len);
    };
    let json = wrapper.0.video_manifest_json();
    copy_str_to_c(&json, out_buf, buf_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_video_sync_state_json(
    engine: *const PlaylessMobileEngine,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return copy_str_to_c(
            "{\"generation\":0,\"playing\":false,\"rate\":1.0,\"seek_seq\":0,\"videos\":[]}",
            out_buf,
            buf_len,
        );
    };
    let json = wrapper.0.video_sync_state_json();
    copy_str_to_c(&json, out_buf, buf_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_video_set_metadata(
    engine: *mut PlaylessMobileEngine,
    generation: u64,
    index: u32,
    width: u32,
    height: u32,
    duration_ms: f64,
    ready: bool,
) -> i32 {
    with_engine(engine, |e| {
        e.set_video_metadata(generation, index, width, height, duration_ms, ready);
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn playless_mobile_video_push_nv12(
    engine: *mut PlaylessMobileEngine,
    generation: u64,
    index: u32,
    width: u32,
    height: u32,
    color_matrix: u32,
    color_range: u32,
    y_ptr: *const u8,
    y_len: usize,
    y_stride: u32,
    uv_ptr: *const u8,
    uv_len: usize,
    uv_stride: u32,
) -> i32 {
    if y_ptr.is_null() || uv_ptr.is_null() {
        return with_engine(engine, |_| Err("NV12 plane pointer is null".to_string()));
    }
    let y = unsafe { slice::from_raw_parts(y_ptr, y_len) };
    let uv = unsafe { slice::from_raw_parts(uv_ptr, uv_len) };
    with_engine(engine, |e| {
        e.push_video_nv12(
            generation,
            index,
            width,
            height,
            color_matrix,
            color_range,
            y,
            y_stride,
            uv,
            uv_stride,
        );
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn playless_mobile_video_push_i420(
    engine: *mut PlaylessMobileEngine,
    generation: u64,
    index: u32,
    width: u32,
    height: u32,
    color_matrix: u32,
    color_range: u32,
    y_ptr: *const u8,
    y_len: usize,
    y_stride: u32,
    u_ptr: *const u8,
    u_len: usize,
    u_stride: u32,
    v_ptr: *const u8,
    v_len: usize,
    v_stride: u32,
) -> i32 {
    if y_ptr.is_null() || u_ptr.is_null() || v_ptr.is_null() {
        return with_engine(engine, |_| Err("I420 plane pointer is null".to_string()));
    }
    let y = unsafe { slice::from_raw_parts(y_ptr, y_len) };
    let u = unsafe { slice::from_raw_parts(u_ptr, u_len) };
    let v = unsafe { slice::from_raw_parts(v_ptr, v_len) };
    with_engine(engine, |e| {
        e.push_video_i420(
            generation,
            index,
            width,
            height,
            color_matrix,
            color_range,
            y,
            y_stride,
            u,
            u_stride,
            v,
            v_stride,
        );
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn playless_mobile_video_push_rgba(
    engine: *mut PlaylessMobileEngine,
    generation: u64,
    index: u32,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    rgba_ptr: *const u8,
    rgba_len: usize,
) -> i32 {
    if rgba_ptr.is_null() {
        return with_engine(engine, |_| Err("RGBA buffer pointer is null".to_string()));
    }
    let rgba = unsafe { slice::from_raw_parts(rgba_ptr, rgba_len) };
    with_engine(engine, |e| {
        e.push_video_rgba(generation, index, width, height, bytes_per_row, rgba);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_set_audio_latency_ms(
    engine: *mut PlaylessMobileEngine,
    latency_ms: f32,
) -> i32 {
    with_engine(engine, |e| {
        e.set_audio_latency_ms(latency_ms);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_set_display_latency_ms(
    engine: *mut PlaylessMobileEngine,
    latency_ms: f32,
) -> i32 {
    with_engine(engine, |e| {
        e.set_display_latency_ms(latency_ms);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_recorded_event_count(
    engine: *const PlaylessMobileEngine,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return 0;
    };
    wrapper.0.recorded_event_count()
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_export_replay_bytes(
    engine: *const PlaylessMobileEngine,
    out_buf: *mut u8,
    buf_len: usize,
) -> usize {
    let Some(wrapper) = (unsafe { engine.as_ref() }) else {
        return 0;
    };
    let Ok(bytes) = catch_unwind(AssertUnwindSafe(|| wrapper.0.export_replay_bytes()))
        .unwrap_or_else(|_| Err(String::new()))
    else {
        return 0;
    };
    if !out_buf.is_null() && buf_len >= bytes.len() && !bytes.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
        }
    }
    bytes.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_build_info(out_buf: *mut u8, buf_len: usize) -> usize {
    copy_str_to_c(playless_build_info::BUILD_STAMP, out_buf, buf_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn playless_mobile_is_dev_build() -> bool {
    playless_build_info::IS_DEV_BUILD
}
