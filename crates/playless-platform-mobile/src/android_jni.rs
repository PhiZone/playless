use std::sync::Once;

use jni::EnvUnowned;
use jni::objects::{
    JByteArray, JByteBuffer, JClass, JDoubleArray, JFloatArray, JIntArray, JLongArray, JObject,
    JString,
};
use jni::sys::{jboolean, jdouble, jfloat, jint, jlong};

use crate::engine::{MobileConfig, MobileEngine, MobileTouchEvent};
use crate::ffi::PlaylessMobileEngine;

static INIT_ANDROID_CONTEXT: Once = Once::new();

fn with_handle<F>(handle: jlong, f: F) -> jint
where
    F: FnOnce(&mut MobileEngine) -> Result<(), String>,
{
    let ptr = handle as *mut PlaylessMobileEngine;
    let Some(wrapper) = (unsafe { ptr.as_mut() }) else {
        return -1;
    };
    match f(&mut wrapper.0) {
        Ok(()) => {
            wrapper.0.clear_last_error();
            0
        }
        Err(msg) => {
            wrapper.0.set_last_error(msg);
            -2
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeInitContext<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    context: JObject<'caller>,
) {
    let outcome = unowned_env.with_env(|env| -> Result<(), jni::errors::Error> {
        let vm = env.get_java_vm()?;
        let global = env.new_global_ref(context)?;
        INIT_ANDROID_CONTEXT.call_once(|| {
            let vm_ptr = vm.get_raw().cast();
            // Intentionally leak global reference for process lifetime so `ndk_context`
            // remains valid for `cpal` AAudio stream creation across Activity lifecycles.
            let ctx_ptr = global.as_raw().cast();
            std::mem::forget(global);
            unsafe {
                ndk_context::initialize_android_context(vm_ptr, ctx_ptr);
            }
        });
        Ok(())
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>();
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeCreate<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
) -> jlong {
    let outcome = unowned_env.with_env(|_env| -> Result<jlong, jni::errors::Error> {
        let ptr = crate::ffi::playless_mobile_create();
        Ok(ptr as jlong)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeDestroy<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) {
    let outcome = unowned_env.with_env(|_env| -> Result<(), jni::errors::Error> {
        crate::ffi::playless_mobile_destroy(handle as *mut PlaylessMobileEngine);
        Ok(())
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>();
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeAttachSurface<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    surface: JObject<'caller>,
    width: jint,
    height: jint,
    scale: jfloat,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let raw_window = unsafe {
            ndk::native_window::NativeWindow::from_surface(env.get_raw().cast(), surface.as_raw())
        };
        let Some(window) = raw_window else {
            return Ok(-1);
        };
        let res = with_handle(handle, |e| {
            e.attach_android_window(
                window.ptr().as_ptr().cast(),
                width.max(1) as u32,
                height.max(1) as u32,
                scale,
            )
        });
        // `attach_android_window` calls `clone_from_ptr`, so `window` drops cleanly here.
        Ok(res)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeDetachSurface<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.detach_surface();
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeResize<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    width: jint,
    height: jint,
    scale: jfloat,
    top: jfloat,
    right: jfloat,
    bottom: jfloat,
    left: jfloat,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.resize(
                width.max(0) as u32,
                height.max(0) as u32,
                scale,
                [top, right, bottom, left],
            );
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeLoadSampleChart<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| e.load_sample_chart()))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeLoadPezBytes<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    bytes: JByteArray<'caller>,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let data = env.convert_byte_array(&bytes)?;
        Ok(with_handle(handle, |e| e.load_pez_bytes(&data)))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeLoadRespackBytes<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    bytes: JByteArray<'caller>,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let data = env.convert_byte_array(&bytes)?;
        Ok(with_handle(handle, |e| e.load_respack_bytes(&data)))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeResetRespack<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| e.reset_respack()))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSetConfig<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    autoplay: jboolean,
    practice: jboolean,
    challenge: jboolean,
    overlay: jboolean,
    rate: jdouble,
    aspect_mode: jint,
    flip_mask: jint,
    bg_blur: jfloat,
    bg_lum: jfloat,
    note_scale: jfloat,
    line_thickness: jfloat,
    fc_ap: jboolean,
    hl_hint: jboolean,
    hide_subline: jboolean,
    input_offset_ms: jfloat,
    visual_offset_ms: jfloat,
    ui_theme: jint,
    dpi: jfloat,
    hitsound_mode: jint,
    hitsound_volume: jfloat,
    music_volume: jfloat,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        let cfg = MobileConfig {
            autoplay,
            practice,
            challenge_mode: challenge,
            overlay_enabled: overlay,
            fc_ap_indicator: fc_ap,
            simultaneous_note_hint: hl_hint,
            hide_score_subline: hide_subline,
            flip_mask: flip_mask.clamp(0, 3) as u8,
            aspect_mode: aspect_mode.max(0) as u32,
            ui_theme: ui_theme.max(0) as u32,
            rate,
            bg_blur,
            bg_luminance: bg_lum,
            note_scale,
            line_thickness,
            input_offset_ms,
            visual_offset_ms,
            dpi: dpi.max(72.0),
            hitsound_mode: hitsound_mode.clamp(0, 2) as u32,
            hitsound_volume: hitsound_volume.clamp(0.0, 2.0),
            music_volume: music_volume.clamp(0.0, 2.0),
        };
        Ok(with_handle(handle, |e| e.set_config(cfg)))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeCommand<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    action: jint,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.command(action.max(0) as u32);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSeekMs<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    time_ms: jdouble,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.seek_ms(time_ms);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeOnBackground<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.on_background();
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeOnForeground<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.on_foreground();
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativePushTouches<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    pointer_ids: JLongArray<'caller>,
    phases: JIntArray<'caller>,
    xs: JFloatArray<'caller>,
    ys: JFloatArray<'caller>,
    event_times_ns: JLongArray<'caller>,
    now_ns: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let n = pointer_ids.len(env)?;
        if n == 0 {
            return Ok(0);
        }
        let mut ids_buf = vec![0_i64; n];
        let mut phases_buf = vec![0_i32; n];
        let mut xs_buf = vec![0.0_f32; n];
        let mut ys_buf = vec![0.0_f32; n];
        let mut times_buf = vec![0_i64; n];

        pointer_ids.get_region(env, 0, &mut ids_buf)?;
        phases.get_region(env, 0, &mut phases_buf)?;
        xs.get_region(env, 0, &mut xs_buf)?;
        ys.get_region(env, 0, &mut ys_buf)?;
        event_times_ns.get_region(env, 0, &mut times_buf)?;

        let events: Vec<MobileTouchEvent> = (0..n)
            .map(|i| MobileTouchEvent {
                pointer_id: ids_buf[i] as u64,
                phase: phases_buf[i].max(0) as u32,
                x_px: xs_buf[i],
                y_px: ys_buf[i],
                event_time_ns: times_buf[i],
                now_ns,
            })
            .collect();

        Ok(with_handle(handle, |e| {
            e.push_touches(&events);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeTickAndRender<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    out_doubles: JDoubleArray<'caller>,
    out_ints: JIntArray<'caller>,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let mut tel = Default::default();
        let rc = with_handle(handle, |e| {
            tel = e.tick_and_render();
            Ok(())
        });
        if rc != 0 {
            return Ok(rc);
        }
        let doubles = [
            tel.media_ms,
            tel.transport_ms,
            tel.duration_ms,
            tel.beat,
            tel.bpm,
            tel.accuracy,
            tel.std_dev_ms,
            tel.rate,
        ];
        let ints = [
            tel.phase as i32,
            tel.score as i32,
            tel.display_score as i32,
            tel.combo as i32,
            tel.max_combo as i32,
            tel.perfect as i32,
            tel.good as i32,
            tel.bad as i32,
            tel.miss as i32,
            i32::from(tel.playing),
            i32::from(tel.can_seek),
            i32::from(tel.is_dragging),
            i32::from(tel.finished),
            i32::from(tel.exit_requested),
        ];
        out_doubles.set_region(env, 0, &doubles)?;
        out_ints.set_region(env, 0, &ints)?;
        Ok(0)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeLastError<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> JString<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JString<'caller>, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let msg = unsafe { ptr.as_ref() }
            .map(|w| w.0.last_error())
            .unwrap_or("null engine");
        JString::from_str(env, msg)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeChartMetaJson<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> JString<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JString<'caller>, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let json = unsafe { ptr.as_ref() }
            .map(|w| w.0.chart_meta_json())
            .unwrap_or_else(|| "{}".to_string());
        JString::from_str(env, json)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

fn direct_buffer_slice<'a>(
    env: &jni::Env<'a>,
    buf: &JByteBuffer<'a>,
) -> Result<&'a [u8], jni::errors::Error> {
    let ptr = env.get_direct_buffer_address(buf)?;
    let cap = env.get_direct_buffer_capacity(buf)?;
    if ptr.is_null() || cap == 0 {
        return Ok(&[]);
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, cap) })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSetVideoCacheDir<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    dir: JString<'caller>,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let text = dir.try_to_string(env)?;
        Ok(with_handle(handle, |e| {
            e.set_video_cache_dir(text);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeVideoManifestJson<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> JString<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JString<'caller>, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let json = unsafe { ptr.as_ref() }
            .map(|w| w.0.video_manifest_json())
            .unwrap_or_else(|| "{\"generation\":0,\"videos\":[]}".to_string());
        JString::from_str(env, json)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeVideoSyncStateJson<
    'caller,
>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> JString<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JString<'caller>, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let json = unsafe { ptr.as_ref() }
            .map(|w| w.0.video_sync_state_json())
            .unwrap_or_else(|| {
                "{\"generation\":0,\"playing\":false,\"rate\":1.0,\"seek_seq\":0,\"videos\":[]}"
                    .to_string()
            });
        JString::from_str(env, json)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSetVideoMetadata<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    generation: jlong,
    index: jint,
    width: jint,
    height: jint,
    duration_ms: jdouble,
    ready: jboolean,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.set_video_metadata(
                generation as u64,
                index.max(0) as u32,
                width.max(0) as u32,
                height.max(0) as u32,
                duration_ms,
                ready,
            );
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativePushVideoNv12<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    generation: jlong,
    index: jint,
    width: jint,
    height: jint,
    color_matrix: jint,
    color_range: jint,
    y_buf: JByteBuffer<'caller>,
    y_stride: jint,
    uv_buf: JByteBuffer<'caller>,
    uv_stride: jint,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let y = direct_buffer_slice(env, &y_buf)?;
        let uv = direct_buffer_slice(env, &uv_buf)?;
        Ok(with_handle(handle, |e| {
            e.push_video_nv12(
                generation as u64,
                index.max(0) as u32,
                width.max(0) as u32,
                height.max(0) as u32,
                color_matrix.max(0) as u32,
                color_range.max(0) as u32,
                y,
                y_stride.max(0) as u32,
                uv,
                uv_stride.max(0) as u32,
            );
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativePushVideoI420<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    generation: jlong,
    index: jint,
    width: jint,
    height: jint,
    color_matrix: jint,
    color_range: jint,
    y_buf: JByteBuffer<'caller>,
    y_stride: jint,
    u_buf: JByteBuffer<'caller>,
    u_stride: jint,
    v_buf: JByteBuffer<'caller>,
    v_stride: jint,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let y = direct_buffer_slice(env, &y_buf)?;
        let u = direct_buffer_slice(env, &u_buf)?;
        let v = direct_buffer_slice(env, &v_buf)?;
        Ok(with_handle(handle, |e| {
            e.push_video_i420(
                generation as u64,
                index.max(0) as u32,
                width.max(0) as u32,
                height.max(0) as u32,
                color_matrix.max(0) as u32,
                color_range.max(0) as u32,
                y,
                y_stride.max(0) as u32,
                u,
                u_stride.max(0) as u32,
                v,
                v_stride.max(0) as u32,
            );
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativePushVideoRgba<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    generation: jlong,
    index: jint,
    width: jint,
    height: jint,
    bytes_per_row: jint,
    rgba_buf: JByteBuffer<'caller>,
) -> jint {
    let outcome = unowned_env.with_env(|env| -> Result<jint, jni::errors::Error> {
        let rgba = direct_buffer_slice(env, &rgba_buf)?;
        Ok(with_handle(handle, |e| {
            e.push_video_rgba(
                generation as u64,
                index.max(0) as u32,
                width.max(0) as u32,
                height.max(0) as u32,
                bytes_per_row.max(0) as u32,
                rgba,
            );
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSetAudioLatencyMs<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    latency_ms: jfloat,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.set_audio_latency_ms(latency_ms);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeSetDisplayLatencyMs<
    'caller,
>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
    latency_ms: jfloat,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        Ok(with_handle(handle, |e| {
            e.set_display_latency_ms(latency_ms);
            Ok(())
        }))
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeRecordedEventCount<
    'caller,
>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> jint {
    let outcome = unowned_env.with_env(|_env| -> Result<jint, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let count = unsafe { ptr.as_ref() }
            .map(|w| w.0.recorded_event_count().min(i32::MAX as usize) as jint)
            .unwrap_or(0);
        Ok(count)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeExportReplayBytes<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
    handle: jlong,
) -> JByteArray<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JByteArray<'caller>, jni::errors::Error> {
        let ptr = handle as *const PlaylessMobileEngine;
        let bytes = unsafe { ptr.as_ref() }
            .and_then(|w| w.0.export_replay_bytes().ok())
            .unwrap_or_default();
        env.byte_array_from_slice(&bytes)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeBuildInfo<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
) -> JString<'caller> {
    let outcome = unowned_env.with_env(|env| -> Result<JString<'caller>, jni::errors::Error> {
        JString::from_str(env, playless_build_info::BUILD_STAMP)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_phizone_playless_PlaylessNative_nativeIsDevBuild<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    _class: JClass<'caller>,
) -> jboolean {
    let outcome = unowned_env.with_env(|_env| -> Result<jboolean, jni::errors::Error> {
        Ok(playless_build_info::IS_DEV_BUILD)
    });
    outcome.resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}
