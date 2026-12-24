#[cfg(target_os = "android")]
mod android_jni;
pub mod engine;
pub mod ffi;

pub use engine::{MobileConfig, MobileEngine, MobileTelemetry, MobileTouchEvent};
pub use ffi::{
    PlaylessConfig, PlaylessMobileEngine, PlaylessTelemetry, PlaylessTouchEvent,
    playless_mobile_attach_android_window, playless_mobile_attach_metal_layer,
    playless_mobile_build_info, playless_mobile_chart_meta_json, playless_mobile_command,
    playless_mobile_create, playless_mobile_default_config, playless_mobile_destroy,
    playless_mobile_detach_surface, playless_mobile_export_replay_bytes,
    playless_mobile_is_dev_build, playless_mobile_last_error, playless_mobile_load_pez_bytes,
    playless_mobile_load_respack_bytes, playless_mobile_load_sample_chart,
    playless_mobile_on_background, playless_mobile_on_foreground, playless_mobile_push_touches,
    playless_mobile_recorded_event_count, playless_mobile_reset_respack, playless_mobile_resize,
    playless_mobile_seek_ms, playless_mobile_set_audio_latency_ms, playless_mobile_set_config,
    playless_mobile_set_display_latency_ms, playless_mobile_set_video_cache_dir,
    playless_mobile_tick_and_render, playless_mobile_video_manifest_json,
    playless_mobile_video_push_i420, playless_mobile_video_push_nv12,
    playless_mobile_video_push_rgba, playless_mobile_video_set_metadata,
    playless_mobile_video_sync_state_json,
};

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use playless_core::HostTime;

    use super::engine::{resolve_event_host_time, resolve_event_host_time_anchored};
    use super::*;

    #[test]
    fn ffi_null_guards_do_not_crash() {
        assert_eq!(playless_mobile_command(std::ptr::null_mut(), 0), -1);
        assert_eq!(playless_mobile_detach_surface(std::ptr::null_mut()), -1);
        assert_eq!(playless_mobile_on_background(std::ptr::null_mut()), -1);
        assert_eq!(playless_mobile_on_foreground(std::ptr::null_mut()), -1);
        assert_eq!(
            playless_mobile_tick_and_render(std::ptr::null_mut(), std::ptr::null_mut()),
            -1
        );
        playless_mobile_destroy(std::ptr::null_mut());
    }

    #[test]
    fn c_abi_lifecycle_sample_chart_and_invalid_pez_error() {
        let engine = playless_mobile_create();
        assert!(!engine.is_null());

        assert_eq!(playless_mobile_load_sample_chart(engine), 0);
        assert_eq!(
            playless_mobile_resize(engine, 1280, 720, 2.0, 24.0, 0.0, 32.0, 0.0),
            0
        );

        let mut cfg = playless_mobile_default_config();
        cfg.autoplay = true;
        cfg.practice = true;
        cfg.rate = 1.25;
        assert_eq!(playless_mobile_set_config(engine, &cfg), 0);

        let mut tel = PlaylessTelemetry::default();
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(tel.phase, 0); // Ready
        assert!(tel.can_seek);

        // Seek past Phigros 1s intro lock so pause & backgrounding engage immediately.
        assert_eq!(playless_mobile_seek_ms(engine, 500.0), 0);
        // Start playback.
        assert_eq!(playless_mobile_command(engine, 1), 0);
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(tel.phase, 1); // Playing
        assert!(tel.playing);

        // Backgrounding pauses cleanly without auto-resuming on foreground.
        assert_eq!(playless_mobile_on_background(engine), 0);
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(tel.phase, 2); // Paused
        assert!(!tel.playing);
        assert_eq!(playless_mobile_on_foreground(engine), 0);
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(tel.phase, 2);

        // Invalid .pez bytes populate last_error and return non-zero.
        let bad = b"not a zip";
        assert_ne!(
            playless_mobile_load_pez_bytes(engine, bad.as_ptr(), bad.len()),
            0
        );
        let mut err_buf = [0_u8; 256];
        let err_len = playless_mobile_last_error(engine, err_buf.as_mut_ptr(), err_buf.len());
        assert!(err_len > 0);
        let err_str = unsafe { CStr::from_ptr(err_buf.as_ptr().cast()) }
            .to_str()
            .unwrap();
        assert!(!err_str.is_empty());

        // Chart metadata JSON buffer works cleanly.
        let mut meta_buf = [0_u8; 1024];
        let meta_len =
            playless_mobile_chart_meta_json(engine, meta_buf.as_mut_ptr(), meta_buf.len());
        assert!(meta_len > 2);
        let meta_str = unsafe { CStr::from_ptr(meta_buf.as_ptr().cast()) }
            .to_str()
            .unwrap();
        assert!(meta_str.contains("pack_name"));

        playless_mobile_destroy(engine);
    }

    #[test]
    fn background_interrupts_a_locked_intro_and_drops_pending_touches() {
        let mut engine = MobileEngine::new().unwrap();
        engine.command(1);
        assert!(engine.telemetry().transport_ms < 0.);
        engine.command(2);
        assert!(engine.telemetry().playing);
        // A platform may supply any u64 as an opaque touch identifier.
        engine.push_touches(&[MobileTouchEvent {
            pointer_id: u64::MAX,
            phase: 0,
            x_px: 10.,
            y_px: 20.,
            event_time_ns: 0,
            now_ns: 0,
        }]);
        assert_eq!(engine.pending_inputs_len(), 1);
        engine.on_background();
        engine.on_foreground();
        assert_eq!(engine.pending_inputs_len(), 0);
        assert_eq!(engine.tick_and_render().phase, 2);
        engine.command(3);
        assert_eq!(engine.telemetry().phase, 3);
        engine.on_background();
        assert_eq!(engine.telemetry().phase, 2);
    }

    #[test]
    fn build_info_and_config_dpi_theme_roundtrip_over_c_abi() {
        let mut buf = [0_u8; 256];
        let len = playless_mobile_build_info(buf.as_mut_ptr(), buf.len());
        assert!(len > 0);
        let stamp = unsafe { CStr::from_ptr(buf.as_ptr().cast()) }
            .to_str()
            .unwrap();
        assert!(stamp.starts_with('v'));

        let engine = playless_mobile_create();
        assert!(!engine.is_null());
        let mut cfg = playless_mobile_default_config();
        cfg.ui_theme = 1;
        cfg.dpi = 460.0;
        cfg.hitsound_mode = 1;
        cfg.hitsound_volume = 0.65;
        cfg.music_volume = 0.8;
        assert_eq!(playless_mobile_set_config(engine, &cfg), 0);
        assert_eq!(playless_mobile_set_audio_latency_ms(engine, 24.5), 0);
        assert_eq!(playless_mobile_set_display_latency_ms(engine, 16.7), 0);
        playless_mobile_destroy(engine);
    }

    #[test]
    fn sub_frame_historical_touch_timestamps_preserve_order_and_clamp() {
        let now_engine = HostTime::from_millis(1000);
        let now_ns = 5_000_000_000_i64;
        let t_earlier = resolve_event_host_time(now_engine, now_ns - 8_000_000, now_ns);
        let t_later = resolve_event_host_time(now_engine, now_ns - 2_000_000, now_ns);
        let t_clamped_past = resolve_event_host_time(now_engine, now_ns - 900_000_000, now_ns);

        assert!(t_earlier < t_later);
        assert_eq!(t_earlier.as_nanos(), 992_000_000);
        assert_eq!(t_later.as_nanos(), 998_000_000);
        assert_eq!(t_clamped_past.as_nanos(), 750_000_000);

        // Two consecutive FFI callbacks sharing the same hardware scan timestamp must not
        // invert order due to microsecond FFI latency jitter.
        let mut anchor = None;
        let scan_ts = 5_000_000_000_i64;
        // First callback (touchesEnded): FFI took 50 us.
        let t_up = resolve_event_host_time_anchored(
            HostTime::from_nanos(1_000_050_000),
            scan_ts,
            scan_ts,
            &mut anchor,
        );
        // Second callback (touchesBegan): FFI took 11 us (39 us faster).
        let t_down = resolve_event_host_time_anchored(
            HostTime::from_nanos(1_000_061_000),
            scan_ts,
            scan_ts + 50_000,
            &mut anchor,
        );
        assert_eq!(t_up, t_down);

        // A large jump (>5 ms, e.g. after device sleep) re-anchors cleanly.
        let t_after_sleep = resolve_event_host_time_anchored(
            HostTime::from_nanos(2_000_000_000),
            scan_ts + 10_000_000,
            scan_ts + 10_000_000,
            &mut anchor,
        );
        assert_eq!(t_after_sleep.as_nanos(), 2_000_000_000);
    }

    #[test]
    fn coalesced_gameplay_touches_sorted_chronologically() {
        let mut engine = MobileEngine::new().expect("create mobile engine");
        let cfg = MobileConfig {
            autoplay: false,
            ..Default::default()
        };
        engine.set_config(cfg).unwrap();
        engine.command(1); // Play

        let now_ns = 2_000_000_000_i64;
        // Push out-of-order relative timestamps across two touches to verify sub-frame sorting.
        engine.push_touches(&[
            MobileTouchEvent {
                pointer_id: 1,
                phase: 0,
                x_px: 400.0,
                y_px: 300.0,
                event_time_ns: now_ns - 2_000_000,
                now_ns,
            },
            MobileTouchEvent {
                pointer_id: 0,
                phase: 0,
                x_px: 200.0,
                y_px: 300.0,
                event_time_ns: now_ns - 8_000_000,
                now_ns,
            },
        ]);
        assert_eq!(engine.pending_inputs_len(), 2);
        let tel = engine.tick_and_render();
        assert!(tel.playing);
        assert_eq!(engine.pending_inputs_len(), 0);
    }

    #[test]
    fn mobile_c_abi_records_exports_and_clears_replay_on_retry_and_reload() {
        let engine = playless_mobile_create();
        assert!(!engine.is_null());
        assert_eq!(playless_mobile_load_sample_chart(engine), 0);
        assert_eq!(
            playless_mobile_resize(engine, 2556, 1179, 3.0, 0.0, 0.0, 0.0, 0.0),
            0
        );

        let mut cfg = playless_mobile_default_config();
        cfg.autoplay = false;
        cfg.dpi = 460.0;
        cfg.challenge_mode = true;
        cfg.flip_mask = 1;
        cfg.aspect_mode = 1;
        assert_eq!(playless_mobile_set_config(engine, &cfg), 0);
        assert_eq!(playless_mobile_recorded_event_count(engine), 0);
        assert_eq!(
            playless_mobile_export_replay_bytes(engine, std::ptr::null_mut(), 0),
            0
        );

        // Start playback and push sub-frame touches.
        assert_eq!(playless_mobile_command(engine, 1), 0);
        let mut tel = PlaylessTelemetry::default();
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        let now_ns = 5_000_000_000_i64;
        let touches = [
            PlaylessTouchEvent {
                pointer_id: 11,
                phase: 0,
                x_px: 1200.0,
                y_px: 590.0,
                event_time_ns: now_ns - 8_000_000,
                now_ns,
            },
            PlaylessTouchEvent {
                pointer_id: 11,
                phase: 1,
                x_px: 1280.0,
                y_px: 590.0,
                event_time_ns: now_ns - 2_000_000,
                now_ns,
            },
            PlaylessTouchEvent {
                pointer_id: 11,
                phase: 2,
                x_px: 1280.0,
                y_px: 590.0,
                event_time_ns: now_ns,
                now_ns,
            },
        ];
        assert_eq!(
            playless_mobile_push_touches(engine, touches.as_ptr(), touches.len()),
            0
        );
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(playless_mobile_recorded_event_count(engine), 3);

        let needed = playless_mobile_export_replay_bytes(engine, std::ptr::null_mut(), 0);
        assert!(needed > 32);
        let mut buf = vec![0_u8; needed];
        let written = playless_mobile_export_replay_bytes(engine, buf.as_mut_ptr(), buf.len());
        assert_eq!(written, needed);

        let decoded = playless_gameplay::ReplayFile::decode_bytes(&buf).expect("valid PZRP");
        assert_eq!(decoded.header.dpi, Some(460.0));
        assert_eq!(decoded.header.viewport_px, Some([2556, 1179]));
        assert!(decoded.header.challenge_mode);
        assert_eq!(decoded.header.flip_mask, 1);
        assert_eq!(decoded.header.aspect_mode, 1);
        assert_eq!(decoded.events.len(), 3);
        // Exact sub-frame hardware inter-sample timing (6ms between Down and Move, 2ms to Up).
        assert_eq!(
            decoded.events[1].host_time.as_nanos() - decoded.events[0].host_time.as_nanos(),
            6_000_000
        );
        assert_eq!(
            decoded.events[2].host_time.as_nanos() - decoded.events[1].host_time.as_nanos(),
            2_000_000
        );
        assert_eq!(
            decoded.events[1].music_time.as_nanos() - decoded.events[0].music_time.as_nanos(),
            6_000_000
        );

        // Retry clears recorded replay.
        assert_eq!(playless_mobile_command(engine, 4), 0);
        assert_eq!(playless_mobile_recorded_event_count(engine), 0);

        // Recording again then reloading chart clears recorded replay.
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(playless_mobile_push_touches(engine, touches.as_ptr(), 1), 0);
        assert_eq!(playless_mobile_tick_and_render(engine, &mut tel), 0);
        assert_eq!(playless_mobile_recorded_event_count(engine), 1);
        assert_eq!(playless_mobile_load_sample_chart(engine), 0);
        assert_eq!(playless_mobile_recorded_event_count(engine), 0);

        playless_mobile_destroy(engine);
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let nb = name.as_bytes();
            let offset = out.len() as u32;
            let len = data.len() as u32;
            // Local file header (method 0, crc32 ignored? No, `zip` crate validates crc32!).
            let crc = crc32_ieee(data);
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&len.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&offset.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_offset = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
            }
        }
        !crc
    }

    #[test]
    fn video_bridge_manifest_dedup_sync_and_stale_generation_guard() {
        let temp_root =
            std::env::temp_dir().join(format!("playless_mob_vid_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&temp_root).unwrap();

        let chart = playless_mode_phigros::rpe_compat::sample_rpe_chart_json();
        let extra = r#"{
            "videos": [
                { "path": "pv.mp4", "time": [0, 0, 1], "scale": "cropCenter", "zIndex": 1.0 },
                { "path": "PV.MP4", "time": [8, 0, 1], "scale": "inside", "zIndex": 2.0 }
            ]
        }"#;
        let zip_bytes = build_stored_zip(&[
            ("chart.json", chart.as_bytes()),
            ("extra.json", extra.as_bytes()),
            ("pv.mp4", b"fake-mp4-bytes"),
        ]);

        let engine = playless_mobile_create();
        assert!(!engine.is_null());
        let c_dir = std::ffi::CString::new(temp_root.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(playless_mobile_set_video_cache_dir(engine, c_dir.as_ptr()), 0);
        assert_eq!(
            playless_mobile_load_pez_bytes(engine, zip_bytes.as_ptr(), zip_bytes.len()),
            0
        );

        let mut buf = [0_u8; 4096];
        let m_len = playless_mobile_video_manifest_json(engine, buf.as_mut_ptr(), buf.len());
        let manifest: serde_json::Value =
            serde_json::from_slice(&buf[..m_len]).expect("valid manifest json");
        let generation = manifest["generation"].as_u64().unwrap();
        let videos = manifest["videos"].as_array().unwrap();
        assert_eq!(videos.len(), 1, "duplicate case-insensitive path shares one slot");
        let local_path = std::path::PathBuf::from(videos[0]["local_path"].as_str().unwrap());
        assert!(local_path.starts_with(&temp_root));
        assert!(local_path.exists());
        assert_eq!(
            videos[0]["texture_id"].as_u64().unwrap() as u32,
            playless_mode_phigros::PhigrosTextureSlots::VIDEO_BASE
        );

        // Stale generation metadata must be ignored.
        assert_eq!(
            playless_mobile_video_set_metadata(engine, generation.wrapping_add(99), 0, 640, 360, 2000.0, true),
            0
        );
        // Seek into [0, 2000) window (past negative intro lead-in / audio latency offset).
        assert_eq!(playless_mobile_seek_ms(engine, 500.0), 0);
        let s_len = playless_mobile_video_sync_state_json(engine, buf.as_mut_ptr(), buf.len());
        let sync0: serde_json::Value = serde_json::from_slice(&buf[..s_len]).unwrap();
        let seq0 = sync0["seek_seq"].as_u64().unwrap();
        assert!(
            sync0["videos"][0]["active"].as_bool().unwrap(),
            "expected active at 500ms, got {sync0}"
        );

        // Matching generation sets duration (2s), so seeking past 2s enters upcoming/inactive gap.
        assert_eq!(
            playless_mobile_video_set_metadata(engine, generation, 0, 640, 360, 2000.0, true),
            0
        );
        assert_eq!(playless_mobile_seek_ms(engine, 2500.0), 0);
        let s_len = playless_mobile_video_sync_state_json(engine, buf.as_mut_ptr(), buf.len());
        let sync1: serde_json::Value = serde_json::from_slice(&buf[..s_len]).unwrap();
        assert!(sync1["seek_seq"].as_u64().unwrap() > seq0);
        assert!(!sync1["videos"][0]["active"].as_bool().unwrap());

        // Reloading sample chart drops temp file and clears manifest.
        assert_eq!(playless_mobile_load_sample_chart(engine), 0);
        assert!(!local_path.exists(), "TempVideoFile should clean up on chart unload");
        let m_len = playless_mobile_video_manifest_json(engine, buf.as_mut_ptr(), buf.len());
        let manifest2: serde_json::Value = serde_json::from_slice(&buf[..m_len]).unwrap();
        assert_eq!(manifest2["videos"].as_array().unwrap().len(), 0);

        playless_mobile_destroy(engine);
        let _ = std::fs::remove_dir_all(&temp_root);
    }
}
