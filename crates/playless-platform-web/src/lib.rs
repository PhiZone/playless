#[cfg(target_arch = "wasm32")]
mod web_impl {
    use std::collections::{BTreeMap, HashMap};

    use playless_assets::TextureData;
    use playless_audio::decode_bytes;
    use playless_core::{
        CalibrationConfig, Continuity, HostTime, MediaClock, MusicTime, RealDuration,
    };
    use playless_draw::{FontId, ShaderId, TextureId as DrawTextureId};
    use playless_gameplay::{ReplayFile, compute_chart_hash};
    use playless_input::{
        InputDeviceId, KeyCode, PointerId, PointerPhase, RawInputEvent, RawInputKind,
    };
    use playless_mode_api::{AspectPolicy, AudioTrigger, GameMode, ViewportMetrics};
    use playless_mode_phigros::rpe_compat::{
        BackgroundStyle, BundleLoadOptions, PhigrosConfig, PhigrosMode, RpeBundle,
        VideoRuntimeMeta, apply_background_texture, apply_bundle_assets, hitsound_clip_specs,
    };
    use playless_mode_phigros::{
        CUSTOM_HITSOUND_BASE, ChartFlip, PhigrosAssetSink, PhigrosResourcePack,
        PhigrosTextureSlots, apply_resource_pack,
    };
    use playless_render::wgpu;
    use playless_render::{
        AdapterReport, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, TextureId,
        webgpu_safe_limits,
    };
    use playless_runtime::{HitsoundMode, Session, SessionAction, SessionPhase};
    use playless_ui::{Overlay, OverlayHit, UiThemeId};
    use serde::Serialize;
    use wasm_bindgen::prelude::*;
    use web_sys::{AudioContext, HtmlCanvasElement};

    #[derive(Serialize)]
    struct TelemetryDto<'a> {
        phase: &'static str,
        media_ms: f64,
        transport_ms: f64,
        rate: f64,
        time_ms: f64,
        duration_ms: f64,
        beat: f64,
        bpm: f64,
        score: u32,
        display_score: u32,
        accuracy: f64,
        std_dev_ms: f64,
        combo: u32,
        max_combo: u32,
        rank: &'a str,
        perfect: u32,
        good: u32,
        bad: u32,
        miss: u32,
        playing: bool,
        autoplay: bool,
        practice: bool,
        challenge_mode: bool,
        replay_active: bool,
        recorded_events: u32,
        finished: bool,
        pack_name: &'a str,
        title: &'a str,
        composer: &'a str,
        charter: &'a str,
        level: &'a str,
        diagnostics: &'a [String],
    }

    struct WebVideoSlot {
        texture_id: u32,
        path: String,
        meta: VideoRuntimeMeta,
        track_indices: Vec<usize>,
    }

    #[wasm_bindgen]
    pub struct PlaylessWebViewer {
        surface: wgpu::Surface<'static>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: wgpu::SurfaceConfiguration,
        renderer: FrameRenderer,
        report_json: String,
        session: Session<PhigrosMode, MediaClock>,
        pending_inputs: Vec<RawInputEvent>,
        pending_external_time_ms: Option<f64>,
        raw_bg: Option<TextureData>,
        bg_blur: f32,
        bg_luminance: f32,
        pack_name: String,
        pack_named_fonts: HashMap<String, FontId>,
        bundle_audio: Option<(String, Vec<u8>)>,
        chart_json: String,
        extra_json: Option<String>,
        audio_context: Option<AudioContext>,
        hitsound_buffers: HashMap<u32, web_sys::AudioBuffer>,
        pack: PhigrosResourcePack,
        overlay: Overlay,
        present_host_time: HostTime,
        ending_music_id: Option<u32>,
        ending_loop_sec: f64,
        ending_source: Option<web_sys::AudioBufferSourceNode>,
        ending_gain_node: Option<web_sys::GainNode>,
        ending_finished: bool,
        scale_factor: f32,
        dpi_override: Option<f32>,
        safe_area: [f32; 4],
        voices: Vec<(f64, web_sys::AudioBufferSourceNode)>,
        scheduled_hitsounds: Vec<(f64, web_sys::AudioBufferSourceNode)>,
        hitsound_schedule_audio_cursor: Option<MusicTime>,
        hitsound_schedule_valid: bool,
        hitsound_mode: HitsoundMode,
        hitsound_volume: f32,
        music_volume: f32,
        audio_active: bool,
        _media_source: Option<web_sys::MediaElementAudioSourceNode>,
        bundle_hitsounds: BTreeMap<String, Vec<u8>>,
        video_generation: u64,
        video_seek_seq: u64,
        video_slots: Vec<WebVideoSlot>,
    }

    struct WebAssetSink<'a> {
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        renderer: &'a mut FrameRenderer,
    }

    impl PhigrosAssetSink for WebAssetSink<'_> {
        fn register_texture(&mut self, id: DrawTextureId, tex: &TextureData) {
            self.renderer
                .register_texture(self.device, self.queue, TextureId(id.0), tex);
        }

        fn register_font(&mut self, id: FontId, files: Vec<Vec<u8>>) -> Result<(), String> {
            self.renderer.register_truetype_font(
                self.device,
                self.queue,
                playless_render::FontId(id.0),
                files,
            )
        }

        fn register_shader(&mut self, id: ShaderId, wgsl: &str) -> Result<(), String> {
            self.renderer.register_post_fx_shader(
                self.device,
                playless_render::ShaderId(id.0),
                wgsl,
            )
        }
    }

    #[wasm_bindgen]
    impl PlaylessWebViewer {
        pub async fn create(canvas: HtmlCanvasElement) -> Result<PlaylessWebViewer, JsValue> {
            console_error_panic_hook::set_once();
            let (surface, device, queue, config, report_json) = init_webgpu(canvas).await?;
            let mut renderer = FrameRenderer::new(&device, &queue, config.format);
            let pack = PhigrosResourcePack::default_pack()
                .map_err(|e| JsValue::from_str(&format!("default pack failed: {e}")))?;
            let pack_name = pack.meta.name.clone();

            let report = {
                let mut sink = WebAssetSink {
                    device: &device,
                    queue: &queue,
                    renderer: &mut renderer,
                };
                apply_resource_pack(&pack, &mut sink).map_err(|e| JsValue::from_str(&e))?
            };
            for warning in &report.warnings {
                eprintln!("Warning: {warning}");
            }
            let pack_named_fonts = report.named_fonts;
            let mode = PhigrosMode::new_sample(PhigrosConfig {
                autoplay: true,
                aspect_policy: AspectPolicy::Fill,
                named_fonts: pack_named_fonts.clone(),
                skin: pack.skin_metrics(),
                ..Default::default()
            });
            let audio_context = match AudioContext::new() {
                Ok(ctx) => Some(ctx),
                Err(error) => {
                    eprintln!("Warning: WebAudio unavailable; hitsounds disabled: {error:?}");
                    None
                }
            };
            let audio_latency_sec = audio_context
                .as_ref()
                .map(Self::audio_output_latency_sec)
                .unwrap_or(0.0);
            let calibration = CalibrationConfig {
                audio_latency: RealDuration::from_secs_f64(audio_latency_sec),
                chart_offset: RealDuration::from_secs_f64(-mode.chart.meta.offset_ms / 1000.0),
                ..Default::default()
            };
            let mut session = Session::new(mode, MediaClock::new(MusicTime::ZERO), calibration);
            session.set_rate(1.0);
            let mut overlay = Overlay::default();
            overlay.set_build_stamp(playless_build_info::overlay_stamp().map(str::to_owned));

            let mut viewer = Self {
                surface,
                device,
                queue,
                config,
                renderer,
                report_json,
                session,
                pending_inputs: Vec::new(),
                pending_external_time_ms: None,
                raw_bg: None,
                bg_blur: 1.0,
                bg_luminance: 0.3,
                pack_name,
                pack_named_fonts,
                bundle_audio: None,
                chart_json: String::new(),
                extra_json: None,
                audio_context,
                hitsound_buffers: HashMap::new(),
                pack,
                overlay,
                present_host_time: HostTime::ZERO,
                ending_music_id: None,
                ending_loop_sec: 0.,
                ending_source: None,
                ending_gain_node: None,
                ending_finished: false,
                scale_factor: 1.,
                dpi_override: None,
                safe_area: [0.; 4],
                voices: Vec::new(),
                scheduled_hitsounds: Vec::new(),
                hitsound_schedule_audio_cursor: None,
                hitsound_schedule_valid: false,
                hitsound_mode: HitsoundMode::On,
                hitsound_volume: 1.0,
                music_volume: 1.0,
                audio_active: false,
                _media_source: None,
                bundle_hitsounds: BTreeMap::new(),
                video_generation: 0,
                video_seek_seq: 0,
                video_slots: Vec::new(),
            };
            viewer.rebuild_hitsound_bank();
            viewer.sync_resume_countdown();
            Ok(viewer)
        }

        pub fn adapter_report_json(&self) -> String {
            self.report_json.clone()
        }

        /// Routes the host `<audio>` element through the same AudioContext/output
        /// pipeline as hitsounds so BGM and hitsounds share clock and output latency.
        pub fn attach_media_element(
            &mut self,
            element: &web_sys::HtmlMediaElement,
        ) -> Result<(), JsValue> {
            let Some(context) = self.audio_context.as_ref() else {
                return Ok(());
            };
            if self._media_source.is_some() {
                return Ok(());
            }
            let source = context.create_media_element_source(element)?;
            source.connect_with_audio_node(&context.destination())?;
            self._media_source = Some(source);
            Ok(())
        }

        pub fn set_audio_active(&mut self, active: bool) {
            if self.audio_active == active {
                return;
            }
            self.audio_active = active;
            if !active {
                self.reset_hitsound_schedule();
            }
        }

        fn apply_pack(&mut self, pack: PhigrosResourcePack) -> Result<(), JsValue> {
            let report = {
                let mut sink = WebAssetSink {
                    device: &self.device,
                    queue: &self.queue,
                    renderer: &mut self.renderer,
                };
                apply_resource_pack(&pack, &mut sink).map_err(|e| JsValue::from_str(&e))?
            };
            for warning in &report.warnings {
                eprintln!("Warning: {warning}");
            }
            let mode = self.session.mode_mut();
            mode.config.named_fonts = report.named_fonts.clone();
            mode.config.skin = pack.skin_metrics();
            self.pack_named_fonts = report.named_fonts;
            self.pack_name = pack.meta.name.clone();
            self.pack = pack;
            self.rebuild_hitsound_bank();
            Ok(())
        }

        pub fn load_respack_zip(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
            let pack =
                PhigrosResourcePack::from_zip_bytes(bytes).map_err(|e| JsValue::from_str(&e.0))?;
            self.apply_pack(pack)?;
            self.render_current()?;
            Ok(self.pack_name.clone())
        }

        pub fn reset_respack_default(&mut self) -> Result<String, JsValue> {
            let pack = PhigrosResourcePack::default_pack()
                .map_err(|e| JsValue::from_str(&format!("default pack failed: {e}")))?;
            self.apply_pack(pack)?;
            self.render_current()?;
            Ok(self.pack_name.clone())
        }

        fn rebuild_video_slots(&mut self) {
            for old in &self.video_slots {
                self.renderer.remove_video_texture(TextureId(old.texture_id));
            }
            self.video_slots.clear();
            self.video_generation = self.video_generation.wrapping_add(1);
            self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
            let mode = self.session.mode_mut();
            mode.config.video_states.clear();
            mode.config
                .video_states
                .resize(mode.chart.videos.len(), VideoRuntimeMeta::default());

            let mut by_path: HashMap<String, usize> = HashMap::new();
            let videos = mode.chart.videos.clone();
            for (ti, v) in videos.iter().enumerate() {
                let key = v.path.to_ascii_lowercase();
                let idx = if let Some(&existing) = by_path.get(&key) {
                    existing
                } else {
                    let next = self.video_slots.len();
                    let tid = PhigrosTextureSlots::VIDEO_BASE + next as u32;
                    self.video_slots.push(WebVideoSlot {
                        texture_id: tid,
                        path: v.path.clone(),
                        meta: VideoRuntimeMeta {
                            texture_id: DrawTextureId(tid),
                            source_size: [0, 0],
                            duration_sec: None,
                            ready: false,
                        },
                        track_indices: Vec::new(),
                    });
                    by_path.insert(key, next);
                    next
                };
                self.video_slots[idx].track_indices.push(ti);
                mode.config.video_states[ti] = self.video_slots[idx].meta;
            }
        }

        pub fn video_manifest_json(&self) -> String {
            let mode = self.session.mode();
            let videos: Vec<serde_json::Value> = self
                .video_slots
                .iter()
                .enumerate()
                .map(|(i, slot)| {
                    let first_start = slot
                        .track_indices
                        .first()
                        .and_then(|&ti| mode.chart.videos.get(ti))
                        .map(|v| v.start_sec)
                        .unwrap_or(0.0);
                    serde_json::json!({
                        "index": i,
                        "texture_id": slot.texture_id,
                        "path": slot.path,
                        "start_sec": first_start,
                    })
                })
                .collect();
            serde_json::json!({
                "generation": self.video_generation,
                "videos": videos,
            })
            .to_string()
        }

        pub fn video_sync_state_json(&self) -> String {
            let chart_sec = self.session.render_time().as_secs_f64();
            let mode = self.session.mode();
            let videos: Vec<serde_json::Value> = self
                .video_slots
                .iter()
                .enumerate()
                .map(|(i, slot)| {
                    let mut active = false;
                    let mut target_ms = 0.0_f64;
                    let mut found_upcoming = false;
                    for &ti in &slot.track_indices {
                        let Some(v) = mode.chart.videos.get(ti) else {
                            continue;
                        };
                        let in_window = chart_sec >= 0.0
                            && chart_sec >= v.start_sec
                            && slot
                                .meta
                                .duration_sec
                                .is_none_or(|d| chart_sec < v.start_sec + d);
                        if in_window {
                            active = true;
                            target_ms = (chart_sec - v.start_sec) * 1000.0;
                            break;
                        }
                        if chart_sec < v.start_sec {
                            found_upcoming = true;
                        }
                    }
                    if !active && !found_upcoming && chart_sec >= 0.0 {
                        target_ms = slot.meta.duration_sec.unwrap_or(0.0) * 1000.0;
                    }
                    serde_json::json!({
                        "index": i,
                        "target_ms": target_ms.max(0.0),
                        "active": active,
                    })
                })
                .collect();
            serde_json::json!({
                "generation": self.video_generation,
                "playing": self.session.is_playing(),
                "rate": self.session.rate(),
                "seek_seq": self.video_seek_seq,
                "videos": videos,
            })
            .to_string()
        }

        pub fn set_video_metadata(
            &mut self,
            generation: u64,
            index: u32,
            width: u32,
            height: u32,
            duration_ms: f64,
            ready: bool,
        ) {
            if generation != self.video_generation {
                return;
            }
            let Some(slot) = self.video_slots.get_mut(index as usize) else {
                return;
            };
            let dur_sec =
                (duration_ms.is_finite() && duration_ms > 0.0).then_some(duration_ms / 1000.0);
            slot.meta.source_size = [width, height];
            slot.meta.duration_sec = dur_sec;
            slot.meta.ready = ready && width > 0 && height > 0;
            let meta = slot.meta;
            let indices = slot.track_indices.clone();
            let states = &mut self.session.mode_mut().config.video_states;
            for ti in indices {
                if let Some(dst) = states.get_mut(ti) {
                    *dst = meta;
                }
            }
        }

        /// Copies the current decoded frame of a browser `<video>` directly into the
        /// persistent WebGPU RGBA texture without moving video bytes into WASM memory.
        pub fn upload_video_element(
            &mut self,
            generation: u64,
            index: u32,
            video: &web_sys::HtmlVideoElement,
        ) -> bool {
            if generation != self.video_generation || video.ready_state() < 2 {
                return false;
            }
            let w = video.video_width();
            let h = video.video_height();
            if w == 0 || h == 0 {
                return false;
            }
            let Some(tid) = self.video_slots.get(index as usize).map(|s| s.texture_id) else {
                return false;
            };
            let tex_id = TextureId(tid);
            self.renderer
                .ensure_video_rgba_texture(&self.device, tex_id, w, h);
            let Some(texture) = self.renderer.video_rgba_texture(tex_id) else {
                return false;
            };
            self.queue.copy_external_image_to_texture(
                &wgpu::CopyExternalImageSourceInfo {
                    source: wgpu::ExternalImageSource::HTMLVideoElement(video.clone()),
                    origin: wgpu::Origin2d::ZERO,
                    flip_y: false,
                },
                wgpu::CopyExternalImageDestInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                    color_space: wgpu::PredefinedColorSpace::Srgb,
                    premultiplied_alpha: false,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            let slot = &mut self.video_slots[index as usize];
            if !slot.meta.ready || slot.meta.source_size != [w, h] {
                slot.meta.source_size = [w, h];
                slot.meta.ready = true;
                let meta = slot.meta;
                let indices = slot.track_indices.clone();
                let states = &mut self.session.mode_mut().config.video_states;
                for ti in indices {
                    if let Some(dst) = states.get_mut(ti) {
                        *dst = meta;
                    }
                }
            }
            true
        }

        fn reset_chart_mode(&mut self, new_mode: PhigrosMode) {
            self.stop_voices();
            let mut cal = self.session.calibration();
            cal.chart_offset = RealDuration::from_secs_f64(-new_mode.chart.meta.offset_ms / 1000.0);
            self.session.set_calibration(cal);
            let rate = self.session.rate();
            self.session.replace_mode(new_mode);
            self.session.set_rate(rate);
            self.raw_bg = None;
            self.bundle_audio = None;
            self.pending_inputs.clear();
            self.pending_external_time_ms = None;
            self.rebuild_video_slots();
        }

        pub fn load_rpe_chart(
            &mut self,
            chart_json: &str,
            extra_json: Option<String>,
        ) -> Result<String, JsValue> {
            let mut cfg = self.session.mode().config.clone();
            cfg.reset_loaded_assets(self.pack_named_fonts.clone());
            let new_mode = PhigrosMode::from_rpe_json(chart_json, extra_json.as_deref(), cfg)
                .map_err(|e| JsValue::from_str(&e.0))?;
            self.reset_chart_mode(new_mode);
            self.bundle_hitsounds.clear();
            self.chart_json = chart_json.to_string();
            self.extra_json = extra_json;
            self.rebuild_hitsound_bank();
            self.render_at(0.0)?;
            Ok(self.telemetry_json())
        }

        pub fn load_pez_zip(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
            let bundle = RpeBundle::from_zip_bytes(
                bytes,
                &BundleLoadOptions {
                    chart_entry: None,
                    include_audio: true,
                },
            )
            .map_err(|e| JsValue::from_str(&e.0))?;
            let mut cfg = self.session.mode().config.clone();
            cfg.reset_loaded_assets(self.pack_named_fonts.clone());
            let new_mode =
                PhigrosMode::from_rpe_json(&bundle.chart_json, bundle.extra_json.as_deref(), cfg)
                    .map_err(|e| JsValue::from_str(&e.0))?;
            self.reset_chart_mode(new_mode);
            self.bundle_hitsounds = bundle.custom_hitsounds.clone();
            self.chart_json = bundle.chart_json.clone();
            self.extra_json = bundle.extra_json.clone();
            self.raw_bg = bundle
                .illustration
                .as_ref()
                .and_then(|(_, bytes)| TextureData::from_image_bytes(bytes).ok());
            self.bundle_audio = bundle.audio.clone();
            if let Some((name, bytes)) = &bundle.audio
                && let Some(ext) = std::path::Path::new(name)
                    .extension()
                    .and_then(|e| e.to_str())
                && let Ok(pcm) = decode_bytes(bytes.clone(), Some(ext), None)
            {
                self.overlay.set_song(&pcm.samples, pcm.channels as usize);
            }
            let style = BackgroundStyle {
                blur: self.bg_blur,
                luminance: self.bg_luminance,
            };
            let report = {
                let mut sink = WebAssetSink {
                    device: &self.device,
                    queue: &self.queue,
                    renderer: &mut self.renderer,
                };
                apply_bundle_assets(&bundle, self.session.mode_mut(), &mut sink, style)
            };
            for warning in report.warnings {
                eprintln!("Warning: {warning}");
            }
            self.rebuild_hitsound_bank();
            self.render_at(0.0)?;
            Ok(self.telemetry_json())
        }

        pub fn chart_json_text(&self) -> String {
            self.chart_json.clone()
        }

        pub fn extra_json_text(&self) -> Option<String> {
            self.extra_json.clone()
        }

        pub fn bundle_audio_name(&self) -> Option<String> {
            self.bundle_audio.as_ref().map(|(name, _)| name.clone())
        }

        pub fn take_bundle_audio_bytes(&mut self) -> Option<Vec<u8>> {
            self.bundle_audio.take().map(|(_, bytes)| bytes)
        }

        pub fn set_song_audio(&mut self, bytes: &[u8], extension: &str) -> Result<(), JsValue> {
            let pcm = decode_bytes(bytes.to_vec(), Some(extension), None)
                .map_err(|e| JsValue::from_str(&format!("cannot sample audio waveform: {e}")))?;
            self.overlay.set_song(&pcm.samples, pcm.channels as usize);
            Ok(())
        }

        pub fn set_finished(&mut self, finished: bool) {
            if self.ending_finished == finished {
                return;
            }
            self.ending_finished = finished;
            if !finished {
                self.stop_voices();
            }
        }

        pub fn set_background_style(&mut self, blur: f32, luminance: f32) -> Result<(), JsValue> {
            self.bg_blur = blur.clamp(0.0, 2.0);
            self.bg_luminance = luminance.clamp(0.0, 1.0);
            if self.raw_bg.is_some() {
                self.upload_processed_bg();
                self.render_current()?;
            }
            Ok(())
        }

        pub fn set_chart_flip(&mut self, mask: u8) {
            self.session.mode_mut().config.chart_flip = ChartFlip::from_mask(mask);
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_meta_overrides(&mut self, title: Option<String>, level: Option<String>) {
            let meta = &mut self.session.mode_mut().chart.meta;
            if meta.name.trim().is_empty()
                && let Some(t) = title
                && !t.trim().is_empty()
            {
                meta.name = t;
            }
            if meta.level.trim().is_empty()
                && let Some(l) = level
                && !l.trim().is_empty()
            {
                meta.level = l;
            }
            let _ = self.render_current();
        }

        pub fn set_note_scale(&mut self, scale: f32) {
            self.session.mode_mut().config.note_scale = scale.clamp(0.25, 2.5);
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_line_thickness(&mut self, thickness: f32) {
            self.session.mode_mut().config.line_thickness = thickness.clamp(0.1, 4.0);
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_fc_ap_indicator(&mut self, enabled: bool) {
            self.session.mode_mut().config.fc_ap_indicator = enabled;
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_simultaneous_note_hint(&mut self, enabled: bool) {
            self.session.mode_mut().config.simultaneous_note_hint = enabled;
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_hide_score_subline(&mut self, hide: bool) {
            self.session.mode_mut().config.hide_score_subline = hide;
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_dpi(&mut self, dpi: f32) {
            let clamped = dpi.clamp(72.0, 640.0);
            self.dpi_override = Some(clamped);
            let mode = self.session.mode_mut();
            mode.config.dpi = clamped;
            mode.judge.dpi = clamped;
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_ui_theme(&mut self, theme: &str) -> Result<(), JsValue> {
            let parsed: UiThemeId = theme.parse().map_err(|e: String| JsValue::from_str(&e))?;
            self.overlay.set_theme(parsed);
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        pub fn set_input_offset_ms(&mut self, ms: f32) {
            let clamped = ms.clamp(-500.0, 500.0);
            let mut cal = self.session.calibration();
            cal.input_offset = RealDuration::from_secs_f64(clamped as f64 / 1000.0);
            self.session.set_calibration(cal);
        }

        pub fn set_visual_offset_ms(&mut self, ms: f32) {
            let clamped = ms.clamp(-500.0, 500.0);
            let mut cal = self.session.calibration();
            cal.visual_offset = RealDuration::from_secs_f64(clamped as f64 / 1000.0);
            self.session.set_calibration(cal);
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_hitsound_mode(&mut self, mode: &str) -> Result<(), JsValue> {
            let parsed: HitsoundMode = mode.parse().map_err(|e: String| JsValue::from_str(&e))?;
            self.hitsound_mode = parsed;
            self.session.set_hitsound_mode(parsed);
            if !parsed.allows_autoplay() {
                self.reset_hitsound_schedule();
            }
            Ok(())
        }

        pub fn set_hitsound_volume(&mut self, volume: f32) {
            if !volume.is_finite() {
                return;
            }
            let clamped = volume.clamp(0.0, 2.0);
            self.hitsound_volume = clamped;
            self.session.set_hitsound_volume(clamped);
        }

        pub fn set_music_volume(&mut self, volume: f32) {
            if !volume.is_finite() {
                return;
            }
            let clamped = volume.clamp(0.0, 2.0);
            self.music_volume = clamped;
            self.session.set_music_volume(clamped);
            if let Some(gain_node) = &self.ending_gain_node {
                gain_node.gain().set_value((0.8 * clamped).clamp(0.0, 2.0));
            }
        }

        pub fn build_info(&self) -> String {
            playless_build_info::BUILD_STAMP.to_string()
        }

        pub fn is_dev_build(&self) -> bool {
            playless_build_info::IS_DEV_BUILD
        }

        pub fn load_replay_bytes(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
            let replay = ReplayFile::decode_bytes(bytes)
                .map_err(|e| JsValue::from_str(&format!("invalid replay file: {e}")))?;
            let chart = if self.chart_json.is_empty() {
                playless_mode_phigros::rpe_compat::sample_rpe_chart_json()
            } else {
                &self.chart_json
            };
            replay
                .validate_for(self.session.mode(), compute_chart_hash(chart.as_bytes()))
                .map_err(|e| JsValue::from_str(&e.0))?;
            self.command("exit", 0.);
            self.session.mode_mut().set_autoplay(false);
            self.sync_resume_countdown();
            {
                let mode = self.session.mode_mut();
                if self.dpi_override.is_none()
                    && let Some(replay_dpi) = replay.header.dpi
                {
                    let clamped = replay_dpi.clamp(72.0, 640.0);
                    mode.config.dpi = clamped;
                    mode.judge.dpi = clamped;
                }
                mode.set_challenge_mode(replay.header.challenge_mode);
                mode.config.chart_flip = ChartFlip::from_mask(replay.header.flip_mask);
                mode.set_aspect_policy(aspect_policy_from_code(replay.header.aspect_mode));
            }
            self.session
                .load_replay(replay)
                .map_err(|e| JsValue::from_str(&e.0))?;
            self.pending_inputs.clear();
            let vp = self.viewport();
            self.session.seek_with_viewport(MusicTime::ZERO, vp);
            self.render_current()?;
            Ok(self.telemetry_json())
        }

        pub fn clear_replay(&mut self) {
            self.session.clear_replay();
        }

        pub fn recorded_event_count(&self) -> u32 {
            self.session.recorded_event_count().min(u32::MAX as usize) as u32
        }

        pub fn export_replay_bytes(&self) -> Result<Vec<u8>, JsValue> {
            if self.session.recorded_event_count() == 0 {
                return Err(JsValue::from_str("no recorded inputs in current attempt"));
            }
            let chart_bytes = if self.chart_json.is_empty() {
                playless_mode_phigros::rpe_compat::sample_rpe_chart_json().as_bytes()
            } else {
                self.chart_json.as_bytes()
            };
            let chart_hash = compute_chart_hash(chart_bytes);
            let mode = self.session.mode();
            let aspect_code = aspect_code_from_policy(mode.config.aspect_policy);
            let replay = self.session.build_replay(
                chart_hash,
                Some(mode.judge.dpi),
                mode.config.challenge_mode,
                mode.config.chart_flip.to_mask(),
                aspect_code,
            );
            replay.encode_bytes().map_err(|e| JsValue::from_str(&e.0))
        }

        fn viewport(&self) -> ViewportMetrics {
            let mut vp = ViewportMetrics::from_physical(self.config.width, self.config.height)
                .with_scale_factor(self.scale_factor);
            vp.safe_area_px = self.safe_area;
            vp
        }

        pub fn set_display_metrics(
            &mut self,
            scale: f32,
            top: f32,
            right: f32,
            bottom: f32,
            left: f32,
        ) {
            self.scale_factor = scale.max(0.1);
            self.safe_area = [top, right, bottom, left];
            if self.dpi_override.is_none() {
                let dpi = (96.0 * self.scale_factor).clamp(72.0, 640.0);
                let mode = self.session.mode_mut();
                mode.config.dpi = dpi;
                mode.judge.dpi = dpi;
            }
        }

        pub fn set_overlay(&mut self, enabled: bool) {
            if !enabled && self.session.is_finished() {
                self.stop_voices();
            }
            self.overlay.enabled = enabled;
            if !enabled {
                self.overlay.cancel_drag();
            }
            self.sync_resume_countdown();
        }

        fn sync_resume_countdown(&mut self) {
            let enabled = !self.session.mode().config.autoplay && self.overlay.enabled;
            self.session.set_resume_countdown(enabled);
        }

        fn reset_transport_inputs(&mut self, now_ms: f64) {
            self.present_host_time = HostTime::from_nanos((now_ms * 1_000_000.).round() as i64);
            self.stop_voices();
            self.pending_external_time_ms = None;
            self.pending_inputs.clear();
        }

        fn dispatch(&mut self, action: SessionAction, now_ms: f64) {
            self.reset_transport_inputs(now_ms);
            if matches!(action, SessionAction::Resume | SessionAction::Retry)
                && let Some(context) = &self.audio_context
            {
                let _ = context.resume();
                let latency_sec = Self::audio_output_latency_sec(context);
                let mut cal = self.session.calibration();
                cal.audio_latency = RealDuration::from_secs_f64(latency_sec);
                self.session.set_calibration(cal);
            }
            self.session.dispatch(
                action,
                HostTime::from_nanos((now_ms * 1_000_000.).round() as i64),
            );
            if matches!(action, SessionAction::Retry | SessionAction::Exit) {
                self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
            }
        }

        pub fn command(&mut self, name: &str, now_ms: f64) {
            if name == "suspend" {
                self.reset_transport_inputs(now_ms);
                self.session.suspend();
                return;
            }
            let action = match name {
                "toggle" => self.session.toggle_action(),
                "retry" => SessionAction::Retry,
                "exit" => SessionAction::Exit,
                "pause"
                    if matches!(
                        self.session.phase(),
                        SessionPhase::Playing | SessionPhase::Countdown
                    ) =>
                {
                    SessionAction::Pause
                }
                "resume" => SessionAction::Resume,
                _ => return,
            };
            self.dispatch(action, now_ms);
        }

        /// Direct media transport API. Use command("resume", now) for a countdown.
        pub fn set_playing(&mut self, playing: bool) {
            if playing {
                if let Some(context) = &self.audio_context {
                    let _ = context.resume();
                }
                if self.session.is_finished() {
                    self.stop_voices();
                }
                self.session.play();
            } else {
                self.command("pause", 0.);
            }
        }

        pub fn overlay_pointer_down(&mut self, id: u32, x: f32, y: f32, now_ms: f64) -> bool {
            self.present_host_time = HostTime::from_nanos((now_ms * 1_000_000.).round() as i64);
            if self.overlay.begin_drag(&self.session, id as u64, [x, y]) {
                let _ = self.render_current();
                return true;
            }
            match self.overlay.press_at(&self.session, [x, y]) {
                Some(OverlayHit::Action(action)) => {
                    self.dispatch(action, now_ms);
                    true
                }
                Some(OverlayHit::Handled) => {
                    let _ = self.render_current();
                    true
                }
                None => false,
            }
        }

        pub fn overlay_pointer_move(&mut self, id: u32, x: f32, y: f32, now_ms: f64) -> bool {
            self.present_host_time = HostTime::from_nanos((now_ms * 1_000_000.).round() as i64);
            if self.overlay.move_drag(id as u64, [x, y]) {
                let _ = self.render_current();
                return true;
            }
            false
        }

        pub fn overlay_pointer_up(&mut self, id: u32, cancel: bool, now_ms: f64) -> bool {
            self.present_host_time = HostTime::from_nanos((now_ms * 1_000_000.).round() as i64);
            if self.overlay.end_drag(&mut self.session, id as u64, cancel) {
                let _ = self.render_current();
                return true;
            }
            false
        }

        pub fn overlay_is_dragging(&self) -> bool {
            self.overlay.dragging()
        }

        pub fn overlay_cancel_drag(&mut self) -> bool {
            if self.overlay.dragging() {
                self.overlay.cancel_drag();
            } else if self.overlay.scrub_previewing() {
                self.overlay.show_menu();
            } else {
                return false;
            }
            let _ = self.render_current();
            true
        }

        pub fn is_playing(&self) -> bool {
            self.session.is_playing()
        }

        pub fn seek_ms(&mut self, time_ms: f64) {
            self.stop_voices();
            let max_ms = (self.session.mode().duration_sec() * 1000.0
                + self.session.mode().chart.meta.offset_ms)
                .max(0.);
            let clamped = time_ms.clamp(0.0, max_ms);
            self.pending_inputs.clear();
            self.pending_external_time_ms = None;
            let vp = self.viewport();
            self.session
                .seek_with_viewport(MusicTime::from_millis_f64(clamped), vp);
            self.video_seek_seq = self.video_seek_seq.wrapping_add(1);
        }

        /// Queues an authoritative external media-element timestamp for the next `tick`.
        pub fn sync_audio_time_ms(&mut self, time_ms: f64) {
            self.pending_external_time_ms = Some(time_ms);
        }

        pub fn set_rate(&mut self, rate: f64) {
            if rate.is_finite() && rate > 0.05 {
                self.session.set_rate(rate.clamp(0.25, 4.0));
                self.stop_scheduled_hitsounds();
            }
        }

        pub fn set_autoplay(&mut self, autoplay: bool) {
            if self.session.is_finished() {
                self.command("exit", 0.);
            }
            self.session.mode_mut().set_autoplay(autoplay);
            if autoplay {
                self.session.clear_replay();
            }
            self.stop_scheduled_hitsounds();
            self.sync_resume_countdown();
        }

        pub fn set_practice(&mut self, practice: bool) {
            self.session.set_practice(practice);
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_challenge_mode(&mut self, challenge: bool) {
            if self.session.is_finished() {
                self.command("exit", 0.);
            }
            self.session.mode_mut().set_challenge_mode(challenge);
        }

        pub fn set_aspect_mode(&mut self, mode: &str) -> Result<(), JsValue> {
            let policy = AspectPolicy::parse(mode).map_err(|e| JsValue::from_str(&e))?;
            self.session.mode_mut().set_aspect_policy(policy);
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        pub fn push_pointer(&mut self, id: u32, phase: u8, x_px: f32, y_px: f32, time_ms: f64) {
            if !self.session.is_playing() {
                return;
            }
            let phase = match phase {
                0 => PointerPhase::Down,
                1 => PointerPhase::Move,
                2 => PointerPhase::Up,
                _ => PointerPhase::Cancel,
            };
            let w = self.config.width.max(1) as f32;
            let h = self.config.height.max(1) as f32;
            self.pending_inputs.push(RawInputEvent {
                device: InputDeviceId(0),
                host_time: HostTime::from_nanos((time_ms * 1_000_000.0).round() as i64),
                kind: RawInputKind::Pointer {
                    id: PointerId(id as u64),
                    phase,
                    pos_px: [x_px, y_px],
                    pos_norm: [x_px / w, y_px / h],
                },
            });
        }

        pub fn push_key(&mut self, code: &str, pressed: bool, time_ms: f64) {
            if !self.session.is_playing() {
                return;
            }
            let kc = map_dom_key_code(code);
            self.pending_inputs.push(RawInputEvent {
                device: InputDeviceId(0),
                host_time: HostTime::from_nanos((time_ms * 1_000_000.0).round() as i64),
                kind: RawInputKind::Key { code: kc, pressed },
            });
        }

        pub fn resize(&mut self, width: u32, height: u32) {
            if width > 0 && height > 0 {
                self.config.width = width;
                self.config.height = height;
                self.surface.configure(&self.device, &self.config);
            }
        }

        pub fn render_at(&mut self, time_ms: f64) -> Result<(), JsValue> {
            let max_ms = (self.session.mode().duration_sec() * 1000.0
                + self.session.mode().chart.meta.offset_ms)
                .max(0.);
            let clamped = time_ms.clamp(0.0, max_ms);
            let target = MusicTime::from_millis_f64(clamped);
            let target_chart = self.session.calibration().render_time(target);
            if (target_chart.as_nanos() - self.session.render_time().as_nanos()).abs() > 500_000 {
                self.seek_ms(clamped);
            }
            self.render_current()
        }

        pub fn redraw(&mut self) -> Result<(), JsValue> {
            self.render_current()
        }

        fn render_current(&mut self) -> Result<(), JsValue> {
            let vp = self.viewport();
            self.session.refresh_frame(vp);
            self.submit_frame()
        }

        pub fn tick(&mut self, host_now_ms: f64) -> Result<String, JsValue> {
            let host_now = HostTime::from_nanos((host_now_ms * 1_000_000.0).round() as i64);
            self.present_host_time = host_now;
            if let Some(media_ms) = self.pending_external_time_ms.take() {
                self.session
                    .clock_mut()
                    .sync_media_time(host_now, MusicTime::from_millis_f64(media_ms));
            }
            let vp = self.viewport();
            let inputs = std::mem::take(&mut self.pending_inputs);
            let out = self.session.tick(host_now, &inputs, vp);
            if out.finished {
                self.ending_finished = true;
                self.stop_voices();
            } else {
                self.update_hitsound_schedule(&out);
            }
            for trigger in &out.audio_triggers {
                let AudioTrigger::PlayHitsound {
                    id,
                    gain,
                    at_music_time,
                } = trigger;
                if at_music_time.is_some() {
                    // Autoplay/Replay look-ahead hitsounds are scheduled by the WebAudio
                    // scheduler; ignore the mode's crossing-time notifications.
                    continue;
                }
                if Some(*id) == self.ending_music_id && self.overlay.enabled {
                    self.play_ending_music(*id, *gain);
                } else if !self.ending_finished {
                    self.play_hitsound(*id, *gain);
                }
            }
            self.submit_frame()?;
            Ok(self.telemetry_json())
        }

        pub fn telemetry_json(&self) -> String {
            let m_time = self.session.render_time();
            let mode = self.session.mode();
            let beat = mode.timeline().beat_at(m_time, Continuity::Right).as_f64();
            let bpm = mode.timeline().tempo_map().bpm_at_time(m_time);
            let (p, g, b, m) = mode.counts();
            let meta = mode.chart_meta();
            let dto = TelemetryDto {
                phase: self.session.phase().as_str(),
                media_ms: self.session.media_time().as_millis_f64(),
                transport_ms: self.session.raw_media_time().as_millis_f64(),
                rate: self.session.rate(),
                time_ms: m_time.as_secs_f64() * 1000.0,
                duration_ms: (mode.duration_sec() * 1000.0 + meta.offset_ms).max(0.),
                beat,
                bpm,
                score: mode.score(),
                display_score: self
                    .session
                    .result()
                    .map_or_else(|| mode.judge.display_score_u32(), |r| r.score),
                accuracy: mode.accuracy(),
                std_dev_ms: mode.judge.display_std_dev_ms(),
                combo: mode.combo(),
                max_combo: mode.max_combo(),
                rank: mode.play_result().rank.as_str(),
                perfect: p,
                good: g,
                bad: b,
                miss: m,
                playing: self.session.is_playing(),
                autoplay: mode.config.autoplay,
                practice: self.session.is_practice(),
                challenge_mode: mode.config.challenge_mode,
                replay_active: self.session.is_replay_active(),
                recorded_events: self.recorded_event_count(),
                finished: self.session.is_finished(),
                pack_name: &self.pack_name,
                title: &meta.name,
                composer: &meta.composer,
                charter: &meta.charter,
                level: &meta.level,
                diagnostics: &mode.chart.diagnostics,
            };
            serde_json::to_string(&dto).unwrap_or_else(|_| "{}".to_string())
        }

        fn rebuild_hitsound_bank(&mut self) {
            self.stop_voices();
            let mut specs = hitsound_clip_specs(
                &self.pack.hitsounds,
                Some(&self.bundle_hitsounds),
                &self.session.mode().chart,
            );
            let ending_base = specs.len() as u32;
            let mut sink = WebAssetSink {
                device: &self.device,
                queue: &self.queue,
                renderer: &mut self.renderer,
            };
            specs.extend(playless_mode_phigros::rpe_compat::apply_ending_assets(
                &self.pack,
                &mut sink,
                self.session.mode_mut(),
            ));
            let ending = &self.session.mode().config.ending;
            self.ending_music_id = ending.music;
            self.ending_loop_sec = ending.loop_sec;
            self.session
                .mode_mut()
                .config
                .loaded_custom_hitsounds
                .clear();
            let mut buffers = HashMap::new();
            let mut loaded = std::collections::HashSet::new();
            if let Some(context) = self.audio_context.as_ref() {
                let sample_rate = context.sample_rate().round().max(1.0) as u32;
                for spec in specs {
                    let Some(bytes) = spec.bytes else {
                        eprintln!(
                            "Warning: custom hitsound `{}` not found in bundle; using default",
                            spec.name
                        );
                        continue;
                    };
                    let ext = std::path::Path::new(&spec.name)
                        .extension()
                        .and_then(|e| e.to_str());
                    match decode_bytes(bytes, ext, Some(sample_rate)) {
                        Ok(pcm) => {
                            let pcm = pcm.to_stereo();
                            if Some(spec.id) == self.ending_music_id {
                                self.overlay.set_ending(
                                    &pcm.samples,
                                    pcm.channels as usize,
                                    pcm.sample_rate,
                                );
                            }
                            let frames = pcm.frame_count();
                            if frames == 0 {
                                continue;
                            }
                            let Ok(buffer) =
                                context.create_buffer(2, frames as u32, sample_rate as f32)
                            else {
                                continue;
                            };
                            let mut left = Vec::with_capacity(frames);
                            let mut right = Vec::with_capacity(frames);
                            for chunk in pcm.samples.as_chunks::<2>().0 {
                                left.push(chunk[0]);
                                right.push(chunk[1]);
                            }
                            if buffer.copy_to_channel(&left, 0).is_err()
                                || buffer.copy_to_channel(&right, 1).is_err()
                            {
                                continue;
                            }
                            if (CUSTOM_HITSOUND_BASE..ending_base).contains(&spec.id) {
                                loaded.insert(spec.id);
                            }
                            buffers.insert(spec.id, buffer);
                        }
                        Err(error) => {
                            let message =
                                format!("failed to decode hitsound `{}`: {error}", spec.name);
                            if spec.id < CUSTOM_HITSOUND_BASE {
                                eprintln!("Warning: {message}");
                            } else {
                                eprintln!("Warning: {message}; using default");
                            }
                        }
                    }
                }
            }
            self.hitsound_buffers = buffers;
            self.session.mode_mut().config.loaded_custom_hitsounds = loaded;
        }

        fn stop_voices(&mut self) {
            if let Some(source) = self.ending_source.take() {
                let source: &web_sys::AudioScheduledSourceNode = source.as_ref();
                let _ = source.stop();
            }
            self.ending_gain_node = None;
            for (_, source) in self.voices.drain(..) {
                let source: &web_sys::AudioScheduledSourceNode = source.as_ref();
                let _ = source.stop();
            }
            self.stop_scheduled_hitsounds();
        }

        fn stop_scheduled_hitsounds(&mut self) {
            for (_, source) in self.scheduled_hitsounds.drain(..) {
                let source: &web_sys::AudioScheduledSourceNode = source.as_ref();
                let _ = source.stop();
            }
            self.hitsound_schedule_audio_cursor = None;
            self.hitsound_schedule_valid = false;
        }

        fn reset_hitsound_schedule(&mut self) {
            if self.hitsound_schedule_valid || !self.scheduled_hitsounds.is_empty() {
                self.stop_scheduled_hitsounds();
            }
        }

        fn audio_output_latency_sec(context: &AudioContext) -> f64 {
            let target: &JsValue = context.as_ref();
            let mut total = 0.0;
            for prop in ["baseLatency", "outputLatency"] {
                if let Ok(value) = js_sys::Reflect::get(target, &JsValue::from_str(prop))
                    && let Some(secs) = value.as_f64()
                {
                    total += secs;
                }
            }
            total.clamp(0.0, 0.5)
        }

        fn spawn_hitsound_at(
            context: &AudioContext,
            buffers: &HashMap<u32, web_sys::AudioBuffer>,
            id: u32,
            gain: f32,
            when: f64,
        ) -> Option<(f64, web_sys::AudioBufferSourceNode)> {
            let buffer = buffers.get(&id)?;
            let source = context.create_buffer_source().ok()?;
            source.set_buffer(Some(buffer));
            let gain_node = context.create_gain().ok()?;
            gain_node.gain().set_value(gain.clamp(0.0, 2.0));
            source.connect_with_audio_node(&gain_node).ok()?;
            gain_node
                .connect_with_audio_node(&context.destination())
                .ok()?;
            let when = when.max(context.current_time());
            source.start_with_when(when).ok()?;
            Some((when + buffer.duration(), source))
        }

        /// Schedules upcoming Autoplay hitsounds directly on `raw_audio_time` so BGM and
        /// hitsounds enter the WebAudio/Bluetooth pipeline together at any playback rate.
        fn update_hitsound_schedule(&mut self, out: &playless_runtime::FrameTickOutput) {
            let should_schedule = self.session.is_playing()
                && self.session.mode().is_autoplay()
                && self.hitsound_mode.allows_autoplay()
                && self.audio_active
                && self.audio_context.is_some();
            if !should_schedule {
                self.reset_hitsound_schedule();
                return;
            }
            let Some(context) = self.audio_context.clone() else {
                return;
            };
            let raw_audio = out.snapshot.audio_time;
            let rate = out.snapshot.playback_rate.max(0.05);
            let ctx_now = context.current_time();
            let lookahead = RealDuration::from_millis(250).scale_f64(rate);
            let horizon_audio = MusicTime(raw_audio.0 + lookahead.0);
            let start_audio = match self.hitsound_schedule_audio_cursor {
                Some(prev) if self.hitsound_schedule_valid && horizon_audio >= prev => prev,
                _ => {
                    self.stop_scheduled_hitsounds();
                    MusicTime(raw_audio.0.saturating_sub(1))
                }
            };
            let min_audio = MusicTime(
                raw_audio.0
                    - RealDuration::from_secs_f64(
                        playless_mode_phigros::rpe_compat::judge::FAST_FORWARD_MUTE_REAL_LAG_SEC,
                    )
                    .scale_f64(rate)
                    .0,
            );
            let clamped_start = if start_audio < min_audio {
                min_audio
            } else {
                start_audio
            };
            let chart_offset = self.session.calibration().chart_offset.0;
            let from_chart = MusicTime(clamped_start.0 + chart_offset);
            let to_chart = MusicTime(horizon_audio.0 + chart_offset);
            let mut triggers = Vec::new();
            self.session
                .collect_autoplay_hitsounds(from_chart, to_chart, &mut triggers);
            self.hitsound_schedule_audio_cursor = Some(horizon_audio);
            self.hitsound_schedule_valid = true;
            self.scheduled_hitsounds.retain(|(end, _)| *end > ctx_now);
            for trigger in triggers {
                if let AudioTrigger::PlayHitsound {
                    id,
                    gain,
                    at_music_time: Some(chart_t),
                } = trigger
                {
                    let audio_t = MusicTime(chart_t.0 - chart_offset);
                    let delay_real = (audio_t.0 - raw_audio.0) as f64 / 1e9 / rate;
                    let when = (ctx_now + delay_real).max(ctx_now);
                    let scaled_gain = (gain * self.hitsound_volume).clamp(0.0, 2.0);
                    if scaled_gain <= 0.0 {
                        continue;
                    }
                    if let Some(entry) = Self::spawn_hitsound_at(
                        &context,
                        &self.hitsound_buffers,
                        id,
                        scaled_gain,
                        when,
                    ) {
                        self.scheduled_hitsounds.push(entry);
                    }
                }
            }
        }

        fn play_hitsound(&mut self, id: u32, gain: f32) {
            if !self.hitsound_mode.allows_manual() {
                return;
            }
            let scaled_gain = (gain * self.hitsound_volume).clamp(0.0, 2.0);
            if scaled_gain <= 0.0 {
                return;
            }
            let Some(context) = self.audio_context.as_ref() else {
                return;
            };
            let Some(buffer) = self.hitsound_buffers.get(&id) else {
                return;
            };
            let Ok(source) = context.create_buffer_source() else {
                return;
            };
            source.set_buffer(Some(buffer));
            let Ok(gain_node) = context.create_gain() else {
                return;
            };
            gain_node.gain().set_value(scaled_gain);
            if source.connect_with_audio_node(&gain_node).is_err() {
                return;
            }
            let destination = context.destination();
            if gain_node.connect_with_audio_node(&destination).is_err() {
                return;
            }
            if source.start().is_ok() {
                let now = context.current_time();
                self.voices.retain(|(end, _)| *end > now);
                self.voices.push((now + buffer.duration(), source));
            }
        }

        fn play_ending_music(&mut self, id: u32, gain: f32) {
            let Some(context) = self.audio_context.as_ref() else {
                return;
            };
            let Some(buffer) = self.hitsound_buffers.get(&id) else {
                return;
            };
            let Ok(source) = context.create_buffer_source() else {
                return;
            };
            source.set_buffer(Some(buffer));
            let period = if self.ending_loop_sec > 0. && self.ending_loop_sec <= buffer.duration() {
                self.ending_loop_sec
            } else {
                buffer.duration()
            };
            source.set_loop(true);
            source.set_loop_end(period);
            let Ok(gain_node) = context.create_gain() else {
                return;
            };
            gain_node
                .gain()
                .set_value((gain * self.music_volume).clamp(0.0, 2.0));
            if source.connect_with_audio_node(&gain_node).is_err()
                || gain_node
                    .connect_with_audio_node(&context.destination())
                    .is_err()
            {
                return;
            }
            if source.start().is_ok() {
                self.ending_source = Some(source);
                self.ending_gain_node = Some(gain_node);
            }
        }

        fn upload_processed_bg(&mut self) {
            let Some(raw) = self.raw_bg.clone() else {
                return;
            };
            let style = BackgroundStyle {
                blur: self.bg_blur,
                luminance: self.bg_luminance,
            };
            let mut sink = WebAssetSink {
                device: &self.device,
                queue: &self.queue,
                renderer: &mut self.renderer,
            };
            apply_background_texture(&raw, self.session.mode_mut(), &mut sink, style);
        }

        fn submit_frame(&mut self) -> Result<(), JsValue> {
            let frame = match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(f)
                | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                    self.surface.configure(&self.device, &self.config);
                    return Ok(());
                }
                other => {
                    return Err(JsValue::from_str(&format!(
                        "get_current_texture failed: {other:?}"
                    )));
                }
            };
            let view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            let vp = self.viewport();
            let scene = RenderScene::from_frame_packet(self.overlay.present_at(
                &self.session,
                vp,
                self.present_host_time,
            ));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("playless_web_encoder"),
                });
            self.renderer.render_scene(
                &self.device,
                &self.queue,
                &mut encoder,
                RenderTarget {
                    view: &view,
                    width: self.config.width,
                    height: self.config.height,
                },
                &scene,
            );
            self.queue.submit(Some(encoder.finish()));
            self.queue.present(frame);
            // Do NOT call device.poll() on wasm32: browser WebGPU drives itself automatically.
            Ok(())
        }
    }

    async fn init_webgpu(
        canvas: HtmlCanvasElement,
    ) -> Result<
        (
            wgpu::Surface<'static>,
            wgpu::Device,
            wgpu::Queue,
            wgpu::SurfaceConfiguration,
            String,
        ),
        JsValue,
    > {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("create_surface failed: {e}")))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("request_adapter failed: {e:?}")))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Rgba8Unorm)
            .or_else(|| {
                caps.formats
                    .iter()
                    .copied()
                    .find(|f| *f == wgpu::TextureFormat::Bgra8Unorm)
            })
            .unwrap_or(caps.formats[0]);

        let report = AdapterReport::from_adapter(&adapter, format);
        let report_json = report.to_json_string();

        let limits = webgpu_safe_limits(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("playless_web_device"),
                required_features: REQUIRED_FEATURES,
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("request_device failed: {e:?}")))?;

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        Ok((surface, device, queue, config, report_json))
    }

    fn aspect_policy_from_code(code: u32) -> AspectPolicy {
        match code {
            1 => AspectPolicy::FixedAspect(16.0 / 9.0),
            2 => AspectPolicy::FixedAspect(3.0 / 2.0),
            3 => AspectPolicy::FixedAspect(4.0 / 3.0),
            4 => AspectPolicy::FixedAspect(1.0),
            _ => AspectPolicy::Fill,
        }
    }

    fn aspect_code_from_policy(policy: AspectPolicy) -> u32 {
        match policy {
            AspectPolicy::FixedAspect(r) if (r - 16.0 / 9.0).abs() < 0.02 => 1,
            AspectPolicy::FixedAspect(r) if (r - 3.0 / 2.0).abs() < 0.02 => 2,
            AspectPolicy::FixedAspect(r) if (r - 4.0 / 3.0).abs() < 0.02 => 3,
            AspectPolicy::FixedAspect(r) if (r - 1.0).abs() < 0.02 => 4,
            AspectPolicy::Fill | AspectPolicy::FixedAspect(_) | AspectPolicy::Clamped { .. } => 0,
        }
    }

    fn map_dom_key_code(code: &str) -> KeyCode {
        match code {
            "KeyD" => KeyCode::KeyD,
            "KeyF" => KeyCode::KeyF,
            "KeyJ" => KeyCode::KeyJ,
            "KeyK" => KeyCode::KeyK,
            "KeyS" => KeyCode::KeyS,
            "KeyL" => KeyCode::KeyL,
            "Space" => KeyCode::Space,
            "Enter" => KeyCode::Enter,
            "ArrowLeft" => KeyCode::ArrowLeft,
            "ArrowRight" => KeyCode::ArrowRight,
            _ => KeyCode::Unknown(0),
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod pzc_runtime;

#[cfg(target_arch = "wasm32")]
pub use pzc_runtime::PlaylessPzcRuntime;
#[cfg(target_arch = "wasm32")]
pub use web_impl::PlaylessWebViewer;
