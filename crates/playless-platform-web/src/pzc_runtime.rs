#[cfg(target_arch = "wasm32")]
mod pzc_web_impl {
    use std::collections::HashMap;

    use playless_assets::TextureData;
    use playless_audio::decode_bytes;
    use playless_core::{
        CalibrationConfig, Continuity, HostTime, MediaClock, MusicTime, RealDuration,
    };
    use playless_draw::{FontId, FramePacket, ShaderId, TextureId as DrawTextureId};
    use playless_input::{
        InputDeviceId, PointerId, PointerPhase, RawInputEvent, RawInputKind,
    };
    use playless_mode_api::{
        AudioTrigger, EvalContext, GameMode, OverlayOptions, SceneInspectable, ViewportMetrics,
    };
    use playless_mode_phigros::pzc::{
        BundleLimits, ChannelSampleRequest, PhigrosPzcSchema, PzcModeSchema, PzcPatch,
        compile_project_str, validate_project_str,
    };
    use playless_mode_phigros::{
        CUSTOM_HITSOUND_BASE, PhigrosAssetSink, PhigrosConfig, PhigrosMode, PhigrosResourcePack,
        PzcAssetSink, apply_pzc_bundle_assets, apply_resource_pack,
    };
    use playless_render::wgpu;
    use playless_render::{
        AdapterReport, FrameRenderer, REQUIRED_FEATURES, RenderScene, RenderTarget, TextureId,
        webgpu_safe_limits,
    };
    use playless_runtime::{HitsoundMode, Session};
    use serde::Serialize;
    use wasm_bindgen::prelude::*;
    use web_sys::{AudioContext, HtmlCanvasElement};

    const MINIMAL_PZC_CHART: &str = r#"{
        "format": "pzc/1",
        "mode": "phigros/1",
        "music": "bgm",
        "assets": { "bgm": { "kind": "audio", "path": "bgm.ogg" } },
        "timing": { "tempo": 120 },
        "nodes": [{ "id": "root", "kind": "group" }]
    }"#;

    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct PzcTelemetryDto<'a> {
        phase: &'static str,
        time_ms: f64,
        duration_ms: f64,
        beat: f64,
        bpm: f64,
        playing: bool,
        rate: f64,
        autoplay: bool,
        score: i64,
        chart_score: i64,
        accuracy: f64,
        combo: u32,
        max_combo: u32,
        perfect: u32,
        good: u32,
        bad: u32,
        miss: u32,
        title: &'a str,
        artist: &'a str,
        level: &'a str,
        pack_name: &'a str,
        node_count: usize,
        diagnostic_count: usize,
    }

    struct WebRespackSink<'a> {
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        renderer: &'a mut FrameRenderer,
    }

    impl PhigrosAssetSink for WebRespackSink<'_> {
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

    impl PzcAssetSink for WebRespackSink<'_> {
        fn register_texture(&mut self, id: DrawTextureId, data: &TextureData) {
            self.renderer
                .register_texture(self.device, self.queue, TextureId(id.0), data);
        }

        fn register_truetype_font(
            &mut self,
            id: FontId,
            font_files: Vec<Vec<u8>>,
        ) -> Result<(), String> {
            self.renderer.register_truetype_font(
                self.device,
                self.queue,
                playless_render::FontId(id.0),
                font_files,
            )
        }

        fn register_shader(
            &mut self,
            id: ShaderId,
            fragment_wgsl: &str,
        ) -> Result<(), String> {
            self.renderer.register_post_fx_shader(
                self.device,
                playless_render::ShaderId(id.0),
                fragment_wgsl,
            )
        }
    }

    /// Native `pzc/1` WebGPU runtime supporting chart/package loading, incremental patching,
    /// multi-diagnostic validation, spatial inspection, channel sampling, overlays, and playback.
    #[wasm_bindgen]
    pub struct PlaylessPzcRuntime {
        surface: wgpu::Surface<'static>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: wgpu::SurfaceConfiguration,
        renderer: FrameRenderer,
        report_json: String,
        session: Session<PhigrosMode, MediaClock>,
        pack: PhigrosResourcePack,
        pack_name: String,
        scale_factor: f32,
        safe_area: [f32; 4],
        overlay_options: OverlayOptions,
        loop_range_ms: Option<(f64, f64)>,
        pending_inputs: Vec<RawInputEvent>,
        bundle_audio: Option<(String, Vec<u8>)>,
        next_dynamic_tex: u32,
        next_dynamic_font: u32,
        next_dynamic_shader: u32,
        next_dynamic_hitsound: u32,
        free_dynamic_tex: Vec<DrawTextureId>,
        free_dynamic_font: Vec<FontId>,
        free_dynamic_shader: Vec<ShaderId>,
        free_dynamic_hitsound: Vec<u32>,
        audio_context: Option<AudioContext>,
        webaudio_latency_sec: f64,
        hitsound_buffers: HashMap<u32, web_sys::AudioBuffer>,
        scheduled_hitsounds: Vec<(f64, web_sys::AudioBufferSourceNode)>,
        hitsound_schedule_audio_cursor: Option<MusicTime>,
        hitsound_schedule_valid: bool,
        hitsound_mode: HitsoundMode,
        hitsound_volume: f32,
        music_volume: f32,
        audio_active: bool,
        external_audio_clock: bool,
        music_buffer: Option<web_sys::AudioBuffer>,
        music_source: Option<web_sys::AudioBufferSourceNode>,
        music_gain: Option<web_sys::GainNode>,
        music_start_ctx_sec: f64,
        music_start_offset_sec: f64,
        music_started_running: bool,
        _media_source: Option<web_sys::MediaElementAudioSourceNode>,
    }

    impl Drop for PlaylessPzcRuntime {
        fn drop(&mut self) {
            self.stop_music_source();
            self.reset_hitsound_schedule();
            if let Some(src) = self._media_source.take() {
                let _ = src.disconnect();
            }
            if let Some(ctx) = self.audio_context.take() {
                let _ = ctx.close();
            }
        }
    }

    #[wasm_bindgen]
    impl PlaylessPzcRuntime {
        /// Initializes a strict WebGPU surface and default minimal `phigros/1` PZC session.
        pub async fn create(canvas: HtmlCanvasElement) -> Result<PlaylessPzcRuntime, JsValue> {
            console_error_panic_hook::set_once();
            let (surface, device, queue, config, report_json) = init_pzc_webgpu(canvas).await?;
            let mut renderer = FrameRenderer::new(&device, &queue, config.format);

            let pack = PhigrosResourcePack::minimal_fallback();
            let pack_name = pack.meta.name.clone();
            {
                let mut sink = WebRespackSink {
                    device: &device,
                    queue: &queue,
                    renderer: &mut renderer,
                };
                apply_resource_pack(&pack, &mut sink).map_err(|e| JsValue::from_str(&e))?;
            }

            let mut mode_cfg = PhigrosConfig {
                autoplay: true,
                ..Default::default()
            };
            mode_cfg.render.skin = pack.skin_metrics();
            let mode = PhigrosMode::from_json_str(MINIMAL_PZC_CHART, mode_cfg)
                .map_err(|e| JsValue::from_str(&e.0))?;

            let audio_context = AudioContext::new().ok();
            let audio_latency_sec = audio_context
                .as_ref()
                .map(Self::audio_output_latency_sec)
                .unwrap_or(0.0);
            let calibration = CalibrationConfig {
                audio_latency: RealDuration::from_secs_f64(audio_latency_sec),
                ..Default::default()
            };
            let mut session = Session::new(mode, MediaClock::new(MusicTime::ZERO), calibration);
            session.set_rate(1.0);
            session.set_resume_countdown(false);
            session.set_stop_on_finish(false);

            let mut rt = Self {
                surface,
                device,
                queue,
                config,
                renderer,
                report_json,
                session,
                pack,
                pack_name,
                scale_factor: 1.0,
                safe_area: [0.0; 4],
                overlay_options: OverlayOptions::default(),
                loop_range_ms: None,
                pending_inputs: Vec::new(),
                bundle_audio: None,
                next_dynamic_tex: 4000,
                next_dynamic_font: 400,
                next_dynamic_shader: 400,
                next_dynamic_hitsound: CUSTOM_HITSOUND_BASE + 512,
                free_dynamic_tex: Vec::new(),
                free_dynamic_font: Vec::new(),
                free_dynamic_shader: Vec::new(),
                free_dynamic_hitsound: Vec::new(),
                audio_context,
                webaudio_latency_sec: audio_latency_sec,
                hitsound_buffers: HashMap::new(),
                scheduled_hitsounds: Vec::new(),
                hitsound_schedule_audio_cursor: None,
                hitsound_schedule_valid: false,
                hitsound_mode: HitsoundMode::On,
                hitsound_volume: 1.0,
                music_volume: 1.0,
                audio_active: false,
                external_audio_clock: false,
                music_buffer: None,
                music_source: None,
                music_gain: None,
                music_start_ctx_sec: 0.0,
                music_start_offset_sec: 0.0,
                music_started_running: false,
                _media_source: None,
            };
            rt.rebuild_pack_hitsounds();
            rt.render_at(0.0)?;
            Ok(rt)
        }

        pub fn adapter_report_json(&self) -> String {
            self.report_json.clone()
        }

        /// Returns the serializable domain descriptor for the active mode schema.
        pub fn mode_descriptor_json(&self) -> String {
            serde_json::to_string(&PhigrosPzcSchema.descriptor()).unwrap_or_else(|_| "{}".into())
        }

        /// Serializes the currently loaded `pzc/1` project into canonical JSON text.
        pub fn chart_json_text(&self) -> String {
            self.session
                .mode()
                .compiled
                .project
                .to_json_pretty()
                .unwrap_or_default()
        }

        /// Loads a standalone `pzc/1` JSON chart, preserving the active resource pack.
        pub fn load_pzc_json(&mut self, chart_json: &str) -> Result<String, JsValue> {
            let mut cfg = self.session.mode().config.clone();
            cfg.render.assets = Default::default();
            cfg.render.skin = self.pack.skin_metrics();
            let new_mode =
                PhigrosMode::from_json_str(chart_json, cfg).map_err(|e| JsValue::from_str(&e.0))?;
            self.release_mode_dynamic_assets();
            self.replace_session_mode(new_mode);
            self.bundle_audio = None;
            self.render_at(0.0)?;
            Ok(self.telemetry_json())
        }

        /// Loads a `.pzp` package archive, registering bundled images, fonts, shaders, and audio.
        pub fn load_pzp_zip(
            &mut self,
            bytes: &[u8],
            chart_id: Option<String>,
        ) -> Result<String, JsValue> {
            let pkg = playless_package::PzpPackage::from_zip_bytes(
                bytes,
                "archive.pzp",
                BundleLimits::default(),
            )
            .map_err(|e| JsValue::from_str(&e.0))?;
            let bundle = playless_mode_phigros::pzc::load_bundle_from_pzp(
                &pkg,
                chart_id.as_deref(),
                false,
            )
            .map_err(|d| JsValue::from_str(&d.to_string()))?;

            let mut cfg = self.session.mode().config.clone();
            cfg.render.assets = Default::default();
            cfg.render.skin = self.pack.skin_metrics();
            let mut new_mode = PhigrosMode::from_bundle(&bundle, cfg)
                .map_err(|e| JsValue::from_str(&e.0))?;

            self.release_mode_dynamic_assets();

            let load_report = {
                let mut sink = WebRespackSink {
                    device: &self.device,
                    queue: &self.queue,
                    renderer: &mut self.renderer,
                };
                apply_pzc_bundle_assets(&bundle, &mut new_mode, &mut sink)
            };

            let music_id = bundle.project.music.clone();
            let mut custom_slots = HashMap::new();
            let mut next_slot = CUSTOM_HITSOUND_BASE;
            self.bundle_audio = None;
            for (asset_id, path, raw_bytes) in load_report.audio_assets {
                if asset_id == music_id {
                    self.bundle_audio = Some((path, raw_bytes));
                } else {
                    let ext = std::path::Path::new(&path)
                        .extension()
                        .and_then(|e| e.to_str());
                    if let Some(buf) = self.decode_webaudio_buffer(&raw_bytes, ext) {
                        self.hitsound_buffers.insert(next_slot, buf);
                        custom_slots.insert(asset_id, next_slot);
                        next_slot += 1;
                    }
                }
            }
            new_mode.set_custom_hitsound_slots(custom_slots);
            self.replace_session_mode(new_mode);
            self.render_at(0.0)?;
            Ok(self.telemetry_json())
        }

        /// Loads an external resource pack ZIP archive into GPU textures, fonts, and hitsounds.
        pub fn load_respack_zip(&mut self, bytes: &[u8]) -> Result<String, JsValue> {
            let pack =
                PhigrosResourcePack::from_zip_bytes(bytes).map_err(|e| JsValue::from_str(&e.0))?;
            self.apply_respack(pack)?;
            self.render_current()?;
            Ok(self.pack_name.clone())
        }

        /// Registers a runtime CJK fallback font face and refreshes only the font atlas
        /// without cloning textures or re-decoding hitsounds.
        pub fn register_cjk_fallback_font(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
            let owned = bytes.to_vec();
            playless_assets::FontMetrics::from_font_bytes(std::slice::from_ref(&owned))
                .map_err(|e| JsValue::from_str(&format!("invalid CJK font bytes: {e}")))?;
            let prev_cjk = playless_assets::runtime_cjk_fallback_font();
            playless_assets::set_runtime_cjk_fallback_font(owned.clone());

            // Rebuild the pack font stack cleanly so an older CJK face is replaced rather than kept.
            let mut base_faces: Vec<Vec<u8>> = self
                .pack
                .fonts
                .ttf_faces
                .iter()
                .filter(|f| prev_cjk.as_ref().is_none_or(|old| *f != old))
                .cloned()
                .collect();
            if base_faces.is_empty() {
                base_faces.push(playless_assets::DEFAULT_FONT_TTF.to_vec());
            }
            base_faces.push(owned.clone());
            self.pack.fonts.ttf_faces = base_faces.clone();

            self.renderer
                .register_truetype_font(
                    &self.device,
                    &self.queue,
                    playless_render::FontId::DEFAULT,
                    base_faces,
                )
                .map_err(|e| JsValue::from_str(&e))?;

            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        /// Decodes any `symphonia`-supported audio track into a WebAudio PCM `AudioBuffer`
        /// for deterministic playback independent of browser media element codec quirks.
        /// Returns decoded duration in milliseconds.
        pub fn load_music_bytes(
            &mut self,
            bytes: &[u8],
            extension_hint: Option<String>,
        ) -> Result<f64, JsValue> {
            self.stop_music_source();
            let buf = self
                .decode_webaudio_buffer_result(bytes, extension_hint.as_deref())
                .map_err(|e| JsValue::from_str(&e))?;
            let duration_ms = buf.duration() * 1000.0;
            self.music_buffer = Some(buf);
            self.set_duration_ms(duration_ms);
            if self.session.is_playing() && !self.external_audio_clock {
                let raw_sec = self.raw_media_time_sec();
                self.start_music_source_at(raw_sec);
            }
            Ok(duration_ms)
        }

        /// Stops and releases the decoded PCM music track.
        pub fn unload_music(&mut self) {
            self.stop_music_source();
            self.music_buffer = None;
            self.audio_active = false;
        }

        /// Switches whether an external host owns audio output and supplies playback timestamps.
        pub fn set_external_audio_clock(&mut self, external: bool) {
            if self.external_audio_clock == external {
                return;
            }
            self.external_audio_clock = external;
            let mut cal = self.session.calibration();
            cal.audio_latency = if external {
                RealDuration::ZERO
            } else {
                RealDuration::from_secs_f64(self.webaudio_latency_sec)
            };
            self.session.set_calibration(cal);

            if external {
                self.stop_music_source();
                self.reset_hitsound_schedule();
            } else if self.session.is_playing() && self.music_buffer.is_some() {
                let raw_sec = self.raw_media_time_sec();
                self.start_music_source_at(raw_sec);
            }
        }

        /// Registers pre-decoded RGBA8 pixels directly as a chart image texture without image decoding.
        pub fn register_rgba_texture(
            &mut self,
            asset_id: &str,
            width: u32,
            height: u32,
            rgba_bytes: &[u8],
        ) -> Result<(), JsValue> {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| JsValue::from_str("invalid RGBA texture dimensions"))?;
            if rgba_bytes.len() != expected || width == 0 || height == 0 {
                return Err(JsValue::from_str(&format!(
                    "RGBA byte length mismatch: expected {expected} bytes for {width}x{height}, got {}",
                    rgba_bytes.len()
                )));
            }
            let tex = TextureData {
                width,
                height,
                rgba: rgba_bytes.to_vec(),
            };
            let tid = self
                .session
                .mode()
                .config
                .render
                .assets
                .images
                .get(asset_id)
                .map(|&(id, _)| id)
                .unwrap_or_else(|| self.alloc_dynamic_tex());
            self.renderer
                .register_texture(&self.device, &self.queue, TextureId(tid.0), &tex);
            self.session
                .mode_mut()
                .asset_bindings_mut()
                .images
                .insert(asset_id.to_string(), (tid, [width, height]));
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        /// Unregisters a previously registered dynamic asset and frees its GPU or audio resources.
        pub fn unregister_asset(&mut self, asset_id: &str, kind: &str) -> Result<bool, JsValue> {
            let removed = match kind {
                "image" => {
                    if let Some((tid, _)) = self
                        .session
                        .mode_mut()
                        .asset_bindings_mut()
                        .images
                        .remove(asset_id)
                    {
                        self.renderer.unregister_texture(TextureId(tid.0));
                        if tid.0 >= 4000 && tid.0 < 10_000 {
                            self.free_dynamic_tex.push(tid);
                        }
                        true
                    } else {
                        false
                    }
                }
                "font" => {
                    let bindings = self.session.mode_mut().asset_bindings_mut();
                    bindings.font_metrics.remove(asset_id);
                    if let Some(fid) = bindings.fonts.remove(asset_id) {
                        self.renderer
                            .unregister_font(playless_render::FontId(fid.0));
                        if fid.0 >= 400 {
                            self.free_dynamic_font.push(fid);
                        }
                        true
                    } else {
                        false
                    }
                }
                "shader" => {
                    if let Some(sid) = self
                        .session
                        .mode_mut()
                        .asset_bindings_mut()
                        .shaders
                        .remove(asset_id)
                    {
                        self.renderer
                            .unregister_shader(playless_render::ShaderId(sid.0));
                        if sid.0 >= 400 {
                            self.free_dynamic_shader.push(sid);
                        }
                        true
                    } else {
                        false
                    }
                }
                "audio" => {
                    if let Some(slot) = self
                        .session
                        .mode_mut()
                        .judge
                        .custom_hitsound_slots
                        .remove(asset_id)
                    {
                        self.hitsound_buffers.remove(&slot);
                        if slot >= CUSTOM_HITSOUND_BASE + 512 {
                            self.free_dynamic_hitsound.push(slot);
                        }
                        self.reset_hitsound_schedule();
                        true
                    } else {
                        false
                    }
                }
                other => {
                    return Err(JsValue::from_str(&format!(
                        "unsupported asset kind `{other}`"
                    )));
                }
            };
            if removed && !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(removed)
        }

        /// Resets the resource pack to the procedural minimal fallback.
        pub fn reset_respack_minimal(&mut self) -> Result<String, JsValue> {
            let pack = PhigrosResourcePack::minimal_fallback();
            self.apply_respack(pack)?;
            self.render_current()?;
            Ok(self.pack_name.clone())
        }

        /// Incrementally decodes and registers a single chart asset (`image`, `font`, `shader`, or `audio`)
        /// into the active mode's asset bindings without reloading the chart.
        pub fn register_asset_bytes(
            &mut self,
            asset_id: &str,
            kind: &str,
            bytes: &[u8],
            extension_hint: Option<String>,
        ) -> Result<(), JsValue> {
            match kind {
                "image" => {
                    let tex = TextureData::from_image_bytes(bytes)
                        .map_err(|e| JsValue::from_str(&e.0))?;
                    let tid = self
                        .session
                        .mode()
                        .config
                        .render
                        .assets
                        .images
                        .get(asset_id)
                        .map(|&(id, _)| id)
                        .unwrap_or_else(|| self.alloc_dynamic_tex());
                    self.renderer
                        .register_texture(&self.device, &self.queue, TextureId(tid.0), &tex);
                    self.session
                        .mode_mut()
                        .asset_bindings_mut()
                        .images
                        .insert(asset_id.to_string(), (tid, [tex.width, tex.height]));
                }
                "font" => {
                    let fid = self
                        .session
                        .mode()
                        .config
                        .render
                        .assets
                        .fonts
                        .get(asset_id)
                        .copied()
                        .unwrap_or_else(|| self.alloc_dynamic_font());
                    self.renderer
                        .register_truetype_font(
                            &self.device,
                            &self.queue,
                            playless_render::FontId(fid.0),
                            vec![bytes.to_vec()],
                        )
                        .map_err(|e| JsValue::from_str(&e))?;
                    let bindings = self.session.mode_mut().asset_bindings_mut();
                    bindings.fonts.insert(asset_id.to_string(), fid);
                    if let Ok(metrics) =
                        playless_assets::FontMetrics::from_font_bytes(&[bytes.to_vec()])
                    {
                        bindings.font_metrics.insert(asset_id.to_string(), metrics);
                    }
                }
                "shader" => {
                    let wgsl = std::str::from_utf8(bytes)
                        .map_err(|e| JsValue::from_str(&format!("shader UTF-8 error: {e}")))?;
                    let sid = self
                        .session
                        .mode()
                        .config
                        .render
                        .assets
                        .shaders
                        .get(asset_id)
                        .copied()
                        .unwrap_or_else(|| self.alloc_dynamic_shader());
                    self.renderer
                        .register_post_fx_shader(&self.device, playless_render::ShaderId(sid.0), wgsl)
                        .map_err(|e| JsValue::from_str(&e))?;
                    self.session
                        .mode_mut()
                        .asset_bindings_mut()
                        .shaders
                        .insert(asset_id.to_string(), sid);
                }
                "audio" => {
                    let buf = self
                        .decode_webaudio_buffer(bytes, extension_hint.as_deref())
                        .ok_or_else(|| JsValue::from_str("failed to decode audio asset"))?;
                    let slot = self
                        .session
                        .mode()
                        .judge
                        .custom_hitsound_slots
                        .get(asset_id)
                        .copied()
                        .unwrap_or_else(|| self.alloc_dynamic_hitsound());
                    self.hitsound_buffers.insert(slot, buf);
                    self.session
                        .mode_mut()
                        .judge
                        .custom_hitsound_slots
                        .insert(asset_id.to_string(), slot);
                }
                other => {
                    return Err(JsValue::from_str(&format!(
                        "unsupported asset kind `{other}`"
                    )));
                }
            }
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        pub fn bundle_audio_name(&self) -> Option<String> {
            self.bundle_audio.as_ref().map(|(name, _)| name.clone())
        }

        pub fn take_bundle_audio_bytes(&mut self) -> Option<Vec<u8>> {
            self.bundle_audio.take().map(|(_, bytes)| bytes)
        }

        /// Applies a JSON-serialized `PzcPatch` atomically while preserving uploaded GPU assets.
        pub fn apply_patch(&mut self, patch_json: &str) -> Result<String, JsValue> {
            let patch: PzcPatch = serde_json::from_str(patch_json)
                .map_err(|e| JsValue::from_str(&format!("invalid patch JSON: {e}")))?;
            let report = self
                .session
                .mode_mut()
                .apply_patch(&patch)
                .map_err(|d| {
                    JsValue::from_str(
                        &serde_json::to_string(&d).unwrap_or_else(|_| d.to_string()),
                    )
                })?;
            self.reset_hitsound_schedule();
            if !self.session.is_playing() {
                self.render_current()?;
            }
            serde_json::to_string(&report).map_err(|e| JsValue::from_str(&e.to_string()))
        }

        /// Replaces the active chart JSON while preserving uploaded GPU asset bindings.
        pub fn replace_chart_json(&mut self, chart_json: &str) -> Result<String, JsValue> {
            let compiled = compile_project_str(chart_json).map_err(|d| {
                JsValue::from_str(&serde_json::to_string(&d).unwrap_or_else(|_| d.to_string()))
            })?;
            self.session.mode_mut().update_compiled(compiled);
            self.reset_hitsound_schedule();
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(self.telemetry_json())
        }

        /// Validates a `pzc/1` JSON string against `PhigrosPzcSchema` without mutating state.
        /// Returns a JSON array of `Diagnostic` objects.
        pub fn validate_chart_json(&self, chart_json: &str) -> String {
            let diags = validate_project_str(chart_json, &PhigrosPzcSchema);
            serde_json::to_string(&diags).unwrap_or_else(|_| "[]".to_string())
        }

        pub fn set_overlay_options(&mut self, options_json: &str) -> Result<(), JsValue> {
            let opts: OverlayOptions = serde_json::from_str(options_json)
                .map_err(|e| JsValue::from_str(&format!("invalid overlay options: {e}")))?;
            self.overlay_options = opts;
            if !self.session.is_playing() {
                self.render_current()?;
            }
            Ok(())
        }

        /// Performs spatial hit-testing at physical pixel coordinates `(screen_x, screen_y)`.
        /// Returns serialized `SceneHit` JSON or `"null"`.
        pub fn hit_test_json(&self, screen_x: f32, screen_y: f32) -> String {
            let ctx = EvalContext {
                music_time: self.session.render_time(),
                viewport: self.viewport(),
            };
            let hit = self.session.mode().hit_test([screen_x, screen_y], &ctx);
            serde_json::to_string(&hit).unwrap_or_else(|_| "null".to_string())
        }

        /// Returns a serialized `SceneSnapshot` at `time_ms` (or current render time when omitted).
        pub fn query_scene_json(&self, time_ms: Option<f64>) -> Result<String, JsValue> {
            let music_time = match time_ms {
                Some(ms) => MusicTime::from_secs_f64(ms / 1000.0),
                None => self.session.render_time(),
            };
            let ctx = EvalContext {
                music_time,
                viewport: self.viewport(),
            };
            let snap = self
                .session
                .mode()
                .query_scene(&ctx)
                .map_err(|e| JsValue::from_str(&e))?;
            serde_json::to_string(&snap).map_err(|e| JsValue::from_str(&e.to_string()))
        }

        /// Samples a property channel or variable across a beat/second range.
        pub fn sample_channel_json(&self, request_json: &str) -> Result<String, JsValue> {
            let req: ChannelSampleRequest = serde_json::from_str(request_json)
                .map_err(|e| JsValue::from_str(&format!("invalid channel sample request: {e}")))?;
            let samples = self
                .session
                .mode()
                .sample_channel(&req)
                .map_err(|e| JsValue::from_str(&e))?;
            serde_json::to_string(&samples).map_err(|e| JsValue::from_str(&e.to_string()))
        }

        pub fn play(&mut self) {
            if self.session.is_playing() {
                return;
            }
            self.session.play();
            if !self.external_audio_clock && self.music_buffer.is_some() {
                let raw_sec = self.raw_media_time_sec();
                self.start_music_source_at(raw_sec);
            }
        }

        pub fn pause(&mut self) {
            self.session.pause();
            self.stop_music_source();
            self.reset_hitsound_schedule();
        }

        pub fn seek_ms(&mut self, ms: f64) -> Result<(), JsValue> {
            if !ms.is_finite() {
                return Err(JsValue::from_str("seek target must be finite"));
            }
            let target = MusicTime::from_secs_f64(ms / 1000.0);
            let vp = self.viewport();
            self.session.seek_with_viewport(target, vp);
            self.reset_hitsound_schedule();
            if self.session.is_playing() && !self.external_audio_clock && self.music_buffer.is_some() {
                self.start_music_source_at(ms / 1000.0);
            }
            self.render_current()
        }

        pub fn set_rate(&mut self, rate: f64) {
            if rate.is_finite() && rate > 0.0 {
                let current_sec = self
                    .current_music_source_sec()
                    .unwrap_or_else(|| self.raw_media_time_sec());
                self.session.set_rate(rate.clamp(0.1, 4.0));
                self.reset_hitsound_schedule();
                if self.session.is_playing() && !self.external_audio_clock && self.music_buffer.is_some() {
                    self.start_music_source_at(current_sec);
                }
            }
        }

        pub fn set_loop_range(&mut self, start_ms: f64, end_ms: f64) {
            if start_ms.is_finite() && end_ms.is_finite() && end_ms > start_ms {
                self.loop_range_ms = Some((start_ms, end_ms));
            }
        }

        pub fn clear_loop_range(&mut self) {
            self.loop_range_ms = None;
        }

        pub fn set_autoplay(&mut self, enabled: bool) {
            self.session.mode_mut().set_autoplay(enabled);
            self.reset_hitsound_schedule();
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

        pub fn set_duration_ms(&mut self, duration_ms: f64) {
            if duration_ms.is_finite() && duration_ms > 0.0 {
                self.session
                    .mode_mut()
                    .set_duration_sec(duration_ms / 1000.0);
            }
        }

        pub fn resize(&mut self, physical_width: u32, physical_height: u32, scale_factor: f32) {
            let w = physical_width.max(1);
            let h = physical_height.max(1);
            self.scale_factor = scale_factor.max(0.1);
            if self.config.width != w || self.config.height != h {
                self.config.width = w;
                self.config.height = h;
                self.surface.configure(&self.device, &self.config);
            }
            if !self.session.is_playing() {
                let _ = self.render_current();
            }
        }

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
            if volume.is_finite() {
                let clamped = volume.clamp(0.0, 2.0);
                self.hitsound_volume = clamped;
                self.session.set_hitsound_volume(clamped);
            }
        }

        pub fn set_music_volume(&mut self, volume: f32) {
            if volume.is_finite() {
                let clamped = volume.clamp(0.0, 2.0);
                self.music_volume = clamped;
                self.session.set_music_volume(clamped);
                if let Some(gain) = &self.music_gain {
                    gain.gain().set_value(clamped);
                }
            }
        }

        pub fn push_pointer_event(
            &mut self,
            pointer_id: u32,
            phase: u8,
            pos_px_x: f32,
            pos_px_y: f32,
            host_ms: f64,
        ) {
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
                host_time: HostTime::from_secs_f64(host_ms / 1000.0),
                kind: RawInputKind::Pointer {
                    id: PointerId(pointer_id as u64),
                    phase,
                    pos_px: [pos_px_x, pos_px_y],
                    pos_norm: [pos_px_x / w, pos_px_y / h],
                },
            });
        }

        /// Advances simulation for one animation frame and renders the resulting WebGPU frame.
        pub fn step_frame(
            &mut self,
            host_ms: f64,
            media_ms: Option<f64>,
        ) -> Result<String, JsValue> {
            let now = HostTime::from_secs_f64(host_ms / 1000.0);
            let effective_media_ms = if self.external_audio_clock {
                media_ms
            } else {
                media_ms.or_else(|| self.current_music_source_sec().map(|s| s * 1000.0))
            };
            if let Some(ms) = effective_media_ms {
                self.session
                    .clock_mut()
                    .sync_media_time(now, MusicTime::from_secs_f64(ms / 1000.0));
            }
            if !self.external_audio_clock
                && let Some((start_ms, end_ms)) = self.loop_range_ms
                && self.session.is_playing()
                && self.session.render_time().as_secs_f64() * 1000.0 >= end_ms
            {
                let vp = self.viewport();
                self.session
                    .seek_with_viewport(MusicTime::from_secs_f64(start_ms / 1000.0), vp);
                self.reset_hitsound_schedule();
                if self.music_buffer.is_some() {
                    self.start_music_source_at(start_ms / 1000.0);
                }
            }

            let vp = self.viewport();
            let inputs = std::mem::take(&mut self.pending_inputs);
            let out = self.session.tick(now, &inputs, vp);
            if !self.external_audio_clock {
                self.schedule_autoplay_hitsounds(out.snapshot.audio_time, out.snapshot.playback_rate);
            }
            self.submit_packet_with_overlay(self.session.render_time(), vp)?;
            Ok(self.telemetry_json())
        }

        /// Stateless random-access evaluation and WebGPU render at `time_ms`.
        pub fn render_at(&mut self, time_ms: f64) -> Result<(), JsValue> {
            let target = MusicTime::from_secs_f64(time_ms / 1000.0);
            let vp = self.viewport();
            self.session.evaluate_offline(target, vp);
            self.submit_packet_with_overlay(target, vp)
        }

        pub fn telemetry_json(&self) -> String {
            let mode = self.session.mode();
            let time_ns = self.session.render_time().as_nanos();
            let time_sec = time_ns as f64 * 1e-9;
            let beat = mode.compiled.timeline.beat_at_ns(time_ns);
            let bpm = mode.timeline().tempo_map().bpm_at_beat(
                mode.timeline()
                    .beat_at(self.session.render_time(), Continuity::Right),
            );
            let res = mode.judge.play_result();
            let meta = &mode.compiled.project.meta;
            let dto = PzcTelemetryDto {
                phase: self.session.phase().as_str(),
                time_ms: time_sec * 1000.0,
                duration_ms: mode.duration_sec * 1000.0,
                beat,
                bpm,
                playing: self.session.is_playing(),
                rate: self.session.rate(),
                autoplay: mode.config.autoplay,
                score: mode.base_score(),
                chart_score: mode.chart_score(),
                accuracy: res.accuracy,
                combo: mode.judge.combo,
                max_combo: mode.judge.max_combo,
                perfect: res.perfect,
                good: res.good,
                bad: res.bad,
                miss: res.miss,
                title: meta.title.as_deref().unwrap_or(""),
                artist: meta.artist.as_deref().unwrap_or(""),
                level: meta.level.as_deref().unwrap_or(""),
                pack_name: &self.pack_name,
                node_count: mode.compiled.nodes.len(),
                diagnostic_count: mode.compiled.diagnostics.len(),
            };
            serde_json::to_string(&dto).unwrap_or_else(|_| "{}".to_string())
        }

        fn viewport(&self) -> ViewportMetrics {
            ViewportMetrics {
                physical_px: [self.config.width.max(1), self.config.height.max(1)],
                logical_px: [
                    self.config.width.max(1) as f32 / self.scale_factor,
                    self.config.height.max(1) as f32 / self.scale_factor,
                ],
                scale_factor: self.scale_factor,
                safe_area_px: self.safe_area,
            }
        }

        fn alloc_dynamic_tex(&mut self) -> DrawTextureId {
            if let Some(id) = self.free_dynamic_tex.pop() {
                return id;
            }
            let id = DrawTextureId(self.next_dynamic_tex);
            self.next_dynamic_tex = self.next_dynamic_tex.saturating_add(1);
            id
        }

        fn alloc_dynamic_font(&mut self) -> FontId {
            if let Some(id) = self.free_dynamic_font.pop() {
                return id;
            }
            let id = FontId(self.next_dynamic_font);
            self.next_dynamic_font = self.next_dynamic_font.saturating_add(1);
            id
        }

        fn alloc_dynamic_shader(&mut self) -> ShaderId {
            if let Some(id) = self.free_dynamic_shader.pop() {
                return id;
            }
            let id = ShaderId(self.next_dynamic_shader);
            self.next_dynamic_shader = self.next_dynamic_shader.saturating_add(1);
            id
        }

        fn alloc_dynamic_hitsound(&mut self) -> u32 {
            if let Some(id) = self.free_dynamic_hitsound.pop() {
                return id;
            }
            let id = self.next_dynamic_hitsound;
            self.next_dynamic_hitsound = self.next_dynamic_hitsound.saturating_add(1);
            id
        }

        fn raw_media_time_sec(&self) -> f64 {
            let rate = self.session.rate().clamp(0.1, 4.0);
            let cal = self.session.calibration();
            let offset_ns = cal.render_time_at_rate(MusicTime::ZERO, rate).as_nanos();
            let render_ns = self.session.render_time().as_nanos();
            (render_ns.saturating_sub(offset_ns)) as f64 * 1e-9
        }

        fn release_mode_dynamic_assets(&mut self) {
            self.unload_music();
            self.reset_hitsound_schedule();
            self.loop_range_ms = None;

            let bindings = &self.session.mode().config.render.assets;
            let tex_ids: Vec<DrawTextureId> = bindings.images.values().map(|&(id, _)| id).collect();
            let font_ids: Vec<FontId> = bindings.fonts.values().copied().collect();
            let shader_ids: Vec<ShaderId> = bindings.shaders.values().copied().collect();
            for tid in tex_ids {
                self.renderer.unregister_texture(TextureId(tid.0));
            }
            for fid in font_ids {
                self.renderer.unregister_font(playless_render::FontId(fid.0));
            }
            for sid in shader_ids {
                self.renderer.unregister_shader(playless_render::ShaderId(sid.0));
            }
            self.hitsound_buffers
                .retain(|&slot, _| slot < CUSTOM_HITSOUND_BASE);
            self.free_dynamic_tex.clear();
            self.free_dynamic_font.clear();
            self.free_dynamic_shader.clear();
            self.free_dynamic_hitsound.clear();
            self.next_dynamic_tex = 4000;
            self.next_dynamic_font = 400;
            self.next_dynamic_shader = 400;
            self.next_dynamic_hitsound = CUSTOM_HITSOUND_BASE + 512;
        }

        fn replace_session_mode(&mut self, new_mode: PhigrosMode) {
            self.stop_music_source();
            self.reset_hitsound_schedule();
            self.loop_range_ms = None;
            let rate = self.session.rate();
            self.session.replace_mode(new_mode);
            self.session.set_rate(rate);
            self.pending_inputs.clear();
        }

        fn apply_respack(&mut self, pack: PhigrosResourcePack) -> Result<(), JsValue> {
            {
                let mut sink = WebRespackSink {
                    device: &self.device,
                    queue: &self.queue,
                    renderer: &mut self.renderer,
                };
                apply_resource_pack(&pack, &mut sink).map_err(|e| JsValue::from_str(&e))?;
            }
            self.session.mode_mut().config.render.skin = pack.skin_metrics();
            self.pack_name = pack.meta.name.clone();
            self.pack = pack;
            self.rebuild_pack_hitsounds();
            Ok(())
        }

        fn render_current(&mut self) -> Result<(), JsValue> {
            let t = self.session.render_time();
            let vp = self.viewport();
            self.submit_packet_with_overlay(t, vp)
        }

        fn submit_packet_with_overlay(
            &mut self,
            music_time: MusicTime,
            vp: ViewportMetrics,
        ) -> Result<(), JsValue> {
            let mut packet = FramePacket::default();
            let ctx = EvalContext {
                music_time,
                viewport: vp,
            };
            self.session.mode().build_frame(&ctx, &mut packet);
            if self.has_active_overlay() {
                self.session
                    .mode()
                    .build_overlay(&ctx, &self.overlay_options, &mut packet);
            }
            packet.sort_layers();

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
            let scene = RenderScene::from_frame_packet(&packet);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("playless_pzc_web_encoder"),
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
            Ok(())
        }

        fn has_active_overlay(&self) -> bool {
            let o = &self.overlay_options;
            o.show_anchors
                || o.show_hit_regions
                || o.show_gates
                || o.show_safe_frame
                || o.show_bounds
                || !o.selected_ids.is_empty()
                || o.hovered_id.is_some()
        }

        fn audio_output_latency_sec(context: &AudioContext) -> f64 {
            let base = js_sys::Reflect::get(context.as_ref(), &JsValue::from_str("baseLatency"))
                .ok()
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.0);
            let output =
                js_sys::Reflect::get(context.as_ref(), &JsValue::from_str("outputLatency"))
                    .ok()
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(0.0);
            (base + output).clamp(0.0, 0.5)
        }

        fn decode_webaudio_buffer_result(
            &self,
            bytes: &[u8],
            ext: Option<&str>,
        ) -> Result<web_sys::AudioBuffer, String> {
            let context = self
                .audio_context
                .as_ref()
                .ok_or_else(|| "WebAudio AudioContext is unavailable".to_string())?;
            let target_rate = context.sample_rate().round().clamp(8000.0, 192000.0) as u32;
            let pcm = decode_bytes(bytes.to_vec(), ext, Some(target_rate))
                .map_err(|e| format!("audio decode failed: {e}"))?;
            let channels = pcm.channels.max(1) as u32;
            let frames = pcm.frame_count() as u32;
            if frames == 0 {
                return Err("decoded audio buffer is empty".to_string());
            }
            let buf = context
                .create_buffer(channels, frames, pcm.sample_rate as f32)
                .map_err(|_| "failed to allocate WebAudio AudioBuffer".to_string())?;
            let ch = channels as usize;
            let mut channel_data = vec![0.0_f32; frames as usize];
            for c in 0..ch {
                for f in 0..frames as usize {
                    channel_data[f] = pcm.samples[f * ch + c];
                }
                let _ = buf.copy_to_channel(&channel_data, c as i32);
            }
            Ok(buf)
        }

        fn decode_webaudio_buffer(
            &self,
            bytes: &[u8],
            ext: Option<&str>,
        ) -> Option<web_sys::AudioBuffer> {
            self.decode_webaudio_buffer_result(bytes, ext).ok()
        }

        fn rebuild_pack_hitsounds(&mut self) {
            let entries = [
                (0_u32, &self.pack.hitsounds.tap),
                (1_u32, &self.pack.hitsounds.drag),
                (2_u32, &self.pack.hitsounds.flick),
            ];
            for (slot, (name, bytes)) in entries {
                let ext = std::path::Path::new(name)
                    .extension()
                    .and_then(|e| e.to_str());
                if let Some(buf) = self.decode_webaudio_buffer(bytes, ext) {
                    self.hitsound_buffers.insert(slot, buf);
                }
            }
        }

        fn stop_music_source(&mut self) {
            if let Some(src) = self.music_source.take() {
                let node: &web_sys::AudioScheduledSourceNode = src.as_ref();
                let _ = node.stop();
                let _ = src.disconnect();
            }
            if let Some(gain) = self.music_gain.take() {
                let _ = gain.disconnect();
            }
            self.music_started_running = false;
        }

        fn start_music_source_at(&mut self, offset_sec: f64) {
            self.stop_music_source();
            if !offset_sec.is_finite() {
                return;
            }
            let (Some(context), Some(buffer)) =
                (self.audio_context.as_ref(), self.music_buffer.as_ref())
            else {
                return;
            };
            let _ = context.resume();
            let duration = buffer.duration();
            if offset_sec >= duration {
                return;
            }
            let Ok(source) = context.create_buffer_source() else {
                return;
            };
            let Ok(gain) = context.create_gain() else {
                return;
            };
            source.set_buffer(Some(buffer));
            let rate = self.session.rate().clamp(0.1, 4.0);
            source.playback_rate().set_value(rate as f32);
            gain.gain().set_value(self.music_volume.clamp(0.0, 2.0));
            if source.connect_with_audio_node(&gain).is_err()
                || gain.connect_with_audio_node(&context.destination()).is_err()
            {
                let _ = source.disconnect();
                let _ = gain.disconnect();
                return;
            }
            let ctx_now = context.current_time();
            let clamped_offset = offset_sec.max(0.0);
            let delay_sec = if offset_sec < 0.0 {
                (-offset_sec) / rate
            } else {
                0.0
            };
            let start_res = source.start_with_when_and_grain_offset(
                ctx_now + delay_sec,
                clamped_offset,
            );
            if start_res.is_ok() {
                self.music_start_ctx_sec = ctx_now + delay_sec;
                self.music_start_offset_sec = clamped_offset;
                self.music_started_running =
                    context.state() == web_sys::AudioContextState::Running;
                self.music_source = Some(source);
                self.music_gain = Some(gain);
                self.audio_active = true;
            } else {
                let _ = source.disconnect();
                let _ = gain.disconnect();
            }
        }

        fn current_music_source_sec(&self) -> Option<f64> {
            if !self.session.is_playing() || self.music_source.is_none() {
                return None;
            }
            let context = self.audio_context.as_ref()?;
            if context.state() != web_sys::AudioContextState::Running {
                return None;
            }
            let ctx_now = context.current_time();
            if !self.music_started_running && ctx_now == 0.0 {
                return None;
            }
            let elapsed = ctx_now - self.music_start_ctx_sec;
            let rate = self.session.rate().clamp(0.1, 4.0);
            Some(self.music_start_offset_sec + elapsed * rate)
        }

        fn reset_hitsound_schedule(&mut self) {
            for (_, src) in self.scheduled_hitsounds.drain(..) {
                let node: &web_sys::AudioScheduledSourceNode = src.as_ref();
                let _ = node.stop();
            }
            self.hitsound_schedule_audio_cursor = None;
            self.hitsound_schedule_valid = false;
        }

        fn schedule_autoplay_hitsounds(&mut self, raw_audio: MusicTime, rate: f64) {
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
            let rate = rate.max(0.05);
            let ctx_now = context.current_time();
            let lookahead = RealDuration::from_millis(250).scale_f64(rate);
            let horizon = MusicTime(raw_audio.0 + lookahead.0);
            let start = match self.hitsound_schedule_audio_cursor {
                Some(prev) if self.hitsound_schedule_valid && horizon >= prev => prev,
                _ => {
                    self.reset_hitsound_schedule();
                    MusicTime(raw_audio.0.saturating_sub(1))
                }
            };
            let mut triggers = Vec::new();
            self.session
                .collect_autoplay_hitsounds(start, horizon, &mut triggers);
            self.hitsound_schedule_audio_cursor = Some(horizon);
            self.hitsound_schedule_valid = true;
            self.scheduled_hitsounds.retain(|(end, _)| *end > ctx_now);

            for trigger in triggers {
                if let AudioTrigger::PlayHitsound {
                    id,
                    gain,
                    at_music_time: Some(t),
                } = trigger
                {
                    let delay_real = (t.0 - raw_audio.0) as f64 / 1e9 / rate;
                    let when = (ctx_now + delay_real).max(ctx_now);
                    let scaled_gain = (gain * self.hitsound_volume).clamp(0.0, 2.0);
                    if scaled_gain <= 0.0 {
                        continue;
                    }
                    let Some(buffer) = self.hitsound_buffers.get(&id) else {
                        continue;
                    };
                    let Ok(source) = context.create_buffer_source() else {
                        continue;
                    };
                    source.set_buffer(Some(buffer));
                    let Ok(gain_node) = context.create_gain() else {
                        continue;
                    };
                    gain_node.gain().set_value(scaled_gain);
                    if source.connect_with_audio_node(&gain_node).is_err()
                        || gain_node
                            .connect_with_audio_node(&context.destination())
                            .is_err()
                    {
                        continue;
                    }
                    if source.start_with_when(when).is_ok() {
                        self.scheduled_hitsounds
                            .push((when + buffer.duration(), source));
                    }
                }
            }
        }
    }

    async fn init_pzc_webgpu(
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

        let report_json = AdapterReport::from_adapter(&adapter, format).to_json_string();
        let limits = webgpu_safe_limits(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("playless_pzc_web_device"),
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
}

#[cfg(target_arch = "wasm32")]
pub use pzc_web_impl::PlaylessPzcRuntime;
