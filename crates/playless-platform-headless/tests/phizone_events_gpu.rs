use std::path::Path;

use playless_core::MusicTime;
use playless_draw::{FontId, FramePacket, ShaderId, TextureId};
use playless_mode_api::{EvalContext, GameMode, StepContext, ViewportMetrics};
use playless_mode_phigros::pzc::PhizoneBundle;
use playless_mode_phigros::{
    PhigrosConfig, PhigrosMode, PzcAssetSink, apply_pzc_bundle_assets,
};
use playless_platform_headless::HeadlessRenderer;
use playless_render::RenderScene;

struct HeadlessSink<'a>(&'a mut HeadlessRenderer);

impl PzcAssetSink for HeadlessSink<'_> {
    fn register_texture(&mut self, id: TextureId, data: &playless_assets::TextureData) {
        self.0
            .register_texture(playless_render::TextureId(id.0), data);
    }

    fn register_truetype_font(
        &mut self,
        id: FontId,
        font_files: Vec<Vec<u8>>,
    ) -> Result<(), String> {
        self.0
            .register_truetype_font(playless_render::FontId(id.0), font_files)
    }

    fn register_shader(&mut self, id: ShaderId, fragment_wgsl: &str) -> Result<(), String> {
        self.0
            .register_shader(playless_render::ShaderId(id.0), fragment_wgsl)
            .map(|_| ())
    }
}

fn rgba_at(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * w + x) * 4) as usize;
    [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
}

#[test]
fn events_pzp_gpu_readback_matches_spec_checkpoints() {
    let chart_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("playless-pzc")
        .join("fixtures")
        .join("events.json");
    assert!(
        chart_path.exists(),
        "missing PZC events fixture at {}",
        chart_path.display()
    );

    let mut bundle = PhizoneBundle::from_path(
        &chart_path,
        playless_mode_phigros::pzc::BundleLimits::default(),
        false,
    )
    .expect("load events.json fixture");
    // Provide minimal in-memory audio placeholder for the declared `pulse.wav` asset.
    bundle
        .files
        .entry("pulse.wav".to_string())
        .or_insert_with(|| b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\xbb\x00\x00\x00w\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00".to_vec());
    let mut cfg = PhigrosConfig {
        autoplay: true,
        ..Default::default()
    };
    // Spec checkpoint: transparent background, cyan bar in center, corners transparent [0,0,0,0].
    cfg.render.clear_color = [0.0, 0.0, 0.0, 0.0];
    cfg.render.hide_default_hud = true;

    let mut mode = PhigrosMode::from_bundle(&bundle, cfg).expect("compile events.pzp");
    let mut renderer = HeadlessRenderer::new().expect("headless wgpu renderer");
    let report = {
        let mut sink = HeadlessSink(&mut renderer);
        apply_pzc_bundle_assets(&bundle, &mut mode, &mut sink)
    };
    assert_eq!(
        report.shaders_loaded, 2,
        "grayscale.wgsl and flash.wgsl must load: {:?}",
        report.warnings
    );
    assert!(
        report.warnings.is_empty(),
        "unexpected asset warnings: {:?}",
        report.warnings
    );

    let w = 800_u32;
    let h = 450_u32;
    let bar_x = w / 4;
    let bar_y = h / 2;
    let vp = ViewportMetrics::from_physical(w, h);
    let mut packet = FramePacket::default();

    let mut step_and_render =
        |mode: &mut PhigrosMode, renderer: &mut HeadlessRenderer, sec: f64| -> Vec<u8> {
            let t = MusicTime::from_secs_f64(sec);
            mode.step(
                &StepContext {
                    music_time: t,
                    judge_time: t,
                    playback_rate: 1.0,
                    viewport: vp,
                },
                &[],
            );
            mode.build_frame(
                &EvalContext {
                    music_time: t,
                    viewport: vp,
                },
                &mut packet,
            );
            let scene = RenderScene::from_frame_packet(&packet);
            renderer
                .render_scene_rgba(&scene, w, h)
                .expect("gpu render")
        };

    // 1.0s: beat 2 point event -> count=1, grayscale + flash amount=1 -> red [255, 0, 0, 255]
    let px_100 = step_and_render(&mut mode, &mut renderer, 1.0);
    let center_100 = rgba_at(&px_100, w, bar_x, bar_y);
    let corner_100 = rgba_at(&px_100, w, 0, 0);
    assert_eq!(
        corner_100,
        [0, 0, 0, 0],
        "corner at 1.0s must remain transparent"
    );
    assert!(
        center_100[0] >= 253 && center_100[1] <= 2 && center_100[2] <= 2 && center_100[3] == 255,
        "1.0s bar expected ~[255,0,0,255], got {center_100:?}"
    );

    // 2.0s: Tap auto-hit -> Perfect -> chartScore = 1,005,000, flash signal fires again!
    let _ = step_and_render(&mut mode, &mut renderer, 2.0);
    assert_eq!(mode.chart_score(), 1_005_000);

    // 2.125s: grayscale inactive (>1.5s), flash amount=0.5 on cyan -> ~[127/128, 127/128, 127/128, 255]
    // Sample bar at (w/4, h/2) away from the zIndex=2 hit-effect splash centered at (w/2, h/2).
    let px_2125 = step_and_render(&mut mode, &mut renderer, 2.125);
    let center_2125 = rgba_at(&px_2125, w, bar_x, bar_y);
    let corner_2125 = rgba_at(&px_2125, w, 0, 0);
    assert_eq!(
        corner_2125,
        [0, 0, 0, 0],
        "corner at 2.125s must remain transparent"
    );
    assert!(
        (center_2125[0] as i32 - 127).abs() <= 2
            && (center_2125[1] as i32 - 127).abs() <= 2
            && (center_2125[2] as i32 - 127).abs() <= 2
            && center_2125[3] == 255,
        "2.125s bar expected ~[127,127,127,255], got {center_2125:?}"
    );

    // 2.25s: flash ended -> restored pure cyan [0, 255, 255, 255]
    let px_225 = step_and_render(&mut mode, &mut renderer, 2.25);
    let center_225 = rgba_at(&px_225, w, bar_x, bar_y);
    let corner_225 = rgba_at(&px_225, w, 0, 0);
    assert_eq!(
        corner_225,
        [0, 0, 0, 0],
        "corner at 2.25s must remain transparent"
    );
    assert!(
        center_225[0] <= 2 && center_225[1] >= 253 && center_225[2] >= 253 && center_225[3] == 255,
        "2.25s bar expected ~[0,255,255,255], got {center_225:?}"
    );

    // Custom shader disabled (bypass): at 2.125s cyan remains untouched, score & signal count unaffected!
    mode.config.render.disable_custom_shaders = true;
    let px_bypass = step_and_render(&mut mode, &mut renderer, 2.125);
    let center_bypass = rgba_at(&px_bypass, w, bar_x, bar_y);
    assert!(
        center_bypass[0] <= 2
            && center_bypass[1] >= 253
            && center_bypass[2] >= 253
            && center_bypass[3] == 255,
        "bypass at 2.125s expected cyan [0,255,255,255], got {center_bypass:?}"
    );
    assert_eq!(mode.chart_score(), 1_005_000);
}
