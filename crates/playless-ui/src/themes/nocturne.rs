use super::super::*;
use super::{CountdownView, MenuView, UiTheme, format_score};
use playless_draw::{ActionRegion, FontId, TextAlign, TextDraw};

const WHITE: Color = [0.97, 0.98, 1., 1.];
const FAINT: Color = [0.68, 0.73, 0.81, 1.];
const MINT: Color = [0.44, 1., 0.85, 1.];
const INK: Color = [0.035, 0.052, 0.098, 1.];
const RULE: Color = [0.74, 0.87, 1., 0.19];
const COLORS: [Color; 4] = [
    MINT,
    [0.58, 0.77, 1., 1.],
    [1., 0.76, 0.45, 1.],
    [1., 0.53, 0.65, 1.],
];

pub(crate) struct NocturneTheme;

impl UiTheme for NocturneTheme {
    fn clear_color(&self, _view: &MenuView<'_>) -> Color {
        INK
    }

    fn paint_menu(&self, out: &mut FramePacket, view: &MenuView<'_>) -> Dial {
        layout(out, view)
    }

    fn paint_countdown(&self, out: &mut FramePacket, view: CountdownView) {
        countdown(out, view.ms, view.elapsed);
    }

    fn compose_enter(&self, dst: &mut FramePacket, src: &FramePacket, open: f32) {
        fade(dst, src, open);
    }

    fn compose_scrub(&self, dst: &mut FramePacket, src: &FramePacket, open: f32) {
        compose(dst, src, open);
    }

    fn compose_exit(&self, dst: &mut FramePacket, src: &FramePacket, elapsed: f32) {
        fade(dst, src, 1. - ease(elapsed, 0., 0.19));
    }
}

fn text(
    out: &mut FramePacket,
    pos: [f32; 2],
    size: f32,
    width: f32,
    align: TextAlign,
    color: Color,
    value: impl Into<String>,
) {
    let mut run = TextDraw::new(pos, size, color, align, value);
    run.font = FontId::NOCTURNE_UI;
    run.max_width = Some(width);
    out.push_text(UI_LAYER, Z + 7, run);
}

fn fade(dst: &mut FramePacket, src: &FramePacket, alpha: f32) {
    let [w, h] = dst.resolution;
    rect(
        dst,
        Z,
        [w / 2., h / 2.],
        [w, h],
        [INK[0], INK[1], INK[2], alpha],
    );
    compose(dst, src, alpha);
}

fn compose(dst: &mut FramePacket, src: &FramePacket, alpha: f32) {
    for layer in &src.layers {
        if layer.sort_key < Z {
            continue;
        }
        let mut layer = layer.clone();
        layer.clip_rect = None;
        for q in &mut layer.quads {
            q.color[3] *= alpha;
        }
        for t in &mut layer.texts {
            t.color[3] *= alpha;
        }
        for m in &mut layer.meshes {
            for v in &mut m.vertices {
                v.color[3] *= alpha;
            }
        }
        // Above both the chart and the countdown on exit.
        layer.sort_key += 2;
        layer.layer_id = UI_LAYER;
        dst.layers.push(layer);
    }
}

fn background(
    out: &mut FramePacket,
    center: [f32; 2],
    radius: f32,
    art: Option<(TextureId, f32)>,
    motion: &Motion,
    scrub: f32,
) {
    let menu_alpha = (1. - scrub).clamp(0., 1.);
    let [w, h] = out.resolution;
    if scrub > 0.001 && menu_alpha > 0.004 {
        rect(
            out,
            Z,
            [w * 0.5, h * 0.5],
            [w, h],
            [INK[0], INK[1], INK[2], menu_alpha],
        );
    }
    if menu_alpha <= 0.004 {
        return;
    }
    if let Some((id, aspect)) = art {
        let width = w.max(h * aspect);
        out.push_quad(
            UI_LAYER,
            Z,
            QuadDraw::textured(
                id,
                [w * 0.5, h * 0.5],
                [width, width / aspect],
                0.,
                [0., 0., 1., 1.],
                [0.55, 0.65, 0.85, 0.16 * menu_alpha],
                BlendMode::Alpha,
            ),
        );
    }
    let mut m = mesh();
    ring(
        &mut m,
        center,
        [0., radius * 2.6],
        [
            [0.07, 0.77, 0.82, 0.42 * menu_alpha],
            [0.02, 0.25, 0.44, 0.],
        ],
        1.,
    );
    ring(
        &mut m,
        [w * 0.87, h * 1.16],
        [0., w.max(h) * 0.79],
        [[0.43, 0.29, 0.9, 0.34 * menu_alpha], [0.19, 0.1, 0.4, 0.]],
        1.,
    );
    // Flowing strands trace the track envelope, offset by a slow travelling phase.
    let drift = motion.elapsed * 0.84;
    let opening = motion.at(0., 0.62) * menu_alpha;
    for n in 0..22 {
        let k = n as f32 / 21.;
        for i in 0..=160 {
            let t = i as f32 / 160.;
            let energy = motion.wave.get(i.min(159)).copied().unwrap_or(0.45);
            let angle = t * 8.3 + k * 1.9 - drift;
            let y = center[1]
                + radius
                    * (angle.cos() * (0.5 + 0.14 * energy) + k * 0.76 - 0.38
                        + 0.13 * (k * 4.3 + drift * 1.35 + t * 11.).sin());
            let color = [
                0.42 + 0.32 * t,
                0.97 - 0.36 * t,
                1.,
                0.16 * opening * (1. - t).powi(2),
            ];
            strip(
                &mut m,
                vertex([t * w, y], color),
                vertex([t * w, y + (radius * 0.005).max(1.)], color),
                i != 0,
            );
        }
    }
    out.push_mesh(UI_LAYER, Z + 1, m);
}

fn record(out: &mut FramePacket, center: [f32; 2], r: f32, progress: f32, menu: &MenuView) {
    let data = menu.data;
    let motion = &menu.motion;
    let finished = motion.finished;
    let scrub = menu.scrub;
    let menu_alpha = (1. - scrub).clamp(0., 1.);
    let [x, y] = center;
    let mut m = mesh();
    ring(
        &mut m,
        center,
        [0., r],
        [
            [0.10, 0.16, 0.25, 1. - 0.06 * scrub],
            [INK[0], INK[1], INK[2], 1. - 0.08 * scrub],
        ],
        1.,
    );
    for i in 0..12 {
        let radius = (0.66 + i as f32 * 0.022) * r;
        ring(
            &mut m,
            center,
            [radius, radius + (r * 0.006).max(1.05)],
            [[0.4, 0.71, 0.81, 0.18]; 2],
            1.,
        );
    }
    if menu_alpha > 0.004 {
        for i in 0..160 {
            let a = TAU * i as f32 / 160. - FRAC_PI_2;
            let (s, c) = a.sin_cos();
            let reveal = motion.at(0.09 + i as f32 * 0.002, 0.32);
            let (start, end, t, base_col, tip_col) = if motion.live_spectrum {
                let level = motion.wave.get(i).copied().unwrap_or(0.0);
                let start = r * 1.052;
                let end = start + r * (0.018 + 0.195 * level) * reveal;
                let t = (r * 0.006).max(0.75);
                let base_col = [
                    0.38 + 0.24 * s,
                    0.78 + 0.14 * c,
                    0.96,
                    (0.36 + 0.28 * level) * menu_alpha,
                ];
                let tip_col = [
                    0.44 + 0.36 * level,
                    0.94 + 0.06 * level,
                    0.92 + 0.08 * level,
                    (0.52 + 0.44 * level) * menu_alpha,
                ];
                (start, end, t, base_col, tip_col)
            } else {
                let start = r * 1.055;
                let level = motion
                    .wave
                    .get(i)
                    .copied()
                    .unwrap_or(0.30 + 0.20 * (a * 6.).cos());
                let breath = 0.84 + 0.16 * (a * 4. - motion.elapsed * 3.4).cos();
                let end = start + r * (0.028 + 0.175 * level * breath) * reveal;
                let t = (r * 0.0055).max(0.55);
                let col = [0.45 + 0.32 * s, 0.82 + 0.15 * c, 0.97, 0.56 * menu_alpha];
                (start, end, t, col, col)
            };
            for (j, (f, color)) in [(start, base_col), (end, tip_col)].into_iter().enumerate() {
                let dx = x + c * f;
                let dy = y + s * f;
                strip(
                    &mut m,
                    vertex([dx - s * t, dy + c * t], color),
                    vertex([dx + s * t, dy - c * t], color),
                    j == 1,
                );
            }
        }
    }
    ring(&mut m, center, [r * 0.97, r], [RULE; 2], 1.);
    ring(&mut m, center, [r * 0.97, r], [MINT; 2], progress);
    let (s, c) = (TAU * progress - FRAC_PI_2).sin_cos();
    if !finished && menu.seekable {
        let knob = [x + c * r * 0.985, y + s * r * 0.985];
        let base_kr = r * 0.047;
        let kr = base_kr + (r * 0.060 - base_kr) * scrub;
        if scrub > 0.01 {
            ring(
                &mut m,
                knob,
                [kr, r * 0.084],
                [[MINT[0], MINT[1], MINT[2], 0.38 * scrub]; 2],
                1.,
            );
        }
        ring(&mut m, knob, [0., kr], [WHITE; 2], 1.);
    }
    ring(
        &mut m,
        center,
        [0., r * 0.63],
        [[0.23, 0.32, 0.60, 1.], [0.09, 0.17, 0.25, 1.]],
        1.,
    );
    out.push_mesh(UI_LAYER, Z + 2, m);
    if let Some((id, aspect)) = data.artwork {
        let mut cover = mesh();
        cover.texture = id;
        let w = aspect.max(1.);
        let h = 1. / aspect.min(1.);
        let tint = if finished { 0.32 } else { 0.67 - 0.41 * scrub };
        let color = [tint, tint, tint, 1.];
        for i in 0..=128 {
            let (s, c) = (TAU * i as f32 / 128.).sin_cos();
            strip(
                &mut cover,
                vertex(center, color),
                MeshVertex {
                    pos: [x + c * r * 0.63, y + s * r * 0.63],
                    uv: [0.5 + 0.5 * c / w, 0.5 + 0.5 * s / h],
                    color,
                },
                i != 0,
            );
        }
        out.push_mesh(UI_LAYER, Z + 3, cover);
    }
    if finished {
        if let Some((id, aspect)) = data.grade_image {
            let appear = motion.at(0.11, 0.42);
            let settle = motion.at(0.33, 0.30);
            let side = r * 1.14 * (1.35 - 0.41 * appear + 0.06 * settle);
            out.push_quad(
                UI_LAYER,
                Z + 4,
                QuadDraw::textured(
                    id,
                    center,
                    [side * aspect.min(1.), side / aspect.max(1.)],
                    0.,
                    [0., 0., 1., 1.],
                    [1., 1., 1., appear],
                    BlendMode::Alpha,
                ),
            );
        } else {
            let mut badge = mesh();
            for i in 0..=16 {
                let a = i as f32 * TAU / 16.;
                let l = if i % 2 == 0 { 0.44 } else { 0.18 };
                strip(
                    &mut badge,
                    vertex(center, WHITE),
                    vertex([x + a.sin() * r * l, y - a.cos() * r * l], MINT),
                    i != 0,
                );
            }
            out.push_mesh(UI_LAYER, Z + 4, badge);
        }
    } else {
        let pause_alpha = (1. - scrub * 1.6).clamp(0., 1.);
        if pause_alpha > 0.004 {
            let pause_scale = 1. - 0.15 * scrub;
            for (i, dx) in [-0.108, 0.108].into_iter().enumerate() {
                let a = motion.at(0.14 + 0.06 * i as f32, 0.3);
                rect(
                    out,
                    Z + 4,
                    [x + dx * r, y],
                    [0.125 * r, 0.48 * r * a * pause_scale],
                    [WHITE[0], WHITE[1], WHITE[2], pause_alpha],
                );
            }
        }
        let ts_alpha = ((scrub - 0.12) / 0.88).clamp(0., 1.);
        if ts_alpha > 0.004 {
            text(
                out,
                [x, y - 0.10 * r],
                0.36 * r,
                1.12 * r,
                TextAlign::Center,
                [WHITE[0], WHITE[1], WHITE[2], ts_alpha],
                timestamp(menu.time),
            );
            text(
                out,
                [x, y + 0.20 * r],
                0.20 * r,
                1.05 * r,
                TextAlign::Center,
                [MINT[0], MINT[1], MINT[2], ts_alpha],
                format!("/ {}", timestamp(menu.duration)),
            );
        }
    }
}

fn countdown(out: &mut FramePacket, ms: u32, elapsed: f32) {
    let [w, h] = out.resolution;
    let center = [w * 0.5, h * 0.5];
    let left = ((ms.saturating_sub(1) % 1000) + 1) as f32 / 1000.;
    let phase = 1. - left;
    let intro = ease(elapsed, 0., 0.21);
    let fade = (ms as f32 / 180.).min(1.);
    let base_r = w.min(h) * 0.142;
    let r = base_r * (0.78 + 0.22 * intro);
    rect(
        out,
        Z,
        center,
        [w, h],
        [0.025, 0.045, 0.08, 0.52 * intro * fade],
    );
    let mut m = mesh();
    let pulse = ease(phase, 0., 0.72);
    let halo = r * (1. + pulse * 0.56);
    ring(
        &mut m,
        center,
        [halo, halo + r * 0.022],
        [[MINT[0], MINT[1], MINT[2], 0.58 * (1. - pulse) * fade]; 2],
        1.,
    );
    ring(
        &mut m,
        center,
        [0., r],
        [[0.04, 0.07, 0.14, 0.92 * fade]; 2],
        1.,
    );
    ring(
        &mut m,
        center,
        [r * 0.95, r],
        [[0.6, 0.8, 1., 0.15 * fade]; 2],
        1.,
    );
    ring(
        &mut m,
        center,
        [r * 0.95, r],
        [[MINT[0], 1., MINT[2], fade]; 2],
        left,
    );
    out.push_mesh(UI_LAYER, Z + 1, m);
    let pop = ease(phase, 0., 0.28);
    let out_alpha = (left * 8.).min(1.) * fade;
    // Rasterize countdown digits once at peak size and downscale during the pop/intro animation
    // so the glyph atlas never thrashes across dozens of huge intermediate sizes.
    let peak_size = base_r * 1.66;
    let cur_size = r * (1.66 - 0.42 * pop);
    let scale = (cur_size / peak_size.max(1.)).min(1.);
    let mut digit = TextDraw::new(
        [center[0], center[1] - r * 0.12 * (1. - pop)],
        peak_size,
        [1., 1., 1., out_alpha],
        TextAlign::Center,
        ms.div_ceil(1000).to_string(),
    );
    digit.font = FontId::NOCTURNE_UI;
    digit.scale = [scale; 2];
    digit.max_width = Some(r * 1.65);
    out.push_text(UI_LAYER, Z + 7, digit);
}

fn pill(out: &mut FramePacket, z: i32, pos: [f32; 2], size: [f32; 2], color: Color) {
    let [x, y] = pos;
    let [w, h] = size;
    let mut m = mesh();
    let radius = (h * 0.24).min(w * 0.5);
    for i in 0..=16 {
        let a = std::f32::consts::PI * i as f32 / 16.;
        let (sin, cos) = a.sin_cos();
        let dx = w * 0.5 - radius + radius * sin;
        let dy = (h * 0.5 - radius) * cos.signum() + radius * cos;
        strip(
            &mut m,
            vertex([x - dx, y - dy], color),
            vertex([x + dx, y - dy], color),
            i != 0,
        );
    }
    out.push_mesh(UI_LAYER, z, m);
}

#[allow(clippy::too_many_arguments)]
fn button(
    out: &mut FramePacket,
    pos: [f32; 2],
    size: [f32; 2],
    id: &'static str,
    label: &str,
    primary: bool,
    entry: f32,
    interactive: bool,
) {
    let pos = [pos[0], pos[1] + size[1] * 0.42 * (1. - entry)];
    if interactive && entry > 0.35 {
        out.actions.push(ActionRegion {
            id,
            center: pos,
            size,
            rotation: 0.,
        });
    }
    let [w, h] = size;
    let mut bg = if primary {
        MINT
    } else {
        [0.86, 0.92, 1., 0.13]
    };
    bg[3] *= entry;
    pill(out, Z + 5, pos, size, bg);
    text(
        out,
        pos,
        (h * 0.45).min(w * 0.25),
        w * 0.88,
        TextAlign::Center,
        {
            let mut color = if primary { INK } else { WHITE };
            color[3] *= entry;
            color
        },
        label,
    );
}

#[allow(clippy::too_many_arguments)]
fn preview_button(
    out: &mut FramePacket,
    pos: [f32; 2],
    size: [f32; 2],
    id: &'static str,
    label: &str,
    primary: bool,
    alpha_k: f32,
    interactive: bool,
) {
    let pos = [pos[0], pos[1] + size[1] * 0.26 * (1. - alpha_k)];
    if interactive && alpha_k > 0.35 {
        out.actions.push(ActionRegion {
            id,
            center: pos,
            size,
            rotation: 0.,
        });
    }
    let [w, h] = size;
    if primary {
        let mut bg = MINT;
        bg[3] *= alpha_k;
        pill(out, Z + 5, pos, size, bg);
    } else {
        let border = (h * 0.045).max(1.5);
        pill(out, Z + 5, pos, size, [0.74, 0.87, 1., 0.34 * alpha_k]);
        pill(
            out,
            Z + 5,
            pos,
            [(w - border * 2.).max(1.), (h - border * 2.).max(1.)],
            [0.055, 0.082, 0.145, 0.86 * alpha_k],
        );
    }
    text(
        out,
        pos,
        (h * 0.43).min(w * 0.24),
        w * 0.86,
        TextAlign::Center,
        {
            let mut color = if primary { INK } else { WHITE };
            color[3] *= alpha_k;
            color
        },
        label,
    );
}

fn layout(out: &mut FramePacket, menu: &MenuView) -> Dial {
    let MenuView {
        vp,
        data: d,
        time,
        progress,
        rate,
        replay,
        duration,
        scrub,
        dragging,
        ..
    } = *menu;
    let motion = &menu.motion;
    let finished = motion.finished;
    let chrome_alpha = (1. - scrub * 1.35).clamp(0., 1.);
    use TextAlign::{Center, Left, Right};
    let [top, right, bottom, left] = vp.safe_area_px;
    let [pw, ph] = out.resolution;
    let w = (pw - left - right).max(1.);
    let h = (ph - top - bottom).max(1.);
    let wide = w >= h * 1.12;
    let unit = if wide {
        h.min(w / 1.55) / 540.
    } else {
        w.min(h * 0.67) / 390.
    };
    let content_w = if wide {
        w.min(2.24 * h) * 0.9
    } else {
        w.min(h * 0.88) * 0.89
    };
    let origin = left + (w - content_w) * 0.5;
    let cy = top + h * 0.5;
    let dx = if wide { content_w * 0.46 } else { 0. };
    let x = origin + dx;
    let width = content_w - dx;
    let cx = x + width * 0.5;
    let center = if wide {
        [origin + content_w * 0.195, cy + h * 0.025]
    } else {
        [cx, top + h * 0.242]
    };
    let r = if wide {
        (content_w * 0.153).min(0.29 * h)
    } else {
        (h * 0.12).min(w * 0.263)
    };
    background(out, center, r, d.artwork, motion, scrub);
    let radius = r * (0.66 + 0.39 * motion.at(0., 0.5) - 0.05 * motion.at(0.3, 0.28));
    record(
        out,
        center,
        radius,
        if finished {
            motion.at(0.10, 0.74)
        } else {
            progress
        },
        menu,
    );

    if chrome_alpha > 0.005 {
        let fade_color = |mut c: Color| -> Color {
            c[3] *= chrome_alpha;
            c
        };
        let drift = 8. * unit * scrub;
        let small = (unit * 1.8).min(vp.scale_factor.max(unit));
        let value_size = (26. * unit).max(18. * small);
        let header = top + h * 0.08 + drift;
        for (i, n) in [9., 18., 13., 22., 10.].into_iter().enumerate() {
            rect(
                out,
                Z + 4,
                [origin + (2. + 5. * i as f32) * unit, header],
                [
                    3. * unit,
                    n * unit
                        * motion.at(0.03 * i as f32, 0.30)
                        * (1. + 0.13 * (motion.elapsed * 5. + i as f32).sin()),
                ],
                fade_color(MINT),
            );
        }
        text(
            out,
            [origin + 33. * unit, header],
            (20. * unit).max(17. * small),
            content_w * 0.34,
            Left,
            fade_color(WHITE),
            if finished { "RESULTS" } else { "PAUSED" },
        );
        motion.lift(out, 0.03, 12. * unit);
        let mode = if replay {
            "REPLAY"
        } else if d.autoplay {
            "AUTOPLAY"
        } else if menu.practice {
            "PRACTICE"
        } else {
            "MANUAL"
        };
        let flags = if d.challenge { "CHALLENGE   /   " } else { "" };
        text(
            out,
            [origin + content_w, header],
            16. * small,
            content_w * 0.58,
            Right,
            fade_color(MINT),
            if (rate - 1.).abs() < 0.005 {
                format!("{flags}{mode}")
            } else {
                format!("{flags}{mode}    {rate:.2}x")
            },
        );
        motion.lift(out, 0.09, 12. * unit);
        let y = |f: f32| {
            top + drift
                + h * if wide {
                    0.2 + 0.545 * f
                } else {
                    0.435 + 0.346 * f
                }
        };
        let align = if wide { Left } else { Center };
        let start = if wide { x } else { cx };
        let caption = match (d.artist.trim(), d.difficulty.trim()) {
            ("", level) => level.to_owned(),
            (artist, "") => artist.to_owned(),
            (artist, level) => format!(
                "{}   /   {level}",
                artist.chars().take(28).collect::<String>()
            ),
        };
        let compact = |s: &str| {
            let max = if wide { 32 } else { 28 };
            if s.chars().count() > max {
                format!("{}...", s.chars().take(max - 3).collect::<String>())
            } else {
                s.to_owned()
            }
        };
        text(
            out,
            [start, y(0.)],
            if wide { 37. } else { 28. } * unit,
            width,
            align,
            fade_color(WHITE),
            if d.title.is_empty() {
                "Untitled".into()
            } else {
                compact(&d.title)
            },
        );
        motion.lift(out, 0.11, 24. * unit);
        text(
            out,
            [start, y(0.116)],
            17.5 * small,
            width,
            align,
            fade_color(FAINT),
            caption,
        );
        motion.lift(out, 0.16, 20. * unit);
        if finished {
            text(
                out,
                [start, y(0.34)],
                if wide { 88. } else { 63. } * unit,
                width,
                align,
                fade_color(WHITE),
                format!(
                    "{}",
                    format_score((d.effective_score() as f64 * motion.at(0.23, 0.75) as f64).round() as i64)
                ),
            );
            motion.lift(out, 0.22, 29. * unit);
        } else {
            text(
                out,
                [start, y(0.33)],
                if wide { 48. } else { 38. } * unit,
                width,
                align,
                fade_color(WHITE),
                format!("{}  /  {}", timestamp(time), timestamp(duration)),
            );
            motion.lift(out, 0.20, 22. * unit);
            let width = width * motion.at(0.26, 0.46);
            rect(
                out,
                Z + 4,
                [x + width / 2., y(0.46)],
                [width, 4. * unit],
                fade_color(RULE),
            );
            rect(
                out,
                Z + 4,
                [x + width * progress * 0.5, y(0.46)],
                [width * progress, 4. * unit],
                fade_color(MINT),
            );
        }
        let stats = [
            ("Accuracy", format!("{:.2}%", d.accuracy * 100.)),
            ("Max combo", d.max_combo.to_string()),
            if finished {
                ("Std. dev.", format!("{:.2} ms", d.std_dev_ms))
            } else {
                ("Score", format_score(d.effective_score()))
            },
        ];
        let col = width / 3.;
        for (i, (label, value)) in stats.into_iter().enumerate() {
            let px = x + col * (i as f32 + 0.5);
            let delay = 0.31 + i as f32 * 0.051;
            if i != 0 {
                rect(
                    out,
                    Z + 4,
                    [px - col * 0.5, y(0.618)],
                    [unit.max(1.), 36. * unit * motion.at(delay, 0.34)],
                    fade_color(RULE),
                );
            }
            text(
                out,
                [px, y(0.558)],
                16.5 * small,
                col * 0.93,
                Center,
                fade_color(FAINT),
                label,
            );
            motion.lift(out, delay, 16. * unit);
            text(
                out,
                [px, y(0.663)],
                value_size,
                col * 0.93,
                Center,
                fade_color(WHITE),
                value,
            );
            motion.lift(out, delay + 0.045, 22. * unit);
        }
        rect(
            out,
            Z + 4,
            [cx, y(0.79)],
            [width * motion.at(0.34, 0.49), unit.max(1.)],
            fade_color(RULE),
        );
        let col = width / d.judgements.len().max(1) as f32;
        for (i, (label, count)) in d.judgements.iter().enumerate() {
            let px = x + col * (i as f32 + 0.5);
            text(
                out,
                [px, y(0.895)],
                17. * small,
                col * 0.94,
                Center,
                fade_color(COLORS[i % COLORS.len()]),
                *label,
            );
            let delay = 0.47 + 0.041 * i as f32;
            motion.lift(out, delay, 15. * unit);
            text(
                out,
                [px, y(1.)],
                value_size,
                col * 0.94,
                Center,
                fade_color(WHITE),
                count.to_string(),
            );
            motion.lift(out, delay + 0.045, 20. * unit);
        }

        let by = top + h * 0.895 + drift;
        let gap = 10. * unit;
        let bh = (58. * unit)
            .max(44. * vp.scale_factor)
            .min(h * 0.156)
            .min(width * 0.19);
        let cells = if finished { 2 } else { 3 };
        let slot = (width - gap * (cells - 1) as f32) / (if finished { 2.3 } else { 3.42 });
        let interactive = !dragging && chrome_alpha > 0.5;
        button(
            out,
            [x + slot * 0.5, by],
            [slot, bh],
            "exit",
            "Exit",
            false,
            motion.at(0.52, 0.35) * chrome_alpha,
            interactive,
        );
        if !finished {
            button(
                out,
                [x + slot * 1.5 + gap, by],
                [slot, bh],
                "retry",
                "Retry",
                false,
                motion.at(0.57, 0.35) * chrome_alpha,
                interactive,
            );
        }
        let bw = width - (slot + gap) * (cells - 1) as f32;
        let (action, label) = if finished {
            ("retry", "Play again")
        } else {
            ("resume", "Resume")
        };
        button(
            out,
            [x + width - bw * 0.5, by],
            [bw, bh],
            action,
            label,
            true,
            motion.at(0.62, 0.37) * chrome_alpha,
            interactive,
        );

        if let Some(stamp) = menu.build_stamp {
            let sy = top + h - 8. * unit;
            text(
                out,
                [origin + content_w, sy],
                10.5 * small,
                content_w * 0.85,
                Right,
                fade_color([FAINT[0], FAINT[1], FAINT[2], 0.45]),
                stamp,
            );
        }
    }
    if !finished && menu.preview_buttons > 0.004 {
        let preview = menu.preview_buttons.clamp(0., 1.);
        let gap = 10. * unit;
        let bh = (58. * unit)
            .max(44. * vp.scale_factor)
            .min(h * 0.156)
            .min(width * 0.19);
        let by = (top + h * 0.895).min(top + h - bh * 0.5);
        let right_edge = origin + content_w;
        let avail_w = width.min(content_w);
        let mut show_w = (128. * unit).max(bh * 2.15).min(avail_w * 0.48);
        let mut resume_w = (138. * unit).max(bh * 2.25).min(avail_w * 0.48);
        let total = show_w + gap + resume_w;
        if total > avail_w {
            let s = (avail_w - gap).max(1.) / (show_w + resume_w).max(1.);
            show_w *= s;
            resume_w *= s;
        }
        let interactive = menu.scrub_hold && !dragging && preview > 0.35;
        let resume_cx = right_edge - resume_w * 0.5;
        let show_cx = right_edge - resume_w - gap - show_w * 0.5;
        preview_button(
            out,
            [show_cx, by],
            [show_w, bh],
            SHOW_MENU_ACTION,
            "Show UI",
            false,
            preview,
            interactive,
        );
        preview_button(
            out,
            [resume_cx, by],
            [resume_w, bh],
            "resume",
            "Resume",
            true,
            preview,
            interactive,
        );
    }
    Dial {
        center,
        radius,
        duration,
        vp,
    }
}
