//! The dossier and turntable use physical pixels, including their hit targets.
//! Only decorative ink may bleed outside the safe area.
use super::super::*;
use super::{CountdownView, MenuView, UiTheme, format_score};
use TextAlign::{Center, Left, Right};
use playless_draw::{ActionRegion, EffectPass, FontId, ShaderId, TextAlign, TextDraw};

mod paper;
mod resume;
mod turntable;

pub(crate) const PAPER: Color = rgb(0xf1f1ec);
pub(crate) const INK: Color = rgb(0x181a18);
pub(crate) const YELLOW: Color = rgb(0xf7ed26);
const GREY: Color = rgb(0x565956);
const WHITE: Color = rgb(0xffffff);
const RULE: Color = rgb(0xb7b9b3);
const HEADLINE: i32 = Z + 11;
const PRINT: i32 = Z + 12;

pub(crate) struct ProtocolTheme;

impl UiTheme for ProtocolTheme {
    fn menu_clock_secs(&self, elapsed: f32) -> f32 {
        elapsed
    }

    fn clear_color(&self, _view: &MenuView<'_>) -> Color {
        PAPER
    }

    fn paint_menu(&self, out: &mut FramePacket, view: &MenuView<'_>) -> Dial {
        layout(out, view)
    }

    fn paint_countdown(&self, out: &mut FramePacket, view: CountdownView) {
        resume::countdown(out, view.ms, view.duration_ms, view.elapsed);
    }

    fn compose_enter(&self, dst: &mut FramePacket, src: &FramePacket, open: f32) {
        shutter_compose(dst, src, open);
    }

    fn compose_scrub(&self, dst: &mut FramePacket, src: &FramePacket, open: f32) {
        shutter_compose(dst, src, open);
    }

    fn compose_exit(&self, dst: &mut FramePacket, src: &FramePacket, elapsed: f32) {
        let t = (elapsed / 0.19).clamp(0., 1.);
        shutter_compose(dst, src, 1. - t * t * (3. - 2. * t));
    }
}

/// Place the menu above the chart and the two resume layers. Mask the group
/// once so solid surfaces stay opaque while the shutter crosses the screen.
fn shutter_compose(dst: &mut FramePacket, src: &FramePacket, open: f32) {
    if open <= 0. {
        return;
    }
    for layer in src.layers.iter().filter(|layer| layer.sort_key >= Z) {
        let mut layer = layer.clone();
        layer.clip_rect = None;
        layer.sort_key += 2;
        layer.layer_id = UI_LAYER;
        dst.layers.push(layer);
    }
    if open < 1. {
        let [w, h] = dst.resolution;
        let mut params = [0.; playless_draw::FX_PARAM_COUNT];
        params[..4].copy_from_slice(&[open, 0.38 * h / w, 0.46, 0.042 * h.min(w) / w]);
        params[4..8].copy_from_slice(&YELLOW);
        dst.push_effect(EffectPass {
            sort_key: Z + 2,
            shader: ShaderId::SHUTTER,
            params,
            target_range: (Z + 2, i32::MAX),
            exclusive: false,
        });
    }
}

const fn rgb(hex: u32) -> Color {
    [
        ((hex >> 16) & 255) as f32 / 255.,
        ((hex >> 8) & 255) as f32 / 255.,
        (hex & 255) as f32 / 255.,
        1.,
    ]
}

fn alpha(mut ink: Color, a: f32) -> Color {
    ink[3] *= a.clamp(0., 1.);
    ink
}

type Point = [f32; 2];

/// Fan triangulation for convex shapes, ordered around the perimeter.
fn polygon(m: &mut MeshDraw, points: &[Point], color: Color) {
    let base = m.vertices.len() as u32;
    m.vertices.extend(points.iter().map(|&p| vertex(p, color)));
    for i in 2..points.len() as u32 {
        m.indices.extend([base, base + i - 1, base + i]);
    }
}

fn line(m: &mut MeshDraw, a: Point, b: Point, width: f32, color: Color) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let f = width * 0.5 / dx.hypot(dy).max(0.001);
    let (nx, ny) = (-dy * f, dx * f);
    polygon(
        m,
        &[
            [a[0] + nx, a[1] + ny],
            [b[0] + nx, b[1] + ny],
            [b[0] - nx, b[1] - ny],
            [a[0] - nx, a[1] - ny],
        ],
        color,
    );
}

fn plate(m: &mut MeshDraw, [x, y]: Point, [w, h]: Point, cut: f32, color: Color) {
    let c = cut.min(w).min(h);
    polygon(
        m,
        &[
            [x, y],
            [x + w, y],
            [x + w, y + h - c],
            [x + w - c, y + h],
            [x, y + h],
        ],
        color,
    );
}

fn chevron(m: &mut MeshDraw, [x, y]: Point, h: f32, thickness: f32, color: Color) {
    for sign in [-1., 1.] {
        let dy = sign * h * 0.5;
        let dx = h * 0.38;
        polygon(
            m,
            &[
                [x, y + dy],
                [x + thickness, y + dy],
                [x + dx + thickness, y],
                [x + dx, y],
            ],
            color,
        );
    }
}

/// Cap height in screen pixels using calibrated per-glyph CJK fallback stacks.
fn type_run(
    font: FontId,
    pos: Point,
    cap: f32,
    width: f32,
    align: TextAlign,
    ink: Color,
    value: impl Into<String>,
) -> TextDraw {
    let size = cap * (1574. / 688.);
    let mut run = TextDraw::new(pos, size, ink, align, value);
    run.font = font;
    run.max_width = Some(width);
    run
}

fn display_label(
    out: &mut FramePacket,
    pos: Point,
    cap: f32,
    width: f32,
    align: TextAlign,
    ink: Color,
    value: impl Into<String>,
) {
    out.push_text(
        UI_LAYER,
        PRINT,
        type_run(FontId::PROTOCOL_DISPLAY, pos, cap, width, align, ink, value),
    );
}

fn body_label(
    out: &mut FramePacket,
    pos: Point,
    cap: f32,
    width: f32,
    align: TextAlign,
    ink: Color,
    value: impl Into<String>,
) {
    out.push_text(
        UI_LAYER,
        PRINT,
        type_run(FontId::PROTOCOL_BODY, pos, cap, width, align, ink, value),
    );
}

struct Layout {
    origin: Point,
    size: Point,
    wide: bool,
    unit: f32,
    center: Point,
    r: f32,
    panel_x: f32,
    panel_w: f32,
}

impl Layout {
    fn new(vp: ViewportMetrics) -> Self {
        let [top, right, bottom, left] = vp.safe_area_px;
        let [pw, ph] = vp.physical_px.map(|v| v as f32);
        let h = (ph - top - bottom).max(1.);
        let available = (pw - left - right).max(1.);
        let wide = available >= h * 1.06;
        let content = available.min(h * if wide { 2.14 } else { 0.87 });
        let unit = if wide {
            (content / 830.).min(h / 540.)
        } else {
            (content / 390.).min(h / 710.)
        };
        let w = content - 2. * unit * if wide { 38. } else { 20. };
        let x = left + (available - w) * 0.5;
        let panel_w = if wide { w * 0.535 } else { w };
        let r = if wide {
            (w * 0.178).min(h * 0.285)
        } else {
            (h * 0.132).min(w * 0.303)
        };
        let center = if wide {
            [x + 0.214 * w, top + h * 0.505]
        } else {
            [x + w * 0.5, top + h * 0.262]
        };
        Self {
            origin: [x, top],
            size: [w, h],
            wide,
            unit,
            center,
            r,
            panel_x: x + w - panel_w,
            panel_w,
        }
    }
}

fn layout(out: &mut FramePacket, menu: &MenuView) -> Dial {
    let layout = Layout::new(menu.vp);
    let scrub = menu.scrub;
    let motion = &menu.motion;
    let chrome = (1. - scrub * 1.28).max(0.);
    if chrome > 0. {
        paper::background(out, &layout, motion, chrome);
        header(out, &layout, menu, chrome);
        readout(out, &layout, menu, chrome);
        actions(out, &layout, menu, chrome);
        if let Some(stamp) = menu.build_stamp {
            let [x, top] = layout.origin;
            let [w, h] = layout.size;
            let ink = if motion.finished {
                alpha(RULE, chrome * 0.65)
            } else {
                alpha(GREY, chrome * 0.58)
            };
            body_label(
                out,
                [x + w, top + h - 7. * layout.unit],
                7.2 * layout.unit,
                w * 0.85,
                Right,
                ink,
                stamp,
            );
        }
    }
    turntable::draw(out, &layout, menu);
    if !motion.finished && menu.preview_buttons > 0.004 {
        preview_actions(out, &layout, menu, menu.preview_buttons.clamp(0., 1.));
    }
    Dial {
        center: layout.center,
        radius: layout.r,
        duration: menu.duration,
        vp: menu.vp,
    }
}

fn header(out: &mut FramePacket, l: &Layout, menu: &MenuView, a: f32) {
    let [x, top] = l.origin;
    let [w, h] = l.size;
    let motion = &menu.motion;
    let u = l.unit;
    let y = top + if l.wide { 0.087 * h } else { 0.054 * h };
    let cap = if l.wide { 28. } else { 20. } * u;
    let entry = motion.at(0., 0.4);
    let title = if motion.finished { "RESULTS" } else { "PAUSED" };
    let mut m = mesh();
    // Two slashes form the Playless mark, each drawn down from its top edge.
    for i in 0..2 {
        let k = motion.at(i as f32 * 0.045, 0.35);
        let sx = x + cap * (0.39 + i as f32 * 0.36);
        let sy = y - cap * 0.57;
        polygon(
            &mut m,
            &[
                [sx, sy],
                [sx + cap * 0.25, sy],
                [sx + cap * (0.25 - 0.39 * k), sy + 1.14 * cap * k],
                [sx - 0.39 * cap * k, sy + 1.14 * cap * k],
            ],
            alpha(INK, a),
        );
    }
    out.push_text(
        UI_LAYER,
        HEADLINE,
        type_run(
            FontId::PROTOCOL_DISPLAY,
            [x + cap * 1.23, y + (1. - entry) * 0.33 * cap],
            cap,
            w * 0.48,
            Left,
            alpha(INK, a * entry),
            title,
        ),
    );
    // Isolate the short RGB split to the title layer, never the chart or score.
    let pulse = motion.at(0.37, 0.035) * (1. - motion.at(0.453, 0.11));
    if pulse > 0. && menu.scrub == 0. {
        let mut params = [0.; playless_draw::FX_PARAM_COUNT];
        let strength = pulse * cap / out.resolution[0];
        params[..5].copy_from_slice(&[0.38 * strength, 1., 30., h / cap * 8., 0.06 * strength]);
        out.push_effect(EffectPass {
            sort_key: HEADLINE,
            shader: ShaderId::GLITCH,
            params,
            target_range: (HEADLINE, HEADLINE + 1),
            exclusive: false,
        });
    }
    let mode = if menu.replay {
        "REPLAY"
    } else if menu.data.autoplay {
        "AUTOPLAY"
    } else if menu.practice {
        "PRACTICE"
    } else {
        "MANUAL"
    };
    let flags = if menu.data.challenge {
        "CHALLENGE  /  "
    } else {
        ""
    };
    let rate = if (menu.rate - 1.).abs() < 0.005 {
        String::new()
    } else {
        format!("   {:.2}x", menu.rate)
    };
    let status = format!("{flags}{mode}{rate}");
    let badge_w = (u * (status.len() as f32 * 9.5 + 37.)).min(w * 0.39);
    let badge_h = if l.wide { 25. } else { 22. } * u;
    let bx = x + w - badge_w;
    let k = motion.at(0.08, 0.35);
    plate(
        &mut m,
        [bx, y - badge_h / 2.],
        [badge_w * k, badge_h],
        badge_h * 0.26,
        alpha(INK, a * k),
    );
    let dot = badge_h * 0.29;
    polygon(
        &mut m,
        &[
            [bx + dot, y - dot / 2.],
            [bx + 2. * dot, y - dot / 2.],
            [bx + 2. * dot, y + dot / 2.],
            [bx + dot, y + dot / 2.],
        ],
        alpha(YELLOW, a * k),
    );
    body_label(
        out,
        [bx + dot * 2.9, y],
        badge_h * 0.4,
        badge_w - dot * 3.9,
        Left,
        alpha(WHITE, a * motion.at(0.16, 0.27)),
        status,
    );
    let start = x + cap * 8.15;
    let end = bx - 14. * u;
    if end > start {
        line(
            &mut m,
            [start, y],
            [start + (end - start) * entry, y],
            (1.35 * u).max(1.),
            alpha(INK, a),
        );
        for i in 0..6 {
            let sx = start + (i as f32 * 6. + 1.) * u;
            if sx + 6. * u < end {
                line(
                    &mut m,
                    [sx, y + 4. * u],
                    [sx + 5. * u, y - 4. * u],
                    2. * u,
                    alpha(INK, a * motion.at(0.06 + i as f32 * 0.023, 0.2)),
                );
            }
        }
    }
    out.push_mesh(UI_LAYER, Z + 9, m);
}

fn readout(out: &mut FramePacket, l: &Layout, menu: &MenuView, a: f32) {
    let d = menu.data;
    let motion = &menu.motion;
    let (x, w) = (l.panel_x, l.panel_w);
    let h = l.size[1];
    let u = l.unit;
    let y = |f: f32| {
        l.origin[1]
            + h * if l.wide {
                0.204 + 0.55 * f
            } else {
                0.48 + 0.33 * f
            }
    };
    let v = y(1.) - y(0.);
    let entry = motion.at(0.115, 0.36);
    let level = compact(&d.difficulty, 16);
    let level_w = if level.is_empty() {
        0.
    } else {
        (level.chars().count() as f32 * 10. + 19.).min(110.) * u
    };
    let title = if d.title.trim().is_empty() {
        "Untitled".to_owned()
    } else {
        compact(&d.title, 38)
    };
    let artist = compact(&d.artist, 48);
    let mut m = mesh();
    let (primary, secondary, base, panel) = if motion.finished {
        (PAPER, rgb(0xbfc1bb), INK, YELLOW)
    } else {
        (INK, GREY, WHITE, INK)
    };
    let title_y = y(if artist.is_empty() { 0.047 } else { 0. }) + (1. - entry) * 10. * u;
    display_label(
        out,
        [x, title_y],
        (25. * u).min(v * 0.094),
        w,
        Left,
        alpha(primary, a * entry),
        title,
    );
    if level_w > 0. {
        let bh = (21. * u).min(v * 0.082);
        plate(
            &mut m,
            [x + w - level_w, y(0.115) - bh / 2.],
            [level_w, bh],
            0.,
            alpha(primary, a * entry),
        );
        body_label(
            out,
            [x + w - level_w / 2., y(0.115)],
            bh * 0.5,
            level_w - 10. * u,
            Center,
            alpha(base, a * entry),
            level,
        );
    }
    body_label(
        out,
        [x, y(0.115)],
        (13. * u).min(v * 0.050),
        (w - level_w - 6. * u).max(1.),
        Left,
        alpha(secondary, a * motion.at(0.10, 0.38)),
        artist,
    );

    let k = motion.at(0.08, 0.32);
    let bh = v * 0.35;
    let by = y(0.195);
    let pad = u * 18.;
    let ink = alpha(primary, a);
    plate(&mut m, [x, by], [w * k, bh], 15. * u, alpha(panel, a * k));
    let read = motion.at(0.28, 0.31);
    let fg = alpha(base, a * read);
    let signal = alpha(if motion.finished { INK } else { YELLOW }, a * read);
    let text_y = by + bh * 0.56 + 0.07 * bh * (1. - read);
    if motion.finished {
        body_label(
            out,
            [x + pad, by + bh * 0.20],
            bh * 0.10,
            w * 0.3,
            Left,
            signal,
            "SCORE",
        );
        let count = motion.at(0.22, 0.75);
        let arrow = bh.min(w * 0.21);
        let score_width = w - 2. * pad - arrow * 0.94;
        display_label(
            out,
            [x + pad, text_y + bh * 0.038],
            (bh * 0.50).min(score_width / 7.15),
            score_width,
            Left,
            fg,
            format_score((d.effective_score() as f64 * count as f64).round() as i64),
        );
        let badge = motion.at(0.47, 0.36);
        for i in 0..3 {
            let cx = x + w - pad - (i as f32 + 1.) * arrow * 0.26;
            chevron(
                &mut m,
                [cx, by + bh * 0.5],
                arrow * 0.4,
                arrow * 0.095,
                alpha(INK, a * badge * (1. - i as f32 * 0.32)),
            );
        }
    } else {
        body_label(
            out,
            [x + pad, by + bh * 0.205],
            bh * 0.10,
            w * 0.52,
            Left,
            signal,
            "TRACK PROGRESS",
        );
        display_label(
            out,
            [x + pad, text_y],
            bh * 0.34,
            w * 0.43,
            Left,
            fg,
            timestamp(menu.time),
        );
        display_label(
            out,
            [x + w - pad, text_y + bh * 0.044],
            bh * 0.25,
            w * 0.41,
            Right,
            fg,
            timestamp(menu.duration),
        );
        body_label(
            out,
            [x + w - pad, by + bh * 0.205],
            bh * 0.105,
            w * 0.3,
            Right,
            signal,
            format!("{:.1}%", menu.progress * 100.),
        );
        let full = w - 2. * pad;
        let progress = menu.progress * motion.at(0.20, 0.60);
        let bar_y = by + bh * 0.849;
        let bar_h = (bh * 0.055).max(1.);
        let count = (full / (5.6 * u)).round() as usize;
        let step = full / count as f32;
        for i in 0..count {
            let x0 = x + pad + i as f32 * step;
            let end = step * 0.8;
            plate(
                &mut m,
                [x0, bar_y],
                [end, bar_h],
                0.,
                alpha(WHITE, a * read * 0.29),
            );
            let width = (full * progress - i as f32 * step).clamp(0., end);
            if width > 0. {
                plate(&mut m, [x0, bar_y], [width, bar_h], 0., signal);
            }
        }
        let head = x + pad + progress * full;
        line(
            &mut m,
            [head, bar_y - bar_h * 0.7],
            [head, bar_y + bar_h * 1.7],
            2. * u,
            fg,
        );
    }
    let stats = [
        ("ACCURACY", format!("{:.2}%", d.accuracy * 100.)),
        ("MAX COMBO", d.max_combo.to_string()),
        if motion.finished {
            ("STD. DEV.", format!("{:.2} ms", d.std_dev_ms))
        } else {
            ("SCORE", format_score(d.effective_score()))
        },
    ];
    let col = w / 3.;
    for (i, (name, value)) in stats.into_iter().enumerate() {
        let k = motion.at(0.31 + i as f32 * 0.044, 0.36);
        let cx = x + col * i as f32;
        let px = cx + if i == 0 { 0. } else { 13. * u };
        if i > 0 {
            line(
                &mut m,
                [cx, y(0.62)],
                [cx, y(0.62 + 0.14 * k)],
                u.max(1.),
                alpha(secondary, a * 0.5),
            );
        }
        body_label(
            out,
            [px, y(0.631)],
            (10. * u).min(v * 0.042),
            col * 0.83,
            Left,
            alpha(secondary, k * a),
            name,
        );
        body_label(
            out,
            [px, y(0.73 + 0.026 * (1. - k))],
            (20. * u).min(v * 0.087),
            col * 0.86,
            Left,
            alpha(primary, k * a),
            value,
        );
    }
    line(
        &mut m,
        [x, y(0.83)],
        [x + w * motion.at(0.38, 0.43), y(0.83)],
        (1.3 * u).max(1.),
        ink,
    );
    let col = w / d.judgements.len().max(1) as f32;
    let colors = if motion.finished {
        [YELLOW, rgb(0x6ce2d2), rgb(0xff824e), RULE]
    } else {
        [rgb(0xddae15), rgb(0x318594), rgb(0xd55f30), rgb(0x767a7c)]
    };
    for (i, (name, count)) in d.judgements.iter().enumerate() {
        let k = motion.at(0.44 + i as f32 * 0.039, 0.37);
        let px = x + col * i as f32;
        let b = (10. * u).min(v * 0.038);
        let sy = y(0.915);
        line(
            &mut m,
            [px + b * 0.15, sy + b * 0.54],
            [px + b * 0.48, sy - b * 0.54],
            b * 0.33,
            alpha(colors[i % 4], a * k),
        );
        body_label(
            out,
            [px + b, sy],
            b,
            col * 0.87 - b,
            Left,
            alpha(secondary, k * a),
            name.to_uppercase(),
        );
        body_label(
            out,
            [px, y(1.01 + 0.027 * (1. - k))],
            (17. * u).min(v * 0.068),
            col * 0.85,
            Left,
            alpha(primary, k * a),
            count.to_string(),
        );
    }
    out.push_mesh(UI_LAYER, Z + 8, m);
}

fn compact(s: &str, limit: usize) -> String {
    let s = s.trim();
    if s.chars().count() > limit {
        format!("{}...", s.chars().take(limit - 3).collect::<String>())
    } else {
        s.to_owned()
    }
}

fn actions(out: &mut FramePacket, l: &Layout, menu: &MenuView, a: f32) {
    let motion = &menu.motion;
    let (x, w) = (l.panel_x, l.panel_w);
    let h = l.size[1];
    let u = l.unit;
    let bh = (u * 56.)
        .max(44. * menu.vp.scale_factor)
        .min(h * if l.wide { 0.133 } else { 0.102 })
        .min(w * 0.19);
    let by = l.origin[1] + h * if l.wide { 0.889 } else { 0.926 };
    let gap = 9. * u;
    let slot = if motion.finished {
        (w - gap) * 0.37
    } else {
        (w - 2. * gap) * 0.285
    };
    let mut m = mesh();
    let mut sx = x;
    let buttons: &[_] = if motion.finished {
        &[("exit", "Exit"), ("retry", "Play again")]
    } else {
        &[("exit", "Exit"), ("retry", "Retry"), ("resume", "Resume")]
    };
    for (i, &(id, title)) in buttons.iter().enumerate() {
        let k = motion.at(0.46 + i as f32 * 0.055, 0.34);
        let primary = i + 1 == buttons.len();
        let bw = if primary { x + w - sx } else { slot };
        let cy = by + bh * 0.19 * (1. - k);
        let icon = bh.min(bw * 0.47) * 0.38;
        let y0 = cy - bh / 2.;
        let cut = bh * 0.2;
        let fore = alpha(
            if motion.finished && !primary {
                PAPER
            } else {
                INK
            },
            a * k,
        );
        if primary {
            plate(&mut m, [sx, y0], [bw, bh], cut, alpha(YELLOW, a * k));
            let flash = motion.at(0.58, 0.11) * (1. - motion.at(0.72, 0.22));
            plate(
                &mut m,
                [sx, y0],
                [bw * flash, bh],
                cut,
                alpha(WHITE, 0.4 * flash * a),
            );
        } else {
            plate(
                &mut m,
                [sx, y0],
                [bw, bh],
                cut,
                alpha(
                    if motion.finished {
                        rgb(0x40423e)
                    } else {
                        rgb(0xd9dbd6)
                    },
                    a * k,
                ),
            );
        }
        let cx = sx + bw - icon * 1.15;
        let lw = icon * 0.118;
        if id == "retry" {
            for j in 0..=36 {
                let angle = (j as f32 / 36. * 0.83 - 0.28) * TAU;
                let (s, c) = angle.sin_cos();
                let p = |r| vertex([cx + c * icon * r, cy + s * icon * r], fore);
                strip(&mut m, p(0.316), p(0.44), j > 0);
            }
            polygon(
                &mut m,
                &[
                    [cx - 0.50 * icon, cy - 0.38 * icon],
                    [cx - 0.50 * icon, cy - 0.02 * icon],
                    [cx - 0.12 * icon, cy - 0.02 * icon],
                ],
                fore,
            );
        } else if id == "resume" {
            for j in 0..2 {
                let hollow = (0.62..0.70).contains(&motion.elapsed)
                    || (0.78..0.845).contains(&motion.elapsed);
                chevron(
                    &mut m,
                    [cx + (j as f32 * 0.44 - 0.54) * icon, cy],
                    icon,
                    icon * if hollow { 0.075 } else { 0.21 },
                    fore,
                );
            }
        } else {
            for sign in [-1., 1.] {
                line(
                    &mut m,
                    [cx - icon * 0.32, cy - sign * icon * 0.32],
                    [cx + icon * 0.32, cy + sign * icon * 0.32],
                    lw,
                    fore,
                );
            }
        }
        let margin = (0.31 * bh).min(0.12 * bw);
        body_label(
            out,
            [sx + margin, cy],
            (bh * 0.266).min(16. * u),
            cx - icon * 0.75 - sx - margin,
            Left,
            fore,
            title,
        );
        if k > 0.35 && !menu.dragging && a > 0.5 {
            out.actions.push(ActionRegion {
                id,
                center: [sx + bw * 0.5, cy],
                size: [bw, bh],
                rotation: 0.,
            });
        }
        sx += bw + gap;
    }
    out.push_mesh(UI_LAYER, Z + 9, m);
}

fn preview_actions(out: &mut FramePacket, l: &Layout, menu: &MenuView, a: f32) {
    let [x, top] = l.origin;
    let [w, h] = l.size;
    let u = l.unit;
    let bh = (u * 56.)
        .max(44. * menu.vp.scale_factor)
        .min(h * if l.wide { 0.133 } else { 0.102 })
        .min(l.panel_w * 0.19);
    let by = (top + h * if l.wide { 0.889 } else { 0.926 }).min(top + h - bh * 0.5);
    let cy = by + bh * 0.19 * (1. - a);
    let y0 = cy - bh * 0.5;
    let cut = bh * 0.2;
    let gap = 9. * u;
    let avail_w = l.panel_w.min(w);
    let mut show_w = (144. * u).max(bh * 2.35).min(avail_w * 0.48);
    let mut resume_w = (154. * u).max(bh * 2.45).min(avail_w * 0.48);
    if show_w + gap + resume_w > avail_w {
        let s = (avail_w - gap).max(1.) / (show_w + resume_w).max(1.);
        show_w *= s;
        resume_w *= s;
    }
    let right_edge = x + w;
    let resume_x = right_edge - resume_w;
    let show_x = resume_x - gap - show_w;
    let interactive = menu.scrub_hold && !menu.dragging && a > 0.35;

    let mut m = mesh();

    // Secondary: Protocol dark tactical chamfered plate with crisp PAPER accent & menu icon.
    plate(
        &mut m,
        [show_x, y0],
        [show_w, bh],
        cut,
        alpha(INK, a * 0.92),
    );
    plate(
        &mut m,
        [show_x, y0],
        [show_w, (2.2 * u).max(1.5)],
        0.,
        alpha(PAPER, a * 0.78),
    );
    let show_fore = alpha(PAPER, a);
    let show_icon = bh.min(show_w * 0.47) * 0.38;
    let show_cx = show_x + show_w - show_icon * 1.15;
    let lw = (show_icon * 0.115).max(1.2);
    for row in [-1., 0., 1.] {
        let iy = cy + row * show_icon * 0.28;
        line(
            &mut m,
            [show_cx - show_icon * 0.36, iy],
            [show_cx + show_icon * 0.36, iy],
            lw,
            show_fore,
        );
    }
    let show_margin = (0.31 * bh).min(0.12 * show_w);
    body_label(
        out,
        [show_x + show_margin, cy],
        (bh * 0.266).min(16. * u),
        (show_cx - show_icon * 0.75 - show_x - show_margin).max(1.),
        Left,
        show_fore,
        "Show UI",
    );
    if interactive {
        out.actions.push(ActionRegion {
            id: SHOW_MENU_ACTION,
            center: [show_x + show_w * 0.5, cy],
            size: [show_w, bh],
            rotation: 0.,
        });
    }

    // Primary: Signature Protocol YELLOW chamfered plate with double chevron >>.
    plate(
        &mut m,
        [resume_x, y0],
        [resume_w, bh],
        cut,
        alpha(YELLOW, a),
    );
    let resume_fore = alpha(INK, a);
    let resume_icon = bh.min(resume_w * 0.47) * 0.38;
    let resume_cx = resume_x + resume_w - resume_icon * 1.15;
    for j in 0..2 {
        chevron(
            &mut m,
            [resume_cx + (j as f32 * 0.44 - 0.54) * resume_icon, cy],
            resume_icon,
            resume_icon * 0.21,
            resume_fore,
        );
    }
    let resume_margin = (0.31 * bh).min(0.12 * resume_w);
    body_label(
        out,
        [resume_x + resume_margin, cy],
        (bh * 0.266).min(16. * u),
        (resume_cx - resume_icon * 0.75 - resume_x - resume_margin).max(1.),
        Left,
        resume_fore,
        "Resume",
    );
    if interactive {
        out.actions.push(ActionRegion {
            id: "resume",
            center: [resume_x + resume_w * 0.5, cy],
            size: [resume_w, bh],
            rotation: 0.,
        });
    }

    out.push_mesh(UI_LAYER, Z + 9, m);
}
