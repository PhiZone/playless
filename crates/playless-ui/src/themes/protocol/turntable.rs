use super::*;

pub(super) fn draw(out: &mut FramePacket, l: &Layout, menu: &MenuView) {
    let motion = &menu.motion;
    let finished = motion.finished;
    let [x, y] = l.center;
    let scrub = menu.scrub;
    let r = l.r;
    let entry = motion.at(0., 0.47);
    let mut m = mesh();
    let polar = |angle: f32, dist: f32| [x + angle.sin() * r * dist, y - angle.cos() * r * dist];

    // The touch surface never moves. Its rings assemble from the hub outward.
    let shadow = [x, y + r * 0.05];
    ring(
        &mut m,
        shadow,
        [r * 0.91, r * 1.154],
        [alpha(INK, 0.44 * entry), alpha(INK, 0.)],
        1.,
    );
    ring(&mut m, l.center, [0., r * 1.034], [INK; 2], 1.);
    ring(
        &mut m,
        l.center,
        [r * 1.014, r * 1.034],
        [alpha(PAPER, 0.92); 2],
        entry,
    );
    let t = motion.elapsed;
    let played = if finished {
        motion.at(0.12, 0.64)
    } else {
        menu.progress
    };
    let active = if finished || menu.dragging || menu.scrub > 0. {
        played
    } else {
        played * motion.at(0.04, 0.58)
    };
    let a = 1. - scrub;
    for i in 0..160 {
        let f = i as f32 / 160.;
        let angle = TAU * f;
        let reveal = motion.at(0.04 + f * 0.29, 0.31);
        let volume = motion.wave.get(i).copied().unwrap_or(0.);
        let height = if motion.live_spectrum {
            0.018 + volume * 0.16
        } else {
            (if i % 10 == 0 {
                0.073
            } else if i % 5 == 0 {
                0.05
            } else {
                0.026
            }) + volume * 0.083
        };
        let color = alpha(INK, if finished || f < active { a } else { a * 0.47 });
        let width = if i % 10 == 0 { 0.017 } else { 0.01 };
        line(
            &mut m,
            polar(angle, 1.06),
            polar(angle, 1.06 + height * reveal),
            (r * width).max(0.9),
            color,
        );
    }
    // Wide and narrow lobes of reflected light move slowly across the grooves.
    for i in 0..=192 {
        let angle = TAU * i as f32 / 192.;
        let az = angle + 0.67 + 0.19 * (t * 0.61).sin();
        let spec = az.cos().powi(12) * 0.25 + (az + 1.64).cos().powi(26) * 0.14;
        let c = 0.088 + spec;
        let tint = [c, c + 0.008, c + 0.016, 1.];
        strip(
            &mut m,
            vertex(polar(angle, 0.), tint),
            vertex(polar(angle, 0.939), tint),
            i != 0,
        );
    }
    for i in 0..14 {
        let groove = r * (0.545 + 0.026 * i as f32);
        ring(
            &mut m,
            l.center,
            [groove, groove + (r * 0.005).max(0.7)],
            [alpha(INK, 0.48); 2],
            entry,
        );
        if i % 4 == 0 {
            ring(
                &mut m,
                l.center,
                [groove + r * 0.01, groove + r * 0.014],
                [alpha(WHITE, 0.23); 2],
                entry,
            );
        }
    }
    ring(
        &mut m,
        l.center,
        [r * 0.91, r * 0.915],
        [alpha(PAPER, 0.62); 2],
        entry,
    );
    ring(
        &mut m,
        l.center,
        [r * 0.954, r * 0.997],
        [rgb(0x484b4b); 2],
        1.,
    );
    ring(
        &mut m,
        l.center,
        [r * 0.954, r * 0.997],
        [YELLOW; 2],
        active,
    );
    if !finished {
        let point = polar(TAU * active, 0.98);
        let size = r * (if menu.seekable { 0.064 } else { 0.036 } + scrub * 0.02);
        ring(&mut m, point, [0., size * 1.21], [INK; 2], 1.);
        ring(&mut m, point, [0., size], [WHITE; 2], 1.);
        ring(&mut m, point, [0., size * 0.53], [INK; 2], 1.);
    }
    let has_art = menu.data.artwork.is_some();
    let hub_ink = if finished || has_art { YELLOW } else { INK };
    let hub = if finished || has_art {
        rgb(0x161817)
    } else {
        YELLOW
    };
    ring(&mut m, l.center, [0., r * 0.517], [INK; 2], 1.);
    ring(&mut m, l.center, [0., r * 0.494], [hub; 2], 1.);
    out.push_mesh(UI_LAYER, Z + 4, m);

    if let Some((id, aspect)) = menu.data.artwork {
        let mut cover = mesh();
        cover.texture = id;
        let tint = if finished { 0.44 } else { 0.69 };
        let color = [tint, tint, tint, 1.];
        for i in 0..=128 {
            let (s, c) = (TAU * i as f32 / 128.).sin_cos();
            strip(
                &mut cover,
                vertex(l.center, color),
                MeshVertex {
                    pos: [x + c * r * 0.494, y + s * r * 0.494],
                    uv: [
                        0.5 + 0.5 * c / aspect.max(1.),
                        0.5 + 0.5 * s * aspect.min(1.),
                    ],
                    color,
                },
                i > 0,
            );
        }
        out.push_mesh(UI_LAYER, Z + 5, cover);
    }
    let mut rim = mesh();
    ring(
        &mut rim,
        l.center,
        [r * 0.458, r * 0.465],
        [alpha(hub_ink, 0.59); 2],
        entry,
    );
    for i in 0..4 {
        let theta = FRAC_PI_2 * i as f32 + t * 0.32;
        line(
            &mut rim,
            polar(theta, 0.436),
            polar(theta, 0.483),
            r * 0.012,
            hub_ink,
        );
    }
    out.push_mesh(UI_LAYER, Z + 6, rim);
    if finished {
        let reveal = motion.at(0.28, 0.42);
        if let Some((id, aspect)) = menu.data.grade_image {
            let side = r * (1.01 + 0.24 * (1. - reveal));
            out.push_quad(
                UI_LAYER,
                Z + 7,
                QuadDraw::textured(
                    id,
                    l.center,
                    [side * aspect.min(1.), side / aspect.max(1.)],
                    0.,
                    [0., 0., 1., 1.],
                    alpha(WHITE, reveal),
                    BlendMode::Alpha,
                ),
            );
        } else {
            display_label(
                out,
                l.center,
                r * 0.32,
                r * 0.73,
                Center,
                alpha(YELLOW, reveal),
                menu.data.grade,
            );
        }
    } else {
        for (i, dx) in [-0.111, 0.111].into_iter().enumerate() {
            let k = motion.at(0.13 + 0.07 * i as f32, 0.32);
            rect(
                out,
                Z + 7,
                [x + dx * r, y - r * 0.19 * (1. - k)],
                [0.134 * r, r * 0.38 * k],
                alpha(hub_ink, 1. - scrub * 2.),
            );
        }
        if scrub > 0.5 {
            let time_alpha = 2. * scrub - 1.;
            display_label(
                out,
                [x, y - r * 0.08],
                r * 0.204,
                r * 0.78,
                Center,
                alpha(hub_ink, time_alpha),
                timestamp(menu.time),
            );
            display_label(
                out,
                [x, y + r * 0.13],
                r * 0.10,
                r * 0.68,
                Center,
                alpha(hub_ink, time_alpha),
                format!("/ {}", timestamp(menu.duration)),
            );
        }
    }
    if l.wide && a > 0.004 {
        let u = l.unit;
        let cy = l.origin[1] + l.size[1] * 0.889;
        let k = a * motion.at(0.46, 0.39);
        let caption = if finished {
            format!("RANK   /   {}", menu.data.grade)
        } else if menu.seekable {
            "DRAG RING TO SEEK".into()
        } else {
            "PLAYBACK PAUSED".into()
        };
        let width = if finished { 122. } else { 162. } * u;
        rect(out, Z + 8, [x, cy], [width, 24. * u], alpha(INK, k));
        body_label(
            out,
            [x, cy],
            9.5 * u,
            width - 16. * u,
            Center,
            alpha(PAPER, k),
            caption,
        );
    }
}
