use super::*;

pub(super) fn background(out: &mut FramePacket, l: &Layout, motion: &Motion, a: f32) {
    let [w, h] = out.resolution;
    let u = l.unit;
    rect(out, Z, [w * 0.5, h * 0.5], [w, h], alpha(PAPER, a));
    let mut m = mesh();
    let [x, y] = l.center;
    let r = l.r;
    let time = motion.elapsed;
    let end = if l.wide { h } else { y + r * 1.34 };
    let slope = if l.wide { 0.56 } else { 0.84 };
    // Keep the diagonal anchored behind the spindle while its edge draws down.
    let edge = |dy: f32| x + (y - dy) * slope - r * 0.71;
    let stop = end * motion.at(0., 0.55);
    for (off, width) in [(0., r * 1.42), (r * 1.46, r * 0.036)] {
        polygon(
            &mut m,
            &[
                [edge(0.) + off, 0.],
                [edge(0.) + off + width, 0.],
                [edge(stop) + off + width, stop],
                [edge(stop) + off, stop],
            ],
            alpha(YELLOW, a),
        );
    }
    // Topographic lines fade into the paper before they reach the readouts.
    for (cx, cy, phase) in [(w, -r * 0.7, 0.), (-r * 0.4, y + r * 0.49, 2.)] {
        for i in 0..19 {
            let k = i as f32 / 18.;
            let c = alpha(INK, a * (1. - k) * 0.21);
            let drift = time * 0.42 + k * 0.87 + phase;
            for j in 0..=96 {
                let angle = TAU * j as f32 / 96.;
                let (s, b) = angle.sin_cos();
                let height = 1.
                    + 0.11 * (4. * angle + drift).sin()
                    + 0.06 * (7. * angle - drift * 0.85).cos();
                let radius = (0.85 + k * 0.92) * height;
                let p = |d: f32| vertex([cx + b * d * 1.33, cy + s * d], c);
                strip(
                    &mut m,
                    p(radius * r),
                    p(radius * r + (u * 0.82).max(0.85)),
                    j != 0,
                );
            }
        }
    }
    // A dot screen and four registration crosses frame the circular control.
    for i in -13..=13 {
        for j in -12..=12 {
            let dist = (i as f32).hypot(j as f32);
            if dist > 10. && dist < 16. {
                let p = [x + i as f32 * r * 0.098, y + j as f32 * r * 0.098];
                let dot = (u * 1.25).max(1.);
                plate(
                    &mut m,
                    p,
                    [dot, dot],
                    0.,
                    alpha(INK, 0.22 * a * (16. - dist) / 6.),
                );
            }
        }
    }
    for sx in [-1., 1.] {
        for sy in [-1., 1.] {
            let px = x + sx * r * 1.095;
            let py = y + sy * r * 1.02;
            let b = 4.2 * u;
            for (dx, dy) in [(b, 0.), (0., b)] {
                line(
                    &mut m,
                    [px - dx, py - dy],
                    [px + dx, py + dy],
                    u.max(1.),
                    alpha(INK, 0.72 * a),
                );
            }
        }
    }
    if motion.finished {
        // The score sheet opens out of the same diagonal, below the record on portrait screens.
        let k = motion.at(0., 0.27);
        let x0 = if l.wide {
            l.panel_x - l.size[0] * 0.031
        } else {
            0.
        };
        let y0 = l.origin[1] + l.size[1] * if l.wide { 0.137 } else { 0.429 };
        let cut = if l.wide { u * 20. } else { 0. };
        let y1 = y0 + (h - y0) * k;
        let c = cut.min(y1 - y0);
        polygon(
            &mut m,
            &[[x0 + c, y0], [w, y0], [w, y1], [x0, y1], [x0, y0 + c]],
            alpha(INK, a),
        );
        // Index ticks at the binding, with one wider yellow marker.
        if l.wide {
            for i in 0..26 {
                let y = y0 + cut + (i as f32 + 1.) * l.size[1] * 0.029;
                if y < y1 {
                    let size = if i % 5 == 0 { 6. } else { 3. };
                    line(
                        &mut m,
                        [x0, y],
                        [x0 + size * u, y],
                        u,
                        alpha(PAPER, 0.45 * a),
                    );
                }
            }
            plate(
                &mut m,
                [x0, y0 + cut],
                [4. * u, (y1 - y0 - c).min(30. * u)],
                0.,
                alpha(YELLOW, a),
            );
        }
    }
    let mh = if l.wide { h * 0.168 } else { l.unit * 59. };
    marquee(
        &mut m,
        w,
        h - mh * 0.78,
        mh,
        time,
        if motion.finished {
            alpha(rgb(0x8b8d82), 0.20 * a)
        } else {
            alpha(INK, 0.105 * a)
        },
    );
    out.push_mesh(UI_LAYER, Z + 1, m);
}

// Stencil wordmark. Intersect diagonal hatch lines with each letter's contours.
// Coordinates stay in glyph space so the pattern travels with the lettering.
fn marquee(m: &mut MeshDraw, w: f32, y: f32, h: f32, t: f32, ink: Color) {
    const P: &[Point] = &[
        [0., 0.],
        [6., 0.],
        [7., 1.],
        [7., 4.5],
        [6., 5.5],
        [2.3, 5.5],
        [2.3, 8.],
        [0., 8.],
    ];
    const COUNTER: &[Point] = &[[2.3, 1.9], [4.7, 1.9], [4.7, 3.6], [2.3, 3.6]];
    const L: &[Point] = &[
        [0., 0.],
        [2.3, 0.],
        [2.3, 6.],
        [6.5, 6.],
        [6.5, 8.],
        [0., 8.],
    ];
    const A: &[Point] = &[
        [0., 8.],
        [2.35, 0.],
        [5.65, 0.],
        [8., 8.],
        [5.5, 8.],
        [5.1, 6.4],
        [2.9, 6.4],
        [2.5, 8.],
    ];
    const EYE: &[Point] = &[[3.25, 4.7], [4., 1.98], [4.75, 4.7]];
    const Y: &[Point] = &[
        [0., 0.],
        [2.6, 0.],
        [4., 3.],
        [5.4, 0.],
        [8., 0.],
        [5.15, 5.2],
        [5.15, 8.],
        [2.85, 8.],
        [2.85, 5.2],
    ];
    const E: &[Point] = &[
        [0., 0.],
        [6.6, 0.],
        [6.6, 1.9],
        [2.3, 1.9],
        [2.3, 3.1],
        [6., 3.1],
        [6., 4.9],
        [2.3, 4.9],
        [2.3, 6.1],
        [6.6, 6.1],
        [6.6, 8.],
        [0., 8.],
    ];
    const S: &[Point] = &[
        [1., 0.],
        [7., 0.],
        [7., 1.9],
        [2.3, 1.9],
        [2.3, 3.],
        [6., 3.],
        [7., 4.],
        [7., 7.],
        [6., 8.],
        [0., 8.],
        [0., 6.1],
        [4.7, 6.1],
        [4.7, 5.],
        [1., 5.],
        [0., 4.],
        [0., 1.],
    ];
    let none: &[Point] = &[];
    let letters = [
        (P, COUNTER, 7.4),
        (L, none, 6.6),
        (A, EYE, 7.5),
        (Y, none, 8.3),
        (L, none, 6.9),
        (E, none, 7.),
        (S, none, 7.4),
        (S, none, 10.),
    ];
    let scale = h / 8.;
    let period = letters.iter().map(|g| g.2).sum::<f32>() * scale;
    let mut x = -(t * 0.047).fract() * period;
    while x < w {
        for (outer, inner, advance) in letters {
            if x + 8. * scale > 0. && x < w {
                for i in 1..32 {
                    let intercept = i as f32 * 0.5;
                    let mut cuts = [0.; 16];
                    let mut n = 0;
                    for contour in [outer, inner] {
                        for edge in contour
                            .windows(2)
                            .map(|p| (p[0], p[1]))
                            .chain(contour.last().zip(contour.first()).map(|(&p, &q)| (p, q)))
                        {
                            let (p, q) = edge;
                            let a = p[0] + p[1];
                            let b = q[0] + q[1];
                            if (a > intercept) != (b > intercept) {
                                cuts[n] = p[0] + (q[0] - p[0]) * (intercept - a) / (b - a);
                                n += 1;
                            }
                        }
                    }
                    cuts[..n].sort_unstable_by(f32::total_cmp);
                    let p = |u: f32| [x + u * scale, y + (intercept - u) * scale];
                    for seg in cuts[..n].as_chunks::<2>().0 {
                        line(m, p(seg[0]), p(seg[1]), scale * 0.13, ink);
                    }
                }
            }
            x += advance * scale;
        }
    }
}
