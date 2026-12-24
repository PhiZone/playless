use super::*;

/// Run on the host clock. The countdown fill is independent of playback rate.
pub(super) fn countdown(out: &mut FramePacket, ms: u32, duration_ms: u32, elapsed: f32) {
    let [w, h] = out.resolution;
    let [x, y] = [w * 0.5, h * 0.5];
    let r = (h * 0.18).min(w * 0.222);
    let enter = ease(elapsed, 0., 0.23);
    let exit = (ms as f32 / 210.).min(1.);
    let a = enter * exit;
    let beat = (999 - ms.saturating_sub(1) % 1000) as f32 * 0.001;
    let pulse = ease(beat, 0., 0.37);
    rect(out, Z, [x, y], [w, h], alpha(rgb(0x0b0d0c), a * 0.52));
    let mut m = mesh();
    // Two traversing rails and inward-facing arrows mark the beat.
    for sign in [-1., 1.] {
        let sx = x + sign * r * (1.59 + 0.15 * (1. - pulse));
        let stop = sx + (if sign > 0. { w - sx } else { -sx }) * enter;
        line(
            &mut m,
            [sx, y],
            [stop, y],
            r * 0.022,
            alpha(WHITE, a * 0.45),
        );
        for i in 0..3 {
            let f = i as f32;
            let px = x + sign * r * (1.19 + f * 0.144 + 0.15 * (1. - pulse));
            let strength = (1. - 0.26 * f) * (0.7 + 0.3 * (TAU * (beat - 0.12 * f)).cos());
            chevron(
                &mut m,
                [px, y],
                -sign * r * 0.21,
                -sign * r * 0.083,
                alpha(YELLOW, a * strength),
            );
        }
        for j in 0..7 {
            let px = sx + sign * r * (0.15 + 0.087 * j as f32);
            line(
                &mut m,
                [px, y - r * 0.055],
                [px + 0.035 * r, y + r * 0.055],
                r * 0.025,
                alpha(PAPER, a * 0.53),
            );
        }
    }
    let top = y - r * 0.85;
    let bottom = top + r * 1.7 * enter;
    let left = |sy: f32| x - r * 0.87 - (sy - y) * 0.31;
    let width = r * 1.74;
    let slant = |offset: f32, width: f32| {
        [
            [left(top) + offset, top],
            [left(top) + offset + width, top],
            [left(bottom) + offset + width, bottom],
            [left(bottom) + offset, bottom],
        ]
    };
    polygon(&mut m, &slant(0., width), alpha(PAPER, a));
    // Identical slopes keep the leading edge attached through both endpoints.
    let total_ms = duration_ms.max(1) as f32;
    let fill = (ms as f32 / total_ms).min(1.) * width;
    polygon(&mut m, &slant(0., fill), alpha(YELLOW, a));
    polygon(
        &mut m,
        &slant(width + 0.045 * r, r * 0.037),
        alpha(YELLOW, a),
    );
    polygon(&mut m, &slant(-0.082 * r, r * 0.037), alpha(PAPER, a));
    let tag = [x, y - 0.865 * r];
    let k = ease(elapsed, 0.04, 0.21) * exit;
    plate(
        &mut m,
        [x - 0.73 * r, tag[1] - 0.137 * r],
        [1.46 * r, 0.274 * r],
        0.,
        alpha(INK, k),
    );
    for j in 0..3 {
        let px = x + (j as f32 - 1.) * r * 0.46;
        let rem = (ms as f32 * 0.001 - j as f32).clamp(0., 1.);
        plate(
            &mut m,
            [px - r * 0.206, y + 0.956 * r],
            [r * 0.412, r * 0.055],
            0.,
            alpha(WHITE, a * 0.30),
        );
        plate(
            &mut m,
            [px - r * 0.206, y + 0.956 * r],
            [r * 0.412 * rem, r * 0.055],
            0.,
            alpha(YELLOW, a),
        );
    }
    out.push_mesh(UI_LAYER, Z + 1, m);
    out.push_text(
        UI_LAYER,
        Z + 1,
        type_run(
            FontId::PROTOCOL_BODY,
            tag,
            r * 0.119,
            r * 1.27,
            Center,
            alpha(WHITE, k),
            "RESUMING IN",
        ),
    );
    let digit = type_run(
        FontId::PROTOCOL_DISPLAY,
        [x, y + 0.05 * r],
        r * 0.99,
        r * 1.16,
        Center,
        alpha(INK, k),
        ms.div_ceil(1000).to_string(),
    );
    out.push_text(UI_LAYER, Z + 1, digit);
}
