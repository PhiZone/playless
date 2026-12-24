//! Convex clip masks in pixel space. Preserve UV and tint at every new vertex.
use crate::pzc::{Axis, EvalRegion, EvalShape, EvalShapeKind, Mat2D, StageLayout};
use playless_draw::{MeshDraw, MeshVertex, QuadDraw, RenderLayer};

#[derive(Clone, Copy)]
struct Plane([f64; 3]);

impl Plane {
    fn distance(&self, v: MeshVertex) -> f64 {
        let [x, y, c] = self.0;
        x * f64::from(v.pos[0]) + y * f64::from(v.pos[1]) + c
    }
}

#[derive(Default)]
pub(super) struct Clip {
    planes: Vec<Plane>,
}

impl Clip {
    pub fn from_region(region: &EvalRegion, stage: &StageLayout) -> Option<Self> {
        let [x, y] = stage.px_to_stage([0., 0.]);
        let k = stage.px_per_du.recip();
        let pixel_to_stage = Mat2D::translation(x, y).mul(Mat2D::scale(k, k));
        let mut clip = Self::default();
        clip.add_region(region, pixel_to_stage)?;
        Some(clip)
    }

    fn add_region(&mut self, region: &EvalRegion, to_stage: Mat2D) -> Option<()> {
        match region {
            EvalRegion::Placed {
                shape,
                space_inv: Some(inverse),
                ..
            } => self.add_shape(shape, inverse.mul(to_stage)),
            EvalRegion::Placed { .. } => self.empty(),
            EvalRegion::Intersect(a, b) => {
                self.add_region(a, to_stage)?;
                self.add_region(b, to_stage)
            }
            _ => None,
        }
    }

    fn empty(&mut self) -> Option<()> {
        self.planes.push(Plane([0., 0., -1.]));
        Some(())
    }

    fn add_shape(&mut self, shape: &EvalShape, to_parent: Mat2D) -> Option<()> {
        let Some(inv) = shape.inv_transform else {
            return self.empty();
        };
        let m = inv.mul(to_parent);
        // dot(normal, local) <= offset. Pull the inequality back to output pixels.
        let mut plane = |[x, y]: [f64; 2], offset: f64| {
            self.planes.push(Plane([
                -x * m.a - y * m.b,
                -x * m.c - y * m.d,
                offset - x * m.tx - y * m.ty,
            ]));
        };
        match &shape.kind {
            EvalShapeKind::Empty => return self.empty(),
            EvalShapeKind::Plane => (),
            EvalShapeKind::Use(inner) => return self.add_shape(inner, m),
            EvalShapeKind::Intersect(parts) => {
                for part in parts {
                    self.add_shape(part, m)?;
                }
            }
            EvalShapeKind::HalfPlane {
                unit_normal,
                offset,
                ..
            } => plane(*unit_normal, *offset),
            EvalShapeKind::Strip {
                axis, half_width, ..
            } => {
                let [x, y] = match axis {
                    Axis::X => [1., 0.],
                    Axis::Y => [0., 1.],
                };
                plane([x, y], *half_width);
                plane([-x, -y], *half_width);
            }
            EvalShapeKind::Rect {
                half_size: [x, y], ..
            } => {
                plane([1., 0.], *x);
                plane([-1., 0.], *x);
                plane([0., 1.], *y);
                plane([0., -1.], *y);
            }
            _ => return None,
        }
        Some(())
    }

    fn inside(&self, vertices: &[MeshVertex]) -> bool {
        self.planes
            .iter()
            .all(|p| vertices.iter().all(|&v| p.distance(v) >= 0.))
    }

    fn polygon(&self, mut input: Vec<MeshVertex>, out: &mut MeshDraw) {
        let mut next = Vec::with_capacity(input.len() + 2);
        for plane in &self.planes {
            let Some(mut prev) = input.last().copied() else {
                return;
            };
            let mut d0 = plane.distance(prev);
            next.clear();
            for &curr in &input {
                let d1 = plane.distance(curr);
                if (d0 < 0. && d1 > 0.) || (d0 > 0. && d1 < 0.) {
                    let u = (d0 / (d0 - d1)) as f32;
                    let lerp = |a: f32, b: f32| a + (b - a) * u;
                    next.push(MeshVertex {
                        pos: std::array::from_fn(|i| lerp(prev.pos[i], curr.pos[i])),
                        uv: std::array::from_fn(|i| lerp(prev.uv[i], curr.uv[i])),
                        color: std::array::from_fn(|i| lerp(prev.color[i], curr.color[i])),
                    });
                }
                if d1 >= 0. {
                    next.push(curr);
                }
                prev = curr;
                d0 = d1;
            }
            std::mem::swap(&mut input, &mut next);
        }
        if input.len() < 3 {
            return;
        }
        let base = out.vertices.len() as u32;
        for i in 1..input.len() as u32 - 1 {
            out.indices.extend([base, base + i, base + i + 1]);
        }
        out.vertices.extend(input);
    }

    /// Only process geometry appended by this node. Other nodes can share its layer and depth.
    pub fn apply(&self, layer: &mut RenderLayer, quad_start: usize, mesh_start: usize) {
        let mut kept = Vec::new();
        for mesh in layer.meshes.drain(mesh_start..) {
            if self.inside(&mesh.vertices) {
                kept.push(mesh);
                continue;
            }
            let mut out = MeshDraw {
                texture: mesh.texture,
                blend: mesh.blend,
                vertices: vec![],
                indices: vec![],
            };
            for tri in mesh.indices.chunks_exact(3) {
                self.polygon(
                    tri.iter().map(|&i| mesh.vertices[i as usize]).collect(),
                    &mut out,
                );
            }
            if !out.indices.is_empty() {
                kept.push(out);
            }
        }
        layer.meshes.extend(kept);
        let mut i = quad_start;
        while i < layer.quads.len() {
            let q = &layer.quads[i];
            let corners = quad_vertices(q);
            if self.inside(&corners) {
                i += 1;
                continue;
            }
            let mut out = MeshDraw {
                texture: q.texture,
                blend: q.blend,
                vertices: vec![],
                indices: vec![],
            };
            self.polygon(corners.to_vec(), &mut out);
            if !out.indices.is_empty() {
                layer.meshes.push(out);
            }
            layer.quads.remove(i);
        }
    }
}

fn quad_vertices(quad: &QuadDraw) -> [MeshVertex; 4] {
    let (s, c) = quad.rotation.sin_cos();
    let [u0, v0, u1, v1] = quad.uv_rect;
    [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(|[u, v]| {
        let x = (u - 0.5) * quad.size[0];
        let y = (v - 0.5) * quad.size[1];
        MeshVertex {
            pos: [quad.pos[0] + x * c - y * s, quad.pos[1] + x * s + y * c],
            uv: [u0 + u * (u1 - u0), v0 + v * (v1 - v0)],
            color: quad.color,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pzc::EdgeKind;
    use playless_draw::{BlendMode, FramePacket, TextureId};

    #[test]
    fn rotated_strip_clips_only_current_node_and_interpolates_uv() {
        let stage = StageLayout::from_aspect([200., 200.], [200, 200], 1.);
        let shape = EvalShape::new(
            Mat2D::IDENTITY,
            EvalShapeKind::Strip {
                axis: Axis::X,
                half_width: 10.,
                edge: EdgeKind::Closed,
            },
        );
        let clip = Clip::from_region(
            &EvalRegion::place(shape.into(), Mat2D::rotation_deg(90.)),
            &stage,
        )
        .unwrap();
        let quad = QuadDraw::textured(
            TextureId(7),
            [100., 100.],
            [40., 40.],
            0.,
            [0., 0., 1., 1.],
            [1.; 4],
            BlendMode::Alpha,
        );
        let mut packet = FramePacket::default();
        packet.push_quad(0, 1, quad);
        packet.push_quad(0, 1, quad);
        let layer = &mut packet.layers[0];
        clip.apply(layer, 1, 0);
        assert_eq!(layer.quads, vec![quad]);
        let mesh = &layer.meshes[0];
        assert_eq!(mesh.texture, TextureId(7));
        assert_eq!(mesh.indices.len(), 6);
        for v in &mesh.vertices {
            assert!((v.pos[1] - 100.).abs() == 10.);
            assert!((v.uv[1] - (v.pos[1] - 80.) / 40.).abs() < 1e-6);
        }
    }
}
