use std::io::Cursor;

use image::AnimationDecoder;
use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::imageops::FilterType;

use crate::error::AssetError;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureHandle(pub u32);

impl TextureHandle {
    pub const WHITE: Self = Self(0);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl TextureData {
    pub fn solid_white() -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: vec![255, 255, 255, 255],
        }
    }

    /// Deterministic checkerboard texture for cross-platform UV & filtering tests.
    pub fn checkerboard(size: u32, tile: u32) -> Self {
        let size = size.max(2);
        let tile = tile.max(1);
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let even = ((x / tile) + (y / tile)).is_multiple_of(2);
                if even {
                    rgba.extend_from_slice(&[38, 46, 62, 255]);
                } else {
                    rgba.extend_from_slice(&[54, 66, 88, 255]);
                }
            }
        }
        Self {
            width: size,
            height: size,
            rgba,
        }
    }

    /// Decodes PNG, JPEG, WebP, or GIF bytes into RGBA8.
    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, AssetError> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| AssetError(format!("failed to decode image texture: {e}")))?
            .to_rgba8();
        let (width, height) = img.dimensions();
        Ok(Self {
            width,
            height,
            rgba: img.into_raw(),
        })
    }

    /// Reads image pixel dimensions `[width, height]` from encoded header bytes without
    /// decoding the full pixel buffer.
    pub fn image_dimensions(bytes: &[u8]) -> Result<[u32; 2], AssetError> {
        let reader = image::ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| AssetError(format!("failed to guess image format: {e}")))?;
        let (w, h) = reader
            .into_dimensions()
            .map_err(|e| AssetError(format!("failed to read image dimensions: {e}")))?;
        Ok([w, h])
    }

    /// Downscales this texture proportionally if either dimension exceeds `max_dim`,
    /// preserving aspect ratio and preventing GPU `max_texture_dimension_2d` panics.
    /// Returns `None` when the texture already fits within `max_dim`.
    pub fn downscaled_to_max_dim(&self, max_dim: u32) -> Option<Self> {
        let limit = max_dim.max(1);
        if self.width <= limit && self.height <= limit {
            return None;
        }
        let max_side = self.width.max(self.height).max(1) as f64;
        let scale = limit as f64 / max_side;
        let new_w = ((self.width as f64 * scale).round() as u32).clamp(1, limit);
        let new_h = ((self.height as f64 * scale).round() as u32).clamp(1, limit);
        let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())?;
        let resized = image::imageops::resize(&img, new_w, new_h, FilterType::Triangle);
        Some(Self {
            width: new_w,
            height: new_h,
            rgba: resized.into_raw(),
        })
    }

    /// Encodes this RGBA8 texture into PNG bytes.
    pub fn encode_png(&self) -> Result<Vec<u8>, AssetError> {
        use image::ImageEncoder;
        let mut out = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut out);
        encoder
            .write_image(
                &self.rgba,
                self.width,
                self.height,
                image::ExtendedColorType::Rgba8,
            )
            .map_err(|e| AssetError(format!("failed to encode PNG texture: {e}")))?;
        Ok(out)
    }

    /// Crops a rectangular region `[x, y, w, h]` out of this RGBA8 texture.
    pub fn crop(&self, x: u32, y: u32, w: u32, h: u32) -> Result<Self, AssetError> {
        if w == 0 || h == 0 || x.saturating_add(w) > self.width || y.saturating_add(h) > self.height
        {
            return Err(AssetError(format!(
                "invalid crop ({x}, {y}, {w}, {h}) for {}x{} texture",
                self.width, self.height
            )));
        }
        let mut out = vec![0u8; (w * h * 4) as usize];
        let src_stride = (self.width * 4) as usize;
        let dst_stride = (w * 4) as usize;
        let x_off = (x * 4) as usize;
        for row in 0..h as usize {
            let src_start = (y as usize + row) * src_stride + x_off;
            let dst_start = row * dst_stride;
            out[dst_start..dst_start + dst_stride]
                .copy_from_slice(&self.rgba[src_start..src_start + dst_stride]);
        }
        Ok(Self {
            width: w,
            height: h,
            rgba: out,
        })
    }

    /// Produces a blurred and luminance-scaled background texture (matching PhiZone Player's
    /// `backgroundBlur` + `backgroundLuminance` preprocessing in milliseconds).
    pub fn blurred_and_dimmed(&self, blur_amount: f32, luminance: f32) -> Self {
        let lum = luminance.clamp(0.0, 1.0);
        let blur_px = (115.0 * blur_amount.max(0.0)).max(0.0);

        let (work_w, work_h, mut buf, effective_radius) = if blur_px > 12.0 && self.width > 480 {
            let scale = 480.0 / self.width as f32;
            let nw = (self.width as f32 * scale).round().max(16.0) as u32;
            let nh = (self.height as f32 * scale).round().max(16.0) as u32;
            let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
                .expect("valid texture rgba buffer");
            let resized = image::imageops::resize(&img, nw, nh, FilterType::Triangle);
            (
                nw,
                nh,
                resized.into_raw(),
                (blur_px * scale).round() as usize,
            )
        } else {
            (
                self.width,
                self.height,
                self.rgba.clone(),
                blur_px.round() as usize,
            )
        };

        if effective_radius > 0 {
            let r = effective_radius.min(work_w.max(work_h) as usize);
            let mut scratch = vec![0u8; buf.len()];
            for _ in 0..3 {
                box_blur_h(&buf, &mut scratch, work_w as usize, work_h as usize, r);
                box_blur_v(&scratch, &mut buf, work_w as usize, work_h as usize, r);
            }
        }

        if (lum - 1.0).abs() > 1e-4 {
            for px in buf.as_chunks_mut::<4>().0 {
                px[0] = ((px[0] as f32) * lum).round().clamp(0.0, 255.0) as u8;
                px[1] = ((px[1] as f32) * lum).round().clamp(0.0, 255.0) as u8;
                px[2] = ((px[2] as f32) * lum).round().clamp(0.0, 255.0) as u8;
                px[3] = 255;
            }
        } else {
            for px in buf.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
        }

        Self {
            width: work_w,
            height: work_h,
            rgba: buf,
        }
    }

    /// Produces a desaturated and dimmed variant (ideal for outer backdrop areas outside a
    /// clamped playfield stage).
    pub fn desaturated_and_dimmed(&self, saturation: f32, dim_factor: f32) -> Self {
        let sat = saturation.clamp(0.0, 1.0);
        let dim = dim_factor.clamp(0.0, 1.0);
        let mut rgba = self.rgba.clone();
        for px in rgba.as_chunks_mut::<4>().0 {
            let r = px[0] as f32;
            let g = px[1] as f32;
            let b = px[2] as f32;
            let y = 0.299 * r + 0.587 * g + 0.114 * b;
            px[0] = ((y + (r - y) * sat) * dim).round().clamp(0.0, 255.0) as u8;
            px[1] = ((y + (g - y) * sat) * dim).round().clamp(0.0, 255.0) as u8;
            px[2] = ((y + (b - y) * sat) * dim).round().clamp(0.0, 255.0) as u8;
            px[3] = 255;
        }
        Self {
            width: self.width,
            height: self.height,
            rgba,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.rgba.len()
    }

    /// Number of mip levels in a full chain down to 1x1.
    pub fn mip_level_count(&self) -> u32 {
        let max_dim = self.width.max(self.height).max(1);
        u32::BITS - max_dim.leading_zeros()
    }

    /// Box-filters this mip level into the next smaller level using alpha-weighted color
    /// averaging, avoiding dark fringes around transparent edges.
    pub fn downsample_mip(&self) -> Self {
        let sw = self.width.max(1) as usize;
        let sh = self.height.max(1) as usize;
        let dw = (sw / 2).max(1);
        let dh = (sh / 2).max(1);
        let mut rgba = vec![0u8; dw * dh * 4];
        let x_scale = sw as f32 / dw as f32;
        let y_scale = sh as f32 / dh as f32;

        for dy in 0..dh {
            let y0 = dy as f32 * y_scale;
            let y1 = ((dy + 1) as f32 * y_scale).min(sh as f32);
            let sy_start = (y0.floor() as usize).min(sh - 1);
            let sy_end = (y1.ceil() as usize).clamp(sy_start + 1, sh);
            for dx in 0..dw {
                let x0 = dx as f32 * x_scale;
                let x1 = ((dx + 1) as f32 * x_scale).min(sw as f32);
                let sx_start = (x0.floor() as usize).min(sw - 1);
                let sx_end = (x1.ceil() as usize).clamp(sx_start + 1, sw);
                let mut sum_w = 0.0_f32;
                let mut sum_alpha = 0.0_f32;
                let mut sum_r = 0.0_f32;
                let mut sum_g = 0.0_f32;
                let mut sum_b = 0.0_f32;
                for sy in sy_start..sy_end {
                    let wy = (y1.min((sy + 1) as f32) - y0.max(sy as f32)).max(0.0);
                    if wy <= 0.0 {
                        continue;
                    }
                    let row = sy * sw * 4;
                    for sx in sx_start..sx_end {
                        let wx = (x1.min((sx + 1) as f32) - x0.max(sx as f32)).max(0.0);
                        if wx <= 0.0 {
                            continue;
                        }
                        let w = wx * wy;
                        let idx = row + sx * 4;
                        let a = self.rgba[idx + 3] as f32;
                        sum_w += w;
                        sum_alpha += a * w;
                        sum_r += self.rgba[idx] as f32 * a * w;
                        sum_g += self.rgba[idx + 1] as f32 * a * w;
                        sum_b += self.rgba[idx + 2] as f32 * a * w;
                    }
                }
                if sum_w <= 0.0 || sum_alpha <= 0.0 {
                    continue;
                }
                let out = (dy * dw + dx) * 4;
                rgba[out] = (sum_r / sum_alpha).round().clamp(0.0, 255.0) as u8;
                rgba[out + 1] = (sum_g / sum_alpha).round().clamp(0.0, 255.0) as u8;
                rgba[out + 2] = (sum_b / sum_alpha).round().clamp(0.0, 255.0) as u8;
                rgba[out + 3] = (sum_alpha / sum_w).round().clamp(0.0, 255.0) as u8;
            }
        }

        Self {
            width: dw as u32,
            height: dh as u32,
            rgba,
        }
    }
}

/// Finite animated raster image (GIF or APNG) pre-packed at load time into a
/// single WebGPU-safe sprite sheet for deterministic seek and instanced batching.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimatedTextureAtlas {
    pub sheet: TextureData,
    pub frame_w: u32,
    pub frame_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub frame_count: u32,
    pub frame_end_secs: Vec<f32>,
    pub total_duration_sec: f32,
}

impl AnimatedTextureAtlas {
    /// Decodes an animated GIF or APNG into a single sprite-sheet atlas.
    /// Returns `Ok(None)` when the image has `<= 1` frame (static image).
    pub fn try_from_bytes(bytes: &[u8]) -> Result<Option<Self>, AssetError> {
        let frames = if bytes.starts_with(b"GIF8") {
            let dec = GifDecoder::new(Cursor::new(bytes))
                .map_err(|e| AssetError(format!("failed to decode animated GIF: {e}")))?;
            dec.into_frames()
                .collect_frames()
                .map_err(|e| AssetError(format!("failed to collect GIF frames: {e}")))?
        } else if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            let dec = PngDecoder::new(Cursor::new(bytes))
                .map_err(|e| AssetError(format!("failed to inspect PNG stream: {e}")))?;
            if !dec.is_apng().unwrap_or(false) {
                return Ok(None);
            }
            let apng = dec
                .apng()
                .map_err(|e| AssetError(format!("failed to initialize APNG decoder: {e}")))?;
            apng.into_frames()
                .collect_frames()
                .map_err(|e| AssetError(format!("failed to collect APNG frames: {e}")))?
        } else {
            return Ok(None);
        };

        if frames.len() <= 1 {
            return Ok(None);
        }

        let raw_w = frames[0].buffer().width().max(1);
        let raw_h = frames[0].buffer().height().max(1);
        let count = frames.len() as u32;
        let cols = (count as f32).sqrt().ceil().max(1.0) as u32;
        let rows = count.div_ceil(cols).max(1);

        // Cap sprite sheet dimensions to 2048x2048 so both Native and WebGPU baselines hold it safely.
        const MAX_ATLAS_DIM: f32 = 2048.0;
        let scale_w = MAX_ATLAS_DIM / ((cols * raw_w) as f32);
        let scale_h = MAX_ATLAS_DIM / ((rows * raw_h) as f32);
        let scale = scale_w.min(scale_h).min(1.0);
        let frame_w = ((raw_w as f32 * scale).floor() as u32).max(1);
        let frame_h = ((raw_h as f32 * scale).floor() as u32).max(1);
        let sheet_w = frame_w * cols;
        let sheet_h = frame_h * rows;

        let mut sheet_rgba = vec![0u8; (sheet_w * sheet_h * 4) as usize];
        let mut frame_end_secs = Vec::with_capacity(frames.len());
        let mut total_sec = 0.0_f32;
        let dst_stride = (sheet_w * 4) as usize;

        for (i, frame) in frames.iter().enumerate() {
            let (numer, denom) = frame.delay().numer_denom_ms();
            let raw_ms = if denom == 0 {
                0.0
            } else {
                numer as f32 / denom as f32
            };
            let dur = if raw_ms <= 0.0 {
                1.0 / 60.0
            } else {
                (raw_ms / 1000.0).max(1.0 / 120.0)
            };
            total_sec += dur;
            frame_end_secs.push(total_sec);

            let buf = frame.buffer();
            let resized_owner;
            let src_img = if buf.width() != frame_w || buf.height() != frame_h {
                resized_owner =
                    image::imageops::resize(buf, frame_w, frame_h, FilterType::Triangle);
                &resized_owner
            } else {
                buf
            };
            let col = (i as u32) % cols;
            let row = (i as u32) / cols;
            let dst_x = (col * frame_w) as usize;
            let dst_y = (row * frame_h) as usize;
            let src_raw = src_img.as_raw();
            let row_bytes = (frame_w * 4) as usize;
            for y in 0..frame_h as usize {
                let s_off = y * row_bytes;
                let d_off = (dst_y + y) * dst_stride + dst_x * 4;
                sheet_rgba[d_off..d_off + row_bytes]
                    .copy_from_slice(&src_raw[s_off..s_off + row_bytes]);
            }
        }

        Ok(Some(Self {
            sheet: TextureData {
                width: sheet_w,
                height: sheet_h,
                rgba: sheet_rgba,
            },
            frame_w,
            frame_h,
            cols,
            rows,
            frame_count: count,
            frame_end_secs,
            total_duration_sec: total_sec.max(1e-4),
        }))
    }

    #[inline]
    pub fn frame_uv(&self, frame_idx: u32) -> [f32; 4] {
        let idx = frame_idx.min(self.frame_count.saturating_sub(1));
        let col = idx % self.cols.max(1);
        let row = idx / self.cols.max(1);
        let sw = self.sheet.width.max(1) as f32;
        let sh = self.sheet.height.max(1) as f32;
        let fw = self.frame_w as f32;
        let fh = self.frame_h as f32;
        [
            (col as f32 * fw) / sw,
            (row as f32 * fh) / sh,
            ((col + 1) as f32 * fw) / sw,
            ((row + 1) as f32 * fh) / sh,
        ]
    }

    /// Selects the frame at normalized progress in `[0, 1]`.
    ///
    /// Frame intervals are half-open `[prev_end, end)`: a timestamp exactly at a frame's end
    /// boundary advances to the next frame (consistent with [`Self::frame_uv_at_time`]).
    #[inline]
    pub fn frame_uv_at_progress(&self, progress: f32) -> [f32; 4] {
        let p = progress.clamp(0.0, 1.0);
        let target_t = p * self.total_duration_sec;
        let idx = self
            .frame_end_secs
            .partition_point(|&end_t| end_t <= target_t)
            .min(self.frame_count.saturating_sub(1) as usize) as u32;
        self.frame_uv(idx)
    }

    #[inline]
    pub fn frame_uv_at_time(&self, t_sec: f64) -> [f32; 4] {
        let dur = (self.total_duration_sec as f64).max(1e-4);
        let wrapped = t_sec.rem_euclid(dur) as f32;
        let idx = self
            .frame_end_secs
            .partition_point(|&end_t| end_t <= wrapped)
            .min(self.frame_count.saturating_sub(1) as usize) as u32;
        self.frame_uv(idx)
    }
}

fn box_blur_h(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    let win = (radius * 2 + 1) as u32;
    for y in 0..h {
        let row = y * w * 4;
        let mut sum = [0u32; 3];
        for dx in -(radius as isize)..=(radius as isize) {
            let sx = dx.clamp(0, (w - 1) as isize) as usize;
            let idx = row + sx * 4;
            sum[0] += src[idx] as u32;
            sum[1] += src[idx + 1] as u32;
            sum[2] += src[idx + 2] as u32;
        }
        for x in 0..w {
            let dst_idx = row + x * 4;
            dst[dst_idx] = (sum[0] / win) as u8;
            dst[dst_idx + 1] = (sum[1] / win) as u8;
            dst[dst_idx + 2] = (sum[2] / win) as u8;
            dst[dst_idx + 3] = 255;

            let rem_x = (x as isize - radius as isize).clamp(0, (w - 1) as isize) as usize;
            let add_x = (x as isize + radius as isize + 1).clamp(0, (w - 1) as isize) as usize;
            let rem_idx = row + rem_x * 4;
            let add_idx = row + add_x * 4;
            sum[0] = sum[0] + src[add_idx] as u32 - src[rem_idx] as u32;
            sum[1] = sum[1] + src[add_idx + 1] as u32 - src[rem_idx + 1] as u32;
            sum[2] = sum[2] + src[add_idx + 2] as u32 - src[rem_idx + 2] as u32;
        }
    }
}

fn box_blur_v(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    let win = (radius * 2 + 1) as u32;
    for x in 0..w {
        let mut sum = [0u32; 3];
        for dy in -(radius as isize)..=(radius as isize) {
            let sy = dy.clamp(0, (h - 1) as isize) as usize;
            let idx = (sy * w + x) * 4;
            sum[0] += src[idx] as u32;
            sum[1] += src[idx + 1] as u32;
            sum[2] += src[idx + 2] as u32;
        }
        for y in 0..h {
            let dst_idx = (y * w + x) * 4;
            dst[dst_idx] = (sum[0] / win) as u8;
            dst[dst_idx + 1] = (sum[1] / win) as u8;
            dst[dst_idx + 2] = (sum[2] / win) as u8;
            dst[dst_idx + 3] = 255;

            let rem_y = (y as isize - radius as isize).clamp(0, (h - 1) as isize) as usize;
            let add_y = (y as isize + radius as isize + 1).clamp(0, (h - 1) as isize) as usize;
            let rem_idx = (rem_y * w + x) * 4;
            let add_idx = (add_y * w + x) * 4;
            sum[0] = sum[0] + src[add_idx] as u32 - src[rem_idx] as u32;
            sum[1] = sum[1] + src[add_idx + 1] as u32 - src[rem_idx + 1] as u32;
            sum[2] = sum[2] + src[add_idx + 2] as u32 - src[rem_idx + 2] as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_downsample_preserves_alpha_weighted_coverage() {
        let tex = TextureData {
            width: 2,
            height: 2,
            rgba: vec![
                255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0,
            ],
        };
        assert_eq!(tex.mip_level_count(), 2);
        let mip = tex.downsample_mip();
        assert_eq!((mip.width, mip.height), (1, 1));
        assert_eq!(mip.rgba, vec![255, 255, 255, 128]);

        let wide = TextureData {
            width: 1000,
            height: 167,
            rgba: vec![0; 1000 * 167 * 4],
        };
        assert_eq!(wide.mip_level_count(), 10);
        let mut level = wide;
        let mut levels = 0;
        while level.width > 1 || level.height > 1 {
            level = level.downsample_mip();
            levels += 1;
        }
        assert_eq!(levels, 9);
        assert_eq!((level.width, level.height), (1, 1));
    }

    #[test]
    fn crop_and_blur_preserve_bounds_and_dim_luminance() {
        let tex = TextureData::checkerboard(64, 8);
        let cropped = tex.crop(8, 8, 16, 24).expect("crop");
        assert_eq!((cropped.width, cropped.height), (16, 24));
        assert_eq!(cropped.rgba.len(), 16 * 24 * 4);

        let bg = tex.blurred_and_dimmed(1.0, 0.3);
        assert_eq!((bg.width, bg.height), (64, 64));
        assert!(bg.rgba.iter().step_by(4).all(|&r| r <= 30));

        let mut colored = TextureData::solid_white();
        colored.rgba = vec![200, 40, 40, 255];
        let outer = colored.desaturated_and_dimmed(0.0, 0.5);
        assert_eq!(outer.rgba[0], outer.rgba[1]);
        assert_eq!(outer.rgba[1], outer.rgba[2]);
        assert_eq!(outer.rgba[3], 255);
        assert!(outer.rgba[0] < 100);
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(kind);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &x in bytes {
            a = (a + x as u32) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01, 0x01];
        let len = raw.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(raw);
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn minimal_two_frame_apng() -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));

        let mut actl = Vec::new();
        actl.extend_from_slice(&2u32.to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&png_chunk(b"acTL", &actl));

        let mut fctl0 = Vec::new();
        fctl0.extend_from_slice(&0u32.to_be_bytes());
        fctl0.extend_from_slice(&1u32.to_be_bytes());
        fctl0.extend_from_slice(&1u32.to_be_bytes());
        fctl0.extend_from_slice(&0u32.to_be_bytes());
        fctl0.extend_from_slice(&0u32.to_be_bytes());
        fctl0.extend_from_slice(&100u16.to_be_bytes());
        fctl0.extend_from_slice(&100u16.to_be_bytes());
        fctl0.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&png_chunk(b"fcTL", &fctl0));

        // 1x1 RGBA scanline: filter byte 0 + red pixel.
        out.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(&[0, 255, 0, 0, 255])));

        let mut fctl1 = Vec::new();
        fctl1.extend_from_slice(&1u32.to_be_bytes());
        fctl1.extend_from_slice(&1u32.to_be_bytes());
        fctl1.extend_from_slice(&1u32.to_be_bytes());
        fctl1.extend_from_slice(&0u32.to_be_bytes());
        fctl1.extend_from_slice(&0u32.to_be_bytes());
        fctl1.extend_from_slice(&100u16.to_be_bytes());
        fctl1.extend_from_slice(&100u16.to_be_bytes());
        fctl1.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&png_chunk(b"fcTL", &fctl1));

        let mut fdat = Vec::new();
        fdat.extend_from_slice(&2u32.to_be_bytes());
        fdat.extend_from_slice(&zlib_stored(&[0, 0, 255, 0, 255]));
        out.extend_from_slice(&png_chunk(b"fdAT", &fdat));
        out.extend_from_slice(&png_chunk(b"IEND", &[]));
        out
    }

    #[test]
    fn animated_apng_decodes_and_frame_boundaries_match_time_lookup() {
        let bytes = minimal_two_frame_apng();
        let atlas = AnimatedTextureAtlas::try_from_bytes(&bytes)
            .expect("decode animated apng")
            .expect("multi-frame atlas");
        assert_eq!(atlas.frame_count, 2);
        assert_eq!((atlas.frame_w, atlas.frame_h), (1, 1));
        assert_eq!(atlas.frame_uv_at_progress(0.0), atlas.frame_uv(0));
        assert_eq!(atlas.frame_uv_at_progress(1.0), atlas.frame_uv(1));
        // Exact boundary (half of total duration) advances to frame 1 in both APIs.
        assert_eq!(atlas.frame_uv_at_progress(0.5), atlas.frame_uv(1));
        let boundary = atlas.total_duration_sec as f64 * 0.5;
        assert_eq!(atlas.frame_uv_at_time(boundary), atlas.frame_uv(1));
        for p in [0.0_f32, 0.25, 0.5, 0.75] {
            let t = (p * atlas.total_duration_sec) as f64;
            assert_eq!(
                atlas.frame_uv_at_progress(p),
                atlas.frame_uv_at_time(t),
                "progress/time mismatch at p={p}"
            );
        }
        // `frame_uv_at_time` loops at the end of the total duration.
        assert_eq!(atlas.frame_uv_at_progress(1.0), atlas.frame_uv(1));
        assert_eq!(
            atlas.frame_uv_at_time(atlas.total_duration_sec as f64),
            atlas.frame_uv(0)
        );
    }

    #[test]
    fn animated_gif_packs_into_grid_atlas_with_progress_and_time_lookup() {
        use image::codecs::gif::GifEncoder;
        use image::{Delay, Frame, Rgba, RgbaImage};

        let mut gif_bytes = Vec::new();
        {
            let mut enc = GifEncoder::new(&mut gif_bytes);
            let f0 = Frame::from_parts(
                RgbaImage::from_pixel(4, 4, Rgba([255, 0, 0, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(100, 1),
            );
            let f1 = Frame::from_parts(
                RgbaImage::from_pixel(4, 4, Rgba([0, 255, 0, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(100, 1),
            );
            let f2 = Frame::from_parts(
                RgbaImage::from_pixel(4, 4, Rgba([0, 0, 255, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(100, 1),
            );
            enc.encode_frames([f0, f1, f2]).expect("encode gif");
        }

        let atlas = AnimatedTextureAtlas::try_from_bytes(&gif_bytes)
            .expect("decode animated gif")
            .expect("multi-frame atlas");
        assert_eq!(atlas.frame_count, 3);
        assert_eq!((atlas.cols, atlas.rows), (2, 2));
        assert_eq!((atlas.frame_w, atlas.frame_h), (4, 4));
        assert!((atlas.total_duration_sec - 0.30).abs() < 1e-2);
        assert_eq!(atlas.frame_uv(0), [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(atlas.frame_uv(1), [0.5, 0.0, 1.0, 0.5]);
        assert_eq!(atlas.frame_uv(2), [0.0, 0.5, 0.5, 1.0]);
        assert_eq!(atlas.frame_uv_at_progress(0.0), atlas.frame_uv(0));
        assert_eq!(atlas.frame_uv_at_progress(0.5), atlas.frame_uv(1));
        assert_eq!(atlas.frame_uv_at_progress(1.0), atlas.frame_uv(2));
        assert_eq!(atlas.frame_uv_at_time(0.25), atlas.frame_uv(2));
    }
}
