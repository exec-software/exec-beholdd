//! One bounded RGB8 still. File inputs also support native P6 and BMP.
//! Compressed images share the same pixel limits and two-scanline resizer.

mod compressed;

use std::io::{self, Read};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use beholdd_format::gguf::open_regular_file;

use super::{Control, MAX_IMAGE_BYTES};

const MAX_FILE: u64 = 64 << 20;
const MAX_HEADER: usize = 64 << 10;
const MAX_SIDE: usize = 8192;
const MAX_PIXELS: usize = 1 << 24;
const ALIGN: usize = 32;
const LIMIT: usize = 768;

#[derive(Debug)]
pub(crate) struct RgbImage {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<u8>,
}

pub(super) fn read_image_controlled(path: &Path, control: &mut Control<'_>) -> Result<RgbImage> {
    control()?;
    let file = open_regular_file(path).context("opening local image")?;
    let meta = file.metadata()?;
    decode_controlled(file, meta.len(), control)
        .with_context(|| format!("reading image {}", path.display()))
}

/// Only MIME-checked, in-memory HTTP bytes enter this path. PPM and BMP are
/// intentionally limited to local files.
pub(super) fn read_bytes(mime: &str, data: &[u8], control: &mut Control<'_>) -> Result<RgbImage> {
    ensure!(
        (1..=MAX_IMAGE_BYTES).contains(&data.len()),
        "expected 1 byte to 8 MiB of image data"
    );
    ensure!(
        compressed::mime(data) == Some(mime),
        "unsupported image or MIME mismatch"
    );
    compressed::decode(mime, data, control)
}

#[cfg(test)]
fn decode(file: impl Read, len: u64) -> Result<RgbImage> {
    decode_controlled(file, len, &mut || Ok(()))
}

fn decode_controlled(mut file: impl Read, len: u64, control: &mut Control<'_>) -> Result<RgbImage> {
    ensure!(
        (1..=MAX_FILE).contains(&len),
        "image must be 1 byte to 64 MiB"
    );
    let len = len as usize;
    let mut header = vec![0; len.min(MAX_HEADER)];
    file.read_exact(&mut header)
        .context("truncated image header")?;
    if let Some(mime) = compressed::mime(&header) {
        let seen = header.len();
        header.resize(len, 0);
        for chunk in header[seen..].chunks_mut(256 << 10) {
            control()?;
            file.read_exact(chunk).context("truncated image file")?;
        }
        ensure!(
            file.read(&mut [0])? == 0,
            "image length changed during decoding"
        );
        return compressed::decode(mime, &header, control);
    }
    let layout = if header.starts_with(b"P6") {
        ppm(&header, len)?
    } else if header.starts_with(b"BM") {
        bmp(&header, len)?
    } else {
        bail!("expected PNG, JPEG, binary P6 PPM or uncompressed 24-bit BMP");
    };
    ensure!(layout.offset <= header.len(), "image header exceeds 64 KiB");
    ensure!(
        layout.offset + layout.stride * layout.height == len,
        "image raster length differs from the declared dimensions"
    );
    let raster = (&header[layout.offset..]).chain(file);
    layout.resize(raster, control)
}

struct Raster {
    width: usize,
    height: usize,
    offset: usize,
    stride: usize,
    format: Channels,
    bottom_up: bool,
}

fn extent(width: usize, height: usize) -> Result<()> {
    ensure!(
        (1..=MAX_SIDE).contains(&width)
            && (1..=MAX_SIDE).contains(&height)
            && width * height <= MAX_PIXELS,
        "image dimensions must be 1–8192 per axis and at most 16,777,216 pixels"
    );
    Ok(())
}

fn ppm(header: &[u8], len: usize) -> Result<Raster> {
    let mut at = 2;
    let mut number = || -> Result<usize> {
        let start = at;
        while let Some(&byte) = header.get(at) {
            if byte == b'#' {
                while at < header.len() && !matches!(header[at], b'\n' | b'\r') {
                    at += 1;
                }
            } else if byte.is_ascii_whitespace() {
                at += 1;
            } else {
                break;
            }
        }
        ensure!(at > start, "missing PPM separator");
        let first = at;
        while header.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        std::str::from_utf8(&header[first..at])?
            .parse()
            .context("invalid PPM number")
    };
    let width = number()?;
    let height = number()?;
    extent(width, height)?;
    ensure!(number()? == 255, "P6 PPM requires maxval 255");
    // Consume only the required separator. Whitespace and '#' are valid
    // first pixel bytes. Disambiguate CRLF using the exact raster length.
    ensure!(
        header.get(at).is_some_and(u8::is_ascii_whitespace),
        "missing PPM raster separator"
    );
    let stride = width * 3;
    let crlf = header[at..].starts_with(b"\r\n") && len == at + 2 + stride * height;
    Ok(Raster {
        width,
        height,
        offset: at + if crlf { 2 } else { 1 },
        stride,
        format: Channels::Rgb,
        bottom_up: false,
    })
}

fn bmp(header: &[u8], len: usize) -> Result<Raster> {
    ensure!(header.len() >= 54, "truncated BMP header");
    // Every field below is contained in the 54-byte mandatory prefix.
    let word = |i: usize| u16::from_le_bytes([header[i], header[i + 1]]);
    let dword =
        |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
    ensure!(dword(2) as usize == len, "BMP file length mismatch");
    let offset = dword(10) as usize;
    let dib = dword(14) as usize;
    ensure!(
        matches!(dib, 40 | 52 | 56 | 108 | 124) && (14 + dib..=header.len()).contains(&offset),
        "invalid BMP information header or pixel offset"
    );
    ensure!(
        word(26) == 1 && word(28) == 24 && dword(30) == 0,
        "expected a single-plane uncompressed 24-bit BMP"
    );
    let width = dword(18) as usize;
    let signed_height = dword(22) as i32;
    let height = signed_height.unsigned_abs() as usize;
    extent(width, height)?;
    let stride = (width * 3).next_multiple_of(4);
    let declared = dword(34) as usize;
    ensure!(
        declared == 0 || declared == stride * height,
        "BMP raster size mismatch"
    );
    Ok(Raster {
        width,
        height,
        offset,
        stride,
        format: Channels::Bgr,
        bottom_up: signed_height > 0,
    })
}

// Fit the long side first, then round each scaled axis to a whole merge
// group. One rounded division avoids changing aspect at half-step boundaries.
fn target(width: usize, height: usize) -> (usize, usize) {
    let denominator = width.max(height).max(LIMIT) * ALIGN;
    let axis = |side: usize| ((side * LIMIT + denominator / 2) / denominator).max(1) * ALIGN;
    (axis(width), axis(height))
}

// The target pixel center maps to (i + 1/2) * source / target - 1/2.
// Return a clamped left/top pixel and a fractional weight in units of
// 1 / (2 * target). Integer sampling preserves every already aligned byte.
fn sample(i: usize, source: usize, target: usize) -> (usize, usize) {
    let unit = 2 * target;
    let point = ((2 * i + 1) * source)
        .saturating_sub(target)
        .min((source - 1) * unit);
    (point / unit, point % unit)
}

#[derive(Clone, Copy)]
enum Channels {
    Gray,
    GrayAlpha,
    Rgb,
    Bgr,
    Rgba,
}

impl Channels {
    // Composite unassociated PNG alpha onto white before interpolation.
    // Hidden RGB under fully transparent pixels must not reach the model.
    fn channel(self, row: &[u8], x: usize, c: usize) -> usize {
        let white = |color: u8, alpha: u8| {
            (usize::from(color) * usize::from(alpha) + 255 * usize::from(255 - alpha) + 127) / 255
        };
        match self {
            Self::Gray => usize::from(row[x]),
            Self::GrayAlpha => white(row[2 * x], row[2 * x + 1]),
            Self::Rgb => usize::from(row[3 * x + c]),
            Self::Bgr => usize::from(row[3 * x + 2 - c]),
            Self::Rgba => white(row[4 * x + c], row[4 * x + 3]),
        }
    }
}

impl Raster {
    fn resize(&self, mut source: impl Read, control: &mut Control<'_>) -> Result<RgbImage> {
        let (width, height) = target(self.width, self.height);
        let mut pixels = vec![0; width * height * 3];
        let (mut previous, mut current) = (vec![0; self.stride], vec![0; self.stride]);
        let mut read = 0;
        let (dx, dy) = (2 * width, 2 * height);
        // Each interpolated channel is at most 255 * 1536² before division.
        let divisor = dx * dy;
        for y in 0..height {
            control()?;
            let (top, fy) = sample(y, self.height, height);
            let bottom = top + usize::from(fy != 0);
            while read <= bottom {
                std::mem::swap(&mut previous, &mut current);
                source
                    .read_exact(&mut current)
                    .context("truncated image row")?;
                read += 1;
            }
            let upper = if fy == 0 { &current } else { &previous };
            let out_y = if self.bottom_up { height - 1 - y } else { y };
            let row = &mut pixels[out_y * width * 3..(out_y + 1) * width * 3];
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                let (left, fx) = sample(x, self.width, width);
                let right = left + usize::from(fx != 0);
                for (channel, result) in rgb.iter_mut().enumerate() {
                    let mix = |bytes: &[u8]| {
                        self.format.channel(bytes, left, channel) * (dx - fx)
                            + self.format.channel(bytes, right, channel) * fx
                    };
                    *result = ((mix(upper) * (dy - fy) + mix(&current) * fy + divisor / 2)
                        / divisor) as u8;
                }
            }
        }
        // Downsampling can skip final source rows. Verify those bytes too
        // and read at most one extra byte if the file grew during decoding.
        let tail = ((self.height - read) * self.stride) as u64;
        ensure!(
            io::copy(&mut source.take(tail + 1), &mut io::sink())? == tail,
            "image length changed during decoding"
        );
        Ok(RgbImage {
            width,
            height,
            pixels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(bytes: &[u8]) -> Result<RgbImage> {
        decode(bytes, bytes.len() as u64)
    }

    fn tiny_bmp(bottom_up: bool) -> Vec<u8> {
        let mut bytes = vec![0; 54];
        bytes[..2].copy_from_slice(b"BM");
        for (offset, value) in [
            (2, 70i32),
            (10, 54),
            (14, 40),
            (18, 2),
            (22, if bottom_up { 2 } else { -2 }),
            (34, 16),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[26] = 1;
        bytes[28] = 24;
        let top = [17, 0, 0, 17, 0, 255, 9, 9];
        let bottom = [17, 255, 0, 17, 255, 255, 8, 8];
        let rows = if bottom_up {
            [bottom, top]
        } else {
            [top, bottom]
        };
        for row in rows {
            bytes.extend(row);
        }
        bytes
    }

    #[test]
    fn bmp_converts_bgr_padding_and_both_row_orders_before_interpolation() -> Result<()> {
        let image = load(&tiny_bmp(false))?;
        assert_eq!((image.width, image.height), (32, 32));
        assert_eq!(image.pixels, load(&tiny_bmp(true))?.pixels);
        let pixel = |x: usize, y: usize| {
            let i = (y * 32 + x) * 3;
            &image.pixels[i..i + 3]
        };
        assert_eq!(pixel(0, 0), [0, 0, 17]);
        assert_eq!(pixel(31, 0), [255, 0, 17]);
        assert_eq!(pixel(0, 31), [0, 255, 17]);
        assert_eq!(pixel(31, 31), [255, 255, 17]);
        assert_eq!(pixel(15, 16), [120, 135, 17]);
        Ok(())
    }

    #[test]
    fn aligned_ppm_preserves_all_bytes_including_leading_delimiters() -> Result<()> {
        let mut raster: Vec<_> = (0..64 * 32 * 3).map(|i| (i * 37) as u8).collect();
        raster[..3].copy_from_slice(b"\n #");
        for delimiter in ["\n", "\r\n", "\r", " "] {
            let mut bytes = format!("P6\n# RGB8\n64 32\n255{delimiter}").into_bytes();
            bytes.extend_from_slice(&raster);
            let image = load(&bytes)?;
            assert_eq!((image.width, image.height), (64, 32));
            assert_eq!(image.pixels, raster);
        }
        let flat = load(b"P6\n1 1\n255\n# \n")?;
        assert!(flat.pixels.chunks_exact(3).all(|pixel| pixel == b"# \n"));
        Ok(())
    }

    #[test]
    fn fit_caps_long_side_and_rounds_the_scaled_short_side_once() {
        assert_eq!(target(32, 768), (32, 768));
        assert_eq!(target(47, 48), (32, 64));
        assert_eq!(target(1, 1), (32, 32));
        assert_eq!(target(1600, 900), (768, 448));
        assert_eq!(target(1000, 2000), (384, 768));
        assert_eq!(target(8192, 1), (768, 32));
    }

    #[test]
    fn image_extents_and_header_limits_are_checked_before_resizing() {
        assert!(read_image_controlled(Path::new("."), &mut || Ok(())).is_err());
        assert!(decode(io::empty(), MAX_FILE + 1).is_err());
        assert!(extent(4096, 4096).is_ok());
        assert!(extent(4097, 4096).is_err());
        for bad in [
            "P3\n1 1\n255\nabc",
            "P6\n0 1\n255\nabc",
            "P6\n8193 1\n255\nabc",
            "P6\n1 1\n65535\nabc",
            "P6\n1 1\n255\nab",
            "P6\n1 1\n255\nabcd",
            "P61 1 255 abc",
        ] {
            assert!(load(bad.as_bytes()).is_err(), "accepted {bad:?}");
        }
        let oversized = format!("P6\n#{}\n1 1\n255\nabc", "x".repeat(MAX_HEADER));
        assert!(load(oversized.as_bytes()).is_err());
        let bmp = tiny_bmp(true);
        for end in 0..bmp.len() {
            assert!(load(&bmp[..end]).is_err());
        }
        for (field, value) in [
            (2, 69),
            (10, 53),
            (14, 12),
            (18, 0),
            (22, 0),
            (26, 2),
            (28, 32),
            (30, 1),
            (34, 15),
        ] {
            let mut bad = bmp.clone();
            bad[field] = value;
            assert!(load(&bad).is_err(), "accepted field at {field}");
        }
    }

    #[test]
    fn downsampling_checks_skipped_tail_rows_and_file_growth() -> Result<()> {
        let mut bytes = b"P6\n32 3072\n255\n".to_vec();
        bytes.resize(bytes.len() + 32 * 3072 * 3, 42);
        let image = load(&bytes)?;
        assert_eq!((image.width, image.height), (32, 768));
        assert!(image.pixels.iter().all(|&v| v == 42));
        let len = bytes.len();
        assert!(decode(&bytes[..len - 1], len as u64).is_err());
        bytes.push(0);
        assert!(decode(bytes.as_slice(), len as u64).is_err());
        Ok(())
    }
}
