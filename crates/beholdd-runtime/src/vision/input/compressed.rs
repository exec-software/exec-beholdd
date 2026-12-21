//! Single-frame PNG and JPEG. Check geometry before allocating pixel or
//! coefficient buffers. Neither decoder reads external files or spawns tools.

use super::{extent, Channels, Control, Raster, RgbImage, MAX_SIDE};
use anyhow::{bail, ensure, Context, Result};
use std::io::Cursor;
use zune_core::{colorspace::ColorSpace, options::DecoderOptions};
use zune_jpeg::{JpegDecoder, ScanlineReadStatus, ScanlineStatus};

const PNG: &str = "image/png";
const JPEG: &str = "image/jpeg";

pub(super) fn mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(PNG)
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some(JPEG)
    } else {
        None
    }
}

pub(super) fn decode(mime: &str, bytes: &[u8], control: &mut Control<'_>) -> Result<RgbImage> {
    control()?;
    let (layout, pixels, orientation) = match mime {
        PNG => png(bytes, control)?,
        JPEG => jpeg(bytes, control)?,
        _ => bail!("unsupported image type"),
    };
    let image = layout.resize(pixels.as_slice(), control)?;
    drop(pixels);
    orient(image, orientation, control)
}

fn png(bytes: &[u8], control: &mut Control<'_>) -> Result<(Raster, Vec<u8>, u16)> {
    use png::{BitDepth, ColorType, InterlaceInfo};

    let mut input = Cursor::new(bytes);
    let mut options = png::DecodeOptions::default();
    options.set_ignore_checksums(false);
    options.set_skip_ancillary_crc_failures(false);
    options.set_ignore_iccp_chunk(true);
    options.set_ignore_text_chunk(true);
    let mut decoder = png::Decoder::new_with_options(&mut input, options);
    decoder.set_limits(png::Limits { bytes: 16 << 20 });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let info = decoder.read_header_info()?;
    let (width, height) = (info.width as usize, info.height as usize);
    extent(width, height)?;
    let mut reader = decoder.read_info()?;
    ensure!(
        reader.info().animation_control.is_none() && reader.info().frame_control.is_none(),
        "animated PNG is not a still image"
    );
    let (color, depth) = reader.output_color_type();
    ensure!(depth == BitDepth::Eight, "expected eight-bit PNG output");
    let format = match color {
        ColorType::Grayscale => Channels::Gray,
        ColorType::GrayscaleAlpha => Channels::GrayAlpha,
        ColorType::Rgb => Channels::Rgb,
        ColorType::Rgba => Channels::Rgba,
        ColorType::Indexed => bail!("PNG palette was not expanded"),
    };
    let stride = width * color.samples();
    ensure!(
        reader.output_buffer_size() == Some(height * stride),
        "unexpected PNG output size"
    );
    let mut pixels = vec![0; height * stride];
    let mut start = 0;
    while let Some(row) = reader.next_interlaced_row()? {
        control()?;
        match row.interlace() {
            InterlaceInfo::Null(_) => {
                let line = pixels
                    .get_mut(start..start + stride)
                    .context("extra PNG row")?;
                start += stride;
                ensure!(row.data().len() == stride, "unexpected PNG row width");
                line.copy_from_slice(row.data());
            }
            InterlaceInfo::Adam7(pass) => {
                png::expand_interlaced_row(
                    &mut pixels,
                    stride,
                    row.data(),
                    pass,
                    (color.samples() * 8) as u8,
                );
            }
        }
    }
    reader.finish()?;
    let orientation = orientation(reader.info().exif_metadata.as_deref())?;
    drop(reader);
    ensure!(input.position() == bytes.len() as u64, "trailing PNG bytes");
    Ok((
        Raster {
            width,
            height,
            stride,
            offset: 0,
            format,
            bottom_up: false,
        },
        pixels,
        orientation,
    ))
}

// Bound allocations for auxiliary data before handing the stream to the
// decoder. APP markers can occur between progressive scans. Skip entropy
// bytes, stuffed 0xff literals and restart markers when walking segments.
fn jpeg_framing(bytes: &[u8], control: &mut Control<'_>) -> Result<()> {
    let mut at = 2; // SOI has already been checked by mime().
    let mut scan = false;
    let mut metadata = 0;
    let mut segments = 0;
    let mut exif = false;
    let mut poll_at = 65536;
    loop {
        if at >= poll_at {
            control()?;
            poll_at = at + 65536;
        }
        if scan {
            let block = &bytes[at..bytes.len().min(poll_at)];
            ensure!(!block.is_empty(), "truncated JPEG scan");
            let Some(i) = block.iter().position(|&b| b == 255) else {
                at += block.len();
                continue;
            };
            at += i;
        }
        ensure!(bytes.get(at) == Some(&255), "missing JPEG marker");
        while bytes.get(at) == Some(&255) {
            at += 1;
        }
        let marker = *bytes.get(at).context("truncated JPEG marker")?;
        at += 1;
        if scan && matches!(marker, 0 | 0xd0..=0xd7) {
            continue;
        }
        if marker == 0xd9 {
            ensure!(at == bytes.len(), "trailing JPEG bytes");
            return Ok(());
        }
        segments += 1;
        ensure!(segments <= 2048, "too many JPEG segments");
        let len = usize::from(u16::from_be_bytes(
            bytes
                .get(at..at + 2)
                .context("truncated JPEG segment")?
                .try_into()?,
        ));
        let body = bytes
            .get(at + 2..at + len)
            .context("invalid JPEG segment length")?;
        at += len;
        scan = marker == 0xda;
        match marker {
            0xe0..=0xef | 0xfe => {
                metadata += len;
                ensure!(metadata <= 2 << 20, "JPEG metadata exceeds 2 MiB");
                ensure!(
                    marker != 0xe2 || !body.starts_with(b"MPF\0"),
                    "multi-picture JPEG"
                );
                if marker == 0xe1 && body.starts_with(b"Exif\0\0") {
                    ensure!(!exif && body.len() > 6, "missing or duplicate JPEG EXIF");
                    exif = true;
                }
            }
            // Eight-bit sequential or progressive DCT with Huffman tables.
            0xc0..=0xc2 | 0xc4 | 0xda | 0xdb | 0xdd => (),
            _ => bail!("unsupported JPEG marker"),
        }
    }
}

fn jpeg(bytes: &[u8], control: &mut Control<'_>) -> Result<(Raster, Vec<u8>, u16)> {
    ensure!(bytes.ends_with(b"\xff\xd9"), "missing end of JPEG");
    jpeg_framing(bytes, control)?;
    let options = DecoderOptions::new_safe()
        .set_use_unsafe(false)
        .set_strict_mode(true)
        .set_max_width(MAX_SIDE)
        .set_max_height(MAX_SIDE)
        .jpeg_set_max_scans(64)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(bytes), options);
    decoder.decode_headers()?;
    let info = decoder.info().context("missing JPEG header")?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    extent(width, height)?;
    ensure!(
        info.pixel_density == 8 && !info.sof.is_lossless() && matches!(info.components, 1 | 3),
        "expected an eight-bit grayscale or color DCT JPEG"
    );
    ensure!(
        info.multi_picture_information.is_none(),
        "multi-picture JPEG is not a still image"
    );
    // Restrict to conventional 4:4:4, 4:2:2, 4:4:0, 4:2:0 or grayscale.
    // Progressive scans retain both committed and scratch i16 coefficients.
    // Count padded MCU blocks, including padding beyond the visible edges.
    let layout = decoder
        .raw_output()
        .layout()
        .context("invalid JPEG plane layout")?;
    let (h, v) = (
        layout[0].horizontal_sampling_factor,
        layout[0].vertical_sampling_factor,
    );
    let mut blocks = 0;
    for (i, plane) in layout[..usize::from(info.components)].iter().enumerate() {
        let limit = if i == 0 && info.components == 3 { 2 } else { 1 };
        let (x, y) = (
            plane.horizontal_sampling_factor,
            plane.vertical_sampling_factor,
        );
        ensure!(
            (1..=limit).contains(&x) && (1..=limit).contains(&y),
            "unsupported JPEG sampling"
        );
        blocks += x * y;
    }
    let coefficients = width.div_ceil(h * 8) * height.div_ceil(v * 8) * blocks * 64;
    ensure!(
        coefficients * 2 * size_of::<i16>() <= 200 << 20,
        "JPEG coefficient budget exceeded"
    );
    let orientation = orientation(info.exif_data.as_deref())?;
    drop(info);
    let (format, stride) = match decoder.output_colorspace() {
        Some(ColorSpace::RGB) => (Channels::Rgb, width * 3),
        Some(ColorSpace::Luma) => (Channels::Gray, width),
        _ => bail!("unexpected JPEG output color space"),
    };
    ensure!(
        decoder.output_buffer_size() == Some(height * stride),
        "unexpected JPEG output size"
    );
    let mut pixels = vec![0; height * stride];
    {
        let mut scan = decoder.scanline_output();
        let mut next = 0;
        while next < pixels.len() {
            control()?;
            match scan.read_scanlines(&mut pixels[next..], stride)? {
                ScanlineReadStatus::RowsProcessed { rows } if rows > 0 => next += rows * stride,
                _ => bail!("incomplete JPEG raster"),
            }
        }
        ensure!(
            matches!(scan.finish()?, ScanlineStatus::Complete),
            "incomplete JPEG stream"
        );
    }
    ensure!(
        decoder.into_inner().position() == bytes.len() as u64,
        "trailing JPEG bytes"
    );
    Ok((
        Raster {
            width,
            height,
            stride,
            offset: 0,
            format,
            bottom_up: false,
        },
        pixels,
        orientation,
    ))
}

// Read only Orientation in TIFF IFD0. Never follow nested image, thumbnail,
// GPS or maker-note offsets. Orientation is a single inline unsigned short.
fn orientation(tiff: Option<&[u8]>) -> Result<u16> {
    let Some(tiff) = tiff else { return Ok(1) };
    ensure!(tiff.len() >= 8, "truncated EXIF header");
    let (short, long) = match &tiff[..4] {
        b"II\x2a\0" => (
            u16::from_le_bytes as fn([u8; 2]) -> u16,
            u32::from_le_bytes as fn([u8; 4]) -> u32,
        ),
        b"MM\0\x2a" => (
            u16::from_be_bytes as fn([u8; 2]) -> u16,
            u32::from_be_bytes as fn([u8; 4]) -> u32,
        ),
        _ => bail!("invalid EXIF byte order or magic"),
    };
    let offset = long(tiff[4..8].try_into()?) as usize;
    ensure!(offset >= 8, "invalid EXIF directory offset");
    let dir = tiff
        .get(offset..)
        .filter(|d| d.len() >= 2)
        .context("missing EXIF directory")?;
    let count = usize::from(short(dir[..2].try_into()?));
    let entries = dir
        .get(2..2 + count * 12)
        .context("truncated EXIF directory")?;
    let mut orientation = None;
    for entry in entries.chunks_exact(12) {
        if short(entry[..2].try_into()?) == 0x112 {
            ensure!(
                orientation.is_none()
                    && short(entry[2..4].try_into()?) == 3
                    && long(entry[4..8].try_into()?) == 1,
                "invalid EXIF orientation field"
            );
            let value = short(entry[8..10].try_into()?);
            ensure!((1..=8).contains(&value), "invalid EXIF orientation");
            orientation = Some(value);
        }
    }
    Ok(orientation.unwrap_or(1))
}

// Center-based bilinear sampling commutes with axis swaps and reflections.
// Transform the small aligned grid instead of copying the full source image.
fn orient(image: RgbImage, orientation: u16, control: &mut Control<'_>) -> Result<RgbImage> {
    if orientation == 1 {
        return Ok(image);
    }
    let (w, h) = (image.width, image.height);
    let (width, height) = if orientation < 5 { (w, h) } else { (h, w) };
    let mut pixels = vec![0; image.pixels.len()];
    for (y, row) in image.pixels.chunks_exact(w * 3).enumerate() {
        control()?;
        for (x, rgb) in row.chunks_exact(3).enumerate() {
            let (new_x, new_y) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                8 => (y, w - 1 - x),
                _ => bail!("invalid EXIF orientation"),
            };
            let start = (new_y * width + new_x) * 3;
            pixels[start..start + 3].copy_from_slice(rgb);
        }
    }
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}

#[cfg(test)]
mod tests;
