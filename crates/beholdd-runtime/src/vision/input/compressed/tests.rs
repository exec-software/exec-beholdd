use super::super::{decode as local, read_bytes, MAX_IMAGE_BYTES};
use super::*;
use jpeg_encoder::{ColorType as JpegColor, Encoder as JpegEncoder};
use png::{BitDepth, ColorType, Encoder, Info};

fn load(mime: &str, bytes: &[u8]) -> Result<RgbImage> {
    read_bytes(mime, bytes, &mut || Ok(()))
}

fn exif(value: u8) -> Vec<u8> {
    let mut bytes = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    bytes.extend([value, 0, 0, 0, 0, 0, 0, 0]);
    bytes
}

fn make_png(info: Info<'_>, pixels: &[u8]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut writer = Encoder::with_info(&mut bytes, info)?.write_header()?;
    writer.write_image_data(pixels)?;
    writer.finish()?;
    Ok(bytes)
}

fn make_jpeg(progressive: bool, gray: bool, orientation: u8) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut encoder = JpegEncoder::new(&mut bytes, 98);
    encoder.set_progressive(progressive);
    let mut app1 = b"Exif\0\0".to_vec();
    app1.extend(exif(orientation));
    encoder.add_app_segment(1, app1)?;
    if gray {
        encoder.encode(&[37; 64 * 32], 64, 32, JpegColor::Luma)?;
    } else {
        // Red and blue halves. Stay away from the transition in assertions.
        let row = [[255, 0, 0].repeat(32), [0, 0, 255].repeat(32)].concat();
        encoder.encode(&row.repeat(32), 64, 32, JpegColor::Rgb)?;
    }
    Ok(bytes)
}

#[test]
fn png_expands_palettes_gray_and_alpha_and_honors_orientation() -> Result<()> {
    let mut info = Info::with_size(2, 1);
    info.color_type = ColorType::Indexed;
    info.bit_depth = BitDepth::One;
    info.palette = Some(vec![11, 123, 43, 0, 0, 255].into());
    info.trns = Some(vec![0, 128].into());
    info.exif_metadata = Some(exif(6).into());
    let data = make_png(info, &[0b0100_0000])?;
    let image = load(PNG, &data)?;
    assert_eq!(image.pixels, local(&data[..], data.len() as u64)?.pixels);
    assert_eq!(&image.pixels[..3], &[255, 255, 255]);
    assert_eq!(&image.pixels[31 * 3..32 * 3], &[255, 255, 255]);
    assert_eq!(&image.pixels[31 * 32 * 3..][..3], &[127, 127, 255]);

    for (color, depth, raw, expected) in [
        (
            ColorType::Grayscale,
            BitDepth::Sixteen,
            vec![12, 255],
            [12; 3],
        ),
        (
            ColorType::GrayscaleAlpha,
            BitDepth::Eight,
            vec![1, 128],
            [128; 3],
        ),
        (ColorType::Rgb, BitDepth::Eight, vec![9, 4, 17], [9, 4, 17]),
        (
            ColorType::Rgba,
            BitDepth::Eight,
            vec![255, 34, 97, 0],
            [255; 3],
        ),
    ] {
        let mut info = Info::with_size(1, 1);
        info.color_type = color;
        info.bit_depth = depth;
        let image = load(PNG, &make_png(info, &raw)?)?;
        assert!(image.pixels.chunks_exact(3).all(|pixel| pixel == expected));
    }
    Ok(())
}

#[test]
fn baseline_progressive_and_grayscale_jpeg_share_the_local_and_http_path() -> Result<()> {
    for progressive in [false, true] {
        let file = make_jpeg(progressive, false, 6)?;
        let image = load(JPEG, &file)?;
        assert_eq!(
            image.pixels,
            local(file.as_slice(), file.len() as u64)?.pixels
        );
        assert_eq!((image.width, image.height), (32, 64));
        assert!(image.pixels[0] > 240 && image.pixels[2] < 10);
        let last = &image.pixels[image.pixels.len() - 3..];
        assert!(last[2] > 240 && last[0] < 10);

        let gray = load(JPEG, &make_jpeg(progressive, true, 1)?)?;
        assert_eq!((gray.width, gray.height), (64, 32));
        assert!(gray.pixels.iter().all(|v| v.abs_diff(37) < 2));
    }
    Ok(())
}

#[test]
fn strict_mime_limits_truncation_and_multi_image_refusals() -> Result<()> {
    let mut info = Info::with_size(1, 1);
    info.color_type = ColorType::Rgb;
    let png = make_png(info, &[7, 17, 9])?;
    let jpeg = make_jpeg(false, false, 1)?;
    for (mime, data) in [(PNG, png), (JPEG, jpeg)] {
        assert!(load(if mime == JPEG { PNG } else { JPEG }, &data).is_err());
        assert!(load("image/gif", &data).is_err());
        assert!(load(mime, &[&data[..], &data[..]].concat()).is_err());
        for end in [0, 1, 4, data.len() / 2, data.len() - 1] {
            assert!(load(mime, &data[..end]).is_err());
        }
    }
    assert!(load(PNG, b"P6\n1 1\n255\n123").is_err());
    assert!(load(JPEG, &vec![0; MAX_IMAGE_BYTES + 1])
        .unwrap_err()
        .to_string()
        .contains("8 MiB"));

    let mut apng = Vec::new();
    let mut encoder = Encoder::new(&mut apng, 1, 1);
    encoder.set_animated(1, 0)?;
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&[7])?;
    writer.finish()?;
    assert!(load(PNG, &apng)
        .unwrap_err()
        .to_string()
        .contains("animated PNG"));
    for (w, h) in [(8193, 1), (4097, 4096)] {
        let mut header = Vec::new();
        drop(Encoder::new(&mut header, w, h).write_header()?);
        assert!(load(PNG, &header)
            .unwrap_err()
            .to_string()
            .contains("dimensions"));
    }
    Ok(())
}

#[test]
fn exif_parser_checks_inline_short_endianness_and_offsets() -> Result<()> {
    assert_eq!(orientation(None)?, 1);
    assert_eq!(orientation(Some(&exif(6)))?, 6);
    assert_eq!(
        orientation(Some(
            b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x07\0\0\0\0\0\0"
        ))?,
        7
    );
    for i in 0..22 {
        assert!(orientation(Some(&exif(6)[..i])).is_err());
    }
    for pos in [0, 4, 8, 12, 14, 18] {
        let mut bad = exif(4);
        bad[pos] = u8::MAX;
        assert!(orientation(Some(&bad)).is_err());
    }
    Ok(())
}

#[test]
fn all_eight_orientations_move_a_rectangular_grid_exactly() -> Result<()> {
    for (index, order) in [
        "123456", "321654", "654321", "456123", "142536", "415263", "635241", "362514",
    ]
    .into_iter()
    .enumerate()
    {
        let source = RgbImage {
            width: 3,
            height: 2,
            pixels: b"123456".iter().flat_map(|&v| [v; 3]).collect(),
        };
        let out = orient(source, (index + 1) as u16, &mut || Ok(()))?;
        assert_eq!(
            (out.width, out.height),
            if index < 4 { (3, 2) } else { (2, 3) }
        );
        assert_eq!(
            out.pixels.iter().step_by(3).copied().collect::<Vec<_>>(),
            order.as_bytes()
        );
    }
    Ok(())
}

#[test]
fn cancellation_is_observed_during_decoding_and_resizing() -> Result<()> {
    let mut info = Info::with_size(2, 2);
    info.color_type = ColorType::Rgb;
    let png = make_png(info, &[11; 12])?;
    let jpeg = make_jpeg(false, false, 1)?;
    for (mime, data) in [(PNG, png), (JPEG, jpeg)] {
        for at in [1, 2, 15] {
            let mut calls = 0;
            let err = read_bytes(mime, &data, &mut || {
                calls += 1;
                ensure!(calls != at, "stop");
                Ok(())
            })
            .unwrap_err();
            assert_eq!(err.to_string(), "stop");
            assert_eq!(calls, at);
        }
    }
    Ok(())
}

#[test]
fn jpeg_bounds_metadata_sampling_and_declared_geometry_before_entropy_decode() -> Result<()> {
    let jpeg = make_jpeg(true, false, 1)?;
    let sof = jpeg.windows(2).position(|p| p == [0xff, 0xc2]).unwrap();
    let mut wide = jpeg.clone();
    wide[sof + 5..sof + 9].copy_from_slice(&[0x10, 1, 0x10, 0]);
    assert!(load(JPEG, &wide)
        .unwrap_err()
        .to_string()
        .contains("dimensions"));
    let mut sampling = jpeg.clone();
    sampling[sof + 11] = 0x41;
    assert!(load(JPEG, &sampling).is_err());

    let mut segments = vec![0xff, 0xd8];
    for _ in 0..33 {
        segments.extend([0xff, 0xe2, 0xff, 0xff]);
        segments.resize(segments.len() + 65533, 0);
    }
    segments.extend_from_slice(&jpeg[2..]);
    assert!(load(JPEG, &segments)
        .unwrap_err()
        .to_string()
        .contains("metadata"));
    for unexpected in [
        &b"\xff\xe2\x00\x06MPF\0"[..],
        b"\xff\xe1\x00\x00",
        b"\xff\xe1\x00\x08Exif\0\0",
        b"\xff\xd8",
    ] {
        let file = [&jpeg[..2], unexpected, &jpeg[2..]].concat();
        assert!(load(JPEG, &file).is_err());
    }
    Ok(())
}

#[test]
fn corrupt_rgb_and_exif_chunks_are_not_ignored() -> Result<()> {
    let mut info = Info::with_size(1, 1);
    info.color_type = ColorType::Rgb;
    info.exif_metadata = Some(exif(1).into());
    let data = make_png(info, &[7, 17, 9])?;
    for chunk in [b"IHDR", b"eXIf", b"IDAT", b"IEND"] {
        let mut bad = data.clone();
        let at = bad.windows(4).position(|w| w == chunk).unwrap();
        let len = u32::from_be_bytes(bad[at - 4..at].try_into()?) as usize;
        bad[at + 4 + len] ^= 1;
        assert!(
            load(PNG, &bad).is_err(),
            "accepted invalid {chunk:?} checksum"
        );
    }
    Ok(())
}
