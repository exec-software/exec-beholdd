// SPDX-License-Identifier: MIT
// Copyright 2014, 2022, 2023, 2024 Advanced Micro Devices, Inc.
//
// Positive compute-register initialization adapted from IGT GPU Tools:
// https://gitlab.freedesktop.org/drm/igt-gpu-tools/-/tree/691cc6fd50d5a3f6f2b5805c9698af1df28f6830
// lib/amdgpu/compute_utils/amd_dispatch_helpers.c
// lib/amdgpu/compute_utils/amd_dispatch.c
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
// of the Software, and to permit persons to whom the Software is furnished to do
// so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Narrow GFX1151 PM4 ABI: immutable code, three raw SRDs, two scalar words.
//!
//! Register initialization follows the positive IGT recipe cited in
//! `probe_packets.rs`; no graphics context or privileged commands are emitted.
//! Raw descriptors follow GFX11 FORMAT_32_FLOAT, XYZW, stride zero, OOB_SELECT_RAW.

const PAGE: u64 = 4096;
const LIMIT: u64 = 1 << 48;
use super::GFX1151_SERIAL_ABI;

fn packet(op: u32, count: u32) -> u32 {
    0xc000_0002 | (op << 8) | (count << 16)
}

fn register(words: &mut Vec<u32>, op: u32, offset: u32, values: &[u32]) {
    words.extend([packet(op, values.len() as u32), offset]);
    words.extend_from_slice(values);
}

fn end(address: u64, length: u32) -> Result<u64, &'static str> {
    if address == 0 || length == 0 {
        return Err("compute descriptors require nonzero ranges");
    }
    address
        .checked_add(u64::from(length))
        .filter(|end| *end <= LIMIT)
        .ok_or("compute descriptor exceeds 48-bit VA")
}

pub(super) fn commands(
    shader: u64,
    data: [u64; 3],
    lengths: [u32; 3],
    scalars: [u32; 2],
    groups: u32,
    alignment: u32,
) -> Result<Vec<u8>, &'static str> {
    if !alignment.is_power_of_two()
        || !(4..=4096).contains(&alignment)
        || !(1..=64).contains(&groups)
        || scalars.iter().any(|value| !(1..=65536).contains(value))
    {
        return Err("invalid bounded compute dispatch geometry");
    }
    if shader == 0 || shader % 256 != 0 {
        return Err("compute shader entry must be nonzero and 256-byte aligned");
    }
    // Multiple immutable programs may share this executable page. Keep data
    // descriptors disjoint from the complete page, not just the selected entry.
    let shader_page = shader & !(PAGE - 1);
    let mut ranges = vec![(shader_page, end(shader_page, PAGE as u32)?)];
    for (address, length) in data.into_iter().zip(lengths) {
        ranges.push((address, end(address, length)?));
    }
    for (index, (start, stop)) in ranges.iter().enumerate() {
        if ranges[..index]
            .iter()
            .any(|(other_start, other_stop)| start < other_stop && other_start < stop)
        {
            return Err("overlapping compute descriptor ranges");
        }
    }
    let mut words = Vec::with_capacity(128);
    register(&mut words, 0x76, 0x204, &[0, 0, 0]);
    register(&mut words, 0x76, 0x218, &[0]);
    register(&mut words, 0x76, 0x222, &[0]);
    register(&mut words, 0x76, 0x224, &[0, 0, 0, 0]);
    register(&mut words, 0x76, 0x22a, &[0]);
    register(&mut words, 0x9b, 0x3000_0216, &[u32::MAX; 2]);
    register(&mut words, 0x9b, 0x219, &[u32::MAX; 2]);
    register(
        &mut words,
        0x76,
        0x20c,
        &[(shader >> 8) as u32, (shader >> 40) as u32],
    );
    // Eight VGPRs; wave64. GFX11 SGPR count is reserved/zero. Preserve f32/f16
    // denormals, nearest-even arithmetic, IEEE mode, ordered memory operations.
    register(
        &mut words,
        0x76,
        0x212,
        &[GFX1151_SERIAL_ABI.program_resources[0]],
    );
    register(
        &mut words,
        0x76,
        0x213,
        &[GFX1151_SERIAL_ABI.program_resources[1]],
    );
    register(&mut words, 0x76, 0x207, &GFX1151_SERIAL_ABI.threads);
    register(
        &mut words,
        0x76,
        0x228,
        &[GFX1151_SERIAL_ABI.program_resources[2]],
    );
    let mut parameters = Vec::with_capacity(14);
    for (address, length) in data.into_iter().zip(lengths) {
        parameters.extend([
            address as u32,
            (address >> 32) as u32,
            length,
            GFX1151_SERIAL_ABI.raw_descriptor,
        ]);
    }
    parameters.extend(scalars);
    register(&mut words, 0x76, 0x240, &parameters);
    register(&mut words, 0x76, 0x215, &[0]);
    words.extend([packet(0x15, 3), groups, 1, 1, 1]);
    let alignment_words = alignment.max(32) as usize / 4;
    while words.len() % alignment_words != 0 {
        words.push(0xffff_1000);
    }
    if words.len() * 4 > PAGE as usize {
        return Err("compute IB exceeds one page");
    }
    Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_abi_uses_byte_bounds_and_preserving_float_mode() {
        let bytes = commands(
            0x10000,
            [0x30000, 0x50000, 0x70000],
            [34, 128, 4],
            [32, 1],
            1,
            32,
        )
        .unwrap();
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert!(words
            .windows(3)
            .any(|words| words == [0xc0017602, 0x212, 0x408f0001]));
        assert!(words
            .windows(3)
            .any(|words| words == [0xc0017602, 0x213, 0x9c]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x30000, 0, 34, 0x30016fac]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x50000, 0, 128, 0x30016fac]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x70000, 0, 4, 0x30016fac]));
        assert!(words
            .windows(5)
            .any(|words| words == [0xc0031502, 1, 1, 1, 1]));
        assert_eq!(bytes.len() % 32, 0);
    }

    #[test]
    fn entries_and_byte_regions_can_share_pages_without_overlapping() {
        let bytes = commands(
            0x10200,
            [0x13002, 0x1d004, 0x1d044],
            [34, 64, 64],
            [16, 16],
            1,
            32,
        )
        .unwrap();
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert!(words
            .windows(4)
            .any(|words| words == [0xc0027602, 0x20c, 0x102, 0]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x13002, 0, 34, 0x30016fac]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x1d004, 0, 64, 0x30016fac]));
        assert!(words
            .windows(4)
            .any(|words| words == [0x1d044, 0, 64, 0x30016fac]));
        // Protect the entire immutable code page, including other entry points.
        assert!(commands(0x10200, [0x10004, 0x1d004, 0x1d044], [4; 3], [1; 2], 1, 32).is_err());
        assert!(commands(
            0x10200,
            [0x13002, 0x1d004, 0x1d043],
            [34, 64, 64],
            [1; 2],
            1,
            32
        )
        .is_err());
        assert!(commands(0x10201, [0x13002, 0x1d004, 0x1d044], [4; 3], [1; 2], 1, 32).is_err());
    }

    #[test]
    fn rejects_invalid_ranges_geometry_and_alignment() {
        assert!(commands(0x10000, [0x10000, 0x50000, 0x70000], [4; 3], [1; 2], 1, 32).is_err());
        for address in [0, 1, 0x10001, 1 << 48, u64::MAX] {
            assert!(commands(address, [0x30000, 0x50000, 0x70000], [4; 3], [1; 2], 1, 32).is_err());
        }
        for groups in [0, 65, u32::MAX] {
            assert!(commands(
                0x10000,
                [0x30000, 0x50000, 0x70000],
                [4; 3],
                [1; 2],
                groups,
                32
            )
            .is_err());
        }
        for alignment in [0, 2, 3, 8192] {
            assert!(commands(
                0x10000,
                [0x30000, 0x50000, 0x70000],
                [4; 3],
                [1; 2],
                1,
                alignment
            )
            .is_err());
        }
    }
}
