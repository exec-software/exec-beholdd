//! GFX1151 bit-preserving row copy. See copy_f32_gfx1151.s for the source.
pub(super) fn program_bytes() -> Vec<u8> {
    super::padded_shader(CODE)
}

// Padded .text SHA-256: e2d474e587cfbd0c8b710682a94b023e56e4ba2d765a230816f50614c655d812
const CODE: &[u32] = &[
    0xb0802006, 0xbf08bf0e, 0xbfa20020, 0x808f810c, 0xbf08ff0f, 0x00000fff, 0xbfa2001c, 0xbf06810d,
    0xbfa1001a, 0xbf068402, 0xbfa10018, 0x840f820c, 0xbf060f06, 0xbfa10015, 0xbf060f0a, 0xbfa10013,
    0x360000ff, 0x000003ff, 0xbf800007, 0xd6460000, 0x04010c0e, 0xbf800007, 0x7c98000c, 0xbf800007,
    0x8bfe6a7e, 0xbf800007, 0xbfa50008, 0x30000082, 0xbf800007, 0xe0500000, 0x80410100, 0xbf8903f7,
    0xe0680000, 0x80420100, 0xbc7c0000, 0xbfb60003, 0xbfb00000,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_and_lane_guards_precede_the_single_integer_load_store() {
        assert_eq!(program_bytes().len(), 404);
        assert_eq!(CODE[1], 0xbf08bf0e); // s14 <= 63
        assert_eq!(&CODE[3..6], &[0x808f810c, 0xbf08ff0f, 4095]); // s12 - 1 <= 4095
        assert_eq!(CODE[7], 0xbf06810d); // s13 == 1
        assert_eq!(CODE[9], 0xbf068402); // four-byte dummy
        assert_eq!(CODE[11], 0x840f820c); // s15 = s12 * 4
        assert_eq!((CODE[12], CODE[14]), (0xbf060f06, 0xbf060f0a)); // exact extents
        assert_eq!((CODE[22], CODE[24]), (0x7c98000c, 0x8bfe6a7e)); // lane mask
        for pc in [2, 6, 8, 10, 13, 15, 26] {
            assert_eq!(pc + 1 + (CODE[pc] & 0xffff) as usize, CODE.len() - 2);
        }
        // All surviving lanes issue exactly one load, wait, store and wait.
        assert_eq!(
            &CODE[29..],
            &[
                0xe0500000, 0x80410100, 0xbf8903f7, 0xe0680000, 0x80420100, 0xbc7c0000, 0xbfb60003,
                0xbfb00000
            ]
        );
    }
}
