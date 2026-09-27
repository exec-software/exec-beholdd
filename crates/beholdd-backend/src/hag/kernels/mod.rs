//! Bounded native GFX1151 packed matvec and elementwise proof kernels.
//!
//! The checked-in ISA sources and their byte-for-byte LLVM verification are the
//! authority for these original little-endian instruction words. No shader compiler,
//! Vulkan, HIP or ROCm runtime is required when using the embedded bytes.

pub(crate) const MAX_ROWS: usize = 64;
pub(crate) const MAX_COLS: usize = 256;
pub(crate) const RSRC1: u32 = 0x408f_0001;
pub(crate) const RSRC2: u32 = 0x0000_009c;
pub(crate) const RSRC3: u32 = 0;
pub(crate) const RAW_SRD_WORD3: u32 = 0x3001_6fac;
pub(crate) const THREADS: [u32; 3] = [64, 1, 1];
pub(crate) const GROUPS: [u32; 3] = [1, 1, 1];
const CODE_END: u32 = 0xbf9f_0000;
const CODE_END_WORDS: usize = 64;

/// Fixed packed BF16 shader and instruction-fetch padding, ready for one upload.
pub(crate) fn bf16_bytes() -> Vec<u8> {
    KernelKind::Bf16.shader_bytes()
}

/// Fixed packed GGML Q8_0 shader and instruction-fetch padding, ready for one upload.
pub(crate) fn q8_0_bytes() -> Vec<u8> {
    KernelKind::Q8_0.shader_bytes()
}

/// Fixed in-place SwiGLU shader: parameter/up/gate SRDs, scalars `[len, 1]`.
/// Requires 1..=64 elements, disjoint SRDs and a finite clamp limit.
/// The exponential/reciprocal approximation is tolerance-based, not bitwise CPU parity.
pub(crate) fn swiglu_bytes() -> Vec<u8> {
    padded_shader(SWIGLU_CODE)
}

/// Fixed in-place residual shader: parameter/input/output SRDs, scalars `[len, 1]`.
/// Requires 1..=64 elements, disjoint SRDs and a finite scale; no fused arithmetic.
pub(crate) fn scaled_add_bytes() -> Vec<u8> {
    padded_shader(SCALED_ADD_CODE)
}

fn padded_shader(code: &[u32]) -> Vec<u8> {
    code.iter()
        .copied()
        .chain(std::iter::repeat_n(CODE_END, CODE_END_WORDS))
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// The only packed matvec layouts supported by the tiny native proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelKind {
    Bf16,
    Q8_0,
}

impl KernelKind {
    /// Check bounded geometry before any GPU allocation/upload or submission.
    /// The caller must additionally match exact packed/input/output slice lengths.
    pub(crate) fn packed_bytes(self, rows: usize, cols: usize) -> Result<usize, &'static str> {
        if !(1..=MAX_ROWS).contains(&rows) || !(1..=MAX_COLS).contains(&cols) {
            return Err("native matvec proof requires 1..=64 rows and 1..=256 columns");
        }
        match self {
            Self::Bf16 => Ok(rows * cols * 2),
            Self::Q8_0 if cols.is_multiple_of(32) => Ok(rows * (cols / 32) * 34),
            Self::Q8_0 => Err("Q8_0 columns must contain complete 32-element blocks"),
        }
    }

    /// Immutable shader words followed by 256 bytes of instruction-fetch padding.
    pub(crate) fn shader_bytes(self) -> Vec<u8> {
        padded_shader(self.code())
    }

    fn code(self) -> &'static [u32] {
        match self {
            Self::Bf16 => BF16_CODE,
            Self::Q8_0 => Q8_0_CODE,
        }
    }
}

// Generated from bf16_matvec_gfx1151.s by LLVM18 llvm-mc, gfx1151, wave64.
// Explicit arrays keep ordinary/offline builds independent of assembler tooling.
const BF16_CODE: &[u32] = &[
    0xb0802006, 0xbf06800e, 0xbfa10030, 0xbf06800c, 0xbfa2002e, 0xbf08ff0c, 0x00000100, 0xbfa2002b,
    0xbf06800d, 0xbfa20029, 0xbf08c00d, 0xbfa20027, 0x360000ff, 0x000003ff, 0xbf800007, 0x7c98000d,
    0xbf800007, 0x8bfe6a7e, 0xbf800007, 0xbfa5001f, 0xd72c0001, 0x0002000c, 0xbf800007, 0x30020281,
    0xbf800007, 0x30040082, 0xbf800007, 0x7e060280, 0xbe8f0080, 0xbe900080, 0xbe910080, 0xbf800007,
    0xe0480000, 0x10400401, 0xe0500000, 0x11010500, 0xbf8903f7, 0x30080890, 0xbf800007, 0x10080b04,
    0xbf800007, 0x06060903, 0xbf800007, 0x800f810f, 0x80108210, 0x80118411, 0xbf0a0c0f, 0xbfa2ffef,
    0xe0680000, 0x80420302, 0xbc7c0000, 0xbfb60003, 0xbfb00000,
];

// Generated from q8_0_matvec_gfx1151.s by LLVM18 llvm-mc, gfx1151, wave64.
const Q8_0_CODE: &[u32] = &[
    0xb0802006, 0xbf06800e, 0xbfa10042, 0xbf06800c, 0xbfa20040, 0xbf08ff0c, 0x00000100, 0xbfa2003d,
    0x8b0f9f0c, 0xbf06800f, 0xbfa1003a, 0xbf06800d, 0xbfa20038, 0xbf08c00d, 0xbfa20036, 0x360000ff,
    0x000003ff, 0xbf800007, 0x7c98000d, 0xbf800007, 0x8bfe6a7e, 0xbf800007, 0xbfa5002e, 0x850f850c,
    0x960fa20f, 0xbf800007, 0xd72c0001, 0x0002000f, 0xbf800007, 0x30040082, 0xbf800007, 0x7e060280,
    0xbe8f0080, 0xbe900080, 0xbe910080, 0xbf800007, 0xe0480000, 0x0f400601, 0xbf8903f7, 0x7e0c1706,
    0xbf800007, 0x8013820f, 0xbe920080, 0xbf800007, 0xe0440000, 0x13400401, 0xe0500000, 0x11010500,
    0xbf8903f7, 0x7e080b04, 0xbf800007, 0x10080906, 0xbf800007, 0x10080b04, 0xbf800007, 0x06060903,
    0xbf800007, 0x80108110, 0x80118411, 0x80128112, 0x80138113, 0xbf0aa012, 0xbfa2ffec, 0x800fa20f,
    0xbf0a0c10, 0xbfa2ffe1, 0xe0680000, 0x80420302, 0xbc7c0000, 0xbfb60003, 0xbfb00000,
];

// Generated from swiglu_gfx1151.s by LLVM18 llvm-mc, gfx1151, wave64.
const SWIGLU_CODE: &[u32] = &[
    0xb0802006, 0xbf06800e, 0xbfa10045, 0xbf06800c, 0xbfa20043, 0xbf08c00c, 0xbfa20041, 0xbf06810d,
    0xbfa1003f, 0x360000ff, 0x000003ff, 0xbf800007, 0x7c98000c, 0xbf800007, 0x8bfe6a7e, 0xbf800007,
    0xbfa50037, 0x30020082, 0xbf800007, 0xe0500000, 0x80000400, 0xe0500000, 0x80410301, 0xe0500000,
    0x80420201, 0xbf8903f7, 0x7c220880, 0xbf800007, 0xbfa3000f, 0x7c220902, 0xbf800007, 0x02040504,
    0xbf800007, 0x3a0a08ff, 0x80000000, 0xbf800007, 0x7c220b03, 0xbf800007, 0x02060b03, 0xbf800007,
    0x7c280903, 0xbf800007, 0x02060903, 0xbf800007, 0x100a04ff, 0xbfb8aa3b, 0xbf800007, 0x7e0c4b05,
    0xbf800007, 0x060c0cf2, 0xbf800007, 0x7e0e02ff, 0x2f800000, 0xbf800007, 0x7c220cff, 0x6f800000,
    0xbf800007, 0x020e0ef2, 0xbf800007, 0x100c0d07, 0xbf800007, 0x7e0c5506, 0xbf800007, 0x10040d02,
    0xbf800007, 0x10040507, 0xbf800007, 0x10040702, 0xbf800007, 0xe0680000, 0x80420201, 0xbc7c0000,
    0xbfb60003, 0xbfb00000,
];

// Generated from scaled_add_gfx1151.s by LLVM18 llvm-mc, gfx1151, wave64.
const SCALED_ADD_CODE: &[u32] = &[
    0xb0802006, 0xbf06800e, 0xbfa1001e, 0xbf06800c, 0xbfa2001c, 0xbf08c00c, 0xbfa2001a, 0xbf06810d,
    0xbfa10018, 0x360000ff, 0x000003ff, 0xbf800007, 0x7c98000c, 0xbf800007, 0x8bfe6a7e, 0xbf800007,
    0xbfa50010, 0x30020082, 0xbf800007, 0xe0500000, 0x80000200, 0xe0500000, 0x80410301, 0xe0500000,
    0x80420401, 0xbf8903f7, 0x10060702, 0xbf800007, 0x06080704, 0xbf800007, 0xe0680000, 0x80420401,
    0xbc7c0000, 0xbfb60003, 0xbfb00000,
];

#[cfg(test)]
mod numerical_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_geometry_is_bounded_without_expanding_weights() {
        assert_eq!(KernelKind::Bf16.packed_bytes(64, 256), Ok(32768));
        assert_eq!(KernelKind::Q8_0.packed_bytes(64, 256), Ok(17408));
        assert_eq!(KernelKind::Bf16.packed_bytes(1, 1), Ok(2));
        assert_eq!(KernelKind::Q8_0.packed_bytes(1, 32), Ok(34));
        for kind in [KernelKind::Bf16, KernelKind::Q8_0] {
            for (rows, cols) in [
                (0, 32),
                (1, 0),
                (65, 32),
                (1, 257),
                (usize::MAX, usize::MAX),
            ] {
                assert!(kind.packed_bytes(rows, cols).is_err());
            }
        }
        for cols in [1, 31, 33, 255] {
            assert!(KernelKind::Q8_0.packed_bytes(1, cols).is_err());
        }
    }

    #[test]
    fn exact_register_contract_preserves_serial_reference_numerics() {
        assert_eq!(RSRC1 & 0x3f, 1); // eight VGPRs for wave64
        assert_eq!((RSRC1 >> 6) & 0xf, 0); // reserved SGPR allocation bits
        assert_eq!((RSRC1 >> 12) & 0xff, 0xf0); // nearest, preserve denormals
        assert_eq!(RSRC1 & (1 << 21), 0); // no DX10 NaN clamp
        assert_ne!(RSRC1 & (1 << 23), 0); // IEEE mode
        assert_eq!(RSRC1 & (1 << 29), 0); // CU mode, not WGP
        assert_ne!(RSRC1 & (1 << 30), 0); // MEM_ORDERED
        assert_eq!(RSRC2, (14 << 1) | (1 << 7));
        assert_eq!(RSRC3, 0);
        assert_eq!(
            RAW_SRD_WORD3,
            4 | (5 << 3) | (6 << 6) | (7 << 9) | (22 << 12) | (3 << 28)
        );
        assert_eq!(THREADS, [64, 1, 1]);
        assert_eq!(GROUPS, [1, 1, 1]);
    }

    #[test]
    fn shader_payloads_have_bounded_load_store_and_termination_encodings() {
        assert_eq!(bf16_bytes(), KernelKind::Bf16.shader_bytes());
        assert_eq!(q8_0_bytes(), KernelKind::Q8_0.shader_bytes());
        for (kind, expected_code_words) in [(KernelKind::Bf16, 53), (KernelKind::Q8_0, 71)] {
            let code = kind.code();
            assert_eq!(code.len(), expected_code_words);
            assert_eq!(code[0], 0xb0802006); // gfx11 wave64
            assert_eq!(
                &code[code.len() - 3..],
                &[0xbc7c0000, 0xbfb60003, 0xbfb00000]
            );
            assert_eq!(code.iter().filter(|word| **word == 0xe0680000).count(), 1);
            assert!(code.contains(&0xbf8903f7)); // vmcnt(0) before ALU use
            assert!(code.contains(&0x10080b04)); // separate multiply
            assert!(code.contains(&0x06060903)); // separate add
            let bytes = kind.shader_bytes();
            assert_eq!(bytes.len(), (expected_code_words + 64) * 4);
            assert!(bytes.len() < 4096);
            assert!(bytes[code.len() * 4..]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|chunk| *chunk == CODE_END.to_le_bytes()));
        }
        assert!(Q8_0_CODE.contains(&0xe0440000)); // sign-extending i8 load
        assert!(Q8_0_CODE.contains(&0x7e0c1706)); // f16 scale -> f32
        assert!(Q8_0_CODE.contains(&0x7e080b04)); // signed quant -> f32
    }

    #[test]
    fn elementwise_programs_use_bounded_read_modify_write_and_shared_page() {
        for (code, bytes, words) in [
            (SWIGLU_CODE, swiglu_bytes(), 74),
            (SCALED_ADD_CODE, scaled_add_bytes(), 35),
        ] {
            assert_eq!(code.len(), words);
            assert_eq!(code[0], 0xb0802006);
            assert_eq!(
                &code[code.len() - 3..],
                &[0xbc7c0000, 0xbfb60003, 0xbfb00000]
            );
            assert!(code.contains(&0xbf08c00c)); // s12 <= 64
            assert!(code.contains(&0xbf06810d)); // s13 == 1
            assert!(code.contains(&0xbf06800e)); // workgroup X == 0
            assert!(code.contains(&0x7c98000c)); // lane < s12
            assert!(code.contains(&0xbf8903f7)); // load completion before ALU
            assert_eq!(code.iter().filter(|word| **word == 0xe0500000).count(), 3);
            assert_eq!(code.iter().filter(|word| **word == 0xe0680000).count(), 1);
            assert!(bytes[words * 4..]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|chunk| *chunk == CODE_END.to_le_bytes()));
        }
        assert!(SCALED_ADD_CODE.contains(&0x10060702)); // scale * input
        assert!(SCALED_ADD_CODE.contains(&0x06080704)); // old output + product
        assert!(SWIGLU_CODE.contains(&0x7e0c4b05)); // exp2
        assert!(SWIGLU_CODE.contains(&0x7e0c5506)); // reciprocal
        assert!(SWIGLU_CODE.contains(&0xbfb8aa3b)); // -log2(e)
        assert!(SWIGLU_CODE.contains(&0x2f800000)); // 2^-32 rescaling
        assert!(SWIGLU_CODE.contains(&0x6f800000)); // denominator > 2^96
        assert!(SWIGLU_CODE.windows(9).any(|words| words
            == [
                0x100c0d07, 0xbf800007, // denominator *= scale
                0x7e0c5506, 0xbf800007, // reciprocal of scaled denominator
                0x10040d02, 0xbf800007, // gate *= reciprocal
                0x10040507, 0xbf800007, // gate *= scale
                0x10040702, // gate *= up
            ]));
        let mut end = 0;
        let mut offsets = Vec::new();
        for bytes in [
            bf16_bytes(),
            q8_0_bytes(),
            swiglu_bytes(),
            scaled_add_bytes(),
        ] {
            let offset = (end + 255) & !255;
            offsets.push(offset);
            end = offset + bytes.len();
        }
        assert_eq!(offsets, [0, 512, 1280, 2048]);
        assert_eq!(end, 2444);
        assert!(end <= 4096);
    }

    /// Explicitly opt-in toolchain check; no GPU, model, driver or network access.
    #[test]
    #[ignore = "requires LLVM llvm-mc, llvm-objcopy and llvm-objdump; never accesses a GPU"]
    fn llvm_sources_match_embedded_words() {
        use std::path::{Path, PathBuf};
        use std::process::Command;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct Temporary(PathBuf);
        impl Drop for Temporary {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        fn run(command: &mut Command) -> std::process::Output {
            let output = command
                .output()
                .expect("could not start LLVM tool; set BEHOLDD_LLVM_BIN");
            assert!(
                output.status.success(),
                "LLVM failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            output
        }
        let tool_dir = std::env::var_os("BEHOLDD_LLVM_BIN").map(PathBuf::from);
        let tool = |name: &str| {
            tool_dir
                .as_ref()
                .map_or_else(|| PathBuf::from(name), |dir| dir.join(name))
        };
        let source_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/hag/kernels");
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch = Temporary(std::env::temp_dir().join(format!(
            "beholdd-hag-kernel-{}-{unique}",
            std::process::id()
        )));
        std::fs::create_dir(&scratch.0).unwrap();
        for (bytes, name) in [
            (bf16_bytes(), "bf16_matvec_gfx1151"),
            (q8_0_bytes(), "q8_0_matvec_gfx1151"),
            (swiglu_bytes(), "swiglu_gfx1151"),
            (scaled_add_bytes(), "scaled_add_gfx1151"),
        ] {
            let object = scratch.0.join(format!("{name}.o"));
            let binary = scratch.0.join(format!("{name}.bin"));
            run(Command::new(tool("llvm-mc"))
                .args([
                    "--triple=amdgcn-amd-amdhsa",
                    "--mcpu=gfx1151",
                    "--mattr=+wavefrontsize64,-wavefrontsize32",
                    "--filetype=obj",
                ])
                .arg(source_dir.join(format!("{name}.s")))
                .arg("-o")
                .arg(&object));
            run(Command::new(tool("llvm-objcopy"))
                .arg("--dump-section")
                .arg(format!(".text={}", binary.display()))
                .arg(&object));
            assert_eq!(
                std::fs::read(binary).unwrap(),
                bytes,
                "assembly drift for {name}"
            );
            let disassembly = run(Command::new(tool("llvm-objdump"))
                .args([
                    "--disassemble",
                    "--mcpu=gfx1151",
                    "--mattr=+wavefrontsize64,-wavefrontsize32",
                ])
                .arg(&object));
            let text = String::from_utf8(disassembly.stdout).unwrap();
            assert!(!text.contains("<unknown>"));
            assert!(text.contains("v_cmp_gt_u32_e32 vcc,"));
            assert!(text.contains("s_waitcnt_vscnt"));
            assert!(!text.contains("v_fma"));
            assert!(!text.contains("v_mac"));
            if name == "swiglu_gfx1151" || name == "scaled_add_gfx1151" {
                assert!(text.contains("s_cmp_eq_u32 s13, 1"));
                assert!(text.contains("s_cmp_gt_u32 s12, 64"));
                assert!(!text.contains(" v8"));
                assert!(!text.contains("s[12:"));
            }
            if name == "swiglu_gfx1151" {
                assert!(text.contains("v_exp_f32_e32 v6, v5"));
                assert!(text.contains("v_rcp_f32_e32 v6, v6"));
                assert!(text.contains("v_cndmask_b32_e32 v2, v4, v2, vcc"));
            }
        }
    }
}
