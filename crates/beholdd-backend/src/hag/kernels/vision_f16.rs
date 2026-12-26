//! IEEE binary16 projection for the Qwen3-VL vision encoder. Dispatch
//! geometry is independent of the dense text library's 4,096-row limit.
//! The shader checks all three byte extents before issuing its first load.
//! The host must also verify ownership, alignment and disjoint destinations.

const MAX_AXIS: usize = 4608;

/// Includes the two 768-column temporal filters and 4,608-square mergers.
/// The largest weight descriptor is 42,467,328 bytes, well within a u32.
pub(crate) fn packed_matrix_bytes(rows: usize, cols: usize) -> Result<usize, &'static str> {
    if !(1..=MAX_AXIS).contains(&rows) || !(1..=MAX_AXIS).contains(&cols) {
        return Err("vision F16 matvec requires 1..=4608 rows and columns");
    }
    Ok(rows * cols * 2)
}

/// Each workgroup writes up to 64 complete rows.
pub(crate) fn dispatch_groups(rows: usize) -> Result<u32, &'static str> {
    if !(1..=MAX_AXIS).contains(&rows) {
        return Err("vision F16 dispatch requires 1..=4608 rows");
    }
    Ok(rows.div_ceil(super::THREADS[0] as usize) as u32)
}

pub(crate) fn program_bytes() -> Vec<u8> {
    super::padded_shader(CODE)
}

// GFX1151 wave64. Source: f16_matvec_gfx1151.s.
// Padded .text SHA-256: 7a3e676a53b68d0ca81c532f18cb28cf6fdc59eebf05185bdf7dc36b6b0c627a
const CODE: &[u32] = &[
    0xb0802006, 0xbf08ff0e, 0x00000047, 0xbfa20038, 0x808f810c, 0xbf08ff0f, 0x000011ff, 0xbfa20034,
    0x808f810d, 0xbf08ff0f, 0x000011ff, 0xbfa20030, 0x8412810c, 0x960f0d12, 0xbf060f02, 0xbfa1002c,
    0x840f820c, 0xbf060f06, 0xbfa10029, 0x840f820d, 0xbf060f0a, 0xbfa10026, 0x360000ff, 0x000003ff,
    0xbf800007, 0xd6460000, 0x04010c0e, 0xbf800007, 0x7c98000d, 0xbf800007, 0x8bfe6a7e, 0xbf800007,
    0xbfa5001b, 0xd72c0001, 0x00020012, 0xbf800007, 0x30040082, 0xbf800007, 0x7e060280, 0xbe900080,
    0xbe910080, 0xbf800007, 0xe0480000, 0x10400401, 0xe0500000, 0x11010500, 0xbf8903f7, 0x7e081704,
    0xbf800007, 0x10080b04, 0xbf800007, 0x06060903, 0xbf800007, 0x80108210, 0x80118411, 0xbf0a0611,
    0xbfa2fff0, 0xe0680000, 0x80420302, 0xbc7c0000, 0xbfb60003, 0xbfb00000,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_geometry_and_partial_waves() {
        for (rows, cols, groups) in [
            (1, 1, 1),
            (63, 768, 1),
            (64, 768, 1),
            (65, 768, 2),
            (1152, 768, 18),
            (3456, 1152, 54),
            (1152, 1152, 18),
            (4304, 1152, 68),
            (1152, 4304, 18),
            (4096, 4608, 64),
            (4608, 4608, 72),
        ] {
            assert_eq!(packed_matrix_bytes(rows, cols), Ok(2 * rows * cols));
            assert_eq!(dispatch_groups(rows), Ok(groups));
        }
        for bad in [0, 4609, usize::MAX] {
            assert!(packed_matrix_bytes(bad, 1).is_err());
            assert!(packed_matrix_bytes(1, bad).is_err());
            assert!(dispatch_groups(bad).is_err());
        }
        assert_eq!(packed_matrix_bytes(4608, 4608), Ok(42_467_328));
        assert!(super::super::dispatch_groups(4304).is_err());
    }

    #[test]
    fn binary16_rows_and_tail_lanes_match_the_cpu_reference() {
        use crate::{cpu::Cpu, Device, Weight};
        use beholdd_format::GgmlType;
        // Known IEEE values independent of the production F16 converter.
        // The odd width alternates the row base between 0 and 2 mod 4.
        let half = [
            (0x0000_u16, 0.0_f32),
            (0x8000, -0.0),
            (0x0001, f32::from_bits(0x3380_0000)),
            (0x8001, f32::from_bits(0xb380_0000)),
            (0x3c00, 1.0),
            (0xb800, -0.5),
            (0x7bff, 65504.0),
        ];
        let rows = 65;
        for cols in [5, 768, 1152, 3456, 4304, 4608] {
            let packed: Vec<u8> = (0..rows * cols)
                .flat_map(|i| half[i % half.len()].0.to_le_bytes())
                .collect();
            let input: Vec<f32> = (0..cols).map(|i| (i % 19) as f32 / 23.0 - 0.5).collect();
            let mut cpu = vec![f32::NAN; rows];
            Cpu::new()
                .matvec(
                    &mut cpu,
                    &input,
                    &Weight {
                        bytes: &packed,
                        kind: GgmlType(1),
                        rows,
                        cols,
                    },
                )
                .unwrap();
            let mut actual = vec![f32::NAN; rows];
            for group in 0..dispatch_groups(rows).unwrap() as usize {
                for lane in 0..64 {
                    let row = (group << 6) + lane;
                    if row >= rows {
                        continue;
                    }
                    let mut sum = 0.0_f32;
                    let mut offset = row * cols * 2;
                    for x in &input {
                        let bits = u16::from_le_bytes([packed[offset], packed[offset + 1]]);
                        let value = half.iter().find(|pair| pair.0 == bits).unwrap().1;
                        sum += value * x;
                        offset += 2;
                    }
                    actual[row] = sum;
                }
            }
            for (a, b) in actual.iter().zip(cpu) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn embedded_program_checks_all_descriptors_and_widens_before_multiply() {
        assert_eq!(program_bytes().len(), 504);
        assert_eq!(&CODE[1..3], &[0xbf08ff0e, 71]); // s14 <= 71
        for offset in [4, 8] {
            assert_eq!(&CODE[offset + 1..offset + 3], &[0xbf08ff0f, 4607]);
        }
        for (index, descriptor) in [(14, 2), (17, 6), (20, 10)] {
            assert_eq!(CODE[index], 0xbf060f00 | descriptor);
            assert_eq!(CODE[index + 1] >> 16, 0xbfa1); // mismatch exits
            assert_eq!(
                index + 2 + (CODE[index + 1] & 0xffff) as usize,
                CODE.len() - 2
            );
        }
        assert_eq!(
            &CODE[46..53],
            &[0xbf8903f7, 0x7e081704, 0xbf800007, 0x10080b04, 0xbf800007, 0x06060903, 0xbf800007,]
        );
        assert_eq!(
            &CODE[57..],
            &[0xe0680000, 0x80420302, 0xbc7c0000, 0xbfb60003, 0xbfb00000]
        );
    }

    #[test]
    #[ignore = "requires LLVM tools for offline GFX1151 assembly comparison"]
    fn llvm_f16_matvec_source_matches_embedded_words() {
        use std::{
            env, fs,
            path::PathBuf,
            process::Command,
            time::{SystemTime, UNIX_EPOCH},
        };
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let scratch =
            Scratch(env::temp_dir().join(format!("beholdd-f16-{}-{stamp}", std::process::id())));
        fs::create_dir(&scratch.0).unwrap();
        let object = scratch.0.join("vision.o");
        let binary = scratch.0.join("vision.bin");
        let tools = env::var_os("BEHOLDD_LLVM_BIN")
            .map(PathBuf::from)
            .unwrap_or_default();
        let run = |cmd: &mut Command| {
            let out = cmd
                .output()
                .expect("LLVM tool unavailable, set BEHOLDD_LLVM_BIN");
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            out.stdout
        };
        let target = [
            "--mcpu=gfx1151",
            "--mattr=+wavefrontsize64,-wavefrontsize32",
        ];
        run(Command::new(tools.join("llvm-mc"))
            .args(target)
            .args(["--triple=amdgcn-amd-amdhsa", "--filetype=obj"])
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/hag/kernels/f16_matvec_gfx1151.s"
            ))
            .arg("-o")
            .arg(&object));
        run(Command::new(tools.join("llvm-objcopy"))
            .arg("--dump-section")
            .arg(format!(".text={}", binary.display()))
            .arg(&object));
        assert_eq!(fs::read(binary).unwrap(), program_bytes());
        let disassembly = run(Command::new(tools.join("llvm-objdump"))
            .args(target)
            .args(["--disassemble", "--reloc"])
            .arg(&object));
        let text = std::str::from_utf8(&disassembly).unwrap();
        for op in ["v_cvt_f32_f16", "v_mul_f32", "v_add_f32", "s_waitcnt_vscnt"] {
            assert!(text.contains(op), "missing {op}");
        }
        for bad in ["R_AMDGPU_", "<unknown>", "v_fma", "v_mac"] {
            assert!(!text.contains(bad), "unexpected {bad}");
        }
    }
}
