//! Synthetic Qwen3-VL packed-matvec diagnostic. No GGUF or checkpoint access.
//! Use --cpu first. Under external process, memory and thermal supervision,
//! use HAG_TRACE_SUBMISSION=0 and --native /dev/dri/renderDNNN for hardware.
//! The entire CPU rehearsal finishes before the first device examination.

use std::{
    ffi::{OsStr, OsString},
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use beholdd_backend::{
    cpu::Cpu,
    execution::{CommandList, CpuExecutionDevice, ExecutionDevice, LinearMode},
    Weight,
};
use beholdd_format::GgmlType;
use beholdd_memory::available_memory;
use serde_json::{json, Value};

const USAGE: &str = "usage: hag_qwen3vl_quant_probe --cpu | --native /dev/dri/renderDNNN";
const ROWS: [usize; 4] = [1, 63, 64, 65];
const WIDTHS: [usize; 2] = [4096, 12288];
const FORMATS: [(GgmlType, usize); 2] = [(GgmlType(13), 176), (GgmlType(23), 136)];
const GUARD: usize = 64;
const MIB: u64 = 1 << 20;

fn parse(args: &[OsString], trace: Option<&OsStr>) -> Result<Option<(PathBuf, u8)>> {
    match args {
        [flag] if flag == "--cpu" => Ok(None),
        [flag, node] if flag == "--native" => {
            ensure!(
                trace == Some(OsStr::new("0")),
                "set HAG_TRACE_SUBMISSION exactly to 0"
            );
            let path = node.to_str().context(USAGE)?;
            let minor = path
                .strip_prefix("/dev/dri/renderD")
                .and_then(|s| s.parse::<u8>().ok())
                .context(USAGE)?;
            ensure!(
                minor >= 128 && path == format!("/dev/dri/renderD{minor}"),
                USAGE
            );
            Ok(Some((node.into(), minor)))
        }
        _ => anyhow::bail!(USAGE),
    }
}

fn check(start: Instant) -> Result<()> {
    ensure!(
        start.elapsed() < Duration::from_secs(60),
        "probe deadline exceeded"
    );
    Ok(())
}

fn admit() -> Result<()> {
    // All 16 fixtures, both input/score pairs and the largest packed copy
    // fit in 8 MiB. Reserve a further 56 MiB for the bounded native queue,
    // transfer staging, worker stacks, CPU scratch and process overhead.
    ensure!(
        available_memory()?.effective_available_bytes() >= 64 * MIB,
        "quantization probe requires 64 MiB of available memory"
    );
    Ok(())
}

struct Case {
    kind: GgmlType,
    rows: usize,
    cols: usize,
    packed: Vec<u8>,
    inputs: [Vec<f32>; 2],
    scores: [Vec<f32>; 2],
}

impl Case {
    fn new(kind: GgmlType, block_bytes: usize, rows: usize, cols: usize) -> Result<Self> {
        let blocks = cols / 256;
        let mut packed = vec![0; rows * blocks * block_bytes];
        // Vary all packed fields, including Q5 high planes and IQ4 signed
        // scales. Use finite normal half multipliers with unique row tags.
        let mut seed = 0x1aa4_8f13_u32 ^ kind.0;
        for (index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            for byte in block.iter_mut() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (seed >> 24) as u8;
            }
            let row = (index / blocks) as u16;
            let col = (index % blocks) as u16;
            let sign = ((row ^ col) & 1) << 15;
            let scale = sign | (0x2411 + row + 71 * col);
            block[..2].copy_from_slice(&scale.to_le_bytes());
            if kind == GgmlType(13) {
                block[2..4].copy_from_slice(&(0x2903 + 5 * row + col).to_le_bytes());
            }
        }
        let inputs: [Vec<f32>; 2] = std::array::from_fn(|pass| {
            (0..cols)
                .map(|i| {
                    let n = (i * [97, 509][pass] + 317 * pass + i / 256) % 2039;
                    (n as f32 - 1019.) / 997.
                })
                .collect::<Vec<_>>()
        });
        let mut scores: [Vec<f32>; 2] = std::array::from_fn(|_| vec![f32::NAN; rows]);
        let weight = Weight {
            kind,
            rows,
            cols,
            bytes: &packed,
        };
        for (x, y) in inputs.iter().zip(&mut scores) {
            Cpu.matvec_with_threads(y, x, &weight, 1)?;
            ensure!(y.iter().all(|v| v.is_finite()), "nonfinite CPU reference");
        }
        ensure!(scores[0] != scores[1], "fixture does not exercise replay");
        Ok(Self {
            kind,
            rows,
            cols,
            packed,
            inputs,
            scores,
        })
    }

    fn run(&self, device: &dyn ExecutionDevice, start: Instant) -> Result<()> {
        check(start)?;
        ensure!(device.supports(self.kind), "unsupported packed format");
        let encoded = device.upload_weight(&Weight {
            bytes: &self.packed,
            kind: self.kind,
            rows: self.rows,
            cols: self.cols,
        })?;
        let prepared = device.prepare_weight(&encoded)?;
        let input = device.allocate_f32(self.cols)?.full_view();
        let output = device.allocate_f32(self.rows + 2 * GUARD)?.full_view();
        let mut commands = CommandList::new();
        commands.linear(
            &output.view(GUARD, self.rows)?,
            &input,
            &prepared,
            LinearMode::Overwrite,
        )?;
        let batch = device.record(&commands)?;
        drop((commands, prepared, encoded));
        ensure!(batch.len() == 1, "expected one linear command");

        for (pass, (x, expected)) in self.inputs.iter().zip(&self.scores).enumerate() {
            check(start)?;
            // Adjacent full waves catch writes outside either end of the
            // subview. Re-poison all destinations before replaying the batch.
            let mut actual = vec![f32::NAN; output.len()];
            actual[..GUARD].fill(-123456.);
            actual[GUARD + self.rows..].fill(654321.);
            device.write_f32(&input, x)?;
            device.write_f32(&output, &actual)?;
            check(start)?;
            device.wait(&device.submit(&batch)?)?;
            check(start)?;
            actual.fill(f32::NAN);
            device.read_f32(&output, &mut actual)?;
            compare(&actual, expected).with_context(|| format!("pass {pass}"))?;
        }
        check(start)
    }
}

fn compare(actual: &[f32], expected: &[f32]) -> Result<()> {
    ensure!(
        actual.len() == expected.len() + 2 * GUARD,
        "invalid readback length"
    );
    let (guard, rest) = actual.split_at(GUARD);
    let (values, tail) = rest.split_at(expected.len());
    ensure!(
        guard.iter().all(|&v| v == -123456.) && tail.iter().all(|&v| v == 654321.),
        "output canary changed"
    );
    // Both shader programs use a separate multiply and add in increasing
    // column order. No approximate tolerance or signed-zero substitution.
    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
        ensure!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "row {i} differs, actual {a:?}, reference {b:?}"
        );
    }
    Ok(())
}

fn rehearse(start: Instant) -> Result<Vec<Case>> {
    let cpu = CpuExecutionDevice::new();
    let mut cases = Vec::with_capacity(16);
    for (kind, bytes) in FORMATS {
        for cols in WIDTHS {
            for rows in ROWS {
                check(start)?;
                let case = Case::new(kind, bytes, rows, cols)?;
                case.run(&cpu, start)
                    .with_context(|| format!("CPU {kind:?} {rows}x{cols}"))?;
                cases.push(case);
            }
        }
    }
    Ok(cases)
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn native(node: PathBuf, minor: u8, cases: &[Case], start: Instant) -> Result<Value> {
    use beholdd_backend::hag::native_execution::{
        MemoryBudget, NativeExecutionConfig, NativeExecutionDevice, NativeExecutionProfile,
        NativeExecutionStats, NativeRecordingFootprint,
    };
    use std::{
        fs,
        os::unix::fs::{FileTypeExt, MetadataExt},
    };

    let verify = || -> Result<()> {
        let meta = fs::symlink_metadata(&node)?;
        ensure!(
            meta.file_type().is_char_device()
                && meta.rdev() == (226_u64 << 8 | u64::from(minor))
                && fs::canonicalize(&node)? == node,
            "expected the named DRM render device"
        );
        Ok(())
    };
    let profile = NativeExecutionProfile::Qwen3VlProbe;
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 549_120,
        tensor_capacity_bytes: 49_924,
        auxiliary_capacity_bytes: 4096,
    };
    let recording = NativeRecordingFootprint {
        batches: 1,
        dispatches: 1,
        weight_allocations: 1,
        tensor_allocations: 2,
        retained_allocation_references: 3,
        max_batch_commands: 1,
        max_batch_dispatches: 1,
        ..Default::default()
    }
    .host_bytes()?;
    let charge = config.allocation_bytes_for_profile(profile)?;
    ensure!(
        charge <= 2 * MIB && recording <= MIB,
        "queue or recording exceeds budget"
    );
    admit()?;
    check(start)?;
    verify()?;
    let budget = MemoryBudget::new(2 * MIB);
    let result = (|| -> Result<_> {
        let device = NativeExecutionDevice::open_with_profile(&node, &budget, config, profile)?;
        verify()?;
        let mut expected = NativeExecutionStats {
            allocation_bytes: charge,
            ..Default::default()
        };
        ensure!(
            device.profile() == profile
                && budget.current_bytes() == charge
                && device.stats()? == expected,
            "unexpected fresh native queue"
        );
        for case in cases {
            case.run(&device, start)
                .with_context(|| format!("native {:?} {}x{}", case.kind, case.rows, case.cols))?;
            // One upload, one zero initialization per tensor, two input
            // and sentinel writes, two complete guarded output readbacks.
            let packed = case.packed.len() as u64;
            let dest = (case.rows + 2 * GUARD) as u64 * 4;
            let tensors = case.cols as u64 * 4 + dest;
            expected.weight_peak_bytes = expected.weight_peak_bytes.max(packed);
            expected.tensor_peak_bytes = expected.tensor_peak_bytes.max(tensors);
            expected.uploaded_weight_bytes += packed;
            expected.host_write_bytes += packed + 3 * tensors;
            expected.host_read_bytes += 2 * dest;
            expected.dispatch_attempts += 2;
            expected.dispatch_count += 2;
            expected.logical_submissions += 2;
            ensure!(
                device.stats()? == expected && budget.current_bytes() == charge,
                "incorrect counters, queue health or resource retirement after {} dispatches",
                expected.dispatch_count
            );
        }
        Ok(expected)
    })();
    let retained = budget.current_bytes();
    if retained != 0 {
        let why = format!("queue retained {retained} bytes after drop");
        return match result {
            Err(e) => Err(e.context(why)),
            Ok(_) => anyhow::bail!(why),
        };
    }
    let stats = result?;
    check(start)?;
    Ok(json!({
        "render_node": node, "profile": format!("{profile:?}"),
        "gpu_budget_bytes": 2 * MIB, "gpu_charge_bytes": charge,
        "recording_estimate_bytes": recording, "budget_after_drop_bytes": retained,
        "weight_peak_bytes": stats.weight_peak_bytes, "tensor_peak_bytes": stats.tensor_peak_bytes,
        "uploaded_weight_bytes": stats.uploaded_weight_bytes, "host_write_bytes": stats.host_write_bytes,
        "host_read_bytes": stats.host_read_bytes, "fenced_dispatches": stats.dispatch_count,
        "logical_submissions": stats.logical_submissions,
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn native(_: PathBuf, _: u8, _: &[Case], _: Instant) -> Result<Value> {
    anyhow::bail!("--native requires Linux and --features hag-native")
}

fn main() -> Result<()> {
    let selection = parse(
        &std::env::args_os().skip(1).collect::<Vec<_>>(),
        std::env::var_os("HAG_TRACE_SUBMISSION").as_deref(),
    )?;
    ensure!(
        selection.is_none() || cfg!(all(target_os = "linux", feature = "hag-native")),
        "--native requires Linux and --features hag-native"
    );
    let start = Instant::now();
    admit()?;
    let cases = rehearse(start)?;
    let cpu_us = start.elapsed().as_micros();
    let hardware = selection
        .map(|(node, minor)| native(node, minor, &cases, start))
        .transpose()?;
    let report = json!({
        "schema": 1, "scope": "synthetic Q5_K and IQ4_XS packed matvec",
        "gpu_qualified": false, "full_graph_available": false, "cpu_fallback": false,
        "widths": WIDTHS, "rows": ROWS, "case_count": cases.len(),
        "passes_per_case": 2, "guard_words_per_side": GUARD,
        "bitwise_matches_per_backend": cases.iter().map(|case| 2 * case.rows).sum::<usize>(),
        "cpu_rehearsal_us": cpu_us, "native": hardware, "total_us": start.elapsed().as_micros(),
    });
    serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_requires_no_device_and_native_is_explicit() {
        let off = Some(OsStr::new("0"));
        let args = ["--native", "/dev/dri/renderD128"].map(OsString::from);
        assert!(parse(&["--cpu".into()], None).unwrap().is_none());
        assert!(parse(&[], off).is_err());
        assert_eq!(parse(&args, off).unwrap().unwrap().1, 128);
        for trace in [None, Some(OsStr::new("1")), Some(OsStr::new("00"))] {
            assert!(parse(&args, trace).is_err());
        }
        for name in [
            "auto",
            "/dev/dri/renderD127",
            "/dev/dri/renderD0128",
            "/dev/dri/../dri/renderD128",
            "/dev/dri/renderD256",
        ] {
            assert!(parse(&["--native".into(), name.into()], off).is_err());
        }
    }

    #[test]
    fn checks_both_guards_unwritten_rows_and_signed_zero() -> Result<()> {
        let mut out = vec![-123456.; 2 * GUARD + 1];
        out[GUARD] = -0.;
        out[GUARD + 1..].fill(654321.);
        compare(&out, &[-0.])?;
        assert!(compare(&out, &[0.]).is_err());
        for i in [0, GUARD - 1, GUARD, GUARD + 1, 2 * GUARD] {
            let mut corrupted = out.clone();
            corrupted[i] = f32::NAN;
            assert!(compare(&corrupted, &[-0.]).is_err());
        }
        Ok(())
    }
}
