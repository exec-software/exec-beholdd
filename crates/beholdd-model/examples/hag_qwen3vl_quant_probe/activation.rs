//! Check the device FFN activation schedule independently of packed weights.
//! Only the gate payload has a native error allowance. The entire up buffer
//! and both pairs of guard regions must survive every pass bit for bit.

use super::*;
use beholdd_backend::{execution::ExecutionError, Device};

const WIDTH: usize = 12_288;
const SLICE: usize = 4096;
const PADDED: usize = WIDTH + 2 * GUARD;
const PASSES: usize = 2;
const BODY: std::ops::Range<usize> = GUARD..GUARD + WIDTH;

#[derive(Debug, Clone, Copy)]
pub(super) struct Tolerance {
    absolute: f64,
    relative: f64,
}

impl Tolerance {
    pub(super) fn parse(absolute: &OsStr, relative: &OsStr) -> Result<Self> {
        let bound = |value: &OsStr| -> Result<f64> {
            let n = value.to_str().context(USAGE)?.parse::<f64>()?;
            ensure!(n.is_finite() && (0.0..=1.0).contains(&n), USAGE);
            Ok(n)
        };
        Ok(Self {
            absolute: bound(absolute)?,
            relative: bound(relative)?,
        })
    }
}

struct Inputs {
    gate: Vec<f32>,
    up: Vec<f32>,
    expected: Vec<f32>,
}

impl Inputs {
    fn new(pass: usize) -> Result<Self> {
        let mut gate = vec![0.; PADDED];
        let mut up = vec![0.; PADDED];
        for (buffer, tag) in [(&mut gate, 100_000.), (&mut up, 200_000.)] {
            buffer[..GUARD].fill(-tag - pass as f32);
            buffer[GUARD + WIDTH..].fill(tag + pass as f32);
        }
        for i in 0..WIDTH {
            let g = ((i * 97 + pass * 127) % 2039) as f32 - 1019.;
            let u = ((i * 71 + pass * 311) % 1021) as f32 - 510.;
            // Include signed zeros and an unmistakable in-place change
            // in every slice, even with the largest admitted error budget.
            let (x, y) = match i % SLICE {
                0 => (8. + pass as f32, -2.),
                1 => (-0., 1.),
                2 => (0., -1.),
                4095 => (-1., -0.),
                _ => (g / 128., u / 128.),
            };
            gate[GUARD + i] = x;
            up[GUARD + i] = y;
        }
        let mut expected = gate[BODY].to_vec();
        Cpu.swiglu(&mut expected, &up[BODY], 0.)?;
        ensure!(
            expected.iter().all(|v| v.is_finite()),
            "nonfinite CPU SwiGLU"
        );
        Ok(Self { gate, up, expected })
    }
}

fn exact(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

#[derive(Default)]
struct Errors {
    compared: usize,
    bitwise: usize,
    max_absolute: f64,
    max_relative_nonzero: f64,
    max_fraction: f64,
}

impl Errors {
    fn observe(
        &mut self,
        gate: &[f32],
        up: &[f32],
        case: &Inputs,
        tolerance: Option<Tolerance>,
    ) -> Result<()> {
        ensure!(
            gate.len() == PADDED
                && case.expected.len() == WIDTH
                && exact(&gate[..GUARD], &case.gate[..GUARD])
                && exact(&gate[GUARD + WIDTH..], &case.gate[GUARD + WIDTH..]),
            "incorrect gate extent or changed gate guard"
        );
        ensure!(exact(up, &case.up), "up input or guard changed");
        for (i, (&a, &b)) in gate[BODY].iter().zip(&case.expected).enumerate() {
            ensure!(a.is_finite() && b.is_finite(), "nonfinite activation {i}");
            let same = a.to_bits() == b.to_bits();
            let error = (f64::from(a) - f64::from(b)).abs();
            let magnitude = f64::from(b).abs();
            if let Some(t) = tolerance {
                let limit = t.absolute + t.relative * magnitude;
                ensure!(error <= limit, "activation {i} differs: actual {a}, reference {b}, error {error} exceeds {limit}");
                if limit > 0. {
                    self.max_fraction = self.max_fraction.max(error / limit);
                }
            } else {
                ensure!(
                    same,
                    "CPU activation {i} differs: actual {a:?}, reference {b:?}"
                );
            }
            self.max_absolute = self.max_absolute.max(error);
            if magnitude > 0. {
                self.max_relative_nonzero = self.max_relative_nonzero.max(error / magnitude);
            }
            self.bitwise += usize::from(same);
            self.compared += 1;
        }
        Ok(())
    }

    fn report(&self, tolerance: Option<Tolerance>) -> Result<Value> {
        ensure!(
            self.compared == PASSES * WIDTH,
            "incomplete activation rehearsal"
        );
        let mut report = json!({
            "criterion": "bitwise", "compared": self.compared, "bitwise_matches": self.bitwise,
            "max_absolute_error": self.max_absolute,
            "max_relative_error_nonzero_reference": self.max_relative_nonzero,
            "unchanged_up_values": PASSES * WIDTH, "finite_checks": PASSES * 3,
            "swiglu_dispatches": PASSES * (WIDTH / SLICE),
        });
        if let Some(t) = tolerance {
            report["criterion"] = json!("abs(actual-reference) <= atol + rtol * abs(reference)");
            report["atol"] = json!(t.absolute);
            report["rtol"] = json!(t.relative);
            report["max_fraction_of_limit"] = json!(self.max_fraction);
        }
        Ok(report)
    }
}

fn run(
    device: &dyn ExecutionDevice,
    cases: &[Inputs; PASSES],
    start: Instant,
    tolerance: Option<Tolerance>,
    mut verify: impl FnMut(usize) -> Result<()>,
) -> Result<Value> {
    check(start)?;
    ensure!(
        device
            .finite_check_spec()
            .is_some_and(|s| s.max_elements >= WIDTH),
        "device cannot validate a full FFN activation"
    );
    let mut checker = device.prepare_finite_check()?;
    let gate = device.allocate_f32(PADDED)?.full_view();
    let up = device.allocate_f32(PADDED)?.full_view();
    let g = gate.view(GUARD, WIDTH)?;
    let u = up.view(GUARD, WIDTH)?;
    let mut actual_gate = vec![f32::NAN; PADDED];
    let mut actual_up = vec![f32::NAN; PADDED];
    let mut errors = Errors::default();
    let mut poll = || check(start).map_err(|e| ExecutionError::Shape(e.to_string()));
    verify(0)?;
    for (pass, case) in cases.iter().enumerate() {
        check(start)?;
        device.write_f32(&gate, &case.gate)?;
        device.write_f32(&up, &case.up)?;
        device
            .check_finite(&mut checker, &g, &mut poll)
            .context("checking gate")?;
        device
            .check_finite(&mut checker, &u, &mut poll)
            .context("checking up")?;
        for offset in (0..WIDTH).step_by(SLICE) {
            check(start)?;
            let mut commands = CommandList::new();
            commands.swiglu(&g.view(offset, SLICE)?, &u.view(offset, SLICE)?, 0.)?;
            let batch = device.record(&commands)?;
            ensure!(batch.len() == 1, "expected one SwiGLU command");
            check(start)?;
            device.wait(&device.submit(&batch)?)?;
            check(start)?;
        }
        device
            .check_finite(&mut checker, &g, &mut poll)
            .context("checking activated gate")?;
        actual_gate.fill(f32::NAN);
        actual_up.fill(f32::NAN);
        device.read_f32(&gate, &mut actual_gate)?;
        device.read_f32(&up, &mut actual_up)?;
        errors
            .observe(&actual_gate, &actual_up, case, tolerance)
            .with_context(|| format!("activation pass {pass}"))?;
        verify(pass + 1)?;
        check(start)?;
    }
    errors.report(tolerance)
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn native(
    node: Node,
    tolerance: Tolerance,
    cases: &[Inputs; PASSES],
    start: Instant,
) -> Result<Value> {
    const PAIR: u64 = 2 * PADDED as u64 * 4;
    const PACKET: u64 = 276;
    let spec = NativeExecutionProfile::Qwen3VlProbe
        .finite_check_spec()
        .context("missing native Qwen3-VL finite checker")?;
    ensure!(
        spec.max_elements >= WIDTH
            && spec.resident_tensor_bytes == PACKET
            && spec.initialization_write_bytes == 548
            && spec.host_scratch_bytes <= 512
            && spec.pending_write_bytes == 256
            && spec.status_read_bytes == 256
            && spec.physical_dispatches == 1
            && spec.logical_submissions == 1,
        "unexpected native checker limits or traffic"
    );
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 4,
        tensor_capacity_bytes: (PAIR + PACKET) as u32,
        auxiliary_capacity_bytes: 4096,
    };
    let footprint = NativeRecordingFootprint {
        batches: 1,
        dispatches: 1,
        tensor_allocations: 3,
        auxiliary_allocations: 1,
        retained_allocation_references: 3,
        max_batch_commands: 1,
        max_batch_dispatches: 1,
        ..Default::default()
    };
    with_native(
        node,
        start,
        config,
        footprint,
        |device, budget, expected| {
            let result = run(device, cases, start, Some(tolerance), |passes| {
                let n = passes as u64;
                expected.tensor_peak_bytes = PAIR + PACKET;
                expected.tensor_live_bytes = PAIR + PACKET;
                expected.auxiliary_peak_bytes = if n > 0 { 4 } else { 0 };
                // Both guarded buffers initialize once. Each pass overwrites and
                // reads both, checks three statuses and binds three F32 limits.
                expected.host_write_bytes = PAIR + 548 + n * (PAIR + 3 * (256 + 4));
                expected.host_read_bytes = n * (PAIR + 3 * 256);
                expected.dispatch_attempts = 6 * n;
                expected.dispatch_count = 6 * n;
                expected.logical_submissions = 6 * n;
                ensure!(
                    device.stats()? == *expected
                        && budget.current_bytes() == expected.allocation_bytes,
                    "unexpected native queue state after {passes} activation passes"
                );
                Ok(())
            })?;
            // run() has released both buffers and the private checker. The shared
            // queue wrapper checks this final state and then the released budget.
            expected.tensor_live_bytes = 0;
            Ok(Some(result))
        },
    )
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn native(_: Node, _: Tolerance, _: &[Inputs; PASSES], _: Instant) -> Result<Value> {
    anyhow::bail!("--native-activation requires Linux and --features hag-native")
}

pub(super) fn rehearse(target: Option<(Node, Tolerance)>, start: Instant) -> Result<Value> {
    let cases = [Inputs::new(0)?, Inputs::new(1)?];
    ensure!(
        cases[0].gate[BODY] != cases[1].gate[BODY]
            && cases[0].up[BODY] != cases[1].up[BODY]
            && cases[0].expected != cases[1].expected,
        "activation fixtures do not exercise changed inputs"
    );
    let cpu = run(&CpuExecutionDevice::new(), &cases, start, None, |_| Ok(()))?;
    let cpu_us = start.elapsed().as_micros();
    let hardware = target
        .map(|(node, tolerance)| native(node, tolerance, &cases, start))
        .transpose()?;
    Ok(json!({
        "scope": "synthetic Qwen3-VL finite checks and unclamped SwiGLU",
        "width": WIDTH, "slice_width": SLICE, "passes": PASSES, "guard_words_per_side": GUARD,
        "cpu_rehearsal_us": cpu_us, "cpu": cpu, "native": hardware,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_requires_a_complete_explicit_native_request() -> Result<()> {
        let trace = Some(OsStr::new("0"));
        let args = [
            "--native-activation",
            "/dev/dri/renderD128",
            "--atol",
            "0",
            "--rtol",
            "1",
        ]
        .map(OsString::from);
        assert!(matches!(
            parse(&["--cpu-activation".into()], None)?,
            Selection::Activation(None)
        ));
        assert!(matches!(
            parse(&args, trace)?,
            Selection::Activation(Some(((_, 128), _)))
        ));
        assert!(parse(&args, None).is_err());
        assert!(parse(&args[..4], trace).is_err());
        for (index, value) in [
            (0, "--native"),
            (0, "--cpu-activation"),
            (1, "auto"),
            (1, "/dev/dri/renderD0128"),
            (2, "--rtol"),
            (3, "NaN"),
            (3, "-0.1"),
            (4, "--atol"),
            (5, "inf"),
            (5, "1.1"),
        ] {
            let mut invalid = args.clone();
            invalid[index] = value.into();
            assert!(parse(&invalid, trace).is_err());
        }
        Ok(())
    }

    #[test]
    fn cpu_only_rehearsal_compares_both_guarded_passes() -> Result<()> {
        let receipt = rehearse(None, Instant::now())?;
        assert!(receipt["native"].is_null());
        let cpu = &receipt["cpu"];
        assert_eq!(cpu["compared"], 24_576);
        assert_eq!(cpu["bitwise_matches"], 24_576);
        assert_eq!(cpu["unchanged_up_values"], 24_576);
        assert_eq!(cpu["finite_checks"], 6);
        assert_eq!(cpu["swiglu_dispatches"], 6);
        assert_eq!(cpu["max_absolute_error"], 0.);
        Ok(())
    }

    #[test]
    fn tolerance_only_applies_to_finite_gate_values() -> Result<()> {
        let mut case = Inputs::new(0)?;
        case.expected[..2].copy_from_slice(&[2., -0.]);
        let mut gate = case.gate.clone();
        gate[BODY].copy_from_slice(&case.expected);
        let limits = Some(Tolerance {
            absolute: 0.25,
            relative: 0.125,
        });
        let compare = |g: &[f32], u: &[f32], t| Errors::default().observe(g, u, &case, t);
        compare(&gate, &case.up, None)?;
        gate[GUARD + 1] = 0.;
        assert!(compare(&gate, &case.up, None).is_err());
        gate[GUARD] = 2.5;
        gate[GUARD + 1] = 0.25;
        let mut errors = Errors::default();
        errors.observe(&gate, &case.up, &case, limits)?;
        assert_eq!(errors.max_absolute, 0.5);
        assert_eq!(errors.max_relative_nonzero, 0.25);
        assert_eq!(errors.max_fraction, 1.);
        assert!(errors.report(limits).is_err());
        for index in [
            0,
            GUARD - 1,
            GUARD,
            GUARD + WIDTH - 1,
            GUARD + WIDTH,
            PADDED - 1,
        ] {
            let mut bad = gate.clone();
            bad[index] = f32::NAN;
            assert!(compare(&bad, &case.up, limits).is_err());
            let mut changed = case.up.clone();
            changed[index] = f32::from_bits(changed[index].to_bits() ^ 1);
            assert!(compare(&gate, &changed, limits).is_err());
        }
        gate[GUARD] = 2.51;
        assert!(compare(&gate, &case.up, limits).is_err());
        Ok(())
    }
}
