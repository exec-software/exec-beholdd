//! Two prompt rows and one cached continuation, compared with a single full
//! causal CPU pass. The device sees spare KV capacity containing future data.
//! Only the active output rows may change during either attention command.

use super::*;
use crate::numerics::{ComparisonStats, Tolerance};
use beholdd_backend::{
    execution::{ExecutionError, F32TensorView},
    AttentionConfig, Device, IncrementalAttentionConfig,
};
use std::ops::Range;

const HEADS: usize = 32;
const KV_HEADS: usize = 8;
const DIM: usize = 128;
const QUERY: usize = HEADS * DIM;
const KV: usize = KV_HEADS * DIM;
const PROMPT: usize = 2;
const POSITIONS: usize = PROMPT + 1;
const CAPACITY: usize = POSITIONS + 1;
const STEPS: [(usize, usize); 2] = [(0, PROMPT), (PROMPT, POSITIONS)];

fn scale() -> f32 {
    (DIM as f32).sqrt().recip()
}

struct Fixture {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    reference: Vec<f32>,
}

impl Fixture {
    fn new() -> Result<Self> {
        let mut seed = 0x193a_9ed1_u32;
        let mut values = |width: usize| -> Vec<f32> {
            (0..POSITIONS * width)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 16) as f32 / 65_536. - 0.5
                })
                .collect()
        };
        let mut q = values(QUERY);
        let mut k = values(KV);
        let mut v = values(KV);
        for position in 0..POSITIONS {
            for head in 0..HEADS {
                // Distinguish the four queries mapped to each KV head.
                q[position * QUERY + head * DIM] = (head % 4 + 1) as f32;
            }
            for head in 0..KV_HEADS {
                let base = position * KV + head * DIM;
                k[base] = [-2., 1., 2.][position];
                v[base] = (2 * head) as f32 - 7.;
                v[base + 1] = [4., -4., 1.][position];
                v[base + 2] = -0.;
            }
        }
        // Use the complete-sequence CPU entry point, independent of the
        // incremental command and its query start, offsets and spare KV row.
        let mut reference = vec![f32::NAN; q.len()];
        Cpu.causal_attention(
            &mut reference,
            &q,
            &k,
            &v,
            AttentionConfig {
                n_positions: POSITIONS,
                n_heads: HEADS,
                n_kv_heads: KV_HEADS,
                head_dim: DIM,
                scale: scale(),
            },
        )?;
        ensure!(
            reference.iter().all(|x| x.is_finite()),
            "nonfinite attention reference"
        );
        for head in 0..HEADS {
            let base = head * DIM;
            let group = head / (HEADS / KV_HEADS);
            ensure!(
                reference[base] == (2 * group) as f32 - 7.
                    && reference[base + 1] == 4.
                    && reference[QUERY + base + 1] != reference[2 * QUERY + base + 1],
                "attention reference did not distinguish cache positions or KV groups"
            );
        }
        Ok(Self { q, k, v, reference })
    }
}

// The shadow retains the exact bits accepted on the previous step, including
// any native rounding. No tolerance applies to a previously written output.
struct Guarded {
    view: F32TensorView,
    shadow: Vec<f32>,
    width: usize,
}

impl Guarded {
    fn new(device: &dyn ExecutionDevice, width: usize, tag: f32, future: f32) -> Result<Self> {
        let mut shadow = vec![future; 2 * GUARD + CAPACITY * width];
        shadow[..GUARD].fill(-tag);
        shadow[GUARD + CAPACITY * width..].fill(tag);
        let view = device.upload_f32(&shadow)?.full_view();
        Ok(Self {
            view,
            shadow,
            width,
        })
    }

    fn rows(&self, first: usize, end: usize) -> Result<F32TensorView> {
        Ok(self
            .view
            .view(GUARD + first * self.width, (end - first) * self.width)?)
    }

    fn append(
        &mut self,
        device: &dyn ExecutionDevice,
        source: &[f32],
        first: usize,
        end: usize,
    ) -> Result<()> {
        let start = first * self.width;
        let stop = end * self.width;
        let values = &source[start..stop];
        device.write_f32(&self.rows(first, end)?, values)?;
        self.shadow[GUARD + start..GUARD + stop].copy_from_slice(values);
        Ok(())
    }

    fn read(&self, device: &dyn ExecutionDevice, writable: Range<usize>) -> Result<Vec<f32>> {
        // Invert every expected unchanged bit pattern so a partial read cannot
        // accidentally verify. Unwritten results must fail finite validation.
        let mut actual: Vec<_> = self
            .shadow
            .iter()
            .map(|x| f32::from_bits(!x.to_bits()))
            .collect();
        actual[writable.clone()].fill(f32::NAN);
        device.read_f32(&self.view, &mut actual)?;
        unchanged(&actual, &self.shadow, writable)?;
        Ok(actual)
    }
}

fn unchanged(actual: &[f32], shadow: &[f32], writable: Range<usize>) -> Result<()> {
    ensure!(
        actual.len() == shadow.len()
            && writable.start <= writable.end
            && writable.end <= shadow.len(),
        "invalid guarded buffer extent"
    );
    for (i, (&a, &b)) in actual.iter().zip(shadow).enumerate() {
        ensure!(
            writable.contains(&i) || a.to_bits() == b.to_bits(),
            "unexpected write at word {i}"
        );
    }
    Ok(())
}

fn run(
    device: &dyn ExecutionDevice,
    case: &Fixture,
    start: Instant,
    tolerance: Option<Tolerance>,
    mut verify: impl FnMut(usize) -> Result<()>,
) -> Result<Value> {
    check(start)?;
    ensure!(
        device
            .finite_check_spec()
            .is_some_and(|spec| spec.max_elements >= PROMPT * QUERY),
        "cannot check the full query or attended output"
    );
    let mut checker = device.prepare_finite_check()?;
    let mut q = Guarded::new(device, QUERY, 100_000., -64.)?;
    // A future key has a moderate dot product while its value is far outside
    // the reference range. Reading the spare capacity would change the answer.
    let mut k = Guarded::new(device, KV, 200_000., 0.)?;
    let mut v = Guarded::new(device, KV, 300_000., 16_384.)?;
    let mut out = Guarded::new(device, QUERY, 400_000., f32::NAN)?;
    verify(0)?;
    let mut errors = ComparisonStats::default();
    let mut poll = || check(start).map_err(|e| ExecutionError::Shape(e.to_string()));
    for (step, (first, end)) in STEPS.into_iter().enumerate() {
        check(start)?;
        q.append(device, &case.q, first, end)?;
        k.append(device, &case.k, first, end)?;
        v.append(device, &case.v, first, end)?;
        let query = q.rows(first, end)?;
        let output = out.rows(first, end)?;
        for (name, view) in [
            ("query", query.clone()),
            ("key prefix", k.rows(0, end)?),
            ("value prefix", v.rows(0, end)?),
        ] {
            device
                .check_finite(&mut checker, &view, &mut poll)
                .with_context(|| format!("checking {name} at position {first}"))?;
        }
        {
            let mut commands = CommandList::new();
            commands.incremental_causal_attention(
                &output,
                &query,
                &k.rows(0, CAPACITY)?,
                &v.rows(0, CAPACITY)?,
                IncrementalAttentionConfig {
                    n_query_positions: end - first,
                    query_start: first,
                    n_kv_positions: CAPACITY,
                    n_heads: HEADS,
                    n_kv_heads: KV_HEADS,
                    head_dim: DIM,
                    scale: scale(),
                },
            )?;
            let batch = device.record(&commands)?;
            ensure!(batch.len() == 1, "expected one attention command");
            check(start)?;
            device.wait(&device.submit(&batch)?)?;
        }
        check(start)?;
        device
            .check_finite(&mut checker, &output, &mut poll)
            .context("checking attended values")?;
        for (name, tensor) in [("query", &q), ("key cache", &k), ("value cache", &v)] {
            tensor
                .read(device, 0..0)
                .with_context(|| format!("verifying {name} at position {first}"))?;
        }
        let active = GUARD + first * QUERY..GUARD + end * QUERY;
        let actual = out
            .read(device, active.clone())
            .context("verifying output guards and inactive rows")?;
        errors
            .include(
                &actual[active.clone()],
                &case.reference[first * QUERY..end * QUERY],
                tolerance,
            )
            .with_context(|| format!("comparing attention rows {first}..{end}"))?;
        out.shadow[active.clone()].copy_from_slice(&actual[active]);
        verify(step + 1)?;
        check(start)?;
    }
    ensure!(
        errors.compared == POSITIONS * QUERY,
        "incomplete attention rehearsal"
    );
    let mut report = json!({
        "criterion":"bitwise", "compared":errors.compared, "bitwise_matches":errors.bitwise,
        "max_absolute_error":errors.max_absolute,
        "max_relative_error_nonzero_reference":errors.max_relative_nonzero,
        "finite_checks":4 * STEPS.len(), "attention_commands":STEPS.len(),
        "full_guarded_readbacks":4 * STEPS.len(),
    });
    if let Some(t) = tolerance {
        report["criterion"] = json!("abs(actual-reference) <= atol + rtol * abs(reference)");
        report["atol"] = json!(t.absolute);
        report["rtol"] = json!(t.relative);
        report["max_fraction_of_limit"] = json!(errors.max_fraction);
    }
    Ok(report)
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
const BUFFER_BYTES: u64 = 4 * (2 * CAPACITY * (QUERY + KV) + 8 * GUARD) as u64;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
const TENSOR_BYTES: u64 = BUFFER_BYTES + 276;

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn counts(charge: u64, steps: usize) -> NativeExecutionStats {
    let positions = [0, PROMPT, POSITIONS][steps] as u64;
    let checks = 4 * steps as u64;
    // Each recorded attention batch zeroes a fresh workspace for the largest
    // visible prefix (8 bytes of scores and 4 of probabilities per key, plus
    // 4 alignment bytes) and binds a separate 4-byte scale. No batch overlaps.
    let auxiliary = [0, 12 * PROMPT as u64 + 8, 12 * POSITIONS as u64 + 8];
    let dispatches = positions * HEADS as u64 * 3 + checks;
    NativeExecutionStats {
        allocation_bytes: charge,
        tensor_live_bytes: TENSOR_BYTES,
        tensor_peak_bytes: TENSOR_BYTES,
        auxiliary_peak_bytes: auxiliary[steps],
        // Upload zeroes then fills each guarded tensor. Only the new Q, K and
        // V rows are appended. The output keeps its original NaN poison.
        host_write_bytes: 2 * BUFFER_BYTES
            + 548
            + positions * (QUERY + 2 * KV) as u64 * 4
            + checks * 256
            + auxiliary[..=steps].iter().sum::<u64>(),
        host_read_bytes: steps as u64 * BUFFER_BYTES + checks * 256,
        dispatch_attempts: dispatches,
        dispatch_count: dispatches,
        logical_submissions: steps as u64 + checks,
        ..Default::default()
    }
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn native(node: Node, tolerance: Tolerance, case: &Fixture, start: Instant) -> Result<Value> {
    let spec = NativeExecutionProfile::Qwen3VlProbe
        .finite_check_spec()
        .context("missing native Qwen3-VL finite checker")?;
    ensure!(
        spec.max_elements >= PROMPT * QUERY
            && spec.resident_tensor_bytes == 276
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
        tensor_capacity_bytes: TENSOR_BYTES.try_into()?,
        auxiliary_capacity_bytes: (12 * POSITIONS + 8).try_into()?,
    };
    let footprint = NativeRecordingFootprint {
        batches: 1,
        dispatches: (3 * HEADS * PROMPT) as u64,
        tensor_allocations: 5,
        auxiliary_allocations: 2,
        retained_allocation_references: 6,
        max_batch_commands: 1,
        max_batch_dispatches: (3 * HEADS * PROMPT) as u64,
        ..Default::default()
    };
    with_native(
        node,
        start,
        config,
        footprint,
        |device, budget, expected| {
            let result = run(device, case, start, Some(tolerance), |steps| {
                *expected = counts(expected.allocation_bytes, steps);
                ensure!(
                    device.stats()? == *expected
                        && budget.current_bytes() == expected.allocation_bytes,
                    "unexpected native queue state after {steps} attention commands"
                );
                Ok(())
            })?;
            // All command, tensor and checker handles have retired. The outer
            // wrapper checks this snapshot and then the budget after queue drop.
            expected.tensor_live_bytes = 0;
            Ok(Some(("attention", result)))
        },
    )
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn native(_: Node, _: Tolerance, _: &Fixture, _: Instant) -> Result<Value> {
    anyhow::bail!("--native-attention requires Linux and --features hag-native")
}

pub(super) fn rehearse(target: Option<(Node, Tolerance)>, start: Instant) -> Result<Value> {
    let case = Fixture::new()?;
    let cpu = run(&CpuExecutionDevice::new(), &case, start, None, |_| Ok(()))?;
    let cpu_us = start.elapsed().as_micros();
    let hardware = target
        .map(|(node, t)| native(node, t, &case, start))
        .transpose()?;
    Ok(json!({
        "scope":"synthetic Qwen3-VL grouped-query attention and incremental KV cache",
        "query_heads":HEADS, "kv_heads":KV_HEADS, "head_dimension":DIM,
        "prefill_positions":PROMPT, "continuation_positions":POSITIONS-PROMPT,
        "cache_capacity_positions":CAPACITY, "guard_words_per_side":GUARD,
        "cpu_rehearsal_us":cpu_us, "cpu":cpu, "native":hardware,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_native_requires_a_canonical_node_and_both_bounds() -> Result<()> {
        let off = Some(OsStr::new("0"));
        let args = [
            "--native-attention",
            "/dev/dri/renderD129",
            "--atol",
            "0.01",
            "--rtol",
            "0",
        ]
        .map(OsString::from);
        assert!(matches!(
            parse(&["--cpu-attention".into()], None)?,
            Selection::Attention(None)
        ));
        assert!(matches!(
            parse(&args, off)?,
            Selection::Attention(Some(((_, 129), _)))
        ));
        assert!(parse(&args, None).is_err());
        assert!(parse(&args, Some(OsStr::new("1"))).is_err());
        assert!(parse(&args[..4], off).is_err());
        for (i, v) in [
            (0, "--cpu-attention"),
            (1, "auto"),
            (1, "/dev/dri/renderD0129"),
            (2, "--rtol"),
            (3, "-1"),
            (4, "--atol"),
            (5, "NaN"),
            (5, "2"),
        ] {
            let mut bad = args.clone();
            bad[i] = v.into();
            assert!(parse(&bad, off).is_err());
        }
        Ok(())
    }

    #[test]
    fn cpu_prefill_and_cache_append_match_every_full_sequence_coordinate() -> Result<()> {
        let report = rehearse(None, Instant::now())?;
        assert!(report["native"].is_null());
        let cpu = &report["cpu"];
        assert_eq!(cpu["compared"], 12_288);
        assert_eq!(cpu["bitwise_matches"], 12_288);
        assert_eq!(cpu["finite_checks"], 8);
        assert_eq!(cpu["attention_commands"], 2);
        assert_eq!(cpu["full_guarded_readbacks"], 8);
        Ok(())
    }

    #[test]
    fn prior_outputs_future_rows_and_guards_have_no_error_allowance() -> Result<()> {
        let mut saved = vec![-0.; CAPACITY * QUERY + 2 * GUARD];
        let active = GUARD + PROMPT * QUERY..GUARD + POSITIONS * QUERY;
        saved[active.end..].fill(f32::NAN);
        let mut actual = saved.clone();
        actual[active.clone()].fill(1.);
        unchanged(&actual, &saved, active.clone())?;
        assert!(unchanged(&actual, &saved, 0..0).is_err());
        for i in [
            0,
            GUARD - 1,
            GUARD,
            active.start - 1,
            active.end,
            saved.len() - 1,
        ] {
            let mut bad = actual.clone();
            bad[i] = f32::from_bits(bad[i].to_bits() ^ 1);
            assert!(unchanged(&bad, &saved, active.clone()).is_err());
        }
        Ok(())
    }

    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    #[test]
    fn native_counts_are_bounded_by_visible_prefix_without_a_queue() {
        let initial = counts(8, 0);
        assert_eq!(initial.tensor_live_bytes, 166_164);
        assert_eq!(initial.host_write_bytes, 332_324);
        assert_eq!(initial.auxiliary_peak_bytes, 0);
        let prompt = counts(8, 1);
        assert_eq!(prompt.dispatch_count, 196);
        assert_eq!(prompt.host_write_bytes, 382_532);
        assert_eq!(prompt.auxiliary_peak_bytes, 32);
        let end = counts(8, 2);
        assert_eq!(end.tensor_peak_bytes, 166_164);
        assert_eq!(end.auxiliary_peak_bytes, 44);
        assert_eq!(end.auxiliary_live_bytes, 0);
        assert_eq!(end.host_write_bytes, 408_176);
        assert_eq!(end.host_read_bytes, 333_824);
        assert_eq!(end.dispatch_count, 296);
        assert_eq!(end.logical_submissions, 10);
    }
}
