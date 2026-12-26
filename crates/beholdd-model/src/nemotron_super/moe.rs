//! Single-position Nemotron 3 Super latent MoE. The only expert group is
//! always selected. Bias controls membership, never the projection weights.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device, Weight};
use beholdd_core::ggml_block_geometry;
use beholdd_format::GgufTensor;
use beholdd_memory::WeightAccess;

use super::{finite, Moe, Run, LIMITS, WIDTH};

const EXPERTS: usize = 512;
const TOP: usize = 22;
const LATENT: usize = 1024;
const HIDDEN: usize = 2688;

fn routes(mut scores: Vec<f32>, bias: &[f32]) -> Result<[(usize, f32); TOP]> {
    ensure!(
        scores.len() == EXPERTS && bias.len() == EXPERTS,
        "invalid Super router or correction width"
    );
    finite(&scores)?;
    finite(bias)?;
    let mut rank = [0.; EXPERTS];
    for (i, score) in scores.iter_mut().enumerate() {
        *score = 1. / (1. + (-*score).exp());
        rank[i] = *score + bias[i];
    }
    finite(&rank)?;
    let mut ids: [usize; EXPERTS] = std::array::from_fn(|i| i);
    ids.sort_unstable_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
    // Match NemotronHTopkRouter, including its all-underflow behavior.
    let mass = ids[..TOP].iter().map(|&i| scores[i]).sum::<f32>() + 1e-20;
    Ok(std::array::from_fn(|i| {
        let id = ids[i];
        (id, scores[id] / mass * 5.)
    }))
}

fn relu2(x: &mut [f32]) -> Result<()> {
    finite(x)?;
    for v in x.iter_mut() {
        let positive = v.max(0.);
        *v = positive * positive;
    }
    finite(x)
}

/// The GGUF expert axis is outermost. Only the selected expert's rows are
/// requested, and the control callback runs before each demand read.
fn project(run: &mut Run<'_>, w: &GgufTensor, id: usize, x: &[f32]) -> Result<Vec<f32>> {
    let (cols, rows) = match (w.dims(), w.kind().0) {
        ([1024, 2688, 512], 12) => (LATENT, HIDDEN), // Q4_K up
        ([2688, 1024, 512], 6 | 8) => (HIDDEN, LATENT), // Q5_0 or Q8_0 down
        _ => anyhow::bail!("unexpected Super expert matrix shape or format"),
    };
    ensure!(
        id < EXPERTS && x.len() == cols && w.checkpoint_id() == run.source.checkpoint_id(),
        "invalid Super expert index, input width or checkpoint"
    );
    finite(x)?;
    let (block, bytes) = ggml_block_geometry(w.kind().0).context("unknown Super expert format")?;
    ensure!(cols.is_multiple_of(block), "unaligned Super expert row");
    // Dimensions and formats above bound all products, including on 32-bit hosts.
    let row_bytes = cols / block * bytes;
    let stride = rows * row_bytes;
    ensure!(
        w.nbytes() == stride as u64 * EXPERTS as u64,
        "invalid Super expert storage"
    );
    let tile = run
        .limits
        .tile_rows
        .min(run.limits.encoded_bytes.min(LIMITS.encoded_bytes) / row_bytes)
        .min(run.limits.decoded_bytes / (cols * size_of::<f32>()));
    ensure!(tile > 0, "Super expert row exceeds read limits");
    let start = id * stride;
    let mut y = vec![0.; rows];
    for first in (0..rows).step_by(tile) {
        let end = (first + tile).min(rows);
        let range = w
            .locator()
            .range((start + first * row_bytes) as u64..(start + end * row_bytes) as u64)?;
        (run.control)()?;
        let packed = run.source.load_range(&range, WeightAccess::Demand)?;
        Cpu.matvec(
            &mut y[first..end],
            x,
            &Weight {
                bytes: packed.bytes(),
                kind: w.kind(),
                cols,
                rows: end - first,
            },
        )?;
        finite(&y[first..end])?;
    }
    Ok(y)
}

pub(super) fn forward(
    run: &mut Run<'_>,
    moe: &Moe,
    normalized: &[f32],
) -> Result<(Vec<f32>, Vec<usize>)> {
    ensure!(normalized.len() == WIDTH, "invalid Super MoE input width");
    finite(normalized)?;
    let logits = run.linear(&moe.router, normalized)?;
    let mut selected = routes(logits, &run.vector(&moe.bias)?)?;
    let ids = selected.iter().map(|&(id, _)| id).collect();
    // Report score order, but accumulate in expert index order as in the
    // NVIDIA reference. Only the routed branch uses latent projections.
    selected.sort_unstable_by_key(|&(id, _)| id);
    let latent = run.linear(&moe.latent_down, normalized)?;
    let mut mixture = vec![0.; LATENT];
    for (id, scale) in selected {
        let mut hidden = project(run, &moe.up, id, &latent)?;
        relu2(&mut hidden)?;
        let contribution = project(run, &moe.down, id, &hidden)?;
        for (sum, v) in mixture.iter_mut().zip(contribution) {
            *sum += v * scale;
        }
    }
    finite(&mixture)?;
    let mut output = run.linear(&moe.latent_up, &mixture)?;
    let mut shared = run.linear(&moe.shared_up, normalized)?;
    relu2(&mut shared)?;
    let shared = run.linear(&moe.shared_down, &shared)?;
    ensure!(
        output.len() == WIDTH && shared.len() == WIDTH,
        "invalid Super MoE output width"
    );
    for (v, s) in output.iter_mut().zip(shared) {
        *v += s;
    }
    finite(&output)?;
    Ok((output, ids))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35::config::tests::Fixture;
    use beholdd_format::{CheckpointId, Gguf, WeightRange};
    use beholdd_memory::{ResidentSource, ResidentWeight, WeightSource};
    use std::sync::Mutex;

    #[test]
    fn correction_changes_membership_but_never_contributes_to_mass() -> Result<()> {
        let mut scores = vec![0.; EXPERTS];
        let mut bias = vec![0.; EXPERTS];
        scores[511] = -3_f32.ln(); // sigmoid = 1/4
        bias[511] = 1.;
        scores[510] = 3_f32.ln(); // sigmoid = 3/4
        let route = routes(scores, &bias)?;
        assert_eq!(route[0].0, 511);
        assert_eq!(route[1].0, 510);
        for (i, &(id, weight)) in route[2..].iter().enumerate() {
            assert_eq!(id, i);
            assert!((weight - 2.5 / 11.).abs() < 1e-6);
        }
        assert!((route[0].1 - 1.25 / 11.).abs() < 1e-6);
        assert!((route[1].1 - 3.75 / 11.).abs() < 1e-6);
        assert!((route.iter().map(|p| p.1).sum::<f32>() - 5.).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn underflow_and_bad_routes_and_activations() -> Result<()> {
        let bias = [0.; EXPERTS];
        let none = routes(vec![-1000.; EXPERTS], &bias)?;
        assert_eq!(none, std::array::from_fn(|i| (i, 0.)));
        assert!(routes(vec![f32::INFINITY; EXPERTS], &bias).is_err());
        assert!(routes(vec![0.; EXPERTS], &[f32::NAN; EXPERTS]).is_err());
        assert!(routes(vec![0.; EXPERTS - 1], &bias).is_err());
        assert!(routes(vec![0.; EXPERTS], &bias[..511]).is_err());
        let mut x = [-2., 0., 3.];
        relu2(&mut x)?;
        assert_eq!(x, [0., 0., 9.]);
        assert!(relu2(&mut [f32::NEG_INFINITY]).is_err());
        assert!(relu2(&mut [f32::MAX]).is_err());
        Ok(())
    }

    struct Reads<'a> {
        file: &'a Gguf,
        ranges: Mutex<Vec<WeightRange>>,
    }
    impl WeightSource for Reads<'_> {
        fn checkpoint_id(&self) -> CheckpointId {
            self.file.checkpoint_id()
        }
        fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
            assert_eq!(access, WeightAccess::Demand);
            assert!(range.nbytes() <= LIMITS.encoded_bytes as u64);
            self.ranges.lock().unwrap().push(*range);
            ResidentWeight::load_range(self.file, range)
        }
    }

    #[test]
    fn packed_tiles_stay_within_the_last_expert_and_stop_on_cancel() -> Result<()> {
        let mut f = Fixture::hybrid();
        f.tensor("up", 12, &[1024, 2688, 512]);
        f.tensor("down5", 6, &[2688, 1024, 512]);
        f.tensor("down8", 8, &[2688, 1024, 512]);
        let (_tmp, file) = f.open();
        let source = Reads {
            file: &file,
            ranges: Mutex::default(),
        };
        for name in ["up", "down5", "down8"] {
            let w = file.get(name).unwrap();
            let x = vec![1.; w.dims()[0] as usize];
            let mut run = Run {
                source: &source,
                limits: LIMITS,
                control: &mut || Ok(()),
            };
            assert!(project(&mut run, w, EXPERTS, &x).is_err());
            assert!(project(&mut run, w, 511, &x[1..]).is_err());
            assert!(source.ranges.lock().unwrap().is_empty());
            let output = project(&mut run, w, 511, &x)?;
            assert!(output.iter().all(|&v| v == 0.));
            let ranges = std::mem::take(&mut *source.ranges.lock().unwrap());
            assert!(ranges.len() > 1);
            let mut start = w.locator().end() - w.nbytes() / EXPERTS as u64;
            for range in ranges {
                assert_eq!(range.start(), start);
                start = range.end();
            }
            assert_eq!(start, w.locator().end());

            let mut calls = 0;
            let mut run = Run {
                source: &source,
                limits: LIMITS,
                control: &mut || {
                    calls += 1;
                    ensure!(calls == 1, "cancelled");
                    Ok(())
                },
            };
            assert_eq!(
                project(&mut run, w, 0, &x).unwrap_err().to_string(),
                "cancelled"
            );
            assert_eq!(source.ranges.lock().unwrap().drain(..).count(), 1);
        }
        Ok(())
    }

    #[test]
    #[ignore = "full-width synthetic Super MoE layer, sparse GGUF with 22 routed experts"]
    fn both_down_formats_combine_latent_and_shared_projections() -> Result<()> {
        use std::fs::OpenOptions;
        use std::io::{Seek, SeekFrom, Write};

        for kind in [6, 8] {
            let mut f = Fixture::hybrid();
            f.tensor("router", 0, &[4096, 512]);
            f.tensor("bias", 0, &[512]);
            f.tensor("latent_down", 12, &[4096, 1024]);
            f.tensor("latent_up", 12, &[1024, 4096]);
            f.tensor("up", 12, &[1024, 2688, 512]);
            f.tensor("down", kind, &[2688, 1024, 512]);
            f.tensor("shared_up", 12, &[4096, 5376]);
            f.tensor("shared_down", 12, &[5376, 4096]);
            let (_tmp, index) = f.open();
            let path = index.shards()[0].clone();
            {
                let mut file = OpenOptions::new().write(true).open(&path)?;
                let mut write = |name: &str, offset: u64, data: &[u8]| -> Result<()> {
                    file.seek(SeekFrom::Start(index.get(name).unwrap().offset() + offset))?;
                    file.write_all(data)?;
                    Ok(())
                };
                let last = |name: &str| index.get(name).unwrap().nbytes() / 512 * 511;
                write("router", 511 * 4096 * 4, &3_f32.ln().to_le_bytes())?;
                write("bias", 510 * 4, &1_f32.to_le_bytes())?;
                // Unit Q4_K super-block and sub-block scale, zero minimum.
                for (name, offset, value) in [
                    ("latent_down", 0, 2),
                    ("up", last("up"), 3),
                    ("latent_up", 0, 5),
                    ("shared_up", 0, 6),
                    ("shared_down", 0, 7),
                ] {
                    let mut data = [0_u8; 17];
                    data[1] = 0x3c;
                    data[4] = 1;
                    data[16] = value;
                    write(name, offset, &data)?;
                }
                let down: &[u8] = if kind == 6 {
                    &[0, 0x3c, 255, 255, 255, 255, 4] // Q5_0 signed zero has high bit set
                } else {
                    &[0, 0x3c, 4] // Q8_0
                };
                write("down", last("down"), down)?;
            }
            drop(index);
            let file = Gguf::open_single(&path)?;
            let get = |name: &str| file.get(name).unwrap().clone();
            let moe = Moe {
                router: get("router"),
                bias: get("bias"),
                latent_down: get("latent_down"),
                latent_up: get("latent_up"),
                up: get("up"),
                down: get("down"),
                shared_up: get("shared_up"),
                shared_down: get("shared_down"),
            };
            let source = ResidentSource::new(&file);
            let mut run = Run {
                source: &source,
                limits: LIMITS,
                control: &mut || Ok(()),
            };
            let mut x = vec![0.; WIDTH];
            x[0] = 1.;
            let (y, ids) = forward(&mut run, &moe, &x)?;
            assert_eq!(ids, [510, 511].into_iter().chain(0..20).collect::<Vec<_>>());
            // Expert 511 gets weight 5 * 0.75 / (0.75 + 21 * 0.5) = 1/3.
            // 5 * 4 * (3 * 2)^2 / 3 + 7 * 6^2 = 492.
            assert!((y[0] - 492.).abs() < 1e-3, "kind {kind}: {}", y[0]);
            assert!(y[1..].iter().all(|&v| v == 0.));
        }
        Ok(())
    }
}
