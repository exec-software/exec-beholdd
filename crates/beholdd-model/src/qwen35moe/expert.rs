//! Qwen3.6 and Coder-Next selected expert reads and shared SwiGLU branch.
use anyhow::{ensure, Result};
use beholdd_backend::{cpu::Cpu, Device, Weight};
use beholdd_format::GgufTensor;
use beholdd_memory::WeightAccess;

use super::{finite, Experts, Run, TOP, WIDTH};

const EXPERTS: usize = 256;

fn routes<const N: usize, const K: usize>(mut logits: Vec<f32>) -> Result<([usize; K], [f32; K])> {
    ensure!(K > 0 && K <= N && logits.len() == N, "invalid router width");
    finite(&logits)?;
    Cpu.softmax(&mut logits)?;
    let mut ids: [usize; N] = std::array::from_fn(|i| i);
    ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let selected: [usize; K] = std::array::from_fn(|i| ids[i]);
    let sum = selected.iter().map(|&i| logits[i]).sum::<f32>();
    ensure!(sum.is_finite() && sum > 0., "invalid expert route mass");
    Ok((selected, selected.map(|id| logits[id] / sum)))
}

pub(super) enum Reduction {
    RouterRank,
    ExpertId,
}

impl Reduction {
    fn ordered<const K: usize>(self, ids: [usize; K], weights: [f32; K]) -> [(usize, f32); K] {
        let mut pairs = std::array::from_fn(|i| (ids[i], weights[i]));
        if matches!(self, Self::ExpertId) {
            pairs.sort_unstable_by_key(|&(id, _)| id);
        }
        pairs
    }
}

fn interval<const N: usize>(expert: usize, bytes: u64, kind: u32) -> Result<std::ops::Range<u64>> {
    // A single 2048 x 512 expert, in either direction. The validated
    // matrix is contiguous in the outer expert dimension.
    let stride: u64 = match kind {
        8 => 2048 * 512 / 32 * 34,
        14 => 2048 * 512 / 256 * 210,
        _ => anyhow::bail!("unsupported expert storage type"),
    };
    ensure!(
        expert < N && bytes == N as u64 * stride,
        "invalid expert storage"
    );
    Ok(expert as u64 * stride..(expert + 1) as u64 * stride)
}

impl Run<'_> {
    fn expert_linear<const N: usize>(
        &mut self,
        tensor: &GgufTensor,
        index: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let cols = tensor.dims()[0] as usize;
        let rows = tensor.dims()[1] as usize;
        let span =
            tensor
                .locator()
                .range(interval::<N>(index, tensor.nbytes(), tensor.kind().0)?)?;
        (self.control)()?;
        let encoded = self.source.load_range(&span, WeightAccess::Demand)?;
        let mut out = vec![0.; rows];
        Cpu.matvec(
            &mut out,
            input,
            &Weight {
                kind: tensor.kind(),
                bytes: encoded.bytes(),
                rows,
                cols,
            },
        )?;
        finite(&out)?;
        Ok(out)
    }

    pub(super) fn moe(&mut self, ffn: &Experts, x: &[f32]) -> Result<(Vec<f32>, [usize; TOP])> {
        self.moe_sized::<EXPERTS, TOP>(ffn, x, Reduction::RouterRank)
    }

    pub(super) fn moe_sized<const N: usize, const K: usize>(
        &mut self,
        ffn: &Experts,
        x: &[f32],
        reduction: Reduction,
    ) -> Result<(Vec<f32>, [usize; K])> {
        let (ids, probabilities) = routes::<N, K>(self.linear(&ffn.router, x)?)?;
        let [gate, up, down] = &ffn.routed;
        let mut out = vec![0.; WIDTH];
        for (index, scale) in reduction.ordered(ids, probabilities) {
            let mut activation = self.expert_linear::<N>(gate, index, x)?;
            Cpu.swiglu(&mut activation, &self.expert_linear::<N>(up, index, x)?, 0.)?;
            let projected = self.expert_linear::<N>(down, index, &activation)?;
            for (y, v) in out.iter_mut().zip(projected) {
                *y += scale * v;
            }
        }
        let [gate, up, down] = &ffn.shared;
        let mut activation = self.linear(gate, x)?;
        Cpu.swiglu(&mut activation, &self.linear(up, x)?, 0.)?;
        let shared = self.linear(down, &activation)?;
        let gate = match ffn.shared_gate.kind().0 {
            0 => self.vector(&ffn.shared_gate)?,
            30 => {
                (self.control)()?;
                let tile = self.source.load_range(
                    &ffn.shared_gate.locator().whole_range(),
                    WeightAccess::Cyclic,
                )?;
                let mut values = vec![0.; WIDTH];
                Cpu.dequantize(
                    &mut values,
                    &Weight {
                        bytes: tile.bytes(),
                        kind: ffn.shared_gate.kind(),
                        rows: 1,
                        cols: WIDTH,
                    },
                )?;
                finite(&values)?;
                values
            }
            _ => anyhow::bail!("unsupported shared gate type"),
        };
        let score = gate
            .iter()
            .zip(x)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        ensure!(score.is_finite(), "nonfinite shared gate");
        let scale = (1. / (1. + (-score).exp())) as f32;
        for (y, v) in out.iter_mut().zip(shared) {
            *y += scale * v;
        }
        finite(&out)?;
        Ok((out, ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expert_reduction_preserves_weight_pairs_and_route_rank() {
        let ids = [511, 30, 40];
        let weights = [0.5, 0.3, 0.2];
        assert_eq!(
            Reduction::ExpertId.ordered(ids, weights),
            [(30, 0.3), (40, 0.2), (511, 0.5)]
        );
        assert_eq!(
            Reduction::RouterRank.ordered(ids, weights),
            [(511, 0.5), (30, 0.3), (40, 0.2)]
        );
    }

    #[test]
    fn stable_selection_and_conditional_normalization() -> Result<()> {
        let mut scores = vec![0.; EXPERTS];
        scores[99] = 2_f32.ln();
        let (ids, probs) = routes::<EXPERTS, TOP>(scores)?;
        assert_eq!(ids, [99, 0, 1, 2, 3, 4, 5, 6]);
        assert!((probs[0] - 2. / 9.).abs() < 1e-6);
        assert!((probs.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert!(routes::<EXPERTS, TOP>(vec![f32::INFINITY; EXPERTS]).is_err());
        assert!(routes::<EXPERTS, TOP>(vec![0.; EXPERTS - 1]).is_err());
        Ok(())
    }
    #[test]
    fn routed_and_shared_swiglu_are_both_applied_to_the_same_input() -> Result<()> {
        use crate::qwen35::config::tests::Fixture;
        use beholdd_format::Gguf;
        use beholdd_memory::ResidentSource;
        use std::{
            fs::OpenOptions,
            io::{Seek, SeekFrom, Write},
        };

        // The normal GGUF reader indexes full-size expert slabs. Sparse zeros
        // stand for zero weights. Only the populated first coordinates contribute.
        let mut fixture = Fixture::hybrid();
        fixture.tensor("router", 0, &[2048, 256]);
        fixture.tensor("gate", 0, &[2048]);
        for (name, cols, rows) in [("g", 2048, 512), ("u", 2048, 512), ("d", 512, 2048)] {
            fixture.tensor(name, 8, &[cols, rows, 256]);
            fixture.tensor(&format!("s{name}"), 8, &[cols, rows]);
        }
        let (_temporary, index) = fixture.open();
        let path = index.shards()[0].clone();
        {
            let mut file = OpenOptions::new().write(true).open(&path)?;
            let mut write = |name: &str, offset, data: &[u8]| -> Result<()> {
                let tensor = index.get(name).unwrap();
                file.seek(SeekFrom::Start(
                    tensor.locator().whole_range().start() + offset,
                ))?;
                file.write_all(data)?;
                Ok(())
            };
            write("router", 255 * 2048 * 4, &2_f32.ln().to_le_bytes())?;
            write("gate", 0, &3_f32.ln().to_le_bytes())?;
            for (name, quant) in [("g", 1), ("u", 2), ("d", 3)] {
                let bytes = [0, 0x3c, quant]; // scale 1, then one signed quant
                write(name, 255 * 1_114_112, &bytes)?;
                write(&format!("s{name}"), 0, &bytes)?;
            }
        }
        drop(index);
        let file = Gguf::open_single(&path)?;
        let get = |name: &str| file.get(name).unwrap().clone();
        let ffn = Experts {
            router: get("router"),
            shared_gate: get("gate"),
            routed: ["g", "u", "d"].map(get),
            shared: ["sg", "su", "sd"].map(get),
        };
        let source = ResidentSource::new(&file);
        let mut x = vec![0.; WIDTH];
        x[0] = 1.;
        let mut run = Run {
            source: &source,
            control: &mut || Ok(()),
        };
        let (out, ids) = run.moe(&ffn, &x)?;
        assert_eq!(ids, [255, 0, 1, 2, 3, 4, 5, 6]);
        let expected = 6. / (1. + (-1_f32).exp()) * (2. / 9. + 0.75);
        assert!((out[0] - expected).abs() < 1e-5, "{} vs {expected}", out[0]);
        assert!(out[1..].iter().all(|&v| v == 0.));
        Ok(())
    }

    #[test]
    fn next_uses_ten_of_512_experts_and_preserves_both_packings() -> Result<()> {
        let mut v = vec![0.; 512];
        v[511] = 3.;
        let (ids, weights) = routes::<512, 10>(v)?;
        assert_eq!(ids, [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert!((weights.iter().sum::<f32>() - 1.).abs() < 1e-5);
        for (kind, stride) in [(14, 860_160), (8, 1_114_112)] {
            assert_eq!(
                interval::<512>(511, 512 * stride, kind)?,
                511 * stride..512 * stride
            );
            assert!(interval::<512>(512, 512 * stride, kind).is_err());
            assert!(interval::<512>(511, 512 * stride - 1, kind).is_err());
        }
        Ok(())
    }

    #[test]
    fn each_read_covers_only_one_expert() -> Result<()> {
        let bytes = 285_212_672;
        let mut end = 0;
        for i in 0..EXPERTS {
            let range = interval::<EXPERTS>(i, bytes, 8)?;
            assert_eq!(range.start, end);
            assert_eq!(range.end - range.start, 1_114_112);
            end = range.end;
        }
        assert_eq!(end, bytes);
        assert!(interval::<EXPERTS>(256, bytes, 8).is_err());
        assert!(interval::<EXPERTS>(0, bytes - 1, 8).is_err());
        Ok(())
    }
}
