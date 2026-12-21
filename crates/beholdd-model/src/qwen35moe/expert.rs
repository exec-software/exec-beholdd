//! Qwen3.6 router, selected expert reads and shared SwiGLU branch.
use anyhow::{ensure, Result};
use beholdd_backend::{cpu::Cpu, Device, Weight};
use beholdd_format::GgufTensor;
use beholdd_memory::WeightAccess;

use super::{finite, Experts, Run, TOP, WIDTH};

const EXPERTS: usize = 256;

fn routes(mut logits: Vec<f32>) -> Result<([usize; TOP], [f32; TOP])> {
    ensure!(logits.len() == EXPERTS, "invalid Qwen3.6 router width");
    finite(&logits)?;
    Cpu.softmax(&mut logits)?;
    let mut ids: [usize; EXPERTS] = std::array::from_fn(|i| i);
    ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let selected: [usize; TOP] = std::array::from_fn(|i| ids[i]);
    let sum = selected.iter().map(|&i| logits[i]).sum::<f32>();
    ensure!(sum.is_finite() && sum > 0., "invalid Qwen3.6 route mass");
    Ok((selected, selected.map(|id| logits[id] / sum)))
}

fn interval(expert: usize, bytes: u64) -> Result<std::ops::Range<u64>> {
    ensure!(
        expert < EXPERTS && bytes == EXPERTS as u64 * 2048 * 512 / 32 * 34,
        "invalid Qwen3.6 expert storage"
    );
    let stride = bytes / EXPERTS as u64;
    Ok(expert as u64 * stride..(expert + 1) as u64 * stride)
}

impl Run<'_> {
    fn expert_linear(
        &mut self,
        tensor: &GgufTensor,
        index: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let cols = tensor.dims()[0] as usize;
        let rows = tensor.dims()[1] as usize;
        let span = tensor.locator().range(interval(index, tensor.nbytes())?)?;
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
        let (ids, probabilities) = routes(self.linear(&ffn.router, x)?)?;
        let [gate, up, down] = &ffn.routed;
        let mut out = vec![0.; WIDTH];
        for (index, scale) in ids.into_iter().zip(probabilities) {
            let mut activation = self.expert_linear(gate, index, x)?;
            Cpu.swiglu(&mut activation, &self.expert_linear(up, index, x)?, 0.)?;
            let projected = self.expert_linear(down, index, &activation)?;
            for (y, v) in out.iter_mut().zip(projected) {
                *y += scale * v;
            }
        }
        let [gate, up, down] = &ffn.shared;
        let mut activation = self.linear(gate, x)?;
        Cpu.swiglu(&mut activation, &self.linear(up, x)?, 0.)?;
        let shared = self.linear(down, &activation)?;
        let gate = self.vector(&ffn.shared_gate)?;
        let score = gate
            .iter()
            .zip(x)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        ensure!(score.is_finite(), "nonfinite Qwen3.6 shared gate");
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
    fn stable_selection_and_conditional_normalization() -> Result<()> {
        let mut scores = vec![0.; EXPERTS];
        scores[99] = 2_f32.ln();
        let (ids, probs) = routes(scores)?;
        assert_eq!(ids, [99, 0, 1, 2, 3, 4, 5, 6]);
        assert!((probs[0] - 2. / 9.).abs() < 1e-6);
        assert!((probs.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert!(routes(vec![f32::INFINITY; EXPERTS]).is_err());
        assert!(routes(vec![0.; EXPERTS - 1]).is_err());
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
    fn each_read_covers_only_one_expert() -> Result<()> {
        let bytes = 285_212_672;
        let mut end = 0;
        for i in 0..EXPERTS {
            let range = interval(i, bytes)?;
            assert_eq!(range.start, end);
            assert_eq!(range.end - range.start, 1_114_112);
            end = range.end;
        }
        assert_eq!(end, bytes);
        assert!(interval(256, bytes).is_err());
        assert!(interval(0, bytes - 1).is_err());
        Ok(())
    }
}
