//! Checked tensor-row I/O for the DeepSeek V4 reference blocks.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{Device, Weight};
use beholdd_core::ggml_block_geometry;
use beholdd_format::{gguf::GgufTensor, Gguf};

fn read_rows(
    gguf: &Gguf,
    tensor: &GgufTensor,
    first: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    ensure!(
        tensor.dims().first() == Some(&(cols as u64)),
        "DeepSeek V4 row width mismatch"
    );
    let kind = tensor.kind();
    let (block_values, block_bytes) =
        ggml_block_geometry(kind.0).context("unknown DeepSeek V4 weight layout")?;
    ensure!(
        cols.is_multiple_of(block_values),
        "partial DeepSeek V4 packed row"
    );
    let stride = (cols / block_values)
        .checked_mul(block_bytes)
        .context("packed row size overflow")?;
    let size = rows
        .checked_mul(stride)
        .context("packed row span size overflow")?;
    let offset = first
        .checked_mul(stride)
        .context("packed row offset overflow")?;
    let end = offset
        .checked_add(size)
        .context("packed row span end overflow")?;
    ensure!(
        end as u64 <= tensor.nbytes(),
        "DeepSeek V4 row span exceeds tensor"
    );
    let mut bytes = vec![0; size];
    gguf.read_tensor_slice_into(tensor, offset as u64..end as u64, &mut bytes)?;
    Ok(bytes)
}

pub(super) fn multiply(
    gguf: &Gguf,
    device: &dyn Device,
    name: &str,
    first_row: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let tensor = gguf.get(name).with_context(|| format!("missing {name}"))?;
    let kind = tensor.kind();
    ensure!(
        device.supports(kind),
        "{} does not support {} for {name}",
        device.name(),
        kind.name()
    );
    let bytes = read_rows(gguf, tensor, first_row, y.len(), x.len())
        .with_context(|| format!("reading {name}"))?;
    device.matvec(
        y,
        x,
        &Weight {
            bytes: &bytes,
            kind,
            rows: y.len(),
            cols: x.len(),
        },
    )?;
    ensure!(
        y.iter().all(|value| value.is_finite()),
        "{name} produced non-finite values"
    );
    Ok(())
}

pub(super) fn embedding(
    gguf: &Gguf,
    device: &dyn Device,
    token: usize,
    out: &mut [f32],
) -> Result<()> {
    let tensor = gguf
        .get("token_embd.weight")
        .context("missing embedding matrix")?;
    let bytes = read_rows(gguf, tensor, token, 1, out.len())?;
    device.dequantize(
        out,
        &Weight {
            bytes: &bytes,
            kind: tensor.kind(),
            rows: 1,
            cols: out.len(),
        },
    )?;
    ensure!(
        out.iter().all(|value| value.is_finite()),
        "non-finite token embedding"
    );
    Ok(())
}

pub(super) fn float_vector(gguf: &Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
    let tensor = gguf.get(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        tensor.dims() == &[len as u64] && tensor.kind().0 == 0,
        "{name} must be an f32 vector of length {len}"
    );
    let mut bytes = vec![0; len * 4];
    gguf.read_into(tensor, &mut bytes)?;
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "non-finite values in {name}"
    );
    Ok(values)
}

/// Project eight disjoint head groups, then the merged output rank.
pub(super) fn attention_output(
    gguf: &Gguf,
    device: &dyn Device,
    layer: usize,
    heads: &[f32],
) -> Result<Vec<f32>> {
    const GROUPS: usize = 8;
    const INPUT: usize = (super::HEADS * super::HEAD_WIDTH) as usize;
    const RANK: usize = super::OUTPUT_WIDTH as usize;
    const OUTPUT: usize = super::WIDTH as usize;
    ensure!(
        heads.len() == INPUT,
        "DeepSeek V4 attention output has the wrong head shape"
    );
    let mut grouped = [0.0; RANK];
    let name = format!("blk.{layer}.attn_output_a.weight");
    for (group, (input, output)) in heads
        .chunks_exact(INPUT / GROUPS)
        .zip(grouped.chunks_exact_mut(RANK / GROUPS))
        .enumerate()
    {
        multiply(gguf, device, &name, group * (RANK / GROUPS), input, output)?;
    }
    let mut output = vec![0.0; OUTPUT];
    multiply(
        gguf,
        device,
        &format!("blk.{layer}.attn_output_b.weight"),
        0,
        &grouped,
        &mut output,
    )?;
    Ok(output)
}
