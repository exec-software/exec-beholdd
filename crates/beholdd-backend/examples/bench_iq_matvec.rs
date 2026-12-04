//! Compare the packed CPU matvec with expand-then-dot on actual Laguna experts.

use std::hint::black_box;
use std::time::{Duration, Instant};

use beholdd_backend::{cpu::Cpu, Device, Weight};
use beholdd_format::Gguf;

fn median(mut measurements: [Duration; 7]) -> f64 {
    measurements.sort_unstable();
    measurements[3].as_secs_f64() * 1_000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: bench_iq_matvec <first-laguna-shard.gguf>")?;
    let gguf = Gguf::open(path)?;
    let cpu = Cpu::new();
    for kind in [21, 23] {
        let name = gguf
            .names()
            .find(|name| {
                let tensor = gguf.get(name).expect("indexed tensor");
                name.contains("_exps.weight") && tensor.dims().len() == 3 && tensor.kind().0 == kind
            })
            .ok_or("the checkpoint lacks one of the benchmark expert formats")?;
        let tensor = gguf.get(name).expect("indexed tensor");
        let [cols, rows, experts] = <[u64; 3]>::try_from(tensor.dims())?;
        let bytes_per_expert = tensor
            .nbytes()
            .checked_div(experts)
            .ok_or("empty expert stack")?;
        let elements = rows.checked_mul(cols).ok_or("matrix is too large")?;
        if elements > 8 * 1024 * 1024 || bytes_per_expert > 16 * 1024 * 1024 {
            return Err("matrix exceeds benchmark allocation limit".into());
        }
        let (rows, cols) = (usize::try_from(rows)?, usize::try_from(cols)?);
        let mut bytes = vec![0_u8; usize::try_from(bytes_per_expert)?];
        gguf.read_tensor_slice_into(tensor, 0..bytes_per_expert, &mut bytes)?;
        let weight = Weight {
            bytes: &bytes,
            kind: tensor.kind(),
            rows,
            cols,
        };
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.03125).sin()).collect();

        let mut expected = vec![0.0; rows];
        let mut actual = vec![0.0; rows];
        let mut old = [Duration::ZERO; 7];
        let mut new = [Duration::ZERO; 7];
        for (old_time, new_time) in old.iter_mut().zip(&mut new) {
            let start = Instant::now();
            let mut dense = vec![0.0; rows * cols];
            cpu.dequantize(&mut dense, &weight)?;
            for (output, row) in expected.iter_mut().zip(dense.chunks_exact(cols)) {
                *output = row.iter().zip(&x).fold(0.0, |sum, (w, x)| sum + w * x);
            }
            *old_time = start.elapsed();
            black_box(&expected);

            let start = Instant::now();
            cpu.matvec_with_threads(&mut actual, &x, &weight, 1)?;
            *new_time = start.elapsed();
            if !actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err("packed output differs from the dense CPU reference".into());
            }
        }
        let old_ms = median(old);
        let new_ms = median(new);
        println!("{} {name} [{rows} x {cols}]: old {old_ms:.3} ms, packed {new_ms:.3} ms ({:.2}x); {} bytes dense scratch eliminated; bit-exact",
            tensor.kind().name(), old_ms / new_ms, elements * 4);
    }
    Ok(())
}
