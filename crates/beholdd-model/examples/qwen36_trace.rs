//! Native Qwen3.6-35B-A3B CPU trace for tools/qwen36_ref.py.
//! Usage: qwen36_trace TEXT.gguf NEW_CAPTURE [--projector mmproj.gguf | --decode] [--ranges RANGES]
//! Decode checks cached continuation from "Hello" and suppression of the second sampled token.
//! Optional ranges list copied payload intervals as decimal offset and byte length.
//! It makes every attempt to read outside a sparse validation fixture fail closed.

use std::{
    fs::OpenOptions,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use beholdd_format::{CheckpointId, Gguf, WeightRange};
use beholdd_memory::{
    check_checkpoint_storage, ResidentSource, ResidentWeight, StorageOverride, WeightAccess,
    WeightSource,
};
use beholdd_model::{
    qwen35moe::{Qwen36Model, Qwen36Projector},
    GenerationFinishReason, Qwen2Tokenizer,
};

struct Checked<'a> {
    direct: ResidentSource<'a>,
    coverage: Option<Vec<std::ops::Range<u64>>>,
}
impl WeightSource for Checked<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.direct.checkpoint_id()
    }
    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        if let Some(allowed) = &self.coverage {
            let start = range.start();
            let i = allowed.partition_point(|r| r.end <= start);
            ensure!(
                range.shard() == 0
                    && allowed
                        .get(i)
                        .is_some_and(|r| r.start <= start && range.end() <= r.end),
                "unbacked fixture read {start}..{}",
                range.end()
            );
        }
        self.direct.load_range(range, access)
    }
}

fn intervals(path: &Path) -> Result<Vec<std::ops::Range<u64>>> {
    let file = beholdd_format::gguf::open_regular_file(path)?;
    ensure!(file.metadata()?.len() <= 8 << 20, "range list too large");
    let mut spans = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line?;
        let (offset, len) = line.split_once(' ').context("expected offset and length")?;
        let start = offset.parse::<u64>()?;
        let end = start
            .checked_add(len.parse::<u64>()?)
            .context("invalid range")?;
        ensure!(start < end, "empty range");
        spans.push(start..end);
    }
    spans.sort_by_key(|r| r.start);
    let mut merged: Vec<std::ops::Range<u64>> = Vec::new();
    for range in spans {
        if let Some(last) = merged.last_mut().filter(|r| r.end >= range.start) {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    Ok(merged)
}

fn open(path: &Path) -> Result<Gguf> {
    check_checkpoint_storage([path], StorageOverride::RefuseUnsafe)?;
    Gguf::open_single(path)
}

fn greedy(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|(i, x), (j, y)| x.total_cmp(y).then(j.cmp(i)))
        .expect("score rows have the full vocabulary")
        .0 as u32
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let language = args.next().context("expected language path")?;
    let output = args.next().context("expected new output path")?;
    beholdd_model::artifact::refuse_existing_output(&output)?;
    let mut projector = None;
    let mut coverage = None;
    let mut decode = false;
    while let Some(flag) = args.next() {
        if flag.to_str() == Some("--decode") {
            ensure!(!decode, "duplicate --decode");
            decode = true;
            continue;
        }
        let path = args.next().context("expected option value")?;
        match flag.to_str() {
            Some("--projector") if projector.is_none() => projector = Some(path),
            Some("--ranges") if coverage.is_none() => coverage = Some(intervals(&path)?),
            _ => bail!("unknown or duplicate option"),
        }
    }
    ensure!(!decode || projector.is_none(), "--decode is text only");
    let checkpoint = open(&language)?;
    let model = Qwen36Model::load(&checkpoint)?;
    let tokenizer = Qwen2Tokenizer::from_gguf(&checkpoint)?;
    let mut prompt = tokenizer.encode("Hello!", false)?;
    ensure!(prompt == [9419, 0], "unexpected Qwen3.6 tokenization");
    if decode {
        prompt = tokenizer.encode("Hello,", false)?;
        ensure!(prompt == [9419, 11], "unexpected Qwen3.6 decode seed");
    }
    let features = if let Some(path) = projector {
        let visual = open(&path)?;
        let encoder = Qwen36Projector::bind(&visual, &model)?;
        let plan = encoder.memory_plan(64, 64)?;
        ensure!(
            plan.image_tokens() == 4 && plan.working_set_bytes() < 128 << 20,
            "unexpected image plan"
        );
        let rgb: Vec<u8> = (0..64 * 64 * 3)
            .map(|i| ((i * 37 + i / 11 + 13) % 256) as u8)
            .collect();
        let image = encoder.encode_rgb8(
            &beholdd_backend::cpu::Cpu,
            &ResidentSource::new(&visual),
            64,
            64,
            &rgb,
            &mut || Ok(()),
        )?;
        prompt = vec![248053, 248056, 248056, 248056, 248056, 248054, 9419];
        Some(image)
    } else {
        None
    };
    let source = Checked {
        direct: ResidentSource::new(&checkpoint),
        coverage,
    };
    let trace = model.trace(&source, &prompt, features.as_ref())?;
    if decode {
        let mut rows = trace.logits.chunks_exact(248320).map(greedy);
        let first = rows.next().context("missing seed result")?;
        let second = rows.next().context("missing continuation result")?;
        ensure!(
            first == prompt[1] && first != second,
            "unexpected continuation"
        );
        let mut emitted = Vec::new();
        let result = model.generate_greedy_controlled(
            &source,
            &prompt[..1],
            None,
            2,
            &[second],
            || Ok(()),
            |token| {
                emitted.push(token);
                Ok(())
            },
        )?;
        ensure!(
            emitted == [first]
                && result.generated == emitted
                && result.stop_token == Some(second)
                && result.finish_reason == GenerationFinishReason::StopToken,
            "generation callback or stop semantics differ from the prefix trace"
        );
        println!("PASS: incremental continuation emitted {first} and stopped on {second}");
    }
    let mut file = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(output)?,
    );
    file.write_all(b"BHDQ36V1")?;
    file.write_all(&(prompt.len() as u32).to_le_bytes())?;
    for id in prompt.iter().chain(&trace.routes) {
        file.write_all(&id.to_le_bytes())?;
    }
    for value in trace
        .hidden
        .iter()
        .chain(&trace.logits)
        .chain(features.iter().flat_map(|f| f.merged()))
    {
        file.write_all(&value.to_le_bytes())?;
    }
    for row in trace.logits.chunks_exact(248320) {
        let id = greedy(row);
        let bytes = tokenizer.decode_bytes(&[id], true)?;
        ensure!(bytes.len() <= 4096, "oversized decoded token");
        file.write_all(&(bytes.len() as u32).to_le_bytes())?;
        file.write_all(&bytes)?;
        println!("greedy={id}, decoded={bytes:?}");
    }
    file.flush()?;
    println!(
        "PASS: {} positions through all 40 Qwen3.6 layers",
        prompt.len()
    );
    Ok(())
}
