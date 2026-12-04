//! Bounded validation of real 4:1 projections and learned selection.
//!
//! Layer inputs and the mixed-attention helper's raw window/query are synthetic.
//! The compressed rows and indexer scores use the actual layer-2 weights.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::indexer::{attend_shared_rows, LearnedIndexer};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_indexer_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let indexer = LearnedIndexer::bind(&checkpoint, 2)?;
    let mut history = indexer.sequence();
    let device = Cpu::new();
    fs::create_dir(&output)?;
    let mut raw = Vec::<[f32; 512]>::new();
    for position in 0..14 {
        let input: Vec<_> = (0..4096).map(|i| value(i, position, 53, 17)).collect();
        if position == 7 {
            ensure!(
                indexer.advance(&mut history, &[f32::NAN], &device).is_err(),
                "invalid input accepted"
            );
            ensure!(
                history.position() == position && history.visible_rows() == 1,
                "failed boundary mutated history"
            );
        }
        let selection = indexer.advance(&mut history, &input, &device)?;
        let visible = (position + 1) / 4;
        ensure!(
            selection.scores.len() == visible && selection.indices().len() == visible,
            "incomplete or missing history"
        );
        raw.push(std::array::from_fn(|i| value(i, position, 13, 19)));
        let raw: Vec<_> = raw.iter().map(|row| row.as_slice()).collect();
        let compressed: Vec<_> = selection.selected_kv().collect();
        let query: [f32; 512] = std::array::from_fn(|i| value(i, position, 61, 11));
        let mut attended = [0.0; 512];
        attend_shared_rows(&query, &raw, &compressed, 0.4, &mut attended)?;
        for (stage, data) in [("scores", selection.scores.as_slice()), ("mix", &attended)] {
            let path = output.join(format!("{position:02}-{stage}.f32"));
            let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
            for value in data {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
        }
        println!(
            "position {position:02}, visible {visible}, selected {:?}",
            selection.indices()
        );
    }
    ensure!(history.position() == 14 && history.visible_rows() == 3);
    Ok(())
}

fn value(channel: usize, position: usize, channel_factor: usize, position_factor: usize) -> f32 {
    (((channel * channel_factor + position * position_factor) % 257) as f32 - 128.0) / 128.0
}
