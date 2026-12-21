//! Private, no-clobber little-endian traces. The on-disk schema and scope are
//! documented in docs/research/native-nemotron-h-moe.md.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_memory::{
    available_memory, process_memory, require_safe_checkpoint_storage, ResidentSource,
};
use beholdd_model::nemotron_super::{SuperModel, Trace, VOCAB};
use beholdd_model::{GenerateOutput, GenerationFinishReason};

use super::{Staged, REVISION};

const HEADROOM: u64 = 512 << 20;
const PROCESS_CAP: u64 = 2 << 30;
const LAYERS: usize = 88;
const WIDTH: usize = 4096;
const STOPS: [u32; 2] = [11, 2];

fn check_budget(estimate: u64, rss: u64, available: u64) -> Result<()> {
    let needed = estimate
        .checked_add(HEADROOM)
        .context("Super memory estimate overflow")?;
    ensure!(
        needed <= available,
        "Super requires {needed} bytes including 512 MiB headroom, {available} available"
    );
    ensure!(
        rss.checked_add(needed)
            .is_some_and(|total| total <= PROCESS_CAP),
        "Super would exceed the 2 GiB process cap (current {rss}, additional {needed})"
    );
    Ok(())
}

pub(super) fn admit(estimate: u64) -> Result<()> {
    let memory = process_memory()?;
    ensure!(
        memory.peak_resident_bytes() <= PROCESS_CAP,
        "Super exceeded the 2 GiB process cap"
    );
    check_budget(
        estimate,
        memory.resident_bytes(),
        available_memory()?.effective_available_bytes(),
    )
}

fn parent_of(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(super) fn check_destination(stage: &Path, destination: &Path) -> Result<()> {
    ensure!(
        destination.file_name().is_some(),
        "expected a new capture file path"
    );
    let parent = parent_of(destination);
    require_safe_checkpoint_storage([parent])?;
    let dir = fs::metadata(parent)?;
    let source = fs::metadata(stage)?;
    ensure!(
        dir.is_dir() && (dir.dev(), dir.ino()) != (source.dev(), source.ino()),
        "write captures outside the dedicated staging directory"
    );
    match fs::symlink_metadata(destination) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(_) => anyhow::bail!("capture destination already exists"),
    }
}

// Use a sibling file so publishing a completed capture is a single no-replace
// link operation. An interrupted process may leave a .part file, never a
// partially written file under the requested name.
struct Pending {
    path: PathBuf,
    file: File,
}

impl Pending {
    fn create(destination: &Path) -> Result<Self> {
        let path =
            parent_of(destination).join(format!(".nemotron-super-{}.part", std::process::id()));
        ensure!(path != destination, "reserved temporary output name");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        Ok(Self { path, file })
    }

    fn is_ours(&self) -> Result<bool> {
        let current = fs::symlink_metadata(&self.path)?;
        let open = self.file.metadata()?;
        Ok(current.is_file() && (current.dev(), current.ino()) == (open.dev(), open.ino()))
    }

    fn publish(&self, destination: &Path) -> Result<()> {
        ensure!(self.is_ours()?, "temporary capture was replaced");
        fs::hard_link(&self.path, destination).context("publishing capture without overwriting")?;
        Ok(())
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if self.is_ours().unwrap_or(false) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(super) fn run(
    staged: &Staged<'_>,
    checkpoint: &Gguf,
    model: &SuperModel,
    destination: &Path,
    steps: usize,
    prompt: &[u32],
) -> Result<()> {
    admit(model.generate_buffer_bytes(prompt.len(), steps)?)?;
    check_destination(staged.dir, destination)?;
    let pending = Pending::create(destination)?;
    let mut encoder = Encoder::start(BufWriter::new(&pending.file), prompt, steps)?;
    let verify = || -> Result<()> {
        ensure!(
            process_memory()?.peak_resident_bytes() <= PROCESS_CAP,
            "Super exceeded the 2 GiB process cap"
        );
        staged.check_source(checkpoint)
    };
    let mut last_check = Instant::now();
    let result = model.trace_greedy_controlled(
        &ResidentSource::new(checkpoint),
        prompt,
        steps,
        &STOPS,
        || {
            if last_check.elapsed() >= Duration::from_millis(500) {
                verify()?;
                last_check = Instant::now();
            }
            Ok(())
        },
        |event| encoder.record(event),
    )?;
    verify()?;
    encoder.finish(&result)?;
    pending.file.sync_all()?;
    verify()?;
    pending.publish(destination)?;
    println!(
        "Captured {} positions, generated {:?}, stop {:?} in {}",
        encoder.position,
        result.generated,
        result.stop_token,
        destination.display()
    );
    Ok(())
}

fn word(out: &mut impl Write, value: usize) -> Result<()> {
    out.write_all(&u32::try_from(value)?.to_le_bytes())?;
    Ok(())
}

fn floats(out: &mut impl Write, values: &[f32]) -> Result<()> {
    for x in values {
        ensure!(x.is_finite(), "non-finite value in Super capture");
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

struct Encoder<W> {
    out: W,
    inputs: usize,
    steps: usize,
    position: usize,
    layer: usize,
    routed: usize,
}

impl<W: Write> Encoder<W> {
    fn start(mut out: W, prompt: &[u32], steps: usize) -> Result<Self> {
        out.write_all(b"NHSUv001")?;
        out.write_all(REVISION.as_bytes())?;
        for n in [prompt.len(), steps, LAYERS, WIDTH, VOCAB] {
            word(&mut out, n)?;
        }
        for id in prompt {
            out.write_all(&id.to_le_bytes())?;
        }
        Ok(Self {
            out,
            inputs: prompt.len(),
            steps,
            position: 0,
            layer: 0,
            routed: 0,
        })
    }

    fn record(&mut self, event: Trace<'_>) -> Result<()> {
        ensure!(
            self.position < self.inputs + self.steps - 1,
            "too many Super positions"
        );
        match event {
            Trace::Block {
                position,
                layer,
                hidden,
                experts,
            } => {
                ensure!(
                    position == self.position
                        && layer == self.layer
                        && layer < LAYERS
                        && hidden.len() == WIDTH
                        && matches!(experts.len(), 0 | 22),
                    "invalid Super block observation"
                );
                self.out.write_all(b"BLK1")?;
                for n in [position, layer, experts.len()] {
                    word(&mut self.out, n)?;
                }
                for (i, &expert) in experts.iter().enumerate() {
                    ensure!(
                        expert < 512 && !experts[..i].contains(&expert),
                        "invalid routed expert"
                    );
                    word(&mut self.out, expert)?;
                }
                floats(&mut self.out, hidden)?;
                self.layer += 1;
                self.routed += usize::from(!experts.is_empty());
            }
            Trace::Logits { position, scores } => {
                ensure!(
                    position == self.position
                        && self.layer == LAYERS
                        && self.routed == 40
                        && scores.len() == VOCAB,
                    "incomplete Super position or logits"
                );
                self.out.write_all(b"LOG1")?;
                word(&mut self.out, position)?;
                floats(&mut self.out, scores)?;
                self.layer = 0;
                self.routed = 0;
                self.position += 1;
            }
        }
        Ok(())
    }

    fn finish(&mut self, result: &GenerateOutput) -> Result<()> {
        let generated = result.generated.len();
        ensure!(
            match (result.finish_reason, result.stop_token) {
                (GenerationFinishReason::StopToken, Some(id)) =>
                    STOPS.contains(&id) && generated < self.steps,
                (GenerationFinishReason::MaxNewTokens, None) => generated == self.steps,
                _ => false,
            },
            "invalid Super termination"
        );
        let sampled = generated + usize::from(result.stop_token.is_some());
        ensure!(
            self.layer == 0 && self.position == self.inputs + sampled - 1,
            "incomplete Super trace"
        );
        self.out.write_all(b"DONE")?;
        word(&mut self.out, self.position)?;
        word(&mut self.out, generated)?;
        self.out
            .write_all(&result.stop_token.unwrap_or(u32::MAX).to_le_bytes())?;
        for id in &result.generated {
            ensure!(
                (*id as usize) < VOCAB && !STOPS.contains(id),
                "invalid Super content token"
            );
            self.out.write_all(&id.to_le_bytes())?;
        }
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_accounts_for_headroom_and_existing_residency() {
        let rss = 64 << 20;
        let available = PROCESS_CAP - rss;
        let estimate = available - HEADROOM;
        assert!(check_budget(estimate, rss, available).is_ok());
        assert!(check_budget(estimate, rss + 1, available).is_err());
        assert!(check_budget(estimate, rss, available - 1).is_err());
        assert!(check_budget(u64::MAX, 0, u64::MAX).is_err());
        assert!(check_budget(0, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn complete_position_and_early_stop_have_a_single_footer() -> Result<()> {
        let mut encoder = Encoder::start(Vec::new(), &[100], 4)?;
        let hidden = vec![1.5; WIDTH];
        let ids: Vec<_> = (0..22).collect();
        let mut scores = vec![-2.0; VOCAB];
        scores[11] = 1.0;
        for layer in 0..LAYERS {
            encoder.record(Trace::Block {
                position: 0,
                layer,
                hidden: &hidden,
                experts: if layer < 40 { &ids } else { &[] },
            })?;
        }
        encoder.record(Trace::Logits {
            position: 0,
            scores: &scores,
        })?;
        encoder.finish(&GenerateOutput {
            generated: vec![],
            stop_token: Some(11),
            finish_reason: GenerationFinishReason::StopToken,
        })?;
        let data = &encoder.out;
        assert_eq!(&data[..8], b"NHSUv001");
        assert_eq!(&data[8..48], REVISION.as_bytes());
        let first = 48 + 6 * 4;
        assert_eq!(&data[first..first + 4], b"BLK1");
        let logits = first + LAYERS * (16 + 4 * WIDTH) + 40 * 22 * 4;
        assert_eq!(&data[logits..logits + 4], b"LOG1");
        assert_eq!(&data[logits + 8..logits + 12], &(-2.0f32).to_le_bytes());
        let footer = logits + 8 + VOCAB * 4;
        assert_eq!(&data[footer..footer + 4], b"DONE");
        assert_eq!(&data[footer + 4..footer + 8], &1u32.to_le_bytes());
        assert_eq!(&data[footer + 8..footer + 12], &0u32.to_le_bytes());
        assert_eq!(&data[footer + 12..], &11u32.to_le_bytes());
        Ok(())
    }

    #[test]
    fn malformed_observations_and_truncated_traces_are_rejected() -> Result<()> {
        let mut encoder = Encoder::start(Vec::new(), &[100], 1)?;
        assert!(encoder
            .record(Trace::Logits {
                position: 0,
                scores: &[]
            })
            .is_err());
        assert!(encoder
            .record(Trace::Block {
                position: 0,
                layer: 0,
                hidden: &[0.; WIDTH],
                experts: &[12; 22],
            })
            .is_err());
        assert!(encoder
            .finish(&GenerateOutput {
                generated: vec![1000],
                stop_token: None,
                finish_reason: GenerationFinishReason::MaxNewTokens,
            })
            .is_err());
        assert!(floats(&mut Vec::new(), &[f32::NAN]).is_err());
        Ok(())
    }
}
