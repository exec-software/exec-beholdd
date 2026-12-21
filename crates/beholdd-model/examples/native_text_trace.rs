//! Offline score captures from explicit token IDs. No tokenizer or chat framing.
//! native_text_trace phi4-mini|qwen3-coder-next MODEL.gguf NEW_CAPTURE STEPS ID [ID ...]
//! Supply the first file of a split. The final sampled row includes any matched stop.

use std::fs::{self, Metadata, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, require_safe_checkpoint_storage, ResidentSource};
use beholdd_model::{
    artifact::refuse_existing_output,
    phi4mini::{self, MiniModel},
    qwen35moe::coder_next::{self, CoderNextModel},
    GenerationFinishReason,
};

const USAGE: &str =
    "usage: native_text_trace phi4-mini|qwen3-coder-next MODEL.gguf NEW_CAPTURE STEPS ID [ID ...]";

#[derive(Clone, Copy)]
enum Profile {
    Mini,
    CoderNext,
}

impl Profile {
    fn vocab(self) -> usize {
        match self {
            Self::Mini => phi4mini::VOCAB,
            Self::CoderNext => coder_next::VOCAB,
        }
    }

    fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::Mini => b"P4MNv001",
            Self::CoderNext => b"Q3CNv001",
        }
    }

    fn stops(self, checkpoint: &Gguf) -> Result<Vec<u32>> {
        let stops: &[(u32, &str)] = match self {
            Self::Mini => &[(200_020, "<|end|>"), (199_999, "<|endoftext|>")],
            Self::CoderNext => &[
                (151_645, "<|im_end|>"),
                (151_643, "<|endoftext|>"),
                (151_662, "<|fim_pad|>"),
                (151_663, "<|repo_name|>"),
                (151_664, "<|file_sep|>"),
            ],
        };
        let tokens = checkpoint
            .metadata()
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .filter(|v| v.len() == self.vocab())
            .context("unexpected vocabulary size")?;
        for &(id, spelling) in stops {
            ensure!(
                tokens.get(id as usize).and_then(|v| v.as_str()) == Some(spelling),
                "unexpected stop marker for ID {id}"
            );
        }
        Ok(stops.iter().map(|&(id, _)| id).collect())
    }

    fn paths(self, first: &Path) -> Result<Vec<PathBuf>> {
        if matches!(self, Self::CoderNext) {
            return CoderNextModel::shard_paths(first);
        }
        // Keep open_checked's pre-parse identity check for Mini without
        // allowing a split suffix to trigger any sibling discovery.
        if let Some((index, count)) = first
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|name| name.strip_suffix(".gguf"))
            .and_then(|stem| stem.rsplit_once("-of-"))
            .and_then(|(left, count)| left.rsplit_once('-').map(|(_, index)| (index, count)))
            .filter(|(index, count)| {
                !index.is_empty()
                    && !count.is_empty()
                    && index
                        .bytes()
                        .chain(count.bytes())
                        .all(|b| b.is_ascii_digit())
            })
        {
            ensure!(
                index.len() == count.len()
                    && index.parse::<usize>()? == 1
                    && count.parse::<usize>()? == 1,
                "expected a single Phi-4 Mini file"
            );
        }
        Ok(vec![first.to_owned()])
    }
}

#[test]
fn mini_preflight_never_expands_a_split() -> Result<()> {
    let file = Path::new("stage/Phi-4-mini-instruct-Q8_0.gguf");
    assert_eq!(Profile::Mini.paths(file)?, [file.to_owned()]);
    for split in [
        "mini-00001-of-00002.gguf",
        "mini-00002-of-00002.gguf",
        "mini-1-of-999999.gguf",
        "Qwen3-Coder-Next-Q6_K-00001-of-00002.gguf",
    ] {
        assert!(Profile::Mini.paths(Path::new(split)).is_err(), "{split}");
    }
    Ok(())
}

// Exclude atime. Recheck the retained handles and pathnames to catch common
// replacement and in-place changes during long direct-read runs.
#[derive(PartialEq, Eq)]
struct Stamp {
    file: (u64, u64),
    length: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

fn stamp(m: &Metadata) -> Result<Stamp> {
    ensure!(m.is_file(), "checkpoint must be a regular file");
    Ok(Stamp {
        file: (m.dev(), m.ino()),
        length: m.len(),
        modified: (m.mtime(), m.mtime_nsec()),
        changed: (m.ctime(), m.ctime_nsec()),
    })
}

struct Input {
    checkpoint: Gguf,
    stamps: Vec<Stamp>,
}

impl Input {
    fn open(profile: Profile, first: &Path) -> Result<Self> {
        let paths = profile.paths(first)?;
        require_safe_checkpoint_storage(&paths)?;
        let mut stamps: Vec<Stamp> = Vec::new();
        for path in &paths {
            let current = stamp(&fs::metadata(path)?)?;
            ensure!(
                stamps.iter().all(|s| s.file != current.file),
                "duplicate shard identity"
            );
            stamps.push(current);
        }
        let checkpoint = Gguf::open_checked(first, |i, path, metadata| {
            ensure!(
                paths.get(i).map(PathBuf::as_path) == Some(path)
                    && stamps.get(i) == Some(&stamp(metadata)?),
                "shard {i} changed before header parsing"
            );
            require_safe_checkpoint_storage([path])?;
            Ok(())
        })?;
        ensure!(
            checkpoint.shards() == paths.as_slice(),
            "unexpected checkpoint split"
        );
        require_safe_checkpoint_storage(checkpoint.shards())?;
        let input = Self { checkpoint, stamps };
        input.unchanged()?;
        Ok(input)
    }

    fn unchanged(&self) -> Result<()> {
        for (i, path) in self.checkpoint.shards().iter().enumerate() {
            ensure!(
                stamp(&self.checkpoint.shard_metadata(i)?)? == self.stamps[i]
                    && stamp(&fs::metadata(path)?)? == self.stamps[i],
                "checkpoint changed at {}",
                path.display()
            );
        }
        Ok(())
    }
}

fn admit(estimate: u64, scores: usize) -> Result<()> {
    let bytes = estimate
        .checked_add(512 << 20)
        .and_then(|n| n.checked_add((scores * std::mem::size_of::<f32>()) as u64))
        .context("capture memory forecast overflow")?;
    ensure!(
        bytes <= available_memory()?.effective_available_bytes(),
        "insufficient available memory for the model, score rows and 512 MiB headroom"
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let profile = match args.next().as_deref().and_then(|v| v.to_str()) {
        Some("phi4-mini") => Profile::Mini,
        Some("qwen3-coder-next") => Profile::CoderNext,
        _ => bail!(USAGE),
    };
    let path = PathBuf::from(args.next().context(USAGE)?);
    let output = PathBuf::from(args.next().context(USAGE)?);
    let steps: usize = args
        .next()
        .context(USAGE)?
        .to_str()
        .context(USAGE)?
        .parse()?;
    ensure!((1..=4).contains(&steps), "expected 1..=4 decode steps");
    let width = profile.vocab();
    let mut prompt = Vec::new();
    for arg in args {
        let id = arg.to_str().context(USAGE)?.parse::<u32>()?;
        ensure!(
            prompt.len() < 16 && (id as usize) < width,
            "expected at most 16 in-vocabulary IDs"
        );
        prompt.push(id);
    }
    ensure!(!prompt.is_empty(), USAGE);
    refuse_existing_output(&output)?;
    let input = Input::open(profile, &path)?;
    let stops = profile.stops(&input.checkpoint)?;
    let source = ResidentSource::new(&input.checkpoint);
    let mut last_check = Instant::now();
    let control = || -> Result<()> {
        if last_check.elapsed() >= Duration::from_millis(500) {
            input.unchanged()?;
            last_check = Instant::now();
        }
        Ok(())
    };
    let max_scores = width * steps;
    let mut rows = Vec::new();
    let record = |scores: &[f32]| -> Result<()> {
        ensure!(
            scores.len() == width
                && scores.iter().all(|v| v.is_finite())
                && rows.len() < max_scores,
            "invalid or extra score row"
        );
        if rows.is_empty() {
            rows.try_reserve_exact(max_scores)?;
        }
        rows.extend_from_slice(scores);
        Ok(())
    };
    let result = match profile {
        Profile::Mini => {
            let model = MiniModel::load(&input.checkpoint)?;
            admit(
                model.generate_buffer_bytes(prompt.len(), steps)?,
                max_scores,
            )?;
            model.generate_with_scores(
                &source,
                &prompt,
                steps,
                &stops,
                control,
                |_| Ok(()),
                record,
            )?
        }
        Profile::CoderNext => {
            let model = CoderNextModel::load(&input.checkpoint)?;
            admit(
                model.generate_buffer_bytes(prompt.len(), steps)?,
                max_scores,
            )?;
            model.generate_with_scores(
                &source,
                &prompt,
                steps,
                &stops,
                control,
                |_| Ok(()),
                record,
            )?
        }
    };
    let mut sampled = result.generated;
    ensure!(
        sampled.iter().all(|id| !stops.contains(id)),
        "unexpected stop among emitted tokens"
    );
    match (result.finish_reason, result.stop_token) {
        (GenerationFinishReason::StopToken, Some(id))
            if stops.contains(&id) && sampled.len() < steps =>
        {
            sampled.push(id)
        }
        (GenerationFinishReason::MaxNewTokens, None) if sampled.len() == steps => {}
        _ => bail!("inconsistent termination"),
    }
    ensure!(
        rows.len() == sampled.len() * width,
        "missing or extra score rows"
    );
    for (&id, row) in sampled.iter().zip(rows.chunks_exact(width)) {
        let score = row
            .get(id as usize)
            .context("chosen ID out of vocabulary")?;
        ensure!(
            row.iter().all(|x| x <= score),
            "chosen ID does not maximize its score row"
        );
    }
    input.unchanged()?;
    publish(&output, profile, &prompt, &sampled, &rows)?;
    println!(
        "Captured {} score rows in {}",
        sampled.len(),
        output.display()
    );
    Ok(())
}

// One 8-byte model magic, three u32 counts, the prompt, then one chosen ID
// followed by a full f32 vocabulary row per step. All numbers are little endian.
fn publish(
    path: &Path,
    profile: Profile,
    prompt: &[u32],
    sampled: &[u32],
    rows: &[f32],
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = parent.join(format!(".native-text-trace-{}.part", std::process::id()));
    ensure!(temporary != path, "reserved capture name");
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        let mut out = BufWriter::new(file);
        out.write_all(profile.magic())?;
        for value in [prompt.len(), sampled.len(), profile.vocab()] {
            out.write_all(&u32::try_from(value)?.to_le_bytes())?;
        }
        for id in prompt {
            out.write_all(&id.to_le_bytes())?;
        }
        for (id, row) in sampled.iter().zip(rows.chunks_exact(profile.vocab())) {
            out.write_all(&id.to_le_bytes())?;
            for value in row {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        fs::hard_link(&temporary, path).context("publishing capture without overwriting")?;
        Ok(())
    })();
    let cleanup = fs::remove_file(&temporary);
    result?;
    cleanup?;
    Ok(())
}
