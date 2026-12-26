//! Offline integrity, metadata binding and numeric trace capture for the pinned
//! Nemotron 3 Super Q4_K_M split. No mode registers a serving architecture.

#[path = "nemotron_super_verify/capture.rs"]
mod capture;

use std::ffi::OsString;
use std::fs::{self, File, Metadata};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::open_regular_file, Gguf};
use beholdd_memory::require_safe_checkpoint_storage;
use beholdd_model::{nemotron_super::SuperModel, Qwen2Tokenizer};
use sha2::{Digest, Sha256};

const REVISION: &str = "16410500b9bdc62081c34cc2dff52471e001f970";
const SHARDS: [Shard; 3] = [
    Shard {
        name: "NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00001-of-00003.gguf",
        bytes: 39_205_633_408,
        sha256: "2cf8e99b9b71babc5932eb594b1fe1f9b9e407a460a5b49b0625f0c25e0ba799",
    },
    Shard {
        name: "NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00002-of-00003.gguf",
        bytes: 39_720_681_760,
        sha256: "770b505e6fe3b19b422b5b0dd06201b07218d0af99e72e69086208983fe54219",
    },
    Shard {
        name: "NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00003-of-00003.gguf",
        bytes: 7_124_764_416,
        sha256: "7420107ccfc77230deaf57971ae84a58a18c4e6e035aa99cf0e25fbbc4c7614a",
    },
];

#[derive(Clone, Copy)]
struct Shard {
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const USAGE: &str =
    "usage: nemotron_super_verify DIR | --bind DIR | --trace DIR NEW_CAPTURE STEPS ID [ID ...]";

enum Mode {
    Verify,
    Bind,
    Trace {
        destination: PathBuf,
        steps: usize,
        prompt: Vec<u32>,
    },
}

fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<(PathBuf, Mode)> {
    let first = args.next().context(USAGE)?;
    let (dir, mode) = if first == "--trace" {
        let dir = args.next().context(USAGE)?;
        let destination = PathBuf::from(args.next().context(USAGE)?);
        let steps: usize = args
            .next()
            .context(USAGE)?
            .to_str()
            .context(USAGE)?
            .parse()?;
        ensure!((1..=4).contains(&steps), "expected 1..=4 decode steps");
        let mut prompt = Vec::new();
        for arg in args.by_ref() {
            ensure!(prompt.len() < 16, "expected at most 16 input IDs");
            let id: u32 = arg.to_str().context(USAGE)?.parse()?;
            ensure!(id < 131_072, "invalid Super token ID {id}");
            prompt.push(id);
        }
        ensure!(!prompt.is_empty(), "expected at least one input ID");
        (
            dir,
            Mode::Trace {
                destination,
                steps,
                prompt,
            },
        )
    } else if first == "--bind" {
        (args.next().context(USAGE)?, Mode::Bind)
    } else {
        ensure!(!first.as_encoded_bytes().starts_with(b"--"), "{USAGE}");
        (first, Mode::Verify)
    };
    ensure!(args.next().is_none(), "{USAGE}");
    Ok((dir.into(), mode))
}

fn main() -> Result<()> {
    let (dir, mode) = arguments(std::env::args_os().skip(1))?;

    // Refuse unsuitable storage before walking the directory. Bind the second
    // check to the actual files we will hash, including per-file bind mounts.
    require_safe_checkpoint_storage([&dir])?;
    let staged = Staged::open(&dir, &SHARDS)?;
    let handles = staged
        .files
        .iter()
        .map(|s| PathBuf::from(format!("/proc/self/fd/{}", s.file.as_raw_fd())));
    require_safe_checkpoint_storage(handles)?;
    if let Mode::Trace { destination, .. } = &mode {
        capture::check_destination(&dir, destination)?;
    }
    staged.verify_contents()?;

    if !matches!(&mode, Mode::Verify) {
        capture::admit(0)?;
        let checkpoint = staged.open_checkpoint()?;
        let model = SuperModel::load(&checkpoint)?;
        check_tokenizer(&checkpoint)?;
        capture::admit(0)?;
        staged.check_source(&checkpoint)?;
        if let Mode::Trace {
            destination,
            steps,
            prompt,
        } = mode
        {
            capture::run(&staged, &checkpoint, &model, &destination, steps, &prompt)?;
        } else {
            println!("Bound 763 Super tensors and validated the Pixtral tokenizer");
        }
    }

    println!(
        "Verified Nemotron 3 Super Q4_K_M revision {REVISION} in {}",
        dir.display()
    );
    for shard in SHARDS {
        println!("{}  {}  {} bytes", shard.sha256, shard.name, shard.bytes);
    }
    println!(
        "Total: {} bytes",
        SHARDS.iter().map(|s| s.bytes).sum::<u64>()
    );
    Ok(())
}

fn check_tokenizer(checkpoint: &Gguf) -> Result<()> {
    let tokenizer = Qwen2Tokenizer::from_gguf(checkpoint)?;
    ensure!(
        tokenizer.pretokenizer() == "pixtral"
            && tokenizer.vocab_len() == 131_072
            && tokenizer.bos_token_id() == Some(1)
            && tokenizer.eos_token_id() == 11
            && tokenizer.padding_token_id() == Some(11)
            && !tokenizer.adds_bos_token()
            && !tokenizer.adds_eos_token()
            && tokenizer.encode("<|im_start|><think></think><|im_end|></s>", true)?
                == [10, 12, 13, 11, 2],
        "Super tokenizer policy or control IDs changed"
    );
    Ok(())
}

// Ignore atime changes caused by our own reads. Compare the complete set of
// open handles and pathnames again after the last shard, even for shard one.
#[derive(PartialEq, Eq)]
struct Stamp {
    identity: (u64, u64),
    bytes: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl From<Metadata> for Stamp {
    fn from(m: Metadata) -> Self {
        Self {
            identity: (m.dev(), m.ino()),
            bytes: m.len(),
            modified: (m.mtime(), m.mtime_nsec()),
            changed: (m.ctime(), m.ctime_nsec()),
        }
    }
}

struct OpenShard {
    spec: Shard,
    file: File,
    stamp: Stamp,
}

struct Staged<'a> {
    dir: &'a Path,
    directory_stamp: Stamp,
    manifest: &'a [Shard; 3],
    files: Vec<OpenShard>,
}

fn check_names(dir: &Path, manifest: &[Shard; 3]) -> Result<()> {
    let mut seen = [false; 3];
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        let index = manifest
            .iter()
            .position(|s| name == s.name)
            .with_context(|| format!("unexpected entry in staging directory: {name:?}"))?;
        ensure!(!seen[index], "duplicate shard {name:?}");
        seen[index] = true;
    }
    for (present, spec) in seen.into_iter().zip(manifest) {
        ensure!(present, "missing shard {}", spec.name);
    }
    Ok(())
}

impl<'a> Staged<'a> {
    fn open(dir: &'a Path, manifest: &'a [Shard; 3]) -> Result<Self> {
        let metadata = fs::symlink_metadata(dir)?;
        ensure!(
            metadata.is_dir(),
            "expected a staging directory, no symlink"
        );
        let directory_stamp = Stamp::from(metadata);
        check_names(dir, manifest)?;
        let mut files: Vec<OpenShard> = Vec::with_capacity(manifest.len());
        for &spec in manifest {
            let path = dir.join(spec.name);
            let metadata = fs::symlink_metadata(&path)?;
            ensure!(
                metadata.is_file(),
                "{} must be a regular file, no symlink",
                spec.name
            );
            ensure!(
                metadata.len() == spec.bytes,
                "{} has {} bytes, expected {}",
                spec.name,
                metadata.len(),
                spec.bytes
            );
            let stamp = Stamp::from(metadata);
            ensure!(
                files.iter().all(|s| s.stamp.identity != stamp.identity),
                "duplicate file identity at {}",
                spec.name
            );
            let file =
                open_regular_file(&path).with_context(|| format!("opening {}", spec.name))?;
            ensure!(
                Stamp::from(file.metadata()?) == stamp,
                "{} changed on open",
                spec.name
            );
            files.push(OpenShard { spec, file, stamp });
        }
        Ok(Self {
            dir,
            directory_stamp,
            manifest,
            files,
        })
    }

    fn unchanged(&self) -> Result<()> {
        for shard in &self.files {
            let name = shard.spec.name;
            let current = fs::symlink_metadata(self.dir.join(name))?;
            ensure!(
                current.is_file()
                    && Stamp::from(current) == shard.stamp
                    && Stamp::from(shard.file.metadata()?) == shard.stamp,
                "{name} changed during verification"
            );
        }
        ensure!(
            Stamp::from(fs::symlink_metadata(self.dir)?) == self.directory_stamp,
            "staging directory changed during verification"
        );
        Ok(())
    }

    fn check_handle(&self, i: usize, path: &Path, metadata: &Metadata) -> Result<()> {
        let expected = self.files.get(i).context("unexpected GGUF shard index")?;
        ensure!(
            path == self.dir.join(expected.spec.name)
                && metadata.is_file()
                && Stamp::from(metadata.clone()) == expected.stamp,
            "GGUF handle differs from verified shard {}",
            expected.spec.name
        );
        Ok(())
    }

    fn open_checkpoint(&self) -> Result<Gguf> {
        self.unchanged()?;
        let checkpoint =
            Gguf::open_checked(self.dir.join(self.manifest[0].name), |i, path, metadata| {
                self.check_handle(i, path, metadata)
            })?;
        self.check_source(&checkpoint)?;
        Ok(checkpoint)
    }

    fn check_source(&self, checkpoint: &Gguf) -> Result<()> {
        ensure!(
            checkpoint.shards().len() == self.files.len(),
            "changed GGUF split count"
        );
        for (i, path) in checkpoint.shards().iter().enumerate() {
            self.check_handle(i, path, &checkpoint.shard_metadata(i)?)?;
        }
        check_names(self.dir, self.manifest)?;
        self.unchanged()
    }

    fn verify_contents(&self) -> Result<()> {
        self.unchanged()?;
        let mut scratch = vec![0_u8; 1024 * 1024];
        for shard in &self.files {
            let mut hash = Sha256::new();
            let mut offset = 0;
            while offset < shard.spec.bytes {
                let n = (shard.spec.bytes - offset).min(scratch.len() as u64) as usize;
                shard
                    .file
                    .read_exact_at(&mut scratch[..n], offset)
                    .with_context(|| format!("reading {} at {offset}", shard.spec.name))?;
                hash.update(&scratch[..n]);
                offset += n as u64;
            }
            let digest = format!("{:x}", hash.finalize());
            ensure!(
                digest == shard.spec.sha256,
                "SHA-256 mismatch for {}: got {digest}, expected {}",
                shard.spec.name,
                shard.spec.sha256
            );
        }
        check_names(self.dir, self.manifest)?;
        self.unchanged()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    // Equal lengths force the hash check to distinguish a reordered split.
    const SMALL: [Shard; 3] = [
        Shard {
            name: SHARDS[0].name,
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        },
        Shard {
            name: SHARDS[1].name,
            bytes: 3,
            sha256: "3608bca1e44ea6c4d268eb6db02260269892c0b42b86bbf1e77a6fa16c3c9282",
        },
        Shard {
            name: SHARDS[2].name,
            bytes: 3,
            sha256: "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae",
        },
    ];

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Result<Self> {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "beholdd-n0-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir)?;
            let fixture = Self(dir);
            for (spec, data) in SMALL.iter().zip([b"abc", b"xyz", b"foo"]) {
                fs::write(fixture.0.join(spec.name), data)?;
            }
            Ok(fixture)
        }

        fn verify(&self) -> Result<()> {
            Staged::open(&self.0, &SMALL)?.verify_contents()
        }

        fn shard(&self, i: usize) -> PathBuf {
            self.0.join(SMALL[i].name)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn bounded_modes_and_numeric_ids() {
        let parse = |s: &str| arguments(s.split_whitespace().map(OsString::from));
        assert!(matches!(parse("stage"), Ok((_, Mode::Verify))));
        assert!(matches!(parse("--bind stage"), Ok((_, Mode::Bind))));
        assert!(matches!(
            parse("--trace stage out 4 0 131071"),
            Ok((_, Mode::Trace { .. }))
        ));
        for bad in [
            "--bind",
            "--bind stage extra",
            "--allow-unsafe-storage",
            "--trace stage out 1",
            "--trace stage out 0 1",
            "--trace stage out 5 1",
            "--trace stage out 1 131072",
            "--trace stage out 1 -1",
            "--trace stage out 1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn checked_reopen_requires_the_hashed_file_at_the_expected_index() -> Result<()> {
        let f = Fixture::new()?;
        let staged = Staged::open(&f.0, &SMALL)?;
        staged.verify_contents()?;
        let name = f.shard(0);
        let metadata = fs::metadata(&name)?;
        staged.check_handle(0, &name, &metadata)?;
        assert!(staged.check_handle(1, &name, &metadata).is_err());
        assert!(staged
            .check_handle(0, &name, &fs::metadata(f.shard(1))?)
            .is_err());
        fs::remove_file(&name)?;
        fs::write(&name, b"abc")?;
        assert!(staged
            .check_handle(0, &name, &fs::metadata(&name)?)
            .is_err());
        Ok(())
    }

    #[test]
    fn exact_split_only() -> Result<()> {
        let f = Fixture::new()?;
        f.verify()?;
        for extra in [
            ".goutputstream-3C9IR3",
            "copy.gguf",
            "shard.gguf.part",
            "README",
        ] {
            let path = f.0.join(extra);
            fs::write(&path, b"")?;
            assert!(f.verify().is_err());
            fs::remove_file(path)?;
        }
        fs::remove_file(f.shard(2))?;
        assert!(f.verify().is_err());
        Ok(())
    }

    #[test]
    fn rejects_wrong_size_foreign_and_reordered_payloads() -> Result<()> {
        let f = Fixture::new()?;
        for bad in ["ab", "abcd", "bad"] {
            fs::write(f.shard(0), bad)?;
            assert!(f.verify().is_err());
        }
        fs::write(f.shard(0), "xyz")?;
        fs::write(f.shard(1), "abc")?;
        assert!(f
            .verify()
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch"));
        Ok(())
    }

    #[test]
    fn rejects_aliases_and_same_content_replacement() -> Result<()> {
        let f = Fixture::new()?;
        let first = f.shard(0);
        let second = f.shard(1);
        let opened = Staged::open(&f.0, &SMALL)?;
        fs::remove_file(&second)?;
        fs::write(&second, b"xyz")?;
        assert!(opened.verify_contents().is_err());
        fs::remove_file(&second)?;
        fs::hard_link(&first, &second)?;
        assert!(Staged::open(&f.0, &SMALL).is_err());
        fs::remove_file(&second)?;
        symlink(&first, &second)?;
        assert!(Staged::open(&f.0, &SMALL).is_err());
        Ok(())
    }
}
