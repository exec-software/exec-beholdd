//! Safetensors: header parse, tensor index, byte ranges, contiguity.
//!
//! A safetensors file is a `u64` header length, that many bytes of JSON mapping tensor
//! name to `{dtype, shape, data_offsets}`, then the payload. Offsets in the JSON are
//! relative to the end of the header, so the absolute position of a tensor is
//! `8 + header_len + data_offsets[0]`.
//!
//! Large checkpoints are split across shards with a `model.safetensors.index.json`
//! mapping every tensor name to its shard. We do not require that file: opening a
//! directory reads each shard's own header, which is authoritative and cannot disagree
//! with itself the way a stale index can.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use beholdd_core::DType;

/// One tensor, located.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Index into [`SafeTensors::shards`].
    pub shard: usize,
    /// Storage format.
    pub dtype: DType,
    /// Logical shape as the checkpoint declares it. For MXFP4 payloads the last
    /// dimension counts BYTES, so the logical width is twice this.
    pub shape: Vec<i64>,
    /// Absolute byte offset within the shard file.
    pub offset: u64,
    /// Byte length.
    pub nbytes: u64,
}

impl TensorInfo {
    /// Number of stored elements, which for sub-byte formats is not the element count.
    pub fn numel(&self) -> i64 {
        self.shape.iter().product()
    }

    /// Byte range `[offset, offset + nbytes)`.
    pub fn end(&self) -> u64 {
        self.offset + self.nbytes
    }
}

/// An opened checkpoint: one file or a directory of shards.
#[derive(Debug)]
pub struct SafeTensors {
    /// Shard paths, in the order they were discovered.
    pub shards: Vec<PathBuf>,
    files: Vec<File>,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    /// Open a single `.safetensors` file, or a directory containing them.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut shards: Vec<PathBuf> = if path.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(path)
                .with_context(|| format!("reading {}", path.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
                .collect();
            // Sorted so shard indices are stable across runs; a HashMap iteration order
            // would make `shard: usize` mean something different every time.
            v.sort();
            v
        } else {
            vec![path.to_path_buf()]
        };
        if shards.is_empty() {
            bail!("no .safetensors files in {}", path.display());
        }
        shards.dedup();

        let mut files = Vec::with_capacity(shards.len());
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        for (idx, sp) in shards.iter().enumerate() {
            let mut f = File::open(sp).with_context(|| format!("opening {}", sp.display()))?;
            let (header, base) = read_header(&mut f)
                .with_context(|| format!("parsing header of {}", sp.display()))?;
            for (name, v) in header {
                if name == "__metadata__" {
                    continue;
                }
                let info = parse_entry(&name, &v, idx, base)
                    .with_context(|| format!("tensor {name} in {}", sp.display()))?;
                if let Some(prev) = tensors.insert(name.clone(), info) {
                    bail!(
                        "tensor {name} appears in two shards ({} and {})",
                        shards[prev.shard].display(),
                        sp.display()
                    );
                }
            }
            files.push(f);
        }
        Ok(SafeTensors { shards, files, tensors })
    }

    /// Look up a tensor. Absence is fatal for a caller that needs it: a missing weight
    /// read as zeros runs fine and answers wrongly.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Every tensor name.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// How many tensors were indexed.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the checkpoint contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Read a tensor's raw bytes into `buf`, which must be exactly `nbytes` long.
    ///
    /// Positional read rather than seek-then-read, so this is safe to call from several
    /// threads on the same file -- which is the whole point when a streaming engine
    /// wants every miss in flight at once.
    pub fn read_into(&self, info: &TensorInfo, buf: &mut [u8]) -> Result<()> {
        if buf.len() as u64 != info.nbytes {
            bail!("buffer is {} bytes, tensor is {}", buf.len(), info.nbytes);
        }
        self.files[info.shard]
            .read_exact_at(buf, info.offset)
            .with_context(|| format!("reading {} bytes at {}", info.nbytes, info.offset))?;
        Ok(())
    }

    /// Read a tensor into a fresh `Vec`.
    pub fn read(&self, info: &TensorInfo) -> Result<Vec<u8>> {
        let mut v = vec![0u8; info.nbytes as usize];
        self.read_into(info, &mut v)?;
        Ok(v)
    }

    /// If these tensors form one contiguous run in one shard, return `(shard, offset,
    /// total_bytes)`.
    ///
    /// This is not bookkeeping, it is the difference between one `pread` and six. On
    /// DeepSeek-V4 an expert's three weight blobs are contiguous and its three scale
    /// blobs are contiguous somewhere else entirely, so a fetch is two reads rather than
    /// six -- **measured per expert rather than assumed**, because a checkpoint revision
    /// that interleaved them differently would otherwise read the wrong bytes at full
    /// speed.
    pub fn contiguous_run(&self, names: &[&str]) -> Option<(usize, u64, u64)> {
        let first = self.get(names.first()?)?;
        let mut end = first.offset;
        let mut total = 0u64;
        for n in names {
            let t = self.get(n)?;
            if t.shard != first.shard || t.offset != end {
                return None;
            }
            end = t.end();
            total += t.nbytes;
        }
        Some((first.shard, first.offset, total))
    }
}

/// Parse the `u64` length prefix and the JSON header. Returns the entries and the byte
/// offset the payload starts at.
fn read_header(f: &mut File) -> Result<(Vec<(String, serde_json::Value)>, u64)> {
    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes)?;
    let hlen = u64::from_le_bytes(len_bytes);
    // A corrupt or non-safetensors file usually shows up here as an absurd length, and
    // it is far better to say so than to try to allocate it.
    if hlen == 0 || hlen > 512 * 1024 * 1024 {
        bail!("implausible header length {hlen}; is this a safetensors file?");
    }
    let mut json = vec![0u8; hlen as usize];
    f.read_exact(&mut json)?;
    f.seek(SeekFrom::Start(0))?;
    let parsed: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&json).context("header is not a JSON object")?;
    Ok((parsed.into_iter().collect(), 8 + hlen))
}

fn parse_entry(
    name: &str,
    v: &serde_json::Value,
    shard: usize,
    base: u64,
) -> Result<TensorInfo> {
    let dt_str = v.get("dtype").and_then(|d| d.as_str()).context("no dtype")?;
    let dtype = DType::from_safetensors(dt_str)
        // Refusing an unknown dtype is deliberate. Skipping it would leave a tensor
        // silently absent, and an absent weight reads as zeros and still generates text.
        .with_context(|| format!("unsupported dtype {dt_str} on {name}"))?;
    let shape: Vec<i64> = v
        .get("shape")
        .and_then(|s| s.as_array())
        .context("no shape")?
        .iter()
        .map(|x| x.as_i64().unwrap_or(0))
        .collect();
    let offs = v
        .get("data_offsets")
        .and_then(|o| o.as_array())
        .context("no data_offsets")?;
    if offs.len() != 2 {
        bail!("data_offsets must have two entries");
    }
    let start = offs[0].as_u64().context("bad data_offsets[0]")?;
    let end = offs[1].as_u64().context("bad data_offsets[1]")?;
    if end < start {
        bail!("data_offsets are reversed: {start}..{end}");
    }
    Ok(TensorInfo {
        shard,
        dtype,
        shape,
        offset: base + start,
        nbytes: end - start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build a tiny valid safetensors file in a temp dir.
    fn write_fixture(dir: &Path, name: &str, entries: &[(&str, &str, Vec<i64>, usize)]) -> PathBuf {
        let mut header = serde_json::Map::new();
        let mut payload: Vec<u8> = Vec::new();
        for (tname, dtype, shape, nbytes) in entries {
            let start = payload.len();
            payload.extend(std::iter::repeat_n(0xABu8, *nbytes));
            header.insert(
                (*tname).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, payload.len()],
                }),
            );
        }
        let json = serde_json::to_vec(&header).unwrap();
        let p = dir.join(name);
        let mut f = File::create(&p).unwrap();
        f.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&json).unwrap();
        f.write_all(&payload).unwrap();
        p
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("beholdd-st-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn parses_header_and_locates_payload() {
        let d = tmpdir("basic");
        write_fixture(
            &d,
            "a.safetensors",
            &[("w", "BF16", vec![2, 4], 16), ("s", "F8_E8M0", vec![2], 2)],
        );
        let st = SafeTensors::open(&d).unwrap();
        assert_eq!(st.len(), 2);

        let w = st.get("w").unwrap();
        assert_eq!(w.dtype, DType::Bf16);
        assert_eq!(w.shape, vec![2, 4]);
        assert_eq!(w.nbytes, 16);
        assert_eq!(w.numel(), 8);

        // The payload must actually be where we said it was.
        let bytes = st.read(w).unwrap();
        assert_eq!(bytes.len(), 16);
        assert!(bytes.iter().all(|&b| b == 0xAB), "read the wrong region");

        // And the second tensor starts exactly where the first ends.
        let s = st.get("s").unwrap();
        assert_eq!(s.offset, w.end());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn contiguous_run_detects_adjacency_and_rejects_gaps() {
        let d = tmpdir("contig");
        write_fixture(
            &d,
            "a.safetensors",
            &[
                ("w1", "I8", vec![4], 4),
                ("w2", "I8", vec![4], 4),
                ("w3", "I8", vec![4], 4),
            ],
        );
        let st = SafeTensors::open(&d).unwrap();
        let run = st.contiguous_run(&["w1", "w2", "w3"]).unwrap();
        assert_eq!(run.2, 12, "three 4-byte tensors are a 12-byte run");

        // Out of order is NOT a contiguous run, even though the same bytes are covered.
        // A fetch that read [w1..w3] and handed the caller w2's pointer would be
        // catastrophic and silent.
        assert!(st.contiguous_run(&["w1", "w3", "w2"]).is_none());
        assert!(st.contiguous_run(&["w1", "w3"]).is_none());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn duplicate_tensor_across_shards_is_an_error() {
        let d = tmpdir("dupe");
        write_fixture(&d, "a.safetensors", &[("w", "F32", vec![1], 4)]);
        write_fixture(&d, "b.safetensors", &[("w", "F32", vec![1], 4)]);
        let err = SafeTensors::open(&d).unwrap_err().to_string();
        assert!(err.contains("two shards"), "got: {err}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn unknown_dtype_is_refused_not_skipped() {
        let d = tmpdir("dtype");
        write_fixture(&d, "a.safetensors", &[("w", "F64", vec![1], 8)]);
        // The chain must name the tensor AND the dtype, or the failure is unactionable.
        let full = format!("{:#}", SafeTensors::open(&d).unwrap_err());
        assert!(full.contains("F64"), "got: {full}");
        assert!(full.contains("tensor w"), "got: {full}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn garbage_is_rejected_before_allocating() {
        let d = tmpdir("garbage");
        let p = d.join("bad.safetensors");
        // A huge length prefix is what a non-safetensors file looks like here.
        let mut f = File::create(&p).unwrap();
        f.write_all(&u64::MAX.to_le_bytes()).unwrap();
        f.write_all(b"not json").unwrap();
        drop(f);
        // `{:#}` prints the whole context chain. Plain Display shows only the OUTERMOST
        // context ("parsing header of ..."), which is the least actionable part -- worth
        // knowing when reading these errors in a log.
        let err = format!("{:#}", SafeTensors::open(&p).unwrap_err());
        assert!(err.contains("implausible"), "got: {err}");
        assert!(err.contains("bad.safetensors"), "must name the file: {err}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn shard_order_is_stable() {
        let d = tmpdir("order");
        write_fixture(&d, "model-00002.safetensors", &[("b", "F32", vec![1], 4)]);
        write_fixture(&d, "model-00001.safetensors", &[("a", "F32", vec![1], 4)]);
        let st = SafeTensors::open(&d).unwrap();
        assert_eq!(st.get("a").unwrap().shard, 0, "shard 0 must be model-00001");
        assert_eq!(st.get("b").unwrap().shard, 1);
        std::fs::remove_dir_all(&d).ok();
    }
}
