//! GGUF: header, metadata, tensor index.
//!
//! The other half of the world. Safetensors is what a training framework emits; GGUF is
//! what the local-inference ecosystem quantises to, and it is where our Qwen and Laguna
//! checkpoints live.
//!
//! Layout: magic `GGUF`, a `u32` version, `u64` tensor count, `u64` metadata count, then
//! the metadata as typed key/value pairs, then one info record per tensor, then padding
//! to `general.alignment`, then the payload. Tensor offsets in the info records are
//! **relative to the start of the payload**, not to the file.
//!
//! # Two things this reader refuses to guess
//!
//! **Architecture.** `general.architecture` names the model family and every other key
//! is namespaced under it (`laguna.block_count`, `qwen3moe.expert_count`). A reader that
//! hardcodes one prefix silently reports zeros for every other family.
//!
//! **Alignment.** `general.alignment` defaults to 32 but checkpoints may set it. Getting
//! it wrong shifts every tensor by a few bytes, which does not fail — it produces a
//! model that loads and generates nonsense.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// A GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Unsigned integer of any width, widened.
    U(u64),
    /// Signed integer of any width, widened.
    I(i64),
    /// Float of any width, widened.
    F(f64),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    Str(String),
    /// Homogeneous array.
    Arr(Vec<Value>),
}

impl Value {
    /// As an integer, if it is one.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    /// As a float, if it is numeric.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    /// As a string slice, if it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    /// As a slice, if it is an array.
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }
}

/// A ggml tensor type. Only the numeric code is kept; interpreting it is
/// `beholdd-kernel`'s job, and a code we cannot decode must be an explicit failure at
/// bind time rather than a surprise mid-forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlType(pub u32);

impl GgmlType {
    /// The common names, for diagnostics. Unknown codes render as their number.
    pub fn name(self) -> String {
        match self.0 {
            0 => "F32".into(),
            1 => "F16".into(),
            2 => "Q4_0".into(),
            3 => "Q4_1".into(),
            6 => "Q5_0".into(),
            7 => "Q5_1".into(),
            8 => "Q8_0".into(),
            9 => "Q8_1".into(),
            10 => "Q2_K".into(),
            11 => "Q3_K".into(),
            12 => "Q4_K".into(),
            13 => "Q5_K".into(),
            14 => "Q6_K".into(),
            15 => "Q8_K".into(),
            16 => "IQ2_XXS".into(),
            17 => "IQ2_XS".into(),
            18 => "IQ3_XXS".into(),
            19 => "IQ1_S".into(),
            20 => "IQ4_NL".into(),
            21 => "IQ3_S".into(),
            22 => "IQ2_S".into(),
            23 => "IQ4_XS".into(),
            24 => "I8".into(),
            25 => "I16".into(),
            26 => "I32".into(),
            27 => "I64".into(),
            28 => "F64".into(),
            29 => "IQ1_M".into(),
            30 => "BF16".into(),
            39 => "MXFP4".into(),
            other => format!("type{other}"),
        }
    }
}

/// One tensor, located.
#[derive(Debug, Clone)]
pub struct GgufTensor {
    /// Index into [`Gguf::shards`].
    pub shard: usize,
    /// ggml type code.
    pub kind: GgmlType,
    /// Dimensions, **fastest-varying first** — the opposite of safetensors' convention.
    pub dims: Vec<u64>,
    /// Absolute byte offset within the shard.
    pub offset: u64,
    /// Byte length.
    pub nbytes: u64,
}

impl GgufTensor {
    /// Element count.
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// An opened GGUF checkpoint, single file or split.
#[derive(Debug)]
pub struct Gguf {
    /// Shard paths in split order.
    pub shards: Vec<PathBuf>,
    /// Metadata from the first shard, which carries it for a split checkpoint.
    pub meta: BTreeMap<String, Value>,
    files: Vec<File>,
    tensors: BTreeMap<String, GgufTensor>,
}

impl Gguf {
    /// Open a `.gguf` file. If it is the first shard of a split, siblings are found and
    /// opened automatically.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let shards = discover_shards(path)?;

        let mut files = Vec::with_capacity(shards.len());
        let mut tensors = BTreeMap::new();
        let mut meta = BTreeMap::new();

        for (idx, sp) in shards.iter().enumerate() {
            let file = File::open(sp).with_context(|| format!("opening {}", sp.display()))?;
            let parsed = parse_header(&file)
                .with_context(|| format!("parsing GGUF header of {}", sp.display()))?;
            if idx == 0 {
                meta = parsed.meta;
            }
            for (name, mut t) in parsed.tensors {
                t.shard = idx;
                if tensors.insert(name.clone(), t).is_some() {
                    bail!("tensor {name} appears in more than one shard");
                }
            }
            files.push(file);
        }
        Ok(Gguf { shards, meta, files, tensors })
    }

    /// Look up a tensor.
    pub fn get(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.get(name)
    }

    /// Every tensor name, sorted.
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

    /// `general.architecture`, which namespaces every other key.
    pub fn arch(&self) -> Option<&str> {
        self.meta.get("general.architecture")?.as_str()
    }

    /// Fetch an architecture-namespaced key: `kv("block_count")` resolves to
    /// `laguna.block_count` or `qwen3moe.block_count` as appropriate.
    ///
    /// This is why the reader refuses to hardcode a prefix — the same logical field
    /// lives under a different key in every family.
    pub fn kv(&self, suffix: &str) -> Option<&Value> {
        let arch = self.arch()?;
        self.meta.get(&format!("{arch}.{suffix}"))
    }

    /// Read a tensor's raw bytes. Positional, so it is safe to call concurrently.
    pub fn read_into(&self, t: &GgufTensor, buf: &mut [u8]) -> Result<()> {
        if buf.len() as u64 != t.nbytes {
            bail!("buffer is {} bytes, tensor is {}", buf.len(), t.nbytes);
        }
        self.files[t.shard].read_exact_at(buf, t.offset)?;
        Ok(())
    }
}

/// Find every shard of a possibly-split checkpoint.
///
/// The convention is `name-00001-of-00003.gguf`. Only the FIRST shard carries the
/// metadata, so opening shard 2 directly and finding no architecture is a real failure
/// mode worth naming rather than a puzzle to debug.
fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("path has no filename")?;
    let Some(pos) = name.find("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    // "...-00001-of-00003.gguf": the index sits just before "-of-".
    let head = &name[..pos];
    let Some(dash) = head.rfind('-') else {
        return Ok(vec![path.to_path_buf()]);
    };
    let stem = &head[..dash];
    let total: usize = name[pos + 4..]
        .trim_end_matches(".gguf")
        .parse()
        .context("could not parse shard count")?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let width = name[dash + 1..pos].len();
    let mut out = Vec::with_capacity(total);
    for i in 1..=total {
        let p = dir.join(format!("{stem}-{i:0width$}-of-{total:0width$}.gguf"));
        if !p.exists() {
            bail!("split checkpoint is missing shard {i} of {total}: {}", p.display());
        }
        out.push(p);
    }
    Ok(out)
}

struct Parsed {
    meta: BTreeMap<String, Value>,
    tensors: Vec<(String, GgufTensor)>,
}

struct Cursor<R> {
    r: R,
    pos: u64,
}

impl<R: Read> Cursor<R> {
    fn take(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v)?;
        self.pos += n as u64;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        if n > 64 * 1024 * 1024 {
            bail!("implausible string length {n}");
        }
        Ok(String::from_utf8_lossy(&self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U(self.take(1)?[0] as u64),
            1 => Value::I(self.take(1)?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            other => bail!("unknown metadata type {other}"),
        })
    }
}

fn parse_header(file: &File) -> Result<Parsed> {
    // Buffered: a header can hold a 150k-entry tokenizer vocabulary, and reading that
    // eight bytes at a time through raw syscalls is the difference between 0.1 s and
    // minutes.
    let mut c = Cursor { r: BufReader::with_capacity(1 << 20, file), pos: 0 };
    let magic = c.take(4)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file (magic {magic:02x?})");
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;

    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let val = c.value(ty).with_context(|| format!("metadata key {key}"))?;
        meta.insert(key, val);
    }

    let mut infos: Vec<(String, GgmlType, Vec<u64>, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        if nd > 4 {
            bail!("tensor {name} has {nd} dimensions");
        }
        let dims: Vec<u64> = (0..nd).map(|_| c.u64()).collect::<Result<_>>()?;
        let kind = GgmlType(c.u32()?);
        let off = c.u64()?;
        infos.push((name, kind, dims, off));
    }

    // Payload starts at the next multiple of general.alignment.
    let align = meta
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(32)
        .max(1);
    let data_start = c.pos.div_ceil(align) * align;

    // Sizes come from the gap to the next tensor, since GGUF records only offsets. The
    // last one runs to end-of-file.
    let file_len = file.metadata()?.len();
    let mut by_off: Vec<usize> = (0..infos.len()).collect();
    by_off.sort_by_key(|&i| infos[i].3);
    let mut nbytes = vec![0u64; infos.len()];
    for (k, &i) in by_off.iter().enumerate() {
        let start = infos[i].3;
        let end = by_off
            .get(k + 1)
            .map(|&j| infos[j].3)
            .unwrap_or(file_len - data_start);
        nbytes[i] = end.saturating_sub(start);
    }

    let tensors = infos
        .into_iter()
        .enumerate()
        .map(|(i, (name, kind, dims, off))| {
            (
                name,
                GgufTensor { shard: 0, kind, dims, offset: data_start + off, nbytes: nbytes[i] },
            )
        })
        .collect();
    Ok(Parsed { meta, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Build a minimal but genuinely valid GGUF file.
    fn write_fixture(path: &Path, align: Option<u64>) {
        let mut b: Vec<u8> = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // tensors
        let kvs: usize = if align.is_some() { 3 } else { 2 };
        b.extend((kvs as u64).to_le_bytes());

        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        };
        kv_str(&mut b, "general.architecture", "testarch");
        // an architecture-namespaced u32
        let k = "testarch.block_count";
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(48u32.to_le_bytes());
        if let Some(a) = align {
            let k = "general.alignment";
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(10u32.to_le_bytes());
            b.extend(a.to_le_bytes());
        }

        for (name, off) in [("a", 0u64), ("bb", 64u64)] {
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend(2u32.to_le_bytes()); // 2 dims
            b.extend(4u64.to_le_bytes());
            b.extend(8u64.to_le_bytes());
            b.extend(0u32.to_le_bytes()); // F32
            b.extend(off.to_le_bytes());
        }

        let a = align.unwrap_or(32);
        while !(b.len() as u64).is_multiple_of(a) {
            b.push(0);
        }
        b.extend(std::iter::repeat_n(0xCDu8, 128));
        File::create(path).unwrap().write_all(&b).unwrap();
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("beholdd-gguf-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn parses_metadata_tensors_and_payload() {
        let d = tmpdir("basic");
        let p = d.join("m.gguf");
        write_fixture(&p, None);
        let g = Gguf::open(&p).unwrap();

        assert_eq!(g.arch(), Some("testarch"));
        assert_eq!(g.len(), 2);
        // The namespaced lookup must resolve through the architecture, not a hardcoded
        // prefix -- that is what makes one reader work for every family.
        assert_eq!(g.kv("block_count").unwrap().as_u64(), Some(48));
        assert!(g.kv("nonexistent").is_none());

        let a = g.get("a").unwrap();
        assert_eq!(a.dims, vec![4, 8]);
        assert_eq!(a.numel(), 32);
        assert_eq!(a.kind.name(), "F32");
        assert_eq!(a.nbytes, 64, "size comes from the gap to the next tensor");

        let mut buf = vec![0u8; a.nbytes as usize];
        g.read_into(a, &mut buf).unwrap();
        assert!(buf.iter().all(|&x| x == 0xCD), "payload offset is wrong");
        std::fs::remove_dir_all(&d).ok();
    }

    /// Alignment shifts every tensor. Getting it wrong does not fail; it loads and
    /// generates nonsense, which is why it is read rather than assumed.
    #[test]
    fn honours_a_non_default_alignment() {
        let d = tmpdir("align");
        let p = d.join("m.gguf");
        write_fixture(&p, Some(4096));
        let g = Gguf::open(&p).unwrap();
        let a = g.get("a").unwrap();
        assert_eq!(a.offset % 4096, 0, "payload must start on the declared alignment");
        let mut buf = vec![0u8; a.nbytes as usize];
        g.read_into(a, &mut buf).unwrap();
        assert!(buf.iter().all(|&x| x == 0xCD));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn rejects_non_gguf() {
        let d = tmpdir("bad");
        let p = d.join("x.gguf");
        File::create(&p).unwrap().write_all(b"NOTGGUF_and_more").unwrap();
        let e = format!("{:#}", Gguf::open(&p).unwrap_err());
        assert!(e.contains("not a GGUF"), "got: {e}");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn a_missing_shard_is_named() {
        let d = tmpdir("split");
        let p = d.join("m-00001-of-00003.gguf");
        write_fixture(&p, None);
        let e = format!("{:#}", Gguf::open(&p).unwrap_err());
        assert!(e.contains("missing shard 2 of 3"), "got: {e}");
        std::fs::remove_dir_all(&d).ok();
    }
}
