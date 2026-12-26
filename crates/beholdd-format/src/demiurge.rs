//! Restricted reader for the original Demiurge byte checkpoint layout.
//!
//! This is deliberately not a general PyTorch loader. The pickle is an opaque
//! schema fingerprint. No pickle instruction, archive path or runtime-supplied
//! tensor offset is ever executed or used to select bytes.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

const FILE_BYTES: usize = 17_130_905;
const DIRECTORY: usize = 17_127_608;
const CHUNK: usize = 64 * 1024;
const SCHEMA: &str = "2ca95f89343a4a0a325dfa90e9353a26747c3e12359739d482a79144384e1b4b";
// For each member in order: local header including the padded name, data
// descriptor excluding its CRC, central entry excluding its CRC. Finally the
// ZIP64 and ZIP end records. This fixes the flags, compression method (stored),
// alignment, sizes, offsets, names, member count and complete directory shape.
// CRC fields vary with the weights and are verified separately.
const LAYOUT: &str = "90c7a0528607725a82f268f6a0ab282feaf7c3eeba9353aaae8076c803e0f81d";
const STORAGE_COUNT: usize = 46;
const BLOCK_BYTES: [usize; 11] = [
    1024, 1024, 786432, 262144, 1048576, 1048576, 1048576, 4096, 4096, 4096, 4096,
];

type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

/// Read exactly the 46 little-endian F32 storages of a pinned Demiurge checkpoint.
///
/// The lowercase SHA-256 identifies the complete file. Only one private snapshot
/// is read, verified and decoded, so a subsequent path replacement cannot change
/// the weights. The callback may cancel before or during any long operation.
pub fn read_storages(
    path: &Path,
    sha256: &str,
    control: &mut Control<'_>,
) -> Result<Vec<Vec<f32>>> {
    control()?;
    ensure!(
        sha256.len() == 64
            && sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "expected a lowercase Demiurge SHA-256"
    );
    // Refuse e.g. a named pipe before opening it, and check the retained file too.
    let check = |metadata: std::fs::Metadata| -> Result<()> {
        ensure!(
            metadata.is_file() && metadata.len() == FILE_BYTES as u64,
            "expected a regular {FILE_BYTES}-byte Demiurge checkpoint"
        );
        Ok(())
    };
    check(path.metadata()?)?;
    let mut file = File::open(path)?;
    check(file.metadata()?)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(FILE_BYTES)?;
    bytes.resize(FILE_BYTES, 0);
    read_pinned(&mut file, &mut bytes, sha256, control)?;
    check(file.metadata()?)?;
    let storages = inspect(&bytes, control)?;
    let mut result = Vec::with_capacity(STORAGE_COUNT);
    for storage in storages {
        result.push(decode(storage, control)?);
    }
    control()?;
    Ok(result)
}

fn read_pinned(
    source: &mut impl Read,
    bytes: &mut [u8],
    expected: &str,
    control: &mut Control<'_>,
) -> Result<()> {
    let mut hash = Sha256::new();
    for chunk in bytes.chunks_mut(CHUNK) {
        control()?;
        source
            .read_exact(chunk)
            .context("reading Demiurge checkpoint")?;
        hash.update(chunk);
    }
    control()?;
    ensure!(
        source.read(&mut [0])? == 0,
        "trailing Demiurge checkpoint data"
    );
    ensure!(
        format!("{:x}", hash.finalize()) == expected,
        "Demiurge checkpoint SHA-256 mismatch"
    );
    Ok(())
}

fn decode(bytes: &[u8], control: &mut Control<'_>) -> Result<Vec<f32>> {
    ensure!(bytes.len() % 4 == 0, "partial Demiurge F32");
    let mut row = Vec::new();
    row.try_reserve_exact(bytes.len() / 4)?;
    for chunk in bytes.chunks(CHUNK) {
        control()?;
        for word in chunk.chunks_exact(4) {
            let value = f32::from_le_bytes(word.try_into().unwrap());
            ensure!(value.is_finite(), "non-finite Demiurge weight");
            row.push(value);
        }
    }
    Ok(row)
}

// ZIP's standard reflected CRC-32. The complete archive's SHA-256 is always
// checked first; this checksum only checks agreement with the entry headers.
fn crc32(bytes: &[u8], control: &mut Control<'_>) -> Result<[u8; 4]> {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut word = i as u32;
            let mut bit = 0;
            while bit < 8 {
                word = (word >> 1) ^ if word & 1 == 1 { 0xedb8_8320 } else { 0 };
                bit += 1;
            }
            table[i] = word;
            i += 1;
        }
        table
    };
    let mut crc = !0u32;
    for chunk in bytes.chunks(CHUNK) {
        control()?;
        for &byte in chunk {
            crc = TABLE[(crc as u8 ^ byte) as usize] ^ (crc >> 8);
        }
    }
    Ok((!crc).to_le_bytes())
}

struct Archive<'a> {
    bytes: &'a [u8],
    local: usize,
    central: usize,
    layout: Sha256,
}

impl<'a> Archive<'a> {
    // All offsets and lengths are derived from the compiled manifest. In
    // particular, no self-reported size can cause an allocation or a seek.
    fn take(&mut self, name: &str, size: usize, control: &mut Control<'_>) -> Result<&'a [u8]> {
        let start = (self.local + 30 + name.len() + 4).next_multiple_of(64);
        let end = start + size;
        let next = self.central + 46 + name.len();
        let header = self
            .bytes
            .get(self.local..start)
            .context("short ZIP header")?;
        let payload = self.bytes.get(start..end).context("short ZIP payload")?;
        let descriptor = self
            .bytes
            .get(end..end + 16)
            .context("short ZIP descriptor")?;
        let record = self
            .bytes
            .get(self.central..next)
            .context("short ZIP directory")?;
        ensure!(
            &header[30..30 + name.len()] == name.as_bytes() && &record[46..] == name.as_bytes(),
            "missing, duplicate or reordered Demiurge entry {name}"
        );
        let crc = crc32(payload, control)?;
        ensure!(
            descriptor[4..8] == crc && record[16..20] == crc,
            "invalid ZIP CRC for {name}"
        );
        self.layout.update(header);
        self.layout.update(&descriptor[..4]);
        self.layout.update(&descriptor[8..]);
        self.layout.update(&record[..16]);
        self.layout.update(&record[20..]);
        self.local = end + 16;
        self.central = next;
        Ok(payload)
    }

    fn finish(mut self) -> Result<()> {
        ensure!(self.local == DIRECTORY, "invalid Demiurge directory offset");
        self.layout.update(&self.bytes[self.central..]);
        ensure!(
            format!("{:x}", self.layout.finalize()) == LAYOUT,
            "unsupported Demiurge ZIP layout"
        );
        Ok(())
    }
}

fn inspect<'a>(bytes: &'a [u8], control: &mut Control<'_>) -> Result<Vec<&'a [u8]>> {
    ensure!(bytes.len() == FILE_BYTES, "incorrect Demiurge file size");
    let mut archive = Archive {
        bytes,
        local: 0,
        central: DIRECTORY,
        layout: Sha256::new(),
    };
    let schema = archive.take("archive/data.pkl", 7435, control)?;
    ensure!(
        format!("{:x}", Sha256::digest(schema)) == SCHEMA,
        "unsupported Demiurge storage schema"
    );
    ensure!(
        archive.take("archive/.format_version", 1, control)? == b"1",
        "invalid format version"
    );
    ensure!(
        archive.take("archive/.storage_alignment", 2, control)? == b"64",
        "invalid storage alignment"
    );
    ensure!(
        archive.take("archive/byteorder", 6, control)? == b"little",
        "expected little-endian weights"
    );
    let mut storages = Vec::with_capacity(STORAGE_COUNT);
    for index in 0..STORAGE_COUNT {
        let size = match index {
            0 => 262144,
            45 => 1024,
            i => BLOCK_BYTES[(i - 1) % BLOCK_BYTES.len()],
        };
        storages.push(archive.take(&format!("archive/data/{index}"), size, control)?);
    }
    ensure!(
        archive.take("archive/version", 2, control)? == b"3\n",
        "invalid serialization version"
    );
    ensure!(
        archive
            .take("archive/.data/serialization_id", 40, control)?
            .iter()
            .all(u8::is_ascii_digit),
        "invalid serialization identifier"
    );
    archive.finish()?;
    Ok(storages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_snapshot_checks_short_long_and_same_size_replacements() {
        let expected = format!("{:x}", Sha256::digest(b"docs"));
        let mut bytes = [0; 4];
        read_pinned(&mut &b"docs"[..], &mut bytes, &expected, &mut || Ok(())).unwrap();
        assert_eq!(&bytes, b"docs");
        for mut changed in [b"doc".as_slice(), b"docs!", b"disk"] {
            assert!(read_pinned(&mut changed, &mut bytes, &expected, &mut || Ok(())).is_err());
        }
    }

    #[test]
    fn reject_invalid_pin_and_non_file_before_reading() {
        for pin in ["", &"A".repeat(64), &"0".repeat(63), &"z".repeat(64)] {
            assert!(read_storages(Path::new("."), pin, &mut || Ok(()))
                .unwrap_err()
                .to_string()
                .contains("lowercase"));
        }
        assert!(
            read_storages(Path::new("."), &"0".repeat(64), &mut || Ok(()))
                .unwrap_err()
                .to_string()
                .contains("regular")
        );
    }

    #[test]
    fn cancel_in_the_middle_of_each_long_pass() {
        let stop_after_one = || {
            let mut calls = 0;
            move || {
                calls += 1;
                ensure!(calls == 1, "stop");
                Ok(())
            }
        };
        let mut bytes = vec![0; CHUNK + 4];
        let source = bytes.clone();
        let mut input = source.as_slice();
        let error = read_pinned(&mut input, &mut bytes, "", &mut stop_after_one()).unwrap_err();
        assert_eq!(error.to_string(), "stop");
        assert_eq!(input.len(), 4);
        assert_eq!(
            crc32(&bytes, &mut stop_after_one())
                .unwrap_err()
                .to_string(),
            "stop"
        );
        assert_eq!(
            decode(&bytes, &mut stop_after_one())
                .unwrap_err()
                .to_string(),
            "stop"
        );
    }

    #[test]
    fn member_requires_both_names_and_crc_copies() {
        let name = "archive/data/1";
        let data = b"123456789";
        let crc = 0xcbf4_3926u32.to_le_bytes();
        let descriptor = 64 + data.len();
        let central = descriptor + 16;
        let mut bytes = vec![0; central + 46 + name.len()];
        bytes[30..30 + name.len()].copy_from_slice(name.as_bytes());
        bytes[64..descriptor].copy_from_slice(data);
        bytes[descriptor + 4..descriptor + 8].copy_from_slice(&crc);
        bytes[central + 16..central + 20].copy_from_slice(&crc);
        bytes[central + 46..].copy_from_slice(name.as_bytes());
        let validate = |bytes: &[u8]| {
            let mut archive = Archive {
                bytes,
                local: 0,
                central,
                layout: Sha256::new(),
            };
            archive
                .take(name, data.len(), &mut || Ok(()))
                .map(|entry| entry.to_vec())
        };
        assert_eq!(validate(&bytes).unwrap().as_slice(), data);
        assert!(validate(&bytes[..bytes.len() - 1]).is_err());
        for index in [30, 64, descriptor + 4, central + 16, central + 46] {
            bytes[index] ^= 1;
            assert!(validate(&bytes).is_err());
            bytes[index] ^= 1;
        }
    }

    #[test]
    fn decode_uses_little_endian_and_rejects_partial_or_nonfinite_values() {
        let data = [0, 0, 128, 63, 0, 0, 0, 192];
        assert_eq!(decode(&data, &mut || Ok(())).unwrap(), [1.0, -2.0]);
        assert!(decode(&data[..7], &mut || Ok(())).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(decode(&value.to_le_bytes(), &mut || Ok(())).is_err());
        }
    }

    #[test]
    #[ignore = "requires BEHOLDD_DEMIURGE_CHECKPOINT and BEHOLDD_DEMIURGE_SHA256"]
    fn real_demiurge_checkpoint_matches_pinned_schema() -> Result<()> {
        let path = std::env::var("BEHOLDD_DEMIURGE_CHECKPOINT")?;
        let pin = std::env::var("BEHOLDD_DEMIURGE_SHA256")?;
        let weights = read_storages(Path::new(&path), &pin, &mut || Ok(()))?;
        assert_eq!(weights.len(), 46);
        assert_eq!(weights[0].len(), 256 * 256);
        assert_eq!(weights[45].len(), 256);
        for block in weights[1..45].chunks_exact(11) {
            assert_eq!(
                block.iter().map(Vec::len).collect::<Vec<_>>(),
                [256, 256, 196608, 65536, 262144, 262144, 262144, 1024, 1024, 1024, 1024]
            );
        }

        // Probe the format gate directly, independently of the configured file digest.
        let mut bytes = vec![0; FILE_BYTES];
        read_pinned(&mut File::open(path)?, &mut bytes, &pin, &mut || Ok(()))?;
        bytes[8] ^= 1; // local compression method, payload and CRC unchanged
        assert!(inspect(&bytes, &mut || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("layout"));
        bytes[8] ^= 1;
        bytes[64] ^= 1;
        let crc = crc32(&bytes[64..7499], &mut || Ok(()))?;
        bytes[7503..7507].copy_from_slice(&crc);
        bytes[DIRECTORY + 16..DIRECTORY + 20].copy_from_slice(&crc);
        assert!(inspect(&bytes, &mut || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("schema"));
        Ok(())
    }
}
