//! Independent header and traffic checks for the two-sample cached decoder probes.
//! Cache limits are additional packed storage. The queue also needs a free
//! streaming slot, tensors, parameters, shaders, guards and its command page.
use super::*;

const BODY_LIMIT: u64 = 64 * MIB;
const HEAD_LIMIT: u64 = 32 * MIB;
pub(crate) const CEILING: u64 = 128 * MIB;

// At every admitted combination of Q4_K, Q5_K and IQ4_XS, 64 MiB holds
// five complete projections and a strict prefix of the first up projection.
// Each has 4,096 input columns, so a tile here always has 512 output rows.
const PROJECTIONS: [(&str, u64); 6] = [
    ("attn_q", 8),
    ("attn_k", 2),
    ("attn_v", 2),
    ("attn_output", 8),
    ("ffn_gate", 24),
    ("ffn_up", 24),
];

fn pinned(tiles: u64, bytes: u64) -> StreamStats {
    // The complete Q6_K value projection and the Q6_K head both reach TILE.
    StreamStats {
        read_attempts: tiles,
        returned_read_bytes: bytes,
        peak_read_bytes: TILE,
        uploaded_bytes: bytes,
        ..Default::default()
    }
}

fn initial(tile_bytes: [u64; PROJECTIONS.len()]) -> Result<ResidentStats> {
    let mut count = 0;
    let mut bytes = 0;
    for ((name, tiles), tile) in PROJECTIONS.into_iter().zip(tile_bytes) {
        ensure!(
            tile > 0 && tile <= TILE && tile.is_multiple_of(4),
            "unexpected {name} tile size"
        );
        let take = ((BODY_LIMIT - bytes) / tile).min(tiles);
        ensure!(
            if name == "ffn_up" {
                take > 0 && take < tiles
            } else {
                take == tiles
            },
            "unexpected cache boundary at block 0 {name}"
        );
        count += take;
        bytes += take * tile;
    }
    let head = HEAD_LIMIT / TILE;
    Ok(ResidentStats {
        body: pinned(count, bytes),
        head: pinned(head, head * TILE),
        ..Default::default()
    })
}

pub(crate) fn bind(plan: ResidentPlan, language: &Gguf) -> Result<(ResidentPlan, ResidentStats)> {
    // Derive the prefix directly from GGUF payload sizes. Do not use the
    // planner's tile counts to set the reference for either queue or model.
    let mut sizes = [0; PROJECTIONS.len()];
    for (size, (name, tiles)) in sizes.iter_mut().zip(PROJECTIONS) {
        let matrix = language
            .get(&format!("blk.0.{name}.weight"))
            .with_context(|| format!("missing block 0 {name}"))?;
        ensure!(
            matrix.dims() == [4096, 512 * tiles] && matrix.nbytes().is_multiple_of(tiles),
            "unexpected block 0 {name} dimensions"
        );
        *size = matrix.nbytes() / tiles;
    }
    let stats = initial(sizes)?;
    let base = plan.memory();
    let plan = plan.with_weight_cache(BODY_LIMIT, HEAD_LIMIT)?;
    let cache = plan.weight_cache();
    let bytes = stats.body.uploaded_bytes + stats.head.uploaded_bytes;
    ensure!(
        cache.body_tiles == stats.body.read_attempts
            && cache.head_tiles == stats.head.read_attempts
            && cache.body_bytes == stats.body.uploaded_bytes
            && cache.head_bytes == stats.head.uploaded_bytes
            && cache.allocation_bytes == bytes
            && (1..=MIB).contains(&cache.host_bytes)
            && plan.memory()
                == TextMemory {
                    packed_bytes: bytes + TILE,
                    host_row_bytes: base.host_row_bytes + cache.host_bytes,
                    ..base
                },
        "unexpected resident weight cache or working set"
    );
    Ok((plan, stats))
}

// Body tiles are visited once per chunk, head tiles once per score. The
// first visit pays for preparation. Applications and fences do not change.
pub(crate) fn completed_after(mut stats: ResidentStats, initial: ResidentStats) -> ResidentStats {
    let chunks = stats.completed_chunks;
    let scores = stats.score_rows;
    for (stream, pins, visits) in [
        (&mut stats.body, initial.body, chunks),
        (&mut stats.head, initial.head, scores),
    ] {
        let repeats = visits - 1;
        stream.read_attempts -= repeats * pins.read_attempts;
        stream.returned_read_bytes -= repeats * pins.returned_read_bytes;
        stream.uploaded_bytes -= repeats * pins.uploaded_bytes;
    }
    stats
}

pub(crate) fn report(
    plan: &ResidentPlan,
    baseline: ResidentStats,
    initial: ResidentStats,
) -> Value {
    let cache = plan.weight_cache();
    let stats = completed_after(baseline, initial);
    let saved = baseline.body.uploaded_bytes + baseline.head.uploaded_bytes
        - stats.body.uploaded_bytes
        - stats.head.uploaded_bytes;
    let calls = stats.body.read_attempts + stats.head.read_attempts;
    json!({
        "scope": "decoder projections and vocabulary head",
        "body_budget_bytes": BODY_LIMIT, "head_budget_bytes": HEAD_LIMIT,
        "body_tiles": cache.body_tiles, "head_tiles": cache.head_tiles,
        "body_bytes": cache.body_bytes, "head_bytes": cache.head_bytes,
        "allocation_bytes": cache.allocation_bytes, "host_metadata_bytes": cache.host_bytes,
        "weight_arena_bytes": plan.memory().packed_bytes,
        "preparation_read_bytes": initial.body.returned_read_bytes + initial.head.returned_read_bytes,
        "preparation_upload_bytes": initial.body.uploaded_bytes + initial.head.uploaded_bytes,
        "total_read_calls": calls,
        "total_upload_bytes": stats.body.uploaded_bytes + stats.head.uploaded_bytes,
        "read_calls_saved": baseline.body.read_attempts + baseline.head.read_attempts - calls,
        "read_bytes_saved": saved, "upload_bytes_saved": saved,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_requires_an_explicit_mode_and_native_guards() -> Result<()> {
        let cpu = ["--cpu-cached", "/language", "/projector"].map(OsString::from);
        let (opts, cached) = inputs(&cpu, None)?;
        assert!(cached && opts.native.is_none());
        let native = [
            "--native-cached",
            "/dev/dri/renderD128",
            "/language",
            "/projector",
            "--atol",
            "0.1",
            "--rtol",
            "0",
        ]
        .map(OsString::from);
        let off = Some(OsStr::new("0"));
        let (opts, cached) = inputs(&native, off)?;
        assert!(cached);
        assert_eq!(opts.native.unwrap().minor, 128);
        assert!(inputs(&native, None).is_err());
        assert!(inputs(&native, Some(OsStr::new("1"))).is_err());
        assert!(inputs(&native[..6], off).is_err());
        assert!(inputs(&[&cpu[..], &native[4..]].concat(), off).is_err());
        Ok(())
    }

    #[test]
    fn mixed_encodings_change_the_prefix_but_preserve_all_applications() -> Result<()> {
        let q4 = 144 * 16 * 512;
        for (block, body_tiles, body_bytes) in [
            (136, 58, 66_355_200),
            (144, 55, 65_961_984),
            (176, 47, 66_224_128),
        ] {
            let tile = block * 16 * 512;
            let before = initial([tile, tile, TILE, q4, tile, tile])?;
            assert_eq!(before.body, pinned(body_tiles, body_bytes));
            assert_eq!(before.head, pinned(19, 32_686_080));
            let after = completed_after(completed(), before);
            for (actual, reference, pins) in [
                (after.body, completed().body, before.body),
                (after.head, completed().head, before.head),
            ] {
                assert_eq!(
                    actual.read_attempts + pins.read_attempts,
                    reference.read_attempts
                );
                assert_eq!(
                    actual.uploaded_bytes + pins.uploaded_bytes,
                    reference.uploaded_bytes
                );
                assert_eq!(actual.returned_read_bytes, actual.uploaded_bytes);
                assert_eq!(actual.submission_attempts, reference.submission_attempts);
                assert_eq!(actual.completed_tiles, reference.completed_tiles);
            }
        }
        assert_eq!(
            completed_after(completed(), ResidentStats::default()),
            completed()
        );
        assert!(initial([0; 6]).is_err());
        assert!(initial([TILE; 6]).is_err());
        assert!(initial([4; 6]).is_err());
        Ok(())
    }
}
