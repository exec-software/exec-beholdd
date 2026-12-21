//! Immutable prefixes avoid eviction churn when a sequential pass is larger
//! than the device cache. Preparation retains only prepared weight handles.
//! Each application still records its current input and output views.
use super::*;
use crate::qwen35::recorded_weights::PinnedRows;

/// Exact cost of the selected packed weight prefixes. Upload and reservation
/// sizes differ when a tile ends on a non-word boundary. Encoder weights and
/// demand-loaded token embeddings are never part of these prefixes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightCachePlan {
    /// Bytes uploaded once for the transformer projections.
    pub body_bytes: u64,
    /// Bytes uploaded once for the vocabulary projection.
    pub head_bytes: u64,
    /// Number of retained projection tiles across the decoder blocks.
    pub body_tiles: u64,
    /// Number of retained vocabulary tiles.
    pub head_tiles: u64,
    /// Simultaneous packed device bytes including per-tile word alignment.
    pub allocation_bytes: u64,
    /// Host cache metadata included in the graph's host payload ceiling.
    /// Backend ownership metadata and allocator overhead are separate.
    pub host_bytes: u64,
}

#[derive(Debug)]
pub(super) struct CacheLayout {
    summary: WeightCachePlan,
    body_matrices: usize,
    pub(super) peak_packed_bytes: u64,
}

#[derive(Default)]
pub(super) struct PreparedCache {
    pub(super) body: Vec<PinnedRows>,
    pub(super) head: Option<PinnedRows>,
}

impl ResidentPlan {
    /// Retain complete packed tiles up to two independent, aligned device
    /// budgets. Each prefix stops at the first tile that would exceed its
    /// budget, including a short final tile. The body follows execution
    /// order (Q, K, V, output, gate, up, down) across the decoder layers.
    ///
    /// Calling this again replaces both selections. Zero budgets restore the
    /// default streaming policy. Use [Self::memory] to admit the entire
    /// graph, including one additional tile for the remaining stream.
    pub fn with_weight_cache(
        mut self,
        body_budget_bytes: u64,
        head_budget_bytes: u64,
    ) -> Result<Self> {
        self.cache = CacheLayout::plan(&self.text, body_budget_bytes, head_budget_bytes)?;
        Ok(self)
    }

    /// Header-only selection, before opening a queue or reading payloads.
    pub fn weight_cache(&self) -> WeightCachePlan {
        self.cache.summary
    }
}

#[derive(Default)]
struct Prefix {
    tiles: usize,
    matrices: usize,
    payload: u64,
    aligned: u64,
    metadata: u64,
    stream: u64,
}

impl Prefix {
    fn select<'a>(
        plans: impl IntoIterator<Item = &'a PackedRowPlan>,
        mut available: u64,
    ) -> Result<Self> {
        let mut prefix = Self::default();
        for plan in plans {
            let mut pinned = 0;
            for start in (0..plan.rows()).step_by(plan.tile_rows()) {
                let end = (start + plan.tile_rows()).min(plan.rows());
                let bytes = plan.row_range(start..end)?.nbytes();
                let aligned = bytes.next_multiple_of(4);
                if aligned > available {
                    // A smaller later tile cannot skip over this miss.
                    available = 0;
                    prefix.stream = prefix.stream.max(aligned);
                    continue;
                }
                available -= aligned;
                prefix.payload += bytes;
                prefix.aligned += aligned;
                pinned += 1;
            }
            if pinned > 0 {
                prefix.matrices += 1;
                prefix.tiles += pinned;
                prefix.metadata += PinnedRows::metadata_bytes(pinned)?;
            }
        }
        Ok(prefix)
    }
}

impl CacheLayout {
    pub(super) fn streamed(peak_packed_bytes: u64) -> Self {
        Self {
            summary: WeightCachePlan::default(),
            body_matrices: 0,
            peak_packed_bytes,
        }
    }

    fn plan(text: &TextPlan, body_budget: u64, head_budget: u64) -> Result<Self> {
        if body_budget == 0 && head_budget == 0 {
            return Ok(Self::streamed(text.memory().packed_bytes));
        }
        // Only validated language geometry reaches here. The 8B profile
        // bounds both sums independently of the caller's u64 ceilings.
        let body = Prefix::select(
            text.layers
                .iter()
                .flat_map(LayerPlan::matrices)
                .map(|m| &m.plan),
            body_budget,
        )?;
        let head = Prefix::select([text.head.geometry()], head_budget)?;
        let allocation_bytes = body.aligned + head.aligned;
        let embedding = (text.embedding.row_bytes() as u64).next_multiple_of(4);
        let stream = embedding.max(body.stream).max(head.stream);
        Ok(Self {
            summary: WeightCachePlan {
                body_bytes: body.payload,
                head_bytes: head.payload,
                body_tiles: body.tiles as u64,
                head_tiles: head.tiles as u64,
                allocation_bytes,
                // PinnedRows includes each outer vector element and its
                // handles. Allow for the outer allocation when present.
                host_bytes: body.metadata + head.metadata + if body.matrices > 0 { 64 } else { 0 },
            },
            body_matrices: body.matrices,
            peak_packed_bytes: allocation_bytes + stream,
        })
    }

    pub(super) fn prepare(
        &self,
        text: &TextPlan,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        stats: &mut ResidentStats,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedCache> {
        let selected = self.summary;
        if selected.allocation_bytes == 0 {
            return Ok(PreparedCache::default());
        }
        Qwen3Moe::with_prefetch_cleanup(source, || {
            let mut cache = PreparedCache::default();
            cache.body.try_reserve_exact(self.body_matrices)?;
            let mut remaining = usize::try_from(selected.body_tiles)?;
            for matrix in text
                .layers
                .iter()
                .flat_map(LayerPlan::matrices)
                .take(self.body_matrices)
            {
                let tiles = remaining.min(matrix.rows().div_ceil(matrix.tile_rows()));
                cache.body.push(matrix.plan.pin_prefix(
                    device,
                    source,
                    tiles,
                    &mut stats.body,
                    control,
                )?);
                remaining -= tiles;
            }
            if selected.head_tiles > 0 {
                cache.head = Some(text.head.geometry().pin_prefix(
                    device,
                    source,
                    selected.head_tiles.try_into()?,
                    &mut stats.head,
                    control,
                )?);
            }
            ensure!(
                remaining == 0
                    && cache.body.len() == self.body_matrices
                    && stats.body.uploaded_bytes == selected.body_bytes
                    && stats.head.uploaded_bytes == selected.head_bytes,
                "incomplete resident weight cache"
            );
            control()?;
            Ok(cache)
        })
    }
}
