//! Immutable device-owned prefix of one packed projection. A prepared weight
//! retains its underlying allocation after the encoded handle is dropped.
use super::*;

/// Only the plan that issued these exact matrix tiles can replay them.
/// Bindings for activations and recordings live for a single application.
#[derive(Debug)]
pub(crate) struct PinnedRows {
    locator: WeightLocator,
    kind: GgmlType,
    rows: usize,
    cols: usize,
    tile_rows: usize,
    tiles: Vec<PreparedWeight>,
}

impl PinnedRows {
    /// Payload for the cache object and its pre-reserved handle array, plus an
    /// allocation allowance. Device payloads and backend ownership metadata
    /// are charged independently by the caller.
    pub(crate) fn metadata_bytes(tiles: usize) -> Result<u64> {
        let bytes = tiles
            .checked_mul(std::mem::size_of::<PreparedWeight>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .and_then(|n| n.checked_add(if tiles == 0 { 0 } else { 64 }))
            .context("pinned weight metadata overflows")?;
        Ok(bytes.try_into()?)
    }
}

impl PackedRowPlan {
    /// Upload the first complete tiles in row order. The final partial matrix
    /// tile is eligible. No partially prepared cache escapes an error.
    pub(crate) fn pin_prefix(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        tiles: usize,
        stats: &mut StreamStats,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PinnedRows> {
        self.validate_source(source, device)?;
        ensure!(
            tiles <= self.rows.div_ceil(self.tile_rows),
            "pinned prefix exceeds matrix"
        );
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(tiles)
            .context("reserving pinned weights")?;
        for first in (0..self.rows).step_by(self.tile_rows).take(tiles) {
            let count = self.tile_rows.min(self.rows - first);
            let encoded =
                self.upload_chunk_tile(source, first..first + count, stats, control, |bytes| {
                    Ok(device.upload_weight(&Weight {
                        bytes,
                        kind: self.kind,
                        rows: count,
                        cols: self.cols,
                    })?)
                })?;
            weights.push(device.prepare_weight(&encoded)?);
            drop(encoded);
            control().context("checking control after pinning a weight tile")?;
        }
        Ok(PinnedRows {
            locator: self.locator,
            kind: self.kind,
            rows: self.rows,
            cols: self.cols,
            tile_rows: self.tile_rows,
            tiles: weights,
        })
    }

    /// Apply the complete matrix using its pinned prefix and one temporary
    /// suffix tile at a time. Replays count submissions without new uploads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_with_prefix(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        pinned: &PinnedRows,
        inputs: &[F32TensorView],
        outputs: &[F32TensorView],
        mode: LinearMode,
        stats: &mut StreamStats,
        chunk_stats: &mut ChunkStreamStats,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        ensure!(
            pinned.locator == self.locator
                && pinned.kind == self.kind
                && pinned.rows == self.rows
                && pinned.cols == self.cols
                && pinned.tile_rows == self.tile_rows,
            "pinned weights belong to another matrix or tile layout"
        );
        ensure!(
            inputs
                .iter()
                .chain(outputs)
                .all(|view| device.owns_view(view)),
            "pinned projection activation belongs to another device"
        );
        // All prepared handles came from one device. The first recorded
        // command checks its owner against these views before any submission
        // or suffix read. Empty prefixes have no device handles to validate.
        self.execute_chunk(
            device,
            source,
            0..self.rows,
            &pinned.tiles,
            inputs,
            outputs,
            mode,
            stats,
            chunk_stats,
            control,
        )
    }
}
