//! Sliding raw attention cache, with one rotated vector used as both key and value.

use std::collections::VecDeque;

use beholdd_format::CheckpointId;
use beholdd_kernel::vecops;

const HEAD_WIDTH: usize = super::HEAD_WIDTH as usize;
const WINDOW: usize = super::WINDOW as usize;
type KvRow = [f32; HEAD_WIDTH];

/// Incremental raw attention history bound to a single opened checkpoint.
pub struct RawSequence {
    pub(super) checkpoint: CheckpointId,
    next_position: usize,
    rows: VecDeque<KvRow>,
}

impl RawSequence {
    pub(super) fn new(checkpoint: CheckpointId) -> Self {
        Self {
            checkpoint,
            next_position: 0,
            rows: VecDeque::with_capacity(WINDOW),
        }
    }

    /// Absolute position of the next token. Window eviction does not affect it.
    pub fn position(&self) -> usize {
        self.next_position
    }

    /// Number of live shared key/value rows.
    pub fn cached_rows(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn with_current<'a>(
        &'a self,
        row: &'a KvRow,
    ) -> impl Iterator<Item = &'a KvRow> + Clone {
        // Self also occupies a slot in the window. Use the final 127 old rows
        // when full without mutating anything until the whole layer succeeds.
        self.rows
            .iter()
            .skip(usize::from(self.rows.len() == WINDOW))
            .chain(std::iter::once(row))
    }

    pub(super) fn commit(&mut self, row: KvRow) {
        if self.rows.len() == WINDOW {
            self.rows.pop_front();
        }
        self.rows.push_back(row);
        self.next_position += 1;
    }

    pub(super) fn attend(&self, query: &KvRow, current: &KvRow, sink: f32, out: &mut [f32]) {
        let factor = 1.0 / (HEAD_WIDTH as f32).sqrt();
        if self.rows.is_empty() {
            // Keep the position-zero result, including the old rounding order.
            let score = scaled_dot(query, current, factor);
            let live = 1.0 / (1.0 + (sink - score).exp());
            for (value, &v) in out.iter_mut().zip(current) {
                *value = live * v;
            }
            return;
        }
        let rows = self.with_current(current);
        let mut logits = [0.0; WINDOW + 1];
        let mut n = 0;
        for row in rows.clone() {
            logits[n] = scaled_dot(query, row, factor);
            n += 1;
        }
        // The sink carries probability mass but is not a weighted value row.
        logits[n] = sink;
        vecops::softmax(&mut logits[..=n]);
        out.fill(0.0);
        for (row, weight) in rows.zip(&logits[..n]) {
            for (value, component) in out.iter_mut().zip(row) {
                *value += component * weight;
            }
        }
    }
}

fn scaled_dot(query: &KvRow, row: &KvRow, factor: f32) -> f32 {
    query.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() * factor
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    // Test the production history type without loading a checkpoint payload.
    fn fixture() -> (beholdd_format::Gguf, std::path::PathBuf) {
        static ID: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "beholdd-raw-swa-{}-{}.gguf",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        // Empty GGUF v3 header padded to default alignment.
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&[0; 24]).unwrap();
        (beholdd_format::Gguf::open(&path).unwrap(), path)
    }

    #[test]
    fn window_is_causal_and_bounded_at_the_self_slot() {
        let (gguf, path) = fixture();
        let mut state = RawSequence::new(gguf.checkpoint_id());
        for position in 0..WINDOW + 3 {
            let row = [position as f32 / WINDOW as f32; HEAD_WIDTH];
            let mut out = [0.0; HEAD_WIDTH];
            // All zero query logits plus one zero logit from the sink.
            state.attend(&[0.0; HEAD_WIDTH], &row, 0.0, &mut out);
            let first = (position + 1).saturating_sub(WINDOW);
            let expected = (first..=position).sum::<usize>() as f32
                / (position - first + 2) as f32
                / WINDOW as f32;
            assert!((out[0] - expected).abs() < 1e-6, "position {position}");
            assert_eq!(state.position(), position);
            state.commit(row);
            assert_eq!(state.cached_rows(), (position + 1).min(WINDOW));
        }
        fs::remove_file(path).unwrap();
    }
}
