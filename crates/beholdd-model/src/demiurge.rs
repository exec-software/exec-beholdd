//! Native CPU inference for the grouped, weighted Demiurge byte model.
//!
//! Weights follow the tied-embedding, four-block MoEoE storage layout.
//! The caller owns archive authentication, storage extraction and UTF-8 output.

use anyhow::{ensure, Context, Result};
use beholdd_kernel::vecops::{rmsnorm, rope_apply_split_half, softmax, swiglu};

const WIDTH: usize = 256;
const VOCAB: usize = 256;
const LAYERS: usize = 4;
const HEAD: usize = 64;
const SLOTS: usize = 4;
const FACTORS: usize = 4;
const CHANNELS: usize = WIDTH / SLOTS;
const EXPERT: usize = WIDTH * CHANNELS;
const BANK: usize = SLOTS * FACTORS * EXPERT;
/// Maximum byte context and per-request output bound.
pub const WINDOW: usize = 512;
const EPSILON: f32 = 1e-6;

type Hidden = [f32; WIDTH];
type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

/// A verified model's immutable FP32 weights. There is no shared request state.
pub struct Demiurge {
    embedding: Vec<f32>,
    blocks: Vec<Block>,
    final_norm: Vec<f32>,
}

struct Block {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qkv: Vec<f32>,
    output: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    routers: [Vec<f32>; SLOTS],
}

impl Demiurge {
    /// Bind the 46 independent storages in the grouped weighted checkpoint.
    /// The vocabulary projection shares storage zero with the byte embedding.
    pub fn from_storages(storages: Vec<Vec<f32>>) -> Result<Self> {
        ensure!(
            storages.len() == 2 + LAYERS * (7 + SLOTS),
            "unexpected Demiurge storage count"
        );
        let mut tensors = storages.into_iter().enumerate();
        let mut take = |size| -> Result<Vec<f32>> {
            let (index, data) = tensors.next().context("missing Demiurge storage")?;
            ensure!(
                data.len() == size,
                "unexpected size for Demiurge storage {index}"
            );
            ensure!(
                data.iter().all(|v| v.is_finite()),
                "nonfinite Demiurge storage {index}"
            );
            Ok(data)
        };
        let embedding = take(VOCAB * WIDTH)?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let router_size = FACTORS * WIDTH;
            blocks.push(Block {
                n1: take(WIDTH)?,
                n2: take(WIDTH)?,
                qkv: take(3 * WIDTH * WIDTH)?,
                output: take(WIDTH * WIDTH)?,
                gate: take(BANK)?,
                up: take(BANK)?,
                down: take(BANK)?,
                routers: [
                    take(router_size)?,
                    take(router_size)?,
                    take(router_size)?,
                    take(router_size)?,
                ],
            });
        }
        Ok(Self {
            embedding,
            blocks,
            final_norm: take(WIDTH)?,
        })
    }

    /// Greedily continue a nonempty byte prompt. The visible context and
    /// output budget are each bounded to 512 bytes. Callback errors stop the
    /// request immediately and its private attention state is discarded.
    pub fn generate(
        &self,
        prompt: &[u8],
        max_new_bytes: usize,
        control: &mut Control<'_>,
        emit: &mut (dyn FnMut(u8) -> Result<()> + Send),
    ) -> Result<()> {
        ensure!(!prompt.is_empty(), "empty Demiurge prompt");
        ensure!(
            (1..=WINDOW).contains(&max_new_bytes),
            "invalid Demiurge output budget"
        );
        control()?;
        let prefix = &prompt[prompt.len().saturating_sub(WINDOW)..];
        let mut history = Vec::with_capacity(prefix.len() + max_new_bytes);
        history.extend_from_slice(prefix);
        let mut state = State::new((prefix.len() + max_new_bytes - 1).min(WINDOW));
        let mut hidden = [0.0; WIDTH];
        for _ in 0..max_new_bytes {
            for &byte in state.pending(&history) {
                control()?;
                let start = usize::from(byte) * WIDTH;
                hidden.copy_from_slice(&self.embedding[start..start + WIDTH]);
                let rotation = Rotation::new(state.cache[0].len());
                for (block, cache) in self.blocks.iter().zip(&mut state.cache) {
                    control()?;
                    block.advance(&mut hidden, &rotation, cache)?;
                }
            }
            control()?;
            let mut normalized = [0.0; WIDTH];
            rmsnorm(&mut normalized, &hidden, Some(&self.final_norm), EPSILON);
            let mut logits = [0.0; VOCAB];
            project(&self.embedding, &normalized, &mut logits);
            ensure!(finite(&logits), "nonfinite Demiurge logits");
            let byte = argmax(&logits) as u8;
            control()?;
            emit(byte)?;
            history.push(byte);
        }
        Ok(())
    }
}

struct KeyValue {
    key: Hidden,
    value: Hidden,
}

struct State {
    cache: [Vec<KeyValue>; LAYERS],
}

impl State {
    fn new(capacity: usize) -> Self {
        Self {
            cache: std::array::from_fn(|_| Vec::with_capacity(capacity)),
        }
    }

    fn pending<'a>(&mut self, history: &'a [u8]) -> &'a [u8] {
        // Once the oldest byte leaves the window, every remaining hidden
        // state may depend on it. Recompute the new prefix from position zero.
        if self.cache[0].len() == WINDOW {
            for layer in &mut self.cache {
                layer.clear();
            }
        }
        let window = &history[history.len().saturating_sub(WINDOW)..];
        &window[self.cache[0].len()..]
    }
}

struct Rotation {
    cos: [f32; HEAD / 2],
    sin: [f32; HEAD / 2],
}

impl Rotation {
    fn new(position: usize) -> Self {
        let mut cos = [0.0; HEAD / 2];
        let mut sin = [0.0; HEAD / 2];
        for i in 0..HEAD / 2 {
            let frequency = 10000.0f32.powf(-(i as f32) / (HEAD / 2) as f32);
            (sin[i], cos[i]) = (position as f32 * frequency).sin_cos();
        }
        Self { cos, sin }
    }
}

impl Block {
    fn advance(
        &self,
        hidden: &mut Hidden,
        rotation: &Rotation,
        cache: &mut Vec<KeyValue>,
    ) -> Result<()> {
        let mut normalized = [0.0; WIDTH];
        rmsnorm(&mut normalized, hidden, Some(&self.n1), EPSILON);
        let mut qkv = [0.0; 3 * WIDTH];
        project(&self.qkv, &normalized, &mut qkv);
        ensure!(finite(&qkv), "nonfinite Demiurge QKV projection");
        for head in qkv[..2 * WIDTH].chunks_exact_mut(HEAD) {
            rope_apply_split_half(head, &rotation.cos, &rotation.sin, false);
        }
        let mut kv = KeyValue {
            key: [0.0; WIDTH],
            value: [0.0; WIDTH],
        };
        kv.key.copy_from_slice(&qkv[WIDTH..2 * WIDTH]);
        kv.value.copy_from_slice(&qkv[2 * WIDTH..]);
        cache.push(kv);
        let context = attend(&qkv[..WIDTH], cache)?;
        let mut residual = [0.0; WIDTH];
        project(&self.output, &context, &mut residual);
        add_scaled(hidden, &residual, 1.0);
        rmsnorm(&mut normalized, hidden, Some(&self.n2), EPSILON);
        let routes = route(&self.routers, &normalized)?;
        // Each slot selects one coherent gate/up/down expert. Accumulate
        // their weighted sum before adding the second residual.
        residual.fill(0.0);
        let mut gate = [0.0; CHANNELS];
        let mut up = [0.0; CHANNELS];
        let mut down = [0.0; WIDTH];
        for (expert, coefficient) in routes {
            let range = expert * EXPERT..(expert + 1) * EXPERT;
            project(&self.gate[range.clone()], &normalized, &mut gate);
            project(&self.up[range.clone()], &normalized, &mut up);
            swiglu(&mut gate, &up, 0.0);
            project(&self.down[range], &gate, &mut down);
            add_scaled(&mut residual, &down, coefficient);
        }
        add_scaled(hidden, &residual, 1.0);
        ensure!(finite(hidden), "nonfinite Demiurge hidden state");
        Ok(())
    }
}

fn attend(query: &[f32], cache: &[KeyValue]) -> Result<Hidden> {
    let mut context = [0.0; WIDTH];
    let mut scratch = [0.0; WINDOW];
    let scores = &mut scratch[..cache.len()];
    for start in (0..WIDTH).step_by(HEAD) {
        let head = start..start + HEAD;
        for (score, kv) in scores.iter_mut().zip(cache) {
            *score = dot(&query[head.clone()], &kv.key[head.clone()]) / (HEAD as f32).sqrt();
        }
        ensure!(finite(scores), "nonfinite Demiurge attention scores");
        softmax(scores);
        for (&score, kv) in scores.iter().zip(cache) {
            add_scaled(&mut context[head.clone()], &kv.value[head.clone()], score);
        }
    }
    Ok(context)
}

fn route(routers: &[Vec<f32>; SLOTS], hidden: &Hidden) -> Result<[(usize, f32); SLOTS]> {
    let mut routes = [(0, 0.0); SLOTS];
    let mut total = 0.0;
    for (slot, router) in routers.iter().enumerate() {
        let mut probabilities = [0.0; FACTORS];
        project(router, hidden, &mut probabilities);
        ensure!(finite(&probabilities), "nonfinite Demiurge router logits");
        softmax(&mut probabilities);
        let winner = argmax(&probabilities);
        let score = probabilities[winner];
        routes[slot] = (slot * FACTORS + winner, score);
        total += score;
    }
    for (_, coefficient) in &mut routes {
        *coefficient = SLOTS as f32 * *coefficient / total;
    }
    Ok(routes)
}

#[inline]
fn finite(row: &[f32]) -> bool {
    row.iter().all(|v| v.is_finite())
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i;
        }
    }
    best
}

fn add_scaled(output: &mut [f32], x: &[f32], scale: f32) {
    for (target, value) in output.iter_mut().zip(x) {
        *target += value * scale;
    }
}

// The only inner dimensions here are 64 and 256. Independent lanes let the
// compiler vectorize each reduction while fixing its summation order.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 8, 0);
    let mut sums = [0.0; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.into_iter().sum()
}

fn project(weight: &[f32], input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(weight.len(), input.len() * output.len());
    for (row, y) in weight.chunks_exact(input.len()).zip(output) {
        *y = dot(row, input);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_kv() -> KeyValue {
        KeyValue {
            key: [0.0; WIDTH],
            value: [0.0; WIDTH],
        }
    }

    #[test]
    fn each_slot_uses_its_own_softmax_then_rescales_the_four_winners() {
        let mut routers: [Vec<f32>; SLOTS] = std::array::from_fn(|_| vec![0.0; WIDTH * FACTORS]);
        let mut hidden = [0.0; WIDTH];
        hidden[5] = 1.0;
        for (slot, (winner, weight)) in [(1, 3.0f32), (3, 9.0), (2, 5.0), (0, 2.0)]
            .into_iter()
            .enumerate()
        {
            routers[slot][winner * WIDTH + 5] = weight.ln();
        }
        let routes = route(&routers, &hidden).unwrap();
        assert_eq!(routes.map(|(id, _)| id), [1, 7, 10, 12]);
        let total = 0.5 + 0.75 + 0.625 + 0.4;
        for ((_, coefficient), score) in routes.into_iter().zip([0.5, 0.75, 0.625, 0.4]) {
            assert!((coefficient - 4.0 * score / total).abs() < 1e-6);
        }
        assert!((routes.iter().map(|r| r.1).sum::<f32>() - 4.0).abs() < 1e-6);
        routers[0][5] = f32::INFINITY;
        assert!(route(&routers, &hidden).is_err());
    }

    #[test]
    fn attention_scales_each_head_and_includes_the_current_position() {
        let mut cache = [blank_kv(), blank_kv()];
        let mut query = [0.0; WIDTH];
        query[0] = 8.0;
        cache[1].key[0] = 3.0f32.ln();
        cache[0].value[0] = 4.0;
        cache[1].value[0] = 8.0;
        cache[1].value[HEAD] = 6.0;
        let context = attend(&query, &cache).unwrap();
        assert!((context[0] - 7.0).abs() < 1e-5);
        assert_eq!(context[HEAD], 3.0);
        assert_eq!(context[2 * HEAD], 0.0);
        let rotation = Rotation::new(1);
        assert_eq!(rotation.cos[0], 1.0f32.cos());
        assert!((rotation.sin[HEAD / 4] - 0.01f32.sin()).abs() < 1e-7);
    }

    #[test]
    fn rollover_discards_every_layer_and_replays_only_the_visible_prefix() {
        let mut state = State::new(WINDOW);
        let history: Vec<_> = (0..WINDOW + 2).map(|i| i as u8).collect();
        assert_eq!(state.pending(&history[..2]), &history[..2]);
        for layer in &mut state.cache {
            layer.resize_with(WINDOW - 1, blank_kv);
        }
        assert_eq!(state.pending(&history[..WINDOW]), &[255]);
        for start in [1, 2] {
            for layer in &mut state.cache {
                layer.resize_with(WINDOW, blank_kv);
            }
            let end = start + WINDOW;
            assert_eq!(state.pending(&history[..end]), &history[start..end]);
            assert!(state.cache.iter().all(Vec::is_empty));
        }
    }

    #[test]
    fn invalid_storage_count_extent_and_floats_are_rejected() {
        assert!(Demiurge::from_storages(vec![]).is_err());
        let mut tensors = vec![vec![]; 46];
        tensors[0] = vec![1.0; WIDTH * VOCAB - 1];
        let error = Demiurge::from_storages(tensors.clone()).err().unwrap();
        assert!(error.to_string().contains("size for Demiurge storage 0"));
        tensors[0].push(f32::NAN);
        let error = Demiurge::from_storages(tensors).err().unwrap();
        assert!(error.to_string().contains("nonfinite Demiurge storage 0"));
    }

    fn fixture() -> Demiurge {
        let mut embeddings = vec![0.0; WIDTH * VOCAB];
        embeddings[WIDTH] = 1.0;
        embeddings[2 * WIDTH + 1] = 1.0;
        let mut tensors = vec![embeddings];
        for _ in 0..LAYERS {
            tensors.push(vec![1.0; WIDTH]);
            tensors.push(vec![1.0; WIDTH]);
            tensors.push(vec![0.0; 3 * WIDTH * WIDTH]);
            tensors.push(vec![0.0; WIDTH * WIDTH]);
            tensors.extend((0..3).map(|_| vec![0.0; BANK]));
            tensors.extend((0..SLOTS).map(|_| vec![0.0; FACTORS * WIDTH]));
        }
        tensors.push(vec![1.0; WIDTH]);
        // Layer zero averages the first normalized feature across all bytes.
        // A preceding byte 1 flips a byte 2 prediction to 1.
        tensors[3][2 * WIDTH * WIDTH] = 1.0;
        tensors[4][0] = 1.0;
        Demiurge::from_storages(tensors).unwrap()
    }

    #[test]
    fn requests_are_isolated_and_stop_on_control_or_sink_failure() {
        let model = fixture();
        let mut bytes = Vec::new();
        let mut record = |b| {
            bytes.push(b);
            Ok(())
        };
        assert!(model.generate(&[], 1, &mut || Ok(()), &mut record).is_err());
        assert!(model
            .generate(&[1], 0, &mut || Ok(()), &mut record)
            .is_err());
        assert!(model
            .generate(&[1], WINDOW + 1, &mut || Ok(()), &mut record)
            .is_err());
        let mut polls = 0;
        let error = model
            .generate(
                &[1, 2],
                2,
                &mut || {
                    polls += 1;
                    ensure!(polls < 4, "cancelled after the first block");
                    Ok(())
                },
                &mut record,
            )
            .unwrap_err();
        assert_eq!(error.to_string(), "cancelled after the first block");
        assert!(bytes.is_empty());
        let error = model
            .generate(&[1, 2], 2, &mut || Ok(()), &mut |byte| {
                bytes.push(byte);
                anyhow::bail!("disconnected")
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "disconnected");
        assert_eq!(bytes, [1]);
        model
            .generate(&[2], 2, &mut || Ok(()), &mut |byte| {
                bytes.push(byte);
                Ok(())
            })
            .unwrap();
        assert_eq!(bytes, [1, 2, 2]);
        assert_eq!(argmax(&[0.0, 1.0, 1.0]), 1);
    }
}
