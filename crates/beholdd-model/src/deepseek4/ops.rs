//! CPU reference selection for DeepSeek V4 Flash.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::{ensure, Result};

use super::{EXPERT_COUNT, INDEX_TOP_K, ROUTED_SCALE, ROUTES};

/// Hash-routed layers use a row of token-indexed experts. Later layers
/// add the correction bias for ranking and retain each unbiased weight.
pub enum Routing<'a> {
    /// Six expert IDs read from the token's i32 hash table row.
    TokenHash([i32; ROUTES]),
    /// One correction bias score for each routed expert.
    Learned(&'a [f32; EXPERT_COUNT]),
}

/// Select and weight the six routed experts for one token's projected logits.
///
/// Weights are square-root softplus scores normalized with the compatibility
/// graph's denominator floor. They include the 1.5 routed output scale.
/// The shared expert contributes separately at unit weight.
pub fn route_experts(
    logits: &[f32; EXPERT_COUNT],
    routing: Routing<'_>,
) -> Result<[(usize, f32); ROUTES]> {
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "non-finite DeepSeek V4 router logits"
    );
    let score = |value: f32| (value.max(0.0) + (-value.abs()).exp().ln_1p()).sqrt();
    let mut experts = [(0, 0.0); ROUTES];
    match routing {
        Routing::TokenHash(ids) => {
            for (i, id) in ids.into_iter().enumerate() {
                ensure!(
                    (0..EXPERT_COUNT as i32).contains(&id) && !ids[..i].contains(&id),
                    "invalid or repeated DeepSeek V4 hash expert ID {id}"
                );
                experts[i] = (id as usize, score(logits[id as usize]));
            }
        }
        Routing::Learned(bias) => {
            ensure!(
                bias.iter().all(|value| value.is_finite()),
                "non-finite DeepSeek V4 routing bias"
            );
            let values = logits.map(score);
            let mut ranking: [(usize, f32); EXPERT_COUNT] =
                std::array::from_fn(|id| (id, values[id] + bias[id]));
            let compare = |left: &(usize, f32), right: &(usize, f32)| {
                right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
            };
            let (selected, _, _) = ranking.select_nth_unstable_by(ROUTES, compare);
            selected.sort_unstable_by(compare);
            for (out, &(id, _)) in experts.iter_mut().zip(selected.iter()) {
                *out = (id, values[id]);
            }
        }
    }
    let total = experts
        .iter()
        .map(|&(_, weight)| weight)
        .sum::<f32>()
        .max(2.0_f32.powi(-14));
    for (_, weight) in &mut experts {
        *weight = *weight / total * ROUTED_SCALE;
    }
    Ok(experts)
}

#[derive(Clone, Copy)]
struct Indexed {
    row: usize,
    score: f32,
}

impl Ord for Indexed {
    // Put the least desirable candidate at the heap root.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(self.row.cmp(&other.row))
    }
}
impl PartialOrd for Indexed {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Indexed {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Indexed {}

/// Return up to 512 compressed rows for sparse attention.
///
/// The caller supplies learned indexer scores and the number of causally
/// visible compressed rows. The unseen suffix never participates. Candidate
/// storage is bounded at 512 even for a million-token context.
pub fn select_indexed_rows(scores: &[f32], visible_rows: usize) -> Result<Vec<usize>> {
    let visible = scores
        .get(..visible_rows)
        .ok_or_else(|| anyhow::anyhow!("indexer visibility exceeds score table"))?;
    let mut heap = BinaryHeap::with_capacity(INDEX_TOP_K.min(visible.len()));
    for (row, &score) in visible.iter().enumerate() {
        ensure!(
            score.is_finite(),
            "non-finite DeepSeek V4 indexer score at row {row}"
        );
        let candidate = Indexed { row, score };
        if heap.len() < INDEX_TOP_K {
            heap.push(candidate);
        } else if let Some(mut worst) = heap.peek_mut() {
            if candidate < *worst {
                *worst = candidate;
            }
        }
    }
    Ok(heap
        .into_sorted_vec()
        .into_iter()
        .map(|entry| entry.row)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_routes_keep_the_token_row_order_and_match_independent_weights() {
        let mut logits = [0.0; EXPERT_COUNT];
        let ids = [30, 23, 64, 2, 90, 7];
        for (id, logit) in ids.into_iter().zip([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]) {
            logits[id as usize] = logit;
        }
        let routes = route_experts(&logits, Routing::TokenHash(ids)).unwrap();
        let raw = [-1.0f64, 0.0, 1.0, 2.0, 3.0, 4.0].map(|value| (1.0 + value.exp()).ln().sqrt());
        let total = raw.iter().sum::<f64>();
        for ((id, weight), (expected, raw)) in routes.into_iter().zip(ids.into_iter().zip(raw)) {
            assert_eq!(id, expected as usize);
            assert!((f64::from(weight) - (raw / total * 1.5)).abs() < 1e-7);
        }
        assert!(route_experts(&logits, Routing::TokenHash([0; ROUTES])).is_err());
        assert!(route_experts(&logits, Routing::TokenHash([-1, 2, 3, 4, 5, 6])).is_err());
    }

    #[test]
    fn correction_bias_selects_but_does_not_weight_the_expert() {
        let mut bias = [0.0; EXPERT_COUNT];
        bias[19] = 0.25;
        bias[3] = -0.25;
        let routes = route_experts(&[0.0; EXPERT_COUNT], Routing::Learned(&bias)).unwrap();
        let expected = [19, 0, 1, 2, 4, 5];
        for ((id, weight), expected) in routes.into_iter().zip(expected) {
            assert_eq!(id, expected);
            assert!((weight - 0.25).abs() < 2e-7);
        }
    }

    #[test]
    fn indexed_selection_is_bounded_causal_and_matches_sorting() {
        let visible = 9_982;
        let mut scores: Vec<f32> = (0..visible).map(|i| (i * 293 % 181) as f32).collect();
        scores.extend([f32::MAX, f32::NAN]);
        let mut expected: Vec<usize> = (0..visible).collect();
        expected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        expected.truncate(INDEX_TOP_K);
        assert_eq!(select_indexed_rows(&scores, visible).unwrap(), expected);
        assert!(select_indexed_rows(&scores, scores.len()).is_err());
        assert!(select_indexed_rows(&scores, scores.len() + 1).is_err());
        assert_eq!(
            select_indexed_rows(&scores, 0).unwrap(),
            Vec::<usize>::new()
        );
    }
}
