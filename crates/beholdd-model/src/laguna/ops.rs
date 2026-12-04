//! Reference operations specific to the Laguna S 2.1 graph.

use anyhow::{ensure, Result};

use super::{ACTIVE_EXPERTS, EXPERTS, ROUTED_SCALE};

/// Pick routed experts from one projected router row.
///
/// Correction bias affects the top-k order only. Contributions use the
/// unbiased sigmoid scores and follow llama.cpp's normalization floor.
/// Returned weights already include the scale for routed outputs. Sum the
/// shared expert output separately at unit weight.
pub fn route_experts(
    logits: &[f32; EXPERTS],
    correction_bias: &[f32; EXPERTS],
) -> Result<[(usize, f32); ACTIVE_EXPERTS]> {
    let mut ranking = [(0, 0.0); EXPERTS];
    let mut unbiased = [0.0; EXPERTS];
    for (expert, (&logit, &bias)) in logits.iter().zip(correction_bias).enumerate() {
        ensure!(
            logit.is_finite() && bias.is_finite(),
            "non-finite Laguna router value for expert {expert}"
        );
        let score = 1.0 / (1.0 + (-logit).exp());
        unbiased[expert] = score;
        ranking[expert] = (expert, score + bias);
    }
    let by_score = |left: &(usize, f32), right: &(usize, f32)| {
        right.1.total_cmp(&left.1).then(left.0.cmp(&right.0))
    };
    let (selected, _, _) = ranking.select_nth_unstable_by(ACTIVE_EXPERTS, by_score);
    selected.sort_unstable_by(by_score);
    // The compatibility runtime clamps the denominator to the smallest
    // normal f16 value, even though these reference weights are f32.
    let denominator = selected
        .iter()
        .map(|&(expert, _)| unbiased[expert])
        .sum::<f32>()
        .max(2.0_f32.powi(-14));
    Ok(std::array::from_fn(|index| {
        let expert = selected[index].0;
        (expert, unbiased[expert] / denominator * ROUTED_SCALE)
    }))
}

/// Apply Laguna's per-head softplus output gate before the output projection.
///
/// `attention` contains one token's attention outputs in head order, with
/// `values_per_head` consecutive values for every entry in `gate_logits`.
pub fn gate_attention(
    attention: &mut [f32],
    gate_logits: &[f32],
    values_per_head: usize,
) -> Result<()> {
    ensure!(
        values_per_head > 0
            && gate_logits.len().checked_mul(values_per_head) == Some(attention.len()),
        "Laguna attention gate shape differs from the head layout"
    );
    ensure!(
        gate_logits
            .iter()
            .chain(attention.iter())
            .all(|value| value.is_finite()),
        "non-finite Laguna attention gate input"
    );
    for (values, &logit) in attention.chunks_exact_mut(values_per_head).zip(gate_logits) {
        // Stable at both ends of the exponent range.
        let gate = logit.max(0.0) + (-logit.abs()).exp().ln_1p();
        for value in values {
            *value *= gate;
        }
    }
    ensure!(
        attention.iter().all(|value| value.is_finite()),
        "Laguna attention gate overflowed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_agrees_with_independent_sigmoid_and_bias_fixture() {
        let logits = std::array::from_fn(|i| {
            ((i as f64 * 1.731).sin() * 7.0 + (i as f64 * 0.07).cos()) as f32
        });
        let bias = std::array::from_fn(|i| ((i as f64 * 0.942).cos() * 0.22) as f32);
        let selected = route_experts(&logits, &bias).unwrap();
        let expected = [
            (240, 0.248_866_63),
            (200, 0.248_598_2),
            (193, 0.251_913_55),
            (73, 0.250_333_8),
            (153, 0.251_087_2),
            (113, 0.250_655_62),
            (233, 0.251_368_25),
            (160, 0.245_223_54),
            (74, 0.250_557_07),
            (26, 0.251_396_12),
        ];
        for ((id, weight), (expected_id, expected_weight)) in selected.into_iter().zip(expected) {
            assert_eq!(id, expected_id);
            assert!((weight - expected_weight).abs() < 2e-7);
        }
    }

    #[test]
    fn router_handles_saturated_logits_and_ties() {
        let selected = route_experts(&[-100.0; EXPERTS], &[0.0; EXPERTS]).unwrap();
        assert_eq!(selected, std::array::from_fn(|id| (id, 0.0)));
        let selected = route_experts(&[100.0; EXPERTS], &[0.0; EXPERTS]).unwrap();
        assert_eq!(selected, std::array::from_fn(|id| (id, 0.25)));
        assert!(route_experts(&[f32::NAN; EXPERTS], &[0.0; EXPERTS]).is_err());
    }

    #[test]
    fn softplus_gates_each_head_before_projection() {
        let mut values = [2.0, -3.0, 4.0, 0.5, 1.0, -1.0];
        gate_attention(&mut values, &[100.0, 0.0, -100.0], 2).unwrap();
        let expected = [
            200.0,
            -300.0,
            4.0 * std::f32::consts::LN_2,
            0.5 * std::f32::consts::LN_2,
        ];
        assert_eq!(values[..4], expected);
        assert!(values[4] >= 0.0 && values[4] < 1e-42);
        assert_eq!(values[4], -values[5]);
        assert!(gate_attention(&mut values, &[0.0], 4).is_err());
    }
}
