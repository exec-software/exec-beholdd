//! Hardware-free staged arithmetic model, not an emulator or live GPU evidence.
//!
//! The model rounds each arithmetic stage to f32, models SFU denormal flushing,
//! and perturbs normal SFU outputs by -1/0/+1 representable values. This catches
//! algorithmic range/clamp regressions independently of the exact-byte ISA tests.
//! It cannot establish hardware rounding, exceptional-value behavior or a global
//! numerical error bound. Qualification of the finite live fixtures is separate.

fn flush_subnormal(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

fn sfu_round(value: f64, ulps: i32) -> f32 {
    let rounded = flush_subnormal(value as f32);
    if rounded.is_normal() {
        let adjusted = f32::from_bits(rounded.to_bits().checked_add_signed(ulps).unwrap());
        flush_subnormal(adjusted)
    } else {
        rounded
    }
}

fn staged_swiglu(gate: f32, up: f32, limit: f32, ulps: [i32; 2], rescale: bool) -> f32 {
    // Match the assembly's ordered select, rather than relying on min/max NaN rules.
    let clamped_gate = if limit > 0.0 && gate.partial_cmp(&limit) != Some(std::cmp::Ordering::Less)
    {
        limit
    } else {
        gate
    };
    let lower_up = if limit > 0.0 && up < -limit {
        -limit
    } else {
        up
    };
    let clamped_up = if limit > 0.0 && lower_up > limit {
        limit
    } else {
        lower_up
    };
    let exponent = clamped_gate * f32::from_bits(0xbfb8aa3b);
    let exponential = sfu_round(f64::from(flush_subnormal(exponent)).exp2(), ulps[0]);
    let denominator = 1.0 + exponential;
    let factor = if rescale && denominator > f32::from_bits(0x6f800000) {
        f32::from_bits(0x2f800000)
    } else {
        1.0
    };
    let reciprocal = sfu_round(
        1.0 / f64::from(flush_subnormal(denominator * factor)),
        ulps[1],
    );
    let quotient = (clamped_gate * reciprocal) * factor;
    quotient * clamped_up
}

fn reference_f64(gate: f32, up: f32, limit: f32) -> f64 {
    let clamped_gate = if limit > 0.0 { gate.min(limit) } else { gate };
    let clamped_up = if limit > 0.0 {
        up.clamp(-limit, limit)
    } else {
        up
    };
    let gate64 = f64::from(clamped_gate);
    (gate64 / (1.0 + (-gate64).exp())) * f64::from(clamped_up)
}

#[test]
fn staged_swiglu_moderate_finite_grid_has_explicit_tolerance() {
    for quarter in -80..=80 {
        let gate = quarter as f32 * 0.25;
        for up in [-20.0, -1.0, -0.0, 0.0, 0.25, 3.0, 20.0] {
            for limit in [0.0, 0.5, 2.0, 10.0, 20.0] {
                let reference = reference_f64(gate, up, limit);
                for exp_error in -1..=1 {
                    for rcp_error in -1..=1 {
                        let actual =
                            f64::from(staged_swiglu(gate, up, limit, [exp_error, rcp_error], true));
                        let tolerance = 2e-5 + 2e-5 * reference.abs();
                        assert!(
                            (actual - reference).abs() <= tolerance,
                            "gate={gate} up={up} limit={limit}: {actual} vs {reference}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn reciprocal_rescaling_preserves_large_up_times_small_negative_silu() {
    for gate in [-87.5_f32, -88.0, -88.5] {
        let up = 1e38_f32;
        let reference = f64::from(gate / (1.0 + (-gate).exp()) * up);
        assert_ne!(reference, 0.0);
        assert_eq!(staged_swiglu(gate, up, 0.0, [0, 0], false), -0.0);
        for exp_error in -1..=1 {
            for rcp_error in -1..=1 {
                let actual = f64::from(staged_swiglu(gate, up, 0.0, [exp_error, rcp_error], true));
                assert!((actual - reference).abs() <= 2e-5 * reference.abs());
            }
        }
    }
}

#[test]
fn staged_overflow_boundary_matches_f32_reference_classification() {
    // Adjacent f32 inputs straddle exp overflow. This is a staged model check,
    // not qualification of the physical SFU's overflow threshold or error bound.
    for magnitude in [
        f32::from_bits(0x42b17217),
        f32::from_bits(0x42b17218),
        f32::from_bits(0x42b17219),
    ] {
        let gate = -magnitude;
        let up = 1e38_f32;
        let expected = gate / (1.0 + magnitude.exp()) * up;
        let actual = staged_swiglu(gate, up, 0.0, [0, 0], true);
        assert_eq!(actual == 0.0, expected == 0.0, "gate={gate}");
        assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
        if expected != 0.0 {
            assert!((actual - expected).abs() <= 2e-5 * expected.abs());
        }
    }
}

#[test]
fn ordered_clamps_preserve_asymmetry_and_special_value_classification() {
    let below_limit = staged_swiglu(-4.0, 3.0, 2.0, [0, 0], true);
    let symmetric_wrong = staged_swiglu(-2.0, 3.0, 2.0, [0, 0], true);
    assert!((below_limit - reference_f64(-4.0, 3.0, 2.0) as f32).abs() < 2e-5);
    assert!((below_limit - symmetric_wrong).abs() > 0.1);
    assert_eq!(
        staged_swiglu(f32::NAN, 1.0, 2.0, [0, 0], true),
        staged_swiglu(2.0, 1.0, 2.0, [0, 0], true)
    );
    assert!(staged_swiglu(1.0, f32::NAN, 2.0, [0, 0], true).is_nan());
    assert!(staged_swiglu(f32::NAN, 1.0, 0.0, [0, 0], true).is_nan());
    assert!(staged_swiglu(f32::NEG_INFINITY, 1.0, 0.0, [0, 0], true).is_nan());
    assert_eq!(
        staged_swiglu(f32::INFINITY, 1.0, 0.0, [0, 0], true),
        f32::INFINITY
    );
    assert_eq!(
        staged_swiglu(-0.0, 1.0, 0.0, [0, 0], true).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        staged_swiglu(0.0, -1.0, 0.0, [0, 0], true).to_bits(),
        (-0.0_f32).to_bits()
    );
    for limit in [-1.0, 0.0] {
        assert_eq!(
            staged_swiglu(1.0, 1.0, limit, [0, 0], true),
            staged_swiglu(1.0, 1.0, 0.0, [0, 0], true)
        );
    }
}

#[test]
fn scaled_add_contract_is_not_a_fused_multiply_add() {
    let scale = f32::from_bits(0x3f800001);
    let input = f32::from_bits(0x3f7ffffe);
    let old_output = -1.0_f32;
    let product = scale * input;
    let staged = old_output + product;
    assert_eq!(staged, 0.0);
    assert_ne!(scale.mul_add(input, old_output), staged);
}
