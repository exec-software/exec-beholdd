use super::*;

#[test]
fn scoring_ranges_replay_only_at_the_longrope_transition() -> Result<()> {
    for (prompt, limit) in [
        (1, 1),
        (ORIGINAL - 1, 2),
        (ORIGINAL, 2),
        (ORIGINAL - 2, 6),
        (ORIGINAL + 1, 2),
        (CONTEXT, 1),
    ] {
        let capacity = positions(prompt, limit)?;
        let mut emitted = 0;
        let mut count = 0;
        for pass in passes(prompt, capacity) {
            count += 1;
            // Simulate all evaluated IDs including the replayed prompt and
            // generated prefix. No score can consume an as-yet unissued ID.
            for position in 0..pass.end {
                assert!(position < prompt + emitted);
                if position >= pass.first_score {
                    assert_eq!(position + 1, prompt + emitted);
                    assert_eq!(pass.long, position >= ORIGINAL);
                    emitted += 1;
                }
            }
        }
        assert_eq!(emitted, limit);
        assert_eq!(
            count,
            if prompt <= ORIGINAL && capacity > ORIGINAL {
                2
            } else {
                1
            }
        );
    }
    assert!(positions(0, 1).is_err());
    assert!(positions(1, 0).is_err());
    assert!(positions(CONTEXT, 2).is_err());
    assert!(positions(usize::MAX, 2).is_err());
    assert_eq!(forecast(2) - forecast(1), 262_144 + 12);
    assert!(forecast(CONTEXT) > 32_u64 << 30);
    Ok(())
}

#[test]
fn short_rotation_scales_both_halves_but_preserves_each_tail() -> Result<()> {
    let frequencies = Frequencies::new(&[1.; 48], false)?;
    let mut heads = [0.; 2 * HEAD];
    for head in heads.chunks_exact_mut(HEAD) {
        head[0] = 3.;
        head[48] = 4.;
        head[24] = 1.;
        head[96..].fill(7.);
    }
    frequencies.at(3).apply(&mut heads)?;
    let scale = (1. + 32_f64.ln() / 4096_f64.ln()).sqrt() as f32;
    for head in heads.chunks_exact(HEAD) {
        assert!((head[0] - scale * (3. * 3_f32.cos() - 4. * 3_f32.sin())).abs() < 1e-5);
        assert!((head[48] - scale * (4. * 3_f32.cos() + 3. * 3_f32.sin())).abs() < 1e-5);
        assert!((head[72] - scale * 0.03_f32.sin()).abs() < 1e-6);
        assert_eq!(&head[96..], &[7.; 32]);
    }
    assert!(frequencies.at(0).apply(&mut heads[..HEAD + 1]).is_err());
    assert!(Frequencies::new(&[1.; 47], false).is_err());
    assert!(Frequencies::new(&[0.; 48], false).is_err());
    assert!(Frequencies::new(&[1.; 48], true).is_err());
    Ok(())
}

#[test]
fn long_table_divides_each_frequency_before_scaling() -> Result<()> {
    // Microsoft Phi-4-mini-instruct config.json, rope_scaling.long_factor.
    let mut factors = [
        1.0,
        1.118320672,
        1.250641126,
        1.398617824,
        1.564103225,
        1.74916897,
        1.956131817,
        2.187582649,
        2.446418898,
        2.735880826,
        3.059592084,
        3.421605075,
        3.826451687,
        4.279200023,
        4.785517845,
        5.351743533,
        5.984965424,
        6.693110555,
        7.485043894,
        8.370679318,
        9.36110372,
        10.4687158,
        11.70738129,
        13.09260651,
        14.64173252,
        16.37415215,
        18.31155283,
        20.47818807,
        22.90118105,
        25.61086418,
        28.64115884,
        32.03,
        32.1,
        32.13,
        32.23,
        32.6,
        32.61,
        32.64,
        32.66,
        32.7,
        32.71,
        32.93,
        32.97,
        33.28,
        33.49,
        33.5,
        44.16,
        47.77,
    ]
    .map(|f: f64| f as f32);
    let frequencies = Frequencies::new(&factors, true)?;
    let mut head = [0.; HEAD];
    head[24] = 1.;
    frequencies.at(4096).apply(&mut head)?;
    let angle = 4096_f32 / (100. * factors[24]);
    assert!((head[24] - angle.cos() * rotary::SCALE).abs() < 1e-6);
    assert!((head[72] - angle.sin() * rotary::SCALE).abs() < 1e-6);
    factors.swap(30, 31);
    assert!(Frequencies::new(&factors, true).is_err());
    Ok(())
}

#[test]
fn gqa_uses_three_queries_per_key_and_never_rotates_values() -> Result<()> {
    let mut cache = Cache::new(2)?;
    let frequencies = Frequencies::new(&[1.; 48], false)?;
    for pos in 0..2 {
        let mut qkv = vec![0.; WIDTH + 2 * KV];
        for (i, v) in qkv[WIDTH + KV..].chunks_exact_mut(HEAD).enumerate() {
            v.fill((1 + i + 2 * pos) as f32);
        }
        let y = attend(&mut cache, &mut qkv, pos, &frequencies.at(pos))?;
        for (i, head) in y.chunks_exact(HEAD).enumerate() {
            // With zero queries both causal scores are equal at position one.
            assert!(head.iter().all(|&v| v == (1 + i / 3 + pos) as f32));
        }
        assert!(attend(&mut cache, &mut qkv, pos, &frequencies.at(pos)).is_err());
    }
    Ok(())
}

#[test]
fn greedy_can_select_the_last_tied_embedding_row() -> Result<()> {
    let mut logits = vec![0.; VOCAB];
    logits[VOCAB - 1] = 1.;
    assert_eq!(winner(&logits)?, (VOCAB - 1) as u32);
    logits[200_020] = 1.;
    assert_eq!(winner(&logits)?, 200_020);
    logits[0] = f32::NAN;
    assert!(winner(&logits).is_err());
    Ok(())
}
