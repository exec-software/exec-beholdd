use super::*;

#[test]
fn generation_caps_the_evaluated_sequence_and_counts_every_cache() -> Result<()> {
    for profile in [Profile::Base, Profile::ReasoningPlus] {
        let n = profile.context();
        assert_eq!(profile.capacity(n, 1)?, n);
        assert_eq!(profile.capacity(1, n)?, n);
        for (prompt, limit) in [(n, 2), (0, 1), (1, 0), (usize::MAX, 2)] {
            assert!(profile.capacity(prompt, limit).is_err());
        }
        assert_eq!(forecast(n) - forecast(n - 1), 409_600 + 12);
        assert!(forecast(n) > 409_600 * n as u64);
    }
    Ok(())
}

#[test]
fn fused_gate_precedes_up_and_greedy_ties_choose_the_lower_id() -> Result<()> {
    let mut projection = vec![0.; 2 * FFN];
    projection[0] = -2.;
    projection[FFN] = 3.;
    projection[FFN - 1] = 1.;
    projection[2 * FFN - 1] = -5.;
    let result = activate(&mut projection)?;
    assert_eq!(result.len(), FFN);
    assert!((result[0] + 6. / (1. + 2_f32.exp())).abs() < 1e-6);
    assert!((result[FFN - 1] + 5. / (1. + (-1_f32).exp())).abs() < 1e-6);
    assert!(activate(&mut projection[1..]).is_err());

    let mut logits = vec![-2.; VOCAB];
    logits[10] = 1.;
    logits[100] = 1.;
    assert_eq!(greedy(&logits)?, 10);
    logits[VOCAB - 1] = f32::NAN;
    assert!(greedy(&logits).is_err());
    Ok(())
}

#[test]
fn fused_qkv_and_split_half_gqa_match_two_position_oracle() -> Result<()> {
    let mut cache = Cache::new(2)?;
    let mut prefix = vec![0.; WIDTH + 2 * KV];
    // Every query group reads one distinct KV head. Put the old key in
    // coordinate 64 so only a split-half rotation will see that coordinate.
    for h in 0..KV_HEADS {
        prefix[WIDTH + h * HEAD + HEAD / 2] = 2.;
        prefix[WIDTH + KV + h * HEAD] = (h + 1) as f32;
    }
    let first = cache.attend(&mut prefix, 0, &Rotary::new(Profile::Base, 0))?;
    let mut next = vec![0.; WIDTH + 2 * KV];
    for h in 0..HEADS {
        next[h * HEAD] = 3.;
    }
    let second = cache.attend(&mut next, 1, &Rotary::new(Profile::Base, 1))?;
    let score = 6. * 1_f64.sin() / (HEAD as f64).sqrt();
    let old_probability = 1. / (1. + (-score).exp());
    for h in 0..HEADS {
        let value = (h / 4 + 1) as f32;
        assert_eq!(first[h * HEAD], value);
        assert!((second[h * HEAD] - value * old_probability as f32).abs() < 2e-6);
        assert_eq!(second[h * HEAD + HEAD / 2], 0.);
    }
    assert_eq!(cache.keys.len(), 2 * KV);
    assert!(cache
        .attend(&mut next, 2, &Rotary::new(Profile::Base, 2))
        .is_err());
    Ok(())
}

#[test]
fn rotary_tables_follow_each_exports_frequency_base() {
    for (profile, theta) in [
        (Profile::Base, 250_000_f64),
        (Profile::ReasoningPlus, 500_000_f64),
    ] {
        let rotary = Rotary::new(profile, 17);
        let phase = 17. / theta.sqrt();
        assert_eq!(rotary.sin[HEAD / 4], phase.sin() as f32);
        assert_eq!(rotary.cos[HEAD / 4], phase.cos() as f32);
    }
}

#[test]
#[ignore = "set BEHOLDD_PHI4_MODEL to one supported 14B GGUF, metadata only"]
fn real_phi4_profile_binds_and_cancels_before_weight_reads() -> Result<()> {
    use beholdd_format::Gguf;
    use beholdd_memory::ResidentSource;
    let gguf = Gguf::open_single(
        std::env::var_os("BEHOLDD_PHI4_MODEL").context("set BEHOLDD_PHI4_MODEL")?,
    )?;
    let model = Phi4Model::load(&gguf)?;
    let source = ResidentSource::new(&gguf);
    assert_eq!(model.checkpoint_id(), source.checkpoint_id());
    assert!(model
        .generate_buffer_bytes(model.context_length(), 2)
        .is_err());
    for (id, message) in [(VOCAB as u32, "outside vocabulary"), (0, "cancelled")] {
        let err = model
            .generate_greedy_controlled(
                &source,
                &[id],
                1,
                &[100_265],
                || anyhow::bail!("cancelled"),
                |_| panic!("unexpected token"),
            )
            .unwrap_err();
        assert!(err.to_string().contains(message), "{err:#}");
    }
    Ok(())
}
