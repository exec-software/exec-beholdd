//! A one-layer dense CPU body with a real, two-row Q6_K output head. Only
//! tests can construct this reduced plan. The public 8B binder must refuse it.

use super::*;
use beholdd_memory::WeightRequest;

fn checkpoint() -> Result<Gguf> {
    fn string(dst: &mut Vec<u8>, value: &str) {
        dst.extend((value.len() as u64).to_le_bytes());
        dst.extend(value.as_bytes());
    }
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(14u64.to_le_bytes());
    header.extend(11u64.to_le_bytes());
    string(&mut header, "general.architecture");
    header.extend(8u32.to_le_bytes());
    string(&mut header, "qwen3");
    for (key, value) in [
        ("block_count", 1u32),
        ("embedding_length", 256),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
        ("feed_forward_length", 4),
        ("context_length", 16),
    ] {
        string(&mut header, &format!("qwen3.{key}"));
        header.extend(4u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-6f32),
        ("rope.freq_base", 10000.0),
    ] {
        string(&mut header, &format!("qwen3.{key}"));
        header.extend(6u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    let mut payload = Vec::new();
    for (name, dims) in [
        ("token_embd.weight", &[256u64, 2][..]),
        ("output_norm.weight", &[256]),
        ("output.weight", &[256, 2]),
        ("blk.0.attn_norm.weight", &[256]),
        ("blk.0.attn_q.weight", &[256, 4]),
        ("blk.0.attn_k.weight", &[256, 4]),
        ("blk.0.attn_v.weight", &[256, 4]),
        ("blk.0.attn_q_norm.weight", &[4]),
        ("blk.0.attn_k_norm.weight", &[4]),
        ("blk.0.attn_output.weight", &[4, 256]),
        ("blk.0.ffn_norm.weight", &[256]),
        ("blk.0.ffn_gate.weight", &[256, 4]),
        ("blk.0.ffn_up.weight", &[256, 4]),
        ("blk.0.ffn_down.weight", &[4, 256]),
    ] {
        string(&mut header, name);
        header.extend((dims.len() as u32).to_le_bytes());
        for &dim in dims {
            header.extend(dim.to_le_bytes());
        }
        let head = name == "output.weight";
        header.extend((if head { 14u32 } else { 0 }).to_le_bytes());
        header.extend((payload.len() as u64).to_le_bytes());
        if head {
            // The two packed rows decode to -1 and +1. The next input
            // embedding therefore flips sign on each selected token.
            for scale in [1, 255] {
                let mut row = [0u8; 210];
                row[192..208].fill(scale);
                row[208..].copy_from_slice(&0x2800u16.to_le_bytes());
                payload.extend(row);
            }
        } else {
            for i in 0..dims.iter().product::<u64>() {
                let value = match name {
                    "token_embd.weight" if i >= 256 => -1.0f32,
                    "token_embd.weight" => 1.0,
                    _ if dims.len() == 1 => 1.0,
                    _ => 0.0,
                };
                payload.extend(value.to_le_bytes());
            }
        }
        payload.resize(payload.len().next_multiple_of(32), 0);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(payload);
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let file = std::env::temp_dir().join(format!(
        "vl-text-{}-{}.gguf",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::File::create_new(&file)?.write_all(&header)?;
    let result = Gguf::open_single(&file);
    fs::remove_file(file)?;
    result
}

struct BodyOnly<'a> {
    gguf: &'a Gguf,
    loads: AtomicUsize,
    cleanups: AtomicUsize,
}

impl BodyOnly<'_> {
    fn reject_head(&self, range: &WeightRange) -> Result<()> {
        ensure!(
            range.locator() != self.gguf.get("output.weight").unwrap().locator(),
            "CPU body tried to access the packed head"
        );
        Ok(())
    }
}

impl WeightSource for BodyOnly<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.gguf.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        self.reject_head(range)?;
        self.loads.fetch_add(1, Ordering::Relaxed);
        ResidentSource::new(self.gguf).load_range(range, access)
    }

    fn prefetch_phase(&self, requests: &[WeightRequest]) -> Result<()> {
        for request in requests {
            self.reject_head(&request.range())?;
        }
        Ok(())
    }

    fn cancel_prefetch(&self) -> Result<()> {
        self.cleanups.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn mixed_generation_reuses_one_head_and_preserves_stop_and_control_boundaries() -> Result<()> {
    let gguf = checkpoint()?;
    let model = QwenModel::load(&gguf)?;
    assert!(HeadPlan::bind(&model, &gguf).is_err());
    let plan = HeadPlan::from_tensor(gguf.get("output.weight").unwrap())?;
    let direct = ResidentSource::new(&gguf);
    let cpu = Cpu::new();
    let reference = model.generate_greedy_controlled(
        &cpu,
        &direct,
        &[0, 1],
        3,
        &[],
        false,
        || Ok(()),
        |_| Ok(()),
    )?;
    assert_eq!(reference.generated, [0, 1, 0]);
    let working = plan.text_working_bytes(&model, 2, 3)?;
    let device = CpuExecutionDevice::new();
    let go = || Ok(());
    for schedule in [HeadSchedule::Resident, HeadSchedule::Streamed] {
        let mut head = match schedule {
            HeadSchedule::Resident => {
                plan.prepare_resident(&device, &direct, plan.memory(schedule), &mut || Ok(()))?
            }
            HeadSchedule::Streamed => {
                plan.prepare_streamed(&device, &direct, plan.memory(schedule), &mut || Ok(()))?
            }
        };
        let body = BodyOnly {
            gguf: &gguf,
            loads: 0.into(),
            cleanups: 0.into(),
        };
        let mut delivered = Vec::new();
        let result = head.generate_text_greedy_controlled(
            &model,
            &body,
            &[0, 1],
            3,
            &[],
            working,
            go,
            |id| {
                delivered.push(id);
                Ok(())
            },
        )?;
        assert_eq!(result, reference);
        assert_eq!(delivered, reference.generated);
        assert_eq!(head.stats().completed_tiles, 3);
        assert_eq!(
            head.stats().read_attempts,
            if schedule == HeadSchedule::Resident {
                1
            } else {
                3
            }
        );
        let mut polls = 0;
        let stopped = head.generate_text_greedy_controlled(
            &model,
            &body,
            &[0, 1],
            3,
            &[0],
            working,
            || {
                polls += 1;
                Ok(())
            },
            |_| anyhow::bail!("emitted a stop"),
        )?;
        assert_eq!(stopped.stop_token, Some(0));
        assert!(stopped.generated.is_empty());
        assert_eq!(head.stats().completed_tiles, 4);
        // Cancel at the last post-projection poll, immediately before the
        // stop decision. No token or success may escape.
        let mut remaining = polls;
        let error = head
            .generate_text_greedy_controlled(
                &model,
                &body,
                &[0, 1],
                3,
                &[0],
                working,
                || {
                    remaining -= 1;
                    ensure!(remaining > 0, "late cancellation");
                    Ok(())
                },
                |_| panic!("cancelled token"),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("late cancellation"));
        let retried = head.generate_text_greedy_controlled(
            &model,
            &body,
            &[0, 1],
            3,
            &[],
            working,
            go,
            |_| Ok(()),
        )?;
        assert_eq!(retried, reference);
        assert_eq!(body.cleanups.load(Ordering::Relaxed), 4);
    }
    Ok(())
}

#[test]
fn reject_wrong_checkpoint_budget_and_bad_tile_before_emitting() -> Result<()> {
    let a = checkpoint()?;
    let b = checkpoint()?;
    let model = QwenModel::load(&a)?;
    let other = QwenModel::load(&b)?;
    let plan = HeadPlan::from_tensor(a.get("output.weight").unwrap())?;
    let bad_head = ShortRead(&a, 0.into());
    let body = BodyOnly {
        gguf: &a,
        loads: 0.into(),
        cleanups: 0.into(),
    };
    let foreign = ResidentSource::new(&b);
    let device = CpuExecutionDevice::new();
    let mut head = plan.prepare_streamed(
        &device,
        &bad_head,
        plan.memory(HeadSchedule::Streamed),
        &mut || Ok(()),
    )?;
    let limit = plan.text_working_bytes(&model, 1, 1)?;
    let empty = head.generate_text_greedy_controlled(
        &model,
        &body,
        &[0],
        0,
        &[],
        limit,
        || Ok(()),
        |_| panic!("unexpected token"),
    )?;
    assert!(empty.generated.is_empty());
    assert!(head
        .generate_text_greedy_controlled(
            &model,
            &body,
            &[0],
            1,
            &[2],
            limit,
            || Ok(()),
            |_| panic!("invalid stop")
        )
        .is_err());
    assert!(plan.text_working_bytes(&model, 16, 2).is_err());
    for (model, source, bytes) in [
        (&other, &foreign as &dyn WeightSource, limit),
        (&model, &foreign, limit),
        (&model, &body, limit - 1),
    ] {
        assert!(head
            .generate_text_greedy_controlled(
                model,
                source,
                &[0],
                1,
                &[],
                bytes,
                || Ok(()),
                |_| panic!("invalid input")
            )
            .is_err());
    }
    assert_eq!(body.loads.load(Ordering::Relaxed), 0);
    assert_eq!(bad_head.1.load(Ordering::Relaxed), 0);
    let err = head
        .generate_text_greedy_controlled(
            &model,
            &body,
            &[0],
            1,
            &[],
            limit,
            || Ok(()),
            |_| panic!("failed projection"),
        )
        .unwrap_err();
    assert!(format!("{err:#}").contains("incorrect streamed tile span"));
    assert_eq!(bad_head.1.load(Ordering::Relaxed), 1);
    assert_eq!(head.stats().submission_attempts, 0);
    Ok(())
}
