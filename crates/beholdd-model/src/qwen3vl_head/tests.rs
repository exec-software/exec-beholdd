use super::*;
use crate::qwen35::weights;
use beholdd_backend::{cpu::Cpu, execution::CpuExecutionDevice};
use beholdd_format::WeightRange;
use beholdd_memory::{ResidentSource, ResidentWeight};
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};

// One Q6_K block per row. Distinct scales reveal reordered or repeated rows.
// The final one-row tile also exercises a non-dword-aligned packed extent.
fn fixture(rows: usize, kind: u32) -> Result<Gguf> {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let file = std::env::temp_dir().join(format!(
        "vl-head-{}-{}.gguf",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let name = "output.weight";
    bytes.extend((name.len() as u64).to_le_bytes());
    bytes.extend(name.as_bytes());
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(256u64.to_le_bytes());
    bytes.extend((rows as u64).to_le_bytes());
    bytes.extend(kind.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let (_, size) = beholdd_core::ggml_block_geometry(kind).unwrap();
    let start = bytes.len().next_multiple_of(32);
    bytes.resize(start + rows * size, 0);
    if kind == 14 {
        for (i, row) in bytes[start..].chunks_exact_mut(size).enumerate() {
            row[192..208].fill(1);
            row[208..].copy_from_slice(&(0x3400 | (i as u16 & 1023)).to_le_bytes());
        }
    }
    fs::File::create_new(&file)?.write_all(&bytes)?;
    let checkpoint = Gguf::open_single(&file);
    fs::remove_file(file)?;
    checkpoint
}

#[test]
fn tail_and_changed_input_agree_with_independent_row_partition() -> Result<()> {
    let gguf = fixture(513, 14)?;
    let head = gguf.get("output.weight").unwrap();
    let plan = HeadPlan::from_tensor(head)?;
    let source = ResidentSource::new(&gguf);
    let device = CpuExecutionDevice::new();
    let streamed = plan.memory(HeadSchedule::Streamed);
    let resident = plan.memory(HeadSchedule::Resident);
    assert_eq!(streamed.packed_bytes, 512 * 210);
    assert_eq!(resident.packed_bytes, 513 * 210);
    assert_eq!(streamed.source_tile_bytes, resident.source_tile_bytes);
    assert_eq!(plan.tiles(), 2);
    let mut a = plan.prepare_streamed(&device, &source, streamed, &mut || Ok(()))?;
    assert_eq!(a.stats(), StreamStats::default());
    // The recording cannot require its source to outlive preparation.
    let mut b =
        plan.prepare_resident(&device, &ResidentSource::new(&gguf), resident, &mut || {
            Ok(())
        })?;
    assert_eq!(b.stats().read_attempts, 2);
    assert_eq!(b.stats().submission_attempts, 0);
    for value in [0.5, -1.25] {
        let input = vec![value; 256];
        let reference = weights::matvec(
            head,
            &source,
            &Cpu::new(),
            &input,
            ReadLimits::default(),
            &mut || Ok(()),
        )?;
        assert_ne!(reference[0], reference[512]);
        assert_eq!(a.project(&input, &mut || Ok(()))?, reference);
        assert_eq!(b.project(&input, &mut || Ok(()))?, reference);
    }
    assert_eq!(a.stats().read_attempts, 4);
    assert_eq!(a.stats().submission_attempts, 4);
    assert_eq!(b.stats().submission_attempts, 2);
    assert_eq!(b.stats().read_attempts, 2);
    assert_eq!(b.stats().uploaded_bytes, head.nbytes());
    assert_eq!(a.stats().uploaded_bytes, 2 * head.nbytes());
    assert_eq!(a.stats().completed_tiles, 4);
    assert_eq!(b.stats().completed_tiles, 4);
    Ok(())
}

struct ShortRead<'a>(&'a Gguf, AtomicUsize);
impl WeightSource for ShortRead<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.0.checkpoint_id()
    }
    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        assert_eq!(access, WeightAccess::Cyclic);
        self.1.fetch_add(1, Ordering::Relaxed);
        let locator = self.0.get("output.weight").unwrap().locator();
        ResidentWeight::load_slice(self.0, locator, 0..range.nbytes() - 1)
    }
}

#[test]
fn binding_and_limit_failures_precede_io_and_wrong_lengths_never_upload() -> Result<()> {
    let gguf = fixture(513, 14)?;
    let other = fixture(513, 14)?;
    let q4 = fixture(1, 12)?;
    assert!(HeadPlan::from_tensor(q4.get("output.weight").unwrap()).is_err());
    let plan = HeadPlan::from_tensor(gguf.get("output.weight").unwrap())?;
    let device = CpuExecutionDevice::new();
    let need = plan.memory(HeadSchedule::Resident);
    let source = ShortRead(&gguf, AtomicUsize::new(0));
    let foreign = ShortRead(&other, AtomicUsize::new(0));
    let mut go = || Ok(());
    for limit in [
        HeadMemory {
            packed_bytes: need.packed_bytes - 1,
            ..need
        },
        HeadMemory {
            tensor_bytes: need.tensor_bytes - 1,
            ..need
        },
        HeadMemory {
            source_tile_bytes: need.source_tile_bytes - 1,
            ..need
        },
        HeadMemory {
            score_bytes: need.score_bytes - 1,
            ..need
        },
    ] {
        assert!(plan
            .prepare_resident(&device, &source, limit, &mut go)
            .is_err());
    }
    assert!(plan
        .prepare_resident(&device, &foreign, need, &mut go)
        .is_err());
    assert!(plan
        .prepare_streamed(&device, &foreign, need, &mut go)
        .is_err());
    assert!(plan
        .prepare_resident(&device, &source, need, &mut || anyhow::bail!("cancelled"))
        .is_err());
    assert_eq!(source.1.load(Ordering::Relaxed), 0);
    assert_eq!(foreign.1.load(Ordering::Relaxed), 0);
    assert!(plan
        .prepare_resident(&device, &source, need, &mut go)
        .is_err());
    let mut streamed = plan.prepare_streamed(&device, &source, need, &mut go)?;
    assert!(streamed.project(&[0.; 255], &mut go).is_err());
    assert!(streamed.project(&[f32::INFINITY; 256], &mut go).is_err());
    assert_eq!(streamed.stats().read_attempts, 0);
    assert!(streamed.project(&[0.; 256], &mut go).is_err());
    assert_eq!(streamed.stats().uploaded_bytes, 0);
    assert_eq!(streamed.stats().submission_attempts, 0);
    assert_eq!(source.1.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn cancellation_at_every_execution_boundary_discards_output_and_allows_new_input() -> Result<()> {
    let gguf = fixture(513, 14)?;
    let plan = HeadPlan::from_tensor(gguf.get("output.weight").unwrap())?;
    let source = ResidentSource::new(&gguf);
    let device = CpuExecutionDevice::new();
    let mut go = || Ok(());
    let mut streamed = plan.prepare_streamed(
        &device,
        &source,
        plan.memory(HeadSchedule::Streamed),
        &mut go,
    )?;
    let mut resident = plan.prepare_resident(
        &device,
        &source,
        plan.memory(HeadSchedule::Resident),
        &mut go,
    )?;
    for prepared in [&mut streamed, &mut resident] {
        let mut calls = 0;
        let reference = prepared.project(&[1.; 256], &mut || {
            calls += 1;
            Ok(())
        })?;
        assert!(calls >= 5);
        for stop in 1..=calls {
            let mut n = 0;
            let result = prepared.project(&[-1.; 256], &mut || {
                n += 1;
                ensure!(n != stop, "cancelled at {stop}");
                Ok(())
            });
            assert!(result.is_err());
            assert_eq!(n, stop);
            assert_eq!(prepared.project(&[1.; 256], &mut go)?, reference);
        }
        assert!(prepared.project(&[f32::MAX; 256], &mut go).is_err());
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
#[test]
fn hag_schedules_charge_only_live_tiles_and_round_the_tail() -> Result<()> {
    use beholdd_backend::hag::native_execution::NativeExecutionProfile;
    let gguf = fixture(513, 14)?;
    let plan = HeadPlan::from_tensor(gguf.get("output.weight").unwrap())?;
    for (schedule, live, bytes) in [
        (HeadSchedule::Streamed, 1, 512 * 210),
        (HeadSchedule::Resident, 2, 513 * 210 + 2),
    ] {
        let (config, recording) = plan.hag_requirements(schedule)?;
        assert_eq!(config.weight_capacity_bytes, bytes);
        assert_eq!(config.tensor_capacity_bytes, (513 + 256) * 4);
        assert_eq!(recording.max_batch_dispatches, live);
        assert_eq!(recording.retained_allocation_references, live + 2);
        assert!(recording.host_bytes()? > 0);
        assert!(
            config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen35Probe)?
                > u64::from(bytes)
        );
    }
    Ok(())
}

mod generation;
