//! Hardware-free submission recorder. No shader is interpreted or executed.
use super::profile_tests::{prepared, recorder};
use super::NativeExecutionProfile::*;
use super::*;

#[derive(Debug, PartialEq, Eq)]
struct Call {
    program: usize,
    weight: BufferRegion,
    rows: Vec<[BufferRegion; 2]>,
    scalars: [u32; 2],
    groups: u32,
}

#[derive(Default)]
struct Log {
    grouped: Vec<Call>,
    ordinary: usize,
    fail: bool,
}

struct RowRecorder(Arc<Mutex<Log>>);

impl Transport for RowRecorder {
    fn allocation_bytes(&self) -> u64 {
        0
    }
    fn is_poisoned(&self) -> bool {
        // Backend poisoning must work independently of the driver's state.
        false
    }
    fn write(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), ExecutionError> {
        Ok(())
    }
    fn read(&mut self, _: usize, _: u64, _: &mut [u8]) -> Result<(), ExecutionError> {
        panic!("independent rows must stay resident")
    }
    fn dispatch(
        &mut self,
        _: usize,
        _: [BufferRegion; 3],
        _: [u32; 2],
        _: u32,
    ) -> Result<u64, ExecutionError> {
        let mut log = self.0.lock().unwrap();
        log.ordinary += 1;
        Ok(log.ordinary as u64)
    }
    fn dispatch_independent_rows(
        &mut self,
        program: usize,
        weight: BufferRegion,
        rows: &[[BufferRegion; 2]],
        scalars: [u32; 2],
        groups: u32,
    ) -> Result<u64, ExecutionError> {
        let mut log = self.0.lock().unwrap();
        log.grouped.push(Call {
            program,
            weight,
            rows: rows.to_vec(),
            scalars,
            groups,
        });
        if log.fail {
            return Err(backend("injected uncertain shared fence"));
        }
        Ok(log.grouped.len() as u64)
    }
}

fn device_with_log(profile: NativeExecutionProfile) -> (NativeExecutionDevice, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 1024 * 1024,
        ..Default::default()
    };
    let device = NativeExecutionDevice::from_transport_with_profile(
        config,
        profile,
        Box::new(RowRecorder(Arc::clone(&log))),
    )
    .unwrap();
    (device, log)
}

const COLS: usize = 256;

// One tensor with nonzero subviews, including a one-element gap between rows.
fn projections(
    device: &NativeExecutionDevice,
    kind: u32,
    height: usize,
    count: usize,
) -> (CommandList, CommandList) {
    let weight = prepared(device, kind, height, COLS);
    let stride = COLS + height + 1;
    let tensor = device.allocate_f32(stride * count).unwrap();
    let mut ordinary = CommandList::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for index in 0..count {
        let input = tensor.view(index * stride + 1, COLS).unwrap();
        let output = tensor.view(index * stride + 1 + COLS, height).unwrap();
        ordinary
            .linear(&output, &input, &weight, LinearMode::Overwrite)
            .unwrap();
        inputs.push(input);
        outputs.push(output);
    }
    let grouped = CommandList::independent_linear_rows(&weight, &inputs, &outputs).unwrap();
    (grouped, ordinary)
}

#[test]
fn vl_groups_share_one_fence_with_exact_regions_and_retain_their_operands_on_replay() {
    for (profile, kind, program, height, count) in [
        (Qwen3VlProbe, 12, 0, 1, 2),
        (Qwen3VlProbe, 14, 1, 65, 4),
        (Qwen3VlProbe, 13, 11, 512, 4),
        (Qwen3VlProbe, 23, 12, 65, 2),
        (Qwen3VlMultimodalProbe, 12, 0, 512, 2),
        (Qwen3VlMultimodalProbe, 1, 14, 65, 4),
        (Qwen3VlVisionProbe, 1, 0, 512, 4),
    ] {
        let (device, log) = device_with_log(profile);
        let (grouped, ordinary) = projections(&device, kind, height, count);
        let before = device.stats().unwrap();
        assert_eq!(before.shared_fence_savings, 0);
        let batch = device.record(&grouped).unwrap();
        let serial = device.record(&ordinary).unwrap();
        assert_eq!(batch.len(), count);
        assert_eq!(batch.payload::<NativeBatch>().unwrap()._retained.len(), 2);
        drop((ordinary, grouped));
        assert_eq!(device.stats().unwrap(), before);

        device.wait(&device.submit(&serial).unwrap()).unwrap();
        drop(serial);
        let after_serial = device.stats().unwrap();
        assert_eq!(after_serial.completed_fences(), count as u64);
        assert_eq!(after_serial.shared_fence_savings, 0);
        assert!(log.lock().unwrap().grouped.is_empty());

        for _ in 0..2 {
            let completion = device.submit(&batch).unwrap();
            device.wait(&completion).unwrap();
            device.wait(&completion).unwrap();
        }
        let stats = device.stats().unwrap();
        assert_eq!(stats.logical_submissions, 3);
        assert_eq!(stats.dispatch_attempts, (count * 3) as u64);
        assert_eq!(stats.dispatch_count, stats.dispatch_attempts);
        assert_eq!(stats.shared_fence_savings, (2 * (count - 1)) as u64);
        assert_eq!(stats.completed_fences(), count as u64 + 2);
        assert_eq!(stats.host_read_bytes, before.host_read_bytes);
        assert_eq!(stats.host_write_bytes, before.host_write_bytes);
        assert_eq!(stats.auxiliary_live_bytes, 0);
        assert_eq!(stats.tensor_live_bytes, before.tensor_live_bytes);
        assert_eq!(stats.weight_live_bytes, before.weight_live_bytes);
        let tensor = |offset: usize, length: usize| BufferRegion {
            slot: TENSORS,
            offset: (offset * 4) as u64,
            length: (length * 4) as u32,
        };
        let expected = Call {
            program,
            weight: BufferRegion {
                slot: WEIGHTS,
                offset: 0,
                length: profile.packed_size(GgmlType(kind), height, COLS).unwrap() as u32,
            },
            rows: (0..count)
                .map(|index| {
                    let start = 1 + index * (COLS + height + 1);
                    [tensor(start, COLS), tensor(start + COLS, height)]
                })
                .collect(),
            scalars: [COLS as u32, height as u32],
            groups: height.div_ceil(64) as u32,
        };
        let log = log.lock().unwrap();
        assert_eq!(log.ordinary, count);
        assert_eq!(log.grouped.len(), 2);
        assert_eq!(log.grouped[0], expected);
        assert_eq!(log.grouped[1], expected);
        drop(batch);
        assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
        assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    }
}

#[test]
fn grouping_does_not_relax_profile_admission_or_limit_ordinary_projections() {
    for (profile, kind, height) in [
        (DenseQwen3, 30, 64),
        (Qwen35Probe, 12, 64),
        (Qwen3VlProbe, 12, 513),
        (Qwen3VlVisionProbe, 1, 513),
        (Qwen3VlMultimodalProbe, 1, 513),
    ] {
        let (device, log) = device_with_log(profile);
        let (grouped, ordinary) = projections(&device, kind, height, 2);
        let before = device.stats().unwrap();
        assert!(device.record(&grouped).is_err());
        assert_eq!(device.stats().unwrap(), before);
        let batch = device.record(&ordinary).unwrap();
        device.wait(&device.submit(&batch).unwrap()).unwrap();
        assert_eq!(device.stats().unwrap().completed_fences(), 2);
        let log = log.lock().unwrap();
        assert_eq!(log.ordinary, 2);
        assert!(log.grouped.is_empty());
    }
}

#[test]
fn recording_rechecks_lowered_overwrite_geometry_weight_and_aliases() {
    let device = recorder(Qwen3VlProbe);
    let (grouped, _) = projections(&device, 12, 65, 2);
    let plans = || {
        grouped
            .commands()
            .iter()
            .map(|command| device.plan(command).unwrap())
            .collect::<Vec<_>>()
    };
    let before = device.stats().unwrap();
    let valid = plans();
    validate_independent_rows(device.profile(), &valid).unwrap();
    assert!(validate_independent_rows(device.profile(), &valid[..1]).is_err());
    let PlannedCommand::Linear { command: first, .. } = &valid[0] else {
        unreachable!()
    };
    for change in 0..7 {
        let mut malformed = plans();
        let PlannedCommand::Linear { command, scale, .. } = &mut malformed[1] else {
            unreachable!()
        };
        match change {
            0 => *scale = Some(1.0),
            1 => command.program += 1,
            2 => command.bindings[0].offset += 4,
            3 => command.scalars[0] += 1,
            4 => command.groups += 1,
            5 => command.bindings[1].offset = first.bindings[2].offset,
            _ => command.bindings[2].offset = first.bindings[2].offset,
        }
        assert!(validate_independent_rows(device.profile(), &malformed).is_err());
    }
    assert_eq!(device.stats().unwrap(), before);
}

#[test]
fn grouped_failure_poison_is_final_without_credit_retry_or_serial_fallback() {
    let (device, log) = device_with_log(Qwen3VlProbe);
    let (grouped, ordinary) = projections(&device, 12, 65, 4);
    let batch = device.record(&grouped).unwrap();
    let serial = device.record(&ordinary).unwrap();
    let completed = device.submit(&batch).unwrap();
    log.lock().unwrap().fail = true;
    assert!(device.submit(&batch).is_err());
    let after = device.stats().unwrap();
    assert!(after.poisoned);
    assert_eq!(after.dispatch_attempts, 8);
    assert_eq!(after.dispatch_count, 4);
    assert_eq!(after.logical_submissions, 1);
    assert_eq!(after.completed_fences(), 1);
    assert_eq!(after.shared_fence_savings, 3);
    device.wait(&completed).unwrap();
    assert!(device.submit(&batch).is_err());
    assert!(device.submit(&serial).is_err());
    assert!(device.record(&grouped).is_err());
    assert!(device.allocate_f32(1).is_err());
    assert_eq!(device.stats().unwrap(), after);
    let log = log.lock().unwrap();
    assert_eq!(log.grouped.len(), 2);
    assert_eq!(log.ordinary, 0);
}

#[test]
fn unsupported_transports_fail_closed_and_foreign_owners_never_reach_transport() {
    let device = recorder(Qwen3VlProbe);
    let other = recorder(Qwen3VlProbe);
    let (grouped, _) = projections(&device, 12, 65, 2);
    let batch = device.record(&grouped).unwrap();
    assert!(other.record(&grouped).is_err());
    assert!(other.submit(&batch).is_err());
    assert_eq!(other.stats().unwrap().dispatch_attempts, 0);
    assert!(!other.stats().unwrap().poisoned);
    assert!(device.submit(&batch).is_err());
    let stats = device.stats().unwrap();
    assert!(stats.poisoned);
    assert_eq!(stats.dispatch_attempts, 2);
    assert_eq!(stats.dispatch_count, 0);
    assert_eq!(stats.shared_fence_savings, 0);
    assert_eq!(stats.logical_submissions, 0);
}
