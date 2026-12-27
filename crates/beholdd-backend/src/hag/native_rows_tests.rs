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
    fail_at: Option<usize>,
    auxiliary: Vec<(u64, Vec<u8>)>,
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
    fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        if slot == AUXILIARY {
            self.0
                .lock()
                .unwrap()
                .auxiliary
                .push((offset, bytes.to_vec()));
        }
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
        if log.fail_at == Some(log.grouped.len()) {
            return Err(backend("injected uncertain shared fence"));
        }
        Ok(log.grouped.len() as u64)
    }
}

fn device_with_log(profile: NativeExecutionProfile) -> (NativeExecutionDevice, Arc<Mutex<Log>>) {
    device_with_auxiliary(profile, DEFAULT_AUXILIARY_BYTES)
}

fn device_with_auxiliary(
    profile: NativeExecutionProfile,
    auxiliary_capacity_bytes: u32,
) -> (NativeExecutionDevice, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 1024 * 1024,
        auxiliary_capacity_bytes,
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

const EPS: f32 = 1e-6;

// Separate owners with nonzero subview offsets. The first input, output
// and shared weight begin at elements 1, 4*w + 3 and 8*w + 6 respectively.
fn quartet(device: &NativeExecutionDevice, w: usize) -> CommandList {
    let view = |skip, len| {
        device
            .allocate_f32(skip + len)
            .unwrap()
            .view(skip, len)
            .unwrap()
    };
    let input = view(1, 4 * w);
    let output = view(2, 4 * w);
    let weight = view(3, w);
    CommandList::independent_rmsnorm_rows(&output, &input, &weight, EPS).unwrap()
}

#[test]
fn quartet_uses_disjoint_scratch_and_two_ordered_fences_per_replay() {
    for (profile, w) in [
        (Qwen3VlProbe, 1usize),
        (Qwen3VlProbe, 65),
        (Qwen3VlProbe, 128),
        (Qwen3VlMultimodalProbe, 256),
    ] {
        let bytes = (4 * w + 1) * 4;
        let (device, log) = device_with_auxiliary(profile, bytes as u32);
        let grouped = quartet(&device, w);
        let before = device.stats().unwrap();
        device.enable_timing().unwrap();
        let batch = device.record(&grouped).unwrap();
        assert_eq!(batch.len(), 4);
        drop(grouped);
        device.wait(&device.submit(&batch).unwrap()).unwrap();
        let replay = device.submit(&batch).unwrap();
        drop(batch);
        device.wait(&replay).unwrap();
        device.wait(&replay).unwrap();
        let stats = device.stats().unwrap();
        assert_eq!(stats.tensor_live_bytes, before.tensor_live_bytes);
        assert_eq!(stats.auxiliary_live_bytes, bytes as u64);
        assert_eq!(
            stats.host_write_bytes,
            before.host_write_bytes + bytes as u64
        );
        assert_eq!(stats.host_read_bytes, 0);
        assert_eq!(stats.logical_submissions, 2);
        assert_eq!(stats.dispatch_attempts, 16);
        assert_eq!(stats.dispatch_count, 16);
        assert_eq!(stats.completed_fences(), 4);
        assert_eq!(stats.shared_fence_savings, 12);
        assert_eq!(device.timing().unwrap().unwrap().submissions.calls, 4);
        drop(replay);
        let released = device.stats().unwrap();
        assert_eq!(released.tensor_live_bytes, 0);
        assert_eq!(released.auxiliary_live_bytes, 0);

        let region = |slot, start: usize, len: usize| BufferRegion {
            slot,
            offset: (start * 4) as u64,
            length: (len * 4) as u32,
        };
        let scratch = |i| region(AUXILIARY, i * w, w);
        let groups = w.div_ceil(64) as u32;
        let scalars = [w as u32, 1];
        let expected = [
            Call {
                program: 4,
                weight: region(AUXILIARY, 4 * w, 1),
                rows: (0..4)
                    .map(|i| [region(TENSORS, 1 + i * w, w), scratch(i)])
                    .collect(),
                groups,
                scalars,
            },
            Call {
                program: 5,
                weight: region(TENSORS, 8 * w + 6, w),
                rows: (0..4)
                    .map(|i| [scratch(i), region(TENSORS, 4 * w + 3 + i * w, w)])
                    .collect(),
                groups,
                scalars,
            },
        ];
        let log = log.lock().unwrap();
        assert_eq!(log.ordinary, 0);
        assert_eq!(
            log.auxiliary,
            [
                (0, vec![0; bytes - 4]),
                ((bytes - 4) as u64, EPS.to_le_bytes().to_vec())
            ]
        );
        assert_eq!(log.grouped[..2], expected);
        assert_eq!(log.grouped[2..], expected);
    }
}

#[test]
fn one_shot_quartet_cancellation_and_scalar_exhaustion_release_scratch() {
    let (device, log) = device_with_auxiliary(Qwen3VlProbe, 2052);
    let grouped = quartet(&device, 128);
    let request = ExecutionRequest::Commands(&grouped);
    assert!(matches!(
        device.execute_once(request, &mut || Err(ExecutionError::Cancelled)),
        Err(ExecutionError::Cancelled)
    ));
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
    assert!(log.lock().unwrap().grouped.is_empty());
    device.execute_once(request, &mut || Ok(())).unwrap();
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
    let batch = device.record(&grouped).unwrap();
    device.wait(&device.submit(&batch).unwrap()).unwrap();
    let log = log.lock().unwrap();
    assert_eq!(log.grouped.len(), 4);
    assert_eq!(log.grouped[..2], log.grouped[2..]);
    assert_eq!(log.ordinary, 0);
    drop(log);

    // Exactly enough for scratch, but not its epsilon.
    let (device, log) = device_with_auxiliary(Qwen3VlProbe, 2048);
    assert!(device.record(&quartet(&device, 128)).is_err());
    let stats = device.stats().unwrap();
    assert!(!stats.poisoned);
    assert_eq!(stats.auxiliary_live_bytes, 0);
    assert_eq!(stats.tensor_live_bytes, 0);
    assert!(log.lock().unwrap().grouped.is_empty());
}

#[test]
fn quartet_rejects_unsupported_profiles_widths_and_hidden_cross_row_aliases() {
    for (profile, w) in [
        (DenseQwen3, 64),
        (Qwen35Probe, 64),
        (Qwen3VlVisionProbe, 64),
        (Qwen3VlProbe, 257),
        (Qwen3VlMultimodalProbe, 257),
    ] {
        let (device, log) = device_with_auxiliary(profile, 8192);
        let grouped = quartet(&device, w);
        let before = device.stats().unwrap();
        assert!(device.record(&grouped).is_err());
        assert_eq!(device.stats().unwrap(), before);
        assert!(log.lock().unwrap().grouped.is_empty());
    }

    let (device, log) = device_with_log(Qwen3VlProbe);
    let tensor = device.allocate_f32(9 * 128).unwrap();
    let alias = F32Tensor::new(
        device.inner.owner,
        tensor.len(),
        Arc::new(NativeTensor {
            allocation: Arc::clone(&tensor.payload::<NativeTensor>().unwrap().allocation),
            len: tensor.len(),
        }),
    );
    // Output zero clobbers only the last element of input three.
    let input = tensor.view(0, 512).unwrap();
    let weight = tensor.view(1024, 128).unwrap();
    let output = alias.view(511, 512).unwrap();
    let grouped = CommandList::independent_rmsnorm_rows(&output, &input, &weight, EPS).unwrap();
    let before = device.stats().unwrap();
    assert!(device.record(&grouped).is_err());
    assert_eq!(device.stats().unwrap(), before);
    assert!(log.lock().unwrap().grouped.is_empty());
}

#[test]
fn uncertain_quartet_stage_quarantines_all_owners_and_credits_only_the_fenced_prefix() {
    for stage in [1usize, 2] {
        let (device, log) = device_with_log(Qwen3VlProbe);
        let batch = device.record(&quartet(&device, 128)).unwrap();
        let before = device.stats().unwrap();
        device.enable_timing().unwrap();
        log.lock().unwrap().fail_at = Some(stage);
        assert!(device.submit(&batch).is_err());
        assert!(device.submit(&batch).is_err());
        drop(batch);
        let stats = device.stats().unwrap();
        assert!(stats.poisoned);
        assert_eq!(stats.dispatch_attempts, 4 * stage as u64);
        let prefix = (stage - 1) as u64;
        assert_eq!(stats.dispatch_count, 4 * prefix);
        assert_eq!(stats.shared_fence_savings, 3 * prefix);
        assert_eq!(stats.completed_fences(), prefix);
        assert_eq!(stats.logical_submissions, 0);
        assert_eq!(stats.tensor_live_bytes, before.tensor_live_bytes);
        assert_eq!(stats.auxiliary_live_bytes, before.auxiliary_live_bytes);
        assert_eq!(
            device.timing().unwrap().unwrap().submissions.calls,
            stage as u64
        );
        let log = log.lock().unwrap();
        assert_eq!(log.grouped.len(), stage);
        assert_eq!(log.ordinary, 0);
    }
}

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

// Exercise direct and list recording with the exact same operand handles.
fn direct_from_group(
    device: &dyn ExecutionDevice,
    grouped: &CommandList,
) -> Result<RecordedBatch, ExecutionError> {
    let Command::Linear { weight, .. } = &grouped.commands()[0] else {
        unreachable!()
    };
    let (xs, ys): (Vec<_>, Vec<_>) = grouped
        .commands()
        .iter()
        .map(|op| {
            let Command::Linear { input, output, .. } = op else {
                unreachable!()
            };
            (input.clone(), output.clone())
        })
        .unzip();
    device.record_independent_linear_rows(weight, &xs, &ys)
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
        let compact = batch.payload::<NativeRowBatch>().unwrap();
        assert_eq!(compact._tensors.iter().flatten().count(), 1);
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
fn direct_groups_match_list_regions_and_retain_only_live_recordings_and_completions() {
    const HEIGHT: usize = 65;
    for (profile, kind, count, shared) in [
        (Qwen3VlProbe, 12, 2, false),
        (Qwen3VlProbe, 14, 4, true),
        (Qwen3VlVisionProbe, 1, 2, true),
        (Qwen3VlMultimodalProbe, 1, 4, false),
    ] {
        let (device, log) = device_with_log(profile);
        let api: &dyn ExecutionDevice = &device;
        let weight = prepared(&device, kind, HEIGHT, COLS);
        // Exercise both extremes: a single arena allocation with identical
        // inputs and disjoint outputs, or a distinct owner for every operand.
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        if shared {
            let tensor = api.allocate_f32(1 + COLS + count * HEIGHT).unwrap();
            for i in 0..count {
                inputs.push(tensor.view(1, COLS).unwrap());
                outputs.push(tensor.view(1 + COLS + i * HEIGHT, HEIGHT).unwrap());
            }
        } else {
            for _ in 0..count {
                inputs.push(api.allocate_f32(COLS + 2).unwrap().view(2, COLS).unwrap());
                outputs.push(
                    api.allocate_f32(HEIGHT + 1)
                        .unwrap()
                        .view(1, HEIGHT)
                        .unwrap(),
                );
            }
        }
        let before = device.stats().unwrap();
        let rows: Vec<_> = inputs
            .iter()
            .zip(&outputs)
            .map(|(x, y)| {
                [
                    device.tensor_region(x, "input").unwrap().1,
                    device.tensor_region(y, "output").unwrap().1,
                ]
            })
            .collect();
        let direct = api
            .record_independent_linear_rows(&weight, &inputs, &outputs)
            .unwrap();
        let list = CommandList::independent_linear_rows(&weight, &inputs, &outputs).unwrap();
        let reference = api.record(&list).unwrap();
        assert_eq!(direct.len(), count);
        for batch in [&reference, &direct] {
            let compact = batch.payload::<NativeRowBatch>().unwrap();
            assert_eq!(
                compact._tensors.iter().flatten().count(),
                if shared { 1 } else { 2 * count }
            );
            assert_eq!(&compact.rows[..count], rows.as_slice());
        }
        assert_eq!(device.stats().unwrap(), before);
        api.wait(&api.submit(&reference).unwrap()).unwrap();
        drop((inputs, outputs, weight, list, reference));

        let first = api.submit(&direct).unwrap();
        api.wait(&first).unwrap();
        drop(first);
        let replay = api.submit(&direct).unwrap();
        drop(direct);
        api.wait(&replay).unwrap();
        api.wait(&replay).unwrap();
        let after = device.stats().unwrap();
        assert_eq!(after.weight_live_bytes, before.weight_live_bytes);
        assert_eq!(after.tensor_live_bytes, before.tensor_live_bytes);
        assert_eq!(after.auxiliary_peak_bytes, 0);
        assert_eq!(after.host_write_bytes, before.host_write_bytes);
        assert_eq!(after.host_read_bytes, 0);
        assert_eq!(after.dispatch_attempts, (3 * count) as u64);
        assert_eq!(after.dispatch_count, after.dispatch_attempts);
        assert_eq!(after.logical_submissions, 3);
        assert_eq!(after.completed_fences(), 3);
        assert_eq!(after.shared_fence_savings, 3 * (count as u64 - 1));
        drop(replay);
        let released = device.stats().unwrap();
        assert_eq!(released.tensor_live_bytes, 0);
        assert_eq!(released.weight_live_bytes, 0);
        let log = log.lock().unwrap();
        assert_eq!(log.ordinary, 0);
        assert_eq!(log.grouped.len(), 3);
        assert_eq!(log.grouped[0].rows, rows);
        assert_eq!(log.grouped[1], log.grouped[0]);
        assert_eq!(log.grouped[2], log.grouped[0]);
    }
}

#[test]
fn one_shot_rows_cancel_as_a_group_and_match_the_replay_fence() {
    for count in [2, 4] {
        let (device, log) = device_with_log(Qwen3VlProbe);
        let weight = prepared(&device, 12, 3, COLS);
        let tensor = device.allocate_f32(COLS + count * 3).unwrap();
        let inputs = vec![tensor.view(0, COLS).unwrap(); count];
        let outputs: Vec<_> = (0..count)
            .map(|i| tensor.view(COLS + 3 * i, 3).unwrap())
            .collect();
        let request = ExecutionRequest::IndependentLinearRows {
            weight: &weight,
            inputs: &inputs,
            outputs: &outputs,
        };
        let before = device.stats().unwrap();
        device.enable_timing().unwrap();
        assert!(matches!(
            device.execute_once(request, &mut || Err(ExecutionError::Cancelled)),
            Err(ExecutionError::Cancelled)
        ));
        assert_eq!(device.stats().unwrap(), before);
        assert_eq!(
            device.timing().unwrap(),
            Some(NativeExecutionTiming::default())
        );
        device.execute_once(request, &mut || Ok(())).unwrap();
        let batch = device
            .record_independent_linear_rows(&weight, &inputs, &outputs)
            .unwrap();
        device.wait(&device.submit(&batch).unwrap()).unwrap();
        let stats = device.stats().unwrap();
        assert_eq!(stats.logical_submissions, 2);
        assert_eq!(stats.completed_fences(), 2);
        assert_eq!(device.timing().unwrap().unwrap().submissions.calls, 2);
        assert_eq!(stats.dispatch_count, 2 * count as u64);
        assert_eq!(stats.shared_fence_savings, 2 * (count as u64 - 1));
        let log = log.lock().unwrap();
        assert_eq!(log.ordinary, 0);
        assert_eq!(log.grouped.len(), 2);
        assert_eq!(log.grouped[0], log.grouped[1]);
    }
}

#[test]
fn direct_groups_reject_malformed_rows_before_dispatch_or_allocation() {
    const HEIGHT: usize = 65;
    let (device, log) = device_with_log(Qwen3VlProbe);
    let (other, other_log) = device_with_log(Qwen3VlProbe);
    let weight = prepared(&device, 12, HEIGHT, COLS);
    let foreign_weight = prepared(&other, 12, HEIGHT, COLS);
    let foreign_x = other.allocate_f32(COLS).unwrap().full_view();
    let foreign_y = other.allocate_f32(HEIGHT).unwrap().full_view();
    let tensor = device.allocate_f32(5 * (COLS + HEIGHT)).unwrap();
    let xs: Vec<_> = (0..5)
        .map(|i| tensor.view(i * COLS, COLS).unwrap())
        .collect();
    let ys: Vec<_> = (0..5)
        .map(|i| tensor.view(5 * COLS + i * HEIGHT, HEIGHT).unwrap())
        .collect();
    let before = device.stats().unwrap();
    let before_other = other.stats().unwrap();
    let reject = |inputs: &[F32TensorView], outputs: &[F32TensorView]| {
        assert!(device
            .record_independent_linear_rows(&weight, inputs, outputs)
            .is_err());
    };
    for n in [0, 1, 3, 5] {
        reject(&xs[..n], &ys[..n]);
    }
    reject(&xs[..2], &ys[..4]);
    reject(&xs[..4], &ys[..2]);
    // Keep both foreign owners live across the before/after stats check.
    for invalid in [foreign_x.clone(), xs[3].view(0, COLS - 1).unwrap()] {
        let mut bad = xs[..4].to_vec();
        bad[3] = invalid;
        reject(&bad, &ys[..4]);
    }
    for invalid in [
        foreign_y.clone(),
        ys[3].view(0, HEIGHT - 1).unwrap(),
        xs[3].view(0, HEIGHT).unwrap(),
        // Cross-row aliases, including a one-element output collision.
        tensor.view(2 * COLS - 1, HEIGHT).unwrap(),
        tensor.view(5 * COLS + 3 * HEIGHT - 1, HEIGHT).unwrap(),
    ] {
        let mut bad = ys[..4].to_vec();
        bad[3] = invalid;
        reject(&xs[..4], &bad);
    }
    // A write at the start of the group cannot clobber a later input.
    let mut first = ys[..4].to_vec();
    first[0] = tensor.view(4 * COLS - 1, HEIGHT).unwrap();
    reject(&xs[..4], &first);
    assert!(device
        .record_independent_linear_rows(&foreign_weight, &xs[..2], &ys[..2])
        .is_err());
    assert!(other
        .record_independent_linear_rows(&weight, &xs[..2], &ys[..2])
        .is_err());
    assert_eq!(device.stats().unwrap(), before);
    assert_eq!(other.stats().unwrap(), before_other);
    drop((foreign_x, foreign_y));
    assert_eq!(other.stats().unwrap().tensor_live_bytes, 0);
    for observed in [log, other_log] {
        let log = observed.lock().unwrap();
        assert_eq!(log.ordinary, 0);
        assert!(log.grouped.is_empty());
    }
}

#[test]
fn distinct_tensor_wrappers_cannot_hide_a_cross_row_physical_alias() {
    let (device, log) = device_with_log(Qwen3VlProbe);
    let weight = prepared(&device, 12, 2, COLS);
    let len = 2 * COLS + 4;
    let tensor = device.allocate_f32(len).unwrap();
    let alias = F32Tensor::new(
        device.inner.owner,
        len,
        Arc::new(NativeTensor {
            allocation: Arc::clone(&tensor.payload::<NativeTensor>().unwrap().allocation),
            len,
        }),
    );
    let inputs = [
        tensor.view(0, COLS).unwrap(),
        tensor.view(COLS, COLS).unwrap(),
    ];
    let tail = tensor.view(2 * COLS, 2).unwrap();
    let before = device.stats().unwrap();
    // The first output collides with either the last element of the second
    // input or the last element of the second output. Its own input is safe.
    for start in [2 * COLS - 1, 2 * COLS + 1] {
        let outputs = [alias.view(start, 2).unwrap(), tail.clone()];
        let list = CommandList::independent_linear_rows(&weight, &inputs, &outputs).unwrap();
        assert!(device.record(&list).is_err());
        assert!(device
            .record_independent_linear_rows(&weight, &inputs, &outputs)
            .is_err());
    }
    let outputs = [alias.view(2 * COLS + 2, 2).unwrap(), tail];
    let batch = device
        .record_independent_linear_rows(&weight, &inputs, &outputs)
        .unwrap();
    assert_eq!(
        batch
            .payload::<NativeRowBatch>()
            .unwrap()
            ._tensors
            .iter()
            .flatten()
            .count(),
        1
    );
    assert_eq!(device.stats().unwrap(), before);
    assert!(log.lock().unwrap().grouped.is_empty());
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
        assert!(direct_from_group(&device, &grouped).is_err());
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
    device.enable_timing().unwrap();
    let completed = device.submit(&batch).unwrap();
    log.lock().unwrap().fail_at = Some(2);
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
    assert_eq!(device.timing().unwrap().unwrap().submissions.calls, 2);
    let log = log.lock().unwrap();
    assert_eq!(log.grouped.len(), 2);
    assert_eq!(log.ordinary, 0);
}

#[test]
fn direct_group_replay_failure_retains_old_fence_and_quarantines_allocations() {
    let (device, log) = device_with_log(Qwen3VlProbe);
    let (other, other_log) = device_with_log(Qwen3VlProbe);
    let (grouped, ordinary) = projections(&device, 12, 65, 2);
    let before = device.stats().unwrap();
    let batch = direct_from_group(&device, &grouped).unwrap();
    assert!(other.submit(&batch).is_err());
    let completed = device.submit(&batch).unwrap();
    assert!(other.wait(&completed).is_err());
    assert_eq!(other.stats().unwrap().dispatch_attempts, 0);
    assert!(other_log.lock().unwrap().grouped.is_empty());
    log.lock().unwrap().fail_at = Some(2);
    assert!(device.submit(&batch).is_err());
    assert!(device.submit(&batch).is_err());
    assert!(direct_from_group(&device, &grouped).is_err());
    drop((batch, ordinary, grouped));
    device.wait(&completed).unwrap();
    drop(completed);
    let after = device.stats().unwrap();
    assert!(after.poisoned);
    assert_eq!(after.dispatch_attempts, 4);
    assert_eq!(after.dispatch_count, 2);
    assert_eq!(after.logical_submissions, 1);
    assert_eq!(after.completed_fences(), 1);
    assert_eq!(after.shared_fence_savings, 1);
    assert_eq!(after.tensor_live_bytes, before.tensor_live_bytes);
    assert_eq!(after.weight_live_bytes, before.weight_live_bytes);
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
