//! Hardware-free transport tests. The scalar emulator exists only in this module;
//! production never substitutes CPU work for a refused or failed native submission.

use std::panic::{catch_unwind, AssertUnwindSafe};

use exec_hag::budget::Reservation;

use super::*;
use crate::execution::CpuExecutionDevice;
use crate::hag::fixtures::linear_fixtures;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Write(usize, u64, usize),
    Read(usize, u64, usize),
    Dispatch(usize),
}

#[derive(Default)]
struct Control {
    events: Vec<Event>,
    dispatches: u64,
    fail_read: bool,
    fail_write: bool,
    fail_dispatch: Option<u64>,
    panic_dispatch: Option<u64>,
    drops: usize,
    // Models the native transport's uncertain-cleanup ownership. Tests release
    // these only after declaring their fake device work stopped, never on failure.
    quarantine: Vec<Reservation>,
}

struct MockTransport {
    slots: [Vec<u8>; 3],
    allocation_bytes: u64,
    charge: Option<Reservation>,
    control: Arc<Mutex<Control>>,
    poisoned: bool,
}

impl Drop for MockTransport {
    fn drop(&mut self) {
        let mut control = self.control.lock().unwrap();
        control.drops += 1;
        if self.poisoned {
            control.quarantine.push(self.charge.take().unwrap());
        }
    }
}

impl Transport for MockTransport {
    fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        let mut control = self.control.lock().unwrap();
        control.events.push(Event::Write(slot, offset, bytes.len()));
        if std::mem::take(&mut control.fail_write) {
            self.poisoned = true;
            return Err(backend("injected host write failure"));
        }
        let start = offset as usize;
        self.slots[slot][start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn read(&mut self, slot: usize, offset: u64, bytes: &mut [u8]) -> Result<(), ExecutionError> {
        let mut control = self.control.lock().unwrap();
        control.events.push(Event::Read(slot, offset, bytes.len()));
        if std::mem::take(&mut control.fail_read) {
            bytes.fill(0xff); // A failed transfer must not alter the caller's output.
            self.poisoned = true;
            return Err(backend("injected host read failure"));
        }
        let start = offset as usize;
        bytes.copy_from_slice(&self.slots[slot][start..start + bytes.len()]);
        Ok(())
    }

    fn dispatch(
        &mut self,
        program: usize,
        bindings: [BufferRegion; 3],
        scalars: [u32; 2],
    ) -> Result<u64, ExecutionError> {
        let (sequence, fail, panic) = {
            let mut control = self.control.lock().unwrap();
            control.events.push(Event::Dispatch(program));
            control.dispatches += 1;
            (
                control.dispatches,
                control.fail_dispatch == Some(control.dispatches),
                control.panic_dispatch == Some(control.dispatches),
            )
        };
        if fail || panic {
            self.poisoned = true;
            assert!(!panic, "injected dispatch panic with uncertain work");
            return Err(backend("injected dispatch failure with uncertain work"));
        }
        assert!(program <= 3);
        assert!(!overlaps(bindings[0], bindings[1]));
        assert!(!overlaps(bindings[0], bindings[2]));
        assert!(!overlaps(bindings[1], bindings[2]));
        if program >= 2 {
            assert_eq!(scalars[1], 1);
            let len = scalars[0] as usize;
            assert!((1..=64).contains(&len));
            assert_eq!(bindings[0].slot, AUXILIARY);
            assert_eq!(bindings[0].length, 4);
            assert_eq!(bindings[1].length as usize, len * 4);
            assert_eq!(bindings[2].length as usize, len * 4);
            let offset = bindings[0].offset as usize;
            let parameter = f32::from_le_bytes(
                self.slots[AUXILIARY][offset..offset + 4]
                    .try_into()
                    .unwrap(),
            );
            for index in 0..len {
                let input_offset = bindings[1].offset as usize + index * 4;
                let output_offset = bindings[2].offset as usize + index * 4;
                let input = f32::from_le_bytes(
                    self.slots[bindings[1].slot][input_offset..input_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                let output = f32::from_le_bytes(
                    self.slots[bindings[2].slot][output_offset..output_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                let result = if program == 2 {
                    let (gate, up) = if parameter > 0.0 {
                        (output.min(parameter), input.clamp(-parameter, parameter))
                    } else {
                        (output, input)
                    };
                    (gate / (1.0 + (-gate).exp())) * up
                } else {
                    let product = parameter * input;
                    output + product
                };
                self.slots[bindings[2].slot][output_offset..output_offset + 4]
                    .copy_from_slice(&result.to_le_bytes());
            }
            return Ok(sequence);
        }
        assert_eq!(bindings[0].slot, WEIGHTS);
        assert_eq!(bindings[1].slot, TENSORS);
        assert!([TENSORS, AUXILIARY].contains(&bindings[2].slot));
        let [cols, rows] = scalars.map(|value| value as usize);
        let expected = if program == 0 {
            rows * cols * 2
        } else {
            rows * (cols / 32) * 34
        };
        assert_eq!(bindings[0].length as usize, expected);
        assert_eq!(bindings[1].length as usize, cols * 4);
        assert_eq!(bindings[2].length as usize, rows * 4);
        let weight_offset = bindings[0].offset as usize;
        let input_offset = bindings[1].offset as usize;
        let output_offset = bindings[2].offset as usize;
        // Direct memory accesses represent fake device loads/stores, not transport
        // host transfers. No production implementation calls this scalar oracle.
        for row in 0..rows {
            let mut sum = 0.0_f32;
            for column in 0..cols {
                let value_offset = input_offset + column * 4;
                let input = f32::from_le_bytes(
                    self.slots[TENSORS][value_offset..value_offset + 4]
                        .try_into()
                        .unwrap(),
                );
                let weight = if program == 0 {
                    let offset = weight_offset + (row * cols + column) * 2;
                    let bits = u16::from_le_bytes(
                        self.slots[WEIGHTS][offset..offset + 2].try_into().unwrap(),
                    );
                    f32::from_bits(u32::from(bits) << 16)
                } else {
                    let block = weight_offset + (row * (cols / 32) + column / 32) * 34;
                    let scale = beholdd_core::f16_to_f32(u16::from_le_bytes(
                        self.slots[WEIGHTS][block..block + 2].try_into().unwrap(),
                    ));
                    scale * f32::from(self.slots[WEIGHTS][block + 2 + column % 32] as i8)
                };
                sum += weight * input;
            }
            let offset = output_offset + row * 4;
            self.slots[bindings[2].slot][offset..offset + 4].copy_from_slice(&sum.to_le_bytes());
        }
        Ok(sequence)
    }
}

fn mock(weights: u32, tensors: u32) -> (NativeExecutionDevice, MemoryBudget, Arc<Mutex<Control>>) {
    let config = NativeExecutionConfig {
        weight_capacity_bytes: weights,
        tensor_capacity_bytes: tensors,
    };
    config.validate().unwrap();
    let allocation_bytes = 8192
        + [weights, tensors, AUXILIARY_BYTES]
            .into_iter()
            .map(|size| u64::from(size).div_ceil(4096) * 4096 + 8192)
            .sum::<u64>();
    let budget = MemoryBudget::new(allocation_bytes);
    let charge = budget.reserve(allocation_bytes).unwrap();
    let control = Arc::new(Mutex::new(Control::default()));
    let transport = MockTransport {
        slots: [
            vec![0xa5; weights as usize],
            vec![0xa5; tensors as usize],
            vec![0xa5; AUXILIARY_BYTES as usize],
        ],
        allocation_bytes,
        charge: Some(charge),
        control: Arc::clone(&control),
        poisoned: false,
    };
    let device = NativeExecutionDevice::from_transport(config, Box::new(transport)).unwrap();
    (device, budget, control)
}

fn prepared_bf16(device: &NativeExecutionDevice, rows: usize, cols: usize) -> PreparedWeight {
    let bytes: Vec<_> = (0..rows * cols)
        .flat_map(|_| 0x3f80_u16.to_le_bytes())
        .collect();
    let encoded = device
        .upload_weight(&Weight {
            bytes: &bytes,
            kind: GgmlType(30),
            rows,
            cols,
        })
        .unwrap();
    device.prepare_weight(&encoded).unwrap()
}

fn one_command(device: &NativeExecutionDevice) -> (CommandList, F32Tensor, F32Tensor) {
    let prepared = prepared_bf16(device, 1, 1);
    let input = device.allocate_f32(1).unwrap();
    let output = device.allocate_f32(1).unwrap();
    device.write_f32(&input.full_view(), &[7.0]).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(
            &output.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::Overwrite,
        )
        .unwrap();
    (commands, input, output)
}

fn event_count(control: &Mutex<Control>) -> usize {
    control.lock().unwrap().events.len()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn validates_capacities_formats_shapes_and_exact_packed_extent_before_transport() {
    for capacity in [0, MAX_ARENA_BYTES + 1, u32::MAX] {
        for config in [
            NativeExecutionConfig {
                weight_capacity_bytes: capacity,
                tensor_capacity_bytes: 4,
            },
            NativeExecutionConfig {
                weight_capacity_bytes: 4,
                tensor_capacity_bytes: capacity,
            },
        ] {
            assert!(config.validate().is_err());
        }
    }
    NativeExecutionConfig {
        weight_capacity_bytes: 1,
        tensor_capacity_bytes: MAX_ARENA_BYTES,
    }
    .validate()
    .unwrap();
    let (device, _, control) = mock(4096, 4096);
    assert!(device.supports(GgmlType(30)));
    assert!(device.supports(GgmlType(8)));
    assert!(!device.supports(GgmlType(0)));
    for (kind, rows, cols, bytes) in [
        (30, 0, 1, 0),
        (30, 1, 0, 0),
        (30, 65, 1, 130),
        (30, 1, 257, 514),
        (30, usize::MAX, usize::MAX, 0),
        (30, 1, 1, 1),
        (30, 1, 1, 3),
        (8, 1, 31, 34),
        (8, 1, 33, 68),
        (8, 1, 32, 33),
        (8, 1, 32, 35),
        (0, 1, 1, 4),
    ] {
        assert!(device
            .upload_weight(&Weight {
                bytes: &vec![0; bytes],
                kind: GgmlType(kind),
                rows,
                cols
            })
            .is_err());
    }
    assert!(device.allocate_f32(1025).is_err());
    assert!(device.allocate_f32(usize::MAX).is_err());
    assert_eq!(event_count(&control), 0);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    assert!(!device.stats().unwrap().poisoned);
}

#[test]
fn arenas_zero_initialize_reuse_coalesce_and_retain_budget_until_last_owner() {
    let (device, budget, control) = mock(8, 32);
    let charge = budget.current_bytes();
    let encoded = device
        .upload_weight(&Weight {
            bytes: &[0x80, 0x3f],
            kind: GgmlType(30),
            rows: 1,
            cols: 1,
        })
        .unwrap();
    let prepared = device.prepare_weight(&encoded).unwrap();
    let stats = device.stats().unwrap();
    assert_eq!(stats.weight_live_bytes, 4);
    assert_eq!(stats.uploaded_weight_bytes, 2);
    drop(encoded);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 4);
    drop(prepared);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    let first = device.allocate_f32(2).unwrap();
    let middle = device.allocate_f32(2).unwrap();
    let last = device.allocate_f32(4).unwrap();
    device.write_f32(&middle.full_view(), &[3.0, -7.0]).unwrap();
    assert!(device.allocate_f32(1).is_err());
    assert!(!device.stats().unwrap().poisoned);
    drop(middle);
    let replacement = device.allocate_f32(2).unwrap();
    let mut values = [f32::NAN; 2];
    device
        .read_f32(&replacement.full_view(), &mut values)
        .unwrap();
    assert_eq!(bits(&values), vec![0, 0]);
    drop(first);
    drop(replacement);
    let coalesced = device.allocate_f32(4).unwrap();
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 32);
    drop(last);
    drop(coalesced);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    let all = device.allocate_f32(8).unwrap();
    drop(all);
    let empty = device.allocate_f32(0).unwrap();
    let before = event_count(&control);
    device.write_f32(&empty.full_view(), &[]).unwrap();
    device.read_f32(&empty.full_view(), &mut []).unwrap();
    assert_eq!(event_count(&control), before);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    drop(device);
    assert_eq!(budget.current_bytes(), charge);
    assert_eq!(control.lock().unwrap().drops, 0);
    drop(empty);
    assert_eq!(budget.current_bytes(), 0);
    assert_eq!(control.lock().unwrap().drops, 1);
}

#[test]
fn all_packed_fixtures_execute_without_submit_payload_transfers() {
    let (device, budget, _) = mock(64 * 1024, 4096);
    for fixture in linear_fixtures() {
        let encoded = device.upload_weight(&fixture.weight()).unwrap();
        let prepared = device.prepare_weight(&encoded).unwrap();
        let input = device.allocate_f32(fixture.cols).unwrap();
        let output = device.allocate_f32(fixture.rows).unwrap();
        device
            .write_f32(&input.full_view(), &fixture.input)
            .unwrap();
        device
            .write_f32(&output.full_view(), &fixture.unwritten_output().unwrap())
            .unwrap();
        let mut commands = CommandList::new();
        commands
            .linear(
                &output.full_view(),
                &input.full_view(),
                &prepared,
                LinearMode::Overwrite,
            )
            .unwrap();
        let batch = device.record(&commands).unwrap();
        let before = device.stats().unwrap();
        let submission = device.submit(&batch).unwrap();
        device.wait(&submission).unwrap();
        device.wait(&submission).unwrap();
        let after = device.stats().unwrap();
        assert_eq!(after.host_read_bytes, before.host_read_bytes);
        assert_eq!(after.host_write_bytes, before.host_write_bytes);
        assert_eq!(after.dispatch_count, before.dispatch_count + 1);
        assert_eq!(after.logical_submissions, before.logical_submissions + 1);
        let mut actual = vec![f32::NAN; fixture.rows];
        device.read_f32(&output.full_view(), &mut actual).unwrap();
        fixture.verify_serial_output(&actual).unwrap();
    }
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    drop(device);
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn record_refuses_later_invalid_commands_and_aliases_without_any_mutation() {
    let (device, _, control) = mock(4096, 4096);
    let (commands, input, output) = one_command(&device);
    let prepared = prepared_bf16(&device, 1, 1);
    let large_gate = device.allocate_f32(65).unwrap();
    let large_up = device.allocate_f32(65).unwrap();
    let before = device.stats().unwrap();
    let events = event_count(&control);
    let mut unsupported = commands.clone();
    unsupported
        .linear(
            &output.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::ScaledAdd { scale: 1.0 },
        )
        .unwrap();
    unsupported
        .swiglu(&output.full_view(), &output.full_view(), 0.0)
        .unwrap();
    assert!(device.record(&unsupported).is_err());
    let mut unsupported = commands.clone();
    unsupported
        .swiglu(&large_gate.full_view(), &large_up.full_view(), 0.0)
        .unwrap();
    assert!(device.record(&unsupported).is_err());
    let mut alias = commands.clone();
    alias
        .linear(
            &input.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::Overwrite,
        )
        .unwrap();
    assert!(device.record(&alias).is_err());
    assert_eq!(event_count(&control), events);
    assert_eq!(device.stats().unwrap(), before);
    let mut actual = [f32::NAN];
    device.read_f32(&output.full_view(), &mut actual).unwrap();
    assert_eq!(actual, [0.0]);
}

#[test]
fn disjoint_subviews_use_actual_offsets_and_immutable_recorded_snapshot() {
    let (device, _, _) = mock(4096, 4096);
    let _prefix = device.allocate_f32(3).unwrap();
    let tensor = device.allocate_f32(6).unwrap();
    device
        .write_f32(&tensor.full_view(), &[91.0, 2.0, 5.0, -99.0, -99.0, 92.0])
        .unwrap();
    let input = tensor.view(1, 2).unwrap();
    let output = tensor.view(3, 2).unwrap();
    let prepared = prepared_bf16(&device, 2, 2);
    let mut commands = CommandList::new();
    commands
        .linear(&output, &input, &prepared, LinearMode::Overwrite)
        .unwrap();
    let batch = device.record(&commands).unwrap();
    commands.swiglu(&output, &input, 0.0).unwrap();
    assert_eq!(batch.len(), 1);
    let submission = device.submit(&batch).unwrap();
    device.wait(&submission).unwrap();
    let mut actual = [f32::NAN; 6];
    device.read_f32(&tensor.full_view(), &mut actual).unwrap();
    assert_eq!(actual, [91.0, 2.0, 5.0, 7.0, 7.0, 92.0]);
}

#[test]
fn partial_and_payload_aliased_views_are_refused_using_physical_ranges() {
    let (device, _, control) = mock(4096, 4096);
    let prepared = prepared_bf16(&device, 2, 2);
    let tensor = device.allocate_f32(3).unwrap();
    let input = tensor.view(0, 2).unwrap();
    let overlapping = tensor.view(1, 2).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(&overlapping, &input, &prepared, LinearMode::Overwrite)
        .unwrap();
    let before = device.stats().unwrap();
    let events = event_count(&control);
    assert!(device.record(&commands).is_err());
    // Separate erased payload Arcs can still refer to the same arena reservation.
    // Public pointer identity cannot detect this crate-internal backend mistake.
    let allocation = &tensor.payload::<NativeTensor>().unwrap().allocation;
    let alias = F32Tensor::new(
        device.inner.owner,
        3,
        Arc::new(NativeTensor {
            allocation: Arc::clone(allocation),
            len: 3,
        }),
    );
    let output = alias.view(1, 2).unwrap();
    assert!(!input.overlaps(&output));
    let mut commands = CommandList::new();
    commands
        .linear(&output, &input, &prepared, LinearMode::Overwrite)
        .unwrap();
    assert!(device.record(&commands).is_err());
    assert_eq!(device.stats().unwrap(), before);
    assert_eq!(event_count(&control), events);
}

#[test]
fn weight_and_recorded_payload_metadata_cannot_override_owned_extents() {
    let (device, _, control) = mock(4096, 4096);
    let real = prepared_bf16(&device, 1, 1);
    let packed = real.payload::<NativeWeight>().unwrap();
    let owner = device.inner.owner;
    let forged = EncodedWeight::new(owner, GgmlType(30), 1, 2, 4, Arc::new(packed.clone()));
    let events = event_count(&control);
    assert!(device.prepare_weight(&forged).is_err());
    assert_eq!(event_count(&control), events);
    let input = device.allocate_f32(2).unwrap();
    let output = device.allocate_f32(1).unwrap();
    for payload in [
        Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
        Arc::new(packed.clone()),
    ] {
        let forged = PreparedWeight::new(owner, GgmlType(30), 1, 2, 4, payload);
        let mut commands = CommandList::new();
        commands
            .linear(
                &output.full_view(),
                &input.full_view(),
                &forged,
                LinearMode::Overwrite,
            )
            .unwrap();
        let events = event_count(&control);
        assert!(device.record(&commands).is_err());
        assert_eq!(event_count(&control), events);
    }
    let forged_batch = RecordedBatch::new(
        owner,
        1,
        Arc::new(NativeBatch {
            inner: Arc::clone(&device.inner),
            semantic_count: 0,
            commands: Vec::new(),
            _retained: Vec::new(),
        }),
    );
    let events = event_count(&control);
    assert!(device.submit(&forged_batch).is_err());
    assert_eq!(event_count(&control), events);
    assert!(!device.stats().unwrap().poisoned);
}

// Two different kernels in a resident chain. Its deliberately simple, exact
// dyadic oracle is 32 copies of sum(input), followed by 0.5 * sum(intermediate).
fn chain(device: &NativeExecutionDevice) -> (RecordedBatch, F32Tensor, F32Tensor) {
    let first = prepared_bf16(device, 32, 32);
    let mut bytes = vec![0x00, 0x38]; // f16 0.5
    bytes.extend_from_slice(&[1; 32]);
    let encoded = device
        .upload_weight(&Weight {
            bytes: &bytes,
            kind: GgmlType(8),
            rows: 1,
            cols: 32,
        })
        .unwrap();
    let second = device.prepare_weight(&encoded).unwrap();
    let input = device.allocate_f32(32).unwrap();
    let intermediate = device.allocate_f32(32).unwrap();
    let output = device.allocate_f32(1).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(
            &intermediate.full_view(),
            &input.full_view(),
            &first,
            LinearMode::Overwrite,
        )
        .unwrap();
    commands
        .linear(
            &output.full_view(),
            &intermediate.full_view(),
            &second,
            LinearMode::Overwrite,
        )
        .unwrap();
    (device.record(&commands).unwrap(), input, output)
}

#[test]
fn resident_chain_reuses_recording_and_submission_retains_resources_and_budget() {
    let (device, budget, control) = mock(4096, 4096);
    let (batch, input, output) = chain(&device);
    let clone = device.clone();
    drop(device); // The source commands, weights and intermediate already dropped.
    let charge = budget.current_bytes();
    let mut last_submission = None;
    for round in 1..=3 {
        clone
            .write_f32(&input.full_view(), &[round as f32; 32])
            .unwrap();
        clone.write_f32(&output.full_view(), &[f32::NAN]).unwrap();
        let before = clone.stats().unwrap();
        let submission = clone.submit(&batch).unwrap();
        clone.wait(&submission).unwrap();
        let after = clone.stats().unwrap();
        assert_eq!(after.host_write_bytes, before.host_write_bytes);
        assert_eq!(after.host_read_bytes, before.host_read_bytes);
        assert_eq!(after.uploaded_weight_bytes, 2082);
        assert_eq!(after.weight_live_bytes, 2084);
        assert_eq!(after.tensor_live_bytes, 260);
        assert_eq!(after.allocation_bytes, charge);
        assert_eq!(after.dispatch_count, round * 2);
        assert_eq!(after.logical_submissions, round);
        let mut actual = [f32::NAN];
        clone.read_f32(&output.full_view(), &mut actual).unwrap();
        assert_eq!(actual, [512.0 * round as f32]);
        last_submission = Some(submission);
    }
    drop(input);
    drop(output);
    drop(batch);
    assert_eq!(clone.stats().unwrap().tensor_live_bytes, 260);
    drop(last_submission);
    assert_eq!(clone.stats().unwrap().weight_live_bytes, 0);
    assert_eq!(clone.stats().unwrap().tensor_live_bytes, 0);
    assert_eq!(budget.current_bytes(), charge);
    drop(clone);
    assert_eq!(budget.current_bytes(), 0);
    assert_eq!(control.lock().unwrap().drops, 1);
}

#[test]
fn all_interfaces_reject_foreign_owners_and_same_owner_invalid_payloads() {
    let (device, _, control) = mock(4096, 4096);
    let (foreign, _, _) = mock(4096, 4096);
    let (commands, input, _) = one_command(&foreign);
    let batch = foreign.record(&commands).unwrap();
    let submission = foreign.submit(&batch).unwrap();
    let encoded = foreign
        .upload_weight(&Weight {
            bytes: &[0, 0],
            kind: GgmlType(30),
            rows: 1,
            cols: 1,
        })
        .unwrap();
    assert!(device.prepare_weight(&encoded).is_err());
    assert!(device.write_f32(&input.full_view(), &[0.0]).is_err());
    assert!(device.read_f32(&input.full_view(), &mut [0.0]).is_err());
    assert!(device.record(&commands).is_err());
    assert!(device.submit(&batch).is_err());
    assert!(device.wait(&submission).is_err());
    let cpu = CpuExecutionDevice::new();
    assert!(device
        .read_f32(&cpu.allocate_f32(1).unwrap().full_view(), &mut [0.0])
        .is_err());
    let owner = device.inner.owner;
    let tensor = F32Tensor::new(owner, 1, Arc::new(()));
    assert!(device.write_f32(&tensor.full_view(), &[0.0]).is_err());
    assert!(device.read_f32(&tensor.full_view(), &mut [0.0]).is_err());
    let encoded = EncodedWeight::new(owner, GgmlType(30), 1, 1, 2, Arc::new(()));
    assert!(device.prepare_weight(&encoded).is_err());
    assert!(device
        .submit(&RecordedBatch::new(owner, 0, Arc::new(())))
        .is_err());
    assert!(device.wait(&Submission::new(owner, Arc::new(()))).is_err());
    // An owner identifier alone is insufficient: the payload's retained queue must
    // also agree. This is only forgeable by crate-internal implementation mistakes.
    let foreign_tensor = input.payload::<NativeTensor>().unwrap();
    let spoof = F32Tensor::new(
        owner,
        1,
        Arc::new(NativeTensor {
            allocation: Arc::clone(&foreign_tensor.allocation),
            len: 1,
        }),
    );
    assert!(device.write_f32(&spoof.full_view(), &[0.0]).is_err());
    assert_eq!(event_count(&control), 0);
    let real = device.allocate_f32(1).unwrap();
    let real_payload = real.payload::<NativeTensor>().unwrap();
    let spoof = F32Tensor::new(
        owner,
        2,
        Arc::new(NativeTensor {
            allocation: Arc::clone(&real_payload.allocation),
            len: 2,
        }),
    );
    let before = event_count(&control);
    assert!(device.write_f32(&spoof.full_view(), &[0.0; 2]).is_err());
    assert_eq!(event_count(&control), before);
}

#[test]
fn read_failure_preserves_caller_output_and_poison_blocks_reuse_and_transfers() {
    let (device, budget, control) = mock(4096, 4096);
    let tensor = device.allocate_f32(2).unwrap();
    control.lock().unwrap().fail_read = true;
    let mut output = [1.0, 2.0];
    assert!(device.read_f32(&tensor.full_view(), &mut output).is_err());
    assert_eq!(output, [1.0, 2.0]);
    assert_eq!(device.stats().unwrap().host_read_bytes, 0);
    let before = event_count(&control);
    assert!(device.write_f32(&tensor.full_view(), &[0.0; 2]).is_err());
    assert!(device.read_f32(&tensor.full_view(), &mut output).is_err());
    assert!(device.allocate_f32(1).is_err());
    assert!(device.record(&CommandList::new()).is_err());
    drop(tensor);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 8);
    assert!(device.stats().unwrap().poisoned);
    assert_eq!(event_count(&control), before);
    let charge = budget.current_bytes();
    drop(device);
    assert_eq!(budget.current_bytes(), charge);
    assert_eq!(control.lock().unwrap().quarantine.len(), 1);
    control.lock().unwrap().quarantine.clear(); // Fake work is now declared stopped.
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn failed_initial_upload_keeps_reserved_range_and_charge_until_safe_cleanup() {
    let (device, budget, control) = mock(4096, 4096);
    control.lock().unwrap().fail_write = true;
    assert!(device.allocate_f32(3).is_err());
    let stats = device.stats().unwrap();
    assert!(stats.poisoned);
    assert_eq!(stats.tensor_live_bytes, 12);
    assert_eq!(stats.host_write_bytes, 0);
    let before = event_count(&control);
    assert!(device.allocate_f32(1).is_err());
    assert_eq!(event_count(&control), before);
    drop(device);
    assert!(budget.current_bytes() > 0);
    control.lock().unwrap().quarantine.clear();
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn failed_second_dispatch_poison_is_shared_and_previous_completion_stays_known() {
    let (device, budget, control) = mock(4096, 4096);
    let (batch, input, output) = chain(&device);
    let completed = device.submit(&batch).unwrap();
    let clone = device.clone();
    control.lock().unwrap().fail_dispatch = Some(4);
    let before = device.stats().unwrap();
    assert!(clone.submit(&batch).is_err());
    let after = device.stats().unwrap();
    assert_eq!(after.dispatch_attempts, 4);
    assert_eq!(after.dispatch_count, 3);
    assert_eq!(after.logical_submissions, 1);
    assert_eq!(after.host_read_bytes, before.host_read_bytes);
    assert_eq!(after.host_write_bytes, before.host_write_bytes);
    assert!(after.poisoned);
    let events = event_count(&control);
    assert!(device.submit(&batch).is_err());
    assert!(device.write_f32(&input.full_view(), &[0.0; 32]).is_err());
    device.wait(&completed).unwrap(); // Cached completion predates the failed batch.
    assert_eq!(event_count(&control), events);
    drop((batch, input, output, completed));
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 260);
    drop((device, clone));
    assert!(budget.current_bytes() > 0);
    assert_eq!(control.lock().unwrap().quarantine.len(), 1);
    control.lock().unwrap().quarantine.clear();
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn unwinding_transport_poisons_mutex_and_never_recycles_uncertain_ranges() {
    let (device, budget, control) = mock(4096, 4096);
    let (commands, input, output) = one_command(&device);
    let batch = device.record(&commands).unwrap();
    control.lock().unwrap().panic_dispatch = Some(1);
    assert!(catch_unwind(AssertUnwindSafe(|| device.submit(&batch))).is_err());
    assert!(device.stats().unwrap().poisoned);
    let before = event_count(&control);
    assert!(device.submit(&batch).is_err());
    assert!(device.allocate_f32(1).is_err());
    drop((commands, batch, input, output));
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 8);
    assert_eq!(event_count(&control), before);
    drop(device);
    assert!(budget.current_bytes() > 0);
    control.lock().unwrap().quarantine.clear();
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn cloned_devices_serialize_whole_batches_and_empty_completion_retains_owner() {
    let (device, budget, control) = mock(4096, 4096);
    let (batch, input, output) = chain(&device);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let clone = device.clone();
            let batch = batch.clone();
            scope.spawn(move || {
                for _ in 0..3 {
                    let submission = clone.submit(&batch).unwrap();
                    clone.wait(&submission).unwrap();
                }
            });
        }
    });
    let programs: Vec<_> = control
        .lock()
        .unwrap()
        .events
        .iter()
        .filter_map(|event| {
            if let Event::Dispatch(program) = event {
                Some(*program)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(programs, [0, 1].repeat(24));
    assert_eq!(device.stats().unwrap().logical_submissions, 24);
    assert_eq!(device.stats().unwrap().dispatch_count, 48);
    drop((batch, input, output));
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    let empty_batch = device.record(&CommandList::new()).unwrap();
    let submission = device.submit(&empty_batch).unwrap();
    assert_eq!(device.stats().unwrap().logical_submissions, 25);
    assert_eq!(device.stats().unwrap().dispatch_count, 48);
    drop((device, empty_batch));
    assert!(budget.current_bytes() > 0);
    drop(submission);
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn swiglu_clamps_asymmetrically_reuses_parameters_and_skips_empty_dispatches() {
    let (device, budget, _) = mock(4096, 4096);
    for len in [0, 1, 31, 32, 33, 64] {
        for limit in [0.0, 1.0, 10.0] {
            let gate = device.allocate_f32(len).unwrap();
            let up = device.allocate_f32(len).unwrap();
            let mut commands = CommandList::new();
            commands
                .swiglu(&gate.full_view(), &up.full_view(), limit)
                .unwrap();
            let batch = device.record(&commands).unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(
                device.stats().unwrap().auxiliary_live_bytes,
                if len == 0 { 0 } else { 4 }
            );
            drop(commands);
            for round in 0..2 {
                let mut expected: Vec<f32> = (0..len)
                    .map(|index| [-20.0, -2.0, 0.0, 1.0, 4.0, 20.0][(index + round) % 6])
                    .collect();
                let up_values: Vec<f32> = (0..len)
                    .map(|index| [-15.0, 0.0, 0.5, 2.0, 9.0, 15.0][(index + round) % 6])
                    .collect();
                device.write_f32(&gate.full_view(), &expected).unwrap();
                device.write_f32(&up.full_view(), &up_values).unwrap();
                beholdd_kernel::vecops::swiglu(&mut expected, &up_values, limit);
                let before = device.stats().unwrap();
                let submission = device.submit(&batch).unwrap();
                device.wait(&submission).unwrap();
                device.wait(&submission).unwrap();
                let after = device.stats().unwrap();
                assert_eq!(after.logical_submissions, before.logical_submissions + 1);
                assert_eq!(
                    after.dispatch_count,
                    before.dispatch_count + u64::from(len != 0)
                );
                assert_eq!(after.host_write_bytes, before.host_write_bytes);
                assert_eq!(after.host_read_bytes, before.host_read_bytes);
                let mut actual = vec![f32::NAN; len];
                device.read_f32(&gate.full_view(), &mut actual).unwrap();
                assert_eq!(bits(&actual), bits(&expected));
            }
        }
    }
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    drop(device);
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn scaled_add_is_one_semantic_command_and_two_resident_dispatches() {
    let (device, _, control) = mock(4096, 4096);
    for rows in [1, 31, 64] {
        for scale in [0.0, -0.0, 0.5, -0.75] {
            let prepared = prepared_bf16(&device, rows, 32);
            let input = device.allocate_f32(32).unwrap();
            let output = device.allocate_f32(rows).unwrap();
            let mut commands = CommandList::new();
            commands
                .linear(
                    &output.full_view(),
                    &input.full_view(),
                    &prepared,
                    LinearMode::ScaledAdd { scale },
                )
                .unwrap();
            let batch = device.record(&commands).unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(
                device.stats().unwrap().auxiliary_live_bytes,
                (rows * 4 + 4) as u64
            );
            drop((prepared, commands));
            let mut expected = vec![-2.0; rows];
            device.write_f32(&output.full_view(), &expected).unwrap();
            for round in 1..=3 {
                device
                    .write_f32(&input.full_view(), &[round as f32; 32])
                    .unwrap();
                for value in &mut expected {
                    *value += scale * (round as f32 * 32.0);
                }
                let before = device.stats().unwrap();
                let events = event_count(&control);
                let submission = device.submit(&batch).unwrap();
                device.wait(&submission).unwrap();
                let after = device.stats().unwrap();
                assert_eq!(after.logical_submissions, before.logical_submissions + 1);
                assert_eq!(after.dispatch_count, before.dispatch_count + 2);
                assert_eq!(after.host_write_bytes, before.host_write_bytes);
                assert_eq!(after.host_read_bytes, before.host_read_bytes);
                assert_eq!(
                    &control.lock().unwrap().events[events..],
                    &[Event::Dispatch(0), Event::Dispatch(3)]
                );
                let mut actual = vec![f32::NAN; rows];
                device.read_f32(&output.full_view(), &mut actual).unwrap();
                assert_eq!(bits(&actual), bits(&expected));
            }
        }
    }
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
}

#[test]
fn auxiliary_exhaustion_on_scratch_rolls_back_parameter_without_poison_or_deadlock() {
    let (device, _, control) = mock(4096, 4096);
    let (mut commands, input, output) = one_command(&device);
    let prepared = prepared_bf16(&device, 1, 1);
    commands
        .linear(
            &output.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::ScaledAdd { scale: 2.0 },
        )
        .unwrap();
    // Leave one word: parameter succeeds; the next scratch reservation must fail.
    let blocker = device
        .allocate(AUXILIARY, &vec![0; AUXILIARY_BYTES as usize - 4])
        .unwrap();
    let before = device.stats().unwrap();
    let events = event_count(&control);
    assert!(device.record(&commands).is_err());
    let after = device.stats().unwrap();
    assert_eq!(after.auxiliary_live_bytes, before.auxiliary_live_bytes);
    assert_eq!(after.auxiliary_peak_bytes, u64::from(AUXILIARY_BYTES));
    assert!(!after.poisoned);
    assert_eq!(after.host_read_bytes, before.host_read_bytes);
    assert_eq!(after.host_write_bytes, before.host_write_bytes + 4);
    assert_eq!(
        &control.lock().unwrap().events[events..],
        &[Event::Write(AUXILIARY, u64::from(AUXILIARY_BYTES - 4), 4)]
    );
    let mut actual = [f32::NAN];
    device.read_f32(&output.full_view(), &mut actual).unwrap();
    assert_eq!(actual, [0.0]);
    drop(blocker);
    let batch = device.record(&commands).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 8);
    let submission = device.submit(&batch).unwrap();
    device.wait(&submission).unwrap();
    device.read_f32(&output.full_view(), &mut actual).unwrap();
    assert_eq!(actual, [21.0]);
    drop((submission, batch));
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
}

#[test]
fn elementwise_parameter_validation_and_alias_rejection_never_touch_transport() {
    let (device, _, control) = mock(4096, 4096);
    let gate = device.allocate_f32(4).unwrap();
    let up = device.allocate_f32(4).unwrap();
    let prepared = prepared_bf16(&device, 2, 2);
    let before = device.stats().unwrap();
    let events = event_count(&control);
    for limit in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        assert!(device
            .plan(&Command::SwiGlu {
                gate: gate.full_view(),
                up: up.full_view(),
                limit
            })
            .is_err());
    }
    for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(device
            .plan(&Command::Linear {
                output: gate.view(0, 2).unwrap(),
                input: up.view(0, 2).unwrap(),
                weight: prepared.clone(),
                mode: LinearMode::ScaledAdd { scale }
            })
            .is_err());
    }
    for offset in [0, 1] {
        let mut commands = CommandList::new();
        commands
            .swiglu(
                &gate.view(0, 2).unwrap(),
                &gate.view(offset, 2).unwrap(),
                1.0,
            )
            .unwrap();
        assert!(device.record(&commands).is_err());
        let mut commands = CommandList::new();
        commands
            .linear(
                &gate.view(offset, 2).unwrap(),
                &gate.view(0, 2).unwrap(),
                &prepared,
                LinearMode::ScaledAdd { scale: 1.0 },
            )
            .unwrap();
        assert!(device.record(&commands).is_err());
    }
    assert_eq!(device.stats().unwrap(), before);
    assert_eq!(event_count(&control), events);
}

fn ffn_commands(
    device: &impl ExecutionDevice,
    limit: f32,
    scale: f32,
) -> (CommandList, F32Tensor, F32Tensor) {
    let gate_bytes: Vec<_> = (0..32 * 32)
        .flat_map(|index| {
            let value = ((index % 5) as f32 - 2.0) * 0.25;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let mut up_bytes = Vec::new();
    for row in 0..32 {
        up_bytes.extend_from_slice(&0x3400_u16.to_le_bytes()); // 0.25
        up_bytes.extend((0..32).map(|col| (((row + col) % 5) as i8 - 2) as u8));
    }
    let mut down_bytes = Vec::new();
    for row in 0..4 {
        down_bytes.extend_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        down_bytes.extend((0..32).map(|col| (((row * 3 + col) % 7) as i8 - 3) as u8));
    }
    let mut weights = Vec::new();
    for (bytes, kind, rows, cols) in [
        (&gate_bytes, GgmlType(30), 32, 32),
        (&up_bytes, GgmlType(8), 32, 32),
        (&down_bytes, GgmlType(8), 4, 32),
    ] {
        let encoded = device
            .upload_weight(&Weight {
                bytes,
                kind,
                rows,
                cols,
            })
            .unwrap();
        weights.push(device.prepare_weight(&encoded).unwrap());
    }
    let input = device.allocate_f32(32).unwrap();
    let gate = device.allocate_f32(32).unwrap();
    let up = device.allocate_f32(32).unwrap();
    let output = device.allocate_f32(4).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(
            &gate.full_view(),
            &input.full_view(),
            &weights[0],
            LinearMode::Overwrite,
        )
        .unwrap();
    commands
        .linear(
            &up.full_view(),
            &input.full_view(),
            &weights[1],
            LinearMode::Overwrite,
        )
        .unwrap();
    commands
        .swiglu(&gate.full_view(), &up.full_view(), limit)
        .unwrap();
    commands
        .linear(
            &output.full_view(),
            &gate.full_view(),
            &weights[2],
            LinearMode::ScaledAdd { scale },
        )
        .unwrap();
    (commands, input, output)
}

#[test]
fn bounded_ffn_matches_cpu_reference_across_repeated_resident_batches() {
    let (device, budget, control) = mock(4096, 4096);
    let clone = device.clone();
    drop(device);
    let cpu = CpuExecutionDevice::new();
    for (limit, scale) in [(0.0, 0.5), (1.0, -0.75), (10.0, 0.0)] {
        let (commands, input, output) = ffn_commands(&clone, limit, scale);
        let (cpu_commands, cpu_input, cpu_output) = ffn_commands(&cpu, limit, scale);
        let batch = clone.record(&commands).unwrap();
        let cpu_batch = cpu.record(&cpu_commands).unwrap();
        drop((commands, cpu_commands));
        assert_eq!(batch.len(), 4);
        assert_eq!(clone.stats().unwrap().auxiliary_live_bytes, 24);
        let packed_bytes = clone.stats().unwrap().uploaded_weight_bytes;
        for round in 0..3 {
            let input_values: Vec<f32> = (0..32)
                .map(|col| ((col * 3 + round * 5) % 17) as f32 / 4.0 - 2.0)
                .collect();
            let residual = [round as f32, -3.0, 0.125, 8.0];
            clone.write_f32(&input.full_view(), &input_values).unwrap();
            cpu.write_f32(&cpu_input.full_view(), &input_values)
                .unwrap();
            clone.write_f32(&output.full_view(), &residual).unwrap();
            cpu.write_f32(&cpu_output.full_view(), &residual).unwrap();
            let before = clone.stats().unwrap();
            let events = event_count(&control);
            let submission = clone.submit(&batch).unwrap();
            clone.wait(&submission).unwrap();
            clone.wait(&submission).unwrap();
            let after = clone.stats().unwrap();
            assert_eq!(after.dispatch_count, before.dispatch_count + 5);
            assert_eq!(after.logical_submissions, before.logical_submissions + 1);
            assert_eq!(after.host_write_bytes, before.host_write_bytes);
            assert_eq!(after.host_read_bytes, before.host_read_bytes);
            assert_eq!(after.uploaded_weight_bytes, packed_bytes);
            assert_eq!(after.allocation_bytes, budget.current_bytes());
            assert_eq!(
                &control.lock().unwrap().events[events..],
                &[
                    Event::Dispatch(0),
                    Event::Dispatch(1),
                    Event::Dispatch(2),
                    Event::Dispatch(1),
                    Event::Dispatch(3),
                ]
            );
            cpu.wait(&cpu.submit(&cpu_batch).unwrap()).unwrap();
            let mut actual = [f32::NAN; 4];
            let mut expected = [f32::NAN; 4];
            clone.read_f32(&output.full_view(), &mut actual).unwrap();
            cpu.read_f32(&cpu_output.full_view(), &mut expected)
                .unwrap();
            // This checks adapter lowering against the CPU executor, not native
            // transcendental ISA accuracy. Modest tolerance admits CPU reductions.
            for (value, reference) in actual.into_iter().zip(expected) {
                assert!(value.is_finite() && reference.is_finite());
                assert!((value - reference).abs() <= 1.0e-5 + 2.0e-5 * reference.abs());
            }
        }
    }
    assert_eq!(clone.stats().unwrap().auxiliary_live_bytes, 0);
    assert_eq!(clone.stats().unwrap().tensor_live_bytes, 0);
    assert_eq!(clone.stats().unwrap().weight_live_bytes, 0);
    drop(clone);
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn scaled_add_second_stage_failure_preserves_old_completion_and_quarantines_auxiliary() {
    let (device, budget, control) = mock(4096, 4096);
    let prepared = prepared_bf16(&device, 1, 1);
    let input = device.allocate_f32(1).unwrap();
    let output = device.allocate_f32(1).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(
            &output.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::ScaledAdd { scale: -2.0 },
        )
        .unwrap();
    let batch = device.record(&commands).unwrap();
    assert_eq!(batch.len(), 1);
    let completed = device.submit(&batch).unwrap();
    control.lock().unwrap().fail_dispatch = Some(4);
    let before = device.stats().unwrap();
    assert!(device.submit(&batch).is_err());
    let after = device.stats().unwrap();
    assert_eq!(after.dispatch_attempts, 4);
    assert_eq!(after.dispatch_count, 3);
    assert_eq!(after.logical_submissions, 1);
    assert_eq!(after.host_read_bytes, before.host_read_bytes);
    assert_eq!(after.host_write_bytes, before.host_write_bytes);
    assert_eq!(after.auxiliary_live_bytes, 8);
    device.wait(&completed).unwrap();
    let events = event_count(&control);
    assert!(device.submit(&batch).is_err());
    assert!(device.record(&commands).is_err());
    assert!(device.write_f32(&output.full_view(), &[9.0]).is_err());
    assert!(device.read_f32(&output.full_view(), &mut [0.0]).is_err());
    assert_eq!(event_count(&control), events);
    drop((commands, batch, completed, prepared, input, output));
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 8);
    drop(device);
    assert!(budget.current_bytes() > 0);
    assert_eq!(control.lock().unwrap().quarantine.len(), 1);
    control.lock().unwrap().quarantine.clear();
    assert_eq!(budget.current_bytes(), 0);
}

#[test]
fn cloned_scaled_batches_share_scratch_safely_and_completion_retains_auxiliary() {
    let (device, budget, control) = mock(4096, 4096);
    let prepared = prepared_bf16(&device, 1, 1);
    let input = device.allocate_f32(1).unwrap();
    let output = device.allocate_f32(1).unwrap();
    device.write_f32(&input.full_view(), &[2.0]).unwrap();
    let mut commands = CommandList::new();
    commands
        .linear(
            &output.full_view(),
            &input.full_view(),
            &prepared,
            LinearMode::ScaledAdd { scale: 0.5 },
        )
        .unwrap();
    let batch = device.record(&commands).unwrap();
    drop((prepared, commands));
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let clone = device.clone();
            let batch = batch.clone();
            scope.spawn(move || {
                for _ in 0..5 {
                    clone.wait(&clone.submit(&batch).unwrap()).unwrap();
                }
            });
        }
    });
    let mut actual = [f32::NAN];
    device.read_f32(&output.full_view(), &mut actual).unwrap();
    assert_eq!(actual, [20.0]);
    let programs: Vec<_> = control
        .lock()
        .unwrap()
        .events
        .iter()
        .filter_map(|event| {
            if let Event::Dispatch(program) = event {
                Some(*program)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(programs, [0, 3].repeat(20));
    let completed = device.submit(&batch).unwrap();
    drop((batch, input, output));
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 8);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 8);
    device.wait(&completed).unwrap();
    device.wait(&completed).unwrap();
    drop(completed);
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
    assert_eq!(device.stats().unwrap().tensor_live_bytes, 0);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    assert!(budget.current_bytes() > 0);
    drop(device);
    assert_eq!(budget.current_bytes(), 0);
}
