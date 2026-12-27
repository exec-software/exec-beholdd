//! Descriptor and ownership checks only. The recorder refuses reads and dispatch.
use super::profile_tests::recorder;
use super::*;

const VISION: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlVisionProbe;

fn region(device: &NativeExecutionDevice, view: &F32TensorView) -> BufferRegion {
    device.tensor_region(view, "test view").unwrap().1
}

fn native(batch: &RecordedBatch) -> &[NativeDispatch] {
    let Dispatches::Ordered(commands) = BatchView::recorded(batch).unwrap().dispatches else {
        panic!("expected an ordered vision recording")
    };
    assert_disjoint(commands);
    commands
}

fn assert_disjoint(commands: &[NativeDispatch]) {
    for op in commands {
        for i in 0..3 {
            assert!(op.bindings[i].length > 0);
            for j in 0..i {
                assert!(!overlaps(op.bindings[i], op.bindings[j]));
            }
        }
    }
}

fn refused(device: &NativeExecutionDevice, list: &CommandList) {
    let before = device.stats().unwrap();
    assert!(device.record(list).is_err());
    assert_eq!(device.stats().unwrap(), before);
}

fn f16(device: &NativeExecutionDevice, rows: usize, cols: usize) -> PreparedWeight {
    let encoded = device
        .upload_weight(&Weight {
            bytes: &vec![0; rows * cols * 2],
            kind: GgmlType(1),
            rows,
            cols,
        })
        .unwrap();
    device.prepare_weight(&encoded).unwrap()
}

#[test]
fn isolated_program_ids_and_f16_admission_leave_text_profiles_unchanged() {
    use NativeExecutionProfile::*;
    let library = VISION.programs();
    assert_eq!(library.len(), 10);
    assert_eq!(library[0], kernels::vision_f16::program_bytes());
    let text = Qwen3VlProbe.programs();
    assert_eq!(library[3], text[3]);
    assert_eq!(library[5], text[13]);
    assert_eq!(&library[6..], &text[6..10]);
    let refs: Vec<_> = library.iter().map(Vec::as_slice).collect();
    assert_eq!(shader_library_bytes(&refs).unwrap(), 8192);
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 4097,
        tensor_capacity_bytes: 1,
        auxiliary_capacity_bytes: 1,
    };
    // Two shader pages, one IB, four data, six guard pages.
    assert_eq!(
        config.allocation_bytes_for_profile(VISION).unwrap(),
        13 * 4096
    );
    for profile in [DenseQwen3, Qwen35Probe, Qwen3VlProbe] {
        let programs = profile.programs();
        for slot in [0, 1, 2, 4] {
            assert!(!programs.contains(&library[slot]));
        }
        let device = recorder(profile);
        assert!(!device.supports(GgmlType(1)));
        assert!(device
            .upload_weight(&Weight {
                bytes: &[0; 4],
                kind: GgmlType(1),
                rows: 1,
                cols: 2,
            })
            .is_err());
        let x = device.allocate_f32(12).unwrap();
        let a = x.view(0, 3).unwrap();
        let b = x.view(3, 3).unwrap();
        let ab = x.view(6, 6).unwrap();
        let mut list = CommandList::new();
        list.gelu(&a, Gelu::Tanh).unwrap();
        refused(&device, &list);
        let mut list = CommandList::new();
        list.vision_layer_norm(&a, &b, &ab).unwrap();
        refused(&device, &list);
        let mut list = CommandList::new();
        list.image_attention(&a, &b, &ab.view(0, 3).unwrap(), &ab.view(3, 3).unwrap(), 1)
            .unwrap();
        refused(&device, &list);
        let mut list = CommandList::new();
        list.scaled_add(&a, &b, 1.).unwrap();
        if profile == Qwen3VlProbe {
            let batch = device.record(&list).unwrap();
            assert_eq!(native(&batch)[0].program, 3);
        } else {
            refused(&device, &list);
        }
    }
    let device = recorder(VISION);
    let x = device.allocate_f32(8).unwrap();
    let out = x.view(0, 4).unwrap();
    let input = x.view(4, 4).unwrap();
    let mut list = CommandList::new();
    list.swiglu(&out, &input, 0.).unwrap();
    refused(&device, &list);
    let mut list = CommandList::new();
    list.rmsnorm(&out, &input, None, 1e-6).unwrap();
    refused(&device, &list);
}

#[test]
fn standalone_gelu_retains_both_dummy_descriptors_and_the_exact_output_view() {
    for (profile, tanh, gaussian) in [(VISION, 2, 4), (MULTIMODAL, 16, 17)] {
        let device = recorder(profile);
        for (kind, program) in [(Gelu::Tanh, tanh), (Gelu::Gaussian, gaussian)] {
            let storage = device.allocate_f32(67).unwrap();
            let dst = storage.view(1, 65).unwrap();
            let mut list = CommandList::new();
            list.gelu(&dst, kind).unwrap();
            let before = device.stats().unwrap();
            let batch = device.record(&list).unwrap();
            assert!(batch.payload::<NativeSingleBatch>().is_some());
            let [op] = native(&batch) else {
                panic!("expected one GELU dispatch")
            };
            assert_eq!((op.program, op.scalars, op.groups), (program, [65, 1], 2));
            let [zero, one, output] = op.bindings;
            assert_eq!((zero.slot, zero.offset, zero.length), (AUXILIARY, 0, 4));
            assert_eq!((one.slot, one.offset, one.length), (AUXILIARY, 4, 4));
            assert_eq!(output, region(&device, &dst));
            drop((list, dst, storage));
            let live = device.stats().unwrap();
            assert_eq!(live.host_write_bytes - before.host_write_bytes, 8);
            assert_eq!(
                (live.tensor_live_bytes, live.auxiliary_live_bytes),
                (67 * 4, 8)
            );
            assert_eq!((live.host_read_bytes, live.dispatch_attempts), (0, 0));
            drop(batch);
            let retired = device.stats().unwrap();
            assert_eq!(
                (retired.tensor_live_bytes, retired.auxiliary_live_bytes),
                (0, 0)
            );
        }
    }
}

#[test]
fn full_affine_row_unary_dummies_and_partial_wave_dispatches_are_disjoint() {
    let device = recorder(VISION);
    let n = 4608;
    let storage = device.allocate_f32(4 * n + 2).unwrap();
    let input = storage.view(1, n).unwrap();
    let params = storage.view(1 + n, 2 * n).unwrap();
    let out = storage.view(1 + 3 * n, n).unwrap();
    let mut list = CommandList::new();
    list.vision_layer_norm(&out, &input, &params).unwrap();
    list.gelu(&out.view(0, 4304).unwrap(), Gelu::Tanh).unwrap();
    list.gelu(&out, Gelu::Gaussian).unwrap();
    list.scaled_add(
        &out.view(0, 4096).unwrap(),
        &input.view(0, 4096).unwrap(),
        1.,
    )
    .unwrap();
    let before = device.stats().unwrap();
    let batch = device.record(&list).unwrap();
    let ops = native(&batch);
    assert_eq!(ops.len(), 4);
    assert_eq!(
        ops[0].bindings,
        [
            region(&device, &input),
            region(&device, &params),
            region(&device, &out)
        ]
    );
    for (op, (slot, elements, groups)) in
        ops.iter()
            .zip([(1, 4608, 1), (2, 4304, 68), (4, 4608, 72), (3, 4096, 64)])
    {
        assert_eq!(
            (op.program, op.scalars, op.groups),
            (slot, [elements, 1], groups)
        );
        assert_eq!(
            op.bindings[2],
            region(&device, &out.view(0, elements as usize).unwrap())
        );
    }
    for dummy in &ops[1].bindings[..2] {
        assert_eq!((dummy.slot, dummy.length), (AUXILIARY, 4));
    }
    assert_eq!(ops[1].bindings[..2], ops[2].bindings[..2]);
    assert_eq!(ops[3].bindings[0], ops[1].bindings[1]); // Interned 1.0.
    assert_eq!(
        ops[3].bindings[1],
        region(&device, &input.view(0, 4096).unwrap())
    );
    let live = device.stats().unwrap();
    assert_eq!(live.host_write_bytes - before.host_write_bytes, 8);
    assert_eq!(live.auxiliary_live_bytes, 8);
    assert_eq!(live.dispatch_attempts, 0);
    drop(batch);
    assert_eq!(device.stats().unwrap().auxiliary_live_bytes, 0);
}

#[test]
fn every_image_head_sees_all_frame_rows_without_padding_or_neighbor_heads() {
    let device = recorder(VISION);
    // A frame with the real 16 x 72 head layout, then a 65-row frame
    // crossing a score workgroup boundary within the small recording arena.
    for (heads, dim, rows) in [(16usize, 72usize, 4usize), (2, 8, 65)] {
        let width = heads * dim;
        let span = rows * width;
        let buffer = device.allocate_f32(2 * (width + span) + 2).unwrap();
        let q = buffer.view(1, width).unwrap();
        let k = buffer.view(1 + width, span).unwrap();
        let v = buffer.view(1 + width + span, span).unwrap();
        let dst = buffer.view(1 + width + 2 * span, width).unwrap();
        let mut list = CommandList::new();
        list.image_attention(&dst, &q, &k, &v, heads).unwrap();
        let batch = device.record(&list).unwrap();
        assert!(batch.payload::<NativeAttentionBatch>().is_some());
        let ops = attention_commands(&batch);
        assert_disjoint(&ops);
        assert_eq!(ops.len(), 3 * heads);
        for (head, sequence) in ops.chunks_exact(3).enumerate() {
            let [score, softmax, value] = sequence else {
                unreachable!()
            };
            let col = head * dim;
            let len = (rows - 1) * width + dim;
            assert_eq!((score.program, softmax.program, value.program), (7, 8, 9));
            assert_eq!(score.scalars, [dim as u32, width as u32]);
            assert_eq!(softmax.scalars, [rows as u32, 1]);
            assert_eq!(value.scalars, [rows as u32, width as u32]);
            assert_eq!(score.groups, rows.div_ceil(64) as u32);
            assert_eq!(softmax.groups, 1);
            assert_eq!(value.groups, dim.div_ceil(64) as u32);
            assert_eq!(
                score.bindings[0],
                region(&device, &q.view(col, dim).unwrap())
            );
            assert_eq!(
                score.bindings[1],
                region(&device, &k.view(col, len).unwrap())
            );
            assert_eq!(score.bindings[2].length as usize, 8 * rows);
            assert_eq!(score.bindings[2].offset % 8, 0);
            assert_eq!(softmax.bindings[1], score.bindings[2]);
            assert_eq!(softmax.bindings[2].length as usize, 4 * rows);
            assert_eq!(value.bindings[0], softmax.bindings[2]);
            assert_eq!(
                value.bindings[1],
                region(&device, &v.view(col, len).unwrap())
            );
            assert_eq!(
                value.bindings[2],
                region(&device, &dst.view(col, dim).unwrap())
            );
        }
        assert_eq!(
            device.stats().unwrap().auxiliary_live_bytes,
            (12 * rows + 8) as u64
        );
    }
    let after = device.stats().unwrap();
    assert_eq!(
        (after.tensor_live_bytes, after.auxiliary_live_bytes),
        (0, 0)
    );
    assert_eq!((after.dispatch_attempts, after.host_read_bytes), (0, 0));
}

#[test]
fn f16_tiles_reuse_one_input_and_cover_only_the_declared_output_rows() {
    let device = recorder(VISION);
    let cols = 1152;
    let x = device
        .allocate_f32(cols + 2)
        .unwrap()
        .view(1, cols)
        .unwrap();
    let y = device.allocate_f32(67).unwrap().view(1, 65).unwrap();
    let mut list = CommandList::new();
    for (start, rows) in [(0, 64), (64, 1)] {
        list.linear(
            &y.view(start, rows).unwrap(),
            &x,
            &f16(&device, rows, cols),
            LinearMode::Overwrite,
        )
        .unwrap();
    }
    let batch = device.record(&list).unwrap();
    drop(list);
    let ops = native(&batch);
    assert_eq!(ops.len(), 2);
    for (op, (start, rows)) in ops.iter().zip([(0, 64), (64, 1)]) {
        assert_eq!(
            (op.program, op.groups, op.scalars),
            (0, 1, [cols as u32, rows as u32])
        );
        assert_eq!(op.bindings[0].slot, WEIGHTS);
        assert_eq!(op.bindings[0].length as usize, 2 * cols * rows);
        assert_eq!(op.bindings[1], region(&device, &x));
        assert_eq!(
            op.bindings[2],
            region(&device, &y.view(start, rows).unwrap())
        );
    }
    assert!(!overlaps(ops[0].bindings[0], ops[1].bindings[0]));
    assert_eq!(device.stats().unwrap().uploaded_weight_bytes, 149_760);
    drop(batch);
    assert_eq!(device.stats().unwrap().weight_live_bytes, 0);
    let wide = device.allocate_f32(4608).unwrap().full_view();
    let small = x.view(0, 3).unwrap();
    let weight = f16(&device, 4608, 3);
    let mut list = CommandList::new();
    list.linear(&wide, &small, &weight, LinearMode::Overwrite)
        .unwrap();
    let wide_batch = device.record(&list).unwrap();
    assert_eq!(native(&wide_batch)[0].groups, 72);
    list.linear(&wide, &small, &weight, LinearMode::ScaledAdd { scale: 1. })
        .unwrap();
    refused(&device, &list);
    for bytes in [7, 9] {
        let before = device.stats().unwrap();
        assert!(device
            .upload_weight(&Weight {
                bytes: &vec![0; bytes],
                kind: GgmlType(1),
                rows: 2,
                cols: 2
            })
            .is_err());
        assert_eq!(device.stats().unwrap(), before);
    }
}

#[test]
fn bad_image_views_and_unsupported_shapes_fail_before_any_parameter_upload() {
    let device = recorder(VISION);
    let storage = device.allocate_f32(20_000).unwrap();
    let input = storage.view(0, 32).unwrap();
    let partial = storage.view(31, 32).unwrap();
    let dst = storage.view(64, 32).unwrap();
    let params = storage.view(96, 64).unwrap();
    let other = recorder(VISION);
    for case in 0..9 {
        let mut list = CommandList::new();
        // This operation would otherwise acquire two immutable dummy SRDs.
        list.gelu(&dst, Gelu::Gaussian).unwrap();
        match case {
            0 => list.vision_layer_norm(&partial, &input, &params),
            1 => list.vision_layer_norm(&dst, &input, &storage.view(95, 64).unwrap()),
            2 => list.vision_layer_norm(&dst, &input, &storage.view(0, 64).unwrap()),
            3 => list.scaled_add(&partial, &input, 1.),
            4 => list.image_attention(&dst, &input, &params, &storage.view(95, 64).unwrap(), 1),
            5 => list.image_attention(&dst, &input, &storage.view(0, 64).unwrap(), &params, 1),
            6 => list.gelu(&storage.view(0, 4609).unwrap(), Gelu::Tanh),
            7 => list.scaled_add(
                &storage.view(0, 4097).unwrap(),
                &storage.view(4097, 4097).unwrap(),
                1.,
            ),
            _ => list.vision_layer_norm(
                &storage.view(0, 4609).unwrap(),
                &storage.view(4609, 4609).unwrap(),
                &storage.view(9218, 9218).unwrap(),
            ),
        }
        .unwrap();
        refused(&device, &list);
        refused(&other, &list);
    }
}

const MULTIMODAL: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlMultimodalProbe;

#[test]
fn multimodal_library_preserves_text_slots_appends_only_new_programs_and_charges_four_pages() {
    use NativeExecutionProfile::*;
    let library = MULTIMODAL.programs();
    let vision = VISION.programs();
    assert_eq!(library.len(), 19);
    assert_eq!(&library[..14], Qwen3VlProbe.programs().as_slice());
    for (slot, original) in [(14, 0), (15, 1), (16, 2), (17, 4)] {
        assert_eq!(library[slot], vision[original]);
    }
    assert_eq!(library[18].len(), 404);
    let refs: Vec<_> = library.iter().map(Vec::as_slice).collect();
    assert_eq!(shader_library_bytes(&refs).unwrap(), 16_384);
    let config = NativeExecutionConfig {
        weight_capacity_bytes: 4097,
        tensor_capacity_bytes: 1,
        auxiliary_capacity_bytes: 1,
    };
    // Four shader pages, one IB, four data pages and six guards.
    assert_eq!(
        config.allocation_bytes_for_profile(MULTIMODAL).unwrap(),
        15 * 4096
    );
    for profile in [DenseQwen3, Qwen35Probe, Qwen3VlProbe, Qwen3VlVisionProbe] {
        assert!(!profile.programs().contains(&library[18]));
        let device = recorder(profile);
        let x = device.allocate_f32(2).unwrap();
        let mut list = CommandList::new();
        list.copy_f32(&x.view(0, 1).unwrap(), &x.view(1, 1).unwrap())
            .unwrap();
        refused(&device, &list);
    }
    for kind in [12, 13, 14, 23].map(GgmlType) {
        assert_eq!(
            MULTIMODAL.linear_program(kind).unwrap(),
            Qwen3VlProbe.linear_program(kind).unwrap()
        );
        assert_eq!(
            MULTIMODAL.packed_size(kind, 65, 256).unwrap(),
            Qwen3VlProbe.packed_size(kind, 65, 256).unwrap()
        );
    }
    assert_eq!(
        MULTIMODAL.embedding_layout(GgmlType(12), 4096).unwrap(),
        (10, 16 * 144, 64)
    );
    assert!(MULTIMODAL.embedding_layout(GgmlType(1), 4096).is_err());
}

#[test]
fn one_queue_records_wide_vision_output_then_handoff_and_language_ops() {
    let device = recorder(MULTIMODAL);
    let storage = device.allocate_f32(5 * 4608).unwrap();
    let input = storage.view(0, 3).unwrap();
    let projected = storage.view(4608, 4608).unwrap();
    let normalized = storage.view(2 * 4608, 4608).unwrap();
    let params = storage.view(3 * 4608, 2 * 4608).unwrap();
    let weight = f16(&device, 4608, 3);
    let mut list = CommandList::new();
    list.linear(&projected, &input, &weight, LinearMode::Overwrite)
        .unwrap();
    list.vision_layer_norm(&normalized, &projected, &params)
        .unwrap();
    list.gelu(&normalized, Gelu::Tanh).unwrap();
    list.gelu(&normalized, Gelu::Gaussian).unwrap();
    let feature = normalized.view(0, 4096).unwrap();
    let hidden = storage.view(0, 4096).unwrap();
    list.copy_f32(&hidden, &feature).unwrap();
    list.scaled_add(&hidden, &feature, 1.).unwrap();
    list.rmsnorm(&projected.view(0, 4096).unwrap(), &hidden, None, 1e-6)
        .unwrap();
    let batch = device.record(&list).unwrap();
    let ops = native(&batch);
    assert_eq!(
        ops.iter().map(|op| op.program).collect::<Vec<_>>(),
        [14, 15, 16, 17, 18, 3, 4]
    );
    assert_eq!(ops[0].groups, 72);
    assert_eq!(ops[4].bindings[0], ops[2].bindings[0]);
    assert_eq!(ops[4].bindings[2], ops[5].bindings[2]);
    assert_eq!(ops[5].bindings[2], ops[6].bindings[1]);
    list.linear(
        &projected,
        &input,
        &weight,
        LinearMode::ScaledAdd { scale: 1. },
    )
    .unwrap();
    refused(&device, &list);
}

#[test]
fn resident_copy_records_exact_views_with_one_interned_dummy_and_no_payload_io() {
    let device = recorder(MULTIMODAL);
    let other = recorder(MULTIMODAL);
    let rows = device.allocate_f32(8195).unwrap();
    let src = rows.view(1, 4096).unwrap();
    let dst = rows.view(4098, 4096).unwrap();
    let before = device.stats().unwrap();
    assert!(device.clone().owns_view(&src));
    assert!(!other.owns_view(&src));
    assert_eq!(device.stats().unwrap(), before);
    let sizes = [1usize, 63, 64, 65, 4096];
    let mut list = CommandList::new();
    for n in sizes {
        list.copy_f32(&dst.view(0, n).unwrap(), &src.view(0, n).unwrap())
            .unwrap();
    }
    refused(&other, &list);
    let batch = device.clone().record(&list).unwrap();
    let ops = native(&batch);
    assert_eq!((batch.len(), ops.len()), (sizes.len(), sizes.len()));
    let dummy = ops[0].bindings[0];
    assert_eq!((dummy.slot, dummy.length), (AUXILIARY, 4));
    for (op, n) in ops.iter().zip(sizes) {
        assert_eq!(
            (op.program, op.scalars, op.groups),
            (18, [n as u32, 1], n.div_ceil(64) as u32)
        );
        assert_eq!(
            op.bindings,
            [
                dummy,
                region(&device, &src.view(0, n).unwrap()),
                region(&device, &dst.view(0, n).unwrap())
            ]
        );
    }
    let live = device.stats().unwrap();
    assert_eq!(live.host_write_bytes - before.host_write_bytes, 4);
    assert_eq!(
        (
            live.auxiliary_live_bytes,
            live.host_read_bytes,
            live.dispatch_attempts
        ),
        (4, 0, 0)
    );
    // The invalid final copy must prevent even the earlier dummy upload.
    list.copy_f32(&rows.view(2, 4096).unwrap(), &src).unwrap();
    refused(&device, &list);
    drop((list, rows, src, dst));
    assert_eq!(
        device.stats().unwrap().tensor_live_bytes,
        live.tensor_live_bytes
    );
    drop(batch);
    let after = device.stats().unwrap();
    assert_eq!(
        (after.tensor_live_bytes, after.auxiliary_live_bytes),
        (0, 0)
    );
}
