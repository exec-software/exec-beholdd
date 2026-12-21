//! Recorded CPU image operators with independently calculated small examples.
use super::*;

fn upload(device: &CpuExecutionDevice, values: &[f32]) -> F32TensorView {
    let view = device.allocate_f32(values.len()).unwrap().full_view();
    device.write_f32(&view, values).unwrap();
    view
}

fn read(device: &CpuExecutionDevice, view: &F32TensorView) -> Vec<f32> {
    let mut result = vec![f32::NAN; view.len()];
    device.read_f32(view, &mut result).unwrap();
    result
}

fn execute(device: &CpuExecutionDevice, batch: &RecordedBatch) {
    let submission = device.submit(batch).unwrap();
    device.wait(&submission).unwrap();
}

#[test]
fn affine_population_normalization_then_scaled_residual_read_live_inputs() {
    let device = CpuExecutionDevice::new();
    let input = upload(&device, &[7., 9., 11., 13.]);
    let affine = upload(&device, &[1., -2., 0., 4., -1., 1., 2., -3.]);
    let residual = upload(&device, &[2., -4., 6., 8.]);
    let storage = upload(&device, &[-17., 0., 0., 0., 0., 19.]);
    let output = storage.view(1, 4).unwrap();
    let mut list = CommandList::new();
    list.vision_layer_norm(&output, &input, &affine).unwrap();
    list.scaled_add(&output, &residual, -0.5).unwrap();
    let batch = device.record(&list).unwrap();
    execute(&device, &batch);
    // Mean 10, population variance 5. The affine transform is F32.
    let inv = (5.0f64 + f64::from(1e-6f32)).sqrt().recip();
    let low = (-3.0 * inv) as f32;
    let high = (3.0 * inv) as f32;
    assert_eq!(
        read(&device, &storage),
        [
            -17.,
            low - 1. - 1.,
            (-inv as f32) * -2. + 1. + 2.,
            -1.,
            high * 4. - 3. - 4.,
            19.
        ]
    );
    device.write_f32(&input, &[51.; 4]).unwrap();
    execute(&device, &batch);
    assert_eq!(read(&device, &storage), [-17., -2., 3., -1., -7., 19.]);
}

#[test]
fn block_and_merger_gelu_have_distinct_negative_tails_and_preserve_neighbors() {
    let device = CpuExecutionDevice::new();
    let input = [-17., -9., -8., -3., -1., 0., 1., 3., 8., 9., 19.];
    for (kind, at_one, at_three) in [
        (Gelu::Tanh, 0.841_192, 2.996_362_7),
        (Gelu::Gaussian, 0.841_344_8, 2.995_950_2),
    ] {
        let storage = upload(&device, &input);
        let mut list = CommandList::new();
        list.gelu(&storage.view(1, 9).unwrap(), kind).unwrap();
        execute(&device, &device.record(&list).unwrap());
        let expected = [
            -17.,
            0.,
            0.,
            at_three - 3.,
            at_one - 1.,
            0.,
            at_one,
            at_three,
            8.,
            9.,
            19.,
        ];
        for (actual, expected) in read(&device, &storage).into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "{kind:?} {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn attention_reads_future_patches_and_scales_each_head_independently() {
    let device = CpuExecutionDevice::new();
    let q = upload(&device, &[1., 0., 1., 0.]);
    let k = upload(
        &device,
        &[0., 0., 0., 0., 0., 0., 2f32.sqrt() * 3f32.ln(), 0.],
    );
    let v = upload(&device, &[2., 0., 0., 4., 6., -2., 4., 0.]);
    let dst = upload(&device, &[-73.; 4]);
    let mut list = CommandList::new();
    list.image_attention(&dst, &q, &k, &v, 2).unwrap();
    let batch = device.record(&list).unwrap();
    execute(&device, &batch);
    // Uniform first head and 1:3 odds on the second.
    let first = read(&device, &dst);
    for (&actual, expected) in first.iter().zip([4., -1., 3., 1.]) {
        assert!((actual - expected).abs() < 1e-6);
    }
    device
        .write_f32(&k.view(4, 1).unwrap(), &[f32::MAX])
        .unwrap();
    device.write_f32(&q.view(0, 1).unwrap(), &[2.]).unwrap();
    assert!(device.submit(&batch).is_err());
    assert_eq!(read(&device, &dst), first);
}

#[test]
fn tiled_f16_rows_overwrite_exact_subviews_and_preserve_the_last_partial_tile() {
    let device = CpuExecutionDevice::new();
    let x = upload(&device, &[2., -3., 4.]);
    let storage = upload(&device, &[71., 0., 0., 0., 73.]);
    // [1, 0, -1], [0.5, 1, 2], [0, -1, 0.5] in little-endian binary16.
    let words = [
        0x3c00u16, 0, 0xbc00, 0x3800, 0x3c00, 0x4000, 0, 0xbc00, 0x3800,
    ];
    let mut list = CommandList::new();
    for (i, tile) in words.chunks(6).enumerate() {
        let bytes: Vec<_> = tile.iter().flat_map(|x| x.to_le_bytes()).collect();
        let rows = tile.len() / 3;
        let encoded = device
            .upload_weight(&Weight {
                bytes: &bytes,
                kind: GgmlType(1),
                rows,
                cols: 3,
            })
            .unwrap();
        let weight = device.prepare_weight(&encoded).unwrap();
        list.linear(
            &storage.view(1 + i * 2, rows).unwrap(),
            &x,
            &weight,
            LinearMode::Overwrite,
        )
        .unwrap();
    }
    execute(&device, &device.record(&list).unwrap());
    assert_eq!(read(&device, &storage), [71., -2., 6., 5., 73.]);
}

#[test]
fn malformed_and_foreign_views_leave_the_list_unchanged_and_cpu_aliases_snapshot() {
    let device = CpuExecutionDevice::new();
    let other = CpuExecutionDevice::new();
    let x = upload(&device, &[1., 2., 3., 4.]);
    let y = upload(&other, &[0.; 4]);
    let short = x.view(0, 3).unwrap();
    let empty = x.view(4, 0).unwrap();
    let affine = upload(&device, &[1.; 8]);
    let mut list = CommandList::new();
    assert!(list.scaled_add(&x, &short, 1.).is_err());
    assert!(list.scaled_add(&x, &x, f32::INFINITY).is_err());
    assert!(list.gelu(&empty, Gelu::Gaussian).is_err());
    assert!(list.vision_layer_norm(&x, &x, &x).is_err());
    assert!(list.vision_layer_norm(&x, &short, &affine).is_err());
    for heads in [0, 3, 5] {
        assert!(list.image_attention(&x, &x, &x, &x, heads).is_err());
    }
    for bad in [&empty, &short] {
        assert!(list.image_attention(&x, &x, bad, bad, 2).is_err());
    }
    assert!(list.image_attention(&x, &x, &x, &affine, 2).is_err());
    assert!(list.image_attention(&x, &x, &x, &y, 2).is_err());
    assert!(list.vision_layer_norm(&y, &x, &affine).is_err());
    assert!(list.scaled_add(&x, &y, 1.).is_err());
    assert!(list.is_empty());
    list.scaled_add(&x.view(1, 3).unwrap(), &short, 2.).unwrap();
    assert!(list.gelu(&y, Gelu::Tanh).is_err());
    assert_eq!(list.len(), 1);
    assert!(other.record(&list).is_err());
    execute(&device, &device.record(&list).unwrap());
    assert_eq!(read(&device, &x), [1., 4., 7., 10.]);
}

#[test]
fn copy_snapshots_live_source_bits_and_preserves_neighbors() {
    let device = CpuExecutionDevice::new();
    let row = upload(&device, &[7.; 8]);
    let src = row.view(1, 5).unwrap();
    let dst = row.view(2, 5).unwrap();
    let mut list = CommandList::new();
    list.copy_f32(&dst, &src).unwrap();
    let batch = device.record(&list).unwrap();
    assert_eq!(batch.len(), 1);
    let bits = [0x8000_0000, 1, 0xff80_0000, 0x7fc0_1357, 0xff81_2345];
    device.write_f32(&src, &bits.map(f32::from_bits)).unwrap();
    execute(&device.clone(), &batch);
    let actual: Vec<_> = read(&device, &row).into_iter().map(f32::to_bits).collect();
    assert_eq!(&actual[..2], &[7f32.to_bits(), bits[0]]);
    assert_eq!(&actual[2..7], &bits);
    assert_eq!(actual[7], 7f32.to_bits());
}

#[test]
fn copy_rejects_mismatched_empty_oversized_and_foreign_views_before_binding() {
    let device = CpuExecutionDevice::new();
    let other = CpuExecutionDevice::new();
    let row = device.allocate_f32(4097).unwrap().full_view();
    let foreign = other.allocate_f32(4096).unwrap().full_view();
    let full = row.view(1, 4096).unwrap();
    let empty = row.view(1, 0).unwrap();
    assert!(device.clone().owns_view(&full));
    assert!(!other.owns_view(&full));
    let mut list = CommandList::new();
    assert!(list.copy_f32(&empty, &empty).is_err());
    assert!(list.copy_f32(&row, &row).is_err());
    assert!(list.copy_f32(&full, &row.view(0, 4095).unwrap()).is_err());
    assert!(list.copy_f32(&full, &foreign).is_err());
    assert!(list.is_empty());
    assert!(list.owner().is_none());
    list.copy_f32(&foreign, &foreign).unwrap();
    assert!(device.record(&list).is_err());
    execute(&other, &other.record(&list).unwrap());
}
