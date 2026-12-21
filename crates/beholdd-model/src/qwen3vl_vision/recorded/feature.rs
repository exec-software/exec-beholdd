//! The four views hold one allocation alive on their originating device.
//! Only the decoder can borrow them outside the encoder.
use super::*;

/// Device-resident output of [`DeviceVisionPlan::encode_resident`]. Each
/// matrix contains a row of 4,096 values per merged cell in raster order.
/// Keep the encoding device available to consume these features.
#[derive(Debug)]
pub struct ResidentVisionFeatures {
    text_checkpoint_id: CheckpointId,
    width: usize,
    height: usize,
    merged: F32TensorView,
    deepstack: [F32TensorView; 3],
}

impl ResidentVisionFeatures {
    pub(super) fn allocate(
        device: &dyn ExecutionDevice,
        text_checkpoint_id: CheckpointId,
        width: usize,
        height: usize,
        row_width: usize,
    ) -> Result<Self> {
        let len = width
            .checked_mul(height)
            .and_then(|cells| cells.checked_mul(row_width))
            .context("vision matrix size overflow")?;
        let total = len
            .checked_mul(1 + DEEPSTACK.len())
            .context("vision feature size overflow")?;
        let storage = device.allocate_f32(total)?;
        Ok(Self {
            text_checkpoint_id,
            width,
            height,
            merged: storage.view(0, len)?,
            deepstack: [
                storage.view(len, len)?,
                storage.view(2 * len, len)?,
                storage.view(3 * len, len)?,
            ],
        })
    }

    /// Identity of the language model paired with the visual encoder at bind time.
    pub fn text_checkpoint_id(&self) -> CheckpointId {
        self.text_checkpoint_id
    }

    /// Number of merged features across the image.
    pub fn grid_width(&self) -> usize {
        self.width
    }

    /// Number of merged features down the image.
    pub fn grid_height(&self) -> usize {
        self.height
    }

    pub(crate) fn merged(&self) -> &F32TensorView {
        &self.merged
    }

    pub(crate) fn deepstack(&self) -> &[F32TensorView; 3] {
        &self.deepstack
    }

    /// Synthetic rows may use a smaller decoder width than the full projector.
    #[cfg(test)]
    pub(crate) fn for_test(
        device: &dyn ExecutionDevice,
        text_checkpoint_id: CheckpointId,
        width: usize,
        height: usize,
        merged: &[f32],
        deepstack: &[Vec<f32>; 3],
    ) -> Result<Self> {
        let axis = 1..=IMAGE_SIZE / PATCH / MERGE;
        ensure!(
            axis.contains(&width) && axis.contains(&height),
            "invalid synthetic image grid"
        );
        let len = merged.len();
        ensure!(
            len > 0
                && len.is_multiple_of(width * height)
                && deepstack.iter().all(|v| v.len() == len)
                && merged
                    .iter()
                    .chain(deepstack.iter().flatten())
                    .all(|x| x.is_finite()),
            "invalid synthetic feature rows"
        );
        let features = Self::allocate(
            device,
            text_checkpoint_id,
            width,
            height,
            len / (width * height),
        )?;
        device.write_f32(features.merged(), merged)?;
        for (view, tap) in features.deepstack().iter().zip(deepstack) {
            device.write_f32(view, tap)?;
        }
        Ok(features)
    }
}

#[cfg(test)]
impl Qwen3VlProjector {
    /// Header-only fixture for admission and planning. Its placeholder
    /// locators cannot execute the encoder.
    pub(crate) fn for_test(text_checkpoint_id: CheckpointId, placeholder: &GgufTensor) -> Self {
        Self {
            profile: Profile::Vl8,
            text_checkpoint_id,
            patch_weights: [placeholder.clone(), placeholder.clone()],
            patch_bias: placeholder.clone(),
            position_embedding: placeholder.clone(),
            encoder: BTreeMap::new(),
            payload: 0,
            largest: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beholdd_backend::execution::CpuExecutionDevice;
    use beholdd_format::WeightRange;
    use beholdd_memory::ResidentWeight;
    use std::{
        fs,
        io::Write,
        sync::atomic::{AtomicUsize, Ordering},
    };

    // Open a one-element GGUF to obtain genuine opaque checkpoint identities.
    fn fixture() -> Result<Gguf> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "vl-feature-{}-{}.gguf",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.push(b'x');
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(F32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 4, 0);
        fs::File::create_new(&path)?.write_all(&bytes)?;
        let result = Gguf::open_single(&path);
        fs::remove_file(path)?;
        result
    }

    struct NoReads(CheckpointId);

    impl WeightSource for NoReads {
        fn checkpoint_id(&self) -> CheckpointId {
            self.0
        }

        fn load_range(&self, _: &WeightRange, _: WeightAccess) -> Result<ResidentWeight> {
            panic!("resident image admission must precede weight reads")
        }
    }

    #[test]
    fn four_views_keep_distinct_rows_on_the_original_device() -> Result<()> {
        let id = fixture()?.checkpoint_id();
        let device = CpuExecutionDevice::new();
        let other = CpuExecutionDevice::new();
        let merged: Vec<_> = (0..6 * 128).map(|i| i as f32).collect();
        let mut taps = std::array::from_fn(|i| vec![-1. - i as f32; merged.len()]);
        let make = |taps: &[Vec<f32>; 3]| {
            ResidentVisionFeatures::for_test(&device, id, 3, 2, &merged, taps)
        };
        let rows = make(&taps)?;
        assert_eq!(rows.text_checkpoint_id(), id);
        assert_eq!((rows.grid_width(), rows.grid_height()), (3, 2));
        let views = std::iter::once(rows.merged()).chain(rows.deepstack());
        let mut got = vec![f32::NAN; merged.len()];
        for (i, (view, expected)) in views.zip(std::iter::once(&merged).chain(&taps)).enumerate() {
            assert_eq!(view.offset(), i * merged.len());
            assert_eq!(view.len(), merged.len());
            assert!(device.owns_view(view));
            assert!(!other.owns_view(view));
            device.read_f32(view, &mut got)?;
            assert_eq!(&got, expected);
        }
        taps[2][0] = f32::NAN;
        assert!(make(&taps).is_err());
        taps[2].remove(0);
        assert!(make(&taps).is_err());
        assert!(ResidentVisionFeatures::for_test(&device, id, 0, 2, &merged, &taps).is_err());
        Ok(())
    }

    #[test]
    fn resident_admission_moves_only_features_and_refuses_before_reads() -> Result<()> {
        let projector = fixture()?;
        let text = fixture()?;
        let model = Qwen3VlProjector::for_test(text.checkpoint_id(), projector.get("x").unwrap());
        let plan = model.device_plan(64, 96)?;
        assert_eq!(plan.text_checkpoint_id(), text.checkpoint_id());
        assert_ne!(plan.text_checkpoint_id(), model.checkpoint_id());
        assert_eq!((plan.grid_width(), plan.grid_height()), (2, 3));
        let host = plan.memory();
        let need = plan.resident_memory();
        assert_eq!(need.feature_bytes, 4 * 4 * 6 * 4096);
        assert_eq!(
            need,
            DeviceVisionMemory {
                tensor_bytes: host.tensor_bytes + host.feature_bytes,
                host_bytes: host.host_bytes - host.feature_bytes,
                ..host
            }
        );
        let device = CpuExecutionDevice::new();
        let source = NoReads(projector.checkpoint_id());
        let rgb = vec![0; 64 * 96 * 3];
        let refuse = |source: &NoReads, rgb: &[u8], limits| {
            plan.encode_resident(&device, source, rgb, limits, &mut || Ok(()))
                .unwrap_err()
        };
        assert!(refuse(&NoReads(text.checkpoint_id()), &rgb, need)
            .to_string()
            .contains("checkpoint"));
        assert!(refuse(&source, &rgb[1..], need).to_string().contains("RGB"));
        for field in 0..5 {
            let mut limits = need;
            match field {
                0 => limits.tensor_bytes -= 1,
                1 => limits.packed_bytes -= 1,
                2 => limits.host_bytes -= 1,
                3 => limits.source_tile_bytes -= 1,
                _ => limits.feature_bytes -= 1,
            }
            assert!(refuse(&source, &rgb, limits)
                .to_string()
                .contains("exceeds limits"));
        }
        let mut polls = 0;
        let error = plan
            .encode_resident(&device, &source, &rgb, need, &mut || {
                polls += 1;
                ensure!(polls < 2, "cancel after feature allocation");
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "cancel after feature allocation");
        Ok(())
    }
}
