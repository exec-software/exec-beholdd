//! Fixed-size replay of one validated attention command. Mixed lists expand
//! the same geometry once, into their already reserved ordered dispatch list.

use super::*;

pub(super) fn workspace_bytes(
    config: &IncrementalAttentionConfig,
) -> Result<usize, ExecutionError> {
    config
        .query_start
        .checked_add(config.n_query_positions)
        .and_then(|end| end.checked_mul(12))
        .and_then(|bytes| bytes.checked_add(4))
        .ok_or_else(|| ExecutionError::Shape("native attention workspace overflows".into()))
}

pub(super) struct NativeAttentionBatch {
    pub(super) plan: AttentionDispatches,
    workspace: Arc<Allocation>,
    _scale: Arc<Allocation>,
    _tensors: [Option<Arc<Allocation>>; 4],
}

impl NativeAttentionBatch {
    pub(super) fn inner(&self) -> &Arc<Inner> {
        &self.workspace.inner
    }

    pub(super) fn view(&self, len: usize) -> Result<BatchView<'_>, ExecutionError> {
        if len != 1 {
            return Err(incompatible("recorded batch"));
        }
        Ok(BatchView {
            inner: self.inner(),
            dispatches: Dispatches::Attention(&self.plan),
        })
    }
}

impl NativeExecutionDevice {
    pub(super) fn lower_attention(
        &self,
        regions: [BufferRegion; 4],
        config: IncrementalAttentionConfig,
        allocations: [Arc<Allocation>; 4],
    ) -> Result<NativeAttentionBatch, ExecutionError> {
        // As for mixed batches, allocate scratch first and release the queue
        // lock between allocations so a failed scalar write can unwind safely.
        let workspace = self.allocate(AUXILIARY, &workspace_zeroes(workspace_bytes(&config)?)?)?;
        let scale = self.allocate(AUXILIARY, &config.scale.to_le_bytes())?;
        let plan = AttentionDispatches::new(
            regions,
            config,
            Self::auxiliary_region(&workspace),
            Self::auxiliary_region(&scale),
        )?;
        let mut tensors: [Option<Arc<Allocation>>; 4] = Default::default();
        for (i, owner) in allocations.into_iter().enumerate() {
            if !tensors[..i]
                .iter()
                .flatten()
                .any(|other| Arc::ptr_eq(other, &owner))
            {
                tensors[i] = Some(owner);
            }
        }
        Ok(NativeAttentionBatch {
            plan,
            workspace,
            _scale: scale,
            _tensors: tensors,
        })
    }
}

pub(super) struct AttentionDispatches {
    output: BufferRegion,
    q: BufferRegion,
    k: BufferRegion,
    v: BufferRegion,
    scale: BufferRegion,
    scores: BufferRegion,
    probabilities: BufferRegion,
    first_visible: usize,
    last_visible: usize,
    kv_heads: usize,
    heads_per_kv: usize,
    dim: usize,
    stride: usize,
    value_groups: u32,
}

// All extents are bounded by the native admission checks in plan(): at most
// 256 queries, 32 heads, 256 coordinates and a 16,384 x 4,096 cache.
fn region(base: BufferRegion, offset: usize, length: usize) -> BufferRegion {
    debug_assert!(offset + length <= base.length as usize);
    BufferRegion {
        slot: base.slot,
        offset: base.offset + offset as u64,
        length: length as u32,
    }
}

impl AttentionDispatches {
    pub(super) fn new(
        [output, q, k, v]: [BufferRegion; 4],
        config: IncrementalAttentionConfig,
        workspace: BufferRegion,
        scale: BufferRegion,
    ) -> Result<Self, ExecutionError> {
        let end = config.query_start + config.n_query_positions;
        // All visible prefixes are nonempty and no longer than this one.
        kernels::attention_dispatch_groups(end)
            .map_err(|message| ExecutionError::Shape(message.into()))?;
        let value_groups = kernels::dispatch_groups(config.head_dim)
            .map_err(|message| ExecutionError::Shape(message.into()))?;
        // Four-byte arena alignment requires at most four extra bytes for
        // F64 scores. Probabilities follow the largest score extent.
        let padding = (workspace.offset.next_multiple_of(8) - workspace.offset) as usize;
        Ok(Self {
            output,
            q,
            k,
            v,
            scale,
            scores: region(workspace, padding, end * 8),
            probabilities: region(workspace, padding + end * 8, end * 4),
            first_visible: config.query_start + 1,
            last_visible: end,
            kv_heads: config.n_kv_heads,
            heads_per_kv: config.n_heads / config.n_kv_heads,
            dim: config.head_dim,
            stride: config.n_kv_heads * config.head_dim,
            value_groups,
        })
    }

    // Nothing fallible remains on replay except the transport itself. Never
    // issue another stage or head after an uncertain dispatch.
    pub(super) fn visit(
        &self,
        mut emit: impl FnMut(NativeDispatch) -> Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        let mut query_offset = 0;
        let head_bytes = self.dim * 4;
        for visible in self.first_visible..=self.last_visible {
            let scores = region(self.scores, 0, visible * 8);
            let probabilities = region(self.probabilities, 0, visible * 4);
            let score_groups = visible.div_ceil(kernels::THREADS[0] as usize) as u32;
            // Stop at this head's last visible key, even in a larger cache.
            let cache_bytes = ((visible - 1) * self.stride + self.dim) * 4;
            for kv_head in 0..self.kv_heads {
                let cache_offset = kv_head * head_bytes;
                let k = region(self.k, cache_offset, cache_bytes);
                let v = region(self.v, cache_offset, cache_bytes);
                for _ in 0..self.heads_per_kv {
                    emit(NativeDispatch {
                        program: 7,
                        bindings: [region(self.q, query_offset, head_bytes), k, scores],
                        scalars: [self.dim as u32, self.stride as u32],
                        groups: score_groups,
                    })?;
                    emit(NativeDispatch {
                        program: 8,
                        bindings: [self.scale, scores, probabilities],
                        scalars: [visible as u32, 1],
                        // One wave preserves the ordered max/sum passes.
                        groups: 1,
                    })?;
                    emit(NativeDispatch {
                        program: 9,
                        bindings: [
                            probabilities,
                            v,
                            region(self.output, query_offset, head_bytes),
                        ],
                        scalars: [visible as u32, self.stride as u32],
                        groups: self.value_groups,
                    })?;
                    query_offset += head_bytes;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn attention_commands(batch: &RecordedBatch) -> Vec<NativeDispatch> {
    let Dispatches::Attention(plan) = BatchView::recorded(batch).unwrap().dispatches else {
        panic!("expected standalone attention")
    };
    let mut commands = Vec::new();
    plan.visit(|command| {
        commands.push(command);
        Ok(())
    })
    .unwrap();
    commands
}

#[test]
fn standalone_matches_ordered_lowering_across_a_workgroup_boundary() {
    let device = profile_tests::recorder(NativeExecutionProfile::Qwen3VlProbe);
    let tensor = device.allocate_f32(1024).unwrap();
    let mut list = CommandList::new();
    list.incremental_causal_attention(
        &tensor.view(1, 24).unwrap(),
        &tensor.view(25, 24).unwrap(),
        &tensor.view(49, 396).unwrap(),
        &tensor.view(445, 396).unwrap(),
        IncrementalAttentionConfig {
            n_query_positions: 2,
            query_start: 63,
            n_kv_positions: 66,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 3,
            scale: 0.5,
        },
    )
    .unwrap();
    // Release scratch between recordings to compare exact auxiliary offsets.
    let _prefix = device.allocate(AUXILIARY, &[0; 4]).unwrap();
    let compact = attention_commands(&device.record(&list).unwrap());
    let empty = tensor.view(1024, 0).unwrap();
    list.swiglu(&empty, &empty, 0.).unwrap();
    let mixed = device.record(&list).unwrap();
    let ordered = &mixed.payload::<NativeBatch>().unwrap().commands;
    assert_eq!(compact.len(), 24);
    assert_eq!(compact.len(), ordered.len());
    for (actual, expected) in compact.iter().zip(ordered) {
        assert_eq!(actual.program, expected.program);
        assert_eq!(actual.bindings, expected.bindings);
        assert_eq!(actual.scalars, expected.scalars);
        assert_eq!(actual.groups, expected.groups);
    }
}

#[test]
fn full_prefill_visits_every_stage_without_materializing_the_dispatch_list() {
    // Synthetic descriptors only: no cache, tensor or transport allocation.
    let config = IncrementalAttentionConfig {
        n_query_positions: 256,
        query_start: 16_384 - 256,
        n_kv_positions: 16_384,
        n_heads: 32,
        n_kv_heads: 16,
        head_dim: 256,
        scale: 0.0625,
    };
    let tensor = |offset, length| BufferRegion {
        slot: TENSORS,
        offset,
        length,
    };
    let output = tensor(0, 8 << 20);
    let q = tensor(8 << 20, 8 << 20);
    let k = tensor(16 << 20, 256 << 20);
    let v = tensor(272 << 20, 256 << 20);
    let workspace = BufferRegion {
        slot: AUXILIARY,
        offset: 4,
        length: workspace_bytes(&config).unwrap() as u32,
    };
    let scale = BufferRegion {
        slot: AUXILIARY,
        offset: 0,
        length: 4,
    };
    let plan = AttentionDispatches::new([output, q, k, v], config, workspace, scale).unwrap();
    let mut stages = 0_usize;
    plan.visit(|command| {
        let index = stages / 3;
        let visible = 16_129 + index / 32;
        let query_offset = index as u64 * 1024;
        let cache_offset = (index % 32 / 2) as u64 * 1024;
        let cache_bytes = ((visible - 1) * 16_384 + 1024) as u32;
        match stages % 3 {
            0 => {
                assert_eq!(command.program, 7);
                assert_eq!(command.groups, visible.div_ceil(64) as u32);
                assert_eq!(command.bindings[0], tensor(q.offset + query_offset, 1024));
                assert_eq!(
                    command.bindings[1],
                    tensor(k.offset + cache_offset, cache_bytes)
                );
                assert_eq!(command.bindings[2].offset, 8);
            }
            1 => {
                assert_eq!(command.program, 8);
                assert_eq!(command.bindings[0], scale);
                assert_eq!(command.bindings[2].offset, 8 + 16_384 * 8);
                assert_eq!(command.bindings[2].length, visible as u32 * 4);
            }
            _ => {
                assert_eq!(command.program, 9);
                assert_eq!(command.groups, 4);
                assert_eq!(
                    command.bindings[1],
                    tensor(v.offset + cache_offset, cache_bytes)
                );
                assert_eq!(
                    command.bindings[2],
                    tensor(output.offset + query_offset, 1024)
                );
            }
        }
        stages += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(stages, 24_576);
}
