//! Four contiguous weighted rows. Record only the first row's two descriptors:
//! every per-row binding advances by exactly its own length, and the first
//! binding (epsilon, then weight) is shared. Never group a producer with its
//! consumer: the first fence makes all four scratch rows visible.

use super::*;

pub(super) struct NativeRmsRows(NativePairBatch);

fn row(base: BufferRegion, i: usize) -> BufferRegion {
    BufferRegion {
        offset: base.offset + i as u64 * u64::from(base.length),
        ..base
    }
}

impl NativeRmsRows {
    pub(super) fn inner(&self) -> &Arc<Inner> {
        &self.0.first.inner
    }

    pub(super) fn submit(&self, state: &mut State) -> Result<(), ExecutionError> {
        for stage in &self.0.commands {
            let [shared, input, output] = stage.bindings;
            let rows: [_; 4] = std::array::from_fn(|i| [row(input, i), row(output, i)]);
            state.dispatch_independent_rows(
                stage.program,
                shared,
                &rows,
                stage.scalars,
                stage.groups,
            )?;
        }
        Ok(())
    }
}

impl NativeExecutionDevice {
    pub(super) fn lower_rms_rows(
        &self,
        commands: &[Command],
    ) -> Result<NativeRmsRows, ExecutionError> {
        use NativeExecutionProfile::{Qwen3VlMultimodalProbe, Qwen3VlProbe};
        if !matches!(self.profile(), Qwen3VlProbe | Qwen3VlMultimodalProbe) || commands.len() != 4 {
            return Err(incompatible("independent RMSNorm profile or row count"));
        }
        let state = self.state()?;
        let PlannedCommand::RmsNorm {
            input,
            output,
            allocations: [src, dst],
            weight: Some((weight, owner)),
            eps,
        } = self.plan(&commands[0])?
        else {
            return Err(incompatible("independent weighted RMSNorm"));
        };
        if input.length > 256 * 4 {
            return Err(ExecutionError::Shape(
                "independent RMSNorm rows require 1..=256 elements".into(),
            ));
        }
        // Validate all regions and backing allocations before the first
        // auxiliary write. Handle identity alone does not prove disjointness.
        for (i, command) in commands.iter().enumerate().skip(1) {
            let PlannedCommand::RmsNorm {
                input: x,
                output: y,
                allocations: [x_owner, y_owner],
                weight: Some((w, w_owner)),
                eps: e,
            } = self.plan(command)?
            else {
                return Err(incompatible("independent weighted RMSNorm"));
            };
            if x != row(input, i)
                || y != row(output, i)
                || w != weight
                || e.to_bits() != eps.to_bits()
                || !Arc::ptr_eq(&src, &x_owner)
                || !Arc::ptr_eq(&dst, &y_owner)
                || !Arc::ptr_eq(&owner, &w_owner)
            {
                return Err(incompatible("independent RMSNorm layout or parameters"));
            }
        }
        let full = |r: BufferRegion| BufferRegion {
            length: r.length * 4,
            ..r
        };
        if overlaps(full(output), full(input)) || overlaps(full(output), weight) {
            return Err(backend(
                "independent RMSNorm outputs overlap a read operand",
            ));
        }
        drop(state);
        self.lower_with_scratch(
            [src, dst, owner],
            full(input).length as usize,
            eps,
            |workspace, parameter| {
                let scratch = BufferRegion {
                    length: input.length,
                    ..workspace
                };
                Ok([
                    NativeDispatch::normalize(self.profile(), parameter, input, scratch)?,
                    NativeDispatch::weight_slice(weight, scratch, output, 0)?,
                ])
            },
        )
        .map(NativeRmsRows)
    }
}
