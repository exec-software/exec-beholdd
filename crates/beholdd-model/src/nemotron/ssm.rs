//! Single-position Mamba2 update for the dense Nano profile.

use anyhow::{ensure, Result};
use beholdd_backend::{cpu::Cpu, Device};

use super::{finite, zeros, Run, Ssm, EPS};

const GROUPS: usize = 8;
const HEADS: usize = 96;
const WIDTH: usize = 80;
const STATE: usize = 128;
const INNER: usize = HEADS * WIDTH;
const CONVOLVED: usize = INNER + 2 * GROUPS * STATE;
const GROUP_WIDTH: usize = INNER / GROUPS;
pub(super) const STATE_FLOATS: usize = INNER * STATE + 3 * CONVOLVED;

pub(super) struct MambaState {
    // Each input channel has three preceding samples, oldest first.
    history: Vec<f32>,
    // [head][coordinate in head][state coordinate]
    memory: Vec<f32>,
}

impl MambaState {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            history: zeros(3 * CONVOLVED)?,
            memory: zeros(INNER * STATE)?,
        })
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

fn convolve(history: &mut [f32], input: f32, kernel: &[f32], bias: f32) -> f32 {
    let y = bias
        + history[0] * kernel[0]
        + history[1] * kernel[1]
        + history[2] * kernel[2]
        + input * kernel[3];
    history.copy_within(1..3, 0);
    history[2] = input;
    silu(y)
}

fn scan(memory: &mut [f32], b: &[f32], c: &[f32], decay: f32, impulse: f32) -> f32 {
    let mut y = 0.;
    for ((state, &input), &output) in memory.iter_mut().zip(b).zip(c) {
        *state = *state * decay + input * impulse;
        y += *state * output;
    }
    y
}

struct Dynamics<'a> {
    a: &'a [f32],
    d: &'a [f32],
    dt_bias: &'a [f32],
    norm: &'a [f32],
}

impl MambaState {
    fn advance(
        &mut self,
        gate: &[f32],
        xbc: &[f32],
        dt: &[f32],
        dynamics: Dynamics<'_>,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let (x, bc) = xbc.split_at(INNER);
        let (b, c) = bc.split_at(GROUPS * STATE);
        let mut gated = vec![0.; INNER];
        let mut out = vec![0.; INNER];
        for group in 0..GROUPS {
            control()?;
            let first = group * GROUP_WIDTH;
            let channels = first..first + GROUP_WIDTH;
            let part = group * STATE..(group + 1) * STATE;
            let bg = &b[part.clone()];
            let cg = &c[part];
            // Twelve contiguous heads share one B vector and one C vector.
            for head in first / WIDTH..channels.end / WIDTH {
                let delta = softplus(dt[head] + dynamics.dt_bias[head]);
                // The GGUF stores A = -exp(A_log), already transformed.
                let rate = dynamics.a[head];
                ensure!(
                    delta.is_finite() && rate <= 0.,
                    "invalid Nemotron SSM time step or rate"
                );
                let decay = (rate * delta).exp();
                for channel in head * WIDTH..(head + 1) * WIDTH {
                    let row = &mut self.memory[channel * STATE..(channel + 1) * STATE];
                    let y = scan(row, bg, cg, decay, delta * x[channel]);
                    gated[channel] = (y + dynamics.d[head] * x[channel]) * silu(gate[channel]);
                }
            }
            // Apply SiLU(z) before RMS normalization, independently per 960-wide group.
            Cpu.rmsnorm(
                &mut out[channels.clone()],
                &gated[channels.clone()],
                Some(&dynamics.norm[channels]),
                EPS,
            )?;
        }
        finite(&out)?;
        Ok(out)
    }
}

impl Run<'_> {
    pub(super) fn mamba(&mut self, w: &Ssm, state: &mut MambaState, x: &[f32]) -> Result<Vec<f32>> {
        let mut packed = self.linear(&w.input, x)?;
        let (gate, rest) = packed.split_at_mut(INNER);
        let (xbc, dt) = rest.split_at_mut(CONVOLVED);
        let kernel = self.parameter(&w.convolution)?;
        let bias = self.parameter(&w.bias)?;
        for (i, value) in xbc.iter_mut().enumerate() {
            *value = convolve(
                &mut state.history[i * 3..(i + 1) * 3],
                *value,
                &kernel[i * 4..(i + 1) * 4],
                bias[i],
            );
        }
        finite(xbc)?;
        let y = state.advance(
            gate,
            xbc,
            dt,
            Dynamics {
                a: &self.parameter(&w.a)?,
                d: &self.parameter(&w.d)?,
                dt_bias: &self.parameter(&w.dt_bias)?,
                norm: &self.parameter(&w.norm)?,
            },
            self.control,
        )?;
        self.linear(&w.output, &y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_convolution_retains_three_unactivated_samples() {
        let mut history = [0.; 3];
        for (input, y) in [(1., 9.), (2., 21.), (3., 35.), (4., 50.), (0., 25.)] {
            assert_eq!(
                convolve(&mut history, input, &[1., 2., 4., 8.], 1.),
                silu(y)
            );
        }
        assert_eq!(history, [3., 4., 0.]);
        assert!((softplus(0.) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(1000.), 1000.);
        assert_eq!(softplus(-1000.), 0.);
    }

    #[test]
    fn selective_scan_reads_the_updated_state() {
        let mut memory = [2., -4.];
        let y = scan(&mut memory, &[1., 3.], &[4., -3.], 0.5, 2.);
        assert_eq!(memory, [3., 4.]);
        assert_eq!(y, 0.);
        let y = scan(&mut memory, &[0., 0.], &[2., 1.], 0.5, 0.);
        assert_eq!(y, 5.);
    }

    #[test]
    fn a_group_changes_only_its_own_state_and_gate_precedes_rms() -> Result<()> {
        let mut state = MambaState::new()?;
        let mut xbc = vec![0.; CONVOLVED];
        xbc[..INNER].fill(1.);
        xbc[INNER + STATE] = 1.;
        xbc[INNER + GROUPS * STATE + STATE] = 1.;
        let mut gate = vec![1.; INNER];
        gate[GROUP_WIDTH] = 2.;
        let parameters = Dynamics {
            a: &[-1.; HEADS],
            d: &[0.; HEADS],
            dt_bias: &[0.; HEADS],
            norm: &[1.; INNER],
        };
        let y = state.advance(&gate, &xbc, &[0.; HEADS], parameters, &mut || Ok(()))?;
        let ratio = silu(2.) / silu(1.);
        let expected = silu(1.) * std::f32::consts::LN_2;
        let rms =
            (expected.powi(2) * (1. + (ratio * ratio - 1.) / GROUP_WIDTH as f32) + EPS).sqrt();
        assert!((y[GROUP_WIDTH] - expected * ratio / rms).abs() < 1e-4);
        assert!((y[GROUP_WIDTH + 1] - expected / rms).abs() < 1e-4);
        assert!(y[..GROUP_WIDTH]
            .iter()
            .chain(&y[2 * GROUP_WIDTH..])
            .all(|&x| x == 0.));
        assert_eq!(state.memory[GROUP_WIDTH * STATE], std::f32::consts::LN_2);
        assert_eq!(state.memory[2 * GROUP_WIDTH * STATE], 0.);
        Ok(())
    }
}
