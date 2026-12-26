//! Single-position Mamba2 update shared by Nano and Super.

use anyhow::{ensure, Result};
use beholdd_backend::{cpu::Cpu, Device};

use super::{finite, zeros, Run, Ssm, EPS};

const GROUPS: usize = 8;
const STATE: usize = 128;
pub(super) type MambaState = Recurrent<96, 80>;

pub(crate) struct Recurrent<const HEADS: usize, const WIDTH: usize> {
    // Each input channel has three preceding samples, oldest first.
    history: Vec<f32>,
    // [head][coordinate in head][state coordinate]
    memory: Vec<f32>,
}

impl<const HEADS: usize, const WIDTH: usize> Recurrent<HEADS, WIDTH> {
    const INNER: usize = HEADS * WIDTH;
    const CONVOLVED: usize = Self::INNER + 2 * GROUPS * STATE;
    const GROUP_WIDTH: usize = Self::INNER / GROUPS;
    pub(crate) const STATE_FLOATS: usize = Self::INNER * STATE + 3 * Self::CONVOLVED;

    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            history: zeros(3 * Self::CONVOLVED)?,
            memory: zeros(Self::INNER * STATE)?,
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

impl<const HEADS: usize, const WIDTH: usize> Recurrent<HEADS, WIDTH> {
    fn advance(
        &mut self,
        gate: &[f32],
        xbc: &[f32],
        dt: &[f32],
        dynamics: Dynamics<'_>,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let (x, bc) = xbc.split_at(Self::INNER);
        let (b, c) = bc.split_at(GROUPS * STATE);
        let mut gated = vec![0.; Self::INNER];
        let mut out = vec![0.; Self::INNER];
        for group in 0..GROUPS {
            control()?;
            let first = group * Self::GROUP_WIDTH;
            let channels = first..first + Self::GROUP_WIDTH;
            let part = group * STATE..(group + 1) * STATE;
            let bg = &b[part.clone()];
            let cg = &c[part];
            // Contiguous heads share one B vector and one C vector.
            for head in first / WIDTH..channels.end / WIDTH {
                let delta = softplus(dt[head] + dynamics.dt_bias[head]);
                // The GGUF stores A = -exp(A_log), already transformed.
                let rate = dynamics.a[head];
                ensure!(
                    delta.is_finite() && rate.is_finite() && rate <= 0.,
                    "invalid Nemotron SSM time step or rate"
                );
                let decay = (rate * delta).exp();
                for channel in head * WIDTH..(head + 1) * WIDTH {
                    let row = &mut self.memory[channel * STATE..(channel + 1) * STATE];
                    let y = scan(row, bg, cg, decay, delta * x[channel]);
                    gated[channel] = (y + dynamics.d[head] * x[channel]) * silu(gate[channel]);
                }
            }
            // Apply SiLU(z) before RMS normalization, independently per group.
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
    pub(crate) fn mamba<const HEADS: usize, const WIDTH: usize>(
        &mut self,
        w: &Ssm,
        state: &mut Recurrent<HEADS, WIDTH>,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let mut packed = self.linear(&w.input, x)?;
        let inner = Recurrent::<HEADS, WIDTH>::INNER;
        let channels = Recurrent::<HEADS, WIDTH>::CONVOLVED;
        ensure!(
            packed.len() == inner + channels + HEADS,
            "invalid Nemotron Mamba2 projection"
        );
        let (gate, rest) = packed.split_at_mut(inner);
        let (xbc, dt) = rest.split_at_mut(channels);
        let kernel = self.vector(&w.conv)?;
        let bias = self.vector(&w.bias)?;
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
                a: &self.vector(&w.a)?,
                d: &self.vector(&w.d)?,
                dt_bias: &self.vector(&w.dt)?,
                norm: &self.vector(&w.norm)?,
            },
            self.control,
        )?;
        self.linear(&w.out, &y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const HEADS: usize = 96;
    const INNER: usize = MambaState::INNER;
    const CONVOLVED: usize = MambaState::CONVOLVED;
    const GROUP_WIDTH: usize = MambaState::GROUP_WIDTH;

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
