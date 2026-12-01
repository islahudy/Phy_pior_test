# Physical prior models and interfaces

This document details the P1/P2 interfaces below and the completed depth/data-scale inverse study at the end. P3 task-head and trainable-module definitions are in [the original P3 protocol](p3-protocol.md) and [the matched follow-up protocol](transfer-followup-protocol.md). See the [current experiment summary](physical-prior-summary-2026-12-01.md) for results; the P2 scripted diagnostic is not the later learned P3 policy.

User-approved variant: `direct_independent`. This supersedes shared-encoder construction for the first pilot only; V2 B4 remains the later shared-encoder comparison.

- State: `[q(3), qd(3), eef_xy(2), eef_vxy(2), object_xy(2), sin(yaw), cos(yaw), object_vxy(2), object_w, snapshot_contact]`, 18 dimensions.
- Effect: `[object_dx, object_dy, wrapped_object_dyaw, eef_dx, eef_dy]`, world coordinates, H=1 (0.05 seconds).
- Forward: concat normalized state + applied action, `21→256→256→256→18`, SiLU hidden activations. Output: 17 standardized continuous deltas and one next-snapshot contact logit. Public API reverses delta normalization.
- Inverse: concat normalized state + normalized effect, `23→256→256→256→3`, SiLU hidden activations and final tanh. Output: normalized joint velocity commands.
- No shared parameters, encoder or task inputs. Each network has its own validation-selected checkpoint; clipping is separate. Adding both losses does not establish forward/inverse consistency.

State continuous dimensions, deltas, and effects have separate train-only mean/scales. Contact stays 0/1; input actions retain the existing [-1,1] scale. Normalizers are model buffers. State reconstruction adds physical deltas, normalizes the sin/cos pair (epsilon 1e-6, fallback to current pair), and uses sigmoid contact probability during model rollouts.

Losses: mean normalized robot delta MSE (10 dimensions) + mean normalized object delta MSE (7 dimensions) + next-contact BCE for forward; applied action MSE for inverse. Coefficients start at one. These objectives do not guarantee identification of hidden mass/friction or executable inverse behavior.

Action-agnostic reference has the same forward capacity, sees a zero action slot, and is independently trained. Its inverse network remains unused and is not reported as a trained controller.

## P2 extension

P2 retains the independent networks. `inverse_chunk(state, effect)` returns `[B,10,3]` for H10 (0.5 seconds): D3 uses `21→256×3→30`; D5 uses `23→256×3→30`. The final tanh bounds each normalized action. `inverse_1` remains the H1-only API and rejects an H10 model. State inputs remain causal; no mass, friction, task label or future observation is added.

For H10, the forward loss averages all ten adjacent transitions with each transition's own true start state; the inverse loss averages the entire ten-action target. Forward remains a one-step predictor. Simulator execution and autoregressive prediction are evaluated separately. Training supports explicit CPU/CUDA devices and same-device deterministic scheduled resume.

The validated P2 results and limits are in [p2-results.md](p2-results.md). A scripted goal-to-effect diagnostic is separate from physical pretraining and is not a learned task head.

## Completed depth × data-scale inverse study

Five independently trained scene models use `[current state, H10 world endpoint change] → Linear+SiLU × L → Linear+tanh → [B,10,action_dim]`. Hidden width is 256 and L is 1/2/3/4/6/8, excluding the output layer. There is no shared encoder, task input, expert supervision or forward loss in this study.

| Scene | State | Endpoint change | Total input | Output per sample |
|---|---:|---:|---:|---|
| S0: planar 2R, disk | 16 | 5 | 21 | 10×2 |
| S1: planar 3R, disk | 18 | 5 | 23 | 10×3 |
| S2: planar 3R, box | 18 | 5 | 23 | 10×3 |
| S3: planar 3R, two boxes | 27 | 8 | 35 | 10×3 |
| S4: spatial 3R, tabletop box | 28 | 9 | 37 | 10×3 |

The endpoint change includes each object's translation and relative rotation, followed by EEF translation. It does not contain future joint states or the intermediate state trajectory. Outputs are normalized joint velocity commands in [-1,1], scaled to 1.5 rad/s by the environment and held for 0.05 s each. All ten actions are reconstructed, covering 0.5 s.

Inputs are standardized with statistics from the first 1,024 training windows, shared across all nested data scales; feature standard deviations below 1e-6 use a divisor of one. Action-variance-normalized MSE uses training-only statistics. Models are selected by validation, with final test opened after all 270 selections are frozen. These normalizers and selection rules differ from earlier experiments; do not substitute the P1/P2 normalization described above.

The [offline report](depth-scaling-report.html) defines every field's order, units and coordinate frame, shows each scene and computes exact parameter counts for each depth. The [reproduction guide](depth-scaling-reproduce.md) describes data preparation and evaluation. This study measures reconstruction and same-distribution generalization, not cross-scene transfer or downstream task success.
