# P1 physical models

User-approved variant: `direct_independent`. This supersedes shared-encoder construction for the first pilot only; V2 B4 remains the later shared-encoder comparison.

- State: `[q(3), qd(3), eef_xy(2), eef_vxy(2), object_xy(2), sin(yaw), cos(yaw), object_vxy(2), object_w, snapshot_contact]`, 18 dimensions.
- Effect: `[object_dx, object_dy, wrapped_object_dyaw, eef_dx, eef_dy]`, world coordinates, H=1 (0.05 seconds).
- Forward: concat normalized state + applied action, `21→256→256→256→18`, SiLU hidden activations. Output: 17 standardized continuous deltas and one next-snapshot contact logit. Public API reverses delta normalization.
- Inverse: concat normalized state + normalized effect, `23→256→256→256→3`, SiLU hidden activations and final tanh. Output: normalized joint velocity commands.
- No shared parameters, encoder or task inputs. Each network has its own validation-selected checkpoint; clipping is separate. Adding both losses does not establish forward/inverse consistency.

State continuous dimensions, deltas, and effects have separate train-only mean/scales. Contact stays 0/1; input actions retain the existing [-1,1] scale. Normalizers are model buffers. State reconstruction adds physical deltas, normalizes the sin/cos pair (epsilon 1e-6, fallback to current pair), and uses sigmoid contact probability during model rollouts.

Losses: mean normalized robot delta MSE (10 dimensions) + mean normalized object delta MSE (7 dimensions) + next-contact BCE for forward; applied action MSE for inverse. Coefficients start at one. These objectives do not guarantee identification of hidden mass/friction or executable inverse behavior.

Action-agnostic reference has the same forward capacity, sees a zero action slot, and is independently trained. Its inverse network remains unused and is not reported as a trained controller.
