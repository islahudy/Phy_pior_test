# P3: independent-concat transfer pilot

User-approved scope (2026-11-29): compare direct action BC, a learned effect head with the frozen P2 inverse, and the same hierarchical architecture trained from scratch. This implements the agreed three-arm pilot; it is not the shared-encoder B4/B5 experiment.

## Fixed experiment

- Narrow L1 task: yaw-zero, centered leftward 6 cm object translation, randomized initial position and physics, using the unchanged independent `scripted_straight_push_v2` expert. No arbitrary-direction, L2/L3 or physics-OOD claim.
- New expert banks: 10 complete training trajectories (seed base 2000000), 20 validation trajectories (3000000), 100 held-out evaluation trajectories/resets (4000000). All retained, including failures. No P2 expert episodes reused. Verify actual reset-seed disjointness against each other, physical pretraining and P2 banks. Test trajectories are never used for training, normalization or selection.
- All windows are H10 with start stride 1, wholly inside one episode and its actual executed length. No method-specific filtering or reweighting. Each receives the same training IDs and validation budget.
- All deployed methods observe only current state C (18D) and numeric task goal Y (7D: x,y,sin yaw,cos yaw,m_x,m_y,m_yaw). L1 mask is (1,1,0). No expert future, hidden physics, time index, scripted contact/stop override, or action residual at deployment.
- All output ten 3D normalized actions and execute all ten before reobserving. The environment checks success at each control observation: object error <=1 cm for five consecutive observations, within 200 control steps, no invalid state. Successful rollouts terminate then. Failures retain terminal error, elapsed steps, invalid/nonfinite accounting. P2's 160-step/final-5mm metric is not directly comparable.
- Three training seeds 0/1/2, paired with corresponding P2 D5 inverse checkpoints in the frozen method. AdamW lr=3e-4, weight decay=1e-4, batch=256, width=256, 20k updates, gradient clip=1. Validate every 500 updates on the same 20 initial states, choose maximum task success then minimum terminal position RMSE, then minimum deployed action MSE. Step zero is also evaluated. No test-based selection or further tuning.
- Record validation learning curves versus updates and training/evaluation/wall seconds. Final test is run once per selected checkpoint with all 100 shared initial states. Report seed-level mean/SD, paired episode bootstrap intervals, parameter counts, failures, position error, duration, action saturation/smoothness and actual simulator cost. No claim of sample efficiency across demo counts from this single 10-demo pilot.

## Networks and losses

- `B0-direct`: concat normalized C,Y -> 256x3 SiLU -> 30 tanh actions. Action MSE only.
- `A-frozen-direct`: concat normalized C,Y -> 256x3 SiLU -> 5 effects; frozen, independent P2 inverse maps C,effect to 30 tanh actions. Train only normalized effect MSE using expert endpoints as labels. Inverse weights and P0 normalizers remain immutable. Forward network is not part of this deployed model.
- `B6-direct`: same task effect head and independent concat inverse MLP, both randomly initialized and trained. Unit sum of normalized effect MSE, inverse action MSE given expert effects, and deployed action MSE given predicted effects. Expert-derived effects are teacher inputs only during training.
- Fit common task-state/goal/effect statistics exclusively to the 10 task-training trajectories/windows. Scratch networks never load pretrained weights or P0 statistics. Frozen inverse retains its original P0 statistics separately. Effect head predicts task-standardized effects, bounded to common training-label min/max (no labels discarded); report effects outside P2 training support and resulting boundary saturation. No artificial 10mm cap or scripted feedback inserted.
- All task heads have width 256. Report parameter discrepancy explicitly: hierarchical total capacity exceeds direct BC; the frozen arm has fewer trainable parameters than scratch hierarchy. This is a pilot, not an exactly capacity-matched objective attribution experiment.

## Decision and provenance

G3 remains failed. Treat the frozen arm as a diagnostic, even if task-effect prediction becomes accurate. Do not add demonstrations, fine-tune the controller, change expert speed, or revise thresholds in response to test outcomes in this run. Record independent expert success under this P3 metric and original final-5mm metric, full action replay error, bank/controller/code hashes, full final rollouts and immutable configurations. Preserve P2 artifacts and raw data.
