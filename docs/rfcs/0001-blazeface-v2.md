# RFC-0001: Hardware & Compiler Co-Designed BlazeFace Omni-32 (`v3.0`)

## 1. Physical Ledger & Roofline Motivation

### Apex budget (batch 1, 640 square, FP16)

Each of the two prediction towers uses 48→32→32 convolutions followed by
a 1- or 31-channel projection. At 8,400 cells these cost
8,400 × (18 × (48 × 32 + 32 × 32) + 32 + 32 × 31) = 395,673,600 MACs
before packing. The extra stride-8 convolution costs 92,160,000 MACs.
The graph stores 620,280 parameters. FP16 weights occupy 1,240,560 bytes,
leaving fewer than 19,440 bytes for ONNX overhead. Compact internal node and tensor names
deterministically while keeping external ports, metadata and tensor data intact.

The local 640-square SM89 plan has 6,988 tasks, one stage, 13,196,800 bytes
in the L2 arena and zero planned HBM spill. A 16×16 output tile of the
48→32 convolution needs 18×18×48×2 + 16×16×32×2 = 47,488 bytes of
single-buffer activation storage. Budget at most 128 registers/thread.
Measure actual occupancy and throughput on device. One FP32 input and
packed output transfer 6,144,000 bytes (~246 µs at 25 GB/s). There are no
inter-device transfers. Non-goals include new inference kernels, changes to
the C11 ABI, teacher deployment and claiming accuracy from compile results.

| Live Storage | Allocated | Reserved | C++ Workspace |
| --- | --- | --- | --- |
| 1,240,560 B weights + 614,400 B packed FP16 output | measure on device | measure on device | query session ledger |

### Apex perception budget (batch 1, 640 square, FP16)

Stage B freezes the first 20 fields and retains one branch at deployment.
The 16-group selector preserves all four spatial offsets per channel with
256 weights. Relative to A2, the graph has 620,280 − 3,840 − 3 × 12 × 33 +
9,038 = 624,290 parameters, leaving 11,420 bytes for FP16 overhead.
The perception path adds 8,400 × (96 × 14 + 9 × 14 × 10 + 25 × 10 × 14 +
14 × 12 − 32 × 12) = 49,459,200 MACs plus 117,600 residual additions.
Grouping both selector calls removes 2 × 40² × 64 × 60 = 12,288,000
dense MACs before any compiler simplifications.
The narrow layers add twelve convolutions per frame. Launch overhead and
memory traffic can dominate at this width. Check latency on the target GPU.

The FP16 96-channel input spans 1,612,800 bytes across all levels, within
the 48 MiB L2 budget. The 640-square SM89 host plan uses 7,744 tasks,
one stage, 13,196,800 L2 arena bytes and zero planned HBM spill.
A 16×16 projection tile takes 56,320 bytes of input
and output storage. With halos, the 3×3 layer takes 14,192 bytes and
the 5×5 layer takes 15,168 bytes plus 7,168 bytes for the skip input.
Keep the 128-register target, single stage and zero planned HBM spill.
Host transfers remain 6,144,000 bytes. Non-goals include a custom kernel,
ABI changes, updating detector statistics and refitting the Stage A2 scorer.

| Live Storage | Allocated | Reserved | C++ Workspace |
| --- | --- | --- | --- |
| 1,260,416 B | 24,966,144 B | 52,428,800 B | 1,006,656 B |
| 1,248,580 B | 24,966,144 B | 591,396,864 B | 3,485,465 B |

The first row is the live `NVIDIA L4` (`sm_89`) `MegaRT CUDA_SM89` result at
`3.35 ms` / `298.5 FPS`, with `relative_l2 = 0.00200`; the second is the
`8,400`-slot acceptance session. The block-diagonal selector lowering is
canonicalized to `groups=1` for `CUDA_SM89`. Stage B uses top-48 NMS
multi-survivor pose supervision and `300W-LP` camera-plane `SO(3)` rotation in
`[-35°, +35°]`.

### Single-pass quality and voting budget

The six coefficients and controls occupy 32 bytes outside the network.
A 640 frame has 8,400 possible candidates. Greedy suppression and voting
read at most 8,400² candidate pairs per scan in the worst case. Reuse
the existing SoA arena (613,312 bytes with alignment at this size) and
the caller's output arrays. Keep raw boxes immutable through suppression,
vote against the original neighborhood and rank before truncation. The
host scan adds no launches, device registers, shared memory or PCIe traffic.
It is cache and branch sensitive. Measure latency on the target host.
Non-goals include additional model passes, changes to existing C layouts,
a second deployment head in one graph and fitting on held-out predictions.

### Training assignment and loss budgets

One launch on the caller's stream assigns one 128-thread block per image.
The sparse shortest-path search is limited by dependent loads, reductions
and barriers. It has no matrix products or host transfers. Budget at most
1 KiB of shared memory and 128 registers per thread, with spills and
occupancy to be checked on device. At G = 1,200 faces and N = 8,400 anchors,
the 277-slot index, FP64 cost and IoU tables total 5,318,400 bytes per
image, below the 48 MiB L2 budget individually. Concurrent images compete
for that cache. Compile once per CUDA architecture from the source checkout.

| Live Storage | Allocated | Reserved | C++ Workspace |
| --- | --- | --- | --- |
| 28 G + 4 N bytes per image including matches and owner, plus batch prefix counts | measure on device | measure on device | 0 extra bytes, caller owns scratch |

Use row potentials u and recover each tight matched column's potential
as v = cost(match) − u, with v = 0 for free columns. A private slack exit
costs (1, 0) and a real edge costs (0, c) in lexicographic order. This
keeps FP64 cost differences independent of the cardinality penalty.
For the new root choose u(root) as the minimum of zero and its real
costs. This is feasible because column prices are nonpositive. On an
alternating path of signed cost p to row j, the reduced distance is
p + u(j) − u(root). The common root term cancels from comparisons.
Stop once no frontier key beats the best exit D, then set u(j) = D − p
for each settled row. Matched columns remain tight after the path flips.
Only deficient components gain edges between solves. Each new round
rebuilds the matching and duals. CPU training keeps its SciPy reference path.

At batch 64 the old differentiable 32-field FP32 concatenation occupied
65.625 MiB per head. Dense class logits need 2.051 MiB per head and
detached assignment offsets need 8.203 MiB. Gather regression fields
for positive slots and decode only valid teacher positives. Eager
variable-length selection can synchronize to obtain its output size.
Non-goals include full-step graph capture, a changed export or checkpoint
format, and claiming speedups before a hardware measurement.

### Square-crop training budget and non-goals

Widening the bidirectional pyramid and its prediction inputs adds 54,808
parameters to the 565,472-parameter predecessor. The host SM89 plan
retains the same 13,196,800-byte L2 arena and number of tasks. Larger
channel dimensions increase arithmetic, so this does not prove equal
latency. The split is computed on CPU only during initialization.
The host sends one 640-square RGB byte tensor per example (75 MiB per
64-image batch) plus sparse labels. No new GPU kernels, collective traffic,
extra inference passes, or changes to the six-coefficient ABI are planned.

The O2M foreground maximum and raw teacher score use two FP32 arrays
of G + 1 entries, including padding. Each of the two sparse selections
has at most min(28 G, 537,600) slots at batch 64. At G = 1,200 this
caps each five-field FP32 gather at 672,000 bytes. Both use existing
device operations, with no extra host transfers or custom shared memory.
Each six-band calibration counter uses 96,000 host bytes in 64-bit storage.
For one vote threshold, 720 pooled candidates use 69,120,000 bytes plus
34,560 bytes for two retention metrics across three folds. Process the
thresholds sequentially after collecting both sets of voted samples. Each
scene supplies one packed output (1,228,800 bytes as FP32) to two host
decodes, avoiding a 3,145,728,000-byte cache for the full reservation.
The deployment reuses the same 6,988-task single
stage and fixed packed prediction ABI. No second forward or additional
calibration coefficients are needed.
The extra candidates reuse the same cached proposals and fold partitions.

In the 2021 `v1.0` repository (`tag: v1.0-legacy-2021`), end-to-end latency was dominated by two mismatches against modern silicon:

1. **Host Post-Processing Wall (`22 ms` vs `4.3 ms` forward)**: Regenerating anchor priors in Python and running single-threaded NumPy NMS consumed `84%` of frame latency.
2. **Low Arithmetic Intensity & Multi-Output Graph Fragmentation**: `50` fragmented layers mixing `groups=C` depthwise convolutions (`< 2.5 FLOPs/Byte`) starved matrix engines (NVIDIA Tensor Cores, Apple `16-Core h17g ANE`, and browser `WebGPU` subgroup matrices) and prevented single-stage compilation in `MegaRT`.

### Tier selection and acceptance

`--tier nano` is the default. Apex uses a 24/40/64/80 backbone with
3/5/3/3 blocks and a 48-channel neck. Both 32-channel towers contain
two blocks each. Multiply only the four box rows and biases by
`exp(clamp(log_box_scale, -2.5, 2.5))`. For P3 concatenate the logit
and first 15 regression rows for the low selector. The high selector takes
the remaining 16 regression rows. P4 and P5 concatenate the logit and all
31 regression fields. This A2 graph has 620,280 parameters. A missing
`perception_channels` field defaults to zero. In Stage B each level instead
projects 15 low regression fields and four remaining uncertainty fields.
Concatenate those four with the twelve perception outputs to form
the high half. Split the weights at fold time so all three levels use only
convolutions and concatenation for these projections. Test bitwise
equality on fields 0–19 at the 640×640 acceptance resolution. Changing
projection widths can change the FP32 reduction order on smaller CPU
feature maps even with identical filters and biases. FP16 ONNX
and safetensors must each be below 1,260,000 bytes, and FP32 ONNX below
2,520,000. Missing stage3 and regression depth metadata defaults to 4
and 1. Use `DetectorConfig.apex_seed()` for the 493,600 layout and
`DetectorConfig.apex(neck_channels=40)` for the 565,472 layout.

The teacher and auxiliary losses are training-only. Both classifiers target
detached IoU. O2M matching anneals its NWD fraction from 0.30 to zero over 25
epochs after warmup. New Apex runs take the scheduled terminal EMA at
each stage. The historical epoch 224 handoff can be read from either
the best or the latest checkpoint. In mixed Stage B batches, only fully
annotated scenes contribute classification loss. An all-auxiliary batch
keeps positive QFL only. Apex B uses only perception gradients for updates.

Use the completed 72/72 D3b EMA with its 2,560 reserved train names.
Reject the later 108-epoch continuation, including a 72/108 chunk.
Earlier seeds are the 493,600-parameter square-crop EMA at epoch 108,
Opt-Y at 72 and the original 376,264-parameter Stage A EMA at 224.
Start a new AdamW optimizer, scaler, EMA clock and local step counter.
Matching age is the incoming offset plus the completed source epoch,
476 for the preferred checkpoint. Only `apex_620k_e2` checkpoints
with the 54-epoch A2 provenance can resume a production run.

All paths duplicate the first eight pyramid channels, including lateral
BN parameters, both axes of internal convolutions, projected upsampling,
shortcut BN, the six classifier and regressor inputs, and the three KD
adapters. For smaller seeds also widen stem and classifier channels,
including the auxiliary path. Preserve existing trained residual blocks.
For missing blocks only, initialize orthogonal filters, identity shortcuts
and zero branch gains. Snapshot the expanded function before perturbing
any consumers or opening new residual gains to 0.01.

For equal channels, replacing a kernel c by c/2 + Δ and c/2 − Δ
preserves the contribution of that pair. Use a private CPU generator,
center the Gaussian perturbation per input channel over the output and
kernel axes, and scale to half the RMS of c. Correct nonrepresentable
FP32 pairs and redistribute the remaining energy. A newly widened scalar
classifier uses 1.25c and −0.25c. The latter reverses the local upstream
gradient for the new pair. The full network can have other gradient paths.
AdamW approximately cancels a constant positive rescaling when epsilon
is negligible. It does not imply identical learned features at later steps.

Unfused FP32 evaluation of the 48-channel pyramid uses the equivalent
expression (A+B)x + B(y−x) for paired channels. The difference term is
zero at expansion and preserves both gradients after divergence. Training
and the folded inference graph use ordinary dense convolutions.

Fold a duplicate input only when the preceding filters and biases are
exactly equal. At an addition both operands must prove this equality.
Reconstruct the consumer sum before BN scaling and remap the identity
column. Keep the full dense 48-channel shape. Folding reevaluates this
condition after training. A high cosine between learned filters is
insufficient. Retain the existing D3b stem and classifier pairs.

Use batch 64. Zero-based epochs 0–2 warm from 4.5e-5 to 4.5e-4, 3–26
hold the peak, 27–35 decay by cosine to 1.2e-4, 36–41 to 6e-5, and
42–53 to 1.5e-5. The pyramid, classifiers, adapters, fifth C3 block and
second regression blocks use the full rate. Earlier C3 and first
regression blocks use 0.50×, C4/C5 use 0.375× and the stem uses 0.35×.
Keep the auxiliary head, selector and inserted identity BNs fixed.
Adapt other BN statistics and affine parameters until epoch index 42.

For epochs 0–35 attempt a translated square with probability 0.55.
Draw the side log-uniformly from [0.55, 1.45] times the shorter
dimension, padding with 114. Require a visible center, at least 45% of
the original area and two pixels on each axis. Ignore visible rejected
fragments and mask cropped landmarks. Fall back to native letterbox
after 16 rejected draws. Use centered zoom in [0.80, 1.20] for the other
45% and mild photometric jitter. Epochs 36–53 use native letterbox.
Keep 50% flips throughout. No Mosaic is used in A2. Restore the optimizer,
scaler, EMA and snapshot unchanged on resume at 18 or 36.

A2 protects regression rows 19 onward from AdamW and EMA updates. At the
handoff, copy the first 19 rows from each A2 EMA regression projection.
Keep the detector and all normalization statistics frozen for 60 epochs.
Store the anchor on the CPU for checkpoint provenance. Reuse the WIDER
train calibration without another fit. Skip teacher and anchor inference.

Each branch trains a separate tower at peak learning rate 0.002.
Detach the 48 pyramid channels, 32 regression features and first 16 predictions.
Each of P3, P4 and P5 has its own 96→14 projection to align the independent
regression bases. Share a 3×3 convolution to ten channels and a 5×5
convolution back to fourteen. Add the rectified projection
before the last hidden ReLU. Predict 12 fields with a linear 1×1 convolution.
Use biases throughout and no batch normalization. Reset the EMA clock at
the A2 handoff and restore it on B resumes. Draw 65% of samples from 300W-LP, boosting
angles of at least 35° by 1.5× within that source. Divide the rest equally
between WIDER and WFLW, assigning all 35% to WIDER when WFLW is absent.
At 640, draw 75% of augmented pose spans uniformly from 192–384 pixels
and the rest log-uniformly from 48–192. Sample each crop origin uniformly
over the integer interval retaining the box, varying its stride-32 phase.
After contrast and brightness jitter in B, apply gamma in [0.75, 1.30]
with probability 0.40 and independently blend up to 50% toward the channel
mean with probability 0.20.

For chordal error c = ‖R − R̂‖²_F / 4, use a pose penalty of
√(2c + 10⁻⁶) − 10⁻³ + 0.5c + 0.5 mean Smooth-L1(R̂, R). Add 0.10 times
the sum of squared unit-norm errors and squared cosine between raw columns,
plus 0.45 times the summed Smooth-L1 error on Euler sine/cosine pairs.
Weight pitch by 1.5. Include pitch and roll only when the target yaw cosine
magnitude is at least 0.05. Use β = 0.05 and overall weight 2. After warmup, O2M normalizes
max(p⁶q², 10⁻⁶) within each matched face using detached confidence p and
quality q. Zero q below 0.45 only if that face has a match at or above 0.45.
Each pose-valid face contributes equal mass regardless of its match count.

For both branches, independently rank the top 48 class scores per image.
For each pose-valid face, the highest ranked cell with box IoU ≥ 0.30
receives 55% of its pose weight, even outside the 28-slot detector stencil.
Keep the other 45% on the original matches. If only one source exists,
it receives the full weight. This is a pre-NMS proxy. Calibration,
suppression by a neighboring face and voting can change the final detection.
The FP32 IoU table costs up to 192 bytes per face. Gather only the leading
rotation for the extra gradient. CPU labels add one 8-byte row index per
valid face on upload, shared by both branches. Labels already on the
device use a fixed-size validity mask to avoid a host readback.

Compile only the bound student training forward on
CUDA when the step cap is disabled and each epoch has at least 50 steps.
Mosaic closes for the last 28 epochs of A and 20 epochs of B. WIDER zoom-out
stops for the final 15 epochs of A and B. Their EMA decay approaches 0.9988
with a 600-update time constant. Training keeps the winning teacher box at
each of 8,400 cells (134,400 bytes per image for FP32 coordinates alone).
Use half-cell alignment only for feature transfer. Keep the native winning
score and box for GT-associated ranking and CIoU. Exclude both assignment
masks and tiny-face candidates from negative supervision. In A2 each branch
normalizes prediction gradients against its own QFL logit gradient. O2O
uses 0.20 and O2M uses 0.65 throughout A2. Box KD stays outside
that gain. Mine O2M feature negatives above 0.20 with maximum GT IoU below
0.10 and all four bracketing native teacher scores below 0.18. Apply a
0.50 weight to the sparse hard-negative feature loss.

O2M retains TAL top-k 10 and detached IoU targets. For unassigned valid
cells outside tiny halos, use 0.25 negative QFL weight when the best overlap
is ≥0.50 with a face of size ≥20 px having an assigned representative at
IoU ≥0.50. Ties with ineligible faces retain full weight. Apply weights
before squaring classification derivatives for KD normalization. Reuse the
overlap reduction for mining. Add an O2M cross-image softplus term to the
local ranking loss. Teacher-confirmed ≥20 px winners compete at margin 1.5
against up to 16 highest-logit valid negative cells from other images,
including images without a qualifying winner. Use safe background and
unassigned, non-tiny localization errors at IoU [0.10, 0.45) with local
teacher vetoes. Accumulate all pair derivatives before taking the norm.

In the O2M branch, apply a 0.35-weight BCE correction to weak primary
matches only when all eligible hits for that GT score below 0.50, the
primary probability is at least 0.03, the face is at least 20 input pixels,
and the associated teacher scores at least 0.50. Only raise a probability
below sqrt(teacher probability × matched IoU). Include its derivative in
the joint KD gradient norm. Use this rule throughout A2. For per-face
feature KD, clamp 32 / sqrt(area) to [1, 2] in A2 and [1, 4] elsewhere,
then normalize across the batch. The change in relative mass depends on
the observed size distribution. Gradient share also depends on the
features and derivatives.
For assigned faces of at least 20 pixels with
IoU in [0.25, 0.50), add half-weight teacher CIoU within the box term.
Background BCE additionally requires a student score above both 0.20 and
the native teacher probability plus 0.15. These changes require independent
accuracy evaluation.

Fit the score on grouped WIDER training images only. The historical Stage A selection
used validation AP, so the validation set is not an independent test set.

Apex acceptance requires a single 640×640 pass without test-time augmentation
on all 3,226 WIDER images. The same O2M NMS run must reach Easy AP ≥ 90.57%,
Medium AP ≥ 87.23% and Hard AP ≥ 70.18%. Dynamic resolution and the other two modes are
reported separately. Each mode must also cover 1,988 held-out pose images,
1,965 of them angle-eligible. Use the exported FP16 O2M artifact for
both fixed-size AP and Euler MAE (< 7.5 degrees). Require a timed SM89
execution with one stage and zero spill. Reject non-finite values, mismatched
shapes and relative L2 error greater than 5% against the same-input FP16
reference. This catches unusable outputs independently of latency.

For full A2, reserve 2,560 parsed WIDER training images before sampling.
Stratify by event and the presence of each face-size band at 640. Keep
byte-identical copies together in training. For 512–2,560 scenes reserve
one fifth. Smaller fixtures skip the split. A step cap preserves the reservation.
A2 and B share this WIDER reservation. Stage A previously saw these scenes. Run the serialized
FP16 O2M graph on these scenes once and cache six features per NMS survivor.
Use voted source boxes and evaluator-compatible inclusive IoU for matching.

For each voting IoU in {0.55, 0.65}, test 240 combinations of log-size
slope floor {0, 0.40, 0.60, 0.80, 1}, capped-size slope floor
{0, 0.45, 0.75, 1}, ranking multiplier {0, 0.50, 1, 2} and ≥20 px
positive weight {1, 2, 4}.
Keep smaller positives at 2/3 and unmatched or duplicate proposals at 1.
Divide weighted logistic loss by the unweighted number of positives. Add
the scaled mean softplus loss over 40,000 deterministic pairs per training
partition. Sample 20%, 35% and 45% of positives below 20, from 20 to below
48 and at least 48 input pixels. Draw negatives from the highest raw logits,
using a pool twice the positive count. Keep logit slope positive, capped
size and agreement slopes nonnegative, and uncertainty slope nonpositive.

Use three image-disjoint folds. For each solution, score the held-out
images with (shift, τ) in {(0, 1), (−2.5, 0.55), (−3, 0.45)}.
Multiplying all slopes by positive τ and mapping the bias to τ b₀ + shift
preserves logit order while spreading saturated scores across bins.
Pool held-out proposal and recall counts across folds at 1,000 WIDER
thresholds, assigning each GT to its highest
calibrated hit. Compare against the unscaled (0, 0, 0, 1) fit at the
same voting IoU. Allow AP to drop by at most 1.60 pp for ≥20 input pixels
and 2.60 pp for source height strictly above 10 px, pooled and in every
fold. Report all-face and tiny AP separately. Maximize
0.40 AP(≥48) + 0.30 AP(≥28) + 0.30 AP(≥20) among
eligible configurations. Prefer the lower solver tuple and then larger τ
on ties. Choose the voting IoU with the higher winning objective, preferring
0.55 on a tie. Average the winner's three transformed coefficient vectors.
These are training proxies. No validation difficulty labels enter selection.

A raw seed contributes its original logit, its clipped source box size and
the mean of the five Laplace scales. Multiply size and mean scale by
`transform.scale * 640 / max(dst_width, dst_height)`. Compute agreement
from raw neighbors at probability ≥ 0.15 excluding the seed. Include the
seed itself in the vote and use the selected IoU threshold at deployment.
Rank all NMS survivors before truncation, using ascending cell ID to
break score ties. No extra native
workspace is required.

### Evolution Across Three Generations (`640x640` Input, Nano widths)

| Metric | 2021 `v1.0` | `v2.0` (`Core-16`) | `v3.0` (`Omni-32` Shared-Split) |
| --- | ---: | ---: | ---: |
| Capabilities | Box + 5pt | Box + 5pt | Box + 5pt + 2D Laplace RLE + Visibility + 6D `SO(3)` Pose + Blur |
| Packed single-tensor output | 6 tensors (`22,400` anchors) | `[1, 96, 40, 40]` | `[1, 192, 40, 40]` |
| Deploy parameters | `175,280` | `232,496` (`228,400` + `4,096`) | `234,080` (`229,984` learned + `4,096` shared frozen, `+0.68%`) |
| `FP32 ONNX` artifact size | N/A | `942,004 B` | `~948,720 B` (`> 51 KB` margin under `1,000,000 B` ceiling) |
| `FP16 safetensors / ONNX` | `791 KB` (`.pth`) | `454 KB / 476 KB` | `473 KB / 483 KB` (`< 500 KB`) |
| `MegaRT` `16-Core ANE` `W8A16` blob | Unsupported | `235.8 KiB` | `241.8 KiB` (`247,616 B`) |
| `MegaRT` `CUDA sm_89 / sm_120` | Unsupported | `stage = 1`, `3,538` tasks, `0 B` spill | `stage = 1`, `3,663` tasks (`+2.8%`), `8.13 MiB` L2, `0 B` spill |
| C11 output record ABI | Python lists | `bf_detection_t` (`64 B`) | `bf_detection_t` (`64 B`) + `bf_perception_t` (`128 B`) |

## 2. Compiler & Mathematical Co-Design Laws

1. **Shared Split Selector (`16,384 -> 4,096` Frozen Parameters, `0.0` FP32 Error)**:
   Expanding per-cell fields from `16` to `32` with a monolithic `32 -> 128` `2x2` selector inflates frozen parameters quadratically ($16 F^2 = 16,384$), pushing `FP32 ONNX` to `997,500 B`. Splitting `P3`'s `1x1` head at export into `p3_pred_low (32->16)` and `p3_pred_high (32->16)` and invoking the **same `16 -> 64` selector twice** into a single flat `torch.cat((packed_low, packed_high, h4, h5_up), dim=1)` preserves bit-exact `P3(c, y, x) = Y(4c + 2(y&1) + (x&1), y>>1, x>>1)` addressing across all `32` channels while saving `49.2 KB`.
2. **Projected Nearest Upsampling (`8,000 -> 0` `MegaRT` `SLICE_COPY` Tasks)**:
   Dedicated linear `1x1` projections (`project5`, `project4`) before `2x` nearest upsampling trigger `MegaRT` `SpatialPostOp.UPSAMPLE_2X` vertical epilogue fusion.
3. **Uncapped Sparse Candidate Graph + Hall's Theorem Adaptive `One-to-One` Dual Assignment**:
   - Eliminates `80`-GT dense truncation (`0%` discarded faces even on `1,968`-face crowds) with `[G, 28]` local sparse candidate edges and explicit `bg_valid_mask` / `ignore_boxes` protection.
   - Solves connected-component maximum-cardinality minimum-cost bipartite matching for `head_o2o`, expanding deficient `P3` crowd components through `2x2 -> 3x3 -> 5x5 -> 7x7` (`0 / 159,393` unmatched faces) while `head_o2m` (`TAL topk=10`, pruned at export) trains the shared neck and `BF_DECODE_FLAG_NMS_FREE` unlocks $O(N + C \log K)$ decoding.
4. **Zero-Inference-Tax `SCRFD-10GF` Scale-Balanced Sparse Feature Distillation**:
   Shifts teacher `(x * s, y * s)` corner grids by `+0.5` cells to student half-cell centers, gathers foreground + bounded `Top-K` hard-negative tokens before bias-free linear projection, normalizes token-wise in FP32, and normalizes overlap weights within each face so `128 px` faces cannot monopolize gradients over `8 px` faces.
5. **Apparent `SO(3)` Head Pose & Analytical 2D Laplace RLE Uncertainty (FP32 Outside Autocast)**:
   - Freezes right-handed `x-right, y-down, z-forward` apparent orientation $R_{\mathrm{app}} = Q(d)^\top R_{\mathrm{cam}}$, horizontal flip transform `[+r11, -r21, -r31, -r12, +r22, +r32]`, the combined rotation objective above, and identical FP64 Gram-Schmidt degeneracy fallback across C++17, Python, and WebGPU JS.
   - Supervises per-landmark log-scale $s_k \in [-4, 4]$ with exact 2D Laplace likelihood $(|\Delta x_k| + |\Delta y_k|)e^{-s_k} + 2s_k$ independently of occlusion visibility (`ch 20..24`).

## 3. Explicit Non-Goals

- **Zero coupling to generative video workloads**: `BlazeFace` is a standalone perception engine (`0` shared imports or domain types with external diffusion repositories).
- **No `AFLW2000-3D` training or calibration leakage**: `AFLW2000-3D` is physically blocked from `TrainConfig` training roots and reserved strictly for zero-leakage evaluation; `WFLW` is SHA-256 and 64-bit dHash deduplicated against `WIDER FACE val`.

## Training and validation budgets

At 640 square and batch 64 the three grids contain 537,600 tokens. A2
shares the O2M overlap grid between the feature and prediction losses.
Each FP32 score or overlap grid takes 2.05 MiB. Projecting all 48-channel
Apex tokens to 56 channels would cost 2.89 GFLOP and write 114.84 MiB.
Gather first and limit background rows to 96 per image per level. No new
custom kernel, device synchronization, native workspace or ABI field is needed.
The 40,000 by 6 FP64 calibration differences occupy 1.83 MiB on the host.
For Nano, dense 32-to-56 projection costs 1.927 GFLOP and writes 120,422,400 FP32 bytes.
Gathering M active rows costs 3,584 M FLOPs and writes 224 M bytes. At
small M launch and index overhead can dominate. Variable-length selection
requires a device count in eager execution. No full-step graph capture is
assumed. One 256-by-6,400 FP32 overlap tile is 6.25 MiB against a 48 MiB
L2 budget. Each 256-by-9 FP32 distance tile is 9 KiB. ATen owns register
and shared-memory allocation, with no additional custom kernel budget.
A uint8 batch is 75 MiB, or at least 3.15 ms at an assumed 25 GB/s host
link. Ten workers with four prefetched batches can queue 2.93 GiB of
images alone. Dynamic validation at 2048 square needs at most 86,016
candidate slots. The training and validation changes leave the native
workspace ABI unchanged.

Non-goals include cross-device sharding, new device kernels, and changing
the checkpoint tensor layout. Hall rescue expands all three grids to 7 by
7 and reports any remaining deficit when distinct anchors are exhausted.
Each folded export retains one branch. Only the one-to-one branch can
enable suppression-free decoding.
