# Design notes

Reasoning behind the main decisions, phrased as questions an interviewer might ask. Numbers come from
artifacts in `docs/results/`.

**Why not a random train/test split?**
Filenames contain the recording device's ID. 9,888 images come from 779 devices, some with about 200
frames. A random split puts the same car, windshield and commute on both sides, so the test score
partly measures memory. Assigning whole devices measures generalization to unseen cars.

**How do you know comma.ai's model isn't simply better by 6.5 points?**
It is better, but its headline score is probably inflated. Its card doesn't say what it trained on. comma's
README says names ending in `9.png` were held out, so I scored the two groups separately. Its test
mIoU is 0.879 on `*9.png` and 0.915 on the rest, with non-overlapping 95% intervals. My model, which
trained on neither group, shows no such drop (0.852 vs 0.845), so the `9.png` images aren't harder.
The likely explanation is training overlap, making about 0.88 the fairer target
and the like-for-like gap on `*9.png` about 0.03 (0.879 vs 0.852). This is strong
circumstantial evidence, not proof.

**Why did its preprocessing need investigation?**
The published transform is only resize and to-tensor, with no normalization. On 60 validation images,
raw 0–255 input gave mIoU 0.91, dividing by 255 gave 0.25, and ImageNet normalization gave 0.47.
Nothing crashes when this is wrong; the output is just bad. So each model wrapper owns its
normalization.

**Why SegFormer-B0?**
3.7 M parameters. Its hierarchical encoder gives global context plus multi-scale features, the decoder
is a small MLP, and it has no fixed positional embeddings, so input size can change. DeepLabV3+ is the
CNN counterpart: it gets context from dilated convolutions instead of attention.

**Why are lane markings hardest?**
They are 0.6% of pixels, and a thin line loses much of its IoU to a one-pixel boundary shift.
SegFormer also predicts at quarter resolution (128x96 here), where a distant line is narrower than one
cell. Options to test: higher input resolution, Dice loss, clamped class weights.

**What makes it fit in 8 GB?**
bf16 autocast, 512x384 input and a small model: peak reserved memory is 4.1 GB at batch 16.
`micro_batch_size` splits a batch and accumulates gradients. For plain cross-entropy the result
matches the full batch, which a test verifies. DeepLabV3+'s batch-norm and the Dice term see
micro-batches, so there the match is only approximate.

**Why cap GPU memory at 92%?**
Windows can page GPU memory into system RAM instead of failing, which makes training very slow without
an error. The cap raises a real out-of-memory error, which the trainer handles by halving the
micro-batch.

**Why bf16, not fp16?**
bf16 keeps float32's exponent range, so gradients don't underflow and no loss scaling is needed. The
code falls back to fp16 with `GradScaler` on GPUs without bf16.

**Why bootstrap over devices?**
Frames from one device are correlated, so resampling images would give intervals that are too narrow.

**Why is batch-1 GPU latency high for such a small model?**
The forward pass takes about 16 ms at batch 1 but about 3.1 ms per image at batch 8. At batch 1, the time
is mostly per-operation launch overhead, not arithmetic. A fused runtime such as TensorRT would likely
help more than a smaller network. On CPU, ONNX Runtime cuts the forward time by about 40%.

**How is latency measured correctly?**
GPU calls return before work finishes, so the code synchronizes before each clock read and discards
warm-up iterations. Full-video FPS is reported separately, because decoding, drawing and encoding take
real time. A single image in the dashboard shows higher latency than the benchmark (57 ms in the README
screenshot vs. 20 ms), probably because an idle laptop GPU has dropped its clocks.

**Is the confidence trustworthy?**
Expected calibration error is low on this test set (0.003), but most pixels are easy sky, road or
bonnet, which dominates the average. It says little about rare objects, boundaries or new domains.

**How much did more data help?**
The small run (1,000 images, 8 epochs) reached 0.778 test mIoU; the full run (7,895 images, 20 epochs)
reached 0.846. Lane markings went from 0.440 to 0.555 and `movable` from 0.682 to 0.813. Both data and
training length changed, so the gain cannot be credited to data alone. Validation mIoU was flat over the
last five epochs, so more epochs of the same recipe would probably add little.

**What would you do next?**
Run one controlled ablation on lane markings (resolution vs. loss), then
evaluate on ACDC for fog, rain, snow and night.
