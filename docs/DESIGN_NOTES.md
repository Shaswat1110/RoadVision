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
cell. I tested that explanation on validation data. Shrinking the true labels to 128x96 and enlarging them
again already lowers lane IoU to 0.586 with no model involved, and the models find only about 3% of markings
up to 4 px wide but nearly 90% of those 16 to 32 px wide. Giving the same weights a 768x576 input gains 0.05
lane IoU. `movable` is also rare but scores 0.82, so class imbalance is not the main cause. Details are in
`ERROR_ANALYSIS.md`.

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
SegFormer-B0's forward pass takes about 14 ms at batch 1 but about 3 ms per image at batch 8. At batch 1, the time
is mostly per-operation launch overhead, not arithmetic. A fused runtime such as TensorRT would likely
help more than a smaller network. On CPU, ONNX Runtime also cuts the forward time substantially.

**How is latency measured correctly?**
GPU calls return before work finishes, so the code synchronizes before each clock read and discards
warm-up iterations. Full-video FPS is reported separately, because decoding, drawing and encoding take
real time. A single image in the dashboard shows higher latency than the benchmark (57 ms in the README
screenshot vs. about 17 ms), probably because an idle laptop GPU has dropped its clocks.

**Is the confidence trustworthy?**
Expected calibration error is low on this test set (0.003), but most pixels are easy sky, road or
bonnet, which dominates the average. It says little about rare objects, boundaries or new domains.

**How much did more data help?**
The small run (1,000 images, 8 epochs) reached 0.778 test mIoU; the full run (7,895 images, 20 epochs)
reached 0.846. Lane markings went from 0.440 to 0.555 and `movable` from 0.682 to 0.813. Both data and
training length changed, so the gain cannot be credited to data alone. Validation mIoU was flat over the
last five epochs, so more epochs of the same recipe would probably add little.

**Transformer or CNN: which won?**
Neither, on accuracy. With the same data, resolution, schedule, loss and seed, SegFormer-B0 got 0.846 and
DeepLabV3+ (MobileNetV2) 0.843 test mIoU. I compared them with a paired bootstrap, because both models see
the same hard images and that shared difficulty should cancel. The test interval just excludes zero
(+0.0002 to +0.0052), but validation points slightly the other way (-0.0006, interval spans zero). The
bootstrap covers which devices were sampled, not training randomness, and each model was trained once. So
I call it a tie. Learning rates were set per model and neither was tuned.

**Then which would you deploy?**
DeepLabV3+ on a CPU: about 1.5x faster in PyTorch and more than 2x in ONNX Runtime, since depthwise
convolutions are well optimized there. On this GPU they are within about a millisecond. Licensing also
favours it: NVIDIA's `mit-b0` weights are non-commercial. SegFormer is slightly smaller (3.7 M vs 4.4 M
parameters) and better calibrated here (ECE 0.003 vs 0.005).

## The web application

**Why no Celery, Redis or microservices?**
There is one user and one GPU. A second worker would compete for the same device, and a broker would add a
service to install and monitor. One thread with a queue gives background work, progress and cancellation. I
would change this when jobs must survive a crash mid-run or spread over several GPUs; `jobs.py` is the only
file that would be replaced.

**What happens if the server dies during a job?**
The job's row still says `running`. At startup every active job is marked `failed` with a reason, because
its worker is gone. Claiming to resume would be wrong, since a half-written MP4 cannot be continued.

**How do you avoid a race between "cancel" and "finish"?**
Each state change is one SQL statement, `UPDATE ... WHERE id = ? AND status IN (...)`. SQLite runs it
atomically and the row count says who won. Reading the status first and writing it later would leave a gap.

**Why are opacity and class toggles instant?**
The server sends a PNG with class IDs 0 to 4, not a finished picture. The browser colours the pixels on a
canvas, so display settings never reach the model. A browser test checks that no request is sent.

**Why is there a lock around inference?**
Two models running at once would slow each other, so both reported latencies would be wrong. Requests wait
for one frame instead.

**Why polling, not WebSockets?**
Polling needs no connection state, so a reload, a sleeping laptop or a server restart just works. With one
user, two small requests per second cost nothing. I would use server-sent events with many watchers.

**How can a localhost app be attacked?**
By a website open in the same browser. It can post forms to `localhost`, so the server rejects changes whose
`Origin` is another site. It can also point its own domain at 127.0.0.1 (DNS rebinding), so the `Host`
header must be a known name. Upload size is counted while reading, because `Content-Length` can lie.

**What did the browser tests find that type checks did not?**
Recent Chromium versions return a promise from `window.scrollTo`. A one-line React effect passed it on as
its cleanup function, and the page crashed on navigation. Types, lint and unit tests were all green. The
accessibility scan also found unreadable text in the middle of the confusion matrix's colour scale.

**Why is fp32 faster than bf16 for one image?**
At batch 1 the GPU mostly waits for operations to be launched, and autocast adds casts. Lower precision pays
off with larger batches and in training memory. The same effect makes a 1.5x larger input nearly free.

**Does one model handle bad images better?**
On six synthetic effects at full strength, SegFormer-B0 stays 0.02 to 0.06 mIoU ahead, and the paired
intervals exclude zero. With one training run per model I call it a lead, not a result. It is also not
evidence about real weather.

**What would you do next?**
Train at 768x576, because validation evidence points at resolution, then run several seeds, then
evaluate on ACDC for fog, rain, snow and night.
