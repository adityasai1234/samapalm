# ECGFounder single-lead model: offline runner, ONNX export, on-phone notes

Design contract section 9. ECGFounder (Li et al., NEJM AI 2025, <https://github.com/PKUDigitalHealth/ECGFounder>)
is a Net1D network trained on 10 s hospital ECGs. Its 1-lead checkpoint takes lead I, which is what the Kardia
records. We run it offline on the analysis laptop and compare it with the clinician read of the same strip
(hypothesis H6).

Code: `palmppg/ecg/founder.py` (vendored Net1D, preprocessing, window rule, folder runner),
`palmppg ecg founder` (CLI), `tools/export_ecgfounder_onnx.py` (ONNX export with a parity check),
`configs/ecgfounder_tasks.txt` (the 150 output labels, a copy of upstream `tasks.txt`; line i is output i - 1),
`tests/test_ecg_founder.py`.

## Ethics position on results

* Participants get the Kardia app's own result (its FDA-cleared determination and heart rate) on the one-page
  summary, with the signal-quality grade and a note that a study clinician reviews the strip.
* ECGFounder outputs are research annotations for the study clinician and for the H6 comparison. They are not
  shown or given to participants unless the ethics committee approves it and a clinician has over-read the strip.
  Every output file carries this note in its `use` field.
* No published evaluation of ECGFounder on Indian or South-Asian ECGs exists. Its authors did not evaluate it on
  Kardia lead I (a handheld, finger-contact recording); we have since checked it on public AliveCor recordings
  (section 5), where it separates AF well but is not calibrated. Treat its probabilities as uncalibrated for this
  cohort.

## 1. Get the weights (on a laptop with internet access)

The checkpoint is `1_lead_ECGFounder.pth` (about 370 MB, includes optimiser state) in the Hugging Face repository
`PKUDigitalHealth/ECGFounder`. It cannot be fetched from the build sandbox. Keep it under `work/` (git-ignored);
never commit it.

```bash
mkdir -p work/ecgfounder
# either
pip install huggingface_hub
huggingface-cli download PKUDigitalHealth/ECGFounder 1_lead_ECGFounder.pth --local-dir work/ecgfounder
# or
curl -L -o work/ecgfounder/1_lead_ECGFounder.pth \
  https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth
sha256sum work/ecgfounder/1_lead_ECGFounder.pth
```

If the repository asks you to accept terms or to log in, do that (`huggingface-cli login`) and note what you
accepted. Record the sha256 in DECISIONS.md the first time; every output JSON carries `weights_sha256`, so a
result can always be tied to the exact file.

The sha256 of the file downloaded on 2026-10-24 was
`f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603` (369,807,481 bytes).

Install the extra: `pip install -e ".[ecgmodel]"` (torch, onnx, onnxruntime).

**Keep torch in its own environment on macOS.** With torch installed alongside lightgbm and scikit-learn in
the same arm64 virtual environment, `pytest tests/` deadlocks inside `LGBM_DatasetCreateFromMat`: both link
their own OpenMP runtime and the two fight over it, and `OMP_NUM_THREADS=1` does not help. torch is an
optional extra for exactly this sort of reason. Use a second virtual environment for the model work, or
uninstall torch before running the whole suite. The export tool and the preprocessing tests do not need the
rest of the pipeline, and `palmppg/ecg/founder_prep.py` imports without torch at all.

## 2. Run it

```bash
palmppg ecg founder --weights work/ecgfounder/1_lead_ECGFounder.pth --atc data/.../kardia_0001.atc
palmppg ecg founder --weights work/ecgfounder/1_lead_ECGFounder.pth --participants <study_root or folder>
palmppg ecg founder ... --unfiltered        # z-score only, as upstream ptbxl_eval.py
palmppg ecg founder ... --out work/ecgfounder/run1   # write <out>/<PID>/<clip>_ecg_founder.json instead
```

`--atc` takes one ATC file (a BLE `<clip>_ecg_samples.csv` also works). `--participants` takes a folder of
participant folders, or a study root (its `participants/` is used). Under each participant folder every
`<clip>_ecg_samples.csv` (BLE capture, `t_ref_ns` + `lead1_mv`), `<clip>_ecg.atc`, `<clip>_kardia.atc` and
`kardia_*.atc` is found; for one clip the BLE CSV is preferred over the ATC written from the same capture. One
`<clip>_ecg_founder.json` is written per clip, next to the input unless `--out` is given. The command prints one
summary row per clip; exit code 3 if any clip failed.

Weights loading: the checkpoint is read with torch's weights-only unpickler (numpy scalar types allowed), and
every model weight must be present. If that load is refused, check the file's sha256 and pass `--trust-pickle`
(full unpickle, as upstream does: it runs code from the file).

### What happens to a strip

1. NaN -> 0; resample to 500 Hz with `resample_poly` (300 Hz: up 5, down 3). BLE CSV: fs from the `t_ref_ns`
   span, rounded to a whole number when within 1 percent (the measured value is kept as `fs_measured`).
2. Polarity check on the whole strip: peaks of the band-passed |signal| (above half its 99th percentile, at least
   0.3 s apart) are beats; if at least 70 percent of at least 3 beats have a negative dominant deflection, the
   strip is inverted (for example fingers on the wrong electrodes). Recorded as `polarity_flipped` with
   `polarity_negative_fraction`.
3. Non-overlapping 10 s windows from t = 0 (30 s -> 3 windows; a tail shorter than 10 s is dropped; a strip
   shorter than 10 s gives no window and null probabilities).
4. Default: each window filtered on its own exactly as upstream `dataset.py` / `util.filter_bandpass` (50 Hz notch
   Q = 30, 4th-order Butterworth 0.67-40 Hz filtfilt, minus a 0.4 s running median). `--unfiltered`: no filter,
   as `ptbxl_eval.py`. Recorded as `filtered` and `filter`.
5. z-score per window, `(x - mean) / (std + 1e-8)`, then Net1D and a sigmoid per label.
6. Window combination, fixed before any study data: max over windows for ectopic beats and pauses
   (PVC, PAC, PSVC, bigeminy, sinus pause: they can sit in one window only), mean for every other label
   (sustained rhythms, including SVT and VT). Per-window probabilities are always written too, so a short run in
   one window stays visible.

### Output JSON (`<clip>_ecg_founder.json`)

`pid`, `clip`, `input`, `input_kind`, `labels` (the 18-label rhythm subset: `index`, `rule`, `prob`,
`window_probs`), `all_labels` (150 names -> combined probability), `window_probs` (n x 150), `n_windows`,
`window_starts_s`, `filtered`, `filter`, `polarity_flipped`, `polarity_negative_fraction`, `fs_in`,
`resample_up_down`, `weights_sha256`, `torch_version`, `created_at`, `notes`, `use`.

Rhythm subset (index: label): 1 NORMAL SINUS RHYTHM, 3 SINUS RHYTHM, 4 SINUS BRADYCARDIA, 5 ATRIAL FIBRILLATION,
6 SINUS TACHYCARDIA, 9 PREMATURE VENTRICULAR COMPLEXES, 16 PREMATURE ATRIAL COMPLEXES, 19 PREMATURE
SUPRAVENTRICULAR COMPLEXES, 32 ATRIAL FLUTTER, 33 MARKED SINUS BRADYCARDIA, 34 WITH SINUS ARRHYTHMIA,
39 UNDETERMINED RHYTHM, 49 JUNCTIONAL RHYTHM, 79 WITH 1ST DEGREE AV BLOCK, 91 IN A PATTERN OF BIGEMINY,
93 SUPRAVENTRICULAR TACHYCARDIA, 98 VENTRICULAR TACHYCARDIA, 142 WITH SINUS PAUSE.

No probability threshold is applied here. Thresholds for the H6 comparison are fixed in the analysis plan, not in
this runner.

## 3. Export to ONNX

```bash
python tools/export_ecgfounder_onnx.py --weights work/ecgfounder/1_lead_ECGFounder.pth
# -> work/ecgfounder/ecgfounder_1lead_fp32.onnx and ecgfounder_1lead_fp32.report.json
python tools/export_ecgfounder_onnx.py --random-weights --out /tmp/rand.onnx   # pipeline check only
```

The tool exports fp32, opset 17, and runs ONNX Runtime against torch on random z-scored windows and on simulated
ECG windows (sinus, AF-like, ectopy, inverted; filtered and unfiltered). Pass: max |delta p| < 1e-4 on all 150
outputs. The JSON report lists versions, operators, sizes, both sha256 values and the parity numbers.

Checked with the real weights (2026-10-24, torch 2.14.1 / onnx 1.23.2 / onnxruntime 1.31.0): the export passes
with max |delta p| 2.1e-6 on random windows and 6.9e-7 on simulated ECG, and max |delta logit| 1.8e-5. The file
is 123.3 MB. Weights sha256 `f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603`
(`1_lead_ECGFounder.pth`, 369,807,481 bytes); the CI model job checks that sum before exporting.

Pad fix: upstream zero-pads before each max-pool. After constant folding, ONNX Runtime fuses that Pad into
MaxPool's own padding, which pads with -inf instead of 0; with the trained weights this gave logit errors up to
0.8 (reported by the OpenHolter wrapper, which found the fix). The export writes that pad as a Concat of zeros
(`founder.onnx_export_mode`), which cannot be fused; the maths is unchanged and the test suite checks
torch == ONNX Runtime within 1e-4.

## 4. On the phone

Built, as of 2026-10-24.

* Preprocessing: `android/ecg-model` (`org.samahealth.ecgmodel.FounderPrep`) is a port of
  `palmppg/ecg/founder_prep.py`, which was split out of `founder.py` so the chain can be imported, tested and
  used to generate fixtures without torch. `tools/make_founder_fixtures.py` writes
  `configs/founder_fixtures/preprocess.json` (simulated strips, every intermediate stage, the filter
  coefficients and the combination rule) and both `tests/test_founder_prep.py` and
  `android/ecg-model/src/test/.../FounderPrepTest.kt` check against it. The Kotlin resampling matches scipy to
  2e-6, the filtered windows to 5e-6 and the model input to 1e-4, all in float32, which is the precision the
  model is fed in.
* Checked end to end on 2026-10-24: the tensors the Kotlin port produces were run through the real exported
  graph with ONNX Runtime and compared with the Python runner's, giving max |delta p| 4.8e-6 per window and
  1.0e-6 after combining, with the same top labels (a simulated 72 bpm sinus strip reads "sinus rhythm" 0.99).
  Reproduce it with `./gradlew :ecg-model:test -PfounderDump=<dir>`, which writes the tensors, then run the
  graph on those files and on `model_input_f32_b64` from the fixture.
* Inference: `org.samahealth.onboarding.ecg.FounderOnnx` in the app. The model file is optional: it is looked
  for in the APK assets and then in `<externalFilesDir>/model/ecgfounder_1lead_fp32.onnx`, so a phone can be
  given the file without a new build, and the app simply offers no pre-read when it is absent.
* Where it shows: the Quality tab's clip detail, behind "Research pre-read (study clinician)", with a line
  saying what it is. It is never on the participant summary.
* APK size: ONNX Runtime's native library is 17.5 MB for arm64 and 20 MB for each other ABI, so
  `android/app/build.gradle.kts` packages arm64-v8a only (add x86_64 there to run on an emulator). That makes
  the APK about 47 MB without the model. The 123 MB model is not bundled by default: the `model` job in
  `.github/workflows/onboarding.yml`, run by hand with `build_model: true`, downloads the weights, exports,
  checks torch against ONNX Runtime and uploads a separate APK with the model inside.

### Notes from the export (for reference)

* Model I/O: input `ecg`, float32 `[batch, 1, 5000]` (batch dynamic, length fixed); outputs `logits` and `probs`,
  float32 `[batch, 150]`; label i is line i + 1 of `configs/ecgfounder_tasks.txt`. Run all windows of a strip as
  one batch.
* The graph is the network only. The phone must reproduce steps 1-6 above: resample 300 -> 500 Hz (polyphase,
  as scipy `resample_poly(x, 5, 3)`), polarity check, 10 s windows, optional filter, z-score, window combination.
  The unfiltered setting needs only resampling and z-score, which is the simplest faithful port; record which
  setting the phone used, exactly as the laptop JSON does. Python should generate golden fixtures (strip in,
  window tensor and probabilities out) under `configs/` for the Kotlin port, as for the quality scorer.
* Runtime: ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android`, full build; the graph uses
  Conv, MaxPool, Gemm, Einsum, Pad, Concat, Slice, ReduceMean, Sigmoid and a few shape ops, all standard ONNX).
  A reduced-operator build must include Einsum.
* Size and speed: 123 MB fp32 (copy it to app storage; do not bundle it in the APK by default). About 1.1 GMAC
  per 10 s window; the OpenHolter wrapper measured about 48 ms per window on one desktop CPU core with ONNX
  Runtime, so a 30 s strip (3 windows) should take well under a few seconds on a mid-range phone; measure it.
* int8: do not ship. OpenHolter measured max |delta p| about 0.76 for both dynamic and static int8 against fp32.
* Show the result to the operator only as "research output for clinician review", never on the participant
  summary (section 9).

## 5. Checked on public Kardia-type recordings (2026-11-05)

`tools/ecgfounder_public_eval.py` runs the model through this runner's own preprocessing (`founder.preprocess`,
the window rule and the mean combination for AF) on two public sets. **CinC 2017**: the PhysioNet/CinC Challenge
2017 training set, 8,528 single-lead AliveCor (Kardia) recordings at 300 Hz, labelled Normal, AF, Other rhythm
or Noisy; split 70/15/15 by recording, stratified, seed 0. **PTB-XL fold 10**: the recommended PTB-XL test fold,
lead I at 100 Hz (2,198 hospital ECGs, 152 with AFIB). The AF threshold is chosen once on CinC validation (Youden)
and carried over unchanged to CinC test and to PTB-XL. Weights sha256 `f863a388...` as above; torch 2.15.0 on
Apple MPS. Results JSON: `docs/results/ecgfounder_public_eval.json`.

| Setting | Data | n (AF) | AF AUROC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|---|---|
| zero-shot, filtered (default) | CinC 2017 test | 1,279 (113) | 0.970 (0.953-0.984) | 0.894 | 0.930 |
| zero-shot, filtered (default) | PTB-XL fold 10, lead I | 2,198 (152) | 0.979 (0.961-0.992) | 0.934 | 0.978 |
| zero-shot, unfiltered | CinC 2017 test | 1,279 (113) | 0.976 (0.962-0.987) | 0.912 | 0.940 |
| zero-shot, unfiltered | PTB-XL fold 10, lead I | 2,198 (152) | 0.978 (0.958-0.991) | 0.928 | 0.979 |
| fine-tuned on CinC train, filtered | CinC 2017 test | 1,279 (113) | 0.984 (0.976-0.991) | 0.973 | 0.921 |
| fine-tuned on CinC train, filtered | PTB-XL fold 10, lead I | 2,198 (152) | 0.979 (0.961-0.993) | 0.941 | 0.968 |

What this says, and what it does not:

* The pretrained ATRIAL FIBRILLATION output already separates AF well on handheld single-lead recordings of the
  Kardia family, with no training on them. This answers the narrower half of the gap in the ethics section
  above (Kardia lead I). It says nothing about Indian or South Asian patients: neither set is from that
  population.
* The AF probability is not calibrated for Kardia strips. The threshold that best separates AF on CinC
  validation is 0.78 filtered and 0.75 unfiltered, not 0.5. Any threshold used for H6 still belongs in the
  analysis plan, fixed before study data; these values are a starting point for that discussion, not a choice.
* Fine-tuning the whole network with a 4-class head (N, AF, Other, Noisy; 3 epochs, best by the Challenge score
  on validation) gained 0.014 AUROC on CinC test, with overlapping intervals, and nothing on PTB-XL. Its Challenge
  score on CinC test was 0.796 (F1: N 0.877, AF 0.784, Other 0.729, Noisy 0.482). The study keeps the
  pretrained model (D-039, D-046); the fine-tuned weights stay under `work/` and are not exported to the phone.
* The runner's polarity check inverted 1,689 of the 8,528 CinC strips (20 percent) and 48 of the 2,198 PTB-XL
  lead I records. Handheld recordings are often taken with the fingers swapped, so the check matters here.
* 16 CinC strips are shorter than 10 s and give no window, as the runner specifies; they are left out of the
  counts above.
* CinC 2017 has no patient identifiers, so the same person may appear in more than one of its splits. PTB-XL
  fold 10 is the check without that problem, and the fine-tuned model was never trained on it.

Reproduce (about 15 minutes for zero-shot and 12 for fine-tuning on an M4; the public data are about 700 MB):

```bash
python tools/ecgfounder_public_eval.py --weights work/ecgfounder/1_lead_ECGFounder.pth \
  --cinc work/public/cinc2017 --ptbxl work/public/ptbxl --device mps --finetune
```

`work/public/cinc2017` holds `REFERENCE-v3.csv` and `training2017/` from
<https://physionet.org/content/challenge-2017/1.0.0/>; `work/public/ptbxl` holds `ptbxl_database.csv` and
`records100/` from <https://physionet.org/content/ptb-xl/1.0.3/>.

### 5.1 The phone path, and what would improve it (2026-11-05)

The phone gives the same answers. Three links were checked, and each holds:
- The Kotlin preprocessing matches the Python fixtures (`./gradlew :ecg-model:test`, 12 of 12 tests pass).
- The export matches torch on the real weights (max |delta p| 1.4e-6).
- The exported graph, run with ONNX Runtime on the real strips, gives the torch figures exactly: AF AUROC 0.970 on CinC test and 0.979 on PTB-XL.

`tools/ecgfounder_public_improvements.py` then tried cheap changes, with the same splits and threshold rule.
Results: `docs/results/ecgfounder_public_improvements.json`.

| Variant | CinC test AF AUROC (95% CI) | PTB-XL AF AUROC (95% CI) |
|---|---|---|
| A. current: AF output, 10 s windows, mean | 0.971 (0.953-0.984) | 0.979 (0.961-0.992) |
| B. 5 s step (half-overlapping windows) | 0.973 (0.955-0.986) | 0.979 (0.961-0.992) |
| C. max of AF and atrial flutter outputs | 0.971 (0.954-0.984) | 0.979 (0.960-0.992) |
| D. logistic layer on all 150 outputs (fit on CinC train) | 0.979 (0.965-0.989) | 0.984 (0.972-0.993) |
| E. RR-interval irregularity alone (6 features) | 0.937 (0.912-0.957) | 0.952 (0.939-0.963) |
| F. AF output + RR irregularity (fit on CinC train) | 0.978 (0.966-0.988) | 0.980 (0.962-0.992) |

* None of the ranking changes is clearly better than the current output: every interval overlaps A's.
  D is the only one that helps on both sets, by under 0.01. It is a single 150-weight dot product, so it would
  port to the phone easily, but the gain does not yet justify changing the pre-read (D-046).
* Calibration is the real problem. On CinC test the raw AF probability averages 0.36 on strips without AF and
  0.93 on strips with AF. A clinician reading 0.36 on a normal Kardia strip would be misled.
* A Platt fit on CinC validation fixes that. Brier score falls from 0.165 to 0.031 on CinC test and from 0.047
  to 0.014 on PTB-XL, and the ranking does not change. With that fit, a raw output of about 0.94 corresponds to
  an even chance of AF at CinC's AF share (about 9 percent of strips).
* Showing a calibrated probability on the phone is a change to the pre-read the clinician sees, so it belongs in
  the analysis plan with the H6 threshold, not in this runner. The public fit is a starting point; refit it on
  the study's own clinician-read strips before relying on it.
* Other open models: ECG-FM (Bo Wang lab) is a 12-lead, 5 s model, and its published off-the-shelf rhythm model
  transferred poorly to new settings without fine-tuning. HuBERT-ECG reports 0.88-0.92 AUROC on single-lead
  benchmarks. Neither gives a reason to expect better than ECGFounder's 0.97-0.98 on Kardia lead I, so neither
  was run here.

## 6. Licences

* Code: ECGFounder is MIT (c) 2025 PKUDigitalHealth. The vendored Net1D in `palmppg/ecg/founder.py` keeps the
  licence text and the source URL in its module docstring; `configs/ecgfounder_tasks.txt` is upstream
  `tasks.txt` unchanged.
* Weights: published alongside the MIT code on Hugging Face, but they were trained on HEEDB (Harvard-Emory ECG
  Database) and other data with their own access terms. Confirm with the authors in writing that research use
  of the weights in this study is covered, and whether any HEEDB data-use terms carry over, before results are
  reported. Do not redistribute the checkpoint or the exported ONNX file outside the study team until that is
  settled.
