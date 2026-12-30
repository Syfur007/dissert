# Cue reliability • source framework 1.5

The FAR v1.1 matrix and measurement definitions are retained. The FAR adapter supports private local archives. Real execution requires independent review and release. The separate ClinicDB development reference uses a single Small model. See [development gates](protocol/credibility.md). Source-only private inventory must pass linkage and eligibility review before a FAR run. No outcomes are included.

From cue/ with Linux x86-64 and Python 3.12.14, use a new environment. The exact CPU package set is in cpu.lock. GPU libraries require separate verification.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r cpu.lock
bash bootstrap.sh --model-only
python study.py test
python -m unittest -q test_measurement test_inventory test_component_manifest test_reference test_far
python probe.py status
python probe.py audit
python probe.py save
python probe.py restore
```

The probe uses synthetic images only. Keep synthetic.pt and expected.json local. status checks the planning ledger only. Save and restore must run as separate processes. The model input uses fixed channel means and population SD from clean fit RGB after encoding, floored at 1e-6. All geometry and flip draws are paired across arms. Training perturbations follow resize. Diagnostic perturbations precede resize.

Set delta to (1−a)(mean Y′−Y′) bounded by −min(R,G,B) and 1−max(R,G,B) of the original pixel. Add the same delta for every chroma factor b, then add (1−b)(Y′−RGB). The chroma change moves toward a gray value within the original channel range. A final clamp catches roundoff. The mixed control uses final clipping alone. The raw control allows extrapolation. severity.csv measures SD(Y′) and RMS(Cb,Cr) relative to clean after undoing the model's fixed units, leaving negligible denominators blank. Cross-talk compares luma against the same a with b=1 and chroma against the same b with a=1. Report achieved severity, especially at saturated pixels. Matched geometry is unchanged.

FAR source documentation and attribution: https://doi.org/10.5281/zenodo.20284781 and https://doi.org/10.1007/s10278-026-02268-5. Use privately with institutional clearance. Inventory, credentials, masks, checkpoints and results must never be published in this repository.
## FAR source runner

Run from cue/ after the model-only setup above. Keep WORK private and outside the checkout. Use a new work directory per manifest. The synthetic integration test runs all 24 jobs across process restarts and checks one uninterrupted control.

```bash
python -m unittest -q test_far
WORK=$(mktemp -d)
python far.py fixture "$WORK"
python train.py far "$WORK" --job far-split-photo-42 --stop-after 1
python train.py far "$WORK" --job far-split-photo-42
python evaluate.py far "$WORK" --job far-split-photo-42
python far.py status "$WORK"
```

The fixture generates JPEG frames and masks under PatientN/{Polyp,BinaryMask,Healthy}. Only deterministic fixture bytes qualify for the two-epoch 64-square CPU path. For reviewed source data use a separate private directory and the original authorized ZIP. No downloader is included.

```bash
python component_manifest.py "$REVIEWED_FRAME_EXCLUSIONS" "$WORK"
python resize_census.py "$WORK" "$ZIP"
# Only after independent release for each stage
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python train.py far "$WORK" --archive "$ZIP" --job far-split-photo-42 --pilot
python train.py far "$WORK" --archive "$ZIP" --job far-split-photo-42
python evaluate.py far "$WORK" --archive "$ZIP" --job far-split-photo-42
```

Use the frozen private frame-exclusion allocation. The original ungrouped preflight does not supply this allocation. Verify the pinned ZIP, component assignments, exact image duplication, native annotation support and near-match candidates. These are acceptance checks against metadata. Verify the archive layout, linkage, unmatched entries and every candidate before approving the manifest. Any discrepancy requires review. The manifest retains its initial review status. Exclude healthy frames of positive patients. Only fit positives contribute to normalization and optimization.

The private release.json is an operator attestation. Require manifest (manifest.json SHA-256), reviewed and storage_verified true, jobs (assigned IDs from runs.json), then pilot_authorized true for a separate single-epoch pilot under pilot/. After acceptance require pilot_accepted and reference_reviewed for far-rgb-base-42, plus baseline_reviewed for other arms. Repeat --job for disjoint assignments. Use one canonical scheduler and storage with POSIX locking and atomic rename. Locks only protect shared filesystems. Verify independent durable readback before release. Never copy pilot states into main jobs. For evaluation consolidate all 24 training receipts and outputs, freeze the mapping frozen of every ID to best.pt SHA-256, and require diagnostics_released true. Access control and scientific signoff are external to this CLI.

FAR uses one randomly sampled frame per fit component per epoch, paired across conditions. Use the 256-square recipe below with component-equal native validation Dice at 0.5 for selection. Resume with the identical command and environment. Completion receipts bind source, job, manifest and file hashes. Status checks completed outputs. Native sigmoid probabilities are resized before strict thresholding. Each report includes validation replay, the calibration-only 1% component-equal pixel FPR operating point and diagnostic positive and normal-only measurements at both thresholds. Negative frame tuples hold foreground pixels, total pixels and largest connected component. Report achieved rates separately. This runner scores clean source data only. External assessment, cross-provider scheduling, storage sync and corruption analysis are separate.

## Single-seed development reference

Use a new private directory. The two commands have different objectives and checkpoint directories. Resume the reference with a higher absolute stop after preserving the previous generation. Strict resume keys include the code and hardware environment. The test partition is reserved.

```bash
python clinic_reference.py tiny "$WORK" --archive "$CLINIC" --stop 180
# Download the pinned text lists only, from the authors' public ClinicDB share
for pair in train:1h70afJzCwBabuwgeZEXwJSJCjzPvS6GL val:1CanipjakqvNQUZYpKe-KJ0TkQB-Ky7AY test:1KUjHaITi6lWNxveLQpd9_lhYyEStcYMb
do
  curl -fsSL "https://drive.google.com/uc?export=download&id=${pair#*:}" -o "$WORK/ref-${pair%:*}.txt"
done
CUBLAS_WORKSPACE_CONFIG=:4096:8 python clinic_reference.py reference "$WORK" --archive "$CLINIC" --lists "$WORK" --stop 1
```

## ClinicDB engineering fixture


Separate Python 3.12 environment. Read protocol/design.md before use. Development-only feasibility and validation replay. No clinical use.

Research and education only for [ClinicDB mirror](https://www.kaggle.com/datasets/balraj98/cvcclinicdb). Cite Bernal et al. (2015), WM-DOVA maps for accurate polyp highlighting in colonoscopy. Numeric ranges transcribed from [dataset documentation](https://github.com/dataset-ninja/cvc-612/blob/main/ABSTRACT.md). Do not redistribute data. Download the matching ZIP privately to /tmp/clinic.zip. SHA-256 checks for archive and model source are in bootstrap.sh. Expected locked CSV checksum is enforced in train.py.

[SLDGroup MK-UNet](https://github.com/SLDGroup/MK-UNet/tree/2fa8b230a057602539af7655203ad434bf56a5b6) supplies MK_UNet_S. The accompanying LICENSE applies to that upstream model. Bootstrap retrieves unmodified BSD-3-Clause code. Preserve its notice. No pretrained weights.

From cue/ on Linux with Python 3.12 and sha256sum, run without Python optimization flags.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
bash bootstrap.sh
python cohort.py smoke
STOP_AFTER=1 python train.py split photo 42 cpu
python train.py split photo 42 cpu
python evaluate.py photo cpu split 42
```

The CPU mode is a two-epoch plumbing test on two fit and two validation frames. Repeating a command resumes at the last completed epoch. Back up models/ privately with checksums. Never commit outputs. For a compatible CUDA wheel pair use the corresponding official CUDA index instead of cpu. Pilot only after environment and storage verification.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python train.py split photo 42 pilot
python evaluate.py photo pilot split 42
```

Main is gated by private protocol/pilot-approved after an accepted GPU pilot, restore test, split and resource review. Use main in place of pilot. Allocate each (arm, augmentation, seed) once across providers. No concurrent writers. Study arms rgb, ycc, split and grb. Augmentations base and photo. Never use evaluation data for checkpoint selection. External assessment and any learned gating are outside this entry point.

After the 200-epoch author-list generation is committed, replay the validation-selected state with the matching private JSON receipt (sha256 and key). The scorer verifies the schedule and requires CPU replay to match validation within 0.002 Dice per frame and column before scoring test once.

```bash
python score_reference.py "$LAST" "$RECEIPT" "$CLINIC" "$WORK" "$WORK/test.json"
```
