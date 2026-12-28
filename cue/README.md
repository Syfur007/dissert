# Cue reliability • CPU framework 1.2

The FAR v1.1 matrix and measurement definitions are retained. No FAR training adapter or GPU release is enabled here. The ClinicDB runner below is an isolated engineering fixture only. Source-only private inventory must pass linkage and eligibility review before a FAR run. No outcomes are included.

From cue/ with Linux x86-64 and Python 3.12.14, use a new environment. The exact CPU package set is in cpu.lock. GPU libraries require separate verification.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r cpu.lock
bash bootstrap.sh --model-only
python study.py test
python -m unittest -q test_measurement test_inventory
python probe.py status
python probe.py audit
python probe.py save
python probe.py restore
```

The probe uses synthetic images only. Keep synthetic.pt and expected.json local. status checks the planning ledger only. Save and restore must run as separate processes. The model input uses fixed channel means and population SD from clean fit RGB after encoding, floored at 1e-6. All geometry and flip draws are paired across arms. Training perturbations follow resize. Diagnostic perturbations precede resize.

Set delta to (1−a)(mean Y′−Y′) bounded by −min(R,G,B) and 1−max(R,G,B) of the original pixel. Add the same delta for every chroma factor b, then add (1−b)(Y′−RGB). The chroma change moves toward a gray value within the original channel range. A final clamp catches roundoff. The mixed control uses final clipping alone. The raw control allows extrapolation. severity.csv measures SD(Y′) and RMS(Cb,Cr) relative to clean after undoing the model's fixed units, leaving negligible denominators blank. Cross-talk compares luma against the same a with b=1 and chroma against the same b with a=1. Report achieved severity, especially at saturated pixels. Matched geometry is unchanged.

FAR source documentation and attribution: https://doi.org/10.5281/zenodo.20284781 and https://doi.org/10.1007/s10278-026-02268-5. Use privately with institutional clearance. Inventory, credentials, masks, checkpoints and results must never be published in this repository.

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
