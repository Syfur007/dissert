# Polyp cue reliability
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
