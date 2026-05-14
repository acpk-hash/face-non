# End-to-End Face Identification Test

Real face images through both TFHE and CKKS-Ultra protocols.
Datasets are downloaded locally via script; they are not committed to the repository.

## Dataset Setup

```bash
bash download_datasets.sh
```

This creates:
- `lfw_dataset/lfw/`
- `datasets/cfp/`

## Run

```bash
# Default: LFW, 200 gallery, 100 queries
python3 run_e2e_test.py

# All datasets (LFW + CFP-FP + CFP-FF)
python3 run_e2e_test.py --all-datasets

# Gallery size sweep (50, 100, 200, 500)
python3 run_e2e_test.py --sweep

# CFP frontal-to-profile only
python3 run_e2e_test.py --dataset cfp_fp --data-path datasets/cfp --threshold 0.4
```

## Results

| Dataset | Scenario | Gallery | TFHE Acc | CKKS Acc | TPR |
|---------|----------|:-------:|:--------:|:--------:|:---:|
| LFW | same person, different photo | 200 | 100% | 100% | 100% |
| CFP-FF | frontal → frontal | 200 | 100% | 100% | 100% |
| CFP-FP | frontal → profile | 200 | 87.5% | 89.6% | 100% |

Gallery size sweep (LFW):

| Gallery | Queries | TFHE Acc | CKKS Acc | TFHE ms/q | CKKS ms/q |
|:-------:|:-------:|:--------:|:--------:|:---------:|:---------:|
| 50 | 50 | 100% | 100% | 0.2 | 2.5 |
| 100 | 50 | 100% | 100% | 0.3 | 4.9 |
| 200 | 50 | 100% | 100% | 0.7 | 11.0 |
| 500 | 50 | 100% | 100% | 1.5 | 26.7 |

## Pipeline

```text
Image → FaceNet(VGGFace2, d=512) → L2 normalize → K-Means route
  ├── TFHE: batch(w=4) negacyclic inner product → DOTE
  └── CKKS: column-wise CMult → GroupEvalSum → noise flood → DOTE
```

## Dependencies

```bash
pip install torch torchvision facenet-pytorch numpy Pillow
```
