# Baseline Comparison

Benchmark data from related work for the scalability table.

## Real Measurements

- **funshade/**: FSS-based face matching (de Cock et al., PoPETs 2023). Run `python3 funshade/benchmark_funshade.py`.

## Paper-Reported Numbers

- **paper_baselines.json**: IDFace (0.126s/1M), Grote (3.4s/16K), PANTHER (18s/10M), CryptoFace (1364s), HyDia.
- **hydia/**: Docker build instructions for HyDia (OpenFHE-based).

## TFHE Benchmark Data

- **tfhe_real_benchmark.json**: CM-BioVite timing
- **table1_cm_timing.json**: CM-GGSW timing at w=2,4,6,8
- **table2_e2e_comparison.json**: End-to-end comparison
- **params_tfhe.json**: TFHE parameters

## Generate LaTeX Tables

```bash
python3 table_generator.py
```
