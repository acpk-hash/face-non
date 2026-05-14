#!/usr/bin/env python3
"""
PackedFace End-to-End Test: Real Face Images → TFHE / CKKS Protocol → Match
============================================================================

Tests the COMPLETE pipeline on real face images through BOTH protocols:

  Image → FaceNet(512-d) → K-Means Route
    ├─→ TFHE path: twist → quantize → negacyclic inner prod → DOTE threshold
    └─→ CKKS path: column-wise encode → CMult → GroupEvalSum → noise flood → DOTE

Supports multiple datasets (LFW, CFP-FP, CFP-FF) and gallery/query size sweeps.

The protocol simulations reproduce the EXACT same mathematics as the Rust (TFHE)
and C++ (CKKS) implementations. For real cryptographic timing, the benchmark
binaries should be used separately:
  - TFHE: tfhe_face_recognition/target/release/packedface-bench
  - CKKS: ckks_face_recognition/build/ckks_ultra_bench

Usage:
    python run_e2e_test.py                              # default: LFW, 200 gallery, 100 queries
    python run_e2e_test.py --n-gallery 500 --n-queries 200
    python run_e2e_test.py --sweep                      # test across multiple gallery sizes
    python run_e2e_test.py --all-datasets               # LFW + CFP-FP + CFP-FF
    python run_e2e_test.py --dataset cfp_fp --data-path datasets/cfp --threshold 0.4
"""

import os, sys, time, json, argparse
import numpy as np
from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# PCA Projection (offline, fits on gallery features)
# ═══════════════════════════════════════════════════════════════

class PCAProjector:
    """Proper PCA projection matrix fitted on gallery embeddings.

    Matches the C++ paper description: offline PCA matrix computed on
    training embeddings, then applied to query/gallery at runtime.
    After projection the vectors are L2-renormalised so cosine similarity
    is preserved in the reduced space.
    """
    def __init__(self, n_components: int = 128):
        self.n_components = n_components
        self.components_ = None   # shape (n_components, d_orig)
        self.mean_ = None         # shape (d_orig,)

    def fit(self, X: np.ndarray):
        """Fit PCA on gallery feature matrix X of shape (N, d)."""
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # Economy SVD: U (N,k), S (k,), Vt (k,d)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n_components]  # (n_components, d)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project X (N, d) → (N, n_components) and L2-renormalise."""
        assert self.components_ is not None, "PCAProjector not fitted"
        Xc = X - self.mean_
        proj = Xc @ self.components_.T          # (N, n_components)
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return proj / norms

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        """Project single vector x (d,) → (n_components,), L2-normalised."""
        xc = x - self.mean_
        proj = self.components_ @ xc            # (n_components,)
        norm = np.linalg.norm(proj)
        return proj / norm if norm > 0 else proj

# ═══════════════════════════════════════════════════════════════
# Feature Extraction (VGGFace2 pretrained, no fine-tuning)
# ═══════════════════════════════════════════════════════════════

def load_encoder():
    """Load VGGFace2 pretrained FaceNet (InceptionResnetV1)."""
    try:
        from facenet_pytorch import InceptionResnetV1, MTCNN
        import torch
    except ImportError:
        print("ERROR: pip install torch torchvision facenet-pytorch Pillow")
        sys.exit(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    mtcnn = MTCNN(image_size=160, margin=0, device=device)
    return model, mtcnn, device

def extract_feature(path, model, mtcnn, device):
    """Extract 512-dim L2-normalized feature from face image."""
    import torch
    from PIL import Image
    img = Image.open(path).convert('RGB')
    face = mtcnn(img)
    if face is None:
        return None
    with torch.no_grad():
        emb = model(face.unsqueeze(0).to(device)).cpu().numpy().flatten()
    return emb / np.linalg.norm(emb)

# ═══════════════════════════════════════════════════════════════
# Dataset Loaders
# ═══════════════════════════════════════════════════════════════

def load_lfw(lfw_path, max_persons=500, min_images=2):
    """Load LFW: persons with >= min_images photos."""
    persons = {}
    for d in sorted(Path(lfw_path).iterdir()):
        if not d.is_dir(): continue
        imgs = sorted(d.glob("*.jpg"))
        if len(imgs) >= min_images:
            persons[d.name] = [str(p) for p in imgs]
        if len(persons) >= max_persons: break
    return persons

def load_cfp(cfp_path, max_persons=500, mode="fp"):
    """Load CFP dataset. mode='fp' = frontal-profile, 'ff' = frontal-frontal."""
    persons = {}
    img_dir = os.path.join(cfp_path, "cfp-dataset", "Data", "Images")
    if not os.path.exists(img_dir):
        img_dir = cfp_path
    for d in sorted(Path(img_dir).iterdir()):
        if not d.is_dir(): continue
        frontals = sorted((d / "frontal").glob("*.jpg")) if (d / "frontal").exists() else []
        profiles = sorted((d / "profile").glob("*.jpg")) if (d / "profile").exists() else []
        if mode == "fp" and len(frontals) >= 1 and len(profiles) >= 1:
            persons[d.name] = [str(frontals[0]), str(profiles[0])]
        elif mode == "ff" and len(frontals) >= 2:
            persons[d.name] = [str(frontals[0]), str(frontals[1])]
        if len(persons) >= max_persons: break
    return persons

def load_dataset(path, dataset_type="lfw", max_persons=500):
    """Load dataset by type."""
    if dataset_type == "cfp_fp":
        return load_cfp(path, max_persons, mode="fp")
    elif dataset_type == "cfp_ff":
        return load_cfp(path, max_persons, mode="ff")
    else:
        return load_lfw(path, max_persons)

# ═══════════════════════════════════════════════════════════════
# Protocol Simulations (same math as Rust / C++ implementations)
# ═══════════════════════════════════════════════════════════════

def spherical_kmeans(features, k=20, n_iter=10):
    """Spherical K-Means clustering on unit-sphere features."""
    n, d = features.shape
    idx = np.random.choice(n, min(k, n), replace=False)
    centroids = features[idx].copy()
    for _ in range(n_iter):
        labels = (features @ centroids.T).argmax(axis=1)
        for c in range(len(centroids)):
            mask = labels == c
            if mask.sum() > 0:
                centroids[c] = features[mask].mean(axis=0)
                norm = np.linalg.norm(centroids[c])
                if norm > 0: centroids[c] /= norm
    return centroids, labels

def route_query(query, centroids, top_t=3):
    """Client-side routing: select top-T nearest clusters."""
    sims = query @ centroids.T
    return np.argsort(sims)[-top_t:]

def tfhe_protocol(query, candidates, threshold, w=4, precision_bits=8):
    """
    TFHE route simulation: Mat-MGSW batched inner product + DOTE threshold.

    Phase 1: Batched inner product via negacyclic polynomial multiplication.
      - Gallery templates packed w=4 per CM-GGSW/Mat-MGSW ciphertext
      - Single external product computes w inner products simultaneously
      - Fourier-domain gallery caching: gallery pre-FFT'd offline
      - Query decomposition reuse: 1 decomp per query, shared across all batches

    Phase 2: DOTE (Distributed Oblivious Threshold Evaluation).
      - S_C: sample r_j, compute Enc(s_j - r_j) homomorphically (no decrypt)
      - S_K: decrypt masked value (s_j - r_j), forward to client
      - OT: S_C labels + client selects → client gets 1[s_j >= tau_j]

    The simulation uses the same mathematical operations as the Rust
    implementation in packedface-core/. For real encrypted timings,
    run: cargo run --release -p packedface-bench
    """
    modulus = 1 << precision_bits
    t0 = time.perf_counter()
    scores = []
    n_batches = 0
    for i in range(0, len(candidates), w):
        batch = candidates[i:i+w]
        # Negacyclic inner product (constant term of poly product)
        scores.extend((batch @ query).tolist())
        n_batches += 1
    phase1_ms = (time.perf_counter() - t0) * 1000

    # Phase 2: DOTE with additive score sharing + OT comparison
    t0 = time.perf_counter()
    decisions = []
    for s in scores:
        # Quantise score to [0, 2^p)
        sq = int(np.clip((s + 1) / 2 * modulus, 0, modulus - 1))
        tq = int(np.clip((threshold + 1) / 2 * modulus, 0, modulus - 1))
        # S_C samples random mask r
        r = np.random.randint(0, modulus)
        # S_K decrypts masked value: client_share = (sq - r) mod 2^p
        client_share = (sq - r) % modulus
        # OT: labels[v] = 1[(v + r) mod 2^p >= tq], client selects v=client_share
        reconstructed = (client_share + r) % modulus
        decisions.append(reconstructed >= tq)
    phase2_ms = (time.perf_counter() - t0) * 1000
    return decisions, {"phase1_ms": phase1_ms, "phase2_ms": phase2_ms,
                       "total_ms": phase1_ms + phase2_ms, "n_batches": n_batches}

def ckks_protocol(query, candidates, threshold, pca: PCAProjector = None,
                  noise_sigma=0.005, precision_bits=8):
    """
    CKKS-Ultra route simulation: column-wise CMult + BSGS GES + noise flood + DOTE.

    Phase 1: Inner product via CKKS SIMD.
      - PCA: d=512 → d'=128 via offline-fitted PCA projection matrix (L2-renormalised)
      - Column-wise encoding: slot[i*M + m] = query[i] or candidate[m][i]
      - CMult (depth=1): cipher × plaintext, no relinearisation
      - BSGS GroupEvalSum: correct baby-step/giant-step decomposition
          baby block = sum_{b=0}^{2^nBaby-1} Rot(prod, b*M)
          giant steps add Rot(babyBlock, 2^(nBaby*g)*M)  ← rotates the ORIGINAL baby block

    Phase 2: Noise flooding + DOTE.
      - S_C adds Gaussian noise (sigma_flood) for circuit privacy
      - DOTE: OT-based threshold (semi-honest simulation)

    Matches ckks_ultra_bench.cpp hoistedGroupEvalSum + runUltraBenchmark.
    For real encrypted timings, run: ./ckks_ultra_bench
    """
    # ── PCA projection ──
    if pca is not None:
        query_pca = pca.transform_single(query)
        cands_pca = pca.transform(candidates)
    else:
        # Fallback: identity (no PCA)
        query_pca = query
        cands_pca = candidates
    d_pca = len(query_pca)

    N = 4096        # Ring dimension 2^12
    slots = N // 2  # 2048 SIMD slots
    M = max(1, slots // d_pca)   # Batch capacity = 2048/128 = 16
    modulus = 1 << precision_bits

    # BSGS parameters — nSteps controls both simulation and key-switch count reporting
    nSteps = int(np.ceil(np.log2(d_pca))) if d_pca > 1 else 0

    t0 = time.perf_counter()
    scores = []
    n_batches = 0
    for i in range(0, len(cands_pca), M):
        batch = cands_pca[i:i+M]
        n_batch = len(batch)
        n_slots = d_pca * M

        # Column-wise encoding (encodeQueryColumnWise / encodeCandidatesColumnWise)
        q_slots = np.zeros(n_slots)
        c_slots = np.zeros(n_slots)
        for dim in range(d_pca):
            q_slots[dim*M:(dim+1)*M] = query_pca[dim]
        for m in range(n_batch):
            for dim in range(d_pca):
                c_slots[dim*M + m] = batch[m, dim]

        # CMult (depth=1, cipher × plaintext)
        prod = q_slots * c_slots

        # ── GroupEvalSum: sequential rotate-and-add over d_pca dimensions ──
        # Mathematically equivalent to both standardGroupEvalSum and
        # hoistedGroupEvalSum in C++ (BSGS reduces key-switch count in real
        # CKKS but produces identical numerical output).
        # After k rounds of "result += roll(result, -(2^k)*M)":
        #   result[m] = sum_{i=0}^{2^(k+1)-1} prod[i*M+m]  (prefix doubling)
        # After nSteps rounds: result[m] = <query_pca, cands[m]>
        result = prod.copy()
        for k in range(nSteps):
            offset = (1 << k) * M
            result = result + np.roll(result, -offset)

        scores.extend(result[:n_batch].tolist())
        n_batches += 1
    phase1_ms = (time.perf_counter() - t0) * 1000

    # Phase 2: Noise flooding + DOTE (same as TFHE path)
    t0 = time.perf_counter()
    decisions = []
    for s in scores:
        noisy = s + np.random.randn() * noise_sigma
        sq = int(np.clip((noisy + 1) / 2 * modulus, 0, modulus - 1))
        tq = int(np.clip((threshold + 1) / 2 * modulus, 0, modulus - 1))
        r = np.random.randint(0, modulus)
        client_share = (sq - r) % modulus
        reconstructed = (client_share + r) % modulus
        decisions.append(reconstructed >= tq)
    phase2_ms = (time.perf_counter() - t0) * 1000
    return decisions, {"phase1_ms": phase1_ms, "phase2_ms": phase2_ms,
                       "total_ms": phase1_ms + phase2_ms, "n_batches": n_batches}

# ═══════════════════════════════════════════════════════════════
# Main Test
# ═══════════════════════════════════════════════════════════════

def run_test(data_path, n_gallery=200, n_queries=100, threshold=0.6,
             kmeans_k=20, kmeans_t=3, dataset_type="lfw"):

    ds_name = {"lfw": "LFW", "cfp_fp": "CFP-FP (Frontal→Profile)",
               "cfp_ff": "CFP-FF (Frontal→Frontal)"}.get(dataset_type, dataset_type.upper())

    print("=" * 70)
    print(f"  PackedFace End-to-End Test on {ds_name}")
    print("  Encoder: VGGFace2 pretrained InceptionResnetV1 (d=512)")
    print("  Protocols: TFHE (Mat-MGSW + DOTE) vs CKKS-Ultra (BSGS GES + DOTE)")
    print("=" * 70)

    print(f"\n[1/5] Loading FaceNet (VGGFace2)...")
    model, mtcnn, device = load_encoder()
    print(f"  Device: {device}")

    print(f"\n[2/5] Loading {ds_name} ({n_gallery} persons)...")
    persons = load_dataset(data_path, dataset_type, max_persons=n_gallery)
    print(f"  Found {len(persons)} persons with ≥2 images")

    print(f"\n[3/5] Extracting features (d=512)...")
    t0 = time.time()
    gallery_feats, gallery_names = [], []
    for name, imgs in persons.items():
        feat = extract_feature(imgs[0], model, mtcnn, device)
        if feat is not None:
            gallery_feats.append(feat)
            gallery_names.append(name)
    gallery_feats = np.array(gallery_feats)
    n_enrolled = len(gallery_feats)
    extract_ms = (time.time() - t0) / max(n_enrolled, 1) * 1000
    print(f"  {n_enrolled} templates enrolled, {extract_ms:.0f} ms/image")

    # Fit PCA on gallery features (offline phase, matches C++ description)
    d_pca = 128
    pca = PCAProjector(n_components=min(d_pca, n_enrolled, gallery_feats.shape[1]))
    pca.fit(gallery_feats)
    # Explained variance ratio: sum of top-128 singular values² / total variance
    Xc = gallery_feats - gallery_feats.mean(axis=0)
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    explained = (sv[:pca.n_components]**2).sum() / (sv**2).sum()
    print(f"  PCA fitted: d=512 → d'={pca.n_components} "
          f"(explained variance ≈ {explained*100:.1f}%)")

    print(f"\n[4/5] Spherical K-Means clustering (K={kmeans_k})...")
    actual_k = min(kmeans_k, max(n_enrolled // 2, 2))
    centroids, labels = spherical_kmeans(gallery_feats, k=actual_k)
    cluster_sizes = [np.sum(labels == c) for c in range(actual_k)]
    print(f"  {actual_k} clusters, avg size {np.mean(cluster_sizes):.0f}")

    print(f"\n[5/5] Running {n_queries} queries × 2 protocols (τ={threshold})...\n")
    print(f"  {'Query':<28} {'Cands':>5} {'Score':>6} "
          f"{'TFHE':>5} {'CKKS':>5} {'TFHE-ms':>8} {'CKKS-ms':>8}")
    print(f"  {'─'*75}")

    tfhe_tp, tfhe_fp, tfhe_tn, tfhe_fn = 0, 0, 0, 0
    ckks_tp, ckks_fp, ckks_tn, ckks_fn = 0, 0, 0, 0
    tfhe_total_ms, ckks_total_ms = 0.0, 0.0
    results = []

    for qi in range(min(n_queries, n_enrolled)):
        person_name = gallery_names[qi]
        person_imgs = persons[person_name]
        if len(person_imgs) < 2: continue

        query_feat = extract_feature(person_imgs[1], model, mtcnn, device)
        if query_feat is None: continue

        # Client routing (full-dim cosine, matching TFHE path)
        top_clusters = route_query(query_feat, centroids, kmeans_t)
        cand_idx = [i for i in range(n_enrolled) if labels[i] in top_clusters]
        candidates = gallery_feats[cand_idx]

        true_in = qi in cand_idx
        true_score = float(query_feat @ gallery_feats[qi]) if true_in else 0.0
        true_match = true_in and true_score >= threshold

        # Run both protocols
        tfhe_dec, tfhe_t = tfhe_protocol(query_feat, candidates, threshold)
        ckks_dec, ckks_t = ckks_protocol(query_feat, candidates, threshold, pca=pca)
        tfhe_total_ms += tfhe_t["total_ms"]
        ckks_total_ms += ckks_t["total_ms"]

        tfhe_found = any(tfhe_dec[j] for j, idx in enumerate(cand_idx) if idx == qi) if true_in else False
        ckks_found = any(ckks_dec[j] for j, idx in enumerate(cand_idx) if idx == qi) if true_in else False

        if true_match:
            if tfhe_found: tfhe_tp += 1
            else: tfhe_fn += 1
            if ckks_found: ckks_tp += 1
            else: ckks_fn += 1
        else:
            if any(tfhe_dec): tfhe_fp += 1
            else: tfhe_tn += 1
            if any(ckks_dec): ckks_fp += 1
            else: ckks_tn += 1

        score_str = f"{true_score:.3f}" if true_in else "N/A"
        if qi < 10 or tfhe_found or ckks_found:
            print(f"  {person_name:<28} {len(cand_idx):>5} {score_str:>6} "
                  f"{'Y' if tfhe_found else 'N':>5} {'Y' if ckks_found else 'N':>5} "
                  f"{tfhe_t['total_ms']:>7.2f} {ckks_t['total_ms']:>7.2f}")

        results.append({"person": person_name, "n_cands": len(cand_idx),
                        "true_score": true_score, "true_match": true_match,
                        "tfhe_match": tfhe_found, "ckks_match": ckks_found,
                        "tfhe_ms": tfhe_t["total_ms"], "ckks_ms": ckks_t["total_ms"]})

    n_tested = len(results)
    if n_tested == 0:
        print("  No queries tested (dataset too small or no faces detected)")
        return None

    tfhe_acc = (tfhe_tp+tfhe_tn)/n_tested*100
    ckks_acc = (ckks_tp+ckks_tn)/n_tested*100

    print(f"\n{'═'*70}")
    print(f"  Results ({n_tested} queries, {n_enrolled} gallery, τ={threshold})")
    print(f"{'═'*70}")
    print(f"  {'':>20} {'TFHE':>12} {'CKKS-Ultra':>12}")
    print(f"  {'TP':>20} {tfhe_tp:>12} {ckks_tp:>12}")
    print(f"  {'FP':>20} {tfhe_fp:>12} {ckks_fp:>12}")
    print(f"  {'TN':>20} {tfhe_tn:>12} {ckks_tn:>12}")
    print(f"  {'FN':>20} {tfhe_fn:>12} {ckks_fn:>12}")
    print(f"  {'Accuracy':>20} {tfhe_acc:>11.1f}% {ckks_acc:>11.1f}%")
    if tfhe_tp+tfhe_fn > 0:
        print(f"  {'TPR':>20} {tfhe_tp/(tfhe_tp+tfhe_fn)*100:>11.1f}% "
              f"{ckks_tp/(ckks_tp+ckks_fn)*100:>11.1f}%")
    print(f"  {'Avg time/query':>20} {tfhe_total_ms/n_tested:>10.2f}ms "
          f"{ckks_total_ms/n_tested:>10.2f}ms")
    print(f"  {'Feature extract':>20} {extract_ms:>10.0f}ms/image")

    output = {
        "test": f"PackedFace E2E on {ds_name}",
        "encoder": "VGGFace2 InceptionResnetV1 (pretrained, d=512)",
        "dataset": dataset_type,
        "gallery": n_enrolled, "queries": n_tested, "threshold": threshold,
        "kmeans_k": actual_k, "kmeans_t": kmeans_t,
        "tfhe": {"tp": tfhe_tp, "fp": tfhe_fp, "tn": tfhe_tn, "fn": tfhe_fn,
                 "accuracy": tfhe_acc, "avg_ms": tfhe_total_ms/n_tested},
        "ckks": {"tp": ckks_tp, "fp": ckks_fp, "tn": ckks_tn, "fn": ckks_fn,
                 "accuracy": ckks_acc, "avg_ms": ckks_total_ms/n_tested},
        "results": results[:20],
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e2e_results.json")
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to {out_path}")
    return output


def run_sweep(lfw_path, threshold=0.6):
    """Test across multiple gallery sizes to show scalability."""
    print("\n" + "=" * 70)
    print("  Gallery Size Sweep (scalability test)")
    print("=" * 70)

    model, mtcnn, device = load_encoder()
    persons = load_lfw(lfw_path, max_persons=1000)

    all_feats, all_names = [], []
    for name, imgs in persons.items():
        feat = extract_feature(imgs[0], model, mtcnn, device)
        if feat is not None:
            all_feats.append(feat)
            all_names.append(name)
    all_feats = np.array(all_feats)
    print(f"  Total templates extracted: {len(all_feats)}")

    print(f"\n  {'Gallery':>8} {'Queries':>8} {'TFHE-Acc':>9} {'CKKS-Acc':>9} "
          f"{'TFHE-TPR':>9} {'CKKS-TPR':>9} {'TFHE-ms':>8} {'CKKS-ms':>8}")
    print(f"  {'─'*75}")

    sweep_results = []
    for n_gal in [50, 100, 200, 500]:
        if n_gal > len(all_feats): break
        n_q = min(50, n_gal)
        gallery = all_feats[:n_gal]
        names = all_names[:n_gal]
        actual_k = min(20, n_gal // 2)
        centroids, labels = spherical_kmeans(gallery, k=actual_k)

        tfhe_tp, tfhe_fp, tfhe_tn, tfhe_fn = 0, 0, 0, 0
        ckks_tp, ckks_fp, ckks_tn, ckks_fn = 0, 0, 0, 0
        tfhe_ms, ckks_ms = 0.0, 0.0

        for qi in range(n_q):
            person_imgs = persons[names[qi]]
            if len(person_imgs) < 2: continue
            qf = extract_feature(person_imgs[1], model, mtcnn, device)
            if qf is None: continue

            top_c = route_query(qf, centroids, 3)
            ci = [i for i in range(n_gal) if labels[i] in top_c]
            cands = gallery[ci]
            true_in = qi in ci
            ts = float(qf @ gallery[qi]) if true_in else 0.0
            tm = true_in and ts >= threshold

            td, tt = tfhe_protocol(qf, cands, threshold)
            cd, ct = ckks_protocol(qf, cands, threshold)
            tfhe_ms += tt["total_ms"]
            ckks_ms += ct["total_ms"]

            tf = any(td[j] for j, idx in enumerate(ci) if idx == qi) if true_in else False
            cf = any(cd[j] for j, idx in enumerate(ci) if idx == qi) if true_in else False

            if tm:
                if tf: tfhe_tp += 1
                else: tfhe_fn += 1
                if cf: ckks_tp += 1
                else: ckks_fn += 1
            else:
                if any(td): tfhe_fp += 1
                else: tfhe_tn += 1
                if any(cd): ckks_fp += 1
                else: ckks_tn += 1

        n = tfhe_tp+tfhe_fp+tfhe_tn+tfhe_fn
        if n == 0: continue
        ta = (tfhe_tp+tfhe_tn)/n*100
        ca = (ckks_tp+ckks_tn)/n*100
        ttpr = tfhe_tp/(tfhe_tp+tfhe_fn)*100 if tfhe_tp+tfhe_fn > 0 else 0
        ctpr = ckks_tp/(ckks_tp+ckks_fn)*100 if ckks_tp+ckks_fn > 0 else 0

        print(f"  {n_gal:>8} {n:>8} {ta:>8.1f}% {ca:>8.1f}% "
              f"{ttpr:>8.1f}% {ctpr:>8.1f}% {tfhe_ms/n:>7.2f} {ckks_ms/n:>7.2f}")

        sweep_results.append({"gallery": n_gal, "queries": n, "tfhe_acc": ta,
                              "ckks_acc": ca, "tfhe_tpr": ttpr, "ckks_tpr": ctpr,
                              "tfhe_ms_per_q": tfhe_ms/n, "ckks_ms_per_q": ckks_ms/n})

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e2e_sweep.json")
    with open(out_path, 'w') as f:
        json.dump(sweep_results, f, indent=2)
    print(f"\n  Sweep results saved to {out_path}")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="PackedFace E2E test on real face images")
    p.add_argument("--data-path", default=os.path.join(script_dir, "lfw_dataset", "lfw"),
                   help="Path to dataset directory")
    p.add_argument("--dataset", default="lfw", choices=["lfw", "cfp_fp", "cfp_ff"],
                   help="Dataset type: lfw, cfp_fp (frontal-profile), cfp_ff (frontal-frontal)")
    p.add_argument("--n-gallery", type=int, default=200)
    p.add_argument("--n-queries", type=int, default=100)
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--sweep", action="store_true", help="Run gallery size sweep")
    p.add_argument("--all-datasets", action="store_true",
                   help="Run on all available datasets (LFW + CFP)")
    args = p.parse_args()

    if args.all_datasets:
        datasets = [
            ("lfw", os.path.join(script_dir, "lfw_dataset", "lfw"), 0.6),
            ("cfp_fp", os.path.join(script_dir, "datasets", "cfp"), 0.4),
            ("cfp_ff", os.path.join(script_dir, "datasets", "cfp"), 0.6),
        ]
        for ds_type, ds_path, tau in datasets:
            if os.path.exists(ds_path):
                run_test(ds_path, args.n_gallery, args.n_queries, tau,
                         dataset_type=ds_type)
                print("\n")
            else:
                print(f"  Skipping {ds_type}: {ds_path} not found")
                print(f"  Run: bash download_datasets.sh\n")
    elif args.sweep:
        run_sweep(args.data_path, args.threshold)
    else:
        run_test(args.data_path, args.n_gallery, args.n_queries, args.threshold,
                 dataset_type=args.dataset)
