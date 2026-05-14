"""
End-to-end test: Image → Feature Vector → Similarity Comparison
================================================================
Demonstrates the complete face feature extraction pipeline
without requiring homomorphic encryption libraries.

Usage:
    python test_encoder_pipeline.py [--lfw-path /path/to/lfw] [--sigma 0.1]
"""

import sys
import os
import argparse
import time
import numpy as np

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'face_model_training'))

try:
    import torch
    from facenet_pytorch import MTCNN, InceptionResnetV1
    from PIL import Image
except ImportError:
    print("Missing dependencies. Install with:")
    print("  pip install torch torchvision facenet-pytorch Pillow numpy")
    sys.exit(1)


def apply_gaussian_mask(image_tensor, sigma=0.1):
    """Apply Gaussian noise masking to image tensor in [0,1] range."""
    if sigma <= 0:
        return image_tensor
    noise = torch.randn_like(image_tensor) * sigma
    masked = image_tensor + noise
    return torch.clamp(masked, 0.0, 1.0)


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    parser = argparse.ArgumentParser(description='End-to-end encoder pipeline test')
    parser.add_argument('--lfw-path', type=str, default=None,
                        help='Path to LFW dataset directory')
    parser.add_argument('--sigma', type=float, default=0.1,
                        help='Gaussian masking sigma (default: 0.1)')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Similarity threshold for face matching (default: 0.7)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Masking sigma: {args.sigma}")
    print(f"Threshold: {args.threshold}")
    print()

    # --- Step 1: Load model ---
    print("Step 1: Loading InceptionResnetV1 (VGGFace2)...")
    t0 = time.time()
    model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    mtcnn = MTCNN(image_size=160, margin=0, device=device)
    print(f"  Model loaded in {time.time()-t0:.2f}s")
    print()

    # --- Step 2: Generate or load test images ---
    print("Step 2: Preparing test images...")

    if args.lfw_path and os.path.exists(args.lfw_path):
        # Use real LFW images
        persons = sorted(os.listdir(args.lfw_path))
        persons_with_multiple = [p for p in persons
                                  if len(os.listdir(os.path.join(args.lfw_path, p))) >= 2]

        if len(persons_with_multiple) < 2:
            print("  Not enough persons with multiple images. Using synthetic test.")
            use_real = False
        else:
            use_real = True
            # Pick 2 persons with multiple images
            p1, p2 = persons_with_multiple[0], persons_with_multiple[1]
            p1_imgs = sorted(os.listdir(os.path.join(args.lfw_path, p1)))
            p2_imgs = sorted(os.listdir(os.path.join(args.lfw_path, p2)))

            images = {
                f"{p1}_img1": os.path.join(args.lfw_path, p1, p1_imgs[0]),
                f"{p1}_img2": os.path.join(args.lfw_path, p1, p1_imgs[1]),
                f"{p2}_img1": os.path.join(args.lfw_path, p2, p2_imgs[0]),
            }
            print(f"  Using real LFW images:")
            for name, path in images.items():
                print(f"    {name}: {path}")
    else:
        use_real = False

    if not use_real:
        # Generate synthetic 160x160 test images
        print("  Using synthetic test images (no LFW path provided)")
        print("  Tip: pass --lfw-path /path/to/lfw for real face images")

    print()

    # --- Step 3: Extract features ---
    print("Step 3: Extracting features...")

    def extract_feature(image_input, label="image"):
        """Extract 512-dim feature from image (PIL Image or tensor)."""
        t0 = time.time()

        if isinstance(image_input, str):
            # Load from file path
            img = Image.open(image_input).convert('RGB')
            face_tensor = mtcnn(img)
            if face_tensor is None:
                print(f"  WARNING: No face detected in {label}, using center crop")
                from torchvision import transforms
                transform = transforms.Compose([
                    transforms.Resize(160),
                    transforms.CenterCrop(160),
                    transforms.ToTensor(),
                ])
                face_tensor = transform(img)
        else:
            face_tensor = image_input

        # Normalize to [0, 1] if needed
        if face_tensor.min() < 0:
            face_tensor = (face_tensor + 1) / 2

        # Apply Gaussian masking
        masked_tensor = apply_gaussian_mask(face_tensor, args.sigma)

        # Prepare for model (expects [-1, 1] range)
        model_input = (masked_tensor * 2 - 1).unsqueeze(0).to(device)

        # Extract embedding
        with torch.no_grad():
            embedding = model(model_input).cpu().numpy().flatten()

        # L2 normalize
        embedding = embedding / np.linalg.norm(embedding)

        elapsed = (time.time() - t0) * 1000
        print(f"  {label}: {elapsed:.1f}ms, norm={np.linalg.norm(embedding):.4f}")
        return embedding

    if use_real:
        features = {}
        for name, path in images.items():
            features[name] = extract_feature(path, name)
    else:
        # Synthetic test: create random face-like tensors
        torch.manual_seed(42)
        features = {}
        for name in ["person_A_img1", "person_A_img2", "person_B_img1"]:
            synthetic = torch.rand(3, 160, 160)
            features[name] = extract_feature(synthetic, name)

    print()

    # --- Step 4: Compare similarities ---
    print("Step 4: Pairwise similarity comparison")
    print(f"  Threshold tau = {args.threshold}")
    print()

    names = list(features.keys())
    print(f"  {'Pair':<40} {'Cosine Sim':>10} {'Match':>8}")
    print(f"  {'-'*40} {'-'*10} {'-'*8}")

    for i in range(len(names)):
        for j in range(i+1, len(names)):
            sim = cosine_similarity(features[names[i]], features[names[j]])
            match = "YES" if sim >= args.threshold else "no"
            pair_label = f"{names[i]} vs {names[j]}"
            print(f"  {pair_label:<40} {sim:>10.4f} {match:>8}")

    print()

    # --- Step 5: Demonstrate quantization for HE ---
    print("Step 5: Feature quantization for HE (scale=500)")
    scale = 500
    sample = features[names[0]]
    quantized = np.round(sample * scale).astype(np.int32)
    dequantized = quantized / scale
    quant_error = np.max(np.abs(sample - dequantized))
    print(f"  Max quantization error: {quant_error:.6f}")
    print(f"  Feature range: [{quantized.min()}, {quantized.max()}]")
    print(f"  Quantized to int32, ready for GLWE encryption")
    print()

    # --- Summary ---
    print("=" * 60)
    print("Pipeline Summary:")
    print(f"  Image input:      160x160 RGB")
    print(f"  Masking:          Gaussian sigma={args.sigma}")
    print(f"  Feature dim:      512")
    print(f"  Normalization:    L2 unit norm")
    print(f"  Quantization:     scale={scale}, int32")
    print(f"  Ready for:        TFHE (GGSW/GLWE) or CKKS encryption")
    print("=" * 60)


if __name__ == "__main__":
    main()
