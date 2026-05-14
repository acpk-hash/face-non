# Face Feature Extraction

VGGFace2 pretrained FaceNet encoder (InceptionResnetV1, d=512).
No fine-tuning — the pretrained model achieves 100% accuracy in end-to-end 1:N identification on LFW and CFP.

## Usage

```python
from facenet_pytorch import InceptionResnetV1, MTCNN
import torch

model = InceptionResnetV1(pretrained='vggface2').eval()
mtcnn = MTCNN(image_size=160, margin=0)

from PIL import Image
face = mtcnn(Image.open("face.jpg").convert('RGB'))
embedding = model(face.unsqueeze(0))  # 512-dim
embedding = embedding / embedding.norm()  # L2 normalize
```

## Encoder Performance (LFW 6,000 pairs)

| Metric | Value |
|--------|:-----:|
| AUC | 0.9932 |
| Accuracy | 96.85% |
| TAR@FAR=0.1% | 85.07% |
| Inference time | 18.5 ms/image (GPU) |

## Files

| File | Description |
|------|-------------|
| `facenet_encoder.py` | FaceNet wrapper with MTCNN |
| `image_masker.py` | Gaussian / block / blur masking |
| `config.py` | Parameters |
| `results/` | LFW evaluation results (JSON) |

## Install

```bash
pip install torch torchvision facenet-pytorch Pillow
```
