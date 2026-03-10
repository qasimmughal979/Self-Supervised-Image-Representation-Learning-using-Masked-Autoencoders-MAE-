# Self-Supervised Image Representation Learning using Masked Autoencoders (MAE)

A PyTorch implementation of **Masked Autoencoders (MAE)** for self-supervised visual representation learning, trained on TinyImageNet.

## Architecture

| Component | Configuration |
|---|---|
| **Encoder** | ViT-Base: dim=768, depth=12, heads=12, ~86M params |
| **Decoder** | ViT-Small: dim=384, depth=12, heads=6, ~22M params |
| **Mask Ratio** | 75% (147 of 196 patches masked) |
| **Image Size** | 224×224, Patch Size 16×16 |

## How It Works

1. Input image is split into 16×16 patches (196 total for 224×224)
2. 75% of patches are randomly masked out
3. Only the visible 25% patches are fed to the ViT-Base encoder
4. The lightweight ViT-Small decoder receives encoder output + learnable mask tokens
5. Decoder reconstructs all patches — loss is computed only on masked patches (MSE)

## Results

| Metric | Score |
|---|---|
| **PSNR** | ~20.5 dB |
| **SSIM** | ~0.55 |

## Training Details

- **Dataset:** TinyImageNet (100k images, 200 classes)
- **Optimizer:** AdamW (lr=1e-4, weight_decay=0.05, betas=(0.9, 0.95))
- **Scheduler:** Linear warmup (10 epochs) + Cosine decay
- **Mixed Precision:** torch.cuda.amp
- **Gradient Clipping:** max_norm=1.0
- **Batch Size:** 64
- **Epochs:** 60
- **GPUs:** 2× T4 (via DataParallel)

## Demo App

A Streamlit app is included to interactively demo the trained model:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload any image to see the masked input, MAE reconstruction, and quality metrics (PSNR/SSIM).

## Files

| File | Description |
|---|---|
| `genai-a2.ipynb` | Complete training notebook |
| `app.py` | Streamlit demo application |
| `mae_checkpoint.pth` | Trained model weights |
| `evaluation_results.json` | Quantitative results |
| `model_report.txt` | Full training report |
| `reconstruction_samples.png` | Sample reconstructions (val) |
| `reconstruction_train_samples.png` | Sample reconstructions (train) |

## Built With

- PyTorch (base layers only — no external ViT libraries)
- Streamlit (demo app)

## Author

Qasim Mughal
