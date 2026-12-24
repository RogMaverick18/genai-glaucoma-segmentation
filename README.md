# Generative AI for Glaucoma Segmentation

Synthetic retinal fundus dataset generation and optic disc/cup segmentation benchmarks using **Stable Diffusion**, **Pix2Pix**, **TS-GAN**, and **Cooperative Diffusion** models.

---

## Repository Structure

```text
genai-glaucoma-segmentation/
├── dataset/                    # Generative dataset creation notebooks, synthetic cohorts & metadata
│   ├── glaucoma_ready_dataset/ # Preprocessed REFUGE ROI 256×256 dataset (2,401 files)
│   ├── tsgan_synthetic_dataset/# TS-GAN generated synthetic retinal cohort (1,201 files)
│   ├── pix2pix-updated (gan training).ipynb
│   ├── stable diffusion.ipynb
│   ├── stable_diffusion_100.ipynb
│   ├── ts-gan.ipynb
│   ├── ts-gan (1).ipynb
│   ├── phase2-tsgan-refuge (1).ipynb
│   ├── visualize.ipynb
│   ├── visualize_stable_diffusion_presentation.ipynb
│   ├── tsgan_benchmark_summary.json
│   ├── tsgan_preview_montage.png
│   └── tsgan_training_curves.png
│
└── segmentation codes/         # Optic disc/cup segmentation, evaluation & benchmark notebooks
    ├── Refuge - baseline.ipynb
    ├── glaucoma-segmentation.ipynb
    ├── glaucoma-segmentation (monte carlo).ipynb
    ├── glaucoma-segmentation (monte carlo fixed).ipynb
    ├── glaucoma-segmentation (multi-label, focal loss).ipynb
    ├── glaucoma-segmentation (tta).ipynb
    ├── Mobilenetv2 (100 images benchmark).ipynb
    ├── Mobilenetv2 (100 vs 600).ipynb
    ├── Mobilenetv2+ODFormer.ipynb
    ├── new_segmentation_models.ipynb
    ├── all_segmentation_models_tsgan.ipynb
    ├── cooperative diffusion.ipynb
    ├── cooperative diffusion (1).ipynb
    ├── pix2pix-updated (segmentation).ipynb
    ├── stable diffusion + mobilenetv2.ipynb
    ├── stable_diff_mobilenet.ipynb
    ├── stable diffusion + rmsdscnet.ipynb
    ├── stable diffusion + unet.ipynb
    ├── tsgan + shuffle_attention_unet.ipynb
    ├── drishti-gs + evaluation.ipynb
    ├── kaggle_glaucoma_pipeline_single.py
    ├── kaggle_glaucoma_pipeline_standard_mobilenetv2.py
    ├── kaggle_step2_train_models.py
    └── *_comparison*.csv
```

> **Note:** Duplicate `.py` exports that share the same task as an `.ipynb` notebook were omitted in favor of the `.ipynb` versions. Large binary archives exceeding GitHub's 100 MB single-file limit (`glaucoma_ready_dataset*.zip` and `best_tsgan_generator.pth`) are excluded from git history and can be uploaded via **GitHub Releases** if needed.

---

## Highlights

- **Generative Pipelines (`dataset/`):** Stable Diffusion (including 100-seed cohort generation), Pix2Pix conditional GAN training, and Two-Stage GAN (TS-GAN) synthesis with visual quality inspection montages.
- **Segmentation Models (`segmentation codes/`):** U-Net, MobileNetV2-UNet, MobileNetV2+ODFormer, RMSDSCNet, Shuffle-Attention U-Net, Cooperative Diffusion segmenter, Monte Carlo Dropout uncertainty quantification, Test-Time Augmentation (TTA), and focal/multi-label losses.
- **Cross-Dataset Evaluation:** REFUGE baseline and benchmark evaluations alongside Drishti-GS external generalization testing.
