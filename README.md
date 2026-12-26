# GAN for CIFAR-10 Ship Image Generation

A Deep Convolutional Generative Adversarial Network (DCGAN) implemented in PyTorch that learns to generate 32×32 ship images from random noise.

## Overview

This project trains a GAN on the ship class (class 8) of the CIFAR-10 dataset. The generator learns to synthesize realistic ship images from 100-dimensional latent noise vectors, while the discriminator learns to distinguish real ship photos from generated ones.

## Results

| Epoch 0 (Untrained) | Epoch 499 (final of 500) |
|---|---|
| ![Epoch 0](gan_output/epoch_0.png) | ![Epoch 499 (final)](gan_output/epoch_final.png) |

By epoch 100, the generator produces recognizable ship silhouettes with distinct hulls, masts, and marine backgrounds. The final epoch (saved as `epoch_final.png`) shows refined outputs with diverse color palettes.

![Training Loss Curve](gan_output/loss_curve.png)

## Architecture

**Generator:**
- Input: 100-dimensional latent vector
- Dense → Reshape → 2× Upsample + Conv blocks
- Output: 32×32×3 image (tanh activation)

**Discriminator:**
- 4 convolutional layers (stride 2) with LeakyReLU
- Dropout for regularization
- Output: single sigmoid probability

## Training Details

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10, class 8 (ship), 5000 images |
| Epochs | 500 |
| Batch size | 32 |
| Optimizer | Adam (D: lr=0.0001, G: lr=0.0002) |
| Loss | Binary cross-entropy |
| Stabilization | One-sided label smoothing (0.9), instance noise (σ=0.05) |

## Performance Summary

See [`performance_summary.txt`](performance_summary.txt) for a detailed analysis of training dynamics, including a discussion of the discriminator-dominance failure mode observed in late-stage training.

## Setup

```bash
pip install torch torchvision numpy matplotlib keras tqdm
python gan_cifar10_pytorch.py

Outputs (images + training log) are saved to gan_output/.