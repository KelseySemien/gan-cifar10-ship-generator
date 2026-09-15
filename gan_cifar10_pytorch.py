# ============================================================
# CSC580 Final Portfolio - Option #1: GAN (PyTorch - Local CPU)
# Dataset: CIFAR-10 (class 8 = "ship")
# Tuned for fast local execution: 500 epochs
# ============================================================

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import keras
from tqdm import tqdm

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs("gan_output", exist_ok=True)

# ------------------------------------------------------------
# Load CIFAR-10 ship images
# ------------------------------------------------------------
print("\nLoading CIFAR-10 dataset...")
(X, y), (_, _) = keras.datasets.cifar10.load_data()
X = X[y.flatten() == 8]
print(f"Number of ship images: {X.shape[0]}")

X = (X.astype(np.float32) / 127.5) - 1.0
X = np.transpose(X, (0, 3, 1, 2))   # (N, C, H, W)
X_tensor = torch.from_numpy(X)

batch_size = 32
latent_dim = 100
dataset = TensorDataset(X_tensor)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# ------------------------------------------------------------
# Generator
# ------------------------------------------------------------
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (128, 8, 8)),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128, momentum=0.22),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64, momentum=0.22),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh(),
        )
    def forward(self, z):
        return self.model(z)

# ------------------------------------------------------------
# Discriminator (shape fix applied)
# ------------------------------------------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.25),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.BatchNorm2d(64, momentum=0.18),
            nn.LeakyReLU(0.25, inplace=True),
            nn.Dropout(0.25),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128, momentum=0.18),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.25),

            nn.Conv2d(128, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256, momentum=0.2),
            nn.LeakyReLU(0.25, inplace=True),
            nn.Dropout(0.25),

            nn.Flatten(),
            nn.Linear(256 * 5 * 5, 1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return self.model(x)

# ------------------------------------------------------------
# Setup
# ------------------------------------------------------------
G = Generator(latent_dim).to(device)
D = Discriminator().to(device)

opt_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=0.0001, betas=(0.5, 0.999))

criterion = nn.BCELoss()

def save_image_grid(generator, epoch, filename, fixed_noise):
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise).cpu().numpy()
    fake = 0.5 * fake + 0.5
    fake = np.transpose(fake, (0, 2, 3, 1))
    fig, axs = plt.subplots(4, 4, figsize=(6, 6))
    count = 0
    for i in range(4):
        for j in range(4):
            axs[i, j].imshow(np.clip(fake[count], 0, 1))
            axs[i, j].axis('off')
            count += 1
    plt.suptitle(f"Epoch {epoch}")
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    plt.close()
    generator.train()

fixed_noise = torch.randn(16, latent_dim).to(device)

print("\nCapturing Epoch 0 (untrained generator)...")
save_image_grid(G, 0, "gan_output/epoch_0.png", fixed_noise)
print("  → Saved gan_output/epoch_0.png")

# ------------------------------------------------------------
# Training (500 epochs — fast local run)
# ------------------------------------------------------------
num_epochs = 500
display_interval = 50
losses = []

print("\nStarting training (500 epochs)...\n")
start_time = time.time()

for epoch in range(num_epochs):
    # Progress bar for the inner batch loop
    pbar = tqdm(loader, desc=f"Epoch {epoch+1:3d}/{num_epochs}",
                leave=False, ncols=90)

    for real_imgs, in pbar:
        real_imgs = real_imgs.to(device)
        cur_batch = real_imgs.size(0)

        valid = torch.ones(cur_batch, 1, device=device) * 0.9
        fake  = torch.zeros(cur_batch, 1, device=device)

        # ---- Train D ----
        D.zero_grad()
        z = torch.randn(cur_batch, latent_dim, device=device)
        gen_imgs = G(z).detach()

        noise_std = 0.05
        real_noisy = real_imgs + noise_std * torch.randn_like(real_imgs)
        fake_noisy = gen_imgs + noise_std * torch.randn_like(gen_imgs)

        d_loss_real = criterion(D(real_noisy), valid)
        d_loss_fake = criterion(D(fake_noisy), fake)
        d_loss = 0.5 * (d_loss_real + d_loss_fake)
        d_loss.backward()
        opt_D.step()

        d_acc = 0.5 * (
            (D(real_noisy) > 0.5).float().mean().item() +
            (D(fake_noisy) < 0.5).float().mean().item()
        )

        # ---- Train G ----
        G.zero_grad()
        z = torch.randn(cur_batch, latent_dim, device=device)
        gen_imgs = G(z)
        g_loss = criterion(D(gen_imgs), valid)
        g_loss.backward()
        opt_G.step()

        pbar.set_postfix(D=f"{d_loss.item():.3f}",
                         G=f"{g_loss.item():.3f}",
                         Acc=f"{d_acc*100:.0f}%")

    losses.append((d_loss.item(), d_acc, g_loss.item()))

    if epoch % display_interval == 0:
        elapsed = (time.time() - start_time) / 60
        print(f"Epoch {epoch:4d} | D loss: {d_loss.item():.4f} | "
              f"D acc: {d_acc*100:6.2f}% | G loss: {g_loss.item():.4f} | "
              f"Elapsed: {elapsed:.1f} min")
        save_image_grid(G, epoch, f"gan_output/epoch_{epoch}.png", fixed_noise)
        print(f"  → Saved gan_output/epoch_{epoch}.png")

# ------------------------------------------------------------
# Final snapshot + outputs
# ------------------------------------------------------------
total_min = (time.time() - start_time) / 60
print(f"\nTraining complete in {total_min:.1f} minutes.")
print(f"Capturing final epoch image (Epoch {num_epochs-1})...")
save_image_grid(G, num_epochs - 1, "gan_output/epoch_final.png", fixed_noise)
print("  → Saved gan_output/epoch_final.png")

# Loss curve
losses_arr = np.array(losses)
plt.figure(figsize=(10, 5))
plt.plot(losses_arr[:, 0], label="Discriminator loss", alpha=0.7)
plt.plot(losses_arr[:, 2], label="Generator loss", alpha=0.7)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Losses (PyTorch, 500 epochs)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("gan_output/loss_curve.png", dpi=100)
plt.close()
print("  → Saved gan_output/loss_curve.png")

# Training log
with open("gan_output/training_log.txt", "w") as f:
    f.write("Epoch,D_Loss,D_Accuracy,G_Loss\n")
    for i, (d, da, g) in enumerate(losses):
        if i % display_interval == 0:
            f.write(f"{i},{d:.4f},{da:.4f},{g:.4f}\n")
print("  → Saved gan_output/training_log.txt")

print(f"\n✅ Done. Total runtime: {total_min:.1f} minutes.")
print("Check the gan_output/ folder for all images.")