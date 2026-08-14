# DDPM on CIFAR-10 — From Scratch

## Architecture
- The original DDPM paper uses a U-Net. Due to hardware constraints, I used a smaller, simpler CNN (no down/upsampling, constant resolution, residual blocks with timestep conditioning) instead.
- I also lowered the total number of diffusion steps (**500** instead of the paper's 1000).
- The task is **unconditional generation**: producing new images that look like they came from the same distribution as the training set (CIFAR-10), with no labels or conditioning involved.

This README also documents my understanding of the training and sampling process.
Input: noisy image x_t [B, 3, 32, 32] + timestep t [B]
### Overall structure
```text
Timestep path:
  t → SinusoidalPositionEmbeddings → non trainable layer (module) → time_emb [B, 256]

Image path:
  x_t → in_conv (3 → 64 channels) 
      → ResBlock 1 (time-conditioned)
      → ResBlock 2 (time-conditioned)
      → ResBlock 3 (time-conditioned)
      → ResBlock 4 (time-conditioned)
      → ResBlock 5 (time-conditioned)
      → out_conv (64 → 3 channels)
      → predicted noise ε_θ [B, 3, 32, 32]
```
## Intuition

We can add noise to an image incrementally, step by step, until it becomes pure noise. If we train a neural network to reverse this process i.e. denoise a noisy image back toward its original form ,  then at inference time we can start from pure noise and let the network gradually remove noise, step by step, until we arrive at an image that plausibly resembles the training distribution.

## Training

1. Take a real image `x_0` from the dataset.
2. Sample a random timestep `t` and generate random Gaussian noise `ε`.
3. Compute the noised image `x_t` at that timestep using the closed-form forward formula (a weighted mix of `x_0` and `ε`).
4. Feed `x_t` and `t` into the network, and ask it to predict the noise `ε` that was added.
5. Compute the loss as the difference (MSE) between the predicted noise and the actual noise `ε`.
6. Backpropagate and update the model's weights.

## Inference (Sampling)

1. Start from pure noise: `x_T ~ N(0, I)`, same shape as a training image.
2. For each timestep, from `T` down to `0`:
   - Forward pass the current noisy image (and current timestep) through the network to predict the noise.
   - Use that prediction to remove a small amount of noise, producing a slightly less noisy image.
3. After stepping all the way down to `t=0`, the result is a sampled image from (approximately) the original training distribution.

---

# Setup

## 1. Create and activate a virtual environment

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

You'll know it worked because your terminal prompt will show `(venv)` at the start.

## 2. Install requirements

```bash
pip install -r requirements.txt
```

Then verify the GPU is detected:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
This should print `True` and your GPU's name. If it prints `False`, stop here and fix this
before continuing — training will silently run on CPU otherwise (extremely slow).

## 3. Download CIFAR-10 and check the data loader

```bash
python data.py
```
First run downloads CIFAR-10 (~170MB) into `./data`. Expect train/val batch counts and a
value range close to `[-1, 1]`.

## 4. Visualize the forward noising process

```bash
python visualize_forward_process.py
```
Check `forward_process_visualization.png` — the image should go from crisp (`t=0`) to
essentially pure static by the later timesteps.

## 5. Start training

```bash
python train.py
```
Checkpoints and sample tensors are saved into `./checkpoints` every 5 epochs (configurable
at the top of `train.py`).

