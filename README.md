# Distilling Depth

Noah Meurer and Christian Deubel · Computational Intelligence Lab, ETH Zürich · Spring 2026

## Abstract

Compact monocular depth models are attractive for edge deployment but often underperform larger foundation models. Inspired by the synthetic supervision and teacher-student pseudo-labeling used to train recent depth foundation models, we study whether the same paradigm can adapt a compact student to a target domain. Using DA3MONO-LARGE as the student, we find that direct fine-tuning on provided depth labels degrades zero-shot performance, while pseudo-label adaptation from larger Depth Anything 3 teachers gives a more stable supervision signal and improves benchmark performance. We further improve checkpoint selection by choosing validation images visually closest to the test distribution.

The teacher generates dense depth maps for training. At inference, only the student runs. On the course benchmark, the student reached **0.480 test error** with teacher supervision, compared with **0.531** after fine-tuning on the provided depth labels and **0.498** before fine-tuning. The metric is scale-invariant logarithmic error, where lower is better.

## Depth comparisons

![Aerial photo of a high-rise, the provided depth map with gaps and speckle, and the teacher’s smoother depth map](docs/figures/training-depth-targets.png)

Figure 1 shows the training image (left), its provided depth map (center), and the teacher-generated training target (right).

![Street-level photo of a row of buildings, followed by student depth predictions with speckled and smoother sky regions](docs/figures/student-depth-predictions.png)

Figure 2 shows the input image (left) and the student’s depth predictions after fine-tuning on the provided labels (center) or the teacher’s labels (right).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and CUDA 13.0 on the course cluster.

```bash
git clone https://github.com/noahmeurer/monocular-depth-estimation.git ~/monocular-depth-estimation
cd ~/monocular-depth-estimation
cp .env.example .env
```

Set your Hugging Face token and replace the scratch-path placeholders in `.env`. Then run these commands on the target node.

```bash
source .env
module add cuda/13.0
export UV_CACHE_DIR="/work/scratch/$(id -un)/uv-cache"
```

### x86-64 nodes

```bash
UV_PROJECT_ENVIRONMENT=.venv uv sync
source .venv/bin/activate
```

### GB10 nodes (ARM64)

```bash
UV_PROJECT_ENVIRONMENT=.venv-gb10 uv sync
source .venv-gb10/bin/activate
```

See the [cluster guide](docs/CLUSTER.md) for node access and job setup.
