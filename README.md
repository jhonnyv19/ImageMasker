# masking-transformer

## Overview

A patch selection network assigns a score to each image patch, a fixed number $k$ of patches is retained, and a frozen, pretrained Masked Autoencoder (MAE) reconstructs the unretained patches. On CIFAR-10, reconstruction error is ordered by the spatial dispersion of the retained patches across every selection rule tested. Retaining the highest-scoring patch in each 4×4-patch block reduces reconstruction error by **17.3%** relative to uniform random selection at $k = 16$ of 256 patches. Retaining the 16 highest-scoring patches globally produces spatially clustered masks and increases error by **24.8%**.

![random, global top-k and per-block selection at k = 16](assets/hero_selection_comparison.png)

## Motivation

An MAE decoder is trained to reconstruct images from randomly masked inputs, so after pretraining it encodes a prior over image structure. This project asks whether that prior can be used to decide which patches to transmit. A learned selection rule replaces random masking, and the decoder reconstructs the full image from the transmitted subset.

The goal is to learn a masking policy over image patches that minimizes the reconstruction error of a frozen, pretrained MAE at a fixed number of retained patches.

## Method

### Pipeline

The image is split into $L$ non-overlapping patches. A 2-layer ViT selection network (about 1M parameters) outputs one score per patch, and $k$ patches are retained according to a selection rule. The keep ratio is $r = k/L$. The frozen MAE encoder processes the image, the embeddings of the unretained patches are replaced with the decoder's mask token, and the frozen MAE decoder reconstructs them. Only the selection network is trained, with reconstruction error as the loss.

```
Image → Selection network → Patch scores → Retain k patches
```

```
Image → MAE Encoder → Replace unretained patches with mask token → MAE Decoder → Reconstructed Image
```

### Selection rules

- **Global top-k** retains the $k$ highest-scoring patches in the image.
- **Per-block** partitions the 16×16 patch grid into $B = 16$ non-overlapping blocks of 4×4 patches. Let $p$ be the number of patches retained per block. The rule retains the $p$ highest-scoring patches in each block, so $k = Bp$.

### Objective

Let $\ell = m_{\theta}(x) \in \mathbb{R}^{L}$ be the patch scores. Exactly $k = \lceil rL \rceil$ patches are retained.

$$\ell = m_{\theta}(x) \in \mathbb{R}^{L}, \qquad M_j = \begin{cases} 1 & j \in \Omega \\\\ 0 & \text{otherwise} \end{cases}$$

where $\Omega$ is either the indices of the $k$ largest entries of $\ell$ or the indices of the $p$ largest entries within each block. Selecting the largest entries is not differentiable, so I use a straight-through estimator. The forward pass uses the binary mask $M$, and the backward pass uses the gradient of a continuous surrogate $s$.

$$\tilde{M} = M + \left(s - \text{sg}\left[s\right]\right)$$

with $\text{sg}$ the stop-gradient. The surrogate is the sigmoid of the standardized scores, where $\mu_\ell$ and $\sigma_\ell$ are the mean and standard deviation of $\ell$ over the patches of one image.

$$s = \sigma\\!\left(\frac{\ell - \mu_\ell}{\sigma_\ell}\right)$$

Standardization makes $s$ invariant to a positive rescaling of $\ell$. A plain sigmoid $\sigma(\ell)$ is not, and its gradient vanishes as the logits grow in magnitude.

The loss is the MSE between $x$ and a composite image that takes original pixels at retained patches and decoder output elsewhere. Since $M$ is binary, $(1-M)^2 = (1-M)$, and the loss reduces to reconstruction error on the unretained patches.

$$\mathcal{L} = \left\lVert M \odot x + (1-M) \odot \hat{x} - x \right\rVert^2 = \left\lVert (1-M) \odot (\hat{x} - x) \right\rVert^2$$

### Dispersion

Dispersion is the average distance from each retained patch to its nearest retained neighbor, relative to the same average under uniform random selection. Values above 1.0 mean retained patches are farther apart than under random selection, and values below 1.0 mean they are closer together.

## Results

CIFAR-10, 32×32 images, 2×2 patches ($L = 256$), frozen MAE. Error is the composite MSE on the validation set. The baseline is uniform random selection at the same $k$.

### Main result

$k = 16$ ($r = 6.25\%$), mean over three seeds.

| selection | error | vs. random | dispersion |
|---|---|---|---|
| **per-block ($p = 1$)** | 0.0178 | **−17.3%** | 1.12 |
| random | 0.0215 | | 1.00 |
| global top-k | 0.0268 | +24.8% | 0.57 |

### Error as a function of dispersion

Across four selection rules at $k = 16$, error decreases monotonically with dispersion. Rules with dispersion below 1.0 have higher error than random selection, and the rule with dispersion above 1.0 has lower error.

![error reduction vs. dispersion](assets/dispersion_vs_performance.png)

### Spatial layout vs. image content

A per-block mask differs from a random mask in two ways. Its retained patches are spread more evenly, and they are chosen from the scores of the image being reconstructed. To separate the two, each validation image is reconstructed with the per-block mask computed for a different, randomly chosen validation image. That mask has the same even spread, but its patches were not chosen for the image it is applied to.

| mask applied to each image | error | vs. random |
|---|---|---|
| random | 0.0215 | |
| per-block mask computed for a different image | 0.0199 | −7.5% |
| per-block mask computed for the same image | 0.0179 | −17.0% |

The even spread alone accounts for 7.5 of the 17.0 percentage points. The remaining 9.5 points require the mask to be computed from the image being reconstructed. This comparison uses a single trained selection network, so the numbers differ slightly from the three-seed mean above.

### Dependence on k

At $k = 32$ ($r = 12.5\%$, $p = 2$), per-block selection and random selection have the same error (0.0108). The per-block masks have a dispersion of 0.80 at this $k$, below that of random selection, which is consistent with the relationship above.

### Clustered selection

Global top-k produces spatially clustered masks (dispersion 0.57) and has the highest error in every condition tested. A likely cause, not tested directly, is that the selection network outputs all scores in a single forward pass, so a patch's score does not depend on which other patches are retained, and global top-k has no spatial constraint. Retaining a patch does not lower the scores of its neighbors, and adjacent 2×2 patches have similar content and similar scores, so the $k$ highest scores tend to fall in the same region.

![error reduction under decoder adaptation and LPIPS](assets/ordering_invariance.png)

- **Decoder adaptation.** The MAE decoder was pretrained only on uniformly random masks, so top-k could have higher error because the decoder reconstructs poorly from clustered masks, regardless of which patches are retained. To test this, the decoder is unfrozen and trained for 30 epochs alongside the selection network, in a separate run for each selection rule starting from the same pretrained decoder. Error decreases for all three rules (per-block 0.0065, random 0.0076, top-k 0.0098), and top-k still has the highest error. Top-k error is 1.51 times per-block error both with the frozen decoder and after training, so the gap is not explained by the decoder's pretraining distribution.
- **Perceptual objective.** Training and evaluating with LPIPS in place of MSE gives per-block 0.0543, random 0.0647, and top-k 0.0686. Top-k has the highest error, and its masks are more spatially clustered than under MSE.

At this resolution, the increase in error from spatial clustering exceeds the decrease from content-dependent selection.

## Reproducing

### Setup

This project was developed using Python 3.13.9.

```bash
pip install -r requirements.txt
```

### Training

Per-block selection with $p = 1$ at $r = 0.0625$.

```bash
python train.py fit --config configs/masker_config_cifar10_budget.yaml \
    --model.init_args.rate=0.0625 \
    --model.init_args.selection=stratified \
    --model.init_args.per_block=1
```

Set `--model.init_args.selection=topk` for global top-k.

### Pretraining the MAE (optional)

```bash
python train.py fit --config configs/mae_config_cifar10.yaml
```

Pretrained MAE weights are in `weights/mae-cifar10.ckpt`.

### Figures

All figures are generated by one script.

```bash
python scripts/make_figures.py
```

The script reads the numbers and saved masks from `assets/data/` and does not require the training checkpoints. `assets/data/results.json` is the source for every number in this README.

## ✅ TODO / Roadmap

- [ ] Scale to ImageNet at 224×224 with 16×16 patches. At 2×2 patches each patch spans 4 pixels, which limits how closely a mask can follow object boundaries.
- [ ] Replace the MAE decoder with a generative model, such as MaskGIT or a diffusion inpainting model, that samples content for large unretained regions.
- [ ] Evaluate with a downstream task metric, such as frozen classifier accuracy on the reconstruction, under which clustered masks may have an advantage over pixel MSE.
- [ ] Get results for STL10 dataset (pretraining MAE on STL10 hasn't been trivial)
- [ ] Experiment with CNN based patch selection network

### References & Credits

This project builds on prior work on Masked Autoencoders (MAE) and related open-source implementations.

#### Masked Autoencoders
**Masked Autoencoders Are Scalable Vision Learners**  
Kaiming He, Xinlei Chen, Saining Xie, et al. (Meta AI, 2021)  
📄 Paper: https://arxiv.org/abs/2111.06377  
💻 Official Code: https://github.com/facebookresearch/mae

#### Community Implementation Reference
Part of this implementation was inspired by the following repository.  
- https://github.com/IcarusWizard/MAE.git *Xingyuan Zhang*

- https://github.com/huggingface/pytorch-image-models *timm library*

<details>
<summary>BibTeX</summary>

```bibtex
@article{he2021mae,
  title={Masked Autoencoders Are Scalable Vision Learners},
  author={He, Kaiming and Chen, Xinlei and Xie, Saining and et al.},
  journal={arXiv preprint arXiv:2111.06377},
  year={2021}
}

@misc{rw2019timm,
  author = {Ross Wightman},
  title = {PyTorch Image Models},
  year = {2019},
  publisher = {GitHub},
  journal = {GitHub repository},
  doi = {10.5281/zenodo.4414861},
  howpublished = {\url{https://github.com/rwightman/pytorch-image-models}}
}
```
</details>
