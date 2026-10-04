import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .mae import MAE_ViT, MAE_Encoder, take_indexes
except ImportError:
    from mae import MAE_ViT, MAE_Encoder, take_indexes

class MaskingModel(nn.Module):
    ESTIMATORS = ("sigmoid", "norm_sigmoid", "seams")

    def __init__(self, pretrained_mae: MAE_ViT, mask_predictor, use_gumbel_softmax=False,
                 gate_encoder=False, rate=None, estimator="norm_sigmoid",
                 selection="topk", block_size=4, per_block=2, train_decoder=False):
        """
        Args:
            gate_encoder: encode only the retained patches. Requires rate.
            rate: fraction of patches to retain. Exactly ceil(rate * N) patches are
                retained, with a straight-through estimator. If None, soft masking is used.
            estimator: surrogate used for the straight-through gradient.
            selection: "topk", "stratified" (per-block), or "random".
            train_decoder: train the decoder together with the selection network.
        """
        super().__init__()

        # Create deterministic encoder from pretrained weights
        self.encoder = DeterministicMAEEncoder(pretrained_mae.encoder)
        self.decoder = pretrained_mae.decoder

        # The encoder is always frozen. The decoder is frozen unless train_decoder is set.
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = bool(train_decoder)

        self.train_decoder = bool(train_decoder)
        self.encoder.eval()
        if not train_decoder:
            self.decoder.eval()

        self.mask_predictor = mask_predictor
        self.use_gumbel_softmax = use_gumbel_softmax
        self.gate_encoder = gate_encoder
        self.rate = rate
        if estimator not in self.ESTIMATORS:
            raise ValueError(f"estimator must be one of {self.ESTIMATORS}, got {estimator!r}")
        self.estimator = estimator
        self.selection = selection
        self.block_size = block_size
        self.per_block = per_block
        if gate_encoder and rate is None:
            raise ValueError("gate_encoder requires rate, since the encoder input must be "
                             "a fixed number of patches")

    def forward(self, x, tau=0.5):
        if self.rate is not None:
            return self.forward_budgeted(x)

        features, mask_probs, backward_indexes = self.get_features_and_masks(x, tau=tau)
        reconstructed_img, _ = self.decode_with_mask(features, mask_probs, backward_indexes)

        return reconstructed_img, mask_probs

    def _stratified_topk(self, logits):
        """Return the indices of the `per_block` highest-scoring patches in each
        block_size x block_size block of the patch grid."""
        B, N = logits.shape
        side = int(math.sqrt(N))
        bs = self.block_size
        nb = side // bs

        # [B, side, side] -> [B, nb*nb, bs*bs]
        g = logits.view(B, nb, bs, nb, bs).permute(0, 1, 3, 2, 4).reshape(B, nb * nb, bs * bs)
        local = g.topk(self.per_block, dim=2).indices  # [B, nb*nb, per_block]

        # local index within a block -> flat patch index
        blk = torch.arange(nb * nb, device=logits.device).view(1, nb * nb, 1)
        br, bc = blk // nb, blk % nb
        lr, lc = local // bs, local % bs
        return (((br * bs + lr) * side) + (bc * bs + lc)).reshape(B, -1)

    def _soft_scores(self, logits):
        """Continuous surrogate used for the straight-through gradient.

        sigmoid: sigmoid of the raw logits. Saturates as the logits grow.
        norm_sigmoid: sigmoid of the logits standardized per image.
        seams: softplus of the logits divided by its per-image mean, scaled by rate and
            clipped to [0, 1] (arXiv:2607.09164).
        """
        if self.estimator == "sigmoid":
            return torch.sigmoid(logits)

        if self.estimator == "norm_sigmoid":
            mu = logits.mean(dim=1, keepdim=True)
            sd = logits.std(dim=1, keepdim=True)
            return torch.sigmoid((logits - mu) / (sd + 1e-6))

        u = F.softplus(logits)
        return torch.clamp(self.rate * u / (u.mean(dim=1, keepdim=True) + 1e-6), 0.0, 1.0)

    def forward_budgeted(self, x):
        """Retain exactly ceil(rate * N) patches and reconstruct the rest.

        The mask is binary in the forward pass. Gradients reach the selection network
        through the surrogate from _soft_scores.
        """
        logits = self.mask_predictor(x)  # [B, num_patches]
        B, N = logits.shape

        if self.selection == "random":
            # Random baseline. The scores are not used.
            keep_idx = torch.rand_like(logits).argsort(dim=1)[:, : max(1, math.ceil(self.rate * N))]
            k = keep_idx.shape[1]
            mark = torch.zeros_like(logits).scatter(1, keep_idx, 1.0)
            rest_idx = mark.argsort(dim=1, stable=True)[:, : N - k]
            forward_indexes = torch.cat([keep_idx, rest_idx], dim=1)
        elif self.selection == "stratified":
            keep_idx = self._stratified_topk(logits)
            k = keep_idx.shape[1]
            # Retained indices first, then the rest. A stable argsort is used instead of
            # nonzero, whose data-dependent output shape breaks torch.compile(fullgraph=True).
            mark = torch.zeros_like(logits).scatter(1, keep_idx, 1.0)
            rest_idx = mark.argsort(dim=1, stable=True)[:, : N - k]
            forward_indexes = torch.cat([keep_idx, rest_idx], dim=1)
        else:
            k = max(1, math.ceil(self.rate * N))
            # The descending sort gives both the selection and the decoder's permutation.
            forward_indexes = logits.argsort(dim=1, descending=True)  # [B, N]
            keep_idx = forward_indexes[:, :k]

        soft = self._soft_scores(logits)
        hard = torch.zeros_like(soft).scatter(1, keep_idx, 1.0)
        # Straight-through mask: binary in the forward pass, gradient of soft in the
        # backward pass. Computing (hard + soft) - soft.detach() instead loses float
        # precision and gives values such as 0.99999994.
        mask = hard + (soft - soft.detach())

        if self.gate_encoder:
            # Encode only the retained patches. Multiplying by the mask (1.0 in the
            # forward pass) passes the gradient to the selection network.
            keep_scale = torch.gather(mask, 1, keep_idx)  # [B, k]
            features = self.encoder.encode_subset(x, keep_idx, keep_scale)  # [B, k+1, C]
            backward_indexes = forward_indexes.argsort(dim=1)
            # The decoder appends mask tokens for the unretained positions, as in pretraining.
            reconstructed_img, _ = self.decoder(features, backward_indexes)
        else:
            features, _, backward_indexes = self.get_features_and_masks(x)
            reconstructed_img, _ = self.decode_with_mask(features, mask, backward_indexes)

        return reconstructed_img, mask

    def decode_with_mask(self, features, mask_probs, backward_indexes):
        """Interpolate features toward the mask token and decode.

        Features are projected into decoder space before the interpolation, so a patch
        with mask value 0 is replaced by the mask token itself.
        """
        features = self.decoder.proj_dec_emb(features)

        # Exclude class token from features and mask_probs
        cls_token = features[:, :1, :]  # [B, 1, C]
        features_without_cls = features[:, 1:, :]  # [B, num_patches, C]

        # Ensure mask_probs matches features_without_cls
        assert mask_probs.shape == features_without_cls.shape[:2], "Mismatch in mask_probs and features shape"

        # Get the mask token and expand it to match patch features
        mask_token = self.decoder.mask_token  # [1, 1, C]
        B, num_patches, C = features_without_cls.shape
        mask_token_expanded = mask_token.expand(B, num_patches, C)  # [B, num_patches, C]

        # Compute the new masked features by interpolating between original features and mask token
        mask_probs_unsq = mask_probs.unsqueeze(-1)  # [B, num_patches, 1]
        masked_features = mask_probs_unsq * features_without_cls + (1 - mask_probs_unsq) * mask_token_expanded  # [B, num_patches, C]

        # Reconstruct features by concatenating the class token
        masked_features_with_cls = torch.cat([cls_token, masked_features], dim=1)  # [B, num_patches+1, C]

        # Features are already projected into decoder space.
        return self.decoder(masked_features_with_cls, backward_indexes, skip_proj=True)

    def get_features_and_masks(self, x, tau=0.5):
        # Get mask logits from the mask predictor
        mask_logits = self.mask_predictor(x)  # Shape: [B, num_patches]

        if self.use_gumbel_softmax:
            # Binary concrete relaxation on the raw logits. The noise is sampled in fp32
            # so the clamp away from 0 and 1 survives the cast to 16-bit.
            u = torch.rand(
                mask_logits.shape, device=mask_logits.device, dtype=torch.float32
            ).clamp_(1e-6, 1 - 1e-6)
            logistic_noise = (torch.log(u) - torch.log1p(-u)).to(mask_logits.dtype)
            mask_probs = F.sigmoid((mask_logits + logistic_noise) / tau)  # [B, num_patches]
        else:
            # Apply sigmoid to get mask probabilities
            mask_probs = F.sigmoid(mask_logits)  # [B, num_patches]

        # Encode the image
        features, backward_indexes = self.encoder(x)  # features: [B, T, C], backward_indexes: [B, T]

        return features, mask_probs, backward_indexes

class DeterministicMAEEncoder(nn.Module):
    """MAE encoder without random shuffling. Encodes all patches in their original order."""
    def __init__(self, pretrained_encoder: MAE_Encoder):
        super().__init__()
        self.cls_token = pretrained_encoder.cls_token
        self.pos_embedding = pretrained_encoder.pos_embedding
        self.patchify = pretrained_encoder.patchify
        self.transformer = pretrained_encoder.transformer
        self.layer_norm = pretrained_encoder.layer_norm
        self.num_patches = pretrained_encoder.num_patches
    
    def forward(self, img):
        """Encode all patches in order. Returns identity backward_indexes."""
        B = img.shape[0]
        
        # Patchify and add positional embeddings
        patches = self.patchify(img)  # (B, emb_dim, h, w)
        patches = rearrange(patches, 'b c h w -> b (h w) c')  # (B, num_patches, C)
        patches = patches + self.pos_embedding[:, 1:, :]  # Add pos embeddings
        
        # Prepend cls token (no shuffling)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        patches = torch.cat([cls_tokens, patches], dim=1)  # (B, num_patches+1, C)
        
        # Transformer layers
        features = self.transformer(patches)
        features = self.layer_norm(features)
        
        # Return identity backward_indexes (no shuffling occurred)
        backward_indexes = torch.arange(self.num_patches, device=img.device).unsqueeze(0).expand(B, -1)

        return features, backward_indexes

    def encode_subset(self, img, keep_idx, keep_scale=None):
        """Encode only the patches in keep_idx, with their original positional embeddings.

        Args:
            keep_idx: (B, k) indices of the patches to encode
            keep_scale: (B, k) optional per-patch multiplier for the straight-through gradient

        Returns:
            features: (B, k+1, C) including the cls token
        """
        B = img.shape[0]

        patches = self.patchify(img)  # (B, emb_dim, h, w)
        patches = rearrange(patches, 'b c h w -> b (h w) c')  # (B, num_patches, C)
        # Add positional embeddings before gathering so each patch keeps its original position.
        patches = patches + self.pos_embedding[:, 1:, :]

        patches = take_indexes(patches, keep_idx)  # (B, k, C)
        if keep_scale is not None:
            patches = patches * keep_scale.unsqueeze(-1)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        patches = torch.cat([cls_tokens, patches], dim=1)  # (B, k+1, C)

        features = self.transformer(patches)
        features = self.layer_norm(features)

        return features
