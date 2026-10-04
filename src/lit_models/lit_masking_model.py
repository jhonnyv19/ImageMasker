import lightning as L
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
import math

from ..models.mae import MAE_ViT
from ..models.mask_predictor import ImageTransformerMaskPredictor
from ..models.masking_model import MaskingModel as MaskingModelBase


def mask_diagnostics(probs, epsilon: float = 1e-6):
    """Mask statistics from per-patch keep probabilities `probs` of shape [B, num_patches].

    across_position_std: variation of the mean mask across patch positions.
    across_image_std: variation across images at each position.
    adaptivity_ratio: fraction of the variance that is across images. Near 0, the mask
        is the same for every image.
    static_position_frac: fraction of positions with the same keep/drop decision for
        every image.
    """
    across_image_var = probs.var(dim=0, unbiased=False).mean()
    across_position_var = probs.mean(dim=0).var(unbiased=False)

    keep_frac = (probs > 0.5).float().mean(dim=0)
    static_positions = ((keep_frac <= 0.01) | (keep_frac >= 0.99)).float().mean()

    return {
        "hard_rate": (probs > 0.5).float().mean(),
        "across_image_std": across_image_var.sqrt(),
        "across_position_std": across_position_var.sqrt(),
        "adaptivity_ratio": across_image_var / (across_image_var + across_position_var + epsilon),
        "static_position_frac": static_positions,
    }


class LitMaskingModel(L.LightningModule):
    def __init__(
        self,
        lr: float = 1.5e-4,
        weight_decay: float = 0.01,
        mean_reg: float = 3e-3,
        entropy_reg: float = 1e-3,
        epsilon: float = 1e-6,
        image_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 192,
        num_layers: int = 2,
        num_heads: int = 4,
        mae_checkpoint_path: str = "weights/mae-cifar10.ckp",
        log_interval: int = 50,
        total_batch_size: int = 1024,
        use_gumbel_softmax: bool = False,
        tau_config: dict = None,
        gate_encoder: bool = False,
        rate: float = None,
        estimator: str = "norm_sigmoid",
        selection: str = "topk",
        block_size: int = 4,
        per_block: int = 2,
        train_decoder: bool = False,
        loss_type: str = "mse",
        lpips_weight: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Load pretrained MAE
        checkpoint = torch.load(mae_checkpoint_path, map_location="cpu")
        if image_size == 96:
            mae_kwargs = {
                "image_size": image_size,
                "patch_size": patch_size,
                "enc_emb_dim": 516,
                "encoder_layer": 12,
                "encoder_head": 12,
                "dec_emb_dim": 516,
                "decoder_layer": 8,
                "decoder_head": 12,
            }

        elif image_size == 32:
            mae_kwargs = {
                "image_size": image_size,
                "patch_size": patch_size,
                "enc_emb_dim": 192,
                "encoder_layer": 12,
                "encoder_head": 3,
                "dec_emb_dim": 192,
                "decoder_layer": 4,
                "decoder_head": 3,
            }

        mae = MAE_ViT(**mae_kwargs)
        state_dict = checkpoint["state_dict"]
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        mae.load_state_dict(state_dict)

        num_patches = (image_size // patch_size) ** 2

        # Create transformer-based mask predictor
        mask_predictor = ImageTransformerMaskPredictor(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_patches=num_patches,
            num_layers=num_layers,
            num_heads=num_heads,
        )

        self.masking_model = MaskingModelBase(
            mae, mask_predictor, use_gumbel_softmax=use_gumbel_softmax,
            gate_encoder=gate_encoder, rate=rate, estimator=estimator,
            selection=selection, block_size=block_size, per_block=per_block,
            train_decoder=train_decoder,
        )
        self.use_gumbel_softmax = use_gumbel_softmax
        # tau_config is optional. Without it tau stays at 0.5.
        if tau_config is not None:
            self.tau_config = {
                "start_value": float(tau_config["start_value"]),
                "final_value": float(tau_config["final_value"]),
                "start_step": int(tau_config["start_step"]),
                "final_step": int(tau_config["final_step"]),
            }
        else:
            self.tau_config = None
        self.tau = 0.5

        # LPIPS network, loaded only when the loss uses it.
        self._lpips = None
        if loss_type in ("lpips", "mse+lpips"):
            import lpips as _lp
            self._lpips = _lp.LPIPS(net="alex")
            for prm in self._lpips.parameters():
                prm.requires_grad = False


    def _cosine_anneal(
        self,
        step: int,
        start_value: float,
        final_value: float,
        start_step: int,
        final_step: int,
    ) -> float:
        """
        Cosine annealing schedule.

        Args:
            step (int): Current training step.
            start_value (float): Initial value.
            final_value (float): Final value after annealing.
            start_step (int): Step at which to start annealing.
            final_step (int): Step at which to end annealing.

        Returns:
            float: The annealed value at the current step.
        """
        if step < start_step:
            return start_value
        if step >= final_step:
            return final_value

        a = 0.5 * (start_value - final_value)
        b = 0.5 * (start_value + final_value)
        progress = (step - start_step) / (final_step - start_step)
        return a * math.cos(math.pi * progress) + b

    def on_train_batch_start(self, batch, batch_idx):
        if self.tau_config and self.trainer is not None:
            self.tau = self._cosine_anneal(
                self.trainer.global_step, **self.tau_config
            )
        else:
            self.tau = 0.5
        self.log("train/tau", self.tau, on_step=True, on_epoch=True, sync_dist=False)

    def forward(self, x):
        return self.masking_model(x, tau=self.tau)

    def _calculate_loss(self, batch):
        x, _ = batch
        x_recon, mask_probs = self(x)

        # Upsample mask probabilities to image resolution
        num_patches_per_side = int(np.sqrt(mask_probs.shape[1]))
        mask_probs_spatial = mask_probs.view(-1, num_patches_per_side, num_patches_per_side)
        mask_probs_spatial = mask_probs_spatial.unsqueeze(1)  # (B, 1, H', W')
        
        # Upsample to full image resolution
        mask_probs_spatial = F.interpolate(
            mask_probs_spatial, 
            size=(self.hparams.image_size, self.hparams.image_size), 
            mode='nearest'
        )  # (B, 1, H, W)
        
        # Expand to three channels
        mask_probs_spatial = mask_probs_spatial.expand(-1, 3, -1, -1)  # (B, 3, H, W)
        
        # MSE Loss
        x_composite = mask_probs_spatial * x + (1 - mask_probs_spatial) * x_recon
        x_composite = torch.clamp(x_composite, 0, 1)
        mse_loss = F.mse_loss(x_composite, x)

        if self._lpips is not None:
            # LPIPS expects [-1, 1]
            perc = self._lpips(x_composite * 2 - 1, x * 2 - 1).mean()
            if self.hparams.loss_type == "lpips":
                mse_loss = self.hparams.lpips_weight * perc
            else:
                mse_loss = mse_loss + self.hparams.lpips_weight * perc
        
        # Regularization terms
        mask_mean = mask_probs.mean()  # Encourage sparsity (fewer retained patches)
        entropy = -(
            mask_probs * torch.log(mask_probs + self.hparams.epsilon)
            + (1 - mask_probs) * torch.log(1 - mask_probs + self.hparams.epsilon)
        ).mean()  # Encourage confident decisions

        # Combined loss
        total_loss = (
            mse_loss
            + self.hparams.mean_reg * mask_mean**2
            + self.hparams.entropy_reg * entropy
        )

        return total_loss, mse_loss, mask_mean, entropy, mask_probs

    @torch.no_grad()
    def _mask_diagnostics(self, x):
        """Mask statistics from the sigmoid of the logits, without Gumbel noise."""
        probs = torch.sigmoid(self.masking_model.mask_predictor(x))  # [B, num_patches]
        return mask_diagnostics(probs, epsilon=self.hparams.epsilon)

    def training_step(self, batch, batch_idx):
        total_loss, mse, mask_mean, entropy, mask_probs = self._calculate_loss(batch)

        self.log("train/loss", total_loss, on_step=True, on_epoch=True, sync_dist=False)
        self.log("train/mse", mse, on_step=True, on_epoch=True, sync_dist=False)
        self.log("train/mask_mean", mask_mean, on_step=True, on_epoch=True, sync_dist=False)
        self.log("train/entropy", entropy, on_step=True, on_epoch=True, sync_dist=False)

        # Needs an extra forward pass of the selection network, so it runs every
        # log_interval batches.
        if batch_idx % self.hparams.log_interval == 0:
            diags = self._mask_diagnostics(batch[0])
            self.log_dict({f"train/{k}": v for k, v in diags.items()},
                          on_step=True, on_epoch=False, sync_dist=False)

        return total_loss

    def validation_step(self, batch, batch_idx):
        total_loss, mse, mask_mean, entropy, mask_probs = self._calculate_loss(batch)
        self.log("val/loss", total_loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/mse", mse, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/mask_mean", mask_mean, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/entropy", entropy, on_step=False, on_epoch=True, sync_dist=True)

        diags = self._mask_diagnostics(batch[0])
        self.log_dict({f"val/{k}": v for k, v in diags.items()},
                      on_step=False, on_epoch=True, sync_dist=True)

        return total_loss

    def configure_optimizers(self):
        params = list(self.masking_model.mask_predictor.parameters())
        if self.hparams.train_decoder:
            params += list(self.masking_model.decoder.parameters())
        optimizer = torch.optim.AdamW(
            params,
            lr=self.hparams.lr * self.hparams.total_batch_size / 256,
            weight_decay=self.hparams.weight_decay,
        )

        def lr_lambda(current_step):
            num_epochs = self.trainer.max_epochs
            if not self.trainer.datamodule:
                return 1.0

            total_steps = num_epochs * len(self.trainer.datamodule.train_dataloader())
            warmup_steps = int(0.1 * total_steps)
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            else:
                return max(
                    0.0,
                    float(total_steps - current_step)
                    / float(max(1, total_steps - warmup_steps)),
                )

        scheduler = LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
