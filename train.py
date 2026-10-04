from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers import Logger
from lightning.pytorch.trainer import Trainer
from lightning import LightningModule
import torch
import os
import wandb

torch.set_float32_matmul_precision('high')

class LoggerSaveConfigCallback(SaveConfigCallback):
    def save_config(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if isinstance(trainer.logger, Logger):
            config = self.parser.dump(self.config, skip_none=False)

            run = trainer.logger.experiment # type: ignore

            # Write the config into the wandb run directory so it is synced with the run.
            path = os.path.join(run.dir, "run_config.yaml")
            with open(path, "w") as f:
                f.write(config)

            artifact = wandb.Artifact(name="config-file", type="config")
            artifact.add_file(path)

            run.log_artifact(artifact)
            print(f"Uploaded {path} to wandb")

class TorchCompileCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--compile", action="store_true")
        parser.add_argument("--compile_kwargs", default={})

    def before_fit(self):
        if self.config["fit"]["compile"]:
            if hasattr(self.model, 'masking_model'):
                self.model.masking_model = torch.compile(
                    self.model.masking_model, 
                    **self.config["fit"]["compile_kwargs"]
                )

            elif hasattr(self.model, 'model'):
                self.model.model = torch.compile(
                    self.model.model, 
                    **self.config["fit"]["compile_kwargs"]
                )

        # total_batch_size depends on the resolved device count and gradient accumulation,
        # so it is set on the built model's hparams here.
        num_devices = self.trainer.num_devices
        batch_size = self.config["fit"]["data"]["init_args"]["batch_size"]
        accumulate_grad_batches = self.trainer.accumulate_grad_batches

        total_batch_size = batch_size * num_devices * accumulate_grad_batches
        self.model.hparams.total_batch_size = total_batch_size

def main():
    cli = TorchCompileCLI(save_config_callback=LoggerSaveConfigCallback, save_config_kwargs={"save_to_log_dir": False})

if __name__ == "__main__":
    main()