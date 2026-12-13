from contextlib import nullcontext
from copy import deepcopy
import math
import os

import matplotlib.pyplot as plt
import mlflow
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
import torchvision
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.data import denormalize
from src.data.config import DataConfig
from src.models.utils.conditioning import make_sample_labels


def _clean_state_dict(module: torch.nn.Module) -> dict:
    """Strip torch.compile's `_orig_mod.` prefix so checkpoints stay portable."""
    return {k.replace("._orig_mod.", "."): v for k, v in module.state_dict().items()}


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_dataloader: torch.utils.data.DataLoader,
        test_dataloader: torch.utils.data.DataLoader,
        test_dataset: torch.utils.data.Dataset,
        optimizer: torch.optim.Optimizer,
        get_stats,
        config,
        start_epoch=1,
        ema_state_dict=None,
        scheduler=None,
    ):
        # Config and device setup
        self.config = config
        self.device = config["device"]
        self.device_type = torch.device(self.device).type
        self.epochs = config["training"]["epochs"]
        self.experiment_name = config["experiment_name"]
        self.sample_every_n_epochs = config["sampling"]["sample_every_n_epochs"]
        self.validate_every_n_epochs = config["training"]["validate_every_n_epochs"]
        self.model_type = config["model"]["type"]
        self.accumulation_steps = config["training"].get("accumulation_steps", 1)
        self.calculate_fid_every_n_epochs = self.config["training"].get("calculate_fid_every_n_epochs", 50)
        self.fid_num_images = self.config["training"].get("fid_num_images", 1000)
        self.skip_final_fid = bool(self.config["training"].get("skip_final_fid", False))

        # Conditioning, precision, clipping, and compile options (opt-in defaults)
        self.class_conditional = bool(self.config["training"].get("class_conditional", False))
        self.grad_clip_norm = self.config["training"].get("grad_clip_norm", None)

        self.mixed_precision = str(self.config["training"].get("mixed_precision", "no")).lower()
        if self.mixed_precision not in ("no", "bf16", "fp16"):
            raise ValueError(
                f"Unsupported mixed_precision '{self.mixed_precision}'. Expected 'no', 'bf16', or 'fp16'."
            )
        self.amp_dtype = {
            "no": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.mixed_precision]
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.mixed_precision == "fp16" and self.device_type == "cuda"),
        )

        # Only allocate InceptionV3 FID metric when inline FID will actually run
        self.fid_metric = None
        if self.model_type == "diffusion" and (
            self.calculate_fid_every_n_epochs > 0 or not self.skip_final_fid
        ):
            self.fid_metric = FrechetInceptionDistance(normalize=True).to(self.device)

        # Core Components
        self.model = model.to(self.device)
        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.test_dataset = test_dataset
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.get_stats = get_stats
        self.start_epoch = start_epoch

        # Setup EMA BEFORE optional torch.compile so EMA remains uncompiled FP32
        self.ema_decay = self.config["training"].get("ema_decay")
        self.ema_model = deepcopy(self.model).to(self.device).eval().requires_grad_(False)
        print(f"EMA enabled with decay rate: {self.ema_decay}")

        if ema_state_dict:
            self.ema_model.load_state_dict(ema_state_dict)
            print("Resumed EMA model state from checkpoint")

        if bool(self.config["training"].get("compile_model", False)):
            if hasattr(self.model, "backbone"):
                self.model.backbone = torch.compile(self.model.backbone)
                print("Compiled model.backbone with torch.compile")
            else:
                self.model = torch.compile(self.model)
                print("Compiled model with torch.compile")

        self.fixed_sample_batch_train, self.fixed_sample_batch_test = (
            next(iter(self.train_dataloader)),
            next(iter(self.test_dataloader)),
        )
        if isinstance(self.fixed_sample_batch_train, (list, tuple)):
            self.fixed_sample_batch_train = self.fixed_sample_batch_train[0]
        self.fixed_sample_batch_train = self.fixed_sample_batch_train.to(self.device)
        num_images = self.config["sampling"]["num_images"]
        self.fixed_sample_batch_train = self.fixed_sample_batch_train[:num_images]

        if isinstance(self.fixed_sample_batch_test, (list, tuple)):
            self.fixed_sample_batch_test = self.fixed_sample_batch_test[0]
        self.fixed_sample_batch_test = self.fixed_sample_batch_test.to(self.device)
        self.fixed_sample_batch_test = self.fixed_sample_batch_test[:num_images]

    def _autocast_ctx(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.amp.autocast(device_type=self.device_type, dtype=self.amp_dtype)

    def _extract_batch(self, batch):
        if isinstance(batch, (list, tuple)):
            clean_images = batch[0].to(self.device)
            labels = (
                batch[1].to(self.device, dtype=torch.long)
                if self.class_conditional and len(batch) > 1
                else None
            )
            return clean_images, labels
        return batch.to(self.device), None

    def _forward_model(self, clean_images, labels=None):
        if labels is not None:
            return self.model(clean_images, labels=labels)
        return self.model(clean_images)

    def _get_num_classes(self) -> int:
        num_classes = self.config["dataset"].get("num_classes")
        if num_classes is None:
            num_classes = getattr(self.ema_model, "num_classes", None)
        if num_classes is None:
            backbone = getattr(self.ema_model, "backbone", None)
            num_classes = getattr(backbone, "num_classes", None)
        if num_classes is None:
            raise ValueError(
                "class_conditional=True requires dataset.num_classes (or model.num_classes) to be set."
            )
        return int(num_classes)

    def plot_fixed_batch(self):
        images = self.fixed_sample_batch_train.detach().cpu()
        images = denormalize(DataConfig(**self.config.dataset), images)
        grid_img = torchvision.utils.make_grid(images, nrow=4, padding=2)
        plt.figure(figsize=(10, 10))
        plt.imshow(grid_img.permute(1, 2, 0).numpy())
        plt.axis("off")
        plt.title("Fixed Sample Batch")
        plt.show()

    def _update_ema_weights(self):
        if not self.ema_decay:
            return
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(model_param.data, alpha=(1 - self.ema_decay))

    def _train_epoch(self, epoch_num):
        self.model.train()
        losses_sum = {"loss": 0.0}

        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch_num}")
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(progress_bar):
            clean_images, labels = self._extract_batch(batch)

            with self._autocast_ctx():
                losses = self._forward_model(clean_images, labels=labels)
                loss = losses["loss"]
                scaled_loss = loss / self.accumulation_steps

            self.scaler.scale(scaled_loss).backward()

            if ((batch_idx + 1) % self.accumulation_steps == 0) or (
                (batch_idx + 1) == len(self.train_dataloader)
            ):
                if self.grad_clip_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.grad_clip_norm))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                self._update_ema_weights()

            progress_bar.set_postfix(loss=loss.item())

            for loss_type, value in losses.items():
                if loss_type in losses_sum:
                    losses_sum[loss_type] += value.item()
                else:
                    losses_sum[loss_type] = value.item()

        avg_losses = {
            loss_type: (total_value / len(self.train_dataloader))
            for loss_type, total_value in losses_sum.items()
        }
        print(f"Epoch {epoch_num} - Average loss: {avg_losses['loss']:.4f}")

        for loss_type in avg_losses:
            mlflow.log_metric(f"avg_{loss_type}", avg_losses[loss_type], step=epoch_num)
        mlflow.log_metric("lr", self.optimizer.param_groups[0]["lr"], step=epoch_num)

    def _save_and_log_checkpoint(self, epoch_num, is_final=False):
        base_checkpoint_artifact_dir = "checkpoints"
        checkpoint = {
            "epoch": epoch_num,
            "model_state_dict": _clean_state_dict(self.model),
            "ema_model_state_dict": _clean_state_dict(self.ema_model),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        temp_checkpoint_path = f"checkpoint_epoch_{epoch_num}.pt"
        torch.save(checkpoint, temp_checkpoint_path)
        mlflow.log_artifact(temp_checkpoint_path, artifact_path=base_checkpoint_artifact_dir)

        latest_checkpoint_path = "latest_checkpoint.pt"
        torch.save(checkpoint, latest_checkpoint_path)
        mlflow.log_artifact(latest_checkpoint_path, artifact_path=base_checkpoint_artifact_dir)

        if is_final:
            mlflow.pytorch.log_model(self.ema_model, name="model", serialization_format="pickle")
            print("Final EMA model saved in MLFlow model format")

        os.remove(temp_checkpoint_path)
        os.remove(latest_checkpoint_path)
        print(f"Logged checkpoints for epoch {epoch_num} to MLFlow")

    def _validate_checkpoint(self, epoch_num, if_final=False):
        self.model.eval()
        with torch.no_grad():
            progress_bar = tqdm(self.test_dataloader, desc=f"val_{epoch_num}")
            losses_sum = {"loss": 0.0}
            for batch in progress_bar:
                clean_images, labels = self._extract_batch(batch)
                with self._autocast_ctx():
                    losses = self._forward_model(clean_images, labels=labels)

                for loss_type, value in losses.items():
                    if loss_type in losses_sum:
                        losses_sum[loss_type] += value.item()
                    else:
                        losses_sum[loss_type] = value.item()

            avg_losses = {
                loss_type: (total_value / len(self.test_dataloader))
                for loss_type, total_value in losses_sum.items()
            }
            print(f"Average validation loss: {avg_losses['loss']}")

            for loss_type in avg_losses:
                mlflow.log_metric(f"val_avg_{loss_type}", avg_losses[loss_type], step=epoch_num)

    def sample_and_log_images(self, epoch_num):
        self.model.eval()
        self.ema_model.eval()
        num_images = self.config["sampling"]["num_images"]
        sample_kwargs = {}
        if self.class_conditional:
            sample_kwargs["labels"] = make_sample_labels(
                num_images, self._get_num_classes(), self.device, balanced=True
            )

        with torch.no_grad(), self._autocast_ctx():
            generated_train = self.ema_model.sample(
                num_images=num_images,
                image_size=self.config["dataset"]["image_size"],
                get_stats=self.get_stats,
                device=self.device,
                **sample_kwargs,
            )

        nrow = int(math.sqrt(num_images))
        grid_train = make_grid(generated_train.float(), nrow=nrow, padding=2)
        final_image = torch.cat([grid_train], dim=2)

        temp_path = f"temp_sample_epoch_{epoch_num}.png"
        save_image(final_image, temp_path)
        mlflow.log_artifact(temp_path, artifact_path="samples")
        os.remove(temp_path)
        print(f"Logged side-by-side sample images for epoch {epoch_num} to MLFlow")

    def calculate_fid(self, epoch_num):
        if self.fid_metric is None:
            return
        print(f"\nCalculating FID Score for Epoch {epoch_num}")
        print(f"Generating {self.fid_num_images} images. This will take a moment...")

        self.ema_model.eval()
        self.fid_metric.reset()

        batch_size = self.config["dataset"]["batch_size"]
        num_batches = math.ceil(self.fid_num_images / batch_size)
        data_cfg = DataConfig(**self.config.dataset)
        num_classes = self._get_num_classes() if self.class_conditional else None

        with torch.no_grad():
            real_count = 0
            for batch in self.train_dataloader:
                if real_count >= self.fid_num_images:
                    break
                images = batch[0] if isinstance(batch, (list, tuple)) else batch
                remaining = self.fid_num_images - real_count
                images = images[:remaining].to(self.device)
                images = denormalize(data_cfg, images)

                if images.shape[1] == 1:
                    images = images.repeat(1, 3, 1, 1)

                self.fid_metric.update(images, real=True)
                real_count += images.shape[0]

            fake_count = 0
            for _ in tqdm(range(num_batches), desc="Generating FID Samples", leave=False):
                current_batch_size = min(batch_size, self.fid_num_images - fake_count)
                sample_kwargs = {}
                if self.class_conditional:
                    sample_kwargs["labels"] = make_sample_labels(
                        current_batch_size,
                        num_classes,
                        self.device,
                        balanced=True,
                        offset=fake_count,
                    )

                with self._autocast_ctx():
                    fake_images = self.ema_model.sample(
                        num_images=current_batch_size,
                        image_size=self.config["dataset"]["image_size"],
                        get_stats=self.get_stats,
                        device=self.device,
                        **sample_kwargs,
                    )
                fake_images = fake_images.float()

                if fake_images.shape[1] == 1:
                    fake_images = fake_images.repeat(1, 3, 1, 1)

                self.fid_metric.update(fake_images, real=False)
                fake_count += current_batch_size

        fid_score = self.fid_metric.compute().item()
        step_val = epoch_num if isinstance(epoch_num, int) else self.epochs
        mlflow.log_metric("val_fid", fid_score, step=step_val)
        print(f"FID Score: {fid_score:.4f} (Logged to MLflow)\n")

    def train(self):
        print(f"Starting training from epoch {self.start_epoch}...")
        for epoch in range(self.start_epoch, self.epochs + 1):
            self._train_epoch(epoch)

            if self.validate_every_n_epochs > 0 and epoch % self.validate_every_n_epochs == 0:
                self._validate_checkpoint(epoch)

            if self.sample_every_n_epochs > 0 and epoch % self.sample_every_n_epochs == 0:
                self._save_and_log_checkpoint(epoch)
                self.sample_and_log_images(epoch)

            if (
                self.fid_metric is not None
                and self.calculate_fid_every_n_epochs > 0
                and epoch % self.calculate_fid_every_n_epochs == 0
            ):
                self.calculate_fid(epoch)

        # Always save final checkpoint, validation loss, and sample grid
        self._save_and_log_checkpoint(self.epochs, is_final=True)
        self._validate_checkpoint(self.epochs, if_final=True)
        self.sample_and_log_images("final")

        # Run final FID once (skip if disabled or already computed on self.epochs)
        already_ran_final_fid = (
            self.calculate_fid_every_n_epochs > 0
            and self.epochs % self.calculate_fid_every_n_epochs == 0
        )
        if self.fid_metric is not None and not self.skip_final_fid and not already_ran_final_fid:
            self.calculate_fid("final")

        print("Training complete.")
