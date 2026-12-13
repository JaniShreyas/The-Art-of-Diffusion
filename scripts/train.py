import math
import os
import mlflow.artifacts
import torch
import mlflow
import hydra
from omegaconf import DictConfig, OmegaConf
import yaml

# Replace with factory get_dataloaders to fit with config yaml
from src.utils.set_seed import set_seed

from src.data import get_dataloaders, get_stats, get_datasets

from src.models import get_model
from src.training.trainer import Trainer
from src.data.config import DataConfig


def flatten_config(config):
    """Flattens a nested dictionary for MLflow logging."""
    flat_params = {}
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat_params[f"{key}.{sub_key}"] = sub_value
        else:
            flat_params[key] = value
    return flat_params

@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(config: DictConfig):

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")

    start_epoch = 1
    checkpoint = None
    
    # Resume logic
    if config.resume_from_run_id:
        run_id = config.resume_from_run_id
        print(f"Resuming training from MLFlow Run ID: {run_id}")

        # Getting new total epochs to run
        new_total_epochs = config.training.epochs
        new_fid_num_images = config.training.fid_num_images
        new_solver_num_steps = config.sampling.solver_num_steps


        # Download the config from the old run
        local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="config/config.yaml")
        with open(local_path, 'r') as file:
            # Overwrite current config
            config = OmegaConf.create(yaml.safe_load(file))

        # Setting the new total epochs to run
        config.training.epochs = new_total_epochs

        # Sampling images for FID
        config.training.fid_num_images = new_fid_num_images
        config.sampling.solver_num_steps = new_solver_num_steps
        
        # Download the latest checkpoint
        checkpoint_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="checkpoints/latest_checkpoint.pt")
        checkpoint = torch.load(checkpoint_path, map_location=config.device)

        start_epoch = checkpoint["epoch"] + 1

        # Start logging to the existing MLFlow run
        mlflow.start_run(run_id=run_id)
        print(f"Resuming in existing MLFlow run: {run_id}")

    else:
        # Start new run
        mlflow.set_experiment(config.experiment_name)
        run = mlflow.start_run()
        print(f"Started new MLFlow run: {run.info.run_id}")

        # Log config for new run
        config_path = "config.yaml"
        OmegaConf.save(config, config_path)
        mlflow.log_artifact(config_path, artifact_path="config")
        os.remove(config_path)
        mlflow.log_params(flatten_config(OmegaConf.to_container(config, resolve=True, throw_on_missing=True)))


    set_seed(config.seed)

    # Setup dataloaders
    data_config = DataConfig(**config.dataset)
    train_dataloader, test_dataloader = get_dataloaders(data_config)
    train_dataset, test_dataset = get_datasets(data_config)

    # Setup model
    model = get_model(config=config).to(config.device)

    # Setup optimizer (supports ImageNet parity betas=(0.9, 0.95), weight_decay=0.0)
    betas = tuple(float(b) for b in config.training.get("betas", (0.9, 0.999)))
    weight_decay = float(config.training.get("weight_decay", 1e-6))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        betas=betas,
        eps=1e-8,
        weight_decay=weight_decay,
    )

    # Optional step-based linear LR warmup (matches LakonLab warmup_epochs=5, warmup_ratio=1e-8)
    warmup_epochs = float(config.training.get("warmup_epochs", 0))
    accumulation_steps = int(config.training.get("accumulation_steps", 1))
    scheduler = None
    if warmup_epochs > 0:
        steps_per_epoch = math.ceil(len(train_dataloader) / max(1, accumulation_steps))
        warmup_steps = max(1, int(warmup_epochs * steps_per_epoch))
        warmup_ratio = float(config.training.get("warmup_ratio", 1e-8))

        def _warmup_lambda(step: int) -> float:
            if step >= warmup_steps:
                return 1.0
            return warmup_ratio + (1.0 - warmup_ratio) * (step / warmup_steps)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_warmup_lambda)

    ema_state_dict = None

    # Load state from checkpoint if resuming
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        ema_state_dict = checkpoint["ema_model_state_dict"]
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Instantiate and run the trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        test_dataset=test_dataset,
        optimizer=optimizer,
        get_stats=get_stats,
        config=config,
        start_epoch=start_epoch,
        ema_state_dict=ema_state_dict,
        scheduler=scheduler,
    )

    trainer.train()
    mlflow.end_run()


if __name__ == "__main__":
    main()
