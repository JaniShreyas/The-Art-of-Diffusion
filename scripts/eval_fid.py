import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import pickle

from mlflow.tracking import MlflowClient
import numpy as np
from omegaconf import OmegaConf
from scipy import linalg
import torch
from torch.utils.data import DataLoader
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from scripts.view_run import resolve_artifact_dir
from src.data import get_stats
from src.data.config import DataConfig
from src.data.imagenet import ADMCenterCrop
from src.models import get_model
from src.models.utils.conditioning import make_sample_labels
from src.utils.set_seed import set_seed


def compute_frechet_distance(
    mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6
) -> float:
    """Exact float64 Frechet distance between two Gaussians (matching ADM / Clean-FID)."""
    mu1 = np.atleast_1d(mu1).astype(np.float64)
    mu2 = np.atleast_1d(mu2).astype(np.float64)
    sigma1 = np.atleast_2d(sigma1).astype(np.float64)
    sigma2 = np.atleast_2d(sigma2).astype(np.float64)

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            max_imag = np.max(np.abs(covmean.imag))
            raise ValueError(f"Large imaginary component in covariance sqrt: {max_imag}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * tr_covmean)


def compute_inception_score(logits: np.ndarray, splits: int = 10) -> tuple[float, float]:
    """Compute Inception Score (mean, std) from raw InceptionV3 logits over `splits` splits."""
    probs = torch.softmax(torch.from_numpy(logits).double(), dim=1).numpy()
    n = probs.shape[0]
    splits = min(splits, max(1, n))
    scores = []
    for k in range(splits):
        part = probs[k * n // splits : (k + 1) * n // splits]
        if len(part) == 0:
            continue
        py = np.mean(part, axis=0, keepdims=True)
        kl = part * (np.log(np.clip(part, 1e-12, None)) - np.log(np.clip(py, 1e-12, None)))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def load_reference_stats(ref_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed (mu, sigma) from ADM .npz or LakonLab .pkl reference files."""
    suffix = ref_path.suffix.lower()
    if suffix == ".npz":
        data = np.load(ref_path)
        mu = data["mu"] if "mu" in data else data["mean"]
        sigma = data["sigma"] if "sigma" in data else data["cov"]
        return np.asarray(mu, dtype=np.float64), np.asarray(sigma, dtype=np.float64)

    if suffix in (".pkl", ".pickle"):
        with open(ref_path, "rb") as f:
            data = pickle.load(f)
        mu_key = next((k for k in ("mu", "mean", "real_mean") if k in data), None)
        sig_key = next((k for k in ("sigma", "cov", "real_cov") if k in data), None)
        if mu_key is None or sig_key is None:
            raise KeyError(
                f"Could not find mean/cov keys in {ref_path}. Available keys: {list(data.keys())}"
            )
        return np.asarray(data[mu_key], dtype=np.float64), np.asarray(data[sig_key], dtype=np.float64)

    raise ValueError(f"Unsupported reference stats format '{suffix}'. Expected .npz or .pkl.")


def _unaugmented_real_dataset(data_cfg: DataConfig):
    """Build deterministic, unaugmented [0, 1] dataset for canonical real FID reference stats."""
    name = data_cfg.name
    size = data_cfg.image_size
    if name == "cifar10":
        t_list = [transforms.Resize(size)] if size and size != 32 else []
        t_list.append(transforms.ToTensor())
        return datasets.CIFAR10(
            root=data_cfg.data_root, train=True, download=data_cfg.download, transform=transforms.Compose(t_list)
        )
    if name == "mnist":
        t_list = [transforms.Resize(size)] if size else []
        t_list.append(transforms.ToTensor())
        return datasets.MNIST(
            root=data_cfg.data_root, train=True, download=data_cfg.download, transform=transforms.Compose(t_list)
        )
    if name == "imagenet256":
        train_dir = Path(data_cfg.data_root) / "train"
        tf = transforms.Compose([ADMCenterCrop(int(size or 256)), transforms.ToTensor()])
        return datasets.ImageFolder(root=str(train_dir), transform=tf)
    raise ValueError(f"Unsupported dataset '{name}' for automatic real FID stats; pass --ref-stats.")


def _float01_to_uint8_rgb(imgs: torch.Tensor) -> torch.Tensor:
    if imgs.shape[1] == 1:
        imgs = imgs.repeat(1, 3, 1, 1)
    return (imgs * 255.0).round().clamp(0, 255).to(torch.uint8)


@torch.no_grad()
def get_or_compute_real_stats(
    data_cfg: DataConfig,
    inception: FeatureExtractorInceptionV3,
    device: torch.device,
    cache_dir: Path = Path("data/fid_stats"),
    batch_size: int = 128,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached real (mu, sigma) or compute once over ALL unaugmented training images."""
    size_tag = data_cfg.image_size if data_cfg.image_size is not None else "orig"
    cache_path = cache_dir / f"{data_cfg.name}_{size_tag}_real.npz"
    if cache_path.is_file():
        print(f"Loading cached real FID stats from {cache_path}")
        return load_reference_stats(cache_path)

    print(f"Computing unaugmented real Inception stats for {data_cfg.name} -> {cache_path}")
    ds = _unaugmented_real_dataset(data_cfg)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    feats = []
    for batch in tqdm(loader, desc="Real Inception features"):
        imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
        imgs_u8 = _float01_to_uint8_rgb(imgs.to(device))
        f2048, _ = inception(imgs_u8)
        feats.append(f2048.cpu().numpy().astype(np.float64))

    all_feats = np.concatenate(feats, axis=0)
    mu = np.mean(all_feats, axis=0)
    sigma = np.cov(all_feats, rowvar=False)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, mu=mu, sigma=sigma, num_samples=all_feats.shape[0])
    print(f"Cached real stats ({all_feats.shape[0]} images) to {cache_path}")
    return mu, sigma


def _resolve_checkpoint_and_config(args) -> tuple[Path, Path]:
    if args.ckpt and args.config:
        return Path(args.ckpt), Path(args.config)
    if args.run_id:
        store_dir = Path(args.store).resolve()
        db_path = Path(args.db).resolve() if args.db else (store_dir / "mlflow.db")
        client = MlflowClient(tracking_uri=f"sqlite:///{db_path.as_posix()}")
        run = client.get_run(args.run_id)
        art_dir = resolve_artifact_dir(run.info.artifact_uri, store_dir, args.run_id)
        if art_dir is None:
            raise FileNotFoundError(f"Artifacts for run {args.run_id} not found under {store_dir}.")
        ckpt_path = art_dir / "checkpoints" / args.ckpt_name
        cfg_path = art_dir / "config" / "config.yaml"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        return ckpt_path, cfg_path
    raise ValueError("Provide either (--ckpt and --config) or --run-id.")


@torch.no_grad()
def evaluate_checkpoint(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    ckpt_path, cfg_path = _resolve_checkpoint_and_config(args)
    cfg = OmegaConf.load(cfg_path)
    cfg.device = str(device)

    if args.solver_num_steps is not None:
        cfg.sampling.solver_num_steps = int(args.solver_num_steps)
    if args.method is not None:
        cfg.sampling.method = str(args.method)
    if args.guidance_scale is not None:
        cfg.sampling.guidance_scale = float(args.guidance_scale)
    if args.guidance_interval is not None:
        cfg.sampling.guidance_interval = [float(args.guidance_interval[0]), float(args.guidance_interval[1])]

    print(f"Loading checkpoint: {ckpt_path}")
    model = get_model(cfg).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_key = "model_state_dict" if args.use_raw_model else "ema_model_state_dict"
    model.load_state_dict(checkpoint[state_key])
    model.eval()
    print(f"Loaded '{state_key}' (epoch {checkpoint.get('epoch', '?')})")

    inception = FeatureExtractorInceptionV3(
        name="inception-v3-compat",
        features_list=["2048", "logits_unbiased"],
    ).to(device).eval()

    data_cfg = DataConfig(**cfg.dataset)
    if args.ref_stats:
        mu_real, sigma_real = load_reference_stats(Path(args.ref_stats))
    else:
        mu_real, sigma_real = get_or_compute_real_stats(
            data_cfg,
            inception,
            device=device,
            cache_dir=Path(args.fid_cache_dir),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    class_conditional = bool(cfg.training.get("class_conditional", False))
    num_classes = int(cfg.dataset.get("num_classes") or getattr(model, "num_classes", 1))
    image_size = int(cfg.dataset.image_size)
    num_images = int(args.num_images)
    num_batches = math.ceil(num_images / args.batch_size)

    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if args.bf16 and device.type == "cuda"
        else nullcontext()
    )

    fake_feats = []
    fake_logits = []
    saved_preview = None
    generated = 0

    for _ in tqdm(range(num_batches), desc=f"Sampling {num_images} images"):
        cur_bs = min(args.batch_size, num_images - generated)
        sample_kwargs = {}
        if class_conditional:
            sample_kwargs["labels"] = make_sample_labels(
                cur_bs, num_classes, device, balanced=True, offset=generated
            )

        with amp_ctx:
            imgs = model.sample(
                num_images=cur_bs,
                image_size=image_size,
                get_stats=get_stats,
                device=device,
                **sample_kwargs,
            )
        imgs = imgs.float()
        if args.save_grid and saved_preview is None:
            saved_preview = imgs[: min(16, cur_bs)].cpu()

        imgs_u8 = _float01_to_uint8_rgb(imgs)
        f2048, logits = inception(imgs_u8)
        fake_feats.append(f2048.cpu().numpy().astype(np.float64))
        fake_logits.append(logits.cpu().numpy().astype(np.float64))
        generated += cur_bs

    all_fake_feats = np.concatenate(fake_feats, axis=0)
    all_fake_logits = np.concatenate(fake_logits, axis=0)
    mu_fake = np.mean(all_fake_feats, axis=0)
    sigma_fake = np.cov(all_fake_feats, rowvar=False)

    fid = compute_frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
    is_mean, is_std = compute_inception_score(all_fake_logits, splits=10)

    print("=" * 68)
    print(f"Samples : {generated} ({'class-balanced' if class_conditional else 'unconditional'})")
    print(
        f"Sampler : {cfg.sampling.get('method', 'heun')} ({cfg.sampling.solver_num_steps} steps), "
        f"CFG={cfg.sampling.get('guidance_scale', 1.0)} on {list(cfg.sampling.get('guidance_interval', [0.0, 1.0]))}"
    )
    print(f"FID     : {fid:.4f}")
    print(f"IS      : {is_mean:.4f} ± {is_std:.4f}")
    print("=" * 68)

    if args.save_grid and saved_preview is not None:
        out_grid = Path(args.save_grid)
        out_grid.parent.mkdir(parents=True, exist_ok=True)
        nrow = max(1, int(math.sqrt(len(saved_preview))))
        save_image(make_grid(saved_preview, nrow=nrow, padding=2), out_grid)
        print(f"Saved preview grid to {out_grid}")

    return fid, is_mean, is_std


def main():
    parser = argparse.ArgumentParser(
        description="ADM-parity FID & Inception Score evaluation for saved checkpoints."
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint .pt file.")
    parser.add_argument("--config", type=str, default=None, help="Path to saved config.yaml.")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow Run ID (alternative to --ckpt/--config).")
    parser.add_argument("--store", type=str, default=".", help="MLflow store directory (e.g. '.' or 'colab_runs').")
    parser.add_argument("--db", type=str, default=None, help="Optional explicit SQLite DB path.")
    parser.add_argument("--ckpt-name", type=str, default="latest_checkpoint.pt", help="Checkpoint filename inside run.")
    parser.add_argument("--use-raw-model", action="store_true", help="Evaluate raw weights instead of EMA weights.")
    parser.add_argument("--ref-stats", type=str, default=None, help="Path to ADM .npz or LakonLab .pkl reference stats.")
    parser.add_argument("--fid-cache-dir", type=str, default="data/fid_stats", help="Cache dir for real stats.")
    parser.add_argument("--num-images", type=int, default=50000, help="Number of fake images to generate.")
    parser.add_argument("--batch-size", type=int, default=64, help="Sampling / Inception batch size.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for real stats.")
    parser.add_argument("--solver-num-steps", type=int, default=None, help="Override sampling.solver_num_steps.")
    parser.add_argument("--method", type=str, default=None, help="Override sampling.method ('heun' or 'euler').")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override CFG guidance_scale.")
    parser.add_argument("--guidance-interval", type=float, nargs=2, default=None, help="Override CFG [lo hi] interval.")
    parser.add_argument("--bf16", action="store_true", help="Run model sampling under CUDA bfloat16 autocast.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-grid", type=str, default=None, help="Optional path to save a 4x4 sample grid PNG.")
    args = parser.parse_args()

    evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
