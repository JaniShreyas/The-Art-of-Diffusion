import argparse
import base64
from datetime import datetime
import html
import io
from pathlib import Path
import re
import shutil
import sqlite3
from urllib.parse import unquote, urlparse
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient


def _sqlite_uri(db_path: Path) -> str:
    return f"sqlite:///{db_path.resolve().as_posix()}"


def _uri_to_path(uri: str) -> Path | None:
    if not uri:
        return None
    if uri.startswith("file:"):
        parsed = urlparse(uri)
        raw_path = unquote(parsed.path)
        # On Windows, file:///D:/foo parses as /D:/foo
        if re.match(r"^/[A-Za-z]:/", raw_path):
            raw_path = raw_path[1:]
        return Path(raw_path)
    return Path(uri)


def resolve_artifact_dir(artifact_uri: str, store_dir: Path, run_id: str) -> Path | None:
    """Resolve an MLflow run's artifact directory across OSes without modifying mlflow.db.

    Checks the native URI first (works for local runs), then remaps Colab/Linux prefixes
    such as file:///content/ddpm-inpainting/mlruns/... or mlartifacts/... under store_dir,
    and finally falls back to searching store_dir for <run_id>/artifacts.
    """
    store_dir = store_dir.resolve()

    native = _uri_to_path(artifact_uri)
    if native is not None and native.is_dir():
        return native

    normalized = unquote(artifact_uri or "").replace("\\", "/")
    for marker in ("mlruns/", "mlartifacts/"):
        idx = normalized.rfind(marker)
        if idx != -1:
            candidate = store_dir / normalized[idx:]
            if candidate.is_dir():
                return candidate

    # Fallback: search under mlruns/ and mlartifacts/ inside store_dir
    for root_name in ("mlruns", "mlartifacts"):
        root = store_dir / root_name
        if not root.is_dir():
            continue
        for match in root.glob(f"*/{run_id}/artifacts"):
            if match.is_dir():
                return match
        for match in root.glob(f"*/{run_id}"):
            if match.is_dir():
                return match

    return None


def _remap_uri_string(uri: str | None, store_dir: Path) -> str | None:
    if not uri:
        return uri
    normalized = unquote(uri).replace("\\", "/")
    for marker in ("mlruns/", "mlartifacts/"):
        idx = normalized.rfind(marker)
        if idx != -1:
            local_target = (store_dir.resolve() / normalized[idx:]).resolve()
            return local_target.as_uri()
    # Handle exact trailing marker like .../mlruns or .../mlartifacts
    for marker in ("/mlruns", "/mlartifacts"):
        if normalized.endswith(marker):
            local_target = (store_dir.resolve() / marker.lstrip("/")).resolve()
            return local_target.as_uri()
    return uri


def prepare_mlflow_ui_db(db_path: Path, store_dir: Path) -> Path:
    """Create a path-remapped copy (mlflow_local.db) for native MLflow UI on Windows."""
    if not db_path.is_file():
        raise FileNotFoundError(f"MLflow SQLite database not found: {db_path}")

    out_db = db_path.with_name(f"{db_path.stem}_local{db_path.suffix}")
    shutil.copy2(db_path, out_db)

    conn = sqlite3.connect(out_db)
    try:
        cur = conn.cursor()
        tables = {
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        targets = [
            ("experiments", "experiment_id", "artifact_location"),
            ("runs", "run_uuid", "artifact_uri"),
            ("logged_models", "model_id", "artifact_location"),
        ]
        updated = 0
        for table, pk_col, uri_col in targets:
            if table not in tables:
                continue
            cols = {row[1] for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}
            if pk_col not in cols or uri_col not in cols:
                continue
            rows = cur.execute(f"SELECT {pk_col}, {uri_col} FROM {table}").fetchall()
            for pk_val, old_uri in rows:
                new_uri = _remap_uri_string(old_uri, store_dir)
                if new_uri != old_uri:
                    cur.execute(
                        f"UPDATE {table} SET {uri_col} = ? WHERE {pk_col} = ?",
                        (new_uri, pk_val),
                    )
                    updated += 1
        conn.commit()
    finally:
        conn.close()

    print(f"Created local MLflow UI DB copy: {out_db} ({updated} URIs remapped)")
    print("Launch MLflow UI with:")
    print(f"  uv run --no-sync mlflow ui --backend-store-uri {_sqlite_uri(out_db)}")
    return out_db


def _sample_sort_key(path: Path) -> tuple[int, int, str]:
    stem = path.stem.lower()
    if "final" in stem:
        return (1, 0, stem)
    match = re.search(r"epoch_(\d+)", stem)
    if match:
        return (0, int(match.group(1)), stem)
    nums = re.findall(r"\d+", stem)
    if nums:
        return (0, int(nums[-1]), stem)
    return (0, 0, stem)


def _sample_label(path: Path) -> str:
    stem = path.stem
    if "final" in stem.lower():
        return "Final"
    match = re.search(r"epoch_(\d+)", stem, flags=re.IGNORECASE)
    if match:
        return f"Epoch {match.group(1)}"
    return stem


def _format_duration(start_ms: int | None, end_ms: int | None) -> str:
    if not start_ms or not end_ms or end_ms < start_ms:
        return "running / n/a"
    secs = int((end_ms - start_ms) / 1000)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _load_run_bundle(client: MlflowClient, run_id: str, store_dir: Path) -> dict:
    run = client.get_run(run_id)
    exp = client.get_experiment(run.info.experiment_id)
    params = dict(run.data.params)
    metric_keys = sorted(run.data.metrics.keys())
    histories = {}
    for key in metric_keys:
        hist = client.get_metric_history(run_id, key)
        hist.sort(key=lambda m: (m.step, m.timestamp))
        histories[key] = [(m.step, m.value) for m in hist]

    artifact_dir = resolve_artifact_dir(run.info.artifact_uri, store_dir, run_id)
    samples: list[Path] = []
    checkpoints: list[tuple[str, float]] = []
    config_text = ""

    if artifact_dir is not None:
        samples_dir = artifact_dir / "samples"
        if samples_dir.is_dir():
            samples = sorted(samples_dir.glob("*.png"), key=_sample_sort_key)

        ckpt_dir = artifact_dir / "checkpoints"
        if ckpt_dir.is_dir():
            for p in sorted(ckpt_dir.glob("*.pt")):
                checkpoints.append((p.name, p.stat().st_size / (1024 * 1024)))

        cfg_path = artifact_dir / "config" / "config.yaml"
        if cfg_path.is_file():
            config_text = cfg_path.read_text(encoding="utf-8", errors="replace")

    return {
        "run_id": run_id,
        "experiment": exp.name if exp else str(run.info.experiment_id),
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "duration": _format_duration(run.info.start_time, run.info.end_time),
        "params": params,
        "latest_metrics": dict(run.data.metrics),
        "histories": histories,
        "artifact_dir": artifact_dir,
        "samples": samples,
        "checkpoints": checkpoints,
        "config_text": config_text,
    }


def _short_label(bundle: dict) -> str:
    rid = bundle["run_id"][:8]
    exp = bundle["experiment"]
    rank = bundle["params"].get("model.asymflow") or ""
    rank_match = re.search(r"'rank':\s*(\d+)", rank)
    rank_suffix = f" r={rank_match.group(1)}" if rank_match else ""
    return f"{exp}{rank_suffix} ({rid})"


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_charts(bundles: list[dict]) -> list[tuple[str, str]]:
    """Render loss, subspace-split, and FID charts as base64 PNGs."""
    charts: list[tuple[str, str]] = []
    plt.style.use("dark_background")

    # 1. Main Training & Validation Loss
    has_main_loss = any(
        "avg_loss" in b["histories"] or "val_avg_loss" in b["histories"] for b in bundles
    )
    if has_main_loss:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        for b in bundles:
            label = _short_label(b) if len(bundles) > 1 else "train avg_loss"
            if "avg_loss" in b["histories"]:
                steps, vals = zip(*b["histories"]["avg_loss"])
                ax.plot(steps, vals, linewidth=1.8, label=label)
            if "val_avg_loss" in b["histories"]:
                v_steps, v_vals = zip(*b["histories"]["val_avg_loss"])
                v_label = f"{_short_label(b)} (val)" if len(bundles) > 1 else "val_avg_loss"
                ax.plot(v_steps, v_vals, linestyle="--", marker="o", markersize=4, label=v_label)
        ax.set_title("Training & Validation Loss", fontsize=11, pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.22)
        ax.legend(fontsize=8, framealpha=0.6)
        charts.append(("Training & Validation Loss", _fig_to_base64(fig)))

    # 2. AsymFlow Orthogonal Subspace Split (if present)
    has_split = any(
        "avg_loss_low_rank" in b["histories"] or "avg_loss_orth" in b["histories"]
        for b in bundles
    )
    if has_split:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        for b in bundles:
            prefix = f"{_short_label(b)} — " if len(bundles) > 1 else ""
            if "avg_loss_low_rank" in b["histories"]:
                steps, vals = zip(*b["histories"]["avg_loss_low_rank"])
                ax.plot(steps, vals, linewidth=1.7, label=f"{prefix}low_rank (velocity)")
            if "avg_loss_orth" in b["histories"]:
                steps, vals = zip(*b["histories"]["avg_loss_orth"])
                ax.plot(steps, vals, linewidth=1.7, linestyle="--", label=f"{prefix}orth (x0)")
        ax.set_title("AsymFlow Subspace Loss Split", fontsize=11, pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.22)
        ax.legend(fontsize=8, framealpha=0.6)
        charts.append(("AsymFlow Subspace Loss Split", _fig_to_base64(fig)))

    # 3. FID Score (if present)
    has_fid = any("val_fid" in b["histories"] for b in bundles)
    if has_fid:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#0d1117")
        for b in bundles:
            if "val_fid" in b["histories"]:
                steps, vals = zip(*b["histories"]["val_fid"])
                lbl = _short_label(b) if len(bundles) > 1 else f"val_fid (latest: {vals[-1]:.2f})"
                ax.plot(steps, vals, marker="o", linewidth=1.8, markersize=5, label=lbl)
                for st, vl in zip(steps, vals):
                    ax.annotate(
                        f"{vl:.2f}",
                        (st, vl),
                        textcoords="offset points",
                        xytext=(0, 7),
                        ha="center",
                        fontsize=8,
                    )
        ax.set_title("FID Score (lower is better)", fontsize=11, pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("FID")
        ax.grid(True, alpha=0.22)
        ax.legend(fontsize=8, framealpha=0.6)
        charts.append(("FID Score", _fig_to_base64(fig)))

    return charts


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_html_report(bundles: list[dict], db_path: Path) -> str:
    charts = _render_charts(bundles)
    title = (
        f"Run {bundles[0]['run_id'][:10]} — {bundles[0]['experiment']}"
        if len(bundles) == 1
        else f"Run Comparison ({len(bundles)} runs)"
    )

    # Summary cards per run
    summary_blocks = []
    for b in bundles:
        m = b["latest_metrics"]
        p = b["params"]
        started = (
            datetime.fromtimestamp(b["start_time"] / 1000).strftime("%Y-%m-%d %H:%M")
            if b["start_time"]
            else "n/a"
        )
        epochs_logged = len(b["histories"].get("avg_loss", []))
        best_fid = (
            min(v for _, v in b["histories"]["val_fid"])
            if "val_fid" in b["histories"]
            else None
        )
        chips = [
            ("Experiment", b["experiment"]),
            ("Status", b["status"]),
            ("Started", started),
            ("Duration", b["duration"]),
            ("Epochs Logged", str(epochs_logged)),
            ("Dataset", p.get("dataset.name", "n/a")),
            ("Model", p.get("model.name", "n/a")),
            ("Backbone", p.get("model.backbone_type", "n/a")),
            ("LR", p.get("training.lr", "n/a")),
        ]
        if "avg_loss" in m:
            chips.append(("Latest Loss", f"{m['avg_loss']:.4f}"))
        if "avg_loss_low_rank" in m:
            chips.append(("Low-Rank Loss", f"{m['avg_loss_low_rank']:.4f}"))
        if "avg_loss_orth" in m:
            chips.append(("Orth Loss", f"{m['avg_loss_orth']:.4f}"))
        if "val_avg_loss" in m:
            chips.append(("Val Loss", f"{m['val_avg_loss']:.4f}"))
        if best_fid is not None:
            chips.append(("Best / Latest FID", f"{best_fid:.2f} / {m['val_fid']:.2f}"))

        chips_html = "".join(
            f'<div class="chip"><span class="k">{html.escape(k)}</span>'
            f'<span class="v">{html.escape(str(v))}</span></div>'
            for k, v in chips
        )
        art_text = str(b["artifact_dir"]) if b["artifact_dir"] else "Not found in store_dir"
        summary_blocks.append(
            f'<section class="card">'
            f'<h2>{html.escape(b["experiment"])} <code>{html.escape(b["run_id"])}</code></h2>'
            f'<div class="meta">Artifacts: <code>{html.escape(art_text)}</code></div>'
            f'<div class="chips">{chips_html}</div>'
            f"</section>"
        )

    charts_html = "".join(
        f'<div class="chart-box"><img src="data:image/png;base64,{img}" alt="{html.escape(name)}" onclick="openZoom(this.src)" /></div>'
        for name, img in charts
    )

    galleries_html = []
    for b in bundles:
        if not b["samples"]:
            galleries_html.append(
                f'<section class="card"><h3>Samples — <code>{html.escape(b["run_id"][:10])}</code></h3>'
                f'<p class="muted">No sample PNGs found under artifacts/samples/.</p></section>'
            )
            continue
        items = []
        for img_path in b["samples"]:
            b64 = _encode_image(img_path)
            lbl = _sample_label(img_path)
            items.append(
                f'<figure class="sample-item">'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(lbl)}" onclick="openZoom(this.src)" />'
                f"<figcaption>{html.escape(lbl)}</figcaption>"
                f"</figure>"
            )
        galleries_html.append(
            f'<section class="card">'
            f'<h3>Sample Progression — {html.escape(_short_label(b))} ({len(b["samples"])} grids)</h3>'
            f'<div class="gallery">{"".join(items)}</div>'
            f"</section>"
        )

    details_html = []
    for b in bundles:
        ckpt_rows = "".join(
            f"<li><code>{html.escape(name)}</code> ({size_mb:.1f} MB)</li>"
            for name, size_mb in b["checkpoints"]
        ) or "<li class='muted'>No .pt checkpoints found</li>"
        cfg_block = (
            f"<pre>{html.escape(b['config_text'])}</pre>"
            if b["config_text"]
            else "<p class='muted'>config/config.yaml not found.</p>"
        )
        details_html.append(
            f'<section class="card">'
            f"<h3>Config &amp; Checkpoints — <code>{html.escape(b['run_id'][:10])}</code></h3>"
            f"<ul>{ckpt_rows}</ul>"
            f"<details><summary>Full config.yaml</summary>{cfg_block}</details>"
            f"</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; line-height: 1.5;
  }}
  header {{ margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
  .muted, .meta {{ color: #8b949e; font-size: 0.88rem; }}
  code {{ background: #21262d; padding: 2px 6px; border-radius: 5px; font-size: 0.86em; }}
  .card {{
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 18px; margin-bottom: 18px;
  }}
  .card h2, .card h3 {{ margin: 0 0 10px 0; font-size: 1.1rem; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }}
  .chip {{
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 8px 12px; min-width: 110px;
  }}
  .chip .k {{ display: block; font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.04em; }}
  .chip .v {{ display: block; font-size: 0.98rem; font-weight: 600; margin-top: 2px; }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-bottom: 18px; }}
  .chart-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 10px; text-align: center; }}
  .chart-box img {{ max-width: 100%; height: auto; cursor: zoom-in; border-radius: 6px; }}
  .gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px; }}
  .sample-item {{
    margin: 0; background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 8px; text-align: center;
  }}
  .sample-item img {{ width: 100%; image-rendering: pixelated; border-radius: 4px; cursor: zoom-in; }}
  .sample-item figcaption {{ margin-top: 6px; font-size: 0.86rem; color: #c9d1d9; font-weight: 500; }}
  details {{ margin-top: 12px; }}
  summary {{ cursor: pointer; color: #58a6ff; font-weight: 500; }}
  pre {{
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 12px; overflow-x: auto; font-size: 0.82rem;
  }}
  #lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88);
    justify-content: center; align-items: center; z-index: 999; cursor: zoom-out;
  }}
  #lightbox img {{ max-width: 92vw; max-height: 92vh; image-rendering: auto; border-radius: 8px; }}
</style>
</head>
<body>
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="muted">Source DB: <code>{html.escape(str(db_path.resolve()))}</code></div>
  </header>
  {"".join(summary_blocks)}
  <div class="charts">{charts_html}</div>
  {"".join(galleries_html)}
  {"".join(details_html)}
  <div id="lightbox" onclick="this.style.display='none'"><img id="lightbox-img" src="" alt="zoomed" /></div>
  <script>
    function openZoom(src) {{
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox').style.display = 'flex';
    }}
    document.addEventListener('keydown', (e) => {{
      if (e.key === 'Escape') document.getElementById('lightbox').style.display = 'none';
    }});
  </script>
</body>
</html>
"""


def list_runs(client: MlflowClient) -> None:
    exps = client.search_experiments()
    exp_map = {e.experiment_id: e.name for e in exps}
    exp_ids = [e.experiment_id for e in exps]
    if not exp_ids:
        print("No experiments found in database.")
        return

    runs = client.search_runs(experiment_ids=exp_ids, order_by=["start_time DESC"], max_results=50)
    if not runs:
        print("No runs found in database.")
        return

    header = f"{'RUN ID':<34} {'EXPERIMENT':<26} {'STATUS':<10} {'LOSS':>8} {'FID':>8} {'MODEL':<12}"
    print(header)
    print("-" * len(header))
    for r in runs:
        exp_name = exp_map.get(r.info.experiment_id, r.info.experiment_id)[:25]
        loss = r.data.metrics.get("avg_loss")
        fid = r.data.metrics.get("val_fid")
        loss_s = f"{loss:.4f}" if loss is not None else "-"
        fid_s = f"{fid:.2f}" if fid is not None else "-"
        model_s = r.data.params.get("model.name", "-")[:12]
        print(f"{r.info.run_id:<34} {exp_name:<26} {r.info.status:<10} {loss_s:>8} {fid_s:>8} {model_s:<12}")


def print_terminal_summary(bundle: dict) -> None:
    print("=" * 72)
    print(f"Run ID     : {bundle['run_id']}")
    print(f"Experiment : {bundle['experiment']} | Status: {bundle['status']} | Duration: {bundle['duration']}")
    p = bundle["params"]
    print(
        f"Setup      : dataset={p.get('dataset.name', '?')}, model={p.get('model.name', '?')}, "
        f"backbone={p.get('model.backbone_type', '?')}, lr={p.get('training.lr', '?')}"
    )
    m = bundle["latest_metrics"]
    epochs_logged = len(bundle["histories"].get("avg_loss", []))
    metrics_parts = [f"epochs={epochs_logged}"]
    for k in ("avg_loss", "avg_loss_low_rank", "avg_loss_orth", "val_avg_loss", "val_fid"):
        if k in m:
            fmt = f"{m[k]:.2f}" if k == "val_fid" else f"{m[k]:.4f}"
            metrics_parts.append(f"{k}={fmt}")
    print("Metrics    :", ", ".join(metrics_parts))
    print(f"Artifacts  : {bundle['artifact_dir'] or 'NOT FOUND'}")
    print(
        f"Saved      : {len(bundle['samples'])} sample grids, {len(bundle['checkpoints'])} checkpoints"
    )
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect local or Colab MLflow runs (separate DBs, auto Colab path remapping)."
    )
    parser.add_argument(
        "--store",
        type=str,
        default=".",
        help="Directory holding mlflow.db and mlruns/mlartifacts (e.g. '.' for local or 'colab_runs').",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional explicit path to SQLite DB (defaults to <store>/mlflow.db).",
    )
    parser.add_argument("--list", action="store_true", help="List recent runs in the selected store.")
    parser.add_argument(
        "--run-id",
        nargs="+",
        default=None,
        help="One or more MLflow Run IDs to inspect (use 'latest' for the most recent run).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output HTML path (defaults to output/reports/<run_id>.html).",
    )
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the HTML report in browser.")
    parser.add_argument(
        "--prepare-mlflow-ui",
        action="store_true",
        help="Write a path-remapped copy (mlflow_local.db) so native `mlflow ui` can display Colab artifacts.",
    )
    args = parser.parse_args()

    store_dir = Path(args.store).resolve()
    db_path = Path(args.db).resolve() if args.db else (store_dir / "mlflow.db")

    if args.prepare_mlflow_ui:
        prepare_mlflow_ui_db(db_path, store_dir)
        if not args.list and not args.run_id:
            return

    if not db_path.is_file():
        raise FileNotFoundError(
            f"MLflow SQLite DB not found at {db_path}. "
            f"Pass --store <dir> (e.g. --store colab_runs) or --db <path>."
        )

    client = MlflowClient(tracking_uri=_sqlite_uri(db_path))

    if args.list:
        list_runs(client)
        if not args.run_id:
            return

    if not args.run_id:
        parser.error("Provide --run-id <ID>, --list, or --prepare-mlflow-ui.")

    resolved_ids: list[str] = []
    for rid in args.run_id:
        if rid.lower() == "latest":
            exp_ids = [e.experiment_id for e in client.search_experiments()]
            latest = client.search_runs(experiment_ids=exp_ids, order_by=["start_time DESC"], max_results=1)
            if not latest:
                raise RuntimeError("No runs found in database for --run-id latest.")
            resolved_ids.append(latest[0].info.run_id)
        else:
            resolved_ids.append(rid)

    bundles = [_load_run_bundle(client, rid, store_dir) for rid in resolved_ids]
    for b in bundles:
        print_terminal_summary(b)

    if args.out:
        out_path = Path(args.out)
    else:
        name = (
            resolved_ids[0]
            if len(resolved_ids) == 1
            else "compare_" + "_".join(r[:8] for r in resolved_ids)
        )
        out_path = Path("output/reports") / f"{name}.html"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html_report(bundles, db_path), encoding="utf-8")
    print(f"Saved HTML report to {out_path.resolve()}")

    if not args.no_open:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
