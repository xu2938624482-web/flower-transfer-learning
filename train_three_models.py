from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "matplotlib"))
(ROOT / "cache" / "torch").mkdir(parents=True, exist_ok=True)
(ROOT / "cache" / "matplotlib").mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import (
    AlexNet_Weights,
    ConvNeXt_Tiny_Weights,
    Swin_T_Weights,
    alexnet,
    convnext_tiny,
    swin_t,
)


DEFAULT_DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
LOG_PATH = RESULTS / "train.log"
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen-backbone flower classification comparison")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["alexnet", "convnext_tiny", "swin_t"],
        choices=["alexnet", "convnext_tiny", "swin_t"],
    )
    return parser.parse_args()


def append_log(message: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(message, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, val_transform


def build_model(name: str, num_classes: int = 5) -> tuple[nn.Module, nn.Module]:
    if name == "alexnet":
        model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        head = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, num_classes),
        )
        model.classifier = head
    elif name == "convnext_tiny":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        in_features = model.classifier[2].in_features
        head = nn.Linear(in_features, num_classes)
        model.classifier[2] = head
    elif name == "swin_t":
        model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        in_features = model.head.in_features
        head = nn.Linear(in_features, num_classes)
        model.head = head
    else:
        raise ValueError(f"Unknown model: {name}")
    for param in head.parameters():
        param.requires_grad = True
    return model, head


def confusion_matrix_from_logits(logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> np.ndarray:
    preds = logits.argmax(dim=1)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(labels.detach().cpu().numpy(), preds.detach().cpu().numpy()):
        matrix[int(truth), int(pred)] += 1
    return matrix


def run_train_epoch(
    model: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    head.train()
    total_loss = 0.0
    correct = 0
    seen = 0
    start = time.perf_counter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    torch.cuda.synchronize()
    return {
        "loss": total_loss / seen,
        "accuracy": correct / seen,
        "seconds": time.perf_counter() - start,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    matrix = np.zeros((5, 5), dtype=np.int64)
    start = time.perf_counter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
        matrix += confusion_matrix_from_logits(logits, labels)
    torch.cuda.synchronize()
    return (
        {
            "loss": total_loss / seen,
            "accuracy": correct / seen,
            "seconds": time.perf_counter() - start,
        },
        matrix,
    )


def write_history(path: Path, history: list[dict[str, float]]) -> None:
    fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "train_seconds",
        "val_seconds",
        "epoch_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def write_confusion(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([name, *row.tolist()])


def per_class_accuracy(matrix: np.ndarray) -> dict[str, float]:
    row_totals = matrix.sum(axis=1)
    return {
        name: float(matrix[i, i] / row_totals[i])
        for i, name in enumerate(CLASS_NAMES)
    }


def model_label(name: str) -> str:
    return {
        "alexnet": "AlexNet",
        "convnext_tiny": "ConvNeXt-Tiny",
        "swin_t": "Swin-T",
    }[name]


def run_one(
    model_name: str,
    seed: int,
    args: argparse.Namespace,
    train_dataset,
    val_dataset,
    device: torch.device,
) -> dict:
    run_dir = RUNS / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        append_log(f"[SKIP] {model_label(model_name)} seed={seed} already complete")
        return data

    append_log(f"[START] model={model_label(model_name)} seed={seed}")
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed + 1000),
    )

    model, head = build_model(model_name)
    model.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    history: list[dict[str, float]] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_matrix = None
    best_state = None
    run_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_train_epoch(model, head, train_loader, optimizer, criterion, device)
        val_metrics, matrix = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "train_seconds": train_metrics["seconds"],
            "val_seconds": val_metrics["seconds"],
            "epoch_seconds": train_metrics["seconds"] + val_metrics["seconds"],
        }
        history.append(row)
        write_history(run_dir / "history.csv", history)
        if row["val_accuracy"] > best_accuracy:
            best_accuracy = row["val_accuracy"]
            best_epoch = epoch
            best_matrix = matrix.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            torch.save(
                {
                    "model_name": model_name,
                    "seed": seed,
                    "epoch": best_epoch,
                    "head_state_dict": best_state,
                    "class_names": CLASS_NAMES,
                    "val_accuracy": best_accuracy,
                },
                run_dir / "best_head.pt",
            )
        append_log(
            f"[{model_label(model_name)} seed={seed}] "
            f"epoch={epoch:02d}/{args.epochs} "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} "
            f"best={best_accuracy:.4f} epoch_time={row['epoch_seconds']:.1f}s"
        )

    if best_state is not None:
        head.load_state_dict(best_state)
    final_val, final_matrix = evaluate(model, val_loader, criterion, device)
    write_confusion(run_dir / "best_confusion_matrix.csv", final_matrix)
    class_acc = per_class_accuracy(final_matrix)
    metrics = {
        "model": model_name,
        "model_label": model_label(model_name),
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_accuracy": float(best_accuracy),
        "best_val_loss": float(min(h["val_loss"] for h in history if h["epoch"] <= best_epoch)),
        "final_val_accuracy": float(final_val["accuracy"]),
        "per_class_accuracy": class_acc,
        "total_seconds": float(time.perf_counter() - run_start),
        "history": history,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    append_log(
        f"[DONE] model={model_label(model_name)} seed={seed} "
        f"best_epoch={best_epoch} best_val_acc={best_accuracy:.4f} "
        f"elapsed={metrics['total_seconds']:.1f}s"
    )
    return metrics


def aggregate_and_plot(results: list[dict]) -> None:
    model_order = ["alexnet", "convnext_tiny", "swin_t"]
    colors = {"alexnet": "#1f77b4", "convnext_tiny": "#d62728", "swin_t": "#2ca02c"}

    result_fields = [
        "model",
        "model_label",
        "seed",
        "best_epoch",
        "best_val_accuracy",
        "best_val_loss",
        "final_val_accuracy",
        "trainable_params",
        "total_params",
        "total_seconds",
    ]
    with (RESULTS / "all_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_fields)
        writer.writeheader()
        for item in results:
            writer.writerow({key: item[key] for key in result_fields})

    summary_rows = []
    for model_name in model_order:
        group = [item for item in results if item["model"] == model_name]
        accs = np.array([item["best_val_accuracy"] for item in group])
        summary_rows.append(
            {
                "model": model_name,
                "model_label": model_label(model_name),
                "seeds": len(group),
                "accuracy_mean": float(accs.mean()),
                "accuracy_std": float(accs.std(ddof=1)),
                "accuracy_min": float(accs.min()),
                "accuracy_max": float(accs.max()),
                "trainable_params": group[0]["trainable_params"],
                "total_params": group[0]["total_params"],
            }
        )

    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    per_class_rows = []
    for row in summary_rows:
        group = [item for item in results if item["model"] == row["model"]]
        for cls in CLASS_NAMES:
            values = np.array([item["per_class_accuracy"][cls] for item in group])
            per_class_rows.append(
                {
                    "model": row["model_label"],
                    "class": cls,
                    "accuracy_mean": float(values.mean()),
                    "accuracy_std": float(values.std(ddof=1)),
                }
            )
    with (RESULTS / "per_class_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_class_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_class_rows)

    plt.figure(figsize=(9, 5))
    for model_name in model_order:
        group = [item for item in results if item["model"] == model_name]
        epochs = np.arange(1, len(group[0]["history"]) + 1)
        values = np.array([[h["val_accuracy"] for h in item["history"]] for item in group])
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1)
        plt.plot(epochs, mean, marker="o", label=model_label(model_name), color=colors[model_name])
        plt.fill_between(epochs, mean - std, mean + std, alpha=0.15, color=colors[model_name])
    plt.xlabel("训练轮次")
    plt.ylabel("验证准确率")
    plt.title("三种子验证准确率")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "validation_accuracy_mean_std.png", dpi=220)
    plt.close()

    plt.figure(figsize=(9, 5))
    for model_name in model_order:
        group = [item for item in results if item["model"] == model_name]
        epochs = np.arange(1, len(group[0]["history"]) + 1)
        values = np.array([[h["val_loss"] for h in item["history"]] for item in group])
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1)
        plt.plot(epochs, mean, marker="o", label=model_label(model_name), color=colors[model_name])
        plt.fill_between(epochs, mean - std, mean + std, alpha=0.15, color=colors[model_name])
    plt.xlabel("训练轮次")
    plt.ylabel("验证损失")
    plt.title("三种子验证损失")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "validation_loss_mean_std.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 5))
    labels = [row["model_label"] for row in summary_rows]
    means = [row["accuracy_mean"] * 100 for row in summary_rows]
    errors = [row["accuracy_std"] * 100 for row in summary_rows]
    bars = plt.bar(labels, means, yerr=errors, capsize=8, color=[colors[m] for m in model_order])
    for bar, mean in zip(bars, means):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{mean:.2f}%", ha="center")
    plt.ylabel("最佳验证准确率（%）")
    plt.ylim(0, 100)
    plt.title("三种子均值与标准差")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison_mean_std.png", dpi=220)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, model_name in zip(axes, model_order):
        group = [item for item in results if item["model"] == model_name]
        matrices = []
        for item in group:
            path = RUNS / model_name / f"seed_{item['seed']}" / "best_confusion_matrix.csv"
            with path.open("r", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))[1:]
            matrices.append(np.array([[int(v) for v in row[1:]] for row in rows], dtype=float))
        matrix = np.mean(matrices, axis=0)
        percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
        image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(5), CLASS_NAMES, rotation=35, ha="right")
        ax.set_yticks(range(5), CLASS_NAMES)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        mean_accuracy = np.mean([item["best_val_accuracy"] for item in group]) * 100
        ax.set_title(f"{model_label(model_name)}（平均准确率 {mean_accuracy:.2f}%）")
        for i in range(5):
            for j in range(5):
                ax.text(
                    j,
                    i,
                    f"{percent[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if percent[i, j] >= 50 else "#243447",
                )
    fig.colorbar(image, ax=axes, shrink=0.74, label="按真实类别归一化后的比例（%）")
    fig.savefig(RESULTS / "mean_confusion_matrices.png", dpi=220)
    plt.close(fig)

    with (RESULTS / "summary.txt").open("w", encoding="utf-8") as handle:
        handle.write("10-epoch frozen-backbone comparison, seeds 42/43/44\n\n")
        for row in summary_rows:
            handle.write(
                f"{row['model_label']}: "
                f"{row['accuracy_mean'] * 100:.2f}% ± {row['accuracy_std'] * 100:.2f}% "
                f"(min {row['accuracy_min'] * 100:.2f}, max {row['accuracy_max'] * 100:.2f})\n"
            )


def main() -> None:
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        LOG_PATH.write_text("", encoding="utf-8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    append_log(f"[ENV] torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
    append_log(
        f"[CONFIG] epochs={args.epochs} batch_size={args.batch_size} workers={args.workers} "
        f"lr={args.lr} seeds={args.seeds} models={args.models}"
    )

    train_transform, val_transform = make_transforms()
    train_dataset = datasets.ImageFolder(args.data_dir / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(args.data_dir / "val", transform=val_transform)
    if train_dataset.classes != CLASS_NAMES or val_dataset.classes != CLASS_NAMES:
        raise RuntimeError(f"Unexpected classes: train={train_dataset.classes}, val={val_dataset.classes}")
    append_log(f"[DATA] train={len(train_dataset)} val={len(val_dataset)} classes={CLASS_NAMES}")

    results = []
    total_start = time.perf_counter()
    for model_name in args.models:
        for seed in args.seeds:
            results.append(run_one(model_name, seed, args, train_dataset, val_dataset, device))
            torch.cuda.empty_cache()
    results.sort(key=lambda x: (args.models.index(x["model"]), args.seeds.index(x["seed"])))
    aggregate_and_plot(results)
    append_log(f"[ALL DONE] total_wall_time={time.perf_counter() - total_start:.1f}s")


if __name__ == "__main__":
    main()
