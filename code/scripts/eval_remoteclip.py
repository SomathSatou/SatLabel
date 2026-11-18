#!/usr/bin/env python3
"""RemoteCLIP zero-shot evaluation on the BigEarthNet v2 test split.

Scores are cosine similarities between CLIP image features and the 19
class text prompts (``a satellite image of {class}``), rescaled to [0, 1]
for the F-metrics. No training: zero-cost quality floor.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from satlabel.eval.metrics import compute_multilabel_metrics
from satlabel.eval.results_log import (
    append_resultats_csv,
    count_params_m,
    peak_vram_gb,
    reset_peak_vram,
)
from satlabel.paths import data_dir, results_csv

PROMPT_TEMPLATE = "a satellite image of {}"
RGB_BANDS = ("B04", "B03", "B02")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def unnormalize_rgb(images: torch.Tensor, dataset_cls) -> torch.Tensor:
    stats = dataset_cls.normalization_stats
    means = torch.tensor([stats["means"][b] for b in RGB_BANDS],
                         dtype=images.dtype, device=images.device)
    stds = torch.tensor([stats["stds"][b] for b in RGB_BANDS],
                        dtype=images.dtype, device=images.device)
    return images * stds[None, :, None, None] + means[None, :, None, None]


def clip_preprocess(images: torch.Tensor, stats_src, size: int) -> torch.Tensor:
    """Stacked normalized [N,3,H,W] -> CLIP-ready [N,3,224,224] float tensor."""
    raw = unnormalize_rgb(images, stats_src)
    x = (raw / 3000.0).clamp(0.0, 1.0)
    x = F.interpolate(x, size=(size, size), mode="bicubic",
                      align_corners=False, antialias=True)
    mean = torch.tensor(CLIP_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(CLIP_STD, device=x.device)[:, None, None]
    return (x - mean) / std


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    import open_clip
    from geobench_v2.datasets import GeoBenchBENV2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    arch = cfg["model"]["arch"]
    pretrained = cfg["model"]["pretrained"]
    if cfg["model"].get("hf_repo"):
        from huggingface_hub import hf_hub_download

        pretrained = hf_hub_download(
            cfg["model"]["hf_repo"], cfg["model"]["hf_file"]
        )
    model, _, _ = open_clip.create_model_and_transforms(
        arch, pretrained=pretrained
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(arch)

    label_names = list(GeoBenchBENV2.label_names)
    prompts = [PROMPT_TEMPLATE.format(name.lower()) for name in label_names]
    with torch.no_grad():
        text_feats = model.encode_text(tokenizer(prompts).to(device))
        text_feats = F.normalize(text_feats, dim=-1)

    root = Path(cfg["data"].get("root") or data_dir() / "benv2")
    ds = GeoBenchBENV2(
        root=root, split="test", band_order={"s2": list(RGB_BANDS)},
        return_stacked_image=True,
    )
    loader = DataLoader(ds, batch_size=cfg["data"].get("eval_batch_size", 256),
                        num_workers=cfg["data"].get("num_workers", 4))

    reset_peak_vram()
    scores_all, targets_all = [], []
    n, t0 = 0, time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16,
                                         enabled=device == "cuda"):
        img_size = getattr(model.visual, "image_size", 224)
        if isinstance(img_size, (tuple, list)):
            img_size = img_size[0]
        for batch in loader:
            x = clip_preprocess(batch["image"].to(device), GeoBenchBENV2,
                                size=img_size)
            img_feats = F.normalize(model.encode_image(x), dim=-1)
            scores_all.append((img_feats @ text_feats.T).float().cpu())
            targets_all.append(batch["label"])
            n += x.shape[0]
    infer_s = time.perf_counter() - t0
    imgs_par_s = n / infer_s

    scores = torch.cat(scores_all)
    targets = torch.cat(targets_all)
    metrics = compute_multilabel_metrics(
        (scores + 1.0) / 2.0, targets, num_classes=len(label_names)
    )
    print("test metrics:", {k: round(v, 4) for k, v in metrics.items()})
    print(f"inference: {imgs_par_s:.0f} img/s, params: {count_params_m(model):.1f}M")

    append_resultats_csv(
        results_csv(),
        methode=cfg["run"]["methode"],
        famille="foundation",
        dataset="BigEarthNetV2",
        subset=cfg["run"]["subset"],
        metriques_qualite=metrics,
        params_M=count_params_m(model),
        vram_Go=peak_vram_gb(),
        tps_train_min=0,
        imgs_par_s=imgs_par_s,
        heures_prep=cfg["run"].get("heures_prep", 0),
        env=cfg["run"]["env"],
        notes=cfg["run"]["notes"],
    )
    print(f"row appended -> {results_csv()}")


if __name__ == "__main__":
    main()
