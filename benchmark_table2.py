"""Measure Table 2 inference latency, throughput, and peak CUDA memory.

The benchmark uses the current model implementations with random weights. It
does not download pretrained weights or require a dataset. Run on the same GPU
and software environment for all settings before quoting results in a paper.
"""

import argparse
import csv
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from complexity_metrics import parameter_counts, estimate_forward_flops


SETTINGS = {
    1: ("vim_only", "both", "vim_small"),
    2: ("spatial_only", "both", "vim_small"),
    3: ("frequency_only", "both", "vim_small"),
    4: ("dual_spatial", "both", "vim_small"),
    5: ("dual_frequency", "both", "vim_small"),
    6: ("full_no_crossattn", "both", "vim_small"),
    7: ("full", "s2f", "vim_small"),
    8: ("full", "f2s", "vim_small"),
    9: ("full", "both", "resnet50"),
    10: ("full", "both", "deit3_small"),
    11: ("full", "both", "vim_small"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=int, nargs="+", default=list(SETTINGS))
    parser.add_argument("--device", default="cuda:0", help="CUDA recommended for ViM forward; parameter counting does not require CUDA")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-classes", type=int, default=47)
    parser.add_argument("--mobilevit-pretrained", type=Path,
                        help="Legacy option; unsupported now that Setting 10 uses DeiT3")
    parser.add_argument("--throughput-batch", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--profile-flops", action="store_true",
                        help="Estimate conv/linear/matmul FLOPs plus Mamba scan; excludes FFT and elementwise ops")
    parser.add_argument("--params-only", action="store_true", help="Count registered parameters without running forward")
    parser.add_argument("--complexity-only", action="store_true",
                        help="Count parameters and estimate forward FLOPs; skip latency and throughput benchmarks")
    parser.add_argument("--output", type=Path, default=Path("benchmark_table2_resnet50_deit3.csv"))
    return parser.parse_args()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_model(setting, num_classes, mobilevit_pretrained=None):
    mode, attention, backbone = SETTINGS[setting]
    from models.networkbase import DualBranchFusionNet

    model = DualBranchFusionNet(
        num_classes=num_classes, backbone=backbone, pretrained=False,
        vim_pretrained=None, mobilevit_pretrained=(
            str(mobilevit_pretrained) if setting == 10 and mobilevit_pretrained else None
        ), use_bfam=False,
        freeze_vim_layers=6 if backbone.startswith("vim") else 0,
        mode=mode, cross_attn_mode=attention, phase_mode="direct",
    )
    # The model constructor freezes only when loading a ViM checkpoint.
    # Match that requires_grad configuration even with random benchmark weights.
    if backbone.startswith("vim"):
        for module in [model.vim.patch_embed, *model.vim.layers[:6]]:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        model.vim.pos_embed.requires_grad_(False)
    return model.eval()


def forward_timing(model, x, device, warmup, iterations):
    # The project's Triton RMSNorm uses an autograd.Function that is not
    # compatible with inference tensors, even during evaluation.
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        synchronize(device)
        times = []
        for _ in range(iterations):
            synchronize(device)
            start = time.perf_counter()
            model(x)
            synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times), statistics.mean(times)


def throughput(model, x, device, warmup, iterations):
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(iterations):
            model(x)
        synchronize(device)
        elapsed = time.perf_counter() - start
    return x.shape[0] * iterations / elapsed


def benchmark(setting, args, device):
    mode, attention, backbone = SETTINGS[setting]
    model = build_model(setting, args.num_classes, args.mobilevit_pretrained).to(device)
    total_params, trainable_params = parameter_counts(model)
    base = {
        "setting": setting, "backbone": backbone, "mode": mode,
        "cross_attn_mode": attention,
        "params_total_m": round(total_params / 1e6, 6),
        "params_requires_grad_m": round(trainable_params / 1e6, 6),
    }
    if args.params_only:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return base
    spatial_shape = None
    frequency_shape = None

    def capture_shapes(_module, inputs):
        nonlocal spatial_shape, frequency_shape
        spatial_shape = list(inputs[0].shape)
        frequency_shape = list(inputs[1].shape)

    hook = model.cross_attention.register_forward_pre_hook(capture_shapes) if hasattr(model, "cross_attention") else None
    x1 = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    try:
        flop_parts = {}
        gflops = "NA"
        if args.profile_flops:
            flop_parts = estimate_forward_flops(model, x1)
            gflops = round(sum(flop_parts.values()), 6)
        if args.complexity_only:
            total_params, trainable_params = parameter_counts(model)
            return {
                **base,
                "params_total_m": round(total_params / 1e6, 6),
                "params_requires_grad_m": round(trainable_params / 1e6, 6),
                "gflops_partial_estimate": gflops,
                "gmacs_equivalent_partial_estimate": round(gflops / 2, 6),
                "gflops_standard_layers": flop_parts.get("standard_layers", "NA"),
                "gflops_mamba_estimate": flop_parts.get("mamba_estimate", "NA"),
                "gflops_functional_products": flop_parts.get("functional_products", "NA"),
                "spatial_feature_shape_batch1": spatial_shape or "NA",
                "frequency_feature_shape_batch1": frequency_shape or "NA",
            }
        # Peak memory includes the model, input, and forward activations at batch 1.
        with torch.no_grad():
            model(x1)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        latency_median, latency_mean = forward_timing(model, x1, device, args.warmup, args.iterations)
        peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
        spatial_shape_batch1 = spatial_shape
        frequency_shape_batch1 = frequency_shape
        xb = torch.randn(args.throughput_batch, 3, args.image_size, args.image_size, device=device)
        images_per_second = throughput(model, xb, device, args.warmup, args.iterations)
        result = {
            **base,
            "gflops_partial_estimate": gflops,
            "gflops_standard_layers": flop_parts.get("standard_layers", "NA"),
            "gflops_mamba_estimate": flop_parts.get("mamba_estimate", "NA"),
            "gflops_functional_products": flop_parts.get("functional_products", "NA"),
            "latency_ms_median_batch1": round(latency_median, 3),
            "latency_ms_mean_batch1": round(latency_mean, 3),
            "throughput_images_per_s": round(images_per_second, 2),
            "peak_gpu_memory_mib_batch1": round(peak_mb, 2) if peak_mb is not None else "NA",
            "spatial_feature_shape_batch1": spatial_shape_batch1 or "NA",
            "frequency_feature_shape_batch1": frequency_shape_batch1 or "NA",
        }
        return result
    finally:
        if hook is not None:
            hook.remove()
        del model, x1
        if "xb" in locals():
            del xb
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    args = parse_args()
    if args.params_only and args.complexity_only:
        raise SystemExit("Choose either --params-only or --complexity-only")
    if args.complexity_only:
        args.profile_flops = True
    unknown = sorted(set(args.settings) - set(SETTINGS))
    if unknown:
        raise SystemExit(f"Unknown settings: {unknown}")
    if min(args.image_size, args.num_classes, args.throughput_batch, args.iterations) < 1 or args.warmup < 0:
        raise SystemExit("Sizes, classes, batch size, and iterations must be positive; warmup must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run on a GPU machine, or use --device cpu for a smoke test.")
    if args.mobilevit_pretrained:
        raise SystemExit("Setting 10 is DeiT3-S/16; remove --mobilevit-pretrained")

    metadata = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU",
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "image_size": args.image_size,
        "num_classes": args.num_classes,
        "throughput_batch": args.throughput_batch,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "profile_flops": args.profile_flops,
        "params_only": args.params_only,
        "complexity_only": args.complexity_only,
        "benchmark_version": 4,
        "parameter_definition": "All unique registered parameters; requires_grad count is not evidence of effective backbone fine-tuning",
        "flops_definition": "Partial estimate: convolution, linear and matmul (MAC x 2), Mamba fast-path projections and conventional scan estimate; excludes FFT, normalization, activations, softmax and general elementwise operations",
        "precision": "float32",
        "weights": "random initialization; no pretrained weights or dataset required",
        "mobilevit_pretrained": str(args.mobilevit_pretrained.resolve()) if args.mobilevit_pretrained else None,
        "memory_definition": "max_memory_allocated at batch 1, model + input + forward",
        "setting_implementations": {
            str(setting): {"mode": mode, "cross_attn_mode": attention, "backbone": backbone}
            for setting, (mode, attention, backbone) in SETTINGS.items()
        },
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    if metadata_path.exists():
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous_metadata != metadata:
            raise SystemExit(
                f"Existing {args.output} uses different benchmark settings. "
                "Choose a new --output path or remove the old CSV and metadata file."
            )
    elif args.output.exists():
        raise SystemExit("Existing CSV has no metadata; choose a new --output path.")

    rows = []
    if args.output.exists():
        with args.output.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        print(f"Resuming {args.output}: {len(rows)} setting(s) already saved.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    completed = {int(row["setting"]) for row in rows}
    for setting in args.settings:
        if setting in completed:
            print(f"Skipping saved Setting {setting}.", flush=True)
            continue
        print(f"Benchmarking Setting {setting}...", flush=True)
        row = benchmark(setting, args, device)
        rows.append(row)
        print(row, flush=True)
        temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
        with temporary_output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary_output.replace(args.output)
        completed.add(setting)
        print(f"Saved progress: {args.output}", flush=True)

    print(f"Results: {args.output}; protocol: {metadata_path}")


if __name__ == "__main__":
    main()
