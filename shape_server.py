"""Run Shap-E locally and write OBJ files outside Flask's static directory."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
from generation_artifacts import MAX_OBJ_BYTES, OBJTooLarge
from generation_defaults import DEFAULT_KARRAS_STEPS, DEFAULT_SEED
from generation_export import save_obj
from generation_process import GPU_JOB_NAME, GPUSlotBusy, WindowsJob, gpu_slot
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.diffusion.sample import sample_latents
from shap_e.models.download import load_config, load_model
from shap_e.util.notebooks import decode_latent_mesh

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "output"
CACHE = PROJECT / "shap_e_model_cache"
MIB = 1024 ** 2


def sample_text(prompt, steps, seed, device):
    torch.manual_seed(seed)
    model = load_model("text300M", device=device, cache_dir=str(CACHE))
    diffusion = diffusion_from_config(load_config("diffusion", cache_dir=str(CACHE)))
    latents = sample_latents(
        batch_size=1,
        model=model,
        diffusion=diffusion,
        guidance_scale=8.5,
        model_kwargs={"texts": [prompt]},
        progress=False,
        clip_denoised=True,
        use_fp16=True,
        use_karras=True,
        karras_steps=steps,
        sigma_min=1e-3,
        sigma_max=85,
        s_churn=0,
    )
    return latents[0].detach()


def decode_mesh(latent, device):
    transmitter = load_model("transmitter", device=device, cache_dir=str(CACHE))
    return decode_latent_mesh(transmitter, latent).tri_mesh()


def run_generation(prompt, steps, seed, target, device, *, max_obj_bytes=MAX_OBJ_BYTES):
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    start_rss = peak_rss
    stop = Event()

    def track_rss():
        nonlocal peak_rss
        while not stop.wait(0.05):
            peak_rss = max(peak_rss, process.memory_info().rss)

    torch.cuda.reset_peak_memory_stats(device)
    samples = Thread(target=track_rss)
    samples.start()
    start = perf_counter()
    try:
        with torch.inference_mode():
            latent = sample_text(prompt, steps, seed, device)
            torch.cuda.synchronize(device)
            sampled = perf_counter()
            # The text model went out of scope. Return its cached VRAM before decoding.
            torch.cuda.empty_cache()
            mesh = decode_mesh(latent, device)
            torch.cuda.synchronize(device)
        decoded = perf_counter()
        vertices, faces = save_obj(mesh, target, max_obj_bytes=max_obj_bytes)
        elapsed = perf_counter() - start
    finally:
        stop.set()
        samples.join()
    return {
        "file": str(target),
        "seed": seed,
        "batch_size": 1,
        "steps": steps,
        "seconds": round(elapsed, 2),
        "text_seconds": round(sampled - start, 2),
        "mesh_seconds": round(decoded - sampled, 2),
        "rss_start_mib": round(start_rss / MIB),
        "rss_peak_mib": round(peak_rss / MIB),
        "cuda_allocated_peak_mib": round(torch.cuda.max_memory_allocated(device) / MIB),
        "cuda_reserved_peak_mib": round(torch.cuda.max_memory_reserved(device) / MIB),
        "bytes": target.stat().st_size,
        "vertices": vertices,
        "faces": faces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--name", default="shap-e", help="OBJ basename, without extension")
    parser.add_argument("--steps", type=int, default=DEFAULT_KARRAS_STEPS,
                        help="Karras sampling steps (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--repeat", type=int, default=1, help="Generate once per consecutive seed")
    args = parser.parse_args()
    if not args.prompt.strip() or len(args.prompt) > 500 or args.steps < 2 or args.repeat < 1:
        parser.error("Provide a prompt of 1–500 characters, at least two steps and a positive repeat count")
    if not args.name or not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.name):
        parser.error("Use ASCII letters, digits, underscores or hyphens in the OBJ basename")
    try:
        with gpu_slot(PROJECT), WindowsJob(GPU_JOB_NAME) if os.name == "nt" else nullcontext():
            generate_cli(args, parser)
    except GPUSlotBusy:
        parser.error("A generation worker or Shap-E CLI already holds the GPU slot.")
    except OBJTooLarge as error:
        parser.error(str(error))


def generate_cli(args, parser):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    OUTPUT.mkdir(exist_ok=True)
    if OUTPUT.resolve().is_relative_to((PROJECT / "static").resolve()):
        raise SystemExit("The output directory must be outside Flask static files")
    # Upstream CLIP resolves its default weights directory from the working directory.
    os.chdir(PROJECT)
    device = torch.device("cuda:0")
    torch.empty(1, device=device)
    torch.cuda.empty_cache()
    for run in range(args.repeat):
        seed = args.seed + run
        target = OUTPUT / f"{args.name}-{seed}.obj"
        if target.exists():
            parser.error(f"File already exists: {target}")
        result = run_generation(args.prompt, args.steps, seed, target, device)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
