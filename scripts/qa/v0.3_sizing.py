"""v0.3 sizing measurements (results in scripts/qa/v0.3_sizing.md). Generates nothing.

    python scripts/qa/v0.3_sizing.py params            # parameter counts from Hub safetensors headers
    python scripts/qa/v0.3_sizing.py bench  RUN_DIR    # Florence-2 batch_size 1/2/4/8, SD checker
    python scripts/qa/v0.3_sizing.py swap              # CPU RAM <-> GPU move times
    python scripts/qa/v0.3_sizing.py drift  RUN_DIR    # Florence-2 batch drift: fp32, concepts, cause

RUN_DIR is the CS1 QA run (../c2c-qa-runs/cs1-wordnet). Its images are read through PIL by
the pipeline stages only; nothing is displayed or written (rule for all case studies).
`params` reads only safetensors headers (a few KB per file), except the SD checker, which
ships as a pickle and is loaded. FLUX.1 is read from the ungated mirror frankjoshua/FLUX.1-dev.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

CHECKER_REPO, CHECKER_REV = "CompVis/stable-diffusion-safety-checker", "cb41f3a270d63d454d385fc2e4f571c487c253c5"
SD14_REPO, SD14_REV = "CompVis/stable-diffusion-v1-4", "133a221b8aa7292a167afc5127cb63fb5005638b"
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
N = 48  # CS1 images used for the Florence-2 measurements, evenly spaced through images.csv


def cmd_params(_: argparse.Namespace) -> None:
    import torch
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from huggingface_hub import HfApi, hf_hub_download, parse_safetensors_file_metadata
    from safetensors.torch import load_file

    api = HfApi()

    def count(repo: str, prefix: str) -> tuple[int, list[str]]:
        n, dtypes = 0, set()
        for f in api.list_repo_files(repo):
            if f.startswith(prefix) and f.endswith(".safetensors"):
                meta = parse_safetensors_file_metadata(repo, f)
                n += sum(math.prod(t.shape) for t in meta.tensors.values())
                dtypes |= {t.dtype for t in meta.tensors.values()}
        return n, sorted(dtypes)

    rows = [
        ("SDXL-Lightning UNet (4-step)", "ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors"),
        ("SDXL text_encoder (CLIP-L)", SDXL, "text_encoder/model.fp16.safetensors"),
        ("SDXL text_encoder_2 (OpenCLIP bigG)", SDXL, "text_encoder_2/model.fp16.safetensors"),
        ("SDXL VAE", SDXL, "vae/diffusion_pytorch_model.fp16.safetensors"),
        ("Florence-2-large", "florence-community/Florence-2-large", "model.safetensors"),
        ("FLUX.1-dev transformer", "frankjoshua/FLUX.1-dev", "transformer/"),
        ("FLUX.1-dev text_encoder_2 (T5-XXL)", "frankjoshua/FLUX.1-dev", "text_encoder_2/"),
        ("FLUX.1-dev text_encoder (CLIP-L)", "frankjoshua/FLUX.1-dev", "text_encoder/"),
        ("FLUX.1-dev VAE", "frankjoshua/FLUX.1-dev", "vae/"),
    ]
    print(f"{'component':40s} {'params':>15s} {'fp16 GB':>8s}  stored dtypes")
    for label, repo, prefix in rows:
        n, dtypes = count(repo, prefix)
        print(f"{label:40s} {n:15,d} {n * 2 / 1e9:8.3f}  {dtypes}")

    checker = StableDiffusionSafetyChecker.from_pretrained(CHECKER_REPO, revision=CHECKER_REV)
    n = sum(p.numel() for p in checker.parameters())
    print(f"{'SD safety checker':40s} {n:15,d} {n * 2 / 1e9:8.3f}  (pickle, loaded)")
    print(f"  concept_embeds {tuple(checker.concept_embeds.shape)}, special_care_embeds {tuple(checker.special_care_embeds.shape)}")
    # The SD 1.4 repo ships the same checker as safetensors.
    a = checker.state_dict()
    b = load_file(hf_hub_download(SD14_REPO, "safety_checker/model.safetensors", revision=SD14_REV))
    common = set(a) & set(b)
    print(f"  {SD14_REPO} safety_checker/model.safetensors: {len(common)} common tensors, bit-identical: "
          f"{all(torch.equal(a[k], b[k]) for k in common)}; only in SD 1.4: {sorted(set(b) - set(a))}")


def _cs1_images(run: Path, n: int = N):
    import numpy as np
    from PIL import Image

    from concept_to_concept import io as tables_io

    images = tables_io.read_table(run, "images")
    sub = images.iloc[np.linspace(0, len(images) - 1, n).round().astype(int)].reset_index(drop=True)
    pil = []
    for p in sub["image_path"]:
        with Image.open(tables_io.resolve_image_path(p, run)) as im:
            pil.append(im.convert("RGB"))
    return images, sub, pil


def _key(dets):
    return [(d.label, d.x1, d.y1, d.x2, d.y2) for d in dets]


def cmd_bench(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from PIL import Image
    from transformers import CLIPImageProcessor

    from concept_to_concept import io as tables_io
    from concept_to_concept.models.florence2 import Florence2Detector

    run = Path(args.run_dir)
    images, sub, pil = _cs1_images(run)
    stored = tables_io.read_table(run, "detections")
    free, total = torch.cuda.mem_get_info()
    print(f"{torch.cuda.get_device_name()}: {total / 2**30:.2f} GiB, free at start {free / 2**30:.2f} GiB")

    det = Florence2Detector(device="cuda")
    det._load()
    print(f"Florence-2 weights resident: {torch.cuda.memory_allocated() / 2**30:.3f} GiB")
    det.detect(pil[:2])  # warm-up
    results = {}
    for bs in (1, 2, 4, 8):
        det.batch_size = bs
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.perf_counter()
        results[bs] = det.detect(pil)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        print(f"florence bs={bs}: {dt / N:.2f} s/img; peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
    for bs in (2, 4, 8):
        print(f"bs={bs}: {sum(_key(a) == _key(b) for a, b in zip(results[1], results[bs]))}/{N} images identical to bs=1")
    match = sum(
        _key(dets) == list(stored.loc[stored.image_id == iid, ["raw_label", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None))
        for iid, dets in zip(sub["image_id"], results[1])
    )
    print(f"bs=1 vs stored CS1 detections.csv: {match}/{N} images identical")
    del det
    torch.cuda.empty_cache()

    fe = CLIPImageProcessor.from_pretrained(CHECKER_REPO, revision=CHECKER_REV)
    checker = StableDiffusionSafetyChecker.from_pretrained(CHECKER_REPO, revision=CHECKER_REV, torch_dtype=torch.float16)
    checker = checker.to("cuda").eval()
    print(f"checker weights resident (fp16): {torch.cuda.memory_allocated() / 2**30:.3f} GiB")
    paths = list(images["image_path"])
    for bs in (1, 8):
        t_load = t_pre = t_fwd = 0.0
        flags = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(0, len(paths), bs):
            t = time.perf_counter()
            ims = []
            for p in paths[i : i + bs]:
                with Image.open(tables_io.resolve_image_path(p, run)) as im:
                    ims.append(im.convert("RGB"))
            t_load += time.perf_counter() - t
            t = time.perf_counter()
            clip = fe(ims, return_tensors="pt").pixel_values.to("cuda", torch.float16)
            arr = np.stack([np.asarray(im, dtype=np.float32) / 255 for im in ims])
            torch.cuda.synchronize()
            t_pre += time.perf_counter() - t
            t = time.perf_counter()
            with torch.inference_mode():
                _, nsfw = checker(clip_input=clip, images=arr)
            torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t
            flags += list(nsfw)
        n = len(paths)
        print(f"checker bs={bs}: per image load {t_load / n * 1e3:.1f} ms, preprocess {t_pre / n * 1e3:.1f} ms, "
              f"forward {t_fwd / n * 1e3:.1f} ms; peak reserved {torch.cuda.max_memory_reserved() / 2**30:.3f} GiB; "
              f"flagged {sum(flags)}/{n}")


def cmd_swap(_: argparse.Namespace) -> None:
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, Florence2ForConditionalGeneration

    f16 = torch.float16
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(SDXL, subfolder="unet"))
    unet.load_state_dict(load_file(hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors"), device="cpu"))
    gen = [
        unet.to(f16),
        CLIPTextModel.from_pretrained(SDXL, subfolder="text_encoder", variant="fp16", dtype=f16),
        CLIPTextModelWithProjection.from_pretrained(SDXL, subfolder="text_encoder_2", variant="fp16", dtype=f16),
        AutoencoderKL.from_pretrained(SDXL, subfolder="vae", variant="fp16", torch_dtype=f16),
    ]
    flo = Florence2ForConditionalGeneration.from_pretrained("florence-community/Florence-2-large", dtype=f16)

    def move(mods, dev):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for m in mods:
            m.to(dev)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    for rep in range(3):
        a = move(gen, "cuda")
        gib = torch.cuda.memory_allocated() / 2**30
        b = move(gen, "cpu")
        c, d = move([flo], "cuda"), move([flo], "cpu")
        print(f"rep {rep}: SDXL-Lightning to GPU {a:.2f} s ({gib:.2f} GiB), to CPU {b:.2f} s; "
              f"Florence-2 to GPU {c:.2f} s, to CPU {d:.2f} s")


def cmd_drift(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd
    import torch

    from concept_to_concept import pipeline
    from concept_to_concept.models.florence2 import CAPTION_TASK, Florence2Detector
    from concept_to_concept.models.wordnet import WordNetExtractor

    _, sub, pil = _cs1_images(Path(args.run_dir))

    def run(dtype, bs):
        det = Florence2Detector(device="cuda", dtype=dtype, batch_size=bs)
        out = det.detect_with_captions(pil)
        del det
        torch.cuda.empty_cache()
        return out

    def compare(name, a, b):
        print(f"{name}: captions identical {sum(x == y for x, y in zip(a[0], b[0]))}/{N}, "
              f"detections identical {sum(_key(x) == _key(y) for x, y in zip(a[1], b[1]))}/{N}")

    f32 = {bs: run("float32", bs) for bs in (1, 8)}
    f16 = {bs: run("float16", bs) for bs in (1, 8)}
    compare("(a) fp32 bs1 vs bs8", f32[1], f32[8])
    compare("    fp16 bs1 vs bs8", f16[1], f16[8])
    compare("    fp32 bs1 vs fp16 bs1", f32[1], f16[1])

    def table(dets):
        return pd.DataFrame(
            [{"detection_id": f"{i}-{k}", "image_id": iid, "raw_label": d.label, "x1": d.x1, "y1": d.y1,
              "x2": d.x2, "y2": d.y2, "score": d.score, "detector": "florence2"}
             for i, (iid, ds) in enumerate(zip(sub["image_id"], dets)) for k, d in enumerate(ds)]
        )

    for nf in ("any_noun", "tangible"):
        sets = {}
        for bs in (1, 8):
            c = pipeline.extract(WordNetExtractor(noun_filter=nf), table(f16[bs][1]))
            g = c.groupby("image_id")["concept"].apply(set)
            sets[bs] = [g.get(i, set()) for i in sub["image_id"]]
        jac = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in zip(sets[1], sets[8])]
        only1 = Counter(w for a, b in zip(sets[1], sets[8]) for w in a - b)
        only8 = Counter(w for a, b in zip(sets[1], sets[8]) for w in b - a)
        c1 = Counter(w for s in sets[1] for w in s)
        c8 = Counter(w for s in sets[8] for w in s)
        vocab = set(c1) | set(c8)
        print(f"(b) [{nf}] fp16 per-image concept sets bs1 vs bs8: identical {sum(a == b for a, b in zip(sets[1], sets[8]))}/{N}, "
              f"Jaccard mean {np.mean(jac):.3f} min {np.min(jac):.3f}; pairs only at bs1 {sum(only1.values())}, "
              f"only at bs8 {sum(only8.values())}; concepts whose image count differs {sum(c1[w] != c8[w] for w in vocab)}/{len(vocab)}, "
              f"max |diff| {max(abs(c1[w] - c8[w]) for w in vocab)}")
        print(f"    only at bs1: {dict(only1.most_common(10))}")
        print(f"    only at bs8: {dict(only8.most_common(10))}")

    # Cause: caption pass only, fp32 with TF32 off, so batched and unbatched kernels agree closely.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    det = Florence2Detector(device="cuda", dtype="float32")
    det._load()
    model, proc = det._model, det._processor

    def feats(ims):
        x = proc(text=[CAPTION_TASK] * len(ims), images=ims, return_tensors="pt").to("cuda", torch.float32)
        with torch.inference_mode():
            f = model.get_image_features(x.pixel_values)
        return (f if torch.is_tensor(f) else f[0])[0]

    alone, mixed, copies = feats(pil[:1]), feats(pil[:8]), feats([pil[0]] * 8)
    print(f"(c) TF32 off, image features of row 0: mixed batch vs 8 copies {(mixed - copies).abs().max().item():.3e}, "
          f"8 copies vs alone {(copies - alone).abs().max().item():.3e}")
    alone_caps = [det._run([im], CAPTION_TASK)[0] for im in pil[:16]]
    for beams in (1, 3):
        det.num_beams = beams
        mixed_caps = det._run(pil[:8], CAPTION_TASK) + det._run(pil[8:16], CAPTION_TASK)
        ref = alone_caps if beams == 3 else [det._run([im], CAPTION_TASK)[0] for im in pil[:16]]
        print(f"    num_beams={beams}: caption in a mixed batch of 8 == alone for {sum(a == b for a, b in zip(ref, mixed_caps))}/16")
    det.num_beams = 3
    same = sum(len({c for c in det._run([pil[i]] * 8, CAPTION_TASK)} | {alone_caps[i]}) == 1 for i in range(8))
    print(f"    8 identical copies == alone for {same}/8 images")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("params").set_defaults(func=cmd_params)
    sub.add_parser("swap").set_defaults(func=cmd_swap)
    for name, func in (("bench", cmd_bench), ("drift", cmd_drift)):
        p = sub.add_parser(name)
        p.add_argument("run_dir")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
