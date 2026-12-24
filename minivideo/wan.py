"""Local Diffusers Wan 2.1 T2V cache and inference commands."""
import argparse
from pathlib import Path

import torch
from diffusers import WanPipeline

from .data import VideoDataset, cache_pairs


def encode_video(vae, video):
    z = vae.encode(video.to(device=vae.device, dtype=vae.dtype)).latent_dist.mode()
    mean = z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = z.new_tensor(vae.config.latents_std).view_as(mean)
    return (z - mean) / std


def prepare(pipe, dataset, output, model):
    def encode_text(caption):
        return pipe.encode_prompt(prompt=caption, max_sequence_length=512, do_classifier_free_guidance=False)[0]

    cache_pairs(dataset, output, lambda x: encode_video(pipe.vae, x), encode_text, model)


def write_mp4(path, frames, fps):
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.bit_rate = 4_000_000
        for rgb in frames:
            pixels = (rgb.clip(0, 1) * 255).round().astype("uint8")
            out.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        out.mux(stream.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--prompt")
    parser.add_argument("--bucket", action="append", default=[], help="repeat HEIGHTxWIDTH for caching")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.height, args.width, args.frames, args.fps, args.steps) < 1 or (
        args.height % 16 or args.width % 16 or args.frames % 4 != 1
    ):
        parser.error("positive sizes required, spatial multiples of 16 and 4k+1 frames")
    if args.manifest and args.adapter:
        parser.error("--adapter is for generation only")
    buckets = []
    for value in args.bucket:
        dims = value.split("x")
        if len(dims) != 2 or not all(x.isdecimal() and int(x) > 0 and int(x) % 16 == 0 for x in dims):
            parser.error("bucket requires HEIGHTxWIDTH in multiples of 16")
        buckets.append(tuple(map(int, dims)))
    if buckets and not args.manifest:
        parser.error("--bucket requires --manifest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = args.model.resolve(strict=True)
    options = {"transformer": None} if args.manifest else {}
    pipe = WanPipeline.from_pretrained(str(model), local_files_only=True, torch_dtype=dtype, **options)
    pipe.vae.to(dtype=torch.float32)
    pipe.to(device)
    if args.manifest:
        dataset = VideoDataset(args.manifest, args.frames, args.fps, args.height, args.width, buckets)
        prepare(pipe, dataset, args.output, model)
    else:
        if args.adapter:
            from peft import PeftModel
            adapter = PeftModel.from_pretrained(pipe.transformer, str(args.adapter.resolve(strict=True)))
            pipe.transformer = adapter.merge_and_unload().eval()
        frames = pipe(prompt=args.prompt, height=args.height, width=args.width,
                      num_frames=args.frames, num_inference_steps=args.steps,
                      generator=torch.Generator().manual_seed(args.seed), output_type="np").frames[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_mp4(args.output, frames, args.fps)


if __name__ == "__main__":
    main()
