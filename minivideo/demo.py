"""Train and replay two synthetic motion classes on CPU."""
import argparse
import json
from pathlib import Path

import torch

from . import VideoDiT, VideoVAE, flow_loss, sample, vae_loss
from .text import tokenize

TRAIN = ["向{}移动", "白色方块向{}滑行", "小方块往{}移动", "往{}滑行"]
HELD_OUT = "白色小方块往{}滑行"


def prompts(templates):
    return [template.format(direction) for template in templates for direction in "右左"]


def targets():
    right = torch.full((4, 8, 8), -1.0)
    for i in range(4):
        right[i, 3:5, 2*i:2*i+2] = 1
    return torch.stack([right, right.flip(0)])[:, None]


def prepare_latents(path, steps):
    vae = VideoVAE()
    data = targets()
    optimizer = torch.optim.AdamW(vae.parameters(), lr=0.003)
    for _ in range(steps):
        loss = vae_loss(data, *vae(data), weights=1 + 14 * (data > 0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        reconstruction, mean, _ = vae.eval()(data)
        mse = (reconstruction - data).square().mean()
        print(f"vae_mse={mse.item():.6f}")
        center = mean.mean()
        scale = mean.std().clamp_min(1e-6)
        torch.save({"vae": vae.state_dict(), "center": center, "scale": scale}, path)
        return (mean - center) / scale


def build_model(text, rope, latent):
    options = dict(shape=(2, 2, 4, 4), patch=2) if latent else {}
    return VideoDiT(classes=None if text else 2, rope=rope, **options)


def train(path, steps, text=False, rope=False, latent=False, vae_steps=500):
    data = prepare_latents(path.with_name("vae.pt"), vae_steps) if latent else targets()
    model = build_model(text, rope, latent)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    conditions = tokenize(prompts(TRAIN)) if text else torch.arange(2)
    for step in range(1, steps + 1):
        indices = torch.randint(len(conditions), (16,))
        loss = flow_loss(model, data[indices % 2], conditions[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == steps:
            print(f"step={step} loss={loss.item():.5f}")
    torch.save(model.state_dict(), path)


@torch.no_grad()
def preview(path, text=False, rope=False, latent=False):
    model = build_model(text, rope, latent)
    model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    torch.manual_seed(123)
    labels = torch.arange(2).repeat(32)
    noise = torch.randn(32, *model.shape).repeat_interleave(2, dim=0)
    conditions = tokenize(prompts([HELD_OUT]))[labels] if text else labels
    clips = sample(model.eval(), noise, conditions)
    if latent:
        state = torch.load(path / "vae.pt", weights_only=True)
        vae = VideoVAE().eval()
        vae.load_state_dict(state["vae"])
        clips = vae.decode(clips * state["scale"] + state["center"])
    clips = clips.clamp(-1, 1)
    mse = (clips - targets()[labels]).square().mean()
    correct = (clips > 0).eq(targets()[labels] > 0).flatten(1).all(1)
    print(f"clipped_mse={mse.item():.6f} exact_clips={correct.sum().item()}/64")
    pixels = ((clips[:2, 0] + 1) * 127.5).round().int().tolist()
    html = """<!doctype html><meta charset="utf-8"><title>MiniVideo</title>
<h2>向右　　　　　　向左</h2><canvas width="416" height="192"></canvas>
<script>
const clips = PIXELS;
const ctx = document.querySelector('canvas').getContext('2d');
let frame = 0;
function draw() {
  clips.forEach((clip, i) => clip[frame].forEach((row, y) => row.forEach((v,x) => {
    ctx.fillStyle = 'rgb(' + [v,v,v].join(',') + ')';
    ctx.fillRect(i*224+x*24,y*24,24,24);
  })));
  frame = (frame+1)%4;
}
draw();
setInterval(draw, 350);
</script>"""
    (path / "preview.html").write_text(html.replace("PIXELS", json.dumps(pixels)), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--rope", action="store_true", help="use 3D rotary positions")
    parser.add_argument("--latent", action="store_true", help="train and sample in VAE space")
    parser.add_argument("--vae-steps", type=int, default=500)
    args = parser.parse_args()
    if args.output is None:
        suffix = ("-text" if args.text else "") + ("-rope" if args.rope else "")
        if args.latent:
            suffix += "-latent"
        args.output = Path("outputs/minivideo" + suffix)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if not args.sample_only:
        if args.steps < 1 or (args.latent and args.vae_steps < 1):
            parser.error("training steps must be positive")
        args.output.mkdir(parents=True, exist_ok=True)
        train(args.output / "model.pt", args.steps, args.text, args.rope, args.latent, args.vae_steps)
    preview(args.output, args.text, args.rope, args.latent)
