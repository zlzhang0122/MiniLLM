"""Train and replay two synthetic motion classes on CPU."""
import argparse
import json
from pathlib import Path

import torch

from . import VideoDiT, flow_loss, sample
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


def train(path, steps, text=False, rope=False):
    model = VideoDiT(classes=None if text else 2, rope=rope)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    data = targets()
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


def preview(path, text=False, rope=False):
    model = VideoDiT(classes=None if text else 2, rope=rope)
    model.load_state_dict(torch.load(path / "model.pt", weights_only=True))
    torch.manual_seed(123)
    labels = torch.arange(2).repeat(32)
    noise = torch.randn(32, *model.shape).repeat_interleave(2, dim=0)
    conditions = tokenize(prompts([HELD_OUT]))[labels] if text else labels
    clips = sample(model.eval(), noise, conditions).clamp(-1, 1)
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
    args = parser.parse_args()
    if args.output is None:
        suffix = ("-text" if args.text else "") + ("-rope" if args.rope else "")
        args.output = Path("outputs/minivideo" + suffix)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if not args.sample_only:
        if args.steps < 1:
            parser.error("--steps must be positive")
        args.output.mkdir(parents=True, exist_ok=True)
        train(args.output / "model.pt", args.steps, args.text, args.rope)
    preview(args.output, args.text, args.rope)
