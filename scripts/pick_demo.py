"""Film the arm emptying one tote: the cell on the left, what the model sees on the right."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from tote_picking.cell import scene
from tote_picking.cell.agent import Agent
from tote_picking.cell.camera import Camera, View
from tote_picking.cell.grasps import Grasp, Rules
from tote_picking.cell.planners import OBJECT, from_model
from tote_picking.cell.robot import Robot
from tote_picking.perception.models import RFDETRSegmenter

FRAME = (400, 480)
SPEEDUP = 4
FPS = 10
COLORS = 256
DRAWN = 0.4  # outlines the model is less sure about are not drawn


class Film:
    """Takes a frame every few simulation steps, with the latest outlines beside it."""

    def __init__(self, cell: scene.Cell, model: RFDETRSegmenter):
        self.cell, self.model = cell, model
        self.renderer = mujoco.Renderer(cell.model, *FRAME)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 0, 1, 0, 0, 0]
        self.view = mujoco.MjvCamera()
        self.view.lookat[:], self.view.distance = [0.42, 0.3, 0.3], 2.1
        self.view.azimuth, self.view.elevation = 140, -28
        self.every = round(SPEEDUP / FPS / cell.model.opt.timestep)
        self.steps = 0
        self.seen = Image.new("RGB", (440, FRAME[0]))
        self.frames: list[Image.Image] = []

    def plan(self, view: View) -> list[Grasp]:
        grasps = from_model(self.model, Rules())(view)
        found = self.model(view.image, DRAWN)
        masks = found.masks[found.labels == OBJECT]
        pixels, rng = np.asarray(view.image, dtype=float).copy(), np.random.default_rng(3)
        for mask in masks:
            pixels[mask] = 0.45 * pixels[mask] + 0.55 * rng.integers(0, 256, 3)
        picture = Image.fromarray(pixels.astype(np.uint8))
        if grasps:
            camera = self.cell.data.camera("above")
            x, y, z = (grasps[0].position - camera.xpos) @ camera.xmat.reshape(3, 3)
            focal = picture.height / 2 / np.tan(np.radians(self.cell.model.camera("above").fovy[0]) / 2)
            centre = np.array([picture.width / 2 - focal * x / z, picture.height / 2 + focal * y / z])
            draw = ImageDraw.Draw(picture)
            draw.ellipse([*(centre - 26), *(centre + 26)], outline="white", width=9)
            draw.ellipse([*(centre - 20), *(centre + 20)], outline="black", width=4)
        height = round(picture.height * self.seen.width / picture.width)
        scaled = picture.resize((self.seen.width, height))
        self.seen.paste((18, 18, 20), (0, 0, *self.seen.size))
        self.seen.paste(scaled, (0, (self.seen.height - height) // 2))
        return grasps

    def step(self) -> None:
        self.steps += 1
        if self.steps % self.every == 0:
            light = self.cell.model.vis.headlight  # brighter for the film only, not for the model
            before = light.ambient.copy()
            light.ambient[:] = 0.6
            self.renderer.update_scene(self.cell.data, self.view, self.option)
            light.ambient[:] = before
            self.frames.append(Image.fromarray(np.hstack([self.renderer.render(), np.asarray(self.seen)])))

    def save(self, out: Path) -> None:
        self.renderer.close()
        # One palette for all frames, or the colours flicker.
        sample = Image.fromarray(
            np.vstack([np.asarray(f) for f in self.frames[:: len(self.frames) // 6 + 1]])
        )
        palette = sample.quantize(COLORS, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(
            out, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, optimize=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--items", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/medium-full/checkpoint_best_total.pth"))
    parser.add_argument("--resolution", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--out", type=Path, default=Path("docs/picking.gif"))
    args = parser.parse_args()

    args.out.parent.mkdir(exist_ok=True)
    cell = scene.build(args.seed, args.items)
    robot, camera = Robot(cell), Camera(cell)
    robot.wait(4)
    film = Film(
        cell,
        RFDETRSegmenter("medium", args.checkpoint, *([tuple(args.resolution)] if args.resolution else [])),
    )
    robot.on_step = film.step
    print(Agent(robot, camera, film.plan, args.seed, Rules()).run(args.attempts))
    film.save(args.out)
