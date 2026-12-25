"""The camera above the tote: colour, depth with sensor noise, and the true outlines for scoring only."""

from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image

from tote_picking.cell.scene import PICTURE, VISIBLE, Cell

DEPTH_NOISE = 0.0015  # metres, typical for a depth camera at one metre
SMALLEST = 150  # visible pixels below which an item does not count as visible


@dataclass
class View:
    image: Image.Image
    points: np.ndarray  # height x width x 3, metres in the world frame


class Camera:
    def __init__(self, cell: Cell, name: str = "above"):
        self.cell = cell
        self.name = name
        self.renderer = mujoco.Renderer(cell.model, *PICTURE)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[[0, VISIBLE]] = 1
        height, width = PICTURE
        camera = cell.model.camera(name)
        focal = height / 2 / np.tan(np.radians(camera.fovy[0]) / 2)
        y, x = np.mgrid[:height, :width]
        self.rays = np.stack(
            [(x + 0.5 - width / 2) / focal, -(y + 0.5 - height / 2) / focal, -np.ones(PICTURE)], axis=-1
        )

    def picture(self) -> Image.Image:
        self.renderer.update_scene(self.cell.data, self.name, self.option)
        return Image.fromarray(self.renderer.render())

    def look(self, rng: np.random.Generator) -> View:
        image = self.picture()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        depth += rng.normal(0, DEPTH_NOISE, depth.shape)
        data = self.cell.data.camera(self.name)
        points = (self.rays * depth[..., None]) @ data.xmat.reshape(3, 3).T + data.xpos
        return View(image, points)

    def true_outlines(self) -> dict[int, np.ndarray]:
        """Visible part of each item. Never shown to the robot, except in the run that knows the answer."""
        self.renderer.update_scene(self.cell.data, self.name, self.option)
        self.renderer.enable_segmentation_rendering()
        ids = self.renderer.render()[..., 0].copy()
        self.renderer.disable_segmentation_rendering()
        geoms = {k: self.cell.model.geom(f"seen{k}").id for k in range(len(self.cell.items))}
        outlines = {k: ids == geom for k, geom in geoms.items()}
        return {k: mask for k, mask in outlines.items() if mask.sum() >= SMALLEST}

    def close(self) -> None:
        self.renderer.close()
