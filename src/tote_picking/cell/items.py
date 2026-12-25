"""Random warehouse items: cartons, padded bags, cans and bottles, each with its own printed surface."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TEXTURE = 256  # pixels along one side
GRID = 9  # points along one side of a face
KINDS = ("carton", "bag", "can", "bottle")
SHARES = (0.45, 0.3, 0.13, 0.12)
DENSITY = {
    "carton": 250.0,
    "bag": 220.0,
    "can": 600.0,
    "bottle": 700.0,
}  # kg per cubic metre,

Color = tuple[int, int, int]


@dataclass
class Mesh:
    vertices: np.ndarray
    texcoords: np.ndarray
    faces: np.ndarray


@dataclass
class Item:
    kind: str
    half_size: np.ndarray  # metres, half of the bounding box
    mass: float
    mesh: Mesh
    texture: np.ndarray  # height x width x 3
    seal: float  # share of the full vacuum that its surface holds


def grid_faces(rows: int, columns: int, start: int = 0) -> np.ndarray:
    a = start + np.arange((rows - 1) * columns).reshape(rows - 1, columns)[:, :-1].ravel()
    return np.concatenate(
        [np.stack([a, a + columns, a + 1], 1), np.stack([a + 1, a + columns, a + columns + 1], 1)]
    )


def rounded_box(half_size: np.ndarray, softness: float) -> Mesh:
    """A box whose edges get rounder with `softness`: 0.06 looks like a carton, 0.5 like a padded bag."""
    t = np.linspace(-1, 1, GRID)
    t = np.sign(t) * np.abs(t) ** 0.6  # more points near the edges
    u, v = np.meshgrid(t, t, indexing="ij")
    vertices, texcoords, faces = [], [], []
    for face in range(6):
        axis, sign = face // 2, 1 - 2 * (face % 2)
        p = np.empty((GRID * GRID, 3))
        p[:, axis] = sign
        p[:, (axis + 1) % 3], p[:, (axis + 2) % 3] = u.ravel(), sign * v.ravel()
        power = 2 / softness
        p /= (np.abs(p) ** power).sum(1, keepdims=True) ** (1 / power)
        faces.append(grid_faces(GRID, GRID, len(vertices) * GRID * GRID))
        vertices.append(p * half_size)
        # Each face has its own third or half of the texture.
        column, row = face // 2, face % 2
        uv = np.stack([(u.ravel() + 1) / 2, (v.ravel() + 1) / 2], 1) * 0.96 + 0.02
        texcoords.append((uv + [column, row]) / [3, 2])
    return Mesh(np.concatenate(vertices), np.concatenate(texcoords), np.concatenate(faces))


def lathe(profile: np.ndarray, sides: int = 28) -> Mesh:
    """Turns a line of (radius, height) points around the z axis."""
    angle = np.linspace(0, 2 * np.pi, sides + 1)
    radius, height = profile[:, 0, None], profile[:, 1, None]
    vertices = np.stack(
        [radius * np.cos(angle), radius * np.sin(angle), np.broadcast_to(height, (len(profile), sides + 1))],
        axis=-1,
    )
    along = np.linspace(0, 1, len(profile))[:, None]
    texcoords = np.stack(np.broadcast_arrays(angle / (2 * np.pi), along), axis=-1)
    faces = grid_faces(len(profile), sides + 1)[:, ::-1]
    return Mesh(vertices.reshape(-1, 3), texcoords.reshape(-1, 2), faces)


def can_profile(radius: float, half: float) -> np.ndarray:
    r, h = radius, half
    return np.array([[1e-4, -h], [0.9 * r, -h], [r, -0.95 * h], [r, 0.95 * h], [0.9 * r, h], [1e-4, h]])


def bottle_profile(radius: float, half: float) -> np.ndarray:
    r, h = radius, half
    return np.array(
        [[1e-4, -h], [0.92 * r, -h], [r, -0.95 * h], [r, 0.35 * h], [0.8 * r, 0.55 * h], [0.45 * r, 0.65 * h],
         [0.45 * r, 0.97 * h], [0.4 * r, h], [1e-4, h]]
    )  # fmt: skip


def print_label(draw: ImageDraw.ImageDraw, x: int, y: int, rng: np.random.Generator) -> None:
    """A white label with a barcode and one line of text."""
    draw.rectangle([x, y, x + 54, y + 34], fill=(245, 245, 242))
    bar = 5
    while bar < 48:
        thickness = int(rng.integers(1, 3))
        draw.rectangle([x + bar, y + 5, x + bar + thickness - 1, y + 22], fill=0)
        bar += thickness + int(rng.integers(1, 4))
    draw.rectangle([x + 5, y + 26, x + 40, y + 28], fill=(60, 60, 60))


def print_face(
    draw: ImageDraw.ImageDraw, x0: int, y0: int, size: tuple[int, int], ink: Color, rng: np.random.Generator
) -> None:
    """One side of a package: blocks of colour, lines of text and sometimes a label."""
    width, height = size
    accent = tuple(int(c) for c in rng.integers(0, 256, 3))
    for _ in range(rng.integers(0, 3)):
        a, b = np.sort(rng.integers(4, width - 4, 2)), np.sort(rng.integers(4, height - 4, 2))
        draw.rectangle([x0 + a[0], y0 + b[0], x0 + a[1], y0 + b[1]], fill=accent)
    x, y = rng.integers(6, width // 2), rng.integers(6, height // 2)
    for line in range(rng.integers(2, 7)):
        left, top = x0 + x, y0 + y + 7 * line
        draw.rectangle([left, top, left + rng.integers(15, width // 2), top + 2], fill=ink)
    if rng.random() < 0.5:
        print_label(draw, x0 + rng.integers(4, width - 60), y0 + rng.integers(4, height - 40), rng)


def print_surface(kind: str, rng: np.random.Generator) -> np.ndarray:
    """The whole package, three by two sides in one picture. Bags get creases."""
    if kind == "carton" and rng.random() < 0.4:
        base = np.array([176, 137, 98]) + rng.integers(-18, 18, 3)  # brown cardboard
    else:
        base = rng.integers(20, 236, 3)
    ink = (20, 20, 20) if base.sum() > 380 else (235, 235, 235)
    image = Image.new("RGB", (TEXTURE * 3 // 2, TEXTURE), tuple(int(c) for c in base))
    draw = ImageDraw.Draw(image)
    width, height = image.size
    side = (width // 3, height // 2)
    for column in range(3):
        for row in range(2):
            print_face(draw, column * side[0], row * side[1], side, ink, rng)
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(0.4)), dtype=float)
    if kind == "bag":
        creases = Image.fromarray(rng.integers(0, 256, (height // 12, width // 12), dtype=np.uint8))
        creases = np.asarray(creases.resize((width, height), Image.Resampling.BICUBIC), dtype=float)
        pixels *= 0.75 + 0.5 * creases[..., None] / 255
    pixels += rng.normal(0, 3, pixels.shape)
    return np.clip(pixels, 0, 255).astype(np.uint8)


def random_item(rng: np.random.Generator) -> Item:
    kind = str(rng.choice(KINDS, p=SHARES))
    if kind == "carton":
        half = np.sort(rng.uniform([0.021, 0.03, 0.045], [0.045, 0.065, 0.1]))[::-1]
        mesh, fill = rounded_box(half, 0.06), 1.0
    elif kind == "bag":
        half = np.array([rng.uniform(0.07, 0.12), rng.uniform(0.05, 0.085), rng.uniform(0.01, 0.025)])
        mesh, fill = rounded_box(half, 0.5), 0.7
    else:
        radius = rng.uniform(0.028, 0.042)
        length = rng.uniform(0.045, 0.065) if kind == "can" else rng.uniform(0.075, 0.11)
        half = np.array([radius, radius, length])
        profile = can_profile if kind == "can" else bottle_profile
        mesh, fill = lathe(profile(radius, length)), 0.7
    mass = float(np.clip(8 * half.prod() * fill * DENSITY[kind], 0.04, 1.2))
    # One surface in eight leaks, such as fabric or a wrinkled bag: the cup grips weakly or not at all.
    seal = float(rng.uniform(0.0, 0.35)) if rng.random() < 0.125 else float(rng.uniform(0.75, 1.0))
    return Item(kind, half, mass, mesh, print_surface(kind, rng), seal)
