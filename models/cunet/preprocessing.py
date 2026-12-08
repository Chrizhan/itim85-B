
import numpy as np
import torch

from PIL import Image, ImageOps


class PenPaperPreprocessor:

    def __init__(
        self,
        image_size=512,
        pen_scale_fraction=0.40,
        device="cpu"
    ):
        self.image_size = image_size
        self.pen_scale_fraction = pen_scale_fraction
        self.device = device

    def load_paper(self, paper_input):
        if isinstance(paper_input, Image.Image):
            paper = paper_input.copy()
        else:
            paper = Image.open(paper_input)

        paper = ImageOps.exif_transpose(paper).convert("RGB")
        paper = paper.resize(
            (self.image_size, self.image_size),
            Image.Resampling.LANCZOS
        )

        return paper

    def load_pen(self, pen_input):
        if isinstance(pen_input, Image.Image):
            pen = pen_input.copy()
        else:
            pen = Image.open(pen_input)

        pen = pen.convert("RGBA")

        alpha = pen.getchannel("A")
        bbox = alpha.getbbox()

        if bbox is None:
            raise ValueError("Pen image has no visible pixels.")

        pen = pen.crop(bbox)

        max_size = int(
            self.image_size * self.pen_scale_fraction
        )

        scale = max_size / max(pen.size)

        new_size = (
            max(1, round(pen.width * scale)),
            max(1, round(pen.height * scale))
        )

        return pen.resize(
            new_size,
            Image.Resampling.LANCZOS
        )

    def prepare_condition(self, paper, pen, position=None):
        if position is None:
            x = (self.image_size - pen.width) // 2
            y = (self.image_size - pen.height) // 2
        else:
            x, y = position

        if (
            x < 0 or y < 0
            or x + pen.width > self.image_size
            or y + pen.height > self.image_size
        ):
            raise ValueError("Pen position exceeds canvas boundaries.")

        pen_layer = Image.new(
            "RGB",
            (self.image_size, self.image_size),
            (0, 0, 0)
        )

        alpha_layer = Image.new(
            "L",
            (self.image_size, self.image_size),
            0
        )

        pen_layer.paste(
            pen.convert("RGB"),
            (x, y),
            pen.getchannel("A")
        )

        alpha_layer.paste(
            pen.getchannel("A"),
            (x, y)
        )

        # Provisional [0, 1] normalization.
        paper_tensor = torch.from_numpy(
            np.asarray(paper).copy()
        ).float().permute(2, 0, 1) / 255.0

        pen_tensor = torch.from_numpy(
            np.asarray(pen_layer).copy()
        ).float().permute(2, 0, 1) / 255.0

        alpha_tensor = torch.from_numpy(
            np.asarray(alpha_layer).copy()
        ).float().unsqueeze(0) / 255.0

        condition = torch.cat(
            [paper_tensor, pen_tensor, alpha_tensor],
            dim=0
        ).unsqueeze(0).to(self.device)

        return condition, (x, y), pen, pen_layer, alpha_layer
