from PIL import Image, ImageFilter
import numpy as np


def compose_pen_on_paper(
    paper,
    pen,
    position,
    shadow_offset=(4, 6),
    shadow_blur=5,
    shadow_opacity=0.30
):
    paper = paper.convert("RGBA")
    pen = pen.convert("RGBA")

    x, y = position

    # Create soft shadow from pen transparency
    alpha = pen.getchannel("A")

    shadow = Image.new("RGBA", pen.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.point(
        lambda value: int(value * shadow_opacity)
    ))

    shadow = shadow.filter(
        ImageFilter.GaussianBlur(shadow_blur)
    )

    shadow_layer = Image.new("RGBA", paper.size, (0, 0, 0, 0))

    shadow_layer.alpha_composite(
        shadow,
        (x + shadow_offset[0], y + shadow_offset[1])
    )

    result = Image.alpha_composite(paper, shadow_layer)

    # Composite original pen
    pen_layer = Image.new("RGBA", paper.size, (0, 0, 0, 0))
    pen_layer.alpha_composite(pen, (x, y))

    result = Image.alpha_composite(result, pen_layer)

    return result.convert("RGB")
