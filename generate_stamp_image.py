from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np
import math


def load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_background(width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(20260306)
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.full((height, width, 3), 236.0, dtype=np.float32)

    grad = (yy / height) * 9.0 + (xx / width) * 4.0
    base += grad[..., None]

    grain = rng.normal(0, 1.7, size=(height, width, 1))
    base += grain

    light_center = np.array([width * 0.08, height * 0.15], dtype=np.float32)
    d_light = np.sqrt((xx - light_center[0]) ** 2 + (yy - light_center[1]) ** 2)
    beam = 32.0 * np.exp(-(d_light / 200.0) ** 2)
    base += beam[..., None]

    p1 = np.array([width * 0.02, height * 0.18], dtype=np.float32)
    p2 = np.array([width * 0.70, height * 0.52], dtype=np.float32)
    v = p2 - p1
    n = np.sqrt(v[0] ** 2 + v[1] ** 2)
    dist1 = np.abs((xx - p1[0]) * v[1] - (yy - p1[1]) * v[0]) / n
    s1 = np.exp(-((dist1 - 18.0) / 12.0) ** 2) * 20.0
    base -= s1[..., None]

    p3 = np.array([width * 0.00, height * 0.36], dtype=np.float32)
    p4 = np.array([width * 0.76, height * 0.67], dtype=np.float32)
    v2 = p4 - p3
    n2 = np.sqrt(v2[0] ** 2 + v2[1] ** 2)
    dist2 = np.abs((xx - p3[0]) * v2[1] - (yy - p3[1]) * v2[0]) / n2
    s2 = np.exp(-((dist2 - 15.0) / 10.0) ** 2) * 14.0
    base -= s2[..., None]

    base = np.clip(base, 0, 255).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")


def draw_centered_text(
    canvas: Image.Image,
    text: str,
    y: int,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
) -> None:
    drawer = ImageDraw.Draw(canvas)
    box = drawer.textbbox((0, 0), text=text, font=font)
    w = box[2] - box[0]
    x = (canvas.width - w) // 2
    drawer.text((x, y), text=text, fill=color, font=font)


def char_mask(char: str, size: int, scale: int, stroke_px: int) -> Image.Image:
    font = load_font(size)
    tmp = Image.new("L", (1200, 1200), 0)
    d = ImageDraw.Draw(tmp)
    b = d.textbbox((0, 0), text=char, font=font)
    w = b[2] - b[0]
    h = b[3] - b[1]
    x = (tmp.width - w) // 2 - b[0]
    y = (tmp.height - h) // 2 - b[1]
    d.text((x, y), text=char, fill=255, font=font, stroke_width=stroke_px, stroke_fill=255)
    bbox = tmp.getbbox()
    cropped = tmp.crop(bbox)
    target = int(190 * scale)
    ratio = min(target / cropped.width, target / cropped.height)
    nw = max(1, int(cropped.width * ratio))
    nh = max(1, int(cropped.height * ratio))
    return cropped.resize((nw, nh), Image.Resampling.LANCZOS)


def create_stamp(size: int = 138) -> Image.Image:
    scale = 6
    s = size * scale
    red = (189, 33, 29)
    mask = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(mask)

    margin = int(0.075 * s)
    outer_w = int(0.095 * s)
    d.ellipse((margin, margin, s - margin, s - margin), outline=255, width=outer_w)
    d.ellipse(
        (
            margin + int(0.06 * s),
            margin + int(0.06 * s),
            s - margin - int(0.06 * s),
            s - margin - int(0.06 * s),
        ),
        outline=255,
        width=max(4, int(0.018 * s)),
    )

    ring_margin = margin + int(0.02 * s)
    for deg in range(0, 360, 30):
        a = math.radians(deg)
        x1 = int(s / 2 + math.cos(a) * (s / 2 - ring_margin))
        y1 = int(s / 2 + math.sin(a) * (s / 2 - ring_margin))
        x2 = int(s / 2 + math.cos(a) * (s / 2 - ring_margin - int(0.06 * s)))
        y2 = int(s / 2 + math.sin(a) * (s / 2 - ring_margin - int(0.06 * s)))
        d.line((x1, y1, x2, y2), fill=255, width=max(3, int(0.02 * s)))

    top = char_mask("德", size=int(170 * scale), scale=1, stroke_px=int(0.015 * s))
    bottom = char_mask("馨", size=int(165 * scale), scale=1, stroke_px=int(0.017 * s))

    t1 = Image.new("L", (s, s), 0)
    t2 = Image.new("L", (s, s), 0)
    t1.paste(top, ((s - top.width) // 2, int(0.10 * s)))
    t2.paste(bottom, ((s - bottom.width) // 2, int(0.47 * s)))

    t1 = t1.rotate(-4, resample=Image.Resampling.BICUBIC, expand=False)
    t2 = t2.rotate(3, resample=Image.Resampling.BICUBIC, expand=False)
    text_union = ImageChops_lighter(t1, t2)
    text_union = text_union.filter(ImageFilter.MaxFilter(9))

    shape = Image.new("L", (s, s), 0)
    ds = ImageDraw.Draw(shape)
    ds.ellipse((int(0.10 * s), int(0.10 * s), int(0.90 * s), int(0.90 * s)), fill=255)

    maze = build_maze_mask(s)
    text_arr = np.array(text_union, dtype=np.uint8)
    maze_arr = np.array(maze, dtype=np.uint8)
    text_arr[maze_arr > 170] = 0
    text_union = Image.fromarray(text_arr, mode="L")
    text_union = text_union.filter(ImageFilter.MaxFilter(7))

    full = ImageChops_lighter(mask, text_union)
    full_arr = np.array(full, dtype=np.uint8)
    clip_arr = np.array(shape, dtype=np.uint8)
    full_arr[clip_arr == 0] = 0
    full = Image.fromarray(full_arr, mode="L")
    full = full.resize((size, size), Image.Resampling.LANCZOS)
    full = full.filter(ImageFilter.GaussianBlur(0.25))

    rgba = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    red_layer = Image.new("RGBA", (size, size), red + (255,))
    rgba.paste(red_layer, (0, 0), full)
    return rgba


def ImageChops_lighter(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.array(a, dtype=np.uint8)
    bb = np.array(b, dtype=np.uint8)
    cc = np.maximum(aa, bb)
    return Image.fromarray(cc, mode="L")


def build_maze_mask(size: int) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.zeros((size, size), dtype=np.float32)
    base += (np.sin(xx / 23.0) > 0.86) * 255
    base += (np.sin(yy / 21.0 + 0.8) > 0.86) * 255
    base += (np.sin((xx + yy) / 32.0) > 0.92) * 180
    base = np.clip(base, 0, 255).astype(np.uint8)
    m = Image.fromarray(base, mode="L")
    m = m.filter(ImageFilter.GaussianBlur(1.1))
    return m


def main() -> None:
    w, h = 576, 768
    img = make_background(w, h).convert("RGBA")
    stamp = create_stamp(size=138)
    x = (w - stamp.width) // 2
    y = 300
    img.alpha_composite(stamp, dest=(x, y))

    shadow = Image.new("RGBA", (stamp.width + 8, stamp.height + 8), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse((9, 9, stamp.width, stamp.height), fill=(0, 0, 0, 52))
    shadow = shadow.filter(ImageFilter.GaussianBlur(4.2))
    img.alpha_composite(shadow, dest=(x - 4, y - 3))
    img.alpha_composite(stamp, dest=(x, y))

    base = img.convert("RGB")
    title_font = load_font(31)
    meta_font = load_font(17)
    draw_centered_text(base, "德馨 | 圆形朱文版", y=455, font=title_font, color=(34, 34, 34))
    draw_centered_text(base, "青田石 | 1.5*1.5厘米", y=508, font=meta_font, color=(53, 53, 53))

    wm_font = load_font(12)
    draw_centered_text(base, "物语", y=706, font=wm_font, color=(191, 191, 191))

    base.save("de_xin_stamp_regenerated.png", quality=95)


if __name__ == "__main__":
    main()
