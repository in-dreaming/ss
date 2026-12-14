"""Label and crop the native browser captures from verify-pass-webgpu-weather.mjs."""
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).resolve().parents[2] / "reports/meadow-dance/webgpu-weather"
report = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
font = str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc")
large, normal, small = [ImageFont.truetype(font, size) for size in (32, 22, 17)]
bg, ink, subtle = "#f4f3ec", "#1d302a", "#46564a"


def image(name):
    return Image.open(folder / (name + ".jpg")).convert("RGB")


def crop_reference(im, box):
    x, y = im.width / 1440, im.height / 810
    return im.crop(tuple(round(v * (x if i % 2 == 0 else y)) for i, v in enumerate(box)))


def paste(canvas, im, at, size):
    canvas.paste(im.resize(size, Image.Resampling.LANCZOS), at)


def title(draw, text, sub):
    draw.text((24, 12), text, font=large, fill=ink)
    draw.text((25, 63), sub, font=small, fill=subtle)


sheet = Image.new("RGB", (1500, 585), bg)
draw = ImageDraw.Draw(sheet)
title(draw, "同一片云经过雪峰、谷底和舞者", "太阳时 08:10，舞姿固定在第 422 帧。下排放大同一区域，左侧为透光时刻，右侧为云影经过时。")
locations = [("peak", "右侧雪峰", (970, 45, 1140, 153)),
             ("valley", "谷底草甸", (632, 500, 745, 569)),
             ("dancer", "Aera 与 NeDO 衣裙", (650, 428, 808, 700))]
for i, (key, name, rect) in enumerate(locations):
    x = 24 + i * 490
    details = report["cloudAt"][key]
    draw.text((x, 99), f"{details['time']:02d} 秒　{name}", font=normal, fill=ink)
    im = image(key)
    paste(sheet, im, (x, 139), (470, 264))
    sx, sy = 470 / 1440, 264 / 810
    draw.rectangle((x + rect[0]*sx, 139 + rect[1]*sy, x + rect[2]*sx, 139 + rect[3]*sy), outline="#f5d376", width=2)
    for j, source in enumerate(("uncovered-"+key, key)):
        # Preserve the actual proportions of the performer as well as the landscape.
        close = crop_reference(image(source), rect)
        close.thumbnail((228, 141), Image.Resampling.LANCZOS)
        if close.height < 141 and close.width < 228:
            k = min(228/close.width,141/close.height)
            close = close.resize((round(close.width*k),round(close.height*k)), Image.Resampling.LANCZOS)
        pos = (x + j*240, 422)
        sheet.paste(close, (pos[0]+(228-close.width)//2,pos[1]+(141-close.height)//2))
sheet.save(folder/"cloud-track.jpg", quality=95, subsampling=0)

sheet = Image.new("RGB", (1500, 644), bg)
draw = ImageDraw.Draw(sheet)
title(draw, "同一帧闪电照亮云、谷雾和湿石面", "固定天气时间 52 秒、太阳、雨滴、舞姿和曝光。数值为放电瞬间与放电前的选区平均线性 HDR 亮度之比。")
for i, (source, label) in enumerate((("storm", "放电前"), ("lightning", "放电瞬间"))):
    x = 24 + i*735
    draw.text((x, 99), label, font=normal, fill=ink)
    paste(sheet, image(source), (x, 138), (714, 402))
for i,(key,label) in enumerate((("cloud","体积云"),("fog","谷雾"),("wetStone","玛尼堆湿石面"))):
    x=24+i*490
    draw.text((x, 564), f"{label}　×{report['flash'][key]['factor']:.2f}", font=normal, fill=ink)
sheet.save(folder/"lightning-response.jpg", quality=95, subsampling=0)
