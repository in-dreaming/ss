"""Build inspection figures from the rendered images and the two-minute GPU sweep."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SNOW = "#13798c"
VALLEY = "#a3551e"
INK = "#17303b"
PAPER = "#f5f4f0"


def clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def font_path():
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for f in candidates:
        if f.is_file():
            return str(f)
    raise RuntimeError("Set a CJK font path with --font")


def cut_times(measure, group, threshold):
    cuts = measure[group][threshold]
    if not cuts["first"] or not cuts["last"]:
        return "未达到"
    return clock(cuts["first"]["to"]) + "–" + clock(cuts["last"]["from"])


def regions_figure(out, j, font):
    photograph = Image.open(
        ROOT / "scenes/meadow_dance/backgrounds/mani-pass-valley.jpg"
    ).convert("RGB")
    photograph = photograph.resize((1440, 810), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1440, 994), PAPER)
    canvas.paste(photograph, (0, 72))
    draw = ImageDraw.Draw(canvas)
    big, mid, small = (ImageFont.truetype(font, n) for n in [32, 23, 19])
    draw.text((24, 14), "峰谷固定采样区", font=big, fill=INK)
    draw.text(
        (300, 25),
        "原始标定底图   /   椭圆为实际采样范围，编号对应下方地物",
        font=small,
        fill=INK,
    )
    # Label offsets follow image features; ellipse coordinates are read only.
    label_offsets = [
        (-36, -14),
        (-50, -19),
        (-33, -23),
        (38, -20),
        (-49, 9),
        (-38, 29),
        (18, -34),
        (42, -14),
        (38, 0),
        (43, 6),
    ]
    for n, (roi, (dx, dy)) in enumerate(zip(j["regions"], label_offsets), 1):
        x, y, rx, ry = roi["ellipse"]
        y += 72
        lx, ly = x + dx, y + dy
        color = (
            SNOW
            if roi["kind"] == "snow"
            else VALLEY
            if roi["kind"] == "valley"
            else "#56566a"
        )
        draw.line((x, y, lx, ly), fill="white", width=4)
        draw.line((x, y, lx, ly), fill=color, width=2)
        draw.ellipse(
            (x - rx - 1, y - ry - 1, x + rx + 1, y + ry + 1), outline="white", width=4
        )
        draw.ellipse((x - rx, y - ry, x + rx, y + ry), outline=color, width=2)
        draw.ellipse(
            (lx - 15, ly - 15, lx + 15, ly + 15), fill=color, outline="white", width=2
        )
        draw.text((lx, ly - 1), str(n), font=small, anchor="mm", fill="white")
        col, row = (n - 1) % 5, (n - 1) // 5
        tx, ty = 20 + col * 285, 893 + row * 46
        draw.rounded_rectangle((tx, ty, tx + 34, ty + 32), radius=8, fill=color)
        draw.text((tx + 17, ty + 15), str(n), anchor="mm", font=small, fill="white")
        draw.text((tx + 43, ty + 1), roi["label"], fill=INK, font=mid)
    canvas.save(out / "regions.jpg", quality=92, subsampling=0)


def sweep_figure(out, j, font):
    f = font_manager.FontProperties(fname=font)
    font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": f.get_name(),
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b6c1bf",
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12.8, 7.6), dpi=135)
    fig.patch.set_facecolor(PAPER)
    fig.subplots_adjust(top=0.83, bottom=0.23, left=0.075, right=0.975, hspace=0.43)
    fig.text(0.075, 0.929, "雪峰和谷底在什么时候受光？", size=24, weight="bold")
    fig.text(
        0.075,
        0.875,
        "各组 4 个固定采样区等权平均，每 2 分钟读取 GPU。虚线为同一时刻关闭地形遮挡的对照。",
        size=11,
    )
    xs = [r["minute"] / 60 for r in j["samples"]]
    titles = [
        "可见太阳的面积占比    ·    半个以上日轮露出当地山脊",
        "受到直射的面积占比    ·    可见半个以上日轮，且归一化直射强度大于 3%",
    ]
    for ax, key, title in zip(axes, ["visible", "lit"], titles):
        ax.set_facecolor(PAPER)
        ax.set_title(title, loc="left", fontsize=12, pad=8)
        for group, color, name in [("snow", SNOW, "雪峰"), ("valley", VALLEY, "谷底")]:
            values = [r["groups"][group] for r in j["samples"]]
            ax.plot(xs, [v[key] for v in values], color=color, label=name, lw=2.6)
            if key == "lit":
                ax.plot(
                    xs,
                    [v["clearLit"] for v in values],
                    color=color,
                    alpha=0.82,
                    lw=1.3,
                    dashes=(4, 3),
                    label=name + "（关闭遮挡）",
                )
        ax.axhline(0.10, ls=":", color="#7a8b84", lw=1)
        ax.axhline(0.50, ls=":", color="#7a8b84", lw=1)
        ax.axvspan(xs[0], j["sunriseHour"], color="#dce0de")
        ax.axvspan(j["sunsetHour"], xs[-1], color="#dce0de")
        ax.set_ylim(-0.035, 1.06)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_yticks([0, 0.1, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.legend(loc="lower center", ncol=4, fontsize=9, frameon=True, framealpha=0.94)
    axes[-1].set_xlabel("场景地方太阳时", fontsize=11)
    axes[-1].set_xticks(list(range(6, 19, 2)), [clock(h * 60) for h in range(6, 19, 2)])
    cuts = j["crossings"]
    for y, threshold in [(0.139, 10), (0.075, 50)]:
        k = f"lit{threshold}"
        fig.text(0.075, y, f"{threshold}% 实际直射", size=12, weight="bold")
        fig.text(0.25, y, "雪峰  " + cut_times(cuts, "snow", k), color=SNOW, size=13)
        fig.text(
            0.525, y, "谷底  " + cut_times(cuts, "valley", k), color=VALLEY, size=13
        )
    fig.savefig(out / "sun-sweep.png", facecolor=PAPER)
    plt.close(fig)


def comparison(out, j, font):
    cols, width, gap = 3, 550, 6
    h = round(width * 9 / 16)
    margin, title, head, row_title = 24, 66, 62, 48
    canvas = Image.new(
        "RGB",
        (
            2 * margin + cols * width + (cols - 1) * gap,
            title + head + row_title * 2 + h * 2 + 28,
        ),
        PAPER,
    )
    d = ImageDraw.Draw(canvas)
    big, mid, small = (ImageFont.truetype(font, n) for n in [32, 23, 19])
    d.text((margin, 12), "同一台标定相机下的远地形遮阳", font=big, fill=INK)
    rows = {r["minute"]: r for r in j["samples"]}
    for i, (key, minute) in enumerate(j["demos"].items()):
        x = margin + i * (width + gap)
        g = rows[minute]["groups"]
        d.text(
            (x, title),
            clock(minute)
            + "  "
            + {"morning": "晨间", "noon": "正午", "evening": "傍晚"}[key],
            font=mid,
            fill=INK,
        )
        desc = f"采样区直射占比    雪峰 {g['snow']['lit']:.0%}     谷底 {g['valley']['lit']:.0%}"
        d.text((x, title + 31), desc, font=small, fill=INK)
        for r, suffix in enumerate(["", "-open"]):
            y = title + head + row_title + r * (row_title + h)
            img = (
                Image.open(out / (key + suffix + ".jpg"))
                .convert("RGB")
                .resize((width, h), Image.Resampling.LANCZOS)
            )
            canvas.paste(img, (x, y))
    for r, t in enumerate(
        ["开启地形遮阳", "关闭地形遮阳（保留太阳方向、材质法线和天光）"]
    ):
        d.text((margin, title + head + 9 + r * (row_title + h)), t, font=mid, fill=INK)
    canvas.save(out / "sunrise-valley-sunset.jpg", quality=93, subsampling=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=ROOT / "reports/meadow-dance/relight/valley",
    )
    ap.add_argument("--font", help="Path to a Chinese OpenType or TrueType font")
    args = ap.parse_args()
    data = json.loads((args.output / "verification.json").read_text(encoding="utf-8"))
    chosen_font = args.font or font_path()
    regions_figure(args.output, data, chosen_font)
    sweep_figure(args.output, data, chosen_font)
    comparison(args.output, data, chosen_font)
