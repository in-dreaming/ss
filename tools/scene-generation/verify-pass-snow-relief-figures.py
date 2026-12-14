"""Compose fixed-camera photographs and corresponding measurements from actual GPU frames."""
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
folder = Path(os.environ.get("ALPINE_REPORT_DIR", root/"reports/meadow-dance/snow-relief"))
data = json.loads((folder/("verification.json" if (folder/"verification.json").exists() else "snow.json")).read_text(encoding="utf-8"))
snow = data["snow"]
bg, ink, muted = "#f4f3ed", "#182e27", "#49594f"
font_file = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts/msyh.ttc"
title, sub, label, foot = [ImageFont.truetype(str(font_file), size) for size in (31,19,21,16)]

def frame(key):
    return Image.open(folder/(key+".jpg")).convert("RGB")

def crop(image, bounds, width):
    x0,y0,x1,y1 = bounds
    box = (round(x0*image.width/1440),round(y0*image.height/810),
           round(x1*image.width/1440),round(y1*image.height/810))
    return image.crop(box).resize((width,round(width*(y1-y0)/(x1-x0))), Image.Resampling.LANCZOS)

def header(board, text, description):
    d = ImageDraw.Draw(board)
    d.text((25,17),text,font=title,fill=ink)
    d.text((27,69),description,font=sub,fill=muted)
    return d

stages = [("dry","开始降雪"),("deep","降雪 180 秒"),("half","转雨后 60 秒"),("wet","转雨后 120 秒")]
width, pad, stride = 1440, 25, 348
cairn_box = (966,529,1177,685)
board = Image.new("RGB",(width,1118),bg)
d = header(board,"玛尼堆石板的雪冠","固定相机、太阳时与舞姿。上排放大同一片石缘，下排用原生深度核对外轮廓。")
for j,(key,caption) in enumerate(stages):
    x=pad+j*stride
    d.text((x,116),caption,font=label,fill=ink)
    board.paste(crop(frame(key),cairn_box,330),(x,154))
    r=snow[key]["regions"]["crown"]
    d.text((x,410),f"水平面等效雪厚 {snow[key]['stock']['loadMm']:.0f} mm",font=foot,fill=muted)
    d.text((x,436),f"越过干石轮廓的雪面像素 {r['beyondDryOutlinePixels']:,}",font=foot,fill=muted)
mask=Image.open(folder/"edge-mask.png").convert("RGBA")
source=frame("deep").convert("RGBA")
overlay=Image.alpha_composite(source,mask.resize(source.size,Image.Resampling.NEAREST))
outline=(970,532,1173,650)
for i,(pic,text) in enumerate([(frame("dry"),"干石轮廓"),(overlay,"雪冠向轮廓外生长")]):
    x=pad+i*450
    d.text((x,495),text,font=label,fill=ink)
    board.paste(crop(pic,outline,410).convert("RGB"),(x,535))
peak=snow["deep"]["regions"]["crown"]
d.text((945,540),"标红位置同时满足",font=label,fill=ink)
for i,line in enumerate(["在原石堆标注边界以外","前方命中三维雪层材质","与原背景的光轴深度相差至少 25 cm"]):
    d.text((945,591+31*i),line,font=foot,fill=muted)
d.text((945,712),f"峰值时距原边界的第 95 百分位为",font=foot,fill=muted)
d.text((945,741),f"{peak['beyondDryOutlineP95']:.1f} 像素（1440 × 810 参考图）",font=foot,fill=muted)
d.text((pad,820),"经幡间隙中的远景",font=label,fill=ink)
flag_box=(887,515,1237,611)
for j,(key,caption) in enumerate([("dry","起雪时"),("deep","峰值时")]):
    x=pad+j*478
    d.text((x,860),caption,font=sub,fill=muted)
    board.paste(crop(frame(key),flag_box,459),(x,900))
    for group in ["leftFlagGap","rightFlagGap"]:
        x0,y0,x1,y1=data["boxes"][group]
        d.rectangle((x+(x0-887)*459/350,900+(y0-515)*459/350,x+(x1-887)*459/350,900+(y1-515)*459/350),outline="#efcb7a")
gaps=snow["deep"]["flagGaps"]
far=sum(g["farPixels"] for g in gaps.values())
hit=sum(g["nearSnow"] for g in gaps.values())
unsupported=sum(g["unsupported"] for g in gaps.values())
d.text((994,889),f"原图深度超过 16 m 的样本 {far:,} 个",font=foot,fill=muted)
d.text((994,927),f"前方实际命中近景雪面 {hit} 个",font=foot,fill=muted)
d.text((994,965),f"无法反投影回近景支撑的命中 {unsupported} 个",font=foot,fill=muted)
d.text((pad,1062),"使用同一标定相机，从雪面的实际深度沿世界竖直方向向下寻找支撑，最大距离由当前等效雪厚给定。",font=foot,fill=muted)
board.save(folder/"cairn-profile.jpg",quality=95,subsampling=0)

board=Image.new("RGB",(1800,1108),bg)
d=header(board,"碎石与草尖的埋入和显露","每个时刻另渲染一帧相同姿态、风向与风相位的无雪对照，比较第一层可见材质与深度。")
ground_stages=stages[:3]+[("trace","转雨后 110 秒"),stages[-1]]
for j,(key,caption) in enumerate(ground_stages):
    x=pad+j*stride; pic=frame(key)
    d.text((x,116),caption,font=label,fill=ink)
    board.paste(crop(pic,(232,680,730,795),330),(x,154))
    d.text((x,251),"矮草选区",font=label,fill=ink)
    board.paste(crop(pic,(475,694,625,783),330),(x,288))
    g=snow[key]["regions"]["grass"]
    d.text((x,498),f"原可见草叶像素被雪面遮住 {g['buriedLeaves']:.0%}",font=foot,fill=muted)
    d.text((x,558),"前景小碎石",font=label,fill=ink)
    pebble_crop=(885,742,950,780)
    board.paste(crop(pic,pebble_crop,330),(x,596))
    box=data['boxes']['smallStone']
    coords=[x+(box[0]-885)*330/65,596+(box[1]-742)*330/65,
            x+(box[2]-885)*330/65,596+(box[3]-742)*330/65]
    d.rectangle(coords,outline="#efc966",width=2)
    s=snow[key]["regions"]["smallStone"]
    d.text((x,805),f"标记处被实体雪面覆盖 {s['shell']:.0%}",font=foot,fill=muted)
    d.text((x,836),f"水平面等效雪厚 {snow[key]['stock']['loadMm']:.0f} mm",font=foot,fill=muted)
    d.text((x,890),"取景下缘",font=label,fill=ink)
    board.paste(crop(pic,(475,762,965,810),330),(x,931))
    d.text((x,987),f"画框底部雪面占比 {snow[key]['regions']['bottom']['shell']:.0%}",font=foot,fill=muted)
d.text((pad,1056),"小碎石在输入深度中高出邻地约 1.6 cm。融尽后复核同像素原生深度与草叶材质。",font=sub,fill=muted)
board.save(folder/"ground-burial.jpg",quality=95,subsampling=0)

edge=Image.new("RGB",(1500,1005),bg)
d=header(edge,"近景下缘的雪床","每条截面取原画面最下方 70 个参考像素，覆盖整个画宽。最后一条曲线来自真实雪材质的深度遮挡。")
for i,(key,caption) in enumerate([("dry","初始地表"),("deep","144 mm 峰值"),("half","转雨后 60 秒")]):
    y=112+123*i
    d.text((28,y),caption,font=label,fill=ink)
    edge.paste(crop(frame(key),(0,740,1440,810),1440),(28,y+37))
scan=snow["deep"]["bottomScan"]
d.text((28,490),"峰值时画框最下三行的实体雪材质占比",font=sub,fill=ink)
x0,x1,y0,y1=28,1467,540,608
d.rectangle((x0,y0,x1,y1),outline="#9ba69a")
for j,bin in enumerate(scan["bins"]):
    start=x0+j*(x1-x0)/32
    stop=x0+(j+1)*(x1-x0)/32
    d.rectangle((start+1,y1-bin["cover"]*(y1-y0)+1,stop-1,y1),fill="#528176")
d.text((28,619),"自左向右 32 段，全宽读取。分母剔除仍高于雪面的程序草叶。",font=foot,fill=muted)
d.text((28,677),"左下石块、草簇与它们面前的碎石地",font=label,fill=ink)
for j,(key,caption) in enumerate([("dry","初始"),("deep","厚雪"),("half","融化中"),("wet","融尽")]):
    x=28+j*365
    d.text((x,721),caption,font=sub,fill=ink)
    edge.paste(crop(frame(key),(125,707,337,810),340),(x,757))
d.text((28,953),"另外核对前景较高石块上保留原石材质及原深度的像素。云影和高石露头均计入实际画面。",font=foot,fill=muted)
edge.save(folder/"bottom-edge.jpg",quality=95,subsampling=0)
