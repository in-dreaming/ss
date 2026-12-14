"""Label the native WebGPU snow/melt photos captured by verify-pass-snow.mjs."""
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
folder = root / "reports/meadow-dance/ground-snow"
report = json.loads((folder/"verification.json").read_text(encoding="utf8"))
states = report["states"]
bg, ink, muted = "#f5f4ed", "#1c302b", "#4d5d54"
font_path = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts/msyh.ttc"
big, title, text, small = (ImageFont.truetype(str(font_path), n) for n in (33, 24, 19, 15))


def im(stage):
    return Image.open(folder/(stage+".jpg")).convert("RGB")


def mapped_crop(image, box):
    return image.crop(tuple(round(v * (image.width/1440 if i % 2 == 0 else image.height/810)) for i,v in enumerate(box)))


def write_header(draw,heading,caption):
    draw.text((28,18),heading,font=big,fill=ink)
    draw.text((29,72),caption,font=text,fill=muted)


def fmt(stage,roi,key):
    return f"{100*states[stage]['stats'][roi][key]:.0f}%"


areas=report["areas"]
top=Image.new("RGB",(1470,937),bg)
d=ImageDraw.Draw(top)
write_header(d,"玛尼堆的积雪和融雪","太阳时 08:10，舞姿与机位固定。覆盖率取同一批原图选区的逐像素雪层遮盖权重。")
crop=(955,535,1188,735)
layout=[("dry","晴天 · 干石面"),("snow12","降雪 12 秒"),("snow45","降雪 45 秒"),
        ("rain0","刚切到雨"),("rain25","降雨 25 秒"),("rain30","降雨 30 秒")]
for k,(stage,label) in enumerate(layout):
    col,row=k%3,k//3
    x,y=28+col*475,123+row*392
    d.text((x,y),label,font=title,fill=ink)
    photo=mapped_crop(im(stage),crop)
    photo=photo.resize((375,322),Image.Resampling.LANCZOS)
    top.paste(photo,(x,y+38))
    pal=[("top","顶","#f4d46b"),("side","侧","#83deea"),("shelf","檐","#f5a4a8")]
    for j,(roi,short,color) in enumerate(pal):
        cx,cy,rx,ry=areas[roi]
        px=x+(cx-crop[0])*375/(crop[2]-crop[0])
        py=y+38+(cy-crop[1])*322/(crop[3]-crop[1])
        sx=rx*375/(crop[2]-crop[0]);sy=ry*322/(crop[3]-crop[1])
        d.rectangle((px-sx,py-sy,px+sx,py+sy),outline=color,width=2)
        d.rectangle((x+381,y+48+67*j,x+396,y+63+67*j),fill=color,outline="#59635d")
        d.text((x+400,y+42+67*j),short,font=text,fill=ink)
        d.text((x+381,y+70+67*j),fmt(stage,roi,"cover"),font=text,fill=ink)
d.text((29,915),"顶＝外露石板顶面　侧＝外露刻字侧面　檐＝上层石板遮挡的窄台",font=small,fill=muted,anchor="ls")
top.save(folder/"cairn-snow-rain.jpg",quality=96,subsampling=0)

land=Image.new("RGB",(1470,680),bg)
d=ImageDraw.Draw(land)
write_header(d,"草地、碎石地与玛尼堆","同一机位的三个地表状态。下排放大前景草地与碎石的交界。")
for j,(stage,label) in enumerate([("dry","晴天 · 干地"),("snow45","降雪 45 秒"),("rain30","切雨后 30 秒")]):
    x=28+475*j
    d.text((x,119),label,font=title,fill=ink)
    shot=im(stage)
    land.paste(shot.resize((454,255),Image.Resampling.LANCZOS),(x,161))
    box=(245,655,781,808)
    d.rectangle((x+454*box[0]/1440,161+255*box[1]/810,x+454*box[2]/1440,161+255*box[3]/810),outline="#f4d46b",width=2)
    land.paste(mapped_crop(shot,box).resize((454,130),Image.Resampling.LANCZOS),(x,436))
    d.text((x,585),"草地 "+fmt(stage,"grass","cover")+"     碎石 "+fmt(stage,"gravel","cover"),font=text,fill=ink)
    d.text((x,621),"草叶与花草实例 "+fmt(stage,"foliage","cover"),font=small,fill=muted)
land.save(folder/"terrain-snow-rain.jpg",quality=95,subsampling=0)

wet=Image.new("RGB",(1128,658),bg)
d=ImageDraw.Draw(wet)
write_header(d,"融雪后露出的石面","停雨后固定同一时刻、云层和光照，比较保有水膜与清空水膜的画面。")
box=(975,550,1175,734)
for j,(stage,label) in enumerate([("resetDry","干燥对照"),("residual","融雪、停雨后的湿石")]):
    x=28+550*j
    d.text((x,117),label,font=title,fill=ink)
    wet.paste(mapped_crop(im(stage),box).resize((500,423),Image.Resampling.LANCZOS),(x,157))
    cx,cy,rx,ry=areas["top"]
    d.rectangle((x+500*(cx-rx-box[0])/(box[2]-box[0]),157+423*(cy-ry-box[1])/(box[3]-box[1]),
                 x+500*(cx+rx-box[0])/(box[2]-box[0]),157+423*(cy+ry-box[1])/(box[3]-box[1])),outline="#f4d46b",width=2)
    sample=states[stage]["stats"]["top"]
    line=f"标记处粗糙度 {sample['roughness']:.3f}　直接镜面辐亮度 {sample['specular']:.3f}"
    d.text((x,599),line,font=text,fill=ink)
wet.save(folder/"wet-stone.jpg",quality=96,subsampling=0)
