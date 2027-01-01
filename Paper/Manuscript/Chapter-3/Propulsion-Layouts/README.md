# 第三章推进布局示意图

两幅图共用 [draw-layouts.mjs](draw-layouts.mjs) 的投影、机体轮廓和蓝色桨盘配色。绘图参数用于说明推进布局，桨数为示例。机体经过简化，图中的尺寸不用于复原优化结果。

## 图 6　简化电动飞机

![图 6 的常规双发、翼尖双发和前缘分布式推进](Fig6.svg)

**Fig. 6** Propulsion layouts considered for the simplified electric aircraft. (a) Conventional twin-propeller propulsion. (b) Wingtip-mounted twin-propeller propulsion. (c) Distributed electric propulsion with six propellers.

## 图 7　X-57 电动飞机

![图 7 的翼尖推进、前缘分布式推进、翼尖主推进与辅助增升推进](Fig7.svg)

**Fig. 7** Propulsion layouts considered for the X-57. (a) Layout I, wingtip propulsion. (b) Layout II, leading-edge distributed propulsion (eight main propellers shown). (c) Layout III, wingtip propulsion combined with auxiliary high-lift propellers (eight high-lift propellers shown).

## 复现

在本目录运行以下命令。仅导出 SVG 需要 Node.js。导出 600 dpi PNG 还需安装 Inkscape 并将其加入 PATH。图中文字使用 Liberation Sans，备用字体为 Arial。测试环境为 Node.js 24.24.0 和 Inkscape 1.4。

```sh
node draw-layouts.mjs --out=build
node draw-layouts.mjs --png --out=build
```

加上 `--fig=6` 或 `--fig=7` 可单独生成一幅图。默认输出目录为当前目录。SVG 宽度为 180 mm，600 dpi PNG 尺寸为 4252 × 869 像素。SVG 中的三组机体依次标记为 `layout-1`、`layout-2`、`layout-3`。主推进桨与增升桨分别使用 `main` 和 `high-lift` 类名。

脚本以几何路径绘制机身、机翼、尾翼及螺旋桨。绘图代码由 ChatGPT 辅助编写，运行时无需外部图像或生成式图像模型。
