# Balloon Dream 排版基线评估

2026-11-24 · MIT `89d7a8ead7fc6f9b21236a6c51d3854ccfe0acbf`

## 结果

以同一批 300 个已翻译文本区域比较三种配置。每一列按受影响的文本区域数统计。一个区域可以同时发生多类问题。

| 排版配置 | 越界或叠字 ↓ | 英文断词 ↓ | 小字 ↓ | 字母高度中位数 |
|---|---:|---:|---:|---:|
| `default` | 208 / 300（69.3%） | 62 / 300（20.7%） | 14 / 300（4.7%） | 15.48 px |
| `manga2eng` | 59 / 300（19.7%） | 0 / 300 | 0 / 300 | 13.88 px |
| `manga2eng_pillow` | 83 / 300（27.7%） | 0 / 300 | 0 / 300 | 14.80 px |

保留 `default` 作为 MIT 仓库默认基线，推荐 `manga2eng` 作为后续气泡感知排版的英文对照。在这部漫画上，`manga2eng` 的越界或叠字比 `manga2eng_pillow` 少 24 个区域，低 8.0 个百分点。`manga2eng_pillow` 的字母高度中位数高 0.92 px，且所有区域达到 10 px。`manga2eng` 有 8 个区域低于 10 px。

## 样本和判定

- 使用 `balloon_dream` 第 `000` 到 `037` 页，`033` 和 `034` 无已翻译区域，排除后评估 36 页。以 MIT 输出中的文本区域为单位，一只气泡可以包含多个区域。
- 固定 OCR 几何、归档英文译文和修复底图。三种排版分别使用各自内置字体、大小写和字间距规则。采集换行与字号时重放三种配置，逐像素比对 108 张已存成图。三组全数一致。
- **越界或叠字**指可见的字形穿过气泡、字幕框、分镜或页面边界，或对相邻文字造成清楚的遮叠。对照原页与成图，轻微描边接触和边界不清的情况不计。无气泡的旁白有分镜或页面越界时也计入。由同一评审逐页判读，评审可见方法名。
- **断词**指实际换行切开归档译文中的一个英文单词，包含渲染器自动加连字符的切分。原文已有的连字符处正常换行不计。统计被影响的区域数，一处区域内断开多个词也计一次。
- **小字**以统一到 768 px 页宽时的大写 `H` 字形高度为准，低于 9 px 记一次。`default` 的估计计入透视变换产生的缩放。9 px 是本项目的判定阈值。此项估计可显示字的物理大小，间距、对比度和阅读体验仍需看成图。

## 例页

- `006` 区域 5 的 `Welcome!` 被 `default` 拆成 `Wel` / `come!`，两种英文配置均保留整词。区域 6 的长句在 `default` 压到人像上，另两种把句子重新排进左下气泡。区域 2 的 `BALLOONS?` 在两种英文配置仍越过分镜线。本地第 006 页对照图见 `outputs/mit_balloon_dream_renderers/evaluation/review/006.png`。
- `012` 区域 8 的 `recommendation` 在 `default` 中跨行拆词。两种英文配置保住整词，仍有字伸出气泡。本地第 012 页对照图见 `outputs/mit_balloon_dream_renderers/evaluation/review/012.png`。
- `029` 区域 4 的 `default` 字母高度约 2.28 px，缩小到几乎读不出。`manga2eng` 在这个区域仍触及分镜边界，体现了字号和放置需要分别检查。本地第 029 页对照图见 `outputs/mit_balloon_dream_renderers/evaluation/review/029.png`。

这是单部作品的对照，越界标注没有双人复核。比例用于当前开发集上的基线选型。换到其他作品、字号或字体时，应使用同一套判定规则重新比较。

## 记录和复现

- [逐页计数和汇总](../results/baselines/mit_typesetting/summary.json)
- [越界或叠字标注，按页及文本区域编号](../results/baselines/mit_typesetting/overflow_review.json)
- 本地逐区域实际换行和字母高度见 `outputs/mit_balloon_dream_renderers/evaluation/trace.json`。

从项目的 `Code` 目录运行以下 PowerShell 命令。第一段使用现有 MIT GPU 环境生成换行与字高记录和带编号的对照图。第二段校验标注与输出涵盖相同页面和文本区域，再生成统计。

```powershell
Push-Location third_party/manga-image-translator
try {
    & ./.venv/Scripts/python.exe ../../scripts/evaluate_mit_renderers.py
} finally {
    Pop-Location
}
& ./.venv/Scripts/python.exe scripts/summarize_mit_renderer_evaluation.py
```
