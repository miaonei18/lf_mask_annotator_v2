# 光场遮挡掩码批量标注工具（lf-mask-annotator-v2）

本工具自动为 15×15 多视角照片阵列生成前景遮挡掩码。你只需把成套图片放进 `input/` 目录，运行命令后即可在 `output/` 中得到每个视角的黑白掩码与软边缘掩码，全部处理在本地完成，不上传任何图片。

## 全流程概览

```mermaid
flowchart LR
    S1["1. 安装环境"] --> S2["2. 放入 input/ 图片"]
    S2 --> S3["3. 自动下载权重并批量运行"]
    S3 --> S4["4. 查看预览图与结果表"]
    S4 -->|"效果满意"| S5["完成验收"]
    S4 -->|"个别场景有偏差"| S6["5. 只改中心图 07_07.png 并重跑"]
    S6 --> S4
```

## 第一步：安装运行环境

本工具使用 Python 3.12，依赖统一由 `uv` 工具管理，无需手动安装 PyTorch 或配置虚拟环境。

1. 克隆项目到本地并进入项目根目录：

```powershell
git clone https://github.com/miaonei18/lf_mask_annotator_v2.git
cd lf_mask_annotator_v2
```

2. 安装 `uv`（若电脑已有 `uv` 可跳过此步）：

Windows PowerShell：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Linux / macOS：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. 安装全部项目依赖（会自动准备 Python 3.12 及 CUDA 12.6 版 PyTorch）：

```powershell
uv sync
```

## 第二步：放入待处理图片

光场阵列是一组从 15 行 × 15 列不同角度拍摄的同一场景照片，每套场景共有 225 张 PNG 图片。其中第 8 行第 8 列的 `07_07.png` 是正中间视角（中心图）。

请在项目根目录下新建 `input/` 文件夹，按场景分目录放入图片：

```text
input/
├── 场景A/
│   ├── 00_00.png
│   ├── 00_01.png
│   ├── ...
│   ├── 07_07.png
│   └── 14_14.png
└── 场景B/
    ├── 00_00.png
    └── ...
```

放置图片时需满足以下要求：
- 每个场景目录内必须有完整的 225 张 PNG 图，文件名从 `00_00.png` 到 `14_14.png`。
- 同一个场景内 225 张图的宽高分辨率必须一致。
- 工具只读取 `input/`，不会修改或删除你的任何原图。

## 第三步：获取开源模型权重

工具依赖两套开源视觉模型（Depth-Anything-V2 深度模型、SAM2.1-Hiera 分割模型），首次运行分割命令时会自动从 Hugging Face 下载并缓存到本地，后续运行直接复用缓存。

如果所在网络无法直连 Hugging Face，可在运行命令前先设置国内镜像地址：

Windows PowerShell：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
```

Linux / macOS：

```bash
export HF_ENDPOINT="https://hf-mirror.com"
```

不同显存档位自动下载的模型权重如下（无需手动选模型，工具按档位自动匹配）：

| 生效档位 | 深度模型权重 | 分割模型权重 |
| --- | --- | --- |
| `8g` / `cpu` | `depth-anything/Depth-Anything-V2-Small-hf` | `facebook/sam2.1-hiera-tiny` |
| `12g` | `depth-anything/Depth-Anything-V2-Base-hf` | `facebook/sam2.1-hiera-small` |
| `48g` | `depth-anything/Depth-Anything-V2-Large-hf` | `facebook/sam2.1-hiera-base-plus` |

## 第四步：适配显存配置

工具支持根据电脑显卡显存自动切换计算档位，防止显存不足崩溃。

| 电脑硬件情况 | 推荐参数 | 实际生效档位 | 说明 |
| --- | --- | --- | --- |
| 不确定显卡大小 | `--profile auto` | 自动探测 | 默认推荐，自动选择最稳妥档位 |
| 无 NVIDIA 独立显卡 | `--profile auto` | `cpu` | 自动改用 CPU 运行，速度较慢但可正常完成 |
| 8GB 左右显存（如 RTX 4060） | `--profile 8g` | `8g` | 使用轻量权重与半精度，显存占用最低 |
| 12GB~20GB 显存（如 RTX 3080 Ti） | `--profile 12g` | `12g` | 平衡精度与速度，适合显存 10.5GB 及以上显卡 |
| 24GB 及以上显存（如 RTX 4090） | `--profile 48g` | `48g` | 使用大模型与全精度，质量最高、批处理最快 |

运行批量分割命令（推荐直接用 `--profile auto`）：

```powershell
uv run python -m cli.main run --input input --output output --mask-mode both --profile auto
```

命令中 `--mask-mode` 可按需要更换：
- `binary`：只输出纯黑白掩码（白色表示前景遮挡物，黑色表示背景）。
- `soft`：只输出边缘柔和过渡的灰度掩码。
- `both`：同时输出黑白掩码与软过渡掩码（默认推荐）。

如果运行中提示显存不足，把命令末尾的 `--profile auto` 改为 `--profile 8g` 重新运行即可。

## 第五步：查看输出结果

批量分割跑完后，结果保存在 `output/` 目录下，目录名与 `input/` 下的场景名一一对应。

1. 生成直观的叠加预览图，方便肉眼核对抠图效果：

```powershell
uv run python -m cli.main preview --input input --output output
```

2. 生成所有场景的汇总表格（可用 Excel 直接打开）：

```powershell
uv run python -m cli.main manifest --input input --output output
```

完整输出目录结构如下：

```text
output/
├── manifest.csv                 # 全部场景汇总表（视角数、分辨率、显存档位、遮挡占比、异常提示）
└── 场景A/
    ├── binary/                  # 225 张纯黑白遮挡掩码（00_00.png ~ 14_14.png）
    ├── soft/                    # 225 张软边缘过渡掩码（00_00.png ~ 14_14.png）
    ├── preview/                 # 中心视角半透明叠加图、5×5 多视角拼接预览图
    └── meta.json                # 该场景的处理参数记录
```

建议先打开 `output/<场景名>/preview/` 中的图片检查遮挡区域是否正确，再看 `output/manifest.csv` 确认没有异常提示。

## 第六步：人工微调后重跑一轮

如果绝大多数场景都合格，只有个别难例场景的遮挡区域不够理想，不需要手工修 225 张图。你只需修改中心视角这一张掩码，工具会自动把修改同步到该场景全部 225 个视角。

1. 复制待修改场景的中心掩码 `output/<场景名>/binary/07_07.png` 到任意位置（例如 `fixed_07_07.png`）。
2. 用任意修图软件（Photoshop、Windows 画图、GIMP 等）打开 `fixed_07_07.png` 进行涂改：
   - 漏抠的前景遮挡物：用纯白色（RGB 255, 255, 255）涂白。
   - 误抠的背景区域：用纯黑色（RGB 0, 0, 0）涂黑。
   - 保存为 PNG 格式，不要改动图片宽高尺寸。
3. 运行单场景重传播命令（把 `场景A` 和文件路径换成你的实际名称）：

```powershell
uv run python -m cli.main refine --scene 场景A --center-mask fixed_07_07.png --input input --output output --mask-mode both
```

运行完成后，工具会自动更新 `output/场景A/` 下的全部 225 张掩码与 `preview/` 预览图，不会影响 `input/` 原图或其他已合格的场景。随后可再次运行 `manifest` 命令刷新汇总表。

## 常见问题

### 模型下载超时或报错怎么办
先在当前终端执行镜像环境变量（PowerShell 用 `$env:HF_ENDPOINT="https://hf-mirror.com"`），再重新执行 `run` 命令。

### 运行时显存溢出（CUDA out of memory）怎么办
关闭其他占用显存的程序，并将命令中的 `--profile` 显式指定为 `--profile 8g`。

### 怎么检查环境是否安装正常
在项目根目录运行自检脚本，看到全部检查通过即可正常使用：

```powershell
uv run python scripts/verify.py
```
