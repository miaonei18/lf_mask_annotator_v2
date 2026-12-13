# 用户视角功能白名单

## 一句话目标
- 自动将 `input/` 下每套 15×15 光场子孔径 PNG 阵列分割为二值或软过渡遮挡掩码并输出到同名 `output/` 目录，以最小人工成本构建基准数据集。

## 批准红线
1. 绝不处理错文件：不改动 `input/` 原图，`input/` 与 `output/` 场景文件夹及 `00_00.png`~`14_14.png` 全视角严格一一对应，准确识别中心视角 `07_07.png` 与视角移动方向，不跳过任何文件夹或视角。
2. 绝不输出低质量掩码：前景遮挡与背景不可倒置或漏检，输出与原图分辨率严格一致，跨视角掩码位移符合视差物理规律，不在传播中异常跳动或大幅变形。
3. 绝不推高人工成本：批量处理全程无人值守不暂停，不要求逐视角或全量中心视角人工微调，仅支持对少数难例可选微调中心视角并自动重传播。
4. 严守数据安全：全部图像读取、模型推理与掩码保存严格在本地完成，绝不上传或泄露任何用户数据与信息。

## 功能白名单表
状态取值：TODO 未做 | WAITING_EXTERNAL 缺外部条件（adapters/ 显式抛错，禁 mock） | PASS_PUBLIC 公开真实样本通过 | PASS_FINAL 正式真实样本通过

| 编号 | 功能名 | 启动命令及输入输出位置 | 真实运行判定标准 | 状态 |
| --- | --- | --- | --- | --- |
| F1 | 批量遮挡分割 | `uv run python -m cli.main run --input input --output output --mask-mode both --profile auto`（模式可选 `binary`/`soft`/`both`）；读 `input/<场景>/00_00.png`~`14_14.png`，写 `output/<场景>/binary/`、`soft/` | 当 `input/` 放入公开真实 15×15 PNG 阵列并运行命令时，应全程不暂停且不改动 `input/`，在 `output/<同名场景>/` 生成张数与分辨率严格一致、遮挡背景正确区分且跨视角位移连续的二值或软过渡掩码 | PASS_PUBLIC |
| F2 | 叠加预览图导出 | `uv run python -m cli.main preview --input input --output output`；读 `input/` 与 `output/`，写 `output/<场景>/preview/` | 当对已生成掩码的 `output/` 运行命令时，应在每个 `output/<场景>/preview/` 生成中心视角叠加图及多视角拼接预览图，肉眼可直接核对遮挡边缘与视角连续性 | PASS_PUBLIC |
| F3 | 批处理清单导出 | `uv run python -m cli.main manifest --input input --output output`；读 `input/` 与 `output/`，写 `output/manifest.csv` | 当对已处理目录运行命令时，应在 `output/manifest.csv` 逐场景列出场景名、视角数、分辨率、掩码模式、生效显存档位、遮挡占比与异常提示，不遗漏任何输入场景 | PASS_PUBLIC |
| F4 | 三端显存档位切换 | `uv run python -m cli.main run --input input --output output --mask-mode binary --profile 8g`（支持 `auto`/`8g`/`12g`/`48g`）；读 `input/`，写 `output/` | 当指定 `8g`/`12g`/`48g` 或 `auto` 运行真实样本时，应自动检测显存或按档位控制批大小与精度且稳定跑完不显存溢出，并在清单中记录实际生效档位 | PASS_PUBLIC |
| F5 | 中心视角微调重传播 | `uv run python -m cli.main refine --scene <场景名> --center-mask <07_07掩码> --input input --output output --mask-mode both`；更新 `output/<场景名>/` | 当对单个难例场景提供人工修正的 `07_07.png` 掩码并运行命令时，应按视角坐标自动重传播并更新该场景全部 225 张掩码与预览图，且不改动其他场景及 `input/` 原图 | PASS_PUBLIC |

## 外部条件表
- Python/uv 与静态检查工具（ruff/mypy/pytest）：已就位
- 开源深度与 SAM2 分割模型权重（Depth-Anything-V2 与 SAM2.1-Hiera，本地缓存或直连）：已就位
- 本地 4060 8GB / 实验室 3080ti 12GB / 服务器 4090 48GB GPU 算力档位：已就位
- 课题组 200 套真实 15×15 光场子孔径数据集：暂用公开替代样本（Stanford 与 EPFL 公开 15×15 光场）

## 用户视角状态图
```mermaid
flowchart LR
    U1["放入 input/ 光场阵列"] --> U2["批量自动分割并生成掩码"]
    U2 --> U3["查看预览图与清单"]
    U3 -->|"全部合格"| U5["验收 output/ 基准数据集"]
    U3 -->|"少数难例需修正"| U4["仅微调中心视角 07_07.png 并重传播"]
    U4 --> U3
```
