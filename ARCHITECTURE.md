# 项目架构说明

## 目录树

```text
lf_mask_annotator-v2/
├── cli/
│   ├── __init__.py
│   └── main.py
├── adapters/
│   ├── __init__.py
│   ├── depth_model.py
│   ├── filesystem.py
│   ├── hardware.py
│   ├── public_dataset.py
│   └── sam2_model.py
├── core/
│   ├── __init__.py
│   ├── disparity.py
│   ├── grid.py
│   ├── guided_filter.py
│   ├── manifest.py
│   ├── pipeline.py
│   ├── preview.py
│   ├── profiles.py
│   ├── propagation.py
│   ├── segmentation.py
│   └── types.py
├── scripts/
│   └── verify.py
└── tests/
    ├── test_algorithm_invariants.py
    ├── test_architecture.py
    ├── test_cleanliness.py
    ├── test_complex_occluder_bugfixes.py
    ├── test_grid_and_io.py
    ├── test_manifest.py
    ├── test_preview.py
    ├── test_profiles.py
    ├── test_refine.py
    └── test_sam2_and_physics.py
```

## Python 文件职责表

| 文件路径 | 所属层级 | 核心职责 |
| --- | --- | --- |
| `cli/__init__.py` | 入口层 | 暴露 `cli` 包命名空间 |
| `cli/main.py` | 入口层 | 解析 `run`/`preview`/`manifest`/`refine` 参数，装配 `adapters/` 实例并调用 `core/pipeline.py` |
| `adapters/__init__.py` | 适配层 | 暴露 `adapters` 包命名空间 |
| `adapters/depth_model.py` | 适配层 | 封装 Depth-Anything-V2 本地加载、推理与显存释放 |
| `adapters/sam2_model.py` | 适配层 | 封装 SAM2.1-Hiera 本地缓存/直连加载、点框提示推理与显存释放 |
| `adapters/filesystem.py` | 适配层 | 实现 `input/` 只读扫描读取、`output/` 掩码/元数据/预览/清单写入与人工中心掩码读取 |
| `adapters/hardware.py` | 适配层 | 探测本地 CUDA 显存与设备类型，解析 `auto`/`8g`/`12g`/`48g` 生效档位 |
| `adapters/public_dataset.py` | 适配层 | 下载并转换 Stanford 与 EPFL 公开 15×15 光场真实样本 |
| `core/__init__.py` | 核心层 | 暴露 `core` 包命名空间 |
| `core/types.py` | 核心层 | 定义跨层协议接口（读写器、深度/分割器）与结果数据类 |
| `core/grid.py` | 核心层 | 定义 15×15 视角坐标、文件名解析、中心视角 `07_07` 与 225 视角完整性校验 |
| `core/profiles.py` | 核心层 | 定义三端显存档位规格、模型选型与安全批大小计算 |
| `core/guided_filter.py` | 核心层 | 实现彩色引导滤波（边缘保边平滑） |
| `core/disparity.py` | 核心层 | 实现视差符号判定、两级粗到精 4D 平面扫描、低纹理暗杆保边视差扩散、底部支撑面抑制与分块全分辨率轴向重聚焦优势计算 |
| `core/segmentation.py` | 核心层 | 实现局部对比度前景/背景区域提取、围合背景逐块负点采样、细长骨架同色端点外延补点、统一单链路 SAM2 主预测与局部裁剪大块召回、区域级窄缝与低深度背景整块扣孔、极小碎块/针孔清理及前景视差扩展 |
| `core/propagation.py` | 核心层 | 实现基于 Z-buffer 优先级的 225 视角批量前向传播与跨视角位移一致性计算 |
| `core/preview.py` | 核心层 | 实现中心视角半透明叠加图与 5×5 多视角拼接预览图渲染 |
| `core/manifest.py` | 核心层 | 汇总各场景元数据与异常检测结果并格式化 `manifest.csv` |
| `core/pipeline.py` | 核心层 | 编排批量分割、预览导出、清单导出与单场景中心掩码微调重传播主流程 |
| `scripts/verify.py` | 校验脚本 | 一键串联 Ruff 规范检查、Mypy 严格类型检查与 Pytest 架构/行为测试 |
| `tests/test_architecture.py` | 测试层 | 校验 `core/` 不导入 `adapters/`、`cli/` 及外部 IO/模型库 |
| `tests/test_cleanliness.py` | 测试层 | 校验源码无残留 `TODO`/`FIXME`、无空 `pass` 占位、无非法调试写法 |
| `tests/test_grid_and_io.py` | 测试层 | 测试 15×15 网格坐标校验、读写器与输入异常中文报错 |
| `tests/test_algorithm_invariants.py` | 测试层 | 测试四象限视差方向判定与 225 视角传播 Hypothesis 数学不变式 |
| `tests/test_profiles.py` | 测试层 | 测试三端档位解析单调性、批大小边界与分块视差一致性 |
| `tests/test_preview.py` | 测试层 | 测试中心叠加图与多视角拼接图尺寸及内容正确性 |
| `tests/test_manifest.py` | 测试层 | 测试 `manifest.csv` 列结构、场景覆盖与异常识别 |
| `tests/test_refine.py` | 测试层 | 测试中心掩码人工微调重传播、场景隔离与 Z-buffer 防吞没 |
| `tests/test_sam2_and_physics.py` | 测试层 | 测试斜坡抑制、区域级 4D 扣孔与防单像素噪点注入不变量、前景视差补齐、SAM2 适配与新旧真实样本对比 |
| `tests/test_complex_occluder_bugfixes.py` | 测试层 | 测试小视差量化、3px 窄缝扣孔保护厚杆、围合背景墙窗扣孔与负点提示、实体无碎块针孔、细线端点外延召回、8G 大图分块内存控制与 EPFL 复杂遮挡真样本 |

## 主链路与模块输入输出黑盒拆解

### 1. 批量遮挡分割链路（`run`）

```mermaid
flowchart LR
    A["cli/main.py"] --> B["adapters/hardware.py + core/profiles.py"]
    B --> C["adapters/filesystem.py"]
    C --> D["adapters/depth_model.py"]
    D --> E["core/disparity.py"]
    E --> F["core/segmentation.py + adapters/sam2_model.py"]
    F --> G["core/propagation.py"]
    G --> H["adapters/filesystem.py"]
```

| 阶段模块 | 输入 | 输出 |
| --- | --- | --- |
| `adapters/hardware.py` + `core/profiles.py` | 请求档位（`auto`/`8g`/`12g`/`48g`）与 GPU 显存 | `HardwareProfile`（深度/SAM2 模型 ID、精度、工作分辨率、分块大小） |
| `adapters/filesystem.py`（读） | `input/<场景>/00_00.png`~`14_14.png` | 225 视角完整性校验后的 `SceneMetadata` 与 RGB `uint8` 图像 |
| `adapters/depth_model.py` | 中心视角 `07_07.png` RGB | 归一化单目近景度图 `mono_closeness`（推理后释放显存） |
| `core/disparity.py` | 中心图、采样视角集合、`mono_closeness`、`work_max_side`、`disparity_chunk_size` | `DisparityEstimationResult`（全分辨率视差图、置信度、背景视差、轴向重聚焦残差、近景代价优势、底部支撑面抑制图） |
| `core/segmentation.py` + `adapters/sam2_model.py` | 中心图、`DisparityEstimationResult`、`mono_closeness` | `CenterSegmentationResult`（中心二值掩码、软过渡掩码、扩展前景视差、Z-buffer 优先级图） |
| `core/propagation.py` | 中心掩码、扩展前景视差、优先级图、225 视角坐标 | 225 张视角对齐二值/软过渡掩码与跨视角一致性指标 |
| `adapters/filesystem.py`（写） | 225 张掩码与场景元数据 | `output/<同名场景>/binary/`、`soft/` 与 `meta.json` |

### 2. 辅助链路（`preview` / `manifest` / `refine`）

| 命令 | 核心编排函数 | 输入 | 输出 |
| --- | --- | --- | --- |
| `preview` | `core/pipeline.py` -> `core/preview.py` | `input/<场景>/` 原图与 `output/<场景>/binary/`、`soft/` 掩码 | `output/<场景>/preview/` 中心叠加图与 5×5 多视角网格预览图 |
| `manifest` | `core/pipeline.py` -> `core/manifest.py` | `input/` 场景列表与 `output/` 各场景产物及 `meta.json` | `output/manifest.csv`（固定 8 列，逐场景统计状态与异常） |
| `refine` | `core/pipeline.py` -> `core/segmentation.py` -> `core/propagation.py` | 指定场景名、人工微调中心掩码、`input/<场景>/` | 仅更新目标场景 `output/<场景>/` 全部 225 张掩码、`meta.json` 与 `preview/` |
