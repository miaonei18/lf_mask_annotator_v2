# 项目架构说明

本文档说明 `lf_mask_annotator-v2` 的光场物理前提、核心算法设计、辅助链路机制与工程分层边界，内容与现行 v2.2 代码实现严格一致。

## 1. 4D 光场几何前提

系统输入为 15×15 规则阵列光场图像集合 $\{I_{u,v} \in [0,1]^{H \times W \times 3} \mid u,v \in \{0,\dots,14\}\}$，单场景固定包含 225 个视角，文件命名为 `{u:02d}_{v:02d}.png`。中心视角固定为 $(u_0, v_0) = (7, 7)$，对应图像记为 $I_c = I_{7,7}$。任意视角相对中心视角的角坐标偏移定义为：

$$\Delta u = u - 7, \qquad \Delta v = v - 7$$

视差估计阶段仅在穿过中心视角的 4 条对称轴线上采样最多 56 个非中心视角，包含水平轴（$\Delta u = 0$）、垂直轴（$\Delta v = 0$）、主对角轴（$u = v$）与反对角轴（$u + v = 14$），并自动剔除平均亮度不超过 $10^{-3}$ 的全黑无效视角。

在针孔阵列平面假设下，中心视角像素 $p=(x,y)$ 在标量视差 $d(p)$ 处向目标视角 $(u,v)$ 投影的像素位移为：

$$\Delta x_{u,v}(p) = \Delta v \cdot s_v \cdot d(p), \qquad \Delta y_{u,v}(p) = \Delta u \cdot s_u \cdot \alpha \cdot d(p)$$

其中 $s_v, s_u \in \{+1, -1\}$ 为水平与垂直视差符号，$\alpha \in [0.5, 2.0]$ 为纵横视差纵横比。不同光场数据集的相机排布方向不同，系统通过加权相关系数自动校准 $(s_v, s_u)$，保证更大的 $d(p)$ 一律对应更近的前景目标。

## 2. 方法总览

给定单场景 225 视角 RGB 光场 $\{I_{u,v}\}$ 与硬件档位配置，系统目标是输出与全部 225 个视角像素对齐的前景遮挡二值掩码 $\{M_{u,v} \in \{0,255\}^{H \times W}\}$、软过渡掩码 $\{A_{u,v} \in [0,255]^{H \times W}\}$ 及场景元数据 `meta.json`。

核心批处理流水线（`run`）由 3 个顺序算法阶段组成：阶段一结合单目深度先验与 4D 平面扫描估计全分辨率视差与重聚焦物理线索；阶段二融合光场物理线索与 SAM2.1 分割中心视角前景遮挡物；阶段三基于软 Z-Buffer 优先级将中心掩码传播至全部 225 个视角。三条辅助链路（`refine`、`preview`、`manifest`）复用上述核心算子完成人工微调重传播、可视化核查与批量质检。

```mermaid
flowchart LR
    IN["输入 15x15 光场阵列"] --> MONO["Depth-Anything-V2 单目近景度"]
    IN --> S1["阶段一: 4D 视差估计与支撑面抑制"]
    MONO --> S1
    S1 --> S2["阶段二: 物理引导中心视角分割"]
    MONO --> S2
    SAM["SAM2.1 点框提示推理"] --> S2
    S2 --> S3["阶段三: 软 Z-Buffer 多视角传播"]
    S1 --> S3
    S3 --> OUT["输出 225 视角 binary/soft 与 meta.json"]
    REF["refine 人工中心掩码"] --> S3
    OUT --> AUX["preview 预览拼接 / manifest 清单质检"]
```

## 3. 核心算法设计

### 3.1 多视角 4D 视差估计

该阶段位于 `core/disparity.py` 与 `core/guided_filter.py`，入口为 `estimate_light_field_disparity`。直接做单尺度光场匹配存在四类难点：前景遮挡边缘会导致半数视角被遮挡、均匀暗杆内部缺乏纹理、底部连续桌面或地面与前景遮挡物具有相近的大视差、工作分辨率下的视差图会抹平 2–4 px 的背景窄缝。算法按 5 步依次消解上述问题。

#### 遮挡鲁棒 4D 平面扫描

图像先缩放到受档位限制的工作分辨率（`work_max_side` 为 512、640 或 768）。对每个候选视差 $d$，将各采样视角 RGB 图像与 Sobel 亮度梯度双线性扭曲至中心视角坐标系，计算单视角截断匹配代价：

$$C_i(p, d) = 0.65 \min\!\big(\|\tilde{I}_i(p;d) - I_c(p)\|_1,\, 0.25\big) + 0.35 \min\!\big(\|\tilde{G}_i(p;d) - G_c(p)\|_1,\, 0.15\big)$$

越界像素代价固定为 $0.35$。为抑制遮挡边界的离群视角干扰，系统对 $N$ 个视角的代价按升序排列，仅取最小的 $k = \max(2, \min(N, \lfloor (N+1)/2 \rfloor))$ 个视角均值作为聚合代价。随后在代价体上按 `disparity_chunk_size` 分块执行精确 3×3 彩色引导滤波（半径 $r=2$，正则 $\varepsilon=5\times 10^{-4}$），再以最小代价索引配合抛物线亚像素插值得到视差 $d_{\text{lf}}(p)$。像素置信度由代价余量与梯度纹理权重相乘得到：

$$c_{\text{lf}}(p) = \text{clip}\!\left(\frac{C_{\text{med}}(p) - C_{\min}(p)}{C_{\text{med}}(p) + 10^{-4}}, 0, 1\right) \cdot \text{clip}\!\left(\frac{\|\nabla I_c(p)\|_2}{\max(Q_{85}(\|\nabla I_c\|), 10^{-4})}, 0, 1\right)$$

#### 两级粗到精自适应扫描

算法先在水平轴（$\Delta u = 0$）与垂直轴（$\Delta v = 0$）执行 1D 粗扫描（范围 $[-d_{\max}, d_{\max}]$，步长约 $0.20$），计算与单目近景度 $m(p)$ 的加权相关系数符号以确定 $(s_v, s_u)$，并在双轴高置信前 30% 区域通过中位绝对偏差比值估计纵横比 $\alpha$。随后在全部有效轴向视角上执行 4D 粗扫描，取可靠像素（$c \ge \max(0.05, Q_{50}(c))$）的 2%–98% 分位区间向外扩展形成自适应细扫描范围（步长 $\in [0.03, 0.15]$，层数 21–141），完成 4D 细扫描。

#### 边缘保边扩散与单目仿射融合

针对低纹理暗杆内部视差置信度低的问题，系统以高置信边缘像素（$c_{\text{lf}} \ge \text{clip}(0.65 Q_{75}(c_{\text{lf}}), 0.06, 0.18)$）为种子，在 8 邻域颜色相似度门控（$\exp(-\|I_p - I_q\|_2^2 / (2 \times 0.032^2))$，且 $\|I_p - I_q\|_2^2 \le 0.0055$、排除远暗背景）下执行 36 轮迭代扩散，得到扩散视差 $d_{\text{diff}}(p)$ 与置信度 $c_{\text{diff}}(p)$。接着通过 5 轮 Huber IRLS 拟合单目近景度到光场视差的非负仿射映射 $a \cdot m(p) + b$（$a \ge 0$），并按置信度加权融合：

$$d_{\text{fused}}(p) = w(p)\,d_{\text{diff}}(p) + (1 - w(p))(a\,m(p) + b), \qquad w(p) = \text{clip}\!\left(\frac{\max(c_{\text{lf}}(p), c_{\text{diff}}(p))}{Q_{80}(c_{\text{lf}})}, 0, 1\right)^{0.7}$$

系统取远景高置信像素的 45% 分位值作为全局背景视差 $d_{\text{bg}}$。

#### 底部支撑面斜坡抑制

桌面、地面等底部连续支撑面在近端视差较大，易被误判为前景遮挡物。算法在综合深度图（视差跨度大于 $0.25$ 时取 $0.35 d_{\text{norm}} + 0.65 m$，否则取 $m$）的下部区域 $y \in [0.68, 0.94]$ 筛选垂向梯度平稳的斜坡种子，使用穷举 3 点 RANSAC（最多 18 个均匀采样点）加 5 轮 Huber IRLS 拟合平面 $\hat{z}(x,y) = k_y y + k_x x + b_0$。若拟合内点在底部带覆盖率达到 15%，则剔除强颜色边缘、保留与图像底部 4% 区域连通的平面连通域，经闭运算与高斯平滑生成支撑面抑制权重 $S(p) \in [0, 1]$。

#### 全分辨率轴向重聚焦优势

系统将融合视差与抑制图双线性上采样至原分辨率，经全分辨率彩色引导滤波（$r=2, \varepsilon=5\times 10^{-4}$）恢复锐利边界。随后沿水平轴与垂直轴分块计算原分辨率最小-$k$ 视角 L1 扭曲误差：分别在恒定背景视差 $d_{\text{bg}}$ 下得到行/列背景重聚焦误差 $(e_{b,r}, e_{b,c})$，在钳位近景视差图下得到行/列近景误差 $(e_{n,r}, e_{n,c})$。由此导出背景重聚焦残差 $R_{\text{bg}}(p) = \text{clip}(\min(e_{b,r}, e_{b,c}) / 0.18, 0, 1)$ 与带符号近景代价优势 $A_{\text{near}}(p)$（正值代表近景假设显著优于背景假设，负值代表像素属于穿透背景或窄缝）。

### 3.2 物理引导中心视角分割

该阶段位于 `core/segmentation.py` 与 `adapters/sam2_model.py`，入口为 `segment_center_occlusion`。单靠深度阈值会令细丝断裂且在低深度纹理区误标，单靠通用分割模型 SAM2 缺乏深度分层意识、容易把窄缝和围合背景窗格连成一整块。系统将 4D 物理线索作为 SAM2 的提示生成器、候选评分器与区域级后验刻蚀器。

#### 物理线索融合与三区发现

当视差动态范围 $P_{99}(d) - P_{01}(d) > 0.25$ 时，基础近景度取 $B(p) = 0.65 d_{\text{norm}}(p) + 0.35 m_{\text{norm}}(p)$，否则回退为 $m_{\text{norm}}(p)$。叠加近景残差与支撑面抑制后得到抑坡近景度：

$$U(p) = \text{clip}\!\big(\max(B(p), 0.85\,R_{\text{near}}(p)) \cdot (1 - 0.85\,S(p)),\, 0,\, 1\big)$$

系统将满足 $A_{\text{near}}(p) < -a_{\text{lo}}$ 且 $R_{\text{bg}}(p) < 0.22$ 的区域标为确信背景；在非支撑面、非确信背景区域执行 Otsu 阈值切分，并与相对局部 25% 背景分位的局部对比度召回（兼顾高对比窄杆与形态学开运算筛出的细长结构）合并，得到前景核心 $F_{\text{core}}$、支撑面核心 $S_{\text{core}}$（$S \ge 0.72$）与背景核心 $B_{\text{core}}$。

#### 细长骨架端点外延

对于面积在 $[16,\, 0.08 HW]$、欧氏距离变换最大半径不超过 8.5 px 且对角线长度不小于 14 px 的细长前景连通域，算法从最远骨架端点沿局部切向以 2 px 步长向外追踪（法向搜索 $[-2, +2]$ px）。追踪仅接受与端点中值颜色差不超过 $0.14$ 的像素，遇 $F_{\text{core}}$、支撑面（$S \ge 0.40$）、背景重聚焦确认区（$A_{\text{near}} < -0.015$ 且 $R_{\text{bg}} < 0.05$）或两侧对比度低于 $0.12$ 时停止，输出外延细丝掩码与最多 10 个补充正提示点。

#### 物理评分 SAM2 提示与局部裁剪召回

系统从 $F_{\text{core}}$ 距离变换脊线执行最远点采样（最多 14 点）并拼入细丝正点作为正提示；从腐蚀后的 $S_{\text{core}}$（最多 4 点）、被前景围合或邻接的 $B_{\text{core}}$ 连通域质心（最多 6 点）及腐蚀后的 $B_{\text{core}}$（最多 4 点）构建负提示；由宽前景区外扩生成提示框。对 SAM2 返回的多候选掩码，按物理对齐总分择优：

$$J = b_{\text{align}} + 0.55\,\text{IoU}_{\text{sam}} + 1.25\,\text{IoU}_{\text{phys}} + 0.35\,\Delta_{\text{prompt}} - 0.60\,L_{\text{sup}} - 1.40\,L_{\text{bg}}$$

其中 $L_{\text{sup}}$ 与 $L_{\text{bg}}$ 分别为候选掩码渗入支撑面和确信背景的比例。主预测完成后，系统进入最多 20 轮局部裁剪迭代召回：定位尚未覆盖的前景或细丝簇（概率低于 $0.45$），带边距裁切后再次调用 SAM2 候选推理，仅当新候选满足背景渗漏、支撑面渗漏与覆盖率门限时以逐像素取大方式并入。若 `sam2_segmenter` 不可用，流程回退至基于 Otsu 阈值的 Sigmoid 软分割。

#### 区域级扣孔与前景视差外扩

为避免逐像素扣孔在实体表面注入椒盐噪点，所有 4D 物理修剪均在连通域级别执行：

1. 窄缝刻蚀：在 SAM2 前景内对比像素与 19×19 邻域前景锚点色差，筛选宽度不超过 6.5 px、色差显著（像素 $\ge 0.16$ 且均值 $\ge 0.22$）、平均 $A_{\text{near}} < -0.005$ 且平均 $R_{\text{bg}} \le 0.36$ 的细长连通域整体刻除，并在后续填孔中永久保护。
2. 宽背景洞刻蚀：对低近景度、低单目深度、低 $A_{\text{near}}$ 且低 $R_{\text{bg}}$ 的较宽连通域（距离变换最大值 $\ge 3.5$ px）整块刻除。
3. 支撑面衰减与碎块清理：按支撑面斜坡权重衰减概率，清除小于 $\max(24,\, 1.8\times 10^{-4} HW)$ 的孤立碎块并填补非边界、非窄缝的小针孔，随后经彩色引导滤波（$r \in \{1,2\}, \varepsilon=5\times 10^{-4}$）输出中心二值掩码 $M_c$ 与软过渡掩码 $A_c$。

最后，算法通过带索引欧氏距离变换将前景内高置信视差最近邻外扩至全部前景像素（$A_c > 0.05$）得到传播视差图 $d_{\text{prop}}$，并构造分层深度优先级图 $P(p)$：前景像素线性映射至 $[0.60, 1.0]$，背景像素映射至 $[0.0, 0.40]$，供阶段三解决遮挡竞争。

### 3.3 软 Z-Buffer 多视角传播

该阶段位于 `core/propagation.py`，入口为 `propagate_masks_batch`，由 `core/pipeline.py` 按显存安全批大小分批调用。若直接按中心视差反采目标视角，去遮挡区域无法区分新露出的背景与前景边缘，且背景位移易覆盖近景遮挡物。算法采用“前向软 Z-Buffer 泼溅 + 反向采样 + 目标图窄带贴边”三步传播。

对目标视角 $(u,v)$，先计算中心视角位移场 $(\Delta x, \Delta y) = (d_{\text{prop}} s_v \Delta v,\; d_{\text{prop}} s_u \alpha \Delta u)$ 并做边缘复制填充。随后将每个中心像素正向投影到目标位置 $(x + \Delta x, y + \Delta y)$，以双线性权重乘以深度优先级指数权重向周围 4 个整数像素泼溅累积：

$$w_{\text{splat}}(p) = w_{\text{bil}} \cdot \exp\!\big(16.0 \cdot \text{clip}(P(p), 0, 1)\big)$$

前景像素因 $P(p) \ge 0.60$ 在指数权重下绝对主导遮挡竞争，归一化后得到目标视角位移场 $(\hat{\Delta x}, \hat{\Delta y})$ 与累计覆盖度 $C_{\text{cov}}$。接着在目标视角坐标 $(x - \hat{\Delta x}, y - \hat{\Delta y})$ 上双线性采样中心软掩码 $A_c$，并将去遮挡空白区（$C_{\text{cov}} < 0.05$）直接置零。当提供目标视角原图 $I_{u,v}$ 时，算法仅在 5×5 膨胀后的半透明过渡带（$0.02 < A_{u,v} < 0.98$）内施加由 $I_{u,v}$ 引导的彩色引导滤波（$r=2, \varepsilon=2\times 10^{-3}$），使掩码边缘贴合目标视角真实物边同时保持内部掩码不变。

全部 225 个视角写出后，系统沿中心行（$u=7$）与中心列（$v=7$）计算相邻视角按前景视差平移后的平均二值 IoU，作为跨视角几何一致性指标写入 `meta.json`。

## 4. 辅助命令与显存自适应

除 `run` 主链路外，三条辅助命令复用同一核心层算子：

| 命令 | 核心模块 | 算法与行为机制 |
| --- | --- | --- |
| `refine` | `core/pipeline.py`、`core/segmentation.py`、`core/propagation.py` | 读取人工修改后的单张中心掩码；若为严格 `{0, 255}` 二值图，则在 5×5 膨胀减腐蚀的窄带内执行彩色引导滤波并钳位在 $[0.502, 1.0]$ 与 $[0.0, 0.498]$，在不移动二值边界前提下合成软过渡；随后仅对目标场景重算视差、扩展前景视差、重传播 225 视角并刷新预览 |
| `preview` | `core/preview.py` | 采样固定 5×5 视角网格（行列索引 `0, 3, 7, 11, 14`，共 25 视角），渲染半透明叠加图（$\alpha=0.42$）与前景轮廓线，单瓦片最长边缩至 320 px 拼接并加黄框标出中心视角 |
| `manifest` | `core/manifest.py` | 扫描 `input/` 与 `output/`，核查视角数、分辨率一致性、PNG 可读性、`meta.json` 数值合法性、前景/背景视差倒置（$d_{\text{fg}} < d_{\text{bg}}$）与前景占比 $\in [0.01, 0.99]$，输出固定 8 列 `output/manifest.csv` |

显存自适应机制位于 `core/profiles.py` 与 `adapters/hardware.py`，按设备显存自动或手动切换档位，并在流水线中执行完 Depth-Anything-V2 推理后立即释放显存再加载 SAM2.1：

| 档位 | 单目深度模型 | SAM2.1 模型 | `work_max_side` | `disparity_chunk_size` | 基础 `view_batch_size` |
| --- | --- | --- | --- | --- | --- |
| `8g` / `cpu` | Depth-Anything-V2-Small | SAM2.1-Hiera-Tiny | 512 | 8 | 1 |
| `12g` | Depth-Anything-V2-Base | SAM2.1-Hiera-Small | 640 | 16 | 4 |
| `48g` | Depth-Anything-V2-Large | SAM2.1-Hiera-Base-Plus | 768 | 32 | 8 |

阶段三传播前，`compute_safe_view_batch_size` 还会按可用显存预算与图像分辨率 $(H, W)$ 动态封顶每批并发视角数（每视角预估峰值约 $192 \cdot H \cdot W$ 字节，总预算控制在显存 72% 减去模型预留空间之内），防止高分辨率光场在 8 GB 显卡上触发 OOM。

## 5. 工程分层与模块映射

项目采用三层单向依赖架构：`cli/` 负责参数解析与对象装配，`adapters/` 封装外部模型权重、文件系统、硬件探测与公开数据集下载，`core/` 承载全部光场几何、视差、分割、传播与校验算法。`core/` 严禁导入 `adapters/`、`cli/` 或任何外部 IO/模型库（`PIL`、`urllib`、`requests`、`httpx`、`transformers`、`huggingface_hub`），该红线由 `tests/test_architecture.py` 通过 AST 静态强制校验。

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

| 模块路径 | 所属层级 | 核心职责 |
| --- | --- | --- |
| `cli/main.py` | 入口层 | 解析 `run`/`preview`/`manifest`/`refine` 命令参数，装配 `adapters/` 实例并调用 `core/pipeline.py` |
| `adapters/depth_model.py` | 适配层 | 封装 Depth-Anything-V2 本地加载、中心图近景度推理与显存释放 |
| `adapters/sam2_model.py` | 适配层 | 封装 SAM2.1-Hiera 缓存加载、点框提示候选预测与显存释放 |
| `adapters/filesystem.py` | 适配层 | 实现 `input/` 只读扫描、`output/` 掩码/元数据/预览/清单写入与人工中心掩码读取 |
| `adapters/hardware.py` | 适配层 | 探测本地 CUDA 显存与设备类型，解析 `auto`/`8g`/`12g`/`48g` 生效档位 |
| `adapters/public_dataset.py` | 适配层 | 下载并转换 Stanford 与 EPFL 公开 15×15 光场真实样本 |
| `core/types.py` | 核心层 | 定义跨层协议接口与各阶段结构化结果数据类 |
| `core/grid.py` | 核心层 | 定义 15×15 视角坐标、文件名解析、中心视角 `07_07` 与 225 视角完整性校验 |
| `core/profiles.py` | 核心层 | 定义三端显存档位规格、模型选型与安全批大小计算 |
| `core/guided_filter.py` | 核心层 | 实现基于 3×3 RGB 协方差求逆的彩色引导滤波 |
| `core/disparity.py` | 核心层 | 实现阶段一全部 4D 平面扫描、保边扩散、单目对齐、底部斜坡抑制与全分辨率重聚焦优势计算 |
| `core/segmentation.py` | 核心层 | 实现阶段二三区发现、细丝外延、物理评分 SAM2 提示召回、区域级扣孔与前景视差外扩 |
| `core/propagation.py` | 核心层 | 实现阶段三软 Z-Buffer 前向泼溅、反向采样、目标图窄带贴边与跨视角位移 IoU 评估 |
| `core/preview.py` | 核心层 | 实现中心叠加图与 5×5 多视角拼接预览图渲染 |
| `core/manifest.py` | 核心层 | 汇总各场景元数据与异常检测结果并格式化 8 列 `manifest.csv` |
| `core/pipeline.py` | 核心层 | 编排 `run`/`preview`/`manifest`/`refine` 四条主链路与显存释放时序 |
| `scripts/verify.py` | 校验脚本 | 串联 Ruff、Mypy 严格类型检查与 Pytest 全部测试 |
| `tests/*.py` | 测试层 | 覆盖架构边界、代码清洁度、算法数学不变式、显存档位、复杂遮挡回归与辅助命令行为校验 |
