# 石头颗粒物合成数据集生成器

基于 **Blender 5.1 Python API** 的程序化合成数据生成工具，模拟无人机正射拍摄的真实堰塞坝表层石块场景，生成高质量标注图像数据集，支持 **COCO** 和 **YOLO** 双格式标注，专为堰塞坝预警系统的模式识别模型训练设计。

## 项目特点

- **无人机正射视角**: 90度垂直向下的正交相机，无透视畸变，对齐真实GSD
- **真实场景还原**: 土石混合不平整地表、枯草干扰物、太阳光45度硬阴影
- **程序化岩石纹理**: 多层噪声叠加凹凸质感、风化裂隙、泥土污渍，4种真实岩石色调
- **双格式标注**: 同时导出COCO和YOLO格式，单类别 `rock`
- **实例分割掩码**: 每个石头单独生成像素级分割掩码
- **边缘清晰锐利**: 关闭Bloom/景深/运动模糊，开启SSAO，固定曝光-0.75，对比度+10%
- **粒径级配**: tiny+small 70%、medium 20%、large 10%，符合真实堰塞坝级配

## 目录结构

```
data-image-build/
├── config.py              # 全局配置文件（渲染参数、石头配置、场景配置等）
├── rock_generator.py      # 石头生成器（程序化3D建模 + PBR材质）
├── scene_builder.py       # 场景构建器（地面、光照、摄像机、干扰物）
├── randomizer.py          # 随机化引擎（碰撞检测、级配分布控制）
├── renderer.py            # 渲染器（图像渲染、边界框提取、分割掩码）
├── coco_exporter.py       # COCO/YOLO标注导出器
├── generate.py            # 主生成脚本入口
├── run_generation.bat     # Windows CMD启动脚本
├── run_generation.ps1     # Windows PowerShell启动脚本（推荐）
├── fix_labels.py          # YOLO标签修复工具
├── ollama_validator.py    # Ollama质量验证模块
├── dataset_viewer.py      # 数据集可视化工具
├── requirements.txt       # Python依赖
└── dataset/               # 生成的数据集输出目录（运行后自动创建）
```

## 环境要求

### 必须安装

| 依赖 | 版本 | 说明 |
|------|------|------|
| **Blender** | 5.1+ | 核心渲染引擎，必须添加到系统PATH |

**Blender安装方法**:
1. 从 https://www.blender.org/download/ 下载 Blender 5.1
2. 安装后将Blender目录添加到系统环境变量PATH中
3. 验证：打开CMD输入 `blender --version`，能显示版本号即成功

### 可选安装

| 依赖 | 用途 | 安装命令 |
|------|------|---------|
| numpy + Pillow | 掩码合并、可视化 | `pip install numpy Pillow` |
| ultralytics | YOLO模型训练 | `pip install ultralytics` |
| Ollama + Qwen | 数据质量验证 | 见 [Ollama官网](https://ollama.ai) |

> **注意**: 生成数据集本身不需要安装任何Python包，Blender自带Python环境即可运行。上述可选依赖仅用于辅助工具和模型训练。

## 快速开始

### 第一步：确认Blender已安装

```cmd
blender --version
```

如果提示找不到命令，请将Blender安装路径添加到系统PATH，或手动修改 `run_generation.ps1` 中的搜索路径。

### 第二步：生成数据集

**PowerShell（推荐）**:
```powershell
cd d:\19701\Source\Repos\data-image-build
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 10
```

**CMD**:
```cmd
run_generation.bat --num_images 10
```

### 第三步：使用数据集训练

```bash
pip install ultralytics
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=1024
```

## 运行方式详解

### 方式1：PowerShell启动（推荐）

```powershell
# 基础用法 - 生成10张图，EEVEE引擎
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 10

# 生成100张图，CYCLES引擎（高质量，速度慢）
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 100 -Engine CYCLES

# 指定随机种子（可复现结果）
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 50 -Seed 42

# 详细日志输出
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 10 -LogLevel DEBUG

# 启用Ollama/Qwen质量验证
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -NumImages 100 -Validate

# 查看帮助
powershell -ExecutionPolicy Bypass -File run_generation.ps1 -Help
```

### 方式2：Blender命令行直接调用

```bash
# Blender已在PATH中
blender --background --python generate.py -- --num_images 10 --engine EEVEE

# 指定Blender路径
"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" --background --python generate.py -- --num_images 10

# 完整参数
blender --background --python generate.py -- --num_images 50 --engine EEVEE --seed 42 --log_level DEBUG
```

### 方式3：CMD启动

```cmd
run_generation.bat --num_images 10 --engine EEVEE
run_generation.bat -n 100 -e CYCLES
```

### 命令行参数

| 参数 | 简写 | 说明 | 默认值 |
|------|------|------|--------|
| `--num_images` | `-n` | 生成图像数量 | 1000 |
| `--engine` | `-e` | 渲染引擎 (EEVEE/CYCLES) | EEVEE |
| `--samples` | - | Cycles采样数 (仅CYCLES) | 64 |
| `--seed` | - | 随机种子 (-1=随机) | -1 |
| `--log_level` | - | 日志级别 (DEBUG/INFO/WARNING/ERROR) | INFO |
| `--validate` | - | 启用Ollama/Qwen质量验证 | 关闭 |
| `--help` | - | 显示帮助 | - |

## 配置说明

所有配置在 `config.py` 中统一管理，修改前请备份原文件。

### 渲染配置

```python
RENDER_CONFIG = {
    "image_width": 1024,           # 图像宽度
    "image_height": 1024,          # 图像高度
    "render_engine": "EEVEE",      # EEVEE快速 / CYCLES高质量
    "exposure": -0.75,             # 固定曝光(压暗整体亮度)
    "post_processing": {
        "contrast": 1.10,          # 对比度+10%
        "enable_sharpen": True,    # 轻微锐化
    },
}
```

### 石头配置

```python
ROCK_CONFIG = {
    "rocks_per_image": {"min": 20, "max": 60},  # 每张图石头数量
    "size_distribution": {          # 粒径级配
        "tiny": 0.35, "small": 0.35, "medium": 0.20, "large": 0.10
    },
    "rock_color_presets": {         # 4种真实岩石色调
        "gray_white": {...}, "earth_yellow": {...},
        "blue_gray": {...}, "brown_gray": {...},
    },
}
```

### 场景配置

```python
SCENE_CONFIG = {
    "camera": {
        "type": "ORTHO",            # 正交相机(正射投影)
        "ortho_scale": 10.0,        # 覆盖范围(米)
        "height_range": {"min": 10.0, "max": 15.0},
    },
    "lighting": {
        "sun_intensity_range": {"min": 1.5, "max": 2.5},  # 强度降50%
        "sun_angle_elevation": {"min": 45, "max": 45},    # 固定45度
        "sun_angle_azimuth": {"min": 30, "max": 60},      # 方位角随机
        "sun_angle_size": 0.1,                             # 硬阴影
    },
}
```

## 输出数据集文件详解

生成完成后，`dataset/` 目录包含以下文件：

| 文件/目录 | 格式 | 说明 |
|-----------|------|------|
| `images/` | PNG | 渲染图像 (1024x1024)，命名 `000000.png` ~ `000NNN.png` |
| `labels/` | TXT | YOLO标注，每行 `0 cx cy w h`（归一化坐标），与图像同名 |
| `masks/` | PNG | 实例分割掩码（黑白二值图），命名 `{image_id}_mask_{idx}_{type}.png` |
| `annotations/instances_train.json` | JSON | COCO格式训练集标注 (70%) |
| `annotations/instances_val.json` | JSON | COCO格式验证集标注 (15%) |
| `annotations/instances_test.json` | JSON | COCO格式测试集标注 (15%) |
| `annotations/dataset_report.json` | JSON | 数据集统计报告 |
| `data.yaml` | YAML | YOLO训练配置文件 |
| `train/` `val/` `test/` | - | 数据集划分子目录 |
| `DATASET_README.txt` | TXT | 自动生成的数据集说明 |
| `generation.log` | LOG | 生成日志 |

### YOLO标注格式

每行5个值，空格分隔：
```
0 0.512345 0.345678 0.083456 0.062345
```
- `0`: 类别ID（0=rock，单类别）
- `0.512345 0.345678`: 边界框中心坐标（归一化0-1）
- `0.083456 0.062345`: 边界框宽高（归一化0-1）

### COCO标注格式

```json
{
  "categories": [{"id": 1, "name": "rock"}],
  "annotations": [{
    "category_id": 1,
    "bbox": [234.5, 156.3, 85.2, 63.7],
    "attributes": {
      "rock_type": "gravel",
      "size_category": "small",
      "size_meters": 0.034
    }
  }]
}
```

## 数据集使用

### YOLO目标检测训练

```bash
pip install ultralytics

# 目标检测
yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=1024

# 实例分割
yolo segment train data=dataset/data.yaml model=yolov8n-seg.pt epochs=100 imgsz=1024
```

### COCO格式训练（Detectron2/MMDetection）

```python
from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances

register_coco_instances("rock_train", {}, "dataset/annotations/instances_train.json", "dataset/images")
```

## 辅助工具

### fix_labels.py - YOLO标签修复

数据集生成中途停止会导致labels丢失，从COCO JSON重新生成：

```bash
python fix_labels.py
```

### dataset_viewer.py - 数据集可视化

```bash
# 预览样本（带边界框）
python dataset_viewer.py --dataset_dir dataset --mode preview --num_samples 5

# 查看统计分布
python dataset_viewer.py --dataset_dir dataset --mode statistics

# 验证COCO格式
python dataset_viewer.py --dataset_dir dataset --mode validate
```

### ollama_validator.py - 质量验证

需要本地安装Ollama并部署Qwen模型：

```bash
python ollama_validator.py --dataset_dir dataset --mode batch
```

## 注意事项

### 1. Blender版本兼容性

本项目针对 **Blender 5.1** API进行了完整适配，不兼容旧版本：

- 引擎名从 `EEVEE` 改为 `BLENDER_EEVEE`
- `bmesh.from_mesh()` 改为实例方法
- `bpy.ops.render()` 改为 `bpy.ops.render.render()`
- `primitive_plane_add` 不支持 `subdivisions` 参数，改用 `primitive_grid_add`
- `scene.node_tree` 合成器API不兼容，色阶校准改用 `view_settings`
- Principled BSDF 属性名变更（`Specular` -> `Specular IOR Level`）

### 2. 生成速度

| 引擎 | 每张耗时（含掩码） | 适用场景 |
|------|-------------------|---------|
| EEVEE | ~8-12分钟 | 快速验证、大规模生成 |
| CYCLES | ~20-30分钟 | 高质量最终数据集 |

> 掩码生成会为每个石头单独渲染一次，石头越多耗时越长。20-60个石头/图时，掩码生成约占总耗时的80%。

### 3. 路径问题

- `data.yaml` 中的 `path` 为绝对路径，复制数据集到其他机器后需重新运行 `fix_labels.py` 修正
- 脚本中不含硬编码路径，所有路径基于 `config.py` 中的 `PROJECT_ROOT` 自动推导
- 如果Blender不在PATH中，修改 `run_generation.ps1` 的 `$SearchPaths` 添加你的安装路径

### 4. 中途停止

- Ctrl+C 停止后，已生成的图像保留，但标注可能不完整
- 运行 `python fix_labels.py` 从COCO JSON重新生成YOLO标签
- 重新运行生成脚本会**覆盖**已有图像（序号从000000开始）

### 5. 显存与内存

- EEVEE模式显存占用约1-2GB
- 石头数量上限60个/图时，内存峰值约4GB
- CYCLES + GPU模式需要NVIDIA显卡，显存建议4GB+

### 6. 标注精度

- 边界框通过3D->2D投影矩阵精确计算，与石块实际边缘严格对齐
- 色阶校准（曝光/对比度/Gamma）仅影响像素亮度，不改变几何投影
- 掩码渲染时隐藏其他物体，确保每个掩码仅包含目标石头区域

## 核心模块说明

### rock_generator.py - 石头生成器

程序化生成4种石头类型，使用纯bmesh方式（不进入编辑模式）：

| 石头类型 | 特点 | 出现权重 |
|---------|------|---------|
| pebble | 卵石，不规则椭球+缺口凸起 | 35% |
| gravel | 碎石，棱角分明+破碎边缘 | 35% |
| boulder | 岩块，风化裂隙+块状 | 20% |
| fragment | 碎片，扁平薄片+破碎 | 10% |

材质系统：3层噪声纹理（大尺度风化+颗粒感+裂隙）+ 泥土附着 + 高强度法线凹凸。

### scene_builder.py - 场景构建器

- **地面**: 土石混合地表（深灰褐/深土黄/深风化土），3层噪声纹理+微小起伏
- **光照**: 太阳光45度固定，方位角30-60随机，硬阴影，强度降50%
- **摄像机**: 正交相机，90度垂直向下，ortho_scale=10m
- **干扰物**: 枯草、细树枝（占比<5%）

### randomizer.py - 随机化引擎

- **级配控制**: 按tiny 35% / small 35% / medium 20% / large 10%采样
- **碰撞检测**: 重叠阈值0.3，允许部分遮挡模拟真实堆积
- **质量验证**: 场景覆盖率检查

### renderer.py - 渲染器

- **渲染设置**: 关闭Bloom/SSR/景深/运动模糊，开启SSAO，TAA 64采样
- **色阶校准**: 曝光-0.75 + Gamma 0.909（对比度+10%），通过view_settings全局生效
- **标注提取**: 相机MVP矩阵精确计算2D AABB
- **分割掩码**: 逐物体渲染白色掩码

## 许可证

本项目代码采用 **MIT** 许可证，生成的数据集采用 **CC BY 4.0** 许可证。
