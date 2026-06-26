"""
石头颗粒物合成数据集生成器 - 配置文件
用于堰塞坝预警系统的模式识别模型训练
"""

import os

# ==================== 项目路径配置 ====================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "dataset")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
MASKS_DIR = os.path.join(OUTPUT_DIR, "masks")
ANNOTATIONS_DIR = os.path.join(OUTPUT_DIR, "annotations")

# ==================== 渲染配置 ====================
RENDER_CONFIG = {
    # 输出图像尺寸
    "image_width": 1024,
    "image_height": 1024,

    # 渲染引擎: 'CYCLES' (高质量, 慢) | 'EEVEE' (快速, 实时)
    "render_engine": "EEVEE",

    # Cycles采样数 (仅CYCLES引擎有效)
    "cycles_samples": 64,

    # 输出格式
    "output_format": "PNG",

    # 色彩管理 (Standard保证干净色彩, 不引入AgX柔化)
    "color_management": "Standard",

    # 是否启用抗锯齿
    "use_antialiasing": True,

    # 曝光值 (固定-0.75压暗整体亮度, 解决过曝发白)
    "exposure": -0.75,

    # 渲染后校准 (对比度+亮度+锐化, 保证每张图风格一致)
    "post_processing": {
        "enable_calibration": True,     # 统一色阶校准
        "contrast": 1.10,              # 对比度+10%
        "brightness": 0.0,             # 亮度居中(不偏移)
        "enable_sharpen": True,        # 轻微锐化强化边缘
        "sharpen_factor": 0.2,         # 锐化强度0.2
    },
}

# ==================== 数据集划分配置 ====================
DATASET_SPLIT = {
    "train_ratio": 0.7,      # 训练集比例
    "val_ratio": 0.15,       # 验证集比例
    "test_ratio": 0.15,      # 测试集比例
    "total_images": 1000,    # 总生成图像数量（可根据需要调整）
}

# ==================== 石头颗粒配置 ====================
ROCK_CONFIG = {
    # 每张图像中的石头数量范围 (模拟密集堆积场景)
    "rocks_per_image": {"min": 20, "max": 60},

    # 石头类型及权重 (权重越高出现概率越大)
    "rock_types": {
        "pebble": {        # 卵石/鹅卵石
            "weight": 0.35,
            "size_range": {"min": 0.02, "max": 0.08},  # 相对场景大小
            "roughness_range": {"min": 0.3, "max": 0.6},
        },
        "gravel": {       # 碎石/砾石
            "weight": 0.35,
            "size_range": {"min": 0.01, "max": 0.04},
            "roughness_range": {"min": 0.5, "max": 0.8},
        },
        "boulder": {      # 岩块/大石块
            "weight": 0.20,
            "size_range": {"min": 0.05, "max": 0.15},
            "roughness_range": {"min": 0.4, "max": 0.7},
        },
        "fragment": {     # 岩石碎片/角砾
            "weight": 0.10,
            "size_range": {"min": 0.005, "max": 0.02},
            "roughness_range": {"min": 0.6, "max": 0.9},
        },
    },

    # 粒径分类阈值 (米为单位，用于标注粒径类别)
    "size_categories": {
        "tiny": {"max_size": 0.02, "label": "微粒 (<2cm)"},
        "small": {"min_size": 0.02, "max_size": 0.05, "label": "小颗粒 (2-5cm)"},
        "medium": {"min_size": 0.05, "max_size": 0.10, "label": "中颗粒 (5-10cm)"},
        "large": {"min_size": 0.10, "label": "大颗粒 (>10cm)"},
    },

    # 粒径级配分布 (符合真实堰塞坝级配特征: 小颗粒远多于大颗粒)
    "size_distribution": {
        "tiny": 0.35,     # 35%
        "small": 0.35,    # 35%  (tiny+small=70%)
        "medium": 0.20,   # 20%
        "large": 0.10,    # 10%
    },

    # 真实岩石色调 (4种基础色调, 低饱和度, 移除马卡龙色调)
    "rock_color_presets": {
        "gray_white": {   # 灰白色 (花岗岩类)
            "base": (0.55, 0.53, 0.50, 1.0),
            "variation": 0.08,
            "saturation_range": (0.02, 0.08),
        },
        "earth_yellow": { # 土黄色 (砂岩/泥岩类)
            "base": (0.50, 0.42, 0.28, 1.0),
            "variation": 0.08,
            "saturation_range": (0.10, 0.20),
        },
        "blue_gray": {    # 青灰色 (石灰岩/板岩类)
            "base": (0.38, 0.40, 0.42, 1.0),
            "variation": 0.06,
            "saturation_range": (0.02, 0.08),
        },
        "brown_gray": {   # 褐灰色 (风化岩/泥岩类)
            "base": (0.35, 0.28, 0.22, 1.0),
            "variation": 0.08,
            "saturation_range": (0.08, 0.15),
        },
    },

    # 泥土附着效果 (石头底部、缝隙处的沙土污渍)
    "dirt_effect": {
        "enabled": True,
        "bottom_darkness": 0.4,      # 底部变暗系数
        "dirt_color": (0.25, 0.20, 0.14, 1.0),  # 泥土颜色
        "dirt_coverage": 0.35,       # 泥土覆盖比例
    },

    # 形状不规则性强化参数
    "shape_irregularity": {
        "noise_strength_multiplier": 2.0,  # 噪声变形强度倍数
        "edge_breakage": True,             # 碎石棱角破碎
        "gap_probability": 0.15,           # 缺口/凸起出现概率
    },
}

# ==================== 场景配置 ====================
SCENE_CONFIG = {
    # 地面平面大小 (对齐无人机GSD, 覆盖足够区域)
    "ground_size": 12.0,

    # 地面材质选项 (土石混合地表, 移除纯色沙/混凝土)
    "ground_textures": ["soil_gravel", "earth_rock", "weathered_soil"],

    # 地表起伏参数 (不平整地表)
    "ground_undulation": {
        "enabled": True,
        "strength": 0.08,        # 起伏强度
        "noise_scale": 3.0,      # 起伏频率
    },

    # 干扰物配置 (枯草、细树枝, 占比<5%)
    "debris_objects": {
        "enabled": True,
        "max_count": 8,           # 最大干扰物数量
        "types": ["dead_grass", "twig"],
        "area_ratio_max": 0.05,   # 占画面面积上限
    },

    # 摄像机配置 (90度垂直向下正射视角, 模拟无人机正射拍摄)
    "camera": {
        # 使用正交相机 (正射投影, 无透视畸变)
        "type": "ORTHO",
        # 正交相机覆盖范围 (米, 对齐真实GSD)
        "ortho_scale": 10.0,
        # 拍摄高度 (拉远高度, 减弱畸变)
        "height_range": {"min": 10.0, "max": 15.0},
        # 俯仰角固定90度 (垂直向下)
        "pitch": 90,
        # 水平偏移范围 (模拟无人机位置漂移)
        "horizontal_offset_range": {"min": -1.0, "max": 1.0},
        # 旋转角范围 (模拟无人机航向变化)
        "yaw_range": {"min": 0, "max": 360},
    },

    # 光照配置 (太阳45度固定, 方位角30-60随机, 硬阴影, 强度降50%)
    "lighting": {
        # 主光源强度范围 (降低至原来50%, 避免过曝)
        "sun_intensity_range": {"min": 1.5, "max": 2.5},

        # 太阳高度角固定45度 (产生清晰方向统一的硬阴影)
        "sun_angle_elevation": {"min": 45, "max": 45},
        # 方位角30-60度随机
        "sun_angle_azimuth": {"min": 30, "max": 60},

        # 环境光强度 (0.2-0.3, 弱补光维持明暗对比)
        "ambient_intensity_range": {"min": 0.2, "max": 0.3},
        "ambient_intensity": 0.25,

        # 硬阴影模式 (光源尺寸极小, 阴影边缘锐利)
        "sun_angle_size": 0.1,  # 度, 极小值产生硬阴影

        # 是否使用HDRI环境贴图
        "use_hdri": False,
    },

    # 背景配置 (无人机正射视角向下, 不应出现天空)
    "background": {
        # 正射视角下背景不可见, 设置为地表色调避免边缘漏色
        "colors": [
            (0.30, 0.25, 0.18, 1.0),  # 深土色
            (0.35, 0.28, 0.20, 1.0),  # 灰褐色
        ],
    },
}

# ==================== COCO标注配置 ====================
COCO_CONFIG = {
    "dataset_info": {
        "description": "石头颗粒物检测数据集 - 无人机正射拍摄堰塞坝表层场景",
        "version": "2.0",
        "year": 2026,
        "contributor": "Synthetic Data Generator",
        "date_created": "",
    },
    # 类别定义 (单类别 rock, 粒径通过掩码测量算法后续计算)
    "categories": [
        {"id": 1, "name": "rock", "supercategory": "particle"},
    ],
}

# ==================== Ollama/Qwen 配置 ====================
OLLAMA_CONFIG = {
    "enabled": True,
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:7b",  # 或 qwen2.5:14b 更高质量
    "validation_interval": 50,  # 每N张图验证一次
    "prompt_template": """你是一个岩石颗粒数据集质量评估专家。请分析以下生成的石头颗粒图像数据统计信息，
评估数据质量并给出建议。

统计数据：
- 图像编号: {image_id}
- 石头数量: {num_rocks}
- 各类石头分布: {distribution}
- 平均粒径: {avg_size}
- 粒径范围: {size_range}
- 标注框数量: {num_annotations}
- 图像覆盖面积比: {coverage_ratio}%

请从以下维度评估（每项1-10分）：
1. 多样性：石头形状、大小、颜色的多样性
2. 真实感：图像是否接近真实拍摄效果
3. 标注质量：边界框和分割掩码的准确性
4. 分布合理性：粒径分布是否符合自然规律
5. 整体可用性：是否适合训练目标检测模型

给出总分和改进建议。""",
}

# ==================== 高级选项 ====================
ADVANCED_CONFIG = {
    # 是否使用实例分割掩码 (除了边界框外)
    "generate_segmentation_masks": True,

    # 掩码输出格式: 'png' (每个物体单独文件) | 'combined' (合并为一幅彩色图)
    "mask_format": "png",

    # 是否在图像上叠加调试信息 (仅开发阶段使用)
    "debug_overlay": False,

    # 随机种子 (None表示不固定种子)
    "seed": None,

    # 并行渲染进程数 (Blender不支持真正的并行渲染, 此参数控制批处理)
    "batch_size": 10,

    # 日志级别
    "log_level": "INFO",

    # 碰撞检测重叠阈值 (允许石块部分重叠遮挡, 模拟真实堆积状态)
    # 值越小允许重叠越多 (0.3=允许重叠70%, 0.5=允许重叠50%)
    "collision_overlap_factor": 0.3,
}
