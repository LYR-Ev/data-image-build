"""
随机化生成引擎
控制石头放置、场景变化、确保数据多样性和真实性
"""

import math
import random
import logging

try:
    import bpy
    from mathutils import Vector, BVHTree
    BLENDER_AVAILABLE = True
except ImportError:
    BLENDER_AVAILABLE = False

logger = logging.getLogger(__name__)


class RandomizerEngine:
    """
    随机化引擎 - 负责每张图像的随机化策略
    确保生成的数据集具有足够的多样性
    支持粒径级配分布控制 (tiny+small 70%, medium 20%, large 10%)
    """

    def __init__(self, rock_config, scene_config):
        self.rock_config = rock_config
        self.scene_config = scene_config
        self.size_distribution = rock_config.get("size_distribution", None)
        self._rng = random.Random()

    def set_seed(self, seed=None):
        """设置随机种子（用于可复现性）"""
        if seed is not None:
            self._rng = random.Random(seed)
            random.seed(seed)
        else:
            self._rng = random.Random()

    def generate_rock_placements(self, scene_bounds, ground_obj=None, overlap_factor=0.3):
        """
        生成石头的放置参数列表
        允许石块部分重叠遮挡, 模拟真实堆积状态

        Args:
            scene_bounds: 场景边界 (半径或半边长)
            ground_obj: 地面物体（用于精确高度检测）
            overlap_factor: 重叠阈值 (越小允许重叠越多, 0.3=允许重叠70%)

        Returns:
            list: [placement_dict, ...] 每个字典包含位置、类型、大小等
        """
        num_rocks = self._rng.randint(
            self.rock_config["rocks_per_image"]["min"],
            self.rock_config["rocks_per_image"]["max"]
        )

        placements = []
        occupied_zones = []  # 已占用区域 [(center_x, center_y, radius), ...]

        for i in range(num_rocks):
            placement = self._generate_single_placement(
                i, scene_bounds, occupied_zones, overlap_factor
            )
            if placement:
                placements.append(placement)
                occupied_zones.append((
                    placement["location"][0],
                    placement["location"][1],
                    placement["size"] * 0.8  # 占用半径略小, 允许重叠
                ))

        return placements

    def _generate_single_placement(self, index, bounds, occupied_zones, overlap_factor=0.3):
        """生成单个石头的放置参数"""
        max_attempts = 30

        for attempt in range(max_attempts):
            # 选择石头类型
            rock_type = self._weighted_random_type()

            # 根据级配分布控制粒径
            size = self._sample_size_by_distribution(rock_type)

            # 随机位置
            x = self._rng.uniform(-bounds * 0.85, bounds * 0.85)
            y = self._rng.uniform(-bounds * 0.85, bounds * 0.85)

            # 碰撞检测 (放宽阈值, 允许部分重叠遮挡)
            collision = False
            for ox, oy, orad in occupied_zones:
                dist = math.sqrt((x - ox) ** 2 + (y - oy) ** 2)
                min_dist = size + orad
                if dist < min_dist * overlap_factor:  # 允许大量重叠
                    collision = True
                    break

            if collision and attempt < max_attempts - 1:
                continue

            # Z坐标：基于大小计算在地面上方的高度
            z = size * 0.3 + index * 0.0002  # 微小偏移防止z-fighting

            return {
                "index": index,
                "type": rock_type,
                "size": size,
                "location": (x, y, z),
                "rotation": (
                    self._rng.uniform(0, math.pi * 2),
                    self._rng.uniform(0, math.pi * 2),
                    self._rng.uniform(0, math.pi * 2)
                ),
                # 粒径分类
                "size_category": self._categorize_size(size),
            }

        # 如果多次尝试都失败，强制放置
        angle = self._rng.uniform(0, 2 * math.pi)
        radius = bounds * 0.6
        rock_type = self._weighted_random_type()
        size = self._sample_size_by_distribution(rock_type)
        return {
            "index": index,
            "type": rock_type,
            "size": size,
            "location": (radius * math.cos(angle), radius * math.sin(angle), size * 0.3),
            "rotation": (0, 0, 0),
            "size_category": self._categorize_size(size),
        }

    def _sample_size_by_distribution(self, rock_type):
        """
        根据粒径级配分布采样石头尺寸
        tiny+small 70%, medium 20%, large 10%
        """
        type_config = self.rock_config["rock_types"][rock_type]
        size_min = type_config["size_range"]["min"]
        size_max = type_config["size_range"]["max"]

        # 如果没有级配配置, 回退到均匀采样
        if not self.size_distribution:
            return self._rng.uniform(size_min, size_max)

        # 按级配分布选择粒径类别
        categories = list(self.size_distribution.keys())
        weights = [self.size_distribution[c] for c in categories]
        chosen_cat = self._rng.choices(categories, weights=weights)[0]

        # 在选定类别范围内采样
        cat_config = self.rock_config["size_categories"][chosen_cat]
        cat_min = cat_config.get("min_size", 0)
        cat_max = cat_config.get("max_size", 1.0)

        # 限制在石头类型允许的范围内
        actual_min = max(cat_min, size_min)
        actual_max = min(cat_max, size_max)

        if actual_min >= actual_max:
            # 类别范围与类型范围不重叠, 使用类型范围
            return self._rng.uniform(size_min, size_max)

        return self._rng.uniform(actual_min, actual_max)

    def _weighted_random_type(self):
        """根据权重随机选择石头类型"""
        types = list(self.rock_config["rock_types"].keys())
        weights = [self.rock_config["rock_types"][t]["weight"] for t in types]
        return self._rng.choices(types, weights=weights)[0]

    def _categorize_size(self, size):
        """
        根据粒径大小分类
        返回类别名称和对应的COCO category_id
        单类别模式: 所有粒径统一 category_id=1 (rock)
        """
        categories = self.rock_config["size_categories"]

        if size <= categories["tiny"]["max_size"]:
            cat_name = "tiny"
        elif categories["small"]["min_size"] <= size <= categories["small"]["max_size"]:
            cat_name = "small"
        elif categories["medium"]["min_size"] <= size <= categories["medium"]["max_size"]:
            cat_name = "medium"
        else:
            cat_name = "large"

        # 单类别模式: 统一 category_id=1 (rock)
        return {
            "name": cat_name,
            "category_id": 1,  # 统一为 rock
            "label": categories[cat_name]["label"]
        }

    def get_camera_variation(self):
        """获取摄像机随机化参数 (正射视角)"""
        return {
            "height_offset": self._rng.uniform(-0.5, 0.5),
            "yaw_offset": self._rng.uniform(-5, 5),  # 航向微调
        }

    def get_lighting_variation(self):
        """获取光照随机化参数"""
        return {
            "sun_intensity_factor": self._rng.uniform(0.85, 1.15),
            "sun_angle_offset": (
                self._rng.uniform(-5, 5),    # 高度角微调
                self._rng.uniform(-20, 20),  # 方位角变化
            ),
        }


class DistributionController:
    """
    分布控制器 - 确保整个数据集中各类别分布均衡
    避免某些类别过少或过多
    """

    def __init__(self, total_images, rock_config):
        self.total_images = total_images
        self.rock_config = rock_config
        self.target_distribution = self._calculate_target_distribution()
        self.current_stats = {
            "by_type": {t: 0 for t in rock_config["rock_types"]},
            "by_size": {s: 0 for s in rock_config["size_categories"]},
            "total_rocks": 0,
            "total_images": 0,
        }

    def _calculate_target_distribution(self):
        """计算目标分布比例"""
        types = self.rock_config["rock_types"]
        return {t: types[t]["weight"] for t in types}

    def update_statistics(self, rocks_metadata):
        """更新统计信息"""
        for meta in rocks_metadata:
            self.current_stats["by_type"][meta["type"]] += 1
            self.current_stats["by_size"][meta["size_category"]["name"]] += 1
            self.current_stats["total_rocks"] += 1
        self.current_stats["total_images"] += 1

    def get_adjustment_hints(self):
        """
        获取调整建议 - 基于当前统计与目标分布的差异
        用于后续图像生成时调整采样权重
        """
        hints = {}
        total = max(self.current_stats["total_rocks"], 1)

        for rock_type, target_ratio in self.target_distribution.items():
            current_count = self.current_stats["by_type"][rock_type]
            current_ratio = current_count / total
            diff = current_ratio - target_ratio

            if diff > 0.05:  # 过多
                hints[rock_type] = {"adjust": "decrease", "factor": 0.8}
            elif diff < -0.05:  # 过少
                hints[rock_type] = {"adjust": "increase", "factor": 1.3}
            else:
                hints[rock_type] = {"adjust": "normal", "factor": 1.0}

        return hints

    def get_statistics_summary(self):
        """获取统计摘要"""
        stats = self.current_stats.copy()
        if stats["total_rocks"] > 0:
            stats["avg_rocks_per_image"] = round(
                stats["total_rocks"] / max(stats["total_images"], 1), 2
            )
        return stats


def validate_scene_quality(scene_objects, min_coverage=0.1, max_coverage=0.7):
    """
    验证场景质量

    Args:
        scene_objects: 场景中的物体列表
        min_coverage: 最小覆盖面积比
        max_coverage: 最大覆盖面积比

    Returns:
        dict: 质量评估结果
    """
    result = {
        "valid": True,
        "warnings": [],
        "num_objects": len(scene_objects),
        "coverage_estimate": 0,
    }

    if len(scene_objects) == 0:
        result["valid"] = False
        result["warnings"].append("场景中没有石头物体")
        return result

    if len(scene_objects) < 3:
        result["warnings"].append("石头数量较少，可能影响模型训练效果")

    # 估算覆盖面积（简化计算）
    total_area = sum(
        obj.scale.x * obj.scale.y * math.pi
        for obj in scene_objects
        if not obj.get("is_ground", False)
    )
    scene_area = 100  # 假设场景面积
    coverage = total_area / scene_area
    result["coverage_estimate"] = coverage

    if coverage < min_coverage:
        result["warnings"].append(f"覆盖率过低 ({coverage:.1%})")
    elif coverage > max_coverage:
        result["warnings"].append(f"覆盖率过高 ({coverage:.1%})")

    return result
