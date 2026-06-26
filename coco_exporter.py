"""
COCO格式标注导出和数据集划分模块
功能：
1. 将渲染结果导出为COCO JSON格式
2. 自动划分训练集/验证集/测试集
3. 生成YOLO兼容格式的标注（可选）
4. 生成数据集统计报告
"""

import os
import json
import shutil
import random
import logging
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)


class COCOExporter:
    """
    COCO格式数据集导出器
    支持目标检测和实例分割的完整COCO标注
    """

    def __init__(self, config, output_dir):
        """
        Args:
            config: 完整配置字典 (包含COCO_CONFIG, DATASET_SPLIT等)
            output_dir: 数据集输出根目录
        """
        self.coco_config = config
        self.output_dir = output_dir
        self.annotations_dir = os.path.join(output_dir, "annotations")

        # 数据集子目录
        self.split_dirs = {
            "train": {"images": os.path.join(output_dir, "train", "images"),
                      "masks": os.path.join(output_dir, "train", "masks")},
            "val":   {"images": os.path.join(output_dir, "val", "images"),
                      "masks": os.path.join(output_dir, "val", "masks")},
            "test":  {"images": os.path.join(output_dir, "test", "images"),
                      "masks": os.path.join(output_dir, "test", "masks")},
        }

        # 创建所有目录
        os.makedirs(self.annotations_dir, exist_ok=True)
        for split_info in self.split_dirs.values():
            os.makedirs(split_info["images"], exist_ok=True)
            os.makedirs(split_info["masks"], exist_ok=True)

        # 内部数据存储
        self.images = []       # 所有图像信息
        self.annotations = []  # 所有标注
        self.image_id_counter = 0
        self.ann_id_counter = 0

    def add_render_result(self, render_result):
        """
        添加单次渲染结果到导出器

        Args:
            render_result: Renderer.render_and_annotate() 返回的结果字典
        """
        image_id = render_result["image_id"]

        # 添加图像信息
        image_info = {
            "id": image_id,
            "file_name": os.path.basename(render_result["image_path"]),
            "width": render_result["image_width"],
            "height": render_result["image_height"],
            "date_captured": render_result.get("timestamp", ""),
            # 粒径统计元数据
            "rock_statistics": render_result.get("statistics", {}),
        }
        self.images.append(image_info)

        # 添加标注信息
        for ann in render_result["annotations"]:
            ann["id"] = self.ann_id_counter
            self.ann_id_counter += 1
            self.annotations.append(ann)

    def export_all(self):
        """
        导出所有已添加的数据：
        1. 划分数据集
        2. 复制图像文件到对应子目录
        3. 生成COCO JSON标注文件
        4. 可选：生成YOLO格式

        Returns:
            dict: 导出结果摘要
        """
        split_config = {
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
        }

        # 划分数据集索引
        indices = list(range(len(self.images)))
        random.shuffle(indices)

        n_total = len(indices)
        n_train = int(n_total * split_config["train_ratio"])
        n_val = int(n_total * split_config["val_ratio"])

        train_indices = set(indices[:n_train])
        val_indices = set(indices[n_train:n_train + n_val])
        test_indices = set(indices[n_train + n_val:])

        splits = {
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        }

        logger.info(f"数据集划分: 训练={len(train_indices)}, 验证={len(val_indices)}, 测试={len(test_indices)}")

        export_results = {}

        for split_name, index_set in splits.items():
            result = self._export_split(split_name, index_set)
            export_results[split_name] = result

        # 生成总体报告
        report = self._generate_report(export_results)
        report_path = os.path.join(self.annotations_dir, "dataset_report.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"数据集报告已保存: {report_path}")

        return export_results

    def _export_split(self, split_name, image_index_set):
        """导出单个数据集划分"""
        # 收集该划分的图像和标注
        split_images = [self.images[i] for i in sorted(image_index_set)]
        split_image_ids = {img["id"] for img in split_images}
        split_annotations = [
            ann for ann in self.annotations if ann["image_id"] in split_image_ids
        ]

        # 构建COCO JSON结构
        coco_json = {
            "info": self._build_info(),
            "licenses": [{"id": 0, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
            "categories": self.coco_config["categories"],
            "images": split_images,
            "annotations": split_annotations,
        }

        # 保存JSON
        json_filename = f"instances_{split_name}.json"
        json_path = os.path.join(self.annotations_dir, json_filename)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_json, f, indent=2, ensure_ascii=False)

        # 复制图像和掩码文件到对应目录
        images_copied = 0
        masks_copied = 0

        source_images_dir = os.path.join(self.output_dir, "images")
        source_masks_dir = os.path.join(self.output_dir, "masks")
        dest_images_dir = self.split_dirs[split_name]["images"]
        dest_masks_dir = self.split_dirs[split_name]["masks"]

        for img_info in split_images:
            image_id = img_info["id"]

            # 复制RGB图像
            src_img = os.path.join(source_images_dir, f"{image_id}.png")
            dst_img = os.path.join(dest_images_dir, f"{image_id}.png")
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
                images_copied += 1

            # 复制对应的掩码文件
            mask_pattern = f"{image_id}_mask_*.png"
            import glob as glob_module
            for mask_file in glob_module.glob(os.path.join(source_masks_dir, mask_pattern)):
                dst_mask = os.path.join(dest_masks_dir, os.path.basename(mask_file))
                shutil.copy2(mask_file, dst_mask)
                masks_copied += 1

        logger.info(f"[{split_name}] 图像: {images_copied}, 标注: {len(split_annotations)}, 掩码: {masks_copied}")

        return {
            "json_path": json_path,
            "num_images": len(split_images),
            "num_annotations": len(split_annotations),
            "images_dir": dest_images_dir,
            "masks_dir": dest_masks_dir,
        }

    def _build_info(self):
        """构建COCO info字段"""
        info = dict(self.coco_config["dataset_info"])
        info["date_created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return info

    def _generate_report(self, export_results):
        """生成数据集统计报告"""
        total_images = sum(r["num_images"] for r in export_results.values())
        total_anns = sum(r["num_annotations"] for r in export_results.values())

        # 类别统计
        cat_counts = defaultdict(int)
        size_cat_counts = defaultdict(int)
        size_distribution = []

        for ann in self.annotations:
            cat_name = ann.get("category_name", "unknown")
            cat_counts[cat_name] += 1

            attrs = ann.get("attributes", {})
            size_cat = attrs.get("size_category", "unknown")
            size_cat_counts[size_cat] += 1

            size_m = attrs.get("size_meters", 0)
            size_distribution.append(size_m)

        report = {
            "summary": {
                "total_images": total_images,
                "total_annotations": total_anns,
                "avg_annotations_per_image": round(total_anns / max(total_images, 1), 2),
                "generation_time": datetime.now().isoformat(),
            },
            "splits": {},
            "category_distribution": dict(cat_counts),
            "size_category_distribution": dict(size_cat_counts),
            "size_statistics": {
                "min_meters": min(size_distribution) if size_distribution else 0,
                "max_meters": max(size_distribution) if size_distribution else 0,
                "avg_meters": round(sum(size_distribution) / max(len(size_distribution), 1), 6),
            },
        }

        for split_name, result in export_results.items():
            report["splits"][split_name] = {
                "num_images": result["num_images"],
                "num_annotations": result["num_annotations"],
                "annotations_file": os.path.basename(result["json_path"]),
            }

        return report


class YOLOExporter:
    """
    YOLO格式标注导出器
    将COCO标注转换为YOLO txt格式
    单类别模式: 统一为 rock (class id 0)
    """

    def __init__(self, categories, output_dir):
        """
        Args:
            categories: COCO类别列表 [{id, name, ...}, ...]
            output_dir: YOLO输出根目录
        """
        self.categories = {c["id"]: c["name"] for c in categories}
        self.output_dir = output_dir
        self.labels_dir = os.path.join(output_dir, "labels")
        os.makedirs(self.labels_dir, exist_ok=True)

        # 单类别模式: 只有一个类别 rock
        self.category_names = ["rock"]
        self.name_to_yolo_id = {"rock": 0}

        # 生成data.yaml配置
        self._create_data_yaml()

    def _create_data_yaml(self):
        """创建YOLO data.yaml配置文件 (单类别)"""
        yaml_content = f"""# 石头颗粒物检测数据集 - YOLO格式
# 无人机正射拍摄堰塞坝表层场景
# 由合成数据生成器自动生成

path: {os.path.abspath(self.output_dir)}
train: images
val: images
test: images

nc: 1
names: ['rock']
"""
        yaml_path = os.path.join(self.output_dir, "data.yaml")
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

    def convert_from_coco(self, coco_json_path, split_name="train"):
        """
        从COCO JSON转换标注 (单类别 rock)

        Args:
            coco_json_path: COCO格式JSON文件路径
            split_name: 数据集划分名称
        """
        with open(coco_json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)

        # 建立图像ID->尺寸映射
        img_sizes = {img["id"]: (img["width"], img["height"]) for img in coco_data["images"]}

        # 按图像分组标注
        annotations_by_image = defaultdict(list)
        for ann in coco_data["annotations"]:
            annotations_by_image[ann["image_id"]].append(ann)

        converted_count = 0

        for image_id, annotations in annotations_by_image.items():
            img_w, img_h = img_sizes.get(image_id, (1024, 1024))

            yolo_lines = []
            for ann in annotations:
                # 单类别: 统一 class id 0 (rock)
                yolo_class_id = 0

                # COCO格式 [x, y, w, h] -> YOLO格式 [class cx cy w h] (归一化)
                x, y, w, h = ann["bbox"]

                # 归一化到0-1
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h

                # 裁剪到有效范围
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                nw = max(0, min(1, nw))
                nh = max(0, min(1, nh))

                line = f"{yolo_class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                yolo_lines.append(line)

            # 写入txt文件
            label_path = os.path.join(self.labels_dir, f"{image_id}.txt")
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))

            converted_count += 1

        logger.info(f"[YOLO] {split_name}: 已转换 {converted_count} 个标注文件")


def generate_dataset_summary(output_dir):
    """
    生成最终的数据集使用说明摘要
    在所有导出完成后调用
    """
    summary = f"""
================================================================================
           石头颗粒物合成数据集 - 生成完成
           Rock Particle Synthetic Dataset - Generation Complete
================================================================================

数据集位置: {output_dir}

目录结构:
├── images/              原始渲染图像 (PNG)
├── masks/               实例分割掩码 (PNG, 每个物体一个文件)
├── combined_masks/      合并分割标签图 (可选)
├── annotations/
│   ├── instances_train.json    训练集COCO标注
│   ├── instances_val.json      验证集COCO标注
│   ├── instances_test.json     测试集COCO标注
│   └── dataset_report.json     数据集统计报告
├── train/               训练集 (图像+掩码)
│   ├── images/
│   └── masks/
├── val/                 验证集
├── test/                测试集
└── data.yaml            YOLO格式配置 (如已生成)

支持的模型训练框架:
- Detectron2 (COCO格式): 使用 annotations/instances_*.json
- MMDetection (COCO格式): 使用 annotations/instances_*.json
- YOLOv8/v11 (YOLO格式): 使用 data.yaml + labels/
- Mask R-CNN (COCO格式): 支持实例分割掩码

标注类别 (单类别模式):
- rock (id=1): 所有石头颗粒 (粒径通过掩码测量算法后续计算)

每个标注包含:
- bbox: 边界框坐标 [x, y, width, height]
- area: 边界框面积 (像素^2)
- attributes.rock_type: 石头类型 (pebble/gravel/boulder/fragment)
- attributes.size_category: 粒径类别 (tiny/small/medium/large)
- attributes.size_meters: 实际物理尺寸 (米)
- attributes.size_label: 粒径描述文本

================================================================================
"""
    summary_path = os.path.join(output_dir, "DATASET_README.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)

    print(summary)
    return summary_path
