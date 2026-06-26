"""
修复脚本：从COCO JSON重新生成所有YOLO格式标注文件
解决labels目录缺失的问题

使用方法（普通Python环境，不需要Blender）：
    python fix_labels.py
"""

import os
import json
import glob
from collections import defaultdict

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
ANNOTATIONS_DIR = os.path.join(DATASET_DIR, "annotations")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")

# YOLO类别定义 (单类别 rock)
CATEGORY_NAMES = ['rock']
NAME_TO_YOLO_ID = {'rock': 0}


def fix_labels():
    """从所有COCO JSON重新生成YOLO labels"""

    # 确保labels目录存在
    os.makedirs(LABELS_DIR, exist_ok=True)

    # 收集所有COCO JSON中的标注
    coco_files = glob.glob(os.path.join(ANNOTATIONS_DIR, "instances_*.json"))
    if not coco_files:
        print(f"[错误] 未找到COCO标注文件: {ANNOTATIONS_DIR}/instances_*.json")
        return False

    print(f"找到 {len(coco_files)} 个COCO标注文件:")
    for f in coco_files:
        print(f"  - {os.path.basename(f)}")

    # 合并所有JSON的图像和标注信息
    all_images = {}      # image_id -> image_info
    all_annotations = defaultdict(list)  # image_id -> [ann, ...]

    for coco_path in coco_files:
        with open(coco_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for img in data.get("images", []):
            img_id = img["id"]
            if img_id not in all_images:
                all_images[img_id] = img

        for ann in data.get("annotations", []):
            all_annotations[ann["image_id"]].append(ann)

    print(f"\n共 {len(all_images)} 张图像, {sum(len(v) for v in all_annotations.values())} 个标注\n")

    # 统计实际存在的图像文件
    existing_images = set()
    for ext in ('*.png', '*.jpg', '*.jpeg'):
        for f in glob.glob(os.path.join(IMAGES_DIR, ext)):
            existing_images.add(os.path.splitext(os.path.basename(f))[0])

    print(f"images/ 目录中存在 {len(existing_images)} 个图像文件\n")

    # 生成YOLO标签
    generated = 0
    skipped_no_image = 0
    skipped_no_ann = 0

    for image_id, img_info in sorted(all_images.items()):
        # 检查图像是否存在
        if image_id not in existing_images:
            skipped_no_image += 1
            continue

        annotations = all_annotations.get(image_id, [])
        if not annotations:
            skipped_no_ann += 1
            continue

        img_w = img_info.get("width", 1024)
        img_h = img_info.get("height", 1024)

        yolo_lines = []
        for ann in annotations:
            # 单类别模式: 统一 rock (id 0)
            cat_name = ann.get("category_name", "rock")
            yolo_id = NAME_TO_YOLO_ID.get(cat_name, 0)

            x, y, w, h = ann["bbox"]

            # COCO [x,y,w,h] -> YOLO [cx,cy,w,h] 归一化
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            # 裁剪到[0,1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))

            yolo_lines.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        # 写入label文件
        label_path = os.path.join(LABELS_DIR, f"{image_id}.txt")
        with open(label_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_lines))

        generated += 1

    print(f"结果:")
    print(f"  [OK] 生成标签: {generated} 个")
    if skipped_no_image:
        print(f"  [--] 跳过(无图像文件): {skipped_no_image}")
    if skipped_no_ann:
        print(f"  [--] 跳过(无标注): {skipped_no_ann}")

    # 更新data.yaml指向images/和labels/
    update_data_yaml()

    return True


def update_data_yaml():
    """更新data.yaml使其直接指向images/和labels/目录"""
    yaml_content = f"""# 石头颗粒物检测数据集 - YOLO格式
# 由合成数据生成器自动生成

path: {os.path.abspath(DATASET_DIR)}
train: images
val: images
test: images

nc: {len(CATEGORY_NAMES)}
names: {CATEGORY_NAMES}
"""

    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"\n[OK] 已更新 data.yaml -> 指向 images/ + labels/")


if __name__ == "__main__":
    print("=" * 60)
    print("  YOLO Labels 修复工具")
    print("=" * 60)
    success = fix_labels()
    if success:
        print("\n" + "=" * 60)
        print("  修复完成！现在可以直接用于YOLO训练:")
        print("  yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=100")
        print("=" * 60)
