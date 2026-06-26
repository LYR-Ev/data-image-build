"""
渲染和标注提取模块
负责：
1. 配置渲染参数
2. 渲染图像
3. 从3D场景提取精确的2D边界框和实例分割掩码
4. 保存图像和标注数据
"""

import os
import json
import math
import logging
from datetime import datetime

try:
    import bpy
    from mathutils import Vector, Matrix
    BLENDER_AVAILABLE = True
except ImportError:
    BLENDER_AVAILABLE = False

logger = logging.getLogger(__name__)


class Renderer:
    """
    渲染器 - 处理Blender渲染和标注提取
    """

    def __init__(self, render_config, output_dir):
        """
        Args:
            render_config: RENDER_CONFIG 字典
            output_dir: 输出根目录
        """
        self.config = render_config
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.masks_dir = os.path.join(output_dir, "masks")

        # 确保目录存在
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.masks_dir, exist_ok=True)

        if BLENDER_AVAILABLE:
            self._configure_render_settings()

    def _configure_render_settings(self):
        """
        配置Blender渲染引擎
        关闭所有柔化效果(Bloom/景深/运动模糊), 开启SSAO, TAA采样64
        固定曝光-0.75压暗整体, 禁用胶片颗粒/色差等后处理
        """
        scene = bpy.context.scene
        scene.render.resolution_x = self.config["image_width"]
        scene.render.resolution_y = self.config["image_height"]
        scene.render.resolution_percentage = 100

        # 设置渲染引擎
        engine = self.config.get("render_engine", "BLENDER_EEVEE")
        engine_map = {
            "EEVEE": "BLENDER_EEVEE",
            "CYCLES": "CYCLES",
            "BLENDER_EEVEE": "BLENDER_EEVEE",
            "BLENDER_WORKBENCH": "BLENDER_WORKBENCH",
        }
        engine = engine_map.get(engine.upper(), engine)
        scene.render.engine = engine.upper()

        if engine.upper() == "CYCLES":
            scene.cycles.samples = self.config.get("cycles_samples", 64)
            scene.cycles.use_denoising = True
            scene.cycles.device = 'GPU' if self._has_gpu() else 'CPU'
        elif engine.upper() in ("EEVEE", "BLENDER_EEVEE"):
            # TAA抗锯齿 + 64采样 (边缘无锯齿且不发糊)
            try:
                scene.eevee.use_taa_reprojection = self.config.get("use_antialiasing", True)
            except AttributeError:
                try:
                    scene.eevee.use_taa_reconstruction = self.config.get("use_antialiasing", True)
                except AttributeError:
                    pass
            try:
                scene.eevee.taa_render_samples = 64  # 提升至64采样减少噪点
            except AttributeError:
                pass

            # === 关闭所有柔化效果 ===
            # 关闭Bloom(泛光) - 避免石块边缘发虚
            for bloom_attr in ['use_bloom', 'bloom_threshold', 'bloom_intensity',
                               'bloom_radius', 'bloom_color']:
                try:
                    if bloom_attr == 'use_bloom':
                        setattr(scene.eevee, bloom_attr, False)
                except AttributeError:
                    pass

            # 开启SSAO(环境光遮蔽) - 增强石块缝隙、底部暗部对比
            try:
                scene.eevee.use_gtao = True
            except AttributeError:
                pass
            try:
                scene.eevee.gtao_distance = 0.2
            except AttributeError:
                pass
            try:
                scene.eevee.gtao_factor = 1.0
            except AttributeError:
                pass

            # 关闭SSR(屏幕空间反射) - 避免石头表面反光
            try:
                scene.eevee.use_ssr = False
            except AttributeError:
                pass
            try:
                scene.eevee.use_ssr_refraction = False
            except AttributeError:
                pass

        # === 关闭景深和运动模糊 ===
        try:
            scene.render.use_motion_blur = False
        except AttributeError:
            pass
        try:
            if scene.camera:
                scene.camera.data.dof.use_dof = False
        except AttributeError:
            pass

        # === 禁用胶片颗粒、色差等艺术化后处理 ===
        try:
            scene.sequencer_colorspace_settings.name = 'sRGB'
        except (AttributeError, TypeError):
            pass

        # 输出格式
        scene.render.image_settings.file_format = self.config.get("output_format", "PNG")
        scene.render.filepath = os.path.join(self.images_dir, "render_")

        # === 色彩管理: Standard + 固定曝光-0.75 + 对比度校准 ===
        try:
            scene.view_settings.view_transform = self.config.get("color_management", "Standard")
        except (AttributeError, TypeError):
            pass
        try:
            scene.view_settings.exposure = self.config.get("exposure", -0.75)
        except (AttributeError, TypeError):
            pass
        # Gamma<1提升对比度 (1/1.10 ≈ 0.909, 对应对比度+10%)
        pp_config = self.config.get("post_processing", {})
        try:
            contrast = pp_config.get("contrast", 1.10)
            scene.view_settings.gamma = 1.0 / contrast
        except (AttributeError, TypeError):
            pass
        # 固定Look为None, 不使用艺术化预设
        try:
            scene.view_settings.look = 'None'
        except (AttributeError, TypeError):
            pass

        # 禁用合成器 (Blender 5.1 scene.node_tree API不兼容, 校准已通过view_settings完成)
        try:
            scene.render.use_compositing = False
        except AttributeError:
            pass
        try:
            scene.render.use_sequencer = False
        except AttributeError:
            pass

    def _has_gpu(self):
        """检测是否有可用GPU"""
        try:
            return bpy.context.preferences.system.compute_device_type != 'NONE'
        except:
            return False

    def render_and_annotate(self, image_id, rock_objects_metadata, camera=None):
        """
        执行渲染并提取标注信息

        Args:
            image_id: 图像唯一标识符
            rock_objects_metadata: [(blender_obj, metadata_dict), ...]
            camera: 摄像机对象（None则使用活动摄像机）

        Returns:
            dict: {
                "image_path": str,
                "annotations": [annotation_dict, ...],
                "mask_paths": [str, ...],
                "statistics": dict
            }
        """
        if not BLENDER_AVAILABLE:
            raise RuntimeError("Blender API 不可用")

        scene = bpy.context.scene
        cam = camera or scene.camera

        if cam is None:
            raise RuntimeError("场景中没有摄像机")

        # === 步骤1: 渲染RGB图像 ===
        image_path = self._render_rgb_image(image_id)
        logger.info(f"渲染完成: {image_path}")

        # === 步骤2: 提取边界框标注 ===
        annotations = self._extract_bounding_boxes(
            cam, rock_objects_metadata, image_id,
            self.config["image_width"], self.config["image_height"]
        )

        # === 步骤3: 生成分割掩码 ===
        mask_paths = self._generate_segmentation_masks(
            cam, rock_objects_metadata, image_id,
            self.config["image_width"], self.config["image_height"]
        )

        # === 统计信息 ===
        statistics = self._compute_statistics(rock_objects_metadata, annotations)

        result = {
            "image_id": image_id,
            "image_path": image_path,
            "image_width": self.config["image_width"],
            "image_height": self.config["image_height"],
            "annotations": annotations,
            "mask_paths": mask_paths,
            "statistics": statistics,
            "timestamp": datetime.now().isoformat(),
        }

        return result

    def _render_rgb_image(self, image_id):
        """
        渲染RGB图像并保存
        色阶校准(对比度+10%, 曝光-0.75)已通过view_settings全局设置
        直接渲染输出干净清晰的画面
        """
        scene = bpy.context.scene
        filepath = os.path.join(self.images_dir, f"{image_id}.png")
        scene.render.filepath = filepath

        # 确保合成器已关闭 (校准已通过view_settings完成)
        try:
            scene.use_nodes = False
        except AttributeError:
            pass

        # 静默渲染（不打开窗口）
        bpy.ops.render.render(write_still=True)

        return filepath

    def _extract_bounding_boxes(self, camera, rocks_meta, image_id, img_w, img_h):
        """
        从3D场景中提取每个石头的2D轴对齐边界框(AABB)
        使用Blender的投影矩阵进行精确计算
        单类别模式: 所有石头统一标注为 rock

        Returns:
            list: COCO格式的标注字典列表
        """
        annotations = []
        annotation_id = 1

        for obj, meta in rocks_meta:
            # 跳过地面和干扰物
            if obj.get("is_ground", False) or obj.get("is_debris", False):
                continue

            try:
                # 获取物体在世界坐标中的包围盒角点
                bbox_2d = self._project_object_bbox(camera, obj, img_w, img_h)

                if bbox_2d is None or bbox_2d["area"] < 4:  # 太小的忽略
                    continue

                # 构建COCO格式标注 (单类别 rock)
                ann = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,           # 单类别 rock
                    "category_name": "rock",     # 统一类别名
                    "bbox": [
                        round(bbox_2d["x_min"], 2),
                        round(bbox_2d["y_min"], 2),
                        round(bbox_2d["width"], 2),
                        round(bbox_2d["height"], 2),
                    ],  # COCO格式: [x, y, width, height]
                    "area": round(bbox_2d["area"], 2),
                    "iscrowd": 0,

                    # 额外属性：粒径信息 (保留供后续分析, 但不用于分类)
                    "attributes": {
                        "rock_type": meta["type"],
                        "size_category": meta["size_category"]["name"],
                        "size_meters": round(meta["size"], 6),
                        "size_label": meta["size_category"]["label"],
                    }
                }

                annotations.append(ann)
                annotation_id += 1

            except Exception as e:
                logger.warning(f"提取 {obj.name} 的边界框失败: {e}")
                continue

        return annotations

    def _project_object_bbox(self, camera, obj, img_w, img_h):
        """
        将3D物体的包围盒投影到2D图像平面
        返回AABB (Axis-Aligned Bounding Box)
        """
        # 获取物体的世界坐标包围盒8个角点
        matrix_world = obj.matrix_world

        # 使用物体的局部包围盒
        corners_local = [
            Vector((obj.bound_box[i][0], obj.bound_box[i][1], obj.bound_box[i][2]))
            for i in range(8)
        ]

        # 转换到世界坐标
        corners_world = [matrix_world @ c for c in corners_local]

        # 投影到2D
        points_2d = []
        for corner in corners_world:
            p_2d = self._world_to_camera_coords(camera, corner, img_w, img_h)
            if p_2d is not None:
                points_2d.append(p_2d)

        if len(points_2d) < 1:
            return None

        # 计算AABB
        xs = [p[0] for p in points_2d]
        ys = [p[1] for p in points_2d]

        x_min = max(0, min(xs))
        y_min = max(0, min(ys))
        x_max = min(img_w - 1, max(xs))
        y_max = min(img_h - 1, max(ys))

        width = x_max - x_min
        height = y_max - y_min

        if width <= 0 or height <= 0:
            return None

        return {
            "x_min": x_min,
            "y_min": y_min,
            "width": width,
            "height": height,
            "area": width * height,
            "center": ((x_min + x_max) / 2, (y_min + y_max) / 2),
        }

    def _world_to_camera_coords(self, camera, world_coord, img_w, img_h):
        """
        将世界坐标转换为图像像素坐标

        使用相机投影矩阵，考虑透视变形
        """
        scene = bpy.context.scene

        # 获取相机的组合模型-视图-投影矩阵
        # 先获取视图矩阵和投影矩阵
        modelview_matrix = camera.matrix_world.inverted()
        projection_matrix = camera.calc_matrix_camera(
            depsgraph=bpy.context.evaluated_depsgraph_get(),
            x=img_w, y=img_h
        )

        # 组合矩阵
        mvp_matrix = projection_matrix @ modelview_matrix

        # 变换点到裁剪空间
        clip_coord = mvp_coord = mvp_matrix @ world_coord.to_4d()

        # 如果w分量接近0或负数，说明在相机后面
        if abs(mvp_coord.w) < 0.0001:
            return None

        # NDC (Normalized Device Coordinates)
        ndc_x = mvp_coord.x / mvp_coord.w
        ndc_y = mvp_coord.y / mvp_coord.w
        ndc_z = mvp_coord.z / mvp_coord.w

        # 检查是否在视锥体内
        if not (-1.0 <= ndc_x <= 1.0 and -1.0 <= ndc_y <= 1.0):
            # 允许部分超出边缘的情况（物体可能部分在画面外）
            pass

        # 转换为像素坐标
        pixel_x = (ndc_x + 1.0) / 2.0 * img_w
        pixel_y = (ndc_y + 1.0) / 2.0 * img_h

        # Y轴翻转（图像坐标系Y向下）
        pixel_y = img_h - pixel_y

        return (pixel_x, pixel_y)

    def _generate_segmentation_masks(self, camera, rocks_meta, image_id, img_w, img_h):
        """
        生成单张实例分割掩码 (所有石块合并到一张图)
        像素值 = 实例ID (0=背景, 1=第一个石块, 2=第二个石块, ...)

        Returns:
            list: 掩码信息列表 (每个石块一个dict, 共享同一mask_path, 区分instance_id)
        """
        # 过滤有效石块
        valid_rocks = []
        for obj, meta in rocks_meta:
            if obj.get("is_ground", False) or obj.get("is_debris", False):
                continue
            if not hasattr(obj, 'data') or not hasattr(obj.data, 'materials'):
                continue
            valid_rocks.append((obj, meta))

        if not valid_rocks:
            return []

        # 渲染单张合并掩码
        mask_path = self._render_combined_mask(valid_rocks, image_id, img_w, img_h)
        if not mask_path:
            return []

        # 返回每个石块的掩码信息 (共享同一mask_path, 用instance_id区分)
        mask_infos = []
        for idx, (obj, meta) in enumerate(valid_rocks):
            mask_infos.append({
                "object_name": obj.name,
                "instance_id": idx + 1,
                "mask_path": mask_path,
                "rock_type": meta["type"],
                "size_category": meta["size_category"]["name"],
            })
        return mask_infos

    def _render_combined_mask(self, valid_rocks, image_id, img_w, img_h):
        """
        渲染单张合并掩码: 每个石块用唯一灰度值(实例ID/255)
        一次渲染即可得到所有石块的实例分割图
        """
        scene = bpy.context.scene

        # 保存原始状态
        original_visibility = {}
        original_materials = {}
        original_bg_color = None

        try:
            # 隐藏地面、干扰物、灯光等, 仅显示石块
            valid_rock_names = {obj.name for obj, _ in valid_rocks}
            for obj in scene.objects:
                original_visibility[obj.name] = obj.hide_viewport
                if hasattr(obj, 'data') and hasattr(obj.data, 'materials'):
                    original_materials[obj.name] = list(obj.data.materials) if obj.data.materials else []
                else:
                    original_materials[obj.name] = []
                obj.hide_viewport = obj.name not in valid_rock_names

            # 为每个石块分配唯一灰度值 (实例ID/255)
            temp_mats = []
            for idx, (obj, meta) in enumerate(valid_rocks):
                instance_id = idx + 1
                gray_value = instance_id / 255.0

                mask_mat = bpy.data.materials.new(name=f"MASK_{obj.name}_{instance_id}")
                mask_mat.use_nodes = True
                nodes = mask_mat.node_tree.nodes
                nodes.clear()

                emission = nodes.new(type='ShaderNodeEmission')
                emission.inputs['Color'].default_value = (gray_value, gray_value, gray_value, 1)
                emission.inputs['Strength'].default_value = 1.0

                output = nodes.new(type='ShaderNodeOutputMaterial')
                mask_mat.node_tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])

                if obj.data.materials:
                    obj.data.materials[0] = mask_mat
                else:
                    obj.data.materials.append(mask_mat)
                temp_mats.append(mask_mat)

            # 设置背景为纯黑
            world = scene.world
            if world and world.use_nodes:
                for node in world.node_tree.nodes:
                    if node.type == 'BACKGROUND':
                        original_bg_color = node.inputs['Color'].default_value
                        node.inputs['Color'].default_value = (0, 0, 0, 1)
                        break

            # 渲染单张掩码 (与图像同名)
            mask_filepath = os.path.join(self.masks_dir, f"{image_id}.png")
            scene.render.filepath = mask_filepath
            bpy.ops.render.render(write_still=True)

            return mask_filepath

        except Exception as e:
            logger.warning(f"渲染合并掩码失败: {e}")
            return None

        finally:
            # 恢复可见性
            for obj in scene.objects:
                if obj.name in original_visibility:
                    obj.hide_viewport = original_visibility[obj.name]

            # 恢复材质
            for obj_name, mats in original_materials.items():
                if mats and obj_name in bpy.data.objects:
                    obj = bpy.data.objects[obj_name]
                    if hasattr(obj, 'data') and hasattr(obj.data, 'materials'):
                        for i, mat in enumerate(mats):
                            if i < len(obj.data.materials):
                                obj.data.materials[i] = mat

            # 恢复背景颜色
            if original_bg_color is not None and world and world.use_nodes:
                for node in world.node_tree.nodes:
                    if node.type == 'BACKGROUND':
                        node.inputs['Color'].default_value = original_bg_color
                        break

            # 清理临时材质
            for mat in temp_mats:
                try:
                    bpy.data.materials.remove(mat)
                except Exception:
                    pass

    def _compute_statistics(self, rocks_meta, annotations):
        """计算本次生成的统计信息"""
        if not rocks_meta:
            return {"num_rocks": 0}

        sizes = [m["size"] for _, m in rocks_meta]
        types_count = {}
        size_cat_count = {}

        for _, m in rocks_meta:
            t = m["type"]
            sc = m["size_category"]["name"]
            types_count[t] = types_count.get(t, 0) + 1
            size_cat_count[sc] = size_cat_count.get(sc, 0) + 1

        total_area = sum(a["area"] for a in annotations) if annotations else 0
        img_area = self.config["image_width"] * self.config["image_height"]
        coverage_pct = (total_area / img_area * 100) if img_area > 0 else 0

        return {
            "num_rocks": len(rocks_meta),
            "num_annotations": len(annotations),
            "avg_size_meters": sum(sizes) / len(sizes),
            "min_size_meters": min(sizes),
            "max_size_meters": max(sizes),
            "by_type": types_count,
            "by_size_category": size_cat_count,
            "total_annotation_area": total_area,
            "coverage_percent": round(coverage_pct, 2),
        }


class MaskCombiner:
    """
    掩码合并器 - 将所有单独的掩码合并为一幅彩色标签图
    用于语义/实例分割训练
    """

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.combined_dir = os.path.join(output_dir, "combined_masks")
        os.makedirs(self.combined_dir, exist_ok=True)

    def combine_masks_for_image(self, image_id, mask_info_list, img_w, img_h):
        """
        将单张图像的所有掩码合并为一幅彩色图
        每个物体使用不同颜色（类似VOC格式）

        Args:
            image_id: 图像ID
            mask_info_list: Renderer返回的mask_paths列表
            img_w: 图像宽度
            img_h: 图像高度

        Returns:
            str: 合并掩码路径
        """
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            logger.warning("numpy/PIL 未安装，跳过掩码合并")
            return None

        # 创建空白画布（黑色背景）
        combined = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        for idx, mask_info in enumerate(mask_info_list):
            mask_path = mask_info["mask_path"]
            if not os.path.exists(mask_path):
                continue

            try:
                mask_img = Image.open(mask_path).convert('L')
                mask_array = np.array(mask_img)

                # 为每个物体分配唯一颜色（使用确定性颜色映射）
                color = self._get_color_for_index(idx)

                # 将掩码区域填入对应颜色
                mask_binary = mask_array > 128
                combined[mask_binary] = color

            except Exception as e:
                logger.warning(f"处理掩码 {mask_path} 失败: {e}")
                continue

        # 保存合并结果
        output_path = os.path.join(self.combined_dir, f"{image_id}_combined.png")
        Image.fromarray(combined).save(output_path)

        return output_path

    def _get_color_for_index(self, index):
        """为每个索引生成唯一的BGR颜色"""
        # 使用简单的哈希方式生成可区分的颜色
        r = (index * 37 + 73) % 256
        g = (index * 151 + 47) % 256
        b = (index * 229 + 113) % 256
        # 确保不是太暗的颜色（避免与黑色背景混淆）
        r = max(r, 30)
        g = max(g, 30)
        b = max(b, 30)
        return [r, g, b]
