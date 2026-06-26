"""
场景搭建模块
负责创建地面、光照系统、摄像机和背景环境
"""

import math
import random

try:
    import bpy
    from mathutils import Vector, Euler
    BLENDER_AVAILABLE = True
except ImportError:
    BLENDER_AVAILABLE = False


class SceneBuilder:
    """3D场景构建器"""

    def __init__(self, config):
        self.config = config
        self.scene_config = config

    def setup_scene(self):
        """
        完整搭建场景：地面 + 光照 + 摄像机 + 干扰物
        模拟无人机正射拍摄的真实堰塞坝表层场景
        """
        if not BLENDER_AVAILABLE:
            raise RuntimeError("Blender API 不可用")

        # 清除现有场景内容
        self._clear_scene()

        # 搭建各组件
        ground = self._create_ground()
        camera = self._setup_camera()
        lights = self._setup_lighting()
        debris = self._create_debris_objects()

        return {
            "ground": ground,
            "camera": camera,
            "lights": lights,
            "debris": debris,
        }

    def _clear_scene(self):
        """清除场景中所有物体（保留默认集合结构）"""
        # 方式1: 尝试使用operator（需要正确的context）
        try:
            override_ctx = {
                'view_layer': bpy.context.view_layer,
                'selected_objects': bpy.context.selected_objects,
                'active_object': bpy.context.active_object,
                'selected_editable_objects': list(bpy.context.selectable_objects),
            }
            # 确保view_layer有效
            if override_ctx['view_layer'] is not None:
                with bpy.context.temp_override(**override_ctx):
                    if len(bpy.context.selectable_objects) > 0:
                        bpy.ops.object.select_all(action='SELECT')
                        bpy.ops.object.delete()
                    else:
                        # 没有可选物体，直接跳过
                        pass
            else:
                raise RuntimeError("No view_layer")
        except Exception:
            # 方式2: 直接操作数据块（更可靠，不依赖context）
            import bpy_extras
            # 遍历所有场景物体并删除
            objs_to_remove = [obj for obj in bpy.data.objects if not (obj.get('is_ground', False) and obj.name == 'Ground')]
            for obj in objs_to_remove:
                # 先从所有集合中取消链接
                for coll in bpy.data.collections:
                    if obj.name in coll.objects:
                        coll.objects.unlink(obj)
                # 从场景集合中移除
                if obj.name in bpy.context.scene.collection.objects:
                    bpy.context.scene.collection.objects.unlink(obj)
                # 删除数据
                bpy.data.objects.remove(obj)

        # 清理孤立的网格和材质数据
        for block in list(bpy.data.meshes):
            if block.users == 0:
                bpy.data.meshes.remove(block)
        for block in list(bpy.data.materials):
            if block.users == 0:
                bpy.data.materials.remove(block)

    def _create_ground(self):
        """
        创建地面平面 - 土石混合不平整地表
        添加微小起伏, 叠加细沙、小碎石颗粒纹理
        """
        ground_size = self.config["ground_size"]

        # 创建平面 (使用grid获得细分以支持起伏变形)
        try:
            bpy.ops.mesh.primitive_grid_add(
                size=ground_size,
                x_subdivisions=20,
                y_subdivisions=20,
                location=(0, 0, 0)
            )
        except Exception:
            # 回退: 普通平面
            bpy.ops.mesh.primitive_plane_add(
                size=ground_size,
                location=(0, 0, 0)
            )
        ground = bpy.context.active_object
        ground.name = "Ground"

        # 添加地表起伏 (不平整地表)
        undulation = self.config.get("ground_undulation", {})
        if undulation.get("enabled", False):
            self._add_ground_undulation(ground, undulation)

        # 为地面创建土石混合材质
        self._create_ground_material(ground)

        # 标记为地面
        ground["is_ground"] = True

        return ground

    def _add_ground_undulation(self, ground_obj, undulation_config):
        """为地面添加微小起伏"""
        import bmesh
        strength = undulation_config.get("strength", 0.08)
        scale = undulation_config.get("noise_scale", 3.0)

        bm = bmesh.new()
        try:
            bm.from_mesh(ground_obj.data)
        except (AttributeError, TypeError):
            for v in ground_obj.data.vertices:
                bm.verts.new(v.co)
            for p in ground_obj.data.polygons:
                try:
                    bm.faces.new([bm.verts[i] for i in p.vertices])
                except Exception:
                    pass

        # 对顶点添加起伏
        import math as m
        for vert in bm.verts:
            x, y = vert.co.x, vert.co.y
            # 多层噪声叠加
            h = (m.sin(x * scale) * m.cos(y * scale) * 0.5 +
                 m.sin(x * scale * 2.3 + 1.1) * m.cos(y * scale * 1.7) * 0.3 +
                 m.sin(x * scale * 5.1) * m.cos(y * scale * 4.3) * 0.15)
            vert.co.z += h * strength

        ground_obj.data.clear_geometry()
        try:
            bm.to_mesh(ground_obj.data)
        except (AttributeError, TypeError):
            pass
        bm.free()

    def _create_ground_material(self, ground_obj):
        """
        创建地面材质 - 土石混合地表
        主色调灰褐色/土黄色, 叠加细沙、小碎石颗粒纹理
        """
        texture_type = random.choice(self.config["ground_textures"])

        mat_name = f"MAT_Ground_{texture_type}"
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()

        # 土石混合地表参数 (深一级色调, 与石头形成明确色差与明暗差)
        texture_params = {
            "soil_gravel": {
                "base_color": (0.22, 0.18, 0.12, 1.0),   # 深灰褐色
                "dark_color": (0.12, 0.09, 0.06, 1.0),    # 极深土色
                "roughness": 0.96,
            },
            "earth_rock": {
                "base_color": (0.28, 0.22, 0.14, 1.0),   # 深土黄色
                "dark_color": (0.15, 0.12, 0.08, 1.0),    # 深褐
                "roughness": 0.94,
            },
            "weathered_soil": {
                "base_color": (0.24, 0.20, 0.14, 1.0),   # 深风化土色
                "dark_color": (0.13, 0.10, 0.07, 1.0),    # 深灰褐
                "roughness": 0.97,
            },
        }

        params = texture_params.get(texture_type, texture_params["soil_gravel"])

        # Principled BSDF
        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        principled.location = (200, 0)
        principled.inputs['Base Color'].default_value = params["base_color"]
        principled.inputs['Roughness'].default_value = params["roughness"]

        # 纹理坐标
        tex_coord = nodes.new(type='ShaderNodeTexCoord')
        tex_coord.location = (-800, 0)

        # 第1层: 细沙颗粒纹理 (高频)
        noise_sand = nodes.new(type='ShaderNodeTexNoise')
        noise_sand.location = (-600, 200)
        noise_sand.inputs['Scale'].default_value = random.uniform(300, 500)
        noise_sand.inputs['Detail'].default_value = 6.0
        noise_sand.inputs['Roughness'].default_value = 0.6
        links.new(tex_coord.outputs['Generated'], noise_sand.inputs['Vector'])

        # 第2层: 小碎石颗粒纹理 (中频)
        noise_gravel = nodes.new(type='ShaderNodeTexNoise')
        noise_gravel.location = (-600, 50)
        noise_gravel.inputs['Scale'].default_value = random.uniform(60, 120)
        noise_gravel.inputs['Detail'].default_value = 4.0
        noise_gravel.inputs['Roughness'].default_value = 0.7
        links.new(tex_coord.outputs['Generated'], noise_gravel.inputs['Vector'])

        # 第3层: 地表色块变化 (低频)
        noise_color = nodes.new(type='ShaderNodeTexNoise')
        noise_color.location = (-600, -100)
        noise_color.inputs['Scale'].default_value = random.uniform(10, 25)
        noise_color.inputs['Detail'].default_value = 3.0
        links.new(tex_coord.outputs['Generated'], noise_color.inputs['Vector'])

        # 颜色混合: 基础色 <-> 深色 (模拟干湿土块)
        color_mix = nodes.new(type='ShaderNodeMixRGB')
        color_mix.location = (-300, 0)
        color_mix.blend_type = 'MIX'
        color_mix.inputs['Color1'].default_value = params["base_color"]
        color_mix.inputs['Color2'].default_value = params["dark_color"]
        links.new(noise_color.outputs['Fac'], color_mix.inputs['Fac'])

        # Mix节点输出兼容处理
        color_output = None
        for out_name in color_mix.outputs.keys():
            if 'result' in out_name.lower() or out_name in ('Image', 'Result', 'Out'):
                color_output = color_mix.outputs[out_name]
                break
        if color_output is None and len(color_mix.outputs) > 0:
            color_output = color_mix.outputs[0]

        if color_output:
            links.new(color_output, principled.inputs['Base Color'])

        # 凹凸: 混合细沙+碎石纹理
        bump_mix = nodes.new(type='ShaderNodeMixRGB')
        bump_mix.location = (-300, -250)
        bump_mix.blend_type = 'ADD'
        bump_mix.inputs['Fac'].default_value = 0.6
        links.new(noise_sand.outputs['Fac'], bump_mix.inputs['Color1'])
        links.new(noise_gravel.outputs['Fac'], bump_mix.inputs['Color2'])

        bump = nodes.new(type='ShaderNodeBump')
        bump.location = (-100, -300)
        bump.inputs['Strength'].default_value = 0.15
        bump.inputs['Distance'].default_value = 0.02
        # bump_mix输出兼容
        bm_output = None
        for out_name in bump_mix.outputs.keys():
            if 'result' in out_name.lower() or out_name in ('Image', 'Result', 'Out'):
                bm_output = bump_mix.outputs[out_name]
                break
        if bm_output is None and len(bump_mix.outputs) > 0:
            bm_output = bump_mix.outputs[0]
        if bm_output:
            links.new(bm_output, bump.inputs['Height'])
        links.new(bump.outputs['Normal'], principled.inputs['Normal'])

        # 输出
        output_node = nodes.new(type='ShaderNodeOutputMaterial')
        output_node.location = (450, 0)
        links.new(principled.outputs['BSDF'], output_node.inputs['Surface'])

        if ground_obj.data.materials:
            ground_obj.data.materials[0] = mat
        else:
            ground_obj.data.materials.append(mat)

    def _setup_camera(self):
        """
        设置摄像机 - 90度垂直向下的正射视角
        模拟无人机正射拍摄, 使用正交相机消除透视畸变
        """
        cam_config = self.config["camera"]

        # 创建摄像机
        bpy.ops.object.camera_add(location=(0, 0, 12))
        camera = bpy.context.active_object
        camera.name = "MainCamera"

        # 设置为正交相机 (正射投影, 无透视畸变)
        camera.data.type = 'ORTHO'
        camera.data.ortho_scale = cam_config.get("ortho_scale", 10.0)

        # 拍摄高度 (拉远高度)
        height = random.uniform(
            cam_config["height_range"]["min"],
            cam_config["height_range"]["max"]
        )

        # 水平偏移 (模拟无人机位置漂移)
        offset_x = random.uniform(
            cam_config["horizontal_offset_range"]["min"],
            cam_config["horizontal_offset_range"]["max"]
        )
        offset_y = random.uniform(
            cam_config["horizontal_offset_range"]["min"],
            cam_config["horizontal_offset_range"]["max"]
        )

        # 航向旋转 (模拟无人机航向变化)
        yaw = random.uniform(
            math.radians(cam_config["yaw_range"]["min"]),
            math.radians(cam_config["yaw_range"]["max"])
        )

        camera.location = Vector((offset_x, offset_y, height))

        # 90度垂直向下 (绕X轴旋转90度, 然后绕Z轴旋转航向)
        camera.rotation_euler = Euler((0, 0, yaw), 'XYZ')

        # 设置为活动摄像机
        bpy.context.scene.camera = camera

        return camera

    def _setup_lighting(self):
        """
        设置光照系统 - 太阳45度固定, 方位角30-60随机
        硬阴影模式(光源尺寸极小), 强度降50%, 环境光0.2-0.3
        """
        light_config = self.config["lighting"]
        lights = {}

        # === 主光源：太阳光 (45度固定高度角, 硬阴影) ===
        sun_intensity = random.uniform(
            light_config["sun_intensity_range"]["min"],
            light_config["sun_intensity_range"]["max"]
        )
        elevation = math.radians(45)  # 固定45度
        azimuth = random.uniform(
            math.radians(light_config["sun_angle_azimuth"]["min"]),
            math.radians(light_config["sun_angle_azimuth"]["max"])
        )

        # 计算太阳光位置
        sun_x = math.cos(elevation) * math.sin(azimuth)
        sun_y = math.cos(elevation) * math.cos(azimuth)
        sun_z = math.sin(elevation)

        bpy.ops.object.light_add(type='SUN', location=(sun_x * 10, sun_y * 10, sun_z * 10))
        sun = bpy.context.active_object
        sun.name = "SunLight"
        sun.data.energy = sun_intensity
        # 接近自然白色光
        sun.data.color = (1.0, 0.98, 0.95)
        # 硬阴影: 光源角度极小, 阴影边缘锐利清晰
        sun.data.angle = math.radians(light_config.get("sun_angle_size", 0.1))
        sun.rotation_euler = Euler((
            math.pi / 2 - elevation,
            0,
            azimuth + math.pi
        ), 'XYZ')
        lights["sun"] = sun

        # === 弱环境光补光 (0.2-0.3, 维持明暗对比) ===
        ambient_range = light_config.get("ambient_intensity_range", {})
        ambient_intensity = random.uniform(
            ambient_range.get("min", 0.2),
            ambient_range.get("max", 0.3)
        )

        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("World")
            bpy.context.scene.world = world

        world.use_nodes = True
        bg_nodes = world.node_tree.nodes
        bg_links = world.node_tree.links
        bg_nodes.clear()

        # 背景设为地表色调 (正射视角下不可见, 但保留弱环境光)
        bg_color = random.choice(self.config["background"]["colors"])

        bg_node = bg_nodes.new(type='ShaderNodeBackground')
        bg_node.inputs['Color'].default_value = bg_color
        bg_node.inputs['Strength'].default_value = ambient_intensity

        output = bg_nodes.new(type='ShaderNodeOutputWorld')
        bg_links.new(bg_node.outputs['Background'], output.inputs['Surface'])

        lights["world"] = world

        return lights

    def _setup_background(self):
        """背景已移除天空 (无人机正射视角向下不出现天空)"""
        pass

    def _create_debris_objects(self):
        """
        创建干扰物 - 少量枯草、细树枝 (占画面面积<5%)
        提升模型抗干扰能力
        """
        debris_config = self.config.get("debris_objects", {})
        if not debris_config.get("enabled", False):
            return []

        debris_list = []
        max_count = debris_config.get("max_count", 8)
        debris_types = debris_config.get("types", ["dead_grass", "twig"])
        ground_size = self.config["ground_size"]

        count = random.randint(2, max_count)

        for i in range(count):
            debris_type = random.choice(debris_types)
            try:
                obj = self._create_single_debris(debris_type, ground_size)
                if obj:
                    obj["is_debris"] = True
                    debris_list.append(obj)
            except Exception:
                continue

        return debris_list

    def _create_single_debris(self, debris_type, ground_size):
        """创建单个干扰物 (枯草或细树枝)"""
        x = random.uniform(-ground_size * 0.4, ground_size * 0.4)
        y = random.uniform(-ground_size * 0.4, ground_size * 0.4)
        z = 0.02

        if debris_type == "dead_grass":
            # 枯草: 细长圆柱
            length = random.uniform(0.15, 0.4)
            bpy.ops.mesh.primitive_cylinder_add(
                radius=0.005,
                depth=length,
                location=(x, y, z)
            )
            grass = bpy.context.active_object
            grass.name = f"Debris_grass_{random.randint(1000, 9999)}"
            # 随机倾斜
            grass.rotation_euler = Euler((
                random.uniform(0, math.pi * 0.4),
                random.uniform(0, math.pi * 0.4),
                random.uniform(0, math.pi * 2)
            ), 'XYZ')
            # 枯草材质 (枯黄色)
            mat = bpy.data.materials.new(name=f"MAT_grass_{random.randint(100,999)}")
            mat.use_nodes = True
            mat.node_tree.nodes.clear()
            bsdf = mat.node_tree.nodes.new(type='ShaderNodeBsdfPrincipled')
            bsdf.inputs['Base Color'].default_value = (
                random.uniform(0.5, 0.65),
                random.uniform(0.4, 0.5),
                random.uniform(0.2, 0.3),
                1.0
            )
            bsdf.inputs['Roughness'].default_value = 0.9
            output = mat.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
            mat.node_tree.links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])
            grass.data.materials.append(mat)
            return grass

        elif debris_type == "twig":
            # 细树枝: 弯曲细圆柱
            length = random.uniform(0.2, 0.6)
            bpy.ops.mesh.primitive_cylinder_add(
                radius=0.008,
                depth=length,
                location=(x, y, z)
            )
            twig = bpy.context.active_object
            twig.name = f"Debris_twig_{random.randint(1000, 9999)}"
            twig.rotation_euler = Euler((
                random.uniform(0, math.pi * 0.3),
                random.uniform(0, math.pi * 0.3),
                random.uniform(0, math.pi * 2)
            ), 'XYZ')
            # 树枝材质 (深褐色)
            mat = bpy.data.materials.new(name=f"MAT_twig_{random.randint(100,999)}")
            mat.use_nodes = True
            mat.node_tree.nodes.clear()
            bsdf = mat.node_tree.nodes.new(type='ShaderNodeBsdfPrincipled')
            bsdf.inputs['Base Color'].default_value = (
                random.uniform(0.2, 0.3),
                random.uniform(0.15, 0.22),
                random.uniform(0.1, 0.15),
                1.0
            )
            bsdf.inputs['Roughness'].default_value = 0.85
            output = mat.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
            mat.node_tree.links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])
            twig.data.materials.append(mat)
            return twig

        return None

    def randomize_scene_variation(self):
        """
        对已搭建的场景进行随机变化
        用于批量生成时每张图像的场景差异
        """
        if not BLENDER_AVAILABLE:
            return

        # 随机调整光源强度 (模拟不同时段天气)
        sun = bpy.data.objects.get("SunLight")
        if sun:
            sun.data.energy *= random.uniform(0.85, 1.15)


def create_scene(config):
    """
    便捷函数：创建完整场景

    Args:
        config: SCENE_CONFIG 配置字典

    Returns:
        dict: 场景组件字典
    """
    builder = SceneBuilder(config)
    return builder.setup_scene()
