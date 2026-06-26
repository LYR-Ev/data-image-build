"""
石头3D模型程序化生成模块
支持多种岩石类型：卵石(pebble)、碎石(gravel)、岩块(boulder)、碎片(fragment)
使用Blender的bpy API进行程序化建模
完全兼容 Blender 5.x 后台模式（无编辑模式操作）
"""

import math
import random
import logging
import uuid

# Blender API imports - 这些在Blender环境中运行时才可用
try:
    import bpy
    import bmesh
    from mathutils import Vector, Euler
    BLENDER_AVAILABLE = True
except ImportError:
    BLENDER_AVAILABLE = False
    print("[警告] Blender API 不可用，此模块需在 Blender 环境中运行")


class RockGenerator:
    """程序化石头生成器 - 纯Python/bmesh实现，无需编辑模式"""

    def __init__(self, config):
        self.config = config
        self.rock_types = config["rock_types"]
        self.color_palette = config.get("rock_color_presets", {})
        self.dirt_config = config.get("dirt_effect", {})
        self.shape_config = config.get("shape_irregularity", {})
        self.logger = logging.getLogger(__name__)

    def create_rock(self, rock_type=None, location=(0, 0, 0), size=None,
                    rotation=None, custom_color=None):
        """
        创建单个石头对象（纯数据驱动，不使用编辑模式）
        """
        if not BLENDER_AVAILABLE:
            raise RuntimeError("Blender API 不可用")

        # 选择石头类型
        if rock_type is None:
            rock_type = self._random_rock_type()

        type_config = self.rock_types[rock_type]

        # 确定大小
        if size is None:
            size_min = type_config["size_range"]["min"]
            size_max = type_config["size_range"]["max"]
            size = random.uniform(size_min, size_max)

        # 根据类型创建不同形状的石头
        if rock_type == "pebble":
            obj = self._create_pebble(size)
        elif rock_type == "gravel":
            obj = self._create_gravel(size)
        elif rock_type == "boulder":
            obj = self._create_boulder(size)
        elif rock_type == "fragment":
            obj = self._create_fragment(size)
        else:
            obj = self._create_pebble(size)

        # 设置名称
        rock_id = str(uuid.uuid4())[:8]
        obj.name = f"rock_{rock_type}_{rock_id}"

        # 设置位置和旋转
        obj.location = Vector(location)
        if rotation is None:
            rotation = (
                random.uniform(0, math.pi * 2),
                random.uniform(0, math.pi * 2),
                random.uniform(0, math.pi * 2)
            )
        obj.rotation_euler = Euler(rotation, 'XYZ')

        # 应用材质 (4种真实岩石色调 + 程序化纹理 + 泥土污渍)
        color = custom_color or self._pick_rock_color()
        roughness_min = type_config["roughness_range"]["min"]
        roughness_max = type_config["roughness_range"]["max"]
        roughness = random.uniform(roughness_min, roughness_max)
        self._apply_rock_material(obj, color, roughness, rock_type)

        metadata = {
            "id": rock_id,
            "type": rock_type,
            "size": size,
            "location": location,
            "rotation": rotation,
            "color": color,
            "roughness": roughness,
            "object_name": obj.name,
        }
        return obj, metadata

    def _random_rock_type(self):
        """根据权重随机选择石头类型"""
        types = list(self.rock_types.keys())
        weights = [self.rock_types[t]["weight"] for t in types]
        return random.choices(types, weights=weights)[0]

    def _pick_rock_color(self):
        """
        从4种基础岩石色调中随机选择, 并对颜色和饱和度做随机偏移
        灰白、土黄、青灰、褐红
        """
        if not self.color_palette:
            # 回退到默认灰色
            return (0.45, 0.42, 0.38, 1.0)

        preset_name = random.choice(list(self.color_palette.keys()))
        preset = self.color_palette[preset_name]
        base = preset["base"]
        variation = preset.get("variation", 0.1)

        # 随机偏移RGB
        r = max(0.05, min(0.95, base[0] + random.uniform(-variation, variation)))
        g = max(0.05, min(0.95, base[1] + random.uniform(-variation, variation)))
        b = max(0.05, min(0.95, base[2] + random.uniform(-variation, variation)))

        return (r, g, b, 1.0)

    def _set_input_safe(self, node, input_name, value):
        """安全设置节点输入（兼容不同Blender版本的属性名差异）"""
        try:
            node.inputs[input_name].default_value = value
        except (KeyError, TypeError):
            pass  # 该输入在当前Blender版本中不存在，忽略

    # ==================== 核心工具方法 ====================

    def _create_primitive_and_deform(self, primitive_func, base_size,
                                      deform_func, scale_xyz,
                                      add_subsurf=False, subsurf_levels=1):
        """
        统一的创建流程：
        1. 创建基础原始网格
        2. 用纯bmesh变形（不进入编辑模式）
        3. 写回mesh数据
        4. 应用缩放到顶点坐标中（避免需要transform_apply）

        Args:
            primitive_func: 无参函数，调用 bpy.ops.mesh.primitive_xxx_add()
            base_size: 基础尺寸
            deform_func: 函数(bm) -> None，对bmesh顶点进行变形
            scale_xyz: 三轴缩放元组 (sx, sy, sz)
            add_subsurf: 是否添加细分修改器
            subsurf_levels: 细分级别
        Returns:
            blender object
        """
        # 步骤1: 创建基础物体
        primitive_func()
        obj = bpy.context.active_object

        # 步骤2: 用纯bmesh复制+变形（不进入编辑模式！）
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
        except (AttributeError, TypeError):
            # 手动复制顶点和面
            for v in obj.data.vertices:
                bm.verts.new(v.co)
            for p in obj.data.polygons:
                try:
                    bm.faces.new([bm.verts[i] for i in p.vertices])
                except Exception:
                    pass
            bm.verts.ensure_lookup_table()
            if hasattr(bm.faces, 'ensure_lookup_table'):
                bm.faces.ensure_lookup_table()

        # 步骤3: 执行用户自定义变形
        deform_func(bm)

        # 步骤4: 将缩放直接应用到顶点坐标（替代transform_apply）
        sx, sy, sz = scale_xyz
        for vert in bm.verts:
            vert.co.x *= sx
            vert.co.y *= sy
            vert.co.z *= sz

        # 步骤5: 清空原mesh并写入新数据
        obj.data.clear_geometry()
        try:
            bm.to_mesh(obj.data)
        except (AttributeError, TypeError):
            bmesh_to_mesh_compat(bm, obj.data)
        bm.free()

        # 重置scale为(1,1,1)因为已经烘焙到顶点了
        obj.scale = (1.0, 1.0, 1.0)

        # 步骤6: 可选添加细分曲面修改器
        if add_subsurf:
            subsurf = obj.modifiers.new(name="Subsurf", type='SUBSURF')
            subsurf.levels = subsurf_levels
            subsurf.render_levels = subsurf_levels + 1

        return obj

    # ==================== 各类石头的形状生成 ====================

    def _create_pebble(self, base_size):
        """卵石/鹅卵石 - 不规则椭球形(强化变形, 添加缺口凸起)"""
        mult = self.shape_config.get("noise_strength_multiplier", 2.0)
        gap_prob = self.shape_config.get("gap_probability", 0.15)

        def make_prim():
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=32, ring_count=24)

        def deform(bm):
            noise_scale = 0.15 * mult
            for vert in bm.verts:
                n = vert.normal.copy()
                nv = self._smooth_noise(vert.co.x*3, vert.co.y*3, vert.co.z*3)
                # 不规则变形: 主噪声 + 高频细节
                nv2 = self._sharp_noise(vert.co.x*8, vert.co.y*8, vert.co.z*8) * 0.3
                vert.co += n * (nv + nv2) * noise_scale
            # 不规则压扁
            sf = random.uniform(0.65, 1.0)
            for vert in bm.verts:
                vert.co.z *= sf
            # 随机缺口/凸起
            if random.random() < gap_prob:
                bump_vert = random.choice(list(bm.verts))
                bump_vert.co += bump_vert.normal.copy() * random.uniform(0.1, 0.3)

        return self._create_primitive_and_deform(
            make_prim, base_size, deform,
            (random.uniform(0.85, 1.15), random.uniform(0.95, 1.35),
             random.uniform(0.65, 0.95)),
            add_subsurf=True, subsurf_levels=1
        )

    def _create_gravel(self, base_size):
        """碎石/砾石 - 多面体棱角形(强化破碎棱角)"""
        mult = self.shape_config.get("noise_strength_multiplier", 2.0)

        def make_prim():
            bpy.ops.mesh.primitive_uv_sphere_add(
                radius=1.0, segments=12, ring_count=8)

        def deform(bm):
            noise_scale = 0.25 * mult
            for vert in bm.verts:
                n = vert.normal.copy()
                nv = self._sharp_noise(vert.co.x*5, vert.co.y*5, vert.co.z*5)
                vert.co += n * nv * noise_scale
            # 随机棱角外凸
            for vert in bm.verts:
                if random.random() < 0.15:
                    vert.co += vert.normal.copy() * random.uniform(0.05, 0.2)

        return self._create_primitive_and_deform(
            make_prim, base_size, deform,
            (random.uniform(0.7, 1.3), random.uniform(0.7, 1.3),
             random.uniform(0.45, 1.05))
        )

    def _create_boulder(self, base_size):
        """大岩块 - 不规则块状(强化风化裂隙)"""
        mult = self.shape_config.get("noise_strength_multiplier", 2.0)

        def make_prim():
            bpy.ops.mesh.primitive_cube_add(size=2.0)

        def deform(bm):
            for vert in bm.verts:
                n = vert.normal.copy()
                ln = self._smooth_noise(vert.co.x*1.5, vert.co.y*1.5, vert.co.z*1.5) * 0.3 * mult
                sn = self._sharp_noise(vert.co.x*6, vert.co.y*6, vert.co.z*6) * 0.08 * mult
                # 风化裂隙: 高频尖锐噪声
                crack = self._sharp_noise(vert.co.x*15, vert.co.y*15, vert.co.z*15) * 0.05
                vert.co += n * (ln + sn + crack)

        return self._create_primitive_and_deform(
            make_prim, base_size, deform,
            (random.uniform(0.75, 1.3), random.uniform(0.75, 1.2),
             random.uniform(0.55, 1.15))
        )

    def _create_fragment(self, base_size):
        """岩石碎片/角砾 - 扁平薄片状(强化破碎边缘)"""
        mult = self.shape_config.get("noise_strength_multiplier", 2.0)

        def make_prim():
            bpy.ops.mesh.primitive_cone_add(
                vertices=random.choice([3, 4, 5]),
                radius1=1.0, depth=0.5
            )

        def deform(bm):
            for vert in bm.verts:
                n = vert.normal.copy() if vert.normal.length > 0 else Vector((0, 0, 1))
                nv = self._sharp_noise(vert.co.x*8, vert.co.y*8, vert.co.z*8)
                vert.co += n * nv * 0.2 * mult
                vert.co += Vector((
                    random.uniform(-0.08, 0.08),
                    random.uniform(-0.08, 0.08),
                    random.uniform(-0.04, 0.04)
                ))
            # 边缘破碎
            for vert in bm.verts:
                if vert.co.z > 0.1 and random.random() < 0.2:
                    vert.co.z += random.uniform(-0.1, 0.05)

        return self._create_primitive_and_deform(
            make_prim, base_size, deform,
            (random.uniform(1.0, 2.2), random.uniform(1.0, 2.2),
             random.uniform(0.12, 0.4))
        )

    # ==================== 噪声函数 ====================

    def _smooth_noise(self, x, y, z):
        """平滑噪声 - 用于圆润形状"""
        v = 0.0
        v += math.sin(x*1.0)*math.cos(y*1.0)*math.sin(z*1.0)*0.5
        v += math.sin(x*2.1+1.3)*math.cos(y*2.1)*math.sin(z*2.1+0.7)*0.25
        v += math.sin(x*4.3)*math.cos(y*4.3+2.1)*math.sin(z*4.3+1.5)*0.125
        return v

    def _sharp_noise(self, x, y, z):
        """锐利噪声 - 用于棱角形状"""
        v = 0.0
        v += abs(math.sin(x*1.7)*math.cos(y*1.3)*math.sin(z*2.1))*0.6
        v += abs(math.sin(x*3.9+0.8)*math.cos(y*3.5+1.2))*0.3
        v += abs(math.sin(x*7.1)*math.cos(y*6.8+0.5)*math.sin(z*7.3))*0.1
        return v

    # ==================== 材质系统 ====================

    def _apply_rock_material(self, obj, color, roughness, rock_type):
        """
        为石头应用PBR材质 (多层程序化岩石纹理 + 泥土污渍)
        - 多层噪声叠加: 凹凸质感、风化裂隙、颗粒感
        - 泥土附着: 底部、缝隙处叠加沙土污渍
        - 边缘脏化处理
        """
        mat_name = f"MAT_{rock_type}_{random.randint(1000, 9999)}"
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()

        # === 主着色器 (粗糙度>0.8, 关闭高光反射, 哑光岩石质感) ===
        principled = nodes.new(type='ShaderNodeBsdfPrincipled')
        principled.location = (200, 0)
        principled.inputs['Base Color'].default_value = color
        # 粗糙度统一提高至0.8以上
        principled.inputs['Roughness'].default_value = max(0.85, roughness)

        # 关闭高光反射 (Specular=0), 避免表面发亮发白
        self._set_input_safe(principled, 'Specular', 0.0)
        self._set_input_safe(principled, 'Specular IOR Level', 0.0)
        self._set_input_safe(principled, 'Subsurface Weight', 0.0)

        # === 纹理坐标 ===
        tex_coord = nodes.new(type='ShaderNodeTexCoord')
        tex_coord.location = (-900, 0)

        # === 第1层: 粗糙凹凸纹理 (大尺度风化) ===
        noise1 = nodes.new(type='ShaderNodeTexNoise')
        noise1.location = (-700, 200)
        noise1.inputs['Scale'].default_value = random.uniform(15, 40)
        noise1.inputs['Detail'].default_value = random.uniform(8, 12)
        noise1.inputs['Roughness'].default_value = random.uniform(0.5, 0.8)
        links.new(tex_coord.outputs['Generated'], noise1.inputs['Vector'])

        # === 第2层: 颗粒感细节纹理 (中尺度) ===
        noise2 = nodes.new(type='ShaderNodeTexNoise')
        noise2.location = (-700, 50)
        noise2.inputs['Scale'].default_value = random.uniform(80, 150)
        noise2.inputs['Detail'].default_value = random.uniform(10, 15)
        noise2.inputs['Roughness'].default_value = random.uniform(0.3, 0.6)
        links.new(tex_coord.outputs['Generated'], noise2.inputs['Vector'])

        # === 第3层: 风化裂隙纹理 (高频细线) ===
        noise3 = nodes.new(type='ShaderNodeTexNoise')
        noise3.location = (-700, -100)
        noise3.inputs['Scale'].default_value = random.uniform(200, 400)
        noise3.inputs['Detail'].default_value = 2.0
        noise3.inputs['Roughness'].default_value = 0.9
        links.new(tex_coord.outputs['Generated'], noise3.inputs['Vector'])

        # === 混合多层噪声 -> 凹凸高度图 ===
        mix_height = nodes.new(type='ShaderNodeMixRGB')
        mix_height.location = (-500, 100)
        mix_height.blend_type = 'ADD'
        mix_height.inputs['Fac'].default_value = 0.5
        links.new(noise1.outputs['Fac'], mix_height.inputs['Color1'])
        links.new(noise2.outputs['Fac'], mix_height.inputs['Color2'])

        mix_height2 = nodes.new(type='ShaderNodeMixRGB')
        mix_height2.location = (-350, 100)
        mix_height2.blend_type = 'ADD'
        mix_height2.inputs['Fac'].default_value = 0.3
        links.new(mix_height.outputs[0], mix_height2.inputs['Color1'])
        links.new(noise3.outputs['Fac'], mix_height2.inputs['Color2'])

        # === 凹凸节点 (强化法线凹凸细节, 提升轮廓辨识度) ===
        bump_node = nodes.new(type='ShaderNodeBump')
        bump_node.location = (-150, -150)
        bump_node.inputs['Strength'].default_value = random.uniform(0.6, 1.0)  # 提高强度
        bump_node.inputs['Distance'].default_value = 0.08
        links.new(mix_height2.outputs[0], bump_node.inputs['Height'])
        links.new(bump_node.outputs['Normal'], principled.inputs['Normal'])

        # === 颜色变化: 噪声调制基础色 (模拟矿物不均匀) ===
        color_mix = nodes.new(type='ShaderNodeMixRGB')
        color_mix.location = (0, 100)
        color_mix.blend_type = 'MULTIPLY'
        color_mix.inputs['Fac'].default_value = 0.3
        color_mix.inputs['Color1'].default_value = color
        # 暗色调
        dark_color = (color[0] * 0.6, color[1] * 0.6, color[2] * 0.6, 1.0)
        color_mix.inputs['Color2'].default_value = dark_color
        links.new(noise1.outputs['Fac'], color_mix.inputs['Fac'])
        links.new(color_mix.outputs[0], principled.inputs['Base Color'])

        # === 泥土附着效果 (底部、缝隙污渍) ===
        if self.dirt_config.get("enabled", True):
            dirt_color = self.dirt_config.get("dirt_color", (0.25, 0.20, 0.14, 1.0))
            dirt_coverage = self.dirt_config.get("dirt_coverage", 0.35)

            # 用噪声控制泥土分布 (低处、缝隙处更多)
            dirt_noise = nodes.new(type='ShaderNodeTexNoise')
            dirt_noise.location = (-500, -300)
            dirt_noise.inputs['Scale'].default_value = random.uniform(20, 50)
            dirt_noise.inputs['Detail'].default_value = 6.0
            links.new(tex_coord.outputs['Generated'], dirt_noise.inputs['Vector'])

            # 泥土颜色混合
            dirt_mix = nodes.new(type='ShaderNodeMixRGB')
            dirt_mix.location = (-150, -50)
            dirt_mix.blend_type = 'MIX'
            dirt_mix.inputs['Fac'].default_value = dirt_coverage
            dirt_mix.inputs['Color2'].default_value = dirt_color
            # 将泥土噪声连到Fac上
            links.new(dirt_noise.outputs['Fac'], dirt_mix.inputs['Fac'])
            # 当前Base Color作为Color1
            links.new(color_mix.outputs[0], dirt_mix.inputs['Color1'])
            links.new(dirt_mix.outputs[0], principled.inputs['Base Color'])

            # 泥土增加粗糙度
            dirt_rough = nodes.new(type='ShaderNodeMath')
            dirt_rough.location = (-50, -250)
            dirt_rough.operation = 'ADD'
            dirt_rough.inputs[1].default_value = 0.1
            links.new(dirt_noise.outputs['Fac'], dirt_rough.inputs[0])
            links.new(dirt_rough.outputs[0], principled.inputs['Roughness'])

        # === 输出 ===
        output_node = nodes.new(type='ShaderNodeOutputMaterial')
        output_node.location = (450, 0)
        links.new(principled.outputs['BSDF'], output_node.inputs['Surface'])

        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)


def bmesh_to_mesh_compat(bm, mesh):
    """兼容性回退: bmesh -> mesh"""
    try:
        bm.to_mesh(mesh)
    except (AttributeError, TypeError):
        try:
            bmesh.to_mesh(bm, mesh)
        except (AttributeError, TypeError):
            pass


def create_rock_collection(config, num_rocks, scene_bounds=5.0):
    """批量创建石头集合"""
    generator = RockGenerator(config)
    rocks = []
    for i in range(num_rocks):
        x = random.uniform(-scene_bounds * 0.8, scene_bounds * 0.8)
        y = random.uniform(-scene_bounds * 0.8, scene_bounds * 0.8)
        z = 0.001 + i * 0.0001
        try:
            obj, metadata = generator.create_rock(location=(x, y, z))
            rocks.append((obj, metadata))
        except Exception as e:
            print(f"[错误] 创建第 {i+1} 个石头失败: {e}")
    return rocks


if __name__ == "__main__":
    test_rock_generation()
