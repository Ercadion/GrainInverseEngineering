"""고체 로켓 모터 → 단면 → 분해 → 그레인 주조 → 조립 — Blender 장면 생성 스크립트.

치수는 실제 TMS 시험 모터 (사양서): 그레인 Ø40 / 코어 Ø15.5, 74 mm × 3 (간격 4 mm),
연소실 230 mm, 노즐목 Ø10.49, 팽창비 8 (출구 Ø29.7), 수렴 45° / 확산 12°.
1 Blender 단위 = 1 cm.  축은 +X (전방 폐쇄부 −X, 노즐 +X).

    python build_scene.py --out scene.blend [--labels labels.json]

자막·치수선은 렌더 뒤 `compose.py` 가 한글 폰트로 합성한다 (라벨 위치는 여기서 투영해 저장).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import bpy  # noqa: F401  (bpy 를 먼저 불러와야 bmesh 가 잡힌다)
import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

FPS = 24
# ── 타임라인 (프레임) ─────────────────────────────────────────────────────────
T = dict(
    fire0=1, cut0=110, cut1=190, burnout=250, explode0=270, explode1=350,
    iso0=360, iso1=455,
    cast0=470, kno3_0=480, kno3_1=545, sorb0=555, sorb1=615,
    melt0=630, melt1=745,
    pour0=760, pour1=870,
    cure0=875, cure1=930, demold0=935, demold1=1000,
    asm0=1015, asm1=1140,
    tool0=1150, end=1275,
)
CAST_X = 200.0        # 주조 장면은 모터에서 멀리 떨어진 곳 (+X 200 cm)

# ── 치수 [cm] ────────────────────────────────────────────────────────────────
R_G, R_C, L_G, GAP = 2.0, 0.775, 7.4, 0.4
SEG_X = [-(L_G + GAP), 0.0, (L_G + GAP)]
R_LIN, R_CI, R_CO = 2.1, 2.1, 2.35
# 모터 형상 (발표자 제공 단면도 기준): 두꺼운 전방 벌크헤드(중앙 압력 포트) · 그레인 앞뒤와
# 사이의 스페이서 링 · 반경 방향 볼트 · 케이스 끝에 끼운 수렴-확산 노즐
X_SP0, X_SP1 = -11.9, 11.9            # 양 끝 스페이서 링 바깥면
X_BH0 = -13.8                         # 전방 벌크헤드 앞면 (두께 1.9 cm)
X_CASE0, X_CASE1 = -14.3, 13.0
X_NZ_FL, X_THROAT0, X_THROAT1, X_EXIT = 13.6, 13.7, 13.9, 21.0
R_PORT = 0.2
R_THROAT, R_EXIT = 1.049 / 2, 2.97 / 2


# ════════════════════════════════════════════════════════════════════ 유틸
def lathe(name, prof, mats=None, seg=72, a0=0.0, a1=2 * math.pi, cap=False):
    """(x, r) 닫힌 다각형을 X 축으로 회전. mats[i] = 변 i 의 재질 번호."""
    full = abs(a1 - a0 - 2 * math.pi) < 1e-9
    n_a = seg if full else seg + 1
    bm = bmesh.new()
    rings = []
    for j in range(n_a):
        th = a0 + (a1 - a0) * j / seg
        rings.append([bm.verts.new((x, r * math.cos(th), r * math.sin(th))) for x, r in prof])
    np_ = len(prof)
    for j in range(seg):
        j2 = (j + 1) % n_a if full else j + 1
        for i in range(np_):
            i2 = (i + 1) % np_
            vs = [rings[j][i], rings[j][i2], rings[j2][i2], rings[j2][i]]
            # 축 위 점(r=0)이 겹치면 삼각형으로
            uniq = []
            for v in vs:
                if all((v.co - u.co).length > 1e-9 for u in uniq):
                    uniq.append(v)
            if len(uniq) >= 3:
                try:
                    f = bm.faces.new(uniq)
                    f.material_index = mats[i] if mats else 0
                except ValueError:
                    pass
    if not full and cap:
        for ring in (rings[0], rings[-1]):
            try:
                f = bm.faces.new(ring)
                f.material_index = 0
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def mat(name, color, metal=0.0, rough=0.5, emit=None, estr=0.0, sss=0.0, alpha=1.0,
        transmission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.3, 0.2, 0.1)
    if transmission:
        b.inputs["Transmission Weight"].default_value = transmission
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = estr
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def key(ob, path, frame, value, interp=None, idx=-1):
    setattr_path(ob, path, value)
    ob.keyframe_insert(data_path=path, frame=frame, index=idx)
    if interp:
        set_interp(ob, path, frame, interp)


def setattr_path(ob, path, value):
    if path.startswith("["):
        ob[path[2:-2]] = value
        return
    attr = getattr(ob, path)
    if hasattr(attr, "__len__") and not isinstance(value, (int, float)):
        for i, v in enumerate(value):
            attr[i] = v
    else:
        setattr(ob, path, value)


def set_interp(ob, path, frame, interp):
    ad = ob.animation_data if hasattr(ob, "animation_data") else None
    if not ad or not ad.action:
        return
    for fc in fcurves_of(ad.action):
        if fc.data_path == path:
            for kp in fc.keyframe_points:
                if abs(kp.co[0] - frame) < 0.5:
                    kp.interpolation = interp


def fcurves_of(action):
    """Blender 4.4+ 의 레이어드 액션과 옛 액션 모두에서 F-커브를 모은다."""
    if hasattr(action, "fcurves") and len(getattr(action, "fcurves", [])):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def move(ob, f0, f1, loc=None, rot=None, scale=None):
    """f0 의 현재 값 → f1 에서 목표값 (베지어)."""
    for path, v in (("location", loc), ("rotation_euler", rot), ("scale", scale)):
        if v is None:
            continue
        ob.keyframe_insert(data_path=path, frame=f0)
        setattr_path(ob, path, v)
        ob.keyframe_insert(data_path=path, frame=f1)


def node_key(m, socket, frame, value, node="Principled BSDF"):
    s = m.node_tree.nodes[node].inputs[socket]
    s.default_value = value
    s.keyframe_insert("default_value", frame=frame)


def cyl(name, r, h, loc=(0, 0, 0), seg=48, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, vertices=seg, location=loc,
                                        rotation=rot)
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    return ob


def assign(ob, *ms):
    ob.data.materials.clear()
    for m in ms:
        ob.data.materials.append(m)


def set_origin_top(ob):
    zmax = max(v.co.z for v in ob.data.vertices)
    for v in ob.data.vertices:
        v.co.z -= zmax
    ob.location.z += zmax


def set_origin_bottom(ob):
    """세운 원기둥의 원점을 바닥면으로 (높이 방향 scale 애니메이션용)."""
    zmin = min(v.co.z for v in ob.data.vertices)
    for v in ob.data.vertices:
        v.co.z -= zmin
    ob.location.z += zmin


# ════════════════════════════════════════════════════════════════════ 장면
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, T["end"]
    sc.unit_settings.scale_length = 0.01

    # 월드: 어두운 남색 그라데이션
    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.012, 0.014, 0.02, 1)
    bg.inputs["Strength"].default_value = 1.0
    # 카메라에는 어두운 배경, 반사에는 밝은 스튜디오 톤 (금속이 검게 보이지 않게)
    wn = w.node_tree
    refl = wn.nodes.new("ShaderNodeBackground")
    refl.inputs["Color"].default_value = (0.32, 0.34, 0.38, 1)
    refl.inputs["Strength"].default_value = 1.0
    lp = wn.nodes.new("ShaderNodeLightPath")
    mixw = wn.nodes.new("ShaderNodeMixShader")
    wn.links.new(lp.outputs["Is Camera Ray"], mixw.inputs["Fac"])
    wn.links.new(refl.outputs[0], mixw.inputs[1])
    wn.links.new(bg.outputs[0], mixw.inputs[2])
    wn.links.new(mixw.outputs[0], wn.nodes["World Output"].inputs["Surface"])

    # ── 재질 ─────────────────────────────────────────────────────────────
    M = dict(
        alu=mat("Aluminium", (0.80, 0.81, 0.83), metal=1.0, rough=0.28),
        steel=mat("Steel", (0.50, 0.51, 0.53), metal=1.0, rough=0.4),
        graphite=mat("Graphite", (0.05, 0.05, 0.055), rough=0.55),
        liner=mat("PaperLiner", (0.62, 0.45, 0.27), rough=0.8),
        spacer=mat("SpacerRing", (0.50, 0.26, 0.17), metal=0.3, rough=0.45),
        grain=mat("KNSB_cast", (0.93, 0.91, 0.87), rough=0.45, sss=0.15),
        burn=mat("KNSB_burning", (0.93, 0.91, 0.87), rough=0.45, emit=(1.0, 0.45, 0.08),
                 estr=0.0),
        table=mat("Bench", (0.16, 0.17, 0.19), rough=0.7),
        pot=mat("StainlessPot", (0.75, 0.76, 0.78), metal=1.0, rough=0.22),
        burner=mat("Burner", (0.04, 0.04, 0.045), metal=0.6, rough=0.5),
        flame=mat("BurnerFlame", (0.1, 0.3, 1.0), emit=(0.15, 0.4, 1.0), estr=0.0),
        glass=mat("Beaker", (0.9, 0.95, 1.0), rough=0.05, transmission=1.0),
        kno3=mat("KNO3", (0.93, 0.95, 0.98), rough=0.65),
        sorb=mat("Sorbitol", (0.99, 0.99, 0.97), rough=0.8),
        melt=mat("Melt", (0.95, 0.95, 0.95), rough=0.6, sss=0.1),
        mandrel=mat("Mandrel", (0.92, 0.92, 0.9), rough=0.3),    # PTFE 맨드릴
        cutface=mat("CutFace", (0.93, 0.91, 0.87), rough=0.45),
    )

    # 플룸 (발광 + 투명, 가장자리 부드럽게)
    def plume_mat(name, col, strength):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1)
        em.inputs["Strength"].default_value = strength
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.55
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.noise_dimensions = "4D"
        noise.inputs["Scale"].default_value = 1.6
        noise.inputs["Detail"].default_value = 4.0
        ramp = nt.nodes.new("ShaderNodeMath")
        ramp.operation = "MULTIPLY"
        mul2 = nt.nodes.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"
        mul2.inputs[1].default_value = 1.4
        # facing(0=정면) 이 클수록 투명 → (1-facing)*noise 가 불투명도
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(lw.outputs["Facing"], inv.inputs[1])
        nt.links.new(inv.outputs[0], ramp.inputs[0])
        nt.links.new(noise.outputs["Fac"], ramp.inputs[1])
        nt.links.new(ramp.outputs[0], mul2.inputs[0])
        clamp = nt.nodes.new("ShaderNodeClamp")
        nt.links.new(mul2.outputs[0], clamp.inputs["Value"])
        gate = nt.nodes.new("ShaderNodeMath")          # 점화/소화 게이트 (키프레임)
        gate.name = "gate"
        gate.operation = "MULTIPLY"
        gate.inputs[1].default_value = 1.0
        nt.links.new(clamp.outputs[0], gate.inputs[0])
        nt.links.new(gate.outputs[0], mix.inputs["Fac"])
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
        return m, noise, gate

    pm_outer, nz_o, gate_o = plume_mat("PlumeOuter", (1.0, 0.42, 0.08), 9.0)
    pm_inner, nz_i, gate_i = plume_mat("PlumeInner", (1.0, 0.85, 0.5), 22.0)

    # ── 모터 ─────────────────────────────────────────────────────────────
    case = lathe("Case", [(X_CASE0, R_CI), (X_CASE1, R_CI), (X_CASE1, R_CO), (X_CASE0, R_CO)])
    assign(case, M["alu"])
    liner = lathe("Liner", [(X_SP0, 2.0), (X_SP1, 2.0), (X_SP1, R_LIN), (X_SP0, R_LIN)])
    assign(liner, M["liner"])
    grains, rings = [], []
    for i, x0 in enumerate(SEG_X):
        g = lathe(f"Grain{i + 1}", [(-L_G / 2, R_C), (L_G / 2, R_C), (L_G / 2, R_G),
                                     (-L_G / 2, R_G)], mats=[1, 1, 0, 1])
        assign(g, M["grain"], M["burn"])
        g.location.x = x0
        grains.append(g)
        # 그레인 뒤(노즐 쪽) 스페이서 링 — 그레인에 붙어 함께 움직인다
        rg = lathe(f"Spacer{i + 1}", [(L_G / 2, R_C + 0.05), (L_G / 2 + GAP, R_C + 0.05),
                                      (L_G / 2 + GAP, R_G), (L_G / 2, R_G)], seg=64)
        assign(rg, M["spacer"])
        rg.parent = g
        rings.append(rg)
    # 전방 벌크헤드 (중앙 압력 포트) + 맨 앞 스페이서 링
    closure = lathe("FwdClosure", [(X_BH0, R_PORT), (X_BH0, R_CI), (X_SP0, R_CI),
                                   (X_SP0, R_PORT)])
    assign(closure, M["alu"])
    ring0 = lathe("Spacer0", [(X_SP0, R_C + 0.05), (X_SP0 + GAP, R_C + 0.05),
                              (X_SP0 + GAP, R_G), (X_SP0, R_G)], seg=64)
    assign(ring0, M["spacer"])
    ring0.parent = closure
    # 노즐: 케이스 안 수렴부 → 노즐목 → 케이스 밖 확산 원뿔 (케이스 끝에 플랜지)
    nozzle = lathe("Nozzle", [(X_SP1, 1.9), (X_SP1, R_CI), (X_CASE1, R_CI), (X_CASE1, R_CO),
                              (X_NZ_FL, R_CO), (X_NZ_FL, 1.1), (X_EXIT, R_EXIT + 0.15),
                              (X_EXIT, R_EXIT), (X_THROAT1, R_THROAT),
                              (X_THROAT0, R_THROAT)])
    assign(nozzle, M["steel"])
    # 반경 방향 볼트 (케이스를 관통해 벌크헤드·노즐에 체결) — 각 끝 6 개
    def bolts(name, xb, parent):
        obs = []
        for k in range(6):
            th = math.pi / 6 + k * math.pi / 3
            d = Vector((0, math.cos(th), math.sin(th)))
            sh = cyl(f"{name}Shank{k}", 0.22, 0.9, loc=Vector((xb, 0, 0)) + d * 2.55)
            sh.rotation_euler = d.to_track_quat("Z", "X").to_euler()
            hd = cyl(f"{name}Head{k}", 0.48, 0.32, seg=6, loc=Vector((xb, 0, 0)) + d * 3.06)
            hd.rotation_euler = sh.rotation_euler
            for o in (sh, hd):
                assign(o, M["steel"])
                o.parent = parent
                obs.append(o)
        return obs
    bolt_obs = bolts("FwdBolt", (X_CASE0 + X_SP0) / 2 - 0.3, closure) + \
        bolts("AftBolt", (X_SP1 + X_CASE1) / 2, nozzle)
    motor_parts = [case, liner, *grains, *rings, closure, ring0, nozzle, *bolt_obs]

    DX = X_EXIT - 17.1
    plume_o = lathe("PlumeOuter", [(17.1 + DX, 0), (17.1 + DX, 1.45), (24 + DX, 2.6),
                                   (36 + DX, 4.2), (52 + DX, 5.4), (52 + DX, 0)], seg=48)
    assign(plume_o, pm_outer)
    plume_i = lathe("PlumeInner", [(17.1 + DX, 0), (17.1 + DX, 1.3), (21 + DX, 1.2),
                                   (28 + DX, 0.6), (30 + DX, 0)], seg=48)
    assign(plume_i, pm_inner)
    for ob in (plume_o, plume_i):
        ob.visible_shadow = False
        # 소화 뒤에는 렌더에서 아예 뺀다 (투명 원판이 남아 보이지 않게)
        ob.hide_render = False
        ob.keyframe_insert("hide_render", frame=T["burnout"] + 16)
        ob.hide_render = True
        ob.keyframe_insert("hide_render", frame=T["burnout"] + 17)
    # 노즐 출구 불빛
    bpy.ops.object.light_add(type="POINT", location=(X_EXIT + 2.4, 0, 0))
    fire_light = bpy.context.active_object
    fire_light.name = "FireLight"
    fire_light.data.color = (1.0, 0.55, 0.2)
    fire_light.data.shadow_soft_size = 2.0

    # 단면 커터 (앞-위 1/4 를 잘라 낸다; 카메라는 −Y 쪽에서 본다)
    bpy.ops.mesh.primitive_cube_add(size=1)
    cutter = bpy.context.active_object
    cutter.name = "Cutter"
    cutter.hide_render = True
    cutter.display_type = "WIRE"
    for ob in motor_parts:
        md = ob.modifiers.new("Cut", "BOOLEAN")
        md.operation = "DIFFERENCE"
        md.object = cutter
        md.solver = "EXACT"

    # ── 주조 장면 ────────────────────────────────────────────────────────
    cx = CAST_X
    bpy.ops.mesh.primitive_plane_add(size=120, location=(cx, 0, 0))
    bench = bpy.context.active_object
    bench.name = "Bench"
    assign(bench, M["table"])
    burner = cyl("Burner", 6.5, 2.0, loc=(cx, 0, 1.0))
    assign(burner, M["burner"])
    bpy.ops.mesh.primitive_torus_add(major_radius=4.0, minor_radius=0.35,
                                     location=(cx, 0, 2.1))
    flame = bpy.context.active_object
    flame.name = "BurnerFlame"
    assign(flame, M["flame"])
    # 냄비 (X 축 회전체 → 세움)
    pot = lathe("Pot", [(0, 0), (0, 6.0), (8.0, 6.0), (8.0, 5.7), (0.3, 5.7), (0.3, 0)])
    assign(pot, M["pot"])
    pot.rotation_euler = (0, -math.pi / 2, 0)
    pot.location = (cx, 0, 2.2)
    handle = cyl("PotHandle", 0.45, 11, loc=(0, 0, 0), rot=(0, math.pi / 2, 0))
    assign(handle, M["pot"])
    handle.parent = pot
    handle.location = (6.5, 11.0, 0)       # 냄비 국부좌표: x=높이, y=반경 방향 (카메라 반대쪽)
    handle.rotation_euler = (math.pi / 2, 0, 0)
    # 냄비 안 내용물 (분말 → 녹은 슬러리)
    content = cyl("PotContent", 5.65, 1.0, loc=(cx, 0, 2.5))
    set_origin_bottom(content)
    content.parent = pot
    content.matrix_parent_inverse = pot.matrix_world.inverted()
    assign(content, M["melt"])
    content.scale = (1, 1, 0.001)
    # 저울 비커 2개 (질산칼륨, 솔비톨) — 열린 유리컵
    beakers = []
    for k, (bx, mt, label) in enumerate(((cx - 15, M["kno3"], "KNO3"),
                                         (cx - 15, M["sorb"], "Sorbitol"))):
        b = lathe(f"Beaker_{label}", [(0, 0), (0, 2.6), (6.0, 2.6), (6.0, 2.45), (0.2, 2.45),
                                      (0.2, 0)], seg=48)
        assign(b, M["glass"])
        b.rotation_euler = (0, -math.pi / 2, 0)
        b.location = (bx, -8 + 16 * k, 0)
        fill = cyl(f"Powder_{label}", 2.4, 4.4 if k == 0 else 2.4,
                   loc=(bx, -8 + 16 * k, 0.2))
        set_origin_bottom(fill)
        assign(fill, mt)
        fill.parent = b
        fill.matrix_parent_inverse = b.matrix_world.inverted()
        beakers.append((b, fill))
    # 붓는 줄기
    stream_pow = cyl("StreamPowder", 0.55, 1.0, loc=(cx, 0, 0))
    set_origin_bottom(stream_pow)
    assign(stream_pow, M["kno3"])
    stream_pow.scale = (1, 1, 0.001)
    # 젓개
    spoon = cyl("Spoon", 0.25, 16, loc=(cx, 0, 10))
    assign(spoon, M["steel"])
    paddle = cyl("SpoonPaddle", 1.0, 0.25, loc=(0, 0, -7.5), rot=(math.pi / 2, 0, 0))
    paddle.parent = spoon
    assign(paddle, M["steel"])
    bpy.ops.object.empty_add(location=(cx, 0, 4))
    stir = bpy.context.active_object
    stir.name = "StirPivot"
    spoon.parent = stir
    spoon.location = (2.6, 0, 5.5)
    spoon.rotation_euler = (0, math.radians(14), 0)

    # 몰드: 바닥판 + 분할 반원통 2개 + 맨드릴 (전부 세움)
    mx, my = cx + 16, 0
    base = cyl("MoldBase", 3.8, 0.5, loc=(mx, my, 0.25))
    assign(base, M["alu"])
    halves = []
    for k, (a0, a1) in enumerate(((0, math.pi), (math.pi, 2 * math.pi))):
        h = lathe(f"MoldHalf{k}", [(0, R_G), (7.8, R_G), (7.8, 2.6), (0, 2.6)], seg=36,
                  a0=a0, a1=a1, cap=True)
        assign(h, M["alu"])
        h.rotation_euler = (0, -math.pi / 2, 0)
        h.location = (mx, my, 0.5)
        halves.append(h)
    mandrel = cyl("Mandrel", R_C, 10.5, loc=(mx, my, 0.5 + 5.25))
    assign(mandrel, M["mandrel"])
    cast = lathe("CastGrain", [(0, R_C), (L_G, R_C), (L_G, R_G), (0, R_G)], seg=72)
    assign(cast, M["melt"])
    cast.rotation_euler = (0, -math.pi / 2, 0)
    cast.location = (mx, my, 0.5)
    cast.scale = (0.001, 1, 1)                 # 국부 X = 높이 방향
    stream_melt = cyl("StreamMelt", 0.5, 1.0, loc=(mx - 1.45, my, 15.0))
    set_origin_top(stream_melt)
    assign(stream_melt, M["melt"])
    stream_melt.scale = (1, 1, 0.001)

    # ── 조명 ─────────────────────────────────────────────────────────────
    def area(name, loc, rot, size, energy, color=(1, 1, 1)):
        bpy.ops.object.light_add(type="AREA", location=loc, rotation=rot)
        L = bpy.context.active_object
        L.name = name
        L.data.size = size
        L.data.energy = energy
        L.data.color = color
        return L
    for base_x in (0.0, CAST_X):
        area(f"Key{base_x}", (base_x - 20, -35, 30), (math.radians(55), 0, math.radians(-30)),
             30, 60000, (1.0, 0.96, 0.9))
        area(f"Fill{base_x}", (base_x + 30, -25, 10), (math.radians(70), 0, math.radians(50)),
             30, 18000, (0.85, 0.9, 1.0))
        area(f"Rim{base_x}", (base_x + 5, 35, 25), (math.radians(-60), 0, math.radians(180)),
             25, 30000, (0.9, 0.95, 1.0))

    # ── 카메라 ───────────────────────────────────────────────────────────
    bpy.ops.object.empty_add(location=(0, 0, 0))
    target = bpy.context.active_object
    target.name = "CamTarget"
    bpy.ops.object.camera_add(location=(10, -60, 18))
    cam = bpy.context.active_object
    cam.name = "Camera"
    cam.data.lens = 50
    cam.data.clip_start = 0.5
    cam.data.clip_end = 2000
    c = cam.constraints.new("TRACK_TO")
    c.target = target
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"
    sc.camera = cam

    def shot(f, cam_loc, tgt, lens=None, cut=False):
        """f 에 카메라 키. cut=True 면 직전 프레임까지 이전 값 유지(하드 컷)."""
        if cut:
            cam.keyframe_insert("location", frame=f - 1)
            target.keyframe_insert("location", frame=f - 1)
            cam.data.keyframe_insert("lens", frame=f - 1)
        cam.location = cam_loc
        target.location = tgt
        if lens:
            cam.data.lens = lens
        cam.keyframe_insert("location", frame=f)
        target.keyframe_insert("location", frame=f)
        cam.data.keyframe_insert("lens", frame=f)

    # ── 애니메이션 ───────────────────────────────────────────────────────
    # 1) 연소: 플룸·코어 발광 깜빡임
    for f in range(T["fire0"], T["burnout"] + 13, 3):
        nz_o.inputs["W"].default_value = f * 0.09
        nz_o.inputs["W"].keyframe_insert("default_value", frame=f)
        nz_i.inputs["W"].default_value = f * 0.13
        nz_i.inputs["W"].keyframe_insert("default_value", frame=f)
        flick = 1.0 + 0.12 * math.sin(f * 1.7) + 0.08 * math.sin(f * 4.1)
        fire_light.data.energy = 9000 * flick
        fire_light.data.keyframe_insert("energy", frame=f)
    for g_ in (gate_o, gate_i):
        node_key_gate(g_, T["fire0"], 1.0)
        node_key_gate(g_, T["burnout"], 1.0)
        node_key_gate(g_, T["burnout"] + 15, 0.0)
    fire_light.data.energy = 0
    fire_light.data.keyframe_insert("energy", frame=T["burnout"] + 15)
    node_key(M["burn"], "Emission Strength", T["fire0"], 6.0)
    node_key(M["burn"], "Emission Strength", T["burnout"], 6.0)
    node_key(M["burn"], "Emission Strength", T["burnout"] + 25, 0.0)

    # 2) 단면: 커터가 뒤(−X)에서 앞(+X)으로 쓸고 지나간다 (앞-위 1/4)
    cutter.scale = (0.01, 30, 30)
    cutter.location = (-30, -15, 15)
    cutter.keyframe_insert("location", frame=T["cut0"])
    cutter.keyframe_insert("scale", frame=T["cut0"])
    cutter.scale = (70, 30, 30)
    cutter.location = (5, -15, 15)
    cutter.keyframe_insert("location", frame=T["cut1"])
    cutter.keyframe_insert("scale", frame=T["cut1"])

    # 3) 분해
    E0, E1 = T["explode0"], T["explode1"]
    move(closure, E0, E1, loc=(-11, 0, 0))
    move(nozzle, E0, E1, loc=(12, 0, 0))
    move(case, E0, E1 - 20, loc=(0, 0, 12))
    move(case, E1 - 20, E1, loc=(0, 0, 40))
    move(liner, E0 + 20, E1, loc=(0, 0, -30))
    for g_, dx in zip(grains, (-4.0, 0.0, 4.0)):
        move(g_, E0 + 10, E1, loc=(g_.location.x + dx, 0, 0))

    # 4) 그레인 하나만: 양옆 그레인·부품 퇴장, 커터 걷어 냄(온전한 그레인), 가운데 그레인 회전
    I0, I1 = T["iso0"], T["iso1"]
    move(grains[0], I0, I0 + 30, loc=(-60, 0, 0))
    move(grains[2], I0, I0 + 30, loc=(60, 0, 0))
    move(closure, I0, I0 + 30, loc=(-80, 0, 0))
    move(nozzle, I0, I0 + 30, loc=(80, 0, 0))
    move(cutter, I0 + 5, I0 + 25, loc=(5, -15, 120))
    move(grains[1], I0 + 10, I1, rot=(0, 0, math.radians(-38)))
    move(rings[1], I0, I0 + 12, scale=(0.001, 0.001, 0.001))   # 그레인만 남긴다

    # 5) 주조: 질산칼륨 → 솔비톨 계량 투입
    def pour_beaker(b, fill, f0, f1, side):
        y0 = b.location.y
        move(b, f0, f0 + 20, loc=(cx - 6.5, 0.8 * side, 13.5))
        move(b, f0 + 20, f0 + 34, rot=(0, -math.pi / 2, side * math.radians(-112)))
        move(fill, f0 + 26, f1 - 12, scale=(1, 1, 0.02))
        move(b, f1 - 10, f1 - 4, rot=(0, -math.pi / 2, 0))
        move(b, f1 - 4, f1 + 10, loc=(cx - 15, y0, 0))
    pour_beaker(*beakers[0], T["kno3_0"], T["kno3_1"], -1)
    pour_beaker(*beakers[1], T["sorb0"], T["sorb1"], 1)
    # 줄기: 두 번 나타났다 사라짐
    for f0, f1, m_ in ((T["kno3_0"], T["kno3_1"], M["kno3"]), (T["sorb0"], T["sorb1"], M["sorb"])):
        stream_pow.location = (cx - 1.2, 0, 3.0)
        stream_pow.keyframe_insert("location", frame=f0 + 25)
        stream_pow.scale = (1, 1, 0.001)
        stream_pow.keyframe_insert("scale", frame=f0 + 25)
        stream_pow.scale = (1, 1, 9.5)
        stream_pow.keyframe_insert("scale", frame=f0 + 32)
        stream_pow.keyframe_insert("scale", frame=f1 - 13)
        stream_pow.scale = (1, 1, 0.001)
        stream_pow.keyframe_insert("scale", frame=f1 - 8)
    # 냄비 내용물 높이: 0 → 65 % → 100 % (부피 비 대략)
    content.scale = (1, 1, 0.001)
    content.keyframe_insert("scale", frame=T["kno3_0"] + 28)
    content.scale = (1, 1, 2.3)
    content.keyframe_insert("scale", frame=T["kno3_1"] - 12)
    content.keyframe_insert("scale", frame=T["sorb0"] + 28)
    content.scale = (1, 1, 3.6)
    content.keyframe_insert("scale", frame=T["sorb1"] - 12)

    # 6) 가열·용융·젓기: 분말(흰색) → 흰색 슬러리 (캐러멀화 없음), 부피 감소
    node_key(M["flame"], "Emission Strength", T["melt0"] - 10, 0.0)
    node_key(M["flame"], "Emission Strength", T["melt0"], 25.0)
    node_key(M["flame"], "Emission Strength", T["melt1"], 25.0)
    node_key(M["flame"], "Emission Strength", T["melt1"] + 10, 0.0)
    node_key(M["melt"], "Base Color", T["melt0"], (0.95, 0.95, 0.95, 1))
    node_key(M["melt"], "Base Color", T["melt0"] + 60, (0.96, 0.95, 0.92, 1))
    node_key(M["melt"], "Base Color", T["melt1"], (0.97, 0.96, 0.93, 1))  # 캐러멀화 없는 흰 슬러리
    node_key(M["melt"], "Roughness", T["melt0"], 0.8)
    node_key(M["melt"], "Roughness", T["melt1"], 0.25)
    move(content, T["melt0"] + 20, T["melt1"], scale=(1, 1, 3.0))
    stir.keyframe_insert("rotation_euler", frame=T["melt0"] + 5)
    stir.rotation_euler = (0, 0, 6 * math.pi)
    stir.keyframe_insert("rotation_euler", frame=T["melt1"] - 5)
    spoon.location.z = 30                          # 처음엔 화면 밖
    spoon.keyframe_insert("location", frame=T["melt0"])
    spoon.location.z = 5.5
    spoon.keyframe_insert("location", frame=T["melt0"] + 8)
    spoon.keyframe_insert("location", frame=T["melt1"] - 5)
    spoon.location.z = 30
    spoon.keyframe_insert("location", frame=T["melt1"] + 5)

    # 7) 몰드에 붓기: 냄비를 들어 몰드 위에서 기울임, 줄기, 몰드 안 높이 상승
    P0, P1 = T["pour0"], T["pour1"]
    move(pot, P0, P0 + 20, loc=(mx - 7.6, my, 23.0))    # 아래쪽 입구 ≈ (mx−1.45, 15)
    move(pot, P0 + 20, P0 + 35, rot=(0, -math.pi / 2 + math.radians(105), 0))
    stream_melt.keyframe_insert("scale", frame=P0 + 32)
    stream_melt.scale = (1, 1, 14.4)
    stream_melt.keyframe_insert("scale", frame=P0 + 38)
    stream_melt.keyframe_insert("scale", frame=P1 - 18)
    stream_melt.scale = (1, 1, 0.001)
    stream_melt.keyframe_insert("scale", frame=P1 - 12)
    cast.keyframe_insert("scale", frame=P0 + 36)
    cast.scale = (1.0, 1, 1)
    cast.keyframe_insert("scale", frame=P1 - 16)
    move(content, P0 + 36, P1 - 16, scale=(1, 1, 0.9))
    move(pot, P1 - 12, P1, rot=(0, -math.pi / 2, 0))
    move(pot, P1, P1 + 10, loc=(cx, 0, 2.2))

    # 8) 굳히기 + 탈형: 몰드 안 그레인은 주조 재질로 교체(색 변화로 표현)
    C0 = T["cure0"]
    cast_mat_swap(cast, M["melt"], M["grain"], C0 + 30)
    D0, D1 = T["demold0"], T["demold1"]
    move(mandrel, D0, D0 + 25, loc=(mx, my, 24))
    move(mandrel, D0 + 25, D0 + 35, loc=(mx + 30, my, 24))
    move(halves[0], D0 + 20, D0 + 45, loc=(mx - 8, my, 0.5))   # 반원통은 X 로 갈라진다
    move(halves[1], D0 + 20, D0 + 45, loc=(mx + 8, my, 0.5))
    move(cast, D0 + 45, D1, loc=(mx, my, 4.0), rot=(0, -math.pi / 2, math.radians(25)))

    # 9) 조립: 케이스(단면 상태)에 그레인 3 개를 뒤쪽부터 밀어 넣고 폐쇄부 결합
    A0, A1 = T["asm0"], T["asm1"]
    # 분해 상태에서 조립 시작 위치로 하드 컷
    def place(ob, f, loc, rot=None):
        ob.keyframe_insert("location", frame=f - 1)
        ob.location = loc
        ob.keyframe_insert("location", frame=f)
        if rot is not None:
            ob.keyframe_insert("rotation_euler", frame=f - 1)
            ob.rotation_euler = rot
            ob.keyframe_insert("rotation_euler", frame=f)
        set_interp_all(ob, f - 1, "CONSTANT")
    place(case, A0, (0, 0, 0))
    place(liner, A0, (0, 0, 0))
    place(nozzle, A0, (0, 0, 0))
    place(closure, A0, (-22, 0, 0))
    place(cutter, A0, (5, -15, 15))
    rings[1].keyframe_insert("scale", frame=A0 - 1)
    rings[1].scale = (1, 1, 1)
    rings[1].keyframe_insert("scale", frame=A0)
    set_interp_all(rings[1], A0 - 1, "CONSTANT")
    starts = (-40, -55, -70)
    order = (2, 1, 0)                     # 뒤쪽(노즐 쪽) 그레인부터
    for k, gi in enumerate(order):
        rot = (0, 0, 0) if gi != 1 else (0, 0, 0)
        place(grains[gi], A0, (starts[k], 0, 0), rot=rot)
    for k, gi in enumerate(order):
        f0 = A0 + 8 + 26 * k
        move(grains[gi], f0, f0 + 30, loc=(SEG_X[gi], 0, 0))
    move(closure, A1 - 30, A1 - 12, loc=(0, 0, 0))
    move(cutter, A1 - 8, A1 + 8, loc=(5, -15, 120))

    # 카메라 샷
    shot(1, (14, -50, 12), (8, 0, 0), lens=40)
    shot(T["cut0"] - 10, (8, -46, 14), (4, 0, 0), lens=42)
    shot(T["cut1"] + 10, (0, -44, 17), (2, 0, 0), lens=40)
    shot(T["burnout"], (-2, -44, 17), (1, 0, 0), lens=40)
    shot(T["explode1"], (2, -68, 20), (2, 0, 2), lens=45)
    shot(T["iso0"] + 25, (6, -38, 14), (0, 0, 0), lens=50)
    shot(T["iso1"], (14, -26, 10), (0, 0, 0), lens=50)
    # 주조 장면 (하드 컷)
    shot(T["cast0"], (cx - 5, -50, 32), (cx - 4, 0, 4), lens=40, cut=True)
    shot(T["sorb1"], (cx - 3, -46, 30), (cx - 2, 0, 4), lens=40)
    shot(T["melt0"] + 10, (cx + 2, -30, 30), (cx, 0, 5), lens=40)
    shot(T["melt1"], (cx + 4, -28, 26), (cx, 0, 5), lens=40)
    shot(T["pour0"] + 15, (mx + 14, -46, 16), (mx - 3, 0, 11), lens=36)
    shot(T["pour1"], (mx + 15, -42, 14), (mx - 2, 0, 10), lens=38)
    shot(T["demold0"], (mx + 3, -34, 18), (mx, 0, 5), lens=45)
    shot(T["demold1"], (mx + 6, -28, 14), (mx, 0, 4), lens=45)
    # 조립 (하드 컷)
    shot(T["asm0"], (-16, -50, 18), (-14, 0, 0), lens=40, cut=True)
    shot(T["asm1"] - 20, (-2, -44, 16), (0, 0, 0), lens=45)
    shot(T["asm1"], (4, -44, 14), (2, 0, 0), lens=48)
    shot(T["end"], (30, -56, 8), (25, 0, 0), lens=45)

    # 라벨 앵커 (합성용 2D 투영)
    anchors = {
        "case": (case, (-2, 0, R_CO)), "grain": (grains[1], (0, -R_G * 0.6, R_G * 0.7)),
        "core": (grains[1], (0, 0, 0)), "nozzle": (nozzle, (17.5, 0, -1.4)),
        "closure": (closure, (-13.0, 0, -2.0)),
        "spacer": (rings[0], (L_G / 2 + 0.2, 0, 1.5)), "port": (closure, (-13.8, 0, 0)), "liner": (liner, (-6, -0.3, -R_LIN)),
        "throat": (nozzle, (13.8, 0, 0)),
        "g_outer": (grains[1], (0, 0, R_G)), "g_inner": (grains[1], (L_G / 2, 0, R_C)),
        "g_end0": (grains[1], (-L_G / 2, 0, -R_G)), "g_end1": (grains[1], (L_G / 2, 0, -R_G)),
        "pot": (pot, (8, 0, 0)), "mold": (halves[0], (4, 0, 2.6)),
        "mandrel": (mandrel, (0, 0, 4)), "cast": (cast, (3.7, 0, R_G)),
    }
    return sc, cam, anchors


def node_key_gate(node, frame, value):
    node.inputs[1].default_value = value
    node.inputs[1].keyframe_insert("default_value", frame=frame)


def cast_mat_swap(ob, m_from, m_to, frame):
    """재질 슬롯을 프레임에 맞춰 바꾼다: 같은 메쉬에 두 슬롯 + 면 재질 번호를 드라이버 대신
    오브젝트 커스텀 속성 → 재질 노드 Mix 로. 간단히: 주조 재질 색을 직접 키프레임."""
    b = m_from.node_tree.nodes["Principled BSDF"]
    for sock, v0, v1 in (("Base Color", None, m_to.node_tree.nodes["Principled BSDF"]
                          .inputs["Base Color"].default_value[:]),
                         ("Roughness", None, 0.45)):
        b.inputs[sock].keyframe_insert("default_value", frame=frame - 30)
        b.inputs[sock].default_value = v1
        b.inputs[sock].keyframe_insert("default_value", frame=frame)


def set_interp_all(ob, frame, interp):
    ad = ob.animation_data
    if not ad or not ad.action:
        return
    for fc in fcurves_of(ad.action):
        for kp in fc.keyframe_points:
            if abs(kp.co[0] - frame) < 0.5:
                kp.interpolation = interp


def fix_cuts(cam, target, frames):
    for ob in (cam, target, cam.data):
        ad = ob.animation_data
        if ad and ad.action:
            for fc in fcurves_of(ad.action):
                for kp in fc.keyframe_points:
                    if any(abs(kp.co[0] - (f - 1)) < 0.5 for f in frames):
                        kp.interpolation = "CONSTANT"


def project_labels(sc, cam, anchors, path):
    out = {}
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        row = {}
        for k, (ob, local) in anchors.items():
            p = ob.matrix_world @ Vector(local)
            v = world_to_camera_view(sc, cam, p)
            row[k] = [round(v.x, 4), round(1 - v.y, 4), round(v.z, 2)]
        out[f] = row
    json.dump(out, open(path, "w"))


def render_settings(sc, res=(1280, 720), samples=24):
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 12
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.render.image_settings.file_format = "PNG"
    # 발광부 번짐 (컴포지터 Glare)
    sc.use_nodes = True
    nt = sc.compositing_node_group if hasattr(sc, "compositing_node_group") else sc.node_tree
    if nt is None:
        return
    try:
        rl = nt.nodes.get("Render Layers") or nt.nodes.new("CompositorNodeRLayers")
        comp = nt.nodes.get("Composite") or nt.nodes.new("CompositorNodeComposite")
        gl = nt.nodes.new("CompositorNodeGlare")
        gl.glare_type = "FOG_GLOW"
        gl.quality = "MEDIUM"
        gl.threshold = 1.2
        gl.size = 7
        nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
        nt.links.new(gl.outputs["Image"], comp.inputs["Image"])
    except Exception as e:      # 컴포지터 API 가 버전마다 달라 실패해도 렌더는 진행
        print("glare skipped:", e)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--samples", type=int, default=24)
    a = ap.parse_args(argv)
    sc, cam, anchors = build()
    fix_cuts(cam, bpy.data.objects["CamTarget"], [T["cast0"], T["asm0"]])
    w_, h_ = map(int, a.res.split("x"))
    render_settings(sc, (w_, h_), a.samples)
    if a.labels:
        project_labels(sc, cam, anchors, a.labels)
    bpy.ops.wm.save_as_mainfile(filepath=a.out)
    print("saved", a.out)
