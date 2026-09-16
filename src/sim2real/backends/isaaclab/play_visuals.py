"""Playback-only visual overrides; no changes to source assets or physics."""


def configure_play_visuals(stage, ground_height):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    # Make only visual instances editable in this transient playback stage.
    while True:
        instances = [p for p in stage.Traverse()
                     if p.IsInstance() and '/visuals' in str(p.GetPath())]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    recolored = 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Shader' or '/visuals/' not in str(prim.GetPath()):
            continue
        name = prim.GetName()
        # The source rubber is actually pale blue-grey (~0.67 RGB). These
        # explicit display colors improve contrast, not a claim of restoration.
        if '橡胶' in name:
            color, roughness = (0.10, 0.12, 0.16), 0.8
        elif name.startswith('Material'):
            color, roughness = (0.25, 0.28, 0.32), 0.65
        else:
            continue  # Preserve logos, black plastic, metal and foot materials.
        shader = UsdShade.Shader(prim)
        shader.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('reflection_roughness_constant', Sdf.ValueTypeNames.Float).Set(roughness)
        recolored += 1

    # A single render-only mesh of narrow strips, just above the physical ground.
    # No collision API or rigid-body API is applied.
    points, indices = [], []
    extent, spacing, half_width = 10., 0.5, 0.004
    z = float(ground_height) + 0.001
    for i in range(-20, 21):
        t = i * spacing
        for quad in (
            [(t-half_width,-extent,z),(t+half_width,-extent,z),(t+half_width,extent,z),(t-half_width,extent,z)],
            [(-extent,t-half_width,z),(extent,t-half_width,z),(extent,t+half_width,z),(-extent,t+half_width,z)],
        ):
            indices.extend(range(len(points), len(points)+4))
            points.extend(quad)
    mesh = UsdGeom.Mesh.Define(stage, '/World/PlaybackGrid')
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * (len(points)//4))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(stage, '/World/PlaybackGridMaterial')
    shader = UsdShade.Shader.Define(stage, '/World/PlaybackGridMaterial/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08,0.09,0.10))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return recolored
