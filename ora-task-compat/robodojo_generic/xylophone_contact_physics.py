"""M10: prebuild the two asset layers used by audited CPU xylophone layouts."""
from pathlib import Path
import hashlib
import os
import uuid

LAYOUTS = {
    (0, 11): 'ed657aa64d94605eb0981d10e7654925483e7e351ec1321da501bd9fabdc5fe4',
    (1, 10): '2753e9e1c3dfd86fa061430affd7a3ce04837eb2fe1ced456f0db2f4a6282778',
}
ASSETS = {
    'xylophone': 'c58597cf8b7f8d046fc3463ba0a3e4575f574bee1266fb2753e09eaec9993d32',
    'mallet': 'f1c48a594f6348cc7dca8f2191e2992b815075aa932e0ec743d03843e1e717e9',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_layer(kind, source, destination, scale, mass):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    import numpy as np
    from scipy.spatial.transform import Rotation

    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if (digest(source) != ASSETS[kind] or tuple(scale) != (1., 1., 1.) or
            float(mass) != {'mallet': .02, 'xylophone': 0.}[kind]):
        raise ValueError(f'Unexpected {kind} contact asset, scale or layout mass')
    temp = destination.with_name(f'.{destination.stem}-{uuid.uuid4().hex}.usdc')
    try:
        stage = Usd.Stage.CreateNew(str(temp))
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        root = stage.DefinePrim('/World', 'Xform')
        root.GetReferences().AddReference(str(source))
        stage.SetDefaultPrim(root)
        if kind == 'xylophone':
            # GeometryObject disables the source body's dynamics on normal entry.
            UsdPhysics.RigidBodyAPI(root).CreateRigidBodyEnabledAttr(False)
            shape = UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath('/World/collision'))
            if shape.GetApproximationAttr().Get() != 'convexDecomposition':
                raise ValueError('Unexpected original instrument approximation')
            shape.CreateApproximationAttr('none')
        else:
            # Keep the original compound and both original hulls, including the shaft.
            head = UsdGeom.Sphere.Define(stage, '/World/contact_head_r13mm')
            head.CreateRadiusAttr(.013)
            head.CreateVisibilityAttr('invisible')
            UsdPhysics.CollisionAPI.Apply(head.GetPrim())
            PhysxSchema.PhysxRigidBodyAPI.Apply(root).CreateEnableSpeculativeCCDAttr(True)
            # Root-frame native inertia tensor of the *original* running 20-g instance.
            # Diagonalize only to express the same tensor in USD principal-axis form.
            com = (0.00014711031690239906, .05164400860667229, .00003666810516733676)
            tensor = np.array([[.00012515518756, 1.51621023e-7, -5.2496e-9],
                               [1.51621023e-7, 9.89045589e-7, -1.04556385e-7],
                               [-5.2496e-9, -1.04556385e-7, .00012515432900]])
            moment, axes = np.linalg.eigh(tensor)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            q = Rotation.from_matrix(axes).as_quat()
            body = UsdPhysics.MassAPI.Apply(root)
            body.CreateMassAttr(.020)
            body.CreateCenterOfMassAttr(Gf.Vec3f(*com))
            body.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, moment)))
            body.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
        if not stage.GetRootLayer().Save():
            raise IOError(temp)
        del stage
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    return dict(asset=str(source), asset_sha256=ASSETS[kind], layer=str(destination),
                layer_sha256=digest(destination), scale=list(scale), mass_kg=float(mass))


def for_config(config):
    pair = (config.get('eval_seed', 0), config.get('layout_id'))
    if (config.get('task') != 'play_Xylophone' or config.get('robot', 'b601') != 'b601' or
            config.get('physics_device') != 'cpu' or config.get('layout_schedule') or pair not in LAYOUTS):
        return None
    layout = (Path(config['asset_root']) / 'Eval_Layout/RoboDojo/arx_x5' /
              str(pair[0]) / f'play_Xylophone_{pair[1]}.json')
    if digest(layout) != LAYOUTS[pair]:
        raise ValueError('Layout content differs from the physical comparison')
    out = Path(config['output_root']) / 'contact-assets'

    def wrap(base):
        class XylophoneScene(base):
            @property
            def expected_contact_records(self):
                return 2

            def _post_setup_scene(self, sim):
                manager = self.scene_manager
                spawn = manager.create_scene_object
                reload_scene = manager.reload_env_scene
                self.contact_corrections = {}
                generated = {}

                def reload_one(env_id, *args, **kwargs):
                    prefix = str(manager.env_roots[env_id]) + '/'
                    self.contact_corrections = {p: v for p, v in self.contact_corrections.items()
                                                if not p.startswith(prefix)}
                    return reload_scene(env_id, *args, **kwargs)

                def create(env_id, source, path, cfg, pos, ori, scale):
                    category = Path(str(path)).parent.name
                    kind = Path(str(path)).parent.parent.name
                    if self.harness_loaded_layout_id != pair[1]:
                        raise ValueError('Unexpected loaded layout at object creation')
                    if (kind, category) in {('rigid', 'mallet'), ('geometry', 'xylophone')}:
                        key = (category, str(source), tuple(scale), float(cfg['physics']['mass']))
                        if key not in generated:
                            out.mkdir(parents=True, exist_ok=True)
                            generated[key] = write_layer(category, source, out / f'{category}.usdc',
                                                         scale, cfg['physics']['mass'])
                        receipt = generated[key]
                        source = receipt['layer']
                        self.contact_corrections[str(path)] = receipt
                    return spawn(env_id, source, path, cfg, pos, ori, scale)

                manager.reload_env_scene = reload_one
                manager.create_scene_object = create
                return super()._post_setup_scene(sim)
        return XylophoneScene
    return wrap
