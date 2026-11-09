"""B601 vial optics: avoid approximate image-based refraction in small glassware.

Host rendering configuration only; does not alter geometry, dynamics or RGB.
The cold-start qualification remains necessary: toggling settings in a running
renderer can retain temporal state and is not a clean reversible experiment.
"""
SETTINGS = {
    '/rtx/translucency/enabled': True,
    '/rtx/translucency/worldEps': 0.0,
    '/rtx/translucency/maxRefractionBounces': 12,
}


def verify(settings):
    actual = {key: settings.get(key) for key in SETTINGS}
    if actual != SETTINGS:
        raise RuntimeError(f'Glass refraction settings did not apply: {actual}')
    return actual


def configure(settings):
    before = {key: settings.get(key) for key in SETTINGS}
    for key, value in SETTINGS.items():
        if isinstance(value, bool):
            settings.set_bool(key, value)
        elif isinstance(value, int):
            settings.set_int(key, value)
        else:
            settings.set_float(key, value)
    actual = verify(settings)
    return dict(before=before, requested=SETTINGS.copy(), readback=actual,
                material_opacity_unchanged=True, physics_unchanged=True,
                reference='https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt_legacy.html')
