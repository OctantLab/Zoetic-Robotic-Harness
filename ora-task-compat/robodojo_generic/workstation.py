"""Table plane used by the executor (dip rule) and by the planner world, with its source stated (v0.4.9).

Until v0.4.8 both read the running scene in every mode: `line_motion.install` took the table top from `scene_truth`
(since v0.4.5) and the planner slab took the table thickness from the composed scene config. A run without
`privileged_scene_info` must not depend on hidden scene state, so it now uses the declared cell constant below. Truth runs
keep reading the scene. The value is recorded in `config.json` (`table_plane`) and in `motion-options.json`.

The declared constant is a description of the evaluation cell, not a measurement and not ground truth of a particular
episode. A real cell needs its own measured value (`table_plane_override` in the run config, with its own source text).
"""

#: Table centre height the upstream planner is built with (RoboDojo env/robot_manager/robot_manager.py: `0.74 - root_z`).
UPSTREAM_PLANNER_TABLE_Z_M = .74

DECLARED = {
    'kind': 'declared_cell_constant',
    'table_top_z_m': .765,
    'table_thickness_m': .05,
    'frame': 'episode-local, metres',
    'source': 'RoboDojo evaluation cell description: table slab centre 0.74 m (the constant the upstream planner is built with) '
              'and thickness 0.05 m. Identical in every readable layout under Eval_Layout/RoboDojo/arx_x5/0 (2,525 files; the 110 '
              'without a Table entry use the scene default with the same numbers), checked 2026-11-11 by test_v049.py. '
              'Not read from the running scene, not a measurement.',
}


def declared(config=None):
    """Table plane for runs without scene truth. `table_plane_override` replaces the numbers and must name its own source."""
    plane = dict(DECLARED)
    override = (config or {}).get('table_plane_override')
    if override:
        if not override.get('source') or override.get('table_top_z_m') is None:
            raise ValueError('table_plane_override needs table_top_z_m and source')
        plane.update(kind='run_config_override', table_top_z_m=float(override['table_top_z_m']), source=str(override['source']))
        if override.get('table_thickness_m') is not None: plane['table_thickness_m'] = float(override['table_thickness_m'])
    return plane


def for_config(config):
    """What a run with this config uses, known before the simulator starts (written into config.json)."""
    if config.get('privileged_scene_info'):
        return {'kind': 'scene_truth', 'table_top_z_m': None, 'frame': 'episode-local, metres',
                'source': 'running scene (layout table record and Table scale); truth run, value in motion-options.json'}
    return declared(config)


def planner_top_offset_m(config):
    """Height to add to the upstream planner table argument so the slab top sits on the table top. None = take the
    thickness from the composed scene (truth runs, unchanged behaviour)."""
    if config.get('privileged_scene_info'): return None
    return float(declared(config)['table_top_z_m']) - UPSTREAM_PLANNER_TABLE_Z_M


def resolve(session):
    """Table plane for the executor of a live session. Reads the scene only in a truth run."""
    config = session.config
    if not config.get('privileged_scene_info'): return declared(config)
    import truth_tools
    table = truth_tools.scene_truth(session, {}).get('table')
    height = table.get('height') if isinstance(table, dict) else None
    return {'kind': 'scene_truth', 'table_top_z_m': None if height is None else float(height), 'frame': 'episode-local, metres',
            'source': 'running scene layout table record (truth run)'}
