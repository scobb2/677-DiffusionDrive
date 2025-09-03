import os
import math
import copy
import argparse
from os import path as osp
from collections import OrderedDict
from typing import List, Tuple, Union

import numpy as np
from pyquaternion import Quaternion
from shapely.geometry import MultiPoint, box


import multiprocessing as mp
from functools import partial
# import mmcv

import glob
# import gc

# from nuscenes.nuscenes import NuScenes

# from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from nuscenes.prediction import PredictHelper, convert_local_coords_to_global

from projects.mmdet3d_plugin.datasets.map_utils.nuscmap_extractor import NuscMapExtractor



##
## Added for batch processing
##
import ijson
from decimal import Decimal
# monkey-patch NuScenes.__init__ before you import anything that calls it
import nuscenes.nuscenes as _nusc_mod
import json, os


import multiprocessing as mp
from functools import partial
import time


# attempt to parallelize the batch processing of scenes
def _process_batch(batch, root_path, version, canbus_path, max_sweeps, train_set, val_set):
    import os
    pid = os.getpid()
    start_time = time.time()
    print(f"[worker {pid}] START batch → {len(batch)} scenes")
    """
    Process one batch of scene tokens in parallel, returning two lists:
      • train_buf: infos for scenes in train_set
      • val_buf:   infos for scenes in val_set
    """
    from nuscenes.nuscenes import NuScenes
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus

    train_buf, val_buf = [], []

    # i) Instantiate NuScenes(minimal) and CanBus for this batch
    nusc = NuScenes(
        version=version,
        dataroot=root_path,
        verbose=False,
        load_minimal=True,
        required_tables=['scene','sample','log','calibrated_sensor','sensor','category']
    )
    nusc_can_bus = NuScenesCanBus(dataroot=canbus_path)

    # ii) Gather all sample tokens in this batch of scenes
    all_samples = []
    for scene_tok in batch:
        all_samples += list(nusc.field2token('sample', 'scene_token', scene_tok))

    # iii) Stream‐load only the JSON entries we need
    load_sample_data_batch(nusc, root_path, version, set(all_samples))
    ego_pose_tokens = {sd['ego_pose_token'] for sd in nusc._loaded_tables['sample_data']}
    load_ego_pose_batch(nusc, root_path, version, ego_pose_tokens)
    load_sample_annotation_batch(nusc, root_path, version, set(all_samples))

    # iv) Process each sample_token in each scene
    for scene_tok in batch:
        sample_tokens = nusc.field2token('sample', 'scene_token', scene_tok)
        for st in sample_tokens:
            sample = nusc.get('sample', st)
            # inject the annotation tokens so process_single_sample can find them
            sample['anns'] = [
                rec['token']
                for rec in nusc._loaded_tables['sample_annotation']
                if rec['sample_token'] == st
            ]
            info = process_single_sample(nusc, nusc_can_bus, sample, max_sweeps)
            if scene_tok in train_set:
                train_buf.append(info)
            else:
                val_buf.append(info)

    # v) Clean up NuScenes tables before returning
    nusc.clear_table('sample')
    elapsed = time.time() - start_time
    print(f"[worker {pid}] DONE  batch → train_buf={len(train_buf)}, "
          f"val_buf={len(val_buf)} (took {elapsed:.1f}s)")
    return train_buf, val_buf




_original_init = _nusc_mod.NuScenes.__init__

def _minimal_init(self, version, dataroot, verbose=False,
                  map_resolution=0.1, load_minimal=False,
                  required_tables=None):
    """
    Minimal init: only load the JSON tables listed in required_tables.
    """
    self.version = version
    self.dataroot = dataroot
    self.verbose = verbose
    self.table_names = []

    if required_tables is None:
        required_tables = ['scene']

    self._loaded_tables = {}
    self._token2ind = {}

    for table in required_tables:
        fpath = osp.join(dataroot, version, f'{table}.json')
        if os.path.exists(fpath):
            if verbose:
                print(f"  [minimal] Loading {table}.json")
            with open(fpath, 'r') as f:
                data = json.load(f)
            self._loaded_tables[table] = data
            self._token2ind[table] = {rec['token']: i for i, rec in enumerate(data)}
            setattr(self, table, data)
            self.table_names.append(table)
        else:
            if verbose:
                print(f"  [minimal] WARNING: {table}.json not found at {fpath}")

# apply the patch
_nusc_mod.NuScenes.__init__ = _minimal_init


# now import the classes we need normally
from nuscenes.nuscenes import NuScenes
from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.utils import splits
import gc, mmcv

##
## Added for batch processing ^
##

NameMapping = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}

def quart_to_rpy(qua):
    x, y, z, w = qua
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(2 * (w * y - x * z))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y))
    return roll, pitch, yaw

def locate_message(utimes, utime):
    i = np.searchsorted(utimes, utime)
    if i == len(utimes) or (i > 0 and utime - utimes[i-1] < utimes[i] - utime):
        i -= 1
    return i

def geom2anno(map_geoms):
    MAP_CLASSES = (
        'ped_crossing',
        'divider',
        'boundary',
    )
    vectors = {}
    for cls, geom_list in map_geoms.items():
        if cls in MAP_CLASSES:
            label = MAP_CLASSES.index(cls)
            vectors[label] = []
            for geom in geom_list:
                line = np.array(geom.coords)
                vectors[label].append(line)
    return vectors


# ##
# ## Commented out OG code to implement batch processing
# ##
# def create_nuscenes_infos(root_path,
#                           out_path,
#                           can_bus_root_path,
#                           info_prefix,
#                           version='v1.0-trainval',
#                           max_sweeps=10,
#                           roi_size=(30, 60),
#                           batch_scenes=1):
#     ###################################################
#     # Add debug prints
#     print("="*50)
#     print(f"Debug Information:")
#     print(f"Version being used: {version}")
#     print(f"Root path: {root_path}")
#     print(f"Output path: {out_path}")
#     print(f"Can bus path: {can_bus_root_path}")
#     print(f"Expected dataset path: {os.path.join(root_path, version)}")
#     print(f"Does dataset path exist? {os.path.exists(os.path.join(root_path, version))}")
#     print("="*50)
#     ####################################################
#     """Create info file of nuscene dataset.

#     Given the raw data, generate its related info file in pkl format.

#     Args:
#         root_path (str): Path of the data root.
#         info_prefix (str): Prefix of the info file to be generated.
#         version (str): Version of the data.
#             Default: 'v1.0-trainval'
#         max_sweeps (int): Max number of sweeps.
#             Default: 10
#     """
#     print(version, root_path)
#     nusc = NuScenes(version=version, dataroot=root_path, verbose=True)
    
#     nusc_map_extractor = NuscMapExtractor(root_path, roi_size)
#     # # Skip map extraction for v1.0-mini
#     # if version != 'v1.0-mini':
#     #     nusc_map_extractor = NuscMapExtractor(root_path, roi_size)
#     # else:
#     #     nusc_map_extractor = None

#     nusc_can_bus = NuScenesCanBus(dataroot=can_bus_root_path)
#     from nuscenes.utils import splits
#     available_vers = ['v1.0-trainval', 'v1.0-test', 'v1.0-mini']
#     assert version in available_vers
#     if version == 'v1.0-trainval':
#         train_scenes = splits.train
#         val_scenes = splits.val
#     elif version == 'v1.0-test':
#         train_scenes = splits.test
#         val_scenes = []
#     elif version == 'v1.0-mini':
#         train_scenes = splits.mini_train
#         val_scenes = splits.mini_val
#         out_path = osp.join(out_path, 'mini')
#     else:
#         raise ValueError('unknown')
#     os.makedirs(out_path, exist_ok=True)

# ##
# ## Commented out OG code to implement batch processing
# ##
#     # # filter existing scenes.
#     # available_scenes = get_available_scenes(nusc)
#     # available_scene_names = [s['name'] for s in available_scenes]
#     # train_scenes = list(
#     #     filter(lambda x: x in available_scene_names, train_scenes))
#     # val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
#     # train_scenes = set([
#     #     available_scenes[available_scene_names.index(s)]['token']
#     #     for s in train_scenes
#     # ])
#     # val_scenes = set([
#     #     available_scenes[available_scene_names.index(s)]['token']
#     #     for s in val_scenes
#     # ])

#     # test = 'test' in version
#     # if test:
#     #     print('test scene: {}'.format(len(train_scenes)))
#     # else:
#     #     print('train scene: {}, val scene: {}'.format(
#     #         len(train_scenes), len(val_scenes)))

#     # train_nusc_infos, val_nusc_infos = _fill_trainval_infos(
#     #     nusc, nusc_map_extractor, nusc_can_bus, train_scenes, val_scenes, test, max_sweeps=max_sweeps)

#     # metadata = dict(version=version)
#     # if test:
#     #     print('test sample: {}'.format(len(train_nusc_infos)))
#     #     data = dict(infos=train_nusc_infos, metadata=metadata)
#     #     info_path = osp.join(out_path,
#     #                          '{}_infos_test.pkl'.format(info_prefix))
#     #     mmcv.dump(data, info_path)
#     # else:
#     #     print('train sample: {}, val sample: {}'.format(
#     #         len(train_nusc_infos), len(val_nusc_infos)))
#     #     data = dict(infos=train_nusc_infos, metadata=metadata)
#     #     info_path = osp.join(out_path,
#     #                          '{}_infos_train.pkl'.format(info_prefix))
#     #     mmcv.dump(data, info_path)
#     #     data['infos'] = val_nusc_infos
#     #     info_val_path = osp.join(out_path,
#     #                              '{}_infos_val.pkl'.format(info_prefix))
#     #     mmcv.dump(data, info_val_path)
#         # intersect with available scenes in your root_path


def get_ego_future(nusc, sample, pose_rec, cs_rec, ego_fut_ts: int):
    """
    Stream‐aware ego‐future generator.
    Returns (traj, mask, cmd) in the lidar frame.
    """
    import numpy as np
    from pyquaternion import Quaternion

    # 1) collect global positions for ego_fut_ts+1 steps
    traj = np.zeros((ego_fut_ts+1, 3), dtype=np.float32)
    mask = np.zeros((ego_fut_ts+1,),    dtype=np.float32)
    sample_cur = sample

    for i in range(ego_fut_ts+1):
        # reuse your helper for global sensor pose
        pose_mat = get_global_sensor_pose(sample_cur, nusc)
        traj[i] = pose_mat[:3, 3]
        mask[i] = 1
        if sample_cur['next'] == '':
            # pad the rest with the last pose
            traj[i+1:] = traj[i]
            break
        sample_cur = nusc.get('sample', sample_cur['next'])

    # 2) global → ego
    traj -= np.array(pose_rec['translation'], dtype=np.float32)
    R_e2g = Quaternion(pose_rec['rotation']).inverse.rotation_matrix
    traj = traj @ R_e2g.T

    # 3) ego → lidar
    traj -= np.array(cs_rec['translation'], dtype=np.float32)
    R_l2e = Quaternion(cs_rec['rotation']).inverse.rotation_matrix
    traj = traj @ R_l2e.T

    # 4) drive command from final displacement
    dx = traj[-1, 0]
    if dx >= 2.0:
        cmd = np.array([1, 0, 0], dtype=np.float32)  # turn right
    elif dx <= -2.0:
        cmd = np.array([0, 1, 0], dtype=np.float32)  # turn left
    else:
        cmd = np.array([0, 0, 1], dtype=np.float32)  # straight

    return traj, mask, cmd


def load_sample_annotation_batch(nusc, root_path, version, sample_tokens: set):
    """
    Stream‐parse sample_annotation.json and keep only records
    whose sample_token is in sample_tokens.
    """
    fn = osp.join(root_path, version, 'sample_annotation.json')
    recs = []
    with open(fn, 'rb') as f:
        for rec in ijson.items(f, 'item'):
            if rec['sample_token'] in sample_tokens:
                recs.append(rec)

    # A) collect unique instance_tokens
    inst_tokens = {r['instance_token'] for r in recs}

    # B) stream only those instance.json entries
    inst_recs = []
    inst_map = {}  # instance_token -> category_token
    fn_inst = osp.join(root_path, version, 'instance.json')
    with open(fn_inst, 'rb') as f:
        for irec in ijson.items(f, 'item'):
            tok = irec['token']
            if tok in inst_tokens:
                inst_recs.append(irec)
                inst_map[tok] = irec['category_token']

    # ← REGISTER 'instance' TABLE so getind()/get() work
    nusc._loaded_tables['instance'] = inst_recs
    nusc._token2ind['instance'] = {r['token']: i for i,r in enumerate(inst_recs)}
    setattr(nusc, 'instance', inst_recs)
    if 'instance' not in nusc.table_names:
        nusc.table_names.append('instance')

    # E) enrich each annotation rec
    for r in recs:
        # cast annotation coords & sizes & rotations to float
        r['translation'] = [float(x) for x in r['translation']]
        r['size']        = [float(x) for x in r['size']]
        r['rotation']    = [float(x) for x in r['rotation']]
        ctok = inst_map[r['instance_token']]
        r['category_token'] = ctok
        # look up the name from the full category.json that we loaded above
        cat_rec = nusc.get('category', ctok)
        r['category_name'] = cat_rec['name']

    # 1) internal tables
    nusc._loaded_tables['sample_annotation'] = recs
    nusc._token2ind['sample_annotation'] = {r['token']: i for i,r in enumerate(recs)}
    # 2) set attribute so nusc.get works
    setattr(nusc, 'sample_annotation', recs)
    if 'sample_annotation' not in nusc.table_names:
        nusc.table_names.append('sample_annotation')



def load_ego_pose_batch(nusc, root_path, version, ego_pose_tokens: set):
    """
    Stream‐parse ego_pose.json and keep only records whose
    token is in ego_pose_tokens.
    """
    fn = osp.join(root_path, version, 'ego_pose.json')
    recs = []
    with open(fn, 'rb') as f:
        for rec in ijson.items(f, 'item'):
            if rec['token'] in ego_pose_tokens:
                recs.append(rec)

    # --- CAST DECIMALS TO FLOATS ---
    for r in recs:
        if isinstance(r.get('timestamp'), Decimal):
            r['timestamp']   = float(r['timestamp'])
        # ego_pose.json has 'translation' and 'rotation' lists of Decimals
        r['translation'] = [float(x) for x in r['translation']]
        r['rotation']    = [float(x) for x in r['rotation']]

    # 1) store in the internal dicts
    nusc._loaded_tables['ego_pose'] = recs
    nusc._token2ind['ego_pose'] = {r['token']: i for i,r in enumerate(recs)}
    # 2) *also* set the attribute so nusc.get('ego_pose',…) works
    setattr(nusc, 'ego_pose', recs)
    if 'ego_pose' not in nusc.table_names:
        nusc.table_names.append('ego_pose')



def load_sample_data_batch(nusc, root_path, version, sample_tokens, channels=None):
    """
    Stream‐parse sample_data.json and keep only records whose sample_token is in sample_tokens
    and (optionally) whose channel is in channels.
    """
    fn = osp.join(root_path, version, 'sample_data.json')
    records = []
    with open(fn, 'rb') as f:
        for rec in ijson.items(f, 'item'):
            if rec['sample_token'] not in sample_tokens:
                continue
            # infer channel if missing
            ch = rec.get('channel')
            if ch is None and 'filename' in rec:
                ch = rec['filename'].split('/')[1]
                rec['channel'] = ch
            if channels is None or ch in channels:
                records.append(rec)

    # cast any Decimal → float if needed (e.g. for timestamp)
    for r in records:
        if isinstance(r.get('timestamp'), Decimal):
            r['timestamp'] = float(r['timestamp'])

    # install into NuScenes
    nusc._loaded_tables['sample_data'] = records
    nusc._token2ind['sample_data']  = {r['token']: i for i,r in enumerate(records)}
    setattr(nusc, 'sample_data', records)
    if 'sample_data' not in nusc.table_names:
        nusc.table_names.append('sample_data')


def get_lidar_sample_data(root_path: str, version: str, sample_token: str):
    """
    Stream‐parse sample_data.json and return the first record whose
    sample_token matches and whose filename contains 'LIDAR_TOP'.
    """
    fn = osp.join(root_path, version, 'sample_data.json')
    with open(fn, 'rb') as f:
        for rec in ijson.items(f, 'item'):
            if rec['sample_token'] != sample_token:
                continue
            # rec['filename'] is e.g. "samples/LIDAR_TOP/…"
            if rec.get('is_key_frame', False) and \
               rec.get('filename', '').startswith('samples/LIDAR_TOP'):
                return rec
    raise KeyError(f"No LIDAR_TOP entry for sample {sample_token}")


def get_sample_data_entry(root_path: str, version: str, token: str) -> dict:
    """Stream a single sample_data.json record by token."""
    fn = osp.join(root_path, version, 'sample_data.json')
    with open(fn, 'rb') as f:
        for rec in ijson.items(f, 'item'):
            if rec['token'] == token:
                # infer channel
                if 'channel' not in rec and 'filename' in rec:
                    rec['channel'] = rec['filename'].split('/')[1]
                # cast timestamp
                if isinstance(rec.get('timestamp'), Decimal):
                    rec['timestamp'] = float(rec['timestamp'])
                return rec
    raise KeyError(f"No sample_data for token {token}")


def process_single_sample(nusc,
                          nusc_can_bus,
                          sample,
                          max_sweeps,
                          fut_ts=12,
                          ego_fut_ts=6):
    """
    Process one nuScenes sample into a dict of:
      • lidar_path, sweeps, cams
      • gt_boxes, gt_names, gt_velocity, valid_flag, instance_inds
      • future agent & ego trajectories + commands
      • ego_status from CAN bus

    Args:
      nusc (NuScenes): loaded nuScenes instance (with sample_data table)
      nusc_can_bus (NuScenesCanBus): CAN‐bus API instance
      sample (dict): one entry from nusc.sample
      max_sweeps (int): how many past sweeps to collect
      fut_ts (int): number of future steps for agent
      ego_fut_ts (int): number of future steps for ego
    """

    # print(f"\n>>> [DEBUG] process sample {sample['token']}")
    # print("    sample keys:", list(sample.keys()))
    #print("    sample['data'] keys:", list(sample.get('data',{}).keys()))
    # print("    in-memory sample_data count:", len(nusc._loaded_tables.get('sample_data',[])))

    # DEBUG
    # print(f"\n>>> [DEBUG] process_single_sample: sample.token = {sample['token']}")

    # 1) MAP EXTRACTION
    #   → looks up sample['scene_token'] in in‑memory scene.json (loaded via minimal_init)
    scene_rec = nusc.get('scene', sample['scene_token'])
    # print(f"  [DEBUG] scene_rec (from scene.json): {scene_rec}")
    #   → looks up scene_rec['log_token'] in in‑memory log.json
    log_rec = nusc.get('log', scene_rec['log_token'])
    # print(f"  [DEBUG] log_rec   (from log.json):   {log_rec}")
    map_location = log_rec['location']
    # print(f"  [DEBUG] map_location = {map_location}")

    # 2) FIND LIDAR_TOP sample_data via streaming helper (does not use nusc.get here)

    sd_rec = get_lidar_sample_data(nusc.dataroot, nusc.version, sample['token'])
    lidar_token = sd_rec['token']
    # print(f"  [DEBUG] streamed sd_rec (LIDAR_TOP): {sd_rec}")

    # # inject ALL this sample's records so get_sample_data still works:
    # # (LIDAR + 6 cameras)
    # channels = {'LIDAR_TOP',
    #             'CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT',
    #             'CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'}
    # # load only this sample's LIDAR+CAM records into nusc._loaded_tables
    # load_sample_data_batch(nusc,
    #                        nusc.dataroot,
    #                        nusc.version,
    #                        {sample['token']},
    #                        channels=channels)
    # sds = nusc.sample_data
    # nusc._loaded_tables['sample_data'] = sds
    # nusc._token2ind['sample_data'] = {r['token']: i for i,r in enumerate(sds)}
    # setattr(nusc, 'sample_data', sds)

    # # build the channel→token map
    # sd_map = { r.get('channel') or r['filename'].split('/')[1]: r['token']
    #         for r in sds }
    # load **all** sample_data entries for this sample (key‐frame + sweeps + cams)
    load_sample_data_batch(nusc,
                           nusc.dataroot,
                           nusc.version,
                           {sample['token']})
    sds = nusc.sample_data
    

    # now build channel→token map for the 7 "true" sensors
    cam_chs = {'LIDAR_TOP',
               'CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT',
               'CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'}
    sd_map = {
        rec['channel']: rec['token']
        for rec in sds
        if rec.get('channel') in cam_chs
    }
    # print(f"  [DEBUG] sd_map keys: {list(sd_map.keys())}")

    # 3) CALIBRATED SENSOR & EGO POSE
    #   → looks up calibration params in calibrated_sensor.json
    cs_rec = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])
    # print(f"  [DEBUG] cs_rec    (from calibrated_sensor.json): {cs_rec}")
    #   → looks up ego pose in ego_pose.json
    pose_rec = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    # print(f"  [DEBUG] pose_rec  (from ego_pose.json):        {pose_rec}")

    # 4) LOAD BOXES & LIDAR PATH
    #   → uses sample_data.json + file I/O to read .pcd and metadata
    lidar_path, boxes, _ = nusc.get_sample_data(sd_rec['token'])
    # print(f"  [DEBUG] lidar_path = {lidar_path}, #boxes = {len(boxes)}")

    # basic info dict
    info = {
        'lidar_path': lidar_path,
        'token': sample['token'],
        'scene_token': sample['scene_token'],
        'timestamp': sample['timestamp'],
        'lidar2ego_translation': cs_rec['translation'],
        'lidar2ego_rotation':    cs_rec['rotation'],
        'ego2global_translation': pose_rec['translation'],
        'ego2global_rotation':    pose_rec['rotation'],
        'map_location': map_location,
        'sweeps': [],
        'cams': {}
    }

    # precompute matrices
    l2e_t = np.array(info['lidar2ego_translation'])
    l2e_r_mat = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    e2g_t = np.array(info['ego2global_translation'])
    e2g_r_mat = Quaternion(info['ego2global_rotation']).rotation_matrix

    # 5) extract map annotations
    lidar2ego = np.eye(4); lidar2ego[:3,:3]=l2e_r_mat; lidar2ego[:3,3]=l2e_t
    ego2global= np.eye(4); ego2global[:3,:3]=e2g_r_mat; ego2global[:3,3]=e2g_t
    lidar2global= ego2global @ lidar2ego
    translation  = list(lidar2global[:3,3])
    rotation     = list(Quaternion(matrix=lidar2global).q)
    try:
        geoms = nusc_map_extractor.get_map_geom(map_location, translation, rotation)
        info['map_annos'] = geom2anno(geoms)
    except Exception:
        info['map_annos'] = {}

    # 6) CAMERA VIEWS
    #    we already built sd_map = { rec['channel']: rec['token'] … } from the same injected table
    for cam in ['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT',
                'CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']:
        if cam not in sd_map:
            # print(f"  [DEBUG] missing camera channel {cam}")
            continue

        #   → now get the camera sample_data entry
        cam_token = sd_map[cam]
        cam_sd = nusc.get('sample_data', cam_token)
        # print(f"  [DEBUG] cam_sd for {cam}: {cam_sd}")

        cam_path, _, cam_intrinsic = nusc.get_sample_data(cam_token)
        # print(f"  [DEBUG] cam_path for {cam}: {cam_path}")
        cam_info = obtain_sensor2top(nusc, cam_token,
                                     l2e_t, l2e_r_mat,
                                     e2g_t, e2g_r_mat, cam)
        cam_info['cam_intrinsic'] = cam_intrinsic
        info['cams'][cam] = cam_info

    # 7) sweeps
    sd = nusc.get('sample_data', lidar_token)
    sweeps = []
    while len(sweeps) < max_sweeps:
        prev_tok = sd.get('prev', '')
        # stop if there is no prev or it's not in our streamed table
        if not prev_tok or prev_tok not in nusc._token2ind.get('sample_data', {}):
            break

        # safe to build this sweep
        sw = obtain_sensor2top(nusc,
                            prev_tok,
                            l2e_t, l2e_r_mat,
                            e2g_t, e2g_r_mat,
                            'lidar')
        sweeps.append(sw)

        # advance to the next prev
        sd = nusc.get('sample_data', prev_tok)
    info['sweeps'] = sweeps

    # 8) annotations (skip in test mode)
    if 'anns' in sample and len(sample['anns'])>0:
        anns = [nusc.get('sample_annotation', t) for t in sample['anns']]
        locs = np.vstack([b.center   for b in boxes])
        dims = np.vstack([b.wlh      for b in boxes])
        rots = np.array([b.orientation.yaw_pitch_roll[0] for b in boxes])[:,None]

        # velocities in lidar frame
        vels = np.array([nusc.box_velocity(t)[:2] for t in sample['anns']])
        for i in range(len(vels)):
            v3 = np.r_[vels[i],0.0]
            v3 = v3 @ np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
            vels[i] = v3[:2]

        names = [NameMapping.get(b.name, b.name) for b in boxes]
        valid = np.array([(a['num_lidar_pts']+a['num_radar_pts'])>0 for a in anns])
        insts = [nusc.getind('instance', a['instance_token']) for a in anns]

        # future agent trajectories
        gt_trajs = np.zeros((len(anns), fut_ts, 2), dtype=np.float32)
        gt_masks = np.zeros((len(anns), fut_ts),    dtype=np.float32)
        ph = PredictHelper(nusc)
        for i,a in enumerate(anns):
            fut = ph.get_future_for_agent(a['instance_token'],
                                          sample['token'],
                                          seconds=fut_ts/2,
                                          in_agent_frame=True)
            if len(fut)>0:
                b = boxes[i]
                futg = convert_local_coords_to_global(fut, b.center, Quaternion(matrix=b.rotation_matrix))
                steps = futg.shape[0]
                gt_trajs[i,0] = futg[0,:2]-b.center[:2]
                gt_trajs[i,1:steps] = futg[1:steps,:2]-futg[:steps-1,:2]
                gt_masks[i,:steps] = 1

        info.update({
            'gt_boxes':     np.hstack([locs, dims[:,[1,0,2]], rots]),
            'gt_names':     np.array(names),
            'gt_velocity':  vels,
            'valid_flag':   valid,
            'instance_inds':insts,
            'gt_agent_fut_trajs': gt_trajs,
            'gt_agent_fut_masks': gt_masks
        })

        # 9) ego future & status
        ego_traj, ego_mask, ego_cmd = get_ego_future(nusc, sample, pose_rec, cs_rec, ego_fut_ts)
        ego_stat = get_ego_status(nusc, nusc_can_bus, sample)
        info.update({
            'gt_ego_fut_trajs': ego_traj[:, :2].astype(np.float32),
            'gt_ego_fut_masks': ego_mask[1:].astype(np.float32),
            'gt_ego_fut_cmd':   ego_cmd.astype(np.float32),
            'ego_status':       ego_stat
        })

    return info


# def create_nuscenes_infos(
#     root_path, out_dir, can_bus_root_path, info_prefix,
#     version='v1.0-trainval', max_sweeps=10, batch_scenes=1):

#     os.makedirs(out_dir, exist_ok=True)
#     print(f'Creating {info_prefix} dataset infos...')
#     print(f"\n▶ Creating nuScenes infos ({version}) → {out_dir}")
#     print(f"Loading scene metadata...")


#     # a) load just scene tokens
#     nusc_meta = NuScenes(version=version, dataroot=root_path,
#                          verbose=False, load_minimal=True,
#                          required_tables=['scene'])
#     scene_tokens = [s['token'] for s in nusc_meta.scene]
#     del nusc_meta; gc.collect()

#     # b) prepare split sets
#     # reload minimal scene to get names→tokens
#     name2tok = {s['name']: s['token']
#                 for s in NuScenes(version=version, dataroot=root_path,
#                                   verbose=False, load_minimal=True,
#                                   required_tables=['scene']).scene}
#     train_set = {name2tok[n] for n in splits.train if n in name2tok}
#     val_set   = {name2tok[n] for n in splits.val   if n in name2tok}

#     # c) single CAN‐bus loader
#     canbus = NuScenesCanBus(dataroot=can_bus_root_path)

#     train_infos, val_infos, test_infos = [], [], []

#     # d) process in batches
#     total_batches = (len(scene_tokens) + batch_scenes - 1) // batch_scenes
#     for bidx in range(total_batches):
#         batch = scene_tokens[bidx*batch_scenes : (bidx+1)*batch_scenes]
#         print(f"\nBatch {bidx+1}/{total_batches}: {len(batch)} scenes")

#         # i) one NuScenes per batch, load minimal + small tables
#         nusc = NuScenes(version=version, dataroot=root_path,
#                         verbose=False, load_minimal=True,
#                         required_tables=['scene','sample','log','calibrated_sensor','sensor','category'])
#         # print(">>> [DEBUG] tables loaded:", nusc.table_names)
#         # gather all sample_tokens in this batch
#         all_samples = []
#         for tok in batch:
#             all_samples += list(nusc.field2token('sample','scene_token', tok))
#         # load ONLY the sample_data and ego_pose entries we’ll need for this batch
#         load_sample_data_batch(nusc, root_path, version, set(all_samples))
#         ego_pose_tokens = {sd['ego_pose_token'] for sd in nusc._loaded_tables['sample_data']}
#         load_ego_pose_batch(nusc, root_path, version, ego_pose_tokens)
#         load_sample_annotation_batch(nusc, root_path, version, set(all_samples))
#         # print(f">>> [DEBUG] streamed {len(nusc._loaded_tables['sample_data'])} sample_data records")
#         # print(f">>> [DEBUG] streamed {len(ego_pose_tokens)} ego_pose records")
#         # print(f">>> [DEBUG] streamed {len(nusc._loaded_tables['sample_annotation'])} sample_annotation records")

#         # ii) process each scene in the batch
#         for scene_tok in batch:
#             sample_tokens = nusc.field2token('sample','scene_token', scene_tok)
#             for st in sample_tokens:
#                 sample = nusc.get('sample', st)
#                 # ← inject the annotation‐tokens for this sample
#                 sample['anns'] = [
#                     rec['token']
#                     for rec in nusc._loaded_tables['sample_annotation']
#                     if rec['sample_token'] == st
#                 ]
#                 info = process_single_sample(nusc, canbus, sample, max_sweeps)
#                 if info is None:
#                     continue
#                 if scene_tok in train_set:
#                     train_infos.append(info)
#                 else:
#                     val_infos.append(info)

#         # iii) cleanup
#         nusc.clear_table('sample')
#         del nusc; gc.collect()

#     # e) dump results with proper filenames
#     def _dump(split, data):
#         fn = osp.join(out_dir, f'{info_prefix}_infos_{split}.pkl')
#         mmcv.dump({'infos': data, 'metadata': {'version': version}}, fn)
#         print(f"  → saved {len(data)} '{split}' entries to {fn}")

#     _dump('train', train_infos)
#     _dump('val',   val_infos)

def create_nuscenes_infos(
    root_path, out_dir, can_bus_root_path, info_prefix,
    version='v1.0-trainval', max_sweeps=10,
    batch_scenes=1
):
    import os, gc, mmcv
    from nuscenes.nuscenes           import NuScenes
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus
    from nuscenes.utils            import splits
    from functools                 import partial
    import multiprocessing as mp

    os.makedirs(out_dir, exist_ok=True)
    print(f'Creating {info_prefix} dataset infos…')
    print(f"\n▶ Creating nuScenes infos ({version}) → {out_dir}")
    print("Loading scene metadata…")

    # a) load just scene tokens
    nusc_meta    = NuScenes(version=version,
                            dataroot=root_path,
                            verbose=False,
                            load_minimal=True,
                            required_tables=['scene'])
    scene_tokens = [s['token'] for s in nusc_meta.scene]
    del nusc_meta; gc.collect()

    # b) prepare split sets
    name2tok = {s['name']: s['token']
                for s in NuScenes(version=version,
                                  dataroot=root_path,
                                  verbose=False,
                                  load_minimal=True,
                                  required_tables=['scene']).scene}
    train_set = {name2tok[n] for n in splits.train if n in name2tok}
    val_set   = {name2tok[n] for n in splits.val   if n in name2tok}

    # c) load CAN‐bus once (we'll re‐init inside each worker too)
    #    (but we only need the path here)
    _ = NuScenesCanBus(dataroot=can_bus_root_path)

    # d) chunk scenes into batches
    batches = [
        scene_tokens[i : i + batch_scenes]
        for i in range(0, len(scene_tokens), batch_scenes)
    ]

    # e) parallel map over _process_batch
    fn = partial(_process_batch,
                 root_path   = root_path,
                 version     = version,
                 canbus_path = can_bus_root_path,
                 max_sweeps  = max_sweeps,
                 train_set   = train_set,
                 val_set     = val_set)

    workers = max(1, mp.cpu_count() - 1)
    print(f"Dispatching {len(batches)} batches on {workers} workers…")
    with mp.Pool(processes=workers) as pool:
        results = pool.map(fn, batches)

    # f) gather results
    train_infos, val_infos = [], []
    for tbuf, vbuf in results:
        train_infos.extend(tbuf)
        val_infos.extend(vbuf)

    # g) dump final PKLs
    def _dump(split, data):
        fn = os.path.join(out_dir, f'{info_prefix}_infos_{split}.pkl')
        mmcv.dump({'infos': data, 'metadata': {'version': version}}, fn)
        print(f" → saved {len(data)} '{split}' entries to {fn}")

    _dump('train', train_infos)
    _dump('val',   val_infos)
    

def get_available_scenes(nusc):
    """Get available scenes from the input nuscenes class.

    Given the raw data, get the information of available scenes for
    further info generation.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.

    Returns:
        available_scenes (list[dict]): List of basic information for the
            available scenes.
    """
    available_scenes = []
    print('total scene num: {}'.format(len(nusc.scene)))
    for scene in nusc.scene:
        scene_token = scene['token']
        scene_rec = nusc.get('scene', scene_token)
        sample_rec = nusc.get('sample', scene_rec['first_sample_token'])
        sd_rec = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
        has_more_frames = True
        scene_not_exist = False
        while has_more_frames:
            lidar_path, boxes, _ = nusc.get_sample_data(sd_rec['token'])
            lidar_path = str(lidar_path)
            if os.getcwd() in lidar_path:
                # path from lyftdataset is absolute path
                lidar_path = lidar_path.split(f'{os.getcwd()}/')[-1]
                # relative path
            if not mmcv.is_filepath(lidar_path):
                scene_not_exist = True
                break
            else:
                break
        if scene_not_exist:
            continue
        available_scenes.append(scene)
    print('exist scene num: {}'.format(len(available_scenes)))
    return available_scenes

def _fill_trainval_infos(nusc,
                         nusc_map_extractor,
                         nusc_can_bus,
                         train_scenes,
                         val_scenes,
                         test=False,
                         max_sweeps=10,
                         fut_ts=12,
                         ego_fut_ts=6):
    """Generate the train/val infos from the raw data.

    Args:
        nusc (:obj:`NuScenes`): Dataset class in the nuScenes dataset.
        train_scenes (list[str]): Basic information of training scenes.
        val_scenes (list[str]): Basic information of validation scenes.
        test (bool): Whether use the test mode. In the test mode, no
            annotations can be accessed. Default: False.
        max_sweeps (int): Max number of sweeps. Default: 10.

    Returns:
        tuple[list[dict]]: Information of training set and validation set
            that will be saved to the info file.
    """
    train_nusc_infos = []
    val_nusc_infos = []
    cat2idx = {}
    for idx, dic in enumerate(nusc.category):
        cat2idx[dic['name']] = idx

    predict_helper = PredictHelper(nusc)
    for sample in mmcv.track_iter_progress(nusc.sample):
        map_location = nusc.get('log', nusc.get('scene', sample['scene_token'])['log_token'])['location']
        lidar_token = sample['data']['LIDAR_TOP']
        sd_rec = nusc.get('sample_data', lidar_token)
        cs_record = nusc.get('calibrated_sensor',
                             sd_rec['calibrated_sensor_token'])
        pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
        lidar_path, boxes, _ = nusc.get_sample_data(lidar_token)
        mmcv.check_file_exist(lidar_path)

        info = {
            'lidar_path': lidar_path,
            'token': sample['token'],
            'sweeps': [],
            'cams': dict(),
            'scene_token': sample['scene_token'],
            'lidar2ego_translation': cs_record['translation'],
            'lidar2ego_rotation': cs_record['rotation'],
            'ego2global_translation': pose_record['translation'],
            'ego2global_rotation': pose_record['rotation'],
            'timestamp': sample['timestamp'],
            'map_location': map_location,
        }

        l2e_r = info['lidar2ego_rotation']
        l2e_t = info['lidar2ego_translation']
        e2g_r = info['ego2global_rotation']
        e2g_t = info['ego2global_translation']
        l2e_r_mat = Quaternion(l2e_r).rotation_matrix
        e2g_r_mat = Quaternion(e2g_r).rotation_matrix

        # extract map annos
        lidar2ego = np.eye(4)
        lidar2ego[:3, :3] = Quaternion(
            info["lidar2ego_rotation"]
        ).rotation_matrix
        lidar2ego[:3, 3] = np.array(info["lidar2ego_translation"])
        ego2global = np.eye(4)
        ego2global[:3, :3] = Quaternion(
            info["ego2global_rotation"]
        ).rotation_matrix
        ego2global[:3, 3] = np.array(info["ego2global_translation"])
        lidar2global = ego2global @ lidar2ego

        translation = list(lidar2global[:3, 3])
        rotation = list(Quaternion(matrix=lidar2global).q)
        map_geoms = nusc_map_extractor.get_map_geom(map_location, translation, rotation)
        map_annos = geom2anno(map_geoms)
        info['map_annos'] = map_annos

        # obtain 6 image's information per frame
        camera_types = [
            'CAM_FRONT',
            'CAM_FRONT_RIGHT',
            'CAM_FRONT_LEFT',
            'CAM_BACK',
            'CAM_BACK_LEFT',
            'CAM_BACK_RIGHT',
        ]
        for cam in camera_types:
            cam_token = sample['data'][cam]
            cam_path, _, cam_intrinsic = nusc.get_sample_data(cam_token)
            cam_info = obtain_sensor2top(nusc, cam_token, l2e_t, l2e_r_mat,
                                         e2g_t, e2g_r_mat, cam)
            cam_info.update(cam_intrinsic=cam_intrinsic)
            info['cams'].update({cam: cam_info})

        # obtain sweeps for a single key-frame
        sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        sweeps = []
        while len(sweeps) < max_sweeps:
            if not sd_rec['prev'] == '':
                sweep = obtain_sensor2top(nusc, sd_rec['prev'], l2e_t,
                                          l2e_r_mat, e2g_t, e2g_r_mat, 'lidar')
                sweeps.append(sweep)
                sd_rec = nusc.get('sample_data', sd_rec['prev'])
            else:
                break
        info['sweeps'] = sweeps
        # obtain annotation
        if not test:
            # object detection annos: boxes (locs, dims, yaw, velocity), names and valid flags
            annotations = [
                nusc.get('sample_annotation', token)
                for token in sample['anns']
            ]
            locs = np.array([b.center for b in boxes]).reshape(-1, 3)
            dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)
            rots = np.array([b.orientation.yaw_pitch_roll[0]
                             for b in boxes]).reshape(-1, 1)
            velocity = np.array(
                [nusc.box_velocity(token)[:2] for token in sample['anns']])
            # convert velo from global to lidar
            for i in range(len(boxes)):
                velo = np.array([*velocity[i], 0.0])
                velo = velo @ np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(
                    l2e_r_mat).T
                velocity[i] = velo[:2]
            names = [b.name for b in boxes]
            for i in range(len(names)):
                if names[i] in NameMapping:
                    names[i] = NameMapping[names[i]]
            names = np.array(names)
            valid_flag = np.array(
                [(anno['num_lidar_pts'] + anno['num_radar_pts']) > 0
                 for anno in annotations],
                dtype=bool).reshape(-1)  ## TODO update valid flag for tracking
            # we need to convert box size to
            # the format of our lidar coordinate system
            # which is x_size, y_size, z_size (corresponding to l, w, h)
            gt_boxes = np.concatenate([locs, dims[:, [1, 0, 2]], rots], axis=1)
            assert len(gt_boxes) == len(
                annotations), f'{len(gt_boxes)}, {len(annotations)}'
            
            # object tracking annos: instance_ids
            instance_inds = [nusc.getind('instance', anno['instance_token'])
                             for anno in annotations]

            # motion prediction annos: future trajectories offset in lidar frame and valid mask
            num_box = len(boxes)
            gt_fut_trajs = np.zeros((num_box, fut_ts, 2))
            gt_fut_masks = np.zeros((num_box, fut_ts))
            for i, anno in enumerate(annotations):
                instance_token = anno['instance_token']
                fut_traj_local = predict_helper.get_future_for_agent(
                    instance_token, 
                    sample['token'], 
                    seconds=fut_ts/2, 
                    in_agent_frame=True
                )
                if fut_traj_local.shape[0] > 0:
                    box = boxes[i]
                    trans = box.center
                    rot = Quaternion(matrix=box.rotation_matrix)
                    fut_traj_scene = convert_local_coords_to_global(fut_traj_local, trans, rot)
                    valid_step = fut_traj_scene.shape[0]
                    gt_fut_trajs[i, 0] = fut_traj_scene[0] - box.center[:2]
                    gt_fut_trajs[i, 1:valid_step] = fut_traj_scene[1:] - fut_traj_scene[:-1]
                    gt_fut_masks[i, :valid_step] = 1

            # motion planning annos: future trajectories offset in lidar frame and valid mask
            ego_fut_trajs = np.zeros((ego_fut_ts + 1, 3))
            ego_fut_masks = np.zeros((ego_fut_ts + 1))
            sample_cur = sample
            ego_status = get_ego_status(nusc, nusc_can_bus, sample_cur)
            for i in range(ego_fut_ts + 1):
                pose_mat = get_global_sensor_pose(sample_cur, nusc)
                ego_fut_trajs[i] = pose_mat[:3, 3]
                ego_fut_masks[i] = 1
                if sample_cur['next'] == '':
                    ego_fut_trajs[i+1:] = ego_fut_trajs[i]
                    break
                else:
                    sample_cur = nusc.get('sample', sample_cur['next'])
            # global to ego
            ego_fut_trajs = ego_fut_trajs - np.array(pose_record['translation'])
            rot_mat = Quaternion(pose_record['rotation']).inverse.rotation_matrix
            ego_fut_trajs = np.dot(rot_mat, ego_fut_trajs.T).T
            # ego to lidar
            ego_fut_trajs = ego_fut_trajs - np.array(cs_record['translation'])
            rot_mat = Quaternion(cs_record['rotation']).inverse.rotation_matrix
            ego_fut_trajs = np.dot(rot_mat, ego_fut_trajs.T).T
            # drive command according to final fut step offset
            if ego_fut_trajs[-1][0] >= 2:
                command = np.array([1, 0, 0])  # Turn Right
            elif ego_fut_trajs[-1][0] <= -2:
                command = np.array([0, 1, 0])  # Turn Left
            else:
                command = np.array([0, 0, 1])  # Go Straight
            # get offset
            ego_fut_trajs = ego_fut_trajs[1:] - ego_fut_trajs[:-1]      

            info['gt_boxes'] = gt_boxes
            info['gt_names'] = names
            info['gt_velocity'] = velocity.reshape(-1, 2)
            info['num_lidar_pts'] = np.array(
                [a['num_lidar_pts'] for a in annotations])
            info['num_radar_pts'] = np.array(
                [a['num_radar_pts'] for a in annotations])
            info['valid_flag'] = valid_flag
            info['instance_inds'] = instance_inds
            info['gt_agent_fut_trajs'] = gt_fut_trajs.astype(np.float32)
            info['gt_agent_fut_masks'] = gt_fut_masks.astype(np.float32)
            info['gt_ego_fut_trajs'] = ego_fut_trajs[:, :2].astype(np.float32)
            info['gt_ego_fut_masks'] = ego_fut_masks[1:].astype(np.float32)
            info['gt_ego_fut_cmd'] = command.astype(np.float32)
            info['ego_status'] = ego_status

        if sample['scene_token'] in train_scenes:
            train_nusc_infos.append(info)
        else:
            val_nusc_infos.append(info)

    return train_nusc_infos, val_nusc_infos

def get_ego_status(nusc, nusc_can_bus, sample):
    ego_status = []
    ref_scene = nusc.get("scene", sample['scene_token'])
    try:
        pose_msgs = nusc_can_bus.get_messages(ref_scene['name'],'pose')
        steer_msgs = nusc_can_bus.get_messages(ref_scene['name'], 'steeranglefeedback')
        pose_uts = [msg['utime'] for msg in pose_msgs]
        steer_uts = [msg['utime'] for msg in steer_msgs]
        ref_utime = sample['timestamp']
        pose_index = locate_message(pose_uts, ref_utime)
        pose_data = pose_msgs[pose_index]
        steer_index = locate_message(steer_uts, ref_utime)
        steer_data = steer_msgs[steer_index]
        ego_status.extend(pose_data["accel"]) # acceleration in ego vehicle frame, m/s/s
        ego_status.extend(pose_data["rotation_rate"]) # angular velocity in ego vehicle frame, rad/s
        ego_status.extend(pose_data["vel"]) # velocity in ego vehicle frame, m/s
        ego_status.append(steer_data["value"]) # steering angle, positive: left turn, negative: right turn
    except:
        ego_status = [0] * 10
    
    return np.array(ego_status).astype(np.float32)

def get_global_sensor_pose(sample_rec, nusc): # OG was rec, nusc
    # OG Code commented out for batch streaming implementation:
    # lidar_sample_data = nusc.get('sample_data', rec['data']['LIDAR_TOP'])

    # pose_record = nusc.get("ego_pose", lidar_sample_data["ego_pose_token"])
    # cs_record = nusc.get("calibrated_sensor", lidar_sample_data["calibrated_sensor_token"])

    # 1) stream the LIDAR_TOP entry for this sample
    sd = get_lidar_sample_data(nusc.dataroot, nusc.version, sample_rec['token'])

    # 2) look up ego_pose & calibrated_sensor off of sd directly
    pose_record = nusc.get("ego_pose", sd["ego_pose_token"])
    cs_record   = nusc.get("calibrated_sensor",
                           sd["calibrated_sensor_token"])

    # 3) build the transform
    ego2global = transform_matrix(
        pose_record["translation"],
        Quaternion(pose_record["rotation"]),
        inverse=False)
    sensor2ego = transform_matrix(
        cs_record["translation"],
        Quaternion(cs_record["rotation"]),
        inverse=False)
    pose = ego2global.dot(sensor2ego)

    return pose

def obtain_sensor2top(nusc,
                      sensor_token,
                      l2e_t,
                      l2e_r_mat,
                      e2g_t,
                      e2g_r_mat,
                      sensor_type='lidar'):
    """Obtain the info with RT matric from general sensor to Top LiDAR.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.
        sensor_token (str): Sample data token corresponding to the
            specific sensor type.
        l2e_t (np.ndarray): Translation from lidar to ego in shape (1, 3).
        l2e_r_mat (np.ndarray): Rotation matrix from lidar to ego
            in shape (3, 3).
        e2g_t (np.ndarray): Translation from ego to global in shape (1, 3).
        e2g_r_mat (np.ndarray): Rotation matrix from ego to global
            in shape (3, 3).
        sensor_type (str): Sensor to calibrate. Default: 'lidar'.

    Returns:
        sweep (dict): Sweep information after transformation.
    """
    # OG Code commented out for batch streaming implementation:
    # sd_rec = nusc.get('sample_data', sensor_token)
    # cs_record = nusc.get('calibrated_sensor',
    #                      sd_rec['calibrated_sensor_token'])
    # pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    # 1) stream the sample_data entry (key‐frame or sweep) ourselves
    try:
        sd_rec = nusc.get('sample_data', sensor_token)
    except KeyError:
        sd_rec = get_sample_data_entry(nusc.dataroot, nusc.version, sensor_token)

    # 2) now look up the two small tables as usual
    cs_record   = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose',          sd_rec['ego_pose_token'])

    # data_path = str(nusc.get_sample_data_path(sd_rec['token']))

    data_path = osp.join(nusc.dataroot, nusc.version, sd_rec['filename'])

    if os.getcwd() in data_path:  # path from lyftdataset is absolute path
        data_path = data_path.split(f'{os.getcwd()}/')[-1]  # relative path
    sweep = {
        'data_path': data_path,
        'type': sensor_type,
        'sample_data_token': sd_rec['token'],
        'sensor2ego_translation': cs_record['translation'],
        'sensor2ego_rotation': cs_record['rotation'],
        'ego2global_translation': pose_record['translation'],
        'ego2global_rotation': pose_record['rotation'],
        'timestamp': sd_rec['timestamp']
    }

    l2e_r_s = sweep['sensor2ego_rotation']
    l2e_t_s = sweep['sensor2ego_translation']
    e2g_r_s = sweep['ego2global_rotation']
    e2g_t_s = sweep['ego2global_translation']

    # obtain the RT from sensor to Top LiDAR
    # sweep->ego->global->ego'->lidar
    l2e_r_s_mat = Quaternion(l2e_r_s).rotation_matrix
    e2g_r_s_mat = Quaternion(e2g_r_s).rotation_matrix
    R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T -= e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
                  ) + l2e_t @ np.linalg.inv(l2e_r_mat).T
    sweep['sensor2lidar_rotation'] = R.T  # points @ R.T + T
    sweep['sensor2lidar_translation'] = T
    return sweep

def nuscenes_data_prep(root_path,
                       can_bus_root_path,
                       info_prefix,
                       version,
                       dataset_name,
                       out_dir,
                       max_sweeps=10,
                       batch_scenes=1):
    """Prepare data related to nuScenes dataset.

    Related data consists of '.pkl' files recording basic infos,
    2D annotations and groundtruth database.

    Args:
        root_path (str): Path of dataset root.
        info_prefix (str): The prefix of info filenames.
        version (str): Dataset version.
        dataset_name (str): The dataset class name.
        out_dir (str): Output directory of the groundtruth database info.
        max_sweeps (int): Number of input consecutive frames. Default: 10
    """
    # create_nuscenes_infos(
    #     root_path, out_dir, can_bus_root_path, info_prefix, version=version, max_sweeps=max_sweeps)
    create_nuscenes_infos(
    root_path, out_dir, can_bus_root_path, info_prefix,
    version=version, max_sweeps=max_sweeps, batch_scenes=batch_scenes
)


parser = argparse.ArgumentParser(description='Data converter arg parser')
parser.add_argument('dataset', metavar='kitti', help='name of the dataset')
parser.add_argument(
    '--root-path',
    type=str,
    default='./data/kitti',
    help='specify the root path of dataset')
parser.add_argument(
    '--canbus',
    type=str,
    default='./data',
    help='specify the root path of nuScenes canbus')
parser.add_argument(
    '--version',
    type=str,
    default='v1.0',
    required=False,
    help='specify the dataset version, no need for kitti')
parser.add_argument(
    '--max-sweeps',
    type=int,
    default=10,
    required=False,
    help='specify sweeps of lidar per example')
parser.add_argument(
    '--out-dir',
    type=str,
    default='./data/kitti',
    required='False',
    help='name of info pkl')
parser.add_argument('--extra-tag', type=str, default='kitti')
parser.add_argument(
    '--workers', type=int, default=4, help='number of threads to be used')
parser.add_argument(
    '--batch-scenes', type=int, default=50,
    help='how many NuScenes scenes to process per chunk (to save RAM)')
args = parser.parse_args()

if __name__ == '__main__':
    ##################################################
    print("="*50)
    print(f"Main Debug Information:")
    print(f"Dataset: {args.dataset}")
    print(f"Version: {args.version}")
    print(f"Root path: {args.root_path}")
    print(f"Can bus path: {args.canbus}")
    print(f"Running with batch size = {args.batch_scenes}\n")
    print("="*50)
    ###################################################
    # FOR TEST DATASET ONLY
    # if args.dataset == 'nuscenes' and args.version != 'v1.0-mini':
    #     test_version = f'{args.version}'
    #     print(f"Processing test dataset with version: {test_version}")
    #     nuscenes_data_prep(
    #         root_path=args.root_path,
    #         can_bus_root_path=args.canbus,
    #         info_prefix=args.extra_tag,
    #         version=test_version,
    #         dataset_name='NuScenesDataset',
    #         out_dir=args.out_dir,
    #         max_sweeps=args.max_sweeps)
    if args.dataset == 'nuscenes' and args.version != 'v1.0-mini':
        train_version = f'{args.version}-trainval'
        nuscenes_data_prep(
            root_path=args.root_path,
            can_bus_root_path=args.canbus,
            info_prefix=args.extra_tag,
            version=train_version,
            dataset_name='NuScenesDataset',
            out_dir=args.out_dir,
            max_sweeps=args.max_sweeps,
            batch_scenes=args.batch_scenes)
        # test_version = f'{args.version}-test'
        # nuscenes_data_prep(
        #     root_path=args.root_path,
        #     can_bus_root_path=args.canbus,
        #     info_prefix=args.extra_tag,
        #     version=test_version,
        #     dataset_name='NuScenesDataset',
        #     out_dir=args.out_dir,
        #     max_sweeps=args.max_sweeps)
    elif args.dataset == 'nuscenes' and args.version == 'v1.0-mini':
        train_version = f'{args.version}'
        nuscenes_data_prep(
            root_path=args.root_path,
            can_bus_root_path=args.canbus,
            info_prefix=args.extra_tag,
            version=train_version,
            dataset_name='NuScenesDataset',
            out_dir=args.out_dir,
            max_sweeps=args.max_sweeps)
