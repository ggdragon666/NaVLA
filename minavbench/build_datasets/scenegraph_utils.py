import os
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Union

def preprocess_scene_graph(split, full_scene_id):
    """对csv里的每个obj，匹配属于env里的哪个obj"""
    from habitat_utils import make_cfg, initialize_sim

    def match_function(row, obj, rm):
        condition_1 = row['raw_label'] == obj.id.split('_')[0]
        condition_2 = row['region_id'] == rm[int(obj.region.id.split('_')[-1])]
        cond_3 = lambda A, B: abs(A - B) / abs(B) < 0.2 or abs(A - B) < 1
        condition_3 = int(cond_3(row['object_bbox_cx'], obj.aabb.center[0])) + int(cond_3(row['object_bbox_cy'], -obj.aabb.center[2])) + int(cond_3(row['object_bbox_cz'], obj.aabb.center[1])) >= 2
        return condition_1 and condition_2 and condition_3
    
    def search_most_similar_object(row, semantic_objects, j, region_remapping, times=5):
        # for t in range(min(times, len(semantic_objects) - j)):
        t = 0
        skip = 0
        while t < times and j + skip + t < len(semantic_objects):
            if match_function(row, semantic_objects[j+skip+t], region_remapping):
                return True, j+skip+t
            if semantic_objects[j+skip+t].aabb.center.tolist() == [0,0,0]:
                skip += 1
                continue
            t += 1
        return False, j+skip
    
    # third_party/VLA-3D/3d_data_preprocess/hm3d/hm3d_preprocessing.py@main
    if full_scene_id in ['00023-zepmXAdrpjR', '00476-NtnvZSMK3en', '00546-nS8T59Aw3sf', '00172-bB6nKqfsb1z', '00643-ggNAcMh8JPT']:
        return
    scene_id = full_scene_id.split('-')[1]
    object_csv_file = f'tmp/vla/HM3D/{split}/{full_scene_id}/{full_scene_id}_object_result.csv'
    object_csv = pd.read_csv(object_csv_file)

    semantic_config = pd.read_csv(
        f'data/scene_datasets/hm3d/{split}/{full_scene_id}/{scene_id}.semantic.txt',
        header=0, 
        names=['object_id', 'semantic_color', 'object_label', 'region_id'],
        index_col=0
    )
    semantic_config.index -= 1
    region_remapping = {region_id: i for i, region_id in enumerate(list(set(semantic_config.region_id)))}
    semantic_config.region_id = semantic_config.region_id.map(region_remapping)

    cfg = make_cfg('config/tasks/annotation.yaml', scene_id)
    sim = initialize_sim(scene_id, cfg)
    semantic_objects = sim.semantic_scene.objects

    id_mapping = {}
    missing_obj = []
    j = 1
    for i, row in object_csv.iterrows():
        # while not match_function(row, semantic_objects[j]):
        #     j += 1
        matched, j = search_most_similar_object(row, semantic_objects, j, region_remapping, times=10)
        if matched:
            id_mapping[semantic_objects[j].semantic_id] = str(row['object_id'])
            j += 1
        else:
            missing_obj.append([row['object_id'], row['raw_label']])
    print('id_mapping:', id_mapping)
    write_json(f'tmp/hm3d_vla3d_mapping/{split}/{scene_id}.json', {'id_mapping': id_mapping, 'filtered_object': missing_obj})

def check_scene_graph(split, full_scene_id):
    if full_scene_id in ['00023-zepmXAdrpjR', '00476-NtnvZSMK3en', '00546-nS8T59Aw3sf', '00172-bB6nKqfsb1z', '00643-ggNAcMh8JPT']:
        return True, 0
    scene_id = full_scene_id.split('-')[1]
    object_csv_file = f'tmp/vla/HM3D/{split}/{full_scene_id}/{full_scene_id}_object_result.csv'
    semantic_txt_file = f'data/scene_datasets/hm3d/{split}/{full_scene_id}/{scene_id}.semantic.txt'
    id_mapping_file = f'tmp/hm3d_vla3d_mapping/{split}/{scene_id}.json'

    object_csv = pd.read_csv(object_csv_file)
    object_txt = pd.read_csv(
        semantic_txt_file, header=0,
        names=['object_id', 'semantic_color', 'object_label', 'region_id'],
    )
    id_mapping = read_json(id_mapping_file)['id_mapping']

    last_object_id = list(id_mapping.keys())[-1]
    last_object_csv = object_csv.iloc[-1]

    last_object_name = object_txt.loc[int(last_object_id)-1].object_label
    if not((int(id_mapping[last_object_id]) == last_object_csv.object_id) and (last_object_name == last_object_csv.raw_label)):
        print(f'Error in scene {scene_id}, last object {last_object_id} | {last_object_name} should mapping to {id_mapping[last_object_id]}, but last object in csv is {last_object_csv.object_id} | {last_object_csv.raw_label}')
        return False, -(int(id_mapping[last_object_id]) - last_object_csv.object_id)
    return True, 0

def postprocess_scene_graph(split, full_scene_id):
    """根据原始scenegraph和id_mapping构建我们需要的scene graph"""
    from habitat_utils import make_cfg, initialize_sim
    
    def handle_relation(relationships, id_vla_hm3d, semantic_objects, anchor_hm3d_id):
        relation_dict = dict()
        for relation_name, relation in relationships:
            if len(relation) == 0:
                continue
            if relation_name == 'between':
                relation_dict[relation_name] = [
                    (
                        id_vla_hm3d[a],
                        id_vla_hm3d[b],
                        float(np.linalg.norm(semantic_objects[int(anchor_hm3d_id)].aabb.center - semantic_objects[int(id_vla_hm3d[a])].aabb.center) + np.linalg.norm(semantic_objects[int(anchor_hm3d_id)].aabb.center - semantic_objects[int(id_vla_hm3d[b])].aabb.center)) ## anchor距两个obj的距离之和
                    )
                    for a, b in relation[str(vla_id)] if a in id_vla_hm3d and b in id_vla_hm3d
                ]
            elif relation_name == 'farthest':
                continue
            else:
                relation_dict[relation_name] = [
                    (
                        id_vla_hm3d[related_vla_id], 
                        float(np.linalg.norm(semantic_objects[int(anchor_hm3d_id)].aabb.center - semantic_objects[int(id_vla_hm3d[related_vla_id])].aabb.center))
                    )
                    for related_vla_id in relation[str(vla_id)] if related_vla_id in id_vla_hm3d
                ]
        return relation_dict
    
    scene_id = full_scene_id.split('-')[1]
    cfg = make_cfg('config/tasks/annotation.yaml', scene_id)
    sim = initialize_sim(scene_id, cfg)
    semantic_objects = sim.semantic_scene.objects

    scene_graph_file = f'tmp/vla/HM3D/{split}/{full_scene_id}/{full_scene_id}_scene_graph.json'
    id_mapping_file = f'tmp/hm3d_vla3d_mapping/{split}/{scene_id}.json'
    category_mapping = read_json("tmp/goat_category_mapping.json")
    raw_scene_graph = read_json(scene_graph_file)
    id_hm3d_vla = read_json(id_mapping_file)['id_mapping']
    id_vla_hm3d = {v: k for k, v in id_hm3d_vla.items()}
    scene_graph = {}
    for region_id, region in raw_scene_graph['regions'].items():
        for obj in region['objects']:
            vla_id = obj['object_id']
            if vla_id not in id_vla_hm3d:
                continue
            hm3d_id = id_vla_hm3d[vla_id]
            obj_info = {
                'raw_label': obj['raw_label'],
                'object_category': category_mapping.get(obj['raw_label'], ''),
                'object_id_hm3d': hm3d_id,
                'object_id_vla': vla_id,
                'center': semantic_objects[int(hm3d_id)].aabb.center.tolist(),
                'size': semantic_objects[int(hm3d_id)].aabb.sizes.tolist(),
                'region_id_hm3d': semantic_objects[int(hm3d_id)].region.id.split('_')[-1],
                'region_id_vla': region_id,
                'region_name': region['region_name'],
                'relation': handle_relation(region['relationships'].items(), id_vla_hm3d, semantic_objects, hm3d_id)
            }
            # for relation_name, relation in region['relationships'].items():
            #     if len(relation) == 0:
            #         continue
            #     obj_info['relation'][relation_name] = [
            #         (
            #             id_vla_hm3d[vla_id], 
            #             np.linalg.norm(semantic_objects[int(hm3d_id)].aabb.center - semantic_objects[int(id_vla_hm3d[vla_id])].aabb.center)
            #         )
            #         for related_vla_id in relation[str(vla_id)]
            #     ]
            scene_graph[hm3d_id] = obj_info
    write_json(f'tmp/scene_graph/{scene_id}.json', scene_graph)
    sim.close()

def combine_json(file_list, keys_list, output_path):
    data = {}
    for file_path, key in tqdm(zip(file_list, keys_list), desc="Combining json files"):
        with open(file_path, 'r') as f:
            file_data = json.load(f)
        data[key] = file_data
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)


if __name__ == '__main__':
    # dir = 'third_party/VLA-3D/tmp/hm3d_vla3d_mapping'
    # file_list = os.listdir(dir)
    # combine_json(
    #    [os.path.join(dir, file) for file in file_list],
    #    [file.split('.')[0] for file in file_list],
    #    'tmp/scene_graph/id_mapping.json'
    # )
    from utils import read_json, write_json # 比较耗时，放这里
    parser = argparse.ArgumentParser()
    parser.add_argument('--partition', default=-1, type=int, choices=[0, 1, 2, 3, -1], help='Partition of the dataset to process')
    parser.add_argument('--split', default='val', type=str, choices=['train', 'val', 'test'], help='Split of the dataset to process')
    args = parser.parse_args()

    scene_config = read_json('data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json')
    scenes = scene_config["stages"]["paths"][".glb"]
    scenes = [scene.split('/')[1] for scene in scenes if scene.startswith(args.split)]
    failed_scenes = []
    # scenes[0] = '00155-iLDo95ZbDJq'
    scenes = scenes[args.partition*len(scenes)//4: (args.partition+1)*len(scenes)//4] if args.partition != -1 else scenes
    pbar = tqdm(scenes)
    for scene in pbar:
        # if os.path.exists(f'tmp/scene_graph/{scene.split("-")[1]}.json'):
        #     continue
        # if scene not in ['00006-HkseAnWCgqk']:
        #     continue
        pbar.set_description(f'Processing {scene} ')

        try:
            # preprocess_scene_graph(args.split, scene) # vla_id: hm3d_id。 已在VLA-3D中生成pointcloud过程中附带生成

            success, diff_num = check_scene_graph(args.split, scene)
            if not success:
                failed_scenes.append((scene, diff_num))

            postprocess_scene_graph(args.split, scene)

        except Exception as e:
            failed_scenes.append((scene, e))
            print(f'Failed for scene {scene}')
            print(e)
        

    print('Failed scenes:', failed_scenes)