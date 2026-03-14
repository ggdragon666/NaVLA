import json
import gzip
import glob
from tqdm import tqdm

split = 'train'
scene_datasets=glob.glob(f'data/scene_datasets/hm3d/{split}/*/*.basis.glb')
# path=sorted(glob.glob('/mnt/cephfs/home/lichanghao/project/NaVLA/minavbench/data/datasets/instruction_0.18/*/*/episode.json'))

# with gzip.open(f'data/datasets/goat_bench/v1/{split}/content/1S7LAXRdDqK.json.gz', "rt", encoding="utf-8") as f:
#     # 读取 JSON 数据
#     data = json.load(f)

for scene in scene_datasets:
    scene=scene.split('/')[4]
    id = scene.split('-')[-1]
    scene_id = f'hm3d/{split}//{scene}/{id}.basis.glb' 

    try:
        with gzip.open(f'data/datasets/goat_bench/v1/{split}/content/{id}.json.gz', "rt", encoding="utf-8") as f:
            # 读取 JSON 数据
            goat_episodes = json.load(f)
        goat_episode=goat_episodes['episodes'][0]
        scene_dataset_config = goat_episode['scene_dataset_config']

        paths=sorted(glob.glob(f'data/datasets/minavbench/episodes/{id}/*/episode.json'))
        episodes=[]
        
        for episode_id, path in enumerate(paths):
            reference_replay=[]
            with open(path, 'r') as f:
                minav=json.load(f)
            for i in minav['steps']:
                if i['action']!=0:
                    reference_replay.append({'action':i['action'], 'agent_state':None})
            reference_replay.append({'action':0, 'agent_state':None})
            start_position=minav['start_position']
            start_rotation=minav['start_rotation']
            instruction=minav['instruction_final']
            goal=minav['steps'][-1]
            episodes.append({'episode_id':episode_id,'start_position':start_position,"start_rotation":start_rotation,"instruction":instruction,"task":goal,'scene_id':scene_id,'scene_dataset_config':scene_dataset_config,'objs':minav['goals'],'reference_replay':reference_replay})
        
        if episodes:
            with gzip.open(f"data/datasets/diff_bench_il/{split}/content/{id}.json.gz", "wt", encoding="utf-8") as f:
                json.dump({'episodes':episodes,'goals':[]}, f)
    except:
        pass