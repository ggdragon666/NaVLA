import json
import gzip
import glob

scene_datasets=glob.glob('data/scene_datasets/hm3d/train/*/*.basis.glb')
# path=sorted(glob.glob('/mnt/cephfs/home/lichanghao/project/NaVLA/minavbench/data/datasets/instruction_0.18/*/*/episode.json'))

with gzip.open('data/datasets/goat_bench/v1/train/content/1S7LAXRdDqK.json.gz', "rt", encoding="utf-8") as f:
    # 读取 JSON 数据
    data = json.load(f)

for scene in scene_datasets:
    scene=scene.split('/')[4]
    id = scene.split('-')[-1]
    scene_id = f'hm3d/train//{scene}/{id}.basis.glb' 

    try:
        with gzip.open(f'data/datasets/goat_bench/v1/train/content/{id}.json.gz', "rt", encoding="utf-8") as f:
            # 读取 JSON 数据
            goat_episodes = json.load(f)
        goat_episode=goat_episodes['episodes'][0]
        scene_dataset_config = goat_episode['scene_dataset_config']

        paths=sorted(glob.glob(f'data/datasets/minavbench/episodes/{id}/*/episode.json'))
        episodes=[]
        for episode_id, path in enumerate(paths):
            with open(path, 'r') as f:
                minav=json.load(f)
            start_position=minav['start_position']
            start_rotation=minav['start_rotation']
            instruction=minav['instruction_final']
            goal=minav['steps'][-1]
            episodes.append({'episode_id':episode_id,'start_position':start_position,"start_rotation":start_rotation,"instruction":instruction,"task":goal,'scene_id':scene_id,'scene_dataset_config':scene_dataset_config,'objs':minav['goals']})
        
        if episodes:
            with gzip.open(f"data/datasets/diff_bench/train/content/{id}.json.gz", "wt", encoding="utf-8") as f:
                json.dump({'episodes':episodes,'goals':[]}, f)
    except:
        pass