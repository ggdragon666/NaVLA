import glob
import json

from habitat_utils import *
from multiprocessing import Process
import glob
import math
from habitat_sim.utils.common import quat_from_angle_axis, quat_from_two_vectors
import gzip
import random

class MultiModelPrompt(GPTPrompt):

    # system_prompt = """
    #         Generate a visual language navigation instruction based on the trajectory planned by the shortest path. The instruction can help the agent navigate to the destination. You just need to generate a sentence, which does not need to contain an exact number.
    # """

    system_prompt = """
        You are an AI assistant that converts structured trajectory descriptions into natural, human-like instructions for a robot to follow. The trajectory description is like: "walk towards the right rear, you will see <rug_253>, walk towards the right front, you will see <mirror_257>, walk towards the left front, you will see <display cabinet_171>" Your task is to rewrite this into clear, natural instructions. Follow these rules: 1. Treat the first few objects (e.g., <rug_253>, <mirror_257>) as landmarks and the last object (e.g. <display cabinet_171>) as the target. Emphasize how landmarks help the robot locate the final goal. 2. Use varied phrasing (for example, use "move to", "head to", "go towards", "turn right" to describe the direction, and use "stop near", "wait there", "reach" to describe the final target) to make sentences more diverse and natural. 3. Sometimes directions can be slightly vague in instructions, such as "turn right" 4. Directly output the instruction in one sentence. Do not output other things. Do not change the object name like <rug_253>
    """

    example_questions = [
        """
            walk towards the right rear, you will see <rug_253>. walk towards the right front, you will see <mirror_257>. walk towards the left front, you will see <display cabinet_171>
        """
    ]

    example_answers = [
        """
        Start by moving to the right rear of the room, where you'll find <rug_253>. Next, head towards the right front until you see <mirror_257>. Finally, move left front to reach and stop near the <display cabinet_171>.
        """
    ]


def describe_movements(actions, objects):
    result = []
    current_action = actions[0]
    count = 1

    for i in range(1, len(actions)):
        if actions[i] == current_action:
            count += 1
        else:
            if current_action == 1:
                result.append(f"go forward {count*0.25}m")
            elif current_action == 2:
                result.append(f"turn left {count*30} degree")
            elif current_action == 3:
                result.append(f"turn right {count*30} degree")
            elif current_action == 0:
                a=objects.pop(0)
                name=next(iter(a))
                result.append(f"arrive at <{name}>")
            current_action = actions[i]
            count = 1

    # 处理最后一段动作
    if current_action == 1:
        result.append(f"go forward {count}m")
    elif current_action == 2:
        result.append(f"turn left {count} degree")
    elif current_action == 3:
        result.append(f"turn right {count} degree")
    elif current_action == 0:
        a=objects.pop(0)
        name=next(iter(a))
        result.append(f"arrive at <{name}>")

    return ", ".join(result)

def filt(rotation):
    if rotation>0:
        rotation=rotation%(2*np.pi)
        if rotation>np.pi:
            rotation-=(2*np.pi)
    else:
        rotation=rotation%(-2*np.pi)
        if rotation<-np.pi:
            rotation+=(2*np.pi)
    
    return rotation

def describe_movements1(agent_position, obj_position):
    rotation = agent_position[1]
    object_rotation = -(math.atan2(obj_position[2]-agent_position[0][2],obj_position[0]-agent_position[0][0])+np.pi/2)
    if object_rotation<-np.pi:
        object_rotation+=np.pi*2

    rotation=filt(rotation)

    delta=filt(object_rotation - rotation)
    if 0<delta<np.pi/2:
        text = 'walk towards the {left front}, '
    elif -np.pi/2<delta<0:
        text = 'walk towards the {right front}, '
    elif np.pi/2<delta<np.pi:
        text = 'walk towards the {left rear}, '
    elif -np.pi<delta<-np.pi/2:
        text = 'walk towards the {right rear}, '
    elif delta==0:
        text = 'go forward, '
    elif delta==np.pi/2:
        text = 'go straight to the left, '
    elif delta>=np.pi or delta<=-np.pi:
        text = 'go backward, '
    elif delta==-np.pi/2:
        text = 'go straight to the right, '
        
    return text
map_modality={0:'audio',1:'object',2:'image',3:'language'}
actions_path = glob.glob('/share/home/tanmingkui_yangyifan/lch/NaVLA/data/datasets/minavbench/val_seen/*/*/action.json')

finish_path = glob.glob('/share/home/tanmingkui_yangyifan/lch/NaVLA/data/datasets/minavbench/val_seen/*/*/episode.json')

b=[]
for i in actions_path:
    a=i.replace('action', 'episode')
    if a not in finish_path:
        b.append(i)
print(len)
actions_path=b
gpt = GPT(model_name='gpt-4o-mini', max_tokens=200, temperature=0.5, api_key='sk-SJ74i4hEpIwbiIImAmk9kBTi9nM7RFwHYKS2DBeIv1nyYbov',  attempts=5, prompt_util=MultiModelPrompt())

for action_path in tqdm(actions_path):
    try:
        if os.path.exists(action_path):
            #打开json文件
            episode_id=action_path.split('/')[12]
            scene_id=action_path.split('/')[11]

            object_path=action_path.replace('action', 'objects') 
            pose_path=action_path.replace('action', 'pose') 
            info_path=action_path.replace('action', 'info') 
            audio_path=action_path.replace('action.json', 'audio.npy') 
            save_path=action_path.replace('action.json', 'episode.json') 
            # lang_path=f'/mnt/cephfs/home/lichanghao/project/NaVLA/minavbench/data/datasets/minavbench/scene_annotations/{scene_id}_lang.json.gz'
            with open(action_path, 'r') as f:
                actions = json.load(f)
            with open(object_path,  'r') as f:
                objects = json.load(f)
            with open(pose_path,  'r') as f:
                poses = json.load(f)
            with open(info_path,  'r') as f:
                info = json.load(f)

            # with gzip.open(lang_path, 'rt', encoding='utf-8') as f:
            #     data = json.load(f)

            prev_action=-1
            delidx=[]
            delstages=[]
            delstage=0
            for i in range(len(actions)):
                if actions[i] == 0:
                    delstage+=1
                    if actions[i]==prev_action:
                        delidx.append(i)
                        delstages.append(delstage-1)
                prev_action=actions[i]

            #删除重复object
            for i in range(len(delidx)):
                actions.pop(delidx[i])
                poses.pop(delidx[i])
                objects.pop(delstages[i])

            if delidx:
                with open(object_path,  'w') as f:
                    json.dump(objects, f)
                with open(pose_path,  'w') as f:
                    json.dump(poses, f)
                with open(action_path,  'w') as f:
                    json.dump(actions, f)

            actions.insert(0, 0)
            stop_poses=[]
            for i in range(len(actions)):
                if actions[i] == 0:
                    stop_poses.append(poses[i])
            
            #文本描述
            goals=[]
            text=""
            for i in range(len(objects)-1):
                obj=objects[i]
                agent_position=stop_poses[i]
                obj_object_name=next(iter(obj))  # 获取顶层第一个键
                obj_position = obj[obj_object_name].get('position')
                text += describe_movements1(agent_position, obj_position)
                text+=f'you will see <{obj_object_name}>. '

                #模态信息
                modality=info['modality_info'][i]

                if modality==0:
                    modality_info=info['audio_source']
                if modality==3:
                    modality_info=obj[obj_object_name].get('lang_desc')
                if modality==1:
                    modality_info=obj[obj_object_name].get('object_category')
                if modality==2:
                    image_goals = obj[obj_object_name].get('image_goals')
                    weights = [x["frame_coverage"]*x["clip_score"]*x["cropped_clip_score"] for x in image_goals]
                    modality_info = random.choices(image_goals, weights=weights)
                goals.append({
                    "object_id": obj_object_name, 
                    "modality": map_modality[info['modality_info'][i]], 
                    "position": obj_position,
                    "modality_info": modality_info  
                })

            response = gpt.generate(text, model='gpt-4o-mini',with_fewshot=True)
            #替换模态

            instruction_final = response
            for goal in goals:
                modality=goal["modality"]
                if modality=='language':
                    key='the <'+goal["object_id"]+'>'
                    if key not in instruction_final:
                        key='<'+goal["object_id"]+'>'
                    instruction_final=instruction_final.replace(key, goal["modality_info"][:-1].lower())
                if modality=='image':
                    instruction_final=instruction_final.replace(goal["object_id"], modality)
                if modality=='object':
                    key='the <'+goal["object_id"]+'>'
                    if key not in instruction_final:
                        key='<'+goal["object_id"]+'>'
                    instruction_final=instruction_final.replace(key, 'the '+goal["modality_info"])
                if modality=='audio':
                    instruction_final=instruction_final.replace(goal["object_id"], modality)

            with open(action_path.replace('action', 'descript') ,'w') as f:
                json.dump({'instruction':text,"instruction_gpt":response,"instruction_final":instruction_final},f)
            
            #steps描述
            steps=[]
            stage=0
            geodesic_distance_2=0
            for i in range(1, len(actions)):
                action=actions[i]
                if action == 1:
                    geodesic_distance_2+=0.25
                if action == 0:
                    stage+=1
                position=poses[i][0]            
                obj_position=objects[stage][next(iter(objects[stage]))].get('position')
                object_rotation = -(math.atan2(obj_position[2]-position[2],obj_position[0]-position[0])+np.pi/2)
                if object_rotation<-np.pi:
                    object_rotation+=np.pi*2
                rotation=filt(poses[i][1])
                DoG=filt(object_rotation - rotation)
                quat=quat_from_angle_axis(poses[i][1], axis=np.array([0, 1, 0]))
                steps.append({'action':action,'position':position,'rotation':[quat.x,quat.y,quat.z,quat.w],'stage':stage, 'DoG':DoG})

            #音频保存
            if os.path.exists(audio_path):
                audios=np.load(audio_path, allow_pickle=True)
                os.makedirs(os.path.dirname(audio_path)+f'/audio', exist_ok=True)
                for idx, audio in enumerate(audios[::8]):
                    np.save(os.path.dirname(audio_path)+f'/audio/{idx}.npy',audio)

            start_position = poses[0][0]
            start_rotation=quat_from_angle_axis(poses[0][1], axis=np.array([0, 1, 0]))
            instruction_gpt=response
            instruction=text
            geodesic_distance_1=info['geodesic_distance_1']

            config={'episode_id':episode_id,'scene_id':scene_id,'goals':goals,'geodesic_distance_1':geodesic_distance_1,'geodesic_distance_2':geodesic_distance_2,'instruction':instruction,'instruction_gpt':instruction_gpt,"instruction_final":instruction_final,'start_position':start_position,'start_rotation':[start_rotation.x,start_rotation.y,start_rotation.z,start_rotation.w],'steps':steps}

            with open(save_path, 'w') as f:
                json.dump(config, f)
    except Exception as e:
        # 获取错误信息并添加换行符
        # with open("/mnt/cephfs/home/lichanghao/project/NaVLA/error1.txt", "a") as error_file:
        #     error_file.write(f"文件：{action_path}\n")
        #     error_file.write(f"发生错误：{str(e)}\n")  # 每条错误写入新的一行
        # print(response)
        pass
    