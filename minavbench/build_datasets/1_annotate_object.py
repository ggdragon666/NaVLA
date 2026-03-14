"""
    标注给定scene里每个object的信息
        metadata:
            position
            aabb sizes
            instance label
            region
            floor
        object-goal: category in GOAT 300+ classes
        image-goal: best view
        language-goal: description
        audio-goal: sound category
"""

import os
import re
import glob
import gzip
import json
import time
import itertools
import argparse
# import freesound
from typing import Dict, List, Tuple, Optional
from multiprocessing import Process

from habitat_utils import *
from lm_utils import *
from utils import *
# from utils import write_image

# region -------------------- 以下是关于image-goal的函数 -------------------- #
def compute_frame_coverage(obs, oid: int):
    def _single(obs, oid):
        img_shape = obs["semantic"].shape
        img_pixels = img_shape[0] * img_shape[1]
        obj_pixels = (obs["semantic"] == oid).sum()
        return obj_pixels / img_pixels
    if isinstance(obs, dict):
        return _single(obs, oid)
    elif isinstance(obs, list):
        return [_single(o, oid) for o in obs]

def determine_keep_frames(
    frame_covs: List[float],
    min_obj_cov: float,
):
    """
    Absolute thresholding of object coverage. Linear dynamic thresholding of frame coverage.
    """

    keep = []
    for fc in frame_covs:
        if fc < min_obj_cov:
            keep.append(False)
            continue
        keep.append(True)
    return keep

def render_keep_visible(sim, candidate_states, obj: SemanticObject):
    """render all observations. keep those that can see the object."""
    observations = []
    states = []
    for agent_state in candidate_states:
        sim.agents[0].set_state(agent_state, infer_sensor_states=False)
        obs = sim.get_sensor_observations()

        if np.isin(obj.semantic_id, obs["semantic"]): ## 有一个像素是，就保留
            observations.append(obs)
            states.append(agent_state)

    return observations, states

def purge_by_keep_frames(obs, candidate_states, frame_coverages, keeps):
    new_o = []
    new_cs = []
    new_fc = []
    for o, cs, fc, k in zip(obs, candidate_states, frame_coverages, keeps):
        if k:
            new_o.append(o)
            new_cs.append(cs)
            new_fc.append(fc)
    return new_o, new_cs, new_fc

def make_viewpoints_for_object(sim: Simulator, obj: SemanticObject):
        FRAME_COV_THRESH = 0.05 ## 
        GOALBBOX_VP_MAX_DIST = 1.0  ## viewpoints在距离object的bbox的1m内采样
        VP_GRID_SIZE = 0.1  ## viewpoints在0.5m x 0.5m的网格上采样（IIN原论文是R_agent / 2）

        eps = 1e-5
        object_position = obj.aabb.center
        x_len, _, z_len = obj.aabb.sizes / 2.0 + GOALBBOX_VP_MAX_DIST  ## 在bbox外间隔1m再画个框
        x_bxp = (  ## 在这个框内采样出的点（的x坐标）
            np.arange(-x_len, x_len + eps, step=VP_GRID_SIZE)
            + object_position[0]
        )
        z_bxp = (  ## 在这个框内采样出的点（的z坐标）
            np.arange(-z_len, z_len + eps, step=VP_GRID_SIZE)
            + object_position[2]
        )
        candiatate_poses = [  ## 点乘（x,z）组合出所有可能的点
            np.array([x, object_position[1], z])
            for x, z in itertools.product(x_bxp, z_bxp)
        ]

        def _down_is_navigable(pt):
            pf = sim.pathfinder

            delta_y = 0.05
            max_steps = int(2 / delta_y)
            step = 0
            is_navigable = pf.is_navigable(pt, 2)
            while not is_navigable:
                pt[1] -= delta_y
                is_navigable = pf.is_navigable(pt)
                step += 1
                if step == max_steps:
                    return False
            return True

        def _get_iou(pt):
            obb = habitat_sim.geo.OBB(obj.aabb)
            if obb.distance(pt) > GOALBBOX_VP_MAX_DIST:
                return -0.5, pt, None

            if not _down_is_navigable(pt):
                return -1.0, pt, None

            pt = np.array(sim.pathfinder.snap_point(pt))
            q = face_object(object_position, pt)

            cov = 0
            sim.agents[0].set_state(AgentState(position=pt, rotation=q))
            for act in [5, 4, 4]:  ## "look_down", "look_up", "look_up"
                obs = sim.step(act)
                cov += compute_frame_coverage(obs, obj.semantic_id)

            return cov, pt, q

        candiatate_poses_ious = [_get_iou(pos) for pos in candiatate_poses]
        best_iou = (
            max(v[0] for v in candiatate_poses_ious)
            if len(candiatate_poses_ious) != 0
            else 0
        )
        if best_iou <= 0.0:
            return []

        view_locations = [
            {
                "agent_state": {
                    "position": pt.tolist(),
                    "rotation": quat_to_coeffs(q).tolist(),
                },
                "iou": iou,
            }
            for iou, pt, q in candiatate_poses_ious
            if iou > FRAME_COV_THRESH
        ]
        view_locations = sorted(view_locations, reverse=True, key=lambda v: v["iou"])

        # # for debugging: shows top-down map of viewpoints.
        # plot_area(
        #     candiatate_poses_ious,
        #     [v["agent_state"]["position"] for v in view_locations],
        #     [object_position],
        #     obj.id,
        # )

        return view_locations

def make_image_goals_for_object(
    sim: Simulator,
    pose_sampler: PoseSampler,
    obj: SemanticObject,
    hfov: float,
    min_object_coverage: float,
    clip_model: CLIP,
    goal_json: Dict,
    save_all_candidates: bool = True,
    save_filtered_candidates: bool = True,
    save_dir = "data/datasets/minavbench/image_goals",
) -> Tuple[List[Dict[str, ndarray]], List[AgentState]]:
    # print(f"\nObject ID: `{obj.id}`. Size: {obj.aabb.sizes}")

    candidate_states = pose_sampler.sample_poses(obj)
    # print(f"{len(candidate_states)} poses found.")

    observations, candidate_states = render_keep_visible(sim, candidate_states, obj)
    # print(f"Rendered: {len(observations)} can see the object.")

    if len(observations) == 0:
        return [], [], [], []

    frame_coverages = compute_frame_coverage(observations, obj.semantic_id)

    if save_all_candidates:
        save_candidate_viewpoint_obs(
            observations,
            [{'fc': fc} for fc in frame_coverages],
            [obj.semantic_id] * len(observations),
            os.path.join(save_dir, f"{sim.curr_scene_name}_unfiltered/{obj.id}"),
        )
    keep_frames = determine_keep_frames(frame_coverages, min_object_coverage)
    observations, candidate_states, frame_coverages = purge_by_keep_frames(
        observations, candidate_states, frame_coverages, keep_frames
    )
    # print(len(observations), "images satisfied the criteria.")
    if len(observations) == 0:
        return [], [], [], []
    
    ## TODO: 再用CLIP计算和category的相似度，过滤掉一些
    object_category = goal_json["object_category"]
    texts = [f"A photo of a {object_category}."]
    rgb_images = [obs["rgb"][:, :, :3] for obs in observations]
    semantic_images = [obs["semantic"] for obs in observations]
    cropped_images = [
        crop_object_using_bbox(rgb_img, semantic_img, obj.semantic_id, keep_ratio=False)  ## NOTE: CLIP没有太好的grounding能力，所以只crop object，不keep ratio
        for rgb_img, semantic_img in zip(rgb_images, semantic_images)
    ]
    _, _, clip_scores_per_text = clip_model.generate(images=rgb_images+cropped_images, texts=texts)
    clip_scores_list = clip_scores_per_text.tolist()[0]
    rgb_clip_scores = clip_scores_list[:len(clip_scores_list)//2]
    cropped_clip_scores = clip_scores_list[len(clip_scores_list)//2:]
    # print("Frame coverages:", frame_coverages)
    # print("CLIP scores:", clip_scores_list)

    if save_filtered_candidates:
        save_candidate_viewpoint_obs(
            observations,
            [{'fc': fc, 's': s, 'cs': cs} for fc, s, cs in zip(frame_coverages, rgb_clip_scores, cropped_clip_scores)],
            [obj.semantic_id] * len(observations),
            os.path.join(save_dir, f"{sim.curr_scene_name}/{obj.id}"),
            save_cropped=True
        )

    image_goals = [
        {
            "position": state.sensor_states['rgb'].position.tolist(),
            "rotation": quaternion_to_list(state.sensor_states['rgb'].rotation), ## TODO: 确认实部虚部是否要换位置，现在这个API是换的
            "frame_coverage": fc,
            "hfov": hfov,
            "image_dimensions": [512, 512],
            "clip_score": s,
            "cropped_clip_score": cs
        }
        for state, fc, s, cs in zip(candidate_states, frame_coverages, rgb_clip_scores, cropped_clip_scores)
    ]
    return (
        observations,
        candidate_states,
        frame_coverages,
        image_goals
    )

# endregion

# region -------------------- 以下是关于language-goal的函数 -------------------- #

def get_goal_image_from_params(sim, img_params, sensor_uuid):
    def _add_sensor(sim, img_params, sensor_uuid: str) -> None:
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = sensor_uuid
        try:
            spec.sensor_type = eval(f"habitat_sim.SensorType.{sensor_uuid.split('_')[0].upper()}")
        except:
            spec.sensor_type = habitat_sim.SensorType.COLOR
        spec.resolution = img_params["image_dimensions"]
        spec.hfov = img_params["hfov"]
        spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sim.add_sensor(spec)

        agent = sim.get_agent(0)
        agent_state = agent.get_state()
        agent.set_state(
            AgentState(
                position=agent_state.position,
                rotation=agent_state.rotation,
                sensor_states={
                    **agent_state.sensor_states,
                    sensor_uuid: SixDOFPose(
                        position=np.array(img_params["position"]),
                        rotation=quat_from_coeffs(img_params["rotation"]),
                    ),
                },
            ),
            infer_sensor_states=False,
        )

    def _remove_sensor(sim, sensor_uuid: str) -> None:
        agent = sim.get_agent(0)
        del sim._sensors[sensor_uuid]
        habitat_sim.bindings.SensorFactory.delete_subtree_sensor(agent.scene_node, sensor_uuid)
        del agent._sensors[sensor_uuid]
        agent.agent_config.sensor_specifications = [
            s
            for s in agent.agent_config.sensor_specifications
            if s.uuid != sensor_uuid
        ]

    _add_sensor(sim, img_params, sensor_uuid)
    sim._sensors[sensor_uuid].draw_observation()
    img = sim._sensors[sensor_uuid].get_observation()
    _remove_sensor(sim, sensor_uuid)
    return img

def load_scene_graph(scene_id, raw):
    if raw: ## from vla_3d
        scene_graph = read_json(glob.glob(f'data/datasets/vla_3d/HM3D/*{scene_id}/*{scene_id}_scene_graph.json')[0])
    else:   ## from ours
        scene_graph = read_json(f'data/datasets/minavbench/scene_graph/{scene_id}.json')
    return scene_graph

def filter_relations(scene_graph, obj_ids):
    """
        TODO
        过滤掉一些关系，如wall、floor、ceiling等无意义的，
        如果某个relation object过多保留size较大的较近的
    """
    def _filter(x):
        meanless_categories = ['wall', 'floor', 'ceiling']
        object_name = x[1]
        is_meanless = any(mc in object_name for mc in meanless_categories)
        return (not is_meanless)

    def _filter_between(x):
        meanless_categories = ['wall', 'floor', 'ceiling']
        object_1_name = x[2]
        object_2_name = x[3]
        two_are_meanless = any(mc in object_1_name for mc in meanless_categories) and any(mc in object_2_name for mc in meanless_categories)
        return (not two_are_meanless) ## 两边的object都是meanless

    relations_to_objs = []
    for obj_id in obj_ids:
        obj_id = obj_id.split('_')[1]
        relations_to_obj = {}
        relations_to_obj_unfiltered = scene_graph[obj_id]["relation"]
        # relations_to_obj_unfiltered["near"] = list(set((x[0], x[1]) for x in relations_to_obj_unfiltered["near"]))
        for relation_name, relation_unfiltered in relations_to_obj_unfiltered.items():
            if relation_name in ["closest", "farthest", "second_closest", "third_closest", "second_farthest","third_farthest"]: ## 这6个跳过
                continue
            if relation_name == "between": ## between有点特殊（A,B,distance)，单独处理，取最近的一对即可
                relation_unfiltered = [(r[0], r[1], scene_graph[r[0]]["raw_label"], scene_graph[r[1]]["raw_label"], r[2]) for r in relation_unfiltered] # (A, B, name_A, name_B, distance) TODO: "raw_label" OR "object_category"?
                relation = list(filter(_filter_between, relation_unfiltered))
                relation = sorted(relation, key=lambda x: x[-1])[:1]
                if len(relation) > 0:
                    relation = [(r[2], r[3]) for r in relation] # [(name_A, name_B), ...]
                    relations_to_obj[relation_name] = relation
                continue

            if relation_name == "near": ## 把closet和near合并到near里，再做下一步处理
                relation_unfiltered.extend(relations_to_obj_unfiltered["closest"])
                relation_unfiltered = list(set((x[0], x[1]) for x in relation_unfiltered))
                # TODO: 其他关系里出现过的同id的，去掉

            ## 剩下的relation统一做处理
            # 1. 按名字筛选
            relation_unfiltered = [(r[0], scene_graph[r[0]]["raw_label"], r[1]) for r in relation_unfiltered] # (id, name, distance)
            relation_filtered = list(filter(_filter, relation_unfiltered))
            # 2. 按距离阈值筛选
            relation = list(filter(lambda x: x[-1]-sum(scene_graph[x[0]]["size"])/6-sum(scene_graph[obj_id]["size"])/6 < 0.5, relation_filtered))

            # 3. 若数量不够，取最近的3个
            if len(relation) == 0:
                relation = sorted(relation_filtered, key=lambda x: x[-1])[:3] ## 3? 5? 是否应该换成距离阈值内？
                
            if len(relation) > 0:
                relation = [r[1] for r in relation] # [name, ...]
                relations_to_obj[relation_name] = relation
                
        relations_to_objs.append(relations_to_obj)
    return relations_to_objs

def get_best_views(images_dir, scene_id, scene_json, scene_graph):
    obj_ids, img_files, cropped_imgs, categories = [], [], [], []

    for obj_id, obj_info in tqdm(scene_json.items(), desc="Getting best views for each object in the scene"):

        No_candidate_views = (len(obj_info["image_goals"]) == 0)
        No_relations = (obj_id.split('_')[1] not in scene_graph)
        if No_candidate_views or No_relations:
            continue

        views = obj_info["image_goals"]
        best_view = max(views, key=lambda x: x["frame_coverage"]*x["clip_score"]*x["cropped_clip_score"]) ## current strategic
        best_view_idx = views.index(best_view)
        img_file = glob.glob(os.path.join(images_dir, scene_id, obj_id, f"{best_view_idx}_*"))[0] ## 少了个scene_id
        image = Image.open(img_file)
        rgb_img = image.crop((0, 0, image.width//3, image.height))
        semantic_img = image.crop((2*image.width//3, 0, image.width, image.height))
        cropped_img = crop_object_using_bbox(np.array(rgb_img), np.array(semantic_img), 255, keep_ratio=True) ## NOTE: 这里需要保证截取的bbox和原始照片一样比例（1：1），否则给VLM后resize会导致object变形

        obj_ids.append(obj_id)
        img_files.append(img_file)
        cropped_imgs.append(cropped_img)
        categories.append(obj_info["object_category"])
    
    return obj_ids, img_files, cropped_imgs, categories

def make_language_goal_for_object_online(sim, obj, obj_info, scene_graph, vlm, gpt):
    if len(obj_info["image_goals"]) == 0:
        return []
    # 1. 得到物体类别
    object_category = obj_info["object_category"]
    
    # 2. 得到最佳图片view
    img_params = obj_info["image_goals"][0] ## HACK: 暂时取第一个，后面再换成iou最高的？CLIP score最高的？
    img_params = max(obj_info["image_goals"], key=lambda x: x["frame_coverage"])
    rgb_img = get_goal_image_from_params(sim, img_params, "rgb_sensor")[:, :, :3] ## RGBA -> RGB
    # color_img = get_goal_image_from_params(sim, img_params, "color_sensor")
    semantic_img = get_goal_image_from_params(sim, img_params, "semantic_sensor")
    cropped_img = crop_object_using_bbox(rgb_img, semantic_img, obj.semantic_id)
    size = (224, 224)
    img = np.concatenate((resize_image(rgb_img,size), resize_image(cropped_img,size), resize_image(extract_object_mask(semantic_img, obj.semantic_id),size)), axis=1)
    
    # # 3. 给BLIP-2得到object的属性（color、shape、size、material）,用QA
    prompts = [
        # "What color is the {}?".format(object_category),
        # "What is the color of {}?".format(object_category),
        # "What shape is the {}?".format(object_category),
        # "What is the shape of {}?".format(object_category),
        # "What is the texture of {}?".format(object_category),
        # "What material is the {} made of?".format(object_category),
        # "What is the material of {}?".format(object_category),
        "What is the color, shape, structure and material of the {}?".format(object_category), ## better
        "Describe the {} about color, shape, structure and material?".format(object_category)
        # "How would you describe the {}?".format(object_category)
    ]
    # a_img, qa_img = vlm.qa_on_images([rgb_img]*len(prompts), prompts)
    a_cropped_img, qa_cropped_img = vlm.generate([cropped_img]*len(prompts), prompts)
    # caption_cropped_img = vlm.caption_images([cropped_img])[1]
    vlm_output = {
        # "qa_img": qa_img,
        "qa_cropped_img": qa_cropped_img,
        # "caption_cropped_img": caption_cropped_img
    }
    # texts = [f'opt-{object_category}: color | material | cssm | shape and struct', 'C: '+' | '.join(a_cropped_img)] ## BLIP-2
    texts = [f'1. {a_cropped_img[0]}', f'2. {a_cropped_img[1]}']
    img = append_text_to_image(img, texts)
    write_image(f"tmp/visualization/{scene_id}_lang/{obj.id}_{vlm.type}.png", img)
    print(vlm_output)
    # TODO: 6张图（3个视角，每个视角原图+cropped），计算CLIP score，取最大的。或者就留多个？

    # # 4. 从VLA-3D里获取scene_graph
    # obj_id = obj.semantic_id
    # region_id = obj.region.id.split('_')[-1]
    # relation_to_obj = scene_graph[str(obj_id)]["relation"]
    # relation_to_obj = filter_relation(sim, relation_to_obj)

    # 5. 给GPT得到language description
    prompt = '' ## TODO: 参考sceneverse和goat
    language_description = 'vlm_output'
    
    return language_description

def make_language_goal_for_objects(goal_images_dir, scene_id, scene_json, scene_graph, gmini, gpt):
    # 1. 获取最佳views
    obj_ids, img_files, best_view_imgs, categories = get_best_views(goal_images_dir, scene_id, scene_json, scene_graph)

    # # 2. 给VLM得到object的属性（color、shape、size、material）,用QA
    prompts = ["What is the color, shape, structure and material of the {}? Don't give ambiguous answers, just focus on the main points. Keep the output short? You should use Color:,Shape:,Structure:,Material: to answer.".format(cat) for cat in categories]
    if not os.path.exists(f"tmp/gemini/{scene_id}.json"):
        vlm_outputs= gmini.generate(best_view_imgs, prompts)
        # vlm_outputs = [scene_json[obj_id]["attribute"] for obj_id in obj_ids]
        # texts = [f'1. {a_cropped_img[0]}', f'2. {a_cropped_img[1]}']
        with open('tmp/gemini/{}.json'.format(scene_id), 'w') as f:
            json.dump(vlm_outputs,f)
    else:
        with open('tmp/gemini/{}.json'.format(scene_id), 'r') as f:
            vlm_outputs=json.load(f)
    # for i in range(len(vlm_outputs)):
    #     for j in imgs:
    #         if obj_ids[i] in j:
    #             img=np.asarray(Image.open(j))
    #             img = append_text_to_image(img, vlm_outputs[i])
    #             write_image(f"tmp/views/{scene_id}_lang/{obj_ids[i]}_gmini.png", img)

    # 3. TODO: 处理scene_graph
    relations_to_objects = filter_relations(scene_graph, obj_ids)

    # # 4. 给GPT得到language description
    prompt_format = """Target Object: {category}.
    Intrinsic Properties: "{caption}".
    Extrinsic Properties: {relation_json}.
    """
    gpt_outputs = []
    for category, caption, relation in tqdm(zip(categories, vlm_outputs, relations_to_objects), total=len(categories), desc="Generating language descriptions"):
        prompt = prompt_format.format(category=category, caption=caption, relation_json=relation)
        gpt_output = gpt.generate(prompt, model='gpt-4o-mini', g4f=True, with_fewshot=True)
        gpt_outputs.append(gpt_output)

    # vlm_outputs = ["Caption, Caption, Caption"] * len(obj_ids)
    # gpt_outputs = ["Language Description, Language Description, Language Description"] * len(obj_ids)

    # 5. 可视化+保存
    for obj_id, img_file, caption, relation, lang_desc in tqdm(zip(obj_ids, img_files, vlm_outputs, relations_to_objects, gpt_outputs), total=len(obj_ids), desc="Saving"):
        texts = [f'Semantic: {caption}', f'Spatial: {relation}', f'Desc: {lang_desc}']
        img = Image.open(img_file)
        # img = img.crop((0, 0, img.width//3, img.height))
        img = append_text_to_image(np.array(img), texts)

        file_name = f"{obj_id}_{os.path.basename(img_file)}"
        write_image(f"{goal_images_dir}/{scene_id}_lang/{file_name}", img)

        scene_json[obj_id]["attribute"] = caption
        scene_json[obj_id]["lang_desc"] = lang_desc

    return scene_json
# endregion

# region -------------------- 以下是关于audio-goal的函数 -------------------- #

def get_possible_audios_for_categories(categories, gpt, num_per_query=5):
    category_audio_mapping = dict()
    for i in range(0, len(categories), num_per_query):
        categories_batch = categories[i: i+num_per_query]
        prompt = '\n'.join([f"{j+1}. {obj}" for j, obj in enumerate(categories_batch)])
        gpt_output = gpt.generate(prompt, model='gpt-4o', g4f=True, with_fewshot=True)
        lines = gpt_output.split('\n')
        for obj, line in zip(categories_batch, lines):
            try:
                candidate_audios = eval(line.split(': ')[-1])
            except:
                candidate_audios = []
            category_audio_mapping[obj] = candidate_audios
    return category_audio_mapping

def search_and_retreive_audios(bert, category_audiokeyword_mapping, top_k=30, max_save_num=5, save_dir="tmp/audio"):
    def search_on_freesound(keywords, top_k=30):
        top_k_sounds = []
        ## API文档：https://freesound.org/docs/api/resources_apiv2.html#examples
        fields="id,name,tags,description,type,duration,url,pack,download"
        # result_pager = client.text_search(query=keywords, fields=fields, filter="duration:[0 TO 30] type:wav", sort="score", group_by_pack=1) # ground_by_pack表示只返回pack中的一个音频，如Blanket Movement这个pack中有多个音频，name、description都一致
        result_pager = client.text_search(query=keywords, fields=fields, filter="duration:[0 TO 30] type:wav", sort="score")
        while True:
            top_k_sounds.extend([sound for sound in result_pager])
            if not result_pager.next or len(top_k_sounds) >= top_k:
                break
            result_pager = result_pager.next_page()
        for sound in top_k_sounds:
            if sound.pack is None:
                sound.name = '.'.join(sound.name.split('.')[:-1]) if 'wav' in sound.name else sound.name
            else:
                # name里包含了"数字"，或者"数字_数字", "数字.数字"等情况，就去掉
                sound.name = re.sub(r'\b\d+(_\d+)*(\.\d+)*\b', '', sound.name)
            sound.name = sound.name.strip()
                
        return top_k_sounds[:top_k]

    ## Authentification
    client_id = "ydhAB1pm8EEJmX1IEYix"
    client_secret = "eJFHNELsUgY2xrRXb5GG8uRxJxsVeAeQh8oDZBTl"
    oauth = OAuth2Session(client_id)
    authorization_url, state = oauth.authorization_url("https://freesound.org/apiv2/oauth2/authorize/")
    print(f"Please go to {authorization_url} and authorize access.")
    try: 
        oauth_token = oauth.fetch_token(
            "https://freesound.org/apiv2/oauth2/access_token/",
            '9Xa9v9qQ8ljLcavaMYMccngAVUHxdP',
            client_secret=client_secret,
        )
    except:
        authorization_code = input("Please enter the authorization code:")
        oauth_token = oauth.fetch_token(
            "https://freesound.org/apiv2/oauth2/access_token/",
            authorization_code,
            client_secret=client_secret,
        )
    client = freesound.FreesoundClient()
    client.set_token(oauth_token["access_token"],"oauth") # Oauth2 authentication
    # client.session = LimiterSession(per_minute=59)

    category_existing = [os.path.exists(os.path.join(save_dir, category)) for category in category_audiokeyword_mapping]
    ## Search and save
    category_audio_mapping = {category: dict() for category in category_audiokeyword_mapping}
    try:
        for category, keywords_list in tqdm(category_audiokeyword_mapping.items(), desc="Searching audios"):
            idx = list(category_audiokeyword_mapping).index(category)
            if idx < 85:
                continue
            # if category_existing[idx] and category_existing[idx+1]:
            #     continue
            os.makedirs(os.path.join(save_dir, category), exist_ok=True)
            for keywords, score in keywords_list:
                # 在freesound上搜索所有结果
                all_sounds = search_on_freesound(keywords, top_k)
                # 计算name、description和keywords的相似度
                name_similarity, _ = bert.calculate_similarities(keywords, [sound.name for sound in all_sounds])
                desc_similarity, _ = bert.calculate_similarities(keywords, [sound.description for sound in all_sounds])
                sounds = sorted(zip(name_similarity, desc_similarity, all_sounds), key=lambda x: x[0]+x[1], reverse=True)
                sounds_info = []
                # 保存高相似度结果
                for i, (name_sim, desc_sim, sound) in enumerate(sounds[:max_save_num]):
                    if float(name_sim + desc_sim) / 2 < 0.5: ## 和keywords的相似度低于0.5就不要
                        break
                    print(sound.name)
                    sound_info = sound.as_dict()
                    sound_info['bert_similarity'] = [float(name_sim), float(desc_sim)]
                    sounds_info.append(sound_info)
                    if not os.path.exists(os.path.join(save_dir, category, f"{sound.id}_{sound.name}.wav")):
                        sound.retrieve(os.path.join(save_dir, category), f"{sound.id}_{sound.name}.wav")
                
                category_audio_mapping[category][keywords] = sounds_info
    except Exception as e:
        print(e)
    finally:
        write_json(f"{save_dir}/category_to_audios_mapping.json", category_audio_mapping)

def search_and_retreive_audios_from_audioset(save_dir):
    # read pkl file
    with open('data/datasets/minavbench/audio/audiokeyword_embeddings.pkl', 'rb') as f:
        keyword_embeddings = pickle.load(f)
    with open('data/datasets/minavbench/audio/audiosetlabel_embeddings.pkl', 'rb') as f:
        audioset_label_embeddings = pickle.load(f)
    import torch.nn.functional as F
    import torch

    audiokeyword_to_audiosetlabel_mapping = {}
    audioset_label_embeddings_tensor = torch.tensor([embedding.flatten() for embedding in audioset_label_embeddings.values()], device="cuda")
    for keyword, audio_embedding in tqdm(keyword_embeddings.items()):
        max_similarity = -1
        best_label = None

        audio_embedding_tensor = torch.tensor(audio_embedding.flatten(), device="cuda").unsqueeze(0)
        similarities = F.cosine_similarity(audio_embedding_tensor, audioset_label_embeddings_tensor, dim=1)
        max_similarity, best_label_idx = torch.max(similarities, dim=0)
        best_label = list(audioset_label_embeddings.keys())[best_label_idx.item()]
        audiokeyword_to_audiosetlabel_mapping[keyword] = (best_label, max_similarity.item())

    # Save the mapping to a file
    with open(os.path.join(save_dir, "audiokeyword_to_audiosetlabel_mapping.json"), "w") as f:
        json.dump(audiokeyword_to_audiosetlabel_mapping, f)

# endregion

def statistics(sim, annotations):
    # Calculate statistics from the annotations
    stats = dict()
    stats['missing_object_goal'] = []
    stats['missing_image_goal'] = []
    stats['missing_language_goal'] = []
    stats['missing_audio_goal'] = []

    for obj_id, anno in annotations.items():
        if anno['object_goal']: ## 只统计goat 300+ categories
            if anno['image_goal'] is None:
                stats['missing_image_goal'].append(obj_id)
                observe_obj_from_four_direction(sim, target_obj_id=int(obj_id.split('_')[-1]))
            if anno['language_goal'] is None:
                stats['missing_language_goal'].append(obj_id)
            if anno['audio_goal'] is None:
                stats['missing_audio_goal'].append(obj_id)

    print(f"Statistics: {len(annotations)} objects" + "".join([f" | {len(stats[key])} {key}" for key in stats]))
    for key in stats:
        print(f"{key}({len(stats[key])}/{len(annotations)}): {stats[key]}")

    stats["num_objects"] = len(annotations)
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlm_type", type=str, default="None")
    parser.add_argument("--goal", type=str, default="image", choices=["image", "lang", "audio"])
    parser.add_argument("--hfov", type=float, default=90.0)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val_seen"])
    parser.add_argument("--num_processes", type=int, default=1)
    args = parser.parse_args()
    
    #忽略场景
    ignore=['zepmXAdrpjR', 'nS8T59Aw3sf', 'ggNAcMh8JPT', 'bB6nKqfsb1z', 'NtnvZSMK3en']
    scene_dataset_config = 'data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json'
    scene_ids = [file.split('.')[0]  for file in os.listdir(f'data/datasets/goat_bench/v1/{args.split}/content') if file.split('.')[0] not in ignore]
    config_file = 'config/tasks/annotation.yaml'
    category_mapping = read_json("data/datasets/minavbench/metadata/category_mapping.json")
    category_mapping = {k: v['goat_category'] for k, v in category_mapping.items()}
    # process(args, scene_dataset_config, scene_ids, config_file, category_mapping, rank=0)
    num_processes = args.num_processes
    processes = []

    for rank in range(num_processes):
        # 将 scene_ids 分配给不同的进程
        chunk_size = len(scene_ids) // num_processes
        start = rank * chunk_size
        end = (rank + 1) * chunk_size if rank != num_processes - 1 else len(scene_ids)
        scene_ids_chunk = scene_ids[start:end]
        gpu_id = rank % torch.cuda.device_count()
        p = Process(target=process, args=(args, scene_dataset_config, scene_ids_chunk, config_file, category_mapping, gpu_id))
        processes.append(p)
        p.start()

    # 等待
    for p in processes:
        p.join()


def process(args,scene_dataset_config, scene_ids,config_file,category_mapping,rank=0,api_key="sk-fyb7QPxTctMrJ96QWCxi0k104lyI8GMEjl5aueYprWel1aZG"):
    goal, hfov = args.goal, args.hfov
    args.vlm_type = None if goal!='lang' else args.vlm_type
    if args.vlm_type == "blip_flan":
        vlm = BlipCaptioner(checkpoint_local='/mnt/cephfs/dataset/fanjugang/ckpt/blip2-flan-t5-xl', precision='torch.float16')
    elif args.vlm_type == "blip_opt":
        vlm = BlipCaptioner(checkpoint_local='/mnt/cephfs/dataset/fanjugang/ckpt/blip2-opt-2.7b', precision='torch.float16')
    elif args.vlm_type == "blip_all":
        vlm_opt = BlipCaptioner(checkpoint_local='/mnt/cephfs/dataset/fanjugang/ckpt/blip2-opt-2.7b', precision='torch.float16', device=f'cuda:{rank}')
        vlm_flan = BlipCaptioner(checkpoint_local='/mnt/cephfs/dataset/fanjugang/ckpt/blip2-flan-t5-xl', precision='torch.float16', device=f'cuda:{rank}')
    elif args.vlm_type == "llava_7b":
        vlm = LLavaCaptioner(checkpoint_local='/mnt/cephfs/dataset/fanjugang/ckpt/llava-1.5-7b-hf', device='auto') # auto
    else:
        vlm = None
    # gpt = GPT(model_name='gpt-4o', max_tokens=200, temperature=0.5, api_key=None,  attempts=5)
    # vlm, clip, gpt = None, None, None

    start = time.time()
    # scene_ids = ["HkseAnWCgqk"] # HkseAnWCgqk, vLpv2VX547B, qk9eeNeR4vw

    if goal == 'image':
        clip = CLIP(device=f"cuda:{rank}") 
        for scene_id in tqdm(scene_ids):
            config = make_cfg(config_file, scene_id)
            sim = initialize_sim(scene_id, config, scene_dataset_config) ## 与scene有关，与episode无关，故用sim不用env
            objects = [o for o in sim.semantic_scene.objects][1:]
            objects = [o for o in objects if o.id.split("_")[0] in category_mapping] ## 过滤掉不在goat category里的object
            # frame_cov_thresh_line = (0.0232, 0.02)
            
            pose_sampler = PoseSampler(
                sim=sim, r_min=0.5, r_max=2.0, r_step=0.5,
                rot_deg_delta=10.0, h_min=0.8, h_max=1.5, ### 1.4 
                sample_lookat_deg_delta=5.0, ### 5.0
            )

            scene_json = dict()
            for obj in objects:
                goal_json = dict()
                goal_json["object_id"] = obj.id
                goal_json["object_category"] = category_mapping[obj.id.split("_")[0]]
                goal_json["position"] = obj.aabb.center.tolist()
                goal_json["viewpoints"] = make_viewpoints_for_object(sim, obj)
                o, cs, fc, image_goals = make_image_goals_for_object(  ## 获取goal_images
                    sim, pose_sampler, obj, hfov, min_object_coverage=0.05, ### 0.1
                    save_all_candidates=False, save_filtered_candidates=True, clip_model=clip, goal_json=goal_json
                )
                goal_json["image_goals"] = image_goals
                # goal_json["language_goals"] = make_language_goal_for_object_online(sim, obj, goal_json, scene_graph=None, vlm, gpt)
                scene_json[obj.id] = goal_json
            
                # print(f"Saving goals and sensor params to file data/datasets/minavbench/scene_annotations/{scene_id}.json.gz")
            with gzip.open(f"data/datasets/minavbench/scene_annotations/{scene_id}.json.gz", 'wt', encoding='utf-8') as f:
                json.dump(scene_json, f, indent=4)
                
            sim.close()
        
    elif goal == 'lang':
        gpt = GPT(model_name='gpt-4o-mini', max_tokens=200, temperature=0.5, api_key='sk-SJ74i4hEpIwbiIImAmk9kBTi9nM7RFwHYKS2DBeIv1nyYbov',  attempts=5, prompt_util=LanguageGoalPrompt())
        gmini=GMINI(api_key=api_key)
        for scene_id in tqdm(scene_ids):
            # objects = list({category_mapping[obj.id.split("_")[0]]: obj for obj in objects}.values())  ## 每类object只保留一个
            goal_images_dir = "data/datasets/minavbench/image_goals"
            os.makedirs(f"{goal_images_dir}/{scene_id}_lang", exist_ok=True)
            scene_graph = load_scene_graph(scene_id, raw=False)
            scene_json = read_json_gz(f'data/datasets/minavbench/scene_annotations/{scene_id}.json.gz')
            scene_json = make_language_goal_for_objects(goal_images_dir, scene_id, scene_json, scene_graph, gmini, gpt)
            for object_id in scene_json:
                if "lang_desc" not in scene_json[object_id]:
                    scene_json[object_id]["lang_desc"] = ""
                    scene_json[object_id]["attribute"] = ""
                else:
                    scene_json[object_id]["attribute"] = scene_json[object_id]["attribute"].split("ASSISTANT: ")[-1]
            with gzip.open(f"data/datasets/minavbench/scene_annotations/{scene_id}_lang.json.gz", 'wt', encoding='utf-8') as f:
                json.dump(scene_json, f, indent=4)
            # print(f'Annotatd language description for {scene_id} !')

    elif goal == 'audio':
        bert = Bert('ckpt/bert-base-uncased') if goal=='audio' else None
        gpt = GPT(model_name='gpt-4o', max_tokens=200, temperature=0.5, api_key=None,  attempts=5, prompt_util=AudioGoalPrompt())

        categories = list(category_mapping.values())
        num_per_query = 20

        # 1. prompt gpt to get possible audios(keywords) for each category
        category_audiokeyword_mapping = get_possible_audios_for_categories(categories, gpt, num_per_query)
        write_json('data/datasets/minavbench/metadata/category_to_audiokeyword_mapping.json', category_audiokeyword_mapping)

        # 2. search audio files for each keyword on freesound
        category_audiokeyword_mapping = read_json('data/datasets/minavbench/metadata/category_to_audiokeyword_mapping.json')
        search_and_retreive_audios(bert, category_audiokeyword_mapping, top_k=30, max_save_num=5, save_dir="data/datasets/minavbench/audio")
        # search_and_retreive_audios_from_audioset(save_dir="data/datasets/minavbench/audio")

    end_time = time.time()
    print(f"Time cost for {len(scene_ids)} scenes: {(end_time - start) / 60:.2f} minutes.")

if __name__ == "__main__":
    main()
        
# agent = sim.agents[0]
# rgb_sensor = sim.agents[0]._sensors['rgb']
# 快速goal：执行动作后的图片Image.fromarray(observations_to_image(obs, dict())).save("tmp/current_observation.png")