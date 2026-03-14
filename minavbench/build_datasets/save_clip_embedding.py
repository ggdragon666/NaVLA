
from transformers import CLIPModel, BertModel, BertTokenizer, CLIPProcessor
import clip
import torch
from PIL import Image
import glob
import gzip
import json
import os
import pickle
from tqdm import tqdm
split='val'
paths= glob.glob(f'/share/home/tanmingkui_yangyifan/lch/NaVLA/data/datasets/diff_bench/{split}/content/*.json.gz')
model, preprocess = clip.load("RN50")


for path in tqdm(paths):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        # 读取 JSON 数据
        data = json.load(f)

    images={}
    for episode in data['episodes']:
    # data[]
        scene_id = episode['scene_id'].split('/')[-1].split('.')[0]
        text = episode['instruction']
        for obj in episode['objs']:
            if obj['modality'] == 'image':
                obj_id = obj['object_id']
                goal_state = obj['modality_info'][0]
                search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
                image = glob.glob(f'data/datasets/minavbench/goal_images/{scene_id}/{obj_id}/*{search_txt}.png')[0]
                img = Image.open(image)
                rgb_observations = preprocess(img)
                with torch.no_grad():
                    image_features= model.visual(torch.unsqueeze(rgb_observations,0))
                images[obj_id]=image_features.cpu().numpy()

    with open(f"data/minav-assets/cache/image/{split}ing_embedding/{scene_id}.pkl", "wb") as f:
        pickle.dump(images, f)


    # # 加载 CLIP 模

    # tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    # model = BertModel.from_pretrained('bert-base-uncased')

    # # 添加特殊 token "<image>"
    # special_token = "<image>"
    # if special_token not in tokenizer.vocab:
    #     tokenizer.add_tokens([special_token])

    # # 加载 BERT 模型，并扩展词表
    # model.resize_token_embeddings(len(tokenizer))

    # # 进入评估模式
    # model.eval()

    # # Tokenize 文本
    # inputs = tokenizer(text, return_tensors='pt')

    # # 提取词嵌入（仅 word embedding，不经过 Transformer）
    # with torch.no_grad():
    #     token_embeddings = model.embeddings.word_embeddings(inputs["input_ids"])

    # # 打印 embedding 形状
    # print(token_embeddings.shape)  # (batch_size, sequence_length, embedding_dim)
    # # image = preprocess(Image.open("minavbench/third_party/minav-bench/a.png")).unsqueeze(0).to("cuda")


    # # print("压缩后的文本 token:", text_tokens.shape)
    # # print("压缩后的图像 token:", image_tokens.shape)