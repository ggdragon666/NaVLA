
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

    objects={}
    for episode in data['episodes']:
        scene_id = episode['scene_id'].split('/')[-1].split('.')[0]
        text = episode['instruction']
        obj = episode['objs'][-1]
        if obj['modality'] == 'object':
            obj_id = obj['object_id']
            goal_state = obj['modality_info']
            text_inputs = clip.tokenize(goal_state)
            with torch.no_grad():
                text_features = model.encode_text(text_inputs)
            
            objects[obj_id]=text_features.cpu().numpy()

    with open(f"data/minav-assets/cache/object/{split}ing_embedding/{scene_id}.pkl", "wb") as f:
        pickle.dump(objects, f)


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