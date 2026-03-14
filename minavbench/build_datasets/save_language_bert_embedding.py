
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


model_name = "bert-base-uncased"  # 其他选项：bert-large-uncased, bert-base-chinese 等
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)



for path in tqdm(paths):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        # 读取 JSON 数据
        data = json.load(f)

    language={}
    for episode in data['episodes']:
    # data[]
        scene_id = episode['scene_id'].split('/')[-1].split('.')[0]
        text = episode['instruction']
        obj = episode['objs'][-1]
        if obj['modality'] == 'language':
            obj_id = obj['object_id']
            goal_state = obj['modality_info']
            inputs = tokenizer(
                goal_state, 
                return_tensors="pt",       # 返回 PyTorch 张量
                padding=True,              # 自动填充到相同长度
                truncation=True,           # 截断到模型最大长度（通常512）
                add_special_tokens=True    # 添加 [CLS] 和 [SEP] 标记
            )
            with torch.no_grad():
                outputs = model(**inputs)
            text_features=outputs.pooler_output
            language[obj_id]=text_features.cpu().numpy()

    with open(f"data/minav-assets/cache/language/{split}ing_embedding/{scene_id}.pkl", "wb") as f:
        pickle.dump(language, f)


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