import json
import gzip
import glob
from torchtext.vocab import build_vocab_from_iterator



with gzip.open('/mnt/cephfs/home/lichanghao/project/NaVLA/dataset/R2R_VLNCE_v1-3/train/train.json.gz', "rt", encoding="utf-8") as f:
    # 读取 JSON 数据
    a = json.load(f)

def tokenize(sentence):
    return sentence.lower().split()  # 转小写并分词

paths=glob.glob('/mnt/cephfs/home/lichanghao/project/NaVLA/minavbench/data/datasets/diff_bench/train/content/*.json.gz')
corpus=[]
for path in paths:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
        for episode in data['episodes']:     
            corpus.append(episode['instruction'])

# 预处理整个语料库
tokenized_corpus = [tokenize(sentence) for sentence in corpus]
# print(tokenized_corpus)

# 词汇表生成器
def yield_tokens(data):
    for sentence in data:
        yield sentence

# 定义特殊 token
special_tokens = ["<pad>", "<unk>"]

# 构建 vocab（最小词频设为1）
vocab = build_vocab_from_iterator(yield_tokens(tokenized_corpus), min_freq=1, specials=special_tokens)
vocab.set_default_index(vocab["<unk>"])  # 设置默认索引（避免 OOV）

print("Vocab size:", len(vocab))

# 词表信息
word_list = vocab.get_itos()  # 词汇列表
word2idx_dict = {word: idx for idx, word in enumerate(word_list)}  # 单词到索引
stoi = vocab.get_stoi()  # string to index（和 word2idx_dict 一样）
itos = vocab.get_itos()  # index to string
num_vocab = len(vocab)  # 词汇表大小

# UNK_INDEX 和 PAD_INDEX
UNK_INDEX = vocab["<unk>"]
PAD_INDEX = vocab["<pad>"]

# 打印结果
print("word_list:", word_list)
print("word2idx_dict:", word2idx_dict)
print("stoi:", stoi)
print("itos:", itos)
print("num_vocab:", num_vocab)
print("UNK_INDEX:", UNK_INDEX)
print("PAD_INDEX:", PAD_INDEX)


def text_to_indices(text, vocab):
    tokens = tokenize(text)
    return [vocab[token] for token in tokens]

for path in paths:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    for idx, episode in enumerate(data['episodes']):    
        text=data['episodes'][idx]['instruction'] 
        data['episodes'][idx]['instruction'] = {}
        data['episodes'][idx]['instruction']['instruction_text']=text
        data['episodes'][idx]['instruction']['instruction_tokens']=text_to_indices(text, vocab)
        
        data['instruction_vocab'] = {'word_list':word_list,'word2idx_dict':word2idx_dict,'stoi':stoi,'itos':itos,'num_vocab':num_vocab,'UNK_INDEX':UNK_INDEX,'PAD_INDEX':PAD_INDEX}

    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(data, f)