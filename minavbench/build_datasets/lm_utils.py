import os
import time
import torch
import openai
import pickle
import torch.distributed.elastic.multiprocessing.errors as dist_elastic_errors
import torch.nn.functional as F
from PIL import Image
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_fixed
from io import BytesIO
from tqdm import tqdm
import base64
import random
class CLIP:
    def __init__(self, checkpoint='ckpt/clip-vit-large-patch14-336', precision='torch.float', device='cuda', batch_size=64):
        from transformers import CLIPProcessor, CLIPModel
        self.checkpoint = checkpoint
        self.precision = precision
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size

        self.model = CLIPModel.from_pretrained(checkpoint, torch_dtype=eval(precision)).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(checkpoint)
    
    @torch.no_grad()
    def generate(self, images, texts):
        all_outputs = []
        all_probs_images = []
        all_probs_texts = []

        for i in range(0, len(images), self.batch_size):
            batch_images = images[i: i+self.batch_size]
            inputs = self.processor(text=texts, images=batch_images, return_tensors="pt", padding=True).to(self.device)
            outputs = self.model(**inputs)
            logist_per_image = outputs.logits_per_image ## 每张图片对应每个文本的相似度 [N_images, N_texts]
            logist_per_text = outputs.logits_per_text   ## 每个文本对应每张图片的相似度 [N_texts, N_images]
            probs_images = logist_per_image.softmax(dim=1)
            probs_texts = logist_per_text.softmax(dim=1)
            all_outputs.append(outputs)
            all_probs_images.append(probs_images)
            all_probs_texts.append(probs_texts)
            # torch.cuda.empty_cache()

        # Concatenate all batches
        all_outputs = torch.cat([output.logits_per_image for output in all_outputs], dim=0)
        all_probs_images = torch.cat(all_probs_images, dim=0)
        all_probs_texts = torch.cat(all_probs_texts, dim=1)
        return all_outputs, all_probs_images, all_probs_texts

    def get_similarity_scores(self, outputs):
        logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
        probs = logits_per_image.softmax(dim=1)  # we can take the softmax to get the label probabilities
        values, indices = logits_per_image.squeeze().topk(3)
        return logits_per_image, probs, values, indices
    
class Bert:
    def __init__(self, checkpoint='bert-base-uncased', device="cuda"):
        from transformers import BertTokenizer, BertModel
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint) # 大于512的文本会被截断
        self.model = BertModel.from_pretrained(checkpoint).to(device)
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        # self.embedding_cache = {}

    def get_bert_embedding(self, text):
        # if text in self.embedding_cache:
        #     return self.embedding_cache[text]
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        embedding = outputs.last_hidden_state.mean(dim=1)
        # self.embedding_cache[text] = embedding
        return embedding

    def calculate_similarities(self, text_A, text_list_B=None, embeddings_file=None):
        assert text_list_B is not None or embeddings_file is not None, "Either text_list_B or embeddings_file must be provided"
        if embeddings_file:
            text_B_embeddings_dict = self.load_embeddings(embeddings_file)
            text_list_B = list(text_B_embeddings_dict.keys())
            embedding_list_B = [torch.tensor(embedding, device=self.device) for embedding in text_B_embeddings_dict.values()]
        else:
            embedding_list_B = [self.get_bert_embedding(text_B) for text_B in text_list_B]

        embedding_text_A = self.get_bert_embedding(text_A)

        similarities = [F.cosine_similarity(embedding_text_A, embedding_text_B) for embedding_text_B in embedding_list_B]
        return similarities, text_list_B
    
    def search_most_similar(self, text_query, texts_reference=None, embeddings_file_reference=None, top_k=5):
        similarities, text_list_B = self.calculate_similarities(text_query, texts_reference, embeddings_file_reference)
        sorted_indices = torch.argsort(torch.tensor(similarities), descending=True)
        top_k_indices = sorted_indices[:top_k]
        return [(text_list_B[i], similarities[i]) for i in top_k_indices]

    def save_embeddings(self, text_list_B, save_path=None):
        text_B_embeddings_dict = {}
        for text_B in text_list_B:
            text_B_embedding = self.get_bert_embedding(text_B)
            text_B_embeddings_dict[text_B] = text_B_embedding
        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(text_B_embeddings_dict, f)
        return text_B_embeddings_dict

    def load_embeddings(self, load_path='text_B_embeddings.pkl'):
        with open(load_path, 'rb') as f:
            return pickle.load(f)

class BlipCaptioner:
    def __init__(self, checkpoint_local, precision='torch.float16', device='cuda', batch_size=32, max_tokens=30):
        from transformers import Blip2Processor, Blip2ForConditionalGeneration
        self.checkpoint_local = checkpoint_local
        self.checkpoint = checkpoint_local if os.path.exists(checkpoint_local) else 'Salesforce/blip2-opt-2.7b'
        self.precision = precision
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        revision = "51572668da0eb669e01a189dc22abe6088589a24" if 'opt' in self.checkpoint else "e5025a34e3e769e72e2aab7f7bfd00bc84d5fd77" ## 报错【Exception: data did not match any variant of untagged enum ModelWrapper at line 277156 column 3】之类的回退版本
        self.processor = Blip2Processor.from_pretrained(self.checkpoint, revision=revision)
        self.model = Blip2ForConditionalGeneration.from_pretrained(self.checkpoint, torch_dtype=eval(self.precision)).to(self.device)
        
        if not os.path.exists(checkpoint_local):
            self.processor.save_pretrained(checkpoint_local)
            self.model.save_pretrained(checkpoint_local)

    @property
    def type(self):
        llm_type = ''.join(self.checkpoint.split('/')[-1].split('-')[1:])
        precision_mapping = {'torch.float16': 'fp16', 'torch.float32': 'fp32', 'torch.bfloat16': 'bf16'}
        precison = precision_mapping[self.precision]
        type = f'{llm_type}_{precison}'
        return type
    
    def make_prompt(self, texts):
        prompts = []
        for text in texts:
            prompt_template = "Question: {text} Answer:"
            prompts.append(prompt_template.format(text=text))
        return prompts
    
    def caption_images(self, images, max_tokens=None):
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device, eval(self.precision))
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_tokens if max_tokens else self.max_tokens)
        generated_texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        answers = [text.strip() for text in generated_texts]
        caption = [f'Caption: {answer}' for answer in answers]
        return answers, caption
    
    def qa_on_images(self, images, texts, max_tokens=None):
        assert len(images) == len(texts), "Number of images and texts must be the same"
        prompts = self.make_prompt(texts)
        inputs = self.processor(images=images, text=prompts, return_tensors="pt", padding=True).to(self.device, eval(self.precision))
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_tokens if max_tokens else self.max_tokens)
        generated_texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        answers = [text.strip() for text in generated_texts]
        qa = [f'{prompt} {answer}' for prompt, answer in zip(prompts, answers)]
        return answers, qa

    @torch.no_grad()
    def generate(self, images, texts=[], max_tokens=None):
        all_answers = []
        all_qas = []

        for i in range(0, len(images), self.batch_size):
            batch_images = images[i: i+self.batch_size]
            batch_texts = texts[i: i+self.batch_size] if texts else []
            if batch_texts:
                answers, qas = self.qa_on_images(batch_images, batch_texts, max_tokens)
                all_answers.extend(answers)
                all_qas.extend(qas)
            else:
                answers, captions = self.caption_images(batch_images, max_tokens)
                all_answers.extend(answers)
                all_qas.extend(captions)

        return all_answers, all_qas

class LLavaCaptioner:
    def __init__(self, checkpoint_local, precision='torch.float16', device='cuda', batch_size=16, max_tokens=40):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        self.checkpoint_local = checkpoint_local
        self.checkpoint = checkpoint_local if os.path.exists(checkpoint_local) else 'llava-hf/llava-1.5-7b-hf'
        self.precision = precision
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        self.max_tokens = max_tokens

        revision = "a272c74b2481d8aff3aa6fc2c4bf891fe57334fb"
        self.processor = AutoProcessor.from_pretrained(self.checkpoint, revision=revision)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.checkpoint, 
            torch_dtype=torch.float16,
            device_map="auto" if self.device == 'auto' else None
            # low_cpu_mem_usage=True
        )
        if self.device != 'auto':
            self.model = self.model.to(self.device)

        if not os.path.exists(checkpoint_local):
            self.processor.save_pretrained(checkpoint_local)
            self.model.save_pretrained(checkpoint_local)

    @property
    def type(self):
        llm_type = ''.join(self.checkpoint.split('/')[-1].split('-')[1:])
        precision_mapping = {'torch.float16': 'fp16', 'torch.float32': 'fp32', 'torch.bfloat16': 'bf16'}
        precison = precision_mapping[self.precision]
        type = f'{llm_type}_{precison}'
        return type
    
    def make_prompt(self, texts):
        prompts = []
        for text in texts:
            # conversation = [
            #     {
            #         "role": "user",
            #         "content": [
            #             {"type": "image"},
            #             {"type": "text", "text": text},
            #         ],
            #     },
            # ]
            # prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True) ## Transformers v4.42.0
            prompt_template = "USER: <image>\n{text} ASSISTANT:"
            prompts.append(prompt_template.format(text=text))
        return prompts
    
    def qa_on_images(self, images, texts, max_tokens=None):
        assert len(images) == len(texts), "Number of images and texts must be the same"
        device = "cuda" if self.device == 'auto' else self.device
        prompts = self.make_prompt(texts)
        inputs = self.processor(images=images, text=prompts, return_tensors="pt", padding=True).to(device, eval(self.precision))
        try:
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_tokens if max_tokens else self.max_tokens)
        except dist_elastic_errors.ChildFailedError as e:
            print(f"Child process failed: {e}")
        generated_texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        qas = [text.strip() for text in generated_texts]
        answers = [qa.split("ASSISTANT: ")[-1] for qa in qas]
        return answers, qas
    
    @torch.no_grad()
    def generate(self, images, texts, max_tokens=None):
        all_answers = []
        all_qas = []

        for i in range(0, len(images), self.batch_size):
            batch_images = images[i: i+self.batch_size]
            batch_texts = texts[i: i+self.batch_size]
            answers, qas = self.qa_on_images(batch_images, batch_texts, max_tokens)
            all_answers.extend(answers)
            all_qas.extend(qas)

        return all_answers, all_qas

class GPTPrompt:
    # batch prompt: https://github.com/microsoft/BatchPrompt/blob/main/gpt_model.py
    # TODO: 把这些prompt放到txt文件里，通过传入的参数来读取不同的文件
    system_prompt = ""
    system_prompt_with_cot = ""
    example_questions = []
    example_answers = []
    example_answers_with_cot = []
    
    def __init__(self):
        self.system_prompt = self.strip_text(self.system_prompt)
        self.system_prompt_with_cot = self.strip_text(self.system_prompt_with_cot)
        self.example_questions = [self.strip_text(q) for q in self.example_questions]
        self.example_answers = [self.strip_text(a) for a in self.example_answers]
        self.example_answers_with_cot = [self.strip_text(a) for a in self.example_answers_with_cot]

        self.task_prompt = [{"role": "system", "content": self.system_prompt}]
        self.task_prompt_fewshot = [{"role": "system", "content": self.system_prompt}]
        for q, a in zip(self.example_questions, self.example_answers):
            self.task_prompt_fewshot.append({"role": "user", "content": q})
            self.task_prompt_fewshot.append({"role": "assistant", "content": a})

        self.task_prompt_cot = [{"role": "system", "content": self.system_prompt_with_cot}]
        self.task_prompt_cot_fewshot = [{"role": "system", "content": self.system_prompt_with_cot}]
        for q, a in zip(self.example_questions, self.example_answers_with_cot):
            self.task_prompt_cot_fewshot.append({"role": "user", "content": q})
            self.task_prompt_cot_fewshot.append({"role": "assistant", "content": a})

    def strip_text(self, text):
        lines = text.strip().split('\n')
        stripped_lines = [line.strip() for line in lines]
        stripped_text = '\n'.join(stripped_lines)
        return stripped_text

    def make_prompt(self, text, with_cot=False, with_fewshot=False):
        if with_cot:
            prompt_message = self.task_prompt_cot_fewshot[:] if with_fewshot else self.task_prompt_cot[:]
        else:
            prompt_message = self.task_prompt_fewshot[:] if with_fewshot else self.task_prompt[:]
        prompt_message.append({"role": "user", "content": text})
        return prompt_message

class LanguageGoalPrompt(GPTPrompt):

    old_system_prompt = """
        Please generate a complete textual description of the target object by considering the following aspects:
        1. Intrinsic properties of the object, such as its color, shape, material, texture, and any other physical characteristics.
        2. Extrinsic properties of the object, including its spatial relationship with surrounding objects, positioning, or any relevant context in the environment.
        Based on these details, provide a concise and comprehensive description of the target object.
    """

    system_prompt = """
        Given the following information about the target object, generate a concise description that highlights its key characteristics for easy identification:
        1.Target Object: The object to be described.
        2.Intrinsic Properties: A sentence describing the intrinsic characteristics of the object, such as color, shape, structure, or material. If the sentence contains spatial information, you need to ignore it.
        3.Extrinsic Properties: the spatial relationships of other objects in the scene relative to the target object, represented using scene graph in json format (e.g., {"on": ["pillow"], "above": ["picture", "picture"]} means a pillow is on the target object, and two pictures are above the target object).
        Remember to focus on the most distinctive attributes of the object to create a brief and concise description.
    """ # TODO: 如Intrinsic Properties里出现了不是关于物体本身属性的描述，让LLM忽略掉 
        # TODO: 让LLM记住，"on": ["pillow"]是pillow在target object上面（above同理），"below": ["box"]是box在target object下面

    system_prompt_with_cot = """"""

    example_questions = [
        """
            Target Object: chair.
            Intrinsic Properties: "The chair is white, has a wooden structure, and is made of fabric.".
            Extrinsic Properties: {\'on\': [\'pillow\'], \'between\': [(\'lamp\', \'window\')], \'near\': [\'cabinet\', \'lamp\', \'heater\', \'lamp\']}.
        """,
        """
            Target Object: chair.
            Intrinsic Properties: "The shelf is made of wood and has a rectangular shape. It is located in a room with a window, and the sunlight is shining on it.".
            Extrinsic Properties: {\'near\': [\'stool\', \'lamp\', \'window frame,\', \'lamp\']}.
        """
    ]

    example_answers = [
        """A white fabric chair with a wooden structure, featuring a pillow on it, positioned between a lamp and a window.""",
        """A rectangular wooden shelf, which is located near a stool, a window frame, and two lamps"""
    ]

    example_answers_with_cot = [
        """
            1.Reason: The agent should stop near the white rug at last. Answer:["rug"]
            2.Reason: The agent should get to the corner of the bar and wait. Answer:["bar"]
            3.Reason: The agent should stop in the doorway, so the nearby large object is door. Answer:["door"]
            4.Reason: The agent should stand just behind the couch and wait. Answer:["couch"]
            5.Reason: The agent will see a snowman quilt on the bed and wait. The bed is a relatively large object. Answer:["bed"]
            6.Reason: The agent will turn into the living room which is an area, not a object. Answer: None
            7.Reason: The agent go up the stair and wait, no mention of nearby objects. Answer: None
            8.Reason: The agent should finally wait near the bench and piano. Answer:["bench", "piano"]
        """
    ]

class AudioGoalPrompt(GPTPrompt):

    old_system_prompt = """
        Can you help me think of possible concrete sounds each indoor object could emit in daily life? The sound should be keywords that is convenient for searching on the freesound website. Output at most three most distinguishing sounds related to the object. Output in the format: {indoor object}: [(Sound_1, probability score), (Sound_2, probability score), (Sound_3, probability score)]
    """

    system_prompt = """
        Can you help me think of possible concrete sounds that each indoor object could emit in daily life? If an object is unlikely to make any sound indoors, output an empty list []. For objects that could emit sounds, provide at most three of the most distinguishing sounds the object might make. Each sound should be formatted as a tuple containing:
        1. keywords about sound which is suitable for searching on the freesound website. Remember to output object-related keywords, such as "cabinet door opening" for the cabinet rather than generic keywords "door opening".
        2. A probability score (from 0 to 1) reflecting how likely the object is to emit that sound.
        Output each result in the following format: {indoor object}: [(Sound_1, Score_1), (Sound_2, Score_2), (Sound_3, Score_3)]
    """

    system_prompt_with_cot = ""

    example_questions = [
        """
            1. "tv"
            2. "door"
            3. "chair"
            4. "bed"
            5. "bed sheet"
        """
    ]

    example_answers = [
        """
            1. "tv": [("static tv sound", 0.8), ("tv turn off static", 0.7)]
            2. "door": [("knocking door", 0.9), ("door slam", 0.8), ("door squeaking", 0.7)]
            3. "chair": [("chair creaking", 0.8), ("chair dragging", 0.7)]
            4. "bed": [("bed creaking", 0.8), ("bed squeak", 0.7)]
            5. "bed sheet": [("bed sheet rustling", 0.8)]
            6. "relief": []
            7. "island": []
        """
    ]

    example_answers_with_cot = []

class VlmNavPrompt(GPTPrompt):
    system_prompt = """
        You are a multimodal embodied assistant capable of performing various navigation and interaction tasks following the user's task description. 
    """

class Qwen2_5Omni():
    def __init__(self, model_name, prompt_util):
        self.model_name = model_name
        self.prompt_util = prompt_util
        if 'http_proxy' in os.environ:
            del os.environ['http_proxy']
        if 'https_proxy' in os.environ:
            del os.environ['https_proxy']
        self.client = OpenAI(
            api_key="{}".format(os.getenv("API_KEY", "0")),
            base_url="http://localhost:{}/v1".format(os.getenv("API_PORT", 8000)),
            timeout=20
        )
    
    def make_prompt(self, text, with_system_prompt=True, with_cot=False, with_fewshot=False):
        if with_system_prompt:
            return self.prompt_util.make_prompt(text, with_cot, with_fewshot)
        else:
            return [{"role": "user", "content": text}]
    def generate(self, content_list):
        prompt = self.make_prompt('', with_system_prompt=True)
        if content_list:
            prompt[-1]['content'] = content_list
        result = self.client.chat.completions.create(messages=prompt, model="test")
        response = result.choices[0].message.content
        return response

class GPT:
    def __init__(
            self, 
            model_name='gpt-4o-mini', 
            max_tokens=200, 
            temperature=0.5, 
            api_key="sk-SJ74i4hEpIwbiIImAmk9kBTi9nM7RFwHYKS2DBeIv1nyYbov", 
            base_url="https://api.chatanywhere.tech", 
            attempts=5, 
            prompt_util=GPTPrompt()
        ):

        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        openai.api_key = self.api_key

        self.attempts = attempts
        self.prompt_util = prompt_util

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def encode_image(self, image, size=224):
        if isinstance(image, str): # image 是文件路径
            image = Image.open(image)
        if isinstance(image, Image.Image): # image 是 PIL.Image
            image = image.resize((size, size))
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_data = buffered.getvalue()
        else:
            raise ValueError("Unsupported image type")
        img_base64 = base64.b64encode(img_data).decode("utf-8")
        return img_base64

    def make_prompt(self, text, images=[], audios=[], with_system_prompt=True, with_cot=False, with_fewshot=False):
        if with_system_prompt:
            prompt = self.prompt_util.make_prompt(text, with_cot, with_fewshot)
        else:
            prompt = [{"role": "user", "content": text}]
        if len(images) == 0 and len(audios) == 0: # 纯文本
            return prompt
        content = [{"type": "text", "text": prompt[-1]['content']}]
        for image in images:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.encode_image(image)}"}})
        for audio in audios: # TODO
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.encode_image(image)}"}})
        prompt[-1]['content'] = content
        return prompt
    
    # @retry(stop=stop_after_attempt(5), wait=wait_fixed(1))
    def call_openai(self, prompt, model=None, max_tokens=None, temperature=None):
        attempts = 0
        while attempts < self.attempts:
            try:
                response = self.client.chat.completions.create(
                    messages=prompt,
                    model=self.model_name if model is None else model,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                    temperature=self.temperature if temperature is None else temperature
                )
                reply = response.choices[0].message.content.strip()
                total_tokens = response.usage.total_tokens
                return reply, total_tokens
            except Exception as e:
                print(f"OpenAI API error: {e}")
                attempts += 1
                time.sleep(1)
                # raise Exception("Failed to access OpenAI API")

    def generate(self, text, model, max_tokens=None, temperature=None, g4f=False, with_cot=False, with_fewshot=False, images=[], audios=[], content_list=[]):
        prompt = self.make_prompt(text, images, audios, True, with_cot, with_fewshot)
        if content_list:
            prompt[-1]['content'] = content_list
        # print(prompt)
        response, _ = self.call_openai(prompt, model, max_tokens, temperature)
        return response

class Gemini:
    def __init__(self, model_name="gemini-1.5-flash", max_tokens=200, temperature=0.5, api_key=None,  attempts=5, prompt_util=GPTPrompt()):

        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature

        # self.api_key_list = [
        #     "sk-QWKx86YdiYlrgrEMJVHtnJfhWcGupqOBTiIXkd0L2I0CxXEH", # g6
        #     "sk-ZR8SX91Kh6cWPEXbIfkoMnHPJMcJoeFTRtjpFvmYc7ti1TSv", # g5
        #     "sk-pbeMpelD7Rgv4ZgkVq7HZMRydPnZrQ5z994GSa4z5aeWTOKC", # g4
        #     "sk-xrWnBgbdhug3lYRtKhmtVtqqS4gJ9LvZTKFvLFtWS5mBsvdx",
        #     "sk-Mz4cXEyqLEC5MrRoPfiVUqsVVwL0sbhL8OPC4Ax9miXOIgZ3",
        #     "sk-9Y61h3soFaEcyldAHbaIlalipS5qxnFmqzBmGekwQeEWJFzQ"
        # ]
        # self.clients = [OpenAI(api_key=api_key, base_url="https://api.aikeji.vip/v1") for api_key in self.api_key_list]
        self.api_key_list = ["sk-W5R8q9avEYmJ0n8fgH2f6UcUHLt9RaFWMlT2YWrTnXFQPs0p"]
        self.clients = [OpenAI(api_key=api_key, base_url="https://api.chatanywhere.tech") for api_key in self.api_key_list]
        # openai.api_key = self.api_key
        self.attempts = attempts
        self.prompt_util = prompt_util

    def make_prompt(self, text, with_system_prompt=True, with_cot=False, with_fewshot=False):
        if with_system_prompt:
            return self.prompt_util.make_prompt(text, with_cot, with_fewshot)
        else:
            return [{"role": "user", "content": text}]
    
    # @retry(stop=stop_after_attempt(5), wait=wait_fixed(1))
    def call_openai(self, prompt, model="gemini-1.5-flash", max_tokens=200, temperature=0.2):
        attempts = 0
        while attempts < self.attempts:
            try:
                client = random.choice(self.clients)
                response = client.chat.completions.create(
                    messages=prompt,
                    model=self.model_name if model is None else model,
                    max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                    temperature=self.temperature if temperature is None else temperature
                )
                reply = response.choices[0].message.content.strip()
                return reply
            except Exception as e:
                print(f"OpenAI API error: {e}")
                attempts += 1
                time.sleep(30)

    def generate(self, text, model, max_tokens=None, temperature=None, g4f=False, with_cot=False, with_fewshot=False, images=[], audios=[], content_list=[]):
        prompt = self.make_prompt(text, True, with_cot, with_fewshot)
        if content_list:
            prompt[-1]['content'] = content_list
        # print(prompt)
        response = self.call_openai(prompt, model, max_tokens, temperature)
        return response

class GMINIPrompt:
    # batch prompt: https://github.com/microsoft/BatchPrompt/blob/main/gpt_model.py
    # TODO: 把这些prompt放到txt文件里，通过传入的参数来读取不同的文件
    old_system_prompt = """
        Please generate a complete textual description of the target object by considering the following aspects:
        1. Intrinsic properties of the object, such as its color, shape, material, texture, and any other physical characteristics.
        2. Extrinsic properties of the object, including its spatial relationship with surrounding objects, positioning, or any relevant context in the environment.
        Based on these details, provide a concise and comprehensive description of the target object.
    """

    system_prompt = """
        Given the following information about the target object, generate a concise description that highlights its key characteristics for easy identification:
        1.Target Object: The object to be described.
        2.Intrinsic Properties: A sentence describing the intrinsic characteristics of the object, such as color, shape, structure, or material. If the sentence contains spatial information, you need to ignore it.
        3.Extrinsic Properties: the spatial relationships of other objects in the scene relative to the target object, represented using scene graph in json format (e.g., {"on": ["pillow"], "above": ["picture", "picture"]} means a pillow is on the target object, and two pictures are above the target object).
        Remember to focus on the most distinctive attributes of the object to create a brief and concise description.
    """ # TODO: 如Intrinsic Properties里出现了不是关于物体本身属性的描述，让LLM忽略掉 
        # TODO: 让LLM记住，"on": ["pillow"]是pillow在target object上面（above同理），"below": ["box"]是box在target object下面

    system_prompt_with_cot = """"""

    example_questions = [
        """
            Target Object: chair.
            Intrinsic Properties: "The chair is white, has a wooden structure, and is made of fabric.".
            Extrinsic Properties: {\'on\': [\'pillow\'], \'between\': [(\'lamp\', \'window\')], \'near\': [\'cabinet\', \'lamp\', \'heater\', \'lamp\']}.
        """,
        """
            Target Object: chair.
            Intrinsic Properties: "The shelf is made of wood and has a rectangular shape. It is located in a room with a window, and the sunlight is shining on it.".
            Extrinsic Properties: {\'near\': [\'stool\', \'lamp\', \'window frame,\', \'lamp\']}.
        """
    ]

    example_answers = [
        """A white fabric chair with a wooden structure, featuring a pillow on it, positioned between a lamp and a window.""",
        """A rectangular wooden shelf, which is located near a stool, a window frame, and two lamps"""
    ]

    example_answers_with_cot = [
        """
            1.Reason: The agent should stop near the white rug at last. Answer:["rug"]
            2.Reason: The agent should get to the corner of the bar and wait. Answer:["bar"]
            3.Reason: The agent should stop in the doorway, so the nearby large object is door. Answer:["door"]
            4.Reason: The agent should stand just behind the couch and wait. Answer:["couch"]
            5.Reason: The agent will see a snowman quilt on the bed and wait. The bed is a relatively large object. Answer:["bed"]
            6.Reason: The agent will turn into the living room which is an area, not a object. Answer: None
            7.Reason: The agent go up the stair and wait, no mention of nearby objects. Answer: None
            8.Reason: The agent should finally wait near the bench and piano. Answer:["bench", "piano"]
        """
    ]
    
    def __init__(self):
        self.system_prompt = self.strip_text(self.system_prompt)
        self.system_prompt_with_cot = self.strip_text(self.system_prompt_with_cot)
        self.example_questions = [self.strip_text(q) for q in self.example_questions]
        self.example_answers = [self.strip_text(a) for a in self.example_answers]
        self.example_answers_with_cot = [self.strip_text(a) for a in self.example_answers_with_cot]

        self.task_prompt = [{"role": "user", "parts": self.system_prompt}]
        self.task_prompt_fewshot = [{"role": "user", "parts": self.system_prompt}]
        for q, a in zip(self.example_questions, self.example_answers):
            self.task_prompt_fewshot.append({"role": "user", "parts": q})
            self.task_prompt_fewshot.append({"role": "model", "parts": a})

        self.task_prompt_cot = [{"role": "parts", "parts": self.system_prompt_with_cot}]
        self.task_prompt_cot_fewshot = [{"role": "parts", "parts": self.system_prompt_with_cot}]
        for q, a in zip(self.example_questions, self.example_answers_with_cot):
            self.task_prompt_cot_fewshot.append({"role": "user", "parts": q})
            self.task_prompt_cot_fewshot.append({"role": "model", "parts": a})

    def strip_text(self, text):
        lines = text.strip().split('\n')
        stripped_lines = [line.strip() for line in lines]
        stripped_text = '\n'.join(stripped_lines)
        return stripped_text

    def make_prompt(self, text, with_cot=False, with_fewshot=False):
        if with_cot:
            prompt_message = self.task_prompt_cot_fewshot[:] if with_fewshot else self.task_prompt_cot[:]
        else:
            prompt_message = self.task_prompt_fewshot[:] if with_fewshot else self.task_prompt[:]
        prompt_message.append({"role": "user", "parts": text})
        return prompt_message
    
def encode_image(image_path):
    with open(image_path,"rb")as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

class GMINI:
    def __init__(self, model_name="gemini-1.5-flash", max_tokens=200, temperature=0.5, api_key=None,  attempts=5, prompt_util=GMINIPrompt()):
        import google.generativeai as genai

        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        genai.configure(api_key=self.api_key)

        self.client = OpenAI(
            # 输入转发API Key
            api_key=api_key,
            base_url="https://api.aikeji.vip/v1"
        )
        
        self.api_key_list = [
            "sk-fyb7QPxTctMrJ96QWCxi0k104lyI8GMEjl5aueYprWel1aZG",
            "sk-t8irw2ynQ3S8Fzz6vqtSgq9IJFEXUK6j75sbsHw81mSEmZKc",
            "sk-iBbbV0hh3u2nipsTJGVcbfPlcCrZSRf07HoHgwnAEhr63vu2",
            "sk-xrWnBgbdhug3lYRtKhmtVtqqS4gJ9LvZTKFvLFtWS5mBsvdx",
            "sk-Mz4cXEyqLEC5MrRoPfiVUqsVVwL0sbhL8OPC4Ax9miXOIgZ3",
            "sk-9Y61h3soFaEcyldAHbaIlalipS5qxnFmqzBmGekwQeEWJFzQ"
        ]
        self.clients = [OpenAI(api_key=api_key, base_url="https://api.aikeji.vip/v1") for api_key in self.api_key_list]
        # openai.api_key = self.api_key
        self.model=genai.GenerativeModel(
            model_name=model_name)
        self.attempts = attempts
        self.prompt_util = prompt_util

    def make_prompt(self, text, with_system_prompt=True, with_cot=False, with_fewshot=False):
        if with_system_prompt:
            return self.prompt_util.make_prompt(text, with_cot, with_fewshot)
        else:
            return [{"role": "user", "content": text}]
    
    # @retry(stop=stop_after_attempt(5), wait=wait_fixed(1))
    def call_openai(self, prompt, model="gemini-1.5-flash", max_tokens=200, temperature=0.2):
        attempts = 0
        while attempts < self.attempts:
            try:
                client = random.choice(self.clients)
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "{}".format(prompt[0])},
                                {
                                    "type": "image_url",
                                    "image_url": {"url":'data:image/png;base64,{}'.format(prompt[1])}
                                },
                            ],
                        }
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                # response = self.model.generate_content(prompt)
                # reply = response.text
                # total_tokens = response['usage']['total_tokens']
                return response.choices[0].message.content
            except Exception as e:
                print(f"OpenAI API error: {e}")
                attempts += 1
                time.sleep(15)
                # raise Exception("Failed to access OpenAI API")

    def generate(self, imgs, texts, max_tokens=200, temperature=0.2, g4f=False, with_cot=False, with_fewshot=False):
        # prompt = self.make_prompt(text, True, with_cot, with_fewshot)
        response=[]
        for i in tqdm(range(len(imgs)), desc="Call gemini"):
            image=imgs[i]
            image = Image.fromarray(image)
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()
            encoded_image = base64.b64encode(image_bytes).decode('utf-8')
            # buffer.seek(0)  # 重置文件指针到开始
            # png_image = Image.open(buffer)
            prompt=[texts[i],encoded_image]
            response.append(self.call_openai(prompt, max_tokens=max_tokens, temperature=temperature))
        return response

    def generate_text(self, text, max_tokens=200, temperature=None, g4f=False, with_cot=False, with_fewshot=False):
        prompt = self.make_prompt(text, True, with_cot, with_fewshot)
        
        return self.call_openai(prompt, max_tokens, temperature)

def test_vlm(captioner, image, cat):
    # prompts = ["Question: Describe the {} in this image? Answer:".format(cat), 
    #            "Question: What is the color, shape and material of the {}? Answer:".format(cat)]
    image = image.crop((0, 0, image.width//2, image.height))
    prompts = [
        # f"Describe the {cat} in this image?", 
        f"What is the color, shape and material of the {cat}?",
        f"What is the color, shape, structure and material of the {cat}?",
        # f"Describe the {cat} about its color, shape and material.",
        f"Describe the {cat} about its shape and structure.",
        f"Describe the attributes of the {cat} in the picture, including color, shape, structure, and material.",
        f"Describe the attributes of the {cat} in the picture, including color, shape, structure, and material. Do not describe surrounding objects.",
        f"Describe the attributes of the {cat} in the picture, including color, shape, structure, and material in short. Do not mention surrounding objects.",
    ]
    images = [image] * len(prompts)
    # captions_output, _ = captioner.caption_images(image)
    qa_output, _ = captioner.qa_on_images(images, prompts, max_tokens=50)
    # print(f"caption: {captions_output[0]}")
    print('\n'.join([a for q, a in zip(prompts, qa_output)]))
    print('===================')

def test_gpt():
    gpt = GPT(model_name='gpt-4o-mini', max_tokens=200, temperature=0.5, attempts=5)
    text = """Target Object: Chair.
Intrinsic Properties: "The chair is white, has a wooden structure, and is made of fabric".
Extrinsic Properties: {"on": ["pillow"], "between": [("table", "chair")], "above": ["picture frame"]}.
    """
    response = gpt.generate(text, model='gpt-4o-mini')
    print(response)
    # """The chair is white with a wooden structure and a fabric seat. It is positioned between a table and another chair, with a pillow on it and a picture frame above it."""

def test_clip():
    checkpoint = 'ckpt/clip-vit-large-patch14-336'
    # image_paths = ['tmp/viewpoint/7MXmsvcQjpJ_filtered/desk_86/0_fc0.13504231770833333.png', 'tmp/viewpoint/7MXmsvcQjpJ_filtered/display table_305/3_fc0.17979817708333334.png', 'tmp/visualization/heater.png']
    # images = [Image.open(image_path) for image_path in image_paths]
    # texts = ['a photo of desk', 'a photo of display table', 'a photo of heater', 'a black heater', 'a white heater']

    from utils import crop_object_using_bbox, write_image
    import numpy as np
    image_paths = 'tmp/minavbench/image_goals/HkseAnWCgqk_filtered/cabinet_129/9_fc0.230_s0.055_cs0.148.png'
    image = Image.open(image_paths)
    # image的左边三分之一
    rgb_image = image.crop((0, 0, image.width//3, image.height))
    semantic_image = image.crop((2*image.width//3, 0, image.width, image.height))
    crop_image = crop_object_using_bbox(np.array(rgb_image), np.array(semantic_image), 255, False)
    images = [
        rgb_image,
        image.crop((image.width//3, 0, 2*image.width//3, image.height)),
        crop_image
    ]
    texts = ['A photo of a cabinet']
    model = CLIP()
    outputs, _, _ = model(images, texts)
    print(outputs.keys())
    
    logits_per_image = outputs.logits_per_image # this is the image-text similarity score
    probs = logits_per_image.softmax(dim=1) # we can take the softmax to get the label probabilities
    print(logits_per_image.shape, probs.shape)
    values, indices = logits_per_image.squeeze().topk(3)
    print(values, indices)

    logits_per_text = outputs.logits_per_text # this is the image-text similarity score
    probs = logits_per_text.softmax(dim=1) # we can take the softmax to get the label probabilities
    print(logits_per_text.shape, probs.shape)
    values, indices = logits_per_text.squeeze().topk(3)
    print(values, indices)

def test_bert():
    bert = Bert('ckpt/bert-base-uncased')
    text_A = ["video games", "Refrigerator door opening", "desk", "chair", "display table", "heater"]
    for text in text_A:
        top_k_text = bert.search_most_similar(text, embeddings_file_reference='tmp/minavbench/audioset/audio_embeddings.pkl', top_k=5)
        print(f"Most similar to '{text}': {top_k_text}")

if __name__ == '__main__':
    # captioner = BlipCaptioner(checkpoint_local='ckpt/blip2-opt-2.7b')         
      
    # captioner = LLavaCaptioner(checkpoint_local='ckpt/llava-1.5-7b-hf', device='auto')
    # image_paths = ['tmp/viewpoint/7MXmsvcQjpJ_filtered/desk_86/0_fc0.13504231770833333.png', 'tmp/viewpoint/7MXmsvcQjpJ_filtered/display table_305/3_fc0.17979817708333334.png', 'tmp/viewpoint/HkseAnWCgqk_filtered/heater_16/0_fc0.11678059895833333.png']
    # categories = ['desk', 'display table', 'heater']
    # for image_path, cat in zip(image_paths, categories):
    #     test_vlm(captioner, Image.open(image_path), cat)

    # test_gpt()

    # test_bert()

    prompt_util = AudioGoalPrompt()
    gpt = GPT(model_name='gpt-4o', max_tokens=200, temperature=0.5, api_key=None,  attempts=5, prompt_util=prompt_util)
    objects = read_json('tmp/goat_category_mapping.json')
    prompt = '\n'.join([f'{i+1}. "{obj}"' for i, obj in enumerate(objects)])
    print(prompt)
    gpt_output = gpt.generate(prompt, model='gpt-4o', g4f=True, with_fewshot=True)
    lines = gpt_output.split('\n')
    answers = [eval(line.split(': ')[-1]) for line in lines]
    print(gpt_output)

