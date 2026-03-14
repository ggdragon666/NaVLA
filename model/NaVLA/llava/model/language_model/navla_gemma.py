import math
import random
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List, Optional, Tuple, Union
from transformers import BitsAndBytesConfig, CLIPVisionModel, LlamaConfig, LlavaConfig, GemmaConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from llava.utils import rank0_print, rank_print
from llava.mm_utils import get_anyres_image_grid_shape
from llava.model.llava_arch import unpad_image
# from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM, LlavaLlamaModel
from llava.model.language_model.llava_gemma import LlavaGemmaForCausalLM, LlavaGemmaModel
from llava.model.multimodal_encoder.audio_encoder.audio_encoder import S2AudioEncoder
from llava.model.multimodal_encoder.builder import build_audio_tower
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, AUDIO_TOKEN_INDEX, VIDEO_TOKEN_INDEX, SPECIAL_TOKENS

VOCAB_SIZE = 256000
HIDDEN_SIZE = 3072

def build_action_head(input_dim=HIDDEN_SIZE, hidden_dim=512, action_num=8, action_dim=5):
    # return None # for ablation
    return ActionHead(input_dim, hidden_dim, action_num, action_dim)

class ActionHead(nn.Module):
    def __init__(self, input_dim=HIDDEN_SIZE, hidden_dim=512, action_num=8, action_dim=5):
        """
            input_dim: 输入特征的维度
            hidden_dim: 隐藏层的维度
            action_dim: 每个动作的输出维度
            action_num: 需要预测的动作数量
        """
        super(ActionHead, self).__init__()
        self.action_num = action_num
        self.action_dim = action_dim

        # 双层 MLP
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # 第一层全连接
            nn.ReLU(),                          # 激活函数
            nn.Linear(hidden_dim, action_num * action_dim)  # 第二层全连接，输出 8×6 维度
        )

    def forward(self, x):
        """
            参数x: 输入特征，形状为 (batch_size, input_dim)。
            返回actions: 预测的动作，形状为 (batch_size, num_actions, output_dim)。
        """
        out = self.mlp(x)  # (bs, 8 * 6)
        actions = out.view(-1, self.action_num, self.action_dim) # (bs, 8, 6)
        return actions
    

class NaVLAGemmaConfig(GemmaConfig):
    model_type = "navla"
    text_config = {"model_type": "gemma", "vocab_size": VOCAB_SIZE}
    temperature: float = 0.0
    max_new_tokens: int = HIDDEN_SIZE
    clap_ckpt: str = "ckpt/msclap/CLAP_weights_2023.pth"
    spatial_ast_ckpt: str = "data/Audio/SpatialAudio/SpatialAST/finetuned.pth"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict['text_config'] = {"model_type": "gemma", "vocab_size": VOCAB_SIZE} ## FIXME: change to 32003 manually in stage3
        return super().from_dict(config_dict, **kwargs)


class NaVLAMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(NaVLAMetaModel, self).__init__(config)
        print(config.vocab_size, config.hidden_size, self.padding_idx)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx, device="cuda") ## FIXME：加to("cuda")就报错
        self.embed_tokens.to_empty(device="cuda")
        self.audio_tower = build_audio_tower(config) ## 必须先初始化，否则from_pretrain加载不了相应的ckpt
        # self.action_head = build_action_head(input_dim=8192, hidden_dim=512, action_num=8, action_dim=5) # FIXME: 推理时得注释掉 v3
        self.action_head = build_action_head(input_dim=HIDDEN_SIZE, hidden_dim=512, action_num=8, action_dim=5) # FIXME: 推理时得注释掉 v2
        # self.action_head = build_action_head(input_dim=HIDDEN_SIZE, hidden_dim=512, action_num=16, action_dim=5) # FIXME: 消融，后面改成用config
        self.config = config
        if getattr(self.config, 'add_faster_video', False):
            embed_std = 1 / torch.sqrt(torch.tensor(self.config.hidden_size, dtype=self.dtype))
            self.faster_token = nn.Parameter(
                torch.randn(self.config.hidden_size, dtype=self.dtype) * embed_std
            )

    def get_audio_tower(self):
        audio_tower = getattr(self, "audio_tower", None)
        return audio_tower
    
    def get_action_head(self): ## TODO
        action_head = getattr(self, "action_head", None)
        return action_head

    def initialize_audio_modules(self, model_args, fsdp=None, device_map=None):
        # Encoder
        audio_tower = self.get_audio_tower()
        if audio_tower is None:
            audio_tower = build_audio_tower(model_args)
        audio_tower.load_model(device_map)
        self.audio_tower = audio_tower

    def initialize_action_modules(self, model_args=None, fsdp=None, device_map=None):
        action_head = self.get_action_head()
        if action_head is None:
            action_head = build_action_head(input_dim=HIDDEN_SIZE, hidden_dim=512, action_num=8, action_dim=5)
        self.action_head = action_head


class NaVLAModel(NaVLAMetaModel, LlavaGemmaModel): # TODO: check if there needs some to update
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(NaVLAModel, self).__init__(config, **kwargs)


class NaVLAGemmaForCausalLM(LlavaGemmaForCausalLM):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        self.text_loss_weight = kwargs.pop("text_loss_weight", 1.0)
        self.action_loss_weight = kwargs.pop("action_loss_weight", 2.0)

        super().__init__(config)
        self.model = NaVLAModel(config, **kwargs)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.set_special_token_idx()
        self.post_init()
    
    def set_special_token_idx(self):
        # TODO: dynamic set special token idx
        self.phrase_start_token_idx = VOCAB_SIZE
        self.phrase_end_token_idx = VOCAB_SIZE + 1
        self.nav_token_idx = VOCAB_SIZE + 2
    
    def get_audio_tower(self):
        return self.model.get_audio_tower()

    def _get_special_token_mask(self, labels_or_outputs):
        nav_token_masks = labels_or_outputs == self.nav_token_idx
        return nav_token_masks

    def _process_hidden_states(self, output_hidden_states, nav_token_mask, offset, infer=False):
        nav_embeddings = output_hidden_states[-1][nav_token_mask]
        return output_hidden_states, nav_embeddings

    def _generate_actions(self, condition_embeddings_list, image_embedding=None, infer=False):
        pred_actions_list = []
        for i, condition_embedding in enumerate(condition_embeddings_list):
            if image_embedding is not None:
                avg_image_embedding = image_embedding.mean(dim=0)
                condition_embedding = torch.cat((condition_embedding, avg_image_embedding), dim=-1)
            pred_actions = self.model.action_head(condition_embedding)
            pred_actions_list.append(pred_actions)  # TODO: check pred_actions'shape
        return torch.cat(pred_actions_list, dim=0)
    
    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if getattr(model_args, 'is_vla', False):
            # tokenizer.add_tokens(SPECIAL_TOKENS, special_tokens=True)
            self.phrase_start_token_idx = tokenizer("<p>", add_special_tokens=False).input_ids[0]
            self.phrase_end_token_idx = tokenizer("</p>", add_special_tokens=False).input_ids[0]
            self.nav_token_idx = tokenizer("[NAV]", add_special_tokens=False).input_ids[0]
            # self.resize_token_embeddings(len(tokenizer)) # (32000, HIDDEN_SIZE) → (32003, HIDDEN_SIZE)
        super().initialize_vision_tokenizer(model_args, tokenizer)
    
    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, images, videos, audios, modalities=["image"], image_sizes=None, video_sizes=None, audio_srs=None, sf_masks=None):
        vision_tower = self.get_vision_tower()
        ## 1. 整个batch都是纯文本，直接返回
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels, None

        ## 2. 图片、视频feature
        image_video_split_sizes = [len(images), len(videos)]
        images.extend(videos)
        image_sizes.extend(video_sizes)
        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]

            video_idx_in_batch = []
            for _ in range(len(modalities)):
                if "video" in modalities[_]:
                    # video_idx_in_batch.append(_) ## 在这里标记了一个batch里哪些是video
                    video_idx_in_batch.append(_ + image_video_split_sizes[0])

            images_list = []
            for image in images:
                if image.ndim == 4:
                    images_list.append(image)
                else:
                    images_list.append(image.unsqueeze(0))

            concat_images = torch.cat([image for image in images_list], dim=0) ## (sum(#frames), 3, 336, 336)
            split_sizes = [image.shape[0] for image in images_list]
            if getattr(self.config, "add_faster_video", False): ## slow-fast token
                image_features,all_faster_video_features,all_flash_video_features = self.encode_multimodals(concat_images, video_idx_in_batch, split_sizes)
                # rank_print(f"Encoded image feats : {[x.shape for x in image_features]}")
                # image_features = torch.split(image_features, split_sizes, dim=0)
            else:
                encoded_image_features = self.encode_images(concat_images) ## (sum(#frames), 576, HIDDEN_SIZE)
                # This is a list, each element is [num_images, patch * patch, dim]
                # rank_print(f"Concat images : {concat_images.shape}")
                encoded_image_features = torch.split(encoded_image_features, split_sizes)
                image_features = []
                for idx, image_feat in enumerate(encoded_image_features):
                    if idx in video_idx_in_batch:
                        image_features.append(self.get_2dPool(image_feat)) ## 对video的每帧token（已经经过proj层）进行pooling, 每帧所需的token数//4 → (#frames, 144, HIDDEN_SIZE)
                    else:
                        image_features.append(image_feat)

            mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
            image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
            mm_newline_position = getattr(self.config, "mm_newline_position", "one_token")

            if mm_patch_merge_type == "flat":
                image_features = [x.flatten(0, 1) for x in image_features]

            elif mm_patch_merge_type.startswith("spatial"):
                new_image_features = []
                for image_idx, image_feature in enumerate(image_features):
                    # FIXME: now assume the image is square, and split to 2x2 patches
                    # num_patches = h * w, where h = w = sqrt(num_patches)
                    # currently image_feature is a tensor of shape (4, num_patches, hidden_size)
                    # we want to first unflatten it to (2, 2, h, w, hidden_size)
                    # rank0_print("At least we are reaching here")
                    # import pdb; pdb.set_trace()
                    if image_idx in video_idx_in_batch:  # video operations
                        # rank0_print("Video")
                        if mm_newline_position == "grid": ## add one <newline> token after each grid
                            # Grid-wise (<v6)
                            image_feature = self.add_token_per_grid(image_feature) ## (#frames*12*13, HIDDEN_SIZE)
                            if getattr(self.config, "add_faster_video", False): ## slow-fast token
                                faster_video_feature = self.add_token_per_grid(all_faster_video_features[image_idx]) ## (#frames*6*7, HIDDEN_SIZE)
                                concat_slow_fater_token = []
                                ## use slower token every {faster_token_stride} tokens, faster token otherwise
                                for _ in range(image_feature.shape[0]):
                                    if _ % self.config.faster_token_stride == 0:
                                        # concat_slow_fater_token.append(torch.cat((image_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                        concat_slow_fater_token.append(image_feature[_].to(image_feature.device))
                                    else:
                                        concat_slow_fater_token.append(torch.cat((faster_video_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                image_feature = torch.cat(concat_slow_fater_token) ## [72, 21, 21, 21, 72, ...]
                            new_image_features.append(image_feature)

                            ## v6: 最后8帧正常，前面的都用1个token
                            # image_feature = self.add_token_per_grid(image_feature) ## (#frames*12*13, HIDDEN_SIZE)
                            # if getattr(self.config, "add_faster_video", False): ## slow-fast token
                            #     faster_video_feature = self.add_token_per_grid(all_faster_video_features[image_idx]) ## (#frames*6*7, HIDDEN_SIZE)
                            #     flash_video_feature = self.add_token_per_frame(all_flash_video_features[image_idx])
                            #     concat_slow_fater_token = []
                            #     total_frames, last_n = image_feature.shape[0], 8
                            #     start_idx = max(total_frames - last_n, 0)
                            #     ## use slower token every {faster_token_stride} tokens, faster token otherwise
                            #     for i in range(image_feature.shape[0]):
                            #         if i < start_idx:
                            #             concat_slow_fater_token.append(flash_video_feature[i].to(image_feature.device)) ## 1 token
                            #         else:
                            #             _ = i - start_idx
                            #             if _ % self.config.faster_token_stride == 0: ## 8*9 token
                            #                 concat_slow_fater_token.append(image_feature[_].to(image_feature.device))
                            #             else: ## 4*5+1 token
                            #                 concat_slow_fater_token.append(torch.cat((faster_video_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                            #     image_feature = torch.cat(concat_slow_fater_token) ## [72, 21, 21, 21, 72, ...]
                            # new_image_features.append(image_feature)

                        elif mm_newline_position == "frame": # add one <newline> token after each frame
                            # Frame-wise
                            image_feature = self.add_token_per_frame(image_feature)

                            new_image_features.append(image_feature.flatten(0, 1))                            
                        elif mm_newline_position == "one_token": # add one <newline> token after each video
                            # one-token
                            image_feature = image_feature.flatten(0, 1)
                            if 'unpad' in mm_patch_merge_type:
                                image_feature = torch.cat((
                                    image_feature,
                                    self.model.image_newline[None].to(image_feature.device)
                                ), dim=0)
                            new_image_features.append(image_feature)      
                        elif mm_newline_position == "no_token": # no <newline> token
                            new_image_features.append(image_feature.flatten(0, 1))
                        else:
                            raise ValueError(f"Unexpected mm_newline_position: {mm_newline_position}")
                    elif image_feature.shape[0] > 1:  # multi patches operations
                        # rank0_print("Single-images")
                        base_image_feature = image_feature[0]
                        image_feature = image_feature[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]

                        if "anyres_max" in image_aspect_ratio:
                            matched_anyres_max_num_patches = re.match(r"anyres_max_(\d+)", image_aspect_ratio)
                            if matched_anyres_max_num_patches:
                                max_num_patches = int(matched_anyres_max_num_patches.group(1))

                        if image_aspect_ratio == "anyres" or "anyres_max" in image_aspect_ratio:
                            if hasattr(self.get_vision_tower(), "image_size"):
                                vision_tower_image_size = self.get_vision_tower().image_size
                            else:
                                raise ValueError("vision_tower_image_size is not found in the vision tower.")
                            try:
                                num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, vision_tower_image_size)
                            except Exception as e:
                                rank0_print(f"Error: {e}")
                                num_patch_width, num_patch_height = 2, 2
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                        else:
                            image_feature = image_feature.view(2, 2, height, width, -1)

                        if "maxpool2x2" in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = nn.functional.max_pool2d(image_feature, 2)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        elif "unpad" in mm_patch_merge_type and "anyres_max" in image_aspect_ratio and matched_anyres_max_num_patches:
                            unit = image_feature.shape[2]
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            c, h, w = image_feature.shape
                            times = math.sqrt(h * w / (max_num_patches * unit**2))
                            if times > 1.1:
                                image_feature = image_feature[None]
                                image_feature = nn.functional.interpolate(image_feature, [int(h // times), int(w // times)], mode="bilinear")[0]
                            image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        elif "unpad" in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                        if "nobase" in mm_patch_merge_type:
                            pass
                        else:
                            image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                        new_image_features.append(image_feature)
                    else:  # single image operations
                        image_feature = image_feature[0]
                        if "unpad" in mm_patch_merge_type:
                            image_feature = torch.cat((image_feature, self.model.image_newline[None]), dim=0)

                        new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images)

        ## 3. 声音feature
        audio_encoder = self.get_audio_tower()
        if audios is not None:
            audio_features = audio_encoder(audios, audio_srs)
            state_labels = None
        else:
            audio_features, state_labels, lengths_for_llm = None, None, None        

        ## 4. 处理为None的情况，添加dummy tensors
        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device) ## 位置编码，0,1,2,...,input_id_lens-1
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        ## 5. Mask掉<pad>等token
        # remove the padding using attention_mask -- TODO: double check
        input_ids = [
            cur_input_ids[cur_attention_mask]
            for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)
        ]
        labels = [
            cur_labels[cur_attention_mask]
            for cur_labels, cur_attention_mask in zip(labels, attention_mask)
        ]

        ## 6. 把<image>、<audio> token替换为对应的feature embedding
        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        cur_video_idx = 0
        cur_audio_idx = 0
        assert (
            sum([(cur == IMAGE_TOKEN_INDEX).sum() for cur in input_ids])
            + sum([(IMAGE_TOKEN_INDEX not in cur) for cur in input_ids])
            + sum([(cur == VIDEO_TOKEN_INDEX).sum() for cur in input_ids])
            + sum([(VIDEO_TOKEN_INDEX not in cur) for cur in input_ids])
            == len(image_features)
        ), input_ids
        assert (
            sum([(cur == AUDIO_TOKEN_INDEX).sum() for cur in input_ids])
            + sum([(AUDIO_TOKEN_INDEX not in cur) for cur in input_ids])
            == len(audio_features) ## FIXME: debug
        ), input_ids

        image_features, video_features = image_features[:image_video_split_sizes[0]], image_features[image_video_split_sizes[0]:]
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum() # 当前sample里有多少个<image>
            num_videos = (cur_input_ids == VIDEO_TOKEN_INDEX).sum()
            num_audios = (cur_input_ids == AUDIO_TOKEN_INDEX).sum()
            if num_images == 0 and num_audios == 0 and num_videos==0: ## 假如没有<image>、<audio>、<video>，即纯文本
                cur_image_features = image_features[cur_image_idx]
                cur_audio_features = audio_features[cur_audio_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat(
                    [cur_input_embeds_1, cur_image_features[0:0], cur_audio_features[0:0]], dim=0
                )  ## 实际上就是纯文本的embedding
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                cur_audio_idx += 1
                cur_video_idx += 1
                continue

            image_audio_token_indices = (
                [-1]
                + torch.where(
                    (cur_input_ids == IMAGE_TOKEN_INDEX) | (cur_input_ids == AUDIO_TOKEN_INDEX) | (cur_input_ids == VIDEO_TOKEN_INDEX)
                )[0].tolist()
                + [cur_input_ids.shape[0]]
            )  ## 找到所有<image>和<audio>的位置，以及两边界
            cur_input_ids_noim_noau = []
            cur_labels = labels[batch_idx]
            cur_labels_noim_noau = []
            for i in range(len(image_audio_token_indices) - 1): ## 以 N 个<image>、<audio> token为分界，把input_ids分成 N+1 段
                cur_input_ids_noim_noau.append(
                    cur_input_ids[
                        image_audio_token_indices[i] + 1 : image_audio_token_indices[i + 1]
                    ]
                )
                cur_labels_noim_noau.append(
                    cur_labels[image_audio_token_indices[i] + 1 : image_audio_token_indices[i + 1]]
                )

            split_sizes = [x.shape[0] for x in cur_labels_noim_noau]
            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim_noau))  ## text embedding
            cur_input_embeds_no_im_no_au = torch.split(cur_input_embeds, split_sizes, dim=0) ## text embedding重新分成 N+1 段
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_v_start_end = []
            for i in range(num_images + num_audios + num_videos + 1): ## <image>、<audio>对应的embedding重新插入回两段中间
                cur_new_input_embeds.append(cur_input_embeds_no_im_no_au[i])
                cur_new_labels.append(cur_labels_noim_noau[i])
                if i < num_images + num_audios + num_videos:
                    if cur_input_ids[image_audio_token_indices[i + 1]] == IMAGE_TOKEN_INDEX:
                        cur_image_features = image_features[cur_image_idx] ## torch.Size(#frames*24*24, HIDDEN_SIZE)
                        cur_image_idx += 1 ## 用cur_image_idx而非batch_idx是为了考虑一个instance里有多个<image> token的情况
                        cur_new_input_embeds.append(cur_image_features)
                        cur_new_labels.append(
                            torch.full(
                                (cur_image_features.shape[0],),
                                IGNORE_INDEX,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        ) ## 用IGNORE_INDEX填充#frames*24*24个label
                    elif cur_input_ids[image_audio_token_indices[i + 1]] == VIDEO_TOKEN_INDEX:
                        cur_video_features = video_features[cur_video_idx]
                        cur_video_idx += 1
                        cur_new_input_embeds.append(cur_video_features)
                        cur_new_labels.append(
                            torch.full(
                                (cur_video_features.shape[0],),
                                IGNORE_INDEX,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                    elif cur_input_ids[image_audio_token_indices[i + 1]] == AUDIO_TOKEN_INDEX: ## TODO: 修改，参考上面img
                        cur_audio_features = audio_features[cur_audio_idx] ## torch.Size(2, HIDDEN_SIZE)
                        if state_labels is not None:
                            cur_state_label = state_labels[cur_audio_idx]
                        cur_audio_idx += 1
                        cur_new_input_embeds.append(cur_audio_features)
                        cur_new_labels.append(
                            torch.full(
                                (cur_audio_features.shape[0],),
                                IGNORE_INDEX,
                                device=cur_labels.device,
                                dtype=cur_labels.dtype,
                            )
                        )
                        if state_labels is not None:
                            cur_new_labels[-1][-1] = cur_state_label
                    else:
                        raise ValueError

            ## 下面两个if同478行（<image>和<audio>都没有），这里是有一个或两个的情况，把dummytensor过掉
            if (num_images != 0 or num_videos != 0) and num_audios == 0:
                cur_audio_features = audio_features[cur_audio_idx]
                cur_audio_idx += 1
                cur_new_input_embeds.append(cur_audio_features[0:0])
            if (num_audios != 0 or num_videos != 0) and num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_image_idx += 1
                cur_new_input_embeds.append(cur_image_features[0:0])
            if (num_images != 0 or num_audios != 0) and num_videos == 0:
                cur_video_features = video_features[cur_video_idx]
                cur_video_idx += 1
                cur_new_input_embeds.append(cur_video_features[0:0])
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        ## 
        assert cur_image_idx == len(image_features)
        assert cur_audio_idx == len(audio_features)
        assert cur_video_idx == len(video_features)
        if state_labels is not None:
            assert cur_audio_idx == len(state_labels)
        
        ## 7. Truncate: 截断序列至最大长度
        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        # rank_print("Finishing Inserting")

        new_input_embeds = [x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]  ## 截断，只保留前 K 个token
        new_labels = [x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]
        
        ## 8. Padding: 把一个batch里的所有样本pad成相同长度max_len. TOLOOK
        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)
        # rank0_print("Prepare pos id")

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):  ## 把一个batch里的所有样本pad成相同长度max_len
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels  ## 如果在左边padding，那么就把label放在右边后cur_len位，前面位置默认0。其他同
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels   ## 如果在右边padding，那么就把label放在左边前cur_len位，后面位置默认0。其他同
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        ## 9. 对应4，如果一开始就是None，那中间5-8的处理都作废，还是None
        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        ## 10. PoSE: https://arxiv.org/abs/2309.10400
        if getattr(self.config, "use_pos_skipping", False) and self.training:
            position_ids = torch.arange(new_input_embeds.size(1), device=new_input_embeds.device).unsqueeze(0).to(new_input_embeds.device) ## [[0,1,2,3,4,5]]
            split_position = random.randint(0, new_input_embeds.size(1)) ## 2
            left_add = random.randint(0, self.config.pos_skipping_range) ## 3
            right_add = random.randint(left_add, self.config.pos_skipping_range) ## 5
            position_ids[:, :split_position] += left_add ## [[0+2,1+2, 2,3,4,5]]
            position_ids[:, split_position:] += right_add ## [[0+2,1+2, 2+5,3+5,4+5,5+5]]
        # import pdb; pdb.set_trace()
        # rank0_print("Finish preparing")
        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels, image_features # TODO: return image_features

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        videos: Optional[torch.FloatTensor] = None,
        video_sizes: Optional[List[List[int]]] = None,
        audios: Optional[torch.FloatTensor] = None,
        audio_srs: Optional[List[int]] = None,
        actions: Optional[List[int]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = None,
        cache_position=None,
        inference=False,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if True:
        # try:
            if actions is not None:
                return self.model_forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, use_cache, output_attentions, output_hidden_states, images, image_sizes, videos, video_sizes, audios, audio_srs, actions, return_dict, modalities, dpo_forward, cache_position, **kwargs)

            if inputs_embeds is None:
                (input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels, _) = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids, attention_mask, past_key_values, labels, images, videos, audios, modalities, image_sizes, video_sizes, audio_srs)

            if dpo_forward:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                )

                hidden_states = outputs[0]
                logits = self.lm_head(hidden_states)
                return logits, labels

            else:
                return super(LlavaGemmaForCausalLM, self).forward(
                    input_ids=input_ids, ## FIXME: None(training) or input_ids(inference)?
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                )
        if False:
        # except Exception as e:
            # save (kwargs.get('sources', None), e) to file
            with open('error.log', 'a') as f:
                f.write('\n\n'+str((kwargs.get('sources', None), e)))
            rank0_print(f"Error in {kwargs.get('sources', None)}")
            batch_size = input_ids.shape[0]
            ballast_sample = torch.load('ballast_sample.pt', map_location=input_ids.device)
            inputs_embeds, attention_mask, labels = ballast_sample['inputs_embeds'], ballast_sample['attention_mask'], ballast_sample['labels']
            input_embeds = inputs_embeds.repeat(batch_size, 1, 1)
            attention_mask = attention_mask.repeat(batch_size, 1, 1)
            labels = labels.repeat(batch_size, 1, 1)
            return super(LlavaGemmaForCausalLM, self).forward(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
    

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        videos: Optional[torch.FloatTensor] = None,
        audios: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        video_sizes: Optional[List[List[int]]] = None,
        audio_srs: Optional[List[int]] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        modalities = kwargs.pop("modalities", None)
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (inputs, position_ids, attention_mask, _, inputs_embeds, _, image_features) = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids, attention_mask, None, None, images, videos, audios, modalities, image_sizes, video_sizes, audio_srs) ## past_key_values=None, labels=None
        else:
            inputs_embeds = self.get_model().embed_tokens(input_ids)  ## 纯文本：直接token转embedding

        return super(LlavaGemmaForCausalLM, self).generate(position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs), image_features

    def model_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        videos: Optional[torch.FloatTensor] = None,
        video_sizes: Optional[List[List[int]]] = None,
        audios: Optional[torch.FloatTensor] = None,
        audio_srs: Optional[List[int]] = None,
        actions: Optional[List[int]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = None,
        cache_position=None,
        **kwargs,
    ):
        # 1. preprocess and get gemma output
        output_hidden_states = True
        if inputs_embeds is None:
            (_, position_ids, attention_mask, past_key_values, inputs_embeds, labels, image_features) = self.prepare_inputs_labels_for_multimodal(input_ids, position_ids, attention_mask, past_key_values, labels, images, videos, audios, modalities, image_sizes, video_sizes, audio_srs)

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        else:
            outputs = super(LlavaGemmaForCausalLM, self).forward(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        output_hidden_states = outputs.hidden_states  ## [layer_num, bs, seq_len, hidden_size]

        # 2. Get navigation token mask
        nav_token_mask = self._get_special_token_mask(labels)

        # 3. Process hidden states and get hidden_states corresponding to special tokens
        output_hidden_states, nav_embeddings_list = self._process_hidden_states(output_hidden_states, nav_token_mask, 0) # (bs, hidden_size)
        # TODO: how to store traj_embeddings for episode?

        # 4. Generate action sequences
        obs_feature = image_features[-1][:-1] # [n, (576+1, HIDDEN_SIZE)] → (576, HIDDEN_SIZE)
        # actions_pred = self._generate_actions(nav_embeddings_list, obs_feature).float() # (bs, action_num, action_dim) v3
        actions_pred = self._generate_actions(nav_embeddings_list).float() # (bs, action_num, action_dim)
        actions_label = actions
        actions_label = torch.cat(actions_label, dim=0).long()  # (bs*action_num)
        action_loss = F.cross_entropy(actions_pred.view(-1, self.model.action_head.action_dim), actions_label.view(-1))

        # 5. calculate losses
        text_loss = outputs.loss * self.text_loss_weight
        action_loss = action_loss * self.action_loss_weight
        loss = text_loss + action_loss

        loss_dict = {
            "loss": loss,
            "text_loss": text_loss,
            "action_loss": action_loss,
        }
        return CausalLMOutputWithPast(
            loss=loss_dict,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    

    def evaluate(self, **kwargs):
        with torch.no_grad():
            # 1. Get Gemma output
            outputs, image_features = self.generate(**kwargs, output_hidden_states=True, return_dict_in_generate=True)
            hidden_states = outputs.hidden_states
            output_ids = outputs.sequences

            # 1.5 FIXME: process hidden states(tmp process)
            # hidden_states = [token_hidden_state[-1] for token_hidden_state in outputs.hidden_states] # has (seq_len, layer_num) elements, each shape is (bs, 1, hidden_size) except the first
            # hidden_states[0] = hidden_states[0][:, -1:, :]  ## [bs, input_len, hidden_size] → [bs, 1, hidden_size] 
            # output_hidden_states = torch.cat(hidden_states, dim=-2)[None,:,:,:]  ## [1, bs, seq_len, hidden_size] 

            input_hidden_states = hidden_states[0][-1] # [bs, input_seq_len, hidden_size]
            output_hidden_states_list = [token_hidden_state[-1] for token_hidden_state in hidden_states[1:]] # the last token has no hidden states
            hack_last_token_hidden_states = torch.zeros((1, 1, HIDDEN_SIZE), dtype=input_hidden_states.dtype, device=input_hidden_states.device)
            output_hidden_states_list.append(hack_last_token_hidden_states)  # output_seq_len * [bs, 1, hidden_size]
            output_hidden_states = torch.cat(output_hidden_states_list, dim=-2).unsqueeze(0)  # [1, bs, output_seq_len, hidden_size] "1" is hack layer num for less memory

            try:
                # 2. Get navigation token mask
                nav_token_mask = self._get_special_token_mask(output_ids)

                # 3. Process hidden states and get hidden_states corresponding to special tokens
                output_hidden_states, nav_embeddings_list = self._process_hidden_states(output_hidden_states, nav_token_mask, 0) # (bs, hidden_size)

                # 4. Generate action sequences
                obs_feature = image_features[-1][:-1] # [n, (576+1, HIDDEN_SIZE)] → (576, HIDDEN_SIZE)
                # actions_pred = self._generate_actions(nav_embeddings_list, obs_feature).float() # (bs, action_num, action_dim) v3
                actions_pred = self._generate_actions(nav_embeddings_list).float() # (bs, action_num, action_dim) v2
            except:
                actions_pred = None
            
        return output_ids, actions_pred
