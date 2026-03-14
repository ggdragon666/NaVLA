from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import clip
import numpy as np
import torch
from gym import spaces
from gym.spaces import Dict as SpaceDict
from habitat import logger
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.rl.ddppo.policy.resnet import resnet18
from habitat_baselines.rl.ddppo.policy.resnet_policy import ResNetEncoder
from habitat_baselines.rl.models.rnn_state_encoder import (
    build_rnn_state_encoder,
)
from habitat_baselines.rl.ppo import Net, NetPolicy
from habitat_baselines.utils.common import get_num_actions
from torch import nn as nn
from torchvision import transforms as T

from minav_bench.task.sensors import (
    InstructionSensor,
    AudioSensor,
    ImageSensor,
    BertInstructionSensor,
    CacheImageSensor,
    CacheImageGoalSensor,
    BertTextSensor,
    ClipObjectSensor
)

from habitat.tasks.nav.nav import (
    EpisodicCompassSensor,
    EpisodicGPSSensor,
    HeadingSensor,
    ImageGoalSensor,
    IntegratedPointGoalGPSAndCompassSensor,
    PointGoalSensor,
    ProximitySensor
)

# from minav_bench.models.encoders.instruction_encoder import InstructionEncoder
from minav_bench.models.encoders.audio_encoder.spatial_ast_encoder import SpatialASTEncoder
from minav_bench.models.encoders.clip_encoder import CLIPVisionTower
from minav_bench.models.encoders.audio_cnn import AudioCNN

from transformers import BertModel, BertTokenizer

@baseline_registry.register_policy(name="MinavClipPolicy")
class MinavClipPolicy(NetPolicy):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space,
        hidden_size: int = 512,
        num_recurrent_layers: int = 1,
        rnn_type: str = "GRU",
        policy_config: "DictConfig" = None,
        aux_loss_config: Optional["DictConfig"] = None,
        add_clip_linear_projection: bool = False,
        depth_ckpt: str = "",
        **kwargs,
    ):
        if policy_config is not None:
            discrete_actions = (
                policy_config.action_distribution_type == "categorical"
            )
            self.action_distribution_type = (
                policy_config.action_distribution_type
            )
        else:
            discrete_actions = True
            self.action_distribution_type = "categorical"

        super().__init__(
            LSTMNet(
                observation_space=observation_space,
                action_space=action_space,  # for previous action
                hidden_size=hidden_size,
                num_recurrent_layers=num_recurrent_layers,
                rnn_type=rnn_type,
                discrete_actions=discrete_actions,
                add_clip_linear_projection=add_clip_linear_projection,
                # depth_ckpt=depth_ckpt,
            ),
            action_space=action_space,
            policy_config=policy_config,
            aux_loss_config=aux_loss_config,
        )

    @classmethod
    def from_config(
        cls,
        config: "DictConfig",
        observation_space: spaces.Dict,
        action_space,
        **kwargs,
    ):
        # Exclude cameras for rendering from the observation space.
        ignore_names: List[str] = []
        for agent_config in config.habitat.simulator.agents.values():
            ignore_names.extend(
                agent_config.sim_sensors[k].uuid
                for k in config.habitat_baselines.video_render_views
                if k in agent_config.sim_sensors
            )
        filtered_obs = spaces.Dict(
            OrderedDict(
                (
                    (k, v)
                    for k, v in observation_space.items()
                    if k not in ignore_names
                )
            )
        )
        try:
            """TODO: Eventually eliminate this check. Safeguard for loading
            configs from checkpoints created before commit where depth_ckpt was
            added to OVONPolicyConfig
            """
            depth_ckpt = config.habitat_baselines.rl.policy.depth_ckpt
        except:
            depth_ckpt = ""
        try:
            late_fusion = config.habitat_baselines.rl.policy.late_fusion
        except:
            late_fusion = False
        return cls(
            observation_space=filtered_obs,
            action_space=action_space,
            hidden_size=config.habitat_baselines.rl.ppo.hidden_size,
            rnn_type=config.habitat_baselines.rl.ddppo.rnn_type,
            num_recurrent_layers=config.habitat_baselines.rl.ddppo.num_recurrent_layers,
            backbone=config.habitat_baselines.rl.ddppo.backbone,
            policy_config=config.habitat_baselines.rl.policy,
            aux_loss_config=config.habitat_baselines.rl.auxiliary_losses,
            add_clip_linear_projection=config.habitat_baselines.rl.policy.add_clip_linear_projection,
            depth_ckpt=depth_ckpt,
            late_fusion=late_fusion,
        )


class ResNetCLIPEncoder(nn.Module):
    def __init__(
        self,
        backbone_type="attnpool",
        clip_model="RN50"
    ):
        super().__init__()

        self.backbone_type = backbone_type
        model, preprocess = clip.load(clip_model)

        preprocess_transforms = [
            # resize and center crop to 224
            preprocess.transforms[0],
            preprocess.transforms[1],
        ]

        preprocess_transforms.extend(
            [
                # already tensor, but want float
                T.ConvertImageDtype(torch.float),
                # normalize with CLIP mean, std
                preprocess.transforms[4],
            ]
        )
        self.preprocess = T.Compose(preprocess_transforms)
        # expected output: H x W x C (np.float32)

        self.backbone = model.visual


        self.depth_backbone = None
        depth_size = 0
        
        if "none" in backbone_type:
            self.backbone.attnpool = nn.Identity()
            self.output_shape = (2048, 7, 7)
        elif self.using_both_clip_avg_attn_pool:
            # Adds an avg pooling head in parallel to final attention layer
            self.backbone.adaptive_avgpool = nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=(1, 1)), nn.Flatten()
            )
            self.output_shape = (1024 + 2048,)  # attnpool + avgpool

            # Overwrite forward method to return both attnpool and avgpool
            # concatenated together (attnpool + avgpool).
            bound_method = forward_avg_attn_pool.__get__(
                self.backbone, self.backbone.__class__
            )
            setattr(self.backbone, "forward", bound_method)
        elif self.using_only_clip_avgpool:
            self.backbone.attnpool = nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=(1, 1)), nn.Flatten()
            )
            self.output_shape = (2048 + depth_size,)
        elif self.using_only_clip_attnpool:
            self.output_shape = (1024 + depth_size,)

        for param in self.backbone.parameters():
            param.requires_grad = False
        for module in self.backbone.modules():
            if "BatchNorm" in type(module).__name__:
                module.momentum = 0.0
        self.backbone.eval()

    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        image=obs['rgb']
        cnn_input = []
        rgb_observations = image
        rgb_observations = rgb_observations.permute(
            0, 3, 1, 2
        )  # BATCH x CHANNEL x HEIGHT X WIDTH
        if isinstance(image, list):
            rgb_observations = torch.stack(
                [self.preprocess(rgb_image) for rgb_image in rgb_observations]
            )  # [BATCH x CHANNEL x HEIGHT X WIDTH] in torch.float32
        else:
            rgb_observations = self.preprocess(rgb_observations)
        rgb_x = self.backbone(rgb_observations)
        cnn_input.append(rgb_x.type(torch.float32))

        x = torch.cat(cnn_input, dim=1)
        return x

    @property
    def using_only_clip_attnpool(self):
        return "attnpool" in self.backbone_type

    @property
    def using_only_clip_avgpool(self):
        return "avgpool" in self.backbone_type

    @property
    def using_both_clip_avg_attn_pool(self):
        return "avgattnpool" in self.backbone_type


class LSTMNet(Net):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space,
        hidden_size: int,
        num_recurrent_layers: int,
        rnn_type: str,
        discrete_actions: bool = True,
        vocab_size: int = 4679, 
        embedding_size: int = 512,
        lstm_hidden_size: str = 512,
        add_clip_linear_projection: bool = False,
        add_language_linear_projection: bool = False,
        add_instance_linear_projection: bool = False,

    ):
        super().__init__()
        self.prev_action_embedding: nn.Module
        self.discrete_actions = discrete_actions
        self._n_prev_action = 32

        if discrete_actions:
            self.prev_action_embedding = nn.Embedding(
                action_space.n + 1, self._n_prev_action
            )
        else:
            num_actions = get_num_actions(action_space)
            self.prev_action_embedding = nn.Linear(
                num_actions, self._n_prev_action
            )
        self._n_prev_action = 32
        rnn_input_size = self._n_prev_action  # test

        self.visual_encoder = ResNetCLIPEncoder()
        # clip encoder frozen
        self.visual_encoder.requires_grad_(False)

        self.visual_projector = nn.Sequential(
            nn.Linear(self.visual_encoder.output_shape[0], hidden_size),
            nn.ReLU(True),
        )

        rnn_input_size+=hidden_size


        # if 'depth' in observation_space.spaces:
        #     depth_space = SpaceDict(
        #         {
        #             "depth": spaces.Box(
        #                 low=0.0, high=1.0, shape=(256, 256, 1), dtype=np.float32
        #             ),
        #         }
        #     )
        #     self.depth_encoder = ResNetEncoder(
        #         depth_space,
        #         32,
        #         32,
        #         128,
        #         make_backbone=resnet18,
        #     )

        #     flat_output_shape = 2048
        #     self.depth_visual_fc = nn.Sequential(
        #         nn.Flatten(),
        #         nn.Linear(flat_output_shape, hidden_size),
        #         nn.ReLU(True),
        #     )

        #     rnn_input_size+=hidden_size

        if HeadingSensor.cls_uuid in observation_space.spaces:
            input_heading_dim = (
                observation_space.spaces[HeadingSensor.cls_uuid].shape[0] + 1
            )
            assert input_heading_dim == 2, "Expected heading with 2D rotation."
            self.heading_embedding = nn.Linear(input_heading_dim, 32)
            rnn_input_size += 32

        if EpisodicGPSSensor.cls_uuid in observation_space.spaces:
            input_gps_dim = observation_space.spaces[
                EpisodicGPSSensor.cls_uuid
            ].shape[0]
            self.gps_embedding = nn.Linear(input_gps_dim, 32)
            rnn_input_size += 32

        # Only fuse the 1D state inputs. Other inputs are processed by the
        # visual encoder
        if IntegratedPointGoalGPSAndCompassSensor.cls_uuid in observation_space.spaces:
            input_pointgoal_dim = observation_space.spaces[
                IntegratedPointGoalGPSAndCompassSensor.cls_uuid
            ].shape[0]
            self.pointgoal_embedding = nn.Linear(input_pointgoal_dim, 32)
            rnn_input_size += 32

        if ImageSensor.cls_uuid in observation_space.spaces:
            self.image_projector = nn.Sequential(
                nn.Linear(self.visual_encoder.output_shape[0], 32)
            )
            rnn_input_size += 32*5

        if CacheImageSensor.cls_uuid in observation_space.spaces:
            self.image_projector = nn.Sequential(
                nn.Linear(1024, 512)
            )

            rnn_input_size += 512

        if CacheImageGoalSensor.cls_uuid in observation_space.spaces:
            self.cache_image_goal_projector = nn.Sequential(
                nn.Linear(1024, 512)
            )
            rnn_input_size += 512

        if BertTextSensor.cls_uuid in observation_space.spaces:
            self.bert_projector = nn.Sequential(
                nn.Linear(768, 512)
            )
            rnn_input_size += 512

        if ClipObjectSensor.cls_uuid in observation_space.spaces:
            self.clip_object_projector = nn.Sequential(
                nn.Linear(1024, 512)
            )
            rnn_input_size += 512

        if BertInstructionSensor.cls_uuid in observation_space.spaces:
            self.bert = BertModel.from_pretrained("bert-base-uncased")
            self.bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            special_token='<image>'
            self.bert_tokenizer.add_tokens([special_token])
            self.bert.resize_token_embeddings(len(self.bert_tokenizer))
            self.token_id = self.bert_tokenizer.convert_tokens_to_ids('<image>')
            self.bert.requires_grad_(False)
            # self.bert_linear = nn.Linear(768, 256)

            self.bert.embeddings.word_embeddings.requires_grad_(True)
            embedding_size=768
            self.lstm = nn.LSTM(
                input_size=embedding_size,
                hidden_size=256,
                bidirectional=False
            )

            rnn_input_size += 256

        if InstructionSensor.cls_uuid in observation_space.spaces:
            self.lstm = nn.LSTM(
                embedding_size,
                lstm_hidden_size,
                bidirectional=False
            )
            self.embedding_layer = nn.Embedding(
                        num_embeddings=vocab_size,
                        embedding_dim=embedding_size,
                        padding_idx=0,
                    )

            rnn_input_size += 512

        if AudioSensor.cls_uuid in observation_space.spaces:
            # model_config = {
            #     "llm_name": "llama-2-7b",
            #     "llm_path": "https://huggingface.co/meta-llama/Llama-2-7b-hf", # 
            #     "encoder_name": "SpatialAST",
            #     "encoder_ckpt": "data/Audio/SpatialAudio/SpatialAST/finetuned.pth",
            # }
            # self.spatial_encoder = SpatialASTEncoder()
            # self.spatial_encoder.load_model(model_config["encoder_ckpt"], device_map="cuda")
            # self.spatial_projector = nn.Sequential(  ## TODO: check dimensions
            #     nn.Linear(self.spatial_encoder.hidden_size, 1024),
            #     nn.ReLU(),
            #     nn.Linear(1024, 512)
            # )

            # # audio encoder frozen
            # self.spatial_encoder.requires_grad_(False)
            self.audio_encoder = AudioCNN(observation_space, 256, AudioSensor.cls_uuid)

            rnn_input_size += 256

        self._hidden_size = hidden_size

        self.state_encoder = build_rnn_state_encoder(
            rnn_input_size,
            self._hidden_size,
            rnn_type=rnn_type,
            num_layers=num_recurrent_layers,
        )

        self.train()

    @property
    def output_size(self):
        return self._hidden_size

    @property
    def is_blind(self):
        return self.visual_encoder.is_blind

    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers

    @property
    def perception_embedding_size(self):
        return self._hidden_size

    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        rnn_hidden_states,
        prev_actions,
        masks,
        rnn_build_seq_info: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x = []
        aux_loss_state = {}
        visual_feats = self.visual_encoder(observations)
        x.append(self.visual_projector(visual_feats))

        # if 'depth' in observations:
        #     # depth_image=observations['depth']
        #     depth_feats = self.depth_encoder(observations)
        #     x.append(self.depth_visual_fc(depth_feats))

        # depth_embedding = self.depth_encoder(observations)
        if IntegratedPointGoalGPSAndCompassSensor.cls_uuid in observations:
            goal_observations = observations[IntegratedPointGoalGPSAndCompassSensor.cls_uuid]
            x.append(self.pointgoal_embedding(goal_observations))

        if ImageSensor.cls_uuid in observations:
            images=observations[ImageSensor.cls_uuid]
            b, n, h, w, c = images.shape
            images = images.reshape(-1,224,224,3)
            images_feats = self.visual_encoder(images)
            out = self.image_projector(images_feats)
            out = out.reshape(b,-1)
            x.append(out)

        if CacheImageGoalSensor.cls_uuid in observations:
            image_features = observations[CacheImageGoalSensor.cls_uuid]
            # image_mask = torch.any(image_features != 0, dim=2)
            image_features = self.cache_image_goal_projector(image_features)
            x.append(image_features)
            #判断iamges个数

        if HeadingSensor.cls_uuid in observations:
            sensor_observations = observations[HeadingSensor.cls_uuid]
            sensor_observations = torch.stack(
                [
                    torch.cos(sensor_observations[0]),
                    torch.sin(sensor_observations[0]),
                ],
                -1,
            )
            x.append(self.heading_embedding(sensor_observations))

        if EpisodicGPSSensor.cls_uuid in observations:
            x.append(
                self.gps_embedding(observations[EpisodicGPSSensor.cls_uuid])
            )


        if BertInstructionSensor.cls_uuid in observations:
            assert CacheImageSensor.cls_uuid in observations
            tokens=observations[BertInstructionSensor.cls_uuid]
            word_embedding = self.bert.embeddings.word_embeddings(tokens)
            word_mask=self.token_id==tokens
            try:
                word_embedding[word_mask] = image_features[image_mask]
            except Exception as e:
                print()
                
            lengths = (tokens != 0.0).long().sum(dim=1).cpu()

            packed_seq = nn.utils.rnn.pack_padded_sequence(
                word_embedding, lengths, batch_first=True, enforce_sorted=False
            )
            output, final_state = self.lstm(packed_seq)
            final_state = final_state[0].squeeze(0)
            x.append(final_state)
            # output=self.bert(inputs_embeds=word_embedding)
            # x.append(self.bert_linear(output.pooler_output))

        if InstructionSensor.cls_uuid in observations:
            instruction = observations[InstructionSensor.cls_uuid]
            lengths = (instruction != 0.0).long().sum(dim=1)
            instruction = self.embedding_layer(instruction)

            lengths = (instruction != 0.0).long().sum(dim=2)
            lengths = (lengths != 0.0).long().sum(dim=1).cpu()

            packed_seq = nn.utils.rnn.pack_padded_sequence(
                instruction, lengths, batch_first=True, enforce_sorted=False
            )

            output, final_state = self.lstm(packed_seq)
            final_state = final_state[0].squeeze(0)
            x.append(final_state)

        if AudioSensor.cls_uuid in observations:
            audios_spatial=observations[AudioSensor.cls_uuid]
            # bs = audios_spatial.shape[0]
            spatial_features = self.audio_encoder(audios_spatial)
            # spatial_features = spatial_features[:, 1, :].reshape(bs, -1)
            # spatial_features = self.spatial_projector(spatial_features)
            x.append(spatial_features)

        if ClipObjectSensor.cls_uuid in observations:
            clip_obj=observations[ClipObjectSensor.cls_uuid]
            x.append(self.clip_object_projector(clip_obj))

            
        if BertTextSensor.cls_uuid in observations:
            text=observations[BertTextSensor.cls_uuid]
            x.append(self.bert_projector(text))

        prev_actions = prev_actions.squeeze(-1)
        start_token = torch.zeros_like(prev_actions)
        # The mask means the previous action will be zero, an extra dummy action
        prev_actions = self.prev_action_embedding(
            torch.where(masks.view(-1), prev_actions + 1, start_token)
        )

        x.append(prev_actions)

        out = torch.cat(x, dim=1)
        out, rnn_hidden_states = self.state_encoder(
            out, rnn_hidden_states, masks, rnn_build_seq_info
        )
        aux_loss_state["rnn_output"] = out

        return out, rnn_hidden_states, aux_loss_state

def forward_avg_attn_pool(self, x):
    """
    Adapted from https://github.com/openai/CLIP/blob/d50d76daa670286dd6cacf3bcd80b5e4823fc8e1/clip/model.py#L138
    Expects a batch of images where the batch number is even. The whole batch
    is passed through all layers except the last layer; the first half of the
    batch will be passed through avgpool and the second half will be passed
    through attnpool. The outputs of both pools are concatenated returned.
    """

    assert hasattr(self, "adaptive_avgpool")
    assert x.shape[0] % 2 == 0, "Batch size must be even"

    def stem(x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.avgpool(x)
        return x

    x = x.type(self.conv1.weight.dtype)
    x = stem(x)
    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.layer4(x)
    x_avgpool, x_attnpool = x.chunk(2, dim=0)
    x_avgpool = self.adaptive_avgpool(x_avgpool)
    x_attnpool = self.attnpool(x_attnpool)

    return x_avgpool, x_attnpool