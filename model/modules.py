import sys
sys.path.append('model/NaVLA/llava/model/multimodal_encoder')
import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from audio_encoder.spatial_ast_encoder import BinauralEncoder

class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, select_layer=-2, select_feature="patch", device="cuda", delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = select_layer
        self.select_feature = select_feature

        if not delay_load:
            print(f"Loading vision tower: {vision_tower}")
            self.load_model(device)
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print("{} is already loaded, `load_model` called again, skipping.".format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)
        total_params = sum(p.numel() for p in self.vision_tower.parameters()) / 2**20

        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        select_feature_type = self.select_feature

        if self.select_feature in ["slicefour_patch", "slicefour_cls_patch"]:
            select_every_k_layer = len(image_forward_outs.hidden_states) // 4
            image_features = torch.cat([image_forward_outs.hidden_states[i] for i in range(select_every_k_layer + self.select_layer, len(image_forward_outs.hidden_states), select_every_k_layer)], dim=-1)
            select_feature_type = select_feature_type.replace("slicefour_", "")
        elif self.select_feature in ["slice_m25811_f6_patch", "slice_m25811_f6_cls_patch"]:
            select_layers = [-2, -5, -8, -11, 6]
            image_features = torch.cat([image_forward_outs.hidden_states[i] for i in select_layers], dim=-1)
            select_feature_type = select_feature_type.replace("slice_m25811_f6_", "")
        else:
            image_features = image_forward_outs.hidden_states[self.select_layer]  ## 把CLIP输出的倒数第二层feature作为image feature

        if select_feature_type == "patch":
            image_features = image_features[:, 1:]  ## 把CLS token去掉
        elif select_feature_type == "cls_patch":
            image_features = image_features
        else:
            raise ValueError(f"Unexpected select feature: {select_feature_type}")
        return image_features

    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
        else:
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
            image_features = self.feature_select(image_forward_outs).to(images.dtype)

        return image_features

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        _hidden_size = self.config.hidden_size
        if "slicefour" in self.select_feature:
            _hidden_size *= 4
        if "slice_m25811_f6" in self.select_feature:
            _hidden_size *= 5
        return _hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        _num_patches = (self.config.image_size // self.config.patch_size) ** 2
        if "cls_patch" in self.select_feature:
            _num_patches += 1
        return _num_patches

    @property
    def image_size(self):
        return self.config.image_size
    

class SpatialASTEncoder(nn.Module):
    def __init__(self, device='cuda', **kwargs):
        super().__init__()
        from functools import partial
        self.encoder = BinauralEncoder(
            num_classes=355, drop_path_rate=0.1, num_cls_tokens=3,
            patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, 
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )
        self._device = device

    def load_model(self, ckpt_path, device_map=None):
        from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
        error_msgs = []
        def load(module: nn.Module, state_dict, prefix="", metadata=None):
            local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
            args = (state_dict, prefix, local_metadata, True, [], [], error_msgs)
            # Parameters of module and children will start with prefix. We can exit early if there are none in this
            # state_dict
            if len([key for key in state_dict if key.startswith(prefix)]) > 0:
                if is_deepspeed_zero3_enabled():
                    import deepspeed

                    # In sharded models, each shard has only part of the full state_dict, so only gather
                    # parameters that are in the current state_dict.
                    named_parameters = dict(module.named_parameters(prefix=prefix[:-1], recurse=False))
                    params_to_gather = [named_parameters[k] for k in state_dict.keys() if k in named_parameters]
                    if len(params_to_gather) > 0:
                        # because zero3 puts placeholders in model params, this context
                        # manager gathers (unpartitions) the params of the current layer, then loads from
                        # the state dict and then re-partitions them again
                        with deepspeed.zero.GatheredParameters(params_to_gather, modifier_rank=0):
                            if torch.distributed.get_rank() == 0:
                                module._load_from_state_dict(*args)
                else:
                    module._load_from_state_dict(*args)

            for name, child in module._modules.items():
                if child is not None:
                    load(child, state_dict, prefix + name + ".")

        print("Loaded SpatialAST audio encoder from checkpoint: {}".format(ckpt_path))
        model_state_dict = torch.load(ckpt_path, map_location=device_map)['model']
        metadata = getattr(model_state_dict, "_metadata", None)
        if is_deepspeed_zero3_enabled():
            load(self.encoder, model_state_dict, prefix="", metadata=metadata)
        else:
            missing_keys, unexpected_keys = self.encoder.load_state_dict(model_state_dict, strict=False)
            print("Missing keys:", missing_keys)       # 打印缺失的键（模型中没有对应的参数）
            print("Unexpected keys:", unexpected_keys) # 打印意外的键（checkpoint中多出的参数）
        total_params = sum(p.numel() for p in self.encoder.parameters()) / 2**20
        print("Total params(M):", total_params)

    def forward(self, waveforms):
        outputs = self.encoder(waveforms)
        outputs_feature = outputs['feature']
        return outputs_feature

    @property
    def hidden_size(self):
        return 768

if __name__ == '__main__':
    # test CLIPVisionTower
    from PIL import Image
    batch_size = 4
    ckpt_clip = "ckpt/clip-vit-large-patch14-336"
    image_encoder = CLIPVisionTower(ckpt_clip)
    print(image_encoder.image_size)
    # image_hack = torch.randn(batch_size, 3, 336, 336)
    image = Image.open('tmp/1.png').convert("RGB")
    image = image_encoder.image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    image_feat = image_encoder(image)
    print(image_feat.shape) # [bs, 576, 1024]

    # test SpatialASTEncoder
    ckpt_audio = 'data/Audio/SpatialAudio/SpatialAST/finetuned.pth'
    audio_encoder = SpatialASTEncoder()
    audio_encoder.load_model(ckpt_audio, device_map="cuda")
    print(audio_encoder.hidden_size)
    audio_hack = torch.randn(batch_size, 2, 32000)
    audio_feat = audio_encoder(audio_hack)
    print(audio_feat.shape) # [bs, 515, 768]
    print('111')