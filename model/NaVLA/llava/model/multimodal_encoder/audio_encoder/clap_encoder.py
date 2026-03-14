import argparse
import yaml
import sys
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from llava.utils import rank0_print
from .htsat import HTSATWrapper


def get_audio_encoder(name: str):
    if name == "HTSAT":
        return HTSATWrapper
    else:
        raise Exception('The audio encoder name {} is incorrect or not supported'.format(name))


class Projection(nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float=0.5) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_in, d_out, bias=False)
        self.linear2 = nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed1 = self.linear1(x)
        embed2 = self.drop(self.linear2(F.gelu(embed1)))
        embeds = self.layer_norm(embed1 + embed2)
        return embeds


class AudioEncoder(nn.Module):
    def __init__(self, audioenc_name:str, d_in: int, d_out: int, sample_rate: int, window_size: int,
            hop_size: int, mel_bins: int, fmin: int, fmax: int, classes_num: int) -> None:
        super().__init__()

        audio_encoder = get_audio_encoder(audioenc_name)

        self.base = audio_encoder(
            sample_rate, window_size,
            hop_size, mel_bins, fmin, fmax,
            classes_num, d_in)

        self.projection = Projection(d_in, d_out)

    def forward(self, x):
        out_dict = self.base(x)
        audio_features, audio_classification_output = out_dict['embedding'], out_dict['clipwise_output']
        projected_vec = self.projection(audio_features)
        return projected_vec, audio_classification_output


class CLAPAudioEncoder(nn.Module):
    def __init__(self, version='2023', device='cuda', delay_load=True):
        super().__init__()
        self.version = version
        self._device = device
        self.np_str_obj_array_pattern = re.compile(r'[SaUO]')
        self.config_as_str = (Path(__file__).parent / f"config_{version}.yml").read_text()
        self.encoder, self.args = self.initialize_encoder()

    def read_config_as_args(self,config_path,args=None,is_config_str=False):
        return_dict = {}

        if config_path is not None:
            if is_config_str:
                yml_config = yaml.load(config_path, Loader=yaml.FullLoader)
            else:
                with open(config_path, "r") as f:
                    yml_config = yaml.load(f, Loader=yaml.FullLoader)

            if args != None:
                for k, v in yml_config.items():
                    if k in args.__dict__:
                        args.__dict__[k] = v
                    else:
                        sys.stderr.write("Ignored unknown parameter {} in yaml.\n".format(k))
            else:
                for k, v in yml_config.items():
                    return_dict[k] = v

        args = args if args != None else return_dict
        return argparse.Namespace(**args)
    
    def initialize_encoder(self):
        args = self.read_config_as_args(self.config_as_str, is_config_str=True)
        encoder = AudioEncoder(
            audioenc_name=args.audioenc_name,
            d_in=args.out_emb,
            d_out=args.d_proj,
            sample_rate=args.sampling_rate,
            window_size=args.window_size,
            hop_size=args.hop_size,
            mel_bins=args.mel_bins,
            fmin=args.fmin,
            fmax=args.fmax,
            classes_num=args.num_classes
        )
        return encoder, args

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

        rank0_print("Loading CLAP audio encoder from checkpoint: {}".format(ckpt_path))
        model_state_dict = torch.load(ckpt_path, map_location=device_map)['model']
        audio_encoder_weights = {k.split('audio_encoder.')[1]: v for k, v in model_state_dict.items() if 'audio_encoder' in k}
        metadata = getattr(audio_encoder_weights, "_metadata", None)
        if is_deepspeed_zero3_enabled():
            load(self.encoder, audio_encoder_weights, prefix="", metadata=metadata)
        else:
            missing_keys, unexpected_keys = self.encoder.load_state_dict(audio_encoder_weights, strict=False)
            rank0_print("Missing keys:", missing_keys)       # 打印缺失的键（模型中没有对应的参数）
            rank0_print("Unexpected keys:", unexpected_keys) # 打印意外的键（checkpoint中多出的参数）
        total_params = sum(p.numel() for p in self.encoder.parameters()) / 2**20
        rank0_print("Total params(M):", total_params)

        self.encoder.to(device_map)
        self.encoder.eval()

    def forward(self, audios): 
        """ audios: [batch_size, 1, 44100*7] 
            ensure that the given audios is 44100 Hz, 7 seconds long, and mono channel
        """
        audios = audios.reshape(audios.shape[0], audios.shape[2])
        outputs = self.encoder(audios)[0]
        return outputs

    @property
    def hidden_size(self):
        return 1024