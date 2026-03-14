import math
import torch
import torch.nn as nn

from llava.model.multimodal_encoder.audio_encoder.stft import STFT, LogmelFilterBank
# from timm.models.layers import to_2tuple, DropPath, trunc_normal_
from timm.models.layers import to_2tuple, DropPath
from torch.nn.init import normal_ as trunc_normal_
from llava.utils import rank0_print


def conv3x3(in_channels, out_channels, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

class HybridEmbed(nn.Module):
    """ CNN Feature Map Embedding
    Extract feature map from CNN, flatten, project to embedding dim.
    """
    def __init__(self, backbone, img_size=224, feature_size=None, in_chans=3, embed_dim=768):
        super().__init__()
        assert isinstance(backbone, nn.Module)
        img_size = to_2tuple(img_size)
        self.img_size = img_size
        self.backbone = backbone
        if feature_size is None:
            with torch.no_grad():
                # FIXME this is hacky, but most reliable way of determining the exact dim of the output feature
                # map for all networks, the feature metadata has reliable channel and stride info, but using
                # stride to calc feature dim requires info about padding of each stage that isn't captured.
                training = backbone.training
                if training:
                    backbone.eval()
                o = self.backbone(torch.zeros(1, in_chans, img_size[0], img_size[1]))[-1]
                feature_size = o.shape[-2:]
                feature_dim = o.shape[1]
                backbone.train(training)
        else:
            feature_size = to_2tuple(feature_size)
            feature_dim = self.backbone.feature_info.channels()[-1]
        self.num_patches = feature_size[0] * feature_size[1]
        self.proj = nn.Linear(feature_dim, embed_dim)

    def forward(self, x):
        x = self.backbone(x)[-1]
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x
    
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)


    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn
      
class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x, attn = self.attn(self.norm1(x))  # Get both the output and attention scores
        x = x + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, attn
    
class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PatchEmbed_new(nn.Module):
    """ Flexible Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, stride=10):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride) # with overlapped patches
        _, _, h, w = self.get_output_shape(img_size) # n, emb_dim, h, w
        self.patch_hw = (h, w)
        self.num_patches = h*w

    def get_output_shape(self, img_size):
        return self.proj(torch.randn(1, self.in_chans, img_size[0], img_size[1])).shape 

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.proj(x) # 32, 1, 1024, 128 -> 32, 768, 101, 12
        x = x.flatten(2) # 32, 768, 101, 12 -> 32, 768, 1212
        x = x.transpose(1, 2) # 32, 768, 1212 -> 32, 1212, 768
        return x


class _VisionTransformer(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., hybrid_backbone=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        
        self.norm = norm_layer(embed_dim)

        # NOTE as per official impl, we could have a pre-logits representation dense layer + tanh here
        #self.repr = nn.Linear(embed_dim, representation_size)
        #self.repr_act = nn.Tanh()

        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x[:, 0]

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


class PatchEmbed_new(nn.Module):
    """ Flexible Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, stride=10):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride) # with overlapped patches
        # _, _, h, w = self.get_output_shape(img_size) # n, emb_dim, h, w
        _, _, h, w = 1, embed_dim, math.floor((img_size[0]-patch_size[0])/stride[0]+1), math.floor((img_size[1]-patch_size[1])/stride[1]+1)
        self.patch_hw = (h, w)
        self.num_patches = h*w

    def get_output_shape(self, img_size):
        return self.proj(torch.randn(1, self.in_chans, img_size[0], img_size[1])).shape # error when using zero3

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.proj(x) # 32, 1, 1024, 128 -> 32, 768, 64, 8
        x = x.flatten(2) # 32, 768, 64, 8 -> 32, 768, 512
        x = x.transpose(1, 2) # 32, 768, 512 -> 32, 512, 768
        return x


class BinauralEncoder(_VisionTransformer):
    """ Spatial Audio Spectrogram Transformer designed for Sound Event Localization and Detection
        --------------------------------------------------------
        References:
        Spatial-AST from BAT: https://github.com/zszheng147/Spatial-AST and https://arxiv.org/abs/2402.01591
        --------------------------------------------------------
    """
    def __init__(self, num_cls_tokens=3, **kwargs):
        super(BinauralEncoder, self).__init__(**kwargs)
        img_size = (1024, 128) # 1024, 128
        in_chans = 1
        emb_dim = 768

        del self.cls_token
        self.num_cls_tokens = num_cls_tokens
        self.cls_tokens = nn.Parameter(torch.zeros(1, num_cls_tokens, emb_dim))

        self.patch_embed = PatchEmbed_new(
            img_size=img_size, patch_size=(16, 16), 
            in_chans=in_chans, embed_dim=emb_dim, stride=16
        ) # no overlap. stride=img_size=16

        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, emb_dim), requires_grad=False)  # fixed sin-cos embedding

        self.spectrogram_extractor = STFT(
            n_fft=1024, hop_length=320, win_length=1024, window='hann', 
            center=True, pad_mode='reflect', freeze_parameters=True
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=32000, n_fft=1024, n_mels=128, fmin=50, 
            fmax=14000, ref=1.0, amin=1e-6, top_db=None, freeze_parameters=True
        )
        
        self.conv_downsample = nn.Sequential(
            conv3x3(4, 1), 
            nn.BatchNorm2d(1),
            nn.GELU(),
        )

        self.bn = nn.BatchNorm2d(2, affine=False)
        del self.norm  # remove the original norm

        self.target_frame = 1024

        self.dis_norm = kwargs['norm_layer'](emb_dim)
        self.doa_norm = kwargs['norm_layer'](emb_dim)
        self.fc_norm = kwargs['norm_layer'](emb_dim)

        self.distance_head = nn.Linear(emb_dim, 21) # [0:10:0.5], 21 classes 
        self.azimuth_head = nn.Linear(emb_dim, 360)
        self.elevation_head = nn.Linear(emb_dim, 180)

    def forward_features_mask(self, x):
        B = x.shape[0] #bsz, 512, 768 (unmasked)

        x = x + self.pos_embed[:, 1:, :]
        
        cls_tokens = self.cls_tokens
        cls_tokens = cls_tokens.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)   # bsz, 512 + 2 + 10, 768 
        x = self.pos_drop(x)
        
        attn_scores = []
        for blk in self.blocks:  ## 12层transformer blocks
            x, attn = blk(x)  # Output and attention scores from each block
            attn_scores.append(attn)

        return x, attn_scores

    @torch.no_grad()
    def forward(self, waveforms):
        B, C, T = waveforms.shape

        waveforms = waveforms.reshape(B * C, T)
        real, imag = self.spectrogram_extractor(waveforms)  ## 1. 得到频谱

        log_mel = self.logmel_extractor(torch.sqrt(real**2 + imag**2)).reshape(B, C, -1, 128)  ## 2. 得到梅尔谱图(mel-spectrogram)
        log_mel = self.bn(log_mel)
        
        IPD = torch.atan2(imag[1::2], real[1::2]) - torch.atan2(imag[::2], real[::2])  ## 3. 得到IPD=右声道相位图-左声道相位图
        x = torch.cat([log_mel, torch.matmul(torch.cat([torch.cos(IPD), torch.sin(IPD)], dim=1), self.logmel_extractor.melW)], dim=1)  ## 4. mel和IPD拼接

        if x.shape[2] < self.target_frame:
            x = nn.functional.interpolate(x, (self.target_frame, x.shape[3]), mode="bicubic", align_corners=True)
    
        x = self.conv_downsample(x)  ## 5. 过conv 3x3降采样
        x = self.patch_embed(x)      ## 6. 过patch embedding → [B, 512, 768]
        x, attn_scores = self.forward_features_mask(x) ## 7. 过12层transformer blocks → [B, 515, 768]

        dis_token = x[:, 0]
        doa_token = x[:, 1]
        cls_tokens = x[:, 2]

        dis_token = self.dis_norm(dis_token)
        doa_token = self.doa_norm(doa_token)
        cls_tokens = self.fc_norm(cls_tokens)

        outputs = {
            "feature": x, 
            "classifier": self.head(cls_tokens),
            "distance": self.distance_head(dis_token),
            "azimuth": self.azimuth_head(doa_token),
            "elevation": self.elevation_head(doa_token)
        }

        return outputs
    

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

        rank0_print("Loaded SpatialAST audio encoder from checkpoint: {}".format(ckpt_path))
        model_state_dict = torch.load(ckpt_path, map_location=device_map)['model']
        metadata = getattr(model_state_dict, "_metadata", None)
        if is_deepspeed_zero3_enabled():
            load(self.encoder, model_state_dict, prefix="", metadata=metadata)
        else:
            missing_keys, unexpected_keys = self.encoder.load_state_dict(model_state_dict, strict=False)
            rank0_print("Missing keys:", missing_keys)       # 打印缺失的键（模型中没有对应的参数）
            rank0_print("Unexpected keys:", unexpected_keys) # 打印意外的键（checkpoint中多出的参数）
        total_params = sum(p.numel() for p in self.encoder.parameters()) / 2**20
        rank0_print("Total params(M):", total_params)

    def forward(self, waveforms):
        outputs = self.encoder(waveforms)
        outputs_feature = outputs['feature']
        return outputs_feature

    @property
    def hidden_size(self):
        return 768


def load_waveform(audio_path, reverb_path=None, audio_path2=None, reverb_path2=None, normalize=True):
    import numpy as np
    import soundfile as sf
    from scipy import signal

    def normalize_audio(audio_data, target_dBFS=-14.0):
        rms = np.sqrt(np.mean(audio_data**2)) # Calculate the RMS of the audio
    
        if rms == 0:  # Avoid division by zero in case of a completely silent audio
            return audio_data
        
        current_dBFS = 20 * np.log10(rms) # Convert RMS to dBFS
        gain_dB = target_dBFS - current_dBFS # Calculate the required gain in dB
        gain_linear = 10 ** (gain_dB / 20) # Convert gain from dB to linear scale
        normalized_audio = audio_data * gain_linear # Apply the gain to the audio data
        return normalized_audio
    
    def padding(sequence, padding_length, padding_idx=0, padding_side="right"):
        if isinstance(sequence, (int, list, tuple)):
            if padding_length >= 0:
                sequence = sequence + [padding_idx] * padding_length
            else:
                sequence = sequence[:padding_length]
        elif isinstance(sequence, torch.Tensor):
            if sequence.ndimension() == 2:
                if padding_length >= 0:
                    sequence = torch.nn.functional.pad(sequence, (0, padding_length))
                else:
                    sequence = sequence[:, :padding_length]
            else:
                if padding_length >= 0:
                    if padding_side == "left":
                        sequence = torch.cat((torch.full(([padding_length] + list(sequence.size())[1:]), padding_idx), sequence))
                    else:
                        sequence = torch.cat((sequence, torch.full(([padding_length] + list(sequence.size())[1:]), padding_idx)))
                else:
                    sequence = sequence[:padding_length]
        elif isinstance(sequence, np.ndarray):
            if padding_length >= 0:
                sequence = np.concatenate(
                    (sequence, np.full((padding_length,) + sequence.shape[1:], padding_idx)))
            else:
                sequence = sequence[:padding_length]
        else:
            raise Exception("Type mismatch during padding!")
        return sequence
    
    waveform, sr = sf.read(audio_path)
    
    if len(waveform.shape) > 1:
        waveform = waveform[:, 0] 
    if sr != 32000:
        waveform = signal.resample_poly(waveform, 32000, sr)
        sr = 32000
    if normalize:
        waveform = normalize_audio(waveform, -14.0)

    waveform = waveform.reshape(1, -1)
    if reverb_path is not None:
        reverb = np.load(reverb_path)
        waveform = signal.fftconvolve(waveform, reverb, mode='full')

    waveform = torch.from_numpy(waveform).float()
    waveform = padding(waveform, padding_length=10*sr-waveform.shape[1])
    return waveform

def inference(binaural_encoder, samples):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    binaural_encoder.to(device)
    binaural_encoder.eval()
    
    waveforms_list = []
    for sample in samples:
        audio_path = os.path.join('data/Audio/SpatialAudio/SpatialSoundQA/AudioSet', sample['audio_id'] + '.wav')
        reverb_path = os.path.join('/cyf/fjg/NaVLA/data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb', 'binaural', sample['reverb_id'])
        waveforms = load_waveform(audio_path, reverb_path)
        waveforms_list.append(waveforms)
    waveforms = torch.stack(waveforms_list).to(device)

    batch_size = 2
    distances, azimuths, elevations = [], [], []
    for i in range(0, len(waveforms), batch_size):
        outputs_feature, outputs = binaural_encoder(waveforms[i:i+batch_size])
        distances.extend(torch.argmax(outputs['distance'], dim=1))
        azimuths.extend(torch.argmax(outputs['azimuth'], dim=1))
        elevations.extend(torch.argmax(outputs['elevation'], dim=1))

    datas = []
    for sample, distance, azimuth, elevation in zip(samples, distances, azimuths, elevations):
        predict_left_right = "left" if 90 < azimuth < 270 else "right"
        predict_front_behind = "front" if 0 < azimuth < 180 else "behind"
        predict_above_below = "above" if elevation > 90 else "below"
        predict_distance = f"{distance/2.0:.0f}m" if distance%2 == 0 else f"{distance/2.0:.1f}m"
        predict = f"{predict_left_right}, {predict_front_behind}, {predict_above_below}; {predict_distance}"
        data = {
            "audio_id": sample['audio_id'],
            "reverb_id": sample['reverb_id'],
            "answer": sample["answer"],
            "predict": predict,
            "distance": distance,
            "azimuth": azimuth,
            "elevation": elevation,
        }
        datas.append(data)
    direction_true_num = len([data for data in datas if data['answer'][:20] == data['predict'][:20]])
    distance_true_num = len([data for data in datas if data['answer'][21:] == data['predict'][21:]])
    doa_true_num = len([data for data in datas if data['answer'] == data['predict']])
    print(f"Direction accuracy: {direction_true_num/len(datas):.4f}\nDistance accuracy: {distance_true_num/len(datas):.4f}\nDOA accuracy: {doa_true_num/len(datas):.4f}")
    return datas
    
if __name__ == "__main__":
    model_config = {
        "llm_name": "llama-2-7b",
        "llm_path": "https://huggingface.co/meta-llama/Llama-2-7b-hf", # 
        "encoder_name": "SpatialAST",
        "encoder_ckpt": "/cyf/fjg/NaVLA/data/Audio/SpatialAudio/SpatialAST/finetuned.pth",
    }
    binaural_encoder = SpatialASTEncoder()
    binaural_encoder.load_model(model_config["encoder_ckpt"], device_map="cuda")
    import os
    import json
    import random
    with open("/cyf/fjg/NaVLA/data/Audio/SpatialAudio/SpatialSoundQA/closed-end/stage1-clsdoa/eval-stage1-doa.json", "r") as f:
        data = json.load(f)['data']
    samples = random.sample(data, 2000)

    outputs = inference(binaural_encoder, samples)
    print(outputs)

    # from msclap import CLAP
    # clap_ckpt='/cyf/fjg/NaVLA/ckpt/msclap/CLAP_weights_2023.pth'
    # audio_files = ['/cyf/fjg/NaVLA/tmp/1.wav', '/cyf/fjg/NaVLA/tmp/2.wav']
    # clap = CLAP(model_fp=clap_ckpt, version='2023', use_cuda=True)
    # clap_feature, pre2 = clap.get_audio_embeddings(audio_files) # 重点是长度、采样率

    # print(pre2.shape)
    # print(pre2)