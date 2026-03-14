import random
import torch
import torchaudio
import torch.nn as nn
from llava.model.multimodal_encoder.audio_encoder.spatial_ast_encoder import SpatialASTEncoder
from llava.model.multimodal_encoder.audio_encoder.clap_encoder import CLAPAudioEncoder
from llava.utils import rank0_print


class S2AudioEncoder(nn.Module):
    def __init__(self, hidden_dim=4096, output_dim=4096, clap_version='2023', semantic_ckpt=None, spatial_ckpt=None, device='cuda'):
        super().__init__()
        self.semantic_encoder = CLAPAudioEncoder(clap_version, device)
        self.spatial_encoder = SpatialASTEncoder(device)
        self.semantic_projector = nn.Sequential(  ## TODO: check dimensions
            nn.Linear(self.semantic_encoder.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.spatial_projector = nn.Sequential(  ## TODO: check dimensions
            nn.Linear(self.spatial_encoder.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.resampler = torchaudio.transforms.Resample(32000, 44100, dtype=torch.bfloat16)
        self.semantic_ckpt = semantic_ckpt
        self.spatial_ckpt = spatial_ckpt
        self._device=device
        self.is_loaded=False

    def preprocess_audio(self, audio_list, sr_list, target_channels, target_sr, target_duration):
        """
        预处理音频列表，将其调整为指定的通道数、采样率和时长。
        
        参数:
        - audio_list: List of paths or tensors, 每个元素可以是音频路径或已经加载的音频张量。
        - sr_list: List of sample rates, 每个音频的采样率。
        - target_channels: 目标音频通道数（1 或 2）。
        - target_sr: 目标采样率。
        - target_duration: 目标时长，以秒为单位。
        
        返回:
        - processed_audio_tensor: 处理后的音频张量，形状为 (batch_size, target_channels, target_samples)。
        """
        processed_audios = []

        for audio, sr in zip(audio_list, sr_list):
            if isinstance(audio, str):  # 如果是音频路径，读取音频
                audio_time_series, sr = torchaudio.load(audio)
            elif isinstance(audio, torch.Tensor):  # 如果是已经加载的音频张量
                audio_time_series = audio
            else:
                raise ValueError("Audio must be either a path or a tensor.")

            # 1. Adjust sample rate
            if sr != target_sr:
                # resampler = torchaudio.transforms.Resample(sr, target_sr, dtype=audio_time_series.dtype)
                # resampler = resampler.to(audio_time_series.device)
                audio_time_series = self.resampler(audio_time_series)
                # audio_time_series = torchaudio.functional.resample(audio_time_series, sr, target_sr)

            # 2. Adjust channels
            audio_channels = audio_time_series.shape[0]
            if target_channels == 1:
                audio_time_series = audio_time_series.mean(dim=0, keepdim=True)
                torch.cuda.synchronize()
            elif target_channels == 2:
                if audio_channels == 1:
                    audio_time_series = audio_time_series.repeat(2, 1)
                else:
                    audio_time_series = audio_time_series[:2, :]

            # 3. Adjust duration(seconds)
            audio_length = audio_time_series.shape[-1]
            target_length = int(target_duration * target_sr)
            if audio_length < target_length: # 填充
                pad_size = target_length - audio_length
                audio_time_series = torch.nn.functional.pad(audio_time_series, (0, pad_size), mode='constant')
            elif audio_length > target_length: # 裁剪
                start_index = 0
                audio_time_series = audio_time_series[:, start_index:start_index + target_length]

            # audio_time_series = audio_time_series.reshape(1, -1)

            processed_audios.append(audio_time_series)

        return torch.stack(processed_audios).to(audio_list[0].device) # [batch_size, target_channels, target_samples]

    def load_model(self, device_map=None):
        if self.is_loaded:
            rank0_print("Audio encoder is already loaded, `load_model` called again, skipping.")
        self.semantic_encoder.load_model(self.semantic_ckpt, device_map)
        self.spatial_encoder.load_model(self.spatial_ckpt, device_map)
        self.semantic_encoder.requires_grad_(False)
        self.spatial_encoder.requires_grad_(False)
        self.is_loaded = True
        
    def forward(self, audio_list, sr_list):
        """
        audio_list: [tensor(num_channels, num_samples), ...]
        sr_list: [int, ...]
        """
        bs = len(audio_list)

        # audios_semantic = self.preprocess_audio(audio_list, sr_list, 1, 44100, 7)
        # audios_spatial = self.preprocess_audio(audio_list, sr_list, 2, 32000, 10)
        audios_semantic = torch.stack([audio[0] for audio in audio_list], dim=0)
        audios_spatial = torch.stack([audio[1] for audio in audio_list], dim=0)

        semantic_features = self.semantic_encoder(audios_semantic) # [bs, 1024]
        semantic_features = semantic_features.reshape(bs, 1, 1024) # [bs, 1, 1024]
        semantic_features = self.semantic_projector(semantic_features) # [bs, 1, 4096]

        spatial_features = self.spatial_encoder(audios_spatial)  # [bs, 515, 768]
        # spatial_features = spatial_features[:, :2, :].reshape(bs, 1, -1)   # [bs, 2, 768] → [bs, 1, 1536]
        spatial_features = spatial_features[:, 1, :].reshape(bs, 1, -1)   # [bs, 1, 768]
        spatial_features = self.spatial_projector(spatial_features) # [bs, 1, 4096]

        audio_features = torch.cat([semantic_features, spatial_features], dim=1)
        # audio_features = torch.cat([spatial_features], dim=1) # no semantic information
        # audio_features = torch.cat([semantic_features], dim=1) # no spatial information
        return audio_features # [bs, 2, 4096]
    

if __name__ == '__main__':
    import os
    import json
    from spatial_ast_encoder import load_waveform

    device = 'cuda'
    clap_ckpt='ckpt/msclap/CLAP_weights_2023.pth'
    spatial_ast_ckpt = 'data/SpatialAudio/SpatialAST/finetuned.pth'
    audio_encoder = S2AudioEncoder(semantic_ckpt=clap_ckpt, spatial_ckpt=spatial_ast_ckpt, device=device)

    with open("data/SpatialAudio/SpatialSoundQA/closed-end/stage1-clsdoa/eval-stage1-doa.json", "r") as f:
        data = json.load(f)['data']
    samples = data[:10]
    waveforms_list = []
    audio_files = []
    for sample in samples:
        audio_path = os.path.join('/cyf/fjg/NaVLA/data/Audio/SpatialAudio/SpatialSoundQA/AudioSet', sample['audio_id'] + '.wav')
        reverb_path = os.path.join('/cyf/fjg/NaVLA/data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb', 'binaural', sample['reverb_id'])
        waveforms = load_waveform(audio_path, reverb_path)
        waveforms_list.append(waveforms)
        audio_files.append(audio_path)
    waveforms = torch.stack(waveforms_list).to(device)

    audio_files = ['tmp/1.wav', 'tmp/2.wav']
    waveforms_list = [torchaudio.load(file)[0] for file in audio_files]

    audio_encoder.load_model()
    outputs, semantic_features = audio_encoder(waveforms_list, [32000]*len(waveforms_list))

    from msclap import CLAP
    clap = CLAP(model_fp=clap_ckpt, version='2023', use_cuda=True)
    clap_feature = clap.get_audio_embeddings(audio_files) # 重点是长度、采样率

    print(outputs.shape)
    print(outputs)
