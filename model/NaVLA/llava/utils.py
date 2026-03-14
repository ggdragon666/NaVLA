import datetime
import logging
import logging.handlers
import os
import sys
import numpy as np

import requests

from llava.constants import LOGDIR

server_error_msg = "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**"
moderation_msg = "I am sorry. Your input may violate our content moderation guidelines. Please avoid using harmful or offensive content."

handler = None

import torch
import torchaudio
import torch.distributed as dist
import soundfile as sf
from scipy import signal
from typing import Union, Dict, List
from PIL import Image
try:
    import av
    from decord import VideoReader, cpu
except ImportError:
    print("Please install pyav to use video processing functions.")

def padding_audio(sequence, padding_length, padding_idx=0, padding_side="right"):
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

def load_and_conv_audio(audio_data_or_path, reverb_data_or_path=None, normalize=True, sr=32000):
    """
        audio_path: str, path to the audio file
        reverb_data_or_path: str or np.ndarray, path to the reverb data or the reverb data itself
            reverb.shape: (2, N)
        normalize: bool, whether to normalize the audio data to -14dBFS
    """
    def normalize_audio(audio_data, target_dBFS=-14.0):
        rms = np.sqrt(np.mean(audio_data**2)) # Calculate the RMS of the audio
    
        if rms == 0:  # Avoid division by zero in case of a completely silent audio
            return audio_data
        
        current_dBFS = 20 * np.log10(rms) # Convert RMS to dBFS
        gain_dB = target_dBFS - current_dBFS # Calculate the required gain in dB
        gain_linear = 10 ** (gain_dB / 20) # Convert gain from dB to linear scale
        normalized_audio = audio_data * gain_linear # Apply the gain to the audio data
        return normalized_audio
    
    if isinstance(audio_data_or_path, str):
        waveform, sr = sf.read(audio_data_or_path)
    else:
        waveform = audio_data_or_path

    if len(waveform.shape) > 1:
        waveform = waveform[:, 0] 
    if sr != 32000:
        waveform = signal.resample_poly(waveform, 32000, sr)
        sr = 32000
    if normalize:
        waveform = normalize_audio(waveform, -14.0)

    waveform = waveform.reshape(1, -1)
    if reverb_data_or_path is not None:
        if isinstance(reverb_data_or_path, str):
            reverb = np.load(reverb_data_or_path)
        else:
            reverb = reverb_data_or_path
        waveform = signal.fftconvolve(waveform, reverb, mode='full')

    waveform = torch.from_numpy(waveform).float()
    waveform = padding_audio(waveform, padding_length=10*sr-waveform.shape[1])
    return waveform, sr

def preprocess_audio(audio, sr, target_channels, target_sr, target_duration):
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

    if isinstance(audio, str):  # 如果是音频路径，读取音频
        audio_time_series, sr = torchaudio.load(audio)
    elif isinstance(audio, torch.Tensor):  # 如果是已经加载的音频张量
        audio_time_series = audio
    else:
        raise ValueError("Audio must be either a path or a tensor.")

    # 1. Adjust sample rate
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr, dtype=audio_time_series.dtype)
        resampler = resampler.to(audio_time_series.device)
        audio_time_series = resampler(audio_time_series)
        # audio_time_series = torchaudio.functional.resample(audio_time_series, sr, target_sr)

    # 2. Adjust channels
    audio_channels = audio_time_series.shape[0]
    if target_channels == 1:
        audio_time_series = audio_time_series.mean(dim=0, keepdim=True)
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

    return audio_time_series # [batch_size, target_channels, target_samples]

def load_audio(audio_file, reverb=None, audio_file2=None, reverb2=None, data_args=None):
    if reverb is None:
        audio, sample_rate = torchaudio.load(audio_file)
    else:
        audio, sample_rate = load_and_conv_audio(audio_file, reverb)
    if audio_file2 is not None and reverb2 is not None: # 两个单声道音频没有意义
        audio2, _ = load_and_conv_audio(audio_file2, reverb2)
        audio = (audio + audio2) / 2
    # resample to (audio.shape[0], 32000)
    if sample_rate != 32000:
        resampler = torchaudio.transforms.Resample(sample_rate, 32000)
        audio = resampler(audio)
    return audio, sample_rate

def conv_audio(audio, reverb, sr):
    audio, sample_rate = load_and_conv_audio(audio, reverb, normalize=True, sr=sr)
    return audio, sample_rate

def process_audio(
        audio: Union[str, np.ndarray], 
        reverb: Union[str, np.ndarray]=None, 
        audio2: Union[str, np.ndarray]=None, 
        reverb2: Union[str, np.ndarray]=None, 
        data_args=None,
        sr: int=32000,
        sr2: int=32000
    ):
    if isinstance(audio, str):
        audio, sr = load_audio(audio, reverb, audio2, reverb2)
    elif isinstance(audio, np.ndarray):
        audio, sr = conv_audio(audio, reverb, sr)

    audio_semantic = preprocess_audio(audio, sr, 1, 44100, 7)
    audio_spatial = preprocess_audio(audio, sr, 2, 32000, 10)
    return (audio_semantic, audio_spatial), (44100, 32000)

def process_video_frames(frame_file_list, data_args):
    if len(frame_file_list) > data_args.frames_upbound:
        uniform_sampled_frames = np.linspace(0, len(frame_file_list) - 1, data_args.frames_upbound, dtype=int)
        frame_file_list = [frame_file_list[i] for i in uniform_sampled_frames]
        # frame_file_list = frame_file_list[-data_args.frames_upbound:] # v3
    if isinstance(frame_file_list[0], Image.Image):
        video = frame_file_list
    else:
        video = [Image.open(image).convert("RGB") for image in frame_file_list]
    video_size = (len(video), 3, 336, 336)
    num_frames = len(video)
    return video, video_size, num_frames

def process_video_with_decord(video_file, data_args): ## 假如10秒，30fps，data_args.video_fps=1，frames_upbound=5
    vr = VideoReader(video_file, ctx=cpu(0), num_threads=1)
    total_frame_num = len(vr)
    video_time = total_frame_num / vr.get_avg_fps()
    avg_fps = round(vr.get_avg_fps() / data_args.video_fps) ## 30/1=30，每隔多少帧取一帧
    frame_idx = [i for i in range(0, total_frame_num, avg_fps)] ## [0, 30, 60, 90, 120, 150, 180, 210, 240, 270] （帧）
    frame_time = [i/avg_fps for i in frame_idx] ## [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] （秒）

    
    if data_args.frames_upbound > 0:
        if len(frame_idx) > data_args.frames_upbound or data_args.force_sample:  ## 如果帧数超过上限N，均匀采样N帧
            uniform_sampled_frames = np.linspace(0, total_frame_num - 1, data_args.frames_upbound, dtype=int) ## [0, 74, 149, 224, 299]
            frame_idx = uniform_sampled_frames.tolist()
            frame_time = [i/vr.get_avg_fps() for i in frame_idx] ## [0, 2.47, 4.97, 7.47, 9.97]
    
    video = vr.get_batch(frame_idx).asnumpy() ## 从视频中取出指定帧[0, 74, 149, 224, 299]
    frame_time = ",".join([f"{i:.2f}s" for i in frame_time]) ## 指定帧对应的时间戳"0.00s,2.47s,4.97s,7.47s,9.97s"

    num_frames_to_sample = num_frames = len(frame_idx)
    # https://github.com/dmlc/decord/issues/208
    vr.seek(0) # 重置视频读取器指针到视频开始处
    return video, video_time, frame_time, num_frames_to_sample

def process_video_with_pyav(video_file, data_args):
    container = av.open(video_file)
    # !!! This is the only difference. Using auto threading
    container.streams.video[0].thread_type = "AUTO"

    video_frames = []
    for packet in container.demux():
        if packet.stream.type == 'video':
            for frame in packet.decode():
                video_frames.append(frame)
    total_frame_num = len(video_frames)
    video_time = video_frames[-1].time
    avg_fps = round(total_frame_num / video_time / data_args.video_fps)
    frame_idx = [i for i in range(0, total_frame_num, avg_fps)]

    if data_args.frames_upbound > 0:
        if len(frame_idx) > data_args.frames_upbound:
            uniform_sampled_frames = np.linspace(0, total_frame_num - 1, data_args.frames_upbound, dtype=int)
            frame_idx = uniform_sampled_frames.tolist()


    frames = [video_frames[i] for i in frame_idx]
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])


def rank0_print(*args):
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(f"Rank {dist.get_rank()}: ", *args)
    else:
        print(*args)


def rank_print(*args):
    if dist.is_initialized():
        print(f"Rank {dist.get_rank()}: ", *args)
    else:
        print(*args)

def build_logger(logger_name, logger_filename):
    global handler

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Set the format of root handlers
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    logging.getLogger().handlers[0].setFormatter(formatter)

    # Redirect stdout and stderr to loggers
    stdout_logger = logging.getLogger("stdout")
    stdout_logger.setLevel(logging.INFO)
    sl = StreamToLogger(stdout_logger, logging.INFO)
    sys.stdout = sl

    stderr_logger = logging.getLogger("stderr")
    stderr_logger.setLevel(logging.ERROR)
    sl = StreamToLogger(stderr_logger, logging.ERROR)
    sys.stderr = sl

    # Get logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    # Add a file handler for all loggers
    if handler is None:
        os.makedirs(LOGDIR, exist_ok=True)
        filename = os.path.join(LOGDIR, logger_filename)
        handler = logging.handlers.TimedRotatingFileHandler(filename, when="D", utc=True)
        handler.setFormatter(formatter)

        for name, item in logging.root.manager.loggerDict.items():
            if isinstance(item, logging.Logger):
                item.addHandler(handler)

    return logger


class StreamToLogger(object):
    """
    Fake file-like stream object that redirects writes to a logger instance.
    """

    def __init__(self, logger, log_level=logging.INFO):
        self.terminal = sys.stdout
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ""

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)

    def write(self, buf):
        temp_linebuf = self.linebuf + buf
        self.linebuf = ""
        for line in temp_linebuf.splitlines(True):
            # From the io.TextIOWrapper docs:
            #   On output, if newline is None, any '\n' characters written
            #   are translated to the system default line separator.
            # By default sys.stdout.write() expects '\n' newlines and then
            # translates them so this is still cross platform.
            if line[-1] == "\n":
                self.logger.log(self.log_level, line.rstrip())
            else:
                self.linebuf += line

    def flush(self):
        if self.linebuf != "":
            self.logger.log(self.log_level, self.linebuf.rstrip())
        self.linebuf = ""


def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    import torch

    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)


def violates_moderation(text):
    """
    Check whether the text violates OpenAI moderation API.
    """
    url = "https://api.openai.com/v1/moderations"
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    text = text.replace("\n", "")
    data = "{" + '"input": ' + f'"{text}"' + "}"
    data = data.encode("utf-8")
    try:
        ret = requests.post(url, headers=headers, data=data, timeout=5)
        flagged = ret.json()["results"][0]["flagged"]
    except requests.exceptions.RequestException as e:
        print(f"######################### Moderation Error: {e} #########################")
        flagged = False
    except KeyError as e:
        print(f"######################### Moderation Error: {e} #########################")
        flagged = False

    return flagged


def pretty_print_semaphore(semaphore):
    if semaphore is None:
        return "None"
    return f"Semaphore(value={semaphore._value}, locked={semaphore.locked()})"

def decode_text(output, tokenizer):
    if "logits" in output:
        logits = output["logits"]
    elif getattr(output, "logits", None) is not None:
        logits = output.logits
    else:
        return ""
    output_ids = torch.argmax(logits, dim=-1)
    if output_ids.ndim == 2:
        output_ids = output_ids.unsqueeze(0)
    output_texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
    return output_texts

def convert_data_dtype_device(
    data: Union[Dict, List, torch.Tensor], 
    dtype: torch.dtype = None, 
    device: torch.device = None
) -> Union[Dict, List, torch.Tensor]:
    """
    递归地修改字典或列表中所有 PyTorch 张量的 dtype 和 device
    """
    if isinstance(data, torch.Tensor):
        # 如果是张量，修改 dtype 和 device
        if dtype is not None and torch.is_floating_point(data): # input_ids和labels是int64和long，不需要转
            data = data.to(dtype=dtype)
        if device is not None:
            data = data.to(device=device)
        return data
    elif isinstance(data, dict):
        # 如果是字典，递归处理每个值
        return {key: convert_data_dtype_device(value, dtype, device) for key, value in data.items()}
    elif isinstance(data, list):
        # 如果是列表，递归处理每个元素
        return [convert_data_dtype_device(item, dtype, device) for item in data]
    elif isinstance(data, tuple):
        # 如果是元组，递归处理每个元素
        return tuple(convert_data_dtype_device(item, dtype, device) for item in data)
    else:
        # 如果既不是张量、字典也不是列表，直接返回
        return data