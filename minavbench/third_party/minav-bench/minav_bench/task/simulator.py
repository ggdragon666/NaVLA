import habitat_sim
from habitat.core.registry import registry
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
from omegaconf import DictConfig
import numpy as np
import librosa
import torchaudio
import torch
from scipy import signal
import soundfile as sf
from typing import Union
import glob

def normalize_audio(audio_data, target_dBFS=-14.0):
    rms = np.sqrt(np.mean(audio_data**2)) # Calculate the RMS of the audio

    if rms == 0:  # Avoid division by zero in case of a completely silent audio
        return audio_data
    
    current_dBFS = 20 * np.log10(rms) # Convert RMS to dBFS
    gain_dB = target_dBFS - current_dBFS # Calculate the required gain in dB
    gain_linear = 10 ** (gain_dB / 20) # Convert gain from dB to linear scale
    normalized_audio = audio_data * gain_linear # Apply the gain to the audio data
    return normalized_audio

# def load_source_sound(sound_file):
#     source_sound, sr = librosa.load(sound_file, sr=sample_rate)
#     source_sound = normalize_audio(source_sound)
#     return source_sound

@registry.register_simulator(name="MinavSim-v0")
class MinavSim(HabitatSim):
    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self.navmesh_settings = self.load_navmesh_settings()
        self.recompute_navmesh(
            self.pathfinder,
            self.navmesh_settings,
            include_static_objects=False,
        )
        self.material_configured = False
        self.curr_scene_goals = {}
        self.sampling_rate = config.audio_settings.rir_sampling_rate
        self._audio_index = 0
        self.use_audio = config.audio_settings['use_audio']
        # self.audio_dict = {}
        # audio_paths = glob.glob('data/datasets/minavbench/audio/*/*')
        # for i in audio_paths:
        #     self.audio_dict[i]=sf.read(i)
        # backend_cfg = sim.config.sim_cfg
        # backend_cfg.scene_id = env.current_episode.scene_id
        # backend_cfg.scene_dataset_config_file = "data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json"
        # backend_cfg.load_semantic_mesh = True
        # backend_cfg.enable_physics = False

        # 2. Add Acoustic configuration
        if config.audio_settings['use_audio']:
            self.add_audio_sensor()

    def load_navmesh_settings(self):
        agent_cfg = self.habitat_config.agents.main_agent
        navmesh_settings = habitat_sim.NavMeshSettings()
        navmesh_settings.set_defaults()
        navmesh_settings.agent_height = agent_cfg.height
        navmesh_settings.agent_radius = agent_cfg.radius
        navmesh_settings.agent_max_climb = self.habitat_config.navmesh_settings.agent_max_climb
        navmesh_settings.cell_height = self.habitat_config.navmesh_settings.cell_height
        return navmesh_settings

    def reconfigure(
        self,
        habitat_config: DictConfig,
        should_close_on_new_scene: bool = True,
    ):
        is_same_scene = habitat_config.scene == self._current_scene
        super().reconfigure(habitat_config, should_close_on_new_scene)
        self._audio_index = 0
        if not is_same_scene:
            self.recompute_navmesh(
                self.pathfinder,
                self.navmesh_settings,
                include_static_objects=False,
            )
            self.curr_scene_goals = {}

        audio_source = habitat_config.audio_settings['audio_source']
        # if ('audio_sensor' in self.agents[0]._sensors or 'vla_audio_sensor' in self.agents[0]._sensors) and audio_source != '': # 有传感器 && 有声源
        if audio_source != '': # 有声源, 加传感器
            self.add_audio_sensor()
            self.material_configured=False

            source_position=habitat_config.audio_settings['audio_position']
            audio_source=habitat_config.audio_settings['audio_source']

            audio_sensor = self.get_agent(0)._sensors["audio_sensor"] 
            if not self.material_configured:
                audio_sensor.setAudioMaterialsJSON("data/mp3d_material_config.json")
                self.material_configured = True

            if audio_source!='':
                self.source_sound, self.sample_rate = sf.read(audio_source, dtype='float32')
                if len(self.source_sound.shape) == 2:
                    self.source_sound=self.source_sound[:,0]

                self._audio_length = self.source_sound.shape[0]//self.sampling_rate
                if self.source_sound.shape[0]<self.sampling_rate:
                    self.source_sound = np.concatenate([self.source_sound, np.zeros((self.sampling_rate-self.source_sound.shape[0]), dtype=np.float32)])
                
                self._audio_length = self.source_sound.shape[0]//self.sampling_rate
                # self.source_sound, self.sample_rate = self.audio_dict[audio_source]
                audio_sensor.setAudioSourceTransform(np.array(source_position)) ## 声源位置
        else:
            self.remove_audio_sensor()
            self.source_sound = None
            self.sample_rate = None

    def add_audio_sensor(self):
        if "audio_sensor" in self._sensors:
            return
        
        audio_sensor_spec = habitat_sim.AudioSensorSpec()
        audio_sensor_spec.uuid = "audio_sensor"
        audio_sensor_spec.enableMaterials = False # make sure _semantic.ply file is in the scene folder
        audio_sensor_spec.channelLayout.channelType  = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
        audio_sensor_spec.channelLayout.channelCount = 2
        audio_sensor_spec.position = [0.0, 1.5, 0.0]
        audio_sensor_spec.acousticsConfig.sampleRate = self.sampling_rate # 每秒采样次数
        audio_sensor_spec.acousticsConfig.indirect = True #?

        # Set audio sensor
        self.add_sensor(audio_sensor_spec)
    
    def remove_audio_sensor(self):
        sensor_uuid = 'audio_sensor'
        if sensor_uuid not in self._sensors:
            return
        
        agent = self.get_agent(0)
        del self._sensors[sensor_uuid]
        habitat_sim.bindings.SensorFactory.delete_subtree_sensor(agent.scene_node, sensor_uuid)
        del agent._sensors[sensor_uuid]
        agent.agent_config.sensor_specifications = [
            s
            for s in agent.agent_config.sensor_specifications
            if s.uuid != sensor_uuid
        ]

    def conv_audio(self, audio, reverb, sr):
        audio, sample_rate = self.load_and_conv_audio(audio, reverb, normalize=True, sr=sr)
        return audio, sample_rate

    def load_and_conv_audio(self, audio_data_or_path, reverb_data_or_path=None, normalize=True, sr=32000):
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
        waveform = self.padding_audio(waveform, padding_length=10*sr-waveform.shape[1])
        return waveform, sr

    def padding_audio(self, sequence, padding_length, padding_idx=0, padding_side="right"):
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

    def process_audio(
            self,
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
            audio, sr = self.conv_audio(audio, reverb, sr)

        # audio_semantic = self.preprocess_audio(audio, sr, 1, 44100, 7)
        audio_spatial = self.preprocess_audio(audio, sr, 2, 32000, 10)
        return audio_spatial, 32000

    def preprocess_audio(self, audio, sr, target_channels, target_sr, target_duration):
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

    def get_current_spectrogram_observation(self, audiogoal2spectrogram):
        
        audiogoal = self.get_current_audiogoal_observation()
        spectrogram = audiogoal2spectrogram(audiogoal)

        return spectrogram

    def get_current_audiogoal_observation(self):
        if self.source_sound is not None:
            binaural_rir = np.transpose(np.array(self.get_sensor_observations()["audio_sensor"], dtype=np.float32))
            # audio, sr = self.process_audio(self.source_sound, binaural_rir, sr=self.sample_rate)
            # audio = audio.numpy()
            if self.source_sound.shape[0] == self.sampling_rate:
                binaural_convolved = np.array([signal.fftconvolve(self.source_sound, binaural_rir[:, channel]
                                                           ) for channel in range(binaural_rir.shape[-1])])
                audiogoal = binaural_convolved[:, :self.sampling_rate]
            else:
                index = self._audio_index
                self._audio_index = (self._audio_index + 1) % self._audio_length
                if index * self.sampling_rate - binaural_rir.shape[0] < 0:
                    source_sound = self.source_sound[: (index + 1) * self.sampling_rate]
                    binaural_convolved = np.array([signal.fftconvolve(source_sound, binaural_rir[:, channel]
                                                            ) for channel in range(binaural_rir.shape[-1])])
                    audiogoal = binaural_convolved[:, index * self.sampling_rate: (index + 1) * self.sampling_rate]
                else:
                    # include reverb from previous time step
                    source_sound = self.source_sound[index * self.sampling_rate - binaural_rir.shape[0] + 1
                                                                : (index + 1) * self.sampling_rate]
                    binaural_convolved = np.array([signal.fftconvolve(source_sound, binaural_rir[:, channel], mode='valid',
                                                            ) for channel in range(binaural_rir.shape[-1])])
                    audiogoal = binaural_convolved
        else:
            audiogoal = np.zeros((2, self.sampling_rate), dtype=np.float32)
        return audiogoal
    
    def get_audio_goal(self):
        if self.source_sound is not None:
            binaural_rir = np.array(self.get_sensor_observations()["audio_sensor"])
            audio, sr = self.process_audio(self.source_sound, binaural_rir, sr=self.sample_rate)
            audio = audio.numpy()
        else:
            audiogoal = np.zeros((2, self.sampling_rate), dtype=np.float32)
        return audiogoal

    def get_audio_and_reverb(self):
        if self.source_sound is not None:
            binaural_rir = np.array(self.get_sensor_observations()["audio_sensor"])
            return (self.source_sound, self.sample_rate), binaural_rir
        else:
            return None, None