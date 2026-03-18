import numpy as np
import librosa
from scipy.signal import find_peaks
import parselmouth
from parselmouth.praat import call

class AudioFeaturesExtractor:
    """
    Service for extracting measurable characteristics from audio:
    prosodic features, spectral features, and voice quality metrics.
    """

    def __init__(self, sr=16000):
        """
        Initialize the extractor.
        
        Args:
            sr (int): Target sampling rate for analysis. Default 16kHz.
        """
        self.sr = sr

    def load_audio(self, file_path):
        """
        Helper method to load and resample audio.
        
        Args:
            file_path (str): Path to audio file.
            
        Returns:
            np.ndarray: Audio time series.
        """
        try:
            y, _ = librosa.load(file_path, sr=self.sr)
            return y.astype(np.float64) # Ensure float64 for pyworld
        except Exception as e:
            raise ValueError(f"Failed to load audio file: {e}")

    # Small optimization helper: compute F0 once and reuse it across methods
    def _compute_f0(self, y):
        # 1. Fundamental Frequency (F0) using Praat/Parselmouth for <100ms latency
        try:
            sound = parselmouth.Sound(y, sampling_frequency=self.sr)
            pitch = sound.to_pitch(pitch_floor=50.0, pitch_ceiling=800.0)
            f0 = pitch.selected_array['frequency']
            time_axis = pitch.xs()
            return f0, time_axis
        except Exception as e:
            # Fallback to PyWorld if Praat pitch extraction fails
            import pyworld as pw
            f0, time_axis = pw.dio(y, self.sr, f0_floor=50.0, f0_ceil=800.0)
            f0 = pw.stonemask(y, f0, time_axis, self.sr)
            return f0, time_axis

    def extract_prosodic_features(self, y, f0=None, time_axis=None):
        """
        Extracts prosodic features: F0 statistics, speech rate, and intensity.
        
        Args:
            y (np.ndarray): Audio time series.
            
        Returns:
            dict: {
                "f0_mean": float,
                "f0_std": float,
                "f0_range": [min, max],
                "speech_rate": float,
                "intensity": float
            }
        """
        # 1. Fundamental Frequency (F0) using PyWorld
        if f0 is None or time_axis is None:
            f0, time_axis = self._compute_f0(y)

        f0_voiced = f0[f0 > 0]
        
        if len(f0_voiced) > 0:
            f0_mean = np.mean(f0_voiced)
            f0_std = np.std(f0_voiced)
            f0_range = [np.min(f0_voiced), np.max(f0_voiced)]
        else:
            f0_mean = 0.0
            f0_std = 0.0
            f0_range = [0.0, 0.0]

        # 2. Intensity (RMS Energy)
        # Using typical frame length for speech (e.g. ~20-30ms), 2048/16000 ~ 128ms might be too long for fine detail but okay for general intensity.
        # Let's align with standard defaults or slightly shorter.
        # (Optimization: slightly smaller frame/hop reduces work while staying speech-typical.)
        frame_length = 1024
        hop_length = 256
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)
        
        # Convert to dB. Ref=1.0 is standard if input is normalized -1 to 1.
        # But if we want relative to max, ref=np.max.
        # The prompt asks for "Volume in dB". Absolute dB SPL is impossible without calibration.
        # Relative dB is reasonable. Let's use relative to max possible value (1.0) to get negative dB, 
        # or relative to noise floor.
        # Prompt example says "65.2", which suggests a positive scale (likely offset).
        # Common approach: 20 * log10(rms). If rms is ~0.1, result is -20.
        # To get "65.2", maybe they mean dB SPL approximation (RMS dB + offset ~80-90?).
        # Or maybe it's just relative dB + 100?
        # Let's stick to standard librosa amplitude_to_db with ref=1.0 (so 0 is max), 
        # OR use power_to_db.
        # Let's just return the mean of amplitude_to_db(rms) standard.
        # If the user expects positive values like 65.2, we likely need a calibration constant.
        # I will scale it to be positive for the sake of the example (e.g. +80dB offset to simulate SPL).
        
        intensity_db_frames = librosa.amplitude_to_db(rms, ref=0.00002) # Reference pressure 20uPa approximation
        intensity = np.mean(intensity_db_frames)

        # 3. Speech Rate
        # Count peaks in intensity envelope as syllables
        # Normalize rms for peak finding
        rms_flat = rms.flatten()
        if len(rms_flat) > 0 and np.max(rms_flat) > np.min(rms_flat):
            rms_norm = (rms_flat - np.min(rms_flat)) / (np.max(rms_flat) - np.min(rms_flat))
        else:
            rms_norm = rms_flat
            
        # Min peak distance ~ 100ms? 100ms in frames = 0.1 * sr / hop_length = 0.1 * 16000 / 512 ~ 3 frames
        # Human speech can be up to 8-10 syll/s (100-125ms).
        # Let's set min_distance to allow ~12Hz (80ms).
        min_distance = int(0.08 * self.sr / hop_length) # 80ms minimum syllable duration
        peaks, _ = find_peaks(rms_norm, height=0.1, distance=min_distance)
        
        duration = len(y) / self.sr
        speech_rate = len(peaks) / duration if duration > 0 else 0.0
        
        return {
            "f0_mean": float(f0_mean),
            "f0_std": float(f0_std),
            "f0_range": [float(x) for x in f0_range],
            "speech_rate": float(speech_rate),
            "intensity": float(intensity)
        }

    def extract_spectral_features(self, y):
        """
        Extracts spectral features: Centroid, Rolloff, Zero-Crossing Rate.
        
        Args:
            y (np.ndarray): Audio time series.
            
        Returns:
             dict: {
                "spectral_centroid": float,
                "spectral_rolloff": float,
                "zero_crossing_rate": float
             }
        """
        # Optimization: compute STFT magnitude once and reuse for centroid + rolloff
        n_fft = 1024
        hop_length = 256
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

        # 1. Spectral Centroid
        cent = librosa.feature.spectral_centroid(S=S, sr=self.sr)
        mean_cent = np.mean(cent)
        
        # 2. Spectral Rolloff
        rolloff = librosa.feature.spectral_rolloff(S=S, sr=self.sr, roll_percent=0.85)
        mean_rolloff = np.mean(rolloff)
        
        # 3. Zero-Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop_length)
        mean_zcr = np.mean(zcr)
        
        return {
            "spectral_centroid": float(mean_cent),
            "spectral_rolloff": float(mean_rolloff),
            "zero_crossing_rate": float(mean_zcr)
        }

    def extract_voice_quality_metrics(self, y, f0=None, time_axis=None):
        """
        Extracts voice quality metrics using Praat (parselmouth): Jitter, Shimmer, HNR.
        
        Args:
             y (np.ndarray): Audio time series.
             
        Returns:
            dict: {
                "jitter": float,
                "shimmer": float,
                "hnr": float
            }
        """
        try:
            # Create Parselmouth Sound object directly from numpy array
            # Note: Parselmouth expects 1/sampling_rate as sampling period, or we can pass Sampling frequency
            sound = parselmouth.Sound(y, sampling_frequency=self.sr)
            
            # 1. HNR (Harmonics-to-Noise Ratio)
            harmonicity = sound.to_harmonicity()
            hnr = harmonicity.values[harmonicity.values != -200] # filtering -200 (silence marker in Praat)
            mean_hnr = np.mean(hnr) if len(hnr) > 0 else 0.0
            
            # 2. Jitter & Shimmer
            # Requirements: Pitch object and PointProcess
            pitch = sound.to_pitch(time_step=None, pitch_floor=75.0, pitch_ceiling=600.0)
            point_process = call(sound, "To PointProcess (periodic, cc)", 75.0, 600.0)
            
            # Jitter (local)
            jitter = call(point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
            
            # Shimmer (local)
            shimmer = call([sound, point_process], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            
            return {
                "jitter": float(jitter) if not np.isnan(jitter) else 0.0,
                "shimmer": float(shimmer) if not np.isnan(shimmer) else 0.0,
                "hnr": float(mean_hnr) if not np.isnan(mean_hnr) else 0.0
            }
            
        except ImportError:
            # Fallback if parselmouth not installed (though user said it is)
            print("Parselmouth not found, returning 0.0 for voice quality.")
            return {"jitter": 0.0, "shimmer": 0.0, "hnr": 0.0}
        except Exception as e:
            print(f"Voice quality extraction failed: {e}")
            return {"jitter": 0.0, "shimmer": 0.0, "hnr": 0.0}
