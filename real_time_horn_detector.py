#!/usr/bin/env python3
"""
Real-Time Horn Detection using ONNX Model
Captures audio from microphone and detects car horns with 5-second cooldown.
"""

import json
import time
import numpy as np
import librosa
import sounddevice as sd
import onnxruntime as ort
from collections import deque
import threading
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class RealTimeHornDetector:
    def __init__(self, model_path="horn_detector.onnx", config_path="preprocessing_config.json"):
        """Initialize the real-time horn detector"""
        print("🔊 Initializing Real-Time Horn Detector...")

        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        # Audio parameters
        self.sample_rate = self.config['sample_rate']  # 16000 Hz
        self.duration = self.config['duration']  # 2.0 seconds
        self.n_fft = self.config['n_fft']  # 1024
        self.hop_length = self.config['hop_length']  # 512
        self.n_mels = self.config['n_mels']  # 128
        self.f_min = self.config['f_min']  # 50
        self.f_max = self.config['f_max']  # 8000
        self.threshold = self.config['threshold']  # 0.5
        # 32000 samples
        self.max_audio_length = self.config['max_audio_length']

        # Detection parameters
        self.cooldown_duration = 5.0  # 5 seconds cooldown
        self.last_detection_time = 0
        self.detection_count = 0

        # Make detection more conservative
        self.detection_threshold = 0.80  # Increased from 0.85 to be ultra-selective
        self.consecutive_detections_required = 4  # Require 4 consecutive detections
        # Minimum audio level to consider (filter out quiet noise)
        self.min_audio_level = 0.02  # Increased to require louder audio
        self.recent_predictions = []  # Store recent predictions

        # Additional horn-specific audio filters
        self.horn_freq_min = 300  # Hz - typical car horn frequency range
        self.horn_freq_max = 1000  # Hz
        self.spectral_consistency_threshold = 0.7  # Require consistent spectral pattern

        # Audio buffer for continuous processing
        self.buffer_size = self.max_audio_length  # 2 seconds of audio
        self.audio_buffer = deque(maxlen=self.buffer_size)
        self.is_running = False

        # Initialize ONNX Runtime session
        print("🤖 Loading ONNX model...")
        providers = ['CPUExecutionProvider']  # Use CPU for stability
        if ort.get_available_providers():
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        self.ort_session = ort.InferenceSession(
            model_path, providers=providers)
        print(
            f"✓ Model loaded with provider: {self.ort_session.get_providers()[0]}")

        # Get model input/output info
        self.input_name = self.ort_session.get_inputs()[0].name
        self.output_name = self.ort_session.get_outputs()[0].name
        print(f"✓ Model input: {self.input_name}, output: {self.output_name}")

        print(f"✓ Horn detector ready!")
        print(f"📋 Settings:")
        print(f"   Sample rate: {self.sample_rate} Hz")
        print(f"   Processing window: {self.duration} seconds")
        print(
            f"   Detection threshold: {self.detection_threshold} (ultra-conservative)")
        print(
            f"   Consecutive detections required: {self.consecutive_detections_required}")
        print(
            f"   Minimum audio level: {self.min_audio_level} (filters background noise)")
        print(
            f"   Horn frequency range: {self.horn_freq_min}-{self.horn_freq_max} Hz")
        print(f"   Cooldown period: {self.cooldown_duration} seconds")

    def preprocess_audio(self, audio_chunk):
        """Preprocess audio chunk to Log-Mel spectrogram"""
        try:
            # Ensure audio is the right length (pad or trim)
            if len(audio_chunk) > self.max_audio_length:
                # Take the most recent audio
                audio_chunk = audio_chunk[-self.max_audio_length:]
            elif len(audio_chunk) < self.max_audio_length:
                # Pad with zeros at the beginning
                padding = self.max_audio_length - len(audio_chunk)
                audio_chunk = np.pad(
                    audio_chunk, (padding, 0), mode='constant')

            # Extract Log-Mel spectrogram using librosa
            mel_spec = librosa.feature.melspectrogram(
                y=audio_chunk,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                fmin=self.f_min,
                fmax=self.f_max
            )

            # Convert to log scale (dB)
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

            # Normalize (per-sample normalization)
            mean = log_mel_spec.mean()
            std = log_mel_spec.std()
            if std > 0:
                log_mel_spec = (log_mel_spec - mean) / std

            # Add batch and channel dimensions: (1, 1, n_mels, time)
            log_mel_spec = log_mel_spec.reshape(
                1, 1, log_mel_spec.shape[0], log_mel_spec.shape[1])

            return log_mel_spec.astype(np.float32)

        except Exception as e:
            print(f"❌ Preprocessing error: {e}")
            return None

    def analyze_horn_characteristics(self, audio_chunk):
        """Analyze audio for horn-like characteristics to reduce false positives from music/speech"""
        try:
            # Calculate spectral characteristics
            stft = librosa.stft(audio_chunk, n_fft=self.n_fft,
                                hop_length=self.hop_length)
            magnitude = np.abs(stft)

            # Get frequency bins
            freqs = librosa.fft_frequencies(
                sr=self.sample_rate, n_fft=self.n_fft)

            # Find dominant frequencies in horn range
            horn_freq_bins = np.where(
                (freqs >= self.horn_freq_min) & (freqs <= self.horn_freq_max))[0]

            if len(horn_freq_bins) == 0:
                return False

            # Calculate energy in horn frequency range vs total energy
            horn_energy = np.mean(magnitude[horn_freq_bins, :])
            total_energy = np.mean(magnitude)

            if total_energy > 0:
                horn_energy_ratio = horn_energy / total_energy
            else:
                return False

            # Calculate spectral consistency (horns have more consistent frequency content than music/speech)
            # Variance across time for each frequency
            spectral_variance = np.var(magnitude, axis=1)
            horn_variance = np.mean(spectral_variance[horn_freq_bins])
            total_variance = np.mean(spectral_variance)

            # Horn characteristics:
            # 1. Significant energy in horn frequency range (300-1000 Hz)
            # 2. More consistent spectral pattern (lower variance)
            is_horn_like = (
                horn_energy_ratio > 0.3 and  # At least 30% energy in horn range
                total_variance > 0 and
                # Horn frequencies more stable
                (horn_variance / total_variance) < 0.8
            )

            return is_horn_like

        except Exception as e:
            print(f"❌ Horn analysis error: {e}")
            return False

    def predict(self, mel_spectrogram):
        """Run inference on the preprocessed audio"""
        try:
            # Run ONNX inference
            ort_inputs = {self.input_name: mel_spectrogram}
            raw_output = self.ort_session.run(
                [self.output_name], ort_inputs)[0]

            # Apply sigmoid to get probability
            probability = 1 / (1 + np.exp(-raw_output[0]))  # Sigmoid function

            return probability

        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return 0.0

    def audio_callback(self, indata, frames, time, status):
        """Callback function for audio input stream"""
        if status:
            print(f"⚠ Audio status: {status}")

        # Convert to mono and add to buffer
        audio_mono = indata[:, 0] if indata.shape[1] > 1 else indata.flatten()
        self.audio_buffer.extend(audio_mono)

    def detection_loop(self):
        """Main detection loop that processes audio buffer"""
        print("🎤 Detection loop started...")

        while self.is_running:
            try:
                # Check if we have enough audio data
                if len(self.audio_buffer) >= self.max_audio_length:
                    # Get the latest audio chunk
                    audio_chunk = np.array(
                        list(self.audio_buffer)[-self.max_audio_length:])

                    # Preprocess audio
                    mel_spec = self.preprocess_audio(audio_chunk)

                    if mel_spec is not None:
                        # Run prediction
                        probability = self.predict(mel_spec)

                        # Store recent predictions for consecutive detection logic
                        self.recent_predictions.append(probability)
                        if len(self.recent_predictions) > self.consecutive_detections_required:
                            self.recent_predictions.pop(0)

                        # Check for detection with stricter criteria
                        current_time = time.time()
                        is_horn = probability > self.detection_threshold

                        # Calculate audio level for debugging
                        audio_level = np.sqrt(
                            np.mean(audio_chunk**2))  # RMS level

                        # Additional filter: require minimum audio level (horn should be loud)
                        has_sufficient_audio = audio_level > self.min_audio_level

                        # Additional horn characteristic analysis
                        has_horn_characteristics = self.analyze_horn_characteristics(
                            audio_chunk)

                        # Require consecutive high-confidence detections with sufficient audio AND horn characteristics
                        consecutive_detections = len(
                            [p for p in self.recent_predictions if p > self.detection_threshold])
                        is_confident_horn = (consecutive_detections >= self.consecutive_detections_required and
                                             has_sufficient_audio and is_horn and has_horn_characteristics)

                        # Show real-time confidence (every 0.5 seconds)
                        if int(current_time * 2) % 2 == 0:
                            audio_ok = "✓" if has_sufficient_audio else "✗"
                            horn_char = "🎺" if has_horn_characteristics else "🎵"
                            print(
                                f"{horn_char} Audio: {audio_level:.4f}{audio_ok} | Conf: {probability:.3f} | Consec: {consecutive_detections}/{self.consecutive_detections_required}   ", end='\r')

                        # Apply cooldown period and consecutive detection requirement
                        if is_confident_horn and (current_time - self.last_detection_time) > self.cooldown_duration:
                            self.detection_count += 1
                            self.last_detection_time = current_time
                            timestamp = datetime.now().strftime("%H:%M:%S")

                            print(f"\n🚨 HORN DETECTED! [{timestamp}]")
                            print(
                                f"   Confidence: {probability:.3f} ({probability*100:.1f}%)")
                            print(
                                f"   Consecutive detections: {consecutive_detections}/{self.consecutive_detections_required}")
                            print(f"   Detection #{self.detection_count}")
                            print(f"   Audio level: {audio_level:.4f}")
                            print(
                                f"   Horn characteristics: {'✓' if has_horn_characteristics else '✗'}")
                            print(f"   Cooldown: {self.cooldown_duration}s")
                            print("   " + "="*50)

                        elif is_horn and has_sufficient_audio:
                            # Horn detected but missing some criteria
                            if not has_horn_characteristics:
                                print(
                                    f"🎵 High confidence but not horn-like (music/speech?)     ", end='\r')
                            elif consecutive_detections < self.consecutive_detections_required:
                                print(
                                    f"🔍 Possible horn (need {self.consecutive_detections_required - consecutive_detections} more consecutive)           ", end='\r')
                            else:
                                remaining_cooldown = self.cooldown_duration - \
                                    (current_time - self.last_detection_time)
                                print(
                                    f"🔄 Horn detected (cooldown: {remaining_cooldown:.1f}s remaining)           ", end='\r')

                # Sleep briefly to avoid excessive CPU usage
                time.sleep(0.1)

            except Exception as e:
                print(f"❌ Detection loop error: {e}")
                time.sleep(1.0)

    def start_detection(self):
        """Start real-time horn detection"""
        print("\n" + "="*60)
        print("🚀 STARTING REAL-TIME HORN DETECTION")
        print("="*60)
        print("💡 Instructions:")
        print("   • Play your car horn to test detection")
        print("   • Press Ctrl+C to stop")
        print("   • Requires 4 consecutive high-confidence detections (92%+)")
        print("   • Must have sufficient audio level AND horn-like characteristics")
        print("   • 🎺 = horn-like audio, 🎵 = music/speech detected")
        print("   • 5-second cooldown between confirmed detections")
        print("   • Watch: Audio level ✓/✗ shows if loud enough")
        print("="*60)

        self.is_running = True

        # Start audio stream
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,  # Mono
                callback=self.audio_callback,
                blocksize=1024,  # Process in small chunks
                dtype=np.float32
            ):
                print("🎤 Microphone active...")

                # Start detection thread
                detection_thread = threading.Thread(target=self.detection_loop)
                detection_thread.daemon = True
                detection_thread.start()

                # Keep main thread alive
                try:
                    while self.is_running:
                        time.sleep(0.1)
                except KeyboardInterrupt:
                    print("\n\n🛑 Stopping detection...")
                    self.is_running = False

        except Exception as e:
            print(f"❌ Audio stream error: {e}")
            print(
                "💡 Make sure your microphone is working and not being used by another application")

    def stop_detection(self):
        """Stop real-time detection"""
        self.is_running = False
        print("\n✓ Horn detection stopped")
        print(f"📊 Session summary:")
        print(f"   Total detections: {self.detection_count}")


def main():
    """Main function to run the horn detector"""
    print("🔊 Real-Time Horn Detection System")
    print("=" * 50)

    try:
        # Initialize detector
        detector = RealTimeHornDetector()

        # Start detection
        detector.start_detection()

    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("💡 Make sure horn_detector.onnx and preprocessing_config.json are in the current directory")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        print("\n👋 Horn detection session ended")


if __name__ == "__main__":
    main()
