import random
from pathlib import Path

import av
import matplotlib.pyplot as plt
import numpy as np


def load_audio(input_path: Path):
    """Decode input audio into float32 planar array [channels, samples]."""
    container = av.open(str(input_path))
    audio_stream = next((s for s in container.streams if s.type == "audio"), None)
    if audio_stream is None:
        raise RuntimeError("No audio stream found in input file.")

    chunks = []
    sample_rate = None
    layout_name = None

    resampler = None

    for frame in container.decode(audio=0):
        sample_rate = frame.sample_rate
        layout_name = frame.layout.name

        if resampler is None:
            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout=layout_name, rate=sample_rate
            )

        for out_frame in resampler.resample(frame):
            arr = out_frame.to_ndarray().astype(np.float32, copy=False)
            chunks.append(arr)

    container.close()

    if not chunks:
        raise RuntimeError("No decodable audio frames found.")

    audio = np.concatenate(chunks, axis=1)
    return audio, sample_rate, layout_name



def add_single_noise_segment(
    audio: np.ndarray, sample_rate: int, start_sec: float, duration_sec: float, amp: float, noise_type: str
):
    """Inject one clearly audible noise segment of a given type into a time interval."""
    channels, total_samples = audio.shape
    noisy = audio.copy()
    start = int(start_sec * sample_rate)
    end = int((start_sec + duration_sec) * sample_rate)
    end = min(end, total_samples)

    if end > start:
        t = np.linspace(0, duration_sec, end - start, endpoint=False)
        if noise_type == "white":
            noise = np.random.normal(0.0, amp, size=(channels, end - start)).astype(np.float32)
        elif noise_type == "sine":
            freq = 880
            noise = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            noise = np.tile(noise, (channels, 1))
        elif noise_type == "square":
            freq = 440
            noise = (amp * np.sign(np.sin(2 * np.pi * freq * t))).astype(np.float32)
            noise = np.tile(noise, (channels, 1))
        elif noise_type == "sawtooth":
            freq = 330
            noise = (amp * (2 * (t * freq % 1) - 1)).astype(np.float32)
            noise = np.tile(noise, (channels, 1))
        elif noise_type == "triangle":
            freq = 220
            noise = (amp * (2 * np.abs(2 * (t * freq % 1) - 1) - 1)).astype(np.float32)
            noise = np.tile(noise, (channels, 1))
        elif noise_type == "click":
            noise = np.zeros((channels, end - start), dtype=np.float32)
            click_pos = int(0.1 * (end - start))
            if 0 <= click_pos < end - start:
                noise[:, click_pos:click_pos+2] = amp
        elif noise_type == "beep":
            freq = 1760
            beep_len = int(0.2 * sample_rate)
            beep = (amp * np.sin(2 * np.pi * freq * t[:beep_len])).astype(np.float32)
            noise = np.zeros((channels, end - start), dtype=np.float32)
            noise[:, :beep_len] = beep
        else:
            noise = np.random.normal(0.0, amp, size=(channels, end - start)).astype(np.float32)
        noisy[:, start:end] += noise

    return np.clip(noisy, -1.0, 1.0)


def build_noise_schedule(variants: int, total_duration_sec: float, segment_duration_sec: float):
    """Build one distinct noise interval per file, spread across timeline with slight jitter."""
    usable = max(0.0, total_duration_sec - segment_duration_sec)
    if usable <= 0.0:
        return [0.0] * variants

    anchor_points = np.linspace(0.0, usable, variants)
    # Small jitter keeps files different while preserving broad spacing.
    jitter = min(0.5, max(0.05, usable / (variants * 12)))

    starts = []
    for point in anchor_points:
        start = float(point + random.uniform(-jitter, jitter))
        start = min(max(0.0, start), usable)
        starts.append(start)

    # Ensure ascending order to avoid very close accidental overlaps after jitter.
    starts.sort()
    return starts


def save_audio(output_path: Path, audio: np.ndarray, sample_rate: int, layout_name: str):
    """Encode float32 planar audio array to AAC in an M4A container."""
    container = av.open(str(output_path), mode="w")
    stream = container.add_stream("aac", rate=sample_rate)
    stream.layout = layout_name
    stream.bit_rate = 192000

    frame_size = 1024
    total_samples = audio.shape[1]

    for start in range(0, total_samples, frame_size):
        chunk = audio[:, start : start + frame_size]
        frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout_name)
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode(None):
        container.mux(packet)

    container.close()


def save_audio_wav(output_path: Path, audio: np.ndarray, sample_rate: int, layout_name: str):
    """Encode float32 planar audio array to PCM WAV for wide playback compatibility."""
    container = av.open(str(output_path), mode="w", format="wav")
    stream = container.add_stream("pcm_s16le", rate=sample_rate)
    stream.layout = layout_name

    frame_size = 1024
    total_samples = audio.shape[1]

    for start in range(0, total_samples, frame_size):
        chunk = audio[:, start : start + frame_size]
        pcm_chunk = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm_chunk, format="s16p", layout=layout_name)
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode(None):
        container.mux(packet)

    container.close()


def save_graphs(
    original_audio: np.ndarray,
    noisy_signals: list[np.ndarray],
    averaged_audio: np.ndarray,
    sample_rate: int,
    output_dir: Path,
):
    """Save waveform and spectrum plots for quick visual comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the first channel for visualization and limit duration for readability.
    max_seconds = 12
    max_samples = min(original_audio.shape[1], sample_rate * max_seconds)
    time_axis = np.arange(max_samples) / sample_rate

    original_ch = original_audio[0, :max_samples]
    noisy_stack = np.stack([sig[0, :max_samples] for sig in noisy_signals], axis=0)
    noisy_mean = np.mean(noisy_stack, axis=0)
    denoised_ch = averaged_audio[0, :max_samples]

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(time_axis, original_ch, color="#165a72", linewidth=0.8)
    axes[0].set_title("Original Signal (Channel 1)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(time_axis, noisy_mean, color="#c85c2f", linewidth=0.8)
    axes[1].set_title("Mean of Noisy Variants (Channel 1)")
    axes[1].set_ylabel("Amplitude")

    axes[2].plot(time_axis, denoised_ch, color="#2b7a0b", linewidth=0.8)
    axes[2].set_title("Averaged (Denoised) Signal (Channel 1)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Amplitude")

    fig.tight_layout()
    waveform_path = output_dir / "waveform_comparison.png"
    fig.savefig(waveform_path, dpi=180)
    plt.close(fig)

    # Frequency-domain comparison of original, mean noisy, and denoised signals.
    n_fft = max_samples
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    orig_spec = np.abs(np.fft.rfft(original_ch))
    noisy_spec = np.abs(np.fft.rfft(noisy_mean))
    denoised_spec = np.abs(np.fft.rfft(denoised_ch))

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(freqs, 20 * np.log10(orig_spec + 1e-8), label="Original", linewidth=1.0)
    ax.plot(freqs, 20 * np.log10(noisy_spec + 1e-8), label="Mean Noisy", linewidth=1.0)
    ax.plot(freqs, 20 * np.log10(denoised_spec + 1e-8), label="Denoised", linewidth=1.0)
    ax.set_xlim(0, min(sample_rate / 2, 6000))
    ax.set_title("Spectrum Comparison (dB)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    spectrum_path = output_dir / "spectrum_comparison.png"
    fig.savefig(spectrum_path, dpi=180)
    plt.close(fig)

    print(f"Saved graph: {waveform_path}")
    print(f"Saved graph: {spectrum_path}")


def main():
    input_path = Path("Mero krishn kanhiyaa (1).m4a")
    original_wav_output = Path("Mero krishn kanhiyaa (1).wav")
    output_base = "Mero krishn kanhiyaa (1)_noisy"
    denoised_output = Path("Mero krishn kanhiyaa (1)_denoised_avg.m4a")
    denoised_output_wav = Path("Mero krishn kanhiyaa (1)_denoised_avg.wav")
    graph_output_dir = Path("graphs")
    variants = 7
    segment_duration_sec = 2.0
    noise_amp = 0.28

    audio, sample_rate, layout_name = load_audio(input_path)
    noisy_signals = []
    total_duration_sec = audio.shape[1] / sample_rate
    schedule = build_noise_schedule(variants, total_duration_sec, segment_duration_sec)

    save_audio_wav(original_wav_output, audio, sample_rate, layout_name)
    print(f"Created playable WAV for original: {original_wav_output}")

    noise_types = [
        "white", "sine", "square", "sawtooth", "triangle", "click", "beep"
    ]
    for index in range(1, variants + 1):
        start_sec = schedule[index - 1]
        end_sec = start_sec + segment_duration_sec
        noise_type = noise_types[(index - 1) % len(noise_types)]
        noisy_audio = add_single_noise_segment(
            audio, sample_rate, start_sec, segment_duration_sec, noise_amp, noise_type
        )
        noisy_signals.append(noisy_audio)
        output_path = Path(f"{output_base}_{index}.m4a")
        output_path_wav = Path(f"{output_base}_{index}.wav")
        save_audio(output_path, noisy_audio, sample_rate, layout_name)
        save_audio_wav(output_path_wav, noisy_audio, sample_rate, layout_name)
        print(
            f"Created noisy file: {output_path} | noise window: {start_sec:05.2f}s to {end_sec:05.2f}s | type: {noise_type}"
        )
        print(f"Created playable noisy WAV: {output_path_wav}")

    # Signal averaging reduces uncorrelated random noise across variants.
    averaged_audio = np.mean(np.stack(noisy_signals, axis=0), axis=0).astype(np.float32)
    averaged_audio = np.clip(averaged_audio, -1.0, 1.0)
    save_audio(denoised_output, averaged_audio, sample_rate, layout_name)
    print(f"Created denoised file by averaging: {denoised_output}")
    save_audio_wav(denoised_output_wav, averaged_audio, sample_rate, layout_name)
    print(f"Created denoised WAV file: {denoised_output_wav}")
    save_graphs(audio, noisy_signals, averaged_audio, sample_rate, graph_output_dir)


if __name__ == "__main__":
    main()
