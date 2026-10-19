import argparse
import json
import warnings
from itertools import repeat
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import soundfile as sf

from voxtream.config import SpeechGeneratorConfig
from voxtream.generator import SpeechGenerator
from voxtream.utils.generator import (
    existing_file,
    set_seed,
    text_generator,
)


def main():
    from voxtream.resources import resolve_asset, resolve_config

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-pa",
        "--prompt-audio",
        type=existing_file,
        help="Path to the prompt audio file (5-10 sec of target voice. Max 20 sec).",
        default=None,
    )
    parser.add_argument(
        "-t",
        "--text",
        type=str,
        help="Text to be synthesized (Max 1000 characters).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Path to the output audio file",
        default="output.wav",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=existing_file,
        help="Path to the config file",
        default=None,
    )
    parser.add_argument(
        "--spk-rate-config",
        type=existing_file,
        help="Path to the speaking rate config file",
        default=None,
    )
    parser.add_argument(
        "--spk-rate",
        type=float,
        help="Speaking rate (syllables per second)",
        default=None,
    )
    parser.add_argument(
        "-fs", "--full-stream", action="store_true", help="Enables full-streaming mode"
    )
    parser.add_argument(
        "-pe",
        "--prompt-enhancement",
        action="store_true",
        help="Enables prompt enhancement",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=None,
        help="Torch device for codec, prompt, and sampling work.",
    )
    parser.add_argument(
        "--transformer-backend",
        choices=["torch", "mlx"],
        default="torch",
        help="Transformer implementation; MLX requires --device mps.",
    )
    parser.add_argument(
        "--quantize",
        type=int,
        default=0,
        metavar="GROUP_SIZE",
        help="Quantize depth-transformer Linear layers (MLX only). "
        "0=off, 64=recommended group size.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=8,
        choices=[4, 8],
        help="Quantization bits (MLX only). Default 8.",
    )
    args = parser.parse_args()

    # Resolve bundled-resource defaults so installed console scripts work
    # from any CWD (REL-BL-001).
    if args.config is None:
        args.config = resolve_config("generator.json")
    if args.spk_rate_config is None:
        args.spk_rate_config = resolve_config("speaking_rate.json")
    if args.prompt_audio is None:
        args.prompt_audio = resolve_asset("audio/english_male.wav")

    set_seed()
    with open(args.config) as f:
        config = SpeechGeneratorConfig(**json.load(f))

    with open(args.spk_rate_config) as f:
        spk_rate_config = json.load(f)

    speech_generator = SpeechGenerator(
        config,
        spk_rate_config,
        device=args.device,
        transformer_backend=args.transformer_backend,
        quantize=args.quantize,
        quantize_bits=args.quantize_bits,
    )

    if args.text is None:
        speech_generator.logger.error("No text provided.")
        exit(0)

    speaking_rate = repeat(args.spk_rate) if args.spk_rate is not None else None

    speech_stream = speech_generator.generate_stream(
        prompt_audio_path=Path(args.prompt_audio),
        text=text_generator(args.text) if args.full_stream else args.text,
        speaking_rate=speaking_rate,
        enhance_prompt=args.prompt_enhancement,
    )

    # Stream frames to disk incrementally instead of accumulating the whole
    # utterance in memory (bounded at 60 s but pointless to buffer).
    with sf.SoundFile(
        args.output, "w", samplerate=config.mimi_sr, channels=1, subtype="PCM_16"
    ) as out_file:
        for audio_frame, _ in speech_stream:
            out_file.write(audio_frame)
    speech_generator.logger.info(f"Audio saved to {args.output}")


if __name__ == "__main__":
    main()
