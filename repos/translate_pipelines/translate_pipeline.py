#!/usr/bin/env python3
"""Translate text sidecars, generate TTS audio, replace video audio, and stitch parts."""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import requests


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    work_dir: Path
    nllb_url: str
    tts_url: str
    source_lang: str
    target_lang: str
    tts_language: str
    ref_text: str
    ref_audio: Path
    concat_output_name: str
    keep_intermediate: bool
    continue_on_error: bool
    skip_translation: bool


@dataclass
class MediaPair:
    stem: str
    video_path: Path
    text_path: Path


class NLLBClient:
    def __init__(self, url: str, timeout_seconds: int = 120) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        payload = {
            "text": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
        }
        response = requests.post(self.url, json=payload, timeout=self.timeout_seconds)
        response.raise_for_status()

        data = response.json()
        if isinstance(data, dict):
            # Handle common API response shapes.
            for key in ("translated_text", "translation", "text", "output"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value

        if isinstance(data, str) and data.strip():
            return data

        raise ValueError(f"Unexpected translation response: {json.dumps(data)[:300]}")


class QwenTTSClient:
    def __init__(self, url: str, timeout_seconds: int = 300) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds

    def generate_audio(
        self,
        text: str,
        language: str,
        ref_text: str,
        ref_audio_path: Path,
        output_audio_path: Path,
    ) -> None:
        mime_type = mimetypes.guess_type(ref_audio_path.name)[0] or "application/octet-stream"

        with ref_audio_path.open("rb") as ref_audio_file:
            files = {
                "ref_audio": (ref_audio_path.name, ref_audio_file, mime_type),
            }
            data = {
                "text": text,
                "language": language,
                "ref_text": ref_text,
            }
            response = requests.post(
                self.url,
                data=data,
                files=files,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()

            output_audio_path.parent.mkdir(parents=True, exist_ok=True)
            output_audio_path.write_bytes(response.content)


def natural_sort_key(text: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg first.")


def discover_pairs(input_dir: Path) -> List[MediaPair]:
    pairs: List[MediaPair] = []

    for path in input_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        text_path = input_dir / f"{path.stem}.txt"
        if not text_path.exists():
            continue

        pairs.append(MediaPair(stem=path.stem, video_path=path, text_path=text_path))

    pairs.sort(key=lambda p: natural_sort_key(p.stem))
    return pairs


def replace_audio(video_path: Path, audio_path: Path, output_video_path: Path) -> None:
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_video_path),
    ]
    run_command(command)


def concatenate_videos(video_paths: Sequence[Path], output_path: Path, work_dir: Path) -> None:
    list_file = work_dir / "concat_list.txt"
    list_file.parent.mkdir(parents=True, exist_ok=True)

    with list_file.open("w", encoding="utf-8") as fh:
        for path in video_paths:
            # ffmpeg concat demuxer expects exact escaping for single quotes.
            escaped = str(path).replace("'", "'\\''")
            fh.write(f"file '{escaped}'\n")

    command = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(output_path),
    ]
    run_command(command)


def run_command(command: Sequence[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            f"{' '.join(command)}\n\n"
            f"stdout:\n{result.stdout[-4000:]}\n\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )


def process_pair(
    pair: MediaPair,
    config: PipelineConfig,
    nllb_client: NLLBClient,
    tts_client: QwenTTSClient,
) -> Path:
    print(f"\nProcessing part: {pair.stem}")

    source_text = pair.text_path.read_text(encoding="utf-8").strip()
    if not source_text:
        raise ValueError(f"Text file is empty: {pair.text_path}")

    if config.skip_translation:
        translated_text = source_text
    else:
        translated_text = nllb_client.translate(
            text=source_text,
            source_lang=config.source_lang,
            target_lang=config.target_lang,
        )

    translated_text_path = config.output_dir / "translated_text" / f"{pair.stem}.txt"
    translated_text_path.parent.mkdir(parents=True, exist_ok=True)
    translated_text_path.write_text(translated_text, encoding="utf-8")

    generated_audio_path = config.work_dir / "generated_audio" / f"{pair.stem}.wav"
    tts_client.generate_audio(
        text=translated_text,
        language=config.tts_language,
        ref_text=config.ref_text,
        ref_audio_path=config.ref_audio,
        output_audio_path=generated_audio_path,
    )

    translated_video_path = config.output_dir / "parts" / f"{pair.stem}.mp4"
    replace_audio(
        video_path=pair.video_path,
        audio_path=generated_audio_path,
        output_video_path=translated_video_path,
    )

    return translated_video_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Translate per-part text files, generate TTS audio, replace each video part audio, "
            "and concatenate translated parts into one final video."
        )
    )

    parser.add_argument("--input-dir", required=True, type=Path, help="Folder containing part videos and .txt files")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Destination folder. Defaults to sibling folder: "
            "<input-dir-name>_translated_<target-lang-code>"
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("work"),
        help="Temporary working folder for generated files",
    )

    parser.add_argument(
        "--nllb-url",
        default="http://0.0.0.0:9000/translate",
        help="NLLB translation endpoint",
    )
    parser.add_argument(
        "--tts-url",
        default="http://0.0.0.0:8083/tts/non-streaming",
        help="Qwen TTS endpoint",
    )

    parser.add_argument("--source-lang", default="eng_Latn", help="NLLB source language code")
    parser.add_argument("--target-lang", default="eng_Latn", help="NLLB target language code")
    parser.add_argument(
        "--tts-language",
        default="English",
        help="Qwen TTS language field value (currently likely English for your endpoint)",
    )

    parser.add_argument("--ref-text", required=True, help="Reference text for Qwen TTS style prompt")
    parser.add_argument("--ref-audio", required=True, type=Path, help="Reference audio for Qwen TTS")

    parser.add_argument(
        "--concat-output-name",
        default="final_translated.mp4",
        help="Final concatenated output filename",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep intermediate generated audio files",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing other parts if one part fails",
    )
    parser.add_argument(
        "--skip-translation",
        action="store_true",
        help="Skip NLLB translation and send original text directly to TTS",
    )

    return parser


def resolve_output_dir(input_dir: Path, output_dir: Path | None, target_lang: str) -> Path:
    if output_dir is not None:
        return output_dir

    return input_dir.parent / f"{input_dir.name}_translated_{target_lang}"


def validate_config(config: PipelineConfig) -> None:
    if not config.input_dir.exists() or not config.input_dir.is_dir():
        raise ValueError(f"Input directory not found: {config.input_dir}")

    if not config.ref_audio.exists():
        raise ValueError(f"Reference audio not found: {config.ref_audio}")

    if not config.ref_text.strip():
        raise ValueError("--ref-text must not be empty")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    output_dir = resolve_output_dir(args.input_dir, args.output_dir, args.target_lang)

    config = PipelineConfig(
        input_dir=args.input_dir,
        output_dir=output_dir,
        work_dir=args.work_dir,
        nllb_url=args.nllb_url,
        tts_url=args.tts_url,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        tts_language=args.tts_language,
        ref_text=args.ref_text,
        ref_audio=args.ref_audio,
        concat_output_name=args.concat_output_name,
        keep_intermediate=args.keep_intermediate,
        continue_on_error=args.continue_on_error,
        skip_translation=args.skip_translation,
    )

    try:
        validate_config(config)
        ensure_ffmpeg()

        pairs = discover_pairs(config.input_dir)
        if not pairs:
            print(
                "No video+.txt pairs found. Ensure each video has a matching .txt with same stem.",
                file=sys.stderr,
            )
            return 1

        config.output_dir.mkdir(parents=True, exist_ok=True)
        config.work_dir.mkdir(parents=True, exist_ok=True)

        nllb_client = NLLBClient(config.nllb_url)
        tts_client = QwenTTSClient(config.tts_url)

        produced_parts: List[Path] = []
        failures: List[str] = []

        print(f"Found {len(pairs)} media pairs in {config.input_dir}")
        for pair in pairs:
            try:
                part_output = process_pair(pair, config, nllb_client, tts_client)
                produced_parts.append(part_output)
                print(f"Completed part: {pair.stem}")
            except Exception as exc:  # pylint: disable=broad-except
                message = f"Failed part {pair.stem}: {exc}"
                failures.append(message)
                print(message, file=sys.stderr)
                if not config.continue_on_error:
                    raise

        if not produced_parts:
            print("No output parts were produced.", file=sys.stderr)
            return 1

        final_output = config.output_dir / config.concat_output_name
        concatenate_videos(produced_parts, final_output, config.work_dir)

        print("\nPipeline complete")
        print(f"Parts output folder: {config.output_dir / 'parts'}")
        print(f"Translated text folder: {config.output_dir / 'translated_text'}")
        print(f"Final merged video: {final_output}")

        if failures:
            print("\nCompleted with failures:", file=sys.stderr)
            for item in failures:
                print(f"- {item}", file=sys.stderr)

        if not config.keep_intermediate:
            shutil.rmtree(config.work_dir, ignore_errors=True)

        return 0 if not failures else 2

    except Exception as exc:  # pylint: disable=broad-except
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
