# Video Translation + TTS Pipeline

This pipeline processes a folder of chunked videos and matching text files:

- Input pattern per part: `1.mp4` and `1.txt`
- For each part:
1. Read `*.txt`
2. Translate text via NLLB API
3. Generate speech audio from translated text via Qwen TTS API
4. Strip original video audio and replace with generated audio
- After all parts: concatenate translated parts into one final video
- Outputs are written into a sibling folder by default (same parent directory)

## Requirements

- Python 3.10+
- `ffmpeg` available in PATH
- Reachable APIs:
1. NLLB translation API (default: `http://0.0.0.0:9000/translate`)
2. Qwen TTS API (default: `http://0.0.0.0:8083/tts/non-streaming`)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Folder Layout Example

```text
input_parts/
  1.mp4
  1.txt
  2.mp4
  2.txt
  ...
```

## Run

```bash
python translate_pipeline.py \
  --input-dir /path/to/input_parts \
  --source-lang eng_Latn \
  --target-lang eng_Latn \
  --tts-language English \
  --ref-text "The stale smell of old beer lingers..." \
  --ref-audio /path/to/harvard.wav
```

Default output folder:

- If input is `/data/drive/my_parts`, output becomes `/data/drive/my_parts_translated_eng_Latn`

Inside output:

- `parts/`: translated part videos with replaced audio
- `translated_text/`: translated text per part
- `final_translated.mp4`: concatenated final video

## For Your Current Setup

Since your current Qwen endpoint supports English only:

- Keep `--tts-language English`
- If translated output must still be English, use `--target-lang eng_Latn`
- If your NLLB target is another language but TTS cannot yet synthesize it, use `--skip-translation` for now or keep target as English until multilingual TTS is available

Example with your service hosts:

```bash
python translate_pipeline.py \
  --input-dir /Volumes/GoogleDrive/MyDrive/project/chunks \
  --nllb-url http://10.10.0.218:9000/translate \
  --tts-url http://10.10.0.218:8000/tts/non-streaming \
  --source-lang eng_Latn \
  --target-lang eng_Latn \
  --tts-language English \
  --ref-text "The stale smell of old beer lingers. It takes heat to bring out the odor." \
  --ref-audio /Users/me/audio/harvard.wav
```

## Notes

- Pairing is based on same stem name (`N.mp4` + `N.txt`).
- Processing order uses natural sort: `1, 2, ..., 10`.
- Use `--continue-on-error` to keep processing remaining parts on failures.
- Use `--keep-intermediate` to keep generated wav files.

## Google Drive Upload Behavior

This script writes output into a new sibling folder in the same local directory as input.

If your Google Drive is mounted as a local filesystem (common), this effectively writes/uploads into Drive immediately. If you need direct Google Drive API uploads (without mounted drive), that can be added in a next step.
