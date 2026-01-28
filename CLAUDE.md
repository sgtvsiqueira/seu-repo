# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Whisper2** is an optimized video transcription system that converts audio from Portuguese video files into SRT subtitle files using OpenAI's Whisper model (large-v3) accelerated on NVIDIA GPU.

**Tech Stack**: Python 3, faster-whisper, ffmpeg, CUDA (GPU acceleration)

**Hardware Target**: NVIDIA RTX A5000 (24GB VRAM), 96 CPU threads

## Architecture

### Single Script Design
The project consists of a single main script `transcribe_optimized.py` with these key components:

- **Audio Extraction** (`extrair_audio`): Uses ffmpeg to extract PCM 16-bit audio at 16kHz in mono format
- **Transcription** (`transcrever_video`): Orchestrates Whisper transcription with GPU acceleration
- **Subtitle Generation** (`gerar_srt`): Converts transcription segments to SRT format
- **Batch Processing** (`main`): Processes all MP4 files in the `videos/` directory sequentially, reusing a single loaded Whisper model

### Data Flow
```
MP4 Videos → ffmpeg extraction → PCM WAV (16kHz) → Whisper transcription → SRT + audio output
```

### Whisper Configuration Highlights
- **Model**: large-v3 (highest quality)
- **Device**: CUDA GPU with float16 compute type
- **Language**: Portuguese ("pt")
- **VAD Filtering**: Enabled with 500ms minimum silence duration
- **Context Preservation**: Previous segment text used for better accuracy
- **Hallucination Detection**: compression_ratio_threshold = 2.4

### Output Files
- `{video_name}.srt`: UTF-8 encoded subtitles with timestamps (HH:MM:SS,mmm format)
- `{video_name}_audio.wav`: Extracted audio preserved for reference

## Common Development Commands

### Running the Application
```bash
# Process all videos in videos/ directory
python transcribe_optimized.py

# With explicit Python 3
python3 transcribe_optimized.py
```

### Dependency Installation
```bash
# Core library for Whisper transcription
pip install faster-whisper

# System dependency for audio extraction
sudo apt-get install ffmpeg

# Alternative with conda
conda install -c conda-forge ffmpeg
```

### Manual Testing & Debugging
```bash
# Verify ffmpeg installation
ffmpeg -version

# Test audio extraction on a single video
ffmpeg -i videos/test_video.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 test_audio.wav

# Verify CUDA/GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Clean generated files (keep videos)
rm videos/*.srt videos/*_audio.wav

# List generated output
ls -lah videos/*.srt
ls -lah videos/*_audio.wav
```

## Code Style & Conventions

- **Naming**: snake_case for functions and variables
- **Docstrings**: Single-line summaries for all functions
- **Paths**: Use `pathlib.Path` instead of string paths
- **User Feedback**: Use emoji indicators (✓, ✗, 📹, 🎯, etc.) in console output
- **Language**: Portuguese comments and messages for user-facing output
- **Error Handling**: Try/catch blocks with helpful error messages and installation guidance

## Key Implementation Details

### Audio Extraction Configuration
- Codec: PCM signed 16-bit little endian (pcm_s16le)
- Sample rate: 16000 Hz (16kHz) - optimal for Whisper
- Channels: 1 (mono)
- These settings are crucial for Whisper accuracy and should not be changed

### Whisper Transcription Parameters
The script uses these important Whisper settings:
- `beam_size=5`: Balances quality and speed
- `vad_filter=True`: Enables Voice Activity Detection
- `condition_on_previous_text=True`: Preserves context between segments
- `log_prob_threshold=-1.0`: Filters low-confidence segments
- `compression_ratio_threshold=2.4`: Detects and filters hallucinated text

### Performance Optimization
- Single model instance loaded once and reused for all videos
- 8 parallel workers with 24 CPU threads each
- GPU acceleration dramatically reduces processing time
- Performance metrics printed: speed (x real-time), total time, processing rate

## Task Completion Checklist

When working on modifications:
- [ ] Follow snake_case naming
- [ ] Add docstrings to all new functions
- [ ] Use pathlib.Path for file operations
- [ ] Include user feedback with emoji indicators
- [ ] Test on sample video from videos/ directory
- [ ] Verify SRT output format correctness
- [ ] Check that audio extraction produces valid WAV files
- [ ] Validate console output clarity

## Important Notes

- The script expects MP4 files in the `videos/` directory
- ffmpeg must be installed as a system dependency
- CUDA toolkit required for GPU acceleration on RTX A5000
- All output files are placed in the same directory as the input videos
- No automated test suite exists; rely on manual validation
- The model is loaded once and reused, making batch processing efficient
