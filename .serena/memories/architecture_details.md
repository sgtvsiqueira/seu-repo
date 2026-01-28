# Architecture Details

## Codebase Structure

### Main Script: `transcribe_optimized.py`
Single Python script containing all functionality organized in functions:

1. **`extrair_audio(video_path, audio_path)`**
   - Extracts audio from video using ffmpeg
   - Configuration: PCM 16-bit, 16kHz sample rate, mono
   - Returns boolean success status

2. **`formatar_timestamp_srt(seconds)`**
   - Converts seconds (float) to SRT timestamp format (HH:MM:SS,mmm)
   - Used for subtitle timing

3. **`gerar_srt(segments, output_path)`**
   - Generates SRT subtitle file from transcription segments
   - Each segment contains: index, time range, and text

4. **`transcrever_video(video_path, model)`**
   - Main processing function for a single video
   - Orchestrates extraction, transcription, and output generation
   - Returns dict with statistics

5. **`verificar_ffmpeg()`**
   - Dependency check for ffmpeg
   - Returns boolean and exits if missing

6. **`main()`**
   - Entry point
   - Batch processes all MP4 files in videos/ directory
   - Loads Whisper model once and reuses for all videos
   - Prints comprehensive statistics

## Data Flow

```
Video Files (MP4)
    ↓
extract_audio() → WAV File (16kHz, mono, PCM)
    ↓
model.transcribe() → Segments with timestamps
    ↓
gerar_srt() → SRT File + Console Output
    ↓
Statistics & Summary
```

## Whisper Configuration (from transcribe_optimized.py:107-120)
- **beam_size**: 5 (quality vs speed balance)
- **language**: "pt" (Portuguese)
- **vad_filter**: True (Voice Activity Detection enabled)
- **vad_parameters**: 500ms min silence, 0.5 threshold
- **condition_on_previous_text**: True (context preservation)
- **compression_ratio_threshold**: 2.4 (hallucination detection)
- **log_prob_threshold**: -1.0 (low confidence filter)
- **no_speech_threshold**: 0.6 (silence detection)
- **word_timestamps**: False (disabled for speed)

## Output Files
- **SRT Files**: `{video_name}.srt` (subtitle format)
- **Audio Files**: `{video_name}_audio.wav` (extracted audio kept for reference)
- All output files are saved in the same directory as input videos

## Performance Optimizations
- GPU acceleration with CUDA (float16 for speed and quality)
- Model loaded once, reused for all videos
- Parallel workers: 8 workers × 24 CPU threads each
- VAD filtering reduces unnecessary processing
- Output formatting includes real-time progress feedback
