# Development Guidelines

## Code Style Requirements
- Follow snake_case for functions and variables
- Use docstrings (one-liner format) for all functions
- Path operations: use `pathlib.Path` instead of string paths
- Import organization: stdlib → third-party → local
- Error messages: use emoji indicators (✓, ✗, 📹, etc.) for user feedback

## Task Completion Checklist
- [ ] Code follows snake_case naming convention
- [ ] All functions have docstrings
- [ ] No hardcoded paths (use Path objects)
- [ ] User-facing messages include appropriate indicators
- [ ] Error handling includes helpful guidance
- [ ] Performance metrics are logged

## Testing Considerations
- No automated test suite exists
- Manual testing: run on sample video from videos/ directory
- Verify: SRT file generation, audio extraction, statistics output
- Check for console output clarity and emoji usage

## Dependencies Required
- `faster-whisper`: Core transcription library
- `ffmpeg`: Audio extraction (system package)
- Python 3.7+
- CUDA toolkit (for GPU acceleration with RTX A5000)

## Input/Output Format
- **Input**: MP4 video files in `videos/` directory
- **Output**: 
  - `{name}.srt` (UTF-8 encoded subtitles)
  - `{name}_audio.wav` (PCM 16-bit, 16kHz, mono)
