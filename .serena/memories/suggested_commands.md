# Suggested Commands

## Running the Application
```bash
# Run the full transcription pipeline on all videos in videos/ folder
python transcribe_optimized.py

# Run with specific Python version (if needed)
python3 transcribe_optimized.py
```

## Dependencies Setup
```bash
# Install faster-whisper
pip install faster-whisper

# Install ffmpeg (system dependency)
sudo apt-get install ffmpeg

# Or using conda if available
conda install -c conda-forge ffmpeg
```

## Debugging & Development
```bash
# Check if ffmpeg is installed and working
ffmpeg -version

# Test audio extraction manually
ffmpeg -i videos/input.mp4 -vn -acodec pcm_s16le -ar 16000 -ac 1 test_audio.wav

# Check CUDA availability in Python
python -c "import torch; print(torch.cuda.is_available())"
```

## File Management
```bash
# List generated SRT files (subtitles)
ls -la videos/*.srt

# List extracted audio files
ls -la videos/*_audio.wav

# Clean up generated files (keep videos)
rm videos/*.srt videos/*_audio.wav
```
