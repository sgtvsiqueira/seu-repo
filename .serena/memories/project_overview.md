# Project Overview

## Purpose
Whisper2 é um script de transcrição de vídeos otimizado que utiliza a biblioteca `faster-whisper` para converter áudio de vídeos em legendas SRT usando o modelo large-v3 em GPU NVIDIA.

## Tech Stack
- **Language**: Python 3
- **Core Libraries**:
  - `faster-whisper`: Transcrição de áudio otimizada para GPU
  - `ffmpeg`: Extração de áudio de vídeos
- **Hardware**:
  - GPU: NVIDIA RTX A5000 com 24GB VRAM
  - CPU: 96 threads disponíveis
  - Configuração otimizada para computação CUDA

## Project Purpose
O projeto processa uma coleção de arquivos de vídeo (em português) localizados em `videos/`, extrai o áudio usando ffmpeg, transcreve o áudio com Whisper (modelo large-v3), e gera arquivos SRT (legendas) e áudio WAV extraído.

## Architecture
- **Single Script Architecture**: O projeto é composto por um único script principal `transcribe_optimized.py`
- **Main Components**:
  1. Audio extraction from video files (ffmpeg integration)
  2. Whisper model loading with GPU optimization
  3. Audio transcription with language detection
  4. SRT subtitle generation from transcription segments
  5. Performance statistics and reporting

## Code Style & Conventions
- **Docstrings**: Utilizadas em funções (resumidas em uma linha)
- **Type Hints**: Não utilizadas extensivamente no código
- **Variable Naming**: snake_case para variáveis e funções
- **Comments**: Português para comentários e mensagens de usuário
- **Error Handling**: Try/catch básico com mensagens amigáveis ao usuário
- **Path Handling**: Utiliza `pathlib.Path` para manipulação de caminhos

## Key Optimizations
- CUDA GPU acceleration (float16 compute type for quality)
- VAD (Voice Activity Detection) para melhor segmentação
- Parallel workers configuration (8 workers com 24 threads cada)
- Compression ratio threshold para detectar alucinações
- Context preservation between segments
