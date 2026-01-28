# Whisper2 - Sistema de Transcrição de Vídeos Otimizado

Sistema de transcrição de vídeos em português usando OpenAI Whisper com aceleração GPU NVIDIA, processamento paralelo e geração automática de legendas SRT.

## 🚀 Características

- **Alta Qualidade**: Modelo Whisper large-v3 com precisão máxima
- **Aceleração GPU**: Otimizado para NVIDIA RTX A5000 (24GB VRAM)
- **Processamento Paralelo**: Até 3 vídeos simultâneos
- **Throughput 3x**: Processamento verdadeiramente paralelo
- **Legendas SRT**: Geração automática de arquivos de legenda
- **VAD Inteligente**: Detecção de atividade de voz para melhor segmentação
- **Preservação de Áudio**: Mantém arquivos WAV extraídos para referência

## 📋 Requisitos de Hardware

- **GPU**: NVIDIA com suporte CUDA (recomendado: RTX A5000 ou superior)
- **VRAM**: Mínimo 8GB (recomendado: 24GB para processamento paralelo)
- **RAM**: 16GB ou mais
- **CPU**: Multi-core (otimizado para 96 threads)

## 🛠️ Instalação

### 1. Instalar dependências do sistema

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install ffmpeg

# Ou via conda
conda install -c conda-forge ffmpeg
```

### 2. Instalar dependências Python

```bash
pip install -r requirements.txt
```

### 3. Verificar instalação CUDA

```bash
# Verificar se PyTorch detecta a GPU
python -c "import torch; print(f'CUDA disponível: {torch.cuda.is_available()}')"
```

## 📁 Estrutura do Projeto

```
whisper2/
├── transcribe_optimized.py  # Script principal
├── requirements.txt          # Dependências Python
├── README.md                 # Este arquivo
├── CLAUDE.md                 # Documentação para Claude Code
└── videos/                   # Coloque seus vídeos MP4 aqui
    ├── video1.mp4
    ├── video1.srt           # Legendas geradas
    ├── video1_audio.wav     # Áudio extraído
    └── ...
```

## 🎬 Como Usar

### 1. Preparar vídeos

Coloque seus arquivos MP4 na pasta `videos/`:

```bash
mkdir -p videos
cp seus_videos/*.mp4 videos/
```

### 2. Executar transcrição

```bash
python transcribe_optimized.py
```

O script irá:
1. Detectar todos os arquivos `.mp4` na pasta `videos/`
2. Extrair o áudio de cada vídeo
3. Transcrever usando Whisper large-v3 com GPU
4. Gerar arquivos `.srt` de legendas
5. Manter os arquivos `_audio.wav` extraídos

### 3. Resultados

Para cada vídeo `video.mp4`, serão gerados:
- `video.srt` - Legendas no formato SubRip (UTF-8)
- `video_audio.wav` - Áudio extraído (16kHz, mono, PCM 16-bit)

## ⚙️ Configurações de Transcrição

O script usa configurações otimizadas para qualidade máxima:

```python
model = WhisperModel(
    "large-v3",              # Modelo de maior qualidade
    device="cuda",           # Aceleração GPU
    compute_type="float16",  # Precisão ótima
)

transcribe_params = {
    "beam_size": 5,                          # Busca em feixe para melhor qualidade
    "language": "pt",                        # Português
    "vad_filter": True,                      # Filtro de detecção de voz
    "condition_on_previous_text": True,      # Preserva contexto
    "compression_ratio_threshold": 2.4,      # Detecta alucinações
    "log_prob_threshold": -1.0,              # Filtra baixa confiança
}
```

## 🎯 Processamento Paralelo

O sistema processa até **3 vídeos simultaneamente**:

- Cada worker carrega sua própria instância do modelo
- Uso eficiente de 24GB VRAM (aproximadamente 6-8GB por instância)
- Throughput 3x em comparação com processamento sequencial
- Mantém qualidade máxima (large-v3)

## 📊 Métricas de Performance

O script exibe estatísticas detalhadas:

- **Velocidade**: Quantas vezes mais rápido que tempo real (ex: 5.2x)
- **Throughput Paralelo**: Taxa combinada de processamento
- **Tempo por vídeo**: Extração + transcrição
- **Taxa de processamento**: Minutos de vídeo por minuto real

Exemplo de output:
```
🚀 Throughput paralelo: 15.6x tempo real
🚀 Taxa de processamento: 15.6 minutos de vídeo por minuto real
```

## 🔧 Solução de Problemas

### ffmpeg não encontrado
```bash
sudo apt-get install ffmpeg
# ou
conda install -c conda-forge ffmpeg
```

### CUDA não disponível
```bash
# Verificar instalação do PyTorch com CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Erro de memória GPU (Out of Memory)
- Reduza o número de processos paralelos no código (linha 201):
```python
num_processos = 2  # ou 1 para GPUs com menos VRAM
```

### Qualidade de transcrição baixa
- Verifique se o áudio está claro
- Teste com `beam_size` maior (até 10)
- Desabilite `vad_filter` se houver cortes indevidos

## 📝 Formato SRT

As legendas geradas seguem o formato SubRip padrão:

```
1
00:00:00,000 --> 00:00:03,500
Primeira linha da transcrição

2
00:00:03,500 --> 00:00:07,200
Segunda linha da transcrição
```

- Codificação: UTF-8
- Timestamps: HH:MM:SS,mmm
- Compatível com todos os players de vídeo

## 🤝 Contribuindo

Este projeto usa:
- Python 3.8+
- faster-whisper para transcrição
- ffmpeg para processamento de áudio
- CUDA para aceleração GPU

### Estilo de código
- Convenção: snake_case
- Docstrings obrigatórias
- Mensagens em português
- Emojis nos logs de usuário

## 📄 Licença

Este projeto usa o modelo Whisper da OpenAI e a biblioteca faster-whisper.

## 🔗 Links Úteis

- [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [ffmpeg](https://ffmpeg.org/)
- [SubRip Format](https://en.wikipedia.org/wiki/SubRip)

## 💡 Dicas

1. **Melhor Qualidade**: Use vídeos com áudio claro e sem ruído de fundo
2. **Performance**: GPUs com mais VRAM permitem mais processos paralelos
3. **Armazenamento**: Mantenha espaço livre (áudio WAV ocupa espaço)
4. **Lotes Grandes**: O processamento paralelo é mais eficiente com múltiplos vídeos
5. **Verificação**: Sempre revise as legendas geradas para correções finais

## 📞 Suporte

Para problemas ou dúvidas:
1. Verifique a seção "Solução de Problemas"
2. Consulte o arquivo CLAUDE.md para detalhes técnicos
3. Teste com um único vídeo pequeno primeiro
