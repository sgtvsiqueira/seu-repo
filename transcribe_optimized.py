#!/usr/bin/env python3
"""
Script otimizado de transcrição com faster-whisper e PROCESSAMENTO PARALELO
- Usa GPU NVIDIA RTX A5000
- Modelo large-v3 para máxima qualidade (float16)
- Gera arquivos SRT para legendas
- Mantém arquivos de áudio extraídos
- Otimizado para 96 threads CPU + 24GB VRAM
- Processamento paralelo de até 3 vídeos simultâneos
- Cada worker carrega sua própria instância do modelo
- Throughput 3x maior mantendo qualidade máxima
"""

from faster_whisper import WhisperModel
import os
import time
from pathlib import Path
import subprocess
import sys
from multiprocessing import Pool, cpu_count, Lock
from functools import partial
import threading

def extrair_audio(video_path, audio_path):
    """Extrai áudio do vídeo usando ffmpeg"""
    print(f"Extraindo áudio de {os.path.basename(video_path)}...")

    cmd = [
        'ffmpeg',
        '-i', str(video_path),
        '-vn',  # Sem vídeo
        '-acodec', 'pcm_s16le',  # Codec PCM para melhor qualidade
        '-ar', '16000',  # Sample rate 16kHz (ótimo para Whisper)
        '-ac', '1',  # Mono
        '-y',  # Sobrescrever se existir
        str(audio_path)
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"✓ Áudio extraído: {audio_path.name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Erro ao extrair áudio: {e}")
        return False

def formatar_timestamp_srt(seconds):
    """Converte segundos para formato SRT (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def gerar_srt(segments, output_path):
    """Gera arquivo SRT a partir dos segmentos transcritos"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, segment in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(f"{formatar_timestamp_srt(segment['start'])} --> {formatar_timestamp_srt(segment['end'])}\n")
            f.write(f"{segment['text'].strip()}\n\n")

def transcrever_video_worker(video_path, worker_id=None):
    """Worker para processar um vídeo individualmente (cada worker carrega seu próprio modelo)"""
    # Cada worker carrega sua própria instância do modelo
    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16",
        num_workers=4,  # Workers internos do Whisper reduzidos
        cpu_threads=12,  # Threads por worker reduzidos
        download_root=None
    )

    return transcrever_video(video_path, model, worker_id)

def transcrever_video(video_path, model, worker_id=None):
    """Transcreve um vídeo e gera os arquivos de saída"""
    video_name = video_path.stem
    video_dir = video_path.parent
    worker_info = f"[Worker {worker_id}] " if worker_id is not None else ""
    print(f"\n{'='*80}")
    print(f"{worker_info}📹 Processando: {video_path.name}")
    print(f"{'='*80}")

    # Definir caminhos de saída (na mesma pasta do vídeo)
    audio_path = video_dir / f"{video_name}_audio.wav"
    srt_path = video_dir / f"{video_name}.srt"

    # Extrair áudio
    inicio_extracao = time.time()
    if not extrair_audio(video_path, audio_path):
        print(f"{worker_info}❌ Falha ao extrair áudio. Pulando este vídeo.")
        return None
    tempo_extracao = time.time() - inicio_extracao
    print(f"{worker_info}⏱️  Tempo de extração: {tempo_extracao:.2f}s")

    # Transcrever
    print(f"\n{worker_info}🎯 Iniciando transcrição com modelo large-v3 (GPU)...")
    inicio_transcricao = time.time()

    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,  # Ótimo equilíbrio entre qualidade e velocidade
        language="pt",  # Português
        vad_filter=True,  # Filtro de detecção de atividade de voz
        vad_parameters=dict(
            min_silence_duration_ms=500,  # Mínimo de silêncio para separar segmentos
            threshold=0.5,  # Sensibilidade de detecção de voz
        ),
        # Configurações adicionais para melhor qualidade
        condition_on_previous_text=True,  # Usa contexto anterior
        compression_ratio_threshold=2.4,  # Detecta alucinações
        log_prob_threshold=-1.0,  # Filtra segmentos de baixa confiança
        no_speech_threshold=0.6,  # Detecta segmentos sem fala
        word_timestamps=False,  # Desabilitado para mais velocidade (pode ativar se precisar)
    )

    print(f"\n{worker_info}📊 Informações da transcrição:")
    print(f"{worker_info}   Idioma detectado: {info.language} (confiança: {info.language_probability:.2%})")
    print(f"{worker_info}   Duração do áudio: {info.duration:.2f}s ({info.duration/60:.2f} minutos)")

    # Processar segmentos
    segments_list = []

    print(f"\n{worker_info}📝 Transcrição:\n")
    for segment in segments:
        texto = segment.text.strip()
        timestamp = f"[{segment.start:.2f}s → {segment.end:.2f}s]"
        print(f"{worker_info}{timestamp} {texto}")

        segments_list.append({
            'start': segment.start,
            'end': segment.end,
            'text': texto
        })

    tempo_transcricao = time.time() - inicio_transcricao

    # Gerar arquivo SRT
    gerar_srt(segments_list, srt_path)
    print(f"\n{worker_info}✅ Legendas SRT salvas em: {srt_path.name}")
    print(f"{worker_info}✅ Áudio preservado em: {audio_path.name}")

    # Estatísticas
    tempo_total = tempo_extracao + tempo_transcricao
    velocidade = info.duration / tempo_transcricao

    print(f"\n{worker_info}📈 Estatísticas:")
    print(f"{worker_info}   Tempo de transcrição: {tempo_transcricao:.2f}s")
    print(f"{worker_info}   Tempo total: {tempo_total:.2f}s")
    print(f"{worker_info}   Velocidade: {velocidade:.2f}x tempo real")
    print(f"{worker_info}   Taxa de processamento: {info.duration/60/tempo_total*60:.2f} min/min")
    print(f"{worker_info}{'='*80}")

    return {
        'video': video_path.name,
        'duracao': info.duration,
        'tempo_total': tempo_total,
        'velocidade': velocidade,
        'srt_path': srt_path,
        'audio_path': audio_path
    }

def verificar_ffmpeg():
    """Verifica se o ffmpeg está instalado"""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ ERRO: ffmpeg não está instalado!")
        print("Instale com: sudo apt-get install ffmpeg")
        return False

def main():
    # Verificar dependências
    if not verificar_ffmpeg():
        sys.exit(1)

    # Pasta com os vídeos
    videos_dir = Path("/workspace/whisper2/videos")

    # Verificar se a pasta de vídeos existe
    if not videos_dir.exists():
        print(f"❌ Erro: Pasta {videos_dir} não encontrada!")
        sys.exit(1)

    # Listar vídeos
    videos = sorted(videos_dir.glob("*.mp4"))

    if not videos:
        print(f"❌ Nenhum vídeo encontrado em {videos_dir}")
        sys.exit(1)

    print(f"🎬 Encontrados {len(videos)} vídeos para transcrever")
    print(f"📁 Arquivos SRT e áudio serão salvos na mesma pasta dos vídeos")

    # Configuração de paralelismo
    # Com 24GB VRAM e modelo large-v3 (~5-6GB por instância), podemos rodar 3-4 processos paralelos
    # Mantendo margem de segurança, usamos 3 processos paralelos
    num_processos = 3
    cpu_threads_totais = cpu_count()

    print(f"\n🚀 Configuração de Processamento Paralelo:")
    print(f"   Dispositivo: GPU (NVIDIA RTX A5000)")
    print(f"   Tipo de computação: float16 (máxima qualidade)")
    print(f"   VRAM disponível: 24GB")
    print(f"   Processos paralelos: {num_processos} vídeos simultâneos")
    print(f"   CPU threads disponíveis: {cpu_threads_totais}")
    print(f"   Modelo: large-v3 (máxima qualidade)")
    print(f"\n⚡ Cada worker carregará sua própria instância do modelo")
    print(f"⚡ Processamento verdadeiramente paralelo ativado!")

    # Transcrever vídeos em paralelo
    inicio_total = time.time()
    resultados = []

    print(f"\n{'='*80}")
    print(f"🎬 INICIANDO PROCESSAMENTO PARALELO")
    print(f"{'='*80}\n")

    # Adicionar IDs aos vídeos para tracking
    videos_com_id = [(i+1, video) for i, video in enumerate(videos)]

    # Criar pool de workers
    with Pool(processes=num_processos) as pool:
        # Mapear função worker para cada vídeo
        resultados_raw = pool.starmap(
            transcrever_video_worker,
            [(video, worker_id) for worker_id, video in videos_com_id]
        )

    # Filtrar resultados válidos
    resultados = [r for r in resultados_raw if r is not None]

    tempo_total_processamento = time.time() - inicio_total

    # Resumo final
    print(f"\n\n{'='*80}")
    print(f"🎉 PROCESSAMENTO PARALELO CONCLUÍDO!")
    print(f"{'='*80}")
    print(f"\n📊 Resumo Geral:")
    print(f"   Total de vídeos processados: {len(resultados)}/{len(videos)}")
    print(f"   Processos paralelos utilizados: {num_processos}")
    print(f"   Tempo total: {tempo_total_processamento:.2f}s ({tempo_total_processamento/60:.2f} minutos)")

    if resultados:
        duracao_total = sum(r['duracao'] for r in resultados)
        velocidade_media = sum(r['velocidade'] for r in resultados) / len(resultados)
        throughput = duracao_total / tempo_total_processamento  # Quanto conteúdo processamos por segundo real

        print(f"   Duração total dos vídeos: {duracao_total:.2f}s ({duracao_total/60:.2f} minutos)")
        print(f"   Velocidade média por vídeo: {velocidade_media:.2f}x tempo real")
        print(f"   🚀 Throughput paralelo: {throughput:.2f}x tempo real")
        print(f"   🚀 Taxa de processamento: {duracao_total/60/tempo_total_processamento:.2f} minutos de vídeo por minuto real")

        print(f"\n📁 Arquivos gerados:")
        for r in resultados:
            print(f"\n   Vídeo: {r['video']}")
            print(f"   - Legendas: {r['srt_path'].name}")
            print(f"   - Áudio: {r['audio_path'].name}")

    print(f"\n{'='*80}")
    print(f"✨ Qualidade máxima mantida (modelo large-v3 + float16)")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
