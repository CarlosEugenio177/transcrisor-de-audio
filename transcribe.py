# Try to pre-load CUDA 12 libraries from nvidia-* pip packages (often needed by faster-whisper/ctranslate2)
try:
    import os
    import ctypes
    # Load nvidia-cublas-cu12
    try:
        import nvidia.cublas.lib
        cublas_path = nvidia.cublas.lib.__file__
        if cublas_path:
            cublas_dir = os.path.dirname(cublas_path)
            # Add to LD_LIBRARY_PATH just in case
            if "LD_LIBRARY_PATH" in os.environ:
                os.environ["LD_LIBRARY_PATH"] = f"{cublas_dir}:{os.environ['LD_LIBRARY_PATH']}"
            else:
                os.environ["LD_LIBRARY_PATH"] = cublas_dir
            # Preload the shared library globally
            ctypes.CDLL(os.path.join(cublas_dir, "libcublas.so.12"), mode=ctypes.RTLD_GLOBAL)
            ctypes.CDLL(os.path.join(cublas_dir, "libcublasLt.so.12"), mode=ctypes.RTLD_GLOBAL)
    except ImportError:
        pass

    # Load nvidia-cudnn-cu12
    try:
        import nvidia.cudnn.lib
        cudnn_path = nvidia.cudnn.lib.__file__
        if cudnn_path:
            cudnn_dir = os.path.dirname(cudnn_path)
            if "LD_LIBRARY_PATH" in os.environ:
                os.environ["LD_LIBRARY_PATH"] = f"{cudnn_dir}:{os.environ['LD_LIBRARY_PATH']}"
            else:
                os.environ["LD_LIBRARY_PATH"] = cudnn_dir
            # Preload the shared library globally
            for libname in ["libcudnn.so.9", "libcudnn.so.8"]:
                try:
                    ctypes.CDLL(os.path.join(cudnn_dir, libname), mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    pass
    except ImportError:
        pass
except Exception:
    pass

import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ffmpeg
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from tqdm import tqdm


SUPPORTED_FORMATS = {".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac", ".webm"}
DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_LANGUAGE = "pt"
DEFAULT_OUTPUT_DIR = "outputs"


console = Console()
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, show_path=False, markup=True)],
)
logger = logging.getLogger("transcribe")


@dataclass(frozen=True)
class TranscriptionConfig:
    audio_path: Path
    model: str
    language: str
    device: str | None
    output_dir: Path
    use_vad: bool


@dataclass(frozen=True)
class OutputPaths:
    txt: Path
    srt: Path


@dataclass(frozen=True)
class TranscriptionResult:
    segments: list[Any]
    info: Any | None
    elapsed_seconds: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcreve audio/video usando faster-whisper com CUDA opcional.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos:\n"
            "  uv run transcribe.py podcast.mp3\n"
            "  uv run transcribe.py aula.mp4 --lang pt\n"
            "  uv run transcribe.py audio.wav --model large-v3 --device cpu\n"
        ),
    )
    parser.add_argument(
        "audio_path",
        type=str,
        help="Caminho do arquivo de audio/video.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Modelo Whisper (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=DEFAULT_LANGUAGE,
        help=f"Codigo do idioma (default: {DEFAULT_LANGUAGE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=None,
        help="Forcar dispositivo. Auto-detecta se omitido.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretorio de saida para .txt e .srt (default: {DEFAULT_OUTPUT_DIR}/).",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Desabilitar filtro VAD (voice activity detection).",
    )
    return parser


def parse_args() -> TranscriptionConfig:
    args = build_parser().parse_args()
    return TranscriptionConfig(
        audio_path=Path(args.audio_path),
        model=args.model,
        language=args.lang,
        device=args.device,
        output_dir=Path(args.output_dir),
        use_vad=not args.no_vad,
    )


def format_timestamp(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000
    minutes = milliseconds // 60_000
    milliseconds %= 60_000
    seconds_value = milliseconds // 1_000
    milliseconds %= 1_000
    return f"{hours:02d}:{minutes:02d}:{seconds_value:02d},{milliseconds:03d}"


def format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_value = int(seconds % 60)

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds_value}s")

    return " ".join(parts)


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is not None:
        return

    logger.error(
        "[bold red]FFmpeg nao encontrado![/]\n"
        "  Instale o FFmpeg:\n"
        "  Windows: winget install Gyan.FFmpeg\n"
        "  Linux:   sudo apt install ffmpeg\n"
        "  Ou baixe de: https://ffmpeg.org/download.html"
    )
    sys.exit(1)


def validate_input(audio_path: Path) -> None:
    if not audio_path.is_file():
        logger.error(f"Arquivo nao encontrado: [bold]{audio_path}[/]")
        sys.exit(1)

    extension = audio_path.suffix.lower()
    if extension in SUPPORTED_FORMATS:
        return

    logger.error(
        f"Formato [bold]{extension}[/] nao suportado.\n"
        f"  Formatos aceitos: {', '.join(sorted(SUPPORTED_FORMATS))}"
    )
    sys.exit(1)


def detect_device(forced_device: str | None) -> str:
    import torch

    if forced_device is not None:
        if forced_device == "cuda" and not torch.cuda.is_available():
            logger.warning("[yellow]CUDA solicitado mas nao disponivel. Usando CPU.[/]")
            return "cpu"

        logger.info(f"Device forcado: [bold]{forced_device}[/]")
        return forced_device

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning("[yellow]CUDA nao disponivel - executando na CPU (mais lento).[/]")
        return device

    gpu_name = torch.cuda.get_device_name(0)
    properties = torch.cuda.get_device_properties(0)
    total_memory = getattr(properties, "total_memory", None)
    if total_memory is None:
        total_memory = properties.total_mem

    vram = total_memory / (1024**3)
    logger.info(f"GPU detectada: [bold green]{gpu_name}[/] ({vram:.1f} GB VRAM)")
    return device


def convert_to_wav(input_path: Path, output_dir: Path) -> Path:
    logger.info(f"Convertendo [bold]{input_path.name}[/] para WAV mono 16kHz...")

    output_file = tempfile.NamedTemporaryFile(dir=str(output_dir), delete=False, suffix=".wav")
    output_path = Path(output_file.name)
    output_file.close()

    try:
        (
            ffmpeg.input(str(input_path))
            .output(str(output_path), format="wav", ac=1, ar=16000)
            .overwrite_output()
            .run(quiet=True)
        )
    except ffmpeg.Error as error:
        remove_file_if_exists(output_path)
        stderr_message = error.stderr.decode() if error.stderr else "Erro desconhecido"
        logger.error(f"Falha na conversao FFmpeg:\n{stderr_message}")
        raise RuntimeError("Falha ao converter audio para WAV") from error

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Conversao concluida ({size_mb:.1f} MB)")
    return output_path


def get_compute_type(device: str) -> str:
    if device == "cuda":
        return "int8_float16"
    return "float32"


def load_model(model_name: str, device: str) -> Any:
    from faster_whisper import WhisperModel

    compute_type = get_compute_type(device)
    logger.info(
        f"Carregando modelo [bold]{model_name}[/] "
        f"em [bold]{device}[/] (compute_type={compute_type})..."
    )
    logger.info("[dim]Primeiro uso? O download do modelo pode levar alguns minutos.[/]")

    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type)
    except Exception as error:
        if device != "cuda":
            raise

        logger.warning(
            f"[yellow]Falha ao carregar modelo em CUDA: {error}[/]\n"
            "  Tentando fallback para CPU..."
        )
        return WhisperModel(model_name, device="cpu", compute_type="float32")


def get_unique_path(path: Path) -> Path:
    if not path.exists():
        return path

    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def build_output_paths(audio_path: Path, output_dir: Path) -> OutputPaths:
    output_dir.mkdir(parents=True, exist_ok=True)
    return OutputPaths(
        txt=get_unique_path(output_dir / f"{audio_path.stem}.txt"),
        srt=get_unique_path(output_dir / f"{audio_path.stem}.srt"),
    )


def transcribe_wav(model: Any, wav_path: Path, config: TranscriptionConfig) -> tuple[Any, Any]:
    logger.info("Iniciando transcricao...")
    return model.transcribe(
        str(wav_path),
        language=config.language,
        vad_filter=config.use_vad,
        beam_size=5,
        condition_on_previous_text=False,
    )


def collect_segments(segments_generator: Any, duration: float) -> list[Any]:
    segments = []
    accumulated = 0.0
    last_end = 0.0

    with tqdm(
        total=round(duration),
        unit="s",
        desc="Transcrevendo",
        leave=True,
        bar_format="{l_bar}{bar:40}{r_bar}",
    ) as progress_bar:
        for segment in segments_generator:
            segments.append(segment)
            delta = segment.end - last_end
            last_end = segment.end
            accumulated += delta

            update_value = int(accumulated)
            if update_value > 0:
                progress_bar.update(update_value)
                accumulated -= update_value

    return segments


def write_txt(segments: list[Any], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        for segment in segments:
            text = segment.text.strip()
            if text:
                file.write(f"{text}\n")

    logger.info(f"Salvo: [bold]{output_path}[/]")


def write_srt(segments: list[Any], output_path: Path) -> None:
    index = 0
    with output_path.open("w", encoding="utf-8") as file:
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue

            index += 1
            start = format_timestamp(segment.start)
            end = format_timestamp(segment.end)
            file.write(f"{index}\n{start} --> {end}\n{text}\n\n")

    logger.info(f"Salvo: [bold]{output_path}[/]")


def save_outputs(segments: list[Any], output_paths: OutputPaths) -> None:
    logger.info("Salvando arquivos de saida...")
    write_txt(segments, output_paths.txt)
    write_srt(segments, output_paths.srt)


def remove_file_if_exists(path: Path | None) -> None:
    if path and path.exists():
        path.unlink()


def log_transcription_info(info: Any) -> None:
    logger.info(
        f"Idioma: [bold]{info.language}[/] "
        f"(probabilidade {info.language_probability:.1%}), "
        f"duracao: {format_duration(info.duration)}"
    )


def print_summary(result: TranscriptionResult) -> None:
    if not result.info or result.elapsed_seconds <= 0:
        return

    console.print(
        Panel(
            f"[bold green]Transcricao concluida![/]\n"
            f"  Segmentos: {len(result.segments)}\n"
            f"  Duracao do audio: {format_duration(result.info.duration)}\n"
            f"  Tempo total: {format_duration(result.elapsed_seconds)}\n"
            f"  Velocidade: {result.info.duration / result.elapsed_seconds:.1f}x tempo real",
            title="Resultado",
            border_style="green",
        )
    )


def run_transcription(config: TranscriptionConfig) -> TranscriptionResult:
    start_time = time.time()
    wav_path = None
    segments: list[Any] = []
    info = None

    validate_input(config.audio_path)
    check_ffmpeg()

    try:
        device = detect_device(config.device)
        output_paths = build_output_paths(config.audio_path, config.output_dir)
        wav_path = convert_to_wav(config.audio_path, config.output_dir)
        model = load_model(config.model, device)
        segments_generator, info = transcribe_wav(model, wav_path, config)

        log_transcription_info(info)
        segments = collect_segments(segments_generator, info.duration)

        if segments:
            save_outputs(segments, output_paths)
        else:
            logger.warning("[yellow]Nenhum segmento de fala detectado no audio.[/]")
    finally:
        remove_file_if_exists(wav_path)

    return TranscriptionResult(
        segments=segments,
        info=info,
        elapsed_seconds=time.time() - start_time,
    )


def main() -> None:
    try:
        result = run_transcription(parse_args())
    except KeyboardInterrupt:
        logger.warning("\n[yellow]Transcricao cancelada pelo usuario.[/]")
        sys.exit(130)
    except Exception as error:
        logger.error(f"[bold red]Erro:[/] {error}")
        sys.exit(1)

    print_summary(result)


if __name__ == "__main__":
    main()
