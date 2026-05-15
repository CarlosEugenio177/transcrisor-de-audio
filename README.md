# Transcritor de Audio

CLI em Python para transcrever arquivos de audio e video usando `faster-whisper`, com suporte a GPU NVIDIA via CUDA. O script gera uma transcricao em texto (`.txt`) e uma legenda com timestamps (`.srt`).

## Recursos

- Transcricao de audio e video em portugues por padrao.
- Suporte a `.mp3`, `.wav`, `.m4a`, `.mp4`, `.ogg`, `.flac` e `.webm`.
- Deteccao automatica de GPU CUDA, com fallback para CPU.
- Conversao automatica para WAV mono 16 kHz usando FFmpeg.
- Filtro VAD habilitado por padrao para ignorar trechos sem fala.
- Barra de progresso durante a transcricao.
- Nomes de saida seguros, sem sobrescrever arquivos existentes.

## Requisitos

- Python 3.11 ou superior.
- `pip` para instalar as dependencias.
- FFmpeg instalado e disponivel no `PATH`.
- GPU NVIDIA com CUDA opcional, mas recomendada para melhor desempenho.

## Instalacao

Instale o FFmpeg no Windows:

```powershell
winget install Gyan.FFmpeg
```

Entre na pasta do projeto, crie o ambiente virtual e instale as dependencias:

```powershell
cd "<pasta-do-projeto>"
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install -e .
```

## Como Usar

Transcricao basica em portugues:

```powershell
python transcribe.py "C:\Users\carlo\Downloads\entrevistaandre.mp4" --lang pt
```

Forcar uso da CPU:

```powershell
python transcribe.py "audio.mp3" --device cpu
```

Usar outro modelo do Whisper:

```powershell
python transcribe.py "audio.mp3" --model large-v3
```

Salvar em outra pasta:

```powershell
python transcribe.py "audio.mp3" --output-dir transcricoes
```

Desabilitar o filtro VAD:

```powershell
python transcribe.py "audio.mp3" --no-vad
```

## Opcoes

| Opcao | Descricao | Padrao |
| --- | --- | --- |
| `audio_path` | Caminho do arquivo de audio ou video. | Obrigatorio |
| `--model` | Modelo usado pelo `faster-whisper`. | `large-v3-turbo` |
| `--lang` | Codigo do idioma da transcricao. | `pt` |
| `--device` | Forca o dispositivo: `cuda` ou `cpu`. | Auto |
| `--output-dir` | Pasta onde os arquivos serao salvos. | `outputs` |
| `--no-vad` | Desativa o filtro de deteccao de fala. | VAD ligado |
| `-h`, `--help` | Mostra a ajuda do comando. | - |

## Arquivos Gerados

Por padrao, os arquivos ficam na pasta `outputs/`:

- `nome-do-arquivo.txt`: transcricao em texto puro.
- `nome-do-arquivo.srt`: legenda com timestamps.

Se um arquivo com o mesmo nome ja existir, o script cria uma nova versao com sufixo numerico, como `entrevistaandre_1.txt`.

## Modelos

O modelo padrao e `large-v3-turbo`, que oferece boa qualidade com desempenho melhor que modelos maiores. Voce pode usar qualquer modelo compativel com `faster-whisper`, por exemplo:

```powershell
python transcribe.py "audio.mp3" --model medium
python transcribe.py "audio.mp3" --model large-v3
```

## Solucao de Problemas

### FFmpeg nao encontrado

Confirme se o FFmpeg esta instalado:

```powershell
ffmpeg -version
```

Se o comando nao funcionar, instale com:

```powershell
winget install Gyan.FFmpeg
```

### CUDA nao detectada

O script usa CPU automaticamente quando CUDA nao esta disponivel. Para verificar se o PyTorch reconhece sua GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

### Transcricao lenta

Use CUDA quando possivel. Se estiver usando CPU, a transcricao pode ser bem mais lenta, principalmente com arquivos longos ou modelos grandes.

### Erro de memoria na GPU

Tente usar um modelo menor:

```powershell
python transcribe.py "audio.mp3" --model medium
```

Ou force CPU:

```powershell
python transcribe.py "audio.mp3" --device cpu
```

## Licenca

Este projeto esta licenciado sob a licenca MIT. Veja o arquivo `LICENSE`.
