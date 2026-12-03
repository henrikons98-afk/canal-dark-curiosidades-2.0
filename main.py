import asyncio
import json
import os
import re
import subprocess
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WORK_DIR = BASE_DIR / "work_temp"
MODELOS_PATH = DATA_DIR / "models.json"
if not MODELOS_PATH.exists() and (DATA_DIR / "modelos.json").exists():
    MODELOS_PATH = DATA_DIR / "modelos.json"
HISTORICO_PATH = DATA_DIR / "historico.json"

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not os.path.exists(FONT_PATH):
    FONT_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"

NOME_CANAL = "Curiosidades Curiosas"
NOME_NARRADOR = "Dante"
VOZ_NARRADOR = "pt-BR-AntonioNeural"


def carregar_json(caminho: Path, padrao: dict) -> dict:
    if not caminho.exists():
        return padrao
    try:
        with open(caminho, "r", encoding="utf-8") as f:
            dados = json.load(f)
            return dados if isinstance(dados, dict) else padrao
    except Exception:
        return padrao


def salvar_json(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def escolher_modelo(modelos_data: dict) -> tuple[int, dict]:
    modelos = modelos_data.get("modelos", [])
    if not modelos:
        return 0, {
            "dia": 1,
            "subtema": "Curiosidades cientificas e historicas",
            "bloco": "Geral",
            "estrutura": "Gancho rapido -> Fato central -> Fechamento",
            "gancho_vencedor": "",
            "peso": 1.0,
        }

    ultimo_idx = int(modelos_data.get("config", {}).get("ultimo_dia_executado", 0))
    candidatos = sorted(
        modelos,
        key=lambda m: (
            -float(m.get("peso", 1.0)),
            ((int(m.get("dia", 1)) - ultimo_idx - 1) % len(modelos)),
        ),
    )
    escolhido = candidatos[0]
    idx_real = next(
        (i for i, m in enumerate(modelos) if m.get("dia") == escolhido.get("dia")), 0
    )
    return idx_real, escolhido


def _candidatos_gemini(client: genai.Client) -> list[str]:
    base = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    try:
        descobertos = []
        for m in client.models.list():
            nome = getattr(m, "name", "") or ""
            nome_limpo = nome.replace("models/", "").strip()
            if "gemini" in nome_limpo and "flash" in nome_limpo and nome_limpo not in base:
                descobertos.append(nome_limpo)
        return base + descobertos[:3]
    except Exception:
        return base


def avaliar_e_gerar_roteiro(modelo_dia: dict, historico_data: dict) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY nao configurada nos Secrets do GitHub.")

    client = genai.Client(api_key=api_key)
    temas_usados = historico_data.get("temas_usados", [])[-60:]
    ultimas_pubs = historico_data.get("publicacoes", [])[-15:]

    prompt = f"""
Voce e o agente avaliador e roteirista oficial do canal "{NOME_CANAL}" em portugues do Brasil para YouTube Shorts, Reels e TikTok (ate 55 segundos de fala).
O narrador padrao e fixo do canal chama-se "{NOME_NARRADOR}".

Modelo do dia:
- Dia/Subtema: {modelo_dia.get("subtema")} (Bloco: {modelo_dia.get("bloco")})
- Estrutura base: {modelo_dia.get("estrutura")}
- Gancho vencedor anterior (se houver): "{modelo_dia.get("gancho_vencedor", "")}"

Historico de publicacoes recentes (avaliar padroes e evitar repeticao):
{json.dumps(ultimas_pubs, ensure_ascii=False)}

Temas ja usados (PROIBIDO repetir qualquer um destes ou variacao obvia):
{json.dumps(temas_usados, ensure_ascii=False)}

Regras obrigatorias:
1. Avalie o historico: se houver gancho vencedor, adapte a energia dele sem copiar o assunto. Sugira ajuste de peso no campo "ajuste_peso_modelo" (-0.2 a +0.3).
2. Crie um tema inedito de curiosidade real e verificavel dentro do subtema do dia.
3. Escreva "roteiro_narracao" com cerca de 115 a 140 palavras em portugues natural, ritmo envolvente e rapido:
   - Comece com um gancho forte nos 3 primeiros segundos apresentando o misterio/fato.
   - Em algum momento natural (logo apos o gancho ou no desfecho), o narrador {NOME_NARRADOR} pode assumir a identidade do canal "{NOME_CANAL}" de forma breve e natural (ex.: "Aqui e o {NOME_NARRADOR}, do {NOME_CANAL}...").
   - No final do roteiro, inclua obrigatoriamente um pedido direto e natural para o espectador nao esquecer de deixar o like e compartilhar o conteudo se estiver gostando.
   - Nao use emojis nem marcacoes tecnicas dentro de "roteiro_narracao".
4. Divida a narrativa em 4 cenas visuais sequenciais no campo "cenas" (lista com exatamente 4 objetos). Cada item deve ter:
   - "trecho_fala": a parte exata da narracao correspondente a essa cena (na ordem cronologica do texto).
   - "prompt_cena": descricao visual detalhada em ingles, estilo cinematografico realista, vertical 9:16, retratando exatamente o que esta sendo falado naquele trecho.
5. Gere tambem "titulo_curto" (ate 65 caracteres, chamativo), "descricao" (2 paragrafos curtos mencionando {NOME_CANAL} + 5 hashtags relevantes incluindo #shorts), "prompt_imagem" (descricao visual principal para thumbnail) e "texto_thumb" (ate 3 palavras em CAIXA ALTA em portugues).

Responda APENAS com um JSON valido, sem markdown e sem texto extra, neste formato:
{{
  "tema": "string",
  "gancho_usado": "string",
  "roteiro_narracao": "string",
  "cenas": [
    {{
      "trecho_fala": "string",
      "prompt_cena": "string"
    }}
  ],
  "titulo_curto": "string",
  "descricao": "string",
  "prompt_imagem": "string",
  "texto_thumb": "string",
  "ajuste_peso_modelo": 0.1
}}
"""

    modelos_tentativa = _candidatos_gemini(client)
    ultimo_erro = None

    for nome_modelo in modelos_tentativa:
        try:
            resp = client.models.generate_content(
                model=nome_modelo,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.8,
                ),
            )
            texto = (resp.text or "").strip()
            texto = re.sub(r"^```json\s*|\s*```$", "", texto, flags=re.IGNORECASE).strip()
            dados = json.loads(texto)
            if not isinstance(dados, dict) or not dados.get("roteiro_narracao"):
                raise ValueError("JSON retornado sem roteiro_narracao valido.")

            dados.setdefault("tema", "Curiosidade verificada")
            dados.setdefault("gancho_usado", "Voce sabia que este detalhe passa despercebido?")
            dados.setdefault("titulo_curto", str(dados["tema"])[:65])
            dados.setdefault(
                "descricao",
                f"{dados['tema']} - Apresentado por {NOME_NARRADOR} no {NOME_CANAL}.\n\n#curiosidades #shorts #fatos #ciencia #historia",
            )
            dados.setdefault("prompt_imagem", "dark cinematic mystery scene, dramatic lighting")
            dados.setdefault("texto_thumb", "FATO REAL")
            dados.setdefault("ajuste_peso_modelo", 0.0)

            cenas = dados.get("cenas")
            if not isinstance(cenas, list) or len(cenas) < 2:
                dados["cenas"] = [
                    {
                        "trecho_fala": dados["roteiro_narracao"],
                        "prompt_cena": dados["prompt_imagem"],
                    }
                ]
            return dados
        except Exception as e:
            ultimo_erro = e

    raise RuntimeError(f"Falha ao gerar roteiro no Gemini: {ultimo_erro}")


async def gerar_voz_e_legendas(texto_narracao: str, audio_path: Path, srt_path: Path) -> None:
    print(f"Gerando narracao com voz de {NOME_NARRADOR} ({VOZ_NARRADOR})...", flush=True)
    comunicar = edge_tts.Communicate(text=texto_narracao, voice=VOZ_NARRADOR, rate="+7%")
    submaker = edge_tts.SubMaker()

    with open(audio_path, "wb") as arquivo_audio:
        async for chunk in comunicar.stream():
            if chunk["type"] == "audio":
                arquivo_audio.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                submaker.feed(chunk)

    with open(srt_path, "w", encoding="utf-8") as arquivo_srt:
        arquivo_srt.write(submaker.get_srt())

    if not audio_path.exists() or audio_path.stat().st_size < 1000:
        raise RuntimeError("Falha ao gerar arquivo de audio da narracao (narracao.mp3 vazio).")

    print(f"Audio gerado com sucesso: {audio_path.stat().st_size} bytes", flush=True)


def obter_duracao_audio(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    duracao = max(5.0, float(out))
    print(f"Duracao total da narracao: {duracao:.2f} segundos", flush=True)
    return duracao


def _baixar_imagem_pollinations(prompt_cena: str, destino_img: Path, seed: int) -> bool:
    prompt_limpo = urllib.parse.quote(
        f"{prompt_cena}, vertical 9:16, cinematic dramatic lighting, ultra detailed, photorealistic, no text"
    )
    url_img = (
        f"https://image.pollinations.ai/prompt/{prompt_limpo}"
        f"?width=1080&height=1920&nologo=true&seed={seed}"
    )
    headers_navegador = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }

    for tentativa in range(2):
        try:
            resp = requests.get(url_img, headers=headers_navegador, timeout=60)
            if resp.status_code == 200 and len(resp.content) > 15000:
                with open(destino_img, "wb") as f:
                    f.write(resp.content)
                return True
            print(
                f"Aviso Pollinations (tentativa {tentativa + 1}): status={resp.status_code}, bytes={len(resp.content)}",
                flush=True,
            )
        except Exception as e:
            print(f"Erro Pollinations (tentativa {tentativa + 1}): {e}", flush=True)

    return False


def _criar_imagem_contingencia(destino_img: Path, indice: int) -> None:
    cores = ["0x101828", "0x1a1423", "0x0f2027", "0x1f1c2c"]
    cor = cores[indice % len(cores)]
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={cor}:s=1080x1920:d=2",
            "-frames:v",
            "1",
            str(destino_img),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def gerar_video_cenas_sincronizadas(
    cenas: list[dict],
    prompt_fallback: str,
    duracao_total: float,
    midia_path: Path,
    thumb_base_path: Path,
) -> None:
    if not cenas:
        cenas = [{"trecho_fala": "Cena principal", "prompt_cena": prompt_fallback}]

    pesos = [max(1, len(str(c.get("trecho_fala", "")).strip())) for c in cenas]
    soma_pesos = sum(pesos)
    duracoes = [max(2.5, (p / soma_pesos) * duracao_total) for p in pesos]

    # Ajusta a ultima cena para fechar exatamente a duracao total do audio
    diferenca = duracao_total - sum(duracoes[:-1])
    duracoes[-1] = max(2.5, diferenca)

    clipes_gerados: list[Path] = []
    seed_base = int(datetime.now().timestamp())

    for i, cena in enumerate(cenas):
        prompt_cena = str(cena.get("prompt_cena") or prompt_fallback).strip()
        dur_cena = duracoes[i]
        img_cena = WORK_DIR / f"cena_{i}.jpg"
        clipe_cena = WORK_DIR / f"clipe_{i}.mp4"

        print(f"Gerando visual da cena {i + 1}/{len(cenas)} ({dur_cena:.1f}s)...", flush=True)
        ok = _baixar_imagem_pollinations(prompt_cena, img_cena, seed=seed_base + (i * 37))

        if not ok:
            # Se ja baixou alguma cena anterior, reaproveita antes de cair na cor solida
            if i > 0 and (WORK_DIR / f"cena_{i - 1}.jpg").exists():
                img_cena.write_bytes((WORK_DIR / f"cena_{i - 1}.jpg").read_bytes())
            else:
                _criar_imagem_contingencia(img_cena, i)
