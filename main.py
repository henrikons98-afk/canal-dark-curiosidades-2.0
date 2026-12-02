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
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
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
Voce e o agente avaliador e roteirista de um canal dark de curiosidades em portugues do Brasil para Shorts, Reels e TikTok (ate 55 segundos de fala).

Modelo do dia:
- Dia/Subtema: {modelo_dia.get("subtema")} (Bloco: {modelo_dia.get("bloco")})
- Estrutura base: {modelo_dia.get("estrutura")}
- Gancho vencedor anterior (se houver): "{modelo_dia.get("gancho_vencedor", "")}"

Historico de publicacoes recentes (avaliar padroes e evitar repeticao):
{json.dumps(ultimas_pubs, ensure_ascii=False)}

Temas ja usados (PROIBIDO repetir qualquer um destes ou variacao obvia):
{json.dumps(temas_usados, ensure_ascii=False)}

Regras:
1. Avalie o historico: se houver gancho vencedor, adapte a energia dele sem copiar o assunto. Se houver modelos com desempenho fraco, sugira ajuste de peso no campo "ajuste_peso_modelo" (-0.2 a +0.3).
2. Crie um tema inedito de curiosidade real e verificavel dentro do subtema do dia.
3. Escreva "roteiro_narracao" com cerca de 110 a 135 palavras em portugues natural, ritmo rapido, com gancho forte nos 3 primeiros segundos e fechamento marcante. Nao use emojis dentro da narracao.
4. Gere "titulo_curto" (ate 65 caracteres, chamativo, sem clickbait enganoso), "descricao" (2 paragrafos curtos + 5 hashtags relevantes), "termo_pexels" (2 a 4 palavras em ingles para buscar video vertical no Pexels), "prompt_imagem" (descricao visual detalhada em ingles para gerar imagem vertical 9:16 de apoio/thumbnail) e "texto_thumb" (ate 3 palavras em CAIXA ALTA em portugues para a thumbnail).

Responda APENAS com um JSON valido, sem markdown e sem texto extra, neste formato:
{{
  "tema": "string",
  "gancho_usado": "string",
  "roteiro_narracao": "string",
  "titulo_curto": "string",
  "descricao": "string",
  "termo_pexels": "string",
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
            dados.setdefault("descricao", f"{dados['tema']}\n\n#curiosidades #shorts #fatos #ciencia #historia")
            dados.setdefault("termo_pexels", "mysterious nature night")
            dados.setdefault("prompt_imagem", "dark cinematic macro scene, dramatic lighting")
            dados.setdefault("texto_thumb", "FATO REAL")
            dados.setdefault("ajuste_peso_modelo", 0.0)
            return dados
        except Exception as e:
            ultimo_erro = e

    raise RuntimeError(f"Falha ao gerar roteiro no Gemini: {ultimo_erro}")


async def gerar_voz_e_legendas(texto_narracao: str, audio_path: Path, srt_path: Path) -> None:
    voz = "pt-BR-AntonioNeural"
    comunicar = edge_tts.Communicate(text=texto_narracao, voice=voz, rate="+8%")
    submaker = edge_tts.SubMaker()

    with open(audio_path, "wb") as arquivo_audio:
        async for chunk in comunicar.stream():
            if chunk["type"] == "audio":
                arquivo_audio.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                submaker.feed(chunk)

    with open(srt_path, "w", encoding="utf-8") as arquivo_srt:
        arquivo_srt.write(submaker.get_srt())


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
    return max(5.0, float(out))


def baixar_midia_visual(
    termo_pexels: str, prompt_imagem: str, midia_path: Path, thumb_base_path: Path
) -> str:
    pexels_key = os.environ.get("PEXELS_API_KEY", "").strip()
    video_baixado = False

    if pexels_key:
        try:
            headers = {"Authorization": pexels_key}
            url = (
                f"https://api.pexels.com/videos/search?query={urllib.parse.quote(termo_pexels)}"
                f"&orientation=portrait&per_page=5"
            )
            r = requests.get(url, headers=headers, timeout=20)
            if r.status_code == 200:
                videos = r.json().get("videos", [])
                for vid in videos:
                    arquivos = vid.get("video_files", [])
                    verticais = [
                        a for a in arquivos if (a.get("height") or 0) >= (a.get("width") or 0)
                    ]
                    escolhido = verticais[0] if verticais else (arquivos[0] if arquivos else None)
                    if escolhido and escolhido.get("link"):
                        dl = requests.get(escolhido["link"], timeout=40)
                        if dl.status_code == 200 and len(dl.content) > 50000:
                            with open(midia_path, "wb") as f:
                                f.write(dl.content)
                            video_baixado = True
                            break
        except Exception:
            video_baixado = False

    prompt_limpo = urllib.parse.quote(
        f"{prompt_imagem}, dramatic lighting, vertical 9:16, high detail"
    )
    url_img = f"https://image.pollinations.ai/prompt/{prompt_limpo}?width=1080&height=1920&nologo=true"
    try:
        img_resp = requests.get(url_img, timeout=45)
        if img_resp.status_code == 200 and len(img_resp.content) > 10000:
            with open(thumb_base_path, "wb") as f:
                f.write(img_resp.content)
    except Exception:
        pass

    if not thumb_base_path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x10141d:s=1080x1920:d=5",
                "-frames:v",
                "1",
                str(thumb_base_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    if video_baixado:
        return "video"

    duracao = 10
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(thumb_base_path),
            "-vf",
            f"scale=1200:2133,zoompan=z='min(zoom+0.0008,1.15)':d={duracao*30}:s=1080x1920:fps=30",
            "-t",
            str(duracao),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(midia_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return "imagem_animada"


def escapar_drawtext(texto: str) -> str:
    limpo = texto.replace("\\", "").replace(":", " -").replace("'", "").replace('"', "")
    return limpo[:60].strip()


def montar_video_e_thumb(
    tipo_midia: str,
    midia_path: Path,
    audio_path: Path,
    srt_path: Path,
    thumb_base_path: Path,
    texto_thumb: str,
    video_final_path: Path,
    thumb_final_path: Path,
) -> None:
    duracao = obter_duracao_audio(audio_path)

    texto_t = escapar_drawtext(str(texto_thumb or "CURIOSIDADE").upper())
    drawtext_filter = (
        "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
        "drawbox=x=0:y=1350:w=1080:h=360:color=black@0.72:t=fill"
    )
    if os.path.exists(FONT_PATH) and texto_t:
        drawtext_filter += (
            f",drawtext=fontfile='{FONT_PATH}':text='{texto_t}':fontcolor=yellow:"
            "fontsize=74:x=(w-text_w)/2:y=1490"
        )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(thumb_base_path),
            "-vf",
            drawtext_filter,
            "-frames:v",
            "1",
            str(thumb_final_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    filtro_video = (
        "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[v0];"
        f"[v0]loop=loop=-1:size=300:start=0,trim=duration={duracao},setpts=PTS-STARTPTS[vout]"
    )
    if tipo_midia == "video" and srt_path.exists() and srt_path.stat().st_size > 0:
        filtro_video = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[v0];"
            f"[v0]loop=loop=-1:size=300:start=0,trim=duration={duracao},setpts=PTS-STARTPTS[v1];"
            f"[v1]subtitles={srt_path}:force_style='FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H0000FFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=140'[vout]"
        )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(midia_path),
            "-i",
            str(audio_path),
            "-filter_complex",
            filtro_video,
            "-map",
            "[vout]",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(video_final_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def publicar_youtube(video_path: Path, titulo: str, descricao: str) -> str:
    client_id = os.environ.get("YT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("YT_CLIENT_SECRET", "").strip()
    refresh_token = os.environ.get("YT_REFRESH_TOKEN", "").strip()
    if not (client_id and client_secret and refresh_token):
        return "pulado (sem credenciais YouTube)"

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": titulo[:100],
            "description": descricao[:4900],
            "categoryId": "27",
        },
        "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    return f"ok (id={resp.get('id')})"


def publicar_facebook(video_path: Path, titulo: str, descricao: str) -> str:
    page_id = os.environ.get("FB_PAGE_ID", "").strip()
    access_token = os.environ.get("FB_ACCESS_TOKEN", "").strip()
    if not (page_id and access_token):
        return "pulado (sem credenciais Facebook)"

    url = f"https://graph-video.facebook.com/v21.0/{page_id}/videos"
    with open(video_path, "rb") as f:
        r = requests.post(
            url,
            data={
                "access_token": access_token,
                "title": titulo[:100],
                "description": descricao[:2000],
            },
            files={"source": ("video.mp4", f, "video/mp4")},
            timeout=120,
        )
    if r.status_code == 200:
        return f"ok (id={r.json().get('id')})"
    return f"erro ({r.status_code}: {r.text[:120]})"


def publicar_tiktok(video_path: Path, titulo: str) -> str:
    access_token = os.environ.get("TIKTOK_ACCESS_TOKEN", "").strip()
    if not access_token:
        return "pulado (sem credencial TikTok)"

    tamanho = video_path.stat().st_size
    init_url = "https://open.tiktokapis.com/v2/post/publish/video/init/"
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
    }
    payload = {
        "post_info": {
            "title": titulo[:150],
            "privacy_level": "SELF_ONLY",
            "disable_duet": False,
            "disable_comment": False,
            "disable_stitch": False,
        },
        "source_info": {
            "source": "FILE_UPLOAD",
            "video_size": tamanho,
            "chunk_size": tamanho,
            "total_chunk_count": 1,
        },
    }
    r = requests.post(init_url, headers=headers, json=payload, timeout=30)
    if r.status_code != 200:
        return f"erro_init ({r.status_code}: {r.text[:120]})"

    upload_url = r.json().get("data", {}).get("upload_url")
    if not upload_url:
        return "erro_init (sem upload_url)"

    with open(video_path, "rb") as f:
        up = requests.put(
            upload_url,
            headers={
                "Content-Type": "video/mp4",
                "Content-Range": f"bytes 0-{tamanho - 1}/{tamanho}",
            },
            data=f.read(),
            timeout=120,
        )
    if up.status_code in (200, 201):
        return "ok (enviado para TikTok)"
    return f"erro_upload ({up.status_code})"


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    modelos_data = carregar_json(MODELOS_PATH, {"config": {"ultimo_dia_executado": 0}, "modelos": []})
    historico_data = carregar_json(HISTORICO_PATH, {"temas_usados": [], "publicacoes": []})

    idx_modelo, modelo_dia = escolher_modelo(modelos_data)
    roteiro = avaliar_e_gerar_roteiro(modelo_dia, historico_data)

    audio_path = WORK_DIR / "narracao.mp3"
    srt_path = WORK_DIR / "legendas.srt"
    midia_path = WORK_DIR / "base_midia.mp4"
    thumb_base_path = WORK_DIR / "thumb_base.jpg"
    thumb_final_path = WORK_DIR / "thumbnail.jpg"
    video_final_path = WORK_DIR / "video_final.mp4"

    asyncio.run(gerar_voz_e_legendas(roteiro["roteiro_narracao"], audio_path, srt_path))
    tipo_midia = baixar_midia_visual(
        roteiro.get("termo_pexels", "curiosity"),
        roteiro.get("prompt_imagem", "mysterious science curiosity"),
        midia_path,
        thumb_base_path,
    )
    montar_video_e_thumb(
        tipo_midia=tipo_midia,
        midia_path=midia_path,
        audio_path=audio_path,
        srt_path=srt_path,
        thumb_base_path=thumb_base_path,
        texto_thumb=roteiro.get("texto_thumb", "FATO REAL"),
        video_final_path=video_final_path,
        thumb_final_path=thumb_final_path,
    )

    titulo = roteiro.get("titulo_curto", roteiro.get("tema", "Curiosidade do Dia"))
    descricao = roteiro.get("descricao", "")

    status_yt = publicar_youtube(video_final_path, titulo, descricao)
    status_fb = publicar_facebook(video_final_path, titulo, descricao)
    status_tt = publicar_tiktok(video_final_path, titulo)

    if modelos_data.get("modelos") and idx_modelo < len(modelos_data["modelos"]):
        peso_atual = float(modelos_data["modelos"][idx_modelo].get("peso", 1.0))
        ajuste = max(-0.2, min(0.3, float(roteiro.get("ajuste_peso_modelo", 0.0))))
        modelos_data["modelos"][idx_modelo]["peso"] = round(max(0.3, peso_atual + ajuste), 2)
        if roteiro.get("gancho_usado"):
            modelos_data["modelos"][idx_modelo]["gancho_vencedor"] = roteiro["gancho_usado"]
    modelos_data.setdefault("config", {})
    modelos_data["config"]["ultimo_dia_executado"] = int(modelo_dia.get("dia", idx_modelo + 1))

    historico_data.setdefault("temas_usados", [])
    historico_data.setdefault("publicacoes", [])

    tema = str(roteiro.get("tema", "")).strip()
    if tema and tema not in historico_data["temas_usados"]:
        historico_data["temas_usados"].append(tema)

    historico_data["publicacoes"].append(
        {
            "data_utc": datetime.now(timezone.utc).isoformat(),
            "dia_modelo": modelo_dia.get("dia"),
            "subtema": modelo_dia.get("subtema"),
            "tema": tema,
            "titulo": titulo,
            "status": {"youtube": status_yt, "facebook": status_fb, "tiktok": status_tt},
        }
    )

    salvar_json(MODELOS_PATH, modelos_data)
    salvar_json(HISTORICO_PATH, historico_data)

    print("YouTube:", status_yt)
    print("Facebook:", status_fb)
    print("TikTok:", status_tt)


if __name__ == "__main__":
    main()
    print("VERSAO_TESTE_ATUAL")
def main() -> None:
    print("VERSAO_TESTE_ATUAL", flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    modelos_data = carregar_json(MODELOS_PATH, {"config": {"ultimo_dia_executado": 0}, "modelos": []})
    historico_data = carregar_json(HISTORICO_PATH, {"temas_usados": [], "publicacoes": []})

    idx_modelo, modelo_dia = escolher_modelo(modelos_data)
    roteiro = avaliar_e_gerar_roteiro(modelo_dia, historico_data)

    audio_path = WORK_DIR / "narracao.mp3"
    srt_path = WORK_DIR / "legendas.srt"
    midia_path = WORK_DIR / "base_midia.mp4"
    thumb_base_path = WORK_DIR / "thumb_base.jpg"
    thumb_final_path = WORK_DIR / "thumbnail.jpg"
    video_final_path = WORK_DIR / "video_final.mp4"

    asyncio.run(gerar_voz_e_legendas(roteiro["roteiro_narracao"], audio_path, srt_path))
    tipo_midia = baixar_midia_visual(
        roteiro.get("termo_pexels", "curiosity"),
        roteiro.get("prompt_imagem", "mysterious science curiosity"),
        midia_path,
        thumb_base_path,
    )
    montar_video_e_thumb(
        tipo_midia=tipo_midia,
        midia_path=midia_path,
        audio_path=audio_path,
        srt_path=srt_path,
        thumb_base_path=thumb_base_path,
        texto_thumb=roteiro.get("texto_thumb", "FATO REAL"),
        video_final_path=video_final_path,
        thumb_final_path=thumb_final_path,
    )

    titulo = roteiro.get("titulo_curto", roteiro.get("tema", "Curiosidade do Dia"))
    descricao = roteiro.get("descricao", "")

    status_yt = publicar_youtube(video_final_path, titulo, descricao)
    status_fb = publicar_facebook(video_final_path, titulo, descricao)
    status_tt = publicar_tiktok(video_final_path, titulo)

    if modelos_data.get("modelos") and idx_modelo < len(modelos_data["modelos"]):
        peso_atual = float(modelos_data["modelos"][idx_modelo].get("peso", 1.0))
        ajuste = max(-0.2, min(0.3, float(roteiro.get("ajuste_peso_modelo", 0.0))))
        modelos_data["modelos"][idx_modelo]["peso"] = round(max(0.3, peso_atual + ajuste), 2)
        if roteiro.get("gancho_usado"):
            modelos_data["modelos"][idx_modelo]["gancho_vencedor"] = roteiro["gancho_usado"]
    modelos_data.setdefault("config", {})
    modelos_data["config"]["ultimo_dia_executado"] = int(modelo_dia.get("dia", idx_modelo + 1))

    historico_data.setdefault("temas_usados", [])
    historico_data.setdefault("publicacoes", [])

    tema = str(roteiro.get("tema", "")).strip()
    if tema and tema not in historico_data["temas_usados"]:
        historico_data["temas_usados"].append(tema)

    historico_data["publicacoes"].append(
        {
            "data_utc": datetime.now(timezone.utc).isoformat(),
            "dia_modelo": modelo_dia.get("dia"),
            "subtema": modelo_dia.get("subtema"),
            "tema": tema,
            "titulo": titulo,
            "status": {"youtube": status_yt, "facebook": status_fb, "tiktok": status_tt},
        }
    )

    salvar_json(MODELOS_PATH, modelos_data)
    salvar_json(HISTORICO_PATH, historico_data)

    print("YouTube:", status_yt)
    print("Facebook:", status_fb)
    print("TikTok:", status_tt)


if __name__ == "__main__":
    main()
