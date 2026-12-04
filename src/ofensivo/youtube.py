"""Colector de comentarios de YouTube con la API oficial (YouTube Data API v3), de toda LATAM.

Necesitas una API key gratuita (ver docs/youtube.md):

    export YOUTUBE_API_KEY="tu_llave"            # Colab: os.environ["YOUTUBE_API_KEY"] = "..."
    python -m ofensivo.youtube                                    # todos los países (≈6 000 unidades)
    python -m ofensivo.youtube --paises MX AR CO --videos 4       # solo algunos países
    python -m ofensivo.youtube --paises CL --terminos "weón" "culiao"   # solo comentarios con esas palabras
    python -m ofensivo.youtube --consultas "roast peruano" --paises PE  # búsquedas propias
    python -m ofensivo.youtube --video-ids dQw4w9WgXcQ

Guarda data/privado/youtube_crudo.csv (columnas: texto, video_id, consulta, pais).
NO guarda nombres de usuario ni IDs de autor, y data/privado/ no se sube a git:
los comentarios son de personas reales y las políticas de YouTube limitan su redistribución.

Cuota gratuita: 10 000 unidades al día. Una búsqueda cuesta 100 y cada página de hasta
100 comentarios cuesta 1. La corrida completa (11 países × 4 búsquedas) gasta ≈4 500 + comentarios.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://www.googleapis.com/youtube/v3"
RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "data" / "privado" / "youtube_crudo.csv"

# Por país: código de región de YouTube + búsquedas donde abundan TANTO insultos COMO groserías inofensivas
# (roasts, futbol, streamers, realities, peleas, humor). La jerga local en las búsquedas ayuda a que
# aparezcan videos y comentarios de ese país.
PAISES = {
    "MX": ("MX", ["roast yourself méxico", "reacción clásico américa chivas", "pelea en la prepa méxico",
                  "standup comedy mexicano", "rap battle freestyle méxico"]),
    "AR": ("AR", ["boca river picante reacción", "gran hermano argentina pelea", "stream argentino polémica",
                  "freestyle argentina batalla"]),
    "CO": ("CO", ["humor colombiano parce", "nacional millonarios hinchas", "influencer colombiano polémica",
                  "reality colombia pelea"]),
    "CL": ("CL", ["humor chileno weón", "colo colo u de chile hinchas", "streamer chileno polémica",
                  "batalla freestyle chile"]),
    "PE": ("PE", ["humor peruano causa", "alianza lima universitario barras", "esto es guerra pelea",
                  "influencer peruano polémica"]),
    "VE": ("VE", ["humor venezolano chamo", "venezolanos reaccionan", "influencer venezolano polémica"]),
    "EC": ("EC", ["humor ecuatoriano ñaño", "barcelona emelec hinchas", "influencer ecuatoriano polémica"]),
    "CA": ("GT", ["humor guatemalteco chapín", "humor hondureño catracho", "humor salvadoreño guanaco"]),
    "CARIBE": ("DO", ["humor dominicano tíguere", "humor puertorriqueño", "humor cubano"]),
    "UY": ("UY", ["humor uruguayo bo", "peñarol nacional hinchas"]),
    "BO_PY": ("BO", ["humor boliviano", "humor paraguayo"]),
}
CONSULTAS = [q for _, qs in PAISES.values() for q in qs]


class ErrorAPI(RuntimeError):
    pass


def _llamar(recurso: str, clave: str, **params) -> dict:
    params["key"] = clave
    url = f"{API}/{recurso}?{urllib.parse.urlencode(params)}"
    for intento in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            cuerpo = e.read().decode("utf-8", "replace")
            razon = ""
            try:
                razon = json.loads(cuerpo)["error"]["errors"][0]["reason"]
            except (ValueError, KeyError, IndexError):
                pass
            if razon in ("commentsDisabled", "videoNotFound", "forbidden"):
                return {"items": [], "_omitido": razon}
            if razon in ("quotaExceeded", "dailyLimitExceeded"):
                raise ErrorAPI("Se acabó la cuota diaria de la API (se renueva a medianoche, hora del Pacífico).")
            if razon in ("keyInvalid", "badRequest") or e.code in (400, 401):
                raise ErrorAPI(f"API key inválida o petición incorrecta: {cuerpo[:300]}")
            if intento == 2:
                raise ErrorAPI(f"HTTP {e.code}: {cuerpo[:300]}")
        except urllib.error.URLError as e:
            if intento == 2:
                raise ErrorAPI(f"Sin conexión con la API: {e}")
        time.sleep(2 ** intento)
    return {"items": []}


def buscar_videos(clave: str, consulta: str, n: int, region: str = "MX") -> list[str]:
    datos = _llamar("search", clave, part="id", q=consulta, type="video", maxResults=min(n, 50),
                    regionCode=region, relevanceLanguage="es", safeSearch="none", order="relevance")
    return [it["id"]["videoId"] for it in datos.get("items", []) if it.get("id", {}).get("videoId")]


def comentarios(clave: str, video_id: str, maximo: int, respuestas: bool = True,
                terminos: list[str] | None = None) -> list[str]:
    """Comentarios y respuestas de un video. Con `terminos`, la API devuelve solo los hilos que los contienen."""
    textos, token = [], None
    while len(textos) < maximo:
        params = dict(part="snippet,replies" if respuestas else "snippet", videoId=video_id,
                      maxResults=100, textFormat="plainText", order="relevance")
        if terminos:
            params["searchTerms"] = " ".join(terminos)
        if token:
            params["pageToken"] = token
        datos = _llamar("commentThreads", clave, **params)
        for hilo in datos.get("items", []):
            textos.append(hilo["snippet"]["topLevelComment"]["snippet"]["textDisplay"])
            if respuestas:  # las respuestas es donde suele estar la pelea
                for r in hilo.get("replies", {}).get("comments", []):
                    textos.append(r["snippet"]["textDisplay"])
        token = datos.get("nextPageToken")
        if not token:
            break
    return textos[:maximo]


_MENCION = re.compile(r"@[\w.\-]+")
_URL = re.compile(r"https?://\S+|www\.\S+")


def limpiar_comentario(t: str) -> str:
    """Anonimiza (quita @usuarios y links) y normaliza espacios. NO quita groserías ni emojis."""
    t = html.unescape(str(t))
    t = _MENCION.sub("@usuario", _URL.sub("url", t))
    return re.sub(r"\s+", " ", t).strip()


def filtrar(df: pd.DataFrame, min_car: int = 3, max_car: int = 300) -> pd.DataFrame:
    df = df.copy()
    df["texto"] = df["texto"].map(limpiar_comentario)
    largo = df["texto"].str.len()
    df = df[(largo >= min_car) & (largo <= max_car)]
    df = df[df["texto"].str.contains(r"[A-Za-zÁÉÍÓÚáéíóúñÑ]", regex=True)]  # al menos una letra
    df = df[~df["texto"].str.fullmatch(r"(@usuario|url|\s)+")]
    return df.drop_duplicates("texto").reset_index(drop=True)


def recolectar(clave: str, consultas=None, video_ids=None, videos_por_consulta: int = 4,
               por_video: int = 150, salida: Path = SALIDA, paises=None, terminos=None) -> pd.DataFrame:
    paises = [p.upper() for p in (paises or PAISES)]
    desconocidos = [p for p in paises if p not in PAISES]
    if desconocidos:
        raise ErrorAPI(f"Países desconocidos: {desconocidos}. Opciones: {', '.join(PAISES)}")
    objetivos = [(v, "manual", paises[0] if len(paises) == 1 else "") for v in (video_ids or [])]
    if not video_ids:
        for pais in paises:
            region, qs = PAISES[pais]
            for q in (consultas or qs):
                ids = buscar_videos(clave, q, videos_por_consulta, region)
                print(f"[{pais}] '{q}': {len(ids)} videos", flush=True)
                objetivos += [(v, q, pais) for v in ids]
    filas, vistos = [], set()
    for i, (vid, q, pais) in enumerate(objetivos, 1):
        if vid in vistos:
            continue
        vistos.add(vid)
        textos = comentarios(clave, vid, por_video, terminos=terminos)
        filas += [{"texto": t, "video_id": vid, "consulta": q, "pais": pais} for t in textos]
        print(f"  [{i}/{len(objetivos)}] {vid}: {len(textos)} comentarios", flush=True)
    nuevo = pd.DataFrame(filas, columns=["texto", "video_id", "consulta", "pais"])
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    if salida.exists():  # acumula entre corridas
        nuevo = pd.concat([pd.read_csv(salida), nuevo], ignore_index=True)
    df = filtrar(nuevo)
    from .variante import es_peninsular

    esp = df["texto"].map(es_peninsular)
    if esp.any():  # solo LATAM: en videos latinos también comenta gente de España
        print(f"Filtro LATAM: {int(esp.sum())} comentarios con español de España descartados")
        df = df[~esp].reset_index(drop=True)
    df.to_csv(salida, index=False)
    destino = salida.relative_to(RAIZ) if salida.is_relative_to(RAIZ) else salida
    print(f"Total: {len(df)} comentarios únicos en {destino}")
    if "pais" in df and df["pais"].notna().any():
        print("Por país:", df["pais"].fillna("?").value_counts().to_dict())
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clave", default=os.environ.get("YOUTUBE_API_KEY"), help="o variable YOUTUBE_API_KEY")
    p.add_argument("--paises", nargs="*", default=None, help=f"por defecto todos: {' '.join(PAISES)}")
    p.add_argument("--consultas", nargs="*", default=None, help="búsquedas propias (por defecto, las de cada país)")
    p.add_argument("--terminos", nargs="*", default=None, help="solo comentarios que contengan estas palabras")
    p.add_argument("--video-ids", nargs="*", default=None, help="IDs de videos concretos (en lugar de buscar)")
    p.add_argument("--videos", type=int, default=4, help="videos por búsqueda")
    p.add_argument("--por-video", type=int, default=150, help="máximo de comentarios por video")
    p.add_argument("--salida", default=str(SALIDA))
    a = p.parse_args()
    if not a.clave:
        sys.exit("Falta la API key: export YOUTUBE_API_KEY=... (ver docs/youtube.md)")
    try:
        recolectar(a.clave, a.consultas, a.video_ids, a.videos, a.por_video, Path(a.salida), a.paises, a.terminos)
    except ErrorAPI as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
