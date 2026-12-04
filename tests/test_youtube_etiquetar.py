import io
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from ofensivo import etiquetar, youtube


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _api_falsa(monkeypatch, comentarios_por_video):
    llamadas = []

    def urlopen(url, timeout=30):
        llamadas.append(url)
        if "/search?" in url:
            datos = {"items": [{"id": {"videoId": v}} for v in comentarios_por_video]}
        else:
            vid = url.split("videoId=")[1].split("&")[0]
            textos = comentarios_por_video[vid]
            if textos is None:
                cuerpo = json.dumps({"error": {"errors": [{"reason": "commentsDisabled"}]}}).encode()
                raise urllib.error.HTTPError(url, 403, "x", {}, io.BytesIO(cuerpo))
            pagina = 2 if "pageToken" in url else 1
            mitad = textos[:2] if pagina == 1 else textos[2:]
            datos = {"items": [{"snippet": {"topLevelComment": {"snippet": {"textDisplay": t}}},
                                "replies": {"comments": [{"snippet": {"textDisplay": t + " (resp)"}}]}}
                               for t in mitad]}
            if pagina == 1 and len(textos) > 2:
                datos["nextPageToken"] = "p2"
        return _Resp(json.dumps(datos).encode())

    monkeypatch.setattr(youtube.urllib.request, "urlopen", urlopen)
    return llamadas


def test_recolectar_pagina_anonimiza_y_acumula(monkeypatch, tmp_path):
    _api_falsa(monkeypatch, {
        "v1": ["@juan eres un pendejo", "mira https://x.com/a jaja", "buen video", "ok"],
        "v2": None,  # comentarios desactivados: se omite sin fallar
    })
    salida = tmp_path / "crudo.csv"
    df = youtube.recolectar("CLAVE", consultas=["q"], por_video=100, salida=salida, paises=["MX"])
    assert "@usuario eres un pendejo" in set(df.texto)
    assert not df.texto.str.contains("juan|https", regex=True).any()
    assert "buen video (resp)" in set(df.texto)  # trae respuestas y segunda página
    assert set(df.columns) == {"texto", "video_id", "consulta", "pais"} and set(df.pais) == {"MX"}
    n = len(df)
    youtube.recolectar("CLAVE", consultas=["q"], por_video=100, salida=salida, paises=["MX"])
    assert len(pd.read_csv(salida)) == n  # acumula sin duplicar


def test_cuota_agotada_da_error_claro(monkeypatch):
    def urlopen(url, timeout=30):
        cuerpo = json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode()
        raise urllib.error.HTTPError(url, 403, "x", {}, io.BytesIO(cuerpo))

    monkeypatch.setattr(youtube.urllib.request, "urlopen", urlopen)
    with pytest.raises(youtube.ErrorAPI, match="cuota"):
        youtube.buscar_videos("CLAVE", "q", 5)


def test_filtrar():
    df = pd.DataFrame({"texto": ["a", "jaja", "😂😂", "@x", "hola &amp; adiós", "jaja"]})
    assert youtube.filtrar(df).texto.tolist() == ["jaja", "hola & adiós"]


def test_elegir_prioriza_dudosos():
    probs = np.array([0.01, 0.02, 0.5, 0.48, 0.99, 0.97, 0.03, 0.04, 0.6, 0.05])
    idx = etiquetar.elegir(probs, umbral=0.5, n=4, frac_dudosos=0.5, frac_seguros=0.25)
    assert len(idx) == len(set(idx)) == 4
    assert {2, 3} <= set(idx)  # los más cercanos al umbral
    assert 4 in idx            # el más "seguro de ofensivo"


def test_sesion_etiquetar_dudoso_y_deshacer(tmp_path):
    pend = tmp_path / "pend.csv"
    pd.DataFrame({"texto": ["a1", "a2", "a3"], "prob_modelo": [0.5, 0.4, 0.6]}).to_csv(pend, index=False)
    s = etiquetar.Sesion(pend, tmp_path / "et.csv", tmp_path / "dud.csv")
    assert s.actual()["texto"] == "a1"
    s.guardar(1, "insulto_directo")
    s.guardar(None)
    assert s.actual()["texto"] == "a3"
    s.deshacer()
    assert s.actual()["texto"] == "a2"
    s.guardar(0)
    s.guardar(0)
    assert s.actual() is None
    et = pd.read_csv(tmp_path / "et.csv")
    assert et.etiqueta.tolist() == [1, 0, 0] and set(et.fuente) == {"youtube"}
    assert len(pd.read_csv(tmp_path / "dud.csv")) == 0
    assert "3 / 3" in s.progreso()


def test_paises_terminos_y_filtro_latam(monkeypatch, tmp_path):
    llamadas = _api_falsa(monkeypatch, {"v1": ["sois unos gilipollas", "qué weón más bacán", "ya po, cállate", "ok"]})
    df = youtube.recolectar("CLAVE", por_video=100, salida=tmp_path / "c.csv", paises=["CL"], terminos=["weón"])
    busquedas = [u for u in llamadas if "/search?" in u]
    assert len(busquedas) == len(youtube.PAISES["CL"][1]) and all("regionCode=CL" in u for u in busquedas)
    assert any("searchTerms=we%C3%B3n" in u for u in llamadas if "commentThreads" in u)
    assert "sois unos gilipollas" not in set(df.texto)          # español de España descartado
    assert "qué weón más bacán" in set(df.texto) and set(df.pais) == {"CL"}


def test_pais_desconocido():
    with pytest.raises(youtube.ErrorAPI, match="desconocidos"):
        youtube.recolectar("CLAVE", paises=["XX"])
