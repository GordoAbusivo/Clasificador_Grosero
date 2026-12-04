import pandas as pd

from ofensivo.validar import validar


def _csv(tmp_path, filas, cols=("texto", "etiqueta", "categoria", "palabra")):
    f = tmp_path / "propio.csv"
    pd.DataFrame(filas, columns=cols).to_csv(f, index=False)
    return str(f)


def test_archivo_bueno(tmp_path):
    f = _csv(tmp_path, [("ya deja de tragar, glotón", 1, "", "glotón"), ("mi gato es un glotón adorable", 0, "", "glotón")])
    r = validar(f)
    assert r["errores"] == [] and r["avisos"] == []


def test_detecta_errores_y_avisos(tmp_path):
    f = _csv(tmp_path, [
        ("hola", "si", "", ""), ("", 1, "", ""), ("eres un tarado", 1, "", "tarado"),
        ("Eres un tarado.", 0, "", "tarado"), ("pinche naco", 1, "", "naco"),
        ("me gusta el color negro", 0, "", ""),   # casi igual a prueba_sesgo.csv -> fuga
    ])
    r = validar(f)
    texto = " ".join(r["errores"] + r["avisos"])
    assert "no son 0/1" in texto and "vacíos" in texto
    assert "etiquetas DISTINTAS" in texto
    assert "fuga" in texto
    assert "naco" in texto  # palabra con una sola clase


def test_corregir(tmp_path):
    f = _csv(tmp_path, [("a b c d", 1, "", ""), ("A b c d", 1, "", ""), ("", 0, "", ""), ("x y z", 0, "", "")])
    validar(f, corregir=True)
    assert len(pd.read_csv(f)) == 2


def test_coma_sin_comillas(tmp_path):
    f = tmp_path / "malo.csv"
    f.write_text("texto,etiqueta\nya deja de tragar, glotón,1\nhola,0\n", encoding="utf-8")
    r = validar(str(f))
    assert "comillas" in r["errores"][0]


def test_rechaza_espanol_de_espana(tmp_path):
    f = _csv(tmp_path, [("sois unos gilipollas", 1, "", ""), ("qué guay la peli", 0, "", "")])
    assert "ESPAÑA" in " ".join(validar(f)["errores"])
