from ofensivo.preprocess import limpiar


def test_leet_se_revierte():
    assert limpiar("Eres un p3nd3j0") == "eres un pendejo"
    assert limpiar("idio7a") == "idiota"


def test_censura_con_simbolos_usa_lexico():
    assert limpiar("qué p*ta madre") == "que puta madre"
    assert limpiar("ch#ngada") == "chingada"


def test_conserva_negacion_y_enie():
    assert limpiar("No eres NIÑO") == "no eres niño"


def test_emoji_ofensivo_se_convierte_no_se_borra():
    assert "emoji_payaso" in limpiar("qué tonto 🤡")
    assert limpiar("hola 😀") == "hola emoji_grinning_face"
    assert limpiar("eres una 🐄") == "eres una emoji_cow"
    assert limpiar("👍🏽") == "emoji_thumbs_up_sign"          # sin el tono de piel


def test_urls_menciones_y_numeros():
    assert limpiar("@juan mira https://x.com/a 5567854323 hola") == "mira hola"


def test_abreviaturas_y_alargamientos():
    assert limpiar("ptm q hueva holaaaa") == "puta madre que hueva hola"


def test_arte_ascii_obsceno():
    from ofensivo.preprocess import traducir_ascii

    assert "🖕" in traducir_ascii("toma .|. pendejo")
    for g in [".|.", "./.", ".\\.", ". | ."]:
        assert "🖕" in traducir_ascii(g), g
    for g in ["mándame (.)(.)", "( . )( . )", "8===D", "8=D", "8----D~~", "B==D", "C====8", "8==D💦"]:
        assert "dibujo_obsceno" in traducir_ascii(g), g
    assert "pene" not in traducir_ascii("8===D")      # el dibujo NO se confunde con la palabra
    assert traducir_ascii("en biología vimos el pene") == "en biología vimos el pene"
    assert "dibujo_obsceno" in limpiar("toma 8==D")
    assert "emoji_dedo" in limpiar("toma .|.")
    # no debe tocar puntuación normal
    for ok in ["hola... ¿qué tal?", "1.5 kg", "ver pág. 3", "a/b", "(1)(2)", "C=8", "8-D de clase", "3<=8", "B-D"]:
        assert traducir_ascii(ok) == ok, ok


def test_letras_separadas():
    from ofensivo.preprocess import unir_letras_separadas as u

    assert u("eres un p e n d e j o") == "eres un pendejo"
    assert u("p.e.n.d.e.j.o") == "pendejo"
    assert u("qué p-u-t-o eres") == "qué puto eres"
    assert u("I D I O T A") == "IDIOTA"
    assert limpiar("eres un p 3 n d 3 j 0") == "eres un pendejo"
    # no debe tocar texto normal
    for ok in ["voy a ir y no sé", "S.A. de C.V.", "el 1.5 kg", "a b c", "hola, ¿qué tal?", "la e-mail"]:
        assert u(ok) == ok, ok


def test_arroba_final_es_a():
    assert limpiar("ch1ng@ tu mamá") == "chinga tu mama"
    assert limpiar("eres una put@") == "eres una puta"
    assert limpiar("hola @juan") == "hola"


ARTE = "⣿⣿⣿⠛⠛⠉⠄⠁⠄⠄⠉⠛⢿⣿⣿⣿\n⣿⣿⡟⠁⠄⠄⠄⠄⠄⠄⠄⠄⠄⠄⣿⣿\n⣿⣿⡇⠄⠄⠄⠐⠄⠄⠄⠄⠄⠄⠄⠠⣿"


def test_arte_braille():
    from ofensivo.preprocess import marcar_arte_braille, tiene_arte_braille

    assert tiene_arte_braille(ARTE)
    assert marcar_arte_braille(ARTE).strip() == "arte_braille"
    assert limpiar("toma esto pendejo " + ARTE) == "toma esto pendejo arte_braille"
    assert limpiar(ARTE + " jaja") == "arte_braille jaja"
    assert not tiene_arte_braille("hola ⠁⠃")               # pocos caracteres: no es dibujo
    assert marcar_arte_braille("hola ⠁⠃") == "hola ⠁⠃"
