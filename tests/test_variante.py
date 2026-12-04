from ofensivo.variante import es_peninsular


def test_detecta_espana():
    for t in ["no erais vosotros los que querían", "vais a resucitar lo peor y os vais a arrepentir",
              "qué guay tío", "eres un gilipollas", "estoy flipando", "hay chavales que se drogan",
              "me la suda lo que digas", "sois unos pringados", "callaos ya"]:
        assert es_peninsular(t), t


def test_no_marca_latam():
    for t in ["vale verga, ya me voy", "ese tronco no mete ni un gol", "mi tío es albañil", "no jodas wey",
              "estoy en plan de dormir", "chinga tu madre cabrón", "qué onda, cómo están", "los odio a todos",
              "vamos al cine", "os dejo", "Carlos Monsiváis escribió", "en mi país", "mis zapatos nuevos"]:
        assert not es_peninsular(t), t
