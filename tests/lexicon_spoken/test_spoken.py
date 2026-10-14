from contextvoice.lexicon.spoken import spoken_forms


def test_camel_and_snake():
    forms = spoken_forms("useState")
    assert "use state" in [f.casefold() for f in forms]
    assert "use state" in forms or any("use" in f and "state" in f for f in forms)
    snake = spoken_forms("auth_provider")
    assert any("auth" in f and "provider" in f for f in snake)


def test_acronyms_and_curated():
    json_f = {f.casefold() for f in spoken_forms("JSON")}
    assert "jason" in json_f or "j s o n" in json_f
    sql_f = spoken_forms("SQL")
    assert any("sequel" in f.casefold() or "s q l" in f.casefold() for f in sql_f)
    assert any("kubernetes" in f.casefold() for f in spoken_forms("k8s"))


def test_versions_and_paths():
    v = spoken_forms("v4.1")
    assert any("four" in f and "one" in f for f in v)
    nx = spoken_forms("next.js")
    lowered = " ".join(" ".join(spoken_forms("next.js")).casefold().split())
    assert "next" in lowered and ("js" in lowered or "jay" in lowered or "dot" in lowered)
    src = spoken_forms("src/app")
    assert any("src" in f.casefold() and ("app" in f.casefold() or "slash" in f.casefold()) for f in src)


def test_scope_package():
    forms = spoken_forms("@scope/pkg")
    assert any("at" in f.casefold() and "scope" in f.casefold() for f in forms)


def test_pytorch_tailwind_fastapi():
    assert any("pie torch" in f.casefold() or "py torch" in f.casefold() for f in spoken_forms("PyTorch"))
    assert any("tail wind" in f.casefold() for f in spoken_forms("Tailwind"))
    assert any("fast a p i" in f.casefold() or "fast api" in f.casefold() for f in spoken_forms("FastAPI"))
