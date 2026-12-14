from pathlib import Path

from traduccionviva.config import AppConfig
from traduccionviva.glossary import (
    WordObservation,
    build_hotwords,
    build_initial_prompt,
    correct_transcript,
    is_prompt_echo,
    parse_correction_rules,
    parse_glossary_terms,
    phonetic_key,
    word_similarity,
)


def test_parse_glossary_and_rules() -> None:
    terms = parse_glossary_terms("Kubernetes, Jira;\n  deployment , jira\nwebhook")
    assert terms == ["Kubernetes", "Jira", "deployment", "webhook"]

    rules = parse_correction_rules(
        """
        # comentario ignorado
        jayra -> Jira
        cube control => kubectl
        the ploy = deploy
        linea sin separador
        """
    )
    # Más largas primero
    assert rules[0] == ("cube control", "kubectl")
    assert ("the ploy", "deploy") in rules
    assert ("jayra", "Jira") in rules


def test_build_initial_prompt_and_echo_detection() -> None:
    terms = ["Kubernetes", "Jira", "deployment", "webhook"]
    prompt = build_initial_prompt(terms, ["We finished the sprint review."])
    assert prompt is not None
    assert "Kubernetes" in prompt
    assert "sprint review" in prompt
    assert build_hotwords(terms) == "Kubernetes Jira deployment webhook"

    assert is_prompt_echo(prompt, prompt)
    assert is_prompt_echo("Kubernetes, Jira, deployment, webhook.", prompt)
    assert not is_prompt_echo("Let us check the deployment logs now.", prompt)


def test_phonetic_similarity_handles_indian_accent_confusions() -> None:
    assert phonetic_key("webhook", accent_tolerant=True) == phonetic_key(
        "vebhook", accent_tolerant=True
    )
    assert word_similarity("cash", "cache") >= 0.90
    assert word_similarity("vebhook", "webhook") >= 0.85
    assert word_similarity("jayra", "Jira") >= 0.85
    assert word_similarity("deploy", "table") < 0.55


def test_correct_transcript_applies_rules_and_low_confidence_phonetics() -> None:
    glossary = ["Kubernetes", "Jira", "cache", "webhook", "deploy"]
    rules = parse_correction_rules("cube control -> kubectl")
    words = [
        WordObservation("Please", 0.95),
        WordObservation("check", 0.92),
        WordObservation("the", 0.99),
        WordObservation("vebhook", 0.42),
        WordObservation("and", 0.98),
        WordObservation("cash,", 0.55),
        WordObservation("then", 0.95),
        WordObservation("run", 0.94),
        WordObservation("cube", 0.85),
        WordObservation("control", 0.85),
    ]
    res = correct_transcript(
        "Please check the vebhook and cash, then run cube control.",
        glossary_terms=glossary,
        correction_rules=rules,
        words=words,
        phonetic_enabled=True,
    )
    assert res.text == "Please check the webhook and cache, then run kubectl."
    assert len(res.events) == 3


def test_correct_transcript_merges_split_word_and_protects_stopwords() -> None:
    glossary = ["deploy", "fork", "sprint"]
    words = [
        WordObservation("We", 0.99),
        WordObservation("will", 0.99),
        WordObservation("the", 0.40),
        WordObservation("ploy", 0.35),
        WordObservation("for", 0.99),
        WordObservation("this", 0.99),
        WordObservation("sprint.", 0.95),
    ]
    res = correct_transcript(
        "We will the ploy for this sprint.",
        glossary_terms=glossary,
        words=words,
        phonetic_enabled=True,
    )
    assert res.text == "We will deploy for this sprint."


def test_app_config_persists_user_settings(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.json"
    cfg = AppConfig(
        whisper_model="large-v3-turbo",
        whisper_beam_size=5,
        glossary_text="Kubernetes, Jira",
        correction_rules_text="jayra -> Jira",
        phonetic_correction_enabled=True,
        use_rolling_context=False,
        sensitivity=8,
        font_size=22,
        show_original_text=False,
        input_device="pw-sink:__default__",
    )
    assert cfg.save_user_settings(settings_file)

    reloaded = AppConfig.load_with_user_settings(settings_file)
    assert reloaded.whisper_model == "large-v3-turbo"
    assert reloaded.whisper_beam_size == 5
    assert reloaded.glossary_text == "Kubernetes, Jira"
    assert reloaded.correction_rules_text == "jayra -> Jira"
    assert reloaded.use_rolling_context is False
    assert reloaded.sensitivity == 8
    assert reloaded.font_size == 22
    assert reloaded.show_original_text is False
    assert reloaded.input_device == "pw-sink:__default__"
