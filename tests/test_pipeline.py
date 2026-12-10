from traduccionviva.pipeline import clean_whisper_text, split_sentences


def test_clean_whisper_text_filters_hallucinations() -> None:
    assert clean_whisper_text("Thanks for watching.") == ""
    assert clean_whisper_text("  Thank you.  ") == ""
    assert clean_whisper_text("[Music]") == ""
    assert clean_whisper_text("(Applause)") == ""
    assert clean_whisper_text("   ...   ") == ""


def test_clean_whisper_text_keeps_real_speech() -> None:
    text = clean_whisper_text("  Welcome   everyone to   today's architecture talk. ")
    assert text == "Welcome everyone to today's architecture talk."


def test_split_sentences_handles_multiple_sentences() -> None:
    parts = split_sentences("First point. Second point! Any questions?")
    assert parts == ["First point.", "Second point!", "Any questions?"]
