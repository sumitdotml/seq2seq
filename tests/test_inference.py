from scripts import inference


def test_interactive_mode_ends_when_the_input_ends(monkeypatch):
    prompts = []

    def closed_input(prompt):
        # failing on a second prompt, so an endless loop shows up as a failed test
        prompts.append(prompt)
        if len(prompts) > 1:
            raise SystemExit("asked for input again after it had ended")
        raise EOFError

    monkeypatch.setattr(inference, "Seq2SeqTranslator", lambda: None)
    monkeypatch.setattr("builtins.input", closed_input)

    inference.interactive_mode()

    assert len(prompts) == 1
