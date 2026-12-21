from serve.models import dialect_for


def test_muse_recipients():
    dialect = dialect_for('muse_glimmer')
    template = dialect.template('{{ bos_token }}<|start|>assistant')
    assert template.render([]) == '<|begin_of_text|><|start|>assistant'
    assert template.render([], enable_thinking=False).endswith(' to=user<|message|>')
    parser = dialect.parser(True, None)
    reply = ' to=self<|message|>abc<|eom|><|start|>assistant to=user<|message|>xyz'
    for c in reply:
        for ev in parser.feed(c):
            assert ev.kind == ('reasoning' if ev.text in 'abc' else 'content')
    assert not parser.finish()
    parser = dialect.parser(True, None)
    assert [(ev.kind, ev.text) for ev in parser.feed(reply)] == [('reasoning', 'abc'), ('content', 'xyz')]
    assert dialect.parser(False, None).feed('hello')[0].text == 'hello'
