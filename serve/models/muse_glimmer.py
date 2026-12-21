"""Muse Glimmer text turns. The template ends at the assistant role, before its recipient."""
from serve import frontend
from serve.models import Dialect

END = '<|eom|>'
MESSAGE = '<|message|>'
ANSWER = ' to=user' + MESSAGE


class _Template(frontend.ChatTemplate):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if tools:
            raise ValueError('Muse Glimmer currently supports text only')
        kwargs['bos_token'] = '<|begin_of_text|>'
        text = super().render(messages, tools, add_generation_prompt, **kwargs)
        if add_generation_prompt and kwargs.get('enable_thinking') is False:
            text += ANSWER
        return text


class _Parser:
    def __init__(self, thinking):
        self.buf = ''
        self.state = 'between' if thinking else 'content'

    def feed(self, text):
        self.buf += text
        out = []
        while self.buf:
            if self.state == 'between':
                header, sep, rest = self.buf.partition(MESSAGE)
                if not sep:
                    break
                self.state = 'reasoning' if header.endswith(' to=self') else 'content'
                self.buf = rest
                continue
            body, sep, rest = self.buf.partition(END)
            if not sep:
                keep = max(i for i in range(len(END)) if body.endswith(END[:i]))
                body, rest = body[:len(body) - keep], body[len(body) - keep:]
            if body:
                out.append(frontend.Event(self.state, body))
            self.buf = rest
            if not sep:
                break
            self.state = 'between'
        return out

    def finish(self):
        text, self.buf = self.buf, ''
        return [frontend.Event(self.state, text)] if text and self.state != 'between' else []


class MuseGlimmer(Dialect):
    name = 'muse_glimmer'
    stop_texts = ('<|eot|>', '<|end_of_text|>')
    reasoning_close = END
    answer_lead = '<|start|>assistant' + ANSWER
    caps = {**Dialect.caps, 'supports_system_role': True, 'supports_reasoning_effort': True,
            'supports_preserve_reasoning': True}

    def effort_level(self, level):
        return 'high' if level == 'high' else super().effort_level(level)

    def template(self, source):
        return _Template(source)

    def parser(self, thinking, tools, stream_tools=True):
        return _Parser(thinking)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)
