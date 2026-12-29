"""The LFM3 dialect: the model's Jinja chat template, ChatML `<|im_start|>` turns closed by `<|im_end|>`, thinking between
`<think>` and `</think>` without newlines around it, and the `<tool_call><function=...>` calls the Qwen family writes."""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.util.text import IM_END

BOS = "<|startoftext|>"                 # the template's bos_token: the prompt opens with it


class Lfm3(Qwen):
    name = "lfm3"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""                    # thinking is on or off
    call_newlines = 0                   # the template writes a call right behind the thinking
    video_pad = ""
    video_marker = ""
    late_system = True                  # the template writes any role's turn
    # chat template: tools and several calls per turn, a leading system turn, and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        return _Renderer(source)


class _Renderer(frontend.ChatTemplate):
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS, **kwargs)
