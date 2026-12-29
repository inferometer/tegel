"""The LFM3 dialect: the model's chat template rendered with the server's Jinja settings, and the reply parsed into
reasoning, answer and calls. Text only: no engine, no pack."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from serve.models import dialect_for
from serve.models.lfm3 import BOS, Lfm3

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "lfm3_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"


def render(messages, tools=None, **kwargs):
    return Lfm3().template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **kwargs)


def parse(text, thinking=True):
    p = Lfm3().parser(thinking=thinking, tools=TOOLS)
    events = p.feed(text) + p.finish()
    return ("".join(e.text for e in events if e.kind == "reasoning"), "".join(e.text for e in events if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])


class Lfm3Dialect(unittest.TestCase):
    def test_the_architecture_selects_it(self):
        self.assertIsInstance(dialect_for("lfm3"), Lfm3)

    def test_the_prompt_opens_with_the_start_token_and_leaves_the_thinking_open(self):
        user = [{"role": "user", "content": "Hi"}]
        self.assertEqual(render(user), BOS + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertTrue(render(user, enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))

    def test_tools_and_a_tool_round(self):
        calls = [{"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}]
        out = render([{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "", "tool_calls": calls},
                      {"role": "tool", "tool_call_id": "1", "content": "Sunny"}], tools=TOOLS)
        self.assertIn('<tools>\n{"name": "get_weather"', out)
        self.assertIn("<think></think>" + CALL + "<|im_end|>\n", out)
        self.assertIn("<tool_response>\nSunny\n</tool_response>", out)

    def test_replies(self):
        self.assertEqual(parse("Let me see.</think>It is sunny."), ("Let me see.", "It is sunny.", []))
        reasoning, content, calls = parse("I need the weather.</think>" + CALL + "\n\n" + CALL)
        self.assertEqual((reasoning, content.strip(), [c[0] for c in calls]), ("I need the weather.", "", ["get_weather"] * 2))


class Tokenizer(unittest.TestCase):
    def test_the_split_is_llama3s(self):
        import tokenizer as T
        self.assertIn("lfm2", T.IGNORE_MERGES)
        self.assertIs(T.PRE_PATTERNS["lfm2"], T.PRE_PATTERNS["glm4"])


class Convert(unittest.TestCase):
    def test_the_turning_pairs_of_the_frequency_factors(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "convert"))
        from arch.lfm3 import full_pairs
        from model_sections import ConvertError
        self.assertEqual(full_pairs([1.0] * 32 + [1e30] * 32), 32)
        self.assertEqual(full_pairs([1.0] * 64), 64)
        for odd in ([2.0] * 64, [1e30] * 64, [1.0, 1e30] * 32):
            with self.assertRaises(ConvertError):
                full_pairs(odd)


if __name__ == "__main__":
    unittest.main()
