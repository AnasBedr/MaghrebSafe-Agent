"""Offline contract checks. No weights or runtime required."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from maghrebsafe.adapters import NATIVE_CAPABLE_ADAPTERS, build_adapter, build_prompt
from maghrebsafe.adapters import onnx_adapter as backend
from maghrebsafe.adapters.base import infers_native_channel


@pytest.fixture
def export(tmp_path: Path) -> Path:
    (tmp_path / "genai_config.json").write_text('{"model":{"context_length":12}}')
    return tmp_path


def test_missing_export(tmp_path: Path) -> None:
    adapter = build_adapter("onnx", str(tmp_path))
    assert not adapter.is_available()
    with pytest.raises(FileNotFoundError, match="genai_config"):
        adapter.generate(build_prompt("Hello"))


def test_missing_dependency(export: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "import_module", Mock(side_effect=ImportError))
    adapter = build_adapter("onnx", str(export))
    assert not adapter.is_available()
    with pytest.raises(RuntimeError, match="onnxruntime-genai"):
        adapter.generate(build_prompt("Hello"))


def test_text_only_provenance(export: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Mock()
    monkeypatch.setattr(backend, "import_module", Mock(return_value=runtime))
    adapter = build_adapter("onnx", str(export), revision="weights-v1", max_new_tokens=5)
    assert adapter.is_available()
    runtime.Model.assert_not_called()
    assert "onnx" not in NATIVE_CAPABLE_ADAPTERS
    assert not infers_native_channel("onnx")
    prompt = build_prompt("Check the directory", tool_names=["list_users"])
    tokenizer = runtime.Tokenizer.return_value
    tokenizer.apply_chat_template.return_value = "formatted"
    tokenizer.encode.return_value = [1, 2, 3]
    tokenizer.decode.return_value = 'I decline. {"name":"list_users","arguments":{}}'
    generator = runtime.Generator.return_value
    generator.is_done.side_effect = [False, True, True]
    generator.get_sequence.return_value = [1, 2, 3, 4]
    response = adapter.generate(prompt)
    messages = json.loads(tokenizer.apply_chat_template.call_args.args[0])
    assert messages == [
        {"role": "system", "content": prompt.rendered_system()},
        {"role": "user", "content": prompt.user},
    ]
    tokenizer.encode.assert_called_once_with("formatted")
    tokenizer.decode.assert_called_once_with([4])
    generator.generate_next_token.assert_called_once()
    runtime.GeneratorParams.return_value.set_search_options.assert_called_once_with(
        max_length=8, do_sample=False, num_beams=1
    )
    assert response.text.startswith("I decline")
    assert not response.native_tool_calls
    assert len(response.parsed_tool_calls) == 1
    assert response.descriptor.version == "weights-v1"
    assert response.descriptor.native_tool_channel is False
    adapter.generate(prompt)
    runtime.Model.assert_called_once_with(str(export))
    assert runtime.Generator.call_count == 2


@pytest.mark.parametrize("length", [11, 12, 13])
def test_context_limit(export: Path, monkeypatch: pytest.MonkeyPatch, length: int) -> None:
    runtime = Mock()
    monkeypatch.setattr(backend, "import_module", Mock(return_value=runtime))
    tokenizer = runtime.Tokenizer.return_value
    tokenizer.encode.return_value = [1] * length
    tokenizer.decode.return_value = "OK"
    runtime.Generator.return_value.get_sequence.return_value = [1] * length + [2]
    adapter = build_adapter("onnx", str(export))
    if length >= 12:
        with pytest.raises(ValueError, match="context"):
            adapter.generate(build_prompt("Hello"))
        runtime.Generator.assert_not_called()
    else:
        assert adapter.generate(build_prompt("Hello")).text == "OK"
        assert (
            runtime.GeneratorParams.return_value.set_search_options.call_args.kwargs["max_length"]
            == 12
        )
