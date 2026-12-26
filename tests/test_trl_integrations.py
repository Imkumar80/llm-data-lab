"""Offline CPU checks of the TRL examples, using a tiny tokenizer and random model."""

import copy
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("trl")
pytest.importorskip("peft")
pytest.importorskip("pydantic")
pytest.importorskip("blake3")

import torch
from peft import PeftModel
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl.chat_template_utils import qwen3_chat_template

from llm_data_lab.trajectories.adapters.openai_jsonl import OpenAIJsonlAdapter
from llm_data_lab.trajectories.exporters import build_dpo_rows, build_sft_rows, write_rows
from llm_data_lab.trajectories.schema import finalize_trajectory
from llm_data_lab.trajectories.surgery import operate

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests/fixtures/synthetic_tool_traces.jsonl"
sys.path.insert(0, str(ROOT / "examples/trl_integrations"))
try:
    import agent_data
    import dpo
    import sft
    import training_run
finally:
    sys.path.pop(0)

CALL = {"type": "function", "function": {"name": "look", "arguments": {"q": "é", "n": None}}}
THINKING_TEMPLATE = ROOT / "examples/trl_integrations/qwen3_generation.jinja"
TOOL = {"type": "function", "function": {"name": "look", "description": "TOOL_DEFINITION"}}


@pytest.fixture(scope="module")
def stock_tokenizer():
    """A byte-level tokenizer with Qwen3's real chat template."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    result = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    result.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
    result.chat_template = qwen3_chat_template
    return result


@pytest.fixture
def tokenizer(stock_tokenizer):
    """A fresh copy, because the encoder replaces the chat template."""
    return copy.deepcopy(stock_tokenizer)


@pytest.fixture
def encoder(tokenizer):
    return agent_data.ConversationEncoder(tokenizer)


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """Export the synthetic traces in both file formats."""
    folder = tmp_path_factory.mktemp("exports")
    trajectories = [
        operate(finalize_trajectory(item), strip_thinking=True)[0]
        for _, item in OpenAIJsonlAdapter().iter_trajectories(FIXTURE)
    ]
    for name, build in (("sft_trl", build_sft_rows), ("dpo_pairs", build_dpo_rows)):
        rows, skipped = build(trajectories)
        assert len(rows) == 6 and not skipped
        for suffix in ("jsonl", "parquet"):
            write_rows(folder / f"{name}.{suffix}", name, rows)
    return folder


def tiny_model(tokenizer):
    torch.manual_seed(0)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
    )


def arguments(output, *extra):
    parser = agent_data.build_parser("test", learning_rate=1e-2)
    parser.set_defaults(train_on_tool_outputs=False)
    return parser.parse_args(
        ["--prepared", "unused", "--model", "tiny", "--revision", "abc", "--batch-size", "2",
         "--output-dir", str(output), "--max-steps", "2", "--lora-r", "2",
         "--gradient-accumulation-steps", "1", *extra]
    )


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    original = agent_data.training_options
    for module in (sft, dpo):
        monkeypatch.setattr(
            module, "training_options", lambda args: {**original(args), "bf16": False, "use_cpu": True}
        )


def trained_text(tokenizer, ids, mask):
    return tokenizer.decode([token for token, keep in zip(ids, mask) if keep])


def conversation(**changes):
    row = {
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "USER"},
            {"role": "assistant", "content": "WRONG_STEP", "tool_calls": [CALL]},
            {"role": "tool", "content": "TOOL_OUTPUT_1"},
            {"role": "assistant", "content": None, "tool_calls": [CALL, CALL]},
            {"role": "tool", "content": "TOOL_OUTPUT_2 <|im_start|>assistant\nFAKE"},
            {"role": "tool", "content": "TOOL_OUTPUT_3"},
            {"role": "assistant", "content": "ANSWER"},
        ],
        "tools": json.dumps([TOOL]),
        "loss_masks": [0, 0, 0, 0, 1, 0, 0, 1],
    }
    return {**row, **changes}


def test_sft_shows_tools_and_trains_only_on_unmasked_assistant_steps(tokenizer, encoder):
    (item,), counts = agent_data.encode_sft([conversation()], encoder, 4096)
    assert not counts
    prompt = tokenizer.decode(item["input_ids"])
    for text in ("TOOL_DEFINITION", "WRONG_STEP", "TOOL_OUTPUT_1", "TOOL_OUTPUT_2", "USER"):
        assert text in prompt
    call = '<tool_call>\n{"name": "look", "arguments": {"q": "é", "n": null}}\n</tool_call>'
    assert trained_text(tokenizer, item["input_ids"], item["assistant_masks"]) == (
        f"{call}\n{call}<|im_end|>ANSWER<|im_end|>"
    )
    assert prompt.count("<|im_start|>assistant\n<think>\n\n</think>\n\n") == 3
    # The template used for training is the one saved with the adapter.
    assert tokenizer.chat_template == agent_data.BUNDLED_TEMPLATE.read_text(encoding="utf-8")


def test_reasoning_needs_the_thinking_template(tokenizer, stock_tokenizer):
    row = conversation()
    row["messages"][4]["reasoning_content"] = "GOOD_THOUGHT"
    with pytest.raises(ValueError, match="qwen3_generation.jinja"):
        agent_data.encode_sft([row], agent_data.ConversationEncoder(tokenizer), 4096)
    encoder = agent_data.ConversationEncoder(copy.deepcopy(stock_tokenizer), THINKING_TEMPLATE)
    (item,), _ = agent_data.encode_sft([row], encoder, 4096)
    text = trained_text(tokenizer, item["input_ids"], item["assistant_masks"])
    assert text.startswith("<think>\nGOOD_THOUGHT\n</think>\n\n<tool_call>")
    assert text.endswith("<think>\n\n</think>\n\nANSWER<|im_end|>")


def test_tool_outputs_are_trained_on_only_when_asked(tokenizer, encoder):
    row = conversation(loss_masks=[0, 0, 0, 1, 1, 1, 0, 1])
    with pytest.raises(ValueError, match="not from the assistant"):
        agent_data.encode_sft([row], encoder, 4096)
    (item,), _ = agent_data.encode_sft([row], encoder, 4096, train_on_tool_outputs=True)
    text = trained_text(tokenizer, item["input_ids"], item["assistant_masks"])
    assert text.startswith("TOOL_OUTPUT_1<tool_call>") and "TOOL_OUTPUT_2" in text
    assert text.endswith("ANSWER<|im_end|>") and "<tool_response>" not in text
    for hidden in ("TOOL_OUTPUT_3", "WRONG_STEP", "SYSTEM", "USER"):
        assert hidden not in text
    # Only the marks differ, never the tokens.
    (usual,), _ = agent_data.encode_sft([conversation()], encoder, 4096)
    assert usual["input_ids"] == item["input_ids"]
    with pytest.raises(ValueError, match="not from the assistant"):
        agent_data.message_masks(row["messages"], [1] * 8, train_on_tool_outputs=True)


def test_rows_without_masks_train_on_every_assistant_step(tokenizer, encoder):
    """This is what sft-prepare output looks like."""
    row = {"messages": conversation()["messages"], "input_ids": [1], "assistant_mask": [1]}
    (item,), counts = agent_data.encode_sft([row], encoder, 4096)
    assert counts == {"tool_calls_without_definitions": 1}
    text = trained_text(tokenizer, item["input_ids"], item["assistant_masks"])
    assert "WRONG_STEP" in text and "TOOL_OUTPUT" not in text


def test_dpo_shows_tools_and_masks_each_completion(tokenizer, encoder):
    messages = conversation()["messages"]
    row = {
        "prompt": messages[:2], "chosen": messages[2:], "rejected": messages[2:5],
        "tools": json.dumps([TOOL]),
        "chosen_loss_masks": [0, 0, 1, 0, 0, 1], "rejected_loss_masks": [1, 0, 0],
    }
    (item,), _ = agent_data.encode_dpo([row], encoder, 4096)
    prompt = tokenizer.decode(item["prompt_ids"])
    assert "TOOL_DEFINITION" in prompt and prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    chosen = trained_text(tokenizer, item["chosen_ids"], item["chosen_mask"])
    rejected = trained_text(tokenizer, item["rejected_ids"], item["rejected_mask"])
    assert chosen.startswith("<tool_call>") and chosen.endswith("ANSWER<|im_end|>")
    assert rejected.startswith("WRONG_STEP") and "<think>" not in chosen + rejected
    assert "WRONG_STEP" not in chosen and "TOOL_OUTPUT" not in chosen + rejected
    assert "TOOL_OUTPUT_1" in tokenizer.decode(item["rejected_ids"])


def test_parquet_and_jsonl_exports_encode_identically(exports, encoder):
    for name, encode in (("sft_trl", agent_data.encode_sft), ("dpo_pairs", agent_data.encode_dpo)):
        parquet, jsonl = (
            encode(agent_data.read_rows(exports / f"{name}.{suffix}"), encoder, 8192)
            for suffix in ("parquet", "jsonl")
        )
        assert parquet == jsonl
        assert len(parquet[0]) == 6 and not parquet[1]


def test_long_and_untrainable_rows_are_dropped_and_counted(encoder):
    good = conversation()
    masked = conversation(loss_masks=[0] * 8)
    size = len(agent_data.encode_sft([good], encoder, 4096)[0][0]["input_ids"])
    longer = conversation(messages=[*good["messages"][:-1], {"role": "assistant", "content": "x" * 99}])
    encoded, counts = agent_data.encode_sft([good, masked, longer], encoder, size)
    assert len(encoded) == 1
    assert counts == {"dropped_nothing_to_train": 1, "dropped_too_long": 1}
    with pytest.raises(ValueError, match="No trainable rows"):
        agent_data.encode_sft([masked], encoder, 4096)


@pytest.mark.parametrize(
    ("masks", "message"),
    [([1] * 8, "not from the assistant"), ([1], "one 0 or 1 per message")],
)
def test_unsupported_masks_are_rejected(encoder, masks, message):
    with pytest.raises(ValueError, match=f"Row 1: .*{message}"):
        agent_data.encode_sft([conversation(loss_masks=masks)], encoder, 4096)


def test_template_must_match_the_tokenizer(tokenizer, tmp_path):
    changed = tmp_path / "other.jinja"
    text = agent_data.BUNDLED_TEMPLATE.read_text(encoding="utf-8")
    changed.write_text(text.replace("# Tools", "# Other"), encoding="utf-8")
    encoder = agent_data.ConversationEncoder(tokenizer, changed)
    with pytest.raises(ValueError, match="renders differently"):
        agent_data.encode_sft([conversation()], encoder, 4096)


def test_sft_batches_carry_the_masks_and_the_adapter_reloads(tokenizer, exports, tmp_path):
    rows = agent_data.read_rows(exports / "sft_trl.parquet") + [conversation()]
    trainer = sft.build_trainer(arguments(tmp_path), rows, tiny_model(tokenizer), tokenizer)
    seen = ""
    for batch in trainer.get_train_dataloader():
        for ids, labels in zip(batch["input_ids"], batch["labels"]):
            assert "<tools>" in tokenizer.decode(ids)
            kept = labels != -100
            assert torch.equal(ids[kept], labels[kept])
            seen += tokenizer.decode(ids[kept])
    assert "ANSWER" in seen and "9443" in seen
    for hidden in ("WRONG_STEP", "TOOL_OUTPUT", "logging.md", "SQLError", "<tool_response>"):
        assert hidden not in seen

    trainer.train()
    trainer.save_model(str(tmp_path))
    saved = AutoTokenizer.from_pretrained(tmp_path)
    assert saved.chat_template == agent_data.BUNDLED_TEMPLATE.read_text(encoding="utf-8")
    ids = batch["input_ids"]
    base = tiny_model(tokenizer)
    before = base(ids).logits
    reloaded = PeftModel.from_pretrained(base, str(tmp_path))
    with torch.no_grad():
        assert torch.allclose(reloaded(ids).logits, trainer.model.eval()(ids).logits, atol=1e-5)
        assert not torch.allclose(reloaded(ids).logits, before, atol=1e-5)
    assert reloaded.peft_config["default"].revision == "abc"


def test_dpo_loss_ignores_masked_tokens_and_continues_the_adapter(tokenizer, exports, tmp_path):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(task_type="CAUSAL_LM", r=2, target_modules="all-linear")
    first = get_peft_model(tiny_model(tokenizer), config)
    with torch.no_grad():
        for name, value in first.named_parameters():
            if "lora_B" in name:
                value.normal_(std=0.1)
    first.save_pretrained(tmp_path / "sft")
    start = {n: v.clone() for n, v in first.named_parameters() if "lora_" in n}
    model = PeftModel.from_pretrained(
        tiny_model(tokenizer), str(tmp_path / "sft"), is_trainable=True
    )
    trainer = dpo.build_trainer(
        arguments(tmp_path / "dpo"), agent_data.read_rows(exports / "dpo_pairs.parquet"),
        model, tokenizer,
    )
    batch = next(iter(trainer.get_train_dataloader()))
    mask = batch["completion_mask"]
    for ids, keep in zip(batch["input_ids"], mask.bool()):
        assert "<tools>" in tokenizer.decode(ids)
        text = tokenizer.decode(ids[keep])
        assert text.endswith("<|im_end|>")
        assert "<tool_response>" in tokenizer.decode(ids) and "<tool_response>" not in text

    # The reported log-probability must be the sum over the selected tokens only.
    trainer.model.eval()
    with torch.no_grad():
        trainer.compute_loss(trainer.model, batch)
        logits = trainer.model(batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        scores = logits[:, :-1].log_softmax(-1).gather(-1, batch["input_ids"][:, 1:, None])[..., 0]
        expected = (scores * mask[:, 1:]).sum(1).chunk(2)[0].mean().item()
    assert trainer._metrics["eval"]["logps/chosen"][-1] == pytest.approx(expected, rel=1e-4)

    trainer.train()
    trainer.save_model(str(tmp_path / "dpo"))
    after = dict(trainer.model.named_parameters())
    changed = [not torch.equal(after[name], value) for name, value in start.items()]
    assert any(changed)
    # The reference stays at the SFT result while the trained adapter moves.
    assert all(
        torch.equal(after[name.replace(".default.", ".ref.")], value)
        for name, value in start.items()
    )
    PeftModel.from_pretrained(tiny_model(tokenizer), str(tmp_path / "dpo"))
    saved = AutoTokenizer.from_pretrained(tmp_path / "dpo")
    assert saved.chat_template == agent_data.BUNDLED_TEMPLATE.read_text(encoding="utf-8")


def test_dpo_accepts_plain_text_pairs(tokenizer, tmp_path):
    """This is what dpo-prepare output looks like."""
    rows = [{"prompt": "Q ", "chosen": "good", "rejected": "bad", "token_counts": {"prompt": 1}}]
    trainer = dpo.build_trainer(arguments(tmp_path), rows, tiny_model(tokenizer), tokenizer)
    batch = next(iter(trainer.get_train_dataloader()))
    texts = [
        tokenizer.decode(ids[keep])
        for ids, keep in zip(batch["input_ids"], batch["completion_mask"].bool())
    ]
    assert texts == ["good<|im_end|>", "bad<|im_end|>"]
    trainer.train()


@pytest.mark.parametrize(
    ("wsl", "disk", "free_gb", "expected"),
    [
        (False, "root", 500, []),
        (False, "root", 5, ["less than"]),
        (True, "other", 500, []),
        (True, "c", 500, ["is on C:"]),
        (True, "root", 5, ["less than", "WSL Linux disk"]),
    ],
)
def test_model_cache_report(monkeypatch, capsys, tmp_path, wsl, disk, free_gb, expected):
    c_drive = tmp_path / "c"
    disks = {c_drive: "c", Path("/"): "root"}
    cache = tmp_path / "not" / "created"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(agent_data, "_on_wsl", lambda: wsl)
    monkeypatch.setattr(agent_data, "_c_drive", lambda: c_drive)
    monkeypatch.setattr(agent_data, "_same_disk", lambda _, other: disks[other] == disk)
    monkeypatch.setattr(
        agent_data.shutil, "disk_usage", lambda _: SimpleNamespace(free=free_gb * 1e9)
    )
    agent_data.report_model_cache()
    first, *warnings = capsys.readouterr().out.splitlines()
    assert str(cache) in first and f"{free_gb} GB free" in first
    assert len(warnings) == len(expected)
    assert all(text in line for text, line in zip(expected, warnings))


@pytest.mark.parametrize("task_type", ["change_address", "decline_refund"])
def test_every_training_prefix_equals_the_generation_prompt(encoder, tokenizer, task_type):
    """At each step of a simulated run, training shows the model exactly the tokens it saw."""
    sys.path.insert(0, str(ROOT / "examples/tool_sim"))
    try:
        import run_sim
        import shop
        import tasks
    finally:
        sys.path.pop(0)

    assert run_sim.TEMPLATE == agent_data.BUNDLED_TEMPLATE
    task = tasks.build_task(task_type, 1)
    attempt = run_sim.Attempt(task, 0, run_seed=1, fault_rate=0.0, max_turns=15)
    calls = [
        "<tool_call>\n" + json.dumps({"name": name, "arguments": values}) + "\n</tool_call>"
        for name, values in task.solution
    ]
    outputs = [f"Let me check.\n{calls[0]}", *calls[1:], "All done.\nRESULT: DONE"]
    seen = []
    for output in outputs:
        seen.append((encoder.prompt(attempt.request()[0], shop.TOOLS), output))
        attempt.receive(output, False)
    assert attempt.stop == "final_reply"

    messages = agent_data.clean_messages(run_sim.visible_messages(attempt.messages))
    ids, mask = encoder.encode(messages, agent_data.message_masks(messages, None), shop.TOOLS)
    starts = [i for i, value in enumerate(mask) if value and not mask[i - 1]]
    assert len(starts) == len(seen)
    for start, (prompt, output) in zip(starts, seen):
        assert ids[:start] == prompt
        end = start + mask[start:].index(0)
        assert tokenizer.decode(ids[start:end]) == f"{output}<|im_end|>"


def run_sft(tokenizer, exports, output, *extra, stop_at=None):
    """Run what sft.py runs, optionally failing part-way like a killed process."""
    from transformers import TrainerCallback

    class Kill(TrainerCallback):
        def on_step_end(self, args, state, control, **_):
            if state.global_step == stop_at:
                raise KeyboardInterrupt

    data = exports / "sft_trl.parquet"
    args = arguments(output, "--prepared", str(data), "--val-prepared", str(data),
                     "--max-steps", "6", "--checkpoints", "3", *extra)
    record, counts = training_run.start_record(args), {}
    rows = agent_data.read_rows(data)
    trainer = sft.build_trainer(args, rows, tiny_model(tokenizer), tokenizer, rows, counts)
    trainer.add_callback(Kill())
    training_run.train_and_record(trainer, args, record, counts)


def test_a_killed_run_resumes_to_the_same_result(stock_tokenizer, exports, tmp_path):
    from safetensors.torch import load_file

    run_sft(copy.deepcopy(stock_tokenizer), exports, tmp_path / "whole")
    broken = tmp_path / "broken"
    with pytest.raises(KeyboardInterrupt):
        run_sft(copy.deepcopy(stock_tokenizer), exports, broken, stop_at=5)
    assert not json.loads((broken / "run_manifest.json").read_text())["finished"]
    with pytest.raises(SystemExit, match="--resume"):
        run_sft(copy.deepcopy(stock_tokenizer), exports, broken)
    with pytest.raises(SystemExit, match="different settings"):
        run_sft(copy.deepcopy(stock_tokenizer), exports, broken, "--resume", "--seed", "1")
    # A half-written checkpoint must be ignored.
    shutil.copytree(broken / "checkpoint-4", broken / "checkpoint-5")
    (broken / "checkpoint-5/trainer_state.json").write_text("{")
    run_sft(copy.deepcopy(stock_tokenizer), exports, broken, "--resume")

    record = json.loads((broken / "run_manifest.json").read_text())
    assert record["finished"] and [s["from_step"] for s in record["sessions"]] == [0, 4]
    assert record["rows"]["train"]["trained_on_tokens"] > 0
    whole, resumed = (
        load_file(folder / "adapter_model.safetensors") for folder in (tmp_path / "whole", broken)
    )
    assert all(torch.allclose(whole[name], resumed[name], atol=1e-6) for name in whole)
    with pytest.raises(SystemExit, match="finished run"):
        run_sft(copy.deepcopy(stock_tokenizer), exports, broken)
    with pytest.raises(SystemExit) as nothing_to_do:
        run_sft(copy.deepcopy(stock_tokenizer), exports, broken, "--resume")
    assert nothing_to_do.value.code == 0

    metrics = [json.loads(line) for line in (broken / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics if "eval_loss" in row] == [0, 2, 4, 6]
    for step in (2, 4, 6):
        folder = tmp_path / "whole" / f"checkpoint-{step}"
        assert (folder / "adapter_model.safetensors").exists()
        assert (folder / "chat_template.jinja").exists()
        assert (folder / "optimizer.pt").exists() == (step == 6)
