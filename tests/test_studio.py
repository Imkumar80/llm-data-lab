"""The studio, used over HTTP in the way its page uses it."""

import http.client
import io
import json
import sys
import threading
import time
import zipfile

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("yaml")
if sys.version_info < (3, 11):
    pytest.skip("the CEL library needs Python 3.11", allow_module_level=True)

import pyarrow.parquet as pq  # noqa: E402

from llm_data_lab.studio import runs as runs_module  # noqa: E402
from llm_data_lab.studio.runs import StudioError, Workspace, safe_name  # noqa: E402
from llm_data_lab.studio.server import FILES, STATIC, StudioServer  # noqa: E402
from llm_data_lab.trajectories.prepare import prepare_traces  # noqa: E402

EXAMPLE = STATIC.parent / "example.jsonl"
CHECK = {"label_field": "success"}


class Client:
    def __init__(self, server):
        self.server, self.port = server, server.server_port
        self.headers = {
            "Host": f"127.0.0.1:{self.port}", "X-Studio": "1",
            "Cookie": f"{server.cookie}={server.token}",
        }

    def raw(self, method, path, body=None, **changes):
        headers = {**self.headers, **{k.replace("_", "-"): v for k, v in changes.items()}}
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        connection.request(
            method, path, body, {k: v for k, v in headers.items() if v is not None}
        )
        reply = connection.getresponse()
        content = reply.read()
        connection.close()
        return reply, content

    def json(self, method, path, body=None, status=200):
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        reply, content = self.raw(method, path, body)
        assert reply.status == status, content
        return json.loads(content)

    def wait(self, run_id, *stages):
        for _ in range(1000):
            status = self.json("GET", f"/api/runs/{run_id}")
            if status["stage"] in stages:
                return status
            time.sleep(0.02)
        raise AssertionError(status)

    def check(self, name, data, options):
        run = self.json("POST", f"/api/runs?name={name}", data, 201)["id"]
        self.wait(run, "ready")
        self.json("POST", f"/api/runs/{run}/start", options)
        assert self.wait(run, "done", "ready", "failed")["error"] is None
        return run


@pytest.fixture
def studio(tmp_path):
    server = StudioServer(0, Workspace(tmp_path / "work", workers=1))
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield Client(server)
    server.shutdown()
    server.server_close()


@pytest.fixture
def example(studio):
    return studio, studio.check("example.jsonl", EXAMPLE.read_bytes(), CHECK)


def test_two_studios_never_share_a_port(studio, tmp_path):
    with pytest.raises(OSError):
        StudioServer(studio.port, Workspace(tmp_path / "second", workers=1))


# What happened to every record


def test_every_record_has_one_outcome_that_agrees_with_the_audit_report(example):
    studio, run = example
    data = studio.json("GET", f"/api/runs/{run}/overview")
    assert data["outcomes"] == {
        "sft": 7, "pass_unused": 0, "fail_paired": 2, "fail_unused": 1, "broken": 3,
        "server_error": 1, "duplicate": 1, "unlabelled": 1, "stale": 0, "unreadable": 1,
    }
    lines = sum(1 for line in EXAMPLE.read_bytes().splitlines() if line.strip())
    assert sum(data["outcomes"].values()) == data["records"] == lines == 17

    _, content = studio.raw("GET", f"/api/runs/{run}/files/audit_report.json")
    report = json.loads(content)
    kept, outcomes = report["verdicts"]["after_dedup"], data["outcomes"]
    assert outcomes["sft"] + outcomes["pass_unused"] == kept["GENUINE_PASS"]
    assert outcomes["fail_paired"] + outcomes["fail_unused"] == kept["GENUINE_FAIL"]
    assert (outcomes["broken"], outcomes["server_error"], outcomes["unlabelled"]) == (
        kept["VOID"], kept["INFRA"], kept["PENDING"],
    )
    assert outcomes["duplicate"] == report["dedup"]["dropped"]
    assert outcomes["unreadable"] == report["source"]["skipped_records"]["count"]
    rows = {"sft_trl": 0, "dpo_pairs": 0, "catalog": 0}
    for item in report["outputs"].values():
        rows[item["format"]] += item["rows"]
    assert rows["sft_trl"] == outcomes["sft"] and rows["dpo_pairs"] == data["pairs"] == 2


def test_reasons_name_the_message_that_caused_them(example):
    studio, run = example

    def look(outcome):
        found = studio.json("GET", f"/api/runs/{run}/records?outcome={outcome}")["records"]
        return [studio.json("GET", f"/api/runs/{run}/records/{r['number']}") for r in found]

    cut_off, unknown, arguments = look("broken")
    assert "never got a result" in cut_off["reason"]
    assert cut_off["steps"][cut_off["step"]]["calls"][0]["name"] == "get_weather"
    assert "not in the record's tool list" in unknown["reason"]
    assert unknown["steps"][unknown["step"]]["calls"][0]["name"] == "send_money"
    assert not arguments["steps"][arguments["step"]]["calls"][0]["valid"]
    (error,) = look("server_error")
    assert "503" in error["steps"][error["step"]]["content"]
    (duplicate,) = look("duplicate")
    assert [item["number"] for item in duplicate["linked"]] == [1]
    (unreadable,) = look("unreadable")
    assert unreadable["steps"] == [] and unreadable["reason"] == "Invalid JSON."
    assert "different task id" in look("fail_unused")[0]["reason"]


def test_files_have_the_same_rows_as_prepare(example, tmp_path):
    studio, run = example
    prepare_traces(EXAMPLE, tmp_path / "prepared", label_field="success")
    _, content = studio.raw("GET", f"/api/runs/{run}/archive")
    archive = zipfile.ZipFile(io.BytesIO(content))
    names = [n for n in archive.namelist() if n.endswith(".parquet")]
    assert len(names) == 4
    for name in names:
        expected = pq.read_table(tmp_path / "prepared" / name.split("/")[-1])
        assert pq.read_table(io.BytesIO(archive.read(name))).equals(expected)


def test_exported_record_is_shown_as_written(example):
    studio, run = example
    record = studio.json("GET", f"/api/runs/{run}/records/6")
    assert record["outcome"] == "sft" and record["removed_steps"] == 2
    assert [s["trained"] for s in record["steps"] if s["role"] == "assistant"] == [True] * 3
    assert not any(s["trained"] for s in record["steps"] if s["role"] != "assistant")


def test_private_text_is_redacted_everywhere(example):
    studio, run = example
    assert b"asha@example.com" in EXAMPLE.read_bytes()
    for path in ("overview", "records", "records/7", "archive", "records?q=asha"):
        assert b"asha@" not in studio.raw("GET", f"/api/runs/{run}/{path}")[1]
    assert studio.json("GET", f"/api/runs/{run}/overview")["redactions"] == {"EMAIL": 1}


def test_filters_search_and_pages(example):
    studio, run = example

    def find(query):
        found = studio.json("GET", f"/api/runs/{run}/records?{query}")
        return found["total"], [record["number"] for record in found["records"]]

    assert find("q=UMBRELLA") == (1, [10])
    assert find("q=table-3") == (1, [6])
    assert find("q=%22temp_c%22%3A+29") == (1, [17])  # Quotes are escaped inside stored steps.
    assert find("tool=book_table&outcome=sft") == (2, [4, 6])
    assert find("offset=15&limit=5") == (17, [16, 17])
    assert find("q=nothing-like-this") == (0, [])


def test_a_pair_joins_two_runs_of_one_task(example):
    studio, run = example
    pairs = studio.json("GET", f"/api/runs/{run}/pairs")["pairs"]
    assert [(p["chosen"]["number"], p["rejected"]["number"]) for p in pairs] == [(1, 2), (4, 5)]


# Opening files


def test_parquet_and_jsonl_output(studio):
    rows = [json.loads(line) for line in EXAMPLE.read_text(encoding="utf-8").splitlines()[:2]]
    table = pa.table({
        "messages": [json.dumps(row["messages"]) for row in rows],
        "tools": [json.dumps(row["tools"]) for row in rows],
        "resolved": [True, False],
    })
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    run = studio.json("POST", "/api/runs?name=logs.parquet", buffer.getvalue(), 201)["id"]
    fields = studio.wait(run, "ready")["labels"]["fields"]
    assert fields == [{"name": "resolved", "passed": 1, "failed": 1, "suggested": True}]
    options = {"label_field": "resolved", "format": "jsonl"}
    studio.json("POST", f"/api/runs/{run}/start", options)
    studio.wait(run, "done")
    data = studio.json("GET", f"/api/runs/{run}/overview")
    assert data["outcomes"]["sft"] == data["outcomes"]["fail_paired"] == 1
    assert {f["name"].rpartition(".")[2] for f in data["files"]} == {"jsonl", "parquet"}


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("notes.txt", b"hello", "Choose a .jsonl"),
        ("..%2F..%2F.jsonl", b"{}", "Choose a .jsonl"),
        ("fake.parquet", b"PAR1 not really", "not a readable Parquet"),
        ("empty.jsonl", b"\n", "No conversations"),
        ("secret.jsonl", b'{"note": "PRIVATE"}\n', "No conversations"),
        ("qa.jsonl", b'{"instruction": "PRIVATE", "output": "x"}\n', "question-and-answer"),
    ],
)
def test_unusable_files_are_refused_without_quoting_them(studio, name, data, message):
    reply, content = studio.raw("POST", f"/api/runs?name={name}", data)
    body = json.loads(content)
    error = body["error"]
    if reply.status == 201:
        error = studio.wait(body["id"], "failed")["error"]
    assert message in error and "PRIVATE" not in error


def test_an_unknown_label_can_be_corrected(studio):
    run = studio.json("POST", "/api/runs?name=a.jsonl", EXAMPLE.read_bytes(), 201)["id"]
    studio.wait(run, "ready")
    studio.json("POST", f"/api/runs/{run}/start", {"label_field": "missing"})
    status = studio.wait(run, "ready")
    assert "no record has" in status["error"]
    studio.json("POST", f"/api/runs/{run}/start", CHECK)
    assert studio.wait(run, "done")["error"] is None


def test_cancelling_returns_to_the_choice(studio, monkeypatch):
    run = studio.json("POST", "/api/runs?name=a.jsonl", EXAMPLE.read_bytes(), 201)["id"]
    studio.wait(run, "ready")
    real, reached, release = runs_module.curate_catalog, threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        reached.set()
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(runs_module, "curate_catalog", slow)
    studio.json("POST", f"/api/runs/{run}/start", CHECK)
    assert reached.wait(10)
    reply = studio.json("POST", f"/api/runs/{run}/start", CHECK, 400)
    assert "already being processed" in reply["error"]
    studio.json("POST", f"/api/runs/{run}/cancel", {})
    release.set()
    assert studio.wait(run, "ready", "done")["stage"] == "ready"
    studio.json("POST", f"/api/runs/{run}/start", CHECK)
    studio.wait(run, "done")


def test_a_file_that_does_not_fit_on_the_disk_is_refused(studio, monkeypatch):
    usage = type("Usage", (), {"free": 10})
    monkeypatch.setattr(runs_module.shutil, "disk_usage", lambda _: usage)
    error = studio.json("POST", "/api/runs?name=a.jsonl", b"{}", 400)["error"]
    assert "free disk space" in error and "--work-dir" in error
    assert not studio.server.workspace.runs


def test_removing_a_file_deletes_its_copies(example):
    studio, run = example
    folder = studio.server.workspace.runs[run].folder
    assert folder.exists()
    studio.json("DELETE", f"/api/runs/{run}")
    assert not folder.exists()
    assert "no longer open" in studio.json("GET", f"/api/runs/{run}", status=400)["error"]


# Security


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"Cookie": None}, 401),
        ({"Cookie": "studio_1=wrong"}, 401),
        ({"Host": "evil.example"}, 403),
        ({"Host": "evil.example:8765"}, 403),
    ],
)
def test_requests_from_elsewhere_are_refused(example, changes, status):
    studio, run = example
    for path in ("/", "/static/app.js", "/api/runs", f"/api/runs/{run}/records/1"):
        reply, content = studio.raw("GET", path, **changes)
        assert reply.status == status and b"Mysuru" not in content


def test_other_sites_cannot_change_anything(example):
    studio, run = example
    for changes in ({"X_Studio": None}, {"Origin": "http://evil.example"}):
        assert studio.raw("DELETE", f"/api/runs/{run}", **changes)[0].status == 403
        assert studio.raw("POST", "/api/example", b"{}", **changes)[0].status == 403
    reply, _ = studio.raw("GET", "/api/runs", Origin="http://evil.example")
    assert reply.getheader("Access-Control-Allow-Origin") is None
    assert len(studio.server.workspace.runs) == 1


def test_the_token_opens_the_page_once_and_leaves_the_address(studio):
    path = f"/?token={studio.server.token}"
    reply, _ = studio.raw("GET", path, Cookie=None)
    assert reply.status == 303 and reply.getheader("Location") == "/"
    cookie = reply.getheader("Set-Cookie")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert studio.raw("GET", "/?token=wrong", Cookie=None)[0].status == 401
    assert studio.raw("GET", path, Cookie=None, Host="evil.example")[0].status == 403


@pytest.mark.parametrize(
    "path",
    [
        "/static/../server.py", "/static/%2e%2e/server.py", "/static/..%2fserver.py",
        "/static/fonts/../../server.py", "/etc/passwd", "/static//etc/passwd",
        "/api/runs/{run}/files/..%2f..%2fcatalog.parquet",
        "/api/runs/{run}/files/%2e%2e%2fcurate.yaml", "/api/runs/{run}/files/catalog.parquet",
    ],
)
def test_only_listed_files_can_be_read(example, path):
    studio, run = example
    assert studio.raw("GET", path.format(run=run))[0].status in (400, 404)


def test_the_page_may_only_load_its_own_files(studio):
    reply, _ = studio.raw("GET", "/")
    policy = reply.getheader("Content-Security-Policy")
    assert "default-src 'none'" in policy and "unsafe" not in policy and "http" not in policy
    for name, item in FILES.items():
        if name.endswith((".html", ".css", ".js")):
            text = item.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            assert "http://" not in text and "https://" not in text, name
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in script


def test_names_cannot_leave_the_folder():
    assert safe_name("../../etc/logs.jsonl") == "logs.jsonl"
    assert safe_name("C:\\logs\\my run.JSON") == "my run.JSON"
    for name in ("", ".jsonl", "a.exe", "a.jsonl/.."):
        with pytest.raises(StudioError):
            safe_name(name)


# Tokens


@pytest.fixture
def words(tmp_path, monkeypatch):
    """A tokenizer in which every word is one token, and which asks for texts to be cut."""
    tokenizers = pytest.importorskip("tokenizers")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"?": 0}, unk_token="?"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.enable_truncation(2)
    tokenizer.enable_padding(length=50)
    path = tmp_path / "hub" / "models--made--up" / "snapshots" / "1" / "tokenizer.json"
    path.parent.mkdir(parents=True)
    tokenizer.save(str(path))
    return path


def _counted(studio, run):
    for _ in range(1000):
        status = studio.json("GET", f"/api/runs/{run}/tokens")
        if status["stage"] not in ("downloading", "counting"):
            return status
        time.sleep(0.01)
    raise AssertionError(status)


def _length(messages):
    texts = []
    for message in messages:
        texts += [message.get("reasoning_content") or "", message["content"] or ""]
        for call in message.get("tool_calls") or []:
            texts += [call["function"]["name"], call["function"]["arguments"]]
    return sum(len(text.split()) for text in texts)


@pytest.mark.parametrize("file_format", ["parquet", "jsonl"])
def test_tokens_are_counted_in_the_exported_files(studio, words, file_format):
    options = {**CHECK, "format": file_format}
    run = studio.check("a.jsonl", EXAMPLE.read_bytes(), options)
    assert studio.json("GET", f"/api/runs/{run}/tokens") == {"stage": "none"}
    known = studio.json("GET", "/api/tokenizers")
    assert known["saved"] == ["made/up"] and not any(m["saved"] for m in known["popular"])
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "made/up"})
    status = _counted(studio, run)
    result = status["result"]

    folder = studio.server.workspace.get(run).folder / "output"
    rows, pairs = [], []
    for name, item in json.loads((folder / "audit_report.json").read_text())["outputs"].items():
        kind = {"sft_trl": rows, "dpo_pairs": pairs}.get(item["format"])
        if kind is not None and file_format == "parquet":
            kind += pq.read_table(folder / name).to_pylist()
        elif kind is not None:
            for line in (folder / name).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                for message in [m for v in row.values() if isinstance(v, list) for m in v]:
                    for call in message.get("tool_calls", []) if isinstance(message, dict) else []:
                        arguments = call["function"]["arguments"]
                        if not isinstance(arguments, str):
                            call["function"]["arguments"] = json.dumps(arguments)
                kind.append(row)
    lengths = [_length(row["messages"]) + len((row.get("tools") or "").split()) for row in rows]
    trained = [
        _length([m for m, mask in zip(row["messages"], row["loss_masks"], strict=True) if mask])
        for row in rows
    ]
    assert result["conversations"] == len(rows) == 7
    assert result["tokens"] == sum(lengths) == sum(p["tokens"] for p in result["parts"].values())
    assert result["trained"] == sum(trained) == result["parts"]["assistant"]["trained"] + sum(
        result["parts"].get(part, {"trained": 0})["trained"] for part in ("thinking", "calls")
    )
    assert sorted(lengths) == [size for size, count in result["lengths"] for _ in range(count)]
    assert result["spread"]["max"] == max(lengths) == result["longest"][0]["tokens"]
    assert result["pairs"]["count"] == len(pairs) == 2
    for side in ("prompt", "chosen", "rejected"):
        assert result["pairs"]["tokens"][side] == sum(_length(row[side]) for row in pairs)

    # Every count belongs to the right record.
    by_id = {row["trajectory_id"]: size for row, size in zip(rows, lengths, strict=True)}
    for item in result["longest"]:
        record = studio.json("GET", f"/api/runs/{run}/records/{item['number']}")
        assert record["tokens"] == item["tokens"] == by_id[record["id"]]
    reply, content = studio.raw("GET", f"/api/runs/{run}/files/token_report.json")
    assert reply.status == 200 and json.loads(content) == result


def test_a_chosen_tokenizer_file_is_used_and_a_wrong_one_refused(example, words):
    studio, run = example
    assert "not a tokenizer.json" in studio.json(
        "POST", "/api/tokenizers", b'{"a": "PRIVATE"}', 400
    )["error"]
    name = studio.json("POST", "/api/tokenizers", words.read_bytes(), 201)["name"]
    assert name in studio.json("GET", "/api/tokenizers")["saved"]
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": name})
    assert _counted(studio, run)["stage"] == "done"


@pytest.mark.parametrize("name", ["", "../../etc/passwd", "/etc/passwd", "a b", 7, "https://x.org/a/b"])
def test_only_model_names_are_accepted(example, words, name):
    studio, run = example
    reply = studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": name}, 400)
    assert "model" in reply["error"]


@pytest.mark.parametrize(
    "text", ["new/model", " https://huggingface.co/new/model/tree/main ", "hf.co/new/model?x=1"]
)
def test_a_model_that_is_not_here_is_downloaded_once_chosen(example, words, monkeypatch, text):
    hub = pytest.importorskip("huggingface_hub")
    studio, run = example
    asked = []

    def download(name, file):
        asked.append((name, file))
        return str(words)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    assert studio.json("GET", "/api/tokenizers") and asked == []
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": text})
    status = _counted(studio, run)
    assert status["stage"] == "done" and asked == [("new/model", "tokenizer.json")]
    assert status["result"]["tokenizer"]["revision"] == "1"
    # A saved tokenizer is used without asking Hugging Face, however its name is capitalised.
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "Made/Up"})
    assert _counted(studio, run)["name"] == "made/up" and len(asked) == 1


def test_no_connection_is_explained(example, words, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    studio, run = example

    def offline(*_):
        raise hub.errors.LocalEntryNotFoundError("PRIVATE")

    monkeypatch.setattr(hub, "hf_hub_download", offline)
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "new/model"})
    status = _counted(studio, run)
    assert status["stage"] == "failed" and "could not be reached" in status["error"]


def test_stopping_does_not_wait_for_a_download(example, words, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    studio, run = example
    going, finish = threading.Event(), threading.Event()

    def slow(*_):
        going.set()
        finish.wait(10)
        return str(words)

    monkeypatch.setattr(hub, "hf_hub_download", slow)
    assert studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "a/b"})["stage"] == "downloading"
    count = studio.server.workspace.get(run).tokens
    assert going.wait(5)
    assert studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": None}) == {"stage": "none"}
    finish.set()
    count._thread.join(5)
    assert count.stage == "stopped" and not count.report.exists()


def test_checking_again_forgets_the_token_counts(example, words):
    studio, run = example
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "made/up"})
    assert _counted(studio, run)["stage"] == "done"
    studio.json("POST", f"/api/runs/{run}/start", CHECK)
    assert studio.wait(run, "done", "ready", "failed")["error"] is None
    assert studio.json("GET", f"/api/runs/{run}/tokens") == {"stage": "none"}
    studio.raw("GET", f"/api/runs/{run}/files/token_report.json")
    assert studio.raw("GET", f"/api/runs/{run}/files/token_report.json")[0].status == 400


def test_a_count_can_be_stopped(example, words, monkeypatch):
    studio, run = example
    from llm_data_lab.studio import tokens

    going = threading.Event()

    def slow(tokenizer, files, numbers, on_progress):
        going.set()
        while True:
            on_progress(1)
            time.sleep(0.01)

    monkeypatch.setattr(tokens, "count_tokens", slow)
    studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": "made/up"})
    assert going.wait(5)
    assert studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": None}) == {"stage": "none"}
    studio.json("DELETE", f"/api/runs/{run}")
