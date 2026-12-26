#!/usr/bin/env python3
"""Does a model pick the right tool?  Only the first reply counts; no tool is run.

    make shared
    python3 eval/run.py models/Qwen_Qwen3-0.6B-Q4_K_M.gguf --think 0 60
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import cmol  # noqa: E402


def matches(got, want):
    """Free text has to contain the expected words; everything else is exact."""
    if set(got) != set(want):
        return False
    return all(want[k].lower() in got[k].lower() if k == "item" and isinstance(got[k], str)
               else type(got[k]) is type(want[k]) and got[k] == want[k] for k in want)


def judge(calls, expect, tools):
    if expect is None:
        if not calls:
            return "ok"
        return "harmless call" if all(tools.get(c.get("name")) for c in calls) else "UNWANTED ACTION"
    if not calls:
        return "no call"
    if len(calls) > 1:
        return "several calls"
    call = calls[0]
    if call.get("name") != expect["name"]:
        return "wrong tool"
    args = call.get("arguments")
    return "ok" if isinstance(args, dict) and matches(args, expect["arguments"]) else "wrong arguments"


def parse(text):
    try:
        call = json.loads(text)
        return call if isinstance(call, dict) else {"name": None, "raw": text}
    except ValueError:
        return {"name": None, "raw": text}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--suite", default=str(ROOT / "eval" / "home.json"))
    ap.add_argument("--tools", help="take the system prompt and tools from this suite instead")
    ap.add_argument("--format", help="JSON file with changes to the chat format, e.g. {\"tools_open\": \"...\"}")
    ap.add_argument("--grammar", action="store_true", help="only allow calls that fit the tools' schemas")
    ap.add_argument("--think", type=int, nargs="+", default=[60], help="thinking limits to try; -1 = none")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("-v", "--verbose", action="store_true", help="show every case, not only the wrong ones")
    a = ap.parse_args()

    suite = json.loads(Path(a.suite).read_text(encoding="utf-8"))
    if a.tools:
        other = json.loads(Path(a.tools).read_text(encoding="utf-8"))
        suite["system"], suite["tools"] = other["system"], other["tools"]
    reads = {t["schema"]["function"]["name"]: t["reads"] for t in suite["tools"]}
    changes = json.loads(Path(a.format).read_text(encoding="utf-8")) if a.format else None
    model = cmol.Model(a.model)
    chat = model.chat(suite["system"], [t["schema"] for t in suite["tools"]],
                      temperature=0.0, max_tokens=a.max_tokens, format=changes,
                      call_grammar=cmol.call_grammar([t["schema"] for t in suite["tools"]]) if a.grammar else None)
    start = chat.mark()
    summary = []
    for think in a.think:
        chat.think_limit(think)
        results, tokens, t0 = Counter(), 0, time.time()
        print(f"\n== thinking limit {think}")
        for case in suite["cases"]:
            calls, text = [], ""
            for kind, piece in chat.send(case["say"]):
                if kind == cmol.CALL:
                    calls.append(parse(piece))
                elif kind == cmol.TEXT:
                    text += piece
            tokens += chat.tokens
            chat.rewind(start)
            verdict = judge(calls, case["expect"], reads)
            results[case["kind"], verdict] += 1
            if verdict != "ok" or a.verbose:
                got = "; ".join(json.dumps(c, ensure_ascii=False) for c in calls) or repr(text.strip()[:90])
                print(f"{verdict:16} {case['say']}\n{'':16} -> {got}", flush=True)
        n = len(suite["cases"])
        kinds = list(dict.fromkeys(c["kind"] for c in suite["cases"]))
        summary.append((think, " ".join(
            f"{k} {results[k, 'ok']}/{sum(v for (kk, _), v in results.items() if kk == k)}" for k in kinds),
            sum(v for (_, r), v in results.items() if r == "ok"), n,
            sum(v for (_, r), v in results.items() if r == "UNWANTED ACTION"), tokens / n, (time.time() - t0) / n))
    print(f"\n{Path(a.model).name}")
    for think, per, ok, n, bad, tok, sec in summary:
        print(f"think {think:4}: {ok}/{n} right ({per}), {bad} unwanted actions, {tok:.0f} tokens and {sec:.1f} s each")
    chat.close()
    model.close()


if __name__ == "__main__":
    main()
