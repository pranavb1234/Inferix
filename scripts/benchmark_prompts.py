"""Run a repeatable sequence of text prompts against a running Inferix server."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROMPTS = (
    (16, "What is the capital of Japan? Answer with the city name only."),
    (24, "What is 17 times 6? Show one line of arithmetic."),
    (32, "Translate 'The train leaves at noon' into Spanish."),
    (48, "Explain what an inference engine does in two sentences."),
    (64, "Give three tips for keeping a small indoor plant healthy."),
    (96, "Explain why the Moon looks different across a month to a curious child."),
    (128, "Draft a friendly email asking to move a Friday meeting to Monday."),
    (16, "Sort these numbers from smallest to largest: 9, -3, 7, 0, 2."),
    (24, "Which word is the odd one out: robin, sparrow, oak, pigeon? Explain briefly."),
    (32, "Return a JSON object with two keys: city set to Paris and country set to France."),
    (48, "Write a Python function that returns the largest of three integers."),
    (64, "Compare a list and a tuple in Python, and give one use for each."),
    (96, "Write a short story about a robot that learns to make tea."),
    (128, "Give a beginner a five-step plan for preparing for a first 5 km run."),
    (32, "Extract the order number and delivery day: Order A-914 will arrive on Thursday."),
    (48, "Rewrite this sentence to sound polite: Send me the report now."),
    (64, "Compare solar and wind power in one short paragraph."),
    (96, "Explain the difference between a cache hit and a cache miss with an analogy."),
    (128, "Suggest a one-day itinerary for a rainy day with no car and a small budget."),
    (24, "Maya has 12 pencils, gives away 5, and buys 3. How many does she have now?"),
    (
        48,
        "Summarize in one sentence: The library will close on Tuesday for repairs. "
        "The book drop will stay open, and all items due on Tuesday will be extended "
        "to Thursday. The library reopens Wednesday at its usual time.",
    ),
    (
        64,
        "A bakery sold 14 loaves Monday, 21 Tuesday, 18 Wednesday, and 9 Thursday. "
        "Friday was closed. Which open day sold the most, and what was the weekly total?",
    ),
    (
        96,
        "A team can ship on Friday if review ends Wednesday and tests pass Thursday. "
        "Review ended on time, but tests failed. The next test slot is Monday, and "
        "releases happen on weekdays. Draft a short update about the delay.",
    ),
    (
        128,
        "A cafe has two staff on weekday mornings and gets a line from 8 to 9. "
        "Most orders are coffee, but breakfast sandwiches take longer. The owner "
        "cannot hire anyone or buy equipment this month. Suggest three changes the "
        "cafe could test, and explain how to measure whether each one helps.",
    ),
    (
        192,
        "A small inference service sees short chat requests mixed with long "
        "document summaries. During lunch, latency rises and some users close "
        "their browser before any text appears. The service runs on one machine. "
        "Propose an experiment to determine whether the problem is queue wait, "
        "prompt processing, or token generation. Name the metrics you would collect "
        "and explain what pattern would point to each cause.",
    ),
)


def read_stream(response, start: float) -> tuple:
    chunks = []
    first_text = None
    final = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            if final is None or "usage" not in final:
                raise ValueError("Stream returned no token usage; use the batched backend")
            return final, "".join(chunks), first_text
        event = json.loads(payload)
        if "error" in event:
            raise ValueError(event["error"]["message"])
        choice = event["choices"][0]
        text = choice["delta"].get("content")
        if text:
            if first_text is None:
                first_text = round((perf_counter() - start) * 1000, 3)
            chunks.append(text)
        if choice["finish_reason"] is not None:
            final = event
    raise ValueError("Stream ended without [DONE]")


SHARED_PREFIX = (
    "Act as a patient technical tutor. Start each answer with the main point. "
    "Use simple language and concrete examples where they help. "
    "If the question asks for a specific format, follow that format. "
)


def send_prompt(
    url: str, prompt: str, max_tokens: int, timeout: float, stream=False, shared_prefix_repeats=0
) -> dict:
    messages = []
    if shared_prefix_repeats:
        messages.append({"role": "system", "content": SHARED_PREFIX * shared_prefix_repeats})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    request = Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    start = perf_counter()
    with urlopen(request, timeout=timeout) as response:
        if stream:
            body, text, first_text = read_stream(response, start)
        else:
            body = json.loads(response.read())
            text = body["choices"][0]["message"]["content"]
            first_text = None
        latency_ms = (perf_counter() - start) * 1000
        request_id = response.headers.get("X-Request-ID")
    choice = body["choices"][0]
    return {
        "request_id": request_id,
        "model": body["model"],
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": payload["temperature"],
        "client_latency_ms": round(latency_ms, 3),
        "usage": body["usage"],
        "finish_reason": choice["finish_reason"],
        "text": text,
        "stream": stream,
        "first_text_ms": first_text,
        "shared_prefix_repeats": shared_prefix_repeats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--count", type=int, default=len(PROMPTS), help=f"Number of prompts (1–{len(PROMPTS)})."
    )
    parser.add_argument("--timeout", type=float, default=180, help="Socket timeout in seconds.")
    parser.add_argument("--output", type=Path, default=Path("metrics/prompt-baseline.jsonl"))
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum requests in flight.")
    parser.add_argument("--baseline", type=Path, help="Compare with a previous client report.")
    parser.add_argument("--stream", action="store_true", help="Measure batched SSE and first text.")
    parser.add_argument(
        "--shared-prefix-repeats", type=int, default=0, help="Repeat a shared system prompt."
    )
    parser.add_argument(
        "--mixed-prefill", action="store_true", help="Make every third prompt long."
    )
    parser.add_argument(
        "--warmup-batches", type=int, default=0, help="Extra concurrent warm-up rounds."
    )
    args = parser.parse_args()
    if not 1 <= args.count <= len(PROMPTS):
        parser.error(f"--count must be between 1 and {len(PROMPTS)}")
    if args.timeout <= 0 or args.concurrency < 1:
        parser.error("--timeout and --concurrency must be positive")
    if args.warmup_batches < 0:
        parser.error("--warmup-batches must be non-negative")
    if not 0 <= args.shared_prefix_repeats <= 64:
        parser.error("--shared-prefix-repeats must be between 0 and 64")
    if args.mixed_prefill and (not args.shared_prefix_repeats or args.count < 2):
        parser.error("--mixed-prefill requires a shared prefix and at least two prompts")
    workload = [
        (limit, prompt, args.shared_prefix_repeats if not args.mixed_prefill or i % 3 == 0 else 0)
        for i, (limit, prompt) in enumerate(PROMPTS[: args.count])
    ]
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    rows = []
    try:
        baseline = []
        if args.baseline:
            baseline = [
                json.loads(line) for line in args.baseline.read_text().splitlines() if line.strip()
            ]
            baseline_workload = [
                (row["max_tokens"], row["prompt"], row.get("shared_prefix_repeats", 0))
                for row in baseline
            ]
            if workload != baseline_workload or any(
                row.get("concurrency", 1) != args.concurrency
                or row.get("warmup_batches", 0) != args.warmup_batches
                or row["temperature"] != 0
                for row in baseline
            ):
                parser.error("Baseline must match prompts, prefix, sampling, concurrency, warm-up")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            print("Warming up the model (excluded from the client report)...", flush=True)
            warmup = send_prompt(url, "Reply with the word ready.", 8, args.timeout, args.stream)
            if any(row["model"] != warmup["model"] for row in baseline):
                parser.error("Baseline used a different model")
            def measure(case):
                max_tokens, prompt, repeats = case
                row = send_prompt(url, prompt, max_tokens, args.timeout, args.stream, repeats)
                if args.mixed_prefill:
                    row["prompt_group"] = "long" if repeats else "short"
                row["elapsed_ms"] = (perf_counter() - start) * 1000
                row["concurrency"] = args.concurrency
                row["warmup_batches"] = args.warmup_batches
                return row

            with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
                for _ in range(args.warmup_batches):
                    warmups = [
                        workers.submit(
                            send_prompt, url, PROMPTS[5][1], 32, args.timeout, args.stream
                        )
                        for _ in range(args.concurrency)
                    ]
                    for future in warmups:
                        future.result()
                start = perf_counter()
                for index, row in enumerate(workers.map(measure, workload), start=1):
                    row["case"] = index
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                    rows.append(row)
                    usage = row["usage"]
                    print(
                        f"{index}/{args.count}: {usage['prompt_tokens']} input, "
                        f"{usage['completion_tokens']}/{row['max_tokens']} output tokens, "
                        f"{row['client_latency_ms']:.0f} ms ({row['finish_reason']})",
                        flush=True,
                    )
    except FileExistsError:
        parser.exit(1, f"{args.output} already exists. Choose another --output path.\n")
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        parser.exit(
            1, f"Request failed after {len(rows)} measured cases: HTTP {error.code}: {detail}\n"
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"Benchmark stopped after {len(rows)} measured cases: {error}\n")
    def summarize(report):
        latency = median(row["client_latency_ms"] for row in report)
        duration = (
            max(row["elapsed_ms"] for row in report)
            if "elapsed_ms" in report[0]
            else sum(row["client_latency_ms"] for row in report)
        )
        tokens = sum(row["usage"]["completion_tokens"] for row in report)
        rate = tokens * 1000 / duration
        return f"median {latency:.1f} ms, {rate:.2f} output tokens/s ({tokens} tokens)"

    if baseline:
        print(f"Baseline: {summarize(baseline)}")
        exact = sum(old["text"] == new["text"] for old, new in zip(baseline, rows))
        print(f"Exact text matches: {exact}/{len(rows)}")
    print(f"Current:  {summarize(rows)}")
    first_text_times = [row["first_text_ms"] for row in rows if row["first_text_ms"] is not None]
    if first_text_times:
        print(f"Median time to first text: {median(first_text_times):.1f} ms")
    if args.mixed_prefill and args.stream:
        for label, report in (("Baseline", baseline), ("Current", rows)):
            for group in ("short", "long"):
                times = [
                    row["first_text_ms"] for row in report
                    if bool(row.get("shared_prefix_repeats")) == (group == "long")
                    and row["first_text_ms"] is not None
                ]
                if times:
                    print(f"{label} {group} prompts: {median(times):.1f} ms to first text")
    if args.shared_prefix_repeats:
        cached = [
            row["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) for row in rows
        ]
        hits = sum(n > 0 for n in cached)
        print(f"Reused {sum(cached)} prompt tokens across {hits}/{len(rows)} requests")
    print(f"Saved {len(rows)} measured requests to {args.output}")


if __name__ == "__main__":
    main()
