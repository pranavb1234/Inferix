"""Run paired local HTTP benchmarks in fresh servers."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import torch
import uvicorn

from inferix.config import ServerConfig
from inferix.server.app import create_app

sys.path.insert(0, str(Path.cwd() / "scripts"))
from benchmark_prompts import send_prompt

CASES = [
    ("short", 16, "What is 17 times 6? Show one line of arithmetic."),
    ("long", 24, """A neighborhood library plans a pilot for weekend opening. Draft a two-sentence
summary for the board that names the schedule, the budget limit, and how the pilot will be judged.

The branch currently closes at 5 p.m. on Friday and reopens Monday at 10 a.m. Its reading room
has 34 seats, and the meeting room has a separate entrance. The board received a petition from
students who need a quiet place to study before exams. Parents also asked for Saturday hours
because the weekday story session overlaps with work. Staff counted 44 visitors during an
informal Saturday book sale, but they did not record how long people stayed. The branch manager
proposes opening the reading room and the front desk from 10 a.m. to 2 p.m. on six consecutive
Saturdays in May and June. The meeting room will stay closed. Two staff members would cover each
shift, and the branch would move an existing volunteer shift to Saturday. The board set a total
spending limit of $1,800 for the full pilot, including extra staff hours and cleaning. Donations
will be tracked separately and are excluded from the spending calculation. The manager will count
visits using a clicker and ask departing visitors to fill in a one-question anonymous survey.
The board will judge the pilot on whether the average Saturday draws at least 30 visitors and
whether at least three quarters of survey respondents say the Saturday hours helped them. Staff
will present totals and explain missing survey responses at the July meeting. The board can
extend the hours, change them, or stop the pilot after reviewing the report. Staff will post the
schedule on the front door and the library website so visitors can check it before traveling."""),
    ("short", 20, "Translate 'The train leaves at noon' into Spanish."),
    ("short", 24, "Write a polite one-sentence reminder to send an overdue invoice."),
    ("long", 28, """Read these release notes and write a short update for customers explaining the
delay and what they should do now.

The reporting team planned to launch a new export format Friday at 11 a.m. The existing export
will remain available in both the dashboard and the API during the rollout. The new option adds
a column for each invoice's local time zone. Accounting teams have asked for this column since
their month-end totals use local dates, while engineering stores timestamps in UTC. The change
does not alter the invoice values or the account permissions. Product review finished on
Wednesday. On Thursday the QA team found that some files omit the time zone when a record has
an older address field. The issue affected six of forty test records. Engineering reproduced
the problem with a copy of the test fixtures and narrowed it down to the way the exporter
looks up archived addresses. The fix is under review, and the next full test slot is Monday.
A candidate must pass both the archived-address cases and the current export regression suite.
The release manager will pick a new launch time after QA signs off. Customer support is advised
to keep sharing the existing CSV instructions and to avoid asking customers to change any
settings. Customers who already scheduled a Friday export can leave that schedule in place.
The rollout has no impact on billing schedules or reports previously downloaded. A status
update will be posted Monday afternoon even if the tests still have outstanding failures.
The early access group will get a separate email after the release manager confirms the
new rollout window. Any report showing an incorrect invoice total should still be reported
through the usual support channel."""),
    ("short", 20, "Sort these numbers from smallest to largest: 9, -3, 7, 0, 2."),
    ("long", 24, """Read the following handover and give a compact answer naming the best test
to run first, its owner, and how success will be measured.

A cafe has two people working weekday mornings. It gets a line from 8 to 9, and the line
usually reaches the door by 8:25. Most orders are drip coffee, but one in four includes
a breakfast sandwich. Each sandwich takes four minutes in the existing oven. The owner
has no money for new equipment this month and cannot add staff. This week, staff measured
the time from joining the line to paying at the till. The median was seven minutes,
and 20 percent of customers took over ten minutes. The point of sale also shows that most
coffee-only orders take less than a minute to serve after payment. Priya suggests putting
the simple coffee orders in a separate numbered queue. Alex suggests preparing more
sandwich ingredients the night before. The health inspector confirmed that ingredients
may be portioned ahead but must be stored separately at the existing temperature. The
store manager wants a test that can be reversed the same morning if it causes confusion.
She assigned Priya to use the existing numbered cards for a coffee-only pickup test on
Tuesday and asked Alex to record the same wait-time measurement used last week. On
Wednesday the team will return to the normal process to check whether foot traffic
changed. The test succeeds if the median wait falls below six minutes and the proportion
waiting more than ten minutes does not rise. Staff will also record orders that have
to be remade. The ingredient preparation idea will be considered after the results of
this test, provided the logs show sandwich handoff is the main source of delay."""),
    ("short", 24, "Explain what a cache hit is in one sentence."),
]


def run(mode, concurrency, output):
    app = create_app(ServerConfig(
        model_impl="native", device="mps", dtype="float16", batch_size=4,
        kv_cache="paged", kv_attention="metal-direct" if mode == "direct" else "dense",
    ))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Server exited during startup")
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        url = base + "/v1/chat/completions"
        send_prompt(url, "Say hello.", 5, 180, True)
        with ThreadPoolExecutor(max_workers=concurrency) as workers:
            warms = [workers.submit(send_prompt, url, "What is a cache?", 8, 180, True)
                     for _ in range(concurrency)]
            for warm in warms:
                warm.result()

            stop = threading.Event()
            sampled = []

            def sample():
                while not stop.is_set():
                    sampled.append((
                        torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory(),
                    ))
                    stop.wait(0.05)

            monitor = threading.Thread(target=sample)
            monitor.start()
            start = time.perf_counter()

            def measure(case):
                group, limit, prompt = case
                row = send_prompt(url, prompt, limit, 180, True)
                return {**row, "prompt_group": group}

            try:
                rows = []
                for row in workers.map(measure, CASES):
                    rows.append(row)
                    print(f"{len(rows)}/8 {row['usage']['prompt_tokens']} input tokens", flush=True)
                wall = time.perf_counter() - start
            finally:
                stop.set()
                monitor.join()
        with urlopen(base + "/v1/metrics") as response:
            metrics = json.load(response)
        report = {
            "mode": mode, "concurrency": concurrency, "wall_seconds": wall,
            "output_tokens_s": sum(r["usage"]["completion_tokens"] for r in rows) / wall,
            "mps_peak_sampled_tensor_bytes": max(x[0] for x in sampled),
            "mps_peak_sampled_driver_bytes": max(x[1] for x in sampled),
            "mps_sample_count": len(sampled), "metrics": metrics, "rows": rows,
        }
        with output.open("x") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        print(f"{output.name} {report['output_tokens_s']:.2f} tok/s", flush=True)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["copy", "direct"])
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode:
        run(args.mode, args.concurrency, args.output)
        return
    plans = [
        [(1, "copy"), (1, "direct"), (4, "direct"), (4, "copy")],
        [(4, "copy"), (4, "direct"), (1, "direct"), (1, "copy")],
    ]
    for repeat, plan in enumerate(plans, 1):
        for concurrency, mode in plan:
            output = Path(__file__).parent / f"r{repeat}-c{concurrency}-{mode}.json"
            if output.exists():
                continue
            subprocess.run([
                sys.executable, __file__, "--mode", mode, "--concurrency", str(concurrency),
                "--output", str(output),
            ], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})


if __name__ == "__main__":
    main()
