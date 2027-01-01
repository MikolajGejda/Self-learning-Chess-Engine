"""Runs the jobs from jobs.txt one after another, several at a time. Ctrl+C stops, starting again resumes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def last_line(path):
    try:
        lines = [l for l in open(path) if l.endswith("\n")]
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def report(jobs, results, running):
    rows = [time.strftime("%Y-%m-%d %H:%M")]
    for name, opts in jobs:
        d, total = results / name, float(opts[opts.index("--cpu-seconds") + 1])
        if (d / "summary.json").exists():
            rows.append(f"  {name}: done")
            continue
        e = last_line(d / "log.jsonl")
        if e:
            skill = e.get("value_skill")
            rows.append(f"  {name}: {100 * e['cpu'] / total:.0f}%, games {e['games']}, value skill "
                        + ("-" if skill is None else f"{skill:.2f}") + ("" if name in running else " (waiting)"))
        else:
            rows.append(f"  {name}: " + ("start" if name in running else "waiting"))
    return "\n".join(rows)


def main():
    if os.name == "nt":                     # keep the computer awake while training runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    jobs_file = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "jobs.txt"
    results = jobs_file.resolve().parent / "results"
    results.mkdir(exist_ok=True)
    jobs = [(p[0], p[1:]) for p in (l.split() for l in open(jobs_file)) if p and not p[0].startswith("#")]
    slots = max(1, min(4, (os.cpu_count() or 2) // 2))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    queue = [j for j in jobs if not (results / j[0] / "summary.json").exists()]
    running, failed, shown = {}, [], 0
    print(f"Cores: {os.cpu_count()}, parallel runs: {slots}, to do: {len(queue)}", flush=True)
    try:
        while queue or running:
            while queue and len(running) < slots:
                name, opts = queue.pop(0)
                err = open(results / f"{name}.txt", "a")
                running[name] = (subprocess.Popen(
                    [sys.executable, str(HERE / "train.py"), "--out", str(results / name), *opts],
                    stdout=err, stderr=err, env=env, creationflags=flags), err)
            for name, (p, err) in list(running.items()):
                if p.poll() is not None:
                    err.close()
                    del running[name]
                    if p.returncode:
                        failed.append(name)
            if time.time() - shown > 60:
                text = report(jobs, results, running)
                print(text, flush=True)
                (results / "progress.txt").write_text(text + "\n")
                shown = time.time()
            time.sleep(2)
        text = report(jobs, results, running)
        (results / "progress.txt").write_text(text + "\n")
        print(text)
        print("ERROR in: " + ", ".join(failed) if failed else "ALL DONE.")
    except KeyboardInterrupt:
        print("\nStopped. Starting again will resume training from the last save.")
    finally:
        for p, _ in running.values():
            p.terminate()
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
