"""Prowadzi kolejne przebiegi z pliku zadania.txt, kilka naraz. Ctrl+C przerywa, ponowny start wznawia."""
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


def report(jobs, wyniki, running):
    rows = [time.strftime("%Y-%m-%d %H:%M")]
    for name, opts in jobs:
        d, total = wyniki / name, float(opts[opts.index("--cpu-seconds") + 1])
        if (d / "summary.json").exists():
            rows.append(f"  {name}: gotowe")
            continue
        e = last_line(d / "log.jsonl")
        if e:
            skill = e.get("value_skill")
            rows.append(f"  {name}: {100 * e['cpu'] / total:.0f}%, partie {e['games']}, trafnosc oceny "
                        + ("-" if skill is None else f"{skill:.2f}") + ("" if name in running else " (czeka)"))
        else:
            rows.append(f"  {name}: " + ("start" if name in running else "czeka"))
    return "\n".join(rows)


def main():
    if os.name == "nt":                     # nie usypiaj komputera, dopoki trwa nauka
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    zadania = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "zadania.txt"
    wyniki = zadania.resolve().parent / "wyniki"
    wyniki.mkdir(exist_ok=True)
    jobs = [(p[0], p[1:]) for p in (l.split() for l in open(zadania)) if p and not p[0].startswith("#")]
    slots = max(1, min(4, (os.cpu_count() or 2) // 2))
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    queue = [j for j in jobs if not (wyniki / j[0] / "summary.json").exists()]
    running, failed, shown = {}, [], 0
    print(f"Rdzenie: {os.cpu_count()}, przebiegow naraz: {slots}, do zrobienia: {len(queue)}", flush=True)
    try:
        while queue or running:
            while queue and len(running) < slots:
                name, opts = queue.pop(0)
                err = open(wyniki / f"{name}.txt", "a")
                running[name] = (subprocess.Popen(
                    [sys.executable, str(HERE / "train.py"), "--out", str(wyniki / name), *opts],
                    stdout=err, stderr=err, env=env, creationflags=flags), err)
            for name, (p, err) in list(running.items()):
                if p.poll() is not None:
                    err.close()
                    del running[name]
                    if p.returncode:
                        failed.append(name)
            if time.time() - shown > 60:
                text = report(jobs, wyniki, running)
                print(text, flush=True)
                (wyniki / "postep.txt").write_text(text + "\n")
                shown = time.time()
            time.sleep(2)
        text = report(jobs, wyniki, running)
        (wyniki / "postep.txt").write_text(text + "\n")
        print(text)
        print("BLAD w: " + ", ".join(failed) if failed else "WSZYSTKO GOTOWE.")
    except KeyboardInterrupt:
        print("\nZatrzymano. Ponowne uruchomienie wznowi nauke od ostatniego zapisu.")
    finally:
        for p, _ in running.values():
            p.terminate()
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
