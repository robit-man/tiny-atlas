#!/usr/bin/env python3
import argparse
import curses
import json
import os
import signal
import subprocess
import sys
import venv
from datetime import datetime
import time
from typing import Any, Dict, List, Tuple



REQUIREMENTS = [
    "numpy",
    "pillow",
    "pyyaml",
    "requests",
    "tqdm",
    "onnx",
    "onnxruntime",
    "torch",
]

IMPORT_NAMES = {
    "pillow": "PIL",
    "pyyaml": "yaml",
}


ROOT = os.path.abspath(os.path.dirname(__file__))
STATE_PATH = os.path.join(ROOT, "elevation_model", "app_state.json")
LOG_DIR = os.path.join(ROOT, "elevation_model", "logs")


def _in_venv() -> bool:
    return hasattr(sys, "base_prefix") and sys.prefix != sys.base_prefix


def _venv_bin(venv_path: str, name: str) -> str:
    return os.path.join(os.path.abspath(venv_path), "bin", name)


def _ensure_requirements(pip: str) -> None:
    for pkg in REQUIREMENTS:
        name = IMPORT_NAMES.get(pkg, pkg)
        try:
            __import__(name)
            continue
        except Exception:
            pass
        cmd = [pip, "install", pkg]
        if pkg == "torch":
            idx = os.environ.get("TORCH_INDEX_URL", "").strip()
            if idx:
                cmd += ["--index-url", idx]
        subprocess.check_call(cmd)


def ensure_venv(venv_path: str = ".venv") -> None:
    venv_path = os.path.abspath(venv_path)
    if _in_venv():
        pip = _venv_bin(sys.prefix, "pip")
        _ensure_requirements(pip)
        return
    if not os.path.isdir(venv_path):
        venv.EnvBuilder(with_pip=True).create(venv_path)
    pip = _venv_bin(venv_path, "pip")
    subprocess.check_call([pip, "install", "--upgrade", "pip", "setuptools", "wheel"])
    _ensure_requirements(pip)
    py = _venv_bin(venv_path, "python")
    os.execv(py, [py] + sys.argv)


def load_state() -> Dict[str, Any]:
    if os.path.isfile(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _flatten(d: Dict[str, Any], prefix: str = "") -> List[Tuple[str, Any]]:
    items: List[Tuple[str, Any]] = []
    for k in sorted(d.keys()):
        v = d[k]
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.extend(_flatten(v, path))
        else:
            items.append((path, v))
    return items


def _set_path(d: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def prompt(stdscr, msg: str, default: str = "") -> str:
    h, w = stdscr.getmaxyx()
    stdscr.move(h - 1, 0)
    stdscr.clrtoeol()
    stdscr.addstr(h - 1, 0, msg[: w - 1])
    stdscr.addstr(h - 1, min(len(msg), w - 1), default[: max(0, w - 1 - len(msg))])
    stdscr.refresh()
    curses.echo()
    s = stdscr.getstr(h - 1, min(len(msg) + len(default), w - 1), 200).decode("utf-8").strip()
    curses.noecho()
    return s if s else default


def draw_menu(stdscr, title: str, items: List[str], idx: int, offset: int = 0) -> None:
    stdscr.clear()
    h, w = stdscr.getmaxyx()
    stdscr.addstr(0, 0, title[: w - 1], curses.A_BOLD)
    visible = h - 2
    for i in range(visible):
        j = i + offset
        if j >= len(items):
            break
        line = items[j]
        attr = curses.A_REVERSE if j == idx else curses.A_NORMAL
        stdscr.addstr(1 + i, 0, line[: w - 1], attr)
    stdscr.refresh()

def _env_with_state(state: Dict[str, Any]) -> Dict[str, str]:
    env = os.environ.copy()
    cvd = state.get("cuda_visible_devices")
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)
    omp = state.get("omp_num_threads")
    if omp:
        env["OMP_NUM_THREADS"] = str(omp)
    ort = state.get("ort_log_severity")
    if ort:
        env["ORT_LOG_SEVERITY_LEVEL"] = str(ort)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    return env


def _log_path(prefix: str) -> str:
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join([c if c.isalnum() or c in ("-", "_") else "_" for c in prefix])[:40]
    return os.path.join(LOG_DIR, f"{ts}_{safe}.log")


def _proc_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _jobs(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    return state.setdefault("jobs", [])


def run_command_bg(stdscr, cmd: List[str], env: Dict[str, str], label: str, state: Dict[str, Any]) -> None:
    log_path = _log_path(label)
    with open(log_path, "w", encoding="utf-8") as logf:
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=logf,
            stderr=logf,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    _jobs(state).append(
        {"pid": p.pid, "cmd": cmd, "log": log_path, "label": label, "ts": datetime.now().isoformat()}
    )
    save_state(state)
    time.sleep(1.0)
    if p.poll() is not None:
        lines = tail_lines(log_path, max_lines=400)
        show_text(stdscr, f"{label} exited early (code {p.returncode})", lines)
        return
    # Try to display initial log output so the user can see it's alive.
    lines = tail_lines(log_path, max_lines=200)
    if lines:
        show_text(stdscr, f"{label} started (pid {p.pid})", lines)
        return
    prompt(stdscr, f"Started {label} (pid {p.pid}). Log: {log_path}. Press Enter.", "")


def run_command_capture(stdscr, cmd: List[str], env: Dict[str, str], title: str) -> None:
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out, _ = p.communicate()
    show_text(stdscr, f"{title} (exit {p.returncode})", out.splitlines())


def show_text(stdscr, title: str, lines: List[str]) -> None:
    idx = 0
    offset = 0
    while True:
        stdscr.clear()
        h, w = stdscr.getmaxyx()
        stdscr.addstr(0, 0, title[: w - 1], curses.A_BOLD)
        visible = h - 2
        for i in range(visible):
            j = i + offset
            if j >= len(lines):
                break
            stdscr.addstr(1 + i, 0, lines[j][: w - 1])
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("q"), 27):
            return
        if ch in (curses.KEY_UP, ord("k")):
            offset = max(0, offset - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            offset = min(max(0, len(lines) - visible), offset + 1)
        elif ch in (curses.KEY_NPAGE,):
            offset = min(max(0, len(lines) - visible), offset + visible)
        elif ch in (curses.KEY_PPAGE,):
            offset = max(0, offset - visible)


def edit_config(stdscr, path: str) -> None:
    import yaml
    if not os.path.isfile(path):
        prompt(stdscr, f"Config not found: {path}. Press Enter.", "")
        return
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    items = _flatten(cfg)
    idx = 0
    offset = 0
    while True:
        lines = [f"{p} = {v!r}" for p, v in items]
        draw_menu(stdscr, f"Edit Config: {path} (Enter to edit, s=save, q=quit)", lines, idx, offset)
        ch = stdscr.getch()
        if ch in (curses.KEY_UP, ord("k")):
            idx = max(0, idx - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            idx = min(len(items) - 1, idx + 1)
        elif ch in (curses.KEY_NPAGE,):
            idx = min(len(items) - 1, idx + 10)
        elif ch in (curses.KEY_PPAGE,):
            idx = max(0, idx - 10)
        elif ch in (ord("q"), 27):
            break
        elif ch in (ord("s"),):
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            prompt(stdscr, "Saved. Press Enter.", "")
        elif ch in (ord("\n"), ord("\r")) and items:
            key, cur = items[idx]
            new_val = prompt(stdscr, f"{key} = ", str(cur))
            try:
                parsed = yaml.safe_load(new_val)
            except Exception:
                parsed = new_val
            _set_path(cfg, key, parsed)
            items = _flatten(cfg)
            idx = min(idx, len(items) - 1)
        h, _ = stdscr.getmaxyx()
        visible = h - 2
        if idx < offset:
            offset = idx
        elif idx >= offset + visible:
            offset = idx - visible + 1


def pick_config(stdscr, configs: List[str]) -> str:
    idx = 0
    offset = 0
    while True:
        draw_menu(stdscr, "Select Config (Enter)", configs + ["<custom path>"], idx, offset)
        ch = stdscr.getch()
        if ch in (curses.KEY_UP, ord("k")):
            idx = max(0, idx - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            idx = min(len(configs), idx + 1)
        elif ch in (ord("\n"), ord("\r")):
            if idx == len(configs):
                return prompt(stdscr, "Config path: ", "")
            return configs[idx]
        elif ch in (ord("q"), 27):
            return ""
        h, _ = stdscr.getmaxyx()
        visible = h - 2
        if idx < offset:
            offset = idx
        elif idx >= offset + visible:
            offset = idx - visible + 1


def list_logs() -> List[str]:
    if not os.path.isdir(LOG_DIR):
        return []
    files = [os.path.join(LOG_DIR, f) for f in os.listdir(LOG_DIR) if f.endswith(".log")]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files


def _detect_cuda_devices() -> List[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return []
    # Prefer nvidia-smi to avoid importing torch in the UI process
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            text=True,
        )
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        a100 = []
        for line in lines:
            parts = [p.strip() for p in line.split(",", 1)]
            if len(parts) != 2:
                continue
            idx, name = parts
            if "A100" in name.upper():
                a100.append(idx)
        if a100:
            return a100
    except Exception:
        pass
    return []


def tail_lines(path: str, max_lines: int = 2000) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
        if len(lines) > max_lines:
            return lines[-max_lines:]
        return lines
    except Exception as e:
        return [f"Failed to read {path}: {e}"]


def view_logs(stdscr) -> None:
    logs = list_logs()
    if not logs:
        prompt(stdscr, "No logs found. Press Enter.", "")
        return
    idx = 0
    offset = 0
    while True:
        items = [os.path.basename(p) for p in logs] + ["<back>"]
        draw_menu(stdscr, "Logs (Enter to view)", items, idx, offset)
        ch = stdscr.getch()
        if ch in (curses.KEY_UP, ord("k")):
            idx = max(0, idx - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            idx = min(len(items) - 1, idx + 1)
        elif ch in (ord("\n"), ord("\r")):
            if idx == len(items) - 1:
                return
            path = logs[idx]
            show_text(stdscr, f"Log: {os.path.basename(path)}", tail_lines(path))
        elif ch in (ord("q"), 27):
            return
        h, _ = stdscr.getmaxyx()
        visible = h - 2
        if idx < offset:
            offset = idx
        elif idx >= offset + visible:
            offset = idx - visible + 1


def manage_jobs(stdscr, state: Dict[str, Any]) -> None:
    jobs = _jobs(state)
    if not jobs:
        prompt(stdscr, "No jobs yet. Press Enter.", "")
        return
    idx = 0
    offset = 0
    while True:
        items = []
        for j in jobs:
            pid = int(j.get("pid", -1))
            alive = _proc_alive(pid)
            status = "RUN" if alive else "DONE"
            items.append(f"[{status}] {j.get('label','job')} pid={pid} log={os.path.basename(j.get('log',''))}")
        items.append("<back>")
        draw_menu(stdscr, "Jobs (Enter=kill, l=view log)", items, idx, offset)
        ch = stdscr.getch()
        if ch in (curses.KEY_UP, ord("k")):
            idx = max(0, idx - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            idx = min(len(items) - 1, idx + 1)
        elif ch in (ord("l"),):
            if idx < len(jobs):
                path = jobs[idx].get("log")
                if path:
                    show_text(stdscr, f"Log: {os.path.basename(path)}", tail_lines(path))
        elif ch in (ord("\n"), ord("\r")):
            if idx == len(items) - 1:
                save_state(state)
                return
            pid = int(jobs[idx].get("pid", -1))
            if pid > 0 and _proc_alive(pid):
                try:
                    os.killpg(pid, signal.SIGTERM)
                    prompt(stdscr, f"Sent SIGTERM to {pid}. Press Enter.", "")
                except Exception as e:
                    prompt(stdscr, f"Failed to kill {pid}: {e}. Press Enter.", "")
        elif ch in (ord("q"), 27):
            save_state(state)
            return
        h, _ = stdscr.getmaxyx()
        visible = h - 2
        if idx < offset:
            offset = idx
        elif idx >= offset + visible:
            offset = idx - visible + 1


def main_curses(stdscr, state: Dict[str, Any]) -> None:
    curses.curs_set(0)
    stdscr.nodelay(False)
    stdscr.keypad(True)

    def get_state(key, default):
        return state.get(key, default)

    configs = [
        os.path.join(ROOT, "elevation_model", "config.yaml"),
        os.path.join(ROOT, "elevation_model", "config_moe.yaml"),
        os.path.join(ROOT, "elevation_model", "config_moe_a100.yaml"),
    ]

    while True:
        tiles_root = get_state("tiles_root", "")
        nproc = int(get_state("nproc", 3))
        items = [
            f"Train Simple MLP (nproc={nproc})",
            f"Train Hier MoE (nproc={nproc})",
            "Export ONNX (Simple MLP)",
            "Export ONNX (MoE)",
            "Infer ONNX (Simple MLP)",
            "Infer ONNX (MoE)",
            "Build Regions Index",
            "View Logs",
            "Manage Jobs",
            f"Set Tiles Root (current: {tiles_root or 'unset'})",
            "Edit Config",
            "Set GPU count",
            "Set CUDA_VISIBLE_DEVICES",
            "Set OMP_NUM_THREADS",
            "Exit",
        ]
        draw_menu(stdscr, "Elevation Model Trainer", items, get_state("menu_idx", 0), get_state("menu_off", 0))
        ch = stdscr.getch()
        idx = int(get_state("menu_idx", 0))
        off = int(get_state("menu_off", 0))
        if ch in (curses.KEY_UP, ord("k")):
            idx = max(0, idx - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            idx = min(len(items) - 1, idx + 1)
        elif ch in (ord("\n"), ord("\r")):
            if idx == 0:
                cfg = os.path.join(ROOT, "elevation_model", "config.yaml")
                if not tiles_root:
                    tiles_root = prompt(stdscr, "TILES_ROOT: ", "")
                    state["tiles_root"] = tiles_root
                env = _env_with_state(state)
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
                       "elevation_model/train_ddp.py", "--config", cfg, "--tiles-root", tiles_root]
                run_command_bg(stdscr, cmd, env, "train_simple", state)
            elif idx == 1:
                cfg = pick_config(stdscr, [configs[1], configs[2]])
                if not cfg:
                    continue
                if not tiles_root:
                    tiles_root = prompt(stdscr, "TILES_ROOT: ", "")
                    state["tiles_root"] = tiles_root
                env = _env_with_state(state)
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
                       "elevation_model/train_moe_ddp.py", "--config", cfg, "--tiles-root", tiles_root]
                run_command_bg(stdscr, cmd, env, "train_moe", state)
            elif idx == 2:
                ckpt = prompt(stdscr, "Checkpoint: ", get_state("ckpt_simple", "elevation_model/checkpoints/best_latlon.pt"))
                out = prompt(stdscr, "ONNX out: ", get_state("onnx_simple", "elevation_model/elevation_latlon.onnx"))
                state["ckpt_simple"] = ckpt
                state["onnx_simple"] = out
                cmd = [sys.executable, "elevation_model/export_onnx.py", "--checkpoint", ckpt, "--out", out]
                run_command_capture(stdscr, cmd, _env_with_state(state), "Export ONNX (Simple)")
            elif idx == 3:
                ckpt = prompt(stdscr, "Checkpoint: ", get_state("ckpt_moe", "elevation_model/checkpoints_moe/best_moe.pt"))
                out = prompt(stdscr, "ONNX out: ", get_state("onnx_moe", "elevation_model/elevation_moe.onnx"))
                state["ckpt_moe"] = ckpt
                state["onnx_moe"] = out
                cmd = [sys.executable, "elevation_model/export_moe_onnx.py", "--checkpoint", ckpt, "--out", out]
                run_command_capture(stdscr, cmd, _env_with_state(state), "Export ONNX (MoE)")
            elif idx == 4:
                onnx_path = prompt(stdscr, "ONNX path: ", get_state("onnx_simple", "elevation_model/elevation_latlon.onnx"))
                lat = prompt(stdscr, "lat: ", "0.0")
                lon = prompt(stdscr, "lon: ", "0.0")
                cmd = [sys.executable, "elevation_model/infer_onnx.py", "--onnx", onnx_path, "--lat", lat, "--lon", lon]
                run_command_capture(stdscr, cmd, _env_with_state(state), "Infer ONNX (Simple)")
            elif idx == 5:
                onnx_path = prompt(stdscr, "ONNX path: ", get_state("onnx_moe", "elevation_model/elevation_moe.onnx"))
                lat = prompt(stdscr, "lat: ", "0.0")
                lon = prompt(stdscr, "lon: ", "0.0")
                cmd = [sys.executable, "elevation_model/infer_moe_onnx.py", "--onnx", onnx_path, "--lat", lat, "--lon", lon]
                run_command_capture(stdscr, cmd, _env_with_state(state), "Infer ONNX (MoE)")
            elif idx == 6:
                geo = prompt(stdscr, "GeoJSON root: ", "elevation_model/geojson")
                out = prompt(stdscr, "Regions index out: ", "elevation_model/regions_index.json")
                cmd = [sys.executable, "elevation_model/build_regions.py", "--geojson-root", geo, "--out", out]
                run_command_capture(stdscr, cmd, _env_with_state(state), "Build Regions")
            elif idx == 7:
                view_logs(stdscr)
            elif idx == 8:
                manage_jobs(stdscr, state)
            elif idx == 9:
                tiles_root = prompt(stdscr, "TILES_ROOT: ", tiles_root)
                state["tiles_root"] = tiles_root
            elif idx == 10:
                cfg = pick_config(stdscr, configs)
                if cfg:
                    edit_config(stdscr, cfg)
            elif idx == 11:
                nproc = int(prompt(stdscr, "GPU count (nproc): ", str(nproc)))
                state["nproc"] = nproc
            elif idx == 12:
                cvd = prompt(stdscr, "CUDA_VISIBLE_DEVICES: ", str(state.get("cuda_visible_devices", "")))
                state["cuda_visible_devices"] = cvd
            elif idx == 13:
                omp = prompt(stdscr, "OMP_NUM_THREADS: ", str(state.get("omp_num_threads", "")))
                state["omp_num_threads"] = omp
            elif idx == 14:
                state["menu_idx"] = idx
                state["menu_off"] = off
                save_state(state)
                return
        elif ch in (ord("q"), 27):
            save_state(state)
            return

        h, _ = stdscr.getmaxyx()
        visible = h - 2
        if idx < off:
            off = idx
        elif idx >= off + visible:
            off = idx - visible + 1

        state["menu_idx"] = idx
        state["menu_off"] = off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", default=".venv")
    args = ap.parse_args()

    ensure_venv(args.venv)
    state = load_state()
    if not state.get("cuda_visible_devices"):
        auto = _detect_cuda_devices()
        if auto:
            state["cuda_visible_devices"] = ",".join(auto)
            if not state.get("nproc"):
                state["nproc"] = len(auto)
            save_state(state)
    curses.wrapper(main_curses, state)


if __name__ == "__main__":
    main()
