#!/usr/bin/env python3
import argparse
import curses
import json
import os
import subprocess
import sys
import venv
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


def run_command(stdscr, cmd: List[str], env: Dict[str, str] = None) -> None:
    curses.endwin()
    try:
        subprocess.call(cmd, env=env)
    finally:
        input("\nPress Enter to return to the menu...")
        stdscr.clear()
        stdscr.refresh()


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
            f"Set Tiles Root (current: {tiles_root or 'unset'})",
            "Edit Config",
            "Set GPU count",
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
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
                       "elevation_model/train_ddp.py", "--config", cfg, "--tiles-root", tiles_root]
                run_command(stdscr, cmd)
            elif idx == 1:
                cfg = pick_config(stdscr, [configs[1], configs[2]])
                if not cfg:
                    continue
                if not tiles_root:
                    tiles_root = prompt(stdscr, "TILES_ROOT: ", "")
                    state["tiles_root"] = tiles_root
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
                       "elevation_model/train_moe_ddp.py", "--config", cfg, "--tiles-root", tiles_root]
                run_command(stdscr, cmd)
            elif idx == 2:
                ckpt = prompt(stdscr, "Checkpoint: ", get_state("ckpt_simple", "elevation_model/checkpoints/best_latlon.pt"))
                out = prompt(stdscr, "ONNX out: ", get_state("onnx_simple", "elevation_model/elevation_latlon.onnx"))
                state["ckpt_simple"] = ckpt
                state["onnx_simple"] = out
                cmd = [sys.executable, "elevation_model/export_onnx.py", "--checkpoint", ckpt, "--out", out]
                run_command(stdscr, cmd)
            elif idx == 3:
                ckpt = prompt(stdscr, "Checkpoint: ", get_state("ckpt_moe", "elevation_model/checkpoints_moe/best_moe.pt"))
                out = prompt(stdscr, "ONNX out: ", get_state("onnx_moe", "elevation_model/elevation_moe.onnx"))
                state["ckpt_moe"] = ckpt
                state["onnx_moe"] = out
                cmd = [sys.executable, "elevation_model/export_moe_onnx.py", "--checkpoint", ckpt, "--out", out]
                run_command(stdscr, cmd)
            elif idx == 4:
                onnx_path = prompt(stdscr, "ONNX path: ", get_state("onnx_simple", "elevation_model/elevation_latlon.onnx"))
                lat = prompt(stdscr, "lat: ", "0.0")
                lon = prompt(stdscr, "lon: ", "0.0")
                cmd = [sys.executable, "elevation_model/infer_onnx.py", "--onnx", onnx_path, "--lat", lat, "--lon", lon]
                run_command(stdscr, cmd)
            elif idx == 5:
                onnx_path = prompt(stdscr, "ONNX path: ", get_state("onnx_moe", "elevation_model/elevation_moe.onnx"))
                lat = prompt(stdscr, "lat: ", "0.0")
                lon = prompt(stdscr, "lon: ", "0.0")
                cmd = [sys.executable, "elevation_model/infer_moe_onnx.py", "--onnx", onnx_path, "--lat", lat, "--lon", lon]
                run_command(stdscr, cmd)
            elif idx == 6:
                geo = prompt(stdscr, "GeoJSON root: ", "elevation_model/geojson")
                out = prompt(stdscr, "Regions index out: ", "elevation_model/regions_index.json")
                cmd = [sys.executable, "elevation_model/build_regions.py", "--geojson-root", geo, "--out", out]
                run_command(stdscr, cmd)
            elif idx == 7:
                tiles_root = prompt(stdscr, "TILES_ROOT: ", tiles_root)
                state["tiles_root"] = tiles_root
            elif idx == 8:
                cfg = pick_config(stdscr, configs)
                if cfg:
                    edit_config(stdscr, cfg)
            elif idx == 9:
                nproc = int(prompt(stdscr, "GPU count (nproc): ", str(nproc)))
                state["nproc"] = nproc
            elif idx == 10:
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
    curses.wrapper(main_curses, state)


if __name__ == "__main__":
    main()
