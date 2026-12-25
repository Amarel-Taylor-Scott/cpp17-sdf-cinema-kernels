"""Automated verification suite for cpp17-sdf-cinema-kernels.

Checks:
1. Repository layout and pure C++17 stdlib header discipline.
2. Declarative JSON schema and mode bijection for recipes T001..T008.
3. Clean compilation of all 5 C++17 kernels with g++ -O2 -std=c++17 -Wall -Werror
   (both with OpenMP and without OpenMP).
4. Deterministic zero-GPU smoke renders (PPM frames, raw RGB24 stream, 48 kHz WAV).
5. Repo-wide hygiene: zero local home paths, zero secrets, zero emails/phones,
   zero em/en-dashes, and valid llms.txt + graph JSONL metadata.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_DIR = REPO_ROOT / "kernels"
RECIPES_DIR = REPO_ROOT / "recipes"

EXPECTED_KERNELS = [
    "teleion_prism_cinema",
    "teleion_epic_cinema",
    "teleion_odyssey_cinema",
    "teleion_hybrid_cinema",
    "teleion_vertical_editorial",
]

EXPECTED_RECIPES = [f"T00{i}.json" for i in range(1, 9)]

ALLOWED_STDLIB_HEADERS = {
    "algorithm",
    "cmath",
    "cstdint",
    "cstdio",
    "cstdlib",
    "fstream",
    "iostream",
    "omp.h",
    "sstream",
    "string",
    "vector",
}

SKIP_DIR_NAMES = {".git", "build", "__pycache__", ".pytest_cache"}


def _repo_text_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.relative_to(REPO_ROOT).parts):
            continue
        files.append(path)
    return files


@pytest.fixture(scope="session")
def compiled_kernels(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Compile all 5 C++17 kernels in parallel with -O2 -std=c++17 -Wall -Werror -fopenmp."""
    out_dir = tmp_path_factory.mktemp("cpp17_sdf_bins")

    def _compile_one(name: str) -> tuple[str, Path, subprocess.CompletedProcess[str]]:
        src = KERNELS_DIR / f"{name}.cpp"
        exe = out_dir / name
        proc = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-Wall", "-Werror", "-fopenmp", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
            check=False,
        )
        return name, exe, proc

    results: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=len(EXPECTED_KERNELS)) as pool:
        for name, exe, proc in pool.map(_compile_one, EXPECTED_KERNELS):
            assert proc.returncode == 0, f"Compile failed for {name}:\n{proc.stderr}"
            assert proc.stderr.strip() == "", f"Unexpected compiler output for {name}:\n{proc.stderr}"
            assert exe.is_file() and exe.stat().st_size > 0
            results[name] = exe
    return results


def test_expected_kernels_and_recipes_exist() -> None:
    actual_kernels = sorted(p.stem for p in KERNELS_DIR.glob("*.cpp"))
    actual_recipes = sorted(p.name for p in RECIPES_DIR.glob("*.json"))
    assert actual_kernels == sorted(EXPECTED_KERNELS)
    assert actual_recipes == sorted(EXPECTED_RECIPES)
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "NOTICE.md").is_file()
    assert (REPO_ROOT / "Makefile").is_file()
    assert (REPO_ROOT / "README.md").is_file()


@pytest.mark.parametrize("kernel_name", EXPECTED_KERNELS)
def test_kernel_uses_only_stdlib_headers(kernel_name: str) -> None:
    src = (KERNELS_DIR / f"{kernel_name}.cpp").read_text(encoding="utf-8")
    quoted_includes = re.findall(r'^\s*#include\s+"([^"]+)"', src, flags=re.MULTILINE)
    assert quoted_includes == [], f"Unexpected local include in {kernel_name}: {quoted_includes}"

    angle_includes = re.findall(r"^\s*#include\s+<([^>]+)>", src, flags=re.MULTILINE)
    disallowed = [hdr for hdr in angle_includes if hdr not in ALLOWED_STDLIB_HEADERS]
    assert disallowed == [], f"Disallowed headers in {kernel_name}: {disallowed}"


@pytest.mark.parametrize("recipe_idx", range(1, 9))
def test_recipe_json_schema(recipe_idx: int) -> None:
    recipe_path = RECIPES_DIR / f"T00{recipe_idx}.json"
    data = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert data["style_id"] == f"T00{recipe_idx}"
    assert isinstance(data["slug"], str) and re.fullmatch(r"[a-z0-9_]+", data["slug"])
    assert isinstance(data["title"], str) and len(data["title"]) >= 8
    assert data["palette_mode"] == recipe_idx - 1
    assert isinstance(data["keywords"], list) and len(data["keywords"]) >= 5
    assert all(isinstance(kw, str) and kw.strip() for kw in data["keywords"])
    assert isinstance(data["look_recipe"], str) and len(data["look_recipe"]) >= 40
    source_rel = data["source_file"]
    assert isinstance(source_rel, str)
    assert (REPO_ROOT / source_rel).is_file(), f"Missing source_file: {source_rel}"
    entry_points = data["entry_points"]
    assert isinstance(entry_points, (dict, list)) and len(entry_points) >= 3

    if "cut" in data:
        shots = data["cut"]["shots"]
        assert isinstance(shots, list) and len(shots) >= 1
        for shot in shots:
            assert 0.0 <= shot["t_start_frac"] < shot["t_end_frac"] <= 1.0


def test_recipes_cover_contiguous_palette_modes() -> None:
    modes = []
    slugs = set()
    for name in EXPECTED_RECIPES:
        data = json.loads((RECIPES_DIR / name).read_text(encoding="utf-8"))
        modes.append(data["palette_mode"])
        slugs.add(data["slug"])
    assert sorted(modes) == list(range(len(EXPECTED_RECIPES)))
    assert len(slugs) == len(EXPECTED_RECIPES)


@pytest.mark.parametrize("kernel_name", EXPECTED_KERNELS)
def test_kernel_compiles_without_openmp(kernel_name: str) -> None:
    """Every kernel must syntax-check cleanly under pure g++ -O2 -std=c++17 -Wall -Werror."""
    src = KERNELS_DIR / f"{kernel_name}.cpp"
    proc = subprocess.run(
        ["g++", "-fsyntax-only", "-O2", "-std=c++17", "-Wall", "-Werror", str(src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pure C++17 check failed for {kernel_name}:\n{proc.stderr}"
    assert proc.stderr.strip() == ""


@pytest.mark.parametrize("kernel_name", EXPECTED_KERNELS)
def test_kernel_binary_built(compiled_kernels: dict[str, Path], kernel_name: str) -> None:
    exe = compiled_kernels[kernel_name]
    assert exe.is_file() and exe.stat().st_size > 16384


def _parse_ppm_p6(path: Path) -> tuple[int, int, bytes]:
    raw = path.read_bytes()
    header_end = 0
    newlines = 0
    for idx, byte in enumerate(raw):
        if byte == 10:
            newlines += 1
            if newlines == 3:
                header_end = idx + 1
                break
    header_lines = raw[:header_end].decode("ascii").splitlines()
    assert header_lines[0] == "P6"
    w_str, h_str = header_lines[1].split()
    assert header_lines[2] == "255"
    width, height = int(w_str), int(h_str)
    pixels = raw[header_end:]
    assert len(pixels) == width * height * 3
    return width, height, pixels


def _assert_valid_stereo_wav(path: Path, expected_rate: int = 48000) -> None:
    raw = path.read_bytes()
    assert len(raw) > 44
    assert raw[0:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    assert raw[12:16] == b"fmt "
    channels, sample_rate = struct.unpack("<HI", raw[22:28])
    bits_per_sample = struct.unpack("<H", raw[34:36])[0]
    assert channels == 2
    assert sample_rate == expected_rate
    assert bits_per_sample == 16
    # Verify waveform is non-silent
    samples = struct.unpack(f"<{min(2000, (len(raw) - 44) // 2)}h", raw[44 : 44 + min(4000, len(raw) - 44)])
    assert max(abs(s) for s in samples) > 0


def test_prism_cinema_proof_wav_and_determinism(compiled_kernels: dict[str, Path], tmp_path: Path) -> None:
    exe = compiled_kernels["teleion_prism_cinema"]
    width, height = 160, 90

    run_a_prefix = tmp_path / "run_a"
    run_a_wav = tmp_path / "run_a.wav"
    cmd_a = [
        str(exe),
        "--mode", "proof",
        "--style-mode", "0",
        "--width", str(width),
        "--height", str(height),
        "--duration", "1.5",
        "--proof-frames", "2",
        "--threads", "2",
        "--wav", str(run_a_wav),
        "--ppm-prefix", str(run_a_prefix),
    ]
    res_a = subprocess.run(cmd_a, capture_output=True, text=True, check=False)
    assert res_a.returncode == 0, res_a.stderr

    _assert_valid_stereo_wav(run_a_wav)
    w0, h0, px0 = _parse_ppm_p6(tmp_path / "run_a_0.ppm")
    w1, h1, px1 = _parse_ppm_p6(tmp_path / "run_a_1.ppm")
    assert (w0, h0) == (width, height)
    assert (w1, h1) == (width, height)
    # Non-flat frame variance and genuine temporal motion between beat 0 and beat 1
    assert len(set(px0)) > 32
    mean_abs_delta = sum(abs(a - b) for a, b in zip(px0, px1)) / len(px0)
    assert mean_abs_delta > 1.0

    # Independent second run must produce bit-identical PPM and WAV outputs
    run_b_prefix = tmp_path / "run_b"
    run_b_wav = tmp_path / "run_b.wav"
    cmd_b = [
        str(exe),
        "--mode", "proof",
        "--style-mode", "0",
        "--width", str(width),
        "--height", str(height),
        "--duration", "1.5",
        "--proof-frames", "2",
        "--threads", "2",
        "--wav", str(run_b_wav),
        "--ppm-prefix", str(run_b_prefix),
    ]
    res_b = subprocess.run(cmd_b, capture_output=True, text=True, check=False)
    assert res_b.returncode == 0, res_b.stderr
    assert hashlib.sha256((tmp_path / "run_a_0.ppm").read_bytes()).digest() == hashlib.sha256(
        (tmp_path / "run_b_0.ppm").read_bytes()
    ).digest()
    assert hashlib.sha256(run_a_wav.read_bytes()).digest() == hashlib.sha256(run_b_wav.read_bytes()).digest()


@pytest.mark.parametrize("kernel_name", EXPECTED_KERNELS)
def test_all_kernels_stream_exact_rgb24_and_wav(
    compiled_kernels: dict[str, Path],
    kernel_name: str,
    tmp_path: Path,
) -> None:
    """Verify every kernel synthesizes a valid WAV and streams exact RGB24 frame bytes."""
    exe = compiled_kernels[kernel_name]
    width, height = (48, 84) if "vertical" in kernel_name else (80, 46)
    wav_path = tmp_path / f"{kernel_name}.wav"
    cmd = [
        str(exe),
        "--mode", "stream",
        "--width", str(width),
        "--height", str(height),
        "--fps", "1",
        "--duration", "3.0",
        "--threads", "2",
        "--wav", str(wav_path),
    ]
    if kernel_name == "teleion_odyssey_cinema":
        cmd.extend(["--shots", "0"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    frame_bytes = width * height * 3
    assert len(proc.stdout) == 3 * frame_bytes
    # Inspect midpoint frame (t=1.0s), cleanly past opening cinematic fade-in on multi-act kernels
    mid_frame = proc.stdout[frame_bytes : 2 * frame_bytes]
    assert len(set(mid_frame)) > 16
    _assert_valid_stereo_wav(wav_path)


def test_zero_local_home_paths() -> None:
    pattern = re.compile(r"(?:/ho" + r"me/[a-zA-Z0-9_.-]+|/Us" + r"ers/[a-zA-Z0-9_.-]+|C:\\Us" + r"ers\\)")
    hits: list[str] = []
    for path in _repo_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in pattern.finditer(text):
            hits.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
    assert hits == [], f"Local machine paths found: {hits}"


def test_zero_secrets_emails_or_phones() -> None:
    secret_patterns = [
        re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b"),
        re.compile(r"\bgh" + r"p_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bgithub_" + r"pat_[A-Za-z0-9_]{20,}\b"),
        re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        re.compile(r"\bxox[abp]-[A-Za-z0-9-]{10,}"),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}"),
        re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    ]
    hits: list[str] = []
    for path in _repo_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in secret_patterns:
            for match in pat.finditer(text):
                hits.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
    assert hits == [], f"Secrets, emails, or phone numbers found: {hits}"


def test_zero_em_or_en_dashes() -> None:
    banned = (chr(0x2014), chr(0x2013))
    hits: list[str] = []
    for path in _repo_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for ch in banned:
            count = text.count(ch)
            if count:
                hits.append(f"{path.relative_to(REPO_ROOT)}: U+{ord(ch):04X} x{count}")
    assert hits == [], f"Em/en-dashes found: {hits}"


def test_graph_and_llms_files_valid() -> None:
    llms = REPO_ROOT / "llms.txt"
    items_file = REPO_ROOT / "graph" / "items.jsonl"
    conns_file = REPO_ROOT / "graph" / "connections.jsonl"

    assert llms.is_file() and len(llms.read_text(encoding="utf-8").strip()) >= 100
    assert items_file.is_file()
    assert conns_file.is_file()

    items = [json.loads(line) for line in items_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    conns = [json.loads(line) for line in conns_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) >= 8
    assert len(conns) >= 7

    item_ids = set()
    for item in items:
        for req in ("id", "title", "kind", "text", "link"):
            assert req in item and isinstance(item[req], str) and item[req].strip()
        assert item["link"].startswith("https://")
        assert item["id"] not in item_ids
        item_ids.add(item["id"])

    for conn in conns:
        assert conn["from"] in item_ids
        assert conn["to"] in item_ids
        assert conn["kind"] in ("belongs_to", "same_as", "newer_than", "related_to", "answers", "disagrees_with")
