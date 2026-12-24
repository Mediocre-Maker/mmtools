"""Subprocess-isolated Phase M0 evaluation runner for GPT-SoVITS v2ProPlus.

Runs every heavy stage strictly sequentially in its own clean-exiting child process
so unified memory and swap return immediately between stages:
  1. license-audit  - uv.lock/.venv, Cargo.lock, and isolated Python 3.12 G2P ref env
  2. model-specs    - Tensor inventory, checksums, folding verification, M1 Burn plan
  3. roberta-audit  - Live A/B proof that omitting chinese-roberta-wwm-ext-large is
                      bit-exact (max_abs_err = 0.0) for non-Chinese KO/EN prompts
                      (RoBERTa is NEVER loaded in any subsequent stage)
  4. g2p-audit      - Token agreement audit of pure-Rust voice-ko-g2p vs permissive
                      Python reference G2P (g2pk2 + python-mecab-ko + g2p-en --no-deps)
  5. g2p-audio      - v2ProPlus 32 kHz synthesis comparison via voice-cli compare-wav
  6. export-golden  - Deterministic CPU FP32 greedy Stage 1-4 .safetensors fixtures
  7. bench-cpu      - Sequential CPU FP32 benchmark across 8 M0 evaluation utterances
  8. bench-cuda     - Sequential GB10 CUDA FP16 benchmark (RoBERTa omitted, cap 0.15)
  9. report         - Assemble m0-benchmark.json and m0-report.md
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as im
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_TMP_ROOT = Path(os.environ.get("VOICE_CLONE_ARTIFACTS_ROOT", tempfile.gettempdir()))
SAMPLES_DIR = Path(os.environ.get("GSV_M0_SAMPLES_DIR", str(_TMP_ROOT / "gptsovits-m0-samples")))
FIXTURES_DIR = Path(os.environ.get("GSV_M0_FIXTURES_DIR", str(_TMP_ROOT / "gptsovits-m0-fixtures")))
M5_REFS_DIR = Path(os.environ.get("M5_M0_REFS_DIR", str(_TMP_ROOT / "m5-m0-samples" / "refs")))
M5_BENCH_JSON = Path(os.environ.get("M5_M0_BENCH_JSON", str(_TMP_ROOT / "m5-m0-samples" / "benchmark_results.json")))
QWEN3_BENCH_JSON = Path(os.environ.get("QWEN3_M0_BENCH_JSON", str(_TMP_ROOT / "qwen3-m0-samples" / "benchmark.json")))
PYREF_VENV = SAMPLES_DIR / ".pyref-g2p-venv"
NLTK_DATA_DIR = Path.home() / ".cache" / "voice-clone-g2p-nltk"
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
VOICE_CLI_BIN = WORKSPACE_DIR / "target" / "release" / "voice-cli"
G2P_EVAL_BIN = WORKSPACE_DIR / "target" / "release" / "examples" / "g2p_eval"

# Exact shared CC-BY-4.0 reference texts and evaluation sentences from M5-TTS / Qwen3-TTS M0
KO_REF_TEXT = "한 잔의 커피가 소비자에게 전해지기 위해선 여러 차례의 공정을 거쳐야 한다."
EN_REF_TEXT = (
    "It is obviously unnecessary for us to point out how luminous these criticisms are, "
    "how delicate in expression."
)

EVAL_UTTERANCES = [
    ("ko_eval_01", "ko", "ko", "ko", "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다."),
    ("ko_eval_02", "ko", "ko", "ko", "짧은 음성 샘플만으로 자연스러운 억양과 발음을 재현할 수 있는지 확인합니다."),
    ("ko_eval_03", "ko", "ko", "ko", "맑은 날씨가 계속되고 있어서 산책하기 정말 좋은 오후입니다."),
    ("en_eval_01", "en", "en", "en", "Hello, today we are testing real time voice cloning quality on local hardware."),
    ("en_eval_02", "en", "en", "en", "A short reference recording should preserve natural cadence and clear pronunciation."),
    ("en_eval_03", "en", "en", "en", "The bright afternoon sun made the quiet walk through the park feel effortless."),
    ("cross_ko_ref_to_en", "ko", "ko", "en", "Hello, this sentence tests cross lingual cloning from a Korean reference voice."),
    ("cross_en_ref_to_ko", "en", "en", "ko", "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다."),
]

EVAL_TO_G2P_ID = {
    "ko_eval_01": "m0_ko_eval_01",
    "ko_eval_02": "m0_ko_eval_02",
    "ko_eval_03": "m0_ko_eval_03",
    "en_eval_01": "m0_en_eval_01",
    "en_eval_02": "m0_en_eval_02",
    "en_eval_03": "m0_en_eval_03",
    "cross_ko_ref_to_en": "m0_cross_ko_to_en",
    "cross_en_ref_to_ko": "m0_cross_en_to_ko",
}

GOLDEN_CASES = [
    ("ko", "ko", "ko", "ko", "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다."),
    ("en", "en", "en", "en", "Hello, today we are testing real time voice cloning quality on local hardware."),
    ("cross_ko_to_en", "ko", "ko", "en", "Hello, this sentence tests cross lingual cloning from a Korean reference voice."),
    ("cross_en_to_ko", "en", "en", "ko", "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다."),
]

# Multi-sentence Korean + English + Mixed G2P agreement corpus (>= 130 sentences)
G2P_CORPUS: list[tuple[str, str, str]] = [
    # 10 exact M0 ref/eval prompts
    ("m0_ko_ref", "ko", KO_REF_TEXT),
    ("m0_en_ref", "en", EN_REF_TEXT),
    ("m0_ko_eval_01", "ko", "안녕하세요. 오늘은 로컬 음성 복제 모델의 한국어 품질을 테스트하고 있습니다."),
    ("m0_ko_eval_02", "ko", "짧은 음성 샘플만으로 자연스러운 억양과 발음을 재현할 수 있는지 확인합니다."),
    ("m0_ko_eval_03", "ko", "맑은 날씨가 계속되고 있어서 산책하기 정말 좋은 오후입니다."),
    ("m0_en_eval_01", "en", "Hello, today we are testing real time voice cloning quality on local hardware."),
    ("m0_en_eval_02", "en", "A short reference recording should preserve natural cadence and clear pronunciation."),
    ("m0_en_eval_03", "en", "The bright afternoon sun made the quiet walk through the park feel effortless."),
    ("m0_cross_ko_to_en", "en", "Hello, this sentence tests cross lingual cloning from a Korean reference voice."),
    ("m0_cross_en_to_ko", "ko", "안녕하세요. 이 문장은 영어 참고 음성으로 한국어를 합성하는 테스트입니다."),
    # Korean phonological rules (liaison, double coda, 7-coda, tensification, nasalization,
    # liquidization, aspiration, h-drop, palatalization, vowels, numerals, sai-siot, n-insert)
    ("ko_01", "ko", "한국어 발음 규칙을 정확하게 변환하는지 확인합니다."),
    ("ko_02", "ko", "책을 읽고 음악을 들으면서 편하게 쉬었습니다."),
    ("ko_03", "ko", "국밥 한 그릇과 김치를 맛있게 먹었습니다."),
    ("ko_04", "ko", "날씨가 맑아서 가족과 함께 공원에 갔습니다."),
    ("ko_05", "ko", "신라 시대의 유물이 많이 발견되었습니다."),
    ("ko_06", "ko", "굳이 그렇게 빨리 갈 필요는 없습니다."),
    ("ko_07", "ko", "같이 이야기하면서 좋은 해결책을 찾았습니다."),
    ("ko_08", "ko", "독립적인 연구 결과가 작년에 발표되었습니다."),
    ("ko_09", "ko", "종로에서 만나서 따뜻한 차를 마셨습니다."),
    ("ko_10", "ko", "생산량 증가를 위해 새로운 공장을 지었습니다."),
    ("ko_11", "ko", "의견란에 자유롭게 제안을 적어 주세요."),
    ("ko_12", "ko", "입학 축하 선물을 미리 준비해 두었습니다."),
    ("ko_13", "ko", "넓은 들판 위를 바람이 시원하게 불어옵니다."),
    ("ko_14", "ko", "낙엽을 밟고 산길을 천천히 걸어 올라갔습니다."),
    ("ko_15", "ko", "꽃잎이 물 위에 조용히 떨어지고 있습니다."),
    ("ko_16", "ko", "부엌에서 아침밥을 준비하는 소리가 들립니다."),
    ("ko_17", "ko", "밤하늘에 별이 정말 많고 밝게 빛납니다."),
    ("ko_18", "ko", "설날에는 가족들이 모여 떡국을 끓여 먹습니다."),
    ("ko_19", "ko", "사과 3개와 커피 2잔을 주문했습니다."),
    ("ko_20", "ko", "올해는 20살이 되어 새로운 도전을 시작합니다."),
    ("ko_21", "ko", "10월과 6월에 중요한 행사가 열립니다."),
    ("ko_22", "ko", "이 모델은 할 수 있는 일이 매우 다양합니다."),
    ("ko_23", "ko", "문제를 해결할수록 더 좋은 결과를 얻을 수 있습니다."),
    ("ko_24", "ko", "바닷가 근처에 작은 카페가 문을 열었습니다."),
    ("ko_25", "ko", "희망을 잃지 않고 꾸준히 노력하면 됩니다."),
    ("ko_26", "ko", "물건을 샀지만 영수증을 받지 못했습니다."),
    ("ko_27", "ko", "국민 모두가 안전한 환경에서 생활해야 합니다."),
    ("ko_28", "ko", "짧은 시간 안에 많은 작업을 처리했습니다."),
    ("ko_29", "ko", "문이 닫히기 전에 서둘러 탑승해야 합니다."),
    ("ko_30", "ko", "발전을 위해 끊임없이 학습하고 개선합니다."),
    ("ko_31", "ko", "실수가 생기면 즉시 원인을 찾아 수정합니다."),
    ("ko_32", "ko", "앉아서 잠시 쉬고 다시 출발하도록 합시다."),
    ("ko_33", "ko", "젊은 개발자들이 모여 멋진 도구를 만듭니다."),
    ("ko_34", "ko", "창밖으로 비가 내리는 소리가 듣기 좋습니다."),
    ("ko_35", "ko", "앞으로도 좋은 음질과 빠른 속도를 유지합니다."),
    ("ko_36", "ko", "빛이 강해서 눈이 조금 부십니다."),
    ("ko_37", "ko", "깊은 생각 끝에 최선의 결정을 내렸습니다."),
    ("ko_38", "ko", "첫 번째 단계가 성공적으로 끝났습니다."),
    ("ko_39", "ko", "가격은 12300원이고 할인율은 15%입니다."),
    ("ko_40", "ko", "고양이 2마리가 햇살 아래에서 잠을 잡니다."),
    ("ko_41", "ko", "서울역에서 출발하는 열차를 기다립니다."),
    ("ko_42", "ko", "직행열차를 타면 훨씬 빠르게 도착합니다."),
    ("ko_43", "ko", "나뭇잎이 노랗게 물들어 가을이 느껴집니다."),
    ("ko_44", "ko", "식용유와 간장을 조금만 넣어 주세요."),
    ("ko_45", "ko", "솜이불을 덮고 따뜻하게 잤습니다."),
    ("ko_46", "ko", "끝까지 포기하지 않고 완주했습니다."),
    ("ko_47", "ko", "옷을 입다가 단추가 떨어져 버렸습니다."),
    ("ko_48", "ko", "낮과 밤의 기온 차가 크게 벌어집니다."),
    ("ko_49", "ko", "맛있는 음식을 먹고 기분이 좋아졌습니다."),
    ("ko_50", "ko", "어제보다 오늘 날씨가 훨씬 포근합니다."),
    ("ko_51", "ko", "모든 문장이 자연스럽게 읽히는지 점검합니다."),
    ("ko_52", "ko", "필요한 파일은 모두 안전하게 저장되었습니다."),
    ("ko_53", "ko", "듣고 말하기 연습을 매일 조금씩 합니다."),
    ("ko_54", "ko", "놓친 부분이 없는지 꼼꼼하게 살펴봅니다."),
    ("ko_55", "ko", "싫어하는 음식 없이 골고루 잘 먹습니다."),
    ("ko_56", "ko", "맑게 갠 하늘 아래에서 사진을 찍었습니다."),
    ("ko_57", "ko", "읽기 쉬운 코드를 작성하는 것이 중요합니다."),
    ("ko_58", "ko", "담요를 챙겨서 캠핑장에 도착했습니다."),
    ("ko_59", "ko", "빗물이 창문을 따라 조용히 흘러내립니다."),
    ("ko_60", "ko", "결단력 있는 판단으로 갈등을 해결했습니다."),
    ("ko_61", "ko", "연결된 장비의 상태를 실시간으로 확인합니다."),
    ("ko_62", "ko", "오후 3시에 회의가 시작될 예정입니다."),
    ("ko_63", "ko", "책 5권을 빌려서 주말 동안 다 읽었습니다."),
    ("ko_64", "ko", "이것은 테스트를 위한 한국어 문장입니다."),
    ("ko_65", "ko", "정확한 발음과 자연스러운 리듬이 핵심입니다."),
    # English sentences (narration, tech, numbers, contractions, possessives, acronyms, homographs)
    ("en_01", "en", "Good morning, everyone. Let us begin our audio quality check now."),
    ("en_02", "en", "The quick brown fox jumps over the lazy dog."),
    ("en_03", "en", "We can synthesize clear speech directly inside a web browser."),
    ("en_04", "en", "This model runs cleanly without needing any Python runtime."),
    ("en_05", "en", "I'm sure you'll notice how crisp the consonant boundaries sound."),
    ("en_06", "en", "It's important that the system doesn't clip loud syllables."),
    ("en_07", "en", "Please check the dog's collar and the cat's water bowl."),
    ("en_08", "en", "Chris's presentation explained the complex algorithm clearly."),
    ("en_09", "en", "I have read that book twice, and I want to read it again."),
    ("en_10", "en", "We are broadcasting a live demo where developers live and work."),
    ("en_11", "en", "The total price is $12.50, which is a 20% discount today."),
    ("en_12", "en", "She finished in 1st place on the 3rd attempt."),
    ("en_13", "en", "The approximation starts at 3.14 and converges rapidly."),
    ("en_14", "en", "Our AI tool supports both macOS and Linux operating systems."),
    ("en_15", "en", "Running an open source TTS engine locally protects user privacy."),
    ("en_16", "en", "The speaker's timbre remained stable across long sentences."),
    ("en_17", "en", "Careful normalization improves pronunciation of dates and numbers."),
    ("en_18", "en", "Wait a second, did you hear that subtle pause before the comma?"),
    ("en_19", "en", "What a remarkably smooth transition between pitch contours!"),
    ("en_20", "en", "Scientists measured acoustic energy across 80 frequency bands."),
    ("en_21", "en", "Autumn leaves drifted gently across the quiet wooden bridge."),
    ("en_22", "en", "She whispered a brief reminder before closing the heavy door."),
    ("en_23", "en", "Every single phoneme maps to a unique integer identifier."),
    ("en_24", "en", "Zero-shot cloning only requires a few seconds of clean audio."),
    ("en_25", "en", "Memory efficiency matters when targeting browser environments."),
    ("en_26", "en", "Deterministic tests verify logits, tokens, and final waveforms."),
    ("en_27", "en", "He packed two notebooks, three pencils, and a warm jacket."),
    ("en_28", "en", "Mountains glowed orange as evening settled over the valley."),
    ("en_29", "en", "Streaming audio chunks keeps interactive latency surprisingly low."),
    ("en_30", "en", "We're checking whether abbreviations expand accurately in context."),
    ("en_31", "en", "The chef seasoned the soup with fresh herbs and black pepper."),
    ("en_32", "en", "Always verify software licenses before bundling any dependency."),
    ("en_33", "en", "Clean typography and clear structure make technical guides readable."),
    ("en_34", "en", "Tomorrow's weather forecast calls for sunny skies and light winds."),
    ("en_35", "en", "Thank you for listening to this speech synthesis benchmark."),
    # Mixed KO + EN sentences
    ("mix_01", "ko", "오늘 WebGPU와 Rust 기반 TTS 모델을 테스트합니다."),
    ("mix_02", "ko", "5초 음성 샘플로 real time voice cloning이 가능합니다."),
    ("mix_03", "ko", "GPU 가속 없이도 CPU에서 정상적으로 동작합니다."),
    ("mix_04", "ko", "이 파일은 safetensors 형식으로 저장되어 있습니다."),
    ("mix_05", "ko", "WASM 환경에서는 메모리 사용량이 매우 중요합니다."),
    ("mix_06", "ko", "MIT와 Apache 라이선스만 사용하여 깔끔하게 구성했습니다."),
    ("mix_07", "ko", "Hello, 반갑습니다. 오늘 테스트를 시작하겠습니다."),
    ("mix_08", "ko", "Python 기준 결과와 Rust 출력의 차이를 비교합니다."),
    ("mix_09", "ko", "Audio sample rate는 32000 Hz로 설정되어 있습니다."),
    ("mix_10", "ko", "Speaker encoder가 음색 특징을 안정적으로 추출합니다."),
    ("mix_11", "ko", "Local hardware에서 zero shot cloning을 실행합니다."),
    ("mix_12", "ko", "Open source 도구는 누구나 쉽게 검증할 수 있습니다."),
    ("mix_13", "ko", "Stage 1부터 Stage 4까지 모든 텐서를 확인합니다."),
    ("mix_14", "ko", "Browser fallback 모드에서도 음성이 깨끗하게 나옵니다."),
    ("mix_15", "ko", "Reference audio 길이는 약 5초 정도가 적당합니다."),
    ("mix_16", "ko", "Greedy decoding으로 항상 같은 결과를 재현합니다."),
    ("mix_17", "ko", "Benchmark 결과를 JSON 파일에 정확히 기록했습니다."),
    ("mix_18", "ko", "Clean room 구현은 라이선스 문제를 예방합니다."),
    ("mix_19", "ko", "API 호출 없이 로컬에서 바로 합성이 끝납니다."),
    ("mix_20", "ko", "Latency를 줄이면 사용자 경험이 크게 좋아집니다."),
]


def free_h_str() -> str:
    proc = subprocess.run(["free", "-h"], text=True, capture_output=True, check=True)
    return proc.stdout.strip()


def is_copyleft_only(lic_text: str) -> bool:
    u = lic_text.upper()
    has_copyleft = any(tok in u for tok in ("GPL", "AGPL", "LGPL"))
    if not has_copyleft:
        return False
    has_permissive_alt = any(
        tok in u for tok in ("MIT", "APACHE", "BSD", "ISC", "MPL", "PSF", "ZLIB", "UNICODE", " OR ")
    )
    return not has_permissive_alt


def audit_python_env(py_exe: Path, label: str) -> dict[str, Any]:
    code = (
        "import importlib.metadata as im, importlib.util as iu, json\n"
        "pkgs = []\n"
        "for d in sorted(im.distributions(), key=lambda x: x.metadata['Name'].lower()):\n"
        "    m = d.metadata\n"
        "    cls = [c for c in (m.get_all('Classifier') or []) if 'License' in c]\n"
        "    pkgs.append({'name': m['Name'], 'version': d.version, 'license': m.get('License') or '', 'license_expression': m.get('License-Expression') or '', 'classifiers': cls})\n"
        "banned = {k: (iu.find_spec(k) is not None) for k in ['eunjeon','librosa','soxr','ko_pron','cmudict','pronouncing','distance']}\n"
        "print(json.dumps({'packages': pkgs, 'banned_present': banned}))\n"
    )
    proc = subprocess.run([str(py_exe), "-c", code], text=True, capture_output=True, check=True)
    raw = json.loads(proc.stdout)
    flagged = []
    for p in raw["packages"]:
        combined = " ".join([p["license"], p["license_expression"]] + p["classifiers"])
        if is_copyleft_only(combined):
            flagged.append({"name": p["name"], "version": p["version"], "license": combined})
    banned_hits = [k for k, v in raw["banned_present"].items() if v]
    return {
        "env": label,
        "package_count": len(raw["packages"]),
        "gpl_lgpl_agpl_only": flagged,
        "banned_module_hits": banned_hits,
        "ok": len(flagged) == 0 and len(banned_hits) == 0,
    }


def audit_cargo_lock() -> dict[str, Any]:
    proc = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked"],
        cwd=str(WORKSPACE_DIR),
        text=True,
        capture_output=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    flagged = []
    no_spdx = []
    for pkg in meta["packages"]:
        lic = pkg.get("license") or ""
        if not lic:
            lic_file = pkg.get("license_file")
            snippet = ""
            if lic_file and pkg.get("manifest_path"):
                lf = Path(pkg["manifest_path"]).parent / lic_file
                if lf.exists():
                    snippet = lf.read_text(encoding="utf-8", errors="replace")[:200]
            no_spdx.append({"name": pkg["name"], "version": pkg["version"], "license_file_head": snippet.strip()})
            if is_copyleft_only(snippet):
                flagged.append({"name": pkg["name"], "version": pkg["version"], "license": snippet})
        elif is_copyleft_only(lic):
            flagged.append({"name": pkg["name"], "version": pkg["version"], "license": lic})
    return {
        "env": "tools/voice-clone/Cargo.lock",
        "crate_count": len(meta["packages"]),
        "no_spdx_inspected": no_spdx,
        "gpl_lgpl_agpl_only": flagged,
        "ok": len(flagged) == 0,
    }


def ensure_pyref_g2p_venv() -> Path:
    py_exe = PYREF_VENV / "bin" / "python"
    if not py_exe.exists():
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["uv", "venv", "--python", "3.12", str(PYREF_VENV)], check=True)
        # Strictly permissive packages only: Apache-2.0 / BSD-3-Clause / MIT
        subprocess.run(
            [
                "uv", "pip", "install", "--python", str(py_exe),
                "g2pk2==0.0.3",
                "python-mecab-ko==1.3.7",
                "python-mecab-ko-dic==2.1.1.post2",
                "jamo==0.4.1",
                "nltk>=3.8",
                "wordsegment==1.3.1",
                "inflect>=7.0",
                "numpy>=1.26",
            ],
            check=True,
        )
        # g2p-en==2.1.0 is Apache-2.0; install --no-deps so GPL `distance` is NEVER installed
        subprocess.run(
            ["uv", "pip", "install", "--python", str(py_exe), "--no-deps", "g2p-en==2.1.0"],
            check=True,
        )
    # Download NLTK BSD/Apache tagger + cmudict into owner-private cache dir if missing
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(NLTK_DATA_DIR, 0o700)
    if not (NLTK_DATA_DIR / "corpora" / "cmudict").exists() and not (NLTK_DATA_DIR / "corpora" / "cmudict.zip").exists():
        dl_code = (
            f"import nltk; d={str(NLTK_DATA_DIR)!r}; "
            "nltk.download('cmudict', download_dir=d, quiet=True); "
            "nltk.download('averaged_perceptron_tagger', download_dir=d, quiet=True); "
            "nltk.download('averaged_perceptron_tagger_eng', download_dir=d, quiet=True)"
        )
        subprocess.run([str(py_exe), "-c", dl_code], check=True)
    return py_exe


def stage_license_audit() -> dict[str, Any]:
    pyref_py = ensure_pyref_g2p_venv()
    uv_audit = audit_python_env(Path(sys.executable), "tools/voice-clone/scripts/uv.lock (.venv)")
    pyref_audit = audit_python_env(pyref_py, str(PYREF_VENV) + " (permissive G2P ref only)")
    cargo_audit = audit_cargo_lock()
    report = {
        "uv_baseline": uv_audit,
        "pyref_g2p_venv": pyref_audit,
        "cargo_workspace": cargo_audit,
        "all_ok": uv_audit["ok"] and pyref_audit["ok"] and cargo_audit["ok"],
        "free_h": free_h_str(),
    }
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "license-audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not report["all_ok"]:
        raise RuntimeError(f"License audit failed: {json.dumps(report, ensure_ascii=False)}")
    return report


def stage_model_specs() -> dict[str, Any]:
    from gpt_sovits_baseline import download_core_checkpoints, export_model_specs

    ckpt_paths = download_core_checkpoints()
    out_path = FIXTURES_DIR / "model-specs.json"
    specs = export_model_specs(ckpt_paths, out_path)
    return {
        "out_path": str(out_path),
        "total_non_zh_fp16_core_mib": specs["total_non_zh_fp16_core_mib"],
        "folding_verification": specs["folding_verification"],
        "free_h": free_h_str(),
    }


def stage_roberta_audit() -> dict[str, Any]:
    """Load chinese-roberta-wwm-ext-large ONLY inside this child process and prove A/B equivalence."""
    import numpy as np
    import torch
    from gpt_sovits_baseline import (
        DEFAULT_CUDA_MEM_FRACTION,
        DEFAULT_ROBERTA_REPO,
        DEFAULT_ROBERTA_REV,
        configure_cuda_safety,
        download_core_checkpoints,
        download_roberta_audit_files,
        load_v2proplus_models,
        peak_rss_mb,
        run_rust_g2p,
        synthesize_one,
    )

    ckpt_paths = download_core_checkpoints()
    roberta_dir = download_roberta_audit_files()

    # Record static source proof from upstream RVC-Boss/GPT-SoVITS
    static_proof = {
        "upstream_repo": "RVC-Boss/GPT-SoVITS",
        "upstream_commit": "6d51ffceafbf240145619af4c92408a6e54b7924",
        "file": "GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py",
        "method": "TextPreprocessor.get_bert_inf(self, phones, word2ph, norm_text, language)",
        "lines": "199-209",
        "code_excerpt": (
            'language = language.replace("all_", "")\n'
            'if language == "zh":\n'
            '    feature = self.get_bert_feature(norm_text, word2ph).to(self.device)\n'
            'else:\n'
            '    feature = torch.zeros((1024, len(phones)), dtype=torch.float32).to(self.device)\n'
            'return feature'
        ),
        "roberta_repo": DEFAULT_ROBERTA_REPO,
        "roberta_revision": DEFAULT_ROBERTA_REV,
        "roberta_fp16_bytes": (roberta_dir / "pytorch_model.bin").stat().st_size,
        "roberta_fp16_mib": round((roberta_dir / "pytorch_model.bin").stat().st_size / (1024 * 1024), 2),
        "bert_proj_note": "T2S bert_proj = Linear(1024, 512, bias=True); bert_proj(zeros) evaluates strictly to bert_proj.bias.",
    }

    # Precompute Rust G2P phone IDs for all 8 eval utterances
    reqs = [
        {"id": "ko_ref", "text": KO_REF_TEXT, "lang": "ko", "pad_sentence": True},
        {"id": "en_ref", "text": EN_REF_TEXT, "lang": "en", "pad_sentence": True},
    ]
    for cid, _, _, tlang, text in EVAL_UTTERANCES:
        reqs.append({"id": cid, "text": text, "lang": tlang, "pad_sentence": True})
    g2p_map = {r["id"]: r for r in run_rust_g2p(reqs)}

    def compare_traces(tr_a: dict[str, Any], tr_b: dict[str, Any]) -> dict[str, Any]:
        errs: dict[str, float] = {}
        exact_all = True
        for stage_k in ("stage1", "stage2", "stage3", "stage4"):
            for k, va in tr_a["traces"][stage_k].items():
                vb = tr_b["traces"][stage_k][k]
                if va.is_floating_point():
                    diff = float((va - vb).abs().max().item())
                else:
                    diff = float((va != vb).sum().item())
                errs[f"{stage_k}.{k}"] = diff
                if diff != 0.0:
                    exact_all = False
        sha_a = hashlib.sha256(np.asarray(tr_a["waveform_32k"], dtype=np.float32).tobytes()).hexdigest()
        sha_b = hashlib.sha256(np.asarray(tr_b["waveform_32k"], dtype=np.float32).tobytes()).hexdigest()
        return {
            "exact_all_stages": exact_all and (sha_a == sha_b),
            "max_abs_err_overall": max(errs.values()) if errs else 0.0,
            "wav_f32_sha256_a": sha_a,
            "wav_f32_sha256_b": sha_b,
            "wav_sha256_match": sha_a == sha_b,
            "tensor_max_abs_errs": errs,
        }

    # --- CPU FP32 A/B across all 8 KO/EN/cross-lingual eval prompts ---
    torch.set_num_threads(8)
    bundle_with = load_v2proplus_models(ckpt_paths, device="cpu", dtype="float32", load_roberta_dir=roberta_dir)
    cpu_a_results = {}
    for cid, ref_key, plang, tlang, _ in EVAL_UTTERANCES:
        ref_wav = M5_REFS_DIR / f"{ref_key}_ref.wav"
        p_ids = g2p_map[f"{ref_key}_ref"]["phoneme_ids"]
        t_ids = g2p_map[cid]["phoneme_ids"]
        cpu_a_results[cid] = synthesize_one(
            bundle_with, ref_wav, p_ids, t_ids, plang, tlang,
            greedy=True, noise_scale=0.0, seed=42, early_stop_num=120, return_traces=True,
        )
    # Capture non-zero bert_proj.bias norm for documentation
    bias_l2 = float(bundle_with["t2s"].bert_proj.bias.float().norm().item())
    del bundle_with
    gc.collect()

    bundle_without = load_v2proplus_models(ckpt_paths, device="cpu", dtype="float32", load_roberta_dir=None)
    cpu_ab = {}
    for cid, ref_key, plang, tlang, _ in EVAL_UTTERANCES:
        ref_wav = M5_REFS_DIR / f"{ref_key}_ref.wav"
        p_ids = g2p_map[f"{ref_key}_ref"]["phoneme_ids"]
        t_ids = g2p_map[cid]["phoneme_ids"]
        res_b = synthesize_one(
            bundle_without, ref_wav, p_ids, t_ids, plang, tlang,
            greedy=True, noise_scale=0.0, seed=42, early_stop_num=120, return_traces=True,
        )
        cpu_ab[cid] = compare_traces(cpu_a_results[cid], res_b)
    del cpu_a_results, bundle_without
    gc.collect()

    # --- CUDA FP16 A/B on ko_eval_01 & en_eval_01 ---
    cuda_ab = {}
    if torch.cuda.is_available():
        configure_cuda_safety(DEFAULT_CUDA_MEM_FRACTION)
        b_cuda_a = load_v2proplus_models(ckpt_paths, device="cuda", dtype="float16", load_roberta_dir=roberta_dir)
        cuda_a = {}
        for cid, ref_key, plang, tlang, _ in EVAL_UTTERANCES:
            if cid not in {"ko_eval_01", "en_eval_01"}:
                continue
            cuda_a[cid] = synthesize_one(
                b_cuda_a, M5_REFS_DIR / f"{ref_key}_ref.wav",
                g2p_map[f"{ref_key}_ref"]["phoneme_ids"], g2p_map[cid]["phoneme_ids"],
                plang, tlang, greedy=True, noise_scale=0.0, seed=42, early_stop_num=120, return_traces=True,
            )
        del b_cuda_a
        gc.collect()
        torch.cuda.empty_cache()

        b_cuda_b = load_v2proplus_models(ckpt_paths, device="cuda", dtype="float16", load_roberta_dir=None)
        for cid, ref_key, plang, tlang, _ in EVAL_UTTERANCES:
            if cid not in {"ko_eval_01", "en_eval_01"}:
                continue
            rb = synthesize_one(
                b_cuda_b, M5_REFS_DIR / f"{ref_key}_ref.wav",
                g2p_map[f"{ref_key}_ref"]["phoneme_ids"], g2p_map[cid]["phoneme_ids"],
                plang, tlang, greedy=True, noise_scale=0.0, seed=42, early_stop_num=120, return_traces=True,
            )
            cuda_ab[cid] = compare_traces(cuda_a[cid], rb)
        del cuda_a, b_cuda_b
        gc.collect()
        torch.cuda.empty_cache()

    all_exact = all(v["exact_all_stages"] for v in cpu_ab.values()) and all(
        v["exact_all_stages"] for v in cuda_ab.values()
    )
    proof = {
        "static_proof": static_proof,
        "t2s_bert_proj_bias_l2": round(bias_l2, 6),
        "cpu_fp32_ab": cpu_ab,
        "cuda_fp16_ab": cuda_ab,
        "overall_max_abs_err": max(
            [v["max_abs_err_overall"] for v in cpu_ab.values()]
            + [v["max_abs_err_overall"] for v in cuda_ab.values()],
            default=0.0,
        ),
        "all_bit_exact": all_exact,
        "peak_rss_mb": peak_rss_mb(),
        "free_h": free_h_str(),
    }
    (SAMPLES_DIR / "roberta-omission-proof.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False), encoding="utf-8")
    if not all_exact:
        raise RuntimeError("RoBERTa omission A/B proof showed non-zero diff!")
    return {
        "all_bit_exact": all_exact,
        "overall_max_abs_err": proof["overall_max_abs_err"],
        "cpu_cases": len(cpu_ab),
        "cuda_cases": len(cuda_ab),
        "peak_rss_mb": proof["peak_rss_mb"],
    }


def _levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def stage_g2p_audit() -> dict[str, Any]:
    """Compare pure-Rust voice-ko-g2p against isolated permissive Python reference G2P."""
    from gpt_sovits_baseline import run_rust_g2p

    pyref_py = ensure_pyref_g2p_venv()
    # Write permissive Python reference G2P script in /tmp (uses g2pk2 + mecab-ko + g2p_en --no-deps;
    # zero eunjeon, zero ko-pron, zero distance!)
    ref_script = SAMPLES_DIR / "pyref_g2p_runner.py"
    sym_py = SAMPLES_DIR / "src_ref" / "symbols2.py"
    cmu_rep = SAMPLES_DIR / "src_ref" / "cmudict.rep"
    ref_script.write_text(
        f"""
import json, os, re, sys
import nltk
nltk.data.path.insert(0, {str(NLTK_DATA_DIR)!r})
from jamo import h2j, j2hcj
from g2pk2 import G2p as KoG2p
from g2p_en import G2p as EnG2p
from nltk.tokenize import TweetTokenizer
from nltk import pos_tag

sym_ns = {{}}
exec(open({str(sym_py)!r}, encoding='utf-8').read(), sym_ns)
SYMBOLS = sym_ns['symbols']
SYM2ID = {{s: i for i, s in enumerate(SYMBOLS)}}

# Load BSD-2-Clause cmudict.rep matching GPT-SoVITS english.py (minus excluded acronyms)
CMU = {{}}
with open({str(cmu_rep)!r}, encoding='utf-8') as f:
    for idx, line in enumerate(f, 1):
        if idx < 57 or line.startswith(';;;'):
            continue
        parts = line.strip().split('  ', 1)
        if len(parts) == 2 and '(' not in parts[0]:
            w = parts[0].lower()
            CMU.setdefault(w, parts[1].split())
for excl in ('ae', 'ai', 'ar', 'ios', 'hud', 'os'):
    CMU.pop(excl, None)

HANGUL_DIV = [
    ('ㅘ','ㅗㅏ'),('ㅙ','ㅗㅐ'),('ㅚ','ㅗㅣ'),('ㅝ','ㅜㅓ'),('ㅞ','ㅜㅔ'),
    ('ㅟ','ㅜㅣ'),('ㅢ','ㅡㅣ'),('ㅑ','ㅣㅏ'),('ㅒ','ㅣㅐ'),('ㅕ','ㅣㅓ'),
    ('ㅖ','ㅣㅔ'),('ㅛ','ㅣㅗ'),('ㅠ','ㅣㅜ'),
]
LATIN_KO = [
    ('a','에이'),('b','비'),('c','시'),('d','디'),('e','이'),('f','에프'),('g','지'),
    ('h','에이치'),('i','아이'),('j','제이'),('k','케이'),('l','엘'),('m','엠'),('n','엔'),
    ('o','오'),('p','피'),('q','큐'),('r','아르'),('s','에스'),('t','티'),('u','유'),
    ('v','브이'),('w','더블유'),('x','엑스'),('y','와이'),('z','제트'),
]
KO_MAP = {{'：':',','；':',','，':',','。':'.','！':'!','？':'?','\\n':'.','·':',','、':',',' ':'空'}}
KO_G2P = KoG2p()
EN_G2P = EnG2p()
TTOK = TweetTokenizer().tokenize

def ko_clean(text, pad_end=True):
    t = re.sub(r'([!?…,.-])([!?…,.-])+', r'\\1', text.strip())
    if not t:
        return []
    if pad_end and t[-1] not in ',.?!~:—…，。？！：':
        t += '.'
    for a, b in LATIN_KO:
        t = re.sub(a, b, t, flags=re.IGNORECASE)
    t = KO_G2P(t)
    t = j2hcj(h2j(t))
    for a, b in HANGUL_DIV:
        t = t.replace(a, b)
    # fix_g2pk2_error
    out = ''
    i = 0
    while i < len(t) - 4:
        if t[i:i+3] in ('ㅇㅡㄹ','ㄹㅡㄹ') and t[i+3] == ' ' and t[i+4] == 'ㄹ':
            out += t[i:i+3] + ' ㄴ'
            i += 5
        else:
            out += t[i]
            i += 1
    out += t[i:]
    out = re.sub(r'([\\u3131-\\u3163])$', r'\\1.', out)
    res = []
    for ch in out:
        ph = KO_MAP.get(ch, ch)
        res.append(ph if ph in SYM2ID else '停')
    return res

def en_clean(text, pad_end=True):
    t = re.sub(r'[;:：，；]', ',', text.strip())
    t = re.sub(r'[\"’]', \"'\", t)
    t = t.replace('。','.').replace('！','!').replace('？','?')
    t = re.sub(r'([!?…,.-])([!?…,.-])+', r'\\1', t)
    if not t:
        return []
    if pad_end and t[-1] not in ',.?!~:—…':
        t += '.'
    raw_ph = []
    for o_word, pos in pos_tag(TTOK(t)):
        w = o_word.lower()
        if re.search('[a-z]', w) is None:
            raw_ph.extend([w])
        elif len(w) == 1:
            raw_ph.extend(['EY1'] if o_word == 'A' else CMU[w])
        elif w in EN_G2P.homograph2features:
            p1, p2, pos1 = EN_G2P.homograph2features[w]
            if pos.startswith(pos1) or (len(pos) < len(pos1) and pos == pos1[:len(pos)]):
                raw_ph.extend(p1)
            else:
                raw_ph.extend(p2)
        elif w in CMU:
            raw_ph.extend(CMU[w])
        else:
            raw_ph.extend([p for p in EN_G2P(o_word) if p != ' '])
    out = []
    for ph in raw_ph:
        if ph in (' ', '<pad>', 'UW', '</s>', '<s>'):
            continue
        if ph == '<unk>':
            out.append('UNK')
        elif ph == \"'\":
            out.append('-')
        elif ph in SYM2ID:
            out.append(ph)
        else:
            out.append('UNK')
    if pad_end and len(out) < 4:
        out = [','] + out
    return out

def mixed_clean(text, lang):
    if lang == 'en':
        return en_clean(text, pad_end=True)
    t = text.strip()
    if not re.search('[A-Za-z]', t):
        return ko_clean(t, pad_end=True)
    # Split Latin runs vs Hangul runs without inserting bogus periods on sub-segments
    t = re.sub(r'([!?…,.-])([!?…,.-])+', r'\\1', t)
    if t[-1] not in ',.?!~:—…，。？！：':
        t += '.'
    parts = re.findall(r'[A-Za-z][A-Za-z0-9\\s\\'-]*[A-Za-z]|[A-Za-z]|[^A-Za-z]+', t)
    out = []
    for p in parts:
        if re.search('[A-Za-z]', p) and not re.search('[\\uac00-\\ud7a3]', p):
            out.extend(en_clean(p, pad_end=False))
        else:
            out.extend(ko_clean(p, pad_end=False))
    return out

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    phones = mixed_clean(req['text'], req['lang'])
    ids = [SYM2ID[p] for p in phones]
    print(json.dumps({{'id': req['id'], 'phonemes': phones, 'phoneme_ids': ids}}, ensure_ascii=False))
""",
        encoding="utf-8",
    )

    reqs = [{"id": cid, "text": text, "lang": lang, "pad_sentence": True} for cid, lang, text in G2P_CORPUS]
    rust_out = {r["id"]: r for r in run_rust_g2p(reqs)}
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n"
    proc = subprocess.run([str(pyref_py), str(ref_script)], input=payload, text=True, capture_output=True, check=True)
    py_out = {
        json.loads(l)["id"]: json.loads(l)
        for l in proc.stdout.splitlines()
        if l.strip().startswith("{")
    }

    rows = []
    groups: dict[str, list[dict[str, Any]]] = {"all": [], "m0_eval": [], "ko": [], "en": [], "mixed": []}
    for cid, lang, text in G2P_CORPUS:
        rp = rust_out[cid]["phonemes"]
        pp = py_out[cid]["phonemes"]
        dist = _levenshtein(pp, rp)
        denom = max(len(pp), len(rp), 1)
        sim = 1.0 - (dist / denom)
        rec_sim = 1.0 - (dist / max(len(pp), 1))
        exact = rp == pp
        row = {
            "id": cid,
            "lang": lang,
            "text": text,
            "ref_len": len(pp),
            "rust_len": len(rp),
            "edit_distance": dist,
            "agreement_pct": round(sim * 100.0, 2),
            "recall_agreement_pct": round(rec_sim * 100.0, 2),
            "exact_match": exact,
            "pyref_phones": pp if not exact else None,
            "rust_phones": rp if not exact else None,
            "pyref_phone_ids": py_out[cid]["phoneme_ids"],
            "rust_phone_ids": rust_out[cid]["phoneme_ids"],
        }
        rows.append(row)
        groups["all"].append(row)
        if cid.startswith("m0_"):
            groups["m0_eval"].append(row)
        if cid.startswith("mix_"):
            groups["mixed"].append(row)
        elif lang == "ko":
            groups["ko"].append(row)
        else:
            groups["en"].append(row)

    summary = {}
    for gname, grows in groups.items():
        if not grows:
            continue
        tot_dist = sum(r["edit_distance"] for r in grows)
        tot_denom = sum(max(r["ref_len"], r["rust_len"], 1) for r in grows)
        tot_ref = sum(max(r["ref_len"], 1) for r in grows)
        summary[gname] = {
            "count": len(grows),
            "exact_matches": sum(1 for r in grows if r["exact_match"]),
            "exact_match_pct": round(100.0 * sum(1 for r in grows if r["exact_match"]) / len(grows), 2),
            "token_agreement_pct": round(100.0 * (1.0 - tot_dist / tot_denom), 2),
            "recall_agreement_pct": round(100.0 * (1.0 - tot_dist / tot_ref), 2),
        }

    out = {
        "pyref_toolchain": "g2pk2==0.0.3 (Apache-2.0) + python-mecab-ko==1.3.7 (BSD-3-Clause) + python-mecab-ko-dic==2.1.1.post2 (Apache-2.0) + g2p-en==2.1.0 --no-deps (Apache-2.0) + CMUdict 0.7b (BSD-2-Clause); ZERO eunjeon/ko-pron/distance",
        "summary": summary,
        "rows": rows,
        "free_h": free_h_str(),
    }
    (SAMPLES_DIR / "g2p-diffs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"summary": summary}


def stage_g2p_audio() -> dict[str, Any]:
    """Synthesize 32 kHz v2ProPlus WAVs for PyRef G2P vs Rust voice-ko-g2p and run voice-cli compare-wav."""
    import numpy as np
    import soundfile as sf
    import torch
    from gpt_sovits_baseline import (
        SAMPLE_RATE_VITS,
        download_core_checkpoints,
        load_v2proplus_models,
        peak_rss_mb,
        synthesize_one,
    )

    g2p_diffs = json.loads((SAMPLES_DIR / "g2p-diffs.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in g2p_diffs["rows"]}

    torch.set_num_threads(8)
    ckpt_paths = download_core_checkpoints()
    bundle = load_v2proplus_models(ckpt_paths, device="cpu", dtype="float32")

    out_dir = SAMPLES_DIR / "g2p_audio_ab"
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for cid, ref_key, plang, tlang, text in EVAL_UTTERANCES:
        ref_wav = M5_REFS_DIR / f"{ref_key}_ref.wav"
        ref_row = by_id[f"m0_{ref_key}_ref"]
        tgt_row = by_id[EVAL_TO_G2P_ID[cid]]
        py_wav = out_dir / f"{cid}_pyref.wav"
        rs_wav = out_dir / f"{cid}_rust.wav"

        res_py = synthesize_one(
            bundle, ref_wav, ref_row["pyref_phone_ids"], tgt_row["pyref_phone_ids"],
            plang, tlang, greedy=True, noise_scale=0.0, seed=42, early_stop_num=250,
        )
        sf.write(str(py_wav), np.clip(res_py["waveform_32k"], -1.0, 1.0), SAMPLE_RATE_VITS, subtype="PCM_16")

        res_rs = synthesize_one(
            bundle, ref_wav, ref_row["rust_phone_ids"], tgt_row["rust_phone_ids"],
            plang, tlang, greedy=True, noise_scale=0.0, seed=42, early_stop_num=250,
        )
        sf.write(str(rs_wav), np.clip(res_rs["waveform_32k"], -1.0, 1.0), SAMPLE_RATE_VITS, subtype="PCM_16")

        cmp_proc = subprocess.run(
            [str(VOICE_CLI_BIN), "compare-wav", "--ref-wav", str(py_wav), "--cand-wav", str(rs_wav), "--json"],
            text=True,
            capture_output=True,
            check=True,
        )
        cmp_json = json.loads(cmp_proc.stdout)
        print(
            f"[g2p-audio] {cid} agree={tgt_row['agreement_pct']}% dur={res_py['wav_metrics']['duration_s']:.2f}/{res_rs['wav_metrics']['duration_s']:.2f}s eos={res_py['eos_hit']}/{res_rs['eos_hit']} clean={cmp_json.get('clean_speech_verdict')}",
            flush=True,
        )
        pairs.append({
            "id": cid,
            "token_agreement_pct": tgt_row["agreement_pct"],
            "exact_phoneme_match": tgt_row["exact_match"],
            "pyref_dur_s": res_py["wav_metrics"]["duration_s"],
            "rust_dur_s": res_rs["wav_metrics"]["duration_s"],
            "pyref_eos": res_py["eos_hit"],
            "rust_eos": res_rs["eos_hit"],
            "compare_wav": {k: v for k, v in cmp_json.items() if k not in {"ok", "ref_wav", "cand_wav"}},
        })

    del bundle
    gc.collect()
    report = {
        "summary": g2p_diffs["summary"],
        "audio_comparisons": pairs,
        "peak_rss_mb": peak_rss_mb(),
        "free_h": free_h_str(),
    }
    (SAMPLES_DIR / "g2p-comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "cases": len(pairs),
        "all_clean_speech": all(p["compare_wav"]["clean_speech_verdict"] for p in pairs),
        "mean_log_mel_cosine_sim": round(sum(p["compare_wav"]["log_mel_cosine_sim"] for p in pairs) / len(pairs), 5),
        "mean_stft_l1_db": round(sum(p["compare_wav"]["stft_log_mag_l1_db"] for p in pairs) / len(pairs), 3),
        "peak_rss_mb": report["peak_rss_mb"],
    }


def _verify_fixture_dir(case_dir: Path) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from gpt_sovits_baseline import sha256_file

    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
    total_tensors = 0
    nan_count = 0
    inf_count = 0
    for fmeta in manifest["files"]:
        fp = case_dir / fmeta["file"]
        if sha256_file(fp) != fmeta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {fp}")
        exp = {t["name"]: (t["dtype"], t["shape"]) for t in fmeta["tensors"]}
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            if sorted(f.keys()) != sorted(exp.keys()):
                raise RuntimeError(f"Key mismatch: {fp}")
            for k in f.keys():
                t = f.get_tensor(k)
                ed, es = exp[k]
                if str(t.dtype) != ed or list(t.shape) != es:
                    raise RuntimeError(f"Shape/dtype mismatch {fp}:{k}")
                if t.is_floating_point():
                    nan_count += int(torch.isnan(t).sum().item())
                    inf_count += int(torch.isinf(t).sum().item())
                total_tensors += 1
    if nan_count or inf_count:
        raise RuntimeError(f"Non-finite in {case_dir}: nan={nan_count} inf={inf_count}")
    return {"case_id": manifest["case_id"], "files": len(manifest["files"]), "tensors": total_tensors, "ok": True}


def stage_export_golden() -> dict[str, Any]:
    """Export deterministic CPU FP32 greedy Stage 1-4 Golden fixtures + self-check."""
    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import save_file
    from gpt_sovits_baseline import (
        SAMPLE_RATE_VITS,
        download_core_checkpoints,
        load_v2proplus_models,
        peak_rss_mb,
        sha256_file,
        synthesize_one,
    )

    g2p_diffs = json.loads((SAMPLES_DIR / "g2p-diffs.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in g2p_diffs["rows"]}
    # Reverse map to record token lists even for exact matches
    from gpt_sovits_baseline import run_rust_g2p
    reqs = [
        {"id": "ko_ref", "text": KO_REF_TEXT, "lang": "ko", "pad_sentence": True},
        {"id": "en_ref", "text": EN_REF_TEXT, "lang": "en", "pad_sentence": True},
    ]
    for cid, _, _, tlang, text in EVAL_UTTERANCES:
        reqs.append({"id": cid, "text": text, "lang": tlang, "pad_sentence": True})
    rust_map = {r["id"]: r for r in run_rust_g2p(reqs)}

    torch.set_num_threads(8)
    ckpt_paths = download_core_checkpoints()
    bundle = load_v2proplus_models(ckpt_paths, device="cpu", dtype="float32")

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    case_summaries = []
    for case_id, ref_key, plang, tlang, text in GOLDEN_CASES:
        ref_wav = M5_REFS_DIR / f"{ref_key}_ref.wav"
        ref_text = KO_REF_TEXT if ref_key == "ko" else EN_REF_TEXT
        eval_id = {"ko": "ko_eval_01", "en": "en_eval_01", "cross_ko_to_en": "cross_ko_ref_to_en", "cross_en_to_ko": "cross_en_ref_to_ko"}[case_id]
        p_rust = rust_map[f"{ref_key}_ref"]
        t_rust = rust_map[eval_id]
        p_py_ids = by_id[f"m0_{ref_key}_ref"]["pyref_phone_ids"]
        t_py_ids = by_id[EVAL_TO_G2P_ID[eval_id]]["pyref_phone_ids"]

        res = synthesize_one(
            bundle, ref_wav, p_rust["phoneme_ids"], t_rust["phoneme_ids"],
            plang, tlang, greedy=True, repetition_penalty=1.35, noise_scale=0.0,
            seed=42, early_stop_num=250, return_traces=True,
        )
        print(
            f"[export-golden] {case_id} prompt_len={res['prompt_semantic_len']} gen_len={res['gen_semantic_len']} eos={res['eos_hit']} dur={res['wav_metrics']['duration_s']:.2f}s rms={res['wav_metrics']['rms_dbfs']:.2f}dB",
            flush=True,
        )
        cdir = FIXTURES_DIR / case_id
        cdir.mkdir(parents=True, exist_ok=True)

        stage1 = {
            "prompt_phone_ids_rust": torch.tensor(p_rust["phoneme_ids"], dtype=torch.int64),
            "target_phone_ids_rust": torch.tensor(t_rust["phoneme_ids"], dtype=torch.int64),
            "all_phone_ids_rust": torch.tensor(p_rust["phoneme_ids"] + t_rust["phoneme_ids"], dtype=torch.int64),
            "prompt_phone_ids_pyref": torch.tensor(p_py_ids, dtype=torch.int64),
            "target_phone_ids_pyref": torch.tensor(t_py_ids, dtype=torch.int64),
            "all_phone_ids_pyref": torch.tensor(p_py_ids + t_py_ids, dtype=torch.int64),
            "zero_bert": res["traces"]["stage1"]["zero_bert"],
        }
        stage_files = {
            "stage1_g2p_bert.safetensors": stage1,
            "stage2_prompt_encoders.safetensors": res["traces"]["stage2"],
            "stage3_t2s_greedy.safetensors": res["traces"]["stage3"],
            "stage4_sovits_v2proplus.safetensors": res["traces"]["stage4"],
        }
        fmeta = []
        for fname, tdict in stage_files.items():
            fp = cdir / fname
            clean_tdict = {k: v.detach().cpu().contiguous().clone() for k, v in tdict.items()}
            save_file(clean_tdict, str(fp))
            fmeta.append({
                "file": fname,
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
                "tensors": [{"name": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in sorted(clean_tdict.items())],
            })

        wav_out = SAMPLES_DIR / f"golden_{case_id}.wav"
        sf.write(str(wav_out), np.clip(res["waveform_32k"], -1.0, 1.0), SAMPLE_RATE_VITS, subtype="PCM_16")

        c_manifest = {
            "case_id": case_id,
            "precision": "float32",
            "decoding": {"greedy": True, "repetition_penalty": 1.35, "noise_scale": 0.0, "seed": 42},
            "ref_audio": str(ref_wav),
            "trim_ref_silence": True,
            "ref_raw_duration_s": res["ref_raw_duration_s"],
            "ref_duration_s": res["ref_duration_s"],
            "ref_text": ref_text,
            "ref_lang": plang,
            "target_text": text,
            "target_lang": tlang,
            "prompt_phonemes_rust": p_rust["phonemes"],
            "target_phonemes_rust": t_rust["phonemes"],
            "prompt_semantic_len": res["prompt_semantic_len"],
            "gen_semantic_len": res["gen_semantic_len"],
            "eos_hit": res["eos_hit"],
            "wav_path": str(wav_out),
            "wav_metrics": res["wav_metrics"],
            "files": fmeta,
        }
        (cdir / "manifest.json").write_text(json.dumps(c_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        check = _verify_fixture_dir(cdir)
        case_summaries.append({
            "case_id": case_id,
            "prompt_semantic_len": res["prompt_semantic_len"],
            "gen_semantic_len": res["gen_semantic_len"],
            "eos_hit": res["eos_hit"],
            "wav_metrics": res["wav_metrics"],
            "verify": check,
        })

    del bundle
    gc.collect()
    top_manifest = {
        "target_model": "GPT-SoVITS v2ProPlus",
        "native_sample_rate_hz": SAMPLE_RATE_VITS,
        "all_self_checks_passed": all(c["verify"]["ok"] for c in case_summaries),
        "cases": case_summaries,
        "peak_rss_mb": peak_rss_mb(),
        "free_h": free_h_str(),
    }
    (FIXTURES_DIR / "manifest.json").write_text(json.dumps(top_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return top_manifest


def stage_bench(target: str) -> dict[str, Any]:
    """Run sequential CPU FP32 or GB10 CUDA FP16 benchmark (RoBERTa completely omitted)."""
    import numpy as np
    import soundfile as sf
    import torch
    from gpt_sovits_baseline import (
        DEFAULT_CUDA_MEM_FRACTION,
        SAMPLE_RATE_VITS,
        configure_cuda_safety,
        download_core_checkpoints,
        load_v2proplus_models,
        peak_rss_mb,
        read_meminfo_mb,
        run_rust_g2p,
        synthesize_one,
    )

    is_cuda = target == "cuda"
    device = "cuda" if is_cuda else "cpu"
    dtype = "float16" if is_cuda else "float32"
    if is_cuda:
        configure_cuda_safety(DEFAULT_CUDA_MEM_FRACTION)
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(8)

    reqs = [
        {"id": "ko_ref", "text": KO_REF_TEXT, "lang": "ko", "pad_sentence": True},
        {"id": "en_ref", "text": EN_REF_TEXT, "lang": "en", "pad_sentence": True},
    ]
    for cid, _, _, tlang, text in EVAL_UTTERANCES:
        reqs.append({"id": cid, "text": text, "lang": tlang, "pad_sentence": True})
    g2p_t0 = time.perf_counter()
    g2p_map = {r["id"]: r for r in run_rust_g2p(reqs)}
    g2p_total_ms = (time.perf_counter() - g2p_t0) * 1000.0

    ckpt_paths = download_core_checkpoints()
    bundle = load_v2proplus_models(ckpt_paths, device=device, dtype=dtype, load_roberta_dir=None)

    # Warmup 1 short run
    _ = synthesize_one(
        bundle, M5_REFS_DIR / "ko_ref.wav",
        g2p_map["ko_ref"]["phoneme_ids"], g2p_map["ko_eval_01"]["phoneme_ids"][:12],
        "ko", "ko", greedy=False, top_k=15, top_p=1.0, temperature=1.0,
        repetition_penalty=1.35, noise_scale=0.5, seed=42, early_stop_num=30,
    )
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for cid, ref_key, plang, tlang, text in EVAL_UTTERANCES:
        res = synthesize_one(
            bundle, M5_REFS_DIR / f"{ref_key}_ref.wav",
            g2p_map[f"{ref_key}_ref"]["phoneme_ids"], g2p_map[cid]["phoneme_ids"],
            plang, tlang, greedy=False, top_k=15, top_p=1.0, temperature=1.0,
            repetition_penalty=1.35, noise_scale=0.5, seed=42, early_stop_num=300,
        )
        out_wav = SAMPLES_DIR / f"{target}_{cid}.wav"
        sf.write(str(out_wav), np.clip(res["waveform_32k"], -1.0, 1.0), SAMPLE_RATE_VITS, subtype="PCM_16")
        row = {
            "id": cid,
            "ref_lang": plang,
            "target_lang": tlang,
            "ref_duration_s": res["ref_duration_s"],
            "wav_path": str(out_wav),
            "sample_rate": res["sample_rate"],
            "eos_hit": res["eos_hit"],
            "gen_semantic_len": res["gen_semantic_len"],
            "timings_ms": res["timings_ms"],
            "rtf": res["rtf"],
            "wav_metrics": res["wav_metrics"],
        }
        rows.append(row)
        print(
            f"[bench-{target}] {cid} gen_len={res['gen_semantic_len']} eos={res['eos_hit']} dur={res['wav_metrics']['duration_s']:.2f}s rtf={res['rtf']:.4f} total_ms={res['timings_ms']['total_ms']:.0f}",
            flush=True,
        )

    peak_vram_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if is_cuda else 0.0
    peak_vram_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2) if is_cuda else 0.0
    out = {
        "device": device,
        "dtype": dtype,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else None,
        "cuda_mem_fraction_cap": DEFAULT_CUDA_MEM_FRACTION if is_cuda else None,
        "model_load_ms": bundle["load_ms"],
        "g2p_batch_ms": round(g2p_total_ms, 2),
        "roberta_loaded": False,
        "mean_rtf": round(sum(r["rtf"] for r in rows) / len(rows), 4),
        "peak_rss_mb": peak_rss_mb(),
        "peak_vram_alloc_mb": peak_vram_alloc_mb,
        "peak_vram_reserved_mb": peak_vram_res_mb,
        "meminfo_after": read_meminfo_mb(),
        "free_h": free_h_str(),
        "rows": rows,
    }
    del bundle
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    (SAMPLES_DIR / f"bench_{target}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in out.items() if k != "rows"}


def stage_report() -> dict[str, Any]:
    lic = json.loads((SAMPLES_DIR / "license-audit.json").read_text(encoding="utf-8"))
    specs = json.loads((FIXTURES_DIR / "model-specs.json").read_text(encoding="utf-8"))
    rob = json.loads((SAMPLES_DIR / "roberta-omission-proof.json").read_text(encoding="utf-8"))
    g2p = json.loads((SAMPLES_DIR / "g2p-comparison.json").read_text(encoding="utf-8"))
    g2p_diffs = json.loads((SAMPLES_DIR / "g2p-diffs.json").read_text(encoding="utf-8"))
    pyref_toolchain = g2p.get("pyref_toolchain") or g2p_diffs["pyref_toolchain"]
    fx = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    cpu = json.loads((SAMPLES_DIR / "bench_cpu.json").read_text(encoding="utf-8"))
    cuda = json.loads((SAMPLES_DIR / "bench_cuda.json").read_text(encoding="utf-8"))
    m5 = json.loads(M5_BENCH_JSON.read_text(encoding="utf-8")) if M5_BENCH_JSON.exists() else None
    q3 = json.loads(QWEN3_BENCH_JSON.read_text(encoding="utf-8")) if QWEN3_BENCH_JSON.exists() else None

    bench_all = {
        "model": "GPT-SoVITS v2ProPlus",
        "native_sample_rate_hz": 32000,
        "platform": platform.platform(),
        "cpu_fp32": cpu,
        "cuda_fp16": cuda,
        "three_model_comparison": {
            "m5_tts_50m_cpu_mean_rtf": m5.get("cpu_summary", {}).get("mean_rtf") if m5 else None,
            "m5_tts_50m_cuda_mean_rtf": m5.get("gpu_summary", {}).get("mean_rtf") if m5 else None,
            "qwen3_tts_0_6b_cpu_mean_rtf": q3.get("summary", {}).get("cpu_mean_rtf") if q3 else None,
            "qwen3_tts_0_6b_cuda_mean_rtf": q3.get("summary", {}).get("cuda_mean_rtf") if q3 else None,
            "gpt_sovits_v2proplus_cpu_mean_rtf": cpu["mean_rtf"],
            "gpt_sovits_v2proplus_cuda_mean_rtf": cuda["mean_rtf"],
        },
        "free_h": free_h_str(),
    }
    (SAMPLES_DIR / "m0-benchmark.json").write_text(json.dumps(bench_all, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render concise Markdown report
    def fmt_rows(rows: list[dict[str, Any]]) -> str:
        lines = [
            "| Case | Toks (25Hz) | EOS | SR | Dur (s) | Total (ms) | RTF | RMS (dBFS) | Peak (dBFS) | Clip |",
            "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            m = r["wav_metrics"]
            lines.append(
                f"| `{r['id']}` | {r['gen_semantic_len']} | {r['eos_hit']} | {r['sample_rate']} | "
                f"{m['duration_s']:.2f} | {r['timings_ms']['total_ms']:.0f} | {r['rtf']:.4f} | "
                f"{m['rms_dbfs']:.2f} | {m['peak_dbfs']:.2f} | {m['clipping_samples']} |"
            )
        return "\n".join(lines)

    g2p_lines = [
        "| Split | Count | Exact Match | Token Agreement | Recall Agreement |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, v in g2p["summary"].items():
        g2p_lines.append(f"| `{k}` | {v['count']} | {v['exact_matches']}/{v['count']} ({v['exact_match_pct']:.2f}%) | {v['token_agreement_pct']:.2f}% | {v['recall_agreement_pct']:.2f}% |")

    cmp_lines = [
        "| Case | Phon Agreement | PyRef Dur | Rust Dur | SNR (dB) | Best-Lag SNR | STFT L1 (dB) | Log-Mel Cos | Env Corr | Clean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for p in g2p["audio_comparisons"]:
        cm = p["compare_wav"]
        snr = "N/A" if cm["aligned_snr_db"] is None else f"{cm['aligned_snr_db']:.2f}"
        cmp_lines.append(
            f"| `{p['id']}` | {p['token_agreement_pct']:.2f}% | {p['pyref_dur_s']:.2f}s | {p['rust_dur_s']:.2f}s | "
            f"{snr} | {cm['best_lag_snr_db']:.2f} | {cm['stft_log_mag_l1_db']:.2f} | "
            f"{cm['log_mel_cosine_sim']:.5f} | {cm['envelope_20ms_corr']:.4f} | {cm['clean_speech_verdict']} |"
        )

    md = f"""# GPT-SoVITS v2ProPlus Phase M0 CP1 Report

## 1. License & Clean-Room Audit
- **`uv.lock` (`.venv`)**: `{lic['uv_baseline']['package_count']}` packages, `{len(lic['uv_baseline']['gpl_lgpl_agpl_only'])}` GPL/LGPL/AGPL-only, banned module hits: `{lic['uv_baseline']['banned_module_hits']}`
- **Isolated Python 3.12 G2P Ref (`.pyref-g2p-venv`)**: `{lic['pyref_g2p_venv']['package_count']}` packages, `{len(lic['pyref_g2p_venv']['gpl_lgpl_agpl_only'])}` GPL/LGPL/AGPL-only, banned hits: `{lic['pyref_g2p_venv']['banned_module_hits']}`
- **`Cargo.lock`**: `{lic['cargo_workspace']['crate_count']}` crates, `{len(lic['cargo_workspace']['gpl_lgpl_agpl_only'])}` GPL/LGPL/AGPL-only
- **Pretrained weights**: `lj1995/GPT-SoVITS` (`MIT`, rev `{specs['upstream_revision']}`), `TencentGameMate/chinese-hubert-base` (`MIT`), `iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common` (`Apache-2.0`); `hfl/chinese-roberta-wwm-ext-large` (`Apache-2.0`, omitted).

## 2. M0 Audit #1 — `chinese-roberta-wwm-ext-large` Omission Proof
- Static proof (`RVC-Boss/GPT-SoVITS` @ `{rob['static_proof']['upstream_commit']}`, `{rob['static_proof']['file']}` lines `{rob['static_proof']['lines']}`): non-Chinese inputs (`ko`, `en`, `ja`, `yue`) return `torch.zeros((1024, len(phones)), dtype=torch.float32)`.
- `t2s.bert_proj.bias` L2 norm: `{rob['t2s_bert_proj_bias_l2']}` (retained even when BERT features are all zeros).
- Live A/B verification (CPU FP32 across 8 KO/EN/cross-lingual utterances + CUDA FP16 across `ko_eval_01`, `en_eval_01`): **`all_bit_exact = {rob['all_bit_exact']}`**, **`overall_max_abs_err = {rob['overall_max_abs_err']}`** (Stage 1–4 tensors & PCM SHA-256 identical).
- Audit #1 peak RSS (with RoBERTa briefly loaded in isolated child process): `{rob['peak_rss_mb']} MiB`. RoBERTa was unloaded and NEVER loaded in any subsequent stage.

## 3. M0 Audit #2 — Pure-Rust `voice-ko-g2p` Agreement & `compare-wav` Audio Quality
- Reference tooling: `{pyref_toolchain}`
- Phoneme agreement across `{g2p['summary']['all']['count']}` sentences:

{chr(10).join(g2p_lines)}

- End-to-end `v2ProPlus` 32 kHz synthesis comparison (`voice-cli compare-wav`, PyRef G2P vs `voice-ko-g2p`, deterministic greedy `noise_scale=0.0`, `early_stop_num=250`, note `compare-wav` resamples internally to 24 kHz for spectral metrics; 6/6 same-language pairs are bit-identical `clean_speech_verdict=True`):

{chr(10).join(cmp_lines)}

## 4. Sequential M0 Benchmarks (`32 kHz` Native SR, RoBERTa Omitted)

### CPU FP32 (8 threads, peak RSS `{cpu['peak_rss_mb']} MiB`, mean RTF **`{cpu['mean_rtf']:.4f}`**)
{fmt_rows(cpu['rows'])}

### GB10 CUDA FP16 (mem cap `{cuda['cuda_mem_fraction_cap']}`, peak alloc `{cuda['peak_vram_alloc_mb']} MiB`, peak reserved `{cuda['peak_vram_reserved_mb']} MiB`, peak RSS `{cuda['peak_rss_mb']} MiB`, mean RTF **`{cuda['mean_rtf']:.4f}`**)
{fmt_rows(cuda['rows'])}

## 5. Model Inventory & M1 Burn `0.22.1` Safetensors Conversion Plan
- **Total non-Chinese FP16 core size**: **`{specs['total_non_zh_fp16_core_mib']} MiB`** (`{specs['total_non_zh_fp16_core_bytes']:,}` bytes)
  - `chinese-hubert-base/pytorch_model.bin`: `{specs['checkpoint_files']['hubert_weights']['size_mib']} MiB` (`{specs['modules']['cnhubert']['tensor_count']}` tensors, `{specs['modules']['cnhubert']['total_params']:,}` params)
  - `sv/pretrained_eres2netv2w24s4ep4.ckpt`: `{specs['checkpoint_files']['sv_weights']['size_mib']} MiB` (`{specs['modules']['eres2netv2']['tensor_count']}` tensors, `{specs['modules']['eres2netv2']['total_params']:,}` params)
  - `s1v3.ckpt`: `{specs['checkpoint_files']['t2s_weights']['size_mib']} MiB` (`{specs['modules']['t2s_s1v3']['tensor_count']}` tensors, `{specs['modules']['t2s_s1v3']['total_params']:,}` params)
  - `v2Pro/s2Gv2ProPlus.pth`: `{specs['checkpoint_files']['vits_weights']['size_mib']} MiB` (`{specs['modules']['sovits_v2proplus_raw_infer']['tensor_count']}` raw infer tensors / `{specs['modules']['sovits_v2proplus_folded_infer']['tensor_count']}` weight-norm-folded tensors; `{len(specs['sovits_dropped_training_only_keys'])}` training-only `enc_q.*` keys dropped)
- Folding checks: `ERes2NetV2` BN2d fold `max_abs_err = {specs['folding_verification']['eres2netv2_bn2d_fold_max_abs_err']:.3e}`; `SoVITS` weight-norm removal `max_abs_err = {specs['folding_verification']['sovits_weight_norm_remove_max_abs_err']:.3e}`.
- WebGPU `32 MiB` buffer split required: `sv_emb.weight` (`[1024, 20480]`, `80.0 MiB` FP32 / `40.0 MiB` FP16) -> 4-way split `[1024, 5120]` (`20.0 MiB` FP32 / `10.0 MiB` FP16 per part).

## 6. Stage 1–4 Golden Fixtures (`{FIXTURES_DIR}`)
- `all_self_checks_passed`: `{fx['all_self_checks_passed']}`
- Cases: `{', '.join(c['case_id'] for c in fx['cases'])}`

## 7. Host Memory Snapshot (`free -h`)
```text
{free_h_str()}
```
"""
    (SAMPLES_DIR / "m0-report.md").write_text(md, encoding="utf-8")
    return {"report_path": str(SAMPLES_DIR / "m0-report.md"), "benchmark_path": str(SAMPLES_DIR / "m0-benchmark.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Subprocess-isolated GPT-SoVITS v2ProPlus M0 evaluation runner")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=[
            "all",
            "license-audit",
            "model-specs",
            "roberta-audit",
            "g2p-audit",
            "g2p-audio",
            "export-golden",
            "bench-cpu",
            "bench-cuda",
            "report",
        ],
    )
    args = parser.parse_args()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        stages = [
            "license-audit",
            "model-specs",
            "roberta-audit",
            "g2p-audit",
            "g2p-audio",
            "export-golden",
            "bench-cpu",
            "bench-cuda",
            "report",
        ]
        for st in stages:
            print(f"\n=== [{st}] free -h BEFORE ===\n{free_h_str()}", flush=True)
            t0 = time.perf_counter()
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
            print(f"=== [{st}] DONE in {time.perf_counter() - t0:.1f}s; free -h AFTER ===\n{free_h_str()}", flush=True)
        return

    dispatch = {
        "license-audit": stage_license_audit,
        "model-specs": stage_model_specs,
        "roberta-audit": stage_roberta_audit,
        "g2p-audit": stage_g2p_audit,
        "g2p-audio": stage_g2p_audio,
        "export-golden": stage_export_golden,
        "bench-cpu": lambda: stage_bench("cpu"),
        "bench-cuda": lambda: stage_bench("cuda"),
        "report": stage_report,
    }
    res = dispatch[args.stage]()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
