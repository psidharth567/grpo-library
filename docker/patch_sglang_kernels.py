"""Make SGLang's optional `kernels` hub registration tolerant (build-time patch)."""

import pathlib
import textwrap

for p in pathlib.Path("/opt/venv").glob(
    "lib/python*/site-packages/sglang/srt/utils/hf_transformers_patches.py"
):
    txt = p.read_text()
    if "from kernels import LayerRepository" not in txt:
        print(f"no LayerRepository import in {p}, skip")
        continue
    guard = textwrap.dedent("""
    # --- grpo-library patch: make kernels optional ---
    try:
        from kernels import LayerRepository  # type: ignore
    except Exception as _e:
        print(f"[grpo] kernels import suppressed: {_e}")
        class LayerRepository:  # dummy
            def __init__(self, *a, **kw): pass
            def __call__(self, *a, **kw): return lambda x: x
    """).strip()
    p.write_text(txt.replace("from kernels import LayerRepository", guard))
    print(f"patched {p}")
