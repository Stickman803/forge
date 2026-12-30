# Building, packing and running

Set `FORGE_ROCM` first; the README lists all variables. Every build script takes an output folder as its first argument and otherwise writes to `%FORGE_HOME%`.

## Tests

```
exec\build_serve.bat
python -m pytest
```

The slow ones compile C++ and then run it. No test launches a kernel on a card. Some skip themselves:

- `exec/test_glimmer_front.py` and most of `exec/test_qwen_front.py` need those models' tokenizers under `FORGE_MODELS_DIR`.
- Tests of pack scripts need the original weights.
- Tests for GGUF, safetensors and pictures need `gguf`, `safetensors`, `Pillow` and `opencv-python`.
- `p2p/test_install_rt.py` needs the exact HIP runtime build it patches.
- The instruction-name audit runs only when `FORGE_ISA_TXT` names a text version of AMD's RDNA 2 ISA guide.

Kernel checks on the CPU, outside pytest:

```
core\ops\compile_check.bat
mem\host_check.bat
exec\relay_check.bat
```

## Packs

Packs are laid out for one split and one set of cards. The scripts expect the original checkpoints in these folders of `FORGE_MODELS_DIR`:

| Model | Script |
|---|---|
| Glimmer, `muse-glimmer-1.5/int4` | `bench/real_split.py pack`, `exec/pack_glimmer_3card.py` |
| Qwen4 | `exec/models/qwen4/real_qwen.py pack`, `draft_pack.py` for the drafter |
| Mistral 5 Nano | `exec/models/mistral5/real_mistral.py pack`, then `light_mistral.py` for FP6 rows |
| MiniCPM-o 5.5, `minicpm-o-5.5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf` | `exec/models/minicpmo55/pack_minicpmo55.py` |

There is no pack script for LFM3 here. `lfm3_fpack_loader.hpp` and `fpack_format.hpp` describe the format it reads.

## Serving

```
python exec/server.py --model-dir MODEL --port 8080 --engine "forge_engine.exe --backend hip --hip-dll forge_hip_split3.dll --drafter-dll forge_hip_split3.dll --model-dir MODEL --hub-pack HUB.pack --twin-pack TWIN.pack"
```

`MODEL` holds the tokenizer and `chat_template.jinja`, or `tekken.json`. Set `HIP_VISIBLE_DEVICES` to the cards the backend uses, or it refuses to start. The flags differ by backend; `exec/forge_engine.cpp` parses them near the top of `main`.

To try the server without a card, `exec/test_serve_e2e.py` starts it with the deterministic stand-in backend.

MiniCPM-o 5.5 is served by llama.cpp-omni instead, with Forge behind `llama_decode`: [HOOK.md](../exec/models/minicpmo55/HOOK.md). Strata's server can use any of the other backends through `forge_door.exe`: [integrations/strata](../integrations/strata/README.md).

## Direct peer writes

Optional. Read [p2p-wddm.md](p2p-wddm.md) first, then run `python p2p/install_rt.py` and set `FORGE_HIP_BIN` to the folder it made.
