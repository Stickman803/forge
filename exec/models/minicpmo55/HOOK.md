# Forge inside llama-omni-server

`llama_forge_hook.patch` puts the Forge DLL behind `llama_context` in [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni). It touches nothing in `omni.cpp`, Whisper, vision, `minicpmtts`, Token2Wav or the `/backend` WebSocket. Without `LLAMA_FORGE_DLL` in the environment the server behaves as before.

| llama call | with Forge |
|---|---|
| `llama_decode` | `forge_mo55_decode`: tokens or 2048-wide embeddings, three position axes |
| `llama_get_logits(_ith)` | only the rows whose `batch.logits` was set, or the last row |
| `llama_get_embeddings(_ith)` | the final hidden state of every row, when `llama_set_embeddings` is on |
| `llama_memory_seq_rm / seq_add / clear / pos_min / pos_max` | `kv_remove / kv_shift / clear / kv_range`, with the tail rule of llama.cpp's hybrid memory |
| `llama_state_seq_*` with `PARTIAL_ONLY` | one of three recurrent snapshots kept on the cards; the bytes returned are a small ticket |

llama.cpp then keeps neither a KV cache nor a compute buffer for this model. The other llama contexts (`minicpmtts`) are untouched, because only `qwen35moe` is taken.

Not carried over: the O5 window mode `context`, which rebuilds in a second sequence, and session files. One server holds one conversation, as `-np 1` already does.

## Put it in

The patch was made against llama.cpp-omni commit `3bc9f6e560cb`. `FORGE` is the root of this repository.

```bat
cd /d %LLAMA_OMNI_DIR%
git apply --ignore-whitespace "%FORGE%\exec\models\minicpmo55\llama_forge_hook.patch"
cmake --build build-hip --target llama-omni-server -j 10
```

## Start it

Keep your usual command line, but use `-ngl 0 --no-repack` and set these first:

```bat
set "LLAMA_FORGE_DLL=%FORGE_HOME%\minicpmo55\forge_minicpmo55.dll"
set "LLAMA_FORGE_PACK=%FORGE_MODELS_DIR%\forge\minicpmo55.pack"
set "LLAMA_PREFETCH_LIMIT=0"
set "OMNI_TTS_DEVICE=ROCm2"
set "MTMD_BACKEND_DEVICE=ROCm2"
set "Omni_BACKEND_DEVICE=ROCm2"
```

The last three put the talker, Whisper and vision on a third card, here an RX 6600. **Check which card that is.** HIP on Windows takes the cards named in `HIP_VISIBLE_DEVICES` but ignores their order, so the third card stayed `ROCm2` whatever the variable said. Voice models on a card that Forge has already filled spill into system memory; the README shows what that costs.

Token2Wav needs the same care. The server passes it a fixed `"gpu:0"` in `create_session_octx` (`tools/server/ws_handler.cpp`), a card Forge has filled. Change that argument to the third card, `"gpu:2"`; this patch does not.

`-ngl 0 --no-repack` with the prefetch off leaves the GGUF's LLM weights mapped and unread. Without `--no-repack` llama.cpp would copy about 19 GB of them into RAM. The server loads `minicpmtts` with its own layer count.

| Variable | Meaning | Default |
|---|---|---|
| `LLAMA_FORGE_BUS_FIRST`, `LLAMA_FORGE_BUS_SECOND` | PCI buses of the two cards | 3 and 6 |
| `LLAMA_FORGE_SPLIT` | layers on the first card | chosen from the pack, 20 on two equal cards |
| `FORGE_MO55_STAY_MS` | longest time a card is kept awake after a pass, 0 for never | 100 |
