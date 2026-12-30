# Picture lists for Strata

`picture_list.patch` lets [Strata](https://github.com/Stickman803/Strata)'s server hand a Forge door the paths of its encoded pictures instead of a copy of them.

A chat sends every picture again on each turn. Without the patch the server joins all the encoded pictures into one file, and the door cuts that file back up. With it the server writes a short list:

```
SVEL1
2520 D:\cache\3f0c....sve
2520 D:\cache\9a71....sve
```

One line a picture, in prompt order: the number of embedding rows, a space, the path. The file is UTF-8 with `\n` line ends.

- The server writes a list only when the engine's `INFO` line says `picture_list=1`. `exec/forge_door.cpp` says so whenever its engine reads pictures. Every other engine keeps getting the joined file, and the door still reads both.
- A file named on a waiting request's list is not deleted from the server's cache.

Over 19 turns with one more 1920x1080 picture each, server and door together wrote 31 MB to disk instead of 6.38 GB. [docs/benchmarks.md](../../docs/benchmarks.md#qwen4-chats-with-many-pictures) has the latencies.

## Apply it

```
cd Strata
git apply path\to\forge\integrations\strata\picture_list.patch
cd terminal
python -m pytest serve/test_picture_list.py serve/test_vision_cache.py
```

It was made for and tested on `main` of the fork linked above, commit `7f7dda380`. It does not apply to `main` of [Niko1221/Strata](https://github.com/Niko1221/Strata) as of commit `60ae5d102`, where that part of the server has changed.

`exec\build_serve.bat` builds `forge_door.exe`. It speaks Strata's engine protocol on stdin and stdout and starts the Forge engine itself:

```
forge_door.exe --serve --stops 2 --patch 10 --forge forge_engine.exe --backend hip --hip-dll ... --forge-end
```

`--stops` takes the model's stop token ids and `--patch` the id of its picture placeholder token.
