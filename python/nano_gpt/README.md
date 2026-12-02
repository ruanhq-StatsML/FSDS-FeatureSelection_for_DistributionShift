# Tiny nanoGPT (char-level)

Self-contained port of the pasted nanoGPT snippets, with the two bugs fixed (`Lineaer` → `Linear`, `att @ V` → `att @ v`), plus a full `GPT` + CPU-friendly trainer.

```bash
python train.py --iters 800 --out out/nano_gpt.pk
```

The `.pk` is a pickle with `model_state`, `config`, `stoi`/`itos`, `best_val_loss`, and a short `sample`. Default data: Tiny Shakespeare (`data/input.txt`).

The pasted FineWeb / TokenMixer / karpathy `train.py` stack is left out on purpose: this environment has no GPU, and a full OpenWebText-scale run is not what a `.pk` smoke checkpoint needs. Swap in a tokenised corpus and raise `n_layer` / `n_embd` when you have a GPU.
