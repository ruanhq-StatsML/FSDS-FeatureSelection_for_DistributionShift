# Finance + generative (stories) post-training mix with drift-aware reweighting.
# Base recipe: keep TinyStories generative corpus, add a finance shard, and let
# drift_aware modulate the TokenMixer weights when concept drift fires.
#
# Smoke:
#   python prepare_data.py --out data/mix --sources finance stories --token-budget 400000 --synthetic
#   python run_mix_demo.py config/finance_gen_mix.py
#   python finetune_deepseek.py config/finance_gen_mix.py --backend heuristic --shift concept
#   python train_bpe.py config/finance_gen_mix.py --max-iters 100 --device cpu

out_dir = "out/finance_gen_mix"
data_dir = "data/mix"

# ---- data mix (配比) ----
sources = {
    "finance": "data/mix/finance",   # financial / quant language
    "stories": "data/mix/stories",   # generative / TinyStories
}
# Base sampling ratios before any drift gate. Sum is renormalized.
weights = {
    "finance": 0.55,
    "stories": 0.45,
}

# ---- drift-aware post-training gate ----
drift_aware = {
    "enable": True,
    "alpha": 0.05,              # permutation / residual significance level
    "beta": 0.5,                # sample-weight strength from local attribution
    "gamma": 0.40,              # how hard to shrink the drifted source
    "benign_passthrough": True, # benign covariate shift: keep base mix
    "refresh_gate": True,       # emit refresh when concept & strength >= tau
    "tau": 0.55,                # strength is normalized to [0,1] vs min attainable p
    "update_every": 25,         # training steps between drift probes
    "n_perm": 80,               # online permutation budget (offline: 1000+)
    "w_min": 0.15,
    "target_source": "finance", # which mix key to shrink under concept drift
    "seed": 0,
    # Smoke-only: temporarily inject a concept panel (restored after the step).
    "demo_inject_concept": False,
}

# ---- DeepSeek reward + post-training ----
# backend: heuristic (offline) | api (DEEPSEEK_API_KEY) | hf_local (transformers)
deepseek = {
    "enable": True,
    "backend": "heuristic",
    "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "api_base": "https://api.deepseek.com",
    "api_model": "deepseek-chat",
    "api_key_env": "DEEPSEEK_API_KEY",
    "reward": {
        "lambda_base": 1.0,
        "lambda_concept": 0.90,     # source-conditional (finance only)
        "lambda_invariance": 0.12,
        "domain_bias": 0.05,        # mild lexicon bonus — not a hard prior
        "calibrate": "rank",
        "weight_temperature": 0.55,
        "source_floor": 0.20,       # soft starvation guard after concept penalty
        "target_source": "finance",
    },
    "finetune": {
        "method": "weighted_sft",  # or dpo
        "lora_r": 8,
        "max_steps": 20,
    },
}

# Tiny CPU-friendly model (same footprint as speedrun)
n_layer = 4
n_head = 4
n_embd = 128
block_size = 128
dropout = 0.0
bias = False
vocab_size = 50304

batch_size = 16
gradient_accumulation_steps = 1
learning_rate = 3e-3
max_iters = 300
warmup_iters = 30
lr_decay_iters = 300
min_lr = 3e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
decay_lr = True

eval_interval = 50
eval_iters = 10
log_interval = 20
always_save_checkpoint = True
compile = False
device = "cpu"
dtype = "float32"
seed = 1337
pk_path = "out/finance_gen_mix.pk"
