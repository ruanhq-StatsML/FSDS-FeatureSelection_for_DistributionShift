# Full GPT-2 124M recipe (needs GPU). Same TokenMixer data interface.
# python train_bpe.py config/gpt2_124m.py

out_dir = "out/gpt2_124m"
data_dir = "data/mix"
sources = {
    "web": "data/mix/web",
    "wiki": "data/mix/wiki",
    "stories": "data/mix/stories",
}
weights = {"web": 0.5, "wiki": 0.3, "stories": 0.2}

n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
dropout = 0.0
bias = False
vocab_size = 50304

batch_size = 12
gradient_accumulation_steps = 40  # ≈ 480k tokens/iter with world_size=1
learning_rate = 6e-4
max_iters = 600000
warmup_iters = 2000
lr_decay_iters = 600000
min_lr = 6e-5
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True

eval_interval = 2000
eval_iters = 200
log_interval = 10
always_save_checkpoint = True
compile = True
device = "cuda"
dtype = "bfloat16"
seed = 1337
pk_path = "out/gpt2_124m.pk"
