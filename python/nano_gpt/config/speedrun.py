# 速成: CPU/单卡几分钟跑通 → out/speedrun.pk
# 数据: TinyStories ~2M BPE tokens (prepare_data.py --sources stories --token-budget 2000000)

out_dir = "out/speedrun"
data_dir = "data/mix"
sources = {"stories": "data/mix/stories"}
weights = {"stories": 1.0}

# tiny model (not 124M)
n_layer = 4
n_head = 4
n_embd = 128
block_size = 128
dropout = 0.0
bias = False
vocab_size = 50304  # GPT-2 rounded

batch_size = 16
gradient_accumulation_steps = 1
learning_rate = 3e-3
max_iters = 500
warmup_iters = 50
lr_decay_iters = 500
min_lr = 3e-4
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
decay_lr = True

eval_interval = 100
eval_iters = 20
log_interval = 20
always_save_checkpoint = True
compile = False
device = "cuda"  # falls back to cpu in train.py
dtype = "float32"
seed = 1337
pk_path = "out/speedrun.pk"
