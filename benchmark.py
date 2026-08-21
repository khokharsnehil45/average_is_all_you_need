import torch
import torch.nn as nn
import time
import math

# Force GPU usage for accurate profiling
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from model import AIAYNLanguageModel


# =====================================================================
# 2. BASELINE TRANSFORMER (STANDARD DEBATE COUNTERPART)
# =====================================================================

class BaselineTransformer(nn.Module):
    """A standard causal Transformer Decoder with matching parameter scale."""
    def __init__(self, vocab_size, d_model=128, num_layers=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = SinusoidalPositionalEmbedding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=4, 
            dim_feedforward=d_model * 4, 
            activation='relu',
            batch_first=True,
            norm_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        batch_size, seq_len = x.shape
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        
        x = self.embedding(x)
        x = self.pos_embedding(x)
        x = self.transformer(x, mask=mask, is_causal=True)
        return self.output_head(x)

# =====================================================================
# 3. PROFILING AND EXECUTION HARNESS
# =====================================================================

def profile_model(model, batch_size, seq_len, vocab_size, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    
    # Warmup iterations to eliminate execution spikes
    for _ in range(3):
        out = model(x)
        if isinstance(out, tuple): out = out[0]
        loss = out.sum()
        loss.backward()
        model.zero_grad()
        
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Precise Timing Events
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    out = model(x)
    if isinstance(out, tuple): out = out[0]
    loss = out.sum()
    loss.backward()
    end_event.record()
    
    torch.cuda.synchronize()
    
    elapsed_time_ms = start_event.elapsed_time(end_event)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    
    model.zero_grad()
    return elapsed_time_ms, peak_vram_mb

if __name__ == "__main__":
    if device.type != "cuda":
        print("⚠️ WARNING: A CUDA-enabled GPU is required to accurately profile speed/VRAM metrics.")
        exit()

    # Configuration Metrics
    VOCAB_SIZE = 100
    BATCH_SIZE = 16
    D_MODEL = 128
    NUM_LAYERS = 4
    SEQUENCE_LENGTHS = [64, 256, 512, 1024, 2048]
    
    # Instantiate Models
    aiayn_model = AIAYNLanguageModel(vocab_size=VOCAB_SIZE, d_model=D_MODEL, num_layers=NUM_LAYERS).to(device)
    transformer_model = BaselineTransformer(vocab_size=VOCAB_SIZE, d_model=D_MODEL, num_layers=NUM_LAYERS).to(device)
    
    print(f"\n| {'Seq Len':<8} | {'Transformer Time (ms)':<22} | {'AIAYN Time (ms)':<16} | {'Transformer VRAM (MB)':<22} | {'AIAYN VRAM (MB)':<16} |")
    print("|" + "-"*9 + "|" + "-"*24 + "|" + "-"*18 + "|" + "-"*24 + "|" + "-"*18 + "|")
    
    for seq_len in SEQUENCE_LENGTHS:
        tf_time, tf_vram = profile_model(transformer_model, BATCH_SIZE, seq_len, VOCAB_SIZE, device)
        ai_time, ai_vram = profile_model(aiayn_model, BATCH_SIZE, seq_len, VOCAB_SIZE, device)
        
        print(f"| {seq_len:<8} | {tf_time:<22.2f} | {ai_time:<16.2f} | {tf_vram:<22.2f} | {ai_vram:<16.2f} |")
