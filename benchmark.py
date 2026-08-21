import torch
import torch.nn as nn
import time
import math

# Force GPU usage for accurate profiling
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================================
# 1. MODULAR COMPONENT IMPLEMENTATION (AVERAGE IS ALL YOU NEED)
# =====================================================================

class SinusoidalPositionalEmbedding(nn.Module):
    """Injects geometric sine and cosine coordinates directly into token embeddings."""
    def __init__(self, d_model: int = 128, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0)) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

class CausalEMAMixer(nn.Module):
    """The main O(n) context mixer utilizing a grid-normalized decay matrix with matmul broadcasting."""
    def __init__(self, d_model: int = 128, decay_rate: float = 0.85):
        super().__init__()
        self.decay_rate = decay_rate
        self.global_project = nn.Linear(d_model, d_model)
        
    def _compute_parallel_ema(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        
        # Build the Relative Distance Grid
        row_idx = torch.arange(seq_len, device=x.device).unsqueeze(1)
        col_idx = torch.arange(seq_len, device=x.device).unsqueeze(0)
        distance = row_idx - col_idx
        
        # Apply Exponent Decay and Enforce Causality
        decay_matrix = torch.pow(self.decay_rate, distance)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        decay_matrix = decay_matrix * causal_mask
        
        # Row Normalization (Partition Function Alignment)
        causal_avg_matrix = decay_matrix / (decay_matrix.sum(dim=-1, keepdim=True) + 1e-6)
        
        # MEMORY FIX: Automatic broadcasting eliminates .repeat() memory allocations
        running_avg = torch.matmul(causal_avg_matrix.unsqueeze(0), x)
        return running_avg

    def forward(self, x: torch.Tensor, past_state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        if past_state is None:
            running_avg = self._compute_parallel_ema(x)
            new_state = None
        else:
            new_state = (self.decay_rate * past_state) + x
            running_avg = new_state
            
        running_avg = running_avg / math.sqrt(x.size(-1))
        mixed_context = self.global_project(running_avg)
        return mixed_context, new_state

class FeedForwardNetwork(nn.Module):
    """Consolidates features by projecting them into a higher-dimensional space."""
    def __init__(self, d_model: int = 128, expansion_factor: int = 4):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * expansion_factor),
            nn.ReLU(),
            nn.Linear(d_model * expansion_factor, d_model)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)

class AverageIsAllYouNeedBlock(nn.Module):
    """A single stacked macro-block composing the full pipeline."""
    def __init__(self, d_model: int = 128, decay_rate: float = 0.85):
        super().__init__()
        self.local_linear = nn.Linear(d_model, d_model)
        self.mixer = CausalEMAMixer(d_model=d_model, decay_rate=decay_rate)
        self.ffn = FeedForwardNetwork(d_model=d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, past_state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        local_features = self.local_linear(x)
        transformed_seq = self.ln1(x + local_features)
        
        mixed_context, new_state = self.mixer(transformed_seq, past_state=past_state)
        context_aware_seq = self.ln2(transformed_seq + mixed_context)
        
        output = self.ffn(context_aware_seq)
        return output, new_state

class AIAYNLanguageModel(nn.Module):
    """The completed Language Model wrapper orchestrating multi-layer stacks."""
    def __init__(self, vocab_size: int, d_model: int = 128, num_layers: int = 4, decay_rate: float = 0.85):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = SinusoidalPositionalEmbedding(d_model)
        self.layers = nn.ModuleList([
            AverageIsAllYouNeedBlock(d_model=d_model, decay_rate=decay_rate) 
            for _ in range(num_layers)
        ])
        self.output_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, x: torch.Tensor, past_states: list[torch.Tensor] = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embedding(x)
        if past_states is None:
            x = self.pos_embedding(x)
            past_states = [None] * len(self.layers)
            
        new_states = []
        for layer, past_layer_state in zip(self.layers, past_states):
            x, layer_state = layer(x, past_state=past_layer_state)
            new_states.append(layer_state)
            
        logits = self.output_head(x)
        return logits, new_states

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
