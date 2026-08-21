import torch
import torch.nn as nn
import math

class SinusoidalPositionalEmbedding(nn.Module):
    """
    Injects geometric sine and cosine coordinates directly into token embeddings.
    Allows downstream linear layers to maintain absolute sequence timeline awareness.
    """
    def __init__(self, d_model: int = 128, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Calculate frequency log-space scale
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Fill even dimensions with sine, odd dimensions with cosine waves
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer so it moves with the model device but isn't trained
        self.register_buffer('pe', pe.unsqueeze(0)) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]

class CausalEMAMixer(nn.Module):
    """
    Multi-Head O(n) context mixer. Replaces self-attention with head-specific physical
    time-distance grids filtered by exponential moving average decay rates.
    Supports a dual-mode execution path for parallel training and O(1) inference caching.
    """
    def __init__(self, d_model: int = 128, num_heads: int = 4, decay_rates: list[float] | float = (0.50, 0.85, 0.95, 0.99)):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Support either a single scalar decay_rate or a tuple/list of rates
        if isinstance(decay_rates, (int, float)):
            decay_rates = [float(decay_rates)] * num_heads
        elif len(decay_rates) != num_heads:
            raise ValueError(f"Length of decay_rates ({len(decay_rates)}) must equal num_heads ({num_heads})")

        # Register decay_rates tensor buffer: shape (num_heads, 1, 1) for broadcasting
        decay_tensor = torch.tensor(decay_rates, dtype=torch.float32).view(num_heads, 1, 1)
        self.register_buffer('decay_rates', decay_tensor)
        self.decay_rate = decay_rates[0] if len(decay_rates) > 0 else 0.85  # backwards-compatibility attribute

        self.global_project = nn.Linear(d_model, d_model)
        
    def _compute_parallel_ema(self, x: torch.Tensor) -> torch.Tensor:
        """Calculates rolling historical averages for all positions across heads simultaneously."""
        batch_size, seq_len, d_model = x.shape
        
        # Reshape input to [batch_size, num_heads, seq_len, head_dim]
        x_heads = x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Step 1: Build the Relative Distance Grid [seq_len, seq_len]
        row_idx = torch.arange(seq_len, device=x.device).unsqueeze(1)
        col_idx = torch.arange(seq_len, device=x.device).unsqueeze(0)
        distance = (row_idx - col_idx).unsqueeze(0)  # [1, seq_len, seq_len]
        
        # Step 2: Apply Exponent Decay across heads and Enforce Causality
        # self.decay_rates: [num_heads, 1, 1] -> decay_matrix: [num_heads, seq_len, seq_len]
        decay_matrix = torch.pow(self.decay_rates, distance)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).unsqueeze(0)
        decay_matrix = decay_matrix * causal_mask
        
        # Step 3: Row Normalization (Partition Function Alignment) per head
        causal_avg_matrix = decay_matrix / (decay_matrix.sum(dim=-1, keepdim=True) + 1e-6)
        
        # Step 4: Batch Matmul: [1, num_heads, seq_len, seq_len] x [batch, num_heads, seq_len, head_dim]
        running_avg = torch.matmul(causal_avg_matrix.unsqueeze(0), x_heads)
        
        # Reshape back to [batch_size, seq_len, d_model]
        running_avg = running_avg.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return running_avg

    def forward(self, x: torch.Tensor, past_state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        # If no past state is provided, execute Parallel Training Mode
        if past_state is None:
            running_avg = self._compute_parallel_ema(x)
            new_state = None
        else:
            # Execute Recurrent O(1) Inference Mode across heads
            # Reshape x to [batch, num_heads, head_dim]
            batch_size = x.size(0)
            x_heads = x.view(batch_size, self.num_heads, self.head_dim)
            
            # past_state shape: [batch, num_heads, head_dim]
            decay = self.decay_rates.view(1, self.num_heads, 1)
            new_state = (decay * past_state) + x_heads
            running_avg = new_state.view(batch_size, 1 if x.dim() == 3 and x.size(1) == 1 else -1, self.d_model)
            
        # Apply standard scale balancing and project globally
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
    """
    A single stacked macro-block composing the full operational pipeline:
    Pre-Transformation (Booster) -> Multi-Head Causal Context Mixing -> Dual-Stream Residuals -> FFN.
    """
    def __init__(self, d_model: int = 128, num_heads: int = 4, decay_rates: list[float] | float = (0.50, 0.85, 0.95, 0.99), decay_rate: float = None):
        super().__init__()
        if decay_rate is not None:
            decay_rates = decay_rate
        self.local_linear = nn.Linear(d_model, d_model)
        self.mixer = CausalEMAMixer(d_model=d_model, num_heads=num_heads, decay_rates=decay_rates)
        self.ffn = FeedForwardNetwork(d_model=d_model)
        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, past_state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        # Stream 1: Local Pre-Transformation Signal Booster + LayerNorm1 Residual
        local_features = self.local_linear(x)
        transformed_seq = self.ln1(x + local_features)
        
        # Stream 2: Multi-Head Causal Context Mixing Pass
        mixed_context, new_state = self.mixer(transformed_seq, past_state=past_state)
        
        # Merge Streams: Dual-Stream Broadcast Addition + LayerNorm2 Residual
        context_aware_seq = self.ln2(transformed_seq + mixed_context)
        
        # Final Compilation Pass
        output = self.ffn(context_aware_seq)
        return output, new_state

class AIAYNLanguageModel(nn.Module):
    """
    The completed Language Model wrapper orchestrating multi-layer block stacks,
    embeddings, position anchors, and vocabulary token projection heads.
    """
    def __init__(self, vocab_size: int, d_model: int = 128, num_layers: int = 4, num_heads: int = 4, decay_rates: list[float] | float = (0.50, 0.85, 0.95, 0.99), decay_rate: float = None):
        super().__init__()
        if decay_rate is not None:
            decay_rates = decay_rate
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = SinusoidalPositionalEmbedding(d_model)
        
        # Stack modular architecture blocks
        self.layers = nn.ModuleList([
            AverageIsAllYouNeedBlock(d_model=d_model, num_heads=num_heads, decay_rates=decay_rates) 
            for _ in range(num_layers)
        ])
        
        self.output_head = nn.Linear(d_model, vocab_size)
        
    def forward(self, x: torch.Tensor, past_states: list[torch.Tensor] = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # 1. Continuous Embedding Space Translation
        x = self.embedding(x)
        
        # 2. Inject Sinusoidal Time Anchors (Only if running batch training mode)
        if past_states is None:
            x = self.pos_embedding(x)
            past_states = [None] * len(self.layers)
            
        new_states = []
        
        # 3. Step Layer-by-Layer through Modular Blocks
        for layer, past_layer_state in zip(self.layers, past_states):
            x, layer_state = layer(x, past_state=past_layer_state)
            new_states.append(layer_state)
            
        # 4. Map back to vocabulary probabilities
        logits = self.output_head(x)
        return logits, new_states

if __name__ == "__main__":
    # Test Parameters
    V_SIZE = 50       # Vocabulary dimensions
    B_SIZE = 4        # Batch length
    S_LEN = 64        # Input Sequence length
    D_MOD = 128       # Hidden layer dimensions
    
    # Initialize your model
    model = AIAYNLanguageModel(vocab_size=V_SIZE, d_model=D_MOD, num_layers=4)
    
    # Simulate artificial text batch inputs
    mock_batch = torch.randint(0, V_SIZE, (B_SIZE, S_LEN))
    
    # Parallel training pass execution
    logits, _ = model(mock_batch)
    print(f"Parallel Training Output Matrix Shape: {logits.shape}") 
    # Confirms expected shape output: torch.Size([4, 64, 50]) -> [Batch, Seq_Len, Vocab]
    
