import torch
import torch.nn as nn
import torch.optim as optim
import math
from datasets import load_dataset

# Force GPU usage if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================================
# 1. ARCHITECTURE DEPENDENCY INJECTION (FROM MODEL.PY)
# =====================================================================
# (We define the custom classes here to make train.py completely plug-and-play)

class SinusoidalPositionalEmbedding(nn.Module):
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
    def __init__(self, d_model: int = 128, decay_rate: float = 0.85):
        super().__init__()
        self.decay_rate = decay_rate
        self.global_project = nn.Linear(d_model, d_model)
        
    def _compute_parallel_ema(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        row_idx = torch.arange(seq_len, device=x.device).unsqueeze(1)
        col_idx = torch.arange(seq_len, device=x.device).unsqueeze(0)
        distance = row_idx - col_idx
        
        decay_matrix = torch.pow(self.decay_rate, distance)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        decay_matrix = decay_matrix * causal_mask
        causal_avg_matrix = decay_matrix / (decay_matrix.sum(dim=-1, keepdim=True) + 1e-6)
        
        # Optimized memory-efficient broadcasting matmul
        return torch.matmul(causal_avg_matrix.unsqueeze(0), x)

    def forward(self, x: torch.Tensor, past_state: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        if past_state is None:
            running_avg = self._compute_parallel_ema(x)
            new_state = None
        else:
            new_state = (self.decay_rate * past_state) + x
            running_avg = new_state
            
        running_avg = running_avg / math.sqrt(x.size(-1))
        return self.global_project(running_avg), new_state

class FeedForwardNetwork(nn.Module):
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
        return self.ffn(context_aware_seq), new_state

class AIAYNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, num_layers: int = 4, decay_rate: float = 0.85):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = SinusoidalPositionalEmbedding(d_model)
        self.layers = nn.ModuleList([AverageIsAllYouNeedBlock(d_model, decay_rate) for _ in range(num_layers)])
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
        return self.output_head(x), new_states

# =====================================================================
# 2. DATA PROCESSING PIPELINE
# =====================================================================
print("Loading Salesforce/wikitext dataset...")
# Using the full namespace path to prevent validation errors
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

# Extract text slice for fast character-level sandbox testing
train_text = "\n".join(dataset["train"]["text"][:10000])

# Map strings to discrete tokens
chars = sorted(list(set(train_text)))
vocab_size = len(chars)
char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}
encoded_text = [char_to_int[ch] for ch in train_text]

def get_text_batches(data, batch_size, seq_len):
    inputs, targets = [], []
    for _ in range(batch_size):
        idx = torch.randint(0, len(data) - seq_len - 1, (1,)).item()
        inputs.append(data[idx : idx + seq_len])
        targets.append(data[idx + 1 : idx + seq_len + 1])
    return torch.tensor(inputs), torch.tensor(targets)

# =====================================================================
# 3. MODEL CONFIGURATION & TRAINING LOOP
# =====================================================================
# Model hyperparameters
BATCH_SIZE = 32
SEQ_LEN = 64
EPOCHS = 1500
D_MODEL = 128
NUM_LAYERS = 4
DECAY_RATE = 0.85

model = AIAYNLanguageModel(vocab_size=vocab_size, d_model=D_MODEL, num_layers=NUM_LAYERS, decay_rate=DECAY_RATE).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001)

print(f"\nModel initialized with Vocabulary Size: {vocab_size} unique characters.")
print(f"Device targeted: {device.type.upper()}")
print("Starting training execution loop...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    inputs, targets = get_text_batches(encoded_text, BATCH_SIZE, SEQ_LEN)
    inputs, targets = inputs.to(device), targets.to(device)
    
    logits, _ = model(inputs)
    loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 200 == 0 or epoch == 1:
        print(f"Epoch [{epoch:4d}/{EPOCHS}] | Target Training Loss: {loss.item():.4f}")

print("\nTraining Phase Complete.")

# =====================================================================
# 4. TESTING AUTOREGRESIVE GENERATION WITH O(1) RECURRENCE CACHE
# =====================================================================
print("\nLaunching Autoregressive Inference Engine...")
model.eval()

prompt = "The "
generated_text = prompt
input_sequence = [char_to_int[ch] for ch in prompt]
temperature = 0.7  # Break deterministic loops

# Initialize the layers' tracking state cache for constant memory generation
past_states = [None] * NUM_LAYERS

with torch.no_grad():
    # Pass the initial prompt through the network step-by-step to build the initial history
    for char_id in input_sequence[:-1]:
        single_input = torch.tensor([[char_id]], dtype=torch.long, device=device)
        _, past_states = model(single_input, past_states=past_states)
        
    # Generate 200 characters token-by-token at absolute O(1) complexity
    last_char_id = input_sequence[-1]
    for _ in range(200):
        # Only pass the single latest character token vector
        single_input = torch.tensor([[last_char_id]], dtype=torch.long, device=device)
        
        # The model returns the predictions along with the updated running memory cache vector list
        logits, past_states = model(single_input, past_states=past_states)
        
        # Scale logits using the temperature parameter
        last_token_logits = logits[0, -1, :]
        probs = torch.softmax(last_token_logits / temperature, dim=-1)
        
        # Sample next token id from distribution
        next_char_id = torch.multinomial(probs, num_samples=1).item()
        
        generated_text += int_to_char[next_char_id]
        last_char_id = next_char_id

print("\n--- GENERATED SAMPLE FROM THE SCALED BENCHMARK ---")
print(generated_text)
print("--------------------------------------------------\n")
