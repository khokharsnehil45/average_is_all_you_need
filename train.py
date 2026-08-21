import torch
import torch.nn as nn
import torch.optim as optim
import math
from datasets import load_dataset

# Force GPU usage if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from model import AIAYNLanguageModel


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
