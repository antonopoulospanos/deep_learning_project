import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from accelerate import Accelerator

from preprocessor import load_and_preprocess
from qwen import load_qwen
from flops import total_flops
from functions import evaluate_model, find_semicolon_and_split, get_performance_metrics

# LoRA implementation
class LoRALinear(nn.Module):
    """
    Function to implement Low Rank Adaptation (LoRA) to the LLM's linear layers

    Parameters
    - original_linear (nn.Linear): the original linear layer of the model
    - r (int): the rank of the implementation (determines the dimension of the low rank matrices)
    - alpha (int, optional): scaling factor for the low rank adaptation, defaults to r

    Attributes (those not listed above)
    - A (nn.Parameter): the first low rank matrix 
    - B (nn.parameter): the second low rank matrix

    Returns
    - a tensor representing the result of applying the original linear transformation (base_out) and the scaled LoRA implementation
    """
    def __init__(self, original_linear: nn.Linear, r: int, alpha: int = None):
        super().__init__()
        assert isinstance(original_linear, nn.Linear)
        self.original_linear = original_linear
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False
        in_dim = original_linear.in_features
        out_dim = original_linear.out_features
        self.r = r
        self.alpha = alpha if alpha else r

        device = original_linear.weight.device
        self.A = nn.Parameter(torch.empty(r, in_dim, device=device))
        self.B = nn.Parameter(torch.zeros(out_dim, r, device=device))
        
        # Initialise A with He initialization
        nn.init.kaiming_normal_(self.A, nonlinearity="linear")

    def forward(self, x):
        base_out = self.original_linear(x)
        lora_out = (x @ self.A.T) @ self.B.T
        return base_out + lora_out * (self.alpha / self.r)


model, tokenizer = load_qwen()
lora_rank = 4

# Actually apply LoRA to the model:
for layer in model.model.layers:
    layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=lora_rank)
    layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=lora_rank)
# ^These are the parts that will actually be trained!

# Process the data into sequences of text using the implemented load_and_preprocess function. This returns 800 train examples and 200 validation examples
train_texts, val_texts = load_and_preprocess('../data/lotka_volterra_data.h5')

# ^Each of these is a `list[str]` representing contiguous parts of the time series,
#  in text form (using the LLMTIME scheme).

# Split the loaded 'validation' set in half to make a test set and an actual validation set
test_texts = val_texts[100:] 
val_texts = val_texts[:100] 

# Modified tokenization with chunking
def process_sequences(texts, tokenizer, max_length=512, stride=256):
    """
    Process the text sequences into chunks of tokens with padding when needed

    Parameters
    - texts (list[str]): the list of text to be tokenized
    - tokenizer: the model's tokenizer
    - max_length (int, optional): the maximum context length that the model can use for predictions, default=512
    - stride (int, optional): the stride that the model takes along the text, default=256

    Returns
    - torch.Tensor: a tensor of tokenized sequences, where each sequence has a fixed length of max_length
    """
    all_input_ids = []
    for text in texts:
        # Apply Qwen's tokenization scheme to the text:
        encoding = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        seq_ids = encoding.input_ids[0]

        # Create sliding windows to further divide the data into chunks:
        for i in range(0, len(seq_ids), stride):
            chunk = seq_ids[i : i + max_length]
            if len(chunk) < max_length:
                chunk = torch.cat(
                    [
                        chunk,
                        torch.full((max_length - len(chunk),), tokenizer.pad_token_id),
                    ]
                )
            all_input_ids.append(chunk)
    return torch.stack(all_input_ids)


# Define the maximum context length and then process the train and validation sequences
max_ctx_length = 512 
train_input_ids = process_sequences(
    train_texts, tokenizer, max_ctx_length, stride=max_ctx_length // 2
)
val_input_ids = process_sequences(
    val_texts, tokenizer, max_ctx_length, stride=max_ctx_length
)

batch_size = 4
learning_rate = 1e-5

# use the ADAM optimiser 
optimizer = torch.optim.Adam(
    (p for p in model.parameters() if p.requires_grad), lr=learning_rate
)
train_dataset = TensorDataset(train_input_ids)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) # set up the data loader for the training set and shuffle according to best practises


# Prepare components with Accelerator
accelerator = Accelerator()
model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

print(f'Using device: {accelerator.device}')

# calculate the number of FLOPS that will be required for the following training process and print to the terminal
train_flops = total_flops('t', num_steps_training=1000, batch_size=4, embedding_dim=896, num_tokens=max_ctx_length, num_heads=14, intermediate_dim=4864, output_dim=151936)

print(f"TOTAL FLOPS USED FOR THE FOLLOWING TRAINING PROCESS: {train_flops:.2e}")

def validation():
    """
    Function to track the validation loss during the training process

    Returns
    - avg_val_loss (float): the average validation loss
    """
    model.eval() # set to evaluation mode

    batch_size_val = 1
    val_dataset = TensorDataset(val_input_ids)
    val_loader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=False)

    val_losses = []
    steps_val = 0

    with torch.no_grad(): # do not track gradients
        for (batch_val,) in val_loader:  
            batch_val = batch_val.to(model.device)
            outputs_val = model(batch_val, labels=batch_val)
            loss_val = outputs_val.loss
            val_losses.append(loss_val.item())

            steps_val += 1

            if steps_val > len(val_loader):
                break

    avg_val_loss = np.mean(np.array(val_losses))

    model.train() # set back to train mode to continue with training

    return avg_val_loss


model.train() # set the model to training mode
losses = [] # track training loss
validation_loss = [] # track validation loss
steps = 0
while steps < 1000:
    progress_bar = tqdm(train_loader, desc=f"Steps {steps}")
    for (batch,) in progress_bar:
        optimizer.zero_grad()
        outputs = model(batch, labels=batch)
        loss = outputs.loss
        accelerator.backward(loss)
        optimizer.step()
        steps += 1

        if steps % 100 == 0: # record the train and validation loss every 100 steps
            losses.append(loss.item())
            validation_loss.append(validation())

        progress_bar.set_postfix(loss=loss.item())
        if steps > 1000:
            break

model.eval() # set the model back to evaluation mode

# get the performance metrics of the model for comparison with the untrained model
trained_avg_mse_prey, trained_avg_mse_predator, trained_avg_mae_prey, trained_avg_mae_predator = get_performance_metrics(model, tokenizer)

print("The average MSE between predicted and true prey population for the TRAINED model is: ", trained_avg_mse_prey)
print("The average MSE between predicted and true predator population for the TRAINED model is: ", trained_avg_mse_predator)
print()
print("The average MAE between predicted and true prey population for the TRAINED model is: ", trained_avg_mae_prey)
print("The average MAE between predicted and true predator population for the TRAINED model is: ", trained_avg_mae_predator)

# plot the loss curves for the model 

plt.plot(np.arange(0,1000, 100), losses, label='Training loss')
plt.plot(np.arange(0,1000, 100), validation_loss, label='Validation loss')
plt.xlabel("Step" , fontsize=16)
plt.ylabel("Loss (Cross entropy)", fontsize=16)
plt.title("Loss Curves for Batch Size = 4")
plt.legend(fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.show()
