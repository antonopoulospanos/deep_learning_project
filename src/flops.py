def calc_flops_embedding(embedding_dim, num_tokens):
    """
    Function to calculate the number of FLOPS for the word embeddings

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops = embedding_dim * num_tokens # just considering the FLOPS from adding positional encodings to token embeddings (elementwise addition where a sum is 1 FLOP)
    
    return flops

def calc_flops_rms_norm(embedding_dim, num_tokens):
    """
    Function to calculate the number of FLOPS for the RMSNorm layer norm operation

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_sum_sq_div = num_tokens * (2 * embedding_dim + 1) # FLOPS from 1/N * sumsq(a_i)
    flops_add_epsilon = num_tokens # + epsilon to this vector
    flops_sqrt = 10 * num_tokens # element wise sqrt
    flops_div = embedding_dim * num_tokens # element wise division of the input
    flops_gamma_scale = embedding_dim * num_tokens # scaling each element by gamma

    flops = flops_sum_sq_div + flops_add_epsilon + flops_sqrt + flops_div + flops_gamma_scale
    
    return flops

def calc_flops_residual_connections(embedding_dim, num_tokens):
    """
    Function to calculate the number of FLOPS for the residual connections

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_attn_connection = embedding_dim * num_tokens # the residual connection (sum) between the multi head self attention block
    flops_mlp_connection = embedding_dim * num_tokens # the residual connection (sum) between the parallel mlp

    flops = flops_attn_connection + flops_mlp_connection
    
    return flops

def calc_flops_multihead_attn(embedding_dim, num_tokens, num_heads):
    """
    Function to calculate the number of FLOPS for the multi head self attention calculations

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - num_heads (int): the number of heads in the multi head self attention

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_qkv = num_heads * 3 * ( 2 * (embedding_dim**2) * num_tokens / num_heads + 
                                 embedding_dim * num_tokens / num_heads  ) # FLOPS from computing the keys, queries and values matrices for all heads

    flops_softmax_arg = num_heads * ( 2 * embedding_dim * (num_tokens) ** 2 / num_heads + 10) # FLOPS from computing the softmax argument (K_h^T Q_h / sqrt(D_q)) for all heads

    flops_apply_softmax = num_heads * ( 12 * (num_tokens**2) - num_tokens ) # FLOPS from applying the softmax function for all heads

    flops_sa = num_heads * ( 2 * embedding_dim * (num_tokens**2) / num_heads - embedding_dim * num_tokens / num_heads ) # FLOPS from computing the self attention (Values * softmax) for all heads

    flops_linear_transform = 2 * num_tokens * (embedding_dim**2) - embedding_dim * num_tokens # FLOPS from the final linear transformation

    flops_masking = num_heads * num_tokens * num_tokens # FLOPS from the attention masking for all heads

    flops = flops_qkv + flops_softmax_arg + flops_apply_softmax + flops_sa + flops_linear_transform + flops_masking
    
    return flops


def calc_flops_mlp(embedding_dim, num_tokens, intermediate_dim):
    """
    Function to calculate the number of FLOPS for the multi layer perceptron

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - intermediate_dim (int): the dimension of the intermediate layer

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_gate_proj = intermediate_dim * (2 * embedding_dim - 1) # FLOPS from the gate projection linear transformation
    flops_silu = 12 * intermediate_dim # FLOPS from applying the SiLU activation function per element ( x/[1+e^-x] )
    flops_up_proj = flops_gate_proj # FLOPS from applying the up projection (same as gate projection)
    flops_mul = intermediate_dim # FLOPS from element wise multiplication between up projection and gate projection that has been passed through SiLU
    flops_down_proj = embedding_dim * (2 * intermediate_dim - 1) # FLOPS from the down projection
    
    flops = num_tokens * (flops_gate_proj + flops_silu + flops_up_proj + flops_mul + flops_down_proj) # above was per token so multiply by number of tokens for total
    
    return flops

def calc_flops_attention_block(embedding_dim, intermediate_dim, num_tokens, num_heads):
    """
    Function to calculate the number of FLOPS for the full attention block/transformer layer

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - intermediate_dim (int): the dimension of the intermediate layer
    - num_tokens (int): the number of tokens
    - num_heads (int): the number of heads in the multi head self attention

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_input_norm = calc_flops_rms_norm(embedding_dim, num_tokens) # FLOPS from the input layernorm
    flops_attention = calc_flops_multihead_attn(embedding_dim, num_tokens, num_heads) # FLOPS from the multi head self attention
    flops_post_attn_norm = flops_input_norm # FLOPS from the post attention layernorm
    flops_mlp = calc_flops_mlp(embedding_dim, num_tokens, intermediate_dim) # FLOPS from the mlp
    flops_residual_connection = calc_flops_residual_connections(embedding_dim, num_tokens) # FLOPS from the two residual connections per transformer layer
    
    flops = flops_input_norm + flops_attention + flops_post_attn_norm + flops_mlp + flops_residual_connection 
    
    return flops


def calc_flops_output_layer(embedding_dim, num_tokens, output_dim):
    """
    Function to calculate the number of FLOPS for the output layer

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - output_dim (int): the dimension of the output layer

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops = 2 * output_dim * num_tokens * embedding_dim + output_dim * num_tokens # FLOPS from the matrix multiplication and bias addition for the output layer
    
    return flops

def calc_flops_lora(embedding_dim, num_tokens, lora_rank):
    """
    Function to calculate the number of FLOPS for the Low Rank Adaptation (LoRA) implementation

    Parameters
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - lora_rank (int): the rank of the LoRA implementation

    Returns
    - flops (int): the total number of FLOPS from this part of the model
    """
    flops_q_proj = 4 * num_tokens * embedding_dim * lora_rank - num_tokens * lora_rank + num_tokens * embedding_dim # FLOPS from multiplying the input, A, and B LoRA matrices, scaling, and adding back to the original output
    flops_v_proj = flops_q_proj # FLOPS for v_proj are the same as for q_proj above

    flops = 24 * (flops_q_proj + flops_v_proj) # 24 transformer layers so 24 LoRA implementations

    return flops

def flops_forward_pass(batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank):
    """
    Function to calculate the number of FLOPS for a forward pass in the training loop

    Parameters
    - batch_size (int): the number of systems in a batch
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - num_heads (int): the number of heads in the multi head self attention
    - intermediate_dim (int): the dimension of the intermediate layer
    - output_dim (int): the dimension of the output layer
    - lora_rank (int): the rank of the LoRA implementation

    Returns
    - flops (int): the total number of FLOPS from a forward pass of the model
    """
    flops_embedding = calc_flops_embedding(embedding_dim, num_tokens) # FLOPS from the word embeddings
    flops_attention_block = 24 * calc_flops_attention_block(embedding_dim, intermediate_dim, num_tokens, num_heads) # FLOPS from the 24 transformer layers
    flops_output_norm = calc_flops_rms_norm(embedding_dim, num_tokens) # FLOPS from the output layernorm
    flops_output_layer = calc_flops_output_layer(embedding_dim, num_tokens, output_dim) # FLOPS from the output layer
    flops_lora = calc_flops_lora(embedding_dim, num_tokens, lora_rank) # FLOPS from the LoRA rank implementation

    flops = batch_size * (flops_embedding + flops_attention_block + flops_output_norm + flops_output_layer + flops_lora) # We do this for each batch so total FLOPS found through multiplying by batch size

    return flops

def total_flops(mode, num_steps_training, batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank):
    """
    Function to calculate the total number of FLOPS for the experiment

    Parameters
    - mode (char): the mode with which the total number of FLOPS should be calculated
    - num_steps_training (int): the number of training steps
    - batch_size (int): the number of systems in a batch
    - embedding_dim (int): the dimension of the embedding space
    - num_tokens (int): the number of tokens
    - num_heads (int): the number of heads in the multi head self attention
    - intermediate_dim (int): the dimension of the intermediate layer
    - output_dim (int): the dimension of the output layer
    - lora_rank (int): the rank of the LoRA implementation

    Returns
    - (int): the total number of FLOPS from training the model (t) or using it in an inference context (i)
    """
    if mode == 't': # training context
        return num_steps_training * 3 * flops_forward_pass(batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank) # assume backward = 2x forward, as per instruction in coursework
    
    elif mode == 'i': # inference context
        return flops_forward_pass(1, embedding_dim, 800, num_heads, intermediate_dim, output_dim, lora_rank) # only one forward pass

    else:
        print("Not a valid mode!")
        return

# UNCOMMENT BELOW FOR AN EXAMPLE 
"""
num_steps_training = 3600
batch_size = 4
embedding_dim = 896
num_tokens = 768
num_heads = 14
intermediate_dim = 4864
output_dim = 151936
lora_rank = 8

total_forward = flops_forward_pass(batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank)
total_train = total_flops('t', num_steps_training, batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank)
total_inference = total_flops('i', num_steps_training, batch_size, embedding_dim, num_tokens, num_heads, intermediate_dim, output_dim, lora_rank)

print(f"Total flops in a forward pass:  {total_forward:.2e}")
print(f"Total flops in {num_steps_training} training steps:  {total_train:.2e}")
print(f"Total flops in inference:  {total_inference:.2e}")
"""