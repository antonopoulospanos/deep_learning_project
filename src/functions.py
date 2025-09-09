import numpy as np
import h5py
import torch
from preprocessor import load_and_preprocess
import sys
import os
import matplotlib.pyplot as plt

from qwen import load_qwen

prey_systems = []
predator_systems = []

"""
First, load in the full dataset for reference and copy the scaling and precision part of the preprocessing function 
over to enable consistent sequences to be used in the functions
"""

with h5py.File('../data/lotka_volterra_data.h5', "r") as f:
    # Access the full dataset
    trajectories = f["trajectories"][:]
    time_points = f["time"][:]
    # Access a single trajectory
    system_id = 0 # First system
    
    for system in range(1000):

        prey = trajectories[system, :, 0]
        predator = trajectories[system, :, 1]

        prey_systems.append(prey)
        predator_systems.append(predator)

prey_systems = np.array(prey_systems)
predator_systems = np.array(predator_systems)

combined_data = np.concatenate((prey_systems, predator_systems))

alpha = np.quantile(combined_data, 0.90) / 10

standard_prey = prey_systems / alpha
standard_predator = predator_systems / alpha
standard_rounded_prey = np.round(standard_prey, decimals = 2)
standard_rounded_predator = np.round(standard_predator, decimals = 2)

rng = np.random.default_rng(42) # set random seed for consistency and reproducibility

shuffle_indices = rng.permutation(standard_rounded_prey.shape[0])

standard_rounded_prey_shuffled = standard_rounded_prey[shuffle_indices]
standard_rounded_predator_shuffled = standard_rounded_predator[shuffle_indices]

standard_rounded_prey_train = standard_rounded_prey_shuffled[:800]
standard_rounded_predator_train = standard_rounded_predator_shuffled[:800]

standard_rounded_prey_val = standard_rounded_prey_shuffled[800:]
standard_rounded_predator_val = standard_rounded_predator_shuffled[800:]

train, val = load_and_preprocess('../data/lotka_volterra_data.h5') # get training and 'validation' set

# split to make a separate validation and test set
test = val[100:] 
val = val[:100] 

def find_semicolon_and_split(sequence, index):
    """
    Function to find the semicolon (timestep separations) where the sequence should be split

    Parameters
    - sequence (str): the text sequence
    - index (int): the timestep where the split should occur

    Returns
    - split (int): the index representing where the required timestep (semicolon) is, this is where the sequence will be split
    """

    semicolon_indices = [i for i, char in enumerate(sequence) if char == ';']

    split = semicolon_indices[index-1]

    return split


def evaluate_model(model, tokenizer, sequence):
    """
    Function to evaluate the model to get sequence predictions

    Parameters
    - model: the model to evaluate
    - tokenizer: the tokenizer of the model
    - sequence (str): the sequence to use to evaluate the model on

    Returns
    - predicted_prey (str): the predicted prey sequence
    - predicted_predator (str): the predicted predator sequence
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # automatically select device to use
    
    split = find_semicolon_and_split(sequence, 80) # split at 80th timestep, the model needs to predict the remaining 20 timesteps

    model.to(device) # move model to GPU if available
    model.eval() # set model to evaluation mode
    
    encoded = tokenizer(sequence, return_tensors="pt")
    tokens = encoded.input_ids.to(device) # get tokens and move to the device
    attention_mask = encoded.attention_mask.to(device) # get attention mask and move to device

    # the following two lines split the tokens and attention mask at the 80th timestep for the model to predict the remaining 20 timesteps
    split_tokens = tokens[:, :split]
    split_attention = attention_mask[:, :split]  
    
    with torch.no_grad():
        output_tokens = model.generate(
            split_tokens, 
            max_new_tokens=(100 - 80) * 13, 
            attention_mask=split_attention, 
            do_sample=False
        ) # generate new tokens (13*20 tokens) to account for worst case where each timestep requires 13 tokens
    
    full_generated_text = tokenizer.decode(output_tokens[0].cpu(), skip_special_tokens=True) # decode back into generated text format 

    split_gen_text = find_semicolon_and_split(full_generated_text, 100) # in case extra timesteps were generated due to 13*20 tokens generated, only take the first 100 timesteps
    generated_text = full_generated_text[:split_gen_text]

    predicted_prey, predicted_predator = [], [] # empty lists to hold the predicted prey and predator sequences
        
    timesteps = generated_text.split(";") # split at the timestep separation
    
    for timestep in timesteps:
        values = timestep.split(",") # split at each variable separation
        if len(values) == 2:
            predicted_prey.append(float(values[0]))
            predicted_predator.append(float(values[1]))

    predicted_prey = np.array(predicted_prey)
    predicted_predator = np.array(predicted_predator)
 
    return predicted_prey, predicted_predator

def get_performance_metrics(model, tokenizer):
    """
    Function to calculate the Mean Squared Error (MSE) and Mean Absolute Error (MAE) of the model's predictions

    Parameters
    - model: the model
    - tokenizer: the model's tokenizer

    Returns
    - avg_mse_prey (float): the average MSE of the prey sequence
    - avg_mse_predator (float): the average MSE of the predator sequence
    - avg_mae_prey (float): the average MAE of the prey sequence
    - avg_mae_predator (float): the average MAE of the predator sequence
    """

    mse_prey_list = []
    mse_predator_list = []

    mae_prey_list = []
    mae_predator_list = []

    for system in range(100): 

        sequence = val[system] 

        predicted_prey, predicted_predator = evaluate_model(model, tokenizer, sequence) 

        num_elem = predicted_prey.shape[0] - 80 # it only predicted the last 20 elements

        mse_prey_list.append( (1/num_elem) * np.sum( (predicted_prey[80:] - standard_rounded_prey_val[system][80:]) **2 ) )
        mse_predator_list.append( (1/num_elem) * np.sum( (predicted_predator[80:] - standard_rounded_predator_val[system][80:]) **2 ) )

        mae_prey_list.append( (1/num_elem) * np.sum( np.abs(predicted_prey[80:] - standard_rounded_prey_val[system][80:]) ) )
        mae_predator_list.append( (1/num_elem) * np.sum( np.abs(predicted_predator[80:] - standard_rounded_predator_val[system][80:]) ) )

    avg_mse_prey = np.mean(np.array(mse_prey_list))
    avg_mse_predator = np.mean(np.array(mse_predator_list))

    avg_mae_prey = np.mean(np.array(mae_prey_list))
    avg_mae_predator = np.mean(np.array(mae_predator_list))

    return avg_mse_prey, avg_mse_predator, avg_mae_prey, avg_mae_predator