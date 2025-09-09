"""
Code for question 2 part a and b
"""

import numpy as np
import h5py
import torch
from preprocessor import load_and_preprocess
import sys
import os
import matplotlib.pyplot as plt
from qwen import load_qwen
from functions import find_semicolon_and_split, evaluate_model, get_performance_metrics

"""
QUESTION 2

First, load in the full dataset for reference and copy the scaling and precision part of the preprocessing function 
over to enable a comparison between the true and predicted time series
"""

prey_systems = []
predator_systems = []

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

alpha = np.quantile(combined_data, 0.90) / 10 # 90th percentile of values between 0-10

standard_prey = prey_systems / alpha
standard_predator = predator_systems / alpha
standard_rounded_prey = np.round(standard_prey, decimals = 2) # rounding to 2dp
standard_rounded_predator = np.round(standard_predator, decimals = 2)

rng = np.random.default_rng(42) # set seed for reproducibility and consistency

shuffle_indices = rng.permutation(standard_rounded_prey.shape[0])

standard_rounded_prey_shuffled = standard_rounded_prey[shuffle_indices] # shuffle prey using the indices
standard_rounded_predator_shuffled = standard_rounded_predator[shuffle_indices] # shuffle predator in the same way

standard_rounded_prey_train = standard_rounded_prey_shuffled[:800] # split to get training set 
standard_rounded_predator_train = standard_rounded_predator_shuffled[:800]

standard_rounded_prey_val = standard_rounded_prey_shuffled[800:] # split to get validation set
standard_rounded_predator_val = standard_rounded_predator_shuffled[800:]

"""
Part a (preprocessing scheme in `preprocessor.py`, example sequences below)
"""

train, val = load_and_preprocess('../data/lotka_volterra_data.h5')

print("Number of systems in the training set: ", len(train))
print("Number of systems in the validation set: ", len(val))

"""
Let's take an arbitary system as the example sequence
"""

preprocessed_example_sequence = train[21] 

print(preprocessed_example_sequence)

"""
To get the tokenized result, let's load the Qwen2.5-Instruct model
"""

model, tokenizer = load_qwen()

tokenized_example_sequence = tokenizer(preprocessed_example_sequence, return_tensors="pt")["input_ids"].tolist()[0]

print(tokenized_example_sequence)

"""
Part b
"""

"""
Evaluating the untrained model on the example system (good example) and comparing it with a bad one
"""

predicted_prey, predicted_predator = evaluate_model(model, tokenizer, preprocessed_example_sequence)
predicted_prey_bad, predicted_predator_bad = evaluate_model(model, tokenizer, train[0])

plt.figure(figsize=(17,8))
plt.subplot(121)
plt.title("Validation system 21 (good)")

plt.plot(time_points, standard_rounded_prey_train[21], color='blue', label='prey true')
plt.plot(time_points, standard_rounded_predator_train[21], color='red', label='predator true')

plt.plot(time_points, predicted_prey, ls='--', color='blue', label='prey predicted')
plt.plot(time_points, predicted_predator, ls='--', color='red', label='predator predicted')

plt.xlabel("Time")
plt.ylabel("Propulation")
plt.axvline(time_points[80], ls=':', color='black', label='split')

plt.legend()

plt.subplot(122)

plt.title("Validation system 0 (bad)")

plt.plot(time_points, standard_rounded_prey_train[0], color='blue', label='prey true')
plt.plot(time_points, standard_rounded_predator_train[0], color='red', label='predator true')

plt.plot(time_points, predicted_prey_bad, ls='--', color='blue', label='prey predicted')
plt.plot(time_points, predicted_predator_bad, ls='--', color='red', label='predator predicted')

plt.xlabel("Time")
plt.ylabel("Propulation")
plt.axvline(time_points[80], ls=':', color='black', label='split')

plt.legend()
plt.tight_layout()
plt.show()

"""
Lets calculate some performance metrics (mean squared error and mean absolute error) for the first 100 validation systems
"""

avg_mse_prey, avg_mse_predator, avg_mae_prey, avg_mae_predator = get_performance_metrics(model, tokenizer)

print("The average MSE between predicted and true prey population for the UNTRAINED model is: ", avg_mse_prey)
print("The average MSE between predicted and true predator population for the UNTRAINED model is: ", avg_mse_predator)
print()
print("The average MAE between predicted and true prey population for the UNTRAINED model is: ", avg_mae_prey)
print("The average MAE between predicted and true predator population for the UNTRAINED model is: ", avg_mae_predator)