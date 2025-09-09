import numpy as np
import h5py

def load_and_preprocess(dataset):
    """
    Function to load and pre process the lotka volterra dataset

    Parameters
    - dataset (str): filepath to the dataset

    Returns
    - train_texts (list[str]): the training set texts
    - val_texts (list[str]): the validation set texts
    """
    prey_systems = []
    predator_systems = []

    with h5py.File(dataset, "r") as f:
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

    combined_data = np.concatenate((prey_systems, predator_systems)) # combine data just to find alpha 

    alpha = np.quantile(combined_data, 0.90) / 10 # 90th percentile of all values between 0-10

    # scale the prey and predator sequences by alpha and then round to 2 decimal places
    standard_prey = prey_systems / alpha 
    standard_predator = predator_systems / alpha 
    standard_rounded_prey = np.round(standard_prey, decimals = 2) 
    standard_rounded_predator = np.round(standard_predator, decimals = 2)

    rng = np.random.default_rng(42) # random seed for consistency and reproducibility

    shuffle_indices = rng.permutation(standard_rounded_prey.shape[0]) # get indices for shuffling

    standard_rounded_prey_shuffled = standard_rounded_prey[shuffle_indices] # shuffle prey data
    standard_rounded_predator_shuffled = standard_rounded_predator[shuffle_indices] # shuffle predator data in the same order as prey data

    standard_rounded_prey_train = standard_rounded_prey_shuffled[:800] # train set is first 800 systems
    standard_rounded_predator_train = standard_rounded_predator_shuffled[:800]

    standard_rounded_prey_val = standard_rounded_prey_shuffled[800:] # validation set is remaining 200 systems
    standard_rounded_predator_val = standard_rounded_predator_shuffled[800:]

    train_texts = [
    ";".join(f"{a:.2f},{b:.2f}" for a, b in zip(row1, row2))  for row1, row2 in zip(standard_rounded_prey_train, standard_rounded_predator_train)] # put in required format
    
    val_texts = [
    ";".join(f"{a:.2f},{b:.2f}" for a, b in zip(row1, row2))  for row1, row2 in zip(standard_rounded_prey_val, standard_rounded_predator_val)] # put in required format

    print("The value of alpha is: ", alpha)
    return train_texts, val_texts