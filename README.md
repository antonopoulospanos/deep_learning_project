# M2 Deep Learning Coursework

This project was to determine the performance of the Qwen2.5-0.5B-Instruct model in forecasting a 
predator prey time series modelled by the Lotka-Volterra equations, and comparing it to the performance 
after fine tuning the model using the low-rank adaptation (LoRA) technique.

Author: Panos Antonopoulos (University of Cambridge)

## Information

The structure of this repository is as follows:

* The `src` folder which includes the source code for the project. This contains the following files:
    * `flops.py` which is the code to calculate the number of floating point operations
    * `functions.py` which is the code containing the functions to evaluate the model and get performance metrics
    * `lora_skeleton.py` which is the provided baseline code together with added modifications
    * `preprocessor.py` which is the code to preprocess the the time series data according to the LLMTIME scheme
    * `question2_ab.py` which is the code for question 2 part a and b in the coursework brief
    * `qwen.py` which is the code to load the Qwen2.5-0.5B-Instruct model

* The `requirements.txt` file which contains the Python packages used in this project. To use this, please make a new virtual environment and use it to run the command `pip install -r requirements.txt`

* The `data` folder which includes the predator prey time series data modelled by the Lotka-Volterra equations

* The `report` folder which contains the project report