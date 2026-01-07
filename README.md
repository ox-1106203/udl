# Uncertainty in Deep Learning

Candidate number: 1106203

## Code structure

This code uses standard ML libraries such as PyTorch, NumPy, Matplotlib and Pandas. 

- `mnist.py` - loads the MNIST dataset
- `model.py` - defines the various model architectures
- `train.py` - training routine for the models
- `acquisition.py` - acquisition functions and custom active learning datasets
- `plot_tex.ipynb` - Jupyter notebook for generating plots and tables in LaTeX format
- `experiment.ipynb` - Jupyter notebook for running experiments

## How to run

The main experiments can be run using the `experiment.ipynb` notebook. 
- To change the goal, modify the `goal` parameter to either `"crossentropy"` or `"rmse"`.
- To add label noise, change the `ActiveDataset` to `ActiveNoisyDataset` and set the `noise_function` parameter.
- For homoscedastic noise, use `random_flip` and for heteroscedastic noise, use `heteroscedastic_flip`.