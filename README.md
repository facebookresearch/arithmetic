# Transformer Attack on Learning with Errors (LWE) 

## Installation and Setup

Clone this repository to your machine that has at least one GPU.
Create a conda environment with the requirements using the following commands:
```
conda create -n <ENV_NAME>
conda activate <ENV_NAME>
pip install requirements.txt
```

## Running an Experiment
Run the following command to submit a job to SLURM.
```
python run.py --sweep sweep.json --exp_name <EXP_NAME> --ngpus 8
```
You can also run a sample experiment locally in the `local_training.ipynb` notebook for debugging.

See `main.py` for the parameter list to set in your `sweep.json`

## Analyzing Experiments
`notebooks/embeddings.ipynb`: Produces visualizations of the model's internal representations on a batch of test data

`notebooks/bit_ranking.ipynb`: Produces visualizations of distinguisher scores over time and positional embedding weights

Additional metrics are logged in W&B if you set the `wandb` param to `true`.

## NIPS checkpoint
https://github.com/fairinternal/lwe_arit/commit/800804f73bea0cc8b69d8a62e023c46291e4f66a is the final commit after NIPS. Everything on top is exploratory. 
