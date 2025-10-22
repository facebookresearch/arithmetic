Some explanations on the `parametric_secrets` and how to do pretraining and finetuning correctly. 

Preliminary: The secret is formatted as following
```
(hamming secret, number of secrets, probability to sample the secret, number of different samples, sample strategy, recovery)
```

In particular we have the following
- `hamming secret` is known
- `number of secrets` is how many secrets we want to create based on the hamming secret
- `probability to sample the secret` is how much we sample a given secret
- `number of different samples` is how many samples we can generate
- `sample strategy` represents how you want to sample your `a` (i.e. uniform, log_uniform, 1_sqrtx for s1)
- `recovery` is a flag to see if we want to recovery the secret in the SecretRecovery or not

Things embedded in the code
- Probabilities are rescaled. Some examples:
  - If you have `(6,1,0.5,1000000,uniform,False)`, i.e. p=0.5, you still sample every time from this secret
  - If you have `(6,2,1.0,1000000,uniform,False)`, i.e. p=1.0, you sample 50% from one secret and 50% from another secret
  - If you have `(6,1,0.9,1000000,uniform,False);(6,1,0.1,10000,uniform,True)`, i.e. p=[0.9, 0.1], you sample 90% from the 1M data and 10% from the 10k data. This may be useful for both pretraining and finetuning stage
- Secret is selected with `rng=np.random.default_rng(0)`, [UPDATE] but you may have multiple secrets with the same hamming secret and recovery. 
  - This means that if you have `(6,1,1.0,1000000,uniform,False);(6,1,1.0,1000000,uniform,False)` the two secrets will actually be [UPDATE] DISTINCT.
- Consistency between pretraining and finetuning
  - During pretraining you have the freedom to do whatever you want.
  - During finetuning you have a more limited freedom. In particular, the _first part_ of your `parametric_secrets` should be exactly `parametric_secrets` from pretraining for the following fields:
    - If `recovery=False` then `hamming secret` and `number of secrets` needs to be the same, other things can vary
    - If `recovery=True` then `hamming secret`, `number of secrets`, `number of different samples` and `sample strategy` needs to be the same
    - The intuition is that if you cannot modify the pretrained secret on `hamming secret` and `number of secrets`, otherwise you will simply change secrets from pretraining. For the number of different samples and sample strategy, if you change them, you are effectively creating new secrets. This is not good if `recovery=True` because we assume we have limited access to the secret we want to tackle. 
    - This leaves some freedom: a) you can change the probability to sample the secrets between pretraining and finetuning, b) you can change the number of samples (if that secret has `recovery=False`), c) you can change the sample strategy (i.e. from log-uniform to uniform if that secret has `recovery=False`)
  - During finetuning, on the _second part_ of your `parametric_secrets` you can add at maximum one new secret. There you have no limit.

Examples:
- Pretraining1: (6,1,0.5,1000000,uniform,False) --> this is 1 hw=6 secret with p=1.0, 1M data uniformly generated where you don't do secret recovery
  - Finetuning1: if you don't want to add a new secret: (6,1,0.5,1000000,uniform,True)
  - Finetuning2: if you want to add a new secret: (6,1,0.5,1000000,uniform,False);(6,1,0.5,10000,uniform,True) or (6,1,0.9,1000000,uniform,False);(6,1,0.1,10000,uniform,True) or (6,1,0.5,1000000,log_uniform,False);(6,1,0.5,10000,uniform,True) or (6,1,0.5,1000000,uniform,False);(6,1,0.5,1000000,uniform,True) are acceptable combinations
- Pretraining2: (6,2,1.0,1000000,uniform,False) --> this is 2 hw=6 secrets with p=[0.5, 0.5], 1M data uniformly generated _for each secret_ and you don't do secret recovery
- Pretraining3: (6,1,0.9,1000000,uniform,False);(6,1,0.1,10000,uniform,True) --> this is 1 hw=6 secret with p=0.9, 1M data uniformly generated where you don't do secret recovery and 1 hw=6 secret with p=0.1, 10k data uniformly generated where you do secret recovery.
